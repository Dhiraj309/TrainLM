"""Tests for Q&A credit-burn safeguards (zstd shards, HF sync/resume, NaN abort, webhook)."""

from __future__ import annotations

import builtins
import math
from pathlib import Path
import shutil
import types

import pytest

from trainlm.qna.guards import (
    HFCheckpointSyncCallback,
    NanAbortCallback,
    pull_latest_hf_checkpoint,
    send_notify_webhook,
)


def _has_zstd() -> bool:
    if shutil.which("zstd") is not None:
        return True
    try:
        import zstandard  # noqa: F401
        return True
    except ImportError:
        return False


def test_zstd_missing_runtime_raises_clear_error(tmp_path: Path, monkeypatch) -> None:
    from trainlm.qna.data_prep import compress_file_zstd

    src = tmp_path / "sample.bin"
    src.write_bytes(b"0123456789" * 8)

    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    real_import = builtins.__import__

    def _block_zstd(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "zstandard":
            raise ImportError("blocked for test")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_zstd)
    with pytest.raises(RuntimeError, match="zstd.*zstandard"):
        compress_file_zstd(src)


def test_zstd_shard_compress_upload_pull_and_packed_bin_roundtrip(tmp_path: Path) -> None:
    if not _has_zstd():
        pytest.skip("Neither 'zstd' CLI nor 'zstandard' package is installed.")
    torch = pytest.importorskip("torch")
    from trainlm.data import PackedBinDataset
    from trainlm.qna.data_prep import (
        pack_token_documents_to_shards,
        pull_and_decompress_shards,
        upload_and_prune_shard_batch,
    )

    pack_dir = tmp_path / "packed"
    docs = [[10, 11, 12, 13, 14, 15, 16, 17, 2] for _ in range(8)]
    summary = pack_token_documents_to_shards(
        docs,
        pack_dir,
        vocab_size=256,
        shard_prefix="stage1",
        shard_tokens=10_000,
    )
    assert len(summary.manifest_paths) == 1

    uploaded_repo: dict[str, bytes] = {}

    class _FakeHfApi:
        def upload_file(self, *, path_or_fileobj: str, path_in_repo: str, repo_id: str, repo_type: str):
            assert repo_id == "user/qna-shards"
            assert repo_type == "dataset"
            uploaded_repo[path_in_repo] = Path(path_or_fileobj).read_bytes()

    cursor_file = tmp_path / "cursor.json"
    pruned = upload_and_prune_shard_batch(
        summary.manifest_paths,
        hf_upload_repo="user/qna-shards",
        hf_path_prefix="shards/stage1",
        prune_local=True,
        compress="zstd",
        cursor_path=cursor_file,
        next_shard_index=1,
        total_tokens=summary.total_tokens,
        total_documents=summary.total_documents,
        seen_documents=len(docs),
        hf_api=_FakeHfApi(),
    )
    assert pruned
    assert cursor_file.is_file()
    assert not list(pack_dir.glob("*.zst"))
    assert "shards/stage1/stage1_00000.manifest.json" in uploaded_repo
    assert "shards/stage1/stage1_00000.bin.zst" in uploaded_repo
    assert "shards/stage1/stage1_00000.documents.u64.zst" in uploaded_repo

    pull_dir = tmp_path / "pulled"

    def _fake_snapshot(*, repo_id: str, local_dir: str, allow_patterns, token):
        del repo_id, allow_patterns, token
        for rel, data in uploaded_repo.items():
            target = Path(local_dir) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    pull_report = pull_and_decompress_shards(
        "user/qna-shards",
        pull_dir,
        path_prefix="shards/stage1",
        snapshot_fn=_fake_snapshot,
    )
    assert pull_report["manifest_count"] == 1
    assert not list(pull_dir.glob("*.zst"))
    assert (pull_dir / "stage1_00000.bin").is_file()
    assert (pull_dir / "stage1_00000.documents.u64").is_file()

    ds = PackedBinDataset.from_directory(pull_dir, sequence_length=8)
    assert len(ds) >= 1
    batch = next(iter(ds))
    assert isinstance(batch["input_ids"], torch.Tensor)


def test_hf_checkpoint_sync_and_pull_latest_roundtrip(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "run"
    ckpt_10 = ckpt_root / "checkpoint-10"
    ckpt_10.mkdir(parents=True)
    (ckpt_10 / "trainer_state.pt").write_bytes(b"state-10")

    flushed = {"count": 0}
    repo_files: dict[str, bytes] = {}

    class _FakeModelRepoApi:
        def create_repo(self, **kwargs):
            del kwargs

        def upload_folder(self, *, folder_path: str, path_in_repo: str, repo_id: str, repo_type: str, commit_message: str):
            del commit_message
            assert repo_id == "user/qna-ckpts"
            assert repo_type == "model"
            for f in Path(folder_path).rglob("*"):
                if f.is_file():
                    rel = f.relative_to(folder_path).as_posix()
                    repo_files[f"{path_in_repo}/{rel}"] = f.read_bytes()

    cb = HFCheckpointSyncCallback(
        output_dir=ckpt_root,
        hf_repo="user/qna-ckpts",
        hf_prefix="stage1_165m",
        flush_fn=lambda: flushed.__setitem__("count", flushed["count"] + 1),
        hf_api=_FakeModelRepoApi(),
        fail_silently=False,
    )
    cb.on_save_checkpoint(types.SimpleNamespace(step=10), types.SimpleNamespace())
    assert flushed["count"] == 1
    assert cb.synced_steps == [10]
    assert "stage1_165m/checkpoint-10/trainer_state.pt" in repo_files

    repo_files["stage1_165m/checkpoint-20/trainer_state.pt"] = b"state-20"
    restore_dir = tmp_path / "fresh_machine"

    def _fake_snapshot(*, repo_id: str, repo_type: str, local_dir: str, allow_patterns, token):
        del repo_id, repo_type, token
        assert allow_patterns == ["stage1_165m/checkpoint-20/*"]
        for rel, data in repo_files.items():
            if rel.startswith("stage1_165m/checkpoint-20/"):
                dst = Path(local_dir) / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)

    restored = pull_latest_hf_checkpoint(
        "user/qna-ckpts",
        restore_dir,
        hf_prefix="stage1_165m",
        list_files_fn=lambda **_: list(repo_files.keys()),
        snapshot_fn=_fake_snapshot,
    )
    assert restored == restore_dir.resolve() / "checkpoint-20"
    assert (restored / "trainer_state.pt").read_bytes() == b"state-20"


def test_nan_abort_callback_and_best_effort_notify_webhook() -> None:
    calls: list[tuple[str, bytes, dict[str, str]]] = []

    def _ok_opener(req, timeout: float):
        del timeout
        calls.append((req.full_url, req.data, dict(req.header_items())))
        return types.SimpleNamespace(close=lambda: None)

    assert send_notify_webhook(
        "https://ntfy.sh/trainlm-test",
        title="Run finished",
        message="step=10",
        tags="white_check_mark",
        opener=_ok_opener,
    )
    assert len(calls) == 1
    assert calls[0][0] == "https://ntfy.sh/trainlm-test"

    def _fail_opener(req, timeout: float):
        del req, timeout
        raise OSError("network offline")

    assert (
        send_notify_webhook(
            "https://ntfy.sh/trainlm-test",
            title="Offline",
            message="should not crash",
            opener=_fail_opener,
        )
        is False
    )

    class _Ctrl:
        def __init__(self) -> None:
            self.stopped = False

        def request_stop(self) -> None:
            self.stopped = True

    ctrl = _Ctrl()
    cb = NanAbortCallback(max_consecutive_nan_steps=3)
    cb.on_step_end(types.SimpleNamespace(step=1, loss=math.nan), ctrl)
    cb.on_step_end(types.SimpleNamespace(step=2, loss=float("inf")), ctrl)
    assert cb.aborted is False
    assert ctrl.stopped is False
    # Finite step resets streak.
    cb.on_step_end(types.SimpleNamespace(step=3, loss=2.5), ctrl)
    assert cb.consecutive_nan_steps == 0
    # 3 consecutive non-finite losses trigger clean stop.
    cb.on_step_end(types.SimpleNamespace(step=4, loss=math.nan), ctrl)
    cb.on_step_end(types.SimpleNamespace(step=5, loss=float("-inf")), ctrl)
    cb.on_step_end(types.SimpleNamespace(step=6, loss=math.nan), ctrl)
    assert cb.aborted is True
    assert ctrl.stopped is True


def test_train_stage_resume_vs_init_and_nan_abort_end_to_end(tmp_path: Path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    from scripts.qna import prepare_data, train_stage
    from trainlm.qna.tokenizer import build_qna_bpe_tokenizer, save_qna_tokenizer

    tok = build_qna_bpe_tokenizer(
        ["Transformers predict tokens cleanly."] * 16,
        vocab_size=512,
        min_frequency=1,
    )
    tok_dir = tmp_path / "tok"
    save_qna_tokenizer(tok, tok_dir)
    shard_dir = tmp_path / "shards"
    prepare_data.main(
        [
            "--stage",
            "stage1",
            "--tokenizer-dir",
            str(tok_dir),
            "--seq-len",
            "32",
            "--vocab-size",
            "512",
            "--dry-run",
            "--output-dir",
            str(shard_dir),
        ]
    )

    with pytest.raises(ValueError, match="not both"):
        train_stage.main(
            [
                "--stage",
                "stage1",
                "--data-dir",
                str(shard_dir),
                "--init-from-checkpoint",
                str(tmp_path / "a"),
                "--resume-from-checkpoint",
                str(tmp_path / "b"),
            ]
        )

    # Full-state resume (--resume-from-checkpoint) vs weights-only (--init-from-checkpoint).
    tiny_cfg = tmp_path / "tiny_stage1.yaml"
    tiny_cfg.write_text(
        "\n".join(
            [
                "stage: stage1_pretrain",
                "arch_preset: trainlm_qna_85m",
                "vocab_size: 512",
                "sequence_length: 32",
                "per_device_train_batch_size: 2",
                "gradient_accumulation_steps: 1",
                "optim: muon",
                "learning_rate: 0.001",
                "lr_scheduler_type: wso",
                "warmup_steps: 1",
                "z_loss_weight: 0.0001",
                "loss_implementation: chunked_linear",
                "logits_chunk_size: 32",
                "save_steps: 2",
                "save_total_limit: 2",
                "logging_steps: 1",
                "bf16: false",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    from trainlm.qna import presets

    orig_build = presets.build_qna_model

    def _tiny_build(arch_preset: str, **kwargs):
        kwargs["hidden_size"] = 32
        kwargs["intermediate_size"] = 64
        kwargs["num_attention_heads"] = 2
        kwargs["num_key_value_heads"] = 1
        kwargs["num_hidden_layers"] = 2
        kwargs["head_dim"] = 16
        return orig_build(arch_preset, **kwargs)

    monkeypatch.setattr(train_stage, "build_qna_model", _tiny_build)

    run1 = tmp_path / "run_resume"
    rc = train_stage.main(
        [
            "--stage",
            "stage1",
            "--config",
            str(tiny_cfg),
            "--tokenizer-dir",
            str(tok_dir),
            "--data-dir",
            str(shard_dir),
            "--max-seq-len",
            "32",
            "--max-steps",
            "2",
            "--save-steps",
            "2",
            "--output-dir",
            str(run1),
        ]
    )
    assert rc == 0
    ckpt2 = run1 / "checkpoint-2"
    assert (ckpt2 / "trainer_state.pt").is_file()

    # Full-state resume continues step counter from 2 -> 4 cleanly.
    rc_resume = train_stage.main(
        [
            "--stage",
            "stage1",
            "--config",
            str(tiny_cfg),
            "--tokenizer-dir",
            str(tok_dir),
            "--data-dir",
            str(shard_dir),
            "--max-seq-len",
            "32",
            "--max-steps",
            "4",
            "--save-steps",
            "2",
            "--resume-from-checkpoint",
            str(ckpt2),
            "--output-dir",
            str(run1),
        ]
    )
    assert rc_resume == 0
    resumed_payload = torch.load(run1 / "checkpoint-4" / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert resumed_payload["trainer"]["step"] == 4

    # Weights-only --init-from-checkpoint resets step counter back to 0 -> 2.
    run_init = tmp_path / "run_init"
    rc_init = train_stage.main(
        [
            "--stage",
            "stage1",
            "--config",
            str(tiny_cfg),
            "--tokenizer-dir",
            str(tok_dir),
            "--data-dir",
            str(shard_dir),
            "--max-seq-len",
            "32",
            "--max-steps",
            "2",
            "--save-steps",
            "2",
            "--init-from-checkpoint",
            str(ckpt2),
            "--output-dir",
            str(run_init),
        ]
    )
    assert rc_init == 0
    init_payload = torch.load(run_init / "checkpoint-2" / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert init_payload["trainer"]["step"] == 2

    # Non-finite loss early abort + webhook check.
    import trainlm.tasks.chunked_loss as chunked_loss_mod
    from trainlm.qna import guards as guards_mod

    webhooks: list[tuple[str, str]] = []
    monkeypatch.setattr(
        guards_mod,
        "send_notify_webhook",
        lambda url, *, title, message, **kw: webhooks.append((str(url), title)) or True,
    )

    def _nan_chunked_loss(hidden, weight, *args, **kwargs):
        del args, kwargs
        return (hidden.sum() * 0.0 + weight.sum() * 0.0) + float("nan"), None

    monkeypatch.setattr(
        chunked_loss_mod, "chunked_linear_causal_cross_entropy", _nan_chunked_loss
    )
    run_nan = tmp_path / "run_nan"
    rc_nan = train_stage.main(
        [
            "--stage",
            "stage1",
            "--config",
            str(tiny_cfg),
            "--tokenizer-dir",
            str(tok_dir),
            "--data-dir",
            str(shard_dir),
            "--max-seq-len",
            "32",
            "--max-steps",
            "10",
            "--logging-steps",
            "1",
            "--abort-on-nan-steps",
            "2",
            "--notify-url",
            "https://ntfy.sh/trainlm-ci",
            "--output-dir",
            str(run_nan),
        ]
    )
    assert rc_nan == 1
    assert not (run_nan / "final_model").exists()
    assert len(webhooks) == 1
    assert "ABORTED" in webhooks[0][1]

