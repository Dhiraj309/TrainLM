"""Tests for ephemeral HF checkpoint sync, rolling retention, cold-VM auto-resume, and uint16/_state pulling."""

from __future__ import annotations

from pathlib import Path
import shutil
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from trainlm import PackedBinDataset
from trainlm.data.writer import write_packed_binary_shard
from trainlm.qna.guards import (
    HF_CHECKPOINT_COMPLETE_MARKER,
    HFCheckpointSyncCallback,
    prune_old_hf_checkpoints,
    pull_latest_hf_checkpoint,
)
from trainlm.qna.tokenizer import build_qna_bpe_tokenizer, save_qna_tokenizer


def _tiny_tok(tmp_path: Path):
    corpus = [
        "Transformers compute self attention over packed sequence blocks.",
        "Ephemeral VM training resumes cleanly from Hugging Face checkpoints.",
    ] * 16
    return build_qna_bpe_tokenizer(
        corpus,
        vocab_size=512,
        min_frequency=1,
        output_dir=tmp_path / "tok",
    )


def test_hf_sync_completion_marker_rolling_prune_and_incomplete_guard(tmp_path: Path) -> None:
    ckpt_root = tmp_path / "out"
    ckpt_root.mkdir()
    repo_files: dict[str, bytes] = {
        "stage1_1b/final_model/config.json": b"{}",
    }
    deleted_folders: list[str] = []

    class _FakeModelApi:
        def create_repo(self, **kwargs):
            del kwargs

        def upload_folder(
            self,
            *,
            folder_path: str,
            path_in_repo: str,
            repo_id: str,
            repo_type: str,
            commit_message: str,
        ):
            del repo_id, repo_type, commit_message
            for f in Path(folder_path).rglob("*"):
                if f.is_file():
                    rel = f.relative_to(folder_path).as_posix()
                    repo_files[f"{path_in_repo}/{rel}"] = f.read_bytes()

        def list_repo_files(self, *, repo_id: str, repo_type: str):
            del repo_id, repo_type
            return list(repo_files.keys())

        def delete_folder(self, *, path_in_repo: str, repo_id: str, repo_type: str, commit_message: str):
            del repo_id, repo_type, commit_message
            deleted_folders.append(path_in_repo)
            prefix = f"{path_in_repo}/"
            for k in [key for key in repo_files if key.startswith(prefix)]:
                repo_files.pop(k, None)

    api = _FakeModelApi()
    cb = HFCheckpointSyncCallback(
        output_dir=ckpt_root,
        hf_repo="user/qna-ckpts",
        hf_prefix="stage1_1b",
        hf_api=api,
        fail_silently=False,
        async_upload=True,
        hf_save_total_limit=2,
        write_completion_marker=True,
    )

    for step in (10, 20, 30):
        cdir = ckpt_root / f"checkpoint-{step}"
        cdir.mkdir()
        (cdir / "trainer_state.pt").write_bytes(f"state-{step}".encode("utf-8"))
        cb.on_save_checkpoint(types.SimpleNamespace(step=step), types.SimpleNamespace())
    cb.on_train_end(types.SimpleNamespace(step=30), types.SimpleNamespace())

    assert cb.synced_steps == [10, 20, 30]
    assert deleted_folders == ["stage1_1b/checkpoint-10"]
    assert not any(k.startswith("stage1_1b/checkpoint-10/") for k in repo_files)
    assert f"stage1_1b/checkpoint-30/{HF_CHECKPOINT_COMPLETE_MARKER}" in repo_files
    assert "stage1_1b/final_model/config.json" in repo_files

    # Simulate an interrupted upload at step 40 (no completion marker) + explicit .incomplete at 30? No, at 40.
    repo_files["stage1_1b/checkpoint-40/trainer_state.pt"] = b"partial-40"

    def _fake_snapshot(*, repo_id: str, repo_type: str, local_dir: str, allow_patterns, token):
        del repo_id, repo_type, token
        assert allow_patterns == ["stage1_1b/checkpoint-30/*"]
        for rel, data in repo_files.items():
            if rel.startswith("stage1_1b/checkpoint-30/"):
                dst = Path(local_dir) / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)

    restored = pull_latest_hf_checkpoint(
        "user/qna-ckpts",
        tmp_path / "fresh_vm",
        hf_prefix="stage1_1b",
        list_files_fn=lambda **_: list(repo_files.keys()),
        snapshot_fn=_fake_snapshot,
    )
    assert restored == (tmp_path / "fresh_vm").resolve() / "checkpoint-30"
    assert (restored / "trainer_state.pt").read_bytes() == b"state-30"

    # Direct prune helper keeps newest N and leaves final_model intact.
    pruned = prune_old_hf_checkpoints(
        "user/qna-ckpts",
        hf_prefix="stage1_1b",
        keep_last_n=1,
        hf_api=api,
    )
    assert set(pruned) == {"stage1_1b/checkpoint-20", "stage1_1b/checkpoint-30"}
    assert "stage1_1b/final_model/config.json" in repo_files


def test_hf_sync_async_upload_propagates_error_on_flush_and_train_end(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoint-5"
    ckpt_dir.mkdir()
    (ckpt_dir / "trainer_state.pt").write_bytes(b"state-5")

    class _FailingApi:
        def create_repo(self, **kwargs):
            del kwargs

        def upload_folder(self, **kwargs):
            del kwargs
            raise RuntimeError("HF upload simulated network failure")

    cb = HFCheckpointSyncCallback(
        output_dir=tmp_path,
        hf_repo="user/qna-ckpts",
        hf_api=_FailingApi(),
        fail_silently=False,
        async_upload=True,
        write_completion_marker=True,
    )
    cb.on_save_checkpoint(types.SimpleNamespace(step=5), types.SimpleNamespace())
    with pytest.raises(RuntimeError, match="HF upload simulated network failure"):
        cb.on_train_end(types.SimpleNamespace(step=5), types.SimpleNamespace())


def test_train_stage_cold_vm_auto_resume_fresh_and_remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.qna import train_stage

    tok = _tiny_tok(tmp_path)
    tok_dir = tmp_path / "tok_saved"
    save_qna_tokenizer(tok, tok_dir)

    data_dir = tmp_path / "shards"
    data_dir.mkdir()
    write_packed_binary_shard(
        [[1, 2, 3, 4, 5, 6, 7, 8] * 4] * 4,
        data_dir,
        shard_id="stage1_00000",
        vocab_size=len(tok),
    )

    # 1) Cold VM with --resume-from-checkpoint auto and empty local+remote starts fresh at step 0 -> 2.
    out_vm1 = tmp_path / "vm1_out"
    repo_files: dict[str, bytes] = {}

    class _FakeHfApi:
        def __init__(self, token=None):
            del token

        def create_repo(self, **kwargs):
            del kwargs

        def upload_folder(self, *, folder_path: str, path_in_repo: str, **kwargs):
            del kwargs
            for f in Path(folder_path).rglob("*"):
                if f.is_file():
                    rel = f.relative_to(folder_path).as_posix()
                    repo_files[f"{path_in_repo}/{rel}"] = f.read_bytes()

        def list_repo_files(self, **kwargs):
            del kwargs
            return list(repo_files.keys())

        def delete_folder(self, **kwargs):
            del kwargs

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    monkeypatch.setattr(
        huggingface_hub,
        "list_repo_files",
        lambda **kwargs: list(repo_files.keys()),
    )

    def _fake_snapshot(*, repo_id: str, repo_type: str, local_dir: str, allow_patterns, **kwargs):
        del repo_id, repo_type, kwargs
        prefix = allow_patterns[0].rstrip("*")
        for rel, data in repo_files.items():
            if rel.startswith(prefix):
                dst = Path(local_dir) / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot)

    rc1 = train_stage.main(
        [
            "--stage",
            "stage1",
            "--arch-preset",
            "trainlm_qna_85m",
            "--vocab-size",
            str(len(tok)),
            "--max-seq-len",
            "16",
            "--data-dir",
            str(data_dir),
            "--tokenizer-dir",
            str(tok_dir),
            "--output-dir",
            str(out_vm1),
            "--max-steps",
            "2",
            "--save-steps",
            "2",
            "--save-total-limit",
            "2",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--logging-steps",
            "1",
            "--optim",
            "adamw_torch",
            "--no-compile",
            "--no-bf16",
            "--resume-from-checkpoint",
            "auto",
            "--hf-checkpoint-repo",
            "user/qna-ckpts",
            "--hf-checkpoint-prefix",
            "s1_run",
        ]
    )
    assert rc1 == 0
    assert f"s1_run/checkpoint-2/{HF_CHECKPOINT_COMPLETE_MARKER}" in repo_files
    assert any(k.startswith("s1_run/final_model/") for k in repo_files)

    # 2) Brand-new empty VM2 pulls checkpoint-2 from HF and resumes to step 4.
    out_vm2 = tmp_path / "vm2_out"
    rc2 = train_stage.main(
        [
            "--stage",
            "stage1",
            "--arch-preset",
            "trainlm_qna_85m",
            "--vocab-size",
            str(len(tok)),
            "--max-seq-len",
            "16",
            "--data-dir",
            str(data_dir),
            "--tokenizer-dir",
            str(tok_dir),
            "--output-dir",
            str(out_vm2),
            "--max-steps",
            "4",
            "--save-steps",
            "2",
            "--save-total-limit",
            "2",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--logging-steps",
            "1",
            "--optim",
            "adamw_torch",
            "--no-compile",
            "--no-bf16",
            "--resume-from-checkpoint",
            "latest",
            "--hf-checkpoint-repo",
            "user/qna-ckpts",
            "--hf-checkpoint-prefix",
            "s1_run",
        ]
    )
    assert rc2 == 0
    assert (out_vm2 / "checkpoint-2").is_dir()
    assert (out_vm2 / "checkpoint-4").is_dir()


def test_pull_assets_excludes_state_dir_and_loads_uint16_explicit_v1(tmp_path: Path) -> None:
    from array import array
    import hashlib
    import sys

    from scripts.qna import pull_assets
    from trainlm.data.manifest import DocumentIndex, PackedBinaryShardManifest

    src_dir = tmp_path / "src_stage1"
    src_dir.mkdir(parents=True)

    docs = [[10, 11, 12, 13, 14, 15, 16, 17] * 4] * 2
    flat_tokens = [tok for doc in docs for tok in doc]
    tok_arr = array("H", flat_tokens)
    if sys.byteorder != "little":
        tok_arr.byteswap()
    tok_bytes = tok_arr.tobytes()

    offsets_arr = array("Q", [0, len(docs[0]), len(flat_tokens)])
    if sys.byteorder != "little":
        offsets_arr.byteswap()
    offsets_bytes = offsets_arr.tobytes()

    data_path = src_dir / "stage1_00000.bin"
    offsets_path = src_dir / "stage1_00000.documents.u64"
    data_path.write_bytes(tok_bytes)
    offsets_path.write_bytes(offsets_bytes)

    manifest = PackedBinaryShardManifest(
        schema_version=1,
        shard_id="stage1_00000",
        data_path=data_path.name,
        compatibility_profile="explicit_v1",
        header_bytes=0,
        token_dtype="uint16",
        byte_order="little",
        token_count=len(flat_tokens),
        token_id_min=min(flat_tokens),
        token_id_max=max(flat_tokens),
        vocab_size=32768,
        file_size_bytes=len(tok_bytes),
        sha256=hashlib.sha256(tok_bytes).hexdigest(),
        documents=DocumentIndex(
            storage="uint64_offsets",
            document_count=len(docs),
            path=offsets_path.name,
            sha256=hashlib.sha256(offsets_bytes).hexdigest(),
            size_bytes=len(offsets_bytes),
        ),
    )
    (src_dir / "stage1_00000.manifest.json").write_text(manifest.to_json() + "\n", encoding="utf-8")

    state_dir = src_dir / "_state"
    state_dir.mkdir()
    (state_dir / "cursor.json").write_text('{"row": 123}', encoding="utf-8")

    def _fake_snapshot(*, repo_id: str, local_dir: str, allow_patterns=None, token=None):
        del repo_id, allow_patterns, token
        dest = Path(local_dir) / "stage1_21b"
        dest.mkdir(parents=True, exist_ok=True)
        for item in src_dir.rglob("*"):
            if item.is_file():
                rel = item.relative_to(src_dir)
                target = dest / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target)

    pulled_dir = tmp_path / "pulled_stage1"
    res = pull_assets.pull_asset(
        "owner/trainlm-qna-shards",
        asset="stage1",
        output_dir=pulled_dir,
        snapshot_fn=_fake_snapshot,
    )
    assert res["verification"]["manifest_count"] == 1
    assert not (pulled_dir / "_state").exists()
    ds = PackedBinDataset.from_directory(pulled_dir, sequence_length=16)
    samples = list(ds)
    assert len(samples) >= 1
    assert samples[0]["input_ids"].dtype == torch.int64


def test_train_stage_stop_at_tokens_and_metrics_jsonl_hf_resume_continuity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from scripts.qna import train_stage

    tok = _tiny_tok(tmp_path)
    tok_dir = tmp_path / "tok_milestone"
    save_qna_tokenizer(tok, tok_dir)

    data_dir = tmp_path / "shards_milestone"
    data_dir.mkdir()
    write_packed_binary_shard(
        [[1, 2, 3, 4, 5, 6, 7, 8] * 4] * 4,
        data_dir,
        shard_id="stage1_00000",
        vocab_size=len(tok),
    )

    repo_files: dict[str, bytes] = {}

    class _FakeHfApi:
        def __init__(self, token=None):
            del token

        def create_repo(self, **kwargs):
            del kwargs

        def upload_folder(self, *, folder_path: str, path_in_repo: str, **kwargs):
            del kwargs
            for f in Path(folder_path).rglob("*"):
                if f.is_file():
                    rel = f.relative_to(folder_path).as_posix()
                    repo_files[f"{path_in_repo}/{rel}"] = f.read_bytes()

        def list_repo_files(self, **kwargs):
            del kwargs
            return list(repo_files.keys())

        def delete_folder(self, **kwargs):
            del kwargs

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeHfApi)
    monkeypatch.setattr(
        huggingface_hub,
        "list_repo_files",
        lambda **kwargs: list(repo_files.keys()),
    )

    def _fake_snapshot(*, repo_id: str, repo_type: str, local_dir: str, allow_patterns, **kwargs):
        del repo_id, repo_type, kwargs
        prefix = allow_patterns[0].rstrip("*")
        for rel, data in repo_files.items():
            if rel.startswith(prefix):
                dst = Path(local_dir) / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot)

    # VM1: max_tokens=60 (full LR horizon), stop_at_tokens=30 (milestone stop at step 2 with batch_size=1, seq_len=16 -> 15 supervised tok/step).
    out_vm1 = tmp_path / "vm1_milestone"
    rc1 = train_stage.main(
        [
            "--stage",
            "stage1",
            "--arch-preset",
            "trainlm_qna_85m",
            "--vocab-size",
            str(len(tok)),
            "--max-seq-len",
            "16",
            "--data-dir",
            str(data_dir),
            "--tokenizer-dir",
            str(tok_dir),
            "--output-dir",
            str(out_vm1),
            "--max-tokens",
            "60",
            "--stop-at-tokens",
            "30",
            "--save-steps",
            "100",
            "--save-total-limit",
            "2",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--logging-steps",
            "1",
            "--optim",
            "adamw_torch",
            "--no-compile",
            "--no-bf16",
            "--resume-from-checkpoint",
            "auto",
            "--hf-checkpoint-repo",
            "user/qna-ckpts",
            "--hf-checkpoint-prefix",
            "milestone_s1",
        ]
    )
    assert rc1 == 0
    assert (out_vm1 / "checkpoint-2").is_dir()
    assert f"milestone_s1/checkpoint-2/metrics.jsonl" in repo_files
    assert f"milestone_s1/final_model/metrics.jsonl" in repo_files

    # VM2: fresh empty output dir, auto-resumes from HF checkpoint-2 + metrics.jsonl, runs to 60 tokens.
    out_vm2 = tmp_path / "vm2_milestone"
    rc2 = train_stage.main(
        [
            "--stage",
            "stage1",
            "--arch-preset",
            "trainlm_qna_85m",
            "--vocab-size",
            str(len(tok)),
            "--max-seq-len",
            "16",
            "--data-dir",
            str(data_dir),
            "--tokenizer-dir",
            str(tok_dir),
            "--output-dir",
            str(out_vm2),
            "--max-tokens",
            "60",
            "--stop-at-tokens",
            "60",
            "--save-steps",
            "100",
            "--save-total-limit",
            "2",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--logging-steps",
            "1",
            "--optim",
            "adamw_torch",
            "--no-compile",
            "--no-bf16",
            "--resume-from-checkpoint",
            "auto",
            "--hf-checkpoint-repo",
            "user/qna-ckpts",
            "--hf-checkpoint-prefix",
            "milestone_s1",
        ]
    )
    assert rc2 == 0
    vm2_metrics = out_vm2 / "metrics.jsonl"
    assert vm2_metrics.is_file()
    rows = [json.loads(line) for line in vm2_metrics.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [row["step"] for row in rows] == [1, 2, 3, 4]
    assert rows[-1]["tokens"] == 60

