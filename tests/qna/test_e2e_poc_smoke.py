"""End-to-end POC smoke tests: generate_distill_data -> dataclean -> prepare_data -> train/posttrain/eval, Top-K KL, pruning, serving."""

from __future__ import annotations

from array import array
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_teacher_presets_and_generate_distill_dry_run_to_dataclean(tmp_path: Path) -> None:
    bt = _load_script("bt_dec2026", "scripts/qna/benchmark_teacher.py")
    assert set(bt.DEFAULT_TEACHERS) == {
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-32B",
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen4-35B-A3B",
    }
    non_think = bt.resolve_teacher_sampling_params(thinking=False, reasoning_effort="low")
    assert non_think["temperature"] == pytest.approx(0.7)
    assert non_think["top_p"] == pytest.approx(0.80)
    assert non_think["presence_penalty"] == pytest.approx(1.5)
    think = bt.resolve_teacher_sampling_params(thinking=True, reasoning_effort="xhigh")
    assert think["temperature"] == pytest.approx(1.0)
    assert think["top_p"] == pytest.approx(0.95)
    assert think["reasoning_effort"] == "xhigh"

    gen = _load_script("gen_distill", "scripts/qna/generate_distill_data.py")
    raw_jsonl = tmp_path / "raw.jsonl"
    assert gen.main(["--dry-run", "--output-jsonl", str(raw_jsonl)]) == 0
    raw_rows = [json.loads(line) for line in raw_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(raw_rows) >= 16

    dc = _load_script("dc_smoke", "scripts/qna/dataclean_pipeline.py")
    cleaned_jsonl = tmp_path / "cleaned.jsonl"
    assert dc.main(["--input-jsonl", str(raw_jsonl), "--output-jsonl", str(cleaned_jsonl)]) == 0
    cleaned_rows = [json.loads(line) for line in cleaned_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert 0 < len(cleaned_rows) < len(raw_rows)  # intentional malformed rows were filtered


def test_chunked_topk_kl_loss_matches_dense_and_gradients() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from trainlm.tasks.chunked_loss import chunked_topk_kl_loss

    torch.manual_seed(0)
    b, t, h, v, k = 2, 4, 16, 64, 8
    hidden = torch.randn(b, t, h, requires_grad=True)
    weight = torch.randn(v, h, requires_grad=True)
    teacher_logits = torch.randn(b, t, v)

    p_full = F.softmax(teacher_logits, dim=-1)
    log_p_full = F.log_softmax(teacher_logits, dim=-1)
    top_lp, top_ids = torch.topk(log_p_full, k=k, dim=-1)
    tail_mass = (1.0 - top_lp.exp().sum(dim=-1)).clamp(min=0.0)

    kl_chunked = chunked_topk_kl_loss(
        hidden, weight, top_ids, top_lp, tail_mass, chunk_size=3
    )
    assert torch.isfinite(kl_chunked)
    kl_chunked.backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()

    # Exact dense reference with lumped tail
    with torch.no_grad():
        logits_s = F.linear(hidden.detach(), weight.detach())
        log_q_full = F.log_softmax(logits_s, dim=-1)
        q_k = log_q_full.gather(-1, top_ids).exp()
        p_k = top_lp.exp()
        kl_k = (p_k * (top_lp - log_q_full.gather(-1, top_ids))).sum(dim=-1)
        q_tail = (1.0 - q_k.sum(dim=-1)).clamp(min=1e-8)
        kl_tail = tail_mass * (tail_mass.clamp(min=1e-8).log() - q_tail.log())
        kl_ref = (kl_k + kl_tail).mean()
    assert torch.allclose(kl_chunked.detach(), kl_ref, atol=1e-5, rtol=1e-5)


def test_e2e_dry_run_pipeline_and_serving_targets(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("yaml")
    from trainlm.data.writer import write_packed_binary_shard
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM
    from trainlm.qna.presets import build_qna_model_config

    # 1. Data prep + cu_seqlens emission
    prep = _load_script("prep_e2e", "scripts/qna/prepare_data.py")
    shard_dir = tmp_path / "shards"
    write_packed_binary_shard([[1, 2, 3, 2], [4, 5, 6, 2]] * 4, shard_dir, shard_id="poc_00000", vocab_size=64)
    emitted = prep.emit_cu_seqlens_sidecars(shard_dir)
    assert len(emitted) == 1
    assert (shard_dir / "poc_00000.cu_seq_q.i32").is_file()

    # 2. 2-step train_stage dry-run + posttrain_stage dry-run
    train_mod = _load_script("train_e2e", "scripts/qna/train_stage.py")
    assert train_mod.main(["--dry-run", "--output-dir", str(tmp_path / "train_dry")]) == 0

    post_mod = _load_script("post_e2e", "scripts/qna/posttrain_stage.py")
    assert post_mod.main(["--dry-run", "--mode", "simpo", "--output-dir", str(tmp_path / "post_dry")]) == 0

    # 3. Cache top-k dry-run
    cache_mod = _load_script("cache_topk_e2e", "scripts/qna/cache_topk_logits.py")
    assert cache_mod.main(["--dry-run", "--output-dir", str(tmp_path / "topk_cache")]) == 0
    cached = torch.load(tmp_path / "topk_cache" / "topk_shard_00000.pt", map_location="cpu", weights_only=False)
    assert cached["top_k_ids"].dtype == torch.int32
    assert cached["top_k_logprobs"].dtype == torch.float16
    assert cached["tail_mass"].dtype == torch.float16

    # 4. Structured width pruning on tiny model
    prune_mod = _load_script("prune_e2e", "scripts/qna/prune_dense_qwen.py")
    cfg = build_qna_model_config(
        "trainlm_small_165m",
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=32,
    )
    model = TrainLMForCausalLM(cfg)
    pruned = prune_mod.prune_dense_qwen_model(
        model,
        None,
        target_intermediate_size=32,
        target_num_attention_heads=2,
        calibration_inputs=[{"input_ids": torch.randint(0, 64, (1, 8))}],
    )
    assert pruned.config.intermediate_size == 32
    assert pruned.config.num_attention_heads == 2

    # 5. Serving targets validation + 4B preset check
    srv_mod = _load_script("srv_e2e", "scripts/qna/verify_serving_targets.py")
    assert srv_mod.main(["--tiny-synthetic", "--targets", "all", "--output-json", str(tmp_path / "srv.json")]) == 0
    srv_rep = json.loads((tmp_path / "srv.json").read_text(encoding="utf-8"))
    assert srv_rep["t4_fp16"]["dtype"] == "float16"
    assert srv_rep["tpu_v5e1_bf16"]["status"] == "ok"

    cfg_4b = build_qna_model_config("trainlm_coder_4b")
    assert cfg_4b.num_hidden_layers == 36
    assert cfg_4b.hidden_size == 3072
    assert cfg_4b.intermediate_size == 9216
    assert cfg_4b.num_attention_heads == 24
    assert cfg_4b.num_key_value_heads == 4
