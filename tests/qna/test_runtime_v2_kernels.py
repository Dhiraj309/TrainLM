"""CPU-runnable unit tests for TrainLM v2 Track 1 (Runtime, Kernels, 2D Parallelism, Calibration, uint32)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import socket
import struct
import sys
import types
import warnings

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn
import torch.nn.functional as F


def _load_collect_moe_stats_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "qna" / "collect_moe_stats.py"
    spec = importlib.util.spec_from_file_location("collect_moe_stats", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 1. MoE Calibration Stats Collector -> convert_moe_checkpoint (gld_reap)
# ---------------------------------------------------------------------------


def test_collect_moe_stats_olmoe_round_trip_into_gld_reap(tmp_path: Path) -> None:
    pytest.importorskip("safetensors")
    transformers = pytest.importorskip("transformers")
    OlmoeConfig = getattr(transformers, "OlmoeConfig", None)
    OlmoeForCausalLM = getattr(transformers, "OlmoeForCausalLM", None)
    if OlmoeConfig is None or OlmoeForCausalLM is None:
        pytest.skip("Installed transformers lacks Olmoe classes.")

    from trainlm.qna.moe_convert import convert_moe_checkpoint

    collect_mod = _load_collect_moe_stats_module()

    torch.manual_seed(7)
    src_cfg = OlmoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        max_position_embeddings=64,
        eos_token_id=2,
    )
    src_model = OlmoeForCausalLM(src_cfg)
    src_dir = tmp_path / "olmoe_src"
    src_model.save_pretrained(src_dir, safe_serialization=True)

    # Save pre-tokenized calibration batches and invoke CLI main() end-to-end.
    calib_pt = tmp_path / "calib.pt"
    calib_tokens = torch.randint(0, 64, (4, 12), dtype=torch.long)
    torch.save({"input_ids": calib_tokens}, calib_pt)

    stats_pt = tmp_path / "olmoe_stats.pt"
    rc = collect_mod.main(
        [
            "--model",
            str(src_dir),
            "--calib-pt",
            str(calib_pt),
            "--output",
            str(stats_pt),
            "--max-samples",
            "4",
            "--seq-len",
            "12",
            "--token-chunk-size",
            "5",
            "--stats-device",
            "cpu",
            "--dtype",
            "float32",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert stats_pt.is_file()

    # Must load cleanly with weights_only=True (PyTorch >= 2.6 default in convert_moe_to_dense.py).
    loaded = torch.load(stats_pt, map_location="cpu", weights_only=True)
    assert set(loaded.keys()) == {0, 1}
    for layer_idx in (0, 1):
        entry = loaded[layer_idx]
        assert isinstance(entry["reap_scores"], list)
        assert len(entry["reap_scores"]) == 4
        assert all(isinstance(v, float) and v >= 0.0 for v in entry["reap_scores"])

        gram = entry["gram_matrix"]
        assert isinstance(gram, torch.Tensor)
        assert gram.shape == (4, 4)
        assert gram.dtype == torch.float64
        assert gram.device.type == "cpu"
        assert torch.isfinite(gram).all()
        assert torch.allclose(gram, gram.T, atol=1e-12)
        eigvals = torch.linalg.eigvalsh(gram)
        assert float(eigvals.min().item()) >= -1e-9

        assert isinstance(entry["mean_routing_weight_sum"], float)
        assert entry["mean_routing_weight_sum"] > 0.0
        assert entry["num_tokens"] == 4 * 12
        assert int(entry["token_counts"].sum().item()) == 4 * 12 * 2

    # Feed directly into convert_moe_checkpoint(..., scoring="gld_reap").
    dst_dir = tmp_path / "olmoe_dense_gld_reap"
    manifest = convert_moe_checkpoint(
        src_dir,
        dst_dir,
        scoring="gld_reap",
        keep_k=2,
        layer_stats=loaded,
        dtype=torch.float32,
    )
    assert manifest["scoring"] == "gld_reap"
    assert len(manifest["layers"]) == 2
    for rec in manifest["layers"]:
        assert len(rec["selected_experts"]) == 2
        assert rec["down_proj_scale"] > 0.0

    dense = OlmoeForCausalLM.from_pretrained(str(dst_dir))
    with torch.no_grad():
        out = dense(input_ids=torch.randint(0, 64, (1, 6)))
    assert out.logits.shape == (1, 6, 64)
    assert torch.isfinite(out.logits).all()


def test_collect_moe_stats_legacy_modulelist_and_separate_3d_layouts() -> None:
    collect_mod = _load_collect_moe_stats_module()

    class _Expert(nn.Module):
        def __init__(self, hidden: int, inter: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _LegacyMoE(nn.Module):
        def __init__(self, hidden: int = 16, inter: int = 8, num_experts: int = 4) -> None:
            super().__init__()
            self.gate = nn.Linear(hidden, num_experts, bias=False)
            self.experts = nn.ModuleList([_Expert(hidden, inter) for _ in range(num_experts)])
            self.top_k = 2
            self.norm_topk_prob = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            logits = self.gate(x)
            probs = F.softmax(logits, dim=-1)
            w, idx = torch.topk(probs, k=self.top_k, dim=-1)
            w = w / w.sum(dim=-1, keepdim=True)
            out = torch.zeros_like(x)
            for k in range(self.top_k):
                for e in range(len(self.experts)):
                    m = (idx[..., k] == e).unsqueeze(-1).to(x.dtype)
                    out = out + m * w[..., k : k + 1] * self.experts[e](x)
            return out

    class _Separate3DExperts(nn.Module):
        def __init__(self, hidden: int = 16, inter: int = 8, num_experts: int = 4) -> None:
            super().__init__()
            self.num_experts = num_experts
            self.gate_proj = nn.Parameter(torch.randn(num_experts, inter, hidden) * 0.05)
            self.up_proj = nn.Parameter(torch.randn(num_experts, inter, hidden) * 0.05)
            self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.05)

    class _Separate3DMoE(nn.Module):
        def __init__(self, hidden: int = 16, inter: int = 8, num_experts: int = 4) -> None:
            super().__init__()
            self.gate = nn.Linear(hidden, num_experts, bias=False)
            self.experts = _Separate3DExperts(hidden, inter, num_experts)
            self.top_k = 2
            self.norm_topk_prob = True

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    class _TinyWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(
                num_experts=4, num_experts_per_tok=2, norm_topk_prob=True
            )
            self.embed = nn.Embedding(32, 16)
            layer0 = nn.Module()
            layer0.mlp = _LegacyMoE()
            layer1 = nn.Module()
            layer1.mlp = _Separate3DMoE()
            self.layers = nn.ModuleList([layer0, layer1])

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
            del use_cache
            h = self.embed(input_ids)
            for layer in self.layers:
                h = h + layer.mlp(h)
            return h

    torch.manual_seed(11)
    model = _TinyWrapper()
    batches = [torch.randint(0, 32, (2, 7)), torch.randint(0, 32, (1, 5))]
    stats = collect_mod.collect_moe_layer_stats(model, batches, token_chunk_size=4)
    assert set(stats.keys()) == {0, 1}
    for idx in (0, 1):
        assert stats[idx]["num_tokens"] == 19
        assert stats[idx]["gram_matrix"].shape == (4, 4)
        assert stats[idx]["mean_routing_weight_sum"] == pytest.approx(1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# 2. Helion Fused KL/JSD Losses + Pure-PyTorch Fallback + GPU-SKU Cache
# ---------------------------------------------------------------------------


def test_helion_losses_fallback_parity_and_gradients(tmp_path: Path) -> None:
    from trainlm.kernels.helion_losses import (
        HelionConfigCache,
        fused_chunked_kl_loss,
        fused_forward_kl,
        fused_jsd,
        fused_reverse_kl,
        get_gpu_sku_key,
        is_helion_available,
    )

    assert isinstance(is_helion_available(), bool)
    sku = get_gpu_sku_key()
    assert isinstance(sku, str) and len(sku) > 0

    # HelionConfigCache in-memory & disk persistence keyed by SKU.
    cache = HelionConfigCache(cache_dir=tmp_path / "helion_cache")
    key = cache.set("forward_kl", 151936, torch.bfloat16, {"tile_v": 4096}, gpu_sku="rtx_5090_sm120")
    assert "rtx_5090_sm120" in key
    assert key in cache
    assert len(cache) == 1
    reloaded = HelionConfigCache(cache_dir=tmp_path / "helion_cache")
    assert reloaded.get("forward_kl", 151936, torch.bfloat16, gpu_sku="rtx_5090_sm120") == {"tile_v": 4096}

    torch.manual_seed(42)
    b, t, v = 2, 6, 32
    s_logits = torch.randn(b, t, v, requires_grad=True)
    t_logits = torch.randn(b, t, v)
    mask = torch.ones(b, t)
    mask[0, -1] = 0.0
    mask[1, 0] = 0.0
    temp = 2.0
    beta = 1.5

    def _dense_ref(s: torch.Tensor, tgt: torch.Tensor, mode: str, alpha: float = 0.5) -> torch.Tensor:
        p_lp = F.log_softmax(tgt.float() / temp, dim=-1)
        q_lp = F.log_softmax(s.float() / temp, dim=-1)
        p = p_lp.exp()
        q = q_lp.exp()
        if mode == "forward_kl":
            tok = (p * (p_lp - q_lp)).sum(dim=-1)
        elif mode == "reverse_kl":
            tok = (q * (q_lp - p_lp)).sum(dim=-1)
        else:
            m = ((1.0 - alpha) * p + alpha * q).clamp(min=1e-8)
            m_lp = m.log()
            tok = (1.0 - alpha) * (p * (p_lp - m_lp)).sum(dim=-1) + alpha * (
                q * (q_lp - m_lp)
            ).sum(dim=-1)
        return (beta * (tok * mask).sum() / mask.sum()) * (temp ** 2)

    for mode, fn, kwargs in (
        ("forward_kl", fused_forward_kl, {}),
        ("reverse_kl", fused_reverse_kl, {}),
        ("jsd", fused_jsd, {"alpha": 0.5}),
        ("jsd", fused_jsd, {"alpha": 0.25}),
    ):
        alpha = kwargs.get("alpha", 0.5)
        s_ref = s_logits.detach().clone().requires_grad_(True)
        s_test = s_logits.detach().clone().requires_grad_(True)

        ref = _dense_ref(s_ref, t_logits, mode, alpha=alpha)
        got = fn(
            s_test,
            t_logits,
            mask=mask,
            chunk_size=3,
            temperature=temp,
            beta=beta,
            backend="auto",
            **kwargs,
        )
        assert torch.allclose(got, ref, atol=1e-5), f"{mode} alpha={alpha}: {got} vs {ref}"
        ref.backward()
        got.backward()
        assert s_test.grad is not None and s_ref.grad is not None
        assert torch.allclose(s_test.grad, s_ref.grad, atol=1e-5)

    # Hidden + weight projection path + reduction="none"
    h = 12
    s_hid = torch.randn(b, t, h, requires_grad=True)
    s_w = torch.randn(v, h, requires_grad=True)
    t_hid = torch.randn(b, t, h)
    t_w = torch.randn(v, h)
    per_tok = fused_chunked_kl_loss(
        s_hid,
        t_hid,
        kl_mode="jsd",
        student_weight=s_w,
        teacher_weight=t_w,
        mask=mask,
        chunk_size=4,
        reduction="none",
        backend="torch",
    )
    assert per_tok.shape == (b, t)
    assert per_tok[0, -1].item() == 0.0
    assert per_tok[1, 0].item() == 0.0
    per_tok.sum().backward()
    assert s_hid.grad is not None and torch.isfinite(s_hid.grad).all()
    assert s_w.grad is not None and torch.isfinite(s_w.grad).all()

    # Explicitly requesting backend="helion" without Helion/CUDA must raise RuntimeError.
    if not is_helion_available():
        with pytest.raises(RuntimeError, match="helion"):
            fused_forward_kl(s_logits.detach(), t_logits, backend="helion")


# ---------------------------------------------------------------------------
# 3. Opt-in torchao FP8 Precision Recipe Hook & Architecture Warnings
# ---------------------------------------------------------------------------


def test_precision_recipe_bf16_noop_warnings_and_mocked_torchao(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trainlm.distributed.precision import apply_precision_recipe

    class _ToyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 32)
            self.proj_good = nn.Linear(32, 64)
            self.proj_odd = nn.Linear(32, 10)  # not divisible by 16
            self.lm_head = nn.Linear(32, 32)

    model = _ToyModel()

    # Default bf16 is a clean no-op with zero warnings.
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        res = apply_precision_recipe(model, "bf16")
    assert res.applied is False
    assert res.recipe == "bf16"
    assert res.backend == "native"
    assert res.converted_modules == 0
    assert len(rec) == 0

    # SM 12.0 MXFP8 must warn and reject cleanly.
    with pytest.warns(UserWarning, match="MXFP8 is disabled on SM 12.0"):
        with pytest.raises(ValueError, match="MXFP8"):
            apply_precision_recipe(model, "mxfp8", device_capability=(12, 0))

    # Unknown recipe raises ValueError.
    with pytest.raises(ValueError, match="Unsupported precision recipe"):
        apply_precision_recipe(model, "int4_bogus")

    # Missing torchao raises RuntimeError (and emits Ada SM 8.9 warning before import).
    monkeypatch.setitem(sys.modules, "torchao", None)
    monkeypatch.setitem(sys.modules, "torchao.float8", None)
    with pytest.warns(UserWarning, match="Ada SM 8.9.*per-tensor only.*benchmark"):
        with pytest.raises(RuntimeError, match="torchao"):
            apply_precision_recipe(model, "fp8_tensorwise", device_capability=(8, 9))

    # Mock torchao.float8 to verify recipe mapping, filter exclusion, and SM 12.0 / Ada 8.9 warnings.
    recorded_calls: list[tuple[str, list[str]]] = []

    class _FakeFloat8Config:
        def __init__(self, name: str) -> None:
            self.recipe_name = name
            self.enable_fsdp_float8_all_gather = False

        @classmethod
        def from_recipe_name(cls, name: str) -> "_FakeFloat8Config":
            return cls(name)

    def _fake_convert(m: nn.Module, *, config=None, module_filter_fn=None):
        matched = [
            fqn for fqn, sub in m.named_modules() if module_filter_fn is None or module_filter_fn(sub, fqn)
        ]
        recorded_calls.append((config.recipe_name, matched))

    fake_pkg = types.ModuleType("torchao")
    fake_fp8 = types.ModuleType("torchao.float8")
    fake_fp8.Float8LinearConfig = _FakeFloat8Config  # type: ignore[attr-defined]
    fake_fp8.convert_to_float8_training = _fake_convert  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchao", fake_pkg)
    monkeypatch.setitem(sys.modules, "torchao.float8", fake_fp8)

    with pytest.warns(UserWarning, match="MXFP8 is disabled on SM 12.0"):
        res_sm120 = apply_precision_recipe(
            model,
            "fp8_rowwise_with_gw_hp",
            device_capability=(12, 0),
            enable_fsdp_float8_all_gather=True,
        )
    assert res_sm120.applied is True
    assert res_sm120.backend == "torchao.float8"
    assert res_sm120.converted_modules == 1
    assert recorded_calls[-1] == ("rowwise_with_gw_hp", ["proj_good"])

    with pytest.warns(UserWarning, match="Ada SM 8.9.*per-tensor only"):
        res_ada = apply_precision_recipe(model, "fp8_rowwise", device_capability=(8, 9))
    assert res_ada.applied is True
    assert recorded_calls[-1] == ("rowwise", ["proj_good"])


# ---------------------------------------------------------------------------
# 4. 2D (dp, tp) Parallelism Planner, CPU Activation Offload & VRAM Estimator
# ---------------------------------------------------------------------------


def test_parallel_2d_config_mesh_plan_tp_plan_and_cp_validator() -> None:
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, SequenceParallel
    from trainlm.distributed.parallel_2d import (
        Parallel2DConfig,
        build_2d_mesh_plan,
        build_tp_parallelize_plan,
        validate_context_parallel_config,
    )

    # Validation checks
    with pytest.raises(ValueError, match="sequence_parallel"):
        Parallel2DConfig(dp_size=2, tp_size=1, sequence_parallel=True)
    with pytest.raises(ValueError, match="loss_parallel"):
        Parallel2DConfig(dp_size=2, tp_size=1, loss_parallel=True)

    cfg_2d = Parallel2DConfig(dp_size=2, tp_size=2, sequence_parallel=True)
    plan_2d = build_2d_mesh_plan(4, cfg_2d)
    assert plan_2d.mesh_shape == (2, 2)
    assert plan_2d.mesh_dim_names == ("dp", "tp")

    with pytest.raises(ValueError, match="world_size"):
        build_2d_mesh_plan(2, cfg_2d)

    # Context parallelism stub & validator
    cp_off = validate_context_parallel_config(1)
    assert cp_off.enabled is False and cp_off.supported is True

    cp_ok = validate_context_parallel_config(2, seq_len=1024, num_kv_heads=8, tp_size=2)
    assert cp_ok.enabled is True and cp_ok.supported is False

    with pytest.raises(ValueError, match="divisible"):
        validate_context_parallel_config(2, seq_len=10)
    with pytest.raises(NotImplementedError):
        validate_context_parallel_config(2, seq_len=1024, strict=True)

    cfg_3d = Parallel2DConfig(dp_size=2, cp_size=2, tp_size=2)
    plan_3d = build_2d_mesh_plan(8, cfg_3d, seq_len=1024)
    assert plan_3d.mesh_shape == (2, 2, 2)
    assert plan_3d.mesh_dim_names == ("dp", "cp", "tp")

    # Structural TP parallelize plan on tiny HF-style decoder
    class _DecoderLayer(nn.Module):
        def __init__(self, h: int = 16, inter: int = 32) -> None:
            super().__init__()
            self.input_layernorm = nn.RMSNorm(h)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(h, h, bias=False)
            self.self_attn.k_proj = nn.Linear(h, h, bias=False)
            self.self_attn.v_proj = nn.Linear(h, h, bias=False)
            self.self_attn.o_proj = nn.Linear(h, h, bias=False)
            self.post_attention_layernorm = nn.RMSNorm(h)
            self.mlp = nn.Module()
            self.mlp.gate_proj = nn.Linear(h, inter, bias=False)
            self.mlp.up_proj = nn.Linear(h, inter, bias=False)
            self.mlp.down_proj = nn.Linear(inter, h, bias=False)

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_DecoderLayer(), _DecoderLayer()])
            self.model.norm = nn.RMSNorm(16)

    m = _TinyLM()
    tp_plan = build_tp_parallelize_plan(m, sequence_parallel=False)
    assert isinstance(tp_plan["model.layers.0.self_attn.q_proj"], ColwiseParallel)
    assert isinstance(tp_plan["model.layers.0.self_attn.o_proj"], RowwiseParallel)
    assert isinstance(tp_plan["model.layers.1.mlp.gate_proj"], ColwiseParallel)
    assert isinstance(tp_plan["model.layers.1.mlp.down_proj"], RowwiseParallel)
    assert "model.layers.0.input_layernorm" not in tp_plan

    sp_plan = build_tp_parallelize_plan(m, sequence_parallel=True)
    assert isinstance(sp_plan["model.layers.0.input_layernorm"], SequenceParallel)
    assert isinstance(sp_plan["model.layers.1.post_attention_layernorm"], SequenceParallel)
    assert isinstance(sp_plan["model.norm"], SequenceParallel)


def test_cpu_activation_offload_forward_backward_exact_parity() -> None:
    from trainlm.distributed.parallel_2d import cpu_activation_offload

    torch.manual_seed(123)
    ref_net = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 8))
    off_net = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 8))
    off_net.load_state_dict(ref_net.state_dict())

    x_ref = torch.randn(4, 16, requires_grad=True)
    x_off = x_ref.detach().clone().requires_grad_(True)

    y_ref = ref_net(x_ref)
    y_ref.pow(2).mean().backward()

    stats: dict[str, int] = {}
    with cpu_activation_offload(enabled=True, pin_memory=False, stats=stats):
        y_off = off_net(x_off)
    y_off.pow(2).mean().backward()

    assert stats["packed"] > 0
    assert torch.allclose(y_off, y_ref, atol=1e-6)
    assert x_off.grad is not None and x_ref.grad is not None
    assert torch.allclose(x_off.grad, x_ref.grad, atol=1e-6)
    for p_ref, p_off in zip(ref_net.parameters(), off_net.parameters()):
        assert p_off.grad is not None and p_ref.grad is not None
        assert torch.allclose(p_off.grad, p_ref.grad, atol=1e-6)

    # Disabled offload is a strict no-op (zero hook invocations).
    disabled_stats: dict[str, int] = {}
    with cpu_activation_offload(enabled=False, stats=disabled_stats):
        _ = off_net(x_off.detach())
    assert disabled_stats["packed"] == 0


def test_vram_estimator_hardware_profiles_and_olmoe_l40s() -> None:
    from trainlm.distributed.parallel_2d import (
        HARDWARE_PROFILES,
        Parallel2DConfig,
        estimate_training_vram_gb,
    )

    assert set(HARDWARE_PROFILES.keys()) == {
        "1x_l40s",
        "4x_l40s",
        "2x_rtx_pro_6000_we",
        "2x_rtx_5090",
    }

    # OLMoE-1B-7B dense student (16L, H=2048, I=8192, V=50304) + frozen 6.9B BF16 teacher on 1x L40S (48 GB).
    olmoe_l40s = estimate_training_vram_gb(
        num_layers=16,
        hidden_size=2048,
        intermediate_size=8192,
        vocab_size=50304,
        num_attention_heads=16,
        num_key_value_heads=16,
        head_dim=128,
        batch_size=1,
        seq_len=2048,
        hardware_profile="1x_l40s",
        optimizer="hybrid_muon_adamw",
        grad_checkpointing=True,
        teacher_params=6_900_000_000,
        teacher_bytes_per_param=2.0,
    )
    assert olmoe_l40s.hardware_vram_gb == 48.0
    assert olmoe_l40s.total_per_gpu_gb < 48.0
    assert olmoe_l40s.fits_hardware is True
    assert olmoe_l40s.teacher_gb > 12.0

    # HybridMuonAdamW must use less optimizer memory than full AdamW.
    olmoe_adamw = estimate_training_vram_gb(
        num_layers=16,
        hidden_size=2048,
        intermediate_size=8192,
        vocab_size=50304,
        hardware_profile="1x_l40s",
        optimizer="adamw",
        teacher_params=6_900_000_000,
    )
    assert olmoe_l40s.optimizer_states_gb < olmoe_adamw.optimizer_states_gb

    # Sharding across 4x L40S (dp=2, tp=2) reduces per-GPU weights and optimizer states.
    olmoe_4x = estimate_training_vram_gb(
        num_layers=16,
        hidden_size=2048,
        intermediate_size=8192,
        vocab_size=50304,
        hardware_profile="4x_l40s",
        parallel_config=Parallel2DConfig(dp_size=2, tp_size=2, sequence_parallel=True),
    )
    assert olmoe_4x.weights_gb < olmoe_l40s.weights_gb * 0.3
    assert olmoe_4x.fits_hardware is True

    # Activation offload reduces GPU activation footprint.
    no_offload = estimate_training_vram_gb(
        num_layers=24,
        hidden_size=2048,
        intermediate_size=8192,
        vocab_size=151936,
        batch_size=2,
        seq_len=4096,
        hardware_profile="2x_rtx_pro_6000_we",
        activation_offload=False,
    )
    with_offload = estimate_training_vram_gb(
        num_layers=24,
        hidden_size=2048,
        intermediate_size=8192,
        vocab_size=151936,
        batch_size=2,
        seq_len=4096,
        hardware_profile="2x_rtx_pro_6000_we",
        activation_offload=True,
    )
    assert with_offload.activations_gb < no_offload.activations_gb

    # 2x RTX 5090 profile check (32 GB per GPU)
    rtx5090 = estimate_training_vram_gb(
        num_layers=16,
        hidden_size=2048,
        intermediate_size=8192,
        vocab_size=50304,
        hardware_profile="2x_rtx_5090",
        parallel_config=Parallel2DConfig(dp_size=2, tp_size=1),
    )
    assert rtx5090.hardware_vram_gb == 32.0
    assert rtx5090.fits_hardware is True


# ---------------------------------------------------------------------------
# 5. HybridMuonAdamW 2D (dp, tp) DTensor Mesh Support
# ---------------------------------------------------------------------------


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _worker_2d_dtensor_muon(rank: int, world_size: int, port: int, init_weights, grads, out_path: str) -> None:
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard, distribute_tensor
    from trainlm.optimization.optimizers import HybridMuonAdamW

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        mesh_2d = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "tp"))
        placements = (Shard(0), Shard(1))
        params = []
        for w, g in zip(init_weights, grads):
            p_dt = nn.Parameter(distribute_tensor(w.clone(), mesh_2d, placements))
            p_dt.grad = distribute_tensor(g.clone(), mesh_2d, placements)
            params.append(p_dt)

        opt = HybridMuonAdamW(
            [{"params": params, "use_muon": True, "lr": 1e-2, "weight_decay": 0.01, "ns_dtype": "float32"}]
        )
        opt.step()

        updated_full = [p.full_tensor().detach().cpu().clone() for p in params]
        if rank == 0:
            torch.save(updated_full, out_path)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_hybrid_muon_2d_dtensor_mesh_matches_single_rank_reference(tmp_path: Path) -> None:
    import torch.multiprocessing as mp
    from trainlm.optimization.optimizers import HybridMuonAdamW

    torch.manual_seed(99)
    # 4 matrices so every (dp, tp) rank in the 2x2 mesh owns 1 matrix for Newton-Schulz!
    init_weights = [torch.randn(8, 8, dtype=torch.float32) for _ in range(4)]
    grads = [torch.randn(8, 8, dtype=torch.float32) for _ in range(4)]

    # Single-rank dense reference
    ref_params = [nn.Parameter(w.clone()) for w in init_weights]
    for p, g in zip(ref_params, grads):
        p.grad = g.clone()
    ref_opt = HybridMuonAdamW(
        [{"params": ref_params, "use_muon": True, "lr": 1e-2, "weight_decay": 0.01, "ns_dtype": "float32"}]
    )
    ref_opt.step()

    out_path = str(tmp_path / "muon_2d_out.pt")
    port = _find_free_port()
    mp.spawn(
        _worker_2d_dtensor_muon,
        args=(4, port, init_weights, grads, out_path),
        nprocs=4,
        join=True,
    )
    dist_updated = torch.load(out_path, map_location="cpu", weights_only=True)
    assert len(dist_updated) == 4
    for p_ref, p_dist in zip(ref_params, dist_updated):
        assert torch.allclose(p_dist, p_ref.detach(), atol=1e-5)


# ---------------------------------------------------------------------------
# 6. uint16 -> uint32 Packed-Bin Safety (Qwen3-Coder 151,936 vocab)
# ---------------------------------------------------------------------------


def test_packed_bin_uint32_qwen3_vocab_and_uint16_overflow_guards(tmp_path: Path) -> None:
    from trainlm.data.manifest import PackedBinaryShardManifest
    from trainlm.data.public import (
        PackedBinDataset,
        _inspect_legacy_uint16_bin,
        _inspect_raw_packed_bin,
    )
    from trainlm.data.writer import select_packed_token_dtype, write_packed_binary_shard

    # select_packed_token_dtype boundary checks
    assert select_packed_token_dtype(65_536, token_dtype="auto") == "uint16"
    assert select_packed_token_dtype(65_536, max_token_id=65_535, token_dtype="auto") == "uint16"
    assert select_packed_token_dtype(65_537, token_dtype="auto") == "uint32"
    assert select_packed_token_dtype(151_936, max_token_id=151_935, token_dtype="auto") == "uint32"
    assert select_packed_token_dtype(32_000, max_token_id=65_536, token_dtype="auto") == "uint32"

    with pytest.raises(ValueError, match="uint16"):
        select_packed_token_dtype(151_936, token_dtype="uint16")
    with pytest.raises(ValueError, match="uint16"):
        select_packed_token_dtype(65_536, max_token_id=65_536, token_dtype="uint16")

    # Round-trip token ID 151,935 (Qwen3-Coder vocab 151,936) under token_dtype="auto" -> uint32
    qwen_dir = tmp_path / "qwen_auto"
    tokens = [0, 42, 65_535, 65_536, 151_935, 7]
    manifest_path = write_packed_binary_shard(
        [tokens],
        qwen_dir,
        shard_id="qwen3-00000",
        vocab_size=151_936,
        token_dtype="auto",
    )
    manifest_json = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_json["token_dtype"] == "uint32"
    assert manifest_json["token_id_max"] == 151_935
    assert manifest_json["file_size_bytes"] == len(tokens) * 4

    ds = PackedBinDataset.from_directory(qwen_dir, sequence_length=len(tokens), split="validation")
    try:
        rows = list(ds)
        assert len(rows) == 1
        assert rows[0]["input_ids"].tolist() == tokens
    finally:
        ds.close()

    # Attempting to pack vocab_size=151,936 into uint16 raises ValueError
    with pytest.raises(ValueError, match="uint16"):
        write_packed_binary_shard(
            [tokens],
            tmp_path / "qwen_bad",
            shard_id="bad-u16",
            vocab_size=151_936,
            token_dtype="uint16",
        )

    # Compact uint16 write & read-back works for vocab_size <= 65,536
    u16_dir = tmp_path / "compact_u16"
    u16_tokens = [0, 12, 32_000, 65_535]
    u16_manifest_path = write_packed_binary_shard(
        [u16_tokens],
        u16_dir,
        shard_id="u16-00000",
        vocab_size=65_536,
        token_dtype="auto",
    )
    u16_manifest = json.loads(u16_manifest_path.read_text(encoding="utf-8"))
    assert u16_manifest["token_dtype"] == "uint16"
    assert u16_manifest["file_size_bytes"] == len(u16_tokens) * 2

    # Manifest __post_init__ rejects uint16 with token_id_max > 65,535
    with pytest.raises(ValueError, match="uint16"):
        PackedBinaryShardManifest(
            schema_version=1,
            shard_id="overflow",
            data_path="overflow.bin",
            compatibility_profile="explicit_v1",
            header_bytes=0,
            token_dtype="uint16",
            byte_order="little",
            token_count=2,
            token_id_min=0,
            token_id_max=151_935,
            vocab_size=151_936,
            file_size_bytes=4,
            sha256="0" * 64,
        )

    # _inspect_raw_packed_bin auto-selects uint32 for vocab_size=151,936 and uint16 for legacy vocab
    raw_u32 = tmp_path / "raw_qwen.bin"
    raw_u32.write_bytes(struct.pack("<" + "I" * len(tokens), *tokens))
    m32, v32 = _inspect_raw_packed_bin(
        raw_u32,
        shard_id="raw_qwen",
        data_path="raw_qwen.bin",
        header_bytes=0,
        vocab_size=151_936,
        token_dtype="auto",
    )
    assert m32.token_dtype == "uint32"
    assert m32.token_id_max == 151_935
    assert v32.token_count == len(tokens)

    with pytest.raises(ValueError, match="uint16"):
        _inspect_raw_packed_bin(
            raw_u32,
            shard_id="raw_qwen",
            data_path="raw_qwen.bin",
            header_bytes=0,
            vocab_size=151_936,
            token_dtype="uint16",
        )

    # Legacy uint16 backward compatibility via _inspect_legacy_uint16_bin
    raw_u16 = tmp_path / "legacy_u16.bin"
    raw_u16.write_bytes(b"\x00" * 1024 + struct.pack("<4H", 1, 200, 32_000, 32_010))
    m16, v16 = _inspect_legacy_uint16_bin(
        raw_u16,
        shard_id="legacy_u16",
        data_path="legacy_u16.bin",
        header_bytes=1024,
        vocab_size=32_011,
    )
    assert m16.compatibility_profile == "legacy_1024_uint16"
    assert m16.token_dtype == "uint16"
    assert v16.token_id_max == 32_010


def test_collect_moe_stats_cli_into_convert_moe_to_dense_cli_and_router_logits_false(tmp_path: Path) -> None:
    pytest.importorskip("safetensors")
    transformers = pytest.importorskip("transformers")
    OlmoeConfig = getattr(transformers, "OlmoeConfig", None)
    OlmoeForCausalLM = getattr(transformers, "OlmoeForCausalLM", None)
    if OlmoeConfig is None or OlmoeForCausalLM is None:
        pytest.skip("Installed transformers lacks Olmoe classes.")

    collect_mod = _load_collect_moe_stats_module()
    conv_path = Path(__file__).resolve().parents[2] / "scripts" / "qna" / "convert_moe_to_dense.py"
    conv_spec = importlib.util.spec_from_file_location("convert_moe_to_dense_cli", conv_path)
    assert conv_spec is not None and conv_spec.loader is not None
    convert_mod = importlib.util.module_from_spec(conv_spec)
    conv_spec.loader.exec_module(convert_mod)

    torch.manual_seed(19)
    src_cfg = OlmoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        output_router_logits=True,
        max_position_embeddings=64,
        eos_token_id=2,
    )
    src_dir = tmp_path / "olmoe_cli_src"
    OlmoeForCausalLM(src_cfg).save_pretrained(src_dir, safe_serialization=True)

    calib_jsonl = tmp_path / "calib.jsonl"
    calib_jsonl.write_text(
        "\n".join(json.dumps({"input_ids": [1, 2, 3, 4, 5, 6, 7, 8]}) for _ in range(3)) + "\n",
        encoding="utf-8",
    )
    stats_pt = tmp_path / "stats.pt"
    assert (
        collect_mod.main(
            [
                "--model",
                str(src_dir),
                "--calib-jsonl",
                str(calib_jsonl),
                "--output",
                str(stats_pt),
                "--max-samples",
                "3",
                "--seq-len",
                "8",
                "--token-chunk-size",
                "4",
                "--dtype",
                "float32",
                "--device",
                "cpu",
            ]
        )
        == 0
    )

    dst_dir = tmp_path / "olmoe_cli_dst"
    assert (
        convert_mod.main(
            [
                "--model",
                str(src_dir),
                "--output-dir",
                str(dst_dir),
                "--scoring",
                "gld_reap",
                "--top-k-keep",
                "2",
                "--layer-stats-pt",
                str(stats_pt),
                "--dtype",
                "fp32",
            ]
        )
        == 0
    )
    dense = OlmoeForCausalLM.from_pretrained(str(dst_dir))
    assert dense.config.num_experts == 1
    assert dense.config.num_experts_per_tok == 1
    assert dense.config.output_router_logits is False


def test_quantized_training_blocks_mxfp8_on_sm120(monkeypatch) -> None:
    from trainlm.optimization.quantized_training import apply_quantized_training

    model = nn.Sequential(nn.Linear(64, 64, bias=False))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (12, 0))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="SM 12.0"):
            apply_quantized_training(model, mode="fp8", fp8_recipe="mxfp8")
    assert any("SM 12.0" in str(w.message) for w in caught)

