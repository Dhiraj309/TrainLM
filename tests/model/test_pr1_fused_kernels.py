from __future__ import annotations

from array import array
from pathlib import Path
import warnings

import pytest
import torch
import torch.nn.functional as F

from trainlm.config import TrainLMConfig
from trainlm.data.manifest import DocumentIndex, infer_document_count_from_offsets
from trainlm.model.trainlm import TrainLMForCausalLM
from trainlm.model.trainlm import attention as attention_mod
from trainlm.model.trainlm import fused_ops
from trainlm.model.trainlm.rotary import TrainLMRotaryEmbedding
from trainlm.optimization.optimizers import partition_muon_adamw_parameters
from trainlm.tasks import chunked_loss


def test_state_dict_keys_and_muon_param_groups_preserved() -> None:
    cfg = TrainLMConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=256,
        max_position_embeddings=128,
        use_qk_norm=True,
        use_value_residual=True,
        use_attn_output_gate=True,
        deep_init_scale=True,
    )
    model = TrainLMForCausalLM(cfg)
    keys = set(model.state_dict().keys())

    # Exact existing parameter names preserved (no merged gate_up or renamed norms).
    assert "model.layers.0.mlp.gate_proj.weight" in keys
    assert "model.layers.0.mlp.up_proj.weight" in keys
    assert "model.layers.0.mlp.down_proj.weight" in keys
    assert "model.layers.0.input_layernorm.weight" in keys
    assert "model.layers.0.post_attention_layernorm.weight" in keys
    assert "model.layers.0.self_attn.q_norm.weight" in keys
    assert "model.layers.0.self_attn.k_norm.weight" in keys
    assert "model.norm.weight" in keys

    muon_params, adamw_params = partition_muon_adamw_parameters(model.named_parameters())
    assert len(muon_params) > 0
    assert len(adamw_params) > 0
    # 2 layers * (q, k, v, o, o_gate, gate, up, down) = 16 2D hidden matrices -> Muon
    assert len(muon_params) == 16


def test_rope_cache_reuses_buffers_and_matches_reference() -> None:
    cfg = TrainLMConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=256,
        max_position_embeddings=64,
        rope_theta=100000.0,
    )
    rope = TrainLMRotaryEmbedding(cfg)
    x = torch.randn(2, 2, 16, 64, dtype=torch.float32)
    pos = torch.arange(16).unsqueeze(0).expand(2, 16)

    cos1, sin1 = rope(x, pos)
    cached_cos_ptr = rope._cos_cached.data_ptr()
    cos2, sin2 = rope(x, pos)
    assert rope._cos_cached.data_ptr() == cached_cos_ptr
    assert torch.equal(cos1, cos2)
    assert torch.equal(sin1, sin2)

    # Exact reference math check.
    inv_freq = 1.0 / (100000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
    freqs = torch.matmul(inv_freq.unsqueeze(0).unsqueeze(-1), pos.float().unsqueeze(1)).transpose(1, 2)
    emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)
    assert torch.allclose(cos1, emb.cos(), atol=1e-6)
    assert torch.allclose(sin1, emb.sin(), atol=1e-6)

    # Grows cache cleanly when seq_len exceeds max_position_embeddings.
    pos_long = torch.arange(96).unsqueeze(0).expand(2, 96)
    cos_long, sin_long = rope(x, pos_long)
    assert cos_long.shape == (2, 1, 96, 64)
    assert sin_long.shape == (2, 1, 96, 64)
    assert rope._cached_seq_len >= 96


def test_functional_liger_dispatch_and_pytorch_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. RMSNorm dispatch & fallback
    norm = fused_ops.TrainLMRMSNorm(16, eps=1e-5)
    x = torch.randn(2, 8, 16, requires_grad=True)
    ref = F.rms_norm(x, (16,), norm.weight, 1e-5)
    out = norm(x)
    assert torch.allclose(out, ref, atol=1e-6)

    calls: dict[str, int] = {"rms": 0, "silu": 0, "rope": 0}

    class FakeLigerRMSNorm:
        @staticmethod
        def apply(inp, weight, eps):
            calls["rms"] += 1
            return F.rms_norm(inp, (inp.shape[-1],), weight, eps)

    class FakeLigerSiLUMul:
        @staticmethod
        def apply(gate, up):
            calls["silu"] += 1
            return F.silu(gate) * up

    def fake_liger_rope(q, k, cos, sin):
        calls["rope"] += 1
        cos4 = cos.unsqueeze(1)
        sin4 = sin.unsqueeze(1)
        return (
            q * cos4 + attention_mod._rotate_half(q) * sin4,
            k * cos4 + attention_mod._rotate_half(k) * sin4,
        )

    monkeypatch.setattr(fused_ops, "resolve_liger_rms_norm_fn", lambda: FakeLigerRMSNorm)
    monkeypatch.setattr(fused_ops, "resolve_liger_silu_mul_fn", lambda: FakeLigerSiLUMul)
    monkeypatch.setattr(attention_mod, "resolve_liger_rotary_pos_emb", lambda: fake_liger_rope)

    # Simulate CUDA tensor device.type == "cuda" via lightweight wrapper check?
    # On CPU, fallback runs; verify fallback parity:
    gate = torch.randn(2, 8, 32)
    up = torch.randn(2, 8, 32)
    assert torch.allclose(fused_ops.apply_fused_silu_mul(gate, up), F.silu(gate) * up)
    assert calls["rms"] == 0 and calls["silu"] == 0 and calls["rope"] == 0

    # Verify _apply_rotary_pos_emb skips liger_rotary_pos_emb when _is_torch_compiling() is True
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 1, 4, 8)
    cos = torch.ones(1, 1, 4, 8)
    sin = torch.zeros(1, 1, 4, 8)
    monkeypatch.setattr(attention_mod, "_is_torch_compiling", lambda: True)
    q_out, k_out = attention_mod._apply_rotary_pos_emb(q, k, cos, sin)
    assert torch.allclose(q_out, q)
    assert torch.allclose(k_out, k)
    assert calls["rope"] == 0


def test_liger_flce_z_loss_parity_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    hidden = torch.randn(2, 16, 32, dtype=torch.float32, requires_grad=True)
    weight = torch.randn(64, 32, dtype=torch.float32, requires_grad=True)
    labels = torch.randint(0, 64, (2, 16), dtype=torch.long)
    labels[0, :3] = -100

    ref_loss, ref_z = chunked_loss.chunked_linear_causal_cross_entropy(
        hidden,
        weight,
        labels,
        chunk_size=8,
        z_loss_weight=1e-4,
    )
    assert ref_z is not None

    class FakeLigerFLCE:
        def __init__(self, *, ignore_index=-100, lse_square_scale=0.0, reduction="mean", softcap=None):
            self.ignore_index = ignore_index
            self.lse_square_scale = lse_square_scale
            self.reduction = reduction
            self.softcap = softcap

        def __call__(self, lin_weight, _input, target):
            logits = F.linear(_input, lin_weight)
            if self.softcap is not None:
                logits = self.softcap * torch.tanh(logits / self.softcap)
            ce = F.cross_entropy(logits, target, ignore_index=self.ignore_index, reduction=self.reduction)
            if self.lse_square_scale > 0.0:
                active = target.ne(self.ignore_index)
                z = torch.where(active, torch.logsumexp(logits, dim=-1).square(), 0.0).sum() / active.sum().clamp(min=1)
                return ce + self.lse_square_scale * z
            return ce

    monkeypatch.setattr(chunked_loss, "_resolve_liger_flce_class", lambda: FakeLigerFLCE)
    flce = chunked_loss._build_liger_flce_loss(ignore_index=-100, z_loss=1e-4, logit_soft_cap=None)
    assert flce is not None
    shifted_h = hidden[..., :-1, :].reshape(-1, 32)
    shifted_l = labels[..., 1:].reshape(-1)
    liger_loss = flce(weight, shifted_h, shifted_l)
    assert torch.allclose(liger_loss, ref_loss, atol=1e-5)

    autocast_states: list[bool] = []

    def _capture_autocast(w, h, tgt):
        is_enabled = (
            torch.is_autocast_cpu_enabled()
            if h.device.type == "cpu" and hasattr(torch, "is_autocast_cpu_enabled")
            else torch.is_autocast_enabled()
        )
        autocast_states.append(bool(is_enabled))
        return flce(w, h, tgt)

    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_ac = chunked_loss._call_liger_flce(_capture_autocast, weight, shifted_h, shifted_l)
    assert autocast_states == [False]
    assert torch.allclose(out_ac, ref_loss, atol=1e-5)

    # Fallback when Liger lacks lse_square_scale for z_loss > 0
    class LegacyLigerFLCE:
        def __init__(self, *, ignore_index=-100, reduction="mean"):
            pass

    monkeypatch.setattr(chunked_loss, "_resolve_liger_flce_class", lambda: LegacyLigerFLCE)
    assert chunked_loss._build_liger_flce_loss(ignore_index=-100, z_loss=1e-4, logit_soft_cap=None) is None
    # Fallback when logit_soft_cap is requested without softcap arg
    assert chunked_loss._build_liger_flce_loss(ignore_index=-100, z_loss=0.0, logit_soft_cap=30.0) is None


def test_no_use_return_dict_deprecation_warning() -> None:
    cfg = TrainLMConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=128,
        max_position_embeddings=32,
    )
    model = TrainLMForCausalLM(cfg)
    input_ids = torch.randint(0, 128, (1, 8))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = model(input_ids=input_ids)
    assert out.logits.shape == (1, 8, 128)
    assert not any("use_return_dict" in str(w.message) for w in caught)


def test_document_count_manifest_fallback(tmp_path: Path) -> None:
    # DocumentIndex.from_dict infers document_count when omitted
    idx = DocumentIndex.from_dict(
        {
            "storage": "uint64_offsets",
            "path": "stage1_00190.documents.u64",
            "sha256": "0" * 64,
            "size_bytes": 40,
        }
    )
    assert idx.document_count == 4

    doc_file = tmp_path / "stage1_00190.documents.u64"
    arr = array("Q", [0, 10, 25, 40, 100])
    doc_file.write_bytes(arr.tobytes())
    assert infer_document_count_from_offsets(doc_file) == 4


def test_no_lru_cache_and_opt_in_liger_default() -> None:
    src_dir = Path(__file__).resolve().parents[2] / "src" / "trainlm"
    fused_src = (src_dir / "model" / "trainlm" / "fused_ops.py").read_text(encoding="utf-8")
    chunked_src = (src_dir / "tasks" / "chunked_loss.py").read_text(encoding="utf-8")
    assert "@lru_cache" not in fused_src
    assert "@lru_cache" not in chunked_src
    assert fused_ops.is_liger_kernels_enabled() is False


def test_rtx_5090_mfu_lookup_and_calculation() -> None:
    from trainlm.benchmark.mfu import calculate_mfu
    from trainlm.training.performance import _resolve_hardware_peak

    peak_bf16, _ = _resolve_hardware_peak(
        device_type="cuda",
        device_name="NVIDIA GeForce RTX 5090",
        precision="bf16",
    )
    assert peak_bf16 == 209_500_000_000_000.0
    peak_fp8, _ = _resolve_hardware_peak(
        device_type="cuda",
        device_name="NVIDIA GeForce RTX 5090",
        precision="fp8",
    )
    assert peak_fp8 == 419_000_000_000_000.0

    mfu = calculate_mfu(
        tokens_per_second=103_300.0,
        flops_per_token=1.247e9,
        peak_flops_per_device=peak_bf16,
        device_count=1,
    )
    assert mfu == pytest.approx(0.615, abs=0.005)


def test_selective_op_and_selective_layer_checkpointing_cpu() -> None:
    from trainlm.model.trainlm.modeling_trainlm import (
        _build_selective_op_save_set,
        configure_activation_checkpointing,
    )

    save_ops = _build_selective_op_save_set()
    assert len(save_ops) > 0

    cfg = TrainLMConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=128,
        max_position_embeddings=32,
    )
    model_ref = TrainLMForCausalLM(cfg)
    model_ref.train()
    input_ids = torch.randint(0, 128, (2, 16))
    labels = input_ids.clone()
    loss_ref = model_ref(input_ids=input_ids, labels=labels).loss
    loss_ref.backward()

    model_op = TrainLMForCausalLM(cfg)
    model_op.load_state_dict(model_ref.state_dict())
    model_op.train()
    configure_activation_checkpointing(model_op, mode="selective_op")
    assert model_op.model.layers[0].gradient_checkpointing is True
    loss_op = model_op(input_ids=input_ids, labels=labels).loss
    loss_op.backward()
    assert torch.allclose(loss_op, loss_ref, atol=1e-5)

    model_layer = TrainLMForCausalLM(cfg)
    model_layer.load_state_dict(model_ref.state_dict())
    model_layer.train()
    configure_activation_checkpointing(model_layer, mode="selective_layer", every_n_layers=2)
    assert [layer.gradient_checkpointing for layer in model_layer.model.layers] == [True, False, True, False]
    loss_layer = model_layer(input_ids=input_ids, labels=labels).loss
    loss_layer.backward()
    assert torch.allclose(loss_layer, loss_ref, atol=1e-5)


def test_varlen_cu_seqlens_static_no_item(monkeypatch: pytest.MonkeyPatch) -> None:
    def _forbid_item(self, *args, **kwargs):
        raise AssertionError("Unexpected Tensor.item() host sync in compute_segment_cu_seqlens_static")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    segment_ids = torch.tensor([[0, 0, 1, 1, 1, 2], [0, 1, 1, 2, 2, 2]], dtype=torch.int32)
    cu_seqlens, max_seqlen = attention_mod.compute_segment_cu_seqlens_static(segment_ids)
    assert max_seqlen == 6
    assert cu_seqlens.dtype == torch.int32
    assert cu_seqlens.tolist() == [0, 2, 5, 6, 7, 9, 12]


def test_train_stage_pr_a_cli_flags() -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "qna" / "train_stage.py"
    spec = importlib.util.spec_from_file_location("train_stage_cli_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.parse_args(
        [
            "--stage",
            "stage1",
            "--arch",
            "trainlm_small_165m",
            "--use-liger-kernels",
            "--loss-implementation",
            "chunked_linear",
            "--activation-checkpointing",
            "selective_op",
            "--checkpoint-every-n-layers",
            "2",
            "--attn-impl",
            "varlen",
            "--compile-mode",
            "regional",
        ]
    )
    assert args.use_liger_kernels is True
    assert args.loss_implementation == "chunked_linear"
    assert args.activation_checkpointing == "selective_op"
    assert args.checkpoint_every_n_layers == 2
    assert args.attn_impl == "varlen"
    assert args.compile_mode == "regional"


def test_torch_varlen_dispatch_signature_without_is_causal(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = TrainLMConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_position_embeddings=32,
        attn_impl="varlen",
    )
    attn = attention_mod.TrainLMAttention(cfg, is_first_layer=True)
    captured: dict[str, Any] = {}

    def _fake_varlen_attn(
        query,
        key,
        value,
        cu_seq_q,
        cu_seq_k,
        max_q,
        max_k,
        window_size=(-1, -1),
    ):
        captured["q_shape"] = tuple(query.shape)
        captured["k_shape"] = tuple(key.shape)
        captured["v_shape"] = tuple(value.shape)
        captured["max_q"] = max_q
        captured["max_k"] = max_k
        captured["window_size"] = window_size
        return torch.zeros_like(query)

    monkeypatch.setattr(attention_mod, "_resolve_torch_varlen_attn", lambda: _fake_varlen_attn)
    monkeypatch.setattr(attention_mod, "_is_cuda_device", lambda _t: True)

    hidden = torch.randn(2, 6, 64)
    pos = torch.arange(6).unsqueeze(0).expand(2, 6)
    segment_ids = torch.tensor([[0, 0, 1, 1, 1, 2], [0, 1, 1, 2, 2, 2]], dtype=torch.int32)
    doc_mask = attention_mod.build_gpu_doc_mask(segment_ids, head_dim=16, attn_impl="varlen")
    out = attn(hidden, pos, gpu_doc_mask=doc_mask)
    assert out.shape == (2, 6, 64)
    assert captured["q_shape"] == (12, 4, 16)
    assert captured["k_shape"] == (12, 2, 16)
    assert captured["v_shape"] == (12, 2, 16)
    assert captured["max_q"] == 6
    assert captured["max_k"] == 6
    assert captured["window_size"] == (-1, 0)


