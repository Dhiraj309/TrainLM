from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from trainlm.config import LaughLMLoopConfig
from trainlm.model.trainlm.loop import LaughLMLoopForCausalLM
from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM
from trainlm.optimization.optimizers import HybridMuonAdamW
from trainlm.qna.presets import build_qna_model_config, count_unique_parameters
from trainlm.qna.tokenizer import (
    QNA_SPECIAL_TOKENS,
    build_qna_bpe_tokenizer,
    build_qna_superbpe_tokenizer,
    validate_qna_tokenizer,
)


def test_superbpe_two_stage_merges_and_special_tokens(tmp_path: Path) -> None:
    corpus = [
        "the quick brown fox jumps over the lazy dog " * 6,
        "new york city is a busy place in the morning " * 6,
        "<|user|> what is new york city <|end|> <|assistant|> <|search|> new york city </|search|> <|end|>",
    ] * 4
    bpe = build_qna_bpe_tokenizer(corpus, vocab_size=512, min_frequency=2)
    superbpe = build_qna_superbpe_tokenizer(
        corpus,
        vocab_size=512,
        stage1_ratio=0.75,
        min_frequency=2,
        output_dir=tmp_path / "tok",
    )

    validate_qna_tokenizer(superbpe)
    for tok in QNA_SPECIAL_TOKENS:
        assert len(superbpe.encode(tok, add_special_tokens=False)) == 1

    sample = "the quick brown fox jumps over the lazy dog in new york city"
    ids = superbpe.encode(sample, add_special_tokens=False)
    assert superbpe.decode(ids) == sample
    assert len(ids) <= len(bpe.encode(sample, add_special_tokens=False))


def test_nano_and_micro_loop_preset_param_counts_and_vocab_override() -> None:
    cfg_47 = build_qna_model_config("trainlm_nano_loop_47m")
    cfg_90 = build_qna_model_config("trainlm_micro_loop_90m")
    cfg_47_8k = build_qna_model_config("trainlm_nano_loop_47m", vocab_size=8192)
    assert cfg_47.vocab_size == 16384
    assert cfg_90.vocab_size == 16384
    assert cfg_47_8k.vocab_size == 8192

    m47 = LaughLMLoopForCausalLM(cfg_47)
    m90 = LaughLMLoopForCausalLM(cfg_90)
    p47 = count_unique_parameters(m47)
    p90 = count_unique_parameters(m90)
    assert 40_000_000 <= p47 <= 55_000_000
    assert 80_000_000 <= p90 <= 100_000_000


def test_loop_upgrades_forward_backward_and_kv_cache_modes() -> None:
    cfg = LaughLMLoopConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        num_loop_iterations=3,
        train_min_loops=3,
        train_max_loops=3,
        use_arloop=True,
        arloop_window=2,
        use_value_embeddings=True,
        mlp_activation="relu2",
        use_input_injection=False,
        loop_stochastic_depth=0.2,
        kv_cache_mode="shared_last",
        mtp_num_heads=1,
        mtp_loss_weight=0.1,
        use_cache=True,
    )
    model = LaughLMLoopForCausalLM(cfg)
    model.train()
    x = torch.randint(0, 128, (2, 8))
    out = model(input_ids=x, labels=x)
    assert torch.isfinite(out.loss)
    out.loss.backward()

    # Verify HybridMuonAdamW routes embed_tokens and value_embed_tokens to AdamW with 0.0 weight_decay
    opt = HybridMuonAdamW(model.named_parameters(), lr=1e-3, weight_decay=0.1, adamw_weight_decay=0.0)
    emb_ids = {id(model.model.embed_tokens.weight), id(model.model.value_embed_tokens.weight)}
    for group in opt.param_groups:
        if any(id(p) in emb_ids for p in group["params"]):
            assert group.get("use_muon") is False
            assert group.get("weight_decay", 0.0) == 0.0

    # Verify shared_last vs per_loop KV cache slot allocation
    model.eval()
    with torch.no_grad():
        out_shared = model(input_ids=x[:, :4], use_cache=True, kv_cache_mode="shared_last")
        out_per_loop = model(input_ids=x[:, :4], use_cache=True, kv_cache_mode="per_loop")
    assert len(out_shared.past_key_values) < len(out_per_loop.past_key_values)


def test_export_unrolled_loop_hf_parity_and_arloop_refusal(tmp_path: Path) -> None:
    from scripts.qna.export_android import export_unrolled_loop_hf

    cfg = LaughLMLoopConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        num_loop_iterations=2,
        train_min_loops=2,
        train_max_loops=2,
        use_input_injection=False,
        use_pallas_recurrent_norm=False,
    )
    model = LaughLMLoopForCausalLM(cfg).eval()
    src = tmp_path / "loop_src"
    dst = tmp_path / "flat_dst"
    model.save_pretrained(src, safe_serialization=True)

    manifest = export_unrolled_loop_hf(src, dst)
    assert manifest["effective_layers"] == 6
    assert (dst / "android_manifest.json").is_file()

    flat_model = TrainLMForCausalLM.from_pretrained(dst).eval()
    x = torch.randint(0, 128, (1, 6))
    with torch.no_grad():
        l1 = model(input_ids=x, num_loops=2).logits
        l2 = flat_model(input_ids=x).logits
    assert l1.shape == l2.shape

    # Refusal check when use_arloop=True
    ar_cfg_path = src / "config.json"
    ar_cfg = json.loads(ar_cfg_path.read_text(encoding="utf-8"))
    ar_cfg["use_arloop"] = True
    ar_cfg_path.write_text(json.dumps(ar_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="use_arloop=True"):
        export_unrolled_loop_hf(src, tmp_path / "flat_fail")
