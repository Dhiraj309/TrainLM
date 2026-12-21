"""End-to-end synthetic CPU smoke of the full Model 1 (OLMoE -> Dense -> KD -> SFT/OPD/SDPO/GRPO) chain."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_QNA = REPO_ROOT / "scripts" / "qna"
if str(SCRIPTS_QNA) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_QNA))

import build_moe_recipe  # noqa: E402
import collect_moe_stats  # noqa: E402
import convert_moe_to_dense  # noqa: E402
import posttrain_stage  # noqa: E402
import tokenize_moe_recipe  # noqa: E402
import train_stage  # noqa: E402


def _build_tiny_olmoe_tokenizer(out_dir: Path, vocab_size: int = 256) -> None:
    """Create a real PreTrainedTokenizerFast with OLMoE-native special tokens (no TrainLM tokens)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    specials = ["<|endoftext|>", "<|user|>", "<|assistant|>", "<|system|>"]
    vocab: dict[str, int] = {tok: i for i, tok in enumerate(specials)}
    # ASCII single-char fallback + common tokens up to vocab_size
    common_words = [
        "Write", "a", "Python", "function", "that", "returns", "def", "return",
        "Compute", "The", "result", "is", "42", "Use", "print", "ok", "status",
        "Binary", "search", "runs", "in", "time", "0", "1", "2", "3", "4", "5",
        "6", "7", "8", "9", ":", "=", "+", "*", "(", ")", "\n", " ",
    ]
    next_id = len(vocab)
    for w in common_words:
        if w not in vocab and next_id < vocab_size:
            vocab[w] = next_id
            next_id += 1
    for ch_code in range(32, 127):
        ch = chr(ch_code)
        if ch not in vocab and next_id < vocab_size:
            vocab[ch] = next_id
            next_id += 1
    while next_id < vocab_size:
        vocab[f"tok_{next_id}"] = next_id
        next_id += 1

    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|user|>", "<|assistant|>", "<|system|>"],
    )
    tok.save_pretrained(out_dir)


def test_model1_olmoe_e2e_chain_collect_convert_kd_and_posttrain(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("tokenizers")
    from transformers import AutoModelForCausalLM, OlmoeConfig, OlmoeForCausalLM

    torch.manual_seed(0)
    vocab_size = 256

    # 0. Create tiny synthetic OLMoE teacher checkpoint + native OLMoE tokenizer
    teacher_dir = tmp_path / "olmoe_teacher"
    teacher_dir.mkdir(parents=True)
    _build_tiny_olmoe_tokenizer(teacher_dir, vocab_size=vocab_size)
    cfg = OlmoeConfig(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=0,
        output_router_logits=True,
    )
    teacher = OlmoeForCausalLM(cfg)
    teacher.save_pretrained(teacher_dir, safe_serialization=True)

    # 1. Build synthetic canonical recipe -> tokenize with olmoe_native
    recipe_dir = tmp_path / "recipe"
    assert (
        build_moe_recipe.main(
            ["--synthetic-smoke", "--out-dir", str(recipe_dir), "--max-calib", "4", "--seed", "7"]
        )
        == 0
    )
    tok_out = tmp_path / "tokenized"
    assert (
        tokenize_moe_recipe.main(
            [
                "--recipe-dir",
                str(recipe_dir),
                "--tokenizer",
                str(teacher_dir),
                "--chat-format",
                "olmoe_native",
                "--token-dtype",
                "auto",
                "--max-length",
                "128",
                "--calib-seq-len",
                "32",
                "--output-dir",
                str(tok_out),
            ]
        )
        == 0
    )
    tok_summary = json.loads((tok_out / "tokenize_summary.json").read_text(encoding="utf-8"))
    assert tok_summary["token_dtype"] == "uint16"
    assert tok_summary["kd_tokens"] >= 32

    # 2. Collect MoE calibration stats (REAP + float64 Gram)
    stats_pt = tmp_path / "olmoe_stats.pt"
    assert (
        collect_moe_stats.main(
            [
                "--model",
                str(teacher_dir),
                "--tokenizer",
                str(teacher_dir),
                "--calib-jsonl",
                str(tok_out / "calib_set.jsonl"),
                "--max-samples",
                "4",
                "--seq-len",
                "32",
                "--token-chunk-size",
                "16",
                "--stats-device",
                "cpu",
                "--dtype",
                "float32",
                "--device",
                "cpu",
                "--output",
                str(stats_pt),
            ]
        )
        == 0
    )
    assert stats_pt.is_file()

    # 3. Convert MoE -> single-expert dense OlmoeForCausalLM via gld_reap
    dense_dir = tmp_path / "olmoe_dense"
    assert (
        convert_moe_to_dense.main(
            [
                "--model",
                str(teacher_dir),
                "--output-dir",
                str(dense_dir),
                "--scoring",
                "gld_reap",
                "--top-k-keep",
                "2",
                "--layer-stats-pt",
                str(stats_pt),
                "--dtype",
                "fp32",
                "--tokenizer-dir",
                str(teacher_dir),
            ]
        )
        == 0
    )
    dense_cfg = json.loads((dense_dir / "config.json").read_text(encoding="utf-8"))
    assert dense_cfg["model_type"] == "olmoe"
    assert dense_cfg["num_experts"] == 1
    assert dense_cfg["num_experts_per_tok"] == 1
    assert dense_cfg["output_router_logits"] is False

    # 4. Online Forward-KL KD step via train_stage.py (--teacher-top-k 4)
    kd_out = tmp_path / "kd_run"
    assert (
        train_stage.main(
            [
                "--stage",
                "stage1",
                "--init-from-checkpoint",
                str(dense_dir),
                "--teacher-model",
                str(teacher_dir),
                "--teacher-top-k",
                "4",
                "--kl-mode",
                "forward_kl",
                "--kd-alpha",
                "1.0",
                "--data-dir",
                str(tok_out / "kd_shards"),
                "--tokenizer-dir",
                str(dense_dir),
                "--output-dir",
                str(kd_out),
                "--max-seq-len",
                "16",
                "--batch-size",
                "1",
                "--grad-accum",
                "1",
                "--max-tokens",
                "16",
                "--optim",
                "adamw_torch",
                "--no-bf16",
                "--no-compile",
                "--save-steps",
                "0",
                "--logging-steps",
                "1",
            ]
        )
        == 0
    )
    kd_final = kd_out / "final_model"
    assert (kd_final / "config.json").is_file()
    kd_reloaded = AutoModelForCausalLM.from_pretrained(str(kd_final), trust_remote_code=True)
    assert isinstance(kd_reloaded, OlmoeForCausalLM)
    assert kd_reloaded.config.output_router_logits is False
    assert kd_reloaded.config.max_position_embeddings >= 256

    # 5. Post-training 1-step runs with --chat-format olmoe_native across sft, opd, sdpo, grpo
    sft_out = tmp_path / "sft_run"
    assert (
        posttrain_stage.main(
            [
                "--mode",
                "sft",
                "--sft-loss-type",
                "ce",
                "--init-from-checkpoint",
                str(kd_final),
                "--tokenizer-dir",
                str(dense_dir),
                "--preference-jsonl",
                str(tok_out / "sft_mix.jsonl"),
                "--chat-format",
                "olmoe_native",
                "--output-dir",
                str(sft_out),
                "--max-length",
                "128",
                "--batch-size",
                "1",
                "--gradient-accumulation-steps",
                "1",
                "--max-steps",
                "1",
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-decontaminate-eval",
            ]
        )
        == 0
    )
    sft_final = sft_out / "final_model"
    sft_cfg = json.loads((sft_final / "config.json").read_text(encoding="utf-8"))
    assert sft_cfg["model_type"] == "olmoe"
    assert "auto_map" not in sft_cfg, "Native HF OlmoeForCausalLM must NOT be overwritten with TrainLM auto_map!"
    sft_reloaded = AutoModelForCausalLM.from_pretrained(str(sft_final), trust_remote_code=True)
    assert isinstance(sft_reloaded, OlmoeForCausalLM)
    assert sft_reloaded.config.vocab_size == vocab_size

    # ExOPD (lambda=1.25)
    opd_out = tmp_path / "opd_run"
    assert (
        posttrain_stage.main(
            [
                "--mode",
                "opd",
                "--exopd-lambda",
                "1.25",
                "--init-from-checkpoint",
                str(sft_final),
                "--teacher-checkpoint",
                str(teacher_dir),
                "--ref-checkpoint",
                str(kd_final),
                "--tokenizer-dir",
                str(dense_dir),
                "--grpo-prompts-jsonl",
                str(tok_out / "rl_prompts.jsonl"),
                "--chat-format",
                "olmoe_native",
                "--output-dir",
                str(opd_out),
                "--max-new-tokens",
                "6",
                "--max-tool-hops",
                "0",
                "--temperature",
                "0.0",
                "--max-steps",
                "1",
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-decontaminate-eval",
            ]
        )
        == 0
    )
    assert (opd_out / "final_model" / "config.json").is_file()

    # SDPO
    sdpo_out = tmp_path / "sdpo_run"
    assert (
        posttrain_stage.main(
            [
                "--mode",
                "sdpo",
                "--init-from-checkpoint",
                str(opd_out / "final_model"),
                "--tokenizer-dir",
                str(dense_dir),
                "--grpo-prompts-jsonl",
                str(tok_out / "rl_prompts.jsonl"),
                "--chat-format",
                "olmoe_native",
                "--output-dir",
                str(sdpo_out),
                "--group-size",
                "2",
                "--max-new-tokens",
                "6",
                "--max-tool-hops",
                "0",
                "--temperature",
                "0.0",
                "--sdpo-top-k",
                "16",
                "--max-steps",
                "1",
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-decontaminate-eval",
            ]
        )
        == 0
    )
    sdpo_reloaded = AutoModelForCausalLM.from_pretrained(str(sdpo_out / "final_model"), trust_remote_code=True)
    assert isinstance(sdpo_reloaded, OlmoeForCausalLM)
    assert sdpo_reloaded.config.output_router_logits is False

    # GRPO (DAPO)
    grpo_out = tmp_path / "grpo_run"
    assert (
        posttrain_stage.main(
            [
                "--mode",
                "grpo",
                "--grpo-loss-type",
                "dapo",
                "--no-dynamic-sampling",
                "--init-from-checkpoint",
                str(opd_out / "final_model"),
                "--tokenizer-dir",
                str(dense_dir),
                "--grpo-prompts-jsonl",
                str(tok_out / "rl_prompts.jsonl"),
                "--chat-format",
                "olmoe_native",
                "--output-dir",
                str(grpo_out),
                "--group-size",
                "2",
                "--max-new-tokens",
                "6",
                "--max-tool-hops",
                "0",
                "--temperature",
                "0.0",
                "--max-steps",
                "1",
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--no-decontaminate-eval",
            ]
        )
        == 0
    )
    grpo_reloaded = AutoModelForCausalLM.from_pretrained(str(grpo_out / "final_model"), trust_remote_code=True)
    assert isinstance(grpo_reloaded, OlmoeForCausalLM)
    assert grpo_reloaded.config.vocab_size == vocab_size
