"""Tests for self-contained HF export (auto_map, tokenizer, generation_config) and infer.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_infer_module():
    spec = importlib.util.spec_from_file_location(
        "qna_infer_cli", ROOT / "scripts" / "qna" / "infer.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_infer_cli_parsing_and_tokenizer_fallback(tmp_path: Path) -> None:
    mod = _load_infer_module()
    args = mod.parse_args(
        [
            "--checkpoints",
            "ckpt_a",
            "ckpt_b",
            "--suite",
            "6domain",
            "--max-new-tokens",
            "64",
            "--output-file",
            str(tmp_path / "out.txt"),
        ]
    )
    assert args.checkpoints == ["ckpt_a", "ckpt_b"]
    assert args.suite == "6domain"
    assert args.max_new_tokens == 64
    assert args.temperature == pytest.approx(0.7)
    assert args.top_p == pytest.approx(0.92)
    assert args.repetition_penalty == pytest.approx(1.15)
    assert args.no_repeat_ngram_size == 4
    prompts = mod.load_prompts(args)
    assert len(prompts) == 6
    assert [d for d, _ in prompts] == ["Science", "Q&A", "Python", "Math", "Systems", "Narrative"]

    # Tokenizer fallback to parent directory
    parent_dir = tmp_path / "run_root"
    ckpt_dir = parent_dir / "final_model"
    ckpt_dir.mkdir(parents=True)
    (parent_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert mod.resolve_tokenizer_source(str(ckpt_dir)) == str(parent_dir)


def test_upload_checkpoint_directory_root_path_in_repo(tmp_path: Path) -> None:
    from trainlm.qna.guards import upload_checkpoint_directory

    src = tmp_path / "final_model"
    src.mkdir()
    (src / "config.json").write_text("{}", encoding="utf-8")
    fake_api = MagicMock()
    ok = upload_checkpoint_directory(
        src,
        hf_repo="Dhiraj45/test-model",
        path_in_repo=".",
        hf_api=fake_api,
    )
    assert ok is True
    fake_api.upload_folder.assert_called_once()
    call_kwargs = fake_api.upload_folder.call_args.kwargs
    assert call_kwargs["repo_id"] == "Dhiraj45/test-model"
    assert call_kwargs["path_in_repo"] is None


def test_finalize_hf_export_and_auto_load_generate(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM
    from trainlm.qna.export import finalize_hf_export_dir
    from trainlm.qna.presets import build_qna_model_config

    # Build a tiny BPE/WordLevel PreTrainedTokenizerFast in tok_src_dir
    tok_src = tmp_path / "tok_src"
    tok_src.mkdir()
    vocab = {"<|pad|>": 0, "<|end|>": 1, "<|user|>": 2, "<|assistant|>": 3, "hello": 4, "world": 5}
    for i in range(6, 64):
        vocab[f"tok{i}"] = i
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|pad|>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<|pad|>",
        eos_token="<|end|>",
    )
    fast_tok.save_pretrained(tok_src)
    (tok_src / "qna_special_tokens.json").write_text(
        json.dumps({"pad_token": "<|pad|>", "eos_token": "<|end|>"}),
        encoding="utf-8",
    )

    cfg = build_qna_model_config(
        "trainlm_small_165m",
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        max_position_embeddings=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=1,
    )
    model = TrainLMForCausalLM(cfg)
    final_dir = tmp_path / "final_model"
    model.save_pretrained(final_dir, safe_serialization=True)

    metrics_src = tmp_path / "metrics.jsonl"
    metrics_src.write_text('{"step": 10, "loss": 2.5}\n', encoding="utf-8")

    finalize_hf_export_dir(
        final_dir,
        model_config=model.config,
        tokenizer=None,  # test bundling from tokenizer_dir without live tokenizer object
        tokenizer_dir=tok_src,
        metrics_jsonl_path=metrics_src,
        arch_preset="trainlm_small_165m",
        stage="stage1",
        step=10,
        tokens_seen=1024,
        loss=2.5,
        hf_repo_id="Dhiraj45/test-165m",
    )

    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "qna_special_tokens.json",
        "configuration_trainlm.py",
        "modeling_trainlm.py",
        "config.json",
        "generation_config.json",
        "metrics.jsonl",
        "README.md",
    ):
        assert (final_dir / fname).is_file(), f"Missing exported file: {fname}"

    cfg_json = json.loads((final_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg_json["auto_map"] == {
        "AutoConfig": "configuration_trainlm.TrainLMConfig",
        "AutoModelForCausalLM": "modeling_trainlm.TrainLMForCausalLM",
    }
    tok_cfg = json.loads((final_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert tok_cfg["tokenizer_class"] == "PreTrainedTokenizerFast"

    gen_cfg = json.loads((final_dir / "generation_config.json").read_text(encoding="utf-8"))
    assert gen_cfg["pad_token_id"] == 0
    assert gen_cfg["eos_token_id"] == 1
    assert gen_cfg["do_sample"] is True
    assert gen_cfg["temperature"] == pytest.approx(0.7)
    assert gen_cfg["top_p"] == pytest.approx(0.92)
    assert gen_cfg["repetition_penalty"] == pytest.approx(1.15)
    assert gen_cfg["no_repeat_ngram_size"] == 4
    assert gen_cfg["use_cache"] is True

    loaded_tok = AutoTokenizer.from_pretrained(str(final_dir))
    loaded_model = AutoModelForCausalLM.from_pretrained(
        str(final_dir), trust_remote_code=True
    )
    loaded_model.eval()
    inputs = loaded_tok("hello world", return_tensors="pt")
    inputs.pop("token_type_ids", None)
    with torch.no_grad():
        out = loaded_model.generate(**inputs, max_new_tokens=6)
    assert out.shape[0] == 1
    assert out.shape[1] >= inputs["input_ids"].shape[1]
