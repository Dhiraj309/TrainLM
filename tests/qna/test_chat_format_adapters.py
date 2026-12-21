from __future__ import annotations

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from trainlm.qna.data_prep import (
    encode_sft_trajectory,
    pack_stage3_sft_trajectories,
)
from trainlm.qna.posttrain import (
    GRPOConfig,
    NativeSDPOTrainer,
    OPDConfig,
    OnPolicyDistillationTrainer,
    PreferenceConfig,
    PreferenceStageTrainer,
    QADConfig,
    QADTrainer,
    SDPOConfig,
    SFTConfig,
    SFTStageTrainer,
    ToolGRPOTrainer,
    format_qna_preference_pair,
)
from trainlm.qna.tool_loop import (
    ToolLoopRunner,
    extract_final_answer,
    format_qna_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_QNA = REPO_ROOT / "scripts" / "qna"
if str(SCRIPTS_QNA) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_QNA))

import dataclean_pipeline  # noqa: E402
import posttrain_stage  # noqa: E402


class _BaseCharSpecialTokenizer:
    """Lightweight deterministic character + special-token tokenizer (no HF downloads)."""

    def __init__(
        self,
        special_tokens: list[str],
        *,
        eos_token: str,
        pad_token: str | None = None,
        chat_template: str | None = None,
    ) -> None:
        self._vocab: dict[str, int] = {}
        self._id_to_tok: dict[int, str] = {}
        for idx in range(128):
            ch = chr(idx)
            self._vocab[ch] = idx
            self._id_to_tok[idx] = ch
        next_id = 128
        self._specials: list[str] = sorted(special_tokens, key=len, reverse=True)
        for tok in special_tokens:
            if tok not in self._vocab:
                self._vocab[tok] = next_id
                self._id_to_tok[next_id] = tok
                next_id += 1
        self.eos_token = eos_token
        self.eos_token_id = self._vocab[eos_token]
        self.pad_token = pad_token or eos_token
        self.pad_token_id = self._vocab[self.pad_token]
        self.chat_template = chat_template

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def __len__(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for sp in self._specials:
                if text.startswith(sp, i):
                    ids.append(self._vocab[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ch = text[i]
                ids.append(self._vocab.get(ch, ord("?")))
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        special_set = set(self._specials)
        out: list[str] = []
        for tid in ids:
            tok = self._id_to_tok.get(int(tid), "")
            if skip_special_tokens and tok in special_set:
                continue
            out.append(tok)
        return "".join(out)


class _MockOlmoeTokenizer(_BaseCharSpecialTokenizer):
    """Mimics allenai/OLMoE-1B-7B-0125-Instruct special tokens (no TrainLM tool/end tokens)."""

    def __init__(self) -> None:
        super().__init__(
            special_tokens=["<|endoftext|>", "<|user|>", "<|assistant|>", "<|system|>"],
            eos_token="<|endoftext|>",
            pad_token="<|endoftext|>",
            chat_template=None,
        )


class _MockQwen3CoderTokenizer(_BaseCharSpecialTokenizer):
    """Mimics Qwen/Qwen3-Coder-30B-A3B-Instruct special tokens (no <|user|>/<|end|>/<|tool_out|>)."""

    def __init__(self, *, enable_chat_template: bool = True) -> None:
        super().__init__(
            special_tokens=["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
            eos_token="<|im_end|>",
            pad_token="<|endoftext|>",
            chat_template="qwen3_coder_xml_mock" if enable_chat_template else None,
        )

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert not tokenize
        parts: list[str] = []
        for msg in messages:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            if role == "tool":
                parts.append(
                    f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
                )
            else:
                parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)


class _ScriptedCausalLM(nn.Module):
    """Minimal CausalLM that emits scripted per-turn token segments during greedy decode.

    Each multi-token prefill (initial prompt or injected tool-output block) advances to the
    next segment, matching real causal LM prefill -> decode -> tool-inject -> decode cycles.
    """

    def __init__(self, vocab_size: int, scripted_segments: list[list[int]]) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embed = nn.Embedding(self.vocab_size, 16)
        self.lm_head = nn.Linear(16, self.vocab_size, bias=False)
        self.config = SimpleNamespace(
            vocab_size=self.vocab_size,
            max_position_embeddings=1024,
        )
        self._segments = [list(seg) for seg in scripted_segments]
        self._seg_idx = -1
        self._tok_idx = 0

    def reset_segments(self, scripted_segments: list[list[int]]) -> None:
        self._segments = [list(seg) for seg in scripted_segments]
        self._seg_idx = -1
        self._tok_idx = 0

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: Any = None,
        use_cache: bool = False,
        cache_position: Any = None,
        attention_mask: Any = None,
        labels: Any = None,
    ) -> Any:
        del past_key_values, use_cache, cache_position, attention_mask, labels
        hidden = self.embed(input_ids)
        logits = self.lm_head(hidden)
        if not self.training and self._segments:
            if input_ids.shape[1] > 1:
                self._seg_idx = (self._seg_idx + 1) % len(self._segments)
                self._tok_idx = 0
            if 0 <= self._seg_idx < len(self._segments):
                seg = self._segments[self._seg_idx]
                if seg:
                    target_id = seg[min(self._tok_idx, len(seg) - 1)]
                    self._tok_idx += 1
                    forced = torch.full_like(logits, -10.0)
                    forced[:, -1, target_id] = 20.0
                    logits = forced
        return SimpleNamespace(logits=logits, past_key_values=None)


def test_encode_sft_trajectory_olmoe_native_masks_non_assistant_and_tool_out() -> None:
    tok = _MockOlmoeTokenizer()
    assert "<|tool_out|>" not in tok.get_vocab()
    assert "<|end|>" not in tok.get_vocab()

    turns = [
        {"role": "user", "content": "Compute 6*7"},
        {"role": "assistant", "content": "Running python: <|python|>print(6*7)</|python|>"},
        {"role": "tool_out", "content": "42"},
        {"role": "assistant", "content": "The answer is 42."},
    ]
    enc = encode_sft_trajectory(turns, tok, max_length=512, chat_format="olmoe_native")
    assert enc is not None
    input_ids = enc["input_ids"]
    target_ids = enc["target_ids"]
    loss_mask = enc["loss_mask"]
    assert len(input_ids) == len(target_ids) == len(loss_mask)
    assert sum(loss_mask) > 0

    full_text = tok.decode(input_ids, skip_special_tokens=False)
    assert full_text.startswith("<|endoftext|><|user|>\nCompute 6*7\n<|assistant|>\n")
    assert "<tool_output>\n42\n</tool_output>" in full_text
    assert full_text.endswith("<|endoftext|>")

    supervised_ids = [tid for tid, m in zip(input_ids, loss_mask, strict=True) if m == 1]
    masked_ids = [tid for tid, m in zip(input_ids, loss_mask, strict=True) if m == 0]
    supervised_text = tok.decode(supervised_ids, skip_special_tokens=False)
    masked_text = tok.decode(masked_ids, skip_special_tokens=False)

    assert "Running python: <|python|>print(6*7)</|python|>" in supervised_text
    assert "The answer is 42.<|endoftext|>" in supervised_text
    assert "Compute 6*7" not in supervised_text
    assert "<tool_output>" not in supervised_text
    assert "Compute 6*7" in masked_text
    assert "<tool_output>\n42\n</tool_output>" in masked_text
    for inp, tgt, m in zip(input_ids, target_ids, loss_mask, strict=True):
        assert tgt == (inp if m == 1 else -100)


@pytest.mark.parametrize("enable_chat_template", [True, False])
def test_encode_sft_trajectory_qwen3_coder_xml_template_and_fallback(
    enable_chat_template: bool,
) -> None:
    tok = _MockQwen3CoderTokenizer(enable_chat_template=enable_chat_template)
    assert "<|user|>" not in tok.get_vocab()
    assert "<|tool_out|>" not in tok.get_vocab()

    tool_call_text = (
        "<tool_call>\n<function=python>\n"
        "<parameter=code>print(6*7)</parameter>\n"
        "</function>\n</tool_call>"
    )
    turns = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "What is 6*7?"},
        {"role": "assistant", "content": tool_call_text},
        {"role": "tool_out", "content": "42"},
        {"role": "assistant", "content": "42 is the result."},
    ]
    enc = encode_sft_trajectory(turns, tok, max_length=512, chat_format="qwen3_coder_xml")
    assert enc is not None
    input_ids = enc["input_ids"]
    target_ids = enc["target_ids"]
    loss_mask = enc["loss_mask"]
    assert len(input_ids) == len(target_ids) == len(loss_mask)
    assert sum(loss_mask) > 0

    supervised_ids = [tid for tid, m in zip(input_ids, loss_mask, strict=True) if m == 1]
    masked_ids = [tid for tid, m in zip(input_ids, loss_mask, strict=True) if m == 0]
    supervised_text = tok.decode(supervised_ids, skip_special_tokens=False)
    masked_text = tok.decode(masked_ids, skip_special_tokens=False)

    assert "You are a coding assistant." not in supervised_text
    assert "What is 6*7?" not in supervised_text
    assert "<tool_response>" not in supervised_text
    assert "<|im_start|>" not in supervised_text
    assert tool_call_text in supervised_text
    assert "42 is the result.<|im_end|>" in supervised_text
    # Inter-turn newline after <|im_end|> must remain masked.
    assert not supervised_text.endswith("\n")
    assert "You are a coding assistant." in masked_text
    assert "What is 6*7?" in masked_text
    assert "<tool_response>\n42\n</tool_response>" in masked_text
    for inp, tgt, m in zip(input_ids, target_ids, loss_mask, strict=True):
        assert tgt == (inp if m == 1 else -100)


def test_pack_stage3_sft_trajectories_forwards_chat_format(tmp_path: Path) -> None:
    tok = _MockQwen3CoderTokenizer(enable_chat_template=True)
    trajectories = [
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ],
        [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "4"},
        ],
    ]
    summary = pack_stage3_sft_trajectories(
        trajectories,
        tok,
        tmp_path,
        max_length=128,
        chat_format="qwen3_coder_xml",
    )
    assert summary.total_tokens > 0
    assert len(summary.manifest_paths) >= 1


def test_tool_loop_runner_olmoe_native_executes_python_and_masks_tool_output() -> None:
    tok = _MockOlmoeTokenizer()
    formatted = format_qna_prompt("Compute 6*7", chat_format="olmoe_native", tokenizer=tok)
    assert formatted == "<|endoftext|><|user|>\nCompute 6*7\n<|assistant|>\n"

    part1 = "<|python|>print(6*7)</|python|>"
    part2 = "The answer is 42.<|endoftext|>"
    model = _ScriptedCausalLM(tok.vocab_size, [tok.encode(part1), tok.encode(part2)])

    runner = ToolLoopRunner(
        model,
        tok,
        max_new_tokens=96,
        max_tool_hops=2,
        temperature=0.0,
        chat_format="olmoe_native",
    )
    trace = runner.run("Compute 6*7")

    assert trace.stopped_reason == "end_token"
    assert len(trace.events) == 1
    assert trace.events[0].tool == "python"
    assert trace.events[0].ok
    assert "42" in trace.events[0].output
    assert "<tool_output>" in trace.raw_assistant_text
    assert "</tool_output>" in trace.raw_assistant_text
    assert trace.answer == "The answer is 42."
    assert len(trace.response_token_ids) == len(trace.response_loss_mask)
    assert 0 in trace.response_loss_mask
    assert 1 in trace.response_loss_mask
    injected_text = tok.decode(
        [tid for tid, m in zip(trace.response_token_ids, trace.response_loss_mask, strict=True) if m == 0],
        skip_special_tokens=False,
    )
    assert "<tool_output>" in injected_text
    assert "42" in injected_text


def test_tool_loop_runner_qwen3_coder_xml_executes_xml_tool_call_and_stops_on_im_end() -> None:
    tok = _MockQwen3CoderTokenizer(enable_chat_template=True)
    formatted = format_qna_prompt("Compute 6*7", chat_format="qwen3_coder_xml", tokenizer=tok)
    assert formatted == "<|im_start|>user\nCompute 6*7<|im_end|>\n<|im_start|>assistant\n"

    part1 = (
        "<tool_call>\n<function=python>\n"
        "<parameter=code>print(6*7)</parameter>\n"
        "</function>\n</tool_call>"
    )
    part2 = "Answer: 42<|im_end|>"
    model = _ScriptedCausalLM(tok.vocab_size, [tok.encode(part1), tok.encode(part2)])

    runner = ToolLoopRunner(
        model,
        tok,
        max_new_tokens=160,
        max_tool_hops=2,
        temperature=0.0,
        chat_format="qwen3_coder_xml",
    )
    trace = runner.run("Compute 6*7")

    assert trace.stopped_reason == "end_token"
    assert len(trace.events) == 1
    assert trace.events[0].tool == "python"
    assert trace.events[0].ok
    assert "42" in trace.events[0].output
    assert "<tool_response>" in trace.raw_assistant_text
    assert "</tool_response>" in trace.raw_assistant_text
    assert trace.answer == "Answer: 42"
    assert extract_final_answer(trace.raw_assistant_text, chat_format="qwen3_coder_xml") == "Answer: 42"
    injected_text = tok.decode(
        [tid for tid, m in zip(trace.response_token_ids, trace.response_loss_mask, strict=True) if m == 0],
        skip_special_tokens=False,
    )
    assert "<tool_response>" in injected_text
    assert "<|im_start|>assistant\n" in injected_text


def test_posttrain_trainers_and_cli_support_native_chat_formats_without_vocab_resize() -> None:
    # CLI defaults and overrides
    args_default = posttrain_stage.parse_args([])
    assert args_default.chat_format is None
    args_qwen = posttrain_stage.parse_args(["--chat-format", "qwen3_coder_xml"])
    assert args_qwen.chat_format == "qwen3_coder_xml"
    args_olmoe = posttrain_stage.parse_args(["--chat-format", "olmoe_native"])
    assert args_olmoe.chat_format == "olmoe_native"

    # Config validation + defaults
    assert SFTConfig().chat_format == "trainlm"
    assert PreferenceConfig().chat_format == "trainlm"
    assert QADConfig().chat_format == "trainlm"
    assert GRPOConfig().chat_format == "trainlm"
    assert OPDConfig().chat_format == "trainlm"
    assert SDPOConfig().chat_format == "trainlm"
    with pytest.raises(ValueError, match="Unsupported chat_format"):
        SFTConfig(chat_format="invalid_fmt")  # type: ignore[arg-type]

    # OLMoE SFT 1-step synthetic check (vocab untouched)
    olmoe_tok = _MockOlmoeTokenizer()
    orig_vocab = olmoe_tok.vocab_size
    sft_model = _ScriptedCausalLM(orig_vocab, [])
    sft_items = [
        {"prompt": "Hello", "response": "Hi there!"},
        {
            "turns": [
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "4"},
            ]
        },
    ]
    sft_trainer = SFTStageTrainer(
        sft_model,
        olmoe_tok,
        config=SFTConfig(
            max_steps=1,
            batch_size=2,
            max_length=128,
            optim="adamw",
            chat_format="olmoe_native",
        ),
    )
    sft_res = sft_trainer.train(sft_items)
    assert sft_res["steps"] == 1
    assert olmoe_tok.vocab_size == orig_vocab
    assert sft_model.embed.num_embeddings == orig_vocab

    # Preference pair formatting + SimPO 1-step under qwen3_coder_xml
    qwen_tok = _MockQwen3CoderTokenizer(enable_chat_template=True)
    pair = format_qna_preference_pair(
        {"prompt": "Say hi", "chosen": "Hello!", "rejected": "No"},
        qwen_tok,
        max_length=128,
        chat_format="qwen3_coder_xml",
    )
    assert pair is not None
    assert sum(pair["chosen_loss_mask"]) > 0
    assert sum(pair["rejected_loss_mask"]) > 0

    pref_model = _ScriptedCausalLM(qwen_tok.vocab_size, [])
    pref_trainer = PreferenceStageTrainer(
        pref_model,
        qwen_tok,
        config=PreferenceConfig(
            mode="simpo",
            max_steps=1,
            batch_size=1,
            max_length=128,
            optim="adamw",
            chat_format="qwen3_coder_xml",
        ),
    )
    pref_res = pref_trainer.train([{"prompt": "Say hi", "chosen": "Hello!", "rejected": "No"}])
    assert pref_res["steps"] == 1

    # QAD under qwen3_coder_xml
    qad_student = _ScriptedCausalLM(qwen_tok.vocab_size, [])
    qad_teacher = _ScriptedCausalLM(qwen_tok.vocab_size, [])
    qad_trainer = QADTrainer(
        qad_student,
        qwen_tok,
        config=QADConfig(
            max_steps=1,
            batch_size=1,
            max_length=128,
            optim="adamw",
            chat_format="qwen3_coder_xml",
        ),
        teacher_model=qad_teacher,
    )
    qad_res = qad_trainer.train([{"prompt": "Hi", "response": "Hello!"}])
    assert qad_res["steps"] == 1

    # OPD / SDPO / GRPO step checks with native tokenizers (scripted short rollouts)
    short_ans = qwen_tok.encode("42<|im_end|>")
    student = _ScriptedCausalLM(qwen_tok.vocab_size, [short_ans])
    teacher = _ScriptedCausalLM(qwen_tok.vocab_size, [])
    opd = OnPolicyDistillationTrainer(
        student,
        teacher,
        qwen_tok,
        config=OPDConfig(
            max_new_tokens=16,
            max_tool_hops=0,
            temperature=0.0,
            chat_format="qwen3_coder_xml",
        ),
    )
    opt = torch.optim.AdamW(student.parameters(), lr=1e-4)
    opd_metrics = opd.step([{"prompt": "What is 6*7?"}], opt)
    assert opd_metrics["supervised_tokens"] > 0

    student.reset_segments([short_ans])
    sdpo = NativeSDPOTrainer(
        student,
        qwen_tok,
        config=SDPOConfig(
            group_size=2,
            max_new_tokens=16,
            max_tool_hops=0,
            temperature=0.0,
            chat_format="qwen3_coder_xml",
        ),
    )
    sdpo_metrics = sdpo.step(
        [{"id": "q1", "category": "chat", "prompt": "What is 6*7?", "expected_answer": "42"}],
        opt,
    )
    assert sdpo_metrics["supervised_tokens"] > 0

    student.reset_segments([short_ans])
    grpo = ToolGRPOTrainer(
        student,
        qwen_tok,
        config=GRPOConfig(
            group_size=2,
            max_new_tokens=16,
            max_tool_hops=0,
            temperature=0.0,
            chat_format="qwen3_coder_xml",
        ),
    )
    grpo_metrics = grpo.step(
        [{"id": "q1", "category": "chat", "prompt": "What is 6*7?", "expected_answer": "42"}],
        opt,
    )
    assert "mean_reward" in grpo_metrics


def test_dataclean_pipeline_accepts_native_stops_and_skips_olmoe_fim() -> None:
    assert dataclean_pipeline.has_clean_stop_turn("answer</s>")
    assert dataclean_pipeline.has_clean_stop_turn("answer<|end|>")
    assert dataclean_pipeline.has_clean_stop_turn("answer<|endoftext|>")
    assert dataclean_pipeline.has_clean_stop_turn("answer<|im_end|>")
    assert dataclean_pipeline.has_clean_stop_turn(
        "answer<|custom_stop|>", extra_stop_tokens=("<|custom_stop|>",)
    )
    assert not dataclean_pipeline.has_clean_stop_turn("unterminated answer")

    code_sample = (
        "def add(a, b):\n"
        "    # compute sum\n"
        "    total = a + b\n"
        "    return total\n"
        "\n"
        "def main():\n"
        "    print(add(1, 2))\n"
    )
    tool_trace_olmoe = (
        "<|endoftext|><|user|>\nRun code\n<|assistant|>\n"
        "Done.<|endoftext|>"
    )
    tool_trace_qwen = (
        "<|im_start|>user\nRun code<|im_end|>\n<|im_start|>assistant\n"
        "Done.<|im_end|>"
    )
    sources = {
        "core_code": [{"domain": "core_code", "language": "python", "text": code_sample}],
        "tech_docs_and_tools": [
            {"domain": "tech_docs_and_tools", "is_tool_trace": True, "text": tool_trace_olmoe},
            {"domain": "tech_docs_and_tools", "is_tool_trace": True, "text": tool_trace_qwen},
        ],
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        olmoe_rows = dataclean_pipeline.build_weighted_poc_corpus(
            sources,
            weights={"core_code": 0.5, "tech_docs_and_tools": 0.5},
            max_records=3,
            chat_format="olmoe_native",
            seed=7,
        )
    assert len(olmoe_rows) == 3
    assert any("olmoe_native" in str(w.message) for w in caught)
    assert all("<|fim_prefix|>" not in r["text"] for r in olmoe_rows)

    # Direct filter_record check with fim_prob=1.0: olmoe_native skips FIM, trainlm applies it.
    rec_olmoe = dataclean_pipeline.filter_record(
        {"domain": "core_code", "language": "python", "text": code_sample},
        fim_prob=1.0,
        chat_format="olmoe_native",
        rng=dataclean_pipeline.random.Random(7),
    )
    assert rec_olmoe is not None
    assert "<|fim_prefix|>" not in rec_olmoe["text"]

    rec_trainlm = dataclean_pipeline.filter_record(
        {"domain": "core_code", "language": "python", "text": code_sample},
        fim_prob=1.0,
        chat_format="trainlm",
        rng=dataclean_pipeline.random.Random(7),
    )
    assert rec_trainlm is not None
    assert "<|fim_prefix|>" in rec_trainlm["text"]
