"""Tests for Stage 4 SimPO / DPO / APO-zero preference alignment and Tool-GRPO."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from trainlm.model import TrainLMForCausalLM, TrainLMStaticKVCache
from trainlm.qna.eval_harness import load_qna_eval_suite
from trainlm.qna.posttrain import (
    GRPOConfig,
    PreferenceConfig,
    PreferenceStageTrainer,
    ToolGRPOTrainer,
    build_builtin_preference_pairs,
    collate_preference_batch,
    compute_grpo_advantages,
    compute_masked_sequence_logps,
    format_qna_preference_pair,
    score_tool_rollout,
)
from trainlm.qna.presets import build_qna_model_config
from trainlm.qna.tokenizer import (
    END_TOKEN,
    PYTHON_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    build_qna_bpe_tokenizer,
)
from trainlm.qna.tool_loop import ToolLoopRunner


@pytest.fixture(scope="module")
def posttrain_tokenizer():
    corpus = [
        "Count how many r letters are in strawberry. There are 3 occurrences of r.",
        "Acme Photonics reported revenue in Austin optical transceivers cannot determine.",
    ] * 24
    return build_qna_bpe_tokenizer(corpus, vocab_size=512, min_frequency=1)


def _tiny_model(vocab_size: int, seed: int = 19) -> TrainLMForCausalLM:
    torch.manual_seed(seed)
    cfg = build_qna_model_config(
        "trainlm_qna_85m",
        vocab_size=vocab_size,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=128,
        max_position_embeddings=256,
    )
    return TrainLMForCausalLM(cfg)


def test_preference_pair_masking_ignores_prompt_and_tool_out_logits(posttrain_tokenizer: Any) -> None:
    vocab = posttrain_tokenizer.get_vocab()
    pairs = build_builtin_preference_pairs()
    encoded = format_qna_preference_pair(pairs[0], posttrain_tokenizer, max_length=256)
    assert encoded is not None

    c_ids = encoded["chosen_input_ids"]
    c_mask = encoded["chosen_loss_mask"]
    tool_open = c_ids.index(vocab[TOOL_OUT_OPEN_TOKEN])
    tool_close = c_ids.index(vocab[TOOL_OUT_CLOSE_TOKEN])
    assert all(m == 0 for m in c_mask[tool_open : tool_close + 1])

    batch = collate_preference_batch([encoded], pad_token_id=int(posttrain_tokenizer.pad_token_id))
    logits_a = torch.randn(1, batch["chosen_input_ids"].shape[1], len(posttrain_tokenizer))
    logits_b = logits_a.clone()
    # Perturb logits whose targets fall on masked prompt / tool_out tokens.
    unmasked = batch["chosen_loss_mask"][0, 1:] == 0
    logits_b[0, :-1][unmasked] += 50.0

    logp_a = compute_masked_sequence_logps(
        logits_a, batch["chosen_labels"], batch["chosen_loss_mask"], average=True
    )
    logp_b = compute_masked_sequence_logps(
        logits_b, batch["chosen_labels"], batch["chosen_loss_mask"], average=True
    )
    torch.testing.assert_close(logp_a, logp_b)


@pytest.mark.parametrize("mode", ["simpo", "dpo", "apo_zero"])
def test_preference_stage_trainer_modes_and_cpu_ref_offload(
    posttrain_tokenizer: Any, mode: str
) -> None:
    policy = _tiny_model(len(posttrain_tokenizer), seed=3)
    ref = _tiny_model(len(posttrain_tokenizer), seed=3) if mode != "simpo" else None
    ref_snapshot = (
        ref.model.embed_tokens.weight.detach().clone() if ref is not None else None
    )
    before_w = policy.model.layers[0].self_attn.q_proj.weight.detach().clone()

    cfg = PreferenceConfig(
        mode=mode,  # type: ignore[arg-type]
        beta=1.5 if mode == "simpo" else 0.1,
        simpo_gamma=0.3,
        max_length=128,
        learning_rate=5e-4,
        batch_size=2,
        max_steps=3,
        optim="adamw_torch",
        ref_offload_to_cpu=True,
        device="cpu",
        dtype="fp32",
    )
    trainer = PreferenceStageTrainer(policy, posttrain_tokenizer, config=cfg, ref_model=ref)
    summary = trainer.train(build_builtin_preference_pairs())
    assert summary["mode"] == mode
    assert summary["steps"] == 3
    assert summary["history"][-1]["loss"] <= summary["history"][0]["loss"] + 1e-4
    assert not torch.equal(before_w, policy.model.layers[0].self_attn.q_proj.weight)
    if ref is not None and ref_snapshot is not None:
        assert torch.equal(ref_snapshot, ref.model.embed_tokens.weight)


def test_grpo_scoring_advantages_and_mock_rollout_step(posttrain_tokenizer: Any) -> None:
    from trainlm.qna.tool_loop import ToolCallEvent, ToolLoopTrace

    items = load_qna_eval_suite(Path("benchmarks/qna_eval_100.json"))
    straw_item = next(
        it for it in items if it["category"] == "python_trap" and "strawberry" in it["prompt"].lower()
    )
    good_trace = ToolLoopTrace(
        prompt=straw_item["prompt"],
        answer="There are 3 r letters in strawberry.",
        raw_assistant_text='<|python|>"strawberry".lower().count("r")</|python|><|tool_out|>3</|tool_out|>There are 3 r letters in strawberry.<|end|>',
        events=(ToolCallEvent(hop=1, tool="python", query='"strawberry".lower().count("r")', output="3", ok=True),),
        tool_hops=1,
    )
    bad_trace = ToolLoopTrace(
        prompt=straw_item["prompt"],
        answer="There are 2 r letters.",
        raw_assistant_text="There are 2 r letters.<|end|>",
        events=(),
        tool_hops=0,
    )
    good_score = score_tool_rollout(straw_item, good_trace)
    bad_score = score_tool_rollout(straw_item, bad_trace)
    assert good_score.reward == pytest.approx(1.0)
    assert bad_score.reward == pytest.approx(0.25)

    advs = compute_grpo_advantages([good_score.reward, bad_score.reward], group_size=2)
    assert advs[0] > 0.0 and advs[1] < 0.0

    # Scripted KV-cached model executing a real GRPO update step with sandbox verification.
    inner = _tiny_model(len(posttrain_tokenizer), seed=7)
    ref_model = _tiny_model(len(posttrain_tokenizer), seed=7)

    class _GRPOScriptedModel(torch.nn.Module):
        def __init__(self, wrapped: TrainLMForCausalLM, tok: Any) -> None:
            super().__init__()
            self.wrapped = wrapped
            self.config = wrapped.config
            self.tok = tok
            self.tool_out_close_id = tok.get_vocab()[TOOL_OUT_CLOSE_TOKEN]
            self.end_id = tok.get_vocab()[END_TOKEN]
            self._rollout_num = -1
            self._phase = 0
            self._idx = 0
            self._scripts = [
                [
                    list(tok.encode(f'{PYTHON_OPEN_TOKEN}"strawberry".lower().count("r"){PYTHON_CLOSE_TOKEN}', add_special_tokens=False)),
                    list(tok.encode(f"The count is 3.{END_TOKEN}", add_special_tokens=False)),
                ],
                [
                    list(tok.encode(f"Guessing 2.{END_TOKEN}", add_special_tokens=False)),
                ],
            ]

        def parameters(self, recurse: bool = True):
            return self.wrapped.parameters(recurse=recurse)

        def named_parameters(self, prefix: str = "", recurse: bool = True):
            return self.wrapped.named_parameters(prefix=prefix, recurse=recurse)

        def allocate_kv_cache(self, batch_size: int, max_cache_len: int, **kwargs: Any) -> TrainLMStaticKVCache:
            self._rollout_num = (self._rollout_num + 1) % len(self._scripts)
            self._phase = 0
            self._idx = 0
            return self.wrapped.allocate_kv_cache(batch_size, max_cache_len=max_cache_len, **kwargs)

        def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache=None, cache_position=None):
            out = self.wrapped(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
            )
            if not use_cache:
                return out
            if input_ids.shape[1] > 1 and int(input_ids[0, -1].item()) == self.tool_out_close_id:
                self._phase = min(self._phase + 1, len(self._scripts[self._rollout_num]) - 1)
                self._idx = 0
            script = self._scripts[self._rollout_num][self._phase]
            tid = script[self._idx] if self._idx < len(script) else self.end_id
            if self._idx < len(script):
                self._idx += 1
            steered = torch.full(
                (1, 1, out.logits.shape[-1]),
                -100.0,
                dtype=out.logits.dtype,
                device=out.logits.device,
            )
            steered[0, 0, tid] = 100.0
            out.logits = steered
            return out

    wrapped_policy = _GRPOScriptedModel(inner, posttrain_tokenizer)
    before = inner.model.layers[0].self_attn.q_proj.weight.detach().clone()
    grpo = ToolGRPOTrainer(
        wrapped_policy,
        posttrain_tokenizer,
        config=GRPOConfig(
            group_size=2,
            max_new_tokens=64,
            max_tool_hops=1,
            temperature=0.0,
            max_steps=1,
            kl_beta=0.02,
            device="cpu",
            dtype="fp32",
        ),
        ref_model=ref_model,
    )
    runner = ToolLoopRunner(
        wrapped_policy,
        posttrain_tokenizer,
        max_new_tokens=64,
        max_tool_hops=1,
        temperature=0.0,
        device="cpu",
    )
    opt = torch.optim.AdamW(inner.parameters(), lr=1e-3)
    metrics = grpo.step([straw_item], opt, runner=runner)
    assert metrics["rollouts"] == 2.0
    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["mean_reward"] == pytest.approx((1.0 + 0.25) / 2.0)
    assert not torch.equal(before, inner.model.layers[0].self_attn.q_proj.weight)


def test_posttrain_stage_cli_dry_run_modes() -> None:
    from scripts.qna import posttrain_stage

    for mode in ("simpo", "dpo", "apo_zero", "grpo", "opd"):
        assert posttrain_stage.main(["--mode", mode, "--dry-run"]) == 0


def test_dapo_overlong_dynamic_sampling_bf16_opd_and_compile_decode(posttrain_tokenizer: Any) -> None:
    from trainlm.qna.posttrain import (
        OPDConfig,
        OnPolicyDistillationTrainer,
    )
    from trainlm.qna.tool_loop import ToolLoopTrace

    items = load_qna_eval_suite(Path("benchmarks/qna_eval_100.json"))
    straw_item = next(
        it for it in items if it["category"] == "python_trap" and "strawberry" in it["prompt"].lower()
    )
    overlong_trace = ToolLoopTrace(
        prompt=straw_item["prompt"],
        answer="There are 3 r letters in strawberry.",
        raw_assistant_text="There are 3 r letters in strawberry.",
        events=(),
        tool_hops=0,
        stopped_reason="max_new_tokens",
    )
    penalized = score_tool_rollout(straw_item, overlong_trace, overlong_penalty=0.25)
    assert penalized.overlong_penalty == pytest.approx(0.25)
    assert penalized.reward == pytest.approx(0.0)

    # Dynamic sampling skips zero-variance groups cleanly without NaN.
    policy_z = _tiny_model(len(posttrain_tokenizer), seed=11)
    runner_always_same = ToolLoopRunner(policy_z, posttrain_tokenizer, max_new_tokens=6, temperature=0.0)
    grpo_z = ToolGRPOTrainer(
        policy_z,
        posttrain_tokenizer,
        config=GRPOConfig(
            group_size=2,
            max_new_tokens=6,
            max_tool_hops=1,
            temperature=0.0,
            dynamic_sampling=True,
            clip_low=0.20,
            clip_high=0.28,
            device="cpu",
            dtype="fp32",
        ),
    )
    opt_z = torch.optim.AdamW(policy_z.parameters(), lr=1e-4)
    z_metrics = grpo_z.step([straw_item], opt_z, runner=runner_always_same)
    assert z_metrics["skipped_groups"] == 1.0
    assert z_metrics["kept_rollouts"] == 0.0

    # Explicit BF16 preference execution works cleanly on CPU.
    bf16_policy = _tiny_model(len(posttrain_tokenizer), seed=13)
    pref_bf16 = PreferenceStageTrainer(
        bf16_policy,
        posttrain_tokenizer,
        config=PreferenceConfig(
            mode="simpo",
            max_length=128,
            batch_size=2,
            max_steps=1,
            device="cpu",
            dtype="bf16",
        ),
    )
    assert next(pref_bf16.model.parameters()).dtype == torch.bfloat16
    bf16_summary = pref_bf16.train(build_builtin_preference_pairs())
    assert bf16_summary["steps"] == 1

    # On-Policy Distillation updates student parameters against frozen teacher.
    student = _tiny_model(len(posttrain_tokenizer), seed=21)
    teacher = _tiny_model(len(posttrain_tokenizer), seed=22)
    before_student = student.model.layers[0].self_attn.q_proj.weight.detach().clone()
    teacher_before = teacher.model.layers[0].self_attn.q_proj.weight.detach().clone()
    opd = OnPolicyDistillationTrainer(
        student,
        teacher,
        posttrain_tokenizer,
        config=OPDConfig(
            max_new_tokens=8,
            max_tool_hops=1,
            temperature=0.0,
            max_steps=1,
            learning_rate=1e-3,
            device="cpu",
            dtype="fp32",
        ),
    )
    opd_summary = opd.train([straw_item])
    assert opd_summary["mode"] == "opd"
    assert opd_summary["steps"] == 1
    assert not torch.equal(before_student, student.model.layers[0].self_attn.q_proj.weight)
    assert torch.equal(teacher_before, teacher.model.layers[0].self_attn.q_proj.weight)

    # compile_decode=True degrades safely on CPU/mock environments and runs end-to-end.
    runner_compiled = ToolLoopRunner(
        student,
        posttrain_tokenizer,
        max_new_tokens=6,
        max_tool_hops=1,
        temperature=0.0,
        compile_decode=True,
    )
    trace = runner_compiled.run("Count how many r letters are in strawberry.")
    assert trace.generated_tokens >= 1
