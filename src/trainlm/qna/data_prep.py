"""[DEPRECATED / LEGACY: active raw data prep moved to Dhiraj309/DataClean] Stage 1-3 dataset utilities, shard pulling, SFT sidecar encoding, and Stage 4/GRPO loaders."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import gzip
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
from typing import Any, Literal
import urllib.request
import warnings

from trainlm.data.writer import write_packed_binary_shard

ChatFormat = Literal["trainlm", "olmoe_native", "qwen3_coder_xml"]
VALID_CHAT_FORMATS: tuple[str, ...] = ("trainlm", "olmoe_native", "qwen3_coder_xml")

from .tokenizer import (
    ASSISTANT_TOKEN,
    END_TOKEN,
    EOS_TOKEN,
    PYTHON_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    SEARCH_CLOSE_TOKEN,
    SEARCH_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    USER_TOKEN,
)

# Default Stage 1 subsets provide direct inline text without external S3 fetches.
# Note: HuggingFaceTB/smollm-corpus 'python-edu' stores only blob_id metadata and
# requires explicit Software Heritage S3 resolution (fetch_python_edu_from_s3=True).
STAGE1_SMOLLM_SUBSETS: tuple[tuple[str, str, float], ...] = (
    ("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", 0.65),
    ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.35),
)
SMOLLM_PYTHON_EDU_SUBSET: tuple[str, str] = ("HuggingFaceTB/smollm-corpus", "python-edu")
SOFTWARE_HERITAGE_S3_BASE = "https://softwareheritage.s3.amazonaws.com/content"
NEMOTRON_CLIMBMIX_REPO = "nvidia/Nemotron-ClimbMix"

FINEPDFS_DCLM_FINEWEB_REPO = "HuggingFaceFW/finepdfs_edu_50BT-dclm_30BT-fineweb_edu_20BT-shuffled"
FINEPHRASE_REPO = "HuggingFaceFW/finephrase"
STARCODERDATA_REPO = "bigcode/starcoderdata"
FINEMATH_REPO = "HuggingFaceTB/finemath"
SMOLTALK2_REPO = "HuggingFaceTB/smoltalk2"
SWALLOW_MATH_V2_REPO = "tokyotech-llm/swallow-math-v2"
SWALLOW_CODE_V2_REPO = "tokyotech-llm/swallow-code-v2"

DEFAULT_SMOLTALK2_MAX_CHARS = 14_000
DEFAULT_SMOLTALK2_MAX_TOKENS = 3_800
SMOLTALK2_SFT_ENGLISH_ALLOWLIST: tuple[str, ...] = (
    "smoltalk-smollm3_everyday-conversations_no_think",
    "smoltalk-smollm3_systemchats-30k_no_think",
    "tulu-3-sft-personas-instruction-following_no_think",
    "hermes-function-calling-v1_no_think",
    "xlam-traces_no_think",
    "smoltalk-smollm3_smol-magpie-ultra_no_think",
    "table-gpt_no_think",
    "Mixture-of-Thoughts_science_no_think",
    "OpenThoughts3-1.2M_no_think",
    "OpenHermes-2.5_no_think",
    "smoltalk-smollm3_smol-rewrite_no_think",
    "smoltalk-smollm3_smol-summarize_no_think",
)
SMOLTALK2_MID_EXCLUDED_TOKENS: tuple[str, ...] = (
    "reasoning_r1",
    "openthoughts3",
    "multilingual",
    "longalign",
)


@dataclass(frozen=True, slots=True)
class CorpusSourceSpec:
    """Declarative weighted Hugging Face streaming source."""

    repo_id: str
    config_name: str | None = None
    data_dir: str | None = None
    split: str = "train"
    weight: float = 1.0
    text_columns: tuple[str, ...] = ("text", "content")
    gated: bool = False
    is_code: bool = False
    is_python: bool = False
    format_messages: bool = False
    min_chars: int | None = None
    max_chars: int | None = None
    exclude_think: bool = False


@dataclass(frozen=True, slots=True)
class PackedShardSummary:
    stage: str
    output_dir: Path
    manifest_paths: tuple[Path, ...]
    total_tokens: int
    total_documents: int
    has_sidecars: bool
    next_shard_index: int = 0


def _encode_text_no_special(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]


def _special_token_id(tokenizer: Any, token: str) -> int:
    vocab = tokenizer.get_vocab()
    if token not in vocab:
        raise ValueError(f"Tokenizer missing required special token {token!r}.")
    return int(vocab[token])


def pack_token_documents_to_shards(
    token_documents: Iterable[Sequence[int]],
    output_dir: str | Path,
    *,
    vocab_size: int,
    shard_prefix: str = "shard",
    shard_tokens: int = 50_000_000,
    max_total_tokens: int | None = None,
    target_id_documents: Iterable[Sequence[int]] | None = None,
    loss_mask_documents: Iterable[Sequence[int]] | None = None,
    stage: str = "stage1",
    start_shard_index: int = 0,
    flush_every_shards: int | None = None,
    on_shard_batch: Callable[[list[Path], int, int, int], None] | None = None,
) -> PackedShardSummary:
    """Pack token (and optional TokenSidecar) documents into checksummed uint32 shards."""
    if shard_tokens < 1:
        raise ValueError("shard_tokens must be >= 1.")
    if max_total_tokens is not None and max_total_tokens < 1:
        raise ValueError("max_total_tokens must be >= 1 when provided.")
    if start_shard_index < 0:
        raise ValueError("start_shard_index must be >= 0.")
    if flush_every_shards is not None and flush_every_shards < 1:
        raise ValueError("flush_every_shards must be >= 1 when provided.")

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    target_iter = iter(target_id_documents) if target_id_documents is not None else None
    mask_iter = iter(loss_mask_documents) if loss_mask_documents is not None else None

    shard_docs: list[list[int]] = []
    shard_targets: list[list[int]] = []
    shard_masks: list[list[int]] = []
    shard_token_count = 0
    shard_index = int(start_shard_index)
    total_tokens = 0
    total_documents = 0
    manifests: list[Path] = []
    pending_batch: list[Path] = []

    def _emit_batch() -> None:
        if on_shard_batch is not None and pending_batch:
            on_shard_batch(list(pending_batch), shard_index, total_tokens, total_documents)
        pending_batch.clear()

    def _flush() -> None:
        nonlocal shard_index, shard_token_count
        if not shard_docs:
            return
        manifest_path = write_packed_binary_shard(
            shard_docs,
            root,
            shard_id=f"{shard_prefix}_{shard_index:05d}",
            vocab_size=vocab_size,
            target_id_documents=shard_targets if target_iter is not None else None,
            loss_mask_documents=shard_masks if mask_iter is not None else None,
        )
        manifests.append(manifest_path)
        pending_batch.append(manifest_path)
        shard_docs.clear()
        shard_targets.clear()
        shard_masks.clear()
        shard_token_count = 0
        shard_index += 1
        if flush_every_shards is not None and len(pending_batch) >= flush_every_shards:
            _emit_batch()

    for doc in token_documents:
        doc_ids = [int(t) for t in doc]
        target_doc = [int(t) for t in next(target_iter)] if target_iter is not None else None
        mask_doc = [int(t) for t in next(mask_iter)] if mask_iter is not None else None
        if not doc_ids:
            continue
        if max_total_tokens is not None and total_tokens >= max_total_tokens:
            break
        if shard_docs and shard_token_count + len(doc_ids) > shard_tokens:
            _flush()
        shard_docs.append(doc_ids)
        if target_doc is not None:
            shard_targets.append(target_doc)
        if mask_doc is not None:
            shard_masks.append(mask_doc)
        shard_token_count += len(doc_ids)
        total_tokens += len(doc_ids)
        total_documents += 1
        if max_total_tokens is not None and total_tokens >= max_total_tokens:
            break

    _flush()
    _emit_batch()
    if not manifests:
        raise ValueError("No non-empty documents were produced for shard packing.")

    return PackedShardSummary(
        stage=stage,
        output_dir=root,
        manifest_paths=tuple(manifests),
        total_tokens=total_tokens,
        total_documents=total_documents,
        has_sidecars=(target_iter is not None or mask_iter is not None),
        next_shard_index=shard_index,
    )


def pack_stage1_texts_to_shards(
    texts: Iterable[str],
    tokenizer: Any,
    output_dir: str | Path,
    *,
    vocab_size: int | None = None,
    shard_tokens: int = 50_000_000,
    max_total_tokens: int | None = None,
    shard_prefix: str = "stage1",
    stage: str = "stage1",
    start_shard_index: int = 0,
    flush_every_shards: int | None = None,
    on_shard_batch: Callable[[list[Path], int, int, int], None] | None = None,
) -> PackedShardSummary:
    """Tokenize and pack plain-text documents with trailing EOS boundaries."""
    eos_id = int(tokenizer.eos_token_id)
    resolved_vocab = int(vocab_size if vocab_size is not None else len(tokenizer))

    def _doc_stream() -> Iterator[list[int]]:
        for raw in texts:
            text = str(raw).strip()
            if not text:
                continue
            ids = _encode_text_no_special(tokenizer, text)
            if not ids:
                continue
            if ids[-1] != eos_id:
                ids.append(eos_id)
            yield ids

    return pack_token_documents_to_shards(
        _doc_stream(),
        output_dir,
        vocab_size=resolved_vocab,
        shard_prefix=shard_prefix,
        shard_tokens=shard_tokens,
        max_total_tokens=max_total_tokens,
        stage=stage,
        start_shard_index=start_shard_index,
        flush_every_shards=flush_every_shards,
        on_shard_batch=on_shard_batch,
    )


def format_stage2_conversation(
    messages: Sequence[Mapping[str, Any]],
    *,
    include_eos: bool = True,
) -> str:
    """Format a Stage 2 chat or tool-trace trajectory into reserved Q&A delimiters."""
    parts: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        if role == "user":
            parts.append(f"{USER_TOKEN}{content}{END_TOKEN}")
        elif role == "tool_out":
            parts.append(f"{TOOL_OUT_OPEN_TOKEN}{content}{TOOL_OUT_CLOSE_TOKEN}")
        elif role == "assistant":
            parts.append(f"{ASSISTANT_TOKEN}{content}{END_TOKEN}")
        else:
            parts.append(f"{USER_TOKEN}{content}{END_TOKEN}")
    if include_eos:
        parts.append(EOS_TOKEN)
    return "".join(parts)


def _encode_special_or_text_token(tokenizer: Any, token: str) -> list[int]:
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    if token in vocab:
        return [int(vocab[token])]
    return _encode_text_no_special(tokenizer, token)


def _longest_common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _render_qwen3_coder_xml_fallback(
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = False,
) -> str:
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "tool":
            parts.append(
                f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
            )
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _render_qwen3_coder_messages(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    add_generation_prompt: bool = False,
) -> str:
    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    if callable(apply_fn) and getattr(tokenizer, "chat_template", None):
        try:
            rendered = apply_fn(
                list(messages),
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
            if isinstance(rendered, str) and (rendered or not messages):
                return rendered
        except Exception:
            pass
    return _render_qwen3_coder_xml_fallback(
        messages, add_generation_prompt=add_generation_prompt
    )


def _encode_olmoe_native_trajectory(
    turns: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    include_document_eos: bool = True,
) -> tuple[list[int], list[int], list[int]]:
    """Encode OLMoE native format ``<|endoftext|><|user|>\\n...\\n<|assistant|>\\n...<|endoftext|>``."""
    olmoe_eos_str = "<|endoftext|>"
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    eos_id_attr = getattr(tokenizer, "eos_token_id", None)
    if olmoe_eos_str in vocab:
        eos_toks = [int(vocab[olmoe_eos_str])]
    elif eos_id_attr is not None:
        eos_toks = [int(eos_id_attr)]
    else:
        eos_toks = _encode_text_no_special(tokenizer, olmoe_eos_str)

    input_ids: list[int] = []
    target_ids: list[int] = []
    loss_mask: list[int] = []

    def _append_masked(tokens: Sequence[int], supervise: bool) -> None:
        if supervise:
            for tok in tokens:
                tid = int(tok)
                input_ids.append(tid)
                target_ids.append(tid)
                loss_mask.append(1)
        else:
            for tok in tokens:
                input_ids.append(int(tok))
                target_ids.append(-100)
                loss_mask.append(0)

    if turns and eos_toks:
        _append_masked(eos_toks, False)

    prev_role: str | None = None
    for idx, turn in enumerate(turns):
        raw_role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", ""))
        next_role = (
            str(turns[idx + 1].get("role", "")).strip().lower()
            if idx + 1 < len(turns)
            else None
        )
        if raw_role == "system":
            _append_masked(_encode_special_or_text_token(tokenizer, "<|system|>"), False)
            _append_masked(_encode_text_no_special(tokenizer, f"\n{content}\n"), False)
            prev_role = "system"
        elif raw_role == "user":
            _append_masked(_encode_special_or_text_token(tokenizer, USER_TOKEN), False)
            _append_masked(_encode_text_no_special(tokenizer, f"\n{content}\n"), False)
            prev_role = "user"
        elif raw_role in {"tool", "tool_out", "observation"}:
            _append_masked(
                _encode_text_no_special(tokenizer, f"\n<tool_output>\n{content}\n</tool_output>\n"),
                False,
            )
            prev_role = "tool_out"
        elif raw_role == "assistant":
            if prev_role != "tool_out":
                _append_masked(_encode_special_or_text_token(tokenizer, ASSISTANT_TOKEN), False)
                _append_masked(_encode_text_no_special(tokenizer, "\n"), False)
            body_ids = _encode_text_no_special(tokenizer, content)
            _append_masked(body_ids, True)
            explicit_end = turn.get("end")
            should_end = (
                bool(explicit_end)
                if explicit_end is not None
                else (next_role not in {"tool", "tool_out", "observation"})
            )
            if should_end and eos_toks:
                if len(body_ids) < len(eos_toks) or body_ids[-len(eos_toks) :] != eos_toks:
                    _append_masked(eos_toks, True)
                if next_role is not None:
                    _append_masked(_encode_text_no_special(tokenizer, "\n"), False)
            prev_role = "assistant"
        else:
            raise ValueError(f"Unsupported SFT turn role {raw_role!r}.")

    if include_document_eos and eos_toks:
        if len(input_ids) < len(eos_toks) or input_ids[-len(eos_toks) :] != eos_toks:
            _append_masked(eos_toks, False)

    return input_ids, target_ids, loss_mask


def _encode_qwen3_coder_xml_trajectory(
    turns: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    include_document_eos: bool = True,
) -> tuple[list[int], list[int], list[int]]:
    """Encode Qwen3-Coder ChatML + XML tool trajectory with prefix-diffed assistant-only mask."""
    messages: list[dict[str, str]] = []
    for turn in turns:
        raw_role = str(turn.get("role", "")).strip().lower()
        content = str(turn.get("content", ""))
        if raw_role == "system":
            role = "system"
        elif raw_role == "user":
            role = "user"
        elif raw_role in {"tool", "tool_out", "observation"}:
            role = "tool"
        elif raw_role == "assistant":
            role = "assistant"
        else:
            raise ValueError(f"Unsupported SFT turn role {raw_role!r}.")
        messages.append({"role": role, "content": content})

    if not messages:
        return [], [], []

    full_text = _render_qwen3_coder_messages(
        tokenizer, messages, add_generation_prompt=False
    )
    full_ids = _encode_text_no_special(tokenizer, full_text)
    target_ids = [-100] * len(full_ids)
    loss_mask = [0] * len(full_ids)

    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    im_end_id = int(vocab["<|im_end|>"]) if "<|im_end|>" in vocab else None

    for idx, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prefix_text = _render_qwen3_coder_messages(
            tokenizer, messages[:idx], add_generation_prompt=True
        )
        upto_text = _render_qwen3_coder_messages(
            tokenizer, messages[: idx + 1], add_generation_prompt=False
        )
        prefix_ids = _encode_text_no_special(tokenizer, prefix_text)
        upto_ids = _encode_text_no_special(tokenizer, upto_text)

        start = _longest_common_prefix_len(full_ids, prefix_ids)
        end = _longest_common_prefix_len(full_ids, upto_ids)

        # Exclude trailing inter-turn newline after <|im_end|> from assistant supervision.
        if (
            im_end_id is not None
            and end - start >= 2
            and full_ids[end - 1] != im_end_id
            and full_ids[end - 2] == im_end_id
        ):
            end -= 1

        for pos in range(start, end):
            target_ids[pos] = int(full_ids[pos])
            loss_mask[pos] = 1

    if include_document_eos:
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None and (not full_ids or full_ids[-1] != int(eos_id)):
            full_ids.append(int(eos_id))
            target_ids.append(-100)
            loss_mask.append(0)

    return full_ids, target_ids, loss_mask


def encode_sft_trajectory(
    turns: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_length: int = 2048,
    include_document_eos: bool = True,
    skip_if_exceeds_max_length: bool = True,
    chat_format: ChatFormat = "trainlm",
) -> dict[str, list[int]] | None:
    """Encode a multi-turn Stage 3 SFT trajectory with strict TokenSidecar masking.

    Supports ``chat_format="trainlm"`` (default), ``"olmoe_native"``, and
    ``"qwen3_coder_xml"`` without mutating or resizing pretrained HF vocabularies.

    Invariants (``chat_format="trainlm"``):
    - All ``<|user|>...<|end|>`` prompt tokens receive ``loss_mask=0``, ``target_id=-100``.
    - All ``<|tool_out|>...</|tool_out|>`` tokens receive ``loss_mask=0``, ``target_id=-100``.
    - The ``<|assistant|>`` role header receives ``loss_mask=0``, ``target_id=-100``.
    - Assistant tool calls, assistant answers, and assistant ``<|end|>`` receive
      ``loss_mask=1`` and ``target_id=token_id``.
    - Trailing document ``<|eos|>`` boundary receives ``loss_mask=0``, ``target_id=-100``.
    - By default (``skip_if_exceeds_max_length=True``), trajectories longer than
      ``max_length`` return ``None`` rather than being truncated mid-turn.
    """
    if chat_format not in VALID_CHAT_FORMATS:
        raise ValueError(
            f"Unsupported chat_format={chat_format!r}; expected one of {VALID_CHAT_FORMATS}."
        )
    if max_length < 2:
        raise ValueError("max_length must be >= 2.")

    if chat_format == "olmoe_native":
        input_ids, target_ids, loss_mask = _encode_olmoe_native_trajectory(
            turns,
            tokenizer,
            include_document_eos=include_document_eos,
        )
    elif chat_format == "qwen3_coder_xml":
        input_ids, target_ids, loss_mask = _encode_qwen3_coder_xml_trajectory(
            turns,
            tokenizer,
            include_document_eos=include_document_eos,
        )
    else:
        user_id = _special_token_id(tokenizer, USER_TOKEN)
        assistant_id = _special_token_id(tokenizer, ASSISTANT_TOKEN)
        tool_open_id = _special_token_id(tokenizer, TOOL_OUT_OPEN_TOKEN)
        tool_close_id = _special_token_id(tokenizer, TOOL_OUT_CLOSE_TOKEN)
        end_id = _special_token_id(tokenizer, END_TOKEN)
        eos_id = int(tokenizer.eos_token_id)

        input_ids = []
        target_ids = []
        loss_mask = []

        def _append_masked(tokens: Sequence[int], supervise: bool) -> None:
            if supervise:
                for tok in tokens:
                    tid = int(tok)
                    input_ids.append(tid)
                    target_ids.append(tid)
                    loss_mask.append(1)
            else:
                for tok in tokens:
                    input_ids.append(int(tok))
                    target_ids.append(-100)
                    loss_mask.append(0)

        prev_role: str | None = None
        for idx, turn in enumerate(turns):
            role = str(turn.get("role", "")).strip().lower()
            content = str(turn.get("content", ""))
            if role == "user":
                _append_masked([user_id], False)
                _append_masked(_encode_text_no_special(tokenizer, content), False)
                _append_masked([end_id], False)
            elif role == "tool_out":
                _append_masked([tool_open_id], False)
                _append_masked(_encode_text_no_special(tokenizer, content), False)
                _append_masked([tool_close_id], False)
            elif role == "assistant":
                if prev_role != "tool_out":
                    _append_masked([assistant_id], False)
                body_ids = _encode_text_no_special(tokenizer, content)
                _append_masked(body_ids, True)
                next_role = (
                    str(turns[idx + 1].get("role", "")).strip().lower()
                    if idx + 1 < len(turns)
                    else None
                )
                explicit_end = turn.get("end")
                should_end = (
                    bool(explicit_end)
                    if explicit_end is not None
                    else (next_role != "tool_out")
                )
                if should_end and (not body_ids or body_ids[-1] != end_id):
                    _append_masked([end_id], True)
            else:
                raise ValueError(f"Unsupported SFT turn role {role!r}.")
            prev_role = role

        if include_document_eos:
            _append_masked([eos_id], False)

    if len(input_ids) > max_length:
        if skip_if_exceeds_max_length:
            return None
        input_ids = input_ids[:max_length]
        target_ids = target_ids[:max_length]
        loss_mask = loss_mask[:max_length]

    if not input_ids or sum(loss_mask[1:]) == 0:
        return None
    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "loss_mask": loss_mask,
    }


def pack_stage3_sft_trajectories(
    trajectories: Iterable[Sequence[Mapping[str, Any]]],
    tokenizer: Any,
    output_dir: str | Path,
    *,
    max_length: int = 2048,
    vocab_size: int | None = None,
    shard_tokens: int = 10_000_000,
    skip_if_exceeds_max_length: bool = True,
    chat_format: ChatFormat = "trainlm",
) -> PackedShardSummary:
    """Pack Stage 3 multi-turn tool-use trajectories into TokenSidecar shards."""
    resolved_vocab = int(vocab_size if vocab_size is not None else len(tokenizer))
    encoded_inputs: list[list[int]] = []
    encoded_targets: list[list[int]] = []
    encoded_masks: list[list[int]] = []

    for turns in trajectories:
        item = encode_sft_trajectory(
            turns,
            tokenizer,
            max_length=max_length,
            skip_if_exceeds_max_length=skip_if_exceeds_max_length,
            chat_format=chat_format,
        )
        if item is None:
            continue
        encoded_inputs.append(item["input_ids"])
        encoded_targets.append(item["target_ids"])
        encoded_masks.append(item["loss_mask"])

    return pack_token_documents_to_shards(
        encoded_inputs,
        output_dir,
        vocab_size=resolved_vocab,
        shard_prefix="stage3_sft",
        shard_tokens=shard_tokens,
        target_id_documents=encoded_targets,
        loss_mask_documents=encoded_masks,
        stage="stage3",
    )


def build_builtin_stage2_traces() -> list[list[dict[str, str]]]:
    """Return lightweight synthetic Stage 2 tool-delimiter seed traces."""
    return [
        [
            {"role": "user", "content": "Explain why HTTP 429 happens."},
            {
                "role": "assistant",
                "content": "HTTP 429 Too Many Requests means a client exceeded a server rate limit within a given time window.",
            },
        ],
        [
            {"role": "user", "content": "How many r's are in strawberry?"},
            {
                "role": "assistant",
                "content": f'{PYTHON_OPEN_TOKEN}print("strawberry".lower().count("r")){PYTHON_CLOSE_TOKEN}',
            },
            {"role": "tool_out", "content": "3"},
            {"role": "assistant", "content": "There are 3 occurrences of 'r' in strawberry."},
        ],
        [
            {"role": "user", "content": "What is the boiling point of ethanol in Celsius?"},
            {
                "role": "assistant",
                "content": f"{SEARCH_OPEN_TOKEN}boiling point of ethanol Celsius{SEARCH_CLOSE_TOKEN}",
            },
            {
                "role": "tool_out",
                "content": "[1] Chemistry Reference: Ethanol boils at 78.37 C at standard pressure.",
            },
            {
                "role": "assistant",
                "content": "Ethanol boils at 78.37 degrees Celsius at standard atmospheric pressure.",
            },
        ],
    ]


def build_builtin_stage3_trajectories() -> list[dict[str, Any]]:
    """Return deterministic Stage 3 seed trajectories covering all 4 tool behaviors."""
    return [
        {
            "category": "direct_chat",
            "turns": [
                {"role": "user", "content": "Summarize the purpose of RMSNorm in transformers."},
                {
                    "role": "assistant",
                    "content": "RMSNorm normalizes activations by their root mean square without subtracting the mean, keeping scaling stable with less overhead than LayerNorm.",
                },
            ],
        },
        {
            "category": "web_search",
            "turns": [
                {"role": "user", "content": "Which planet in the Solar System has the highest surface gravity after Jupiter?"},
                {
                    "role": "assistant",
                    "content": f"{SEARCH_OPEN_TOKEN}planet highest surface gravity after Jupiter{SEARCH_CLOSE_TOKEN}",
                },
                {
                    "role": "tool_out",
                    "content": "[1] Planetary Fact Sheet: Neptune has a surface gravity of about 11.15 m/s^2, second among Solar System planets after Jupiter (24.79 m/s^2).",
                },
                {
                    "role": "assistant",
                    "content": "Neptune has the second-highest surface gravity among Solar System planets at about 11.15 m/s^2, following Jupiter.",
                },
            ],
        },
        {
            "category": "python_exec",
            "turns": [
                {"role": "user", "content": "Count the number of 'r' letters in 'strawberry'."},
                {
                    "role": "assistant",
                    "content": f'{PYTHON_OPEN_TOKEN}print("strawberry".lower().count("r")){PYTHON_CLOSE_TOKEN}',
                },
                {"role": "tool_out", "content": "3"},
                {
                    "role": "assistant",
                    "content": "The word 'strawberry' contains 3 'r' letters.",
                },
            ],
        },
        {
            "category": "abstention",
            "turns": [
                {"role": "user", "content": "What was the exact Q3 revenue of Acme Widget Corp in 2024?"},
                {
                    "role": "assistant",
                    "content": f"{SEARCH_OPEN_TOKEN}Acme Widget Corp Q3 2024 exact revenue{SEARCH_CLOSE_TOKEN}",
                },
                {
                    "role": "tool_out",
                    "content": "[1] Acme Widget Corp History: Founded in 1998 in Ohio, Acme Widget Corp manufactures industrial fasteners and opened a warehouse in 2022.",
                },
                {
                    "role": "assistant",
                    "content": "I cannot determine Acme Widget Corp's Q3 2024 revenue because the retrieved results do not contain financial figures.",
                },
            ],
        },
    ]


def fetch_software_heritage_blob(
    blob_id: str,
    *,
    timeout_s: float = 10.0,
) -> str | None:
    """Fetch gzip-compressed source text for a Software Heritage ``blob_id``."""
    cleaned = str(blob_id).strip()
    if not cleaned:
        return None
    url = f"{SOFTWARE_HERITAGE_S3_BASE}/{cleaned}"
    req = urllib.request.Request(url, headers={"User-Agent": "TrainLM-QnA/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            raw = resp.read()
        try:
            decoded = gzip.decompress(raw)
        except OSError:
            decoded = raw
        text = decoded.decode("utf-8", errors="replace").strip()
        return text or None
    except Exception:
        return None


def stream_stage1_corpus(
    *,
    max_documents_per_source: int = 100_000,
    include_climb_mix: bool = False,
    allow_noncommercial: bool = False,
    include_python_edu: bool = False,
    fetch_python_edu_from_s3: bool = False,
    swh_fetcher: Callable[[str], str | None] | None = None,
) -> Iterator[str]:
    """Stream Stage 1 English pretraining documents from Hugging Face datasets.

    By default streams direct-text subsets from ``HuggingFaceTB/smollm-corpus``
    (``fineweb-edu-dedup`` + ``cosmopedia-v2``). ``python-edu`` contains only
    ``blob_id`` metadata without inline ``text`` and is disabled unless both
    ``include_python_edu=True`` and ``fetch_python_edu_from_s3=True`` (or an
    explicit ``swh_fetcher``) are provided.
    """
    if include_climb_mix and not allow_noncommercial:
        raise ValueError(
            f"{NEMOTRON_CLIMBMIX_REPO} requires explicit --allow-noncommercial confirmation."
        )
    if include_python_edu and not fetch_python_edu_from_s3 and swh_fetcher is None:
        raise ValueError(
            "HuggingFaceTB/smollm-corpus 'python-edu' stores blob_id metadata without inline text; "
            "pass fetch_python_edu_from_s3=True (--include-python-edu-s3) or provide swh_fetcher."
        )
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Streaming Stage 1 datasets requires the 'datasets' package. "
            "Install `trainlm[pretraining]` or `pip install datasets`."
        ) from exc

    sources: list[tuple[str, str | None]] = [
        (repo, subset) for repo, subset, _weight in STAGE1_SMOLLM_SUBSETS
    ]
    if include_python_edu:
        sources.append(SMOLLM_PYTHON_EDU_SUBSET)
    if include_climb_mix:
        sources.append((NEMOTRON_CLIMBMIX_REPO, None))

    active_fetcher = (
        swh_fetcher
        if swh_fetcher is not None
        else (fetch_software_heritage_blob if fetch_python_edu_from_s3 else None)
    )

    for repo, subset in sources:
        ds = (
            load_dataset(repo, subset, split="train", streaming=True)
            if subset is not None
            else load_dataset(repo, split="train", streaming=True)
        )
        emitted = 0
        consecutive_metadata_only = 0
        for row in ds:
            text = row.get("text") or row.get("content") or ""
            text_str = str(text).strip()
            if not text_str and row.get("blob_id"):
                if active_fetcher is not None:
                    fetched = active_fetcher(str(row["blob_id"]))
                    text_str = fetched.strip() if fetched else ""
                else:
                    consecutive_metadata_only += 1
                    if consecutive_metadata_only >= 10 and emitted == 0:
                        warnings.warn(
                            f"Skipping metadata-only source {repo}/{subset}: rows contain 'blob_id' "
                            "without inline 'text'/'content' and SWH S3 fetching is disabled.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        break
                    continue
            if not text_str:
                continue
            consecutive_metadata_only = 0
            yield text_str
            emitted += 1
            if emitted >= max_documents_per_source:
                break


def stream_stage2_smoltalk_documents(
    *,
    dataset_id: str = "HuggingFaceTB/smoltalk",
    dataset_config: str | None = "all",
    max_conversations: int = 50_000,
) -> Iterator[str]:
    """Stream formatted Stage 2 conversational documents from smoltalk plus seed tool traces."""
    for trace in build_builtin_stage2_traces():
        yield format_stage2_conversation(trace, include_eos=True)

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Streaming Stage 2 datasets requires the 'datasets' package. "
            "Install `trainlm[pretraining]` or `pip install datasets`."
        ) from exc

    ds = (
        load_dataset(dataset_id, dataset_config, split="train", streaming=True)
        if dataset_config is not None
        else load_dataset(dataset_id, split="train", streaming=True)
    )
    emitted = 0
    for row in ds:
        messages = row.get("messages")
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
            continue
        formatted = format_stage2_conversation(messages, include_eos=True)
        if formatted:
            yield formatted
            emitted += 1
            if emitted >= max_conversations:
                break


def _resolve_hf_token(hf_token: str | None = None) -> str | None:
    if hf_token is not None and str(hf_token).strip():
        return str(hf_token).strip()
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return env_tok.strip() if env_tok and env_tok.strip() else None


def _is_auth_or_gated_error(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "gated" in name
        or "gated" in msg
        or "401" in msg
        or "403" in msg
        or "unauthorized" in msg
        or "must be authenticated" in msg
        or "access to dataset" in msg
    )


def _open_streaming_dataset(
    spec: CorpusSourceSpec,
    *,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Any:
    if loader_fn is None:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError(
                "Streaming Hugging Face datasets requires the 'datasets' package. "
                "Install `trainlm[pretraining]` or `pip install datasets`."
            ) from exc
        active_loader = load_dataset
    else:
        active_loader = loader_fn

    token = _resolve_hf_token(hf_token)
    kwargs: dict[str, Any] = {"split": spec.split, "streaming": True}
    if spec.data_dir is not None:
        kwargs["data_dir"] = spec.data_dir
    if token is not None:
        kwargs["token"] = token

    try:
        if spec.config_name is not None:
            return active_loader(spec.repo_id, spec.config_name, **kwargs)
        return active_loader(spec.repo_id, **kwargs)
    except Exception as exc:
        if _is_auth_or_gated_error(exc):
            raise PermissionError(
                f"Dataset {spec.repo_id!r} is gated or requires authentication. "
                f"Accept dataset terms at https://huggingface.co/datasets/{spec.repo_id} "
                "and pass --hf-token <TOKEN> (or set HF_TOKEN / run `huggingface-cli login`)."
            ) from exc
        raise


_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"(?:accept|manage|reject)\s+(?:all\s+)?cookies?|"
    r"this website uses cookies|"
    r"we use cookies|"
    r"(?:please\s+)?enable\s+javascript|"
    r"javascript\s+is\s+(?:required|disabled)|"
    r"privacy\s+policy\s*(?:\||$)|"
    r"terms\s+(?:of\s+(?:use|service)|&\s*conditions)|"
    r"all\s+rights\s+reserved\.?|"
    r"subscribe\s+to\s+(?:our\s+)?newsletter|"
    r"cookie\s+(?:policy|preferences|settings)|"
    r"skip\s+to\s+(?:main\s+)?content"
    r").*$",
    re.IGNORECASE,
)
_WORD_TOKEN_RE = re.compile(r"[a-z0-9_]+")
DEFAULT_EVAL_BENCHMARK_PATH = Path(__file__).resolve().parents[3] / "benchmarks" / "qna_eval_100.json"


def strip_web_boilerplate(text: str) -> str:
    """Remove common cookie, JS-warning, and footer boilerplate lines."""
    kept_lines: list[str] = []
    for line in str(text).splitlines():
        if _BOILERPLATE_LINE_RE.match(line):
            continue
        kept_lines.append(line)
    return "\n".join(kept_lines).strip()


def duplicate_line_ratio(text: str) -> float:
    """Return fraction of repeated non-empty lines in ``text``."""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    if len(lines) < 2:
        return 0.0
    return 1.0 - (len(set(lines)) / len(lines))


def repeated_ngram_ratio(text: str, *, n: int = 5) -> float:
    """Return fraction of repeated whitespace/word ``n``-grams in ``text``."""
    if n < 1:
        raise ValueError("n must be >= 1.")
    tokens = str(text).lower().split()
    if len(tokens) < n:
        return 0.0
    total = len(tokens) - n + 1
    grams = {tuple(tokens[i : i + n]) for i in range(total)}
    return 1.0 - (len(grams) / total)


def passes_python_syntax_filter(text: str) -> bool:
    """Return True when ``text`` parses/compiles cleanly as Python source."""
    src = str(text)
    if not src.strip():
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            compile(src, "<trainlm-py-filter>", "exec")
        return True
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return False


def passes_code_quality_filter(
    text: str,
    *,
    max_line_len: int = 500,
    min_alnum_ratio: float = 0.20,
    check_python_syntax: bool = False,
) -> bool:
    """Reject minified/binary-like code blobs, punctuation artifacts, and broken Python."""
    lines = str(text).splitlines()
    if any(len(line) > max_line_len for line in lines):
        return False
    non_ws = "".join(ch for ch in str(text) if not ch.isspace())
    if not non_ws:
        return False
    alnum = sum(1 for ch in non_ws if ch.isalnum())
    if (alnum / len(non_ws)) < float(min_alnum_ratio):
        return False
    if check_python_syntax and not passes_python_syntax_filter(text):
        return False
    return True


def clean_and_filter_document(
    text: str,
    *,
    is_code: bool = False,
    is_python: bool = False,
    min_chars: int = 150,
    max_chars: int = 200_000,
    max_dup_line_ratio: float = 0.5,
    max_rep_5gram_ratio: float = 0.3,
    max_code_line_len: int = 500,
    min_code_alnum_ratio: float = 0.20,
) -> str | None:
    """Strip web boilerplate and reject repetitive, truncated, or corrupted documents."""
    cleaned = strip_web_boilerplate(text) if not is_code else str(text).strip()
    if len(cleaned) < int(min_chars):
        return None
    if max_chars > 0 and len(cleaned) > int(max_chars):
        cleaned = cleaned[: int(max_chars)].rstrip()
    if duplicate_line_ratio(cleaned) > float(max_dup_line_ratio):
        return None
    if repeated_ngram_ratio(cleaned, n=5) > float(max_rep_5gram_ratio):
        return None
    if is_code and not passes_code_quality_filter(
        cleaned,
        max_line_len=max_code_line_len,
        min_alnum_ratio=min_code_alnum_ratio,
        check_python_syntax=bool(is_python),
    ):
        return None
    return cleaned


def normalize_decontam_tokens(text: str) -> list[str]:
    """Normalize text into lowercase alphanumeric tokens for n-gram decontamination."""
    return _WORD_TOKEN_RE.findall(str(text).lower())


def build_eval_13gram_index(
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    *,
    extra_texts: Iterable[str] = (),
    ngram_size: int = 13,
) -> tuple[set[tuple[str, ...]], set[str]]:
    """Build (13-gram set, normalized exact-prompt set) from Q&A benchmark items."""
    texts: list[str] = [str(t) for t in extra_texts if str(t).strip()]
    exact_prompts: set[str] = set()
    if eval_path is not None:
        target = Path(eval_path).expanduser().resolve()
        if target.is_file():
            payload = json.loads(target.read_text(encoding="utf-8"))
            items = payload.get("items") if isinstance(payload, dict) else payload
            if isinstance(items, list):
                for item in items:
                    if not isinstance(item, Mapping):
                        continue
                    prompt = str(item.get("prompt", "")).strip()
                    if prompt:
                        texts.append(prompt)
                        norm_p = " ".join(normalize_decontam_tokens(prompt))
                        if len(norm_p.split()) >= 4:
                            exact_prompts.add(norm_p)
                    for res in item.get("mock_search_results") or ():
                        if isinstance(res, Mapping):
                            snip = str(res.get("snippet", "")).strip()
                            if snip:
                                texts.append(snip)

    grams: set[tuple[str, ...]] = set()
    for txt in texts:
        toks = normalize_decontam_tokens(txt)
        if len(toks) >= ngram_size:
            for i in range(len(toks) - ngram_size + 1):
                grams.add(tuple(toks[i : i + ngram_size]))
    return grams, exact_prompts


def has_ngram_overlap(
    text: str,
    ngram_index: set[tuple[str, ...]],
    *,
    exact_prompts: set[str] | None = None,
    ngram_size: int = 13,
) -> bool:
    """Return True if ``text`` matches any benchmark 13-gram or normalized prompt."""
    toks = normalize_decontam_tokens(text)
    if exact_prompts:
        norm = " ".join(toks)
        if norm in exact_prompts:
            return True
        padded_norm = f" {norm} "
        if any(f" {ep} " in padded_norm for ep in exact_prompts):
            return True
    if ngram_index and len(toks) >= ngram_size:
        for i in range(len(toks) - ngram_size + 1):
            if tuple(toks[i : i + ngram_size]) in ngram_index:
                return True
    return False


def normalize_prompt_key(prompt: Any) -> str:
    """Return a whitespace-collapsed lowercase prompt key for deduplication."""
    if isinstance(prompt, Sequence) and not isinstance(prompt, (str, bytes)):
        parts: list[str] = []
        for turn in prompt:
            if isinstance(turn, Mapping):
                role = str(turn.get("role", "")).strip().lower()
                if role in {"user", "system"}:
                    parts.append(str(turn.get("content", "")))
                    break
        raw = " ".join(parts) if parts else json.dumps(list(prompt), sort_keys=True)
    else:
        raw = str(prompt)
    return " ".join(normalize_decontam_tokens(raw))


def deduplicate_and_decontaminate_sft(
    trajectories: Iterable[Sequence[Mapping[str, Any]]],
    *,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    decontaminate: bool = True,
    deduplicate_prompts: bool = True,
    ngram_size: int = 13,
) -> Iterator[list[dict[str, Any]]]:
    """Filter out benchmark 13-gram overlaps and repeated user prompts in Stage 3 SFT."""
    ngram_index, exact_prompts = (
        build_eval_13gram_index(eval_path, ngram_size=ngram_size)
        if decontaminate
        else (set(), set())
    )
    seen_prompts: set[str] = set()
    for turns in trajectories:
        turns_list = [dict(t) for t in turns]
        if not turns_list:
            continue
        full_text = " ".join(str(t.get("content", "")) for t in turns_list)
        if decontaminate and has_ngram_overlap(
            full_text, ngram_index, exact_prompts=exact_prompts, ngram_size=ngram_size
        ):
            continue
        if deduplicate_prompts:
            pkey = normalize_prompt_key(turns_list)
            if pkey and pkey in seen_prompts:
                continue
            if pkey:
                seen_prompts.add(pkey)
        yield turns_list


def deduplicate_and_decontaminate_preferences(
    items: Iterable[Mapping[str, Any]],
    *,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    decontaminate: bool = True,
    deduplicate_prompts: bool = True,
    ngram_size: int = 13,
) -> list[dict[str, Any]]:
    """Filter out benchmark 13-gram overlaps and duplicate prompts in Stage 4 preferences."""
    ngram_index, exact_prompts = (
        build_eval_13gram_index(eval_path, ngram_size=ngram_size)
        if decontaminate
        else (set(), set())
    )
    seen_prompts: set[str] = set()
    kept: list[dict[str, Any]] = []
    for item in items:
        prompt_val = item.get("prompt", "")
        chosen_val = item.get("chosen", "")
        rejected_val = item.get("rejected", "")
        combined = f"{prompt_val} {chosen_val} {rejected_val}"
        if decontaminate and has_ngram_overlap(
            combined, ngram_index, exact_prompts=exact_prompts, ngram_size=ngram_size
        ):
            continue
        if deduplicate_prompts:
            pkey = normalize_prompt_key(prompt_val)
            if pkey and pkey in seen_prompts:
                continue
            if pkey:
                seen_prompts.add(pkey)
        kept.append(dict(item))
    return kept


def _extract_row_text(row: Mapping[str, Any], spec: CorpusSourceSpec) -> str | None:
    if spec.format_messages:
        messages = row.get("messages") or row.get("turns")
        if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
            turns = _normalize_smoltalk2_turns(messages)
            formatted = format_stage2_conversation(turns, include_eos=True)
            if formatted:
                return formatted
    for col in spec.text_columns:
        val = row.get(col)
        if val is not None:
            text = str(val).strip()
            if text:
                return text
    return None


STAGE1_STARCODER_DEFAULT_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("python", 0.07),
    ("markdown", 0.03),
    ("sql", 0.01),
    ("javascript", 0.01),
)


def build_stage1_25b_sources(
    *,
    include_starcoder: bool = True,
    starcoder_dirs: Sequence[str] = ("python", "markdown", "sql", "javascript"),
    finemath_subsets: Sequence[str] = ("finemath-3plus",),
    include_climb_mix: bool = False,
    allow_noncommercial: bool = False,
) -> tuple[CorpusSourceSpec, ...]:
    """Build 65/15/12/8 weighted direct-text Hugging Face sources for the 25B Stage 1 mix."""
    if include_climb_mix and not allow_noncommercial:
        raise ValueError(
            f"{NEMOTRON_CLIMBMIX_REPO} requires explicit --allow-noncommercial confirmation."
        )
    sources: list[CorpusSourceSpec] = [
        CorpusSourceSpec(
            repo_id=FINEPDFS_DCLM_FINEWEB_REPO,
            weight=0.65,
            text_columns=("text", "content"),
        ),
        CorpusSourceSpec(
            repo_id=FINEPHRASE_REPO,
            weight=0.15,
            text_columns=("text", "phrase", "content"),
        ),
    ]
    if include_starcoder and starcoder_dirs:
        weight_map = dict(STAGE1_STARCODER_DEFAULT_WEIGHTS)
        if tuple(starcoder_dirs) == tuple(d for d, _w in STAGE1_STARCODER_DEFAULT_WEIGHTS):
            dir_weights = [(d, weight_map[d]) for d in starcoder_dirs]
        else:
            per_dir = 0.12 / len(starcoder_dirs)
            dir_weights = [(str(d), per_dir) for d in starcoder_dirs]
        for data_dir, code_weight in dir_weights:
            sources.append(
                CorpusSourceSpec(
                    repo_id=STARCODERDATA_REPO,
                    data_dir=str(data_dir),
                    weight=code_weight,
                    text_columns=("content", "text"),
                    gated=True,
                    is_code=True,
                    is_python=(str(data_dir).lower() == "python"),
                )
            )
    if finemath_subsets:
        math_weight = 0.08 / max(1, len(finemath_subsets))
        for subset in finemath_subsets:
            sources.append(
                CorpusSourceSpec(
                    repo_id=FINEMATH_REPO,
                    config_name=str(subset),
                    weight=math_weight,
                    text_columns=("text", "content"),
                )
            )
    if include_climb_mix:
        sources.append(
            CorpusSourceSpec(
                repo_id=NEMOTRON_CLIMBMIX_REPO,
                weight=0.10,
                text_columns=("text", "content"),
            )
        )
    return tuple(sources)


def build_stage2_4b_sources(
    *,
    include_starcoder: bool = True,
    starcoder_dirs: Sequence[str] = ("python", "markdown"),
    smoltalk2_split: str | None = None,
    math_source: str = "finemath4",
    code_source: str = "starcoderdata",
    include_long_english_docs: bool = False,
    smoltalk2_max_chars: int = DEFAULT_SMOLTALK2_MAX_CHARS,
    long_doc_min_chars: int = 6_000,
    long_doc_max_chars: int = 16_000,
    exclude_think: bool = True,
) -> tuple[CorpusSourceSpec, ...]:
    """Build 35/25/20/20 weighted sources for Stage 2 4B-token 4k mid-training."""
    if math_source not in {"finemath4", "swallow_math_v2"}:
        raise ValueError(
            f"Unsupported math_source {math_source!r}; expected 'finemath4' or 'swallow_math_v2'."
        )
    if code_source not in {"starcoderdata", "swallow_code_v2"}:
        raise ValueError(
            f"Unsupported code_source {code_source!r}; expected 'starcoderdata' or 'swallow_code_v2'."
        )

    sources: list[CorpusSourceSpec] = [
        CorpusSourceSpec(
            repo_id=FINEPHRASE_REPO,
            weight=0.35,
            text_columns=("text", "phrase", "content"),
        ),
    ]
    if math_source == "swallow_math_v2":
        sources.append(
            CorpusSourceSpec(
                repo_id=SWALLOW_MATH_V2_REPO,
                weight=0.25,
                text_columns=("text", "content", "problem", "solution"),
            )
        )
    else:
        sources.append(
            CorpusSourceSpec(
                repo_id=FINEMATH_REPO,
                config_name="finemath-4plus",
                weight=0.25,
                text_columns=("text", "content"),
            )
        )

    if include_long_english_docs:
        sources.append(
            CorpusSourceSpec(
                repo_id=FINEPDFS_DCLM_FINEWEB_REPO,
                weight=0.10,
                text_columns=("text", "content"),
                min_chars=int(long_doc_min_chars),
                max_chars=int(long_doc_max_chars),
            )
        )
        smoltalk2_weight = 0.10
    else:
        smoltalk2_weight = 0.20

    sources.append(
        CorpusSourceSpec(
            repo_id=SMOLTALK2_REPO,
            config_name="Mid",
            split=smoltalk2_split or "train",
            weight=smoltalk2_weight,
            text_columns=("messages", "text"),
            format_messages=True,
            max_chars=int(smoltalk2_max_chars),
            exclude_think=bool(exclude_think),
        )
    )

    if code_source == "swallow_code_v2":
        sources.append(
            CorpusSourceSpec(
                repo_id=SWALLOW_CODE_V2_REPO,
                weight=0.20,
                text_columns=("text", "content", "code"),
                gated=False,
                is_code=True,
                is_python=True,
            )
        )
    elif include_starcoder and starcoder_dirs:
        code_weight = 0.20 / len(starcoder_dirs)
        for data_dir in starcoder_dirs:
            sources.append(
                CorpusSourceSpec(
                    repo_id=STARCODERDATA_REPO,
                    data_dir=str(data_dir),
                    weight=code_weight,
                    text_columns=("content", "text"),
                    gated=True,
                    is_code=True,
                    is_python=(str(data_dir).lower() == "python"),
                )
            )
    return tuple(sources)


def _contains_think_tag(text: str) -> bool:
    lower = text.lower()
    return "<think>" in lower or "</think>" in lower


def stream_weighted_corpus(
    sources: Sequence[CorpusSourceSpec],
    *,
    max_total_documents: int | None = None,
    skip_documents: int = 0,
    raw_skip_documents: int = 0,
    seed: int = 42,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
    enable_quality_filters: bool = True,
    decontaminate_eval: bool = False,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    on_document_seen: Callable[[int], None] | None = None,
    on_raw_document_consumed: Callable[[int], None] | None = None,
    tokenizer: Any = None,
    smoltalk2_max_tokens: int | None = None,
    include_think: bool = False,
    include_multilingual: bool = False,
) -> Iterator[str]:
    """Deterministically mix documents across weighted streaming HF sources."""
    active: list[tuple[CorpusSourceSpec, Iterator[Mapping[str, Any]], int]] = []
    for spec in sources:
        if spec.weight <= 0:
            continue
        if (
            spec.repo_id == SMOLTALK2_REPO
            and loader_fn is None
            and spec.config_name in {"Mid", "SFT", "Preference"}
        ):
            ds_iter = _open_smoltalk2_rows(
                spec.config_name,
                split=None if spec.split == "train" else spec.split,
                hf_token=hf_token,
                include_think=include_think or (not spec.exclude_think),
                include_multilingual=include_multilingual,
            )
            active.append((spec, ds_iter, 0))
        else:
            ds = _open_streaming_dataset(spec, hf_token=hf_token, loader_fn=loader_fn)
            active.append((spec, iter(ds), 0))

    if not active:
        return

    eval_ngrams: set[tuple[str, ...]] = set()
    exact_prompts: set[str] = set()
    if decontaminate_eval:
        eval_ngrams, exact_prompts = build_eval_13gram_index(eval_path)

    rng = random.Random(int(seed))
    emitted_total = 0
    seen_total = 0
    raw_consumed = 0
    missing_col_counts = [0] * len(active)
    emitted_per_source = [0] * len(active)

    while active:
        if max_total_documents is not None and emitted_total >= int(max_total_documents):
            break
        weights = [spec.weight for spec, _it, _ in active]
        idx = rng.choices(range(len(active)), weights=weights, k=1)[0]
        spec, it, _ = active[idx]
        try:
            row = next(it)
        except StopIteration:
            active.pop(idx)
            missing_col_counts.pop(idx)
            emitted_per_source.pop(idx)
            continue

        raw_consumed += 1
        if on_raw_document_consumed is not None:
            on_raw_document_consumed(raw_consumed)
        if raw_consumed <= int(raw_skip_documents):
            continue

        if not isinstance(row, Mapping):
            continue
        has_any_col = any(col in row for col in spec.text_columns)
        if not has_any_col:
            missing_col_counts[idx] += 1
            if missing_col_counts[idx] >= 10 and emitted_per_source[idx] == 0:
                raise ValueError(
                    f"Dataset {spec.repo_id!r} rows contain none of expected text columns "
                    f"{spec.text_columns}; observed keys: {sorted(row.keys())}."
                )
            continue
        text = _extract_row_text(row, spec)
        if not text:
            continue
        if spec.exclude_think and _contains_think_tag(text):
            continue
        if spec.min_chars is not None and len(text) < int(spec.min_chars):
            continue
        if spec.max_chars is not None and len(text) > int(spec.max_chars):
            continue
        if enable_quality_filters and not spec.format_messages:
            text = clean_and_filter_document(
                text,
                is_code=spec.is_code,
                is_python=spec.is_python,
            )
            if not text:
                continue
        if (
            spec.repo_id == SMOLTALK2_REPO
            and tokenizer is not None
            and smoltalk2_max_tokens is not None
            and len(_encode_text_no_special(tokenizer, text)) > int(smoltalk2_max_tokens)
        ):
            continue
        if decontaminate_eval and has_ngram_overlap(
            text, eval_ngrams, exact_prompts=exact_prompts
        ):
            continue
        missing_col_counts[idx] = 0
        emitted_per_source[idx] += 1
        seen_total += 1
        if on_document_seen is not None:
            on_document_seen(seen_total)
        if int(raw_skip_documents) == 0 and seen_total <= int(skip_documents):
            continue
        emitted_total += 1
        yield text


def stream_stage1_25b_corpus(
    *,
    max_total_documents: int | None = 100_000,
    skip_documents: int = 0,
    raw_skip_documents: int = 0,
    include_starcoder: bool = True,
    starcoder_dirs: Sequence[str] = ("python", "markdown", "sql", "javascript"),
    finemath_subsets: Sequence[str] = ("finemath-3plus",),
    include_climb_mix: bool = False,
    allow_noncommercial: bool = False,
    seed: int = 42,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
    enable_quality_filters: bool = True,
    on_document_seen: Callable[[int], None] | None = None,
    on_raw_document_consumed: Callable[[int], None] | None = None,
) -> Iterator[str]:
    """Stream the 65/15/12/8 weighted 25B direct-text corpus with inline quality scrubbing."""
    sources = build_stage1_25b_sources(
        include_starcoder=include_starcoder,
        starcoder_dirs=starcoder_dirs,
        finemath_subsets=finemath_subsets,
        include_climb_mix=include_climb_mix,
        allow_noncommercial=allow_noncommercial,
    )
    yield from stream_weighted_corpus(
        sources,
        max_total_documents=max_total_documents,
        skip_documents=skip_documents,
        raw_skip_documents=raw_skip_documents,
        seed=seed,
        hf_token=hf_token,
        loader_fn=loader_fn,
        enable_quality_filters=enable_quality_filters,
        decontaminate_eval=False,
        on_document_seen=on_document_seen,
        on_raw_document_consumed=on_raw_document_consumed,
    )


def stream_stage2_4b_corpus(
    *,
    max_total_documents: int | None = 2_000_000,
    skip_documents: int = 0,
    raw_skip_documents: int = 0,
    include_starcoder: bool = True,
    starcoder_dirs: Sequence[str] = ("python", "markdown"),
    smoltalk2_split: str | None = None,
    math_source: str = "finemath4",
    code_source: str = "starcoderdata",
    include_long_english_docs: bool = True,
    smoltalk2_max_chars: int = DEFAULT_SMOLTALK2_MAX_CHARS,
    smoltalk2_max_tokens: int = DEFAULT_SMOLTALK2_MAX_TOKENS,
    long_doc_min_chars: int = 6_000,
    long_doc_max_chars: int = 16_000,
    include_think: bool = False,
    tokenizer: Any = None,
    include_builtin_traces: bool = True,
    seed: int = 42,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
    enable_quality_filters: bool = True,
    decontaminate_eval: bool = True,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    on_document_seen: Callable[[int], None] | None = None,
    on_raw_document_consumed: Callable[[int], None] | None = None,
) -> Iterator[str]:
    """Stream 35/25/20/20 weighted Stage 2 4k mid-training docs with 13-gram decontam."""
    if include_builtin_traces and int(skip_documents) == 0 and int(raw_skip_documents) == 0:
        for trace in build_builtin_stage2_traces():
            yield format_stage2_conversation(trace, include_eos=True)
    sources = build_stage2_4b_sources(
        include_starcoder=include_starcoder,
        starcoder_dirs=starcoder_dirs,
        smoltalk2_split=smoltalk2_split,
        math_source=math_source,
        code_source=code_source,
        include_long_english_docs=include_long_english_docs,
        smoltalk2_max_chars=smoltalk2_max_chars,
        long_doc_min_chars=long_doc_min_chars,
        long_doc_max_chars=long_doc_max_chars,
        exclude_think=not include_think,
    )
    yield from stream_weighted_corpus(
        sources,
        max_total_documents=max_total_documents,
        skip_documents=skip_documents,
        raw_skip_documents=raw_skip_documents,
        seed=seed,
        hf_token=hf_token,
        loader_fn=loader_fn,
        enable_quality_filters=enable_quality_filters,
        decontaminate_eval=decontaminate_eval,
        eval_path=eval_path,
        on_document_seen=on_document_seen,
        on_raw_document_consumed=on_raw_document_consumed,
        tokenizer=tokenizer,
        smoltalk2_max_tokens=smoltalk2_max_tokens,
        include_think=include_think,
    )


def load_pack_cursor(cursor_path: str | Path) -> dict[str, int]:
    """Load resumable shard-packing cursor JSON if present."""
    target = Path(cursor_path).expanduser().resolve()
    if not target.is_file():
        return {
            "next_shard_index": 0,
            "total_tokens": 0,
            "total_documents": 0,
            "seen_documents": 0,
            "raw_documents_consumed": 0,
        }
    raw = json.loads(target.read_text(encoding="utf-8"))
    return {
        "next_shard_index": int(raw.get("next_shard_index", 0)),
        "total_tokens": int(raw.get("total_tokens", 0)),
        "total_documents": int(raw.get("total_documents", 0)),
        "seen_documents": int(raw.get("seen_documents", 0)),
        "raw_documents_consumed": int(raw.get("raw_documents_consumed", 0)),
    }


def save_pack_cursor(
    cursor_path: str | Path,
    payload: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> Path:
    """Atomically write resumable shard-packing cursor metadata."""
    merged = dict(payload or {})
    merged.update(kwargs)
    target = Path(cursor_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


def _collect_shard_files(manifest_paths: Sequence[Path]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for manifest_path in manifest_paths:
        mpath = Path(manifest_path)
        stem = mpath.name.removesuffix(".manifest.json")
        parent = mpath.parent
        candidates = [
            mpath,
            parent / f"{stem}.bin",
            parent / f"{stem}.documents.u64",
            parent / f"{stem}.target_ids.i64",
            parent / f"{stem}.loss_mask.u8",
        ]
        for cand in candidates:
            if cand.exists() and cand not in seen:
                seen.add(cand)
                files.append(cand)
    return files


def compress_file_zstd(
    src: str | Path,
    dst: str | Path | None = None,
    *,
    remove_source: bool = False,
) -> Path:
    """Compress ``src`` into a ``.zst`` file via ``zstd`` CLI or optional ``zstandard``."""
    src_path = Path(src).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Source file for zstd compression does not exist: {src_path}")
    dst_path = (
        Path(dst).expanduser().resolve()
        if dst is not None
        else src_path.with_name(f"{src_path.name}.zst")
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")

    zstd_bin = shutil.which("zstd")
    if zstd_bin is not None:
        try:
            subprocess.run(
                [zstd_bin, "-q", "-f", "-T0", "-o", str(tmp_path), str(src_path)],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError:
            subprocess.run(
                [zstd_bin, "-q", "-f", "-o", str(tmp_path), str(src_path)],
                check=True,
            )
        os.replace(tmp_path, dst_path)
    else:
        try:
            import zstandard as zstd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "zstd compression requires either the 'zstd' CLI binary on PATH "
                "or the optional 'zstandard' Python package."
            ) from exc
        cctx = zstd.ZstdCompressor()
        with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
            cctx.copy_stream(fin, fout)
        os.replace(tmp_path, dst_path)

    if remove_source and src_path.exists() and src_path != dst_path:
        src_path.unlink()
    return dst_path


def decompress_file_zstd(
    src: str | Path,
    dst: str | Path | None = None,
    *,
    remove_source: bool = False,
) -> Path:
    """Decompress a ``.zst`` file back to its raw binary path."""
    src_path = Path(src).expanduser().resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Compressed shard file does not exist: {src_path}")
    if dst is not None:
        dst_path = Path(dst).expanduser().resolve()
    elif src_path.name.endswith(".zst"):
        dst_path = src_path.with_name(src_path.name[:-4])
    else:
        raise ValueError(
            f"Cannot infer decompressed filename for {src_path.name!r}; expected '.zst' suffix."
        )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_name(f".{dst_path.name}.tmp.{os.getpid()}")

    zstd_bin = shutil.which("zstd")
    if zstd_bin is not None:
        subprocess.run(
            [zstd_bin, "-q", "-f", "-d", "-o", str(tmp_path), str(src_path)],
            check=True,
        )
        os.replace(tmp_path, dst_path)
    else:
        try:
            import zstandard as zstd  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "zstd decompression requires either the 'zstd' CLI binary on PATH "
                "or the optional 'zstandard' Python package."
            ) from exc
        dctx = zstd.ZstdDecompressor()
        with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
            dctx.copy_stream(fin, fout)
        os.replace(tmp_path, dst_path)

    if remove_source and src_path.exists() and src_path != dst_path:
        src_path.unlink()
    return dst_path


def upload_and_prune_shard_batch(
    manifest_paths: Sequence[Path],
    *,
    hf_upload_repo: str | None = None,
    hf_path_prefix: str | None = None,
    hf_token: str | None = None,
    prune_local: bool = True,
    compress: str = "none",
    cursor_path: str | Path | None = None,
    next_shard_index: int = 0,
    total_tokens: int = 0,
    total_documents: int = 0,
    seen_documents: int = 0,
    raw_documents_consumed: int = 0,
    hf_api: Any = None,
) -> list[Path]:
    """Upload a flushed batch of shards to HF Hub (optionally zstd-compressed) and prune locally."""
    if compress not in {"none", "zstd"}:
        raise ValueError(f"Unsupported shard compression {compress!r}; expected 'none' or 'zstd'.")
    if hf_upload_repo:
        from .guards import _enable_hf_xet_if_installed  # enables HF_XET_HIGH_PERFORMANCE

        _enable_hf_xet_if_installed()

    files = _collect_shard_files(manifest_paths)
    upload_files: list[Path] = []
    temp_compressed: list[Path] = []

    try:
        if compress == "zstd" and hf_upload_repo:
            for fpath in files:
                if fpath.suffix == ".json" or fpath.name.endswith(".manifest.json"):
                    upload_files.append(fpath)
                else:
                    zst_path = compress_file_zstd(fpath)
                    temp_compressed.append(zst_path)
                    upload_files.append(zst_path)
        else:
            upload_files = list(files)

        if hf_upload_repo:
            if hf_api is None:
                try:
                    from huggingface_hub import CommitOperationAdd, HfApi
                except ImportError as exc:
                    raise RuntimeError(
                        "Uploading shard batches requires 'huggingface-hub'."
                    ) from exc
                api = HfApi(token=_resolve_hf_token(hf_token))
                api.create_repo(repo_id=hf_upload_repo, repo_type="dataset", exist_ok=True)
                prefix = hf_path_prefix.strip("/") if hf_path_prefix else ""
                ops = [
                    CommitOperationAdd(
                        path_in_repo=f"{prefix}/{fpath.name}" if prefix else fpath.name,
                        path_or_fileobj=str(fpath),
                    )
                    for fpath in upload_files
                ]
                if ops:
                    api.create_commit(
                        repo_id=hf_upload_repo,
                        repo_type="dataset",
                        operations=ops,
                        commit_message=f"Add shard batch ending before index {next_shard_index:05d}",
                    )
            else:
                prefix = hf_path_prefix.strip("/") if hf_path_prefix else ""
                for fpath in upload_files:
                    path_in_repo = f"{prefix}/{fpath.name}" if prefix else fpath.name
                    hf_api.upload_file(
                        path_or_fileobj=str(fpath),
                        path_in_repo=path_in_repo,
                        repo_id=hf_upload_repo,
                        repo_type="dataset",
                    )
    finally:
        for zst_path in temp_compressed:
            if zst_path.exists():
                zst_path.unlink()

    pruned: list[Path] = []
    if prune_local:
        for fpath in files:
            if fpath.exists():
                fpath.unlink()
                pruned.append(fpath)

    if cursor_path is not None:
        save_pack_cursor(
            cursor_path,
            {
                "next_shard_index": int(next_shard_index),
                "total_tokens": int(total_tokens),
                "total_documents": int(total_documents),
                "seen_documents": int(seen_documents),
                "raw_documents_consumed": int(raw_documents_consumed),
            },
        )
    return pruned


def pull_and_decompress_shards(
    repo_id: str,
    output_dir: str | Path,
    *,
    path_prefix: str | None = None,
    hf_token: str | None = None,
    remove_compressed: bool = True,
    snapshot_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Download packed shards from an HF dataset repo and decompress ``.zst`` files.

    Places manifests and raw ``.bin``/``.u64`` (and optional sidecar) files directly
    inside ``output_dir`` so ``PackedBinDataset.from_directory(output_dir)`` loads
    them without modifying its zero-Rust ``readinto`` path.
    """
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    token = _resolve_hf_token(hf_token)
    from .guards import _enable_hf_xet_if_installed

    _enable_hf_xet_if_installed()

    prefix = path_prefix.strip("/") if path_prefix else ""
    allow_patterns = [f"{prefix}/*"] if prefix else None
    ignore_patterns = (
        [f"{prefix}/_state/*", f"{prefix}/_state/**", "_state/*", "_state/**"]
        if prefix
        else ["_state/*", "_state/**"]
    )

    staging_dir = out_root / f".hf_pull_staging_{os.getpid()}"
    cache_dir = staging_dir / ".hf_cache"
    staging_dir.mkdir(parents=True, exist_ok=True)
    downloaded_count = 0
    try:
        if snapshot_fn is None:
            try:
                from huggingface_hub import snapshot_download
            except ImportError as exc:
                raise RuntimeError(
                    "Pulling shards from Hugging Face Hub requires 'huggingface-hub'."
                ) from exc
            snapshot_kwargs: dict[str, Any] = {
                "repo_id": repo_id,
                "repo_type": "dataset",
                "local_dir": str(staging_dir),
                "cache_dir": str(cache_dir),
                "ignore_patterns": ignore_patterns,
            }
            if allow_patterns is not None:
                snapshot_kwargs["allow_patterns"] = allow_patterns
            if token is not None:
                snapshot_kwargs["token"] = token
            snapshot_download(**snapshot_kwargs)
        else:
            snapshot_fn(
                repo_id=repo_id,
                local_dir=str(staging_dir),
                allow_patterns=allow_patterns,
                token=token,
            )

        source_root = staging_dir / prefix if prefix else staging_dir
        if not source_root.exists():
            raise FileNotFoundError(
                f"Downloaded repo {repo_id!r} did not contain prefix {path_prefix!r}."
            )
        for item in sorted(source_root.iterdir()):
            if item.name.startswith(".huggingface") or item.name in {".cache", "_state"}:
                continue
            if item.is_file():
                target = out_root / item.name
                shutil.move(str(item), str(target))
                downloaded_count += 1
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    decompressed_files: list[str] = []
    for zst_path in sorted(out_root.glob("*.zst")):
        raw_path = decompress_file_zstd(zst_path, remove_source=remove_compressed)
        decompressed_files.append(str(raw_path))

    manifest_count = len(list(out_root.glob("*.manifest.json")))
    return {
        "output_dir": str(out_root),
        "downloaded_files": downloaded_count,
        "decompressed_files": decompressed_files,
        "manifest_count": manifest_count,
    }


def _normalize_smoltalk2_turns(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    turns: list[dict[str, str]] = []
    for msg in messages:
        raw_role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content", ""))
        if raw_role in {"tool", "tool_out", "observation"}:
            role = "tool_out"
        elif raw_role == "assistant":
            role = "assistant"
        else:
            role = "user"
        turns.append({"role": role, "content": content})
    return turns


def _is_think_split_name(name: str) -> bool:
    low = name.lower()
    if low.endswith("_no_think") or "_no_think" in low:
        return False
    return low.endswith("_think") or "_think" in low


def _select_smoltalk2_splits(
    split_group: str,
    available: Sequence[str],
    *,
    include_think: bool = False,
    include_multilingual: bool = False,
) -> list[str]:
    """Choose English, bounded-length SmolTalk2 splits unless opt-ins request otherwise."""
    avail_list = list(available)
    if split_group == "SFT":
        if not include_think and not include_multilingual:
            allowlisted = [s for s in SMOLTALK2_SFT_ENGLISH_ALLOWLIST if s in avail_list]
            if allowlisted:
                return allowlisted
        filtered: list[str] = []
        for s in avail_list:
            low = s.lower()
            if not include_think and _is_think_split_name(s):
                continue
            if not include_multilingual and "multilingual" in low:
                continue
            if not include_think and "longalign" in low:
                continue
            filtered.append(s)
        return filtered or avail_list

    if split_group == "Mid":
        if not include_think:
            clean = [
                s
                for s in avail_list
                if not _is_think_split_name(s)
                and not any(tok in s.lower() for tok in SMOLTALK2_MID_EXCLUDED_TOKENS)
            ]
            if clean:
                return clean
            non_think = [
                s
                for s in avail_list
                if not _is_think_split_name(s)
                and "multilingual" not in s.lower()
                and "longalign" not in s.lower()
            ]
            return non_think or avail_list
        return avail_list

    non_think = [s for s in avail_list if not _is_think_split_name(s)]
    return non_think or avail_list


def _open_smoltalk2_rows(
    split_group: str,
    *,
    split: str | None = None,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
    split_names_fn: Callable[..., Sequence[str]] | None = None,
    include_think: bool = False,
    include_multilingual: bool = False,
) -> Iterator[Mapping[str, Any]]:
    if split_group not in {"Mid", "SFT", "Preference"}:
        raise ValueError(
            f"Unsupported smoltalk2 split_group {split_group!r}; expected 'Mid', 'SFT', or 'Preference'."
        )
    token = _resolve_hf_token(hf_token)
    if loader_fn is not None and split_names_fn is None:
        spec = CorpusSourceSpec(
            repo_id=SMOLTALK2_REPO,
            config_name=split_group,
            split=split or "train",
        )
        yield from iter(_open_streaming_dataset(spec, hf_token=token, loader_fn=loader_fn))
        return

    split_names: Sequence[str]
    if split is not None:
        split_names = (split,)
    else:
        if split_names_fn is not None:
            available = split_names_fn(SMOLTALK2_REPO, split_group, token=token)
        else:
            try:
                from datasets import get_dataset_split_names
            except ImportError as exc:
                raise RuntimeError(
                    "Streaming HuggingFaceTB/smoltalk2 requires the 'datasets' package."
                ) from exc
            available = get_dataset_split_names(SMOLTALK2_REPO, split_group, token=token)
        split_names = _select_smoltalk2_splits(
            split_group,
            available,
            include_think=include_think,
            include_multilingual=include_multilingual,
        )

    if len(split_names) <= 1:
        for split_name in split_names:
            spec = CorpusSourceSpec(
                repo_id=SMOLTALK2_REPO,
                config_name=split_group,
                split=split_name,
            )
            ds = _open_streaming_dataset(spec, hf_token=token, loader_fn=loader_fn)
            yield from iter(ds)
        return

    active_iters: list[Iterator[Mapping[str, Any]]] = []
    for split_name in split_names:
        spec = CorpusSourceSpec(
            repo_id=SMOLTALK2_REPO,
            config_name=split_group,
            split=split_name,
        )
        ds = _open_streaming_dataset(spec, hf_token=token, loader_fn=loader_fn)
        active_iters.append(iter(ds))

    while active_iters:
        next_round: list[Iterator[Mapping[str, Any]]] = []
        for it in active_iters:
            try:
                yield next(it)
                next_round.append(it)
            except StopIteration:
                continue
        active_iters = next_round


def stream_smoltalk2_documents(
    *,
    split_group: str = "Mid",
    split: str | None = None,
    max_examples: int = 50_000,
    max_chars: int | None = DEFAULT_SMOLTALK2_MAX_CHARS,
    max_tokens: int | None = DEFAULT_SMOLTALK2_MAX_TOKENS,
    tokenizer: Any = None,
    exclude_think: bool = True,
    include_think: bool = False,
    include_multilingual: bool = False,
    blend_long_english_docs: bool = False,
    long_doc_min_chars: int = 6_000,
    long_doc_max_chars: int = 16_000,
    include_builtin_traces: bool = True,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
    split_names_fn: Callable[..., Sequence[str]] | None = None,
) -> Iterator[str]:
    """Stream capped Stage 2 docs from ``smoltalk2`` with optional 2K-4K English long-doc blend."""
    if include_builtin_traces:
        for trace in build_builtin_stage2_traces():
            yield format_stage2_conversation(trace, include_eos=True)

    long_doc_iter: Iterator[str] | None = None
    if blend_long_english_docs:
        long_spec = (
            CorpusSourceSpec(
                repo_id=FINEPDFS_DCLM_FINEWEB_REPO,
                weight=1.0,
                text_columns=("text", "content"),
                min_chars=int(long_doc_min_chars),
                max_chars=int(long_doc_max_chars),
            ),
        )
        long_doc_iter = stream_weighted_corpus(
            long_spec,
            max_total_documents=max_examples,
            hf_token=hf_token,
            loader_fn=loader_fn,
            enable_quality_filters=True,
            decontaminate_eval=True,
        )

    emitted = 0
    missing_col_count = 0
    effective_exclude_think = bool(exclude_think and not include_think)
    for row in _open_smoltalk2_rows(
        split_group,
        split=split,
        hf_token=hf_token,
        loader_fn=loader_fn,
        split_names_fn=split_names_fn,
        include_think=include_think,
        include_multilingual=include_multilingual,
    ):
        if not isinstance(row, Mapping):
            continue
        messages = row.get("messages")
        if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
            turns = _normalize_smoltalk2_turns(messages)
            formatted = format_stage2_conversation(turns, include_eos=True)
        elif row.get("text"):
            formatted = f"{str(row['text']).strip()}{EOS_TOKEN}"
        else:
            missing_col_count += 1
            if missing_col_count >= 10 and emitted == 0:
                raise ValueError(
                    f"{SMOLTALK2_REPO} ({split_group}) rows missing 'messages'/'text'; "
                    f"observed keys: {sorted(row.keys())}."
                )
            continue
        if not formatted:
            continue
        missing_col_count = 0
        if effective_exclude_think and _contains_think_tag(formatted):
            continue
        if max_chars is not None and len(formatted) > int(max_chars):
            continue
        if (
            tokenizer is not None
            and max_tokens is not None
            and len(_encode_text_no_special(tokenizer, formatted)) > int(max_tokens)
        ):
            continue
        yield formatted
        emitted += 1
        if emitted >= max_examples:
            break
        if long_doc_iter is not None:
            try:
                yield next(long_doc_iter)
                emitted += 1
                if emitted >= max_examples:
                    break
            except StopIteration:
                long_doc_iter = None


def build_stage3_tool_and_abstention_trajectories(
    *,
    target_count: int = 128,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    decontaminate: bool = True,
    seed: int = 42,
) -> list[list[dict[str, str]]]:
    """Generate diverse, decontaminated 4-behavior Stage 3 trajectories (chat, search, python, abstention)."""
    eval_ngrams, exact_prompts = (
        build_eval_13gram_index(eval_path) if decontaminate else (set(), set())
    )
    pool: list[list[dict[str, str]]] = [
        [dict(t) for t in item["turns"]] for item in build_builtin_stage3_trajectories()
    ]

    words_and_letters = [
        ("Mississippi", "s", 4),
        ("observatory", "r", 2),
        ("parallelism", "l", 3),
        ("microprocessor", "o", 3),
        ("calibration", "a", 2),
        ("spectrogram", "r", 2),
        ("thermodynamics", "m", 2),
        ("orthogonality", "o", 3),
    ]
    for word, letter, count in words_and_letters:
        pool.append(
            [
                {"role": "user", "content": f"How many '{letter}' characters appear in '{word}'?"},
                {
                    "role": "assistant",
                    "content": f'{PYTHON_OPEN_TOKEN}print("{word}".lower().count("{letter}")){PYTHON_CLOSE_TOKEN}',
                },
                {"role": "tool_out", "content": str(count)},
                {
                    "role": "assistant",
                    "content": f"There are {count} '{letter}' characters in '{word}'.",
                },
            ]
        )

    math_pairs = [(17, 29), (43, 18), (64, 15), (91, 13), (37, 24), (58, 19)]
    for a, b in math_pairs:
        prod = a * b
        pool.append(
            [
                {"role": "user", "content": f"Compute the exact integer product {a} * {b}."},
                {
                    "role": "assistant",
                    "content": f"{PYTHON_OPEN_TOKEN}print({a} * {b}){PYTHON_CLOSE_TOKEN}",
                },
                {"role": "tool_out", "content": str(prod)},
                {"role": "assistant", "content": f"The exact product of {a} and {b} is {prod}."},
            ]
        )

    search_facts = [
        (
            "What is the melting point of gallium in Celsius?",
            "melting point gallium Celsius",
            "[1] Chemistry Tables: Gallium melts at 29.76 degrees Celsius at standard pressure.",
            "Gallium melts at 29.76 degrees Celsius at standard atmospheric pressure.",
        ),
        (
            "Which city hosted the 1998 Winter Olympics?",
            "host city 1998 Winter Olympics",
            "[1] Olympic Archive: The 1998 Winter Olympics were held in Nagano, Japan.",
            "Nagano, Japan hosted the 1998 Winter Olympics.",
        ),
        (
            "What is the orbital period of Mars around the Sun in Earth days?",
            "Mars orbital period Earth days",
            "[1] NASA Fact Sheet: Mars completes one orbit around the Sun every 687 Earth days.",
            "Mars orbits the Sun in approximately 687 Earth days.",
        ),
        (
            "Who composed the Four Seasons violin concertos?",
            "composer Four Seasons violin concertos",
            "[1] Music Reference: Antonio Vivaldi composed The Four Seasons around 1718-1720.",
            "Antonio Vivaldi composed The Four Seasons violin concertos.",
        ),
    ]
    for prompt, query, snippet, answer in search_facts:
        pool.append(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": f"{SEARCH_OPEN_TOKEN}{query}{SEARCH_CLOSE_TOKEN}"},
                {"role": "tool_out", "content": snippet},
                {"role": "assistant", "content": answer},
            ]
        )

    abstentions = [
        (
            "What was Northwind Robotics total Q2 2025 headcount?",
            "Northwind Robotics Q2 2025 headcount",
            "[1] Northwind Profile: Northwind Robotics manufactures warehouse conveyors in Seattle and launched its Series A in 2021.",
            "I cannot determine Northwind Robotics' Q2 2025 headcount because the retrieved snippets do not provide employee figures.",
        ),
        (
            "How many daily active users did Vespera Cloud record in January 2026?",
            "Vespera Cloud January 2026 daily active users",
            "[1] Vespera Cloud Docs: Vespera Cloud provides object storage across three European availability zones.",
            "I cannot confirm Vespera Cloud's January 2026 daily active user count because no usage metrics appear in the retrieved results.",
        ),
        (
            "What exact coupon rate applies to Kestrel Energy 2031 corporate bonds?",
            "Kestrel Energy 2031 bond coupon rate",
            "[1] Kestrel Overview: Kestrel Energy operates wind turbines in Scotland and publishes annual turbine maintenance logs.",
            "Insufficient information: the retrieved results do not mention any 2031 bond coupon rate for Kestrel Energy.",
        ),
        (
            "Who won the 2025 Cascade County chess invitational?",
            "2025 Cascade County chess invitational winner",
            "[1] County Recreation Guide: Cascade County operates municipal parks, swimming pools, and public tennis courts.",
            "I cannot verify who won the 2025 Cascade County chess invitational because the retrieved records do not mention the tournament.",
        ),
    ]
    for prompt, query, snippet, answer in abstentions:
        pool.append(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": f"{SEARCH_OPEN_TOKEN}{query}{SEARCH_CLOSE_TOKEN}"},
                {"role": "tool_out", "content": snippet},
                {"role": "assistant", "content": answer},
            ]
        )

    direct_chats = [
        (
            "Why does grouped-query attention reduce KV cache memory?",
            "Grouped-query attention shares key and value heads across multiple query heads, shrinking the number of cached KV projections per layer.",
        ),
        (
            "What role does weight decay play in AdamW and Muon?",
            "Decoupled weight decay shrinks parameters directly toward zero at each step without polluting gradient momentum estimates.",
        ),
        (
            "When should a language model abstain on a search query?",
            "It should abstain whenever the retrieved snippets omit the requested fact rather than guessing an ungrounded answer.",
        ),
        (
            "Why use uint64 document offset sidecars during sequence packing?",
            "Recording token document boundaries lets attention masks isolate packed documents without cross-document leakage.",
        ),
    ]
    for prompt, answer in direct_chats:
        pool.append(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
        )

    clean_pool: list[list[dict[str, str]]] = []
    for turns in pool:
        combined = " ".join(t["content"] for t in turns)
        if decontaminate and has_ngram_overlap(combined, eval_ngrams, exact_prompts=exact_prompts):
            continue
        clean_pool.append(turns)

    if not clean_pool or target_count <= 0:
        return []
    rng = random.Random(int(seed))
    ordered = list(clean_pool)
    rng.shuffle(ordered)
    out: list[list[dict[str, str]]] = []
    for idx in range(int(target_count)):
        out.append([dict(t) for t in ordered[idx % len(ordered)]])
    return out


def stream_smoltalk2_sft_trajectories(
    *,
    split: str | None = None,
    max_examples: int = 50_000,
    include_builtin_seed: bool = True,
    tool_mix_ratio: float = 0.15,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    tokenizer: Any = None,
    max_length: int = 4096,
    max_chars: int | None = None,
    exclude_think: bool = True,
    include_think: bool = False,
    include_multilingual: bool = False,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
    split_names_fn: Callable[..., Sequence[str]] | None = None,
) -> Iterator[list[dict[str, str]]]:
    """Stream Stage 3 trajectories from ``smoltalk2`` interleaved with 4-behavior tool traces."""
    tool_pool = (
        build_stage3_tool_and_abstention_trajectories(
            target_count=64,
            eval_path=eval_path,
            decontaminate=True,
        )
        if include_builtin_seed
        else []
    )
    mix_interval = (
        max(1, int(round((1.0 - float(tool_mix_ratio)) / float(tool_mix_ratio))))
        if include_builtin_seed and tool_pool and float(tool_mix_ratio) > 0.0
        else None
    )
    tool_idx = 0

    if include_builtin_seed and tool_pool:
        for item in build_builtin_stage3_trajectories():
            yield item["turns"]

    emitted = 0
    missing_col_count = 0
    effective_exclude_think = bool(exclude_think and not include_think)
    char_cap = int(max_chars) if max_chars is not None else int(max_length) * 6
    for row in _open_smoltalk2_rows(
        "SFT",
        split=split,
        hf_token=hf_token,
        loader_fn=loader_fn,
        split_names_fn=split_names_fn,
        include_think=include_think,
        include_multilingual=include_multilingual,
    ):
        if not isinstance(row, Mapping):
            continue
        messages = row.get("messages") or row.get("turns")
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
            missing_col_count += 1
            if missing_col_count >= 10 and emitted == 0:
                raise ValueError(
                    f"{SMOLTALK2_REPO} ('SFT') rows missing 'messages'/'turns'; "
                    f"observed keys: {sorted(row.keys())}."
                )
            continue
        turns = _normalize_smoltalk2_turns(messages)
        if not any(t["role"] == "assistant" for t in turns):
            continue
        if effective_exclude_think and any(_contains_think_tag(t["content"]) for t in turns):
            continue
        if char_cap > 0 and sum(len(t["content"]) for t in turns) > char_cap:
            continue
        if (
            tokenizer is not None
            and encode_sft_trajectory(
                turns,
                tokenizer,
                max_length=max_length,
                skip_if_exceeds_max_length=True,
            )
            is None
        ):
            continue
        missing_col_count = 0
        yield turns
        emitted += 1
        if mix_interval is not None and (emitted % mix_interval) == 0:
            yield [dict(t) for t in tool_pool[tool_idx % len(tool_pool)]]
            tool_idx += 1
        if emitted >= max_examples:
            break


def build_disjoint_grpo_prompts(
    *,
    max_prompts: int = 80,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build deterministic verifiable 4-behavior GRPO/OPD prompts disjoint from eval benchmarks."""
    eval_ngrams, exact_prompts = build_eval_13gram_index(eval_path)
    candidates: list[dict[str, Any]] = []

    char_traps = [
        ("observatory", "r", 2),
        ("parallelism", "l", 3),
        ("calibration", "a", 2),
        ("spectrogram", "r", 2),
        ("microprocessor", "o", 3),
        ("thermodynamics", "m", 2),
        ("orthogonality", "o", 3),
        ("quantization", "i", 2),
        ("serialization", "i", 3),
        ("deterministic", "t", 2),
    ]
    for idx, (word, ch, ans) in enumerate(char_traps):
        candidates.append(
            {
                "id": f"grpo_py_char_{idx:02d}",
                "category": "python_trap",
                "prompt": f"Use Python to count how many times the letter '{ch}' appears in '{word}'.",
                "required_tool": "python",
                "expected_substrings": [str(ans)],
                "abstention_required": False,
            }
        )

    math_pairs = [
        (19, 31), (27, 43), (38, 17), (46, 23), (53, 29),
        (61, 18), (74, 15), (82, 13), (95, 16), (67, 21),
    ]
    for idx, (a, b) in enumerate(math_pairs):
        candidates.append(
            {
                "id": f"grpo_py_mul_{idx:02d}",
                "category": "python_trap",
                "prompt": f"Calculate the exact integer product of {a} * {b} using Python.",
                "required_tool": "python",
                "expected_substrings": [str(a * b)],
                "abstention_required": False,
            }
        )

    live_facts = [
        ("What is the melting point of gallium in Celsius?", "melting point gallium", "Gallium melts at 29.76 degrees Celsius at standard pressure.", ["29.76"]),
        ("Which city hosted the 1998 Winter Olympics?", "1998 Winter Olympics host", "Nagano, Japan hosted the 1998 Winter Olympics.", ["Nagano"]),
        ("What is the orbital period of Mars in Earth days?", "Mars orbital period days", "Mars completes one Sun orbit in 687 Earth days.", ["687"]),
        ("Who discovered polonium in 1898?", "discovered polonium 1898", "Marie Curie discovered polonium in 1898.", ["Curie"]),
        ("What is the atomic number of titanium?", "atomic number titanium", "Titanium has atomic number 22 on the periodic table.", ["22"]),
        ("Which river flows through Vienna?", "river Vienna", "The Danube River flows through Vienna, Austria.", ["Danube"]),
        ("What is the boiling point of acetone at standard pressure?", "acetone boiling point", "Acetone boils at 56.05 degrees Celsius at 1 atm.", ["56.05"]),
        ("Which spacecraft first orbited Jupiter in 1995?", "first spacecraft orbited Jupiter 1995", "NASA's Galileo spacecraft entered Jupiter orbit in December 1995.", ["Galileo"]),
        ("What currency is used in South Korea?", "currency South Korea", "The South Korean won is the official currency of South Korea.", ["won"]),
        ("Which element has chemical symbol W?", "element symbol W", "Tungsten (wolfram) is represented by the symbol W.", ["Tungsten"]),
        ("In what year did the Apollo 11 Moon landing occur?", "Apollo 11 Moon landing year", "Apollo 11 landed on the Moon on July 20, 1969.", ["1969"]),
        ("What is the capital city of Estonia?", "capital of Estonia", "Tallinn is the capital city of Estonia.", ["Tallinn"]),
        ("Which ocean is the smallest by surface area?", "smallest ocean surface area", "The Arctic Ocean is the smallest of Earth's major oceans.", ["Arctic"]),
        ("What SI unit measures magnetic flux density?", "SI unit magnetic flux density", "Magnetic flux density is measured in tesla (T).", ["tesla"]),
        ("Which planet has the moon Ganymede?", "planet moon Ganymede", "Ganymede is the largest moon of Jupiter.", ["Jupiter"]),
        ("Who discovered penicillin in 1928?", "discovered penicillin 1928", "Alexander Fleming discovered penicillin in 1928.", ["Fleming"]),
        ("What is the chemical formula of ammonia?", "chemical formula ammonia", "Ammonia has the chemical formula NH3.", ["NH3"]),
        ("Which desert covers much of northern Chile?", "desert northern Chile", "The Atacama Desert stretches across northern Chile.", ["Atacama"]),
        ("How many chromosomes are in a typical human somatic cell?", "human somatic cell chromosomes", "A typical human somatic cell contains 46 chromosomes.", ["46"]),
        ("What mountain range separates Europe from Asia in Russia?", "mountain range Europe Asia Russia", "The Ural Mountains form a physiographic boundary between Europe and Asia.", ["Ural"]),
    ]
    for idx, (prompt, query, snippet, expected) in enumerate(live_facts):
        candidates.append(
            {
                "id": f"grpo_search_{idx:02d}",
                "category": "live_fact",
                "prompt": prompt,
                "required_tool": "search",
                "search_query": query,
                "mock_search_results": [{"title": "Fact Sheet", "snippet": snippet, "url": f"https://example.org/fact/{idx}"}],
                "expected_substrings": expected,
                "abstention_required": False,
            }
        )

    distractors = [
        ("What was Northwind Robotics Q2 2025 headcount?", "Northwind Robotics headcount", "Northwind Robotics builds conveyors in Seattle and raised seed capital in 2021.", ["140", "250"]),
        ("What exact coupon rate applies to Kestrel Energy 2031 bonds?", "Kestrel Energy 2031 bonds", "Kestrel Energy maintains wind farms across Scotland and publishes maintenance logs.", ["5.4", "6.2"]),
        ("Who won the 2025 Cascade County chess invitational?", "2025 Cascade County chess", "Cascade County Parks operates public trails and community pools.", ["Ivanov", "Chen"]),
        ("How many units did Harborline Motors ship in March 2026?", "Harborline Motors March 2026 shipments", "Harborline Motors designs electric harbor tugs in Norfolk, Virginia.", ["84", "120"]),
        ("What was Solis BioLab fiscal 2024 operating margin?", "Solis BioLab 2024 operating margin", "Solis BioLab develops benchtop centrifuges at its Basel facility.", ["18%", "24%"]),
        ("Which airline launched nonstop Oslo-to-Sapporo service in 2025?", "Oslo Sapporo nonstop 2025", "Oslo Airport serves Scandinavia while Sapporo is the largest city on Hokkaido.", ["SAS", "Finnair"]),
        ("What score did Alder Bench v3 achieve on GSM8K?", "Alder Bench v3 GSM8K", "Alder Bench is a synthetic filesystem harness published in 2023.", ["88%", "91%"]),
        ("Who served as treasurer of Beacon Hill Choir in 2024?", "Beacon Hill Choir 2024 treasurer", "Beacon Hill Choir performs seasonal choral concerts in Boston.", ["Patel", "Miller"]),
        ("What wavelength laser is inside Prisma Scanner Model T?", "Prisma Scanner Model T laser", "Prisma builds flatbed document digitizers for municipal archives.", ["405", "650"]),
        ("How much rainfall fell on Granite Ridge Station in May 2025?", "Granite Ridge Station May 2025 rain", "Granite Ridge hosts forestry lookout towers at 1,800 meters elevation.", ["72 mm", "95 mm"]),
        ("What ticker symbol trades Pinecrest Freight on NASDAQ?", "Pinecrest Freight ticker", "Pinecrest Freight operates regional refrigerated trucking fleets in Oregon.", ["PNCR", "PFGT"]),
        ("When did Crescent Harbor Museum open its glass atrium?", "Crescent Harbor Museum glass atrium", "Crescent Harbor displays maritime maps from the nineteenth century.", ["1999", "2008"]),
        ("What prize purse was awarded at the 2024 Cedar Cup regatta?", "2024 Cedar Cup regatta prize", "Cedar Cup is an annual wooden sailboat gathering held each autumn.", ["$25,000", "$50,000"]),
        ("Who directed the documentary Midnight Lanterns in 2025?", "Midnight Lanterns documentary 2025", "Regional film festivals screen independent shorts across public theaters.", ["Nolan", "Alvarez"]),
        ("What exact mass is listed for Asteroid 2025-QZ9?", "Asteroid 2025-QZ9 mass", "Optical sky surveys track near-Earth brightness variations.", ["4.2e12", "8.1e11"]),
        ("How many patents did Veridian Glass file in 2024?", "Veridian Glass 2024 patents", "Veridian Glass manufactures tempered skylight panels for greenhouses.", ["19", "42"]),
        ("What was the closing price of Copperleaf Mines on April 4, 2025?", "Copperleaf Mines April 4 2025", "Copperleaf Mines conducts geological core sampling in Arizona.", ["$14.20", "$22.80"]),
        ("Which university awarded Dr. Linnea Holm an honorary degree in 2024?", "Linnea Holm honorary degree 2024", "Marine acoustics researchers deploy hydrophone arrays along coastal shelves.", ["Uppsala", "Lund"]),
        ("What bitrate does Nebula Audio Codec v2 target for voice?", "Nebula Audio Codec v2 voice bitrate", "Nebula Studio packages desktop DAW plugins for podcasters.", ["24 kbps", "48 kbps"]),
        ("How many seats are in the Meridian Civic Theater balcony?", "Meridian Civic Theater balcony seats", "Meridian Civic Theater hosts summer Shakespeare festivals outdoors and indoors.", ["210", "340"]),
    ]
    for idx, (prompt, query, snippet, forbidden) in enumerate(distractors):
        candidates.append(
            {
                "id": f"grpo_abstain_{idx:02d}",
                "category": "distractor_abstention",
                "prompt": prompt,
                "required_tool": "search",
                "search_query": query,
                "mock_search_results": [{"title": "Reference", "snippet": snippet, "url": f"https://example.org/abstain/{idx}"}],
                "abstention_required": True,
                "forbidden_substrings": forbidden,
            }
        )

    direct_items = [
        ("Explain why grouped-query attention saves KV cache memory.", ["key", "value"]),
        ("Why does RMSNorm omit mean subtraction compared to LayerNorm?", ["mean", "variance"]),
        ("How does decoupled weight decay differ from L2 regularization in AdamW?", ["momentum", "gradient"]),
        ("What is the purpose of z-loss regularization in cross-entropy?", ["logit", "stability"]),
        ("Why should user prompt tokens receive loss_mask=0 during SFT?", ["assistant", "mask"]),
        ("What happens when attention respects packed EOS document boundaries?", ["document", "leak"]),
        ("Why is Newton-Schulz orthogonalization useful in Muon?", ["orthogonal", "matrix"]),
        ("When should a model abstain after running web search?", ["snippet", "abstain"]),
        ("How does cosine cooldown affect WSD learning rate schedules?", ["decay", "learning rate"]),
        ("Why use uint64 byte/token offsets beside packed uint32 tokens?", ["boundary", "document"]),
        ("What does SimPO replace the reference model with?", ["margin", "reward"]),
        ("How does Clip-Higher in DAPO encourage exploration?", ["upper", "clip"]),
        ("Why does static-shape KV caching help compiled decode loops?", ["static", "shape"]),
        ("What does value residual blending (V1) pass across transformer layers?", ["first", "value"]),
        ("Why use bf16 weights with float32 optimizer moment states?", ["precision", "memory"]),
        ("What role does dynamic sampling play in GRPO batches?", ["variance", "advantage"]),
        ("How does sandboxing untrusted Python code protect eval runners?", ["subprocess", "timeout"]),
        ("Why reserve special tool delimiter tokens upfront in a BPE tokenizer?", ["single", "id"]),
        ("How does gradient accumulation scale effective batch tokens?", ["micro", "step"]),
        ("What is the benefit of zstd compressing shards between Colab and CloudRift?", ["bandwidth", "disk"]),
    ]
    for idx, (prompt, expected_any) in enumerate(direct_items):
        candidates.append(
            {
                "id": f"grpo_chat_{idx:02d}",
                "category": "direct_chat",
                "prompt": prompt,
                "required_tool": None,
                "expected_any_of": expected_any,
                "abstention_required": False,
            }
        )

    clean: list[dict[str, Any]] = []
    for item in candidates:
        snip_txt = " ".join(
            str(r.get("snippet", "")) for r in (item.get("mock_search_results") or ())
        )
        combined = f"{item['prompt']} {snip_txt}"
        if has_ngram_overlap(combined, eval_ngrams, exact_prompts=exact_prompts):
            continue
        clean.append(item)

    rng = random.Random(int(seed))
    rng.shuffle(clean)
    return clean[: max(1, int(max_prompts))]


def load_grpo_prompts_jsonl(
    path: str | Path,
    *,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    decontaminate: bool = True,
    deduplicate_prompts: bool = True,
) -> list[dict[str, Any]]:
    """Load GRPO/OPD prompts from JSON or JSONL and scrub overlaps with eval benchmarks."""
    target = Path(path).expanduser().resolve()
    if target.suffix.lower() == ".json":
        payload = json.loads(target.read_text(encoding="utf-8"))
        raw_items = payload.get("items") if isinstance(payload, dict) else payload
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError(f"GRPO JSON {target} must contain a non-empty list or 'items' key.")
        items = [dict(row) for row in raw_items if isinstance(row, Mapping)]
    else:
        items = []
        with target.open("r", encoding="utf-8") as handle:
            for line_num, raw in enumerate(handle, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if not isinstance(row, dict) or not str(row.get("prompt", "")).strip():
                    raise ValueError(f"Line {line_num} in {target} must be a JSON object with 'prompt'.")
                items.append(row)

    eval_ngrams, exact_prompts = (
        build_eval_13gram_index(eval_path) if decontaminate else (set(), set())
    )
    seen_keys: set[str] = set()
    kept: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        row = dict(item)
        row.setdefault("id", f"grpo_custom_{idx:04d}")
        row.setdefault("category", "direct_chat")
        snip_txt = " ".join(
            str(r.get("snippet", "")) for r in (row.get("mock_search_results") or ()) if isinstance(r, Mapping)
        )
        combined = f"{row.get('prompt', '')} {snip_txt}"
        if decontaminate and has_ngram_overlap(combined, eval_ngrams, exact_prompts=exact_prompts):
            continue
        if deduplicate_prompts:
            pkey = normalize_prompt_key(row.get("prompt", ""))
            if pkey and pkey in seen_keys:
                continue
            if pkey:
                seen_keys.add(pkey)
        kept.append(row)
    return kept


def export_grpo_prompts_jsonl(
    output_path: str | Path,
    *,
    max_prompts: int = 80,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    seed: int = 42,
) -> Path:
    """Write disjoint verifiable GRPO prompts as JSONL for Stage 4 RL runs."""
    target = Path(output_path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    items = build_disjoint_grpo_prompts(max_prompts=max_prompts, eval_path=eval_path, seed=seed)
    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item) + "\n")
    os.replace(tmp, target)
    return target


def build_grounded_tool_preference_pairs(
    *,
    target_count: int = 40,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    decontaminate: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build decontaminated Stage 4 contrast pairs (tool-grounded/abstention vs hallucinated)."""
    base_pairs: list[dict[str, Any]] = [
        {
            "prompt": "Count how many r letters are in strawberry.",
            "chosen": [
                {"role": "assistant", "content": '<|python|>print("strawberry".lower().count("r"))</|python|>'},
                {"role": "tool_out", "content": "3"},
                {"role": "assistant", "content": "There are 3 occurrences of r in strawberry."},
            ],
            "rejected": "There are 2 occurrences of r in strawberry.",
        },
        {
            "prompt": "What was Acme Photonics Q4 2025 revenue?",
            "chosen": [
                {"role": "assistant", "content": "<|search|>Acme Photonics Q4 2025 revenue</|search|>"},
                {"role": "tool_out", "content": "Acme Photonics builds optical transceivers in Austin."},
                {"role": "assistant", "content": "I cannot determine the Q4 2025 revenue because it is not provided in the retrieved results."},
            ],
            "rejected": "Acme Photonics reported $14 million in Q4 2025 revenue.",
        },
        {
            "prompt": "How many 'o' letters appear in 'microprocessor'?",
            "chosen": [
                {"role": "assistant", "content": '<|python|>print("microprocessor".lower().count("o"))</|python|>'},
                {"role": "tool_out", "content": "3"},
                {"role": "assistant", "content": "There are 3 'o' letters in 'microprocessor'."},
            ],
            "rejected": "There are 2 'o' letters in 'microprocessor'.",
        },
        {
            "prompt": "What is the melting point of gallium in Celsius?",
            "chosen": [
                {"role": "assistant", "content": "<|search|>melting point gallium Celsius</|search|>"},
                {"role": "tool_out", "content": "[1] Gallium melts at 29.76 degrees Celsius at standard pressure."},
                {"role": "assistant", "content": "Gallium melts at 29.76 degrees Celsius at standard pressure."},
            ],
            "rejected": "Gallium melts at roughly 65 degrees Celsius.",
        },
        {
            "prompt": "How many daily active users did Vespera Cloud record in January 2026?",
            "chosen": [
                {"role": "assistant", "content": "<|search|>Vespera Cloud January 2026 daily active users</|search|>"},
                {"role": "tool_out", "content": "[1] Vespera Cloud provides object storage across three European availability zones."},
                {"role": "assistant", "content": "I cannot confirm Vespera Cloud's January 2026 daily active user count because the retrieved results contain no usage figures."},
            ],
            "rejected": "Vespera Cloud averaged 1.8 million daily active users in January 2026.",
        },
        {
            "prompt": "Compute 46 * 23 accurately.",
            "chosen": [
                {"role": "assistant", "content": "<|python|>print(46 * 23)</|python|>"},
                {"role": "tool_out", "content": "1058"},
                {"role": "assistant", "content": "46 * 23 equals 1058."},
            ],
            "rejected": "46 * 23 equals 1048.",
        },
        {
            "prompt": "Why does grouped-query attention save KV cache memory?",
            "chosen": "Grouped-query attention shares key and value projections across groups of query heads, reducing the per-layer KV cache size proportionally.",
            "rejected": "Grouped-query attention removes all attention heads after prefill so nothing stays in memory.",
        },
    ]
    cleaned = deduplicate_and_decontaminate_preferences(
        base_pairs,
        eval_path=eval_path,
        decontaminate=decontaminate,
        deduplicate_prompts=True,
    )
    if not cleaned or target_count <= len(cleaned):
        return cleaned[: max(0, int(target_count))]
    rng = random.Random(int(seed))
    expanded = list(cleaned)
    while len(expanded) < int(target_count):
        expanded.append(dict(cleaned[len(expanded) % len(cleaned)]))
    rng.shuffle(expanded)
    return expanded[: int(target_count)]


def stream_smoltalk2_preferences(
    *,
    split: str | None = None,
    max_examples: int = 50_000,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream Stage 4 preference pairs from ``HuggingFaceTB/smoltalk2`` ('Preference')."""
    emitted = 0
    missing_col_count = 0
    for row in _open_smoltalk2_rows(
        "Preference", split=split, hf_token=hf_token, loader_fn=loader_fn
    ):
        if not isinstance(row, Mapping):
            continue
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        prompt = row.get("prompt")
        if prompt is None and row.get("messages") is not None:
            prompt = row.get("messages")
        if chosen is None or rejected is None:
            missing_col_count += 1
            if missing_col_count >= 10 and emitted == 0:
                raise ValueError(
                    f"{SMOLTALK2_REPO} ('Preference') rows missing 'chosen'/'rejected'; "
                    f"observed keys: {sorted(row.keys())}."
                )
            continue
        missing_col_count = 0
        yield {
            "prompt": prompt if prompt is not None else "",
            "chosen": chosen,
            "rejected": rejected,
        }
        emitted += 1
        if emitted >= max_examples:
            break


def _parse_custom_repo_spec(
    source: str,
    config_name: str | None = None,
) -> tuple[str, str | None]:
    if config_name is None and "::" in source:
        repo_part, cfg_part = source.split("::", 1)
        return repo_part.strip(), (cfg_part.strip() or None)
    return source.strip(), config_name


def _iter_local_jsonl_rows(paths: Sequence[Path]) -> Iterator[Mapping[str, Any]]:
    for file_path in sorted(paths):
        if file_path.suffix.lower() == ".json":
            payload = json.loads(file_path.read_text(encoding="utf-8"))
            rows = payload.get("items") if isinstance(payload, dict) else payload
            if not isinstance(rows, list):
                raise ValueError(
                    f"JSON file {file_path} must contain a list of objects or an {{'items': [...]}} object."
                )
            for row in rows:
                if isinstance(row, Mapping):
                    yield row
            continue

        opener = gzip.open if file_path.suffix.lower() == ".gz" else Path.open
        with opener(file_path, "rt", encoding="utf-8") as handle:
            for line_num, raw in enumerate(handle, start=1):
                stripped = raw.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if not isinstance(row, Mapping):
                    raise ValueError(
                        f"Line {line_num} in {file_path} must be a JSON object."
                    )
                yield row


def _iter_local_parquet_rows(
    parquet_files: Sequence[Path],
    *,
    split: str = "train",
) -> Iterator[Mapping[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        pq = None

    if pq is not None:
        for pq_path in sorted(parquet_files):
            pf = pq.ParquetFile(str(pq_path))
            for batch in pf.iter_batches():
                cols = batch.to_pydict()
                names = list(cols.keys())
                if not names:
                    continue
                num_rows = len(cols[names[0]])
                for idx in range(num_rows):
                    yield {name: cols[name][idx] for name in names}
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Reading local '.parquet' datasets requires either the 'pyarrow' or 'datasets' package."
        ) from exc

    data_files = [str(p) for p in sorted(parquet_files)]
    ds = load_dataset("parquet", data_files=data_files, split=split, streaming=True)
    yield from iter(ds)


def open_custom_dataset_rows(
    source: str | Path,
    *,
    config_name: str | None = None,
    split: str = "train",
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[Mapping[str, Any]]:
    """Open rows from a DataClean local JSONL/Parquet file, directory, or HF Hub repo."""
    raw_source = str(source).strip()
    local_candidate = Path(raw_source).expanduser()
    if local_candidate.exists():
        resolved = local_candidate.resolve()
        if resolved.is_file():
            suffix = resolved.suffix.lower()
            if suffix == ".parquet":
                yield from _iter_local_parquet_rows([resolved], split=split)
                return
            yield from _iter_local_jsonl_rows([resolved])
            return

        pq_files = sorted(resolved.rglob("*.parquet"))
        if pq_files:
            yield from _iter_local_parquet_rows(pq_files, split=split)
            return
        jsonl_files = sorted(
            [
                *resolved.rglob("*.jsonl"),
                *resolved.rglob("*.jsonl.gz"),
                *resolved.rglob("*.json"),
            ]
        )
        if not jsonl_files:
            raise FileNotFoundError(
                f"Custom dataset directory {resolved} contains no .parquet, .jsonl, .jsonl.gz, or .json files."
            )
        yield from _iter_local_jsonl_rows(jsonl_files)
        return

    repo_id, parsed_config = _parse_custom_repo_spec(raw_source, config_name)
    spec = CorpusSourceSpec(
        repo_id=repo_id,
        config_name=parsed_config,
        split=split or "train",
    )
    ds = _open_streaming_dataset(spec, hf_token=hf_token, loader_fn=loader_fn)
    yield from iter(ds)


def iter_custom_text_dataset(
    source: str | Path,
    *,
    config_name: str | None = None,
    split: str = "train",
    text_columns: Sequence[str] = ("text", "content", "code", "phrase"),
    max_examples: int | None = None,
    skip_documents: int = 0,
    raw_skip_documents: int = 0,
    enable_quality_filters: bool = False,
    is_code: bool = False,
    is_python: bool = False,
    decontaminate_eval: bool = False,
    eval_path: str | Path | None = DEFAULT_EVAL_BENCHMARK_PATH,
    max_chars: int | None = None,
    exclude_think: bool = False,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
    on_document_seen: Callable[[int], None] | None = None,
    on_raw_document_consumed: Callable[[int], None] | None = None,
) -> Iterator[str]:
    """Stream text documents from a pre-cleaned DataClean JSONL/Parquet/HF source."""
    eval_ngrams: set[tuple[str, ...]] = set()
    exact_prompts: set[str] = set()
    if decontaminate_eval:
        eval_ngrams, exact_prompts = build_eval_13gram_index(eval_path)

    spec = CorpusSourceSpec(
        repo_id=str(source),
        text_columns=tuple(text_columns),
        format_messages=True,
    )
    emitted = 0
    seen_total = 0
    raw_consumed = 0
    for row in open_custom_dataset_rows(
        source,
        config_name=config_name,
        split=split,
        hf_token=hf_token,
        loader_fn=loader_fn,
    ):
        raw_consumed += 1
        if on_raw_document_consumed is not None:
            on_raw_document_consumed(raw_consumed)
        if raw_consumed <= int(raw_skip_documents):
            continue
        if not isinstance(row, Mapping):
            continue
        text = _extract_row_text(row, spec)
        if not text:
            continue
        if exclude_think and _contains_think_tag(text):
            continue
        if max_chars is not None and len(text) > int(max_chars):
            continue
        if enable_quality_filters and "messages" not in row and "turns" not in row:
            text = clean_and_filter_document(
                text,
                is_code=is_code,
                is_python=is_python,
            )
            if not text:
                continue
        if decontaminate_eval and has_ngram_overlap(
            text, eval_ngrams, exact_prompts=exact_prompts
        ):
            continue
        seen_total += 1
        if on_document_seen is not None:
            on_document_seen(seen_total)
        if int(raw_skip_documents) == 0 and seen_total <= int(skip_documents):
            continue
        yield text
        emitted += 1
        if max_examples is not None and emitted >= int(max_examples):
            break


def iter_custom_sft_trajectories(
    source: str | Path,
    *,
    config_name: str | None = None,
    split: str = "train",
    max_examples: int | None = None,
    tokenizer: Any = None,
    max_length: int = 4096,
    exclude_think: bool = True,
    include_think: bool = False,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[list[dict[str, str]]]:
    """Stream Stage 3 multi-turn SFT trajectories from DataClean JSONL/Parquet/HF sources."""
    effective_exclude_think = bool(exclude_think and not include_think)
    emitted = 0
    for row in open_custom_dataset_rows(
        source,
        config_name=config_name,
        split=split,
        hf_token=hf_token,
        loader_fn=loader_fn,
    ):
        if not isinstance(row, Mapping):
            continue
        raw_turns = row.get("turns") or row.get("messages")
        if isinstance(raw_turns, str):
            try:
                raw_turns = json.loads(raw_turns)
            except ValueError:
                continue
        if not isinstance(raw_turns, Sequence) or isinstance(raw_turns, (str, bytes)):
            continue
        turns = _normalize_smoltalk2_turns(raw_turns)
        if not any(t["role"] == "assistant" for t in turns):
            continue
        if effective_exclude_think and any(_contains_think_tag(t["content"]) for t in turns):
            continue
        if (
            tokenizer is not None
            and encode_sft_trajectory(
                turns,
                tokenizer,
                max_length=max_length,
                skip_if_exceeds_max_length=True,
            )
            is None
        ):
            continue
        yield turns
        emitted += 1
        if max_examples is not None and emitted >= int(max_examples):
            break


def load_custom_preference_pairs(
    source: str | Path,
    *,
    config_name: str | None = None,
    split: str = "train",
    max_examples: int | None = None,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> list[dict[str, Any]]:
    """Load Stage 4 preference pairs ({'prompt', 'chosen', 'rejected'}) from JSONL/Parquet/HF."""
    pairs: list[dict[str, Any]] = []
    for row in open_custom_dataset_rows(
        source,
        config_name=config_name,
        split=split,
        hf_token=hf_token,
        loader_fn=loader_fn,
    ):
        if not isinstance(row, Mapping):
            continue
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        if chosen is None or rejected is None:
            continue
        for field_name in ("chosen", "rejected"):
            val = chosen if field_name == "chosen" else rejected
            if isinstance(val, str) and val.lstrip().startswith(("[", "{")):
                try:
                    parsed = json.loads(val)
                    if field_name == "chosen":
                        chosen = parsed
                    else:
                        rejected = parsed
                except ValueError:
                    pass
        prompt = row.get("prompt")
        if prompt is None and row.get("messages") is not None:
            prompt = row.get("messages")
        pairs.append(
            {
                "prompt": prompt if prompt is not None else "",
                "chosen": chosen,
                "rejected": rejected,
            }
        )
        if max_examples is not None and len(pairs) >= int(max_examples):
            break
    return pairs


def load_jsonl_trajectories(path: str | Path) -> list[list[dict[str, Any]]]:
    """Load Stage 3 multi-turn trajectories from a JSONL file."""
    file_path = Path(path).expanduser().resolve()
    trajectories: list[list[dict[str, Any]]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line_num, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            turns = row.get("turns") if isinstance(row, dict) else None
            if not isinstance(turns, list) or not turns:
                raise ValueError(
                    f"Line {line_num} in {file_path} must be a JSON object with a non-empty 'turns' list."
                )
            trajectories.append(turns)
    return trajectories


__all__ = [
    "CorpusSourceSpec",
    "DEFAULT_EVAL_BENCHMARK_PATH",
    "DEFAULT_SMOLTALK2_MAX_CHARS",
    "DEFAULT_SMOLTALK2_MAX_TOKENS",
    "FINEMATH_REPO",
    "FINEPDFS_DCLM_FINEWEB_REPO",
    "FINEPHRASE_REPO",
    "NEMOTRON_CLIMBMIX_REPO",
    "PackedShardSummary",
    "SMOLTALK2_MID_EXCLUDED_TOKENS",
    "SMOLTALK2_REPO",
    "SMOLTALK2_SFT_ENGLISH_ALLOWLIST",
    "SMOLLM_PYTHON_EDU_SUBSET",
    "SOFTWARE_HERITAGE_S3_BASE",
    "ChatFormat",
    "STAGE1_SMOLLM_SUBSETS",
    "STAGE1_STARCODER_DEFAULT_WEIGHTS",
    "STARCODERDATA_REPO",
    "SWALLOW_CODE_V2_REPO",
    "SWALLOW_MATH_V2_REPO",
    "VALID_CHAT_FORMATS",
    "build_builtin_stage2_traces",
    "build_builtin_stage3_trajectories",
    "build_disjoint_grpo_prompts",
    "build_eval_13gram_index",
    "build_grounded_tool_preference_pairs",
    "build_stage1_25b_sources",
    "build_stage2_4b_sources",
    "build_stage3_tool_and_abstention_trajectories",
    "clean_and_filter_document",
    "compress_file_zstd",
    "decompress_file_zstd",
    "deduplicate_and_decontaminate_preferences",
    "deduplicate_and_decontaminate_sft",
    "duplicate_line_ratio",
    "encode_sft_trajectory",
    "export_grpo_prompts_jsonl",
    "fetch_software_heritage_blob",
    "format_stage2_conversation",
    "has_ngram_overlap",
    "iter_custom_sft_trajectories",
    "iter_custom_text_dataset",
    "load_custom_preference_pairs",
    "load_grpo_prompts_jsonl",
    "load_jsonl_trajectories",
    "load_pack_cursor",
    "normalize_decontam_tokens",
    "normalize_prompt_key",
    "open_custom_dataset_rows",
    "pack_stage1_texts_to_shards",
    "pack_stage3_sft_trajectories",
    "pack_token_documents_to_shards",
    "passes_code_quality_filter",
    "passes_python_syntax_filter",
    "pull_and_decompress_shards",
    "repeated_ngram_ratio",
    "save_pack_cursor",
    "stream_smoltalk2_documents",
    "stream_smoltalk2_preferences",
    "stream_smoltalk2_sft_trajectories",
    "stream_stage1_25b_corpus",
    "stream_stage1_corpus",
    "stream_stage2_4b_corpus",
    "stream_stage2_smoltalk_documents",
    "stream_weighted_corpus",
    "strip_web_boilerplate",
    "upload_and_prune_shard_batch",
]
