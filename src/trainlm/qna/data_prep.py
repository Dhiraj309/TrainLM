"""Stage 1-3 streaming dataset preparation and TokenSidecar SFT packing for Q&A."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
import random
from typing import Any
import urllib.request
import warnings

from trainlm.data.writer import write_packed_binary_shard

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


@dataclass(frozen=True, slots=True)
class PackedShardSummary:
    stage: str
    output_dir: Path
    manifest_paths: tuple[Path, ...]
    total_tokens: int
    total_documents: int
    has_sidecars: bool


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
) -> PackedShardSummary:
    """Pack token (and optional TokenSidecar) documents into checksummed uint32 shards."""
    if shard_tokens < 1:
        raise ValueError("shard_tokens must be >= 1.")
    if max_total_tokens is not None and max_total_tokens < 1:
        raise ValueError("max_total_tokens must be >= 1 when provided.")

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)

    target_iter = iter(target_id_documents) if target_id_documents is not None else None
    mask_iter = iter(loss_mask_documents) if loss_mask_documents is not None else None

    shard_docs: list[list[int]] = []
    shard_targets: list[list[int]] = []
    shard_masks: list[list[int]] = []
    shard_token_count = 0
    shard_index = 0
    total_tokens = 0
    total_documents = 0
    manifests: list[Path] = []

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
        shard_docs.clear()
        shard_targets.clear()
        shard_masks.clear()
        shard_token_count = 0
        shard_index += 1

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
    if not manifests:
        raise ValueError("No non-empty documents were produced for shard packing.")

    return PackedShardSummary(
        stage=stage,
        output_dir=root,
        manifest_paths=tuple(manifests),
        total_tokens=total_tokens,
        total_documents=total_documents,
        has_sidecars=(target_iter is not None or mask_iter is not None),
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


def encode_sft_trajectory(
    turns: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_length: int = 2048,
    include_document_eos: bool = True,
) -> dict[str, list[int]] | None:
    """Encode a multi-turn Stage 3 SFT trajectory with strict TokenSidecar masking.

    Invariants:
    - All ``<|user|>...<|end|>`` prompt tokens receive ``loss_mask=0``, ``target_id=-100``.
    - All ``<|tool_out|>...</|tool_out|>`` tokens receive ``loss_mask=0``, ``target_id=-100``.
    - The ``<|assistant|>`` role header receives ``loss_mask=0``, ``target_id=-100``.
    - Assistant tool calls, assistant answers, and assistant ``<|end|>`` receive
      ``loss_mask=1`` and ``target_id=token_id``.
    - Trailing document ``<|eos|>`` boundary receives ``loss_mask=0``, ``target_id=-100``.
    """
    user_id = _special_token_id(tokenizer, USER_TOKEN)
    assistant_id = _special_token_id(tokenizer, ASSISTANT_TOKEN)
    tool_open_id = _special_token_id(tokenizer, TOOL_OUT_OPEN_TOKEN)
    tool_close_id = _special_token_id(tokenizer, TOOL_OUT_CLOSE_TOKEN)
    end_id = _special_token_id(tokenizer, END_TOKEN)
    eos_id = int(tokenizer.eos_token_id)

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

    if max_length < 2:
        raise ValueError("max_length must be >= 2.")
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
) -> PackedShardSummary:
    """Pack Stage 3 multi-turn tool-use trajectories into TokenSidecar shards."""
    resolved_vocab = int(vocab_size if vocab_size is not None else len(tokenizer))
    encoded_inputs: list[list[int]] = []
    encoded_targets: list[list[int]] = []
    encoded_masks: list[list[int]] = []

    for turns in trajectories:
        item = encode_sft_trajectory(turns, tokenizer, max_length=max_length)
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


def _extract_row_text(row: Mapping[str, Any], spec: CorpusSourceSpec) -> str | None:
    for col in spec.text_columns:
        val = row.get(col)
        if val is not None:
            text = str(val).strip()
            if text:
                return text
    return None


def build_stage1_25b_sources(
    *,
    include_starcoder: bool = True,
    starcoder_dirs: Sequence[str] = ("python", "markdown"),
    finemath_subsets: Sequence[str] = ("finemath-3plus", "finemath-4plus"),
    include_climb_mix: bool = False,
    allow_noncommercial: bool = False,
) -> tuple[CorpusSourceSpec, ...]:
    """Build weighted direct-text Hugging Face sources for the 25B Stage 1 mix."""
    if include_climb_mix and not allow_noncommercial:
        raise ValueError(
            f"{NEMOTRON_CLIMBMIX_REPO} requires explicit --allow-noncommercial confirmation."
        )
    sources: list[CorpusSourceSpec] = [
        CorpusSourceSpec(
            repo_id=FINEPDFS_DCLM_FINEWEB_REPO,
            weight=0.55,
            text_columns=("text", "content"),
        ),
        CorpusSourceSpec(
            repo_id=FINEPHRASE_REPO,
            weight=0.15,
            text_columns=("text", "phrase", "content"),
        ),
    ]
    if include_starcoder:
        code_weight = 0.20 / max(1, len(starcoder_dirs))
        for data_dir in starcoder_dirs:
            sources.append(
                CorpusSourceSpec(
                    repo_id=STARCODERDATA_REPO,
                    data_dir=str(data_dir),
                    weight=code_weight,
                    text_columns=("content", "text"),
                    gated=True,
                )
            )
    if finemath_subsets:
        math_weight = 0.10 / max(1, len(finemath_subsets))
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


def stream_weighted_corpus(
    sources: Sequence[CorpusSourceSpec],
    *,
    max_total_documents: int | None = None,
    seed: int = 42,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[str]:
    """Deterministically mix documents across weighted streaming HF sources."""
    active: list[tuple[CorpusSourceSpec, Iterator[Mapping[str, Any]], int]] = []
    for spec in sources:
        if spec.weight <= 0:
            continue
        ds = _open_streaming_dataset(spec, hf_token=hf_token, loader_fn=loader_fn)
        active.append((spec, iter(ds), 0))

    if not active:
        return

    rng = random.Random(int(seed))
    emitted_total = 0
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
        missing_col_counts[idx] = 0
        emitted_per_source[idx] += 1
        emitted_total += 1
        yield text


def stream_stage1_25b_corpus(
    *,
    max_total_documents: int = 100_000,
    include_starcoder: bool = True,
    starcoder_dirs: Sequence[str] = ("python", "markdown"),
    finemath_subsets: Sequence[str] = ("finemath-3plus", "finemath-4plus"),
    include_climb_mix: bool = False,
    allow_noncommercial: bool = False,
    seed: int = 42,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[str]:
    """Stream the weighted 25B direct-text corpus (finepdfs/finephrase/starcoderdata/finemath)."""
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
        seed=seed,
        hf_token=hf_token,
        loader_fn=loader_fn,
    )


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


def _open_smoltalk2_rows(
    split_group: str,
    *,
    split: str | None = None,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[Mapping[str, Any]]:
    if split_group not in {"Mid", "SFT", "Preference"}:
        raise ValueError(
            f"Unsupported smoltalk2 split_group {split_group!r}; expected 'Mid', 'SFT', or 'Preference'."
        )
    token = _resolve_hf_token(hf_token)
    if loader_fn is not None:
        spec = CorpusSourceSpec(
            repo_id=SMOLTALK2_REPO,
            config_name=split_group,
            split=split or "train",
        )
        yield from iter(_open_streaming_dataset(spec, hf_token=token, loader_fn=loader_fn))
        return

    try:
        from datasets import get_dataset_split_names, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Streaming HuggingFaceTB/smoltalk2 requires the 'datasets' package."
        ) from exc

    split_names: Sequence[str]
    if split is not None:
        split_names = (split,)
    else:
        available = get_dataset_split_names(SMOLTALK2_REPO, split_group, token=token)
        non_think = [s for s in available if not s.endswith("_think")]
        split_names = non_think or available

    for split_name in split_names:
        kwargs: dict[str, Any] = {"split": split_name, "streaming": True}
        if token is not None:
            kwargs["token"] = token
        ds = load_dataset(SMOLTALK2_REPO, split_group, **kwargs)
        yield from iter(ds)


def stream_smoltalk2_documents(
    *,
    split_group: str = "Mid",
    split: str | None = None,
    max_examples: int = 50_000,
    include_builtin_traces: bool = True,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[str]:
    """Stream formatted Stage 2 documents from ``HuggingFaceTB/smoltalk2`` ('Mid'/'SFT')."""
    if include_builtin_traces:
        for trace in build_builtin_stage2_traces():
            yield format_stage2_conversation(trace, include_eos=True)

    emitted = 0
    missing_col_count = 0
    for row in _open_smoltalk2_rows(
        split_group, split=split, hf_token=hf_token, loader_fn=loader_fn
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
        if formatted:
            missing_col_count = 0
            yield formatted
            emitted += 1
            if emitted >= max_examples:
                break


def stream_smoltalk2_sft_trajectories(
    *,
    split: str | None = None,
    max_examples: int = 50_000,
    include_builtin_seed: bool = True,
    hf_token: str | None = None,
    loader_fn: Callable[..., Any] | None = None,
) -> Iterator[list[dict[str, str]]]:
    """Stream Stage 3 multi-turn trajectories from ``HuggingFaceTB/smoltalk2`` ('SFT')."""
    if include_builtin_seed:
        for item in build_builtin_stage3_trajectories():
            yield item["turns"]

    emitted = 0
    missing_col_count = 0
    for row in _open_smoltalk2_rows(
        "SFT", split=split, hf_token=hf_token, loader_fn=loader_fn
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
        missing_col_count = 0
        yield turns
        emitted += 1
        if emitted >= max_examples:
            break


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
    "FINEMATH_REPO",
    "FINEPDFS_DCLM_FINEWEB_REPO",
    "FINEPHRASE_REPO",
    "NEMOTRON_CLIMBMIX_REPO",
    "PackedShardSummary",
    "SMOLTALK2_REPO",
    "SMOLLM_PYTHON_EDU_SUBSET",
    "SOFTWARE_HERITAGE_S3_BASE",
    "STAGE1_SMOLLM_SUBSETS",
    "STARCODERDATA_REPO",
    "build_builtin_stage2_traces",
    "build_builtin_stage3_trajectories",
    "build_stage1_25b_sources",
    "encode_sft_trajectory",
    "fetch_software_heritage_blob",
    "format_stage2_conversation",
    "load_jsonl_trajectories",
    "pack_stage1_texts_to_shards",
    "pack_stage3_sft_trajectories",
    "pack_token_documents_to_shards",
    "stream_smoltalk2_documents",
    "stream_smoltalk2_preferences",
    "stream_smoltalk2_sft_trajectories",
    "stream_stage1_25b_corpus",
    "stream_stage1_corpus",
    "stream_stage2_smoltalk_documents",
    "stream_weighted_corpus",
]
