"""Tokenizer builder and reserved special-token invariants for tool-using Q&A."""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
from typing import Any

PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"

USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
SEARCH_OPEN_TOKEN = "<|search|>"
SEARCH_CLOSE_TOKEN = "</|search|>"
PYTHON_OPEN_TOKEN = "<|python|>"
PYTHON_CLOSE_TOKEN = "</|python|>"
TOOL_OUT_OPEN_TOKEN = "<|tool_out|>"
TOOL_OUT_CLOSE_TOKEN = "</|tool_out|>"
END_TOKEN = "<|end|>"

QNA_BASE_SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
)

QNA_TOOL_TOKENS: tuple[str, ...] = (
    USER_TOKEN,
    ASSISTANT_TOKEN,
    SEARCH_OPEN_TOKEN,
    SEARCH_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    PYTHON_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    END_TOKEN,
)

QNA_SPECIAL_TOKENS: tuple[str, ...] = QNA_BASE_SPECIAL_TOKENS + QNA_TOOL_TOKENS

# Core special tokens explicitly required to occupy single reserved IDs upfront.
REQUIRED_TOOL_TOKENS: tuple[str, ...] = (
    USER_TOKEN,
    ASSISTANT_TOKEN,
    SEARCH_OPEN_TOKEN,
    SEARCH_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    PYTHON_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    END_TOKEN,
    PAD_TOKEN,
    EOS_TOKEN,
)


def validate_qna_tokenizer(tokenizer: Any) -> dict[str, int]:
    """Verify every required Q&A and tool token maps to a distinct single token ID."""
    vocab = tokenizer.get_vocab()
    token_ids: dict[str, int] = {}
    seen_ids: dict[int, str] = {}
    for token in REQUIRED_TOOL_TOKENS:
        if token not in vocab:
            raise ValueError(f"Tokenizer is missing reserved special token {token!r}.")
        tok_id = int(vocab[token])
        if tok_id in seen_ids:
            raise ValueError(
                f"Special token {token!r} shares ID {tok_id} with {seen_ids[tok_id]!r}."
            )
        seen_ids[tok_id] = token
        encoded = tokenizer.encode(token, add_special_tokens=False)
        if encoded != [tok_id]:
            raise ValueError(
                f"Special token {token!r} must encode as single ID [{tok_id}], got {encoded}."
            )
        decoded = tokenizer.decode([tok_id], skip_special_tokens=False)
        if decoded.strip() != token and decoded != token:
            raise ValueError(
                f"Special token ID {tok_id} decoded to {decoded!r}, expected {token!r}."
            )
        token_ids[token] = tok_id
    if getattr(tokenizer, "eos_token_id", None) is None:
        raise ValueError("Tokenizer must define eos_token_id.")
    if getattr(tokenizer, "pad_token_id", None) is None:
        raise ValueError("Tokenizer must define pad_token_id.")
    return token_ids


def build_qna_bpe_tokenizer(
    texts: Iterable[str],
    *,
    vocab_size: int = 16384,
    min_frequency: int = 2,
    output_dir: str | Path | None = None,
) -> Any:
    """Train a compact byte-level BPE tokenizer with reserved tool special tokens upfront."""
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 512:
        raise ValueError("vocab_size must be an integer >= 512.")
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast
    except ImportError as exc:
        raise RuntimeError(
            "Building a Q&A BPE tokenizer requires 'tokenizers' and 'transformers'. "
            "Install optional pretraining extras (e.g. `pip install tokenizers transformers`)."
        ) from exc

    backend = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=max(1, int(min_frequency)),
        special_tokens=list(QNA_SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def _non_empty_texts() -> Iterable[str]:
        count = 0
        for item in texts:
            text = str(item)
            if text:
                count += 1
                yield text
        if count == 0:
            raise ValueError("At least one non-empty training text is required.")

    backend.train_from_iterator(_non_empty_texts(), trainer=trainer)

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=BOS_TOKEN,
        eos_token=EOS_TOKEN,
        pad_token=PAD_TOKEN,
        unk_token=UNK_TOKEN,
        additional_special_tokens=list(QNA_TOOL_TOKENS),
    )
    token_ids = validate_qna_tokenizer(tokenizer)

    if output_dir is not None:
        save_qna_tokenizer(tokenizer, output_dir, token_ids=token_ids)

    return tokenizer


def extend_hf_tokenizer(
    base_tokenizer: str | Path | Any,
    *,
    output_dir: str | Path | None = None,
) -> Any:
    """Extend an existing Hugging Face tokenizer with TrainLM Q&A special tokens."""
    if isinstance(base_tokenizer, (str, Path)):
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Extending a Hugging Face tokenizer requires 'transformers'."
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(str(base_tokenizer))
    else:
        tokenizer = base_tokenizer

    if getattr(tokenizer, "pad_token", None) is None:
        if getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": PAD_TOKEN})
    if getattr(tokenizer, "eos_token", None) is None:
        tokenizer.add_special_tokens({"eos_token": EOS_TOKEN})

    vocab = tokenizer.get_vocab()
    missing_additional = [
        tok
        for tok in (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, *QNA_TOOL_TOKENS)
        if tok not in vocab
    ]
    if missing_additional:
        tokenizer.add_special_tokens({"additional_special_tokens": missing_additional})

    token_ids = validate_qna_tokenizer(tokenizer)
    if output_dir is not None:
        save_qna_tokenizer(tokenizer, output_dir, token_ids=token_ids)
    return tokenizer


def save_qna_tokenizer(
    tokenizer: Any,
    output_dir: str | Path,
    *,
    token_ids: dict[str, int] | None = None,
) -> Path:
    """Persist tokenizer files plus explicit special-token ID metadata."""
    resolved = token_ids if token_ids is not None else validate_qna_tokenizer(tokenizer)
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(target)
    meta = {
        "vocab_size": len(tokenizer),
        "special_tokens": resolved,
        "eos_token_id": int(tokenizer.eos_token_id),
        "pad_token_id": int(tokenizer.pad_token_id),
        "bos_token_id": (
            int(tokenizer.bos_token_id)
            if getattr(tokenizer, "bos_token_id", None) is not None
            else None
        ),
    }
    (target / "qna_special_tokens.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


__all__ = [
    "ASSISTANT_TOKEN",
    "BOS_TOKEN",
    "END_TOKEN",
    "EOS_TOKEN",
    "PAD_TOKEN",
    "PYTHON_CLOSE_TOKEN",
    "PYTHON_OPEN_TOKEN",
    "QNA_BASE_SPECIAL_TOKENS",
    "QNA_SPECIAL_TOKENS",
    "QNA_TOOL_TOKENS",
    "REQUIRED_TOOL_TOKENS",
    "SEARCH_CLOSE_TOKEN",
    "SEARCH_OPEN_TOKEN",
    "TOOL_OUT_CLOSE_TOKEN",
    "TOOL_OUT_OPEN_TOKEN",
    "UNK_TOKEN",
    "USER_TOKEN",
    "build_qna_bpe_tokenizer",
    "extend_hf_tokenizer",
    "save_qna_tokenizer",
    "validate_qna_tokenizer",
]
