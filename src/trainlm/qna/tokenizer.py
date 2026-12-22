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


def build_qna_superbpe_tokenizer(
    texts: Iterable[str],
    *,
    vocab_size: int = 16384,
    stage1_ratio: float = 0.8,
    min_frequency: int = 2,
    output_dir: str | Path | None = None,
) -> Any:
    """Train a two-stage SuperBPE tokenizer with reserved tool special tokens.

    Stage 1 trains a standard whitespace-isolated ByteLevel BPE up to
    ``int(vocab_size * stage1_ratio)``. Stage 2 inherits Stage 1's exact vocab
    and merge table and continues BPE merging across whitespace boundaries
    (``ByteLevel(use_regex=False)``) up to ``vocab_size`` (aligned to 128).
    """
    if isinstance(vocab_size, bool) or not isinstance(vocab_size, int) or vocab_size < 512:
        raise ValueError("vocab_size must be an integer >= 512.")
    if vocab_size % 128 != 0:
        raise ValueError("vocab_size must be a multiple of 128 for SuperBPE.")
    if not (0.1 <= float(stage1_ratio) <= 0.99):
        raise ValueError("stage1_ratio must be in [0.1, 0.99].")
    try:
        from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
        from transformers import PreTrainedTokenizerFast
    except ImportError as exc:
        raise RuntimeError(
            "Building a Q&A SuperBPE tokenizer requires 'tokenizers' and 'transformers'."
        ) from exc

    corpus = [str(t) for t in texts if str(t)]
    if not corpus:
        raise ValueError("At least one non-empty training text is required.")

    stage1_vocab_size = max(512, min(vocab_size - 1, int(vocab_size * float(stage1_ratio))))
    if stage1_vocab_size <= len(QNA_SPECIAL_TOKENS) + 256:
        stage1_vocab_size = min(vocab_size - 1, len(QNA_SPECIAL_TOKENS) + 256)

    # Stage 1: standard whitespace-isolated ByteLevel BPE
    s1_backend = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
    s1_backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    s1_backend.decoder = decoders.ByteLevel()
    s1_trainer = trainers.BpeTrainer(
        vocab_size=stage1_vocab_size,
        min_frequency=max(1, int(min_frequency)),
        special_tokens=list(QNA_SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    s1_backend.train_from_iterator(corpus, trainer=s1_trainer)

    s1_json = json.loads(s1_backend.to_str())
    vocab: dict[str, int] = dict(s1_json["model"]["vocab"])
    raw_merges = s1_json["model"]["merges"]
    merges: list[tuple[str, str]] = [
        tuple(m.split(" ", 1)) if isinstance(m, str) else (m[0], m[1])
        for m in raw_merges
    ]

    # Stage 2: relax whitespace barrier and train remaining merges in Rust by mapping
    # each non-special Stage-1 token ID to a unique Supplementary PUA-A codepoint
    # (U+F0000 + tid), splitting only on special tokens / newlines so merges never
    # absorb special tokens.
    PUA_BASE = 0xF0000
    special_set = set(QNA_SPECIAL_TOKENS)
    special_id_set = {vocab[tok] for tok in QNA_SPECIAL_TOKENS if tok in vocab}
    id_to_tok: dict[int, str] = {tid: tok for tok, tid in vocab.items()}

    pua_segments: list[str] = []
    present_pua: set[str] = set()
    # Split on special tokens and newlines before PUA encoding so multi-word spans
    # within a paragraph/turn can merge freely without crossing special boundaries.
    for doc in corpus:
        enc = s1_backend.encode(doc, add_special_tokens=False)
        seg: list[str] = []
        for tid, tok_str in zip(enc.ids, enc.tokens):
            if tid in special_id_set or tok_str in special_set:
                if len(seg) >= 2:
                    pua_segments.append("".join(seg))
                seg = []
                continue
            ch = chr(PUA_BASE + tid)
            seg.append(ch)
            present_pua.add(ch)
            # Break segment at newline tokens (ByteLevel maps '\n' to 'Ċ')
            if "Ċ" in tok_str:
                if len(seg) >= 2:
                    pua_segments.append("".join(seg))
                seg = []
        if len(seg) >= 2:
            pua_segments.append("".join(seg))

    num_new_merges = max(0, vocab_size - len(vocab))
    if pua_segments and num_new_merges > 0:
        s2_rust = Tokenizer(models.BPE())
        # No regex splitting on spaces/punctuation: PUA codepoints form a single unit.
        s2_rust.pre_tokenizer = pre_tokenizers.Split(pattern="\n", behavior="removed")
        s2_rust_trainer = trainers.BpeTrainer(
            vocab_size=len(present_pua) + num_new_merges,
            min_frequency=max(1, int(min_frequency)),
            initial_alphabet=sorted(present_pua),
        )
        s2_rust.train_from_iterator(pua_segments, trainer=s2_rust_trainer)

        s2_rust_json = json.loads(s2_rust.to_str())
        s2_raw_merges = s2_rust_json["model"]["merges"]
        pua_to_tok: dict[str, str] = {
            chr(PUA_BASE + tid): tok_str for tid, tok_str in id_to_tok.items()
        }
        for raw_m in s2_raw_merges:
            if len(vocab) >= vocab_size:
                break
            if isinstance(raw_m, str):
                pa, pb = raw_m.split(" ", 1)
            else:
                pa, pb = raw_m[0], raw_m[1]
            tok_a = pua_to_tok.get(pa)
            tok_b = pua_to_tok.get(pb)
            if tok_a is None or tok_b is None:
                continue
            merged_tok = tok_a + tok_b
            pua_to_tok[pa + pb] = merged_tok
            if merged_tok in vocab or merged_tok in special_set:
                continue
            vocab[merged_tok] = len(vocab)
            merges.append((tok_a, tok_b))

    s2_backend = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token=UNK_TOKEN))
    s2_backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    s2_backend.decoder = decoders.ByteLevel()
    s2_backend.add_special_tokens([AddedToken(tok, special=True) for tok in QNA_SPECIAL_TOKENS])

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=s2_backend,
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
