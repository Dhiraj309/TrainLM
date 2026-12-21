"""Streaming writer for explicit, validated uint32 packed-token shards."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from contextlib import ExitStack
import hashlib
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any, Literal

from .manifest import (
    DocumentIndex,
    PackedBinaryShardManifest,
    TokenSidecar,
)

_SHARD_ID = re.compile(r"[A-Za-z0-9._-]{1,96}\Z")
_UINT16_MAX = 65_535
_UINT16_LIMIT = 65_536
_UINT32_LIMIT = 1 << 32


def select_packed_token_dtype(
    vocab_size: int,
    *,
    max_token_id: int | None = None,
    token_dtype: Literal["auto", "uint16", "uint32"] = "auto",
) -> Literal["uint16", "uint32"]:
    """Select safe packed-shard token dtype (``'uint16'`` or ``'uint32'``).

    - ``token_dtype='auto'`` selects ``'uint32'`` whenever ``vocab_size > 65_536``
      or ``max_token_id > 65_535``, and ``'uint16'`` otherwise.
    - ``token_dtype='uint16'`` raises ``ValueError`` if ``vocab_size > 65_536``
      or ``max_token_id > 65_535``.
    - ``token_dtype='uint32'`` validates bounds within ``uint32`` and returns ``'uint32'``.
    """
    if (
        isinstance(vocab_size, bool)
        or not isinstance(vocab_size, int)
        or not 1 <= vocab_size <= _UINT32_LIMIT
    ):
        raise ValueError("vocab_size must be an integer in [1, 2**32].")
    if max_token_id is not None:
        if isinstance(max_token_id, bool) or not isinstance(max_token_id, int) or max_token_id < 0:
            raise ValueError("max_token_id must be a non-negative integer when provided.")
        if max_token_id >= _UINT32_LIMIT:
            raise ValueError(f"max_token_id={max_token_id} exceeds uint32 maximum ({_UINT32_LIMIT - 1}).")
    if token_dtype not in ("auto", "uint16", "uint32"):
        raise ValueError(
            f"Unsupported token_dtype={token_dtype!r}; expected 'auto', 'uint16', or 'uint32'."
        )

    exceeds_uint16 = vocab_size > _UINT16_LIMIT or (
        max_token_id is not None and max_token_id > _UINT16_MAX
    )
    if token_dtype == "uint16":
        if exceeds_uint16:
            raise ValueError(
                f"Cannot pack tokens into uint16: vocab_size={vocab_size}, "
                f"max_token_id={max_token_id} exceeds uint16 limit (65535); use token_dtype='uint32' or 'auto'."
            )
        return "uint16"
    if token_dtype == "uint32":
        return "uint32"
    return "uint32" if exceeds_uint16 else "uint16"


def _write_little_endian(
    stream,
    values: list[int],
    *,
    typecode: str,
    digest: Any,
) -> None:
    if not values:
        return
    block = array(typecode, values)
    if sys.byteorder != "little" and block.itemsize > 1:
        block.byteswap()
    payload = block.tobytes()
    stream.write(payload)
    digest.update(payload)


def write_packed_binary_shard(
    token_documents: Iterable[Iterable[int]],
    output_dir: str | Path,
    *,
    shard_id: str,
    vocab_size: int,
    token_dtype: Literal["uint32", "uint16", "auto"] = "uint32",
    flush_tokens: int = 65_536,
    target_id_documents: Iterable[Iterable[int]] | None = None,
    loss_mask_documents: Iterable[Iterable[int]] | None = None,
) -> Path:
    """Write documents as one little-endian uint32 or uint16 shard plus a manifest.

    The source can be a generator, so token IDs are validated and written in
    bounded chunks. An explicit uint64 document-offset file preserves document
    boundaries. Optional ``target_id_documents`` (``int64``) and
    ``loss_mask_documents`` (``uint8`` in ``{0, 1}``) stream into checksummed
    ``TokenSidecar`` files. The manifest is installed last, after all payload
    files.

    Returns the path to the created manifest.
    """
    if not isinstance(shard_id, str) or not _SHARD_ID.fullmatch(shard_id):
        raise ValueError("shard_id must contain only letters, digits, '.', '_' or '-'.")
    resolved_dtype = select_packed_token_dtype(vocab_size, token_dtype=token_dtype)
    token_typecode = "H" if resolved_dtype == "uint16" else "I"
    token_itemsize = 2 if resolved_dtype == "uint16" else 4
    if (
        isinstance(flush_tokens, bool)
        or not isinstance(flush_tokens, int)
        or flush_tokens < 1
    ):
        raise ValueError("flush_tokens must be a positive integer.")
    if array("H").itemsize != 2 or array("I").itemsize != 4 or array("Q").itemsize != 8:
        raise RuntimeError("This platform does not provide 16-bit/32-bit/64-bit array types.")
    if target_id_documents is not None and array("q").itemsize != 8:
        raise RuntimeError("This platform does not provide 64-bit signed array types.")
    if loss_mask_documents is not None and array("B").itemsize != 1:
        raise RuntimeError("This platform does not provide 8-bit unsigned array types.")

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    data_path = root / f"{shard_id}.bin"
    offsets_path = root / f"{shard_id}.documents.u64"
    target_ids_path = root / f"{shard_id}.target_ids.i64"
    loss_mask_path = root / f"{shard_id}.loss_mask.u8"
    manifest_path = root / f"{shard_id}.manifest.json"
    temporary_paths: list[Path] = []

    def temporary(suffix: str) -> tuple[int, Path]:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{shard_id}.", suffix=suffix, dir=root
        )
        path = Path(name)
        temporary_paths.append(path)
        return descriptor, path

    try:
        data_fd, temporary_data = temporary(".bin.tmp")
        offsets_fd, temporary_offsets = temporary(".u64.tmp")
        token_digest = hashlib.sha256()
        offsets_digest = hashlib.sha256()
        token_buffer: list[int] = []
        offset_buffer = [0]

        temporary_target_ids: Path | None = None
        target_ids_fd: int | None = None
        target_digest = hashlib.sha256() if target_id_documents is not None else None
        target_buffer: list[int] = []
        if target_id_documents is not None:
            target_ids_fd, temporary_target_ids = temporary(".target_ids.i64.tmp")

        temporary_loss_mask: Path | None = None
        loss_mask_fd: int | None = None
        mask_digest = hashlib.sha256() if loss_mask_documents is not None else None
        mask_buffer: list[int] = []
        if loss_mask_documents is not None:
            loss_mask_fd, temporary_loss_mask = temporary(".loss_mask.u8.tmp")

        token_count = 0
        document_count = 0
        token_min: int | None = None
        token_max: int | None = None

        target_iter = iter(target_id_documents) if target_id_documents is not None else None
        mask_iter = iter(loss_mask_documents) if loss_mask_documents is not None else None

        with ExitStack() as stack:
            data_stream = stack.enter_context(os.fdopen(data_fd, "wb"))
            offsets_stream = stack.enter_context(os.fdopen(offsets_fd, "wb"))
            target_stream = (
                stack.enter_context(os.fdopen(target_ids_fd, "wb"))
                if target_ids_fd is not None
                else None
            )
            mask_stream = (
                stack.enter_context(os.fdopen(loss_mask_fd, "wb"))
                if loss_mask_fd is not None
                else None
            )

            for document in token_documents:
                if isinstance(document, (str, bytes, bytearray)):
                    raise TypeError("Each document must be an iterable of token IDs.")
                target_doc_list: list[int] | None = None
                if target_iter is not None:
                    try:
                        target_doc = next(target_iter)
                    except StopIteration as exc:
                        raise ValueError(
                            "target_id_documents has fewer documents than token_documents."
                        ) from exc
                    if isinstance(target_doc, (str, bytes, bytearray)):
                        raise TypeError(
                            "Each target_ids document must be an iterable of integers."
                        )
                    target_doc_list = list(target_doc)

                mask_doc_list: list[int] | None = None
                if mask_iter is not None:
                    try:
                        mask_doc = next(mask_iter)
                    except StopIteration as exc:
                        raise ValueError(
                            "loss_mask_documents has fewer documents than token_documents."
                        ) from exc
                    if isinstance(mask_doc, (str, bytes, bytearray)):
                        raise TypeError(
                            "Each loss_mask document must be an iterable of 0/1 integers."
                        )
                    mask_doc_list = list(mask_doc)

                document_tokens = 0
                for token in document:
                    if isinstance(token, bool) or not isinstance(token, int):
                        raise TypeError("Token IDs must be integers, not booleans.")
                    if not 0 <= token < vocab_size:
                        raise ValueError(
                            f"Token id {token} is outside [0, {vocab_size})."
                        )
                    if resolved_dtype == "uint16" and token > _UINT16_MAX:
                        raise ValueError(
                            f"Token id {token} overflows uint16 maximum ({_UINT16_MAX}); "
                            "use token_dtype='uint32'."
                        )
                    token_buffer.append(token)
                    token_count += 1
                    document_tokens += 1
                    token_min = token if token_min is None else min(token_min, token)
                    token_max = token if token_max is None else max(token_max, token)
                    if len(token_buffer) >= flush_tokens:
                        _write_little_endian(
                            data_stream, token_buffer, typecode=token_typecode,
                            digest=token_digest,
                        )
                        token_buffer.clear()

                if target_doc_list is not None:
                    if len(target_doc_list) != document_tokens:
                        raise ValueError(
                            "target_ids document length does not match token document length."
                        )
                    assert target_stream is not None and target_digest is not None
                    for target in target_doc_list:
                        if isinstance(target, bool) or not isinstance(target, int):
                            raise TypeError(
                                "target_ids values must be integers, not booleans."
                            )
                        if target != -100 and not (0 <= target < vocab_size):
                            raise ValueError(
                                f"target_id {target} is outside [-100, {vocab_size})."
                            )
                        target_buffer.append(target)
                        if len(target_buffer) >= flush_tokens:
                            _write_little_endian(
                                target_stream,
                                target_buffer,
                                typecode="q",
                                digest=target_digest,
                            )
                            target_buffer.clear()

                if mask_doc_list is not None:
                    if len(mask_doc_list) != document_tokens:
                        raise ValueError(
                            "loss_mask document length does not match token document length."
                        )
                    assert mask_stream is not None and mask_digest is not None
                    for mask_val in mask_doc_list:
                        if isinstance(mask_val, bool) or not isinstance(mask_val, int):
                            raise TypeError(
                                "loss_mask values must be 0 or 1 integers, not booleans."
                            )
                        if mask_val not in (0, 1):
                            raise ValueError(
                                f"loss_mask values must be 0 or 1, got {mask_val}."
                            )
                        mask_buffer.append(mask_val)
                        if len(mask_buffer) >= flush_tokens:
                            _write_little_endian(
                                mask_stream,
                                mask_buffer,
                                typecode="B",
                                digest=mask_digest,
                            )
                            mask_buffer.clear()

                if document_tokens:
                    document_count += 1
                    offset_buffer.append(token_count)
                    if len(offset_buffer) >= flush_tokens:
                        _write_little_endian(
                            offsets_stream, offset_buffer, typecode="Q",
                            digest=offsets_digest,
                        )
                        offset_buffer.clear()

            if target_iter is not None:
                try:
                    next(target_iter)
                except StopIteration:
                    pass
                else:
                    raise ValueError(
                        "target_id_documents has more documents than token_documents."
                    )

            if mask_iter is not None:
                try:
                    next(mask_iter)
                except StopIteration:
                    pass
                else:
                    raise ValueError(
                        "loss_mask_documents has more documents than token_documents."
                    )

            _write_little_endian(
                data_stream, token_buffer, typecode=token_typecode, digest=token_digest
            )
            _write_little_endian(
                offsets_stream, offset_buffer, typecode="Q",
                digest=offsets_digest,
            )
            data_stream.flush()
            offsets_stream.flush()

            if target_stream is not None and target_digest is not None:
                _write_little_endian(
                    target_stream,
                    target_buffer,
                    typecode="q",
                    digest=target_digest,
                )
                target_stream.flush()

            if mask_stream is not None and mask_digest is not None:
                _write_little_endian(
                    mask_stream,
                    mask_buffer,
                    typecode="B",
                    digest=mask_digest,
                )
                mask_stream.flush()

        if (
            token_count == 0
            or document_count == 0
            or token_min is None
            or token_max is None
        ):
            raise ValueError("At least one non-empty token document is required.")

        target_sidecar = (
            TokenSidecar(
                path=target_ids_path.name,
                dtype="int64",
                sha256=target_digest.hexdigest(),
                size_bytes=token_count * 8,
            )
            if target_digest is not None
            else None
        )
        loss_mask_sidecar = (
            TokenSidecar(
                path=loss_mask_path.name,
                dtype="uint8",
                sha256=mask_digest.hexdigest(),
                size_bytes=token_count,
            )
            if mask_digest is not None
            else None
        )

        manifest = PackedBinaryShardManifest(
            schema_version=1,
            shard_id=shard_id,
            data_path=data_path.name,
            compatibility_profile="explicit_v1",
            header_bytes=0,
            token_dtype=resolved_dtype,
            byte_order="little",
            token_count=token_count,
            token_id_min=token_min,
            token_id_max=token_max,
            vocab_size=vocab_size,
            file_size_bytes=token_count * token_itemsize,
            sha256=token_digest.hexdigest(),
            documents=DocumentIndex(
                storage="uint64_offsets",
                document_count=document_count,
                path=offsets_path.name,
                sha256=offsets_digest.hexdigest(),
                size_bytes=(document_count + 1) * 8,
            ),
            target_ids=target_sidecar,
            loss_mask=loss_mask_sidecar,
        )
        manifest_fd, temporary_manifest = temporary(".manifest.tmp")
        with os.fdopen(manifest_fd, "w", encoding="utf-8") as stream:
            stream.write(manifest.to_json() + "\n")

        os.replace(temporary_data, data_path)
        temporary_paths.remove(temporary_data)
        os.replace(temporary_offsets, offsets_path)
        temporary_paths.remove(temporary_offsets)
        if temporary_target_ids is not None:
            os.replace(temporary_target_ids, target_ids_path)
            temporary_paths.remove(temporary_target_ids)
        if temporary_loss_mask is not None:
            os.replace(temporary_loss_mask, loss_mask_path)
            temporary_paths.remove(temporary_loss_mask)
        os.replace(temporary_manifest, manifest_path)
        temporary_paths.remove(temporary_manifest)
        return manifest_path
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)


__all__ = ["select_packed_token_dtype", "write_packed_binary_shard"]
