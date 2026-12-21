"""CPU-runnable unit tests for TrainLM v2 Track 1 (Runtime, Kernels, 2D Parallelism, Calibration, uint32)."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import socket
import struct
import sys
import types
import warnings

import pytest
import torch
import torch.nn as nn
def test_packed_bin_uint32_qwen3_vocab_and_uint16_overflow_guards(tmp_path: Path) -> None:
    from trainlm.data.manifest import PackedBinaryShardManifest
    from trainlm.data.public import (
        PackedBinDataset,
        _inspect_legacy_uint16_bin,
        _inspect_raw_packed_bin,
    )
    from trainlm.data.writer import select_packed_token_dtype, write_packed_binary_shard

    # select_packed_token_dtype boundary checks
    assert select_packed_token_dtype(65_536, token_dtype="auto") == "uint16"
    assert select_packed_token_dtype(65_536, max_token_id=65_535, token_dtype="auto") == "uint16"
    assert select_packed_token_dtype(65_537, token_dtype="auto") == "uint32"
    assert select_packed_token_dtype(151_936, max_token_id=151_935, token_dtype="auto") == "uint32"
    assert select_packed_token_dtype(32_000, max_token_id=65_536, token_dtype="auto") == "uint32"

    with pytest.raises(ValueError, match="uint16"):
        select_packed_token_dtype(151_936, token_dtype="uint16")
    with pytest.raises(ValueError, match="uint16"):
        select_packed_token_dtype(65_536, max_token_id=65_536, token_dtype="uint16")

    # Round-trip token ID 151,935 (Qwen3-Coder vocab 151,936) under token_dtype="auto" -> uint32
    qwen_dir = tmp_path / "qwen_auto"
    tokens = [0, 42, 65_535, 65_536, 151_935, 7]
    manifest_path = write_packed_binary_shard(
        [tokens],
        qwen_dir,
        shard_id="qwen3-00000",
        vocab_size=151_936,
        token_dtype="auto",
    )
    manifest_json = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_json["token_dtype"] == "uint32"
    assert manifest_json["token_id_max"] == 151_935
    assert manifest_json["file_size_bytes"] == len(tokens) * 4

    ds = PackedBinDataset.from_directory(qwen_dir, sequence_length=len(tokens), split="validation")
    try:
        rows = list(ds)
        assert len(rows) == 1
        assert rows[0]["input_ids"].tolist() == tokens
    finally:
        ds.close()

    # Attempting to pack vocab_size=151,936 into uint16 raises ValueError
    with pytest.raises(ValueError, match="uint16"):
        write_packed_binary_shard(
            [tokens],
            tmp_path / "qwen_bad",
            shard_id="bad-u16",
            vocab_size=151_936,
            token_dtype="uint16",
        )

    # Compact uint16 write & read-back works for vocab_size <= 65,536
    u16_dir = tmp_path / "compact_u16"
    u16_tokens = [0, 12, 32_000, 65_535]
    u16_manifest_path = write_packed_binary_shard(
        [u16_tokens],
        u16_dir,
        shard_id="u16-00000",
        vocab_size=65_536,
        token_dtype="auto",
    )
    u16_manifest = json.loads(u16_manifest_path.read_text(encoding="utf-8"))
    assert u16_manifest["token_dtype"] == "uint16"
    assert u16_manifest["file_size_bytes"] == len(u16_tokens) * 2

    # Manifest __post_init__ rejects uint16 with token_id_max > 65,535
    with pytest.raises(ValueError, match="uint16"):
        PackedBinaryShardManifest(
            schema_version=1,
            shard_id="overflow",
            data_path="overflow.bin",
            compatibility_profile="explicit_v1",
            header_bytes=0,
            token_dtype="uint16",
            byte_order="little",
            token_count=2,
            token_id_min=0,
            token_id_max=151_935,
            vocab_size=151_936,
            file_size_bytes=4,
            sha256="0" * 64,
        )

    # _inspect_raw_packed_bin auto-selects uint32 for vocab_size=151,936 and uint16 for legacy vocab
    raw_u32 = tmp_path / "raw_qwen.bin"
    raw_u32.write_bytes(struct.pack("<" + "I" * len(tokens), *tokens))
    m32, v32 = _inspect_raw_packed_bin(
        raw_u32,
        shard_id="raw_qwen",
        data_path="raw_qwen.bin",
        header_bytes=0,
        vocab_size=151_936,
        token_dtype="auto",
    )
    assert m32.token_dtype == "uint32"
    assert m32.token_id_max == 151_935
    assert v32.token_count == len(tokens)

    with pytest.raises(ValueError, match="uint16"):
        _inspect_raw_packed_bin(
            raw_u32,
            shard_id="raw_qwen",
            data_path="raw_qwen.bin",
            header_bytes=0,
            vocab_size=151_936,
            token_dtype="uint16",
        )

    # Legacy uint16 backward compatibility via _inspect_legacy_uint16_bin
    raw_u16 = tmp_path / "legacy_u16.bin"
    raw_u16.write_bytes(b"\x00" * 1024 + struct.pack("<4H", 1, 200, 32_000, 32_010))
    m16, v16 = _inspect_legacy_uint16_bin(
        raw_u16,
        shard_id="legacy_u16",
        data_path="legacy_u16.bin",
        header_bytes=1024,
        vocab_size=32_011,
    )
    assert m16.compatibility_profile == "legacy_1024_uint16"
    assert m16.token_dtype == "uint16"
    assert v16.token_id_max == 32_010



def test_quantized_training_blocks_mxfp8_on_sm120(monkeypatch) -> None:
    from trainlm.optimization.quantized_training import apply_quantized_training

    model = nn.Sequential(nn.Linear(64, 64, bias=False))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx=0: (12, 0))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError, match="SM 12.0"):
            apply_quantized_training(model, mode="fp8", fp8_recipe="mxfp8")
    assert any("SM 12.0" in str(w.message) for w in caught)

