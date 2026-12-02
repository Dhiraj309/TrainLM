"""Phase 1 zero-Rust verification tests: fast-path masks, off-thread prefetch resume, and vectorized manifest validation."""

from __future__ import annotations

from array import array
from copy import deepcopy
import hashlib
import struct
import sys
import time
import warnings

import pytest


def _scalar_scan_and_hash_reference(
    manifest,
    path,
    *,
    chunk_bytes: int = 8 * 1024 * 1024,
    chunk_tokens: int = 1_048_576,
) -> tuple[int, int | None, int | None, str, int | None]:
    fmt = {"uint16": "H", "uint32": "I", "int32": "i", "int64": "q"}[manifest.token_dtype]
    item_size = {"uint16": 2, "uint32": 4, "int32": 4, "int64": 8}[manifest.token_dtype]
    prefix = "<" if manifest.byte_order == "little" else ">"
    digest = hashlib.sha256()
    observed_min = None
    observed_max = None
    observed_count = 0
    invalid_token = None
    with path.open("rb") as handle:
        rem = manifest.header_bytes
        while rem:
            chunk = handle.read(min(chunk_bytes, rem))
            digest.update(chunk)
            rem -= len(chunk)
        while chunk := handle.read(chunk_tokens * item_size):
            digest.update(chunk)
            for (token,) in struct.iter_unpack(f"{prefix}{fmt}", chunk):
                if invalid_token is None and (token < 0 or token >= manifest.vocab_size):
                    invalid_token = token
                observed_min = token if observed_min is None else min(observed_min, token)
                observed_max = token if observed_max is None else max(observed_max, token)
                observed_count += 1
    return observed_count, observed_min, observed_max, digest.hexdigest(), invalid_token


@pytest.mark.parametrize("token_dtype", ["uint16", "uint32", "int32", "int64"])
@pytest.mark.parametrize("byte_order", ["little", "big"])
def test_manifest_vectorized_parity_all_dtypes_and_endianness(tmp_path, token_dtype, byte_order):
    pytest.importorskip("torch")
    from trainlm.data.manifest import (
        DocumentIndex,
        PackedBinaryShardManifest,
        TokenSidecar,
        validate_packed_binary_shard,
    )

    fmt = {"uint16": "H", "uint32": "I", "int32": "i", "int64": "q"}[token_dtype]
    item_size = {"uint16": 2, "uint32": 4, "int32": 4, "int64": 8}[token_dtype]
    prefix = "<" if byte_order == "little" else ">"

    if token_dtype == "uint32":
        tokens = (0, 17, 65535, 2_500_000_000, 123, 999, 42)
        vocab_size = 3_000_000_000
    else:
        tokens = (0, 5, 31, 7, 19, 2, 11)
        vocab_size = 64

    header = bytes(16)
    payload = struct.pack(f"{prefix}{len(tokens)}{fmt}", *tokens)
    data = header + payload
    shard_path = tmp_path / f"shard_{token_dtype}_{byte_order}.bin"
    shard_path.write_bytes(data)

    offsets = struct.pack(f"{prefix}3Q", 0, 3, len(tokens))
    idx_path = tmp_path / f"shard_{token_dtype}_{byte_order}.u64"
    idx_path.write_bytes(offsets)

    mask_vals = (1, 0, 1, 1, 0, 1, 1)
    mask_bytes = struct.pack("<7B", *mask_vals)
    mask_path = tmp_path / f"shard_{token_dtype}_{byte_order}.mask"
    mask_path.write_bytes(mask_bytes)

    target_vals = (5, 31, -100, 19, 2, 11, 0)
    target_bytes = struct.pack("<7q", *target_vals)
    target_path = tmp_path / f"shard_{token_dtype}_{byte_order}.targets"
    target_path.write_bytes(target_bytes)

    manifest = PackedBinaryShardManifest(
        schema_version=1,
        shard_id="parity",
        data_path=shard_path.name,
        compatibility_profile="explicit_v1",
        header_bytes=len(header),
        token_dtype=token_dtype,
        byte_order=byte_order,
        token_count=len(tokens),
        token_id_min=min(tokens),
        token_id_max=max(tokens),
        vocab_size=vocab_size,
        file_size_bytes=len(header) + len(tokens) * item_size,
        sha256=hashlib.sha256(data).hexdigest(),
        documents=DocumentIndex(
            storage="uint64_offsets",
            document_count=2,
            path=idx_path.name,
            sha256=hashlib.sha256(offsets).hexdigest(),
            size_bytes=len(offsets),
        ),
        target_ids=TokenSidecar(
            path=target_path.name,
            dtype="int64",
            sha256=hashlib.sha256(target_bytes).hexdigest(),
            size_bytes=len(target_bytes),
        ),
        loss_mask=TokenSidecar(
            path=mask_path.name,
            dtype="uint8",
            sha256=hashlib.sha256(mask_bytes).hexdigest(),
            size_bytes=len(mask_bytes),
        ),
    )

    ref_count, ref_min, ref_max, ref_sha, ref_invalid = _scalar_scan_and_hash_reference(
        manifest, shard_path, chunk_tokens=3
    )
    assert ref_invalid is None
    validated = validate_packed_binary_shard(
        manifest,
        shard_path,
        document_index_file=idx_path,
        target_ids_file=target_path,
        loss_mask_file=mask_path,
        chunk_bytes=16,
        chunk_tokens=3,
    )
    assert validated.token_count == ref_count == len(tokens)
    assert validated.token_id_min == ref_min == min(tokens)
    assert validated.token_id_max == ref_max == max(tokens)
    assert validated.sha256 == ref_sha
    assert validated.document_count == 2


def test_manifest_vectorized_rejects_corrupt_and_out_of_range_shards(tmp_path):
    pytest.importorskip("torch")
    from trainlm.data.manifest import (
        PackedBinaryShardManifest,
        TokenSidecar,
        validate_packed_binary_shard,
    )

    # Signed int32 negative token (< 0)
    bad_tokens = (1, 2, -3, 4)
    raw = struct.pack("<4i", *bad_tokens)
    path = tmp_path / "neg.bin"
    path.write_bytes(raw)
    manifest = PackedBinaryShardManifest(
        schema_version=1,
        shard_id="neg",
        data_path=path.name,
        compatibility_profile="explicit_v1",
        header_bytes=0,
        token_dtype="int32",
        byte_order="little",
        token_count=4,
        token_id_min=0,
        token_id_max=4,
        vocab_size=16,
        file_size_bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    with pytest.raises(ValueError, match="Token id -3 is outside"):
        validate_packed_binary_shard(manifest, path, chunk_tokens=2)

    # Invalid sidecar uint8 (> 1) and int64 (< -100 or negative != -100)
    ok_raw = struct.pack("<4I", 1, 2, 3, 4)
    ok_path = tmp_path / "ok.bin"
    ok_path.write_bytes(ok_raw)
    bad_mask = struct.pack("<4B", 1, 0, 2, 1)
    bad_mask_path = tmp_path / "bad.mask"
    bad_mask_path.write_bytes(bad_mask)
    m_mask = PackedBinaryShardManifest(
        schema_version=1,
        shard_id="ok",
        data_path=ok_path.name,
        compatibility_profile="explicit_v1",
        header_bytes=0,
        token_dtype="uint32",
        byte_order="little",
        token_count=4,
        token_id_min=1,
        token_id_max=4,
        vocab_size=16,
        file_size_bytes=len(ok_raw),
        sha256=hashlib.sha256(ok_raw).hexdigest(),
        loss_mask=TokenSidecar(
            path=bad_mask_path.name,
            dtype="uint8",
            sha256=hashlib.sha256(bad_mask).hexdigest(),
            size_bytes=4,
        ),
    )
    with pytest.raises(ValueError, match="loss_mask values must be 0 or 1"):
        validate_packed_binary_shard(m_mask, ok_path, loss_mask_file=bad_mask_path)

    bad_targets = struct.pack("<4q", 1, -50, -100, 2)
    bad_target_path = tmp_path / "bad.targets"
    bad_target_path.write_bytes(bad_targets)
    m_tgt = PackedBinaryShardManifest(
        schema_version=1,
        shard_id="ok2",
        data_path=ok_path.name,
        compatibility_profile="explicit_v1",
        header_bytes=0,
        token_dtype="uint32",
        byte_order="little",
        token_count=4,
        token_id_min=1,
        token_id_max=4,
        vocab_size=16,
        file_size_bytes=len(ok_raw),
        sha256=hashlib.sha256(ok_raw).hexdigest(),
        target_ids=TokenSidecar(
            path=bad_target_path.name,
            dtype="int64",
            sha256=hashlib.sha256(bad_targets).hexdigest(),
            size_bytes=32,
        ),
    )
    with pytest.raises(ValueError, match="target_ids token id -50 is outside"):
        validate_packed_binary_shard(m_tgt, ok_path, target_ids_file=bad_target_path)


def test_manifest_validation_throughput_100mb_shard(tmp_path):
    pytest.importorskip("torch")
    from trainlm.data.manifest import (
        PackedBinaryShardManifest,
        validate_packed_binary_shard,
    )

    # 104 MB synthetic uint32 shard (26,214,400 tokens)
    num_tokens = 26_214_400
    pattern = array("I", [(i * 131) & 0x1FFF for i in range(65_536)])
    if sys.byteorder != "little":
        pattern.byteswap()
    block = pattern.tobytes()
    repeats = num_tokens // 65_536
    shard_path = tmp_path / "bench_100mb.bin"
    digest = hashlib.sha256()
    with shard_path.open("wb") as handle:
        for _ in range(repeats):
            handle.write(block)
            digest.update(block)
    file_size = num_tokens * 4
    assert file_size >= 100 * 1024 * 1024

    manifest = PackedBinaryShardManifest(
        schema_version=1,
        shard_id="bench100mb",
        data_path=shard_path.name,
        compatibility_profile="explicit_v1",
        header_bytes=0,
        token_dtype="uint32",
        byte_order="little",
        token_count=num_tokens,
        token_id_min=0,
        token_id_max=8191,
        vocab_size=8192,
        file_size_bytes=file_size,
        sha256=digest.hexdigest(),
    )

    t0 = time.perf_counter()
    validated = validate_packed_binary_shard(manifest, shard_path)
    vec_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    ref_count, ref_min, ref_max, ref_sha, ref_bad = _scalar_scan_and_hash_reference(
        manifest, shard_path
    )
    scalar_seconds = time.perf_counter() - t1

    assert ref_bad is None
    assert validated.token_count == ref_count == num_tokens
    assert validated.token_id_min == ref_min == 0
    assert validated.token_id_max == ref_max == 8191
    assert validated.sha256 == ref_sha

    size_mb = file_size / (1024.0 * 1024.0)
    vec_mb_s = size_mb / max(1e-9, vec_seconds)
    scalar_mb_s = size_mb / max(1e-9, scalar_seconds)
    speedup = scalar_seconds / max(1e-9, vec_seconds)
    perf_summary = (
        f"[Shard 100MB Validation] vectorized={vec_seconds:.3f}s ({vec_mb_s:.1f} MB/s) | "
        f"scalar_iter_unpack={scalar_seconds:.3f}s ({scalar_mb_s:.1f} MB/s) | speedup={speedup:.2f}x"
    )
    print(f"\n{perf_summary}", flush=True)
    warnings.warn(perf_summary, UserWarning, stacklevel=1)
    assert speedup >= 3.0


@pytest.mark.parametrize("byte_order", ["little", "big"])
def test_manifest_uint32_high_bit_values_and_out_of_vocab(tmp_path, byte_order):
    pytest.importorskip("torch")
    from trainlm.data.manifest import (
        PackedBinaryShardManifest,
        validate_packed_binary_shard,
    )

    prefix = "<" if byte_order == "little" else ">"
    high_bit_tokens = (0, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF)
    raw = struct.pack(f"{prefix}4I", *high_bit_tokens)
    path = tmp_path / f"uint32_high_{byte_order}.bin"
    path.write_bytes(raw)

    ok_manifest = PackedBinaryShardManifest(
        schema_version=1,
        shard_id=f"high_{byte_order}",
        data_path=path.name,
        compatibility_profile="explicit_v1",
        header_bytes=0,
        token_dtype="uint32",
        byte_order=byte_order,
        token_count=len(high_bit_tokens),
        token_id_min=0,
        token_id_max=0xFFFFFFFF,
        vocab_size=0x1_0000_0000,
        file_size_bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    validated = validate_packed_binary_shard(
        ok_manifest, path, chunk_bytes=8, chunk_tokens=2
    )
    assert validated.token_id_min == 0
    assert validated.token_id_max == 0xFFFFFFFF

    # Ensure uint32 >= 2^31 exceeding vocab_size is reported as positive unsigned ID.
    bad_manifest = PackedBinaryShardManifest(
        schema_version=1,
        shard_id=f"high_oob_{byte_order}",
        data_path=path.name,
        compatibility_profile="explicit_v1",
        header_bytes=0,
        token_dtype="uint32",
        byte_order=byte_order,
        token_count=len(high_bit_tokens),
        token_id_min=0,
        token_id_max=2_200_000_000,
        vocab_size=2_200_000_001,
        file_size_bytes=len(raw),
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    with pytest.raises(ValueError, match="Token id 4294967295 is outside"):
        validate_packed_binary_shard(
            bad_manifest, path, chunk_bytes=8, chunk_tokens=2
        )


def test_manifest_and_legacy_bin_partial_readinto_and_truncated_tail_bytes(tmp_path):
    pytest.importorskip("torch")
    from trainlm.data.manifest import (
        DocumentIndex,
        PackedBinaryShardManifest,
        TokenSidecar,
        _scan_and_hash_tokens,
        _validate_document_index,
        _validate_token_sidecar,
    )
    from trainlm.data.public import _inspect_legacy_uint16_bin

    class _ShortReadHandle:
        def __init__(self, inner, max_read: int = 3) -> None:
            self._inner = inner
            self._max_read = max_read

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, exc_type, exc, tb):
            return self._inner.__exit__(exc_type, exc, tb)

        def readinto(self, buf):
            view = memoryview(buf).cast("B")
            n = min(len(view), self._max_read)
            data = self._inner.read(n)
            if not data:
                return 0
            view[: len(data)] = data
            return len(data)

    class _ShortReadPath:
        def __init__(self, real_path, max_read: int = 3) -> None:
            self._real_path = real_path
            self._max_read = max_read

        def stat(self):
            return self._real_path.stat()

        def open(self, mode="rb"):
            return _ShortReadHandle(self._real_path.open(mode), max_read=self._max_read)

    # 1. Partial/short readinto (3 bytes/call) must reassemble cleanly without false truncation.
    u32_tokens = (1, 0x80000001, 7, 19, 25)
    u32_raw = struct.pack("<5I", *u32_tokens)
    u32_path = tmp_path / "short_u32.bin"
    u32_path.write_bytes(u32_raw)
    u32_manifest = PackedBinaryShardManifest(
        schema_version=1,
        shard_id="short_u32",
        data_path=u32_path.name,
        compatibility_profile="explicit_v1",
        header_bytes=0,
        token_dtype="uint32",
        byte_order="little",
        token_count=len(u32_tokens),
        token_id_min=min(u32_tokens),
        token_id_max=max(u32_tokens),
        vocab_size=0x90000000,
        file_size_bytes=len(u32_raw),
        sha256=hashlib.sha256(u32_raw).hexdigest(),
    )
    cnt, tmin, tmax, sha, bad = _scan_and_hash_tokens(
        u32_manifest, _ShortReadPath(u32_path, max_read=3), chunk_bytes=8, chunk_tokens=2
    )
    assert (cnt, tmin, tmax, sha, bad) == (
        len(u32_tokens),
        min(u32_tokens),
        max(u32_tokens),
        hashlib.sha256(u32_raw).hexdigest(),
        None,
    )

    u16_tokens = (3, 17, 42, 65000, 9)
    u16_raw = bytes(10) + struct.pack("<5H", *u16_tokens)
    u16_path = tmp_path / "short_u16.bin"
    u16_path.write_bytes(u16_raw)
    legacy_manifest, legacy_val = _inspect_legacy_uint16_bin(
        _ShortReadPath(u16_path, max_read=3),
        shard_id="short_u16",
        data_path=u16_path.name,
        header_bytes=10,
        vocab_size=65536,
    )
    assert (legacy_val.token_count, legacy_val.token_id_min, legacy_val.token_id_max) == (
        5,
        3,
        65000,
    )
    assert legacy_manifest.sha256 == hashlib.sha256(u16_raw).hexdigest()

    # 2. Truncated tail bytes must raise ValueError matching pre-PR contracts.
    trunc_path = tmp_path / "trunc_u32.bin"
    trunc_path.write_bytes(u32_raw[:-1])
    with pytest.raises(ValueError, match="incomplete value"):
        _scan_and_hash_tokens(u32_manifest, trunc_path, chunk_bytes=8, chunk_tokens=2)

    offsets = struct.pack("<3Q", 0, 2, 5)
    # Force _validate_document_index partial tail check cleanly
    idx_exact = tmp_path / "exact_trunc.u64"
    idx_exact.write_bytes(offsets[:21])
    idx_manifest_trunc = PackedBinaryShardManifest(
        schema_version=1,
        shard_id="trunc_idx2",
        data_path=u32_path.name,
        compatibility_profile="explicit_v1",
        header_bytes=0,
        token_dtype="uint32",
        byte_order="little",
        token_count=len(u32_tokens),
        token_id_min=min(u32_tokens),
        token_id_max=max(u32_tokens),
        vocab_size=0x90000000,
        file_size_bytes=len(u32_raw),
        sha256=hashlib.sha256(u32_raw).hexdigest(),
        documents=DocumentIndex(
            storage="uint64_offsets",
            document_count=2,
            path=idx_exact.name,
            sha256=hashlib.sha256(offsets[:21]).hexdigest(),
            size_bytes=24,
        ),
    )
    class _FakeStatPath:
        def __init__(self, p, fake_size):
            self._p = p
            self._size = fake_size

        def is_file(self):
            return True

        def stat(self):
            return type("_S", (), {"st_size": self._size})()

        def open(self, mode="rb"):
            return self._p.open(mode)

    with pytest.raises(ValueError, match="incomplete offset"):
        _validate_document_index(
            idx_manifest_trunc, _FakeStatPath(idx_exact, 24), chunk_bytes=16
        )

    tgt_bytes = struct.pack("<5q", 1, 2, 3, 4, 5)[:37]
    tgt_path = tmp_path / "trunc.targets"
    tgt_path.write_bytes(tgt_bytes)
    tgt_sidecar = TokenSidecar(
        path=tgt_path.name,
        dtype="int64",
        sha256=hashlib.sha256(tgt_bytes).hexdigest(),
        size_bytes=40,
    )
    with pytest.raises(ValueError, match="target_ids sidecar ends with an incomplete value"):
        _validate_token_sidecar(
            u32_manifest, tgt_sidecar, _FakeStatPath(tgt_path, 40), name="target_ids", chunk_bytes=16
        )

    u16_trunc_path = tmp_path / "trunc_u16.bin"
    u16_trunc_path.write_bytes(u16_raw[:-1])
    with pytest.raises(ValueError, match="incomplete token"):
        _inspect_legacy_uint16_bin(
            _FakeStatPath(u16_trunc_path, len(u16_raw)),
            shard_id="trunc_u16",
            data_path=u16_trunc_path.name,
            header_bytes=10,
            vocab_size=65536,
        )


def test_packed_bin_trainer_fast_path_and_24_step_loss_parity(tmp_path):
    torch = pytest.importorskip("torch")
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.config.configuration_trainlm import LaughLMLoopConfig
    from trainlm.data.writer import write_packed_binary_shard
    from trainlm.model import LaughLMLoopForCausalLM
    from trainlm.tasks.causal_lm import CausalLMTask

    torch.manual_seed(42)
    gen = torch.Generator().manual_seed(42)
    tokens = torch.randint(1, 64, (24 * 2 * 16 + 32,), generator=gen).tolist()
    for pos in range(7, len(tokens), 11):
        tokens[pos] = 0  # realistic packed EOS document boundaries
    data_dir = tmp_path / "packed"
    write_packed_binary_shard([tokens], data_dir, shard_id="train", vocab_size=64)

    cfg = LaughLMLoopConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_prelude_layers=1,
        num_core_layers=1,
        num_coda_layers=1,
        num_loop_iterations=2,
        truncated_bptt_steps=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        pack_doc_boundary_mask=True,
        eos_token_id=0,
        use_pallas_recurrent_norm=False,
        max_position_embeddings=32,
        tie_word_embeddings=True,
    )
    base_model = LaughLMLoopForCausalLM(cfg)

    # Pre-edit baseline: trivial masks emitted + assume_all_supervised=False
    legacy_ds = PackedBinDataset.from_directory(
        data_dir, sequence_length=16, split="train", seed=42, include_trivial_masks=True
    )
    legacy_batches = list(torch.utils.data.DataLoader(legacy_ds, batch_size=2))
    assert "attention_mask" in legacy_batches[0] and "loss_mask" in legacy_batches[0]
    legacy_task = CausalLMTask(assume_all_supervised=False)
    for b in legacy_batches[:24]:
        tb, cnts = legacy_task.prepare_batch_on_host(b)
        assert cnts.ignored_tokens == 0
        assert cnts.supervised_tokens == 2 * 15
    legacy_ds.close()

    # Optimized TrainLMTrainer path: no trivial masks + assume_all_supervised=True
    opt_ds = PackedBinDataset.from_directory(
        data_dir, sequence_length=16, split="train", seed=42
    )
    opt_trainer = TrainLMTrainer(
        model=deepcopy(base_model),
        train_dataset=opt_ds,
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "opt_run"),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=16,
            max_steps=24,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            loss_implementation="chunked_linear",
            logits_chunk_size=16,
            logging_steps=1,
            seed=42,
        ),
    )
    try:
        assert opt_trainer.engine.task.assume_all_supervised is True
        first_batch = next(iter(opt_trainer.engine.train_dataloader))
        assert "attention_mask" not in first_batch and "loss_mask" not in first_batch

        orig_clone = torch.Tensor.clone
        orig_masked_fill = torch.Tensor.masked_fill_
        orig_item = torch.Tensor.item
        op_counts = {"clone": 0, "masked_fill_": 0, "item": 0}

        def _count_clone(self, *args, **kwargs):
            op_counts["clone"] += 1
            return orig_clone(self, *args, **kwargs)

        def _count_masked_fill(self, *args, **kwargs):
            op_counts["masked_fill_"] += 1
            return orig_masked_fill(self, *args, **kwargs)

        def _count_item(self, *args, **kwargs):
            op_counts["item"] += 1
            return orig_item(self, *args, **kwargs)

        torch.Tensor.clone = _count_clone
        torch.Tensor.masked_fill_ = _count_masked_fill
        torch.Tensor.item = _count_item
        try:
            tb, cnts = opt_trainer.engine.task.prepare_batch_on_host(first_batch)
        finally:
            torch.Tensor.clone = orig_clone
            torch.Tensor.masked_fill_ = orig_masked_fill
            torch.Tensor.item = orig_item

        assert op_counts == {"clone": 0, "masked_fill_": 0, "item": 0}
        assert tb["labels"] is first_batch["labels"]
        assert torch.equal(tb["labels"], first_batch["input_ids"])
        assert cnts.supervised_tokens == 2 * 15
        assert cnts.ignored_tokens == 0
        assert "loss_mask" not in tb
        opt_ds._cursor = None

        torch.manual_seed(42)
        opt_state = opt_trainer.train()
        assert opt_state.step == 24
        assert opt_state.tokens_seen == 24 * 2 * 15
    finally:
        opt_ds.close()

    # Parity comparison against masked reference trainer
    ref_ds = PackedBinDataset.from_directory(
        data_dir, sequence_length=16, split="train", seed=42
    )
    ref_trainer = TrainLMTrainer(
        model=deepcopy(base_model),
        train_dataset=ref_ds,
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "ref_run"),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=16,
            max_steps=24,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            loss_implementation="chunked_linear",
            logits_chunk_size=16,
            logging_steps=1,
            seed=42,
        ),
    )
    try:
        # Force pre-edit trivial-mask slow path on the reference trainer
        ref_ds.set_emit_trivial_masks(True)
        ref_trainer.engine.task.assume_all_supervised = False
        torch.manual_seed(42)
        ref_state = ref_trainer.train()
        assert ref_state.tokens_seen == opt_state.tokens_seen
        assert ref_state.loss == pytest.approx(opt_state.loss, abs=1e-6)
        for name, opt_p in opt_trainer.model.state_dict().items():
            assert torch.allclose(opt_p, ref_trainer.model.state_dict()[name], atol=1e-6)
    finally:
        ref_ds.close()


def test_async_batch_prefetcher_cursor_resume_determinism(tmp_path):
    torch = pytest.importorskip("torch")
    from torch import nn
    from types import SimpleNamespace
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.data.writer import write_packed_binary_shard
    from trainlm.runtime.prefetch import AsyncBatchPrefetcher

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(16, 8)
            self.head = nn.Linear(8, 16)

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    tokens = [((i * 7 + 3) % 15) + 1 for i in range(64 * 8)]
    data_dir = tmp_path / "prefetch_resume"
    write_packed_binary_shard([tokens], data_dir, shard_id="train", vocab_size=16)

    # 0. Verify background worker prefetching ahead does NOT advance last_consumed_state
    ds_probe = PackedBinDataset.from_directory(data_dir, sequence_length=8, split="train", seed=11)
    try:
        loader_probe = torch.utils.data.DataLoader(ds_probe, batch_size=2, num_workers=0)
        pf = AsyncBatchPrefetcher(iter(loader_probe), snapshot_state=ds_probe.state_dict, prefetch_depth=2)
        try:
            # Give background worker time to prefetch ahead while main thread has not consumed yet.
            time.sleep(0.05)
            assert pf.last_consumed_state is None
            first = next(pf)
            assert pf.last_consumed_state["cursor"]["next_partition_index"] == 2
            second = next(pf)
            assert pf.last_consumed_state["cursor"]["next_partition_index"] == 4
            assert first["input_ids"].data_ptr() != second["input_ids"].data_ptr()
            time.sleep(0.05)
        finally:
            pf.close()
        # Underlying dataset cursor prefetched past the 2 consumed batches (index > 4).
        assert ds_probe.state_dict()["cursor"]["next_partition_index"] > 4
    finally:
        ds_probe.close()

    torch.manual_seed(11)
    init_model = TinyLM()

    def _make_trainer(model, ds, out_dir, max_steps, *, save_steps=None, prefetch=True):
        trainer = TrainLMTrainer(
            model=model,
            train_dataset=ds,
            args=TrainLMTrainingArguments(
                output_dir=str(out_dir),
                accelerator="cpu",
                per_device_train_batch_size=2,
                sequence_length=8,
                max_steps=max_steps,
                learning_rate=1e-3,
                lr_scheduler_type="constant",
                logging_steps=1,
                save_strategy="steps" if save_steps else "no",
                save_steps=save_steps,
                seed=11,
            ),
        )
        trainer.engine._prefetch_batches = prefetch
        return trainer

    # 1. Uninterrupted 8-step reference (no prefetcher)
    ds_ref = PackedBinDataset.from_directory(data_dir, sequence_length=8, split="train", seed=11)
    t_ref = _make_trainer(deepcopy(init_model), ds_ref, tmp_path / "ref", 8, prefetch=False)
    try:
        ref_state = t_ref.train()
    finally:
        ds_ref.close()

    # 2. Run 4 steps with off-thread AsyncBatchPrefetcher + prepare_batch_on_host & save checkpoint
    ds_part1 = PackedBinDataset.from_directory(data_dir, sequence_length=8, split="train", seed=11)
    t_part1 = _make_trainer(
        deepcopy(init_model), ds_part1, tmp_path / "resumed", 4, save_steps=4, prefetch=True
    )
    try:
        s1 = t_part1.train()
        assert s1.step == 4
    finally:
        ds_part1.close()

    ckpt = tmp_path / "resumed" / "checkpoint-4"
    payload = torch.load(ckpt / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert payload["train_dataset_state"]["cursor"]["next_partition_index"] == 4 * 2

    # 3. Resume steps 5..8 with AsyncBatchPrefetcher active
    ds_part2 = PackedBinDataset.from_directory(data_dir, sequence_length=8, split="train", seed=11)
    t_part2 = _make_trainer(
        deepcopy(init_model), ds_part2, tmp_path / "resumed", 8, prefetch=True
    )
    try:
        s2 = t_part2.train(resume_from_checkpoint=ckpt)
        assert s2.step == 8
        assert s2.loss == pytest.approx(ref_state.loss, abs=1e-6)
        for name, p in t_part2.model.state_dict().items():
            assert torch.allclose(p, t_ref.model.state_dict()[name], atol=1e-6)
    finally:
        ds_part2.close()
