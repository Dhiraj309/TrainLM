"""Tests for TokenSidecar writer, manifest validation, and zero-clone fast path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
from trainlm.data.manifest import (
    PackedBinaryShardManifest,
    validate_packed_binary_shard,
)
from trainlm.data.writer import write_packed_binary_shard
from trainlm.model import LaughLMLoopForCausalLM
from trainlm.config import LaughLMLoopConfig
from trainlm.tasks.causal_lm import CausalLMTask


def test_writer_emits_validated_sidecars_and_rejects_invalid_inputs(tmp_path: Path) -> None:
    docs = ([1, 2, 3, 4], [5, 6, 7, 8])
    targets = ([1, 2, -100, 4], [-100, 6, 7, 8])
    masks = ([0, 1, 0, 1], [0, 0, 1, 1])

    manifest_path = write_packed_binary_shard(
        iter(docs),
        tmp_path,
        shard_id="sft-00000",
        vocab_size=32,
        flush_tokens=3,
        target_id_documents=iter(targets),
        loss_mask_documents=iter(masks),
    )

    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert raw_manifest["target_ids"]["dtype"] == "int64"
    assert raw_manifest["target_ids"]["size_bytes"] == 8 * 8
    assert raw_manifest["loss_mask"]["dtype"] == "uint8"
    assert raw_manifest["loss_mask"]["size_bytes"] == 8

    manifest = PackedBinaryShardManifest.from_dict(raw_manifest)
    validated = validate_packed_binary_shard(
        manifest,
        tmp_path / manifest.data_path,
        document_index_file=tmp_path / manifest.documents.path,
        target_ids_file=tmp_path / manifest.target_ids.path,
        loss_mask_file=tmp_path / manifest.loss_mask.path,
    )
    assert validated.token_count == 8
    assert validated.document_count == 2

    dataset = PackedBinDataset.from_directory(tmp_path, sequence_length=4, split="validation")
    try:
        assert dataset.has_supervision_sidecars is True
        rows = list(dataset)
        assert len(rows) == 2
        assert "attention_mask" not in rows[0]
        assert "loss_mask" in rows[0]
        assert rows[0]["input_ids"].tolist() == [1, 2, 3, 4]
        assert rows[0]["labels"].tolist() == [1, 2, -100, 4]
        assert rows[0]["loss_mask"].tolist() == [False, True, False, True]
        assert rows[1]["loss_mask"].tolist() == [False, False, True, True]
    finally:
        dataset.close()

    with pytest.raises(ValueError, match="loss_mask values must be 0 or 1"):
        write_packed_binary_shard(
            [[1, 2]], tmp_path / "bad_mask", shard_id="bad", vocab_size=16,
            loss_mask_documents=[[0, 2]],
        )
    with pytest.raises(ValueError, match="document length"):
        write_packed_binary_shard(
            [[1, 2]], tmp_path / "bad_len", shard_id="bad", vocab_size=16,
            loss_mask_documents=[[1]],
        )
    with pytest.raises(ValueError, match="target_id"):
        write_packed_binary_shard(
            [[1, 2]], tmp_path / "bad_tgt", shard_id="bad", vocab_size=16,
            target_id_documents=[[1, -50]],
        )


def test_sidecar_zero_clone_fast_path_matches_legacy_and_trainer_runs(tmp_path: Path) -> None:
    # Simulate packed SFT conversation with user prompt & tool output masked out (0).
    tokens = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
    loss_mask = [0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1]
    targets = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, -100, 24, 25]

    data_dir = tmp_path / "sft"
    write_packed_binary_shard(
        [tokens],
        data_dir,
        shard_id="train",
        vocab_size=32,
        target_id_documents=[targets],
        loss_mask_documents=[loss_mask],
    )

    fast_ds = PackedBinDataset.from_directory(data_dir, sequence_length=8, split="train", seed=5)
    legacy_ds = PackedBinDataset.from_directory(
        data_dir,
        sequence_length=8,
        split="train",
        seed=5,
        include_trivial_masks=True,
    )
    try:
        fast_batches = list(torch.utils.data.DataLoader(fast_ds, batch_size=2))
        legacy_batches = list(torch.utils.data.DataLoader(legacy_ds, batch_size=2))
        assert len(fast_batches) == 1
        assert "attention_mask" not in fast_batches[0]
        assert "loss_mask" in fast_batches[0]
        assert "attention_mask" in legacy_batches[0]

        task = CausalLMTask(assume_all_supervised=False)
        orig_clone = torch.Tensor.clone
        orig_masked_fill = torch.Tensor.masked_fill_
        op_counts = {"clone": 0, "masked_fill_": 0}

        def _count_clone(self, *args, **kwargs):
            op_counts["clone"] += 1
            return orig_clone(self, *args, **kwargs)

        def _count_masked_fill(self, *args, **kwargs):
            op_counts["masked_fill_"] += 1
            return orig_masked_fill(self, *args, **kwargs)

        torch.Tensor.clone = _count_clone
        torch.Tensor.masked_fill_ = _count_masked_fill
        try:
            fast_prepared, fast_counts = task.prepare_batch_on_host(fast_batches[0])
        finally:
            torch.Tensor.clone = orig_clone
            torch.Tensor.masked_fill_ = orig_masked_fill

        assert op_counts == {"clone": 0, "masked_fill_": 0}
        legacy_prepared, legacy_counts = task.prepare_batch_on_host(legacy_batches[0])

        assert fast_counts == legacy_counts
        assert torch.equal(fast_prepared["labels"], legacy_prepared["labels"])
        assert torch.equal(fast_prepared["loss_mask"], legacy_prepared["loss_mask"])

        # Explicit padding attention_mask + loss_mask path still masks padded boundaries cleanly.
        padded_batch = {
            "input_ids": fast_batches[0]["input_ids"].clone(),
            "labels": fast_batches[0]["labels"].clone(),
            "loss_mask": fast_batches[0]["loss_mask"].clone(),
            "attention_mask": torch.tensor(
                [[0, 0, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]],
                dtype=torch.long,
            ),
        }
        padded_prepared, padded_counts = task.prepare_batch_on_host(padded_batch)
        assert padded_counts.supervised_tokens < fast_counts.supervised_tokens
        assert padded_prepared["labels"][0, 1].item() == -100
        assert padded_prepared["labels"][0, 2].item() == -100

        # End-to-end TrainLMTrainer smoke on sidecar PackedBinDataset without attention_mask.
        fast_ds._cursor = None
        cfg = LaughLMLoopConfig(
            vocab_size=32,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_prelude_layers=1,
            num_core_layers=1,
            num_coda_layers=1,
            num_loop_iterations=2,
            train_min_loops=2,
            train_max_loops=2,
            truncated_bptt_steps=2,
            use_pallas_recurrent_norm=False,
            max_position_embeddings=16,
        )
        trainer = TrainLMTrainer(
            model=LaughLMLoopForCausalLM(cfg),
            train_dataset=fast_ds,
            args=TrainLMTrainingArguments(
                output_dir=str(tmp_path / "run"),
                accelerator="cpu",
                per_device_train_batch_size=2,
                sequence_length=8,
                max_steps=1,
                logging_steps=1,
                save_strategy="no",
                loss_implementation="chunked_linear",
                logits_chunk_size=16,
                report_to="none",
            ),
        )
        loader_batch = next(iter(trainer.engine.train_dataloader))
        assert "attention_mask" not in loader_batch
        assert "loss_mask" in loader_batch
        fast_ds._cursor = None
        state = trainer.train()
        assert state.step == 1
        assert state.tokens_seen == fast_counts.supervised_tokens
    finally:
        fast_ds.close()
        legacy_ds.close()
