# TrainLM implementation context

**Unified Two-Phase Implementation Context (`Phase 1` PR `#216`–`#232` + `Phase 2` PR `#233`–`#235`, 2026-12-12):**
- **Baseline & In-Flight PR State:** On `origin/main` (`3ffdc38`), **PR #209**–**#230** are merged; on `feat/rocm-multi-backend-and-attn-impl`, **PR #231** (`a6f5e3b`) and **PR #232** (`perf/pr1-fused-kernels`, `19ab469`) are merged, and **PR #233** (`perf/pr2-fsdp2-distributed-muon`) is in progress. `tests/contracts/` holds pure-Python/contract tests (no `tests/compatibility/` directory exists); Rust (`trainlm_fastio`) remains shelved unless live [`benchmarks/ablation_abc_ceiling.py`](../benchmarks/ablation_abc_ceiling.py) exceeds the `3%` gate (`(T_RunA - T_RunC) / T_RunA > 0.03` or `dataloader_wait_fraction > 0.03`).
- **PR #233 (`perf/pr2-fsdp2-distributed-muon`) Implementation Notes (2026-12-12):**
  - **Torchrun `DeviceMesh`, FSDP2 `fully_shard`, Owner-Rank DMuon & Async `DCP`:** Updated [`TorchRuntime`](../src/trainlm/runtime/runtime.py) with `torchrun` env auto-detection, `set_device(local_rank)` before `init_process_group(backend="cpu:gloo,cuda:nccl")` / `init_device_mesh(..., ("dp",))`, CPU `gloo` group, and `reduce_sum`/`reduce_mean`/`barrier`; updated [`distributed_overlap.py`](../src/trainlm/runtime/distributed_overlap.py) (`resolve_distributed_strategy` `"auto"` -> `"fsdp2"` for dense, bottom-up `fully_shard` with `MixedPrecisionPolicy(bf16, fp32)`, ZeRO-2 default / `--fsdp-reshard-after-forward`, and `set_fsdp2_requires_gradient_sync` grad-accum overlap); enforced `fully_shard` → `HybridMuonAdamW` → `regional` compile order + async `DCP` (`dcp.async_save`/`dcp.load`, `get_state_dict`/`set_state_dict`, collective `get_model_state_dict` on `save_model`) in [`api.py`](../src/trainlm/api.py); added DTensor local-shard AdamW and uneven-`Shard(0)`-safe Owner-Rank DMuon in [`optimizers.py`](../src/trainlm/optimization/optimizers.py); wired `rank`/`world_size` `PackedBinDataset` partitioning and `--fsdp-reshard-after-forward` in [`train_stage.py`](../scripts/qna/train_stage.py); added multi-rank parity, uneven-shard, disjoint-dataset, and 2->1 DCP resharding tests in [`tests/runtime/test_fsdp2_distributed_muon.py`](../tests/runtime/test_fsdp2_distributed_muon.py).
- **PR #232 (`perf/pr1-fused-kernels`) Implementation Notes (Merged at `19ab469`, 2026-12-12):**
  - **Single-GPU Fused Kernels, RoPE Cache & Runtime/Manifest Hygiene:** Added [`fused_ops.py`](../src/trainlm/model/trainlm/fused_ops.py) (`TrainLMRMSNorm`, `apply_fused_silu_mul`, `resolve_liger_rotary_pos_emb`) preserving exact `state_dict` keys and `HybridMuonAdamW` parameter geometry; wired `LigerFusedLinearCrossEntropyLoss` (`lse_square_scale`, `softcap` inspection + fallback) into [`chunked_loss.py`](../src/trainlm/tasks/chunked_loss.py) and `model_type="trainlm"` in [`liger.py`](../src/trainlm/optimization/liger.py) with optional `liger` extra in [`pyproject.toml`](../pyproject.toml); cached `cos`/`sin` tables on [`TrainLMRotaryEmbedding`](../src/trainlm/model/trainlm/rotary.py); disabled nested `create_mask_fn` compile inside outer `torch.compile` in [`attention.py`](../src/trainlm/model/trainlm/attention.py); replaced `use_return_dict` with `return_dict` in [`modeling_trainlm.py`](../src/trainlm/model/trainlm/modeling_trainlm.py); defaulted `TRITON_DEFAULT_FP_FUSION=1` and Inductor `compile_threads=1` in [`runtime.py`](../src/trainlm/runtime/runtime.py); added `selective_op`/`selective_layer` SAC, PyTorch 2.15 `varlen_attn` dispatch, `regional` compile, RTX 5090/modern GPU MFU table, and `document_count` manifest fallback in [`manifest.py`](../src/trainlm/data/manifest.py) and [`pull_assets.py`](../scripts/qna/pull_assets.py).
- **PR #231 (`feat/rocm-multi-backend-and-attn-impl`) Implementation Notes (2026-12-10):**
  - **Multi-Backend Packaging, `flex_attention` Compile Guard & `--attn-impl`:** Moved `torch` out of core `dependencies` in [`pyproject.toml`](../pyproject.toml) into `cuda`/`rocm`/`tpu` optional extras with `[tool.uv.sources]`/`[[tool.uv.index]]` (`cu126`, `rocm7.2`) and updated [`ci.yml`](../.github/workflows/ci.yml) + [`dependency_matrix_v1.json`](../compatibility/dependency_matrix_v1.json); added `_is_torch_compile_disabled()` in [`attention.py`](../src/trainlm/model/trainlm/attention.py) (`TORCH_COMPILE_DISABLE=1` or `torch._dynamo.config.disable`) so `_supports_fused_flex_attention` falls back to SDPA; wired `attn_impl` (`auto`, `flex`, `sdpa`) across [`TrainLMConfig`](../src/trainlm/config/configuration_trainlm.py), [`attention.py`](../src/trainlm/model/trainlm/attention.py), [`modeling_trainlm.py`](../src/trainlm/model/trainlm/modeling_trainlm.py), [`loop.py`](../src/trainlm/model/trainlm/loop.py), [`presets.py`](../src/trainlm/qna/presets.py), and [`train_stage.py`](../scripts/qna/train_stage.py); added [`scripts/rocm/run_docker.sh`](../scripts/rocm/run_docker.sh) and [`README.md`](../README.md) multi-backend docs.
- **PR #230 (`feat/qna-milestone-stop-and-metrics-jsonl`) Implementation Notes (Merged at `3ffdc38`, 2026-12-10):**
  - **Milestone Token Stop & Continuous `metrics.jsonl`:** Added `stop_at_tokens` across [`TrainerConfig`](../src/trainlm/config/trainer.py), [`EngineTrainer`](../src/trainlm/training/trainer.py) (`_active_token_budget`, `_reached_milestone_stop`), [`TrainLMTrainingArguments`](../src/trainlm/api.py), and [`train_stage.py`](../scripts/qna/train_stage.py) (`--stop-at-tokens`) so runs stop cleanly and save/sync checkpoints at milestones while preserving the full `--max-tokens` LR horizon. Updated [`_ConsoleLoggingCallback`](../src/trainlm/api.py) (`build_console_step_record`) to append and flush `<output_dir>/metrics.jsonl` on rank 0, synced with checkpoints/final_model in [`guards.py`](../src/trainlm/qna/guards.py) and restored on cold-VM resume.
- **PR #229 (`feat/qna-frontier-step-logging`) Implementation Notes (Merged at `dc90f07`, 2026-12-10):**
  - **Frontier-Lab Console Step Logging:** Added [`format_console_step_metrics`](../src/trainlm/api.py) and updated [`_ConsoleLoggingCallback`](../src/trainlm/api.py) + [`EngineTrainer._record_performance_window`](../src/trainlm/training/trainer.py) so every `--logging-steps` interval prints a single line with `step`, `tok=.../... (%)`, `loss`, `ppl`, `gnorm`, `lr`, compact `tok/s` (`global_tokens_per_second` on distributed runs), `mfu`, `vram`, `wait`, and `eta`.
- **PR #228 (`feat/qna-ephemeral-hf-checkpoint-resume`) Implementation Notes (Merged at `bd4d63a`, 2026-12-09):**
  - **Ephemeral VM HF Checkpoint Sync, Rolling Retention & Auto-Resume:** Added `HF_CHECKPOINT_COMPLETE_MARKER` (`hf_sync_complete.json`), [`prune_old_hf_checkpoints`](../src/trainlm/qna/guards.py), `hf_save_total_limit`, and `require_completion_marker` in [`guards.py`](../src/trainlm/qna/guards.py); wired `--hf-save-total-limit`, `--hf-sync-strict`, and cold-VM `--resume-from-checkpoint auto`/`latest` HF auto-pull with step-0 fresh-start fallback (also compatible with `--init-from-checkpoint`) in [`train_stage.py`](../scripts/qna/train_stage.py); added `--hf-checkpoint-repo` upload to [`posttrain_stage.py`](../scripts/qna/posttrain_stage.py); excluded `_state/` in [`pull_and_decompress_shards`](../src/trainlm/qna/data_prep.py) and added standard `explicit_v1` `data_path`/`documents.path` verification in [`pull_assets.py`](../scripts/qna/pull_assets.py).
- **PR #227 (`chore/qna-separate-train-and-dataclean`) Implementation Notes (Merged at `64664c9`, 2026-12-09):**
  - **`DataClean` / `TrainLM` Repo Split:** Removed `notebooks/qna/01–04` (now in `Dhiraj309/DataClean`), kept [`notebooks/qna/00_qna_gpu_smoke_test.ipynb`](../notebooks/qna/00_qna_gpu_smoke_test.ipynb) for standalone GPU smoke/eval checks, added [`scripts/qna/pull_assets.py`](../scripts/qna/pull_assets.py) (`--repo`, `--asset {all,tokenizer,stage1,stage2,stage3,stage4}`, `hf_xet` + `zstd` decompression + `explicit_v1` manifest/sidecar verification), and marked [`build_tokenizer.py`](../scripts/qna/build_tokenizer.py), [`prepare_data.py`](../scripts/qna/prepare_data.py), and [`data_prep.py`](../src/trainlm/qna/data_prep.py) as `[DEPRECATED / LEGACY: active data prep moved to Dhiraj309/DataClean]` without breaking existing callers or CI tests.
- **PR #225 (`fix/flex-attention-compile-and-qna-notebooks`) & PR #226 Implementation Notes (Merged at `89c5d35` / `286050d`, 2026-12-08):**
  - **Compiled `flex_attention` Dispatch & `SM >= 8` Guard:** Added [`_supports_fused_flex_attention`](../src/trainlm/model/trainlm/attention.py) and [`_resolve_compiled_flex_attention`](../src/trainlm/model/trainlm/attention.py) wrapping `_FLEX_ATTENTION_FN` in `torch.compile(..., dynamic=False)` on CUDA `SM >= 8.0` / ROCm when not inside an outer `torch.compile` trace, preventing unfused eager `[B, H, S, S]` materialization warnings under `--gradient-checkpointing` + `pack_doc_boundary_mask=True` while preserving `SM < 8` / CPU fallback.
  - **Modular Q&A Colab Notebooks (`notebooks/qna/00–04`):** Added 5 `nbformat=4` Colab notebooks covering GPU smoke + 25-step `pack_doc_boundary_mask` A/B benchmark (`00`), 32k tokenizer (`01`), Stage 3/4/GRPO prep (`02`), Stage 2 `4B` prep (`03`), and Stage 1 `21B` prep (`04`).
- **PR #224 (`fix/transformers-v5-grad-ckpt`) Implementation Notes (Merged at `164ada0`, 2026-12-08):**
  - **`transformers` 5.x Gradient Checkpointing Compatibility:** Updated [`TrainLMPreTrainedModel._set_gradient_checkpointing`](../src/trainlm/model/trainlm/modeling_trainlm.py) to support both `transformers` 4.x (`(module, enable=False)` / `gradient_checkpointing_func`) and 5.x (`enable=True, gradient_checkpointing_func=..., every_n_layers=...`) signatures; wired `_gradient_checkpointing_func` execution per decoder layer in [`TrainLMModel.forward`](../src/trainlm/model/trainlm/modeling_trainlm.py); updated [`_enable_model_gradient_checkpointing`](../src/trainlm/api.py), [`_enable_scratch_gradient_checkpointing`](../src/trainlm/pretraining.py), and [`prepare_qna_model_for_device`](../src/trainlm/qna/presets.py) to pass `gradient_checkpointing_kwargs={"use_reentrant": False}` when supported and disable `config.use_cache`.
- **PR #223 (`fix/qna-smoltalk2-and-code-filters`) Implementation Notes (Merged at `f750cf8`, 2026-12-08):**
  - **Stage 2 `SmolTalk2 Mid` Caps & `2K–4K` Long-Doc Preservation:** Updated [`stream_smoltalk2_documents`](../src/trainlm/qna/data_prep.py) and [`stream_stage2_4b_corpus`](../src/trainlm/qna/data_prep.py) to exclude `reasoning_r1`/`openthoughts3`/`multilingual`/`longalign` Mid dumps by default, filter `<think>` traces and rows exceeding `14,000` chars / `3,800` tokens inside the `4K` window, and blend genuine `2K–4K` English `FinePDFs-Edu` documents (`min_chars=6000, max_chars=16000`) alongside `SmolTalk2 Mid` (`--stage2-long-doc-blend`).
  - **Stage 3 English `_no_think` Allowlist & Non-Truncating Packing:** Enforced `SMOLTALK2_SFT_ENGLISH_ALLOWLIST` (`12` English `_no_think` splits) in [`stream_smoltalk2_sft_trajectories`](../src/trainlm/qna/data_prep.py) to drop `254k` multilingual, `LongAlign-64k`, and `_think` dumps by default, and enabled `skip_if_exceeds_max_length=True` in [`encode_sft_trajectory`](../src/trainlm/qna/data_prep.py) / [`pack_stage3_sft_trajectories`](../src/trainlm/qna/data_prep.py) so oversized turns are skipped instead of truncated mid-turn (`--allow-sft-truncation` opt-in).
  - **Python `compile()` Filter, Optional `Swallow-v2` & `DataClean` Interop:** Added [`passes_python_syntax_filter`](../src/trainlm/qna/data_prep.py) inside Stage 1/2 `python` quality filtering, optional `tokyotech-llm/swallow-math-v2` (`--stage2-math-source`) and `tokyotech-llm/swallow-code-v2` (`--stage2-code-source`) in [`prepare_data.py`](../scripts/qna/prepare_data.py), and [`iter_custom_text_dataset`](../src/trainlm/qna/data_prep.py) / [`iter_custom_sft_trajectories`](../src/trainlm/qna/data_prep.py) / [`load_custom_preference_pairs`](../src/trainlm/qna/data_prep.py) supporting local JSONL/Parquet/dirs and HF Hub `repo::config` across `--stage1/2/3-custom-dataset`, `--stage4-preference-jsonl`, and [`posttrain_stage.py`](../scripts/qna/posttrain_stage.py) `--preference-jsonl`.
- **PR #222 (`fix/qna-preflight-audit`) Implementation Notes (Merged at `c789487`, 2026-12-08):**
  - **`rope_theta: 500000.0` & `4K` Context Continuity:** [`TrainLMTrainer._save_training_checkpoint`](../src/trainlm/api.py) now atomically writes `config.json` alongside `trainer_state.pt` inside `checkpoint-<step>` (both sync and async paths, with [`maintain_local_checkpoints`](../src/trainlm/checkpoint/retention.py) permitting `config.json` alongside `trainer_state.pt`); [`build_qna_model`](../src/trainlm/qna/presets.py) defaults `max_position_embeddings=None` (`load_weights_only_checkpoint` falls back to `config.json` metadata and `apply_context_extension_overrides` syncs `rope_theta`), [`train_stage.py`](../scripts/qna/train_stage.py) preserves checkpoint `4096`/`500000.0` on Stage 3 when `--max-seq-len` is omitted, and `stage3_sft.yaml`/`stage4_posttrain.yaml` default to `4096`.
  - **GRPO Eval-Leak Guard & Balanced Stage 3/4 Mixing:** [`posttrain_stage.py`](../scripts/qna/posttrain_stage.py) defaults `--grpo-prompts-jsonl`/`--grpo-dataset` to `None` (using disjoint verifiable [`build_disjoint_grpo_prompts`](../src/trainlm/qna/data_prep.py)), refuses `--eval-benchmark` unless `--allow-eval-as-grpo`, and mixes [`build_grounded_tool_preference_pairs`](../src/trainlm/qna/data_prep.py) alongside `smoltalk2` preferences; [`stream_smoltalk2_sft_trajectories`](../src/trainlm/qna/data_prep.py) interleaves [`build_stage3_tool_and_abstention_trajectories`](../src/trainlm/qna/data_prep.py) (`--tool-mix-ratio 0.15`), and [`prepare_data.py`](../scripts/qna/prepare_data.py) adds `--stage stage4` and `--stage grpo` exports.
  - **Preset-Scaled Learning Rates & Stage 2 `4B` Defaults:** Added `PRESET_STAGE_LR_DEFAULTS` & [`resolve_stage_preset_learning_rate`](../src/trainlm/qna/presets.py) (`85M`/`165M`/`385M`/`1B`) wired into [`train_stage.py`](../scripts/qna/train_stage.py) when default YAML is used without `--learning-rate`; updated `stage2_midtrain.yaml` to `max_tokens: 4000000000` and `warmup_steps: 100`.
  - **Cursor Resume, `hf_xet`, Async HF Sync, Rank-0 Fence & Compiled Decode Fallback:** Fixed `--cursor-file` with `raw_documents_consumed`, exact boundary tracking, and early-exit when `prev_tokens >= max_total_tokens` in [`data_prep.py`](../src/trainlm/qna/data_prep.py)/[`prepare_data.py`](../scripts/qna/prepare_data.py); replaced deprecated `hf_transfer` with `hf_xet` (`HF_XET_HIGH_PERFORMANCE=1`) + `.hf_cache` cleanup; added `async_upload=True` in [`HFCheckpointSyncCallback`](../src/trainlm/qna/guards.py) and rank-0 `final_model` save/upload barriers in [`train_stage.py`](../scripts/qna/train_stage.py); wrapped [`ToolLoopRunner._forward_tokens`](../src/trainlm/qna/tool_loop.py) with permanent eager fallback on compiled runtime errors.
- **PR #221 (`feat/qna-credit-burn-guards`) Implementation Notes (Merged at `3991522`, 2026-12-08):**
  - **Optional `zstd` Shard Compression & HF Pull Helper:** Added [`compress_file_zstd`](../src/trainlm/qna/data_prep.py), [`decompress_file_zstd`](../src/trainlm/qna/data_prep.py), `--compress {none,zstd}` on [`upload_and_prune_shard_batch`](../src/trainlm/qna/data_prep.py) (compressing non-manifest binary shard files via `zstd` CLI or optional `zstandard` and cleaning temporary `.zst` artifacts after upload), and [`pull_and_decompress_shards`](../src/trainlm/qna/data_prep.py) (`--pull-shards-repo` / `--pull-path-prefix` in [`prepare_data.py`](../scripts/qna/prepare_data.py), restoring flat raw shards for [`PackedBinDataset`](../src/trainlm/data/public.py)).
  - **HF Checkpoint Sync, Resume, NaN Guard & Webhook:** Added [`src/trainlm/qna/guards.py`](../src/trainlm/qna/guards.py) (`HFCheckpointSyncCallback`, [`upload_checkpoint_directory`](../src/trainlm/qna/guards.py), [`pull_latest_hf_checkpoint`](../src/trainlm/qna/guards.py), `NanAbortCallback`, [`send_notify_webhook`](../src/trainlm/qna/guards.py)) and wired `--hf-checkpoint-repo`, `--hf-checkpoint-prefix`, `--hf-private`, `--resume-from-checkpoint` (mutually exclusive with weights-only `--init-from-checkpoint`), `--abort-on-nan-steps` (default `3`), and `--notify-url` into [`train_stage.py`](../scripts/qna/train_stage.py).
  - **Vectorized `HybridMuonAdamW` 1D/Emb Updates:** Refactored [`HybridMuonAdamW._step_adamw_group`](../src/trainlm/optimization/optimizers.py) to bucket parameters by `(device, dtype)` and execute `torch._foreach_*` multi-tensor kernels on CUDA/CPU while preserving numerical parity (`fp32`/`bf16`, `cautious_weight_decay`, scalar/tensor `lr`) and XLA-safe fallback.
- **PR #220 (`feat/qna-frontier-prep-and-rl`) Implementation Notes (Merged at `04253eb`, 2026-12-08):**
  - **Attention Output Gate, Compile Graph-Break Fix & Stage Budget Overrides:** Enabled `use_attn_output_gate=True` by default on `trainlm_small_165m`, `trainlm_medium_385m`, and `trainlm_big_1b` in [`configuration_trainlm.py`](../src/trainlm/config/configuration_trainlm.py) and [`presets.py`](../src/trainlm/qna/presets.py); eliminated `.item()` graph breaks inside [`compute_segment_cu_seqlens`](../src/trainlm/model/trainlm/attention.py) and prioritized `flex_attention` `BlockMask` under `torch.compiler.is_compiling()`; exposed `--per-device-train-batch-size`, `--gradient-accumulation-steps`, `--gradient-checkpointing`, `--save-total-limit`, `--save-steps`, `--learning-rate`, `--pack-doc-boundary-mask`, and `--use-attn-output-gate` in [`train_stage.py`](../scripts/qna/train_stage.py) while clearing `num_train_epochs` when `--max-steps`/`--max-tokens` is provided (`TPU v5e-8` DDP safe) and setting `save_total_limit: 2` in Stage 1–3 YAMLs.
  - **Stage 1/2 Corpus Mixes, Scrubbers, 13-Gram Decontam & Resumable HF Batch Flush:** Updated [`build_stage1_25b_sources`](../src/trainlm/qna/data_prep.py) to `65/15/12/8` (`finepdfs-dclm-fineweb 0.65`, `finephrase 0.15`, `starcoderdata 0.12` [`python 0.07, markdown 0.03, sql 0.01, javascript 0.01`], `finemath-3plus 0.08`), added [`stream_stage2_4b_corpus`](../src/trainlm/qna/data_prep.py) (`35/25/20/20`), inline quality filters (`clean_and_filter_document`), 13-gram decontamination against [`benchmarks/qna_eval_100.json`](../benchmarks/qna_eval_100.json) + prompt deduplication, and `--flush-every-shards` / `--start-shard-idx` / `--hf-upload-repo` / cursor resume in [`prepare_data.py`](../scripts/qna/prepare_data.py).
  - **Stage 4 GPU/TPU BF16, `DAPO`, `OPD` & `--compile-decode`:** Added [`prepare_qna_model_for_device`](../src/trainlm/qna/presets.py) across Stage 4, eval, and tool scripts (`cuda`/`tpu` `bf16` + optional `gradient_checkpointing`); upgraded [`ToolGRPOTrainer`](../src/trainlm/qna/posttrain.py) with `DAPO` (`clip_low=0.20`, `clip_high=0.28`, dynamic sampling, global token-level norm, soft overlong penalty); added [`OnPolicyDistillationTrainer`](../src/trainlm/qna/posttrain.py) (`--mode opd --teacher-checkpoint`) and `--compile-decode` + full `QNA_ARCH_PRESETS` support across [`tool_loop.py`](../src/trainlm/qna/tool_loop.py), [`eval_qna.py`](../scripts/qna/eval_qna.py), and [`run_tool_loop.py`](../scripts/qna/run_tool_loop.py).
- **PR #219 (`feat/e2e-midtrain-and-posttrain`) Implementation Notes (Merged at `b215e91`, 2026-12-08):**
  - **Multi-Size `32k` Presets:** Added [`TrainLMConfig.trainlm_small_165m`](../src/trainlm/config/configuration_trainlm.py) (`768x22`, `ff=2048`), [`TrainLMConfig.trainlm_medium_385m`](../src/trainlm/config/configuration_trainlm.py) (`1024x28`, `ff=3072`), and [`TrainLMConfig.trainlm_big_1b`](../src/trainlm/config/configuration_trainlm.py) (`1536x35`, `ff=4608`) with `vocab_size=32768`, 128-alignment, `use_qk_norm=True`, `use_value_residual=True`, and `deep_init_scale=True`, exposed via `--arch-preset` in [`src/trainlm/qna/presets.py`](../src/trainlm/qna/presets.py), [`build_tokenizer.py`](../scripts/qna/build_tokenizer.py), [`train_stage.py`](../scripts/qna/train_stage.py), and [`posttrain_stage.py`](../scripts/qna/posttrain_stage.py) while keeping `16k` `trainlm_qna_85m` intact.
  - **25B Direct-Text Loaders, Stage 2 `4K` Extension & Weights-Only Resume:** Added weighted streaming loaders ([`stream_stage1_25b_corpus`](../src/trainlm/qna/data_prep.py), [`stream_weighted_corpus`](../src/trainlm/qna/data_prep.py)) covering `finepdfs_edu_50BT-dclm_30BT-fineweb_edu_20BT-shuffled`, `finephrase`, `bigcode/starcoderdata`, and `HuggingFaceTB/finemath`, plus [`stream_smoltalk2_documents`](../src/trainlm/qna/data_prep.py), [`stream_smoltalk2_sft_trajectories`](../src/trainlm/qna/data_prep.py), and [`stream_smoltalk2_preferences`](../src/trainlm/qna/data_prep.py) for `HuggingFaceTB/smoltalk2` (`Mid`, `SFT`, `Preference`). Added [`apply_context_extension_overrides`](../src/trainlm/qna/presets.py) (`--max-seq-len 4096`, `--rope-theta` updating both `config.rope_theta` and `TrainLMRotaryEmbedding.rope_theta`) and [`load_weights_only_checkpoint`](../src/trainlm/qna/presets.py) (`--init-from-checkpoint` supporting HF `safetensors`/PyTorch snapshots and `trainer_state.pt` for CUDA <-> TPU resume).
  - **Stage 4 Preference & Verifiable Tool-GRPO:** Added [`src/trainlm/qna/posttrain.py`](../src/trainlm/qna/posttrain.py), [`scripts/qna/posttrain_stage.py`](../scripts/qna/posttrain_stage.py), and [`configs/qna/stage4_posttrain.yaml`](../configs/qna/stage4_posttrain.yaml) implementing [`PreferenceStageTrainer`](../src/trainlm/qna/posttrain.py) (`simpo`, `dpo`, `apo_zero` with optional CPU ref offload and prompt/`<|tool_out|>` masking via [`compute_masked_sequence_logps`](../src/trainlm/qna/posttrain.py)) and [`ToolGRPOTrainer`](../src/trainlm/qna/posttrain.py) over KV-cached [`ToolLoopRunner`](../src/trainlm/qna/tool_loop.py) rollouts scored by [`score_tool_rollout`](../src/trainlm/qna/posttrain.py). Verified on CPU CI (`1312 passed, 3 skipped, 41 subtests passed`); live GPU/TPU runs owner-run.
- **PR #218 (`feat/e2e-tool-qna`) Implementation Notes (Merged at `f6b91e4`, 2026-12-08):**
  - **Model Presets & Dense `deep_init_scale`:** Added [`TrainLMConfig.trainlm_qna_85m`](../src/trainlm/config/configuration_trainlm.py) / [`trainlm_qna_85m`](../src/trainlm/config/__init__.py) (`~88.1M` unique params at `vocab_size=16384`; `hidden_size=768`, `num_hidden_layers=12`, `num_attention_heads=6`, `num_key_value_heads=2`, `head_dim=128`, `intermediate_size=2048`, `use_qk_norm=True`, `use_value_residual=True`, `deep_init_scale=True`) and `_apply_deep_init_scale()` on [`TrainLMModel`](../src/trainlm/model/trainlm/modeling_trainlm.py) / [`TrainLMForCausalLM`](../src/trainlm/model/trainlm/modeling_trainlm.py), keeping `LaughLM-Micro-44M` selectable via `--arch-preset` in [`src/trainlm/qna/presets.py`](../src/trainlm/qna/presets.py).
  - **Upfront Reserved-Token BPE & Stage 1–3 `TokenSidecar` Packing:** Added [`src/trainlm/qna/tokenizer.py`](../src/trainlm/qna/tokenizer.py) + [`scripts/qna/build_tokenizer.py`](../scripts/qna/build_tokenizer.py) reserving `<|pad|>`, `<|bos|>`, `<|eos|>`, `<|unk|>`, `<|user|>`, `<|assistant|>`, `<|search|>`, `</|search|>`, `<|python|>`, `</|python|>`, `<|tool_out|>`, `</|tool_out|>`, and `<|end|>` as single unique IDs; added [`src/trainlm/qna/data_prep.py`](../src/trainlm/qna/data_prep.py) + [`scripts/qna/prepare_data.py`](../scripts/qna/prepare_data.py) for Stage 1 (direct-text `HuggingFaceTB/smollm-corpus` `fineweb-edu-dedup` + `cosmopedia-v2`, opt-in `--include-python-edu-s3` SWH `blob_id` fetcher, and `--allow-noncommercial`-guarded `nvidia/Nemotron-ClimbMix`), Stage 2 (`HuggingFaceTB/smoltalk` + tool traces), and Stage 3 [`write_packed_binary_shard`](../src/trainlm/data/writer.py) `TokenSidecar` packing (`loss_mask=0` on prompts and `<|tool_out|>`, `loss_mask=1` on tool invocations, assistant answers, and `<|end|>`).
  - **Stage Configs, KV-Cached Tool Loop & 100-Q Eval:** Added [`configs/qna/`](../configs/qna/stage1_pretrain.yaml) (`stage1_pretrain.yaml` `muon`+`wso`+`z_loss_weight=1e-4`+`ddp`, `stage2_midtrain.yaml` `wsd`, `stage3_sft.yaml` `ema_decay=0.999`), [`scripts/qna/train_stage.py`](../scripts/qna/train_stage.py), [`ToolLoopRunner`](../src/trainlm/qna/tool_loop.py) (incremental `use_cache=True` [`TrainLMStaticKVCache`](../src/trainlm/model/trainlm/cache.py) stop-token loop + isolated subprocess [`execute_python_sandbox`](../src/trainlm/qna/tools.py) + `from ddgs import DDGS` / `duckduckgo_search` rate-limit/timeout-safe DuckDuckGo, `SearXNG`, and `Mock` search), [`scripts/qna/run_tool_loop.py`](../scripts/qna/run_tool_loop.py), [`benchmarks/qna_eval_100.json`](../benchmarks/qna_eval_100.json), [`eval_harness.py`](../src/trainlm/qna/eval_harness.py), [`scripts/qna/eval_qna.py`](../scripts/qna/eval_qna.py), and tests under `tests/qna/` + [`tests/contracts/test_qna_pipeline_contracts.py`](../tests/contracts/test_qna_pipeline_contracts.py). Verified on CPU CI (`1301 passed, 3 skipped, 41 subtests passed`); live TPU training runs owner-run.
- **PR #217 (`feat/muon-wso-stability`) Implementation Notes (Merged at `6d6759c`, 2026-12-07):**
  - **Pure-PyTorch Hybrid `Muon` + `AdamW` Optimizer:** Added [`newton_schulz_5`](../src/trainlm/optimization/optimizers.py), [`partition_muon_adamw_parameters`](../src/trainlm/optimization/optimizers.py), [`HybridMuonAdamW`](../src/trainlm/optimization/optimizers.py) (`Muon` alias, re-exported in [`src/trainlm/training/optimizer.py`](../src/trainlm/training/optimizer.py)), and `optim="muon"` wiring across [`OptimizerConfig`](../src/trainlm/config/optimizer.py), [`TrainLMTrainingArguments`](../src/trainlm/api.py), and `TrainLMTrainer._make_optimizer`. Routes 2D hidden linear matrices to 5-step pure-PyTorch BF16/FP32 Newton-Schulz (`(3.4445, -4.7750, 2.0315)` with tall/wide `.mT` symmetry, `momentum=0.95`, `nesterov=True`, `match_rms_adamw` `0.2 * sqrt(max(A, B))` scaling, decoupled + optional `cautious_weight_decay`) and deduplicated tied/untied embeddings, `lm_head`, norms, biases, and scalars to `AdamW`, with zero `.item()` calls and full `AsyncCheckpointWriter`/`state_dict` parity.
  - **`WSO` & Configurable `WSD` Schedulers:** Added [`TokenWSO`](../src/trainlm/training/scheduler.py) (linear warmup -> indefinite constant plateau) and [`StepWSD`](../src/trainlm/training/scheduler.py), plus `decay_steps`, `decay_ratio`, `decay_style` (`linear`/`cosine`/`1-sqrt`), and `wso -> wsd` checkpoint transitions (`load_wso_state_dict`, `_preflight_training_checkpoint`, `_preflight_scheduler_state`) in [`src/trainlm/training/scheduler.py`](../src/trainlm/training/scheduler.py), [`SchedulerConfig`](../src/trainlm/config/scheduler.py), and [`src/trainlm/api.py`](../src/trainlm/api.py).
  - **Chunk-Safe Stability Guards & Tail EMA:** Added `z_loss_weight` and `logit_soft_cap` (`cap * tanh(logits / cap)`) inside [`chunked_linear_causal_cross_entropy`](../src/trainlm/tasks/chunked_loss.py) (bypassing the TPU Pallas CE scan only when `logit_soft_cap` is active so soft-capping runs per chunk without `[B, S, V]` materialization) and [`CausalLMTask._loss`](../src/trainlm/tasks/causal_lm.py), plus zero-host-sync [`ExponentialMovingAverage`](../src/trainlm/training/ema.py) (`ema_decay`, `ema_start_step`, `ema_update_every_steps`) wired into [`EngineTrainer`](../src/trainlm/training/trainer.py) and checkpoints. Verified on CPU CI (`1286 passed, 3 skipped, 41 subtests passed`); live TPU verification owner-run.
- **PR #216 (`feat/kv-cache-and-sidecar-fastpath`) Implementation Notes (Merged at `4d0168a`, 2026-12-06):**
  - **Static-Shape KV Caching (`TrainLMModel` & `LaughLMLoopModel`):** Added [`TrainLMStaticKVCache`](../src/trainlm/model/trainlm/cache.py) (`[B, H_kv, max_cache_len, head_dim]`, static `cache_position` `index_copy_` updates) plus HF `Cache` (`DynamicCache`/`StaticCache`) duck-type support and `GenerationMixin` + `prepare_inputs_for_generation` on [`TrainLMForCausalLM`](../src/trainlm/model/trainlm/modeling_trainlm.py) and [`LaughLMLoopForCausalLM`](../src/trainlm/model/trainlm/loop.py). [`TrainLMAttention`](../src/trainlm/model/trainlm/attention.py) blends `v_anchor` (`V1` residual) before writing KV cache slots and avoids `segment_ids` computation during cached generation. [`LaughLMLoopModel`](../src/trainlm/model/trainlm/loop.py) supports `kv_cache_mode="per_loop"` (exact parity across `R >= 1`) and `kv_cache_mode="last_loop"` ($O(1)$-in-$R$ slots matching `config.num_hidden_layers`, reading via non-mutating `peek_with_candidate` for `r < R - 1` and writing only `r = R - 1`). Training (`use_cache=False`, `past_key_values=None`) remains zero-overhead.
  - **Sidecar `loss_mask` Writer & Zero-Clone Host Fast Path:** Extended [`write_packed_binary_shard`](../src/trainlm/data/writer.py) with optional streaming `target_id_documents` (`int64`) and `loss_mask_documents` (`uint8` in `{0, 1}`) [`TokenSidecar`](../src/trainlm/data/manifest.py) outputs. Stopped forcing `include_trivial_masks=True` / all-`True` `attention_mask` allocation on sidecar shards in [`PackedBinDataset`](../src/trainlm/data/public.py) and [`TrainLMTrainer._make_loader`](../src/trainlm/api.py), and added a `loss_mask`-only fast path in [`CausalLMTask._prepare_task_batch`](../src/trainlm/tasks/causal_lm.py) (`torch.where` + `torch.cat` with zero `labels.clone()` and zero `masked_fill_()` calls, preserving explicit `attention_mask` behavior identically).
  - **TPU Runtime & Loop Execution Fixes:** Unblocked auto Splash Attention on TPU when `packing=True` if `pack_doc_boundary_mask=True`, EOS ID is configured, and the Splash kernel accepts `segment_ids` ([`src/trainlm/api.py`](../src/trainlm/api.py)); eliminated `.item()` calls in `LaughLMLoopModel._resolve_active_loops` and TPU eager `_assert_finite` calls under `DEFER_AND_FUSE`; added [`resolve_distributed_strategy`](../src/trainlm/runtime/distributed_overlap.py) defaulting `distributed_strategy="auto"` to `"ddp"` for `<=1B` looped models and warning on explicit `fsdp2`. Verified on CPU CI (`1262 passed, 3 skipped`); live TPU hardware smoke remains owner-run.
- **Next Phase 2 Sequence (Queued Behind TRC / AMD Grant):**
  - **PR #228 (`feat/loopres-qwen3`):** `Qwen/Qwen3-0.6B-Base` + `LoopRes` (`7/14/7` partition, `W=1`, `max_loops=8`), zero-init `gamma` step-0 equivalence (`atol <= 1e-5`) + strict mode, dual `num_loops` forward signature (`LoopResForCausalLM` + `.base_model` for [`_auto_training_view`](../src/trainlm/api.py)), `qwen3` support in [`rope_gated_family_adapters.py`](../src/trainlm/optimization/rope_gated_family_adapters.py), HF `save_pretrained`/`from_pretrained`, and static-shape last-loop KV caching.
  - **PR #229 (`feat/sft-code-packer`):** `scripts/prepare_code_sft.py` packing `KodCode-V1-SFT-R1` (`--commercial-only`), `OpenCodeReasoning` (`split != "test"`, `ast.parse`), and `SYNTHETIC-1-SFT-Data` (`score == 1.0`, Python fences) with 13-gram decontamination (`HumanEval+`, `MBPP+`, `LiveCodeBench`) using PR #216's sidecar writer.
  - **PR #230 (`feat/rlvr-grpo-loopsd`):** Isolated CPU `pytest` sandbox, GRPO with static KV-cached rollouts, validation-gated `LoOPSD`, and `EvalPlus` + `LiveCodeBench` (`R=1,2,4`) evaluation.
- **Deferred Scope:** `SimpleFSDP` + `scan`/graph splitting, `RHO-1`/`Soft-MTP`, FP8/n-gram/custom Pallas or Triton kernels, sliding-window attention, Rust `trainlm_fastio` (behind `ablation_abc_ceiling.py`), and `TorchRuntime` multi-GPU NCCL DDP (`src/trainlm/runtime/runtime.py`, conditional on multi-GPU hardware runs).

---

**TRC Multi-Chip Retention & `SIGTERM` Preemption Hardening (2026-12-04):**
on branch `feat/trc-multichip-preemption` (from merged `main` `2084adf`): (1) added `_is_rank_zero_runtime()` in [`src/trainlm/api.py`](../src/trainlm/api.py) (supporting both `is_main_process` and TrainLM's `is_primary_process` / `rank == 0`), removed the `is_distributed` rejection on `save_total_limit`, and fenced checkpoint file creation, `torch.save` / atomic `.replace()`, and [`maintain_local_checkpoints`](../src/trainlm/checkpoint/retention.py) strictly to rank 0 with `runtime.barrier()` calls around sync saves and async snapshots plus `barrier("after-flush-checkpoints")` in [`EngineTrainer._finish_training`](../src/trainlm/training/trainer.py) (while keeping `accelerator="tpu"` legacy coordinator retention disabled); (2) added `graceful_sigterm_checkpoint: bool = True` to [`CheckpointConfig`](../src/trainlm/config/checkpoint.py) and `TrainLMTrainingArguments` (omitted when True from `run_config.json` to preserve scratch resume fingerprints), installing a main-thread `SIGTERM` handler in [`EngineTrainer.train`](../src/trainlm/training/trainer.py) (restored in `finally:`) that sets a lock-free `threading.Event`, finishes the active `_train_step()`, forces a terminal `checkpoint-<step>` emergency write even when `save_strategy="no"`, flushes [`AsyncCheckpointWriter`](../src/trainlm/runtime/async_checkpoint.py), skips `load_best_model_at_end` rollback when `engine.preempted` is True, and logs the committed `--resume` path on rank 0; (3) updated [`docs/TRC_RUNBOOK.md`](TRC_RUNBOOK.md); and (4) added regression tests in [`tests/checkpoint/test_trc_multichip_preemption.py`](../tests/checkpoint/test_trc_multichip_preemption.py) and [`tests/test_api_lifecycle.py`](../tests/test_api_lifecycle.py). Local VM checks cover pure-Python/contract specs (`torch`-free); full CPU PyTorch CI runs on GitHub Actions, and live `v5e-8`/`v6e-8` preemption tests remain owner-run.

**Non-Blocking Async Checkpointing & `ablation_abc_ceiling.py` Step-Sync Alignment (2026-12-03):**
on branch `perf/async-checkpointing` (from merged `main` `fb528de`, PR #210):
(1) added [`AsyncCheckpointWriter`](../src/trainlm/runtime/async_checkpoint.py)
with bounded `ThreadPoolExecutor(max_workers=1)`, reusable pinned CPU staging
buffers synchronized on a dedicated CUDA D2H copy stream before returning to step
`N+1`, and independent `.detach().cpu().clone()` snapshots for CPU/TPU tensors;
(2) added `async_checkpoint: bool = True` to [`CheckpointConfig`](../src/trainlm/config/checkpoint.py)
and `TrainLMTrainingArguments`, wired `EngineTrainer.flush_checkpoints()` /
`_close_checkpoint_writer()` across `save_checkpoint`, `load_checkpoint`,
`_finish_training`, and `finalize` so background write failures propagate to
the main thread and prior saves flush before subsequent checkpoints or
`load_best_model_at_end`, while keeping synchronous direct `_save_training_checkpoint`
calls and immutable `protected_steps` / `maintain_local_checkpoints` contracts
intact; (3) added unit, mock-CUDA D2H stream, corruption-isolation, exception
propagation, and resume/best-model/retention parity tests in
[`tests/checkpoint/test_async_checkpointing.py`](../tests/checkpoint/test_async_checkpointing.py);
and (4) updated [`benchmarks/ablation_abc_ceiling.py`](../benchmarks/ablation_abc_ceiling.py)
so Arms A, B, and C all use `logging_steps = steps` (`materialize_loss_every_steps = steps`).
CPU CI passes; live CUDA/TPU D2H stream and hardware checkpoint pause benchmarks
remain owner-run.

**Zero-Rust Host Fast Path & Run A/B/C Ceiling Ablation Tooling (2026-12-01):**
on branch `perf/zero-rust-host-fastpath` (PR #210): (1) Phase 1 eliminated trivial
all-`True` mask allocations from dense [`PackedBinDataset`](../src/trainlm/data/public.py)
shards without supervision sidecars (`include_trivial_masks=False` via
`TrainLMTrainer._make_loader` + `CausalLMTask(..., assume_all_supervised=True)`
keeping legacy direct-dataset contracts intact), moved `prepare_batch_on_host`
off-thread into [`AsyncBatchPrefetcher`](../src/trainlm/runtime/prefetch.py) with
deterministic `last_consumed_state` checkpoint resume, and vectorized
[`manifest.py`](../src/trainlm/data/manifest.py) / `_inspect_legacy_uint16_bin`
shard scanning with reusable `bytearray` buffers, `_read_up_to` partial-read
reassembly, and `torch.frombuffer` across `uint16`/`uint32`/`int32`/`int64`
(`little`/`big` endian); (2) Phase 2 added standalone
[`benchmarks/ablation_abc_ceiling.py`](../benchmarks/ablation_abc_ceiling.py)
and smoke tests [`tests/benchmarks/test_ablation_abc_ceiling.py`](../tests/benchmarks/test_ablation_abc_ceiling.py)
comparing Run A (production host pipeline), Run B (pinned dummy CPU batches),
and Run C (device-staged dummy batches) under identical `logging_steps` /
`materialize_loss_every_steps` sync cadence alongside `BenchmarkResult` schema
alignment and optional profiler/shard/checkpoint pause probes. Pre-merge checks
verified `AsyncBatchPrefetcher` unaliased tensor ownership and `last_consumed_state`
isolation, `uint32 >= 2^31` high-bit parity, truncated tail errors, `O(1)`
`_prepare_task_batch` execution, and Arm A/B/C sync parity. No Rust/PyO3
dependencies were added; live TPU v5e-1 / MI300X A/B/C hardware runs remain
owner-run.

**AMD Instinct MI300X (`gfx942`) / ROCm Attention, Compile, Dataloader & Peak FLOPs Fast Path (2026-11-29):**
on branch `feat/mi300x-rocm-mfu-fastpath` (from merged `main` `8ae148d`): (1) added
`compute_segment_cu_seqlens()` and `build_gpu_doc_mask()` in
[`src/trainlm/model/trainlm/attention.py`](../src/trainlm/model/trainlm/attention.py),
threaded `gpu_doc_mask` through `decoder.py`, `loop.py`, and
`modeling_trainlm.py` so `BlockMask` / varlen metadata is computed once per
forward pass and reused across all looped layers on CUDA/ROCm when
`attention_mask is None` and `segment_ids is not None` (prioritizing
`flash_attn_varlen_func`, then `torch.nn.attention.flex_attention` `BlockMask`,
with SDPA fallback), and enabled native `F.scaled_dot_product_attention(..., enable_gqa=...)`
without `_repeat_kv` copies when supported by the PyTorch build; (2) added
`max-autotune-no-cudagraphs` to `--torch-compile-mode` and added
`--dataloader-num-workers` (`4` on `cuda`, `0` otherwise) + `dataloader_pin_memory=(accel_kind == "cuda")`
in [`scripts/laughlm/stage1_base_30b.py`](../scripts/laughlm/stage1_base_30b.py);
(3) updated `MI300X` / added `GFX942` BF16/FP16 peak FLOPs (`1_307_400_000_000_000.0`)
in [`src/trainlm/training/performance.py`](../src/trainlm/training/performance.py);
and (4) added tests in [`tests/runtime/test_mi300x_rocm_support.py`](../tests/runtime/test_mi300x_rocm_support.py).
Verified via local CPU/contract tests and GitHub Actions CPU CI; live MI300X
(`gfx942`) ROCm hardware benchmark/MFU validation remains owner-run.

**`save_strategy`/`save_steps` Consistency Across LaughLM Scripts & Nano-31M Notebook (2026-11-29):**
on branch `fix/save-steps-strategy-contract` (from merged `main` `10c4114`): fixed
`ValueError: save_steps must be omitted when save_strategy='no'` by adding
`resolve_save_strategy_and_steps()` to `scripts/laughlm/common.py` and wiring it
into `stage1_base_30b.py` (omitting `save_steps` on non-primary `rank != 0` or
when `save_steps <= 0`), `stage2_anneal_5b.py`, and `stage3_sft.py`, plus fixing
`save_steps=500 if MODE == "full" else None` in
[`notebooks/TrainLM_LaughLM_Nano_31M_v5e1.ipynb`](../notebooks/TrainLM_LaughLM_Nano_31M_v5e1.ipynb),
with contract regression tests in `tests/contracts/test_laughlm_pipeline_contracts.py`
and `tests/contracts/test_nano31m_v5e1_training_notebook.py`.

**LaughLM-Nano-31M (`V=8,192`) End-User `TPU v5e-1` Notebook (`TrainLMTrainer` UX) & Colab Badges (2026-11-28):**
on branch `feat/simplify-nano-notebook-and-colab-badges` (from merged `main`
`b598e81`): rewrote [`notebooks/TrainLM_LaughLM_Nano_31M_v5e1.ipynb`](../notebooks/TrainLM_LaughLM_Nano_31M_v5e1.ipynb)
to match TrainLM's concise end-user Hugging Face-like surface (`TrainLMTrainer`,
`TrainLMTrainingArguments`, `LaughLMLoopConfig.laughlm_nano_31m`, `PackedBinDataset.from_hub`,
`trainer.train()`, `trainer.save_model`, held-out `heldout_val_8k.bin` `BPB`
loop-scaling eval, optional `HfApi.upload_folder`, no internal CLI/subprocess/env
plumbing), added `Open in Colab` badges to all remaining `notebooks/*.ipynb` files
(`TrainLM_Native_TorchTPU_Single_Device_Training.ipynb`,
`TrainLM_TPU_Epoch_Eval_Save_V5e1.ipynb`, `TrainLM_TPU_Validation.ipynb`,
`TrainLM_Text_Fine_Tuning.ipynb`), and added
`test_every_notebook_has_colab_button` + HF UX assertions in
[`tests/contracts/test_nano31m_v5e1_training_notebook.py`](../tests/contracts/test_nano31m_v5e1_training_notebook.py).

**`TPU v6e`-Roofline Presets, Opt-In Fused Projections, `head_dim=256` Splash Guard, Full-Stack `t+2` MTP, and Exact BPB Eval (2026-11-28):**
on branch `feat/04-v6e-tiny-presets-fused-proj-mtp-bpb` (from merged `main`
`b9fb80f`): (1) added `LaughLMLoopConfig.laughlm_nano_31m()` (`vocab=8192`,
`hidden=768`, `ff=2048`, `6` heads/`1` KV head/`head_dim=128` or overridable
`3` heads/`head_dim=256`, `1+2×8+1` effective layers, `truncated_bptt_steps=8`,
`bos=1/eos=0/pad=2`, `30,679,296` params) and `laughlm_micro_44m()` (`hidden=1024`,
`8` heads/`head_dim=128` or `4` heads/`head_dim=256`, `43,002,880` params) in
`src/trainlm/config/configuration_trainlm.py`, plus removed hardcoded `49152`
vocab overrides in `scripts/laughlm/common.py`, `stage1_base_30b.py`, and
`stage2_anneal_5b.py` (`--nano-31m`, `--micro-44m`, `--head-dim`, `--vocab-size`);
(2) added opt-in `use_fused_projections=False` (`qkv_proj` in `attention.py`,
`gate_up_proj` in `mlp.py`, `packed_qkv` detection in `inspection.py`, skip guard
in `torchtpu_kernels.py`, keeping `o_proj`/`down_proj` separate for
`deep_init_scale`); (3) capped Splash Attention `block_size <= 256` when
`head_dim >= 256` in `api.py` and `splash_attention.py`, added `block_size=128`
VMEM retry, and added a one-shot `RuntimeWarning` before TPU SDPA fallback;
(4) added `mtp_num_heads=0` / `mtp_loss_weight=0.2` (`mtp_proj` + `mtp_norm` on
`TrainLMForCausalLM` and `LaughLMLoopForCausalLM`, shared `build_mtp_targets` +
`chunked_linear_aligned_cross_entropy` in `src/trainlm/tasks/chunked_loss.py`,
wired into both `forward()` and `CausalLMTask.training_step_prepared()`, plus
non-looped FLOP accounting in `mfu.py`/`performance.py`); (5) added
`--eval-manifest` (`utf8_bytes`) exact `bpb` calculation and `--max-eval-batches -1`
full-shard evaluation in `scripts/laughlm/eval_loop_scaling.py`; and (6) added
`V=8192` `laughlm-nano-31m` & `laughlm-micro-44m` (`bs=16/32`, `head_dim=128/256`,
fused projections) runs to `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb`. Local
validation covers `compileall` and pure-Python contract tests (`torch`-free VM);
full CPU PyTorch suite runs on GitHub Actions CI, and live TPU `v5e-1`/`v6e-8`
execution remains owner-run.

**TPU Benchmark & LaughLM Pilot Notebooks Updated for PR #202 + PR #203 (2026-11-28):**
on branch `feat/03-update-tpu-notebooks-pr202-pr203` (from merged `main`
`694d3dc`): (1) updated `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` to target
`BRANCH="main"`, export `TORCH_TPU_CACHE_DIR` /
`TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` / `XLA_COMPILATION_CACHE_PATH` to
`/tmp/tpu_compile_cache` prior to importing `torch`/`torch_tpu` (+ container-safe
THP inspection), and add the 5-config PR #203 Architecture & Pallas Kernel MFU
Gate (`Baseline`, `+ SegmentIds`, `+ V_1 Value Residual`, `+ QK-Norm & Sigmoid Attn Gate`,
and `Full Candidate`, `bs=4`, `seq=2048`, `>=50%` total MFU gate summary); (2)
added `notebooks/LaughLM_Loop_TPU_Pilot.ipynb` covering pre-import cache +
TPU discovery, toggleable Stage-1 `stage1_base_30b.py` pilot invocation with
PR #202 + PR #203 flags, held-out shard `29..30` `eval_loop_scaling.py`
execution saving `eval_loop_scaling.json`, and 4-prompt `R=4` generation with
`TTFT`/`tok/s` timing; (3) added optional `--output-json` to
`scripts/laughlm/eval_loop_scaling.py`; and (4) updated `notebooks/README.md`
and `tests/contracts/test_v5e1_mfu_benchmark_notebook.py` +
`tests/contracts/test_laughlm_pipeline_contracts.py`. Live TPU execution of
these notebooks remains owner-run.

**Opt-In Splash `SegmentIds`, `V_1` Value Residuals, QK-Norm & Attention Output Gate (2026-11-28):**
on branch `feat/02-laughlm-optin-arch-and-splash-segids` (from merged `main`
`c773dd8`): (1) added `pack_doc_boundary_mask` / `doc_boundary_eos_token_id` to
`TrainLMConfig` (`src/trainlm/config/configuration_trainlm.py`), implemented
`compute_packed_doc_ids()` (`EOS` stays in finishing doc, next token increments
`int32` segment ID) in `modeling_trainlm.py` (re-exported from `loop.py` and
`trainlm.model`), wired 2D `segment_ids` through `TrainLMModel`,
`LaughLMLoopModel`, `TrainLMDecoderLayer`, `TrainLMAttention`,
`torchtpu_splash_attention_provider` (`src/trainlm/optimization/torchtpu_attention.py`),
`torchtpu_kernels.py`, and Pallas Splash forward/backward (`SegmentIds` +
4-input custom-op schema when `has_segment_ids=True`, preserving zero-overhead
3-input fast path when disabled) plus CPU/CUDA SDPA causal+segment mask; (2)
added opt-in `use_value_residual` capturing layer-0 raw `v_proj` `v_anchor`
(`prelude_layers[0]` when `num_prelude_layers > 0` or `core_layers[0]` pass 0)
and registering per-KV-head `value_residual_logit` (init `-2.0`) on subsequent
blocks; (3) added opt-in `use_qk_norm` (pre-RoPE `nn.RMSNorm(head_dim)`) and
`use_attn_output_gate` (`o_gate_proj` per-head sigmoid gate prior to `o_proj`)
in `src/trainlm/model/trainlm/attention.py`; (4) exposed `--doc-boundary-mask`,
`--use-value-residual`, `--use-qk-norm`, and `--use-attn-output-gate` in
`stage1_base_30b.py`, `stage2_anneal_5b.py`, and `scripts/laughlm/common.py`;
and (5) added backward-compatibility, cross-doc leak-freedom, gradient/`torch.compile`,
Splash provider/kernel, and CLI tests in `tests/model/test_laughlm_loop.py`,
`tests/optimization/`, and `tests/contracts/test_laughlm_pipeline_contracts.py`.
Live TPU validation of Pallas Splash `SegmentIds` and these opt-in features
remains pending on owner TPU hardware.

**LaughLM Script Hardening, Pre-Import TPU Cache, Deep-Init & Multi-Depth Cycling (2026-11-28):**
on branch `feat/01-laughlm-hardening-and-multidepth` (from merged `main`
`19ab320`): (1) added `--max-steps` (default `None`), `--shard-start`/
`--shard-stop` (`PackedBinDataset.from_hub` / `from_gcs` supporting `subfolder`
+ `shard_range`), and `--compile-cache-dir` across `stage1_base_30b.py`,
`stage2_anneal_5b.py`, `eval_loop_scaling.py`, and `launch_tpu_slice.py`, plus
token-horizon WSD `warmup_fraction` computation in `src/trainlm/api.py` when
`max_steps=None`; (2) fixed `eval_loop_scaling.py` to use
`torch.accelerator.synchronize()` and standalone `torch_tpu` import; (3) added
stdlib-only `configure_preimport_tpu_compile_cache()` in
`scripts/laughlm/common.py` (guarded `gs://` in `TorchTPURuntime`) so PJRT
receives Tier-3/XLA cache env vars before `import torch`/`torch_tpu`; (4) added
opt-in `deep_init_scale` to `LaughLMLoopConfig`/`LaughLMLoopModel` (`o_proj`/
`down_proj` scaled by `1/sqrt(2*effective_layers)` with identical RNG draws);
(5) added DDP-lockstep host-side `loop_depth_schedule` (`TrainerConfig`,
`TrainLMTrainingArguments`, `resolve_scheduled_num_loops` in `trainer.py`,
`CausalLMTask` per-depth `_compiled_hidden_fns`, and `Trainer` per-depth
`_compiled_single_step_fns`/`_compiled_microbatch_step_fns` caches) with new
contract, model, data, and smoke tests.

**Multi-Chip `TorchTPU` Distributed Support (`v5e-8`/`v6e-8`), Race-Free GCS & Loop Smoke Tests (2026-11-27):**
on branch `feat/laughlm-loop-pallas` (from merged `main` `aa91110`): (1) updated
`TorchTPURuntime` (`src/trainlm/runtime/torchtpu.py`) and `discover_tpu`
(`src/trainlm/runtime/torchtpu_discovery.py`) to handle `device_count_visible > 1`
under `WORLD_SIZE > 1` / `LOCAL_WORLD_SIZE > 1` via `set_tpu_launch_env()`,
`torch.tpu.set_device(local_rank)`, `torch.distributed.init_process_group(backend="tpu")`,
`topology_aware_mesh` diagnostics, and `reduce_sum`/`barrier`/`all_reduce_gradients`;
(2) updated `distributed_overlap.py` (`_find_decoder_blocks` for `prelude_layers`/
`core_layers`/`coda_layers`), `trainer.py` (allowing compiled distributed
microbatches and explicit `all_reduce_gradients` before clipping in compiled
stateless AdamW when `chunked_linear` bypasses DDP forward hooks), and `api.py`
(enabling `"torchtpu"` in `"auto"` distributed strategy, guarding metrics/checkpoints/
`save_model` on primary process, unwrapping DDP `.module`); (3) added atomic
`.staged.ok` leader-only staging + `barrier()` in `src/trainlm/data/gcs.py`;
(4) updated `scripts/laughlm/stage1_base_30b.py` (`rank`/`world_size` shard
partitioning, `world_size` grad accum scaling, rank-0 export) and added
`scripts/laughlm/launch_tpu_slice.py`; (5) added
`tests/runtime/test_torchtpu_distributed.py`,
`tests/training/test_loop_end_to_end_smoke.py`, and multi-rank GCS/launcher tests;
(6) replaced `zeros.at[0:1, :].set(...)` (`tc: scatter`) with `jnp.broadcast_to`
in `_pallas_recurrent_norm_bwd_2d` (`src/trainlm/kernels/pallas/recurrent_norm.py`)
after Colab `TPU v5e-1` run logged `62,873.3 tok/s` / `46.13%` non-logit MFU on
`laughlm-loop-135m-pallas-off-compiled` (`bs=4`), and updated
`notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` to `--force-reinstall`
`feat/laughlm-loop-pallas`, print `remote_revision`/`source_revision`, and
default `MODELS_TO_RUN` to only the two pending `Pallas-On` runs. Post-PR #200
(`main` `099d4ad`), live Colab `TPU v5e-1` runs verified `Pallas On` (`bs=4`:
`62,947.8 tok/s` / `46.18%` non-logit MFU / `54.63%` total; `bs=8`: `61,004.9
tok/s` / `44.76%` / `52.94%`) and completed a `131.07M`-token (`1,000`-step,
`grad_accum=16`) Stage-1 pilot at `73,240.1 tok/s` (`53.73%` non-logit /
`~63.6%` total MFU, `4.2332` final loss, `99.9%` XLA cache hits) plus held-out
shard `00029` loop scaling (`R=1..8`: `123.09 -> 68.02` PPL at `R=4`); updated
`README.md`, added `docs/model_cards/laughlm-loop-135m-pilot.md`, and added
`README.md`/`README.*` to `ignore_patterns` in `scripts/laughlm/watch_and_upload.py`.

**`LaughLM-Loop` + Custom Pallas Recurrent-Norm + `gs://` Shards (2026-11-27):**
on branch `feat/laughlm-loop-pallas` (from `main` `db74fef`): (1) added
`LaughLMLoopConfig` (`src/trainlm/config/configuration_trainlm.py`) and
`LaughLMLoopModel` / `LaughLMLoopForCausalLM` (`src/trainlm/model/trainlm/loop.py`),
gated `_assert_finite` on `not torch.compiler.is_compiling()` and wired
`AttentionInterface` dispatch into `TrainLMAttention`; (2) implemented
`fused_recurrent_inject_rmsnorm` (`src/trainlm/kernels/pallas/recurrent_norm.py`)
with JAX/Pallas VMEM forward+backward kernels, `TorchTPU` bridge registration,
PyTorch FP32-accumulated fallback, and `TorchTPUKernelInventory.recurrent_norm`;
(3) updated `calculate_causal_lm_flops` (`src/trainlm/benchmark/mfu.py`) and
`_model_geometry` (`src/trainlm/training/performance.py`) for effective depth
and truncated BPTT FLOP accounting; (4) wired `--arch laughlm_loop` /
`--loop-preset {pilot-1b,trc-35b-v6e8}` / `--gcs-shard-dir` into
`scripts/laughlm/stage1_base_30b.py`, added `scripts/laughlm/eval_loop_scaling.py`
(supporting `--dataset-repo` & `--gcs-shard-dir`), `--arch loop` in
`stage0_benchmark.py`, and `laughlm-loop-135m` entries in
`notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` (defaulting `BRANCH="feat/laughlm-loop-pallas"`,
`MODELS_TO_RUN` to compiled `laughlm-loop-135m-pallas-off`/`-on`/`-on-bs8` with
`RUN_EAGER=False`/`RUN_PROFILER=False`, and `v6e` `bs=8`/`16` scaling); (5) added
`src/trainlm/data/gcs.py`
(`gcloud storage cp`/`gsutil`/`gcsfs` staging, `.sha256` & manifest validation,
same-region Single-Region `$0.00` egress notice) and `PackedBinDataset.from_gcs` /
`gs://` delegation in `from_directory`; (6) documented `v5e-1` benchmarks in
`README.md`. CPU/mocked tests added (`tests/kernels/test_recurrent_norm_pallas.py`,
`tests/model/test_laughlm_loop.py`, `tests/data/test_gcs_shards.py`,
`tests/data/test_gcs_bin_staging.py`, plus MFU, summary, and pipeline contract
suites); live `TPU v5e-1` run and Pallas TPU compilation remain pending owner
hardware execution.

**Document-Isolated Varlen Sequence Packing (2026-11-23):** on branch
`perf/58-varlen-document-packing` (from `main` `daef79c`): updated
`_PackedTokenDataset` and `_maybe_pack_token_dataset` in `src/trainlm/api.py`
to emit `position_ids` resets and boundary `-100` label masking, and added
`compute_varlen_cu_seqlens(position_ids)`. Added
`tests/optimization/test_varlen_packing.py`.

**CI Speedup (`uv` + CPU PyTorch + `pytest-xdist`) (2026-11-23):** on branch
`ci/57-fast-uv-cpu-torch-and-xdist` (from `main` `1766f4b`): updated
`.github/workflows/ci.yml` to install dependencies via `uv` with cache,
CPU-only PyTorch wheels, and `pytest -n auto`.

**Liger-Kernel Auto-Wiring & `torch_compile_mode` (2026-11-23):** on branch
`perf/56-liger-kernel-and-compile-mode` (from `main` `c554749`): (1) added
`src/trainlm/optimization/liger.py` (`apply_liger_kernels`,
`LigerKernelResult`) and exported it from `src/trainlm/optimization/__init__.py`;
(2) added `compile_mode` to `TorchRuntime` (`src/trainlm/runtime/runtime.py`);
and (3) added `use_liger_kernel` and `torch_compile_mode` to
`TrainLMTrainingArguments` in `src/trainlm/api.py`, wiring
`apply_liger_kernels` in `_apply_kernel_and_attention_plan`. Added
`tests/optimization/test_liger_and_compile_mode.py`; real CUDA hardware and
hosted CI remain pending.

**Built-In Console Step Logging (2026-11-23):** on branch
`feat/55-builtin-console-step-logging` (from `main` `c76b758`): added
`_ConsoleLoggingCallback(TrainerCallback)` in `src/trainlm/api.py` and
attached it in `TrainLMTrainer.__init__` when
`logging_verbosity != "quiet"` and `runtime.is_primary_process`, printing
step loss, throughput, MFU, and dataloader wait automatically. Added
`tests/training/test_console_step_logging.py`.

**Restore Compiled TPU Optimizer Performance & Init Order (2026-11-23):**
on branch `fix/54-restore-tpu-40pct-mfu` (from `main` `04b5be6`): (1) removed
`@_compiler_disable` from `AdamWStateDtype.step` in
`src/trainlm/optimization/optimizers.py` because disabling Dynamo on `step`
forced single-tensor `STRICT` eager TPU launches (+85ms/step); and (2) scoped
`_place_model_on_runtime_device()` in `src/trainlm/api.py` to CUDA only so
`torchtpu` retains its `453a1c0` `prepare_model` order while CUDA `fused=True`
/ `adamw_8bit` still receive CUDA parameters.

**Fix Compiled Backward Graph Break Regression (2026-11-23):** on branch
`fix/53-remove-compiler-disable-from-backward` (from `main` `2472116`):
removed `@_compiler_disable` from `TorchRuntime.backward`, `optimizer_step`,
and `zero_grad` in `src/trainlm/runtime/runtime.py` because `TorchTPURuntime`
inherits `backward()` and disabling Dynamo there forced the entire backward
pass + gradient clipping to execute eager inside `compile_training_step`.
Kept `@_compiler_disable` solely on `AdamWStateDtype.step` in
`src/trainlm/optimization/optimizers.py`.

**Fix MFU Notebook Accelerator Routing (2026-11-23):** on branch
`fix/52-notebook-accelerator-routing` (from `main` `8abbf3b`): replaced
`accelerator="auto"` in `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` with
explicit `"cuda"` / `"native_tpu"` / `"cpu"` selection via `torch.cuda` +
`importlib.util.find_spec("torch_tpu")` because `select_auto_backend` keeps
auto TPU opt-in disabled, and added a guard in
`tests/contracts/test_v5e1_mfu_benchmark_notebook.py`.

**Fix Dynamo `lr`/Token-Count Recompiles, CUDA Optimizer Placement, & Steady-State MFU (2026-11-23):**
on branch `fix/51-compile-step-recompiles-and-cuda-device-placement` (from
`main` `c515ca1`): (1) decorated `AdamWStateDtype.step`
(`src/trainlm/optimization/optimizers.py`) and `TorchRuntime.backward` /
`optimizer_step` / `zero_grad` (`src/trainlm/runtime/runtime.py`) with
`@_compiler_disable` to eliminate Dynamo `lr` recompilations and `record_function`
warnings; (2) skipped double `compile_model` wrapping (`_orig_mod` guard) in
`runtime.py` and `torchtpu.py`, skipped redundant device copies when tensors are
already on device, and enabled `TorchRuntime.compile_training_step` on CUDA;
(3) removed duplicate `zero_grad` and redundant `loss * T` / `scale_gradients(1/T)`
round-trip from `_single_step_tensors` in `src/trainlm/training/trainer.py`;
(4) added `_place_model_on_runtime_device()` before `_make_optimizer()` in
`src/trainlm/api.py` so CUDA `fused=True` / `adamw_8bit` receive device parameters;
and (5) added `steady_state` (Window 2+) to `build_performance_summary()` in
`src/trainlm/training/performance.py` and updated
`notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb`.

**Simplify MFU Benchmark Notebook UX (2026-11-23):** on branch
`refactor/50-simplify-mfu-benchmark-notebook` (from `main` `453a1c0`):
simplified `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` to remove custom
`_FixedShapeDataset`, `_LiveMFUPrinter`, `_summarize`, `_bottleneck_causes`,
and manual TPU/HBM helper wrappers, calling `TrainLMTrainer`, `trainer.train()`,
and `trainer.performance_summary()` directly with `accelerator="auto"`.

**Opt-In 8-Bit Compute Pretraining (`fp8` / experimental `int8`) (2026-11-23):**
on branch `feat/49-opt-in-8bit-compute-pretraining` (from `main` `1ca87b5`): (1)
added `src/trainlm/optimization/quantized_training.py` (`apply_quantized_training`,
`QuantizedTrainingResult`, `QuantizedTrainingMode`) and exported it from
`src/trainlm/optimization/__init__.py`; (2) added `quantized_training` to
`TrainLMTrainingArguments` in `src/trainlm/api.py` and wired it into
`_apply_kernel_and_attention_plan` (skipping auto `pack_gated_mlp` when
`quantized_training != "none"` so `torchao` converts standard `nn.Linear`
layers). Added `tests/optimization/test_quantized_training.py`; real GPU/TPU
hardware and hosted CI remain pending.

**8-Bit Optimizer States & PEFT/LoRA Integration (2026-11-23):** on branch
`feat/48-8bit-optimizer-and-peft` (from `main` `9cd8202`): (1) extended
`OptimizerConfig.name` in `src/trainlm/config/optimizer.py` to include
`adamw_8bit`, `paged_adamw_8bit`, and `torchao_adamw_8bit`; (2) updated
`OptimizerFactory.create` in `src/trainlm/optimization/optimizers.py` to
filter frozen parameters (`requires_grad=False`) when trainable parameters
exist and construct `bitsandbytes`/`torchao` 8-bit AdamW optimizers; and (3)
added `optim` to `TrainLMTrainingArguments` and `peft_config` to
`TrainLMTrainer.__init__` in `src/trainlm/api.py`. Added
`tests/optimization/test_8bit_optimizer_and_peft.py`; real hardware and hosted
CI remain pending.

**Kernel & Packing Auto-Wiring (2026-11-23):** on branch
`perf/47-kernel-and-packing-autowire` (from `main` `23b0c8c`): (1) updated
`TorchTPUKernelPlanResult.rollback` in
`src/trainlm/optimization/torchtpu_kernels.py` to copy trained
`packed_gate_up` weight/bias slices back into `gate_proj`/`up_proj`; (2) added
`attn_implementation`, `pack_gated_mlp`, and `packing` to
`TrainLMTrainingArguments` in `src/trainlm/api.py`, wired
`_apply_kernel_and_attention_plan` in `TrainLMTrainer.__init__`, rolled back
packed projections in `TrainLMTrainer.save_model`, and added
`_maybe_pack_token_dataset` in `_make_loader`. Added
`tests/optimization/test_kernel_and_packing_autowire.py`; real CUDA/TPU
hardware and hosted CI remain pending.

**Native CUDA Parity & Speed Pack (2026-11-23):** on branch
`perf/46-cuda-compile-fused-adamw-and-mfu` (from `main` `54b0909`): (1)
`src/trainlm/api.py` allows `torch_compile` for `cuda`/`auto`, passes
`compile_enabled` to `TorchRuntime`, and sets `fused=True` in `_optimizer_config`
on CUDA; (2) `src/trainlm/optimization/optimizers.py` fast-paths
`AdamWStateDtype.step` when `fused=True` and `mu_dtype == nu_dtype == float32`;
(3) `src/trainlm/runtime/runtime.py` manages TF32 `float32_matmul_precision`,
`non_blocking=True` H2D copies, `torch.cuda.get_device_name` diagnostics, and
`GradScaler` for `fp16` on CUDA; (4) `src/trainlm/tasks/chunked_loss.py` keeps
`_chunk_terms` in `bf16`/`fp16` on CUDA; and (5) `src/trainlm/training/performance.py`
adds documented NVIDIA GPU peak FLOPs for MFU reporting. Added
`tests/runtime/test_cuda_speed_pack.py`; real CUDA hardware and hosted CI
remain pending.

**Fix compiled-step device transfer & `chunked_loss` graph break (2026-11-23):**
owner Colab `TPU v5e-1` output on `db9eb94` recorded `SmolLM2-135M` eager
(`DeferAndFuse`) at `14.35%` non-emb MFU (`27,723.9 tok/s`, `wait=0.1%`), and
revealed `RuntimeError: expected tensor to be on tpu, got cpu` on all three
compiled runs (because `Trainer._train_step` passed CPU `task_batch` into
`compile_training_step`) plus a Dynamo graph break on `denominator.item()` in
`src/trainlm/tasks/chunked_loss.py`. On branch
`fix/45-tpu-compiled-step-args-and-graph-break`: (1) `Trainer._train_step`
calls `self.runtime.prepare_batch(task_batch)` before `step_fn(task_batch, counts)`;
(2) `_move_to_device` skips `.to(device)` when already on target device; and
(3) `chunked_loss.py` skips `denominator.item()` when
`torch.compiler.is_compiling()`. Hosted CI and Colab v5e-1 rerun remain pending.

**Fix MFU notebook `nbformat` cell ID (2026-11-23):** on branch
`fix/44-notebook-cell-id-nbformat`, renamed cell ID `qwen2.5-0.5b` to
`qwen2_5-0_5b` in `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` (`nbformat`
`^[a-zA-Z0-9-_]+$` validation) and added the regex check to
`tests/contracts/test_v5e1_mfu_benchmark_notebook.py`.

**Split MFU benchmark into per-model cells (2026-11-23):** split
`notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` on branch
`refactor/43-split-mfu-notebook-cells` into 7 code cells (setup, config,
shared helpers, `SmolLM2-135M`, `SmolLM2-360M`, `Qwen2.5-0.5B`, and
summary/download) and updated `tests/contracts/test_v5e1_mfu_benchmark_notebook.py`.
Contract tests pass on CPU; Colab v5e-1 MFU rerun remains pending.

**Tier 4 — HF-simple auto-UX for chunked linear loss (2026-11-23):**
on branch `feat/42-tier4-hf-simple-auto-ux` (branched from merged `main`
`30f2e57`): (1) added `_auto_training_view(model)` in `src/trainlm/api.py`
using HF's `base_model` + `ForwardBatchDispatcher` + `inspect_dense_causal_lm`
so `TrainLMTrainer(..., args=TrainLMTrainingArguments(loss_implementation="chunked_linear"))`
works with zero manual `training_view_factory` boilerplate for standard HF
causal LMs (keeping `training_view_factory` as an explicit override for custom
models); (2) simplified `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` to remove
manual `LinearCausalLMTrainingView` plumbing; and (3) updated
`tests/contracts/test_v5e1_mfu_benchmark_notebook.py` and added CPU tests in
`tests/test_api_lifecycle.py`. Hosted CI and Colab TPU v5e-1 MFU rerun remain
pending.

**Tier 3 — Native BF16 parameters, BF16 first-moment policy, and MXU precision controls (2026-11-23):**
on branch `perf/41-tier3-torchtpu-memory-precision-and-remat` (branched from
merged `main` `f597e35`): (1) `TorchTPURuntime.prepare_model`
(`src/trainlm/runtime/torchtpu.py`) places models directly in `torch.bfloat16`
for `precision == "bf16"` and `on_train_begin`/`on_train_end` set/restore
`float32_matmul_precision("medium")` and optional `allow_excess_precision`;
(2) `TrainLMTrainer._optimizer_config` (`src/trainlm/api.py`) selects
`mu_dtype="bfloat16", nu_dtype="float32"` on `torchtpu + bf16`; and
(3) `AdamWStateDtype._cast_moment_state` (`src/trainlm/optimization/optimizers.py`)
skips redundant `.to(dtype=...)` copies when moment dtypes already match. Added
CPU tests in `tests/runtime/test_torchtpu_runtime.py` and
`tests/optimization/test_optimizers.py`. Hosted CI and Colab TPU v5e-1
validation remain pending.

**Tier 2 — Native TorchTPU Splash Attention, SwiGLU packing, and loss provider catalog (2026-11-23):**
on branch `perf/40-tier2-torchtpu-kernels-and-packing` (branched from merged
`main` `eccef6f`): (1) added `TorchTPUSplashAttentionRuntime`,
`torchtpu_splash_attention_provider`, and `probe_torchtpu_splash_kernel` in
`src/trainlm/optimization/torchtpu_attention.py` using `hf_attention.py`
registration with non-materializing causal mask factory; (2) added
`PackedGatedMLPBlock` and reversible `apply_torchtpu_kernel_plan` in
`src/trainlm/optimization/torchtpu_kernels.py`; (3) added `"torchtpu"` backend
support to `causal_loss_provider_specs` in
`src/trainlm/optimization/loss_providers.py`; and (4) exported all new APIs in
`src/trainlm/optimization/__init__.py`. Added CPU unit tests in
`tests/optimization/test_torchtpu_kernels.py`. Hosted CI and Colab TPU v5e-1
validation remain pending.

**Tier 1 — Whole-step compile, DeferAndFuse, and foreach grad scaling (2026-11-22):**
on branch `perf/39-tier1-whole-step-compile-and-defer-fuse` (branched from
merged `main` `9cd249f`): (1) `TorchTPURuntime.compile_model` and
`compile_training_step` (`src/trainlm/runtime/torchtpu.py`) compile with
`backend="tpu", dynamic=False` (falling back to 1-arg `torch.compile` for
test doubles); (2) `TorchTPURuntime.on_train_begin`/`on_train_end` enable and
restore `torch.tpu.EagerMode.DEFER_AND_FUSE` when `compile_enabled=False`;
(3) `TorchRuntime.scale_gradients` (`src/trainlm/runtime/runtime.py`) uses
`torch._foreach_mul_` for scalar gradient scaling; and (4) `Trainer._train_step`
(`src/trainlm/training/trainer.py`) adds `_resolve_single_step_fn` to execute
single-microbatch, single-device host-prepared steps (`zero_grad -> forward ->
loss -> backward -> scale -> clip -> optimizer_step`) inside
`runtime.compile_training_step` (unwrapping `_orig_mod` inside the outer
compiled step to avoid nested Dynamo breaks). Added CPU tests in
`tests/runtime/test_torchtpu_runtime.py` and `tests/training/test_trainer.py`.
Hosted CI and Colab TPU v5e-1 MFU rerun remain pending.

**TorchTPU compile, BF16 chunked-loss, and WSD fixes (2026-11-22):** owner-run
Colab `TPU v5e-1` output on `TrainLM_v5e1_MFU_Benchmark.ipynb` (`65de4f1`,
`torch==2.14.1+cpu`, `torch-tpu==0.2.0`, `libtpu==0.0.50`, `transformers==5.22.1`)
recorded `wait=0.1%`, `SmolLM2-135M` eager `13.68%` non-emb MFU (`145.9ms` CPU
profiler op dispatch), `SmolLM2-135M` compiled failure (`input_ids` dropped by
`ForwardBatchDispatcher` on `OptimizedModule`), `SmolLM2-360M` `15.04%` MFU,
and `Qwen2.5-0.5B` `9.26%` MFU (both bypassing `torch.compile` via
`LinearCausalLMTrainingView` and hitting FP32 `F.linear` in `chunked_loss.py`).
PR A (`fix/38-torchtpu-compile-and-bf16-chunked-loss`) fixes: (1) `_unwrap_model`
in `src/trainlm/model/dispatch.py` unwrapping `_orig_mod` and DDP `.module`;
(2) `CausalLMTask._resolve_compiled_hidden_fn` + `LinearCausalLMTrainingView`
`hidden_state_fn` so `chunked_linear` compiles the backbone when `model` is
compiled; (3) `chunked_loss._chunk_terms` keeping `F.linear` in `bf16`/`fp16`
on `device.type in {"xla", "tpu"}`; and (4) `TrainLMTrainer._scheduler_config`
populating `horizon_tokens` and fractions for `wsd`. Added CPU tests in
`tests/model/test_forward_dispatch.py`, `tests/tasks/test_chunked_loss.py`,
`tests/tasks/test_training_view.py`, and `tests/training/test_scheduler.py`.
Local VM lacks `torch`/`transformers`, so hosted CI and Colab v5e-1 rerun
remain pending.

**Dedicated v5e-1 LLM MFU benchmark notebook (2026-11-22):** added
`notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` (registered in
`notebooks/README.md` and covered by
`tests/contracts/test_v5e1_mfu_benchmark_notebook.py`) for focused LLM training
and MFU bottleneck measurement across `SmolLM2-135M` (eager + `torch_compile`),
`SmolLM2-360M`, and `Qwen2.5-0.5B` (`chunked_linear`) without running the full
T1/HF-matrix validation suite first. PR #158 merged at `2aef748`; owner v5e-1
run completed (see above).

**Colab v5e-1 full validation notebook (2026-11-22):** added
`notebooks/TrainLM_Colab_v5e1_Full_Validation.ipynb` (registered in
`notebooks/README.md` and guarded by
`tests/contracts/test_colab_v5e1_full_validation_notebook.py`). On Colab
`TPU v5e` (`torch==2.14.1+cpu`, `torch-tpu==0.2.0`, `libtpu==0.0.50`,
`transformers==5.22.1`, source `a091ce4`), the owner ran the suite and passed 15
checks: T1 preflight/doctor/eager/compile/2-attempt lifecycle, 4-case GPT-2 and
Llama HF matrices, `trainlm pretrain`/`finetune` CLI (`bf16` with measured
`TPU v5e` MFU), `bundle_pretraining_artifacts(..., include_resume_state=True)`
VM-replacement recovery + budget extension, all four `run_finetuning` checks
(including `streaming=True` cursor resume), and `PackedBinDataset` epoch +
`chunked_linear` loss. `pretrain_options_bf16` failed with
`ValueError: WSD requires horizon_tokens.` because
`TrainLMTrainer._make_scheduler` does not populate `horizon_tokens` for
`lr_scheduler_type="wsd"` (to be fixed in a follow-up PR after #157). Updated
the notebook to use `cosine` in `pretrain_options` and added Section 8
(`RUN_MFU_BASELINE`) to measure cold vs. steady-state MFU, HBM, and
`torch.profiler` CPU bottlenecks across `SmolLM2-135M` (eager +
`torch_compile`), `SmolLM2-360M`, and `Qwen2.5-0.5B` (`chunked_linear`).
Contract tests pass on CPU; the MFU baseline run on v5e-1 remains pending.

**Measured training performance (2026-11-22):** the shared trainer now
measures synchronized wall-clock windows at logging boundaries, accumulating
actual supervised tokens, dataloader wait time, and throughput. Its performance
summary computes standard dense causal-LM MFU only when model geometry is
available and the exact single-device native TPU v5e BF16 peak is applicable.
The peak is 197 TFLOPs/chip from the linked Google Cloud specification. MFU
uses a model FLOPs formula with measured tokens/second; it is not a hardware
counter. Detailed kernel profiling and live v5e-1 validation are still pending.

**PR #156 CI follow-up (2026-11-22):** hosted CI exposed stale notebook
contracts after the scratch notebook was simplified, plus two old iterable
resume tests that expected exact replay without a stable source identity or a
saved state cursor. The notebook now exposes both fresh-run limits as named
settings and allows the artifact-download cell to run with report-only results.
The notebook also retains both exact-resume and budget-extension choices. The
regression tests now require unverifiable iterable readers to fail before
model or dataset state changes, while checkpoint fixtures use a source that
meets the checkpoint contract. The notebook now states the smoke-run quality
limit, checkpoint-recovery use and single-device TorchTPU scope. The cloud
workspace has no pytest module, so hosted CI is the validation gate.

**Pinned Hub streaming fine-tuning (2026-11-22):**
`TrainLMFineTuningConfig(streaming=True)` resolves the Hub dataset revision
before opening raw-text train/validation streams. The resume identity covers
the immutable source revision, splits, text transform, tokenizer commit and
vocabulary mapping, and sequence length; `restore_finetuning_config()` retains
that identity. Training requires finite `max_steps`, bounded evaluation,
zero workers and step-based schedules. Caller-created iterables remain
supported with an explicit identity or stable fingerprints. Tokenized stream
inputs and epoch budgets remain unsupported. Focused CPU suites pass (84
tests), including exact stateful iterable resume parity and a mocked Hub
loader/restore contract. No live Hub download or TPU run was performed.

**HF workflow implementation follow-up (2026-11-22):** the current local
implementation extends HF-03/06/07/08. Fine-tuning resume restores the
resolved immutable Hub dataset revision and rejects a changed provided-HF-
Dataset split fingerprint; fine-tuning local inputs retain their saved SHA256
check. `bundle_pretraining_artifacts(..., include_resume_state=True)` can
package generated checkpoints, prepared shards/tokenizer and reports for
recovery. The option is explicit because the archive may be large and can
contain private prepared corpus content; original external sources must remain
available. Provided pretraining Dataset objects may record a caller-declared
Hub source/revision with their stable fingerprints; TrainLM records the
declaration but cannot prove the object's origin. The scratch/CPT notebook
now selects either raw Hub text or actual tokenized HF Dataset splits, reloads
the same revision on resume, and exposes
optional private-by-default Hub publishing. The HF support matrix records
device/package profile, dtype/compile mode, evidence and next owner-run checks.
The public trainer now gates iterable checkpoint/resume before training on
zero workers, a state cursor, and a stable source identity or an explicit
`validate_state_dict()` source/cursor check; it compares available identity
before applying saved model/optimizer state. `run_finetuning` now uses this
contract for raw-text iterable sources; `run_pretraining` does not yet expose
the same cursor interface. No TPU execution, replacement-VM resume or
authenticated Hub upload has been run. HF-03/06/07 remain partial and HF-08
evidence gates remain open; arbitrary streams without these guarantees remain
unsupported for exact resume.

**Preview an HF pretraining run.** The [scratch/CPT notebook](../notebooks/TrainLM_Native_TorchTPU_From_Scratch.ipynb) calls `config.training_plan(inspect_model=True)` to show the architecture, parameter count and equivalent FP32 parameter bytes before training. It uses the HF configuration and a PyTorch meta model. The normal plan stays offline. When training a new BPE tokenizer, the estimate assumes the requested vocabulary capacity. Activations, optimizer state and allocator overhead require separate memory measurements.

**Check pretokenized input.** Corpus producers can record `trainlm.tokenizer_vocab_sha256(tokenizer)` alongside their token rows. Pass that digest as `expected_tokenizer_vocab_sha256` in scratch, CPT or fine-tuning configs to reject a different token-to-ID mapping before training. The comparison includes added vocabulary entries. Its scope is vocabulary identity; formatting, token boundaries and label alignment are separate contracts. The check is optional for existing corpora.



**Single-device HF acceptance.** PR #145 merged at `638c6643af0a6db19b491622805b74db19fcb09f`. The [HF support matrix](HF_SUPPORT_MATRIX.md) records four live Hub CPU runs covering random weights and CPT with raw reviews and tokenized JSONL. The v5e-1 validation notebook runs the same acceptance checks on native TorchTPU. Hardware results remain outstanding.


Four CPU end-to-end cases exercise random initialization and CPT on raw text and token IDs from a fixture stream, followed by Transformers generation. A single-pass token budget also checks the actual supervised targets remaining after masking.

The [HF workflow support matrix](HF_SUPPORT_MATRIX.md) links the scratch, CPT and tokenized corpus recipes to CPU and TPU evidence.

**Finite packed training (HF-06).** The public trainer counts epochs for a zero-worker PackedBinDataset. The v5e-1 notebook uses epoch budgets and checks the checkpoint format written by the selected backend. CPU coverage exercises two epochs and continuation from the first checkpoint. Hardware validation is pending. Scratch and CPT can stream token rows from a pinned Hub split or paired JSON/Parquet files, and repeat finite prepared data with `repeat_train_data=True`. The CPU CPT regression preserves tokenizer provenance, reaches the budget across passes, and generates from the export. Streamed Hub slices are applied to the named split using offsets or published split sizes. A CPU run resumed from the first checkpoint directory after moving the full run and increasing its token budget. Use `restore_pretraining_report(..., restored_output_dir=...)` for a changed mount path.

> **Document status:** This file preserves detailed implementation history.
> For the live project state and sequence, use [the docs guide](README.md),
> [the handoff](HANDOFF.md), and [T0–T11](TORCHTPU_REBASELINE.md). The
> numbered M0–M14 notes below record the prior PyTorch/XLA implementation;
> they are not native TorchTPU milestones or certification.

## Current project snapshot

**Owner priority reset (2026-11-17):** the active product backlog is
[HF user workflows](HF_USER_WORKFLOWS.md). PR #143 rebase-merged on
2026-11-19; verified `origin/main` is
`7138cc04b26a0eab48e12fc86c6787cb38741e5d`. HF-01 through HF-03 are merged
through PR #140, HF-05 through PR #141, and HF-04 lifecycle plans through
PR #142. PR #143 adds epoch evaluation/checkpointing to the legacy XLA
coordinator, with 140 focused CPU tests and no TPU run. Live Hub upload
remains unverified:
the connector can create and inspect repositories but does not expose file
upload, and remote HF Jobs returned 402. HF-02 connects scratch/CPT to the
existing HF provider: load
a Hub/local config, choose random or pretrained initialization, reuse the
matching HF tokenizer by default or select one independently, and retain
corpus-trained BPE as an explicit random-init option. Tokenizer mapping and
resolved source identity participate in prepared-data and checkpoint identity.
The packed path accepts uint32 token IDs and validates pretrained embedding
bounds and known context limits without resizing or remapping.

HF-03 is merged through PR #140. It adds dataset
config names, friendly Hub revisions that resolve to immutable commits, and
non-overlapping split slices to the streamed raw-text scratch path. The
resolved source enters the data fingerprint and resume configuration. Scratch
pretraining now also accepts raw-text Hugging Face `Dataset` train/evaluation
objects with stable dataset fingerprints; those fingerprints protect its
preparation cache, appear in reports, and are required again when resuming.
For pretrained fine-tuning, the same branch accepts supplied HF Dataset splits
with already-tokenized causal-LM columns, validates them, preserves labels and
masks, checks known embedding bounds, and pads ragged rows. Direct tokenized
Dataset input to scratch/CPT preserves caller-aligned labels and loss masks in
checksummed packed sidecars; it derives labels from `input_ids` when labels are
absent. EOS is added when needed and the task applies one internal shift. The
configured HF tokenizer source and mapping are recorded with the dataset
fingerprints; token-to-tokenizer compatibility is still unverified and remains
the user's responsibility. Scratch/CPT raw-text inputs also accept a
`formatting_func(row) -> str` for multi-column data when the config supplies a
stable `text_formatter_name`; this name enters cache and checkpoint identity,
and callers pass the same function again on resume. Arbitrary local structured
files now support CSV, JSON/JSONL, and Parquet alongside text, with parser
selection inferred from paired file extensions or selected explicitly. A
structured source can select one `text_field` or use the named row formatter;
its parser and source hashes are recorded in preparation cache identity and
the run report. More local formats and unified cross-workflow source identity
remain incomplete. PR #140 passed both hosted CPU profiles on commit
`0200e0f19069611b95bc2daebabfe57f26837e3a`; no live-Hub or TPU execution was
performed for that PR.

The merged HF-05 implementation exposes explicit, private-by-default
`push_to_hub()` methods on successful pretraining and fine-tuning results. The
allowlisted upload includes model/tokenizer files
and a model card, while excluding reports, corpora, checkpoints and unsupported
custom remote code. Existing repository visibility must match the requested
setting. The result includes the Hub commit SHA and URLs. Focused mocked CPU
tests pass; a live Hub round trip remains unverified. PR #141's first hosted
run caught a stale exact `__all__` allowlist in the installed-wheel smoke
test; `HubPublishResult` is now included. Seven focused tests pass locally and
a locally built wheel imports the public symbol. The full wheel contract
requires hosted CI because local build isolation cannot fetch its build
dependency. The corrected `core-minimum` and `core-current` hosted profiles
both passed on `bf53959c8fcb3a0aa9ebf10566816e473f6338e6` before PR #141's
rebase merge.

The merged branch `feat/23-tpu-epoch-eval-save` continued HF-04 with
offline `training_plan()` methods for pretraining and fine-tuning. The
pretraining plan estimates supervised-token steps; the fine-tuning plan
resolves epoch batches only when the caller supplies an already-loaded finite
dataset. Both plans expose optimizer settings, precision, logging,
checkpoint/evaluation cadence and best-model behavior. The scratch plan labels
its derived default cadence as an estimate. Its lifecycle preview separates
fresh scratch/CPT, exact resume and the restricted larger-token-budget
extension; the preview does not inspect checkpoint files. Neither plan loads
external resources. `TrainLMPretrainingConfig.continued_pretraining(...)`
provides an explicit CPT constructor without loading weights until run time.
Fine-tuning plans report all configured stopping limits. The legacy XLA
coordinator implements step and exact global supervised-token stopping, plus
finite packed-data epoch budgets resolved from each rank's partition. Epoch
boundaries flush partial gradient accumulation. The established first-epoch
order is preserved for checkpoint compatibility; later epochs deterministically
reshuffle shards and batches from the seed, including after checkpoint resume.
The XLA coordinator now schedules evaluation and checkpoint saving at dataset
epoch boundaries and flushes partial accumulation before each action. The new
Colab notebook `notebooks/TrainLM_TPU_Epoch_Eval_Save_V5e1.ipynb` exercises the
CPU contracts, combined and independent evaluation/checkpoint schedules, and
resume from the first epoch checkpoint using a local tiny model and packed
data. It prefers native TorchTPU when available and can select the legacy
PyTorch/XLA path; its report labels which backend ran. It requires a Colab
frontend connected to the owner's v5e-1 Cloud TPU VM. Codex has not run that
hardware check. Token-step estimates assume one device and dense targets.
Exact parameter count, memory, wall time, and final runtime selection remain
unresolved. The focused coordinator, worker CLI, fine-tuning, lifecycle,
roadmap, trainer, and notebook-contract suites pass (140 tests, CPU-only).
Trainer regressions verify that epoch boundaries flush partial accumulation,
evaluation precedes saving, and evaluation-only/checkpoint-only schedules stay
independent. No TPU execution was performed.
The current from-scratch notebook exposes random-init versus pretrained CPT
and exact resume versus budget extension, printing each no-download plan before
the training call. It remains a single-device TorchTPU recipe; no new TPU
execution was performed for the notebook update.

**HF-05 publishing implementation (2026-11-19):** completed
`TrainLMPretrainingResult` and `TrainLMFineTuningResult` now expose an explicit
`push_to_hub(repo_id)` method. New repositories default to private; existing
repositories must match the caller's visibility setting and are never changed
implicitly. The upload allowlist contains model weights, model/tokenizer
configuration and vocabulary assets, plus a generated model card; existing
README files are preserved. Run reports, corpora, checkpoints, credentials,
dataset identifiers, and unsupported custom remote model code are excluded.
The model card records the workflow and safe model-source details; users can
add dataset provenance after reviewing disclosure and licensing. The return value
contains the repository URL, full Hub commit SHA, commit URL, and visibility.
Authentication uses Hugging Face's standard login or `HF_TOKEN`. CPU tests
cover the upload contract; no live Hub upload or TPU execution was performed.

**HF-03 CI follow-up (2026-11-18):** GitHub Actions for commit
`0b765601fea2ea3416415b23af9c73970bf53d5f` passed both `core-minimum` and
`core-current`. The earlier failures were three legacy smoke-contract tests:
one still rejected friendly revisions, one expected older split-error wording,
and one expected the notebook's former literal token-budget setting. No TPU run
was performed. CI for the subsequent token-input commit
`e4e1c9f621148a76cf10efb6d00ceb5769d4e5ce` also passed both core profiles.

**Packed-manifest schema follow-up (2026-11-18):** both PR #140 CI profiles
then failed the packed-manifest JSON Schema contract after HF-03 added optional
`target_ids` and `loss_mask` sidecars. The schema had not been updated and
rejected both the serialized `null` values used by legacy manifests and the
new sidecar objects. The schema now accepts either null or a typed, checksummed
sidecar object while keeping the fields optional for older manifests. The
legacy/supervised schema regression tests pass (9 tests), and the affected CPU
suite passes 82 tests plus 14 subtests. Both hosted core profiles subsequently
passed on `c4822048162d84b01348ebdd2c61bf9770070357`. No TPU or live Hub
execution was performed.

**HF-03 multi-column text formatting (2026-11-18):** `run_pretraining` and
`TrainLMTrainer.from_scratch` now accept the same row-level `formatting_func`
pattern as fine-tuning for raw datasets with custom column layouts. Callers
set `text_formatter_name` in the config and pass the matching callable; its
name changes preparation-cache and checkpoint-resume identity and is recorded
in the run report and generated resume example. When TrainLM trains a corpus
tokenizer, the formatter supplies its training text; it also supplies the
training/evaluation rows that are packed. The affected CPU suite passes 99
tests plus 14 subtests; both hosted core profiles pass on
`594ec2d75bd8c721847f6350be611642a5debe4d`. No TPU or live Hub run was
performed.

**HF-03 local structured data (2026-11-18):** local raw scratch/CPT sources
now accept CSV, JSON/JSONL, and Parquet files through Hugging Face Datasets,
alongside the existing text-file path. Train and validation formats must
match; users can select a structured column with `text_field` or provide the
versioned row formatter. Parser selection and file hashes enter the prepared
data cache, while the run report records each file and effective parser.
Focused CPU tests pass; no live Hub or TPU execution was performed.

**HF-03 checkpoint compatibility follow-up (2026-11-18):** the new
`local_data_format="auto"` convenience is omitted from the scratch run
fingerprint when left at its default. This preserves equality with manifests
written before the field existed; explicit parser choices remain fingerprinted.
The local text-source regression checks the legacy manifest shape and accepts
it during checkpoint preflight. CPU tests only; no TPU execution was performed.

**Fine-tuning quickstart preprocessing scope (2026-11-18):** the short CPU/GPU
fine-tuning example and notebook now load bounded TinyStories train and
validation slices (1,000 and 100 rows) before tokenization, rather than mapping
the full Hub split for a three-step smoke run. Scheduled evaluation and saving
are disabled in the smoke config; the public workflow still performs its one
final evaluation. Larger runs should deliberately widen or remove the split
slices. This is a user-example improvement; no runtime behavior changed.

**Fine-tuning Hub split and cached-token validation (2026-11-18):** split
selectors accept Hugging Face Datasets slice expressions such as
`train[:1000]`. For `data_format="tokens"`, the mapped train and validation
datasets are scanned in bounded batches after `.map()` so structural and
embedding-bound validation still runs when Datasets reuses cached map output.
The report's maximum token ID now comes from that scan. This adds one pass over
already-prepared token rows; no live Hub or accelerator run was performed.

**Causal target masking for left padding (2026-11-18):** next-token supervision
now requires both the target position and its preceding input position to be
unmasked. The first real token in a left-padded sequence is therefore ignored
because no preceding real token exists. The same ignored target is reflected
in the full labels passed to models with model-owned causal loss, keeping that
path aligned with TrainLM's loss implementation.

**Masked scratch token budgets (2026-11-18):** packed pretraining now counts
actual supervised targets across its train partition when labels or loss-mask
sidecars exist. It uses the observed supervised-token density to derive the
optimizer-step/scheduler horizon; runtime stopping still uses the live exact
supervised-token counter and can overshoot the requested target by the final
microbatch. The derived rate is checkpointed so budget extension uses the same
data-aware horizon. Unmasked text runs keep their existing horizon and legacy
checkpoint identity.

**Fresh-process export inference (2026-11-18):** the scratch export regression
now starts an isolated Python interpreter, loads both `AutoTokenizer` and
`AutoModelForCausalLM` from the saved directory, and generates a continuation.
The scratch notebook uses the same separate-process path, and
`examples/infer_local_export.py` shows ordinary Transformers inference after a
training process exits. This is a small CPU round-trip only; it does not certify
TorchTPU export or other inference engines.

The merged `main` branch exposes two task-focused, Hugging Face-style entry
points: `run_pretraining(TrainLMPretrainingConfig(...))` for random-weight
pretraining from pinned text, and
`run_finetuning(TrainLMFineTuningConfig(...))` for a pretrained causal LM.
They own data preparation, the training lifecycle, evaluation, export, and run
summaries. The lower-level `TrainLMTrainer` API remains available for custom
workflows.

The quick-start notebooks and runnable Python examples stay intentionally
small: setup, a few values to edit, one public API call, and the saved result.
Advanced schedules, checkpoint recovery, custom formatting, and larger run
settings live in the task guides. The from-scratch notebook explicitly selects
the experimental native TorchTPU path; its 10,000-token default is a workflow
smoke test. Fine-tuning examples target CPU or CUDA. Neither notebook is a
TPU certification, quality benchmark, or convergence claim.
The scratch notebook's final cell reloads the local export with Transformers
and generates a short CPU preview. This demonstrates the Hugging Face export
path; the default smoke budget does not imply useful output or model quality.

**Merged scratch-workflow update (PR #112, 2026-11-16):** from-scratch
configuration supports local UTF-8 train/validation files or the pinned Hub
source. The notebook names its random GPT-2 architecture and opens in Colab or
Kaggle. The scratch API supports `constant`, `linear`, `cosine`, and `wsd`
schedules plus configurable warmup; reports include requested and effective
values. Budget extension remains limited to cosine with automatic warmup.
Both hosted CPU suites passed for PR #112; it did not include TPU training.

**Merged runtime update (PR #113, 2026-11-16):** the owner’s Colab TPU run
reached the first scheduled checkpoint, then failed because the native runtime
looked for `torch.accelerator.get_rng_state()`. TorchTPU’s current API exposes
capture at `torch.accelerator.random.get_rng_state()` and restoration at
`torch.tpu.set_rng_state()`. The runtime adapter now resolves those APIs while
retaining compatibility fallbacks. Owner-run checkpoint and resume validation
is still required; this code change alone does not certify TPU checkpointing.
The adapter is in `src/trainlm/runtime/torchtpu.py`; existing runtime contract
coverage is in `tests/runtime/test_torchtpu_runtime.py`.

**Merged pretraining preflight error detail (PR #121, 2026-11-17):** when
package metadata blocks a run, `TrainLMPretrainingError` includes the unmet
package name, required version, installed version or missing status, and the
full report path. This keeps notebook and script output actionable while
preserving the detailed JSON report. Both GitHub CPU dependency profiles
passed. No TPU run was available when PR #121 merged; the later owner-run
package preflight and training result are recorded below.

**Owner-run native pretraining and resume (2026-11-17):** the owner reports
that the current Colab workflow completed `run_pretraining()` on a TPU
previously identified as v5e-1. The fresh run completed 79 optimizer steps,
processed 10,033 tokens against a 10,000-token target, reported
`eval_loss=9.2373714447`, and exported an 8,325,120-parameter
`GPT2LMHeadModel`. Setup reported `torch-tpu==0.2.0` and `libtpu==0.0.50`;
the read-only package preflight passed. In the same live runtime, the owner
restored `checkpoint-79` and continued from step 80 to step 95, reaching
12,065 tokens against the extended 12,000-token budget with
`eval_loss=9.2430801392`. After restarting the notebook session, the owner
again restored `checkpoint-79` and completed the same continuation. Both runs
wrote separate resume reports and exports. The captured source revision is
`9593ff67f7afb744907c252813349e7a737e74fb`; runtime packages were Python
3.13.18, torch 2.14.1+cpu, Transformers 5.22.1, TorchTPU 0.2.0, libtpu 0.0.50,
datasets 4.8.5 and tokenizers 0.23.3. Discovery reported one visible device,
`TPU v5e`, world size 1, rank 0 and fp32. Property status is
`available_unverified`; the property query did not allocate the device, and
topology/HBM remain null. This verifies one eager fresh run and checkpoint
restore after a Python session restart while the saved files and packages were
available. It does not verify recovery after VM replacement, exact
uninterrupted-trajectory parity, model quality, performance, explicit compile,
repeated lifecycle, or multi-device execution. TorchTPU warned that its RNG
restore API is experimental, but the restore completed.

**Progress-output follow-up:** the owner run showed `show_progress=True`
printing callback events whose loss was not yet materialized, including
duplicate step numbers. The callback now skips loss-less events and emits no
more than one snapshot per optimizer step. This only changes console output;
it does not change metrics, training cadence, or checkpoint behavior. PR #130
rebase-merged at verified `main` SHA
`5f1ecd1bff5d2615a54b1007d43f5c0efabb0890`, with both CPU dependency profiles
passing. The owner has not rerun the notebook against this change, so it adds
no TPU evidence.

The notebook reads the installed Git commit from pip's `direct_url.json`,
passes it into each report, and prints source, package and accelerator fields
as JSON. These captured fields tie the owner run to its installed code; they
do not add evidence beyond the reported execution.

The from-scratch notebook separates a fresh-run cell from an opt-in resume
cell. The fresh run uses `FRESH_MAX_TOKENS=10_000` and a new default
`RUN_DIR`; `FRESH_MAX_TRAIN_EXAMPLES` exposes the input-data cap for runs that
need more text, while `FRESH_MAX_TOKENS` maps to the config's `max_tokens`
target. After it succeeds, set `RUN_RESUME=True` in the resume cell and
run only that cell. It defines its own `RUN_DIR`, so it can also be run after a
Python kernel/process restart without rerunning setup or fresh training, as
long as the same VM, installed package versions, and full run directory remain
available. It validates `report.json` with `restore_pretraining_report`,
restores the saved config/checkpoint and increases its recorded token target
by 2,000 using the supported cosine budget-extension path. It writes a
separate resume report and model export, preserving the
original baseline artifacts. If the VM was replaced, the full run directory
and compatible packages must be restored first. The notebook's artifact cell
bundles the latest run report/export. The owner has completed this resume path
on v5e-1 after restarting the Python session with its files retained; recovery
after replacing the VM remains unverified.
The fresh-run cell offers a `MODEL_SIZE` choice: `tiny` uses 4 layers, width
256 and 4 heads (about 8.3M parameters with the default vocabulary); `small`
uses 6 layers, width 384 and 6 heads. Both configure random GPT-2 weights.
The `tiny` 10,000-token default is unchanged, and the larger preset has no
TPU-fit or model-quality claim. The public Python API continues to expose the
individual architecture dimensions. `TRAINING_PROFILE="longer"` sets a
1,000,000-token target, a 20,000-example preparation cap, and 100-step logging;
the default remains the 10,000-token `smoke` profile. Resume increases the
saved token target by 20%, with a 2,000-token minimum. These settings provide a
longer exploratory run, not a convergence or quality result.
Notebook JSON and Python syntax were checked locally; hosted CI review also
caught and drove fixes for the existing notebook size contracts.

**Current public API update:** the from-scratch config accepts a
Transformers-style `warmup_ratio` from 0 to 1, rounded up to a whole optimizer
step. It is mutually exclusive with `warmup_steps`; leaving both unset
preserves the existing automatic default. The run report records requested
and effective warmup settings. Optional `save_steps` and `eval_steps` provide
independent checkpoint and evaluation cadence controls while preserving the
automatic cadence when unset. Best-checkpoint selection uses the lowest
`eval_loss`; optional early stopping records whether it ended the run before
the token budget. The result exposes the selected checkpoint details. Native
TPU validation remains outstanding.

The scratch and shared training arguments now expose AdamW `betas` and `eps`,
plus `max_grad_norm` for gradient clipping (`0` disables clipping). Requested
and effective values are included in the run report and checkpoint identity;
default scratch fingerprints remain compatible. The internal legacy TPU
coordinator also forwards the clipping value. After beta-list normalization
for JSON report recovery, both hosted CPU suites passed with 988 tests and 41
subtests each under the core-current and core-minimum dependency constraints.
The owner-run fresh training and same-runtime plus post-session-restart resume
exercise these settings on one small eager TPU run; they do not establish
broader TPU support.

### Implementation history

**HF-01 complete implementation:** fine-tuning now resolves the model using
`model_name_or_path` and `model_revision`, and independently resolves an
optional `tokenizer_name_or_path` and `tokenizer_revision`. If no separate
tokenizer is configured, it still loads the model's tokenizer and pins both
loads to the same immutable commit when available. Distinct repositories or
explicitly distinct revision contracts are not compared by SHA. Supplied
tokenizer objects remain supported; when their provenance is unavailable,
the report leaves it unknown instead of using their commit to select model
weights. Before training, the report records token-ID/embedding and known
context-length checks; incompatible IDs or a sequence longer than a known
static context limit fail early. Token semantic compatibility is explicitly
`not_verified_by_trainlm` and remains the user's responsibility. Regression
coverage passes under the established CPU environment. Resume now pins
resolved model/tokenizer commits instead of movable branch names, requires a
source-less tokenizer object again, and checks that object's recorded commit
when available. This does not verify arbitrary dataset-stream identity or
provide TPU/live-Hub validation.

**HF-02 complete (PR #139):** TrainLMPretrainingConfig accepts HF
model/tokenizer IDs or local paths, separate revisions, `model_initialization`
(`random` or `pretrained`), and `tokenizer_mode="train_bpe"`. With a model
source, random mode uses the Hub/local `PretrainedConfig` as architecture input
and calls `from_config`; it does not load checkpoint weights. Pretrained mode
uses the selected causal-LM checkpoint, keeps its embedding matrix unchanged,
and defaults to the tokenizer from the same model snapshot. The shared provider
pins model weights to the resolved config commit, and the workflow rejects
same-source model/tokenizer snapshot mismatches when both commits are known.
Tokenizer source revisions and tokenizer mappings are fingerprinted for
prepared data and run identity. Tokenizer vocabulary capacity uses the
highest actual ID, not only the number of entries. The legacy no-source BPE
path remains the default and keeps its earlier run fingerprint shape. Focused
offline CPU coverage passed for random-init, CPT, incompatible token IDs,
tokenizer cache reuse and a uint32 round-trip above 65,535; live Hub and TPU
validation remain owner-run.

**HF-03 implementation in progress:** `TrainLMPretrainingConfig` accepts
`dataset_config_name`, friendly dataset revisions, and simple named or sliced
Hub splits. Mutable refs are resolved through `HfApi.dataset_info` before
loading; both streamed splits use the resulting SHA. Train/evaluation slices
from one underlying split must be disjoint. The resolved commit is part of the
preparation cache identity, the saved run configuration, and generated resume
settings, so a resumed branch selection stays pinned to the original data.
`run_pretraining` and `TrainLMTrainer.from_scratch` also accept raw-text HF
`Dataset` objects when configured with `dataset_source="provided"`; the API
records each split's fingerprint and row count and refuses cache reuse when
those identities differ. Resume requires the caller to reload the same splits
and provide them again. Local paired text files and the existing text-column
tokenizer path still work.
For pretrained fine-tuning, `TrainLMFineTuningConfig.data_format="tokens"`
accepts supplied HF Dataset splits with `input_ids` and optional labels/masks;
the default collator pads variable-length rows without retokenizing or shifting
labels twice. Its report records source Dataset fingerprints and maximum token
ID, and resume restores the selected data format. Scratch/CPT now accepts
provided tokenized Dataset splits using `data_format="tokens"`, requires a
model or tokenizer source, strips masked padding, and appends EOS only when a
row does not already end with it. It preserves optional caller labels and loss
masks in checksummed sidecars, derives labels from `input_ids` when labels are
absent, and applies one next-token shift. Special-token masks, positional IDs,
and token-type IDs remain unsupported. The tokenizer source and mapping hash
are fingerprinted and recorded, but whether it produced the IDs remains
unverified by TrainLM. The previous token-input slice passed 54 tests plus 14
subtests and both hosted CI profiles. This follow-up passes 78 focused CPU
tests plus 14 subtests; hosted CI is pending. Arbitrary local data files and
unified cross-workflow source/resume identity remain open. No live-Hub or TPU
execution was performed.

The entries below preserve the API and validation history. Branch names,
intermediate notebook controls, and test counts in those entries describe past
iterations, not the current notebook interface or live branch state.
The fine-tuning summary and failure-report follow-up passes 17 focused API,
model-provider, notebook, and roadmap tests.
`notebooks/TrainLM_Text_Fine_Tuning.ipynb` presents the API in short, copyable
cells with a three-step smoke default and a local model bundle. It installs
TrainLM without reinstalling Torch. The current notebook source is merged
`main`; the earlier feature-branch bootstrap note is obsolete.
The notebook also exposes `SAVE_STEPS` and `RESUME_CHECKPOINT`;
`"latest"` resumes the newest saved checkpoint under the same output directory.
Its instructions require retaining that directory, keeping run settings, and
increasing `MAX_STEPS`; persistent storage is needed across runtime resets.
The API saves the final successful step when a periodic cadence is configured.
The focused CPU/API, checkpoint lifecycle, notebook, and roadmap suite for
this follow-up passed 64 tests under Python 3.12.14, torch 2.9.0+cpu, and
Transformers 5.20.2. No Hub or TPU training was run.
The public `restore_finetuning_config(summary_path, max_steps=...)` helper now
reconstructs a fine-tuning config from the validated run summary, reanchors
`output_dir` to that summary's location, and requires the new step target to
exceed the last recorded training step. The notebook invokes it when resuming
with `RESUME_CHECKPOINT="latest"`, restoring the other settings
automatically.
Its API, checkpoint lifecycle, notebook, roadmap, and installed-wheel checks
pass 66 tests under Python 3.12.14, torch 2.9.0+cpu, and Transformers 5.20.2.
The wheel test used command-scoped network permission to resolve its build
dependency; no runtime packages were changed. No Hub or TPU training was run.
The notebook now reports a missing or incompatible resume summary with a
specific recovery action. If restore fails, its training and artifact-download
cells skip, so a prior successful export cannot be mistaken for the new run.
The 10 notebook and roadmap contract tests pass under Python 3.12.14; no
accelerator training was run for this guard.
The resume config helper checks for a published checkpoint in the summary
folder before returning. Missing checkpoints now produce a clear error during
notebook setup, before model or dataset loading; the notebook skips training
and bundling until the run directory is restored or the user starts a new run.
The updated API, checkpoint lifecycle, notebook, roadmap, and installed-wheel
suite passes 66 tests under Python 3.12.14, torch 2.9.0+cpu, and Transformers
5.20.2, including coverage for a missing checkpoint. No Hub or TPU run was
performed.
Resume setup now checks the local Torch checkpoint archive metadata without
unpickling saved data; native TPU resumes require a committed manifest and
present shard set. A missing or malformed checkpoint is reported before the
fine-tuning notebook loads the dataset or model. Tensor-shape and training-state
compatibility remain part of trainer restore after model construction. The
focused API, notebook, roadmap, and installed-wheel suite passes 66 tests, and
the CPU/Gloo checkpoint-worker suite passes 20 tests with command-scoped local
socket permission. Accelerator and real Hub execution remain unverified.
The high-level fine-tuning helper also accepts paired, preloaded Hugging Face
`Dataset` splits, an optional caller tokenizer, a row-to-text `formatting_func`,
and a custom collator. With a custom collator, original columns remain
available for label construction. The report records whether splits came from
the Hub loader or the caller and the formatter's name; callers must resupply
runtime objects and callback code when resuming. The API suite covers both
input paths; no live Hub or TPU run was performed.
Caller-supplied splits can now omit `dataset_id` and `dataset_revision`, which
removes the need for placeholder Hub provenance for local or transformed data.
The Hub-loading path still requires an immutable source revision. CPU/API
coverage verifies both direct-data metadata omission and pinned Hub validation:
15 fine-tuning API, roadmap, and notebook-contract tests passed under Python
3.12.14, torch 2.9.0+cpu, and pytest 9.1.1. No live Hub or TPU run was
performed.
The shared training arguments now also accept `num_train_epochs` with
`max_steps=None` for finite map-style, single-device training. TrainLM resolves
the budget using per-device batch size, stops on epoch boundaries, and flushes a
partial final accumulation group. Checkpoint replay continues from the
microbatch cursor. Streaming data, distributed runtimes, and the legacy XLA
coordinator are explicitly unsupported for epoch budgets; TPU hardware
validation remains owner-run. The latest focused suite across API lifecycle,
fine-tuning, config, engine, roadmap, and notebook contracts passed 116 tests
under Python 3.12.14, torch 2.9.0+cpu, and pytest 9.1.1. No live Hub or TPU run
was performed.
The public fine-tuning arguments now also expose `eval_strategy` and
`save_strategy` with `"no"`, `"steps"`, or `"epoch"`. Legacy interval-only
arguments retain their step behavior. Epoch actions flush any partial
accumulation group at finite map-style dataset boundaries; distributed and
legacy XLA epoch schedules are rejected. Older fine-tuning summaries remain
restorable, and default strategy fields are omitted from scratch-run
fingerprints to preserve existing checkpoint identity. The updated focused CPU
suite passed 151 API, lifecycle, config, engine, notebook-contract, TPU
coordinator, and packed-scratch tests under Python 3.12.14 and torch 2.9.0+cpu.
No TPU or Hub run was performed.
The latest API slice adds `load_best_model_at_end`, explicit metric selection,
and early stopping using `early_stopping_patience` plus an optional improvement
threshold. The patience counter is included in checkpoint metadata and
restored during resume; an exhausted counter stops at an optimizer-step
boundary. Best-model selection and early stopping currently require a
single-device runtime and are unavailable in the legacy XLA coordinator. CPU
coverage passed 177 lifecycle, config, fine-tuning, trainer, checkpoint,
notebook, roadmap, coordinator, and packed-data tests under Python 3.12.14,
torch 2.9.0+cpu, and pytest 9.1.1. Regressions cover same-step best saving,
retention, significance thresholds, and resumed patience state. No TPU or live
Hub run was performed.

The [coding-agent guide](AI_AGENT_GUIDE.md) maps common training tasks to
the current notebook, implementation, tests, and validation limits. Prefer it
for file discovery; this document remains the detailed implementation record.

The public `TrainLMPretrainingConfig` and `TrainLMTrainer.from_scratch()` API
accept raw text from a revision-pinned Hugging Face dataset, train a byte-level
BPE tokenizer, prepare validated packed shards, and initialize random weights
through a registered Transformers causal-LM config. GPT-2 remains the default;
`model_type` and JSON-compatible `model_config_overrides` select other
`AutoModelForCausalLM` architectures. The trained tokenizer supplies vocabulary
and special-token IDs. The high-level public `run_pretraining(config)` helper
owns preparation, training, evaluation, model export, and schema-v6 report
writing. Its result exposes status, a concise summary, and artifact paths;
`TrainLMPretrainingError` preserves the report path and underlying failure.
Successful `TrainLMPretrainingResult` values expose `parameter_count`, measured
from the instantiated model, and include it in the concise run summary.
When `run_pretraining` fails, the API writes detailed diagnostics to the
report and raises `TrainLMPretrainingError` with the report path. A successful
`run_pretraining(..., show_progress=True)` call emits at most one step, token,
materialized-loss, and learning-rate snapshot per optimizer step at the
configured `logging_steps` cadence; events without a loss are suppressed. The
current quick-start notebook uses a compact GPT-2 configuration and a
10,000-token workflow smoke test; CPU coverage does not establish TPU fit or
performance.
The public `restore_pretraining_report` helper validates the recorded package
profile and run artifacts before resume, and `bundle_pretraining_artifacts`
creates the notebook download ZIP. The report records requested/effective
settings, optimizer/scheduler, backend, bounded hardware properties,
model/tokenizer provenance, package versions, and the latest checkpoint path.
The path is local to the run directory, so it must be on persistent storage
to survive resets. Property-only discovery does not allocate a device and is
labeled unverified. Missing optional packages and unavailable hardware
properties remain null.
The package-root run helpers are additive under configuration API version 1.
The release contract requires the v1 symbols and configuration keys while
allowing additional package-root helpers, so adding this workflow does not
force existing YAML configurations to change their `api_version`.
With a checkpoint, `resume.code` preserves every pretraining setting and an
executable example also displayed and bundled as `resume.py`. It targets the
recorded checkpoint with the same token budget, and retries only a previously
requested budget extension whose configuration publication is still pending.
The example checks for the original run files before constructing a trainer.
Restore the full run directory and match source/package versions; the model
export ZIP does not contain the optimizer checkpoints or packed data. If no
checkpoint is available or lookup fails, code is null and no resume script is
included. The
private notebook helper does not load checkpoint state while making the
report. Native TPU remains experimental; CPU/API evidence adds no hardware
validation.
The public `restore_pretraining_report` helper reads a saved config and
checkpoint, then validates the schema, package versions, report directory, and
required run artifacts. CPU tests exercise report recovery and package mismatch
behavior through the public helper. The quick-start notebook leaves this
advanced recovery flow to the guide; lifecycle, report construction, and ZIP
bundling remain in the package API.

`TrainLMTrainer.from_scratch()` now checks installed metadata for the base
project requirements and the `pretraining` extra before it reads or prepares
the corpus. An explicit `accelerator="native_tpu"` also checks the installed
TorchTPU distribution and its declared requirements. A blocked high-level run
keeps this metadata report in `report.json`; the check never installs or changes
packages. The current local `.venv` is correctly rejected because its Hub and
Transformers versions are below the project bounds and `datasets` is absent.
CPU API tests use an isolated compatible metadata fixture, while dedicated
tests cover mismatch and missing-package behavior. This is an early package
gate only; it does not certify the native runtime or TPU training.
**Merged notebook preflight update (PR #118, 2026-11-17):** the from-scratch
notebook setup installs only missing `datasets` and `tokenizers` extras, never
replaces Torch/TorchTPU, and reports installed `torch-tpu`/`libtpu` versions
with a runtime-selection hint when either is missing. Full compatibility
remains checked by TrainLM before data preparation; this read-only check does
not certify TPU training.

**Notebook UX guidance update (PR #119, 2026-11-17):** the scratch notebook
now points users to its setup-cell package report, and the native single-device
smoke explains how to use a blocked report to select a compatible TorchTPU
runtime. These wording changes do not alter runtime behavior or TPU evidence.
The scratch API exposes opt-in `gradient_checkpointing` for Hugging Face
models that implement `gradient_checkpointing_enable()`. TrainLM disables KV
cache during checkpointed training and temporarily restores its original value
while exporting the model. The option is recorded for resume compatibility,
remains off by default, and has CPU training/export coverage; TPU memory and
performance effects have not been measured.

The scratch notebook now uses a stable configurable `RUN_DIR` and exposes
`RESUME_CHECKPOINT`. The public trainer accepts the sentinel
`resume_from_checkpoint="latest"`, selecting the newest published local
checkpoint (`trainer_state.pt`) or native TPU checkpoint (`manifest.json`); a
missing checkpoint raises an actionable error. Notebook instructions describe
Colab Drive and Kaggle output persistence. CPU/API coverage verifies lookup and
resume behavior; native TPU checkpoint recovery remains owner-validated work.
The same output directory also caches preparation artifacts behind a source
fingerprint, tokenizer file hashes, and the packed-shard manifests. A cache hit
reuses them without importing `datasets`; changed dataset/tokenizer settings
fail before overwriting the prior run, while altered artifacts fail validation.
Each scratch run now also records its effective model configuration, tokenizer
file hashes, packed-shard manifests, training arguments, optimizer parameter
groups, scheduler horizon, and runtime identity in `run_config.json`; the same
fingerprinted record is embedded in every checkpoint. Resume compares it before
restoring model, optimizer, scheduler, RNG, or dataset state. Use a fresh output
directory after changing run settings, except for the explicit token-budget
extension path. `from_scratch(..., extend_training_budget=True)` permits only a
strictly larger `max_tokens` and the derived horizon/cadence fields. Once a
compatible checkpoint is restored, the API retains model and optimizer state,
starts a new cosine phase at the configured learning rate over the remaining
steps, and atomically updates the run manifest. This can raise the learning
rate, so it is a deliberate schedule restart, not exact scheduler continuation.
Scratch checkpoints created before this manifest was introduced are rejected
by `from_scratch()` resume because their full compatibility cannot be
established; non-scratch legacy checkpoints keep their existing compatibility.

Automatic checkpoint storage now has an opt-in `save_total_limit` in both
public argument classes. The library default remains unlimited; the notebook
uses three. New numbered local saves receive `.trainlm-checkpoint.json` only
after state and pending run metadata have been published. Cleanup retains the
new save plus the newest other owned saves, and excludes unmarked legacy
directories, temporary files, symlinks, exports, and separately named manual
backups. Filesystem cleanup errors warn without invalidating the new save.
Retention is deliberately excluded from both sections of the scratch run
fingerprint: it affects storage, not training, and older fingerprints still
match. CPU tests cover exact resumed-weight parity after pruning, failures
before publication, conservative exclusions, and budget-extension recovery.
Distributed runtimes and the legacy XLA coordinator reject this option until
coordinated retention is implemented. No TPU validation is claimed.
Focused local validation passed 89 tests covering retention, public lifecycle,
scratch resume, checkpoint contracts, roadmap consistency, and notebook cells.
When periodic checkpointing is enabled, the shared trainer now publishes the
final successful optimizer step if it falls between save intervals. It avoids
a duplicate when the cadence saved that step, skips final saves after failures,
and leaves automatic saving disabled when no interval is configured.
The public `trainer.latest_checkpoint` property returns the newest published
local checkpoint or committed native TPU checkpoint path, or `None`; passing
`resume_from_checkpoint="latest"` uses the same resolver. The notebook prints
this path for copying into run notes and includes it in failure output when
available.

PR #88 rebase-merged scratch budget extension at verified `main`
`ab11f59fc362684c3ba6da5111d7a30d2d77f8f2`, with both GitHub dependency CI
profiles passing. This retention implementation starts from that base.
PR #89 rebase-merged checkpoint retention at verified `main`
`a45432dfbee58713ee647aec8d3860dfd4fd885c`; both CI profiles passed 924 tests
and 41 subtests. PR #90 rebase-merged final-step checkpoint saving at verified
`main` SHA `5bab4b5c62ffe014b2700d2ea7157bb910d9f621` from head
`6f185a87a109140fb4aed62f60edb8542e152f86`; both CI profiles passed 928 tests
and 41 subtests. Focused CPU lifecycle tests passed 69 tests, the roadmap
consistency test passed 3 tests, and the changed trainer module compiled. No TPU
checkpoint recovery was run. PR #91 exposed `trainer.latest_checkpoint` and was
rebase-merged at verified `main` SHA
`2a68f781655d80ccbac91ed03e582e32539c0900` from head
`1c1a963486e9c42aff14f96d2ac78f1327a17a06`; both CI profiles passed 928 tests
and 41 subtests. Its focused CPU/API, notebook, and roadmap checks passed 52
tests. PR #92 added the checkpoint path to report schema v5 and rebase-merged
at verified `main` SHA `16984722897d6cf2b1f25b8548c4a1c6039ce94d` from head
`fccca1c9147580afa215456a86c32a8a11489e9d`; both dependency CI profiles passed.
Its local notebook/roadmap suite passed 24 tests and 14 subtests. PR #93 added
the schema-v6 resume script and rebase-merged at verified `main` SHA
`4de50666874592866fc50debd4261e465ffdaabe` from head
`4a089e373ec003be507cd4115165d78025cbf75a`; both CI profiles passed 940 tests
and 41 subtests. Its focused local suite passed 47 tests and 14 subtests across
resume/ZIP coverage, notebook contracts, the public pretraining API, and
roadmap consistency. It covered actual checkpoint restore, pending/committed
budget extensions, safe quoting, and refusal to construct a trainer when run
files are missing. No TPU runtime was used. PR #94 added report-driven notebook
recovery and rebase-merged at verified `main` SHA
`4ce8deec5e61075c8c3c294584ae691f3253554b` from head
`716625c87b77f46566a582cde7fcd636f8e487fb`; both CI profiles passed. The
PR #95 follow-up clarifies package-mismatch recovery guidance and adds
executable CPU coverage. It rebase-merged at verified `main` SHA
`4b986a7e296cb77a12091bc691fe67c13a322068` from head
`62261e6f0e8aca40dfa4a9dcceddd7a1d1ee6d8f`; the focused notebook/recovery/
roadmap suite passed 39 tests and 14 subtests locally, and both CI profiles
passed. No TPU validation is claimed. PR #96 corrected this post-merge status
and rebase-merged at verified `main` SHA
`2e154afd90df9f65b29c394b045ad06b6a6c6259` from head
`d87c195af6a23beaece94189aac1b19c1df36491`; both CI profiles passed. PR #97
added the public `run_pretraining` lifecycle, report recovery/bundling helpers,
and a short notebook caller. It rebase-merged at verified `main` SHA
`1828e6ad079057fd775e00b3ea11683ba7c237c6` from head
`553f602d426924a70f9b3876f05d4935040d4a9e`; both CI profiles passed. The
focused local CPU/API/notebook suite passed 55 tests and 14 subtests. No TPU run
or hardware evidence is claimed.

PR #85's verified `main` base is `476bc68ff535cd49f3472316c5bc809bc38e7ae5`.
PR #86 added whole-run checkpoint compatibility validation and rebase-merged
at verified `main` SHA `32776292a7e6436a0b2a02fb2232ce0185d1b245` from head
`15670a2856affe641488f4b48addc9b6cf1cd52b`; both GitHub CI profiles passed.
Focused API/lifecycle/roadmap tests pass (50 tests),
and CPU/Gloo checkpoint plus token-weighting suites pass when run with
per-command network permission (22 tests). The initial full local test run had
885 passed and 13 failures. The six loopback-dependent failures passed in the
permitted rerun; remaining failures are the environment's missing `pip`, five
Transformers 5.0 Phi fixture errors (`pad_token_id` absent), and one existing
model reload mismatch. No TPU training or certification was performed.

PR #77
was rebase-merged to verified `main` at
`f844d048b17640d4d71a127c4a860dd1f6d7d52c`; the public API is in commit
`e340d7f604151ee869243d80bc5429c1bb008801`, and post-train evaluation support
is in `3fbac2a19209dfd035d021f7911f2fa0b4a2f91b`. The feature branch was
deleted after verifying the merge. The first PR #77 CI run (360) found four
failures across the new public/API contracts; the final run (362) passed all
890 tests and 41 subtests on Python 3.11. Local syntax, notebook, config-guard,
state-transition, and CLI-help checks pass. PR #79 adds explicit
`AutoModelForCausalLM` config selection and rebase-merged at verified `main`
SHA `ba5f4761c35c23403d35e44be5d564dbe7ffadb3`; CI passed 891 tests and 41
subtests. These are CPU/software checks, not TPU training results. No TPU run
was made. PR #80 added model config and parameter provenance to report schema
v2 and rebase-merged to verified `main` at
`e9b4a1bde4869d89c323ed457a6b6cebccb0ae40`; CI passed 891 tests and 41
subtests. No TPU run was made. The feature
is opt-in and does not change existing accelerator defaults or base dependency
bounds, so existing workflows can continue without using it. PR #81 added
tokenizer and runtime provenance in report schema v3 and was rebase-merged to
`main` at `4cfacae39e4e677f442208dfa098bb51009cfd46`; it adds no TPU training
evidence. PR #82 added requested/effective run context in report schema v4 and
rebase-merged at verified `main` SHA
`4107f2f2ab86c2e90d43428ad1a779a25fe86cac`; GitHub pytest passed (run
`41746021087`). No TPU training was run.

- PR #18, including PR #16, PR #20, and PRs #28–#43 are merged.
  PR #28
  merged the native single-device foundation at
  `860bb289bf35444d8d435cf41caf51bcf77afaaf`; PR #29 rebase-merged streaming
  packed-data support at verified `main`
  `f3df754ea98156b083801447b41540670134bf2e`; PR #30 rebase-merged packed
  causal-LM update parity at `2b5e0e9bef3b105d8ebeb40a0a9d04d1d4b7e748`;
  PR #31 rebase-merged the CPU scratch lifecycle at
  `a58a9e13d792c2468f4c20d6cdc7375f4bc63ffd`; PR #32 rebase-merged exact
  packed-data checkpoint recovery at `82ead5b72991fc154738bcd8334e477d563d7ea3`
  after passing CI; PR #33 rebase-merged current Colab source references at
  `83d4b08dd9c510a6edf6ae0a5dc7e2b739343eb6`; PR #34 rebase-merged the
  training-split BPE tokenizer at `7c75f6d0aa8ff75299328847e9fa7dcfcdf791e1`.
  PR #35 rebase-merged local GPT-2 configuration at
  `063a8b9ff9b42733f8b9f4720ba3307c2b2f4cdf`; PR #36 rebase-merged pinned
  custom corpus selection at `d075987574fe471d1b9159315a0688416664f2ba` after
  passing CI; PR #37 rebase-merged opt-in BF16 and precision reporting at
  `31aa3acd06bf89c9430615103ebd4dd0da46ae6c`; PR #38 rebase-merged optimizer
  schedule and seed controls at `357cac307bfaf94b4bcf4c55ed53c9fb99815cc8`;
  PR #39 rebase-merged opt-in gradient checkpointing at
  `df0a9ff562e48b67ae4ea48dbe10abe565137f4b` after CI passed, including a real
  GPT-2 CPU backward test. PR #40 rebase-merged per-device batch controls and
  nominal token reporting at verified `main` SHA
  `d7359bc20d5fa2af800c113b2e85779b6987f2f4`; its GitHub pytest workflow
  passed in 1m45s. PR #41 added supervised-token budgets at verified `main`
  SHA `a24514a7693e918c1c10c8a84c705399fa3b3bcf`; its GitHub pytest workflow
  passed in 2m10s, including the packed-training token-budget regression. PR
  #42 rebase-merged sparse logging and terminal loss snapshots at verified
  `main` SHA `2e90537371aa03c98f4fc395edb2b231727eaebb`; GitHub pytest passed in
  2m0s. PR #43 bundled the exported model/tokenizer with the JSON evidence
  report for Colab/Kaggle download at verified `main` SHA
  `73952a9724456390c6def5b74a474d4274dc7544`; GitHub pytest passed in 2m4s.
  PR #44 merged the CPU export reload/generation check into `main` at
  `fad1df41278d4ea904b4d26968d75ee97ae17923`. Its evidence report records
  `reload_generate`; this checks export usability on CPU and is not TPU
  generation, training, or convergence evidence. PR #45 rebase-merged
  agent-facing documentation and package metadata at verified `main` SHA
  `d983408221b92d631aea817bee7539e07de1bbf5`; it adds no runtime or TPU
  evidence. PR #47 aligned the live status and historical labels at verified
  `main` SHA `e109ad253754303e44eb6162aacb046c415b990b`; it also adds no runtime
  or TPU evidence. PR #48 rebase-merged distributed token correctness at
  verified `main` SHA `7ae837d085fbbaab9f6c2d3617ff129b89dd454e`; its full
  Python 3.11 GitHub CI run passed. PR #49 rebase-merged checkpoint integrity
  at verified `main` SHA `01a71f990fc5578b77be6e2e0a84473486fbe488`; CI runs
  #296 and #297 passed. PR #50 rebase-merged public trainer checkpoint
  preflight at verified `main` SHA `f57d6d71339753a6a3cee4082a43dfa2f5113017`;
  CI run #299 passed.
- T0.1 code inventory is recorded in `TORCHTPU_SALVAGE_INVENTORY.md`. The
  mapped legacy cards remain candidates, not an approved implementation queue.
- Current implementation backend: PyTorch/XLA. Target: native TorchTPU on
  Cloud TPU. No TorchTPU install profile or hardware certification is
  established. Hosted Kaggle documents v5e-8 and hosted Colab TPU v2; use a
  one-chip Cloud TPU v5e VM for the planned v5e-1 single-device evidence.
- PR #28's final GitHub CI run passed all 804 tests under its Python 3.11
  environment. The earlier 802-pass/2-fail run exposed two test-fixture
  assumptions that were corrected before merge. The older PR #18 result (700
  passed / 21 failed under Python 3.12.14, torch 2.9.0+cpu, Transformers 5.0.0,
  Hub 1.3.5, pytest 9.1.1) is historical, not the current baseline.
- T1 policy: use a one-chip Cloud TPU v5e VM first for single-device import,
  device operations, autograd, optimizer, and compile checks. Use v5e-8 for
  collective, DP8, sharding, distributed-checkpoint, or scaling requirements.
  An owner-run eager TPU smoke passed. The base workspace interpreter has no
  PyTorch; the current CPU checks ran in an isolated temporary environment.
- The current distributed-training slice implements global valid-token
  gradient normalization for backends that average gradients before clipping,
  and synchronizes distributed `max_tokens` stopping at a global microbatch
  boundary. DDP-style backends that declare pre-clipping gradient averaging
  reduce update losses and effective global batch size; callback progress
  counters are summed across distributed ranks. Two CPU/Gloo regressions cover
  accumulated unequal-mask parity, rank-consistent budget stopping, and global
  reporting. A temporary Python 3.12.14 environment with torch 2.9.0+cpu and
  pytest 9.2.0 passed the focused CPU/Gloo and related trainer/runtime/API suite
  (79 tests); PR #48's full GitHub CI also passed. `TrainerState.tokens_seen` and `samples_seen` remain
  per-rank; callback progress and the stopping threshold use global counts.
  The DDP-style token-indexed scheduler and `global_batch_size` use global
  counts too. The final microbatch can take the run past the requested budget.
  Native TorchTPU launch, distributed
  runtime, checkpointing, and v5e-8 training remain unimplemented or unverified.
- T5 private rank-sharded checkpoints now write schema-v3 SHA-256/size
  metadata and verify each rank's artifact and payload before state restore.
  Distributed shard-write, manifest-publication and resume-preflight failures
  are coordinated across ranks; legacy v1/v2 loading remains supported. PR
  #49 merged at `01a71f990fc5578b77be6e2e0a84473486fbe488`; CI runs #296 and
  #297 passed. Native TPU checkpoint validation remains pending.
- PR #50 added public trainer checkpoint preflight for schema, model
  keys/shapes, trainer fields, runtime compatibility, RNG state and data cursor
  before restoring model or optimizer state. It merged at
  `f57d6d71339753a6a3cee4082a43dfa2f5113017`; CI run #299 passed. PR #51
  rebase-merged at verified `main` SHA
  `c63e6903767f3a2aab2ff733e6248ff0c4e4bd3b`; GitHub CI run #302 passed. It
  records optimizer/scheduler class identity and checks optimizer group layout
  before restore, while accepting earlier schema-v1 checkpoints without the
  optional type metadata. PR #52 rebase-merged at verified `main` SHA
  `9cf8d4ba0de0b91cc52908d9d98f984b29873a33`; CI run #304 passed. It adds
  preflight checks for common optimizer slot shapes and scalar steps, plus
  scheduler payload fields, ranges, and optimizer-group counts. Branch
  PR #53 rebase-merged at verified `main` SHA
  `8ea810c2e5e54f492cb4e29e0844a74c9935f23e`; CI run #306 passed. It validates
  persisted counters and finite metrics before restore. PR #54 rebase-merged at
  verified `main` SHA `6ab2b8c9fcde5895c71d5f8450808b7f5756c520`; CI run #308
  passed. It preflights packed-data cursor identity. PR #55 rebase-merged at
  verified `main` SHA `ea9dbadfb86f17cd3713b2abcee808677c38e845`; GitHub CI
  passed (run ID `41578130077`). It restricts serialized trainer state to
  durable counters and metrics, rejecting transient lifecycle fields before
  restore. Its focused lifecycle tests passed (29 tests), and the full CPU
  suite passed (871 tests and 41 subtests) in Python 3.12.14 with torch
  2.9.0+cpu and pytest 9.2.0.
- PR #56 rebase-merged at verified `main` SHA
  `4aa3614858065c6255c4ecc2d0949c24ee715f70`; its GitHub pytest workflow passed
  in 2m24s. It documents and tests the optional custom-dataset
  `validate_state_dict` hook. PR #57 rebase-merged at verified `main` SHA
  `e62052ae39d6216bce0dd5aec86fc42d9f10a837`; GitHub pytest passed (run ID
  `41579944075`). It compares a two-step custom iterable checkpoint plus two
  resumed steps with uninterrupted four-step training and requires exact
  model-tensor equality.
- PR #58 rebase-merged at verified `main` SHA
  `e90697f99db29355e135161ea62e66d91bbc6047`; GitHub pytest passed (run ID
  `41581911584`). Commit `c45b201` rejects custom iterable checkpoints with a
  mismatched dataset ID or out-of-range cursor before model, optimizer,
  scheduler, trainer, or dataset state changes.
- PR #59 rebase-merged at verified `main` SHA
  `2985ef953546506f3cd6d84c8ff79739c6388a9b`; GitHub pytest passed (run ID
  `41582739096`). Commit `cc9ccd3` adds a CPU regression for stateful custom
  iterables that implement `state_dict()` and `load_state_dict()` but omit the
  optional `validate_state_dict()` hook. It requires exact model-tensor parity
  with uninterrupted training.
- PR #60 rebase-merged at verified `main` SHA
  `839d8fcc1f9320ff6193b7c54399c629881945f0`; GitHub pytest passed (run ID
  `41585383984`). Commit `fd9e61a` adds a CPU regression that removes the
  optional dataset cursor, data-loader RNG snapshot, and optimizer/scheduler
  type metadata from a schema-v1 checkpoint. Resume replays the saved micro-step
  count and matches uninterrupted model weights exactly. Its combined
  checkpoint/API lifecycle suites passed (39 tests); compileall and
  `git diff --check` passed. No full-suite rerun or TPU checkpoint validation
  is claimed for PR #60.
- PR #61 rebase-merged a documentation-only current-status correction at
  verified `main` SHA `448ea9dc3d5969aa88d612bdfbbf11af682bc78d`; GitHub pytest
  passed (run ID `41585945140`).
- PR #62 rebase-merged at verified `main` SHA
  `821beacdee235e9ed6e70781023126023120adef`; GitHub pytest passed (run ID
  `41594252050`). Commit `31742a5` removes a schema-v1 checkpoint's data-loader
  RNG snapshot and asserts that a RandomSampler resume rejects before model,
  optimizer, scheduler, trainer, or loader-generator state changes. The
  checkpoint/API lifecycle suites passed (40 tests); compileall and
  `git diff --check` passed. No full-suite rerun or TPU checkpoint validation
  is claimed for PR #62.
- PR #63 rebase-merged the status correction at verified `main` SHA
  `97a061df7bc96fc311d1bab341d91f92c8a43b61`; GitHub pytest passed (run ID
  `41594915207`).
- PR #64 rebase-merged at verified `main` SHA
  `dd3cf7bcea791f370ea0c58d3e863a1702dfc79f`; GitHub pytest passed (run ID
  `41595632995`). Commit `eaf7a88` adds an end-to-end CPU regression for a
  caller-provided `SequentialSampler` DataLoader without TrainLM-owned loader
  RNG. It removes the optional loader RNG checkpoint field, resumes from an
  intermediate checkpoint, and requires exact model-weight parity with
  uninterrupted training. The checkpoint/API lifecycle suites passed (41
  tests; 44 including the roadmap contract). No full-suite rerun or TPU
  validation is claimed for PR #64.
- PR #65 rebase-merged the status update at verified `main` SHA
  `908e21fa2fedd34a0de47203a0f12c5d4a473ef3`; GitHub pytest passed (run ID
  `41596201261`).
- PR #66 rebase-merged at verified `main` SHA
  `4a877768a1c8fcaae654be6c18e88ce374bdce25`; GitHub pytest passed (run ID
  `41596764595`). Commit `11f383a` extends the sequential-loader CPU regression
  with a checkpoint at the exact epoch boundary, after all four distinct rows.
  Both the within-epoch and boundary resumes match uninterrupted final model
  weights. The checkpoint/API suites passed 42 tests (45 including the roadmap
  contract). No full-suite rerun or TPU validation is claimed for PR #66.
- PR #67 rebase-merged the status update at verified `main` SHA
  `74ba1d1d8c05a782b29b18c31131347025b7fcef`; GitHub pytest passed (run ID
  `41597332118`).
- PR #68 rebase-merged at verified `main` SHA
  `f52ad5fbed7ab51335ff04079fafbd5939069ece`; GitHub pytest passed (run ID
  `41631351981`). Commit `728e787` adds CPU coverage for sequential resume with
  a six-row `DataLoader`, batch size two, and gradient accumulation two. The
  checkpoint records `micro_step=2` after optimizer step one; resume advances
  past both consumed batches and matches uninterrupted weights through the next
  epoch rollover. The checkpoint/API suites passed 43 tests (46 including the
  roadmap contract). No full-suite rerun or TPU validation is claimed for PR
  #68.
- PR #69 rebase-merged the status update at verified `main` SHA
  `bf57ebb20600eb69f4ea5f1666d427cf610d3870`; GitHub pytest passed (run ID
  `41632033098`).
- PR #70 rebase-merged at verified `main` SHA
  `2f0eafcbeb6d394496154fdddc22a55233aee5d0`; GitHub pytest passed (run ID
  `41632939362`). Commit `2383d35` adds CPU coverage for a five-row sequential
  `DataLoader` with batch size two, `drop_last=False`, and gradient accumulation
  two. Resume consumes the one-row final batch and the next epoch's first batch
  without dropping or repeating rows; final weights match uninterrupted
  training. The checkpoint/API suites passed 44 tests (47 including the roadmap
  contract). No full-suite rerun or TPU validation is claimed for PR #70.
- PR #71 rebase-merged the documentation status correction at verified `main`
  SHA `33094937a78e9a773ba8dbdd2007f73b10ec0a20`; GitHub pytest passed (run ID
  `41633758016`).
- PR #72 rebase-merged at verified `main` SHA
  `df9f232dff191354b976b0059a2a174777792a5f`; GitHub pytest passed (run ID
  `41634659366`). Commit `df9f232` adds CPU coverage for exact resume through
  TrainLM's default shuffled, TrainLM-owned random sampler. It checkpoints after
  the first update, restores sampler RNG/cursor state, crosses an epoch boundary,
  and matches uninterrupted model weights through step three. The focused API
  lifecycle, trainer, and roadmap-contract suites passed (57 tests). No
  full-suite rerun or TPU validation is claimed for PR #72.
- PR #73 rebase-merged the documentation status correction at verified `main`
  SHA `6090ba72e32d9d920499807f0c7b5a15e8ae5861`; GitHub pytest passed (run ID
  `41635317392`).
- PR #74 rebase-merged at verified `main` SHA
  `b0f81e91ad6c11aef865441efc05455202557677`; GitHub pytest passed (run ID
  `41636368557`). Commit `b0f81e9` extends the default shuffled-sampler exact
  resume regression to checkpoint both within an epoch and exactly after all
  four batches are consumed (`micro_step=4`). Both resumes reach step three
  with exact model-weight parity. The focused API lifecycle, trainer, and
  roadmap-contract suites passed (58 tests). No full-suite rerun or TPU
  validation is claimed for PR #74.
- The last full local suite, on PR #56's branch, produced 865 passed, 7 failed
  and 41 subtests: missing `pip` blocked the wheel smoke, five Phi cases hit the
  installed Transformers 5.0.0 `PhiConfig` missing `pad_token_id`, and a
  separate TrainLM model reload test had mismatched weights.
- [T1 v5e-1 probe guide](T1_V5E1_PROBE.md) and the
  [Colab-openable Kaggle/Colab notebook](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/main/notebooks/TorchTPU_T1_v5e1_Probe.ipynb) describe
  synthetic smoke. The latest owner run at source `d3dea896` passed allocation,
  forward, autograd and AdamW update on Python 3.13.18, torch 2.14.1+cpu,
  torch_tpu 0.2.0 and libtpu 0.0.50. Runtime properties reported device name
  `TPU v5e` and one visible device; the owner confirmed this was v5e-1. The
  shared notebook output did not show the VM image or topology; Colab may have
  hidden those details. Lifecycle and production integration remain
  unverified. Native `torch.compile` is now an opt-in on the one-device trainer
  path but remains unverified on TPU hardware. At the time of that report, the
  package profile flagged the old `<2.14` Torch bound and an IPython 7.34.0 →
  missing Jedi environment warning. The current compatibility change widens
  the core bound to `<2.15`, and parsed unrelated environment conflicts remain
  visible without blocking the TrainLM profile. The eager smoke is not CPU
  conformance or native trainer compatibility; the minimum/current CPU CI
  matrix is still pending.
- The [utility inventory and UX plan](TORCHTPU_UTILITIES.md) maps public upstream
  APIs to T1–T11 and reusable repository contracts. A source-level
  report now observes native TPU availability, device properties, versions and
  allocation in the probe process; CPU-only contract tests pass. The public
  trainer uses a non-allocating view for `preflight()` and optional
  `explain(include_hardware=True)`. A separate explicit native path is now
  described below; automatic TPU routing remains gated.
  The notebook runs a read-only metadata/profile check against TrainLM's
  source requirements, TorchTPU's installed requirements and `pip check`,
  then bounds eager/compile child processes. It does not alter packages;
  clean installation remains unverified. An opt-in T1 lifecycle harness can
  start two or three fresh single-device probe processes, bound each run,
  terminate its process group on timeout, and save sanitized per-run evidence.
  It can repeat eager or compiled smoke; compiled repeats require a compile-pass
  marker from every child and stay disabled until the standalone compile check
  passes. Source-level tests cover the mode guard; no compiled TPU
  repeat-run/teardown result exists.
  The opt-in compile probe now runs an eager reference beside the compiled tiny
  model on identical batches and checks forward, loss, gradients, and AdamW
  updates at each step (`rtol=1e-2`, `atol=1e-3`). Its pass marker is required
  by the evidence and lifecycle reports. This is synthetic numerical parity,
  not causal-LM training validation; no owner compiled run has been reported.
  `accelerator="auto"` selects CUDA/CPU only when native TPU is not detected;
  it now raises on detected TPU or broken TorchTPU discovery rather than
  silently falling back. Explicit `tpu` still uses the XLA coordinator.
  The successful standalone probe's Torch version prompted a separate core
  compatibility change: the current branch widens the source requirement to
  `torch<2.15` and adds constrained minimum/current CPU CI. This does not create
  a native TorchTPU install profile or certify native training.
- The native T1 single-device process can write a normalized JSON discovery
  artifact with `--report-json`. Trainer result handling accepts the same
  bounded `native_tpu_report` field from a worker summary and shows it in
  `preflight()` and opt-in `explain()`. The report is scoped to the device-owning
  process and does not certify training. The existing XLA worker does not
  produce this field; native worker launch and automatic routing remain gated.
- T1.4 has a single-host v5e-8 opt-in distributed probe and copyable notebook.
  Parent-side TorchTPU launch preparation precedes worker spawning; the probe
  checks topology structure and address count without displaying coordinator
  addresses, then reconciles per-rank `tpu_dist` sum all-reduce results.
  CPU contract tests and read-only inspection pass. No v5e-8 run, multi-host
  support, gradient-correct DP, or native trainer integration is claimed.
- T1 notebook usability/reliability checkpoint: direct Colab links, fresh
  detached source snapshots, source-change guards and a downloadable scoped
  JSON report are implemented. The v5e-1 notebook now runs the repository CPU
  test suite in a bounded subprocess before its eager TPU smoke, using the runtime's
  installed Python and PyTorch without installing packages. CPU suite status
  is recorded separately from native TPU evidence. Fatal teardown logs cannot
  pass on exit zero;
  timeout/interruption cleanup kills surviving child processes even after
  the launcher exits. The report keeps CPU, skipped and incompatible outcomes
  explicit and excludes raw logs, environment dumps, addresses and paths.
  Validation: 38 source-level tests pass on Python 3.12.14, including a real
  process-group cleanup test. Both notebooks' setup, metadata, expected
  missing-PyTorch failure/skip, download and changed-source guard paths were
  exercised using local test clones and a simulated Colab download callback.
  The owner ran the full CPU suite at source `08f02fb`: 746 passed, 17 failed
  under Python 3.13.18/Torch 2.14.1. Two facade tests incorrectly used auto
  device selection on the attached TPU; the wheel smoke assumed `venv` was
  available; and a roadmap test referenced a renamed historical heading.
  Those causes are corrected locally. The 12 loss-layout failures came from
  dividing by all shifted labels instead of excluding `ignore_index` targets;
  the loss now counts supervised targets even without an explicit mask. The
  scalar-materialization assertion expected one extraction although the
  logged loss and gradient norm are separately materialized; it now checks for
  exactly those two snapshots at the configured cadence. These fixes are not
  yet rerun on the owner runtime. PyTorch and pytest remain unavailable here,
  so rerun the full suite before changing the dependency range.
- The owner requested implementation to continue while hardware queues are
  long. An opt-in `accelerator="native_tpu"` backend now reuses the existing
  PyTorch engine for one visible TPU device; it checks native allocation and
  synchronizes through PyTorch's generic accelerator API. Existing
  `accelerator="tpu"` continues to mean the XLA coordinator, while `auto`
  still blocks on TPU. The copyable Colab notebook fine-tunes a small pretrained
  causal LM for three steps and exports its model and tokenizer. This is
  experimental code only: no native trainer run has been observed, and
  compile, multi-device, package compatibility, CPU conformance, and target
  performance remain unverified. The runtime captures/restores accelerator RNG
  state through guarded backend APIs; an absent API rejects checkpointing or
  resume. The owner-run Colab error showed that current PyTorch capture uses
  `torch.accelerator.random.get_rng_state()` and TorchTPU restore uses
  `torch.tpu.set_rng_state()`. Native resume is currently guarded to
  deterministic map-style data, zero loader workers, and a TrainLM-owned random sampler or sequential
  order. PR #32 adds a fingerprinted cursor for packed iterable data and wires
  it into trainer checkpoints; exact CPU resume parity passed CI. Native TPU
  validation remains pending.
  `torch_compile=True` opts into `torch.compile` for
  this native path and is rejected for other accelerators or injected runtimes.
  Eager remains the default; compile failures surface without fallback, and
  saved runtime state rejects resume if the compile setting changed. This has
  source-level coverage only; no v5e-1 compile result is claimed. T1 evidence
  gates still apply before widening the package range or enabling automatic
  routing.
  The native training notebook has an optional continuation comparison using
  the public API: save after three steps, rebuild and resume for step four,
  check model/tokenizer exports, then train a fresh uninterrupted four-step
  reference. Both paths use a constant scheduler and deterministic map-style
  data. Every final model tensor must match exactly; mismatches fail with a
  count, without exporting tensor values. The eight total optimizer steps
  default off. Notebook syntax is checked locally, but an owner TPU run and
  broader state/data validation remain necessary for exact-resume claims.
  A CPU regression test now mirrors the notebook's three-plus-one versus
  uninterrupted-four comparison using a tiny causal model, the same initial
  parameters and data, and a constant scheduler. It requires a real fourth
  update and exact final tensor equality. This workspace lacks PyTorch and
  pytest, so the new test awaits execution in a provisioned CPU environment.
  The native training notebook now delegates discovery, HF model loading,
  training, optional compile/resume, and export to
  `examples/torchtpu_native_trainer_smoke.py` in a bounded child process.
  The parent reuses the T1 process-group timeout/cleanup helper (900 seconds
  for eager, 1800 seconds for compile or resume), writes raw logs only to a
  local session directory, and prints bounded status fields. Source-level
  tests verify the parent does not import TorchTPU and that incompatible modes
  fail before hardware initialization. The child now emits a bounded summary;
  the parent validates its device, package versions, requested phases and pass
  markers against process completion before writing a shareable JSON report.
  A missing, malformed or duplicate summary cannot produce a pass. Raw logs
  and artifact paths stay local. This reporting path has source-level tests;
  no owner native trainer run has been reported.
  Before the HF model download, the notebook reuses the read-only T1 installed
  metadata checker and a trainer-specific classifier. Missing distributions,
  TorchTPU requirement mismatches, training-stack `pip check` conflicts and
  unclassified conflicts block the run and produce a shareable blocked report.
  In the earlier implementation, a source-Torch mismatch and unrelated
  IPython/Jedi conflict were both summarized as `experimental_mismatch` for
  the explicit smoke. The current compatibility change removes the observed
  Torch 2.14.1 mismatch from the core contract and classifies a parsed unrelated
  Jedi conflict as a nonblocking environment warning. Training-stack or
  unclassified conflicts remain blocking. This metadata change does not certify
  a native TorchTPU install or training run; the owner should refresh the
  Colab report after the branch is available.
  The native fine-tuning smoke pins its `distilbert/distilgpt2` model and
  tokenizer to Hub commit `2290a62682d06624634c1f46a6ad5be0f47f38aa`. The
  separate scratch path now trains a byte-level BPE tokenizer only on pinned
  training documents and builds a local GPT-2 config from explicit dimensions.
  This branch lets users select a pinned Hugging Face corpus, its distinct
  train/validation splits, and the text column.
  A separate [Colab notebook](../notebooks/TrainLM_Native_TorchTPU_From_Scratch.ipynb)
  constructs that GPT-2 architecture through `from_config`, so weights start
  random, then fits a byte-level BPE tokenizer on bounded TinyStories training
  text only. It reopens the pinned train/validation streams, writes packed
  shards, evaluates, saves periodic checkpoints, and exports through TrainLM.
  The dataset commit is `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`; the
  package gate requires the optional `datasets` distribution before download.
  This source-level path has not run on TPU and does not establish convergence,
  throughput, or a production-scale recipe.
  PR #28's CI passed all 804 tests after a follow-up corrected two native-runtime
  test fixtures. The PR merged with merge commit
  `860bb289bf35444d8d435cf41caf51bcf77afaaf`; TPU execution and convergence
  remain owner-run validation.
- PR #29's GitHub CI passed and the branch was merged with Rebase & Merge.
  It adds a streaming writer for explicit uint32 token shards, SHA-256
  manifests, uint64 document offsets, and a from-scratch path that feeds the
  pinned TinyStories stream through `PackedBinDataset`. The notebook report
  records source revision, token/document counts, and packed-shard hashes.
- PR #30's CI passed its packed-data reference test and it was rebase-merged.
  PR #31's GitHub CI passed the random-init GPT-2 train/eval/checkpoint/export
  smoke; PR #32 passed exact packed-data checkpoint continuation and stale-data
  rejection; PR #33 passed active-notebook source checks; PR #34 passed the
  train-only BPE tokenizer tests; PR #35 passed explicit-config and evidence
  tests; PR #36 passed pinned custom-corpus tests; PR #37 passed BF16 option
  and precision evidence tests; PR #38 passed optimizer-config evidence tests;
  PR #39 passed checkpointed GPT-2 CPU forward/backward and full CI; PR #40
  passed CI after adding batch controls; PR #41 passed CI with the token-budget
  CPU integration regression; PR #42 passed full CI with sparse-logging and
  terminal-loss regressions; PR #43 passed full CI with notebook artifact
  packaging. PR #44 added the CPU export reload/generation check. This container lacks
  Torch/pytest, so full runtime tests are left to branch CI. No TPU run or
  convergence result is claimed.
- `trainlm doctor` adds a one-command read-only package/runtime report to the
  CLI, reusing the T1 profile and hardware discovery contracts. From a source
  checkout it records the Git revision; an installed wheel uses its declared
  requirements. It does not install packages or train; incompatibility remains
  visible for owner review. The v5e-1 notebook now invokes that same CLI from
  its fresh checkout without installing the package, so its actual Colab
  report can be compared with the separate eager-smoke evidence. The downloadable
  artifact now records whether the command ran, its profile and TPU statuses,
  and whether it used the same source SHA. Package reports include bounded
  parsed `pip check` requirement conflicts instead of only affected names.
  Because the notebook runs from a source checkout without installing TrainLM,
  the absent `trainlm` distribution is now reported as `source_checkout` and
  is not counted as a missing runtime dependency. Other dependency mismatches
  and `pip check` conflicts remain visible and can still make the profile
  incompatible. The pip conflict parser accepts both `has requirement` and
  `requires` output forms; the latest owner report identifies the unrelated
  IPython 7.34.0 → missing Jedi conflict. That captured doctor report predates
  the current `<2.15` core requirement and still records its original failed
  outcome; a refreshed report has not been supplied. Native discovery and
  eager smoke passed, while compile, lifecycle, distributed probes and full
  native trainer execution remain unrun.

- Current compatibility follow-up on `fix/83-torchtpu-package-profile` is based
  on fetched `main` SHA `4107f2f2ab86c2e90d43428ad1a779a25fe86cac`. Commit
  `e3b9f24` widens the core Torch range to `>=2.9,<2.15`, aligns the current
  Python 3.13 profile with Torch 2.14.1 / Transformers 5.20.2 / Hub 1.33.0,
  adds a minimum/current CI matrix, and lets the preflight report unrelated,
  fully parsed `pip check` warnings without blocking. Focused local source tests
  pass (26 unittest cases plus five dependency-matrix contract checks); Python
  and PyTorch are unavailable in this container, so the full CPU suite has not
  run locally. The first GitHub matrix run passed core-current; core-minimum at
  Python 3.10 / Torch 2.9 / Transformers 5.0 had 887 passed, six failed and 41
  subtests. Five failures hit the old PhiConfig's missing `pad_token_id`, and
  one was TrainLM model reload parity. Commit `bbf1b2e` raises the declared
  Transformers floor and minimum lock to 5.15.0, matching a previously passing
  full suite. Its first retry exposed that this Transformers version requires
  Hub 1.5.0; commit `cfc05ed` raises the project Hub floor and minimum lock to
  match. CI run `41752008510` passed 893 tests and 41 subtests in both profiles:
  Python 3.10 / Torch 2.9 / Transformers 5.15 / Hub 1.5, and Python 3.13 /
  Torch 2.14.1 / Transformers 5.20.2 / Hub 1.33. An owner-runtime metadata
  refresh also remains pending. This does not certify CUDA, native TorchTPU
  training, compile, lifecycle or distributed execution.

## Historical XLA development record

The sections below preserve the former M0–M14 implementation context, TPU
measurements, and technical investigations. Interpret backend-specific status
as applying to PyTorch/XLA only. Reuse decisions belong to the T0 inventory;
old XLA targets and PR cards do not automatically remain TorchTPU requirements.

## Sequential PR delivery policy

See [the current PR plan](PR_DELIVERY_PLAN.md) for the accepted T0.2 mapping
and [the roadmap](ROADMAP.md) for the historical M0–M17 specification.
Future implementation work follows the owner-approved T0–T11 sequence, with
small commits and verified `main` between PRs.

## Product intent

TrainLM is a Hugging Face-like trainer for decoder-only autoregressive models.
Users should provide a Hugging Face model ID/path (or a model object), a
tokenizer/processing class, a dataset or packed `.bin` source, and a small set
of familiar training arguments. TrainLM owns TPU/PJRT process launch, data
validation, model capability inspection, safe optimization transforms, XLA
compilation, checkpointing, logging, and export behind that surface.

The model implementation in Transformers remains the source of semantic
truth. TrainLM must not fork or edit every HF model family. Optimizations are
selected through capability inspection and optional, version-guarded adapters;
unsupported features remain on a correct fallback path and are reported by
`trainer.explain()`.

Initial scope is dense decoder-only AR language models. MoE and diffusion/
DLLM architectures are later extensions, not hidden promises of the current
API.

## User experience target

The documented workflow must look like a normal HF trainer, not like a TPU
debug notebook:

```python
from trainlm import TrainLMTrainer, TrainLMTrainingArguments

trainer = TrainLMTrainer(
    model="org/model-or-local-path",
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer,
    args=TrainLMTrainingArguments(
        output_dir="runs/example",
        max_steps=1000,
        sequence_length=2048,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=32,
        accelerator="auto",
    ),
)
trainer.train()
```

The worker script, rank probe, preflight stage, cache directory, manifest
layout, and log parsing are internal implementation details. An equivalent
`trainlm train` CLI/config path is required for unattended jobs.

## Historical XLA repository state at the recorded milestone

- PR1 and PR2 are merged.
- PR3 (`milestone/m5-m7-xla-compatibility`) was rebase-merged into `main`,
  preserving its individual feature commits in linear mainline history.
- At that historical snapshot, PR4 was the active implementation branch:
  `milestone/m8-m9-optimization-core`.
- PR4 has been synchronized with the merged PR3 mainline; remote backup branches
  preserve the pre-synchronization PR3 and PR4 tips.
- Codex may inspect, commit, push story branches and open PRs in accordance
  with AGENTS.md and the sequential roadmap policy. Only the owner approves
  merges; do not create subsequent story branches before the current PR merges.
- Do not claim TPU validation from a local run. TPU validation is performed by
  the owner on Kaggle/Cloud TPU.

## Historical PyTorch/XLA TPU evidence

The current generic PyTorch/XLA path has completed a v5e-8 two-update smoke
and a 100-step baseline. The latest sparse-loss-materialization run reports
approximately **319,302 global supervised tokens/s** and **319,458 scheduled
tokens/s** over **311.824 s**. This is far below LaughLM's approximately 1M
tokens/s result and is a baseline, not a parity claim.

Current known bottlenecks are full-logit materialization, generic HF SDPA,
host-unrolled gradient accumulation, lack of fused QKV/MLP/RMSNorm kernels,
and incomplete TPU-side data/worker orchestration behind the public API.
Optimization targets (850K gate and LaughLM-class parity) must be measured in
matched runs; planning ranges are not guarantees.

### Evaluation partition API repair (2026-09-13)

The first public-notebook training attempt passed probe and model preflight
but failed when the worker prepared evaluation data: it accessed the removed
`BatchPartitionPlan.assignments` field. The worker now checks the current
rank-local `batch_indices` schedule, with a contract regression test covering
the boundary. This fixes evaluation setup only; the v5e-8 lifecycle and all
performance claims remain pending a fresh target run.

The validation notebook has since switched its model source to the pretrained
`HuggingFaceTB/SmolLM2-135M-Instruct` checkpoint. Its Llama-family GQA shape
and 49,152 vocabulary exercise pretrained reconstruction and non-MHA head
geometry. The existing LaughLM `.bin` shards are intentionally retained only
for lifecycle testing because their tokenizer differs from SmolLM2; a valid
loss/quality experiment requires shards produced by the SmolLM2 tokenizer.
The first rerun uses one train shard and sequence length 128 to keep the
full-logit lifecycle compilation small. Model preflight separately caps its
diagnostic forward at 16 tokens: compiling the full requested shape in each of
eight ranks was redundant and could drive aggregate host compiler memory above
250 GiB before training. Probe and preflight also have bounded coordinator
inactivity limits that reclaim the complete process group on a PJRT/compiler
hang without killing a slow stage that continues to emit progress.
The matching YAML starter is `examples/smollm2_135m_tpu_pretraining.yaml`.

The notebook bootstrap now removes the common TensorFlow distribution
variants, Keras packages, and optional vision/audio wheels. It also removes an
orphaned `tensorflow/` package directory when no distribution metadata remains
and keeps the post-restart importability assertion as a hard setup gate.

The public notebook now bootstraps its source revision explicitly. Before
installation it clones the single
`milestone/m10-m12-kernels-parity` branch, enters `/kaggle/working/TrainLM`,
fetches `origin/<branch>`, and checks out a local branch at that remote ref.
It prints the short subject and full SHA so the run is reproducible. On a
rerun where the directory already exists, skip the clone cell and rerun the
fetch/checkout cell; this keeps the user-facing workflow current without
exposing private worker or topology commands.

## Implemented public API slice (M8-F0, in progress)

`src/trainlm/api.py` currently provides:

- `TrainLMTrainingArguments` with familiar batch, sequence, optimizer,
  scheduler, precision, logging, checkpoint, and accelerator fields;
- `TrainLMTrainer` accepting a model object, HF model ID/path, or
  `ModelSourceConfig`;
- map-style/iterable torch datasets and prebuilt `DataLoader` inputs;
- `train()`, `evaluate()`, `save_model()`, `save_state()`, `explain()`, and a
  lightweight `log_metrics()` hook;
- lazy HF model resolution so importing `trainlm` does not import
  Transformers/XLA before a model ID is actually used;
- delegation to the existing backend-neutral `training.Trainer` rather than
  a second training loop;
- private TPU coordination that defers model/runtime/optimizer construction to
  spawned workers, runs collective and model preflight stages, preserves the
  supported public training arguments in the worker request, and returns a
  structured coordinator summary;
- public `PackedBinDataset.from_directory()` and `.from_hub()` constructors
  that validate manifests and payload integrity eagerly, yield fixed-length
  causal-LM examples, and apply deterministic rank partitioning;
- local CPU/CUDA save and evaluation cadence, callback metric delivery, and
  versioned model/optimizer/scheduler/runtime/RNG/trainer-state restoration;
- structured TPU metric artifacts that the coordinator validates and delivers
  to public callbacks together with a normalized trainer-state snapshot;
- a family-neutral structural inspector used by `trainer.explain()` that
  reports only config/module/alias/signature-backed facts and leaves residual
  or custom semantics explicitly unknown.
- a deterministic optional model-adapter registry whose entries require exact
  model/config classes, inspected semantic capabilities, source providers, and
  explicit tested package versions; resolution is pure and records every
  rejection reason without importing or mutating a model.
- a pure optimization planner that selects declarative providers by backend,
  precision, inspected component kind, runtime requirements, and explicit
  request; it records portable fallbacks and blocks required unsupported paths
  before any model mutation.
- a transactional transform registry that captures rollback state before each
  mutation, validates inverse mappings and parameter aliases, and reverses the
  failing transform plus all prior transforms when application or downstream
  optimizer construction fails.
- a versioned state-dict layout converter for transformed resume and canonical
  Hugging Face export, with reversible concatenation/splitting plus strict key,
  shape, dtype, device, collision, and tied-alias validation.
- a versioned optimization explanation report with stable dictionary, JSON,
  and human-readable views covering capabilities, adapters, providers,
  transforms, fallbacks, backend/precision, graph evidence, limitations, and
  certification state; strict mode rejects unproven semantics before launch.

This slice is intentionally not complete. `accelerator="tpu"` now reaches the
private single-VM coordinator for reconstructible pretrained HF model sources
and a validated `PackedBinDataset`. Local lifecycle cadence and resume now use
the backend-neutral engine hooks. TPU callback metrics and return state no
longer require stage-log parsing. TPU worker checkpoint/evaluation parity and
transactional optimization application are next stories. Do not mark M8-F0
complete until TPU lifecycle behavior is validated on target hardware.

## Required next sequence

Implement one small commit/story at a time and update `docs/ROADMAP.md` and
this file in every turn:

1. **M8-F0 TPU checkpoint parity:** carry safe resume and save/evaluation
   cadence through worker coordination.
   The coordinator and worker now carry save cadence and resume paths. Each TPU
   rank atomically persists model, optimizer, scheduler, runtime, host/device RNG,
   and deterministic packed-data progress, and validates the committed topology
   before restoring. The tensor-aware implementation remains in the private
   `_tpu_checkpoint` boundary so `trainlm.checkpoint` contracts stay framework
   independent. TPU evaluation datasets now use the same validated packed-data
   boundary and scheduled engine evaluation, with structured callback metrics.
   Every replica currently evaluates the same stream to preserve exact global
   semantics until backend-level distributed evaluation reductions are added.
   Target-TPU lifecycle validation remains.
   Coordinator contract coverage constructs mismatched evaluation requests by
   replacing serialized optional fields, matching real request round trips.
2. **M9-F3 rematerialized chunks:** an explicit non-reentrant per-chunk
   checkpointing policy now preserves reference gradients. Compare chunk sizes
   2,048/4,096/8,192 and collect target-XLA HLO/HBM/throughput evidence before
   selecting a default or marking the story complete.
3. **M9-F4 TPU loss providers:** the pure catalog gates Pallas and Tokamax on
   explicit runtime and backward evidence, with portable chunked loss as the
   fallback. Implement and benchmark eligible providers before default use.
4. **M10-F3 XLA Pallas provider:** guarded HF attention/mask registration now
   requires canonical semantic compatibility and registers both interfaces
   under one key. Add the first version-guarded Pallas MHA provider with backward
   and target-HLO evidence while retaining the registered portable fallback.
   A dependency-free MHA bridge now gates construction on exact torch_xla
   versions and explicit backward evidence, uses an injected stable kernel
   adapter, and rejects unsupported dense masks/dropout. Keep M10-F3 open until
   numerical, gradient, and HLO/custom-call checks pass on target TPU hardware.
5. **M10-F4 GQA/MQA without KV repeat:** a logical head-owner mapping and
   guarded provider now preserve compact K/V inputs for 8/8, 8/4, and 8/1 and
   pass head geometry directly to the kernel adapter. Keep the story open until
   target-TPU correctness, gradient, and HBM evidence proves no hidden repeat.
6. **M10-F5 ALiBi/sliding window:** the guarded provider now passes an integer
   window to the compact kernel without materializing a dense mask and requires
   explicit model-supplied ALiBi slopes rather than deriving family semantics.
   Both paths remain gated until target-TPU boundary, gradient, and HBM evidence.
7. **M10-F6 attention autotuning:** a deterministic exact-key tuning cache now
   keys hardware, provider/version, dtype, batch/sequence/head geometry, mask,
   and window and uses stable candidate-ID tie breaking. Populate candidate
   ranges and measurements on v5e before selecting production defaults.
8. **M10-F7 loss/attention benchmark:** a matched-result gate now requires
   v5e-8 geometry, at least 850K global tokens/s, lower HBM, stable compilation,
   zero CPU fallback, eliminated full logits, named providers, and HLO evidence.
   Run synchronized fake- and real-data measurements on target hardware.
9. **M11-F1 reversible QKV packing:** a family-neutral descriptor now creates
   reversible state-dict mappings for separate MHA/GQA/MQA weights and optional
   biases using explicit head geometry and key names. Add partial-layout and
   transactional live-module transforms, then validate output/gradient/update.
10. **M11-F2 reversible gated-MLP packing:** explicit SwiGLU/GeGLU descriptors
    now create reversible gate/up weight and optional-bias mappings, while GELU
    remains an explicit no-transform path. Add transactional live transforms
    and validate output/gradient/update parity before completing the story.
11. **M11-F3 native fusion audit:** a deterministic audit now turns explicit
    HLO fingerprints and copy/transpose/materialization/custom-call/fallback
    observations into native, custom, or blocked decisions for norm, RoPE,
    residual, and MLP. Populate it from target-XLA captures and benchmark every
    custom candidate before implementing another kernel.
12. **M11-F4 decoder rematerialization:** explicit none/block/attention/MLP/
    loss-chunk policies now require pre-FSDP application, and selection uses
    measured gradient parity, graph stability, step slowdown, and peak HBM with
    deterministic ties. Populate target-XLA measurements before defaulting.
13. **M11-F5 XLA optimizer state:** a versioned AdamW policy now locks first/
    second moment precision, clipping, decoupled decay, and gradient reduction.
    Its gate requires update/resume parity, stable graphs, no CPU fallback,
    bounded step regression, and lower HBM. Populate target-XLA evidence.
14. **M11-F6 batch/prefetch tuning:** a deterministic production selector now
    requires matched token/update geometry, real data, stable graphs, zero CPU
    fallback, and HBM/input-idle budgets before ranking throughput. Measure
    MB2/GA32, MB1/GA64, safe alternatives, and prefetch near 16 on target TPU.
15. **M11-F7 final HLO/host closure:** a final gate now combines the 912.6K
    throughput and 47.8% MFU thresholds with graph, fallback, transpose/layout,
    host-sync, full-logits, input-idle, and collective evidence. Run the exact
    reference on v5e and resolve every reported reason before closing M11.
16. **M12-F1 numerical alignment:** a locked semantic comparator now covers
    initialization, residual/norm/position, shifted loss/z-loss, optimizer,
    schedule, and dtype fields and requires deterministic early-update errors
    within tolerance. Populate it from the exact reference and justify or remove
    every difference before certification.
17. **M12-F2 three-run benchmark:** a repeated-run evaluator now requires three
    matched warm-cache v5e-8 results with identical HLO, stable compilation,
    zero fallback, and per-run hard gates, then reports medians, spread, and max
    HBM. Populate it with three synchronized target runs.
18. **M12-F3 real-shard stability:** a structured gate now requires 200 updates
    on revision-pinned diverse shards with evaluation, resume, integrity,
    cursor continuity, finite loss/gradient ranges, stable compilation, zero
    fallback, and canonical export. Populate it from the target stability run.
19. **M12-F4 plain-HF export:** a structured gate now requires a clean
    Transformers-only environment, canonical keys, preserved aliases, no
    missing/unexpected keys, and logits/loss within tolerance. Run it against
    the optimized checkpoint without TrainLM installed.
20. **M12-F5 parity report:** a versioned report now records environment,
    reproduction commands, configuration/metric/profile/HLO artifacts,
    limitations, and all four M12 gate outcomes in stable JSON and Markdown.
    Populate it only with real target evidence before declaring certification.
21. **M13-F1 GPT-2/OPT mapping:** an explicit, version-guarded catalog now
    distinguishes GPT-2 fused QKV and learned absolute positions from OPT
    separate QKV and offset learned positions while mapping both to shared
    attention, QKV-layout, GELU-MLP, and linear causal-loss operations. Run
    output/gradient/update, graph, export, and target-TPU certification before
    advertising either family as optimized.
22. **M13-F2 GPT-NeoX/BLOOM mapping:** explicit adapters now preserve
    GPT-NeoX RoPE plus parallel residual semantics and BLOOM ALiBi plus serial
    residual semantics while sharing guarded MHA, fused-QKV, LayerNorm, GELU,
    and linear causal-loss operations. Complete shared target-TPU correctness,
    graph, export, and performance certification before enabling either path.
23. **M13-F3 Falcon/Phi mapping:** explicit variants now prevent Falcon MQA
    and GQA head ownership from being interchanged and preserve its fused-QKV
    parallel block. Phi separately requires MHA, partial RoPE, separate QKV,
    LayerNorm/GELU, and parallel residual semantics. Complete correctness,
    HBM, graph, export, and target-TPU certification before enabling them.
24. **M13-F4 RoPE gated families:** guarded mappings now distinguish Llama,
    Mistral sliding-window attention, Qwen2 biased QKV, Gemma scaled embeddings
    and GeGLU, and Gemma2 alternating windows plus attention soft-capping.
    Add QK-normalized variants where supported and complete shared correctness,
    graph, export, HBM, and target-TPU certification before advertising them.
25. **M13-F5 cross-family matrix:** a structured evaluator now rejects missing
    or duplicate advertised-family records, mismatched benchmark geometry,
    failed correctness/graph/export evidence, and full-attention results below
    45% architecture-adjusted MFU. Populate it with synchronized 135M target
    runs using family-specific FLOPs/token before completing the matrix.
26. **M13-F6 SPMD FSDP:** a backend-neutral policy now locks data/FSDP mesh
    dimensions, explicit decoder wrap classes, adapter-provided parameter
    partitions, sharded optimizer state, pre-wrap rematerialization, and
    topology-matched distributed checkpoints. Wire it into the XLA runtime and
    complete the 1.3B train/resume/export v5e-8 smoke before enabling it.
27. **M13-F7 1.3B benchmark:** a structured gate now compares measured FSDP
    evidence only against a review-locked target with exact workload, parameter,
    hardware, and mesh geometry. It also requires throughput/MFU parity, stable
    compilation, zero CPU fallback, correctness/resume/export, and collective
    plus HBM artifacts. Lock the comparison and populate it on target hardware.
28. **M14-F1 stable public API:** `TrainLMTrainer.from_pretrained()` and the
    versioned mapping/YAML `from_config()` path now construct explicit HF model
    sources and public training arguments while rejecting internal keys. The
    first deprecated YAML alias warns before removal. Add clean-environment and
    compatibility checks before declaring the release interface stable.
29. **M14-F2 secure packed-bin TPU guide:** the public tutorial now covers
    secret-managed `HF_TOKEN`, immutable model/data revisions, separate
    train/eval manifests, `explain()`, committed-checkpoint resume, private
    artifacts, and the honest current TPU export limitation. Run the guide in a
    clean target environment and implement canonical TPU export before closure.
30. **M14-F3 CI/hardware tiers:** a release gate now requires current passing
    CPU, CUDA, scheduled v5e correctness, and v5e performance/stability evidence
    for the exact release commit, with Tier 3 mandatory. Provision explicit
    hardware workflows and populate real Tier 1-3 artifacts next.
31. **M14-F4 preemption recovery:** TPU checkpoint shards now carry deterministic
    step/micro-step generations, committed destinations cannot be overwritten,
    manifest/shard progress must agree, and recovery discovers only complete,
    safe, committed topologies. Add real compute/staging/persistence process-kill
    tests and target-TPU cursor-continuity evidence before closure.
32. **M14-F5 support manifest:** the versioned machine manifest and development
    release notes now publish dependency ranges, hardware support, execution
    paths, providers, fallbacks, caveats, and deferred TorchTPU status. A pure
    validator prevents `trainer.explain()` from exceeding published backend or
    path support. Refresh the manifest from final certification evidence.
33. **CI contract regressions:** the core dependency assertion now includes the
    directly imported PyYAML runtime, and the FSDP mismatch fixture uses a valid
    16-device data=4/FSDP=4 mesh so mismatch rejection is exercised by the
    evaluator rather than failing during evidence construction.
34. **M14-F1 compatibility contract:** `support/public_api_v1.json` now records
    the versioned package-root symbols, accepted trainer configuration keys,
    and deprecated aliases. The release evaluator fails when an installed
    surface changes without an API-version update. The CI test suite now also
    builds and installs a wheel into an isolated environment, runs outside the
    source checkout, and verifies the documented package-root construction
    surface; M14-F1 is complete.
35. **M14-F4 process-kill recovery:** the private rank-local saver exposes a
    test-only stage hook at shard staging, shard publication, and manifest
    staging/publication boundaries. Spawned child processes are terminated at
    each pre-commit persistence boundary, and recovery continues to select the
    prior committed generation. Target-TPU cursor-continuity evidence remains.
36. **M14-F4 durable boundary:** spawned process termination now also covers
    compute before checkpointing and the instant after atomic manifest publish.
    Recovery rejects the former attempt and accepts the latter, establishing
    the manifest rename as the host-side durability boundary.
37. **M14-F2 immutable TPU model intake:** remote Hugging Face pretrained models
    now require lowercase 40-character commit revisions before the coordinator
    stages data or launches workers. Existing local model directories remain a
    supported offline snapshot path. Target tutorial smoke remains outstanding.
38. **M11-F1 live QKV transform:** an explicit adapter-selected wrapper path can
    now be replaced before optimizer construction by one packed linear QKV
    projection. The transform validates MHA/GQA/MQA geometry, bias layout,
    dtype/device agreement, returns compact query/key/value views, and restores
    the original wrapper on rollback. Partial source layouts and target-XLA
    update evidence remain outstanding.
39. **M11-F2 live gated-MLP transform:** an adapter-selected gate/up wrapper can
    now be replaced before optimizer construction by one packed linear call.
    Activation semantics remain explicit through a supplied callable rather
    than a family-name guess, GELU remains untransformed, and transactional
    rollback restores the original wrapper. Partial layouts and target-XLA
    update evidence remain outstanding.
40. **M11-F1 partial QKV layouts:** canonical sources with separate query and
    combined key/value parameters now have an explicit reversible state-dict
    descriptor. It preserves the source key boundary, compact KV geometry,
    optional paired biases, and canonical export instead of pretending the
    model exposes three separate projections. Already-packed sources now use an
    explicit validated no-transform descriptor with derived compact output
    geometry, completing separate/partial/packed layout representation. Target-
    XLA output, gradient, and update evidence remains outstanding.
41. **M11-F3 HLO text capture:** fusion observations can now be constructed
    reproducibly from normalized textual HLO with a SHA-256 fingerprint and
    exact copy, transpose, and custom-call opcode counts. Component-specific
    materializations require explicit regex patterns, and native fusion remains
    caller-supplied evidence because opcode text cannot prove semantics. Real
    target-XLA captures and matched provider benchmarks remain outstanding.
42. **M11-F4 live rematerialization:** an explicit policy can now install
    non-reentrant activation checkpointing on adapter-selected block, attention,
    or MLP paths through the transactional transform registry. Forward methods
    are patched in place so module structure, parameter aliases, and canonical
    state keys remain stable, and rollback restores the original callables.
    Loss chunks remain under the loss provider; target-XLA HBM and step-time
    measurements remain outstanding.
43. **M11-F5 worker policy integration:** the TPU worker now derives AdamW
    moment dtypes, non-fused execution, decoupled decay, and trainer clipping
    from one validated `XLAAdamWPolicy`. Materialization preserves the user's
    learning rate, betas, epsilon, and decay while preventing worker defaults
    from drifting away from the evidence contract. Target-XLA update/resume,
    graph, HBM, and step-time measurements remain outstanding.
44. **M11-F6 input-policy integration:** `BatchPrefetchGeometry` now validates
    both host and device prefetch depths, host-to-device transfer threads, and
    batches per execution, and materializes the exact `ParallelLoader` keyword
    arguments. The TPU worker builds the current production candidate through
    that contract so future measured selections have one application boundary.
    Real-data target-TPU geometry measurements remain outstanding.
45. **M11-F7 closure artifacts:** the final parity gate can now load a versioned
    benchmark result, graph diagnostics, and textual HLO from separate files,
    verify strict counter types, normalize and hash the HLO, and reject evidence
    whose declared fingerprint does not match the captured graph. Genuine v5e
    evidence satisfying every performance and graph gate remains outstanding.
46. **M12-F1 numerical artifacts:** reference and candidate semantic manifests
    can now be evaluated together with a strict versioned update-evidence file.
    The loader rejects unknown schema fields, malformed error sequences, and
    invalid justifications before applying the locked semantic and early-update
    tolerances. Exact deterministic target-run artifacts remain outstanding.
47. **M12-F2 repeated-run manifest:** repeated parity evidence can now be loaded
    from a strict versioned manifest containing exactly three distinct result
    artifacts and the complete hard/preferred threshold set. Result paths must
    remain relative to and confined beneath the manifest directory, preventing
    accidental evidence substitution. Three real synchronized v5e runs remain
    outstanding.
48. **M11-F1 portable numerical parity:** the live packed-QKV regression uses
    explicit float32 relative and absolute tolerances for output and gradient
    comparisons. This accounts for valid accumulation-order differences between
    three separate matrix multiplications and one packed matrix multiplication
    while retaining strict semantic parity coverage across CI CPU backends.
49. **M12-F3 stability artifacts:** real-shard lifecycle evidence now has a
    strict versioned JSON loader that requires the complete 200-update gate
    payload and explicit update/shard thresholds. Unknown, missing, malformed,
    and incorrectly typed evidence is rejected before evaluation. A real
    revision-pinned target run remains outstanding.
50. **M12-F4 plain-HF artifacts:** clean-process interoperability evidence now
    has a strict versioned JSON loader. It requires every environment, canonical
    layout, alias, reload-key, and numerical field; converts JSON key arrays to
    the immutable evaluation contract; and applies the recorded tolerance. A
    clean Transformers-only target execution remains outstanding.
51. **M12-F5 parity report bundle:** versioned report JSON can now be loaded back
    into the immutable report contract while rejecting unknown fields and
    malformed array shapes. Every configuration, metric, profile, and HLO path
    must be relative, confined beneath the report directory, and present, so a
    reviewer cannot unknowingly consume an incomplete evidence bundle.
52. **M13-F5 cross-family bundle:** the 135M family matrix now has a strict
    versioned manifest loader. It reconstructs complete typed family records,
    rejects schema drift, and confines every per-family evidence reference
    beneath the manifest directory before applying geometry, correctness,
    export, graph, and architecture-adjusted MFU gates.
53. **M13-F7 FSDP scaling bundle:** the review-locked 1.3B target and measured
    scaling evidence can now be loaded from one strict versioned manifest.
    Target/evidence schema drift is rejected, and collective plus HBM profile
    paths must be relative, confined beneath the manifest, and present before
    the performance, graph, correctness, resume, and export gates run.
54. **M14-F3 certification bundle:** Tier 0-3 evidence can now be loaded from a
    strict versioned release manifest that records the exact release commit,
    evaluation timestamp, and freshness window. Tier artifacts must be relative,
    confined beneath the manifest, and present before current-evidence
    certification is evaluated.
55. **M14-F5 strict support schema:** support-manifest loading now enforces the
    exact top-level, hardware, execution-path, provider, and TorchTPU field sets.
    Malformed JSON, incorrect arrays/objects, unknown claim fields, and boolean
    schema versions fail closed before public explanations are compared with
    published support levels.
56. **M13-F6 FSDP policy manifest:** the complete data/FSDP mesh, wrap classes,
    parameter partition rules, optimizer-state setting, and checkpoint contract
    now serialize and reconstruct through a strict versioned manifest. Unknown,
    missing, malformed, and incorrectly shaped nested settings fail before a
    runtime can consume the policy.
57. **M13-F6 XLA policy application:** `XlaRuntime` now consumes the validated
    policy directly, checks topology/rematerialization/module and parameter
    evidence before mutation, and annotates model parameters plus initialized
    optimizer tensors with the declared FSDP partitions. The Hugging Face model
    tree is not replaced. A real 1.3B v5e-8 train/resume/export smoke remains
    the acceptance gate.
58. **M13-F6 topology-safe checkpoint resume:** TPU checkpoint schema v2 binds
    each committed generation and rank payload to its logical mesh axes.
    Restore rejects same-world-size data/FSDP topology changes and discovery
    ignores manifests whose mesh product disagrees with their world size.
    Existing schema-v1 checkpoints remain readable; their mesh is recovered
    from rank runtime state and validated before any training state is mutated.
59. **M8-F0 distributed TPU evaluation:** validation data is now partitioned by
    worker rank instead of replicated. The causal task accumulates local loss
    numerators and token/sequence denominators on device, performs one backend
    sum reduction, and only then materializes global loss and perplexity.
60. **M3 resumable reference split:** the 28-train/2-validation shard fixture
    now proves disjoint exhaustive rank ownership and exact cursor restoration
    at every rank-local interruption point, including terminal token counts.
    M3 is complete; target TPU lifecycle checks remain tracked under M7/M8.
61. **M4-F4 WSD validation:** exact transition fixtures cover warmup, stable,
    linear decay, minimum learning rate, and post-horizon clamping. Restoring
    optimizer and scheduler snapshots mid-run reproduces every subsequent
    learning rate and scheduler state, closing M4-F4.
62. **M4-F5 streaming evaluation validation:** variable-mask causal batches
    match the token-weighted reference without retaining predictions or
    changing trainer progress, model parameters, training mode, or gradients.
    This closes M4-F5; callback synchronization and family overfit remain.
63. **M4-F6 synchronization-safe callbacks:** tensor scalar extraction is now
    instrumented across sparse logging. Non-logging steps produce no `.item()`
    calls or live callback tensors; exactly one loss is materialized at the
    requested boundary and callbacks receive host-only metric snapshots.
64. **M4-F7 family resume/export matrix:** every tiny dense-AR Transformers
    fixture now overfits for 30 updates, resumes model/optimizer/scheduler and
    trainer progress from update 15 to identical final parameters, and reloads
    the canonical export through `AutoModelForCausalLM` without family branches.
65. **M8-F1 explicit opaque-semantic evidence:** structural inspection now
    accepts narrowly scoped adapter evidence for residual and custom
    normalization semantics that module traversal cannot prove. Claims must be
    known, inferred, or unsupported and cite evidence; unknown or uncited
    overrides fail closed. Evidence also names the exact model class, config
    class, and source provider, and mismatched boundaries are rejected before
    inspection. This closes M8-F1 without family-name guessing.
66. **M8-F0 public CLI parity:** the optional `trainlm train` entry point accepts
    the versioned public YAML plus validated local train/evaluation manifest
    directories and an optional resume checkpoint. It constructs only public
    dataset/trainer objects, delegates to `TrainLMTrainer.train()`, and prints a
    structured result without exposing TPU worker or PJRT arguments. Dataset
    readers derive sequence geometry and seed from the same validated YAML
    training arguments passed to the trainer.
67. **M11-F1 live partial-QKV transform:** adapter-selected wrappers exposing a
    separate query linear and a combined key/value linear can now be replaced
    transactionally by one packed projection before optimizer construction.
    Geometry, bias, dtype, and device are validated; compact query/key/value
    views preserve output and gradient semantics, and rollback restores the
    original wrapper. Target-XLA update evidence remains outstanding.
68. **M11-F1 QKV trainability preservation:** live separate and partial QKV
    transforms preserve uniformly frozen weights and biases. Mixed
    `requires_grad` states fail before replacement because one packed parameter
    cannot represent independent source trainability without changing user
    fine-tuning semantics.
69. **M11-F1 QKV alias safety:** live QKV transforms inspect the complete model
    alias graph before replacement and reject internal or external aliases that
    concatenating source projections into one parameter cannot preserve. The
    failure occurs before mutation, leaving tied source parameters intact.
70. **M11-F2 gated-MLP semantic guards:** live gate/up packing now preserves
    uniformly frozen weights and biases and rejects mixed trainability. It also
    checks the full model alias graph before replacement, so tied gate/up or
    externally aliased parameters fail without mutating the source wrapper.
71. **M11-F2 already-packed gated MLP:** canonical SwiGLU/GeGLU sources that
    already expose one gate/up parameter now use an explicit validated
    no-transform descriptor with derived weight and optional-bias geometry.
    This preserves their source layout without inventing separate model keys.
72. **M11-F2 portable update parity:** biased and bias-free live gate/up
    transforms now compare one post-transform SGD update against the separate
    reference, including split weight/bias state and subsequent forward output.
    Target-XLA update parity remains the hardware acceptance gate.
73. **M11-F1 portable update parity:** separate and partial live QKV transforms
    now compare one SGD update against their source layouts for biased and
    bias-free projections. Split packed parameters and subsequent compact Q/K/V
    outputs match the untransformed reference within explicit float32 bounds;
    target-XLA parity remains outstanding.
74. **M8-F5 unambiguous alias manifests:** state-dict layout converters reject
    overlapping alias groups and aliases involving canonical or transformed
    mapping keys. This prevents order-dependent restoration and makes every
    declared tie either preserved unchanged or rejected before conversion.
75. **M8-F5 strict layout manifests:** layout and mapping loaders now reject
    unknown fields, non-mapping entries, and malformed key, shape, mapping, or
    alias-group containers. String values are never silently expanded into
    character tuples, and schema errors fail before tensor conversion.
76. **M8-F5 complete schema declarations:** state-dict layout manifests must
    explicitly provide the schema version, mappings, and alias groups, including
    empty collections. Boolean schema versions are rejected rather than being
    accepted through Python's integer equality rules.
77. **M8-F3 planner boundary validation:** the pure planner now rejects invalid
    capability objects, empty backend or precision names, unknown policies,
    malformed operation requests, and invalid adapter resolutions before
    hashing or provider selection.
78. **M8-F3 explicit fallback selection:** explicitly requesting an eligible
    provider marked for automatic fallback now produces a normal selected
    decision. Fallback status is reserved for automatic choice or substitution
    after an unavailable explicit request, so decision invariants remain valid.
79. **M8-F3 required-policy fallback guard:** an unqualified required operation
    now considers only non-fallback providers. If only portable fallbacks are
    eligible, planning blocks with explicit fallback-only evidence; explicitly
    requesting that same provider remains a valid, intentional selection.
80. **M8-F3 typed fallback declarations:** provider specifications reject
    integer, string, null, and other non-boolean fallback flags. Planner policy
    behavior can therefore depend on the flag without Python truthiness
    silently reclassifying a provider.
81. **M8-F3 provider-bound plan identity:** plan fingerprints now include the
    complete provider catalog in stable provider-ID order, including eligibility
    fields and declared transforms. Identical requests evaluated against
    different catalogs therefore cannot share an audit ID.
82. **M8-F3 immutable provider transforms:** provider specifications accept
    transformation declarations only as tuples. Mutable lists cannot be retained
    inside a frozen provider and changed after registration, preserving stable
    selection behavior and provider-bound plan fingerprints.
83. **M8-F3 component-bound provider transforms:** every provider transformation
    must name the provider's component as well as its provider ID. A provider
    selected for one inspected capability therefore cannot smuggle a mutation
    for an unrelated model component into an otherwise valid execution plan.
84. **M8-F3 catalog-wide transform identity:** provider construction rejects
    repeated transformation IDs, and planner registration rejects IDs already
    owned by another provider. Multi-operation selection therefore cannot fail
    late while constructing an execution plan with ambiguous transformations.
85. **M8-F4 strict execution-plan loading:** serialized plans require the full
    versioned schema and reject unknown keys, malformed collection containers,
    non-mapping decision/transform entries, and boolean schema versions. A
    checkpoint cannot silently default omitted plan evidence or accept typos.
86. **M8-F4 strict nested plan evidence:** serialized provider decisions and
    transformations require their complete exact field sets. Transformation
    layout-change flags must be booleans, preventing truthy strings or integers
    from altering checkpoint/export behavior after plan restoration.
87. **M8-F0 full-suite fixture isolation:** packed-reader fixtures size their
    synthetic vocabulary from the generated disjoint shard ranges. Sparse
    callback synchronization coverage uses a materialized batch iterable so
    PyTorch DataLoader's internal seed `.item()` is not misattributed to the
    trainer's loss-materialization boundary.
88. **M8-F4 execution-plan status invariants:** ready plans require at least one
    selected or fallback provider, while blocked plans cannot carry transforms.
    A selected decision with an explicit request must select that exact provider,
    preventing contradictory restored evidence from reaching execution.
89. **M8-F4 valid transform fixtures:** transactional transform, QKV, gated-MLP,
    and rematerialization tests now declare the selected fixture provider in
    every ready execution plan. The tests exercise the production invariant
    instead of relying on structurally invalid decision-free ready plans.
90. **M8-F4 decision-authorized transforms:** an execution plan accepts a
    transform only when a selected or fallback decision names the same component
    and provider. Tampered checkpoint plans cannot attach unrelated transforms
    to an otherwise legitimate provider decision.
91. **M8-F4 invariant error precedence:** blocked and no-op transformation
    violations are classified before ready-plan provider authorization. This
    preserves actionable lifecycle errors while retaining the authorization
    guard for executable plans.
92. **M8-F4 disjoint transform targets:** execution plans reject target paths
    claimed by more than one transform. Transaction capture and rollback cannot
    become order-dependent through overlapping mutations of the same module.
93. **M8-F4 serialized overlap fixture:** the tampered-plan regression extends
    the serialized transformation tuple immutably. It no longer fails in test
    setup by assuming `dataclasses.asdict()` changes tuples into lists.
94. **M8-F0 public dry run:** `trainlm train --dry-run` constructs the same
    versioned configuration, validates local packed datasets, and prints the
    trainer's dictionary explanation without calling `train()`. This is the
    final allocation-free command to run before the owner starts a TPU smoke.
95. **M8-F0 unambiguous dry-run resume boundary:** dry-run and
    `--resume-from-checkpoint` are mutually exclusive. The CLI never ignores a
    resume request or claims to validate checkpoint contents without executing
    the lifecycle path that owns full resume validation.
96. **M8-F0 public TPU validation notebook:** the target-hardware notebook now
    uses only `TrainLMTrainer`, `TrainLMTrainingArguments`, `PackedBinDataset`,
    and the installed public CLI. Its false-by-default execution gate separates
    host validation from paid TPU allocation, then covers the two-update smoke,
    scheduled evaluation and committed checkpoints, exact resume, and public
    evidence fields. Worker scripts, PJRT/rank setup, private coordinator types,
    and stage-log parsing are absent from the user workflow.
97. **M8-F0 runtime-owned TPU topology:** world size is discovered after
    Torch/XLA launches the worker group and is never a public input or a hidden
    fixed v5e-8 assumption. The collective probe derives its expected result
    from the discovered topology, while summaries may report the observed world
    size as evidence. The HF-like call remains `trainer.train()`.
98. **M8-F0 end-user notebook simplification:** the TPU notebook is no longer a
    multi-phase orchestration checklist. Its primary path contains only public
    packed datasets, familiar training arguments, trainer construction, and
    `trainer.train()`. Evaluation and checkpoint cadence happen within that
    call; explanation and resume are concise optional examples. Operational
    artifacts are mentioned only as outputs to archive for maintainers.
99. **M8-F0 ranged raw-bin Hub intake:** `PackedBinDataset.from_hub()` accepts a
    dataset repo plus an end-exclusive `(start, stop)` shard range, resolves a
    mutable selector once to its immutable Hub commit, downloads numbered
    LaughLM legacy `.bin` files through the standard cache, and streams each
    payload to derive checksum, token count, and bounds. Generated descriptors
    feed the existing deterministic reader, train/eval partitions, and private
    coordinator staging path; users do not create or publish sidecar manifests.
100. **M8-F0 Hub intake performance boundary:** Hub resolution and full token/
     checksum validation happen once during dataset construction, before TPU
     launch. Training reads the resulting local Hugging Face cache files through
     lazy memory maps, so it performs no network I/O or full-file rescans per
     batch. Token-bound scanning now uses vectorized Torch chunks instead of a
     Python loop. The TPU prefetch geometry also consumes the canonical worker
     `micro_batch_per_device` argument, fixing the end-to-end ranged-data path.
101. **M8-F0 executable ranged-data notebook:** the public TPU notebook now
     names an explicit local Hugging Face cache directory, imports every symbol
     it uses, passes that cache to both train and evaluation range downloads,
     and explains the lifecycle accurately: download and validation occur
     before launch, while `trainer.train()` consumes lazy memory-mapped local
     files without network access in the training loop.
102. **M8-F0 Kaggle parent-process isolation:** constructing the public trainer
     exposed Kaggle's preinstalled TensorFlow conflict through Torch/XLA and the
     notebook kernel terminated before `train()`. The installation section now
     removes TensorFlow and incompatible vision/audio wheels before installing
     the pinned TPU profile, requires exactly one session restart, and verifies
     TensorFlow is no longer importable before importing TrainLM. TPU worker
     launch remains private; this is environment preparation, not user-managed
     PJRT or topology configuration.
103. **M8-F0 interrupt-safe TPU ownership:** the private coordinator launches
     each stage in a new OS process group and streams output directly to its
     stage log. On worker failure, notebook interruption, or another wait error,
     it terminates the launcher and all spawned ranks, escalating to `SIGKILL`
     after a bounded grace period. Control returns to the public caller without
     orphaned ranks retaining TPU resources, so a corrected cell can run again.
104. **M8-F0 model revision resolution:** the validation notebook previously
     displayed a syntactically valid but nonexistent example commit, which
     reached worker preflight and produced a misleading missing-`model_type`
     error. The public TPU facade now accepts `main` or another user-friendly
     model selector, resolves it on the host to the actual immutable Hub commit,
     and sends only that commit to workers. The notebook uses `main` rather than
     encouraging users to paste a fake SHA.
105. **M8-F0 offline immutable model intake:** explicit commit SHAs pass through
     without a Hub metadata request, preserving offline/cache-only launches and
     deterministic coordinator tests. Mutable selectors such as `main` are
     resolved once before launch; users must supply a real commit when choosing
     the explicit immutable form.
106. **M8-F0 HBM-safe validation model:** the public TPU notebook now starts
     from the locked 135M Llama-shaped configuration (1024 hidden, 8 layers,
     8 heads, 2816 intermediate) instead of preflighting the 3.8B Phi-3.5
     checkpoint independently on every data-parallel replica. This validates
     the lifecycle within v5e-8 HBM before users attempt larger-model sharding.
107. **M8-F0 config-model worker reconstruction:** the coordinator now
     serializes the complete validated `ModelSourceConfig` for private workers
     instead of restricting launch to pretrained IDs. Config-initialized HF
     models therefore follow the same probe, preflight, train, evaluation, and
     checkpoint lifecycle without exposing worker arguments to notebook users.
108. **Consolidated continuation handoff:** `docs/HANDOFF.md` now records the
     public/data/runtime/optimization implementation state, uses distinct done,
     partial/evidence-pending, and planned marks, and carries the proposed
     parallelism, architecture-lab, telemetry, and closed-loop tuning backlog.
109. **M8-F0 bounded-memory TPU diagnostics:** model preflight now compiles a
     maximum 16-token forward rather than duplicating the full training-shape
     compile across all eight ranks. Probe/preflight have fifteen/thirty-minute
     inactivity limits with process-group reclamation, and the notebook starts its
     actual lifecycle at sequence length 128 until the chunked-loss path removes
     the full-logit training graph.
110. **M8-F0 notebook progress visibility:** setup/data/trainer/train/explain
     cells now emit numbered progress markers. During `trainer.train()`, the
     coordinator reports each private stage start/completion and a low-volume
     ten-second heartbeat containing the latest worker event, so a long XLA
     compile is visibly active without requiring users to open stage logs.
     Direct stage execution also creates its log directory before launch, and
     interrupt coverage exercises the heartbeat wait path.
111. **M8-F0 progress-aware diagnostic deadlines:** the diagnostic deadline is
     now based on time since the last new worker event rather than total stage
     duration. Cold TPU startup and compilation can therefore exceed the old
     five-minute probe wall-clock limit when making progress, while a silent
     probe is still reclaimed after fifteen inactive minutes.
   M9-F5 software conformance now covers representative hidden-output forms and
   tied/untied, biased/bias-free heads; M9-F3/F4 still require TPU measurements.

## Definition of done for the public surface

The public API is ready for optimization benchmarking only when all of these
are true:

- a user never writes `subprocess`, PJRT environment variables, rank probes,
  or worker command arguments;
- the same concise code works for CPU smoke and TPU execution;
- HF model output/labels/tokenizer conventions are preserved;
- `.bin` data is validated before workers start and partitioned without
  duplicate or missing tokens;
- `trainer.explain()` identifies selected kernels and every fallback;
- checkpoint/resume and export behavior are documented and tested;
- performance is reported as global supervised tokens/s with warm-up excluded
  and matched against LaughLM geometry.

## Commit convention for this branch

Use one feature/story per commit. Suggested next messages:

- `feat(api): hide TPU worker orchestration behind TrainLMTrainer`
- `feat(data): expose validated packed-bin dataset source`
- `feat(training): complete HF-like lifecycle and resume facade`
- `feat(optimization): add model capability inspector and plan report`
- `feat(optimization): add reversible kernel transform registry`

### 112. Scheduled TPU smoke evaluation is explicitly bounded

The Kaggle lifecycle smoke reached optimizer step 2 and then appeared idle because
`eval_steps=2` synchronously evaluated an entire roughly 250-million-token shard
before checkpointing. The public training arguments now expose
`max_eval_batches`; it is carried through the private coordinator/worker boundary
and enforced by the streaming trainer evaluation iterator. The SmolLM2 example
and validation notebook set the limit to one batch, while the default remains
`None` so production evaluation retains full-dataset semantics. Worker lifecycle
messages now distinguish evaluation start/completion and checkpoint
start/completion, making scheduled work after an optimizer step observable.

The trainer reads this optional policy compatibly: lightweight and legacy
configuration objects that do not define an `evaluation` section retain the
previous full-dataloader behavior. This matters for embedders and existing unit
fixtures as well as older serialized configurations.

The owner-run full-validation recommendation is deliberately not represented as
an unchecked M17 feature item: M17 is already complete, and roadmap status is
derived mechanically from the checklist within each milestone section.

### 113. Lifecycle smoke no longer compiles a second evaluation graph

The bounded one-batch evaluation still spent several minutes after
`evaluation_start`: on XLA the first eval-mode forward is a distinct compilation,
so limiting data volume does not bound first-graph compilation latency. The
public evaluation feature and `max_eval_batches` remain supported, but the
compile-small SmolLM2 notebook now validates train/checkpoint/resume without an
evaluation dataset. Evaluation is an explicit subsequent validation run.

A separate probe log showed `RAW: Dumping core` and `exit() hanging` while the
launcher nevertheless returned zero. The coordinator now treats those PJRT fatal
shutdown markers as failure and tells the user to restart the notebook session;
it no longer reports such a probe as completed or continues into model loading.

The fatal-marker regression belongs alongside—but not inside—the heartbeat
assertions; keeping those test scopes separate prevents the failure-path test
from referencing the heartbeat test's captured output.

### 114. Restore the proven 135M reference geometry for the first TPU run

The initial public-facade notebook again uses the shallow eight-layer Llama
reference that previously completed DP8 training: hidden size 1024, intermediate
size 2816, eight attention heads, vocabulary 32064, sequence length 2048,
per-replica batch two, and accumulation 32. The first run performs two training
updates only. Evaluation and checkpointing are separate lifecycle validations,
so their distinct compilations and synchronous I/O cannot be mistaken for a
training stall. The public call remains only `trainer.train()`; topology and
worker orchestration stay private.

### 115. Use one PJRT launch for the public training lifecycle

The public `trainer.train()` path no longer starts disposable probe and model
preflight process groups before starting the real training group. The training
worker already performs the collective probe before model construction, so the
extra launches duplicated initialization and, on Kaggle, failed during PJRT
shutdown after ranks had reported success. A training request now owns one PJRT
launch, one collective probe, one model construction, and one worker teardown.
Standalone probe and model-preflight modes remain private diagnostic tools, but
they are not prerequisites for normal training.

### 116. Fail closed on stale TPU notebook state

Immediately before allocating TPU workers, the validation notebook now compares
the constructed trainer against the exact 135M baseline geometry and rejects any
stale 128-token/SmolLM2 trainer retained by the notebook kernel. It also rejects
an evaluation dataset, evaluation cadence, or checkpoint cadence in the first
100-update baseline. The verified configuration is printed before the single
public `trainer.train()` call so the owner can confirm what will execute.

### 117. Measure the public baseline with the historical window

The notebook now runs the same 100-update reference geometry as the recorded
319K baseline, excludes the first five updates from timing, logs every ten
updates, and exposes the existing WSD scheduler through the public training
arguments. The earlier two-update result included compilation because it had no
excluded warmup window; its 29.9K tok/s value was a lifecycle measurement, not a
regression against the historical steady-state result. Evaluation and checkpoint
cadence remain absent from this matched performance run.

### 118. Owner-run public baseline reproduces the generic TPU result

The owner completed the guarded public-facade run on a Kaggle v5e-8 with
PyTorch/XLA 2.9.0. The single `trainer.train()` lifecycle finalized all 100
updates (3,200 rank-local microsteps), consumed 104,806,400 global supervised
tokens, and reported 315,512 global supervised tokens/s over the post-warmup
window. The corresponding scheduled-token rate was 315,667 tokens/s and the
slowest-rank measured window was 315.57 seconds.

This is a successful reproduction of the historical generic baseline, not a
LaughLM optimization result: it is 1.19% below the previously recorded 319,302
supervised tokens/s, a small run-to-run difference at otherwise matched
geometry. The loss moved from 10.47 at update 10 to 7.03 at update 100, and the
worker finalized normally with eight replicas. The WSD learning-rate values are
also expected to differ from the older manual transcript because the public run
uses a base learning rate of 3e-4 whereas that transcript used 2e-4.

The summary correctly remains `performance_certified: false`. It identifies the
remaining gap directly: training still uses `trainlm_xla_sdpa`,
`full_logits_causal_ce_z_loss`, host-unrolled gradient accumulation, and no
compiled training step. The ~850K and 912.6K LaughLM gates therefore require
wiring and validating the optimized attention/loss/update path; changing the
notebook timeout, scheduler, or lifecycle orchestration cannot produce those
gains.

### 119. First throughput candidate reduces host-unrolled accumulation

The next owner-run notebook experiment keeps the proven 1,048,576 scheduled
input tokens per optimizer update but changes the rank-local geometry from
microbatch 2 / accumulation 32 to microbatch 4 / accumulation 16. This halves
the number of Python-driven forward/backward microsteps and XLA graph fragments
per update without changing sequence length, replica count, or global batch.
The output directory is distinct from the 315.5K baseline so evidence cannot be
overwritten.

This is a measured experiment, not a claimed 500K result. The current worker
still materializes full logits, so MB4 raises peak per-replica logits storage and
may fail the HBM guard or show no speedup. The notebook therefore validates the
exact MB4/GA16 geometry immediately before launch and leaves evaluation and
checkpointing disabled. If it succeeds, its summary and XLA metrics decide
whether MB4/GA16 becomes the new base for chunked-loss and compiled-update work;
if it fails for memory, the established MB2/GA32 result remains the fallback.

### Public TPU logging and metadata repair

The public TPU facade now accepts `logging_verbosity="quiet"`, `"normal"`, or
`"verbose"`. Verbose coordinator heartbeats parse worker JSON events into compact
human-readable progress lines while the raw per-stage logs and structured JSON
artifacts remain available for debugging and benchmark analysis. The validation
notebook no longer renders the entire nested Python result after training; it
prints only the lifecycle and throughput fields needed at the notebook surface.

TPU metric snapshots now include global token count, global batch size, and world
size. The public `TrainerState` restores global batch size from the worker
summary, and the worker summary records its rank-specific cache directory and
writer rank. This metadata repair does not change device execution or throughput;
the next target run must verify that only rank zero owns shared artifacts and that
the persistent cache is reused as expected.

The TPU request also exposes an explicit `chunked_linear` loss implementation and
`logits_chunk_size`. When selected, the worker constructs a
`LinearCausalLMTrainingView` from inspected Hugging Face capabilities and an
explicit public `base_model` provider, then projects hidden states through the
output embedding in bounded chunks with per-chunk rematerialization. The existing
full-logit loss remains the default until numerical, gradient, HBM, and target-XLA
graph evidence is collected. The public option is currently guarded to TPU
execution; CPU/CUDA users retain the lower-level explicit training-view escape
hatch rather than silently falling back when they request it.

Verbose TPU heartbeats are event-oriented: unchanged worker lines are no longer
reprinted every poll, while a sparse liveness message remains available during
long quiet stages. Training-start events and summaries identify the current
topology explicitly as data parallel replicas and model-parallel degree one.

The worker now emits one rank-zero console metrics table modeled on the
frontier-style logger used by LaughLM. Each row includes step, progress, loss,
perplexity, gradient norm, learning rate, global tokens/sec, MFU estimates,
tokens seen, remaining tokens, ETA, and elapsed time. The same derived numeric
fields are written to `metrics.jsonl`; the coordinator forwards each changed
metric event once, while raw per-stage logs remain available for debugging.

The owner-run MB8/GA8 `chunked_linear` candidate exhausted v5e-8 HBM while
requesting another 88 MB with only 84.42 MB free. The throughput validation
notebook therefore defaults to MB4/GA16 with 1024-token chunks, the largest
known viable geometry on that TPU, while preserving 1,048,576 scheduled tokens
per update. The packed all-supervised path omits a per-microstep denominator
synchronization in the chunked loss.
The trainer also avoids a duplicate XLA `mark_step` boundary after each
optimizer update. These changes require a fresh v5e-8 run before any
throughput claim; they are not a local TPU certification.

The chunked output projection keeps the XLA tied vocabulary matrix in BF16;
only CPU/CUDA reference execution promotes it to FP32. This avoids the
additional head-sized HBM allocation that caused the MB4/GA16 launch to fail
with 3.15 MB free while requesting another 16 MB.

The validation notebook now checks the constructed trainer for the HBM-safe
MB4/GA16, BF16, 1024-token chunk, and verbose-console settings. It also checks
that the imported chunked-loss implementation contains the XLA model-dtype
projection before the single public `trainer.train()` call, so a stale Kaggle
editable install fails before allocating TPU workers.

The TPU `ParallelLoader` now groups up to eight microbatches per execution,
reducing per-batch `mark_step` overhead while keeping the graph bounded. The
selected value is recorded in the worker summary geometry for auditability.

The TPU launcher initializes each rank's persistent computation cache before its
collective probe. The worker runtime now receives an explicit
`cache_already_initialized` flag, reports the configured cache path without
calling `initialize_cache` a second time, and retains the normal runtime-owned
cache behavior for other callers. This fixes the v5e startup failure
`Computation cache has already been initialized` without changing cache policy.

PR #97 added an additive `run_pretraining(config)` package-root entry point
under configuration API version 1. The compatibility evaluator treats the
versioned package symbols as required exports rather than an exhaustive
`__all__` snapshot, while retaining exact checks for config keys and deprecated
aliases. The installed-wheel smoke test covers the workflow exports; both CI
dependency profiles pass this test.

## Metric reporting

`TrainLMTrainingArguments(report_to="jsonl")` writes sparse training and evaluation metric snapshots to `output_dir/metrics.jsonl`. TensorBoard and W&B are imported only when selected and produce actionable missing-package errors. The default `report_to="none"` remains unchanged. Reporters use host-materialized callback snapshots and do not trigger extra accelerator synchronization.

## Fine-tuning dataset sources

Fine-tuning accepts paired local CSV, JSON/JSONL, or Parquet paths and resolves friendly Hub dataset refs to immutable commits before loading. The resolved revision and source paths are included in the run summary. Local file contents are fingerprinted and checked when restoring a run config.

## Fine-tuning memory and loss controls

The shared training arguments can enable the model's Hugging Face gradient-checkpointing hook and turn off KV cache during training. The selected `loss_implementation` now reaches the causal-LM task instead of being overridden. Local fine-tuning run summaries fingerprint train and validation files and reject changed files when restoring a run config. Chunked loss requires an explicit linear training view factory.

## Public chunked loss adapter

`TrainLMTrainer` exposes the existing chunked linear loss behind an explicit `training_view_factory(model)` argument. The returned `LinearCausalLMTrainingView` must reference that exact model and carry inspected linear-head capabilities. `logits_chunk_size` controls the operation. No model-family path is inferred. TPU coordinator behavior remains separate from CPU/CUDA facade adapter validation.

## Metric reporter integrations

report_to supports JSONL, TensorBoard, and W&B. TensorBoard and W&B are imported only when selected and produce actionable missing-package errors. Reporter resources are closed at train end. The default remains disabled.

## High-level training CLI

`trainlm pretrain --config FILE` and `trainlm finetune --config FILE` invoke
the same high-level run functions exported by the Python package. YAML fields
map to the corresponding workflow config; fine-tuning arguments are nested
under `args`. `--dry-run` prints the lightweight training plan without loading
the model, dataset, or accelerator. Resume uses `--resume-from-checkpoint`;
pretraining additionally accepts `--extend-training-budget`. Examples live in
`examples/pretrain.yaml` and `examples/finetune.yaml`. The older `train`
subcommand remains the lower-level packed-manifest interface.

High-level CLI publication is explicit: add `--push-to-hub REPO_ID` after
`pretrain` or `finetune`. Successful runs only are publishable; new Hub repos
are private unless `--public` is supplied. Existing repository visibility is
not changed. `--public` and `--hub-commit-message` require the repo option, and
dry-run rejects all run-only publication/resume options. Authentication comes
from normal Hugging Face login or `HF_TOKEN`; CLI output contains only the run
summary and the returned Hub commit receipt. No live Hub upload was performed
for this change.

The scratch/CPT notebook adds a separate private Hub smoke cell after the
artifact cell. It uses whichever fresh or resumed `run` was selected, keeps
publishing opt-in, prompts for Hugging Face auth only if no token is already
available, and reports the repository URL and upload commit. This supports an
owner-run Colab/Kaggle check; CI and this implementation did not upload a model.


## Zero-recompile compiled optimizer and fused `F.rms_norm` (Step 8)

When `Trainer` activates a compiled single-step function,
`Trainer._sync_optimizer_lr_tensors()` converts each optimizer parameter group's
`lr` into a persistent 0-D `torch.Tensor` (updated in-place via `.fill_()` after
each scheduler step) and sets `capturable=True` on `torch.optim.AdamW` groups.
This prevents `torch._dynamo` from guarding on changing Python float `lr`
values and hitting `recompile_limit`. Separately,
`src/trainlm/optimization/rmsnorm.py` (`apply_fused_rms_norm` /
`restore_rms_norm`) replaces standard HF `*RMSNorm` forward methods (excluding
Gemma `+1` offset norms and Liger-patched modules) with `torch.nn.functional.rms_norm`
when `TrainLMTrainingArguments.use_fused_rms_norm` is `True` and Liger RMSNorm
was not applied. Verified with CPU/CI unit tests; TPU/CUDA hardware validation
is pending.


## TorchTPU kernel probe and 128-alignment advisor (Step 9)

`src/trainlm/optimization/torchtpu_attention.py` now provides
`probe_torchtpu_kernels()` returning `TorchTPUKernelInventory` across `torch.tpu`
and `torch_tpu` namespaces. In `TrainLMTrainer._apply_kernel_and_attention_plan`,
`attn_implementation="auto"` on TPU probes for a Splash Attention kernel and
auto-wires `TorchTPUSplashAttentionRuntime` when available and
`packing=False`. `src/trainlm/optimization/alignment.py` adds
`inspect_model_alignment()` and `pad_vocab_to_multiple()`, wired to
`TrainLMTrainingArguments.pad_vocab_to_multiple` (default `None` for checkpoint
compatibility; `"auto"` or `128` pads unaligned vocabularies). Verified with
CPU/CI unit tests; TPU/CUDA hardware validation is pending.


## Multi-device DDP overlap, FSDP2, and `world_size > 1` MFU (Step 10)

`src/trainlm/runtime/distributed_overlap.py` adds `prepare_distributed_model()`,
`apply_distributed_data_parallel()` (`bucket_cap_mb=50`,
`gradient_as_bucket_view=True`, `static_graph=True`), and
`apply_fsdp2_fully_shard()` (structural block-level + root `fully_shard`),
configured via `TrainLMTrainingArguments.distributed_strategy` and
`ddp_bucket_cap_mb`. `Trainer._record_performance_window()` and
`Trainer.performance_summary()` now compute `global_tokens_per_second` across
ranks when `world_size > 1`, enabling `build_performance_summary()` to report
cluster-wide `non_embedding_mfu` and `logits_inclusive_mfu` for `v5e-8` and
multi-GPU runs. Verified with CPU/CI unit tests; multi-device hardware
validation is pending.


## SOTA GPU/TPU kernel runtime tuning and 2K sequence-length defaults

`TorchRuntime.on_train_begin()` / `on_train_end()` now reversibly manage CUDA
TF32 (`cuda.matmul.allow_tf32`, `cudnn.allow_tf32`), Flash/Mem-Efficient SDP,
and `torch._inductor.config` (`epilogue_fusion`, `coordinate_descent_tuning`
in autotune modes). `TrainLMTrainer` resolves `loss_rematerialization="per_chunk"`
by default when `loss_implementation="chunked_linear"` and `sequence_length >= 1024`
to keep peak 2K logits HBM bounded to `O(chunk_size * vocab)`, and enables
`allow_excess_precision=True` on BF16 `TorchTPURuntime` when
`tpu_allow_excess_precision="auto"`. `probe_torchtpu_kernels()` now checks
`pallas` and `torch_tpu._internal` containers alongside `ops`/`kernels`, and
`notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` runs at `seq_len=2048` across all
models and prints `torch.tpu` / `torch_tpu` / `torch.ops.tpu` kernel entrypoints.


## Native GPU Triton & TPU Pallas kernels (`src/trainlm/kernels/`)

`src/trainlm/kernels/triton/` implements `@triton.jit` fused `RMSNorm` and
`SwiGLU` kernels with PyTorch autograd + clean CPU/PyTorch fallbacks, wired into
`PackedGatedMLPProjection` (CUDA SiLU) and `TrainLMTrainer` when `liger-kernel`
is not applied. `src/trainlm/kernels/pallas/` implements
`pallas_splash_attention()` bridging `jax.experimental.pallas.ops.tpu.splash_attention`
through `torch_tpu._internal.pallas.custom_jax_kernel` / `torch.tpu.pallas.jax_op`
and `torch.library.custom_op` (`register_fake` + `register_autograd`), integrated
into `probe_torchtpu_kernels()` and `TrainLMTrainer` for 128-multiple TPU sequences
when `jax` and `torch_tpu` are both installed. Verified on CPU/CI; real CUDA Triton
and TPU Pallas execution remain owner-validated.


## Single-chip TPU optimizations (`adamw_bf16`, prefetch, compile cache, Pallas CE)

- `OptimizerConfig` / `AdamWStateDtype` now support `optim="adamw_bf16"` with a
  zero-cast fast path when parameter gradients and both moments are `bfloat16`.
- `src/trainlm/runtime/prefetch.py` (`AsyncBatchPrefetcher`) overlaps host
  batch loading with step execution via `TrainLMTrainingArguments.prefetch_batches`.
- `TorchTPURuntime` configures persistent compile cache directories via
  `tpu_compile_cache_dir="auto"` (`TORCH_TPU_CACHE_DIR`,
  `XLA_COMPILATION_CACHE_PATH`, and `torch.tpu` cache setters when exposed).
- `src/trainlm/kernels/pallas/cross_entropy.py` implements
  `pallas_chunked_linear_cross_entropy` (`jax.lax.scan` forward+backward
  bridged via `custom_jax_kernel` + `torch.library.custom_op`) and wires into
  `chunked_linear_causal_cross_entropy` on TPU when `jax` is installed.
Verified on CPU/CI; Colab TPU validation is pending.


## Pallas `custom_jax_kernel` & Dynamo guard fix

In `src/trainlm/kernels/pallas/`, `probe_pallas_bridge()` now resolves
`custom_jax_kernel` (`torch_tpu._internal.pallas.custom_jax_kernel`) rather
than matching positional-only `torch.tpu.pallas.jax_op`, and both
`_build_splash_ops()` and `_build_pallas_ce_ops()` use
`@torch._dynamo.assume_constant_result` so `make_splash_mha` and custom-op
registration execute outside TorchDynamo tracing. Verified on CPU/CI; Colab
TPU re-run is pending.


- `src/trainlm/kernels/pallas/splash_attention.py`: `pallas_splash_attention()`
  now requires `head_dim >= 128 and head_dim % 128 == 0`, repeats KV heads when
  `1 < n_kv_heads < n_heads` so GQA tensors match `make_splash_mha`, and caches
  any `_build_splash_ops()` failures in `_UNSUPPORTED_SPLASH_SPECS` with clean
  SDPA fallback.
- `src/trainlm/kernels/pallas/cross_entropy.py`:
  `pallas_chunked_linear_cross_entropy()` now casts non-`int32` labels (such as
  PyTorch `int64` tokens) to `torch.int32` before calling the JAX/Pallas op.
- `src/trainlm/kernels/pallas/cross_entropy.py` & `splash_attention.py`:
  `_backward` hooks now coerce unused `None` autograd grad outputs
  (`grad_z`, `grad_loss`, `grad_out`) to scalar/zero tensors before invoking
  `bwd_op`, and `ce_bwd` returns `jnp.zeros_like(b)` when `has_bias=False`
  instead of aliasing input `b`.


## TorchTPU 0.2.0 `torch.tpu.pallas.jax_op` bridge & `v5e-1` tuning

- `src/trainlm/kernels/pallas/splash_attention.py`: Added
  `probe_pallas_bridge_spec()` and `register_pallas_jax_op()` supporting both
  `custom_jax_kernel(fn, name=...)` (internal/nightly TorchTPU) and
  `torch.tpu.pallas.jax_op(qualname, fn)` (TorchTPU 0.2.0 PyPI release, which
  requires positional qualname-first arguments and returns a `CustomOpDef`
  compatible with `.register_autograd()`).
- `src/trainlm/kernels/pallas/cross_entropy.py`: Routed `_build_pallas_ce_ops()`
  and `pallas_chunked_linear_cross_entropy()` through `register_pallas_jax_op()`
  and `_resolve_pallas_op()` so `pallas_ce` activates on `torch-tpu==0.2.0`.
- `src/trainlm/api.py`: Switched Splash block heuristic to `256` on 256-multiple
  sequences to avoid VMEM spill vs `512`.
- `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb`: Updated per-device batch sizes
  (`bs=8` for `135M`, `bs=4` for `360M`/`0.5B`) and added `Qwen/Qwen3-0.6B`
  (`head_dim=128`) to validate full `128x128` MXU and `pallas_splash`.


## Splash contiguous `fake_impl`, `jax_op` `jax.Array` annotations, BF16 MXU Pallas CE, & single-chip TPU MFU audit

- `src/trainlm/kernels/pallas/splash_attention.py`:
  - Fixed `_build_splash_ops` `fake_impl` to return contiguous `torch.empty(q.shape, ...)` instead of `torch.empty_like(q)` (preventing `AOTAutograd` from eliding `.transpose(1, 2).contiguous()` on transposed `[B, H, S, D]` `q`), and made backward `grad_out` contiguous before calling `bwd_op`.
  - Updated `register_pallas_jax_op()` to attach runtime `jax.Array` / `tuple[jax.Array, ...]` `__annotations__` to plain Python JAX functions for `torch.tpu.pallas.jax_op(qualname, fn)` (applying `jax.jit` only inside the `custom_jax_kernel` fallback) and added `_register_pallas_autograd()`.
  - Enabled native GQA (`1 < n_kv_heads < n_heads`) in `pallas_splash_attention()` without KV `repeat_interleave`, halving KV HBM traffic and saved activations on GQA models (`Qwen3-0.6B`).
  - Added `verify_pallas_bridge_runtime()` and runtime fallback to `_sdpa_fallback()` so incompatible MLIR custom-kernel builds disable cleanly without crashing training.
- `src/trainlm/kernels/pallas/cross_entropy.py`:
  - Split `has_bias=False` (`(h, w, tgt)`) vs `has_bias=True` (`(h, w, b, tgt)`) to eliminate the unused `dummy_bias` operand (`%arg2`), switched scalar outputs/cotangents across custom-op boundaries to 1-D `(1,)` `float32` tensors, and fixed `grad_loss is None` fallback from `ones` to `zeros`.
  - Saved forward `logsumexp` (`[num_tokens]`, `float32`) and replaced `jax.grad` inside `jax.lax.scan` (which promoted backward vocab GEMMs to emulated FP32) with an explicit BF16 MXU analytical backward (`preferred_element_type=jnp.float32`) that keeps per-token logit cotangents at O(1) dynamic range before BF16 cast and scales in FP32 after the GEMMs.
- `src/trainlm/optimization/mlp.py`, `src/trainlm/optimization/alignment.py`, `src/trainlm/api.py`, `src/trainlm/runtime/torchtpu.py`:
  - Fixed `PackedGatedMLPProjection.forward` checking `"silu"` instead of `"swiglu"` for CUDA `triton_swiglu`.
  - Changed `"auto"` `pack_gated_mlp` to `device_type == "cuda"` so TPU avoids per-layer `.chunk(2, dim=-1)` slice/concat HBM copies.
  - Placed TPU BF16 models and re-tied `tie_word_embeddings` before `_make_optimizer()`, fixed `_alignment_report` reading `sequence_length`, and set `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT` in `TorchTPURuntime._configure_compile_cache()`.
- `src/trainlm/tasks/causal_lm.py`, `src/trainlm/tasks/chunked_loss.py`, `src/trainlm/training/trainer.py`:
  - Omitted `loss_mask` device transfer and masking on all-supervised `chunked_linear` batches (`ignored_tokens == 0`), eliminated the mid-step accelerator `denominator.item()` host sync in `chunked_loss.py`, guarded eager `pallas_chunked_linear_cross_entropy` with fallback to XLA `chunked_linear`, padded TPU/XLA tail chunks to uniform `chunk_size` shapes, and passed `backend="tpu"` in `_resolve_compiled_hidden_fn`.
  - Eliminated per-step uncompiled `mean_loss * token_count` multiply on single-microbatch steps and kept multiplicative LR scheduler updates (`LinearLR`, `CosineAnnealingLR`) in host Python floats so non-logging compiled steps run with zero device `.item()` syncs and zero idle `.fill_()` launches.
- `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb`: Set `qwen3-0.6b` `batch_size=2` to fit cleanly within 16 GB `v5e-1` HBM with `grad_ckpt=False`, and routed the eager CPU profiler snippet through `trainer.engine.task.training_step` (`chunked_linear`) instead of materializing full `fp32` logits.

### TorchTPU 0.2.0 `torch.tpu.is_available` guard

- `TrainLMTrainer._place_model_on_runtime_device()` now uses public `torch.accelerator.is_available()`; `torch.tpu.is_available()` is internal-only in TorchTPU 0.2.0 and raised on the Colab v5e-1 benchmark. Audited `src/trainlm/`: no other call. Regression test added (CPU-only; not TPU validation).

### AMD MI300X MFU peak FLOPs and torch.compile Triton guards

- Added `MI300X` (1,307 TFLOP/s BF16/FP16) to `_CUDA_PEAK_FLOPS_RULES` in `src/trainlm/training/performance.py`.
- Guarded `triton_rms_norm()` and `triton_swiglu()` to fall back to `F.rms_norm` / `F.silu(gate) * up` when `torch.compiler.is_compiling()` is `True`, avoiding Dynamo graph breaks from custom Triton `autograd.Function` wrappers while keeping FP32 master weights + BF16 autocast intact.

### LaughLM-135M Headerless Subfolder Loader, DPO, and Stage 0–4 Scripts

- Extended `PackedBinDataset.from_hub()` with `discover_hub_subfolder_bins()` (`subfolder`, `max_shards`, headerless `<u2` `token_count = file_size // 2`).
- Added `wsd_stable_fraction` and `min_lr_ratio` to `TrainLMTrainingArguments`.
- Added reference-policy DPO support in `src/trainlm/dpo.py` (`DPOConfig`, `DPOTrainer`, `compute_sequence_logps`, `compute_dpo_loss`, `format_dpo_pair`).
- Added `scripts/laughlm/` (`common.py`, `stage0_benchmark.py`, `stage1_base_30b.py`, `stage2_anneal_5b.py`, `stage3_sft.py`, `stage4_dpo.py`, `watch_and_upload.py`) and contract tests in `tests/contracts/test_laughlm_pipeline_contracts.py`.

### MI300X Stage Scripts Fixes, Compiled Chunked Loss, and CPU Dry-Run

- Fixed `scripts/laughlm/stage0_benchmark.py` (`trainer.performance_summary()`, `optim="adamw_torch"`, 12-step OOM-safe sweep, `--stability-steps` on winning fastest config, `--dry-run`).
- Updated `scripts/laughlm/` defaults from `Dhiraj309` to `Dhiraj45`, replaced invalid `adamw_torch_fused` with `adamw_torch` across Stages 0–3, added `--logits-chunk-size 16384`, `--loss-rematerialization` (`"disabled"` on CUDA/ROCm), `--torch-compile-mode`, unwrapped `_orig_mod` exports, `trainer_state.pt` support in `load_or_init_135m_model`, and `--dry-run` on Stages 0–4.
- Fixed `watch_and_upload.py` to wait for finalized checkpoint markers without `.tmp` artifacts inside.
- Added `_resolve_compiled_chunked_loss_fn()` in `src/trainlm/tasks/causal_lm.py` for CUDA/ROCm `grad_accum > 1` runs, `[rocm]` extra in `pyproject.toml`, and `test_laughlm_dry_runs_end_to_end_cpu`.

- Guardrails enforced: added compiled multi-microbatch `_resolve_microbatch_step_fn()` in `src/trainlm/training/trainer.py` for CUDA/ROCm `gradient_accumulation_steps > 1`, locked `stage0_benchmark.py` sweep to `ga=1` over `[32,64,96,128]` with OOM safety, auto-computed `ga = max(1, 256 // mbs)` (Stage 1 2K) / `max(1, 128 // mbs)` (Stage 2 4K) to preserve 524,288 tokens/step, and enforced `torch_compile_mode='default'` across Stages 0–3.

### TPU Splash Backward vmap, Compiled XLA Chunked CE, and LaughLM TPU Presets

- Vectorized `splash_bwd()` in `src/trainlm/kernels/pallas/splash_attention.py` using `jax.vmap(_single_bwd)` (replacing `jax.lax.scan`) so backward Splash Attention runs in parallel across batch items matching `splash_fwd`.
- Replaced the `O(chunk * vocab)` broadcast comparison in `src/trainlm/kernels/pallas/cross_entropy.py` (`_bwd_body`) with `probs.at[row_ids, safe_tgt].add(-1.0)` scatter updates.
- Updated `src/trainlm/tasks/chunked_loss.py` so compiled TPU steps (`torch.compile(backend="tpu")`) default to XLA-fused `chunked_linear` instead of opaque `jax_op` scan CE (`TRAINLM_ENABLE_PALLAS_CE=1` opts compiled steps back into Pallas CE; eager TPU still uses Pallas CE).
- Added TPU device detection, BF16 autocast, and sparse host syncs to `src/trainlm/dpo.py`, plus automatic TPU-safe presets (`adamw_bf16`, `logits_chunk_size=2048`, `loss_rematerialization="per_chunk"`, and `mbs=4,8` sweep in `stage0_benchmark.py`) across `scripts/laughlm/`.
- Added unit tests in `tests/optimization/test_triton_and_pallas_kernels.py` and updated `notebooks/README.md` (CPU/CI checks only; live TPU v5e-1/v5e-8 re-benchmark pending).

- Additional v5e-1/v6e-1 optimizations: registered `TPU v6e` (`918 TFLOP/s` BF16) peak + normalized TPU lookup in `performance.py`; cached `AdamWStateDtype._fast_path_verified` across steps to skip per-step Python param loops; added opt-in `pad_head_dim` (`TRAINLM_SPLASH_PAD_HEAD_DIM=1`) in `pallas_splash_attention`; enabled compiled `grad_accum > 1` microbatches on `tpu` in `trainer.py`; disabled `per_chunk` remat and enabled 512 Splash blocks on `TPU v6e` in `api.py`; updated `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb` for both `v5e-1` and `v6e-1` (CPU/CI verified; live TPU v5e-1/v6e-1 benchmark pending).

### Export `discover_tpu` from `trainlm.runtime` and fix dict access

- Exported `discover_tpu` from `src/trainlm/runtime/__init__.py` (fixing `ImportError` in `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb`, `scripts/laughlm/common.py`, and `src/trainlm/dpo.py`).
- Updated `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb`, `scripts/laughlm/common.py`, and `src/trainlm/dpo.py` to read dict keys (`device_name`, `hbm_bytes_per_device`, `device_type`, `status`) from `discover_tpu()` instead of attributes.

### TorchTPU compiled-step optimizer isolation and v5e-1 OOM fix

- Observed on Colab `TPU v5e` (`torch-tpu==0.2.0`, `libtpu==0.0.50`, `torch==2.14.1+cpu`): `smollm2-135m-eager` (`seq=2048, bs=8, optim=adamw_bf16`) completed cleanly at `29,694.3 tok/s` steady state (`16.01%` non-embedding MFU / `18.57%` logits-inclusive MFU), while `smollm2-135m-compiled` failed during `[5/1_1]` Dynamo guard generation (`DICT_KEYS_MATCH` on `Optimizer.state`, calling `Parameter.__repr__()` -> `.tolist()`) with `RuntimeProgramAllocationFailure` (`2.82G` requested, `2.76G` free).
- `src/trainlm/runtime/runtime.py`, `src/trainlm/runtime/torchtpu.py`, `src/trainlm/training/trainer.py`: Added `compile_optimizer_in_step` (`True` default for CPU/CUDA, `False` for `TorchTPURuntime`) so compiled TPU steps keep `clip_gradients` and `optimizer_step` outside Dynamo while keeping forward + loss + backward in one compiled graph, and guarded `_sync_optimizer_lr_tensors()` + `_advance_scheduler()` so `group["capturable"]` is not flipped to `True` after Step 1 creates CPU `state["step"]`.
- `src/trainlm/runtime/torchtpu_discovery.py`: Added HBM fallback property lookups (`total_memory`, `hbm_bytes`, `memory_bytes`, `hbm_size`, `memory_size`) when `hbm_bytes_per_device` is `None`.
- `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb`: Changed `smollm2-135m` from forced `loss_rematerialization="disabled"` to `"auto"` on v5e-1 (enabling `per_chunk` remat for the compiled XLA fallback), enabled `TRAINLM_SPLASH_PAD_HEAD_DIM=1` for `head_dim=64` models, and cleared profiler locals + `torch._dynamo.reset()` between benchmark runs. Compiled v5e-1 validation remains owner-run on Colab.

### TorchTPU stateless compiled clip+AdamW step and v5e-1 MFU tuning

- Observed on Colab `TPU v5e-1` (`main` @ `6bf9b29`, `seq=2048`): `smollm2-135m_eager` `24,921.7 tok/s` (`13.43%` MFU), `smollm2-135m_compiled` `35,965.3 tok/s` (`19.39%`), `smollm2-360m_compiled` `18,671.0 tok/s` (`25.05%`), `qwen2.5-0.5b_compiled` `14,059.7 tok/s` (`19.10%`), `qwen3-0.6b_compiled` `12,399.2 tok/s` (`21.07%`).
- `src/trainlm/runtime/runtime.py`, `src/trainlm/runtime/torchtpu.py`, `src/trainlm/training/trainer.py`: Added `compile_stateless_optimizer_step` and `EngineTrainer._resolve_stateless_optimizer_step_fn()` so global L2 gradient clipping and decoupled `AdamW` run inside `torch.compile(backend="tpu", dynamic=False)` over flat tensor lists and persistent `lr` tensors (with `optimizer.state[p]` initialized once eagerly before tracing), avoiding `DICT_KEYS_MATCH` on `Optimizer.state` while removing `STRICT` eager optimizer/clip overhead.
- `notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb`: Removed `TRAINLM_SPLASH_PAD_HEAD_DIM=1` (eliminating `-16%` `head_dim=64` zero-pad overhead) and raised `logits_chunk_size` to `2048` (SmolLM2) / `1024` (Qwen). CPU/CI verified; live Colab `v5e-1` re-benchmark pending merge.

- PR #234 (`perf/pr3-fast-ci-and-fp8`): `fp8_recipe` training arg converts Linear layers via torchao before FSDP2/compile (embed_tokens/lm_head excluded; dims %16, %32 for mxfp8); MFU uses FP8 peak (419 TFLOPS RTX 5090, else 2x BF16). Not GPU-validated; torchao is not a core dependency.

- PR #234 follow-up: `accelerate>=1.6.0` is a core dependency; `trainlm.runtime.accelerate_runtime.build_accelerator` (DDP kwargs / FSDP2 plugin / optional AORecipeKwargs FP8) exists as an opt-in helper. The default `TrainLMTrainer` loop is NOT yet routed through `Accelerator` (token-weighted grad-accum scaling conflicts with `accelerator.backward` auto-division). Newton-Schulz core is lazily `torch.compile`d on CUDA with eager fallback. Not GPU-validated.

- PR #235 (`perf/pr4-accelerate-trainer`): added opt-in `--use-accelerate` (`TrainLMTrainingArguments.use_accelerate=False` default). When `True`, `TrainLMTrainer` delegates `prepare`, `no_sync` on non-final microbatches (preserving token-weighted `loss.backward()`), `clip_grad_norm_`, `save_state`/`load_state` (`accelerate_state/` + `trainer_state.json`/`trainer_meta.pt`), and `unwrap_model` to `accelerate.Accelerator`. Default `use_accelerate=False` preserves the verified `178.7k tok/s` native DDP path unchanged.

- `feat/small-165m-quality-config`: fixed `TrainLMTrainer._scheduler_config()` so `cosine`/`linear` derive `horizon_steps` from `max_tokens` when `max_steps` is unset (`53,406` steps at `7B / 131,072`); exposed `muon_adamw_lr` on `TrainLMTrainingArguments` and `--lr-scheduler-type`/`--warmup-ratio`/`--min-lr-ratio`/`--weight-decay`/`--z-loss-weight`/`--adamw-lr` in `scripts/qna/train_stage.py`; added `configs/qna/stage1_small_165m_7b.yaml` (`trainlm_small_165m` already enables `use_qk_norm=True`, `use_value_residual=True`, `use_attn_output_gate=True`, `deep_init_scale=True`, `rope_theta=100000.0`).

- `feat/small-165m-quality-config` fix: replaced `CosineAnnealingLR(eta_min=config.min_lr_ratio)` and `LinearLR` in `src/trainlm/training/scheduler.py` with warmup-aware `LambdaLR` multipliers scaling `min_lr_ratio` relative to each param group `base_lr`; populated `horizon_tokens` in `TrainLMTrainer._scheduler_config()`; added `configs/qna/stage1b_small_165m_14b.yaml` (`learning_rate: 0.001`, `warmup_steps: 500`, `cosine`, `min_lr_ratio: 0.1`) and regression tests in `tests/qna/test_small_165m_quality_config.py`.

- `feat/small-165m-quality-config` export & eval: added `src/trainlm/qna/export.py` (`finalize_hf_export_dir`), `--hf-repo-id` root upload in `scripts/qna/train_stage.py` + `src/trainlm/qna/guards.py`, `scripts/qna/infer.py` (`--suite 6domain`, `--checkpoints`, strips `token_type_ids`, anti-loop defaults), fixed `ds._shards` -> `ds.shards` in `tests/qna/test_small_165m_quality_config.py`, and added `tests/qna/test_hf_export_and_infer.py`.

- `feat/small-165m-quality-config` SLM coding POC (Stages 1-3): completed `posttrain_stage.py` HF self-contained export, `test_doc_isolation.py` (`Doc_B` logit invariance + `int32` `cu_seqlens`), `eval_baseline.py` (domain PPL, standalone `pass@1`/EM, `ToolLoopRunner` EM, `tok/s`), `benchmark_teacher.py`, `dataclean_pipeline.py` (13-gram decontam, AST/unit-test/math/stop-turn filters, FIM, 40/25/20/15 mix), `prepare_data.py --emit-cu-seqlens`, and Gate 1-4 configs + `run_poc_gates.sh`.

- `feat/small-165m-quality-config` Track 1/2 completion: added `generate_distill_data.py` (HF streaming + vLLM/HF teacher gen + `--dry-run`), `prune_dense_qwen.py` (L2-norm FFN/GQA-head pruning), `cache_topk_logits.py` + `chunked_topk_kl_loss` (Top-K fp16 logprobs + lumped `tail_mass` Forward-KL), `trainlm_coder_4b` (`36L, H=3072, I=9216, 24Q/4KV, head_dim=128`), `verify_serving_targets.py`, updated `benchmark_teacher.py` & `run_poc_gates.sh`, and added `tests/qna/test_e2e_poc_smoke.py`.

- `feat/small-165m-quality-config` T4/v5 fixes: `export.py` synthesizes `special_tokens_map.json` when omitted by `transformers` v5; `verify_serving_targets.py` checks `lm_head.weight.dtype` and allows `float32` stability-upcast logits (`modeling_trainlm.py:773`); `train_stage.py`/`posttrain_stage.py` keep `f"{prefix}/final_model"` when prefixed; `test_qna_posttrain.py` pins `device="cpu", dtype="fp32"` for CPU unit tests; `eval_baseline.py` adds `--dtype`; `run_poc_gates.sh` removes invalid `--stage` on `posttrain_stage.py`.
