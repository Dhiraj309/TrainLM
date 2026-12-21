# RFC: TrainLM v2 Core Upgrades (Runtime, Next-Gen Architectures & Post-Training v2)

- **Branch:** `feat/trainlm-v2-upgrades` (branched off `feat/small-165m-quality-config` / `7a685d5`)
- **Design Invariants:** Pure PyTorch only (zero required `trl`, `verl`, `deepspeed`, `nvidia-modelopt`, `helion`, or `torchao` dependencies); optional `helion` and `torchao` backends are dynamically imported with verified pure-PyTorch fallbacks. Every new feature is **opt-in / off by default** so existing `tests/qna/` behavior and Stage 4 defaults (`dapo`, `simpo`, `reverse_kl`, `ce`) are preserved. `scripts/qna/eval_baseline.py` and `scripts/qna/verify_serving_targets.py` are untouched.
- **Validation Scope:** Unit-tested on **CPU only** (`PYTHONPATH=src pytest -v tests/qna/` + contract/runtime/architecture suites). GPU training and throughput numbers remain **unmeasured** until run on target CUDA hardware.

---

## 1. Module & Export Inventory Across All 3 Tracks

### Track 1 — Runtime, Kernels, 2D Parallelism, Calibration Collector, `uint32` Packing & Headless CPU CI

| File | Key Exports / Responsibilities | Defaults & Notes |
|---|---|---|
| `.github/workflows/qna-tests.yml` | Headless CPU GitHub Actions CI (`push: feat/**`, `pull_request`, `ubuntu-latest`, pip cache, `cancel-in-progress: true`, 15m timeout, CPU `torch`, `PYTHONPATH=src pytest -v tests/qna/`). | Auto-runs on `feat/**` pushes and PRs. |
| `scripts/qna/collect_moe_stats.py` | `collect_moe_layer_stats(model, token_batches, *, token_chunk_size=64, stats_device="cpu")` — streaming `torch.no_grad()` forward-hook collector producing `weights_only=True`-safe `.pt` (`reap_scores`, float64 `gram_matrix`, `mean_routing_weight_sum`) compatible with `convert_moe_to_dense.py --layer-stats-pt` (`gld_reap` / `DO-ACP`). | Opt-in CLI script; bounded activation memory. |
| `src/trainlm/kernels/helion_losses.py` | `is_helion_available`, `get_gpu_sku_key`, `HelionConfigCache`, `fused_chunked_kl_loss`, `fused_forward_kl`, `fused_reverse_kl`, `fused_jsd`. | `backend="auto"\|"helion"\|"torch"` (default `"auto"` -> pure-PyTorch fallback when `helion` absent). |
| `src/trainlm/distributed/precision.py` | `PrecisionRecipe`, `PrecisionRecipeResult`, `apply_precision_recipe(model, recipe="bf16", ...)`. | `recipe="bf16"` no-op default; supports `fp8_tensorwise`, `fp8_rowwise`, `fp8_rowwise_with_gw_hp` via dynamic `torchao.float8` with SM 12.0 (`MXFP8` disabled) and Ada (`L40S` per-tensor only) warnings. |
| `src/trainlm/distributed/parallel_2d.py` | `Parallel2DConfig`, `VRAMEstimate`, `HARDWARE_PROFILES` (`1x_l40s`, `4x_l40s`, `2x_rtx_pro_6000_we`, `2x_rtx_5090`), `validate_context_parallel_config`, `build_2d_mesh_plan`, `init_2d_device_mesh`, `build_tp_parallelize_plan`, `apply_2d_parallel`, `cpu_activation_offload`, `estimate_training_vram_gb`. | Pure-PyTorch `DeviceMesh` + `parallelize_module` (`ColwiseParallel`/`RowwiseParallel`/`SequenceParallel`), CP mesh validator, pinned-CPU `saved_tensors_hooks` offload, and pre-flight VRAM estimator. |
| `src/trainlm/optimization/optimizers.py` | `HybridMuonAdamW` upgraded `_step_muon_group_distributed` for 2D `(dp, tp)` DTensor meshes (per-axis `mesh.get_group(dim)`, `1/(dp*tp)` owner-rank Newton-Schulz amortization). | Existing 1D `dp` mesh behavior preserved. |
| `src/trainlm/data/{writer,manifest,public}.py` | `select_packed_token_dtype`, `write_packed_binary_shard(..., token_dtype=...)`, `_inspect_raw_packed_bin`, `PackedBinDataset.from_gcs(..., token_dtype="auto")`, `PackedBinDataset.from_hub(..., token_dtype="auto")`. | Backward-compatible with legacy `uint16` v1 shards; auto-selects `uint32` when `vocab_size` or max token ID > `65,535` (unblocking `Qwen3-Coder` 151,936 vocab) and raises `ValueError` on `uint16` overflow. |
| `tests/qna/test_runtime_v2_kernels.py` | CPU unit tests for `collect_moe_stats.py` -> `convert_moe_checkpoint(..., scoring="gld_reap")`, Helion fallback parity, precision warnings, CPU offload parity, VRAM estimator, 2D mesh/optimizer, and `uint32` round-trip. | CPU-runnable. |

### Track 2 — Next-Gen Architectures (`src/trainlm/model/`)

| File | Key Exports / Responsibilities | Defaults & Notes |
|---|---|---|
| `src/trainlm/model/mtp.py` | `MTPConfig`, `MTPLossOutput`, `MultiTokenPredictionHead`, `apply_soft_mtp_gradient_routing`. | Supports `mtp_num_heads`, `mtp_loss_weight`, `mtp_style="deepseek"\|"meta"`, `mtp_mode="standard"\|"soft_mtp"`. Recovers self-distillation KL gradient without `[B,T,V]` KL logit matrices while keeping hard CE on `W_theta`; `mtp_num_heads=0` is a no-op. |
| `src/trainlm/model/moe_layer.py` | `MoELayerConfig`, `MoELayerOutput`, `RouterReplayMode`, `RouterReplay`, `clamped_swiglu`, `grouped_mm_or_eager`, `NativeMoERouter`, `NativeMoELayer`, `set_global_router_replay_mode`, `build_router_replay_context_fn`. | Uses `F.grouped_mm` on CUDA SM >= 80 (`bf16`/`fp16`, `int32` `offs`, `bias=None`) with sorted-index eager CPU fallback; DeepSeek-V3 aux-loss-free detached `expert_bias` + `MaxVio`; `ClampedSwiGLU`; Megatron-Core `RouterReplay` (`disabled`, `record`, `forward_replay`, `backward_replay`). |
| `src/trainlm/model/block_diffusion.py` | `BlockDiffusionMask`, `NoisedBlockBatch`, `BlockSizeWSDSchedule`, `build_block_diffusion_mask`, `apply_block_diffusion_attention`, `noise_block_diffusion_tokens`, `block_diffusion_denoising_loss`. | Block-causal clean prefix + active-block bidirectional `FlexAttention` `mask_mod`/`BlockMask` with eager CPU fallback; active-block masked noising; masked denoising CE/ELBO loss; block-size WSD schedule (small -> full -> compact deployable block size e.g. 32). |
| `tests/qna/test_architectures_v2.py` | CPU unit tests for Soft-MTP KL gradient parity & no-op, MoE `grouped_mm`/eager parity, aux-loss-free bias & `RouterReplay` checkpoint parity, and BDLM zero-leakage/loss/WSD schedule. | CPU-runnable. |

### Track 3 — Post-Training v2 & Async Rollout Queue

| File | Key Exports / Responsibilities | Defaults & Notes |
|---|---|---|
| `src/trainlm/qna/posttrain.py` | `GRPOLossType`, `ImportanceSamplingLevel`, `ISMismatchMode`, `SFTLossType`, `OPDMode`, `QADBackend`, `compute_token_entropy`, `compute_grpo_policy_loss`, `compute_grpo_advantages(..., scale_by_std=True)`, `compute_sft_loss`, `SFTConfig`, `SFTStageTrainer`, `compute_iw_opd_prefix_weights`, `fake_quantize_symmetric_per_channel`, `FakeQuantLinear`, `apply_qad_fake_quantization`, `unwrap_qad_fake_quantization`, `QADConfig`, `QADTrainer`, `ToolGRPOTrainer.step_from_buffer`. | Preserves `dapo`, `simpo`, `dpo`, `apo_zero`, `opd`/`ExOPD`, and `sdpo` defaults. `luspo` strictly validates `importance_sampling_level="sequence"`. QAD unwraps `FakeQuantLinear` before snapshot export. |
| `src/trainlm/qna/async_rollout.py` | `AsyncRolloutItem`, `AsyncRolloutStats`, `AsyncRolloutBuffer`, `RolloutWorkerBackend`, `CallableRolloutWorker`, `VLLMServerWorkerConfig`, `VLLMServerRolloutBackend`, `AsyncRolloutProducer`. | Pure Python stdlib; thread-safe bounded backpressure, `policy_version` tracking, `max_staleness_steps` (`drop`/`flag`), mockable worker + OpenAI `/v1/completions` vLLM logprobs adapter. |
| `scripts/qna/posttrain_stage.py` | Wires `--mode sft\|qad` and all Track 3 flags; fixes pre-existing `arch_preset=args.arch_preset` export bug. | Preserves eval-benchmark decontamination guard and all contract invariants. |
| `tests/qna/test_posttrain_v2_trl.py` | CPU unit tests for all 6 GRPO modes + `luspo` validation, exact `entropy_mask_top_rho=0.2` count, IS mismatch modes, OPSM, `DFT` vs `CE`, `IW-OPD` + `ExOPD`, `QAD` 4/8-bit STE & unwrap, `AsyncRolloutBuffer`, and CLI dry-runs. | CPU-runnable. |

---

## 2. New CLI Flag Reference

### `scripts/qna/collect_moe_stats.py` (Track 1)
- `--model` *(teacher checkpoint/HF ID)*, `--calib-jsonl`, `--calib-pt`, `--output` *(target `.pt` for `convert_moe_to_dense.py --layer-stats-pt`)*, `--tokenizer`, `--max-samples`, `--seq-len`, `--token-chunk-size`, `--stats-device {cpu,cuda}`, `--dtype {float32,bfloat16,float16}`, `--device {auto,cpu,cuda}`.

### `scripts/qna/posttrain_stage.py` (Track 3)
- `--mode`: extends choices with `sft` and `qad` (alongside `simpo`, `dpo`, `apo_zero`, `grpo`, `opd`, `sdpo`).
- **TRL-2026 GRPO:** `--grpo-loss-type {grpo,dapo,dr_grpo,cispo,sapo,luspo}` *(default `dapo`)*, `--importance-sampling-level {token,sequence}` *(default `token`; auto-set to `sequence` when `--grpo-loss-type luspo` and flag omitted; explicit `luspo` + `token` raises `ValueError`)*, `--sapo-temperature-pos` *(1.0)*, `--sapo-temperature-neg` *(1.05)*, `--entropy-mask-top-rho` *(default `None`)*, `--is-mismatch-mode {none,token_mask,sequence_truncate}` *(default `none`)*, `--is-clip-min` *(0.5)*, `--is-clip-max` *(2.0)*, `--off-policy-mask-threshold` *(default `None`)*.
- **SFT / DFT:** `--sft-loss-type {ce,dft}` *(default `ce`)*.
- **Distillation v2 (`IW-OPD` & `QAD`):** `--opd-mode {reverse_kl,iw_forward_kl}` *(default `reverse_kl`)*, `--iw-alpha` *(0.5)*, `--qad-bits {4,8}` *(default `4`)*, `--qad-backend {auto,ste,torchao}` *(default `auto`)*.

---

## 3. Planned / Ready-to-Run GPU Benchmark Commands (Unmeasured — CPU Unit-Tested Only)

> **Status:** The commands below are **planned, ready-to-run GPU validation recipes** aligned with the implemented APIs and `HARDWARE_PROFILES` in `src/trainlm/distributed/parallel_2d.py`. **No GPU throughput, latency, or VRAM numbers have been measured yet**; execute on target CUDA hardware to collect empirical baselines.

| Target Hardware | Workload / Precision Notes | Ready-to-Run Command | Validation Status |
|---|---|---|---|
| **1x L40S (48 GB, Ada)** | MoE calibration (`gld_reap` / `DO-ACP`) + `DFT` SFT or 4-bit `QAD`. *(Ada FP8 is `fp8_tensorwise` only — benchmark before enabling over BF16.)* | `PYTHONPATH=src python3 scripts/qna/collect_moe_stats.py --model <TEACHER_CKPT> --calib-jsonl <CALIB_JSONL> --output runs/moe_stats.pt --stats-device cpu --dtype bfloat16 --device cuda` <br> `PYTHONPATH=src python3 scripts/qna/posttrain_stage.py --mode qad --init-from-checkpoint <SFT_CKPT> --qad-bits 4 --qad-backend auto --bf16 --device cuda --output-dir runs/qad_w4_l40s` | **Unmeasured** (CPU unit-tested only) |
| **4x L40S (4x 48 GB, Ada)** | 2D `(dp=2, tp=2)` + `HybridMuonAdamW` & TRL-2026 `LUSPO`/`CISPO` GRPO with top-20% entropy mask. | `PYTHONPATH=src python3 scripts/qna/posttrain_stage.py --mode grpo --init-from-checkpoint <SFT_CKPT> --grpo-loss-type luspo --entropy-mask-top-rho 0.2 --off-policy-mask-threshold 0.5 --bf16 --device cuda --output-dir runs/grpo_luspo_4xl40s` | **Unmeasured** (CPU unit-tested only) |
| **2x RTX 5090 (2x 32 GB, SM 12.0)** | Decoupled async RL: `vLLM` rollout worker on GPU 0 (`VLLMServerRolloutBackend` + `AsyncRolloutBuffer`) + `ToolGRPOTrainer.step_from_buffer` (`cispo` + `sequence_truncate` IS mismatch) on GPU 1. *(Note: `MXFP8` is disabled on SM 12.0; use BF16 or `fp8_rowwise`.)* | `CUDA_VISIBLE_DEVICES=0 vllm serve <SFT_CKPT> --port 8000` *(GPU 0)* <br> `CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python3 scripts/qna/posttrain_stage.py --mode grpo --init-from-checkpoint <SFT_CKPT> --grpo-loss-type cispo --is-mismatch-mode sequence_truncate --is-clip-min 0.5 --is-clip-max 2.0 --bf16 --device cuda --output-dir runs/grpo_cispo_5090` | **Unmeasured** (CPU unit-tested only) |
| **2x RTX PRO 6000 WE (2x 96 GB, SM 12.0)** | Large-teacher `IW-OPD` + `ExOPD` (`--exopd-lambda 1.25`) or `DFT` SFT with optional `fp8_rowwise_with_gw_hp` / 2D `(dp, tp)`. *(Note: `MXFP8` disabled on SM 12.0.)* | `PYTHONPATH=src python3 scripts/qna/posttrain_stage.py --mode opd --init-from-checkpoint <SFT_CKPT> --teacher-checkpoint <TEACHER_CKPT> --ref-checkpoint <REF_CKPT> --opd-mode iw_forward_kl --iw-alpha 0.5 --exopd-lambda 1.25 --bf16 --device cuda --output-dir runs/iw_opd_pro6000` <br> `PYTHONPATH=src python3 scripts/qna/posttrain_stage.py --mode sft --sft-loss-type dft --init-from-checkpoint <BASE_CKPT> --bf16 --device cuda --output-dir runs/sft_dft_pro6000` | **Unmeasured** (CPU unit-tested only) |
