# Google Cloud TPU & TRC Operations Runbook

This runbook documents the verified Google Cloud / TPU Research Cloud (TRC) setup, multi-chip launch commands, ceiling verification, and preemptible VM checkpoint recovery workflows for `TrainLM` (`src/trainlm/runtime/torchtpu.py`).

---

## 1. GCP Project APIs & Single-Region GCS Co-Location

Enable the required Cloud TPU, Compute Engine, and Cloud Storage APIs in your TRC project:

```bash
gcloud services enable tpu.googleapis.com compute.googleapis.com storage.googleapis.com
```

### Mandatory Single-Region GCS Bucket Co-Location

Always create your GCS bucket in the **exact single GCP region** matching your granted TPU zone (for example, `us-central1` for `us-central1-a`, `us-east5` for `us-east5-b`, or `europe-west4` for `europe-west4-b`):

```bash
# Example: granted TPU VM in us-east5-b -> create a SINGLE-REGION bucket in us-east5
gcloud storage buckets create gs://<your-single-region-tpu-bucket> \
  --location=us-east5 \
  --uniform-bucket-level-access
```

> **Warning — Do NOT use multi-region or dual-region GCS buckets (`US`, `EU`, `ASIA`):**
> `src/trainlm/data/gcs.py` stages shard directories (`--gcs-shard-dir`) and `scripts/laughlm/common.py` exports compilation caches (`--compile-cache-dir gs://...`) directly onto attached TPU VMs. Using a multi-region bucket across zones triggers avoidable cross-region network egress charges and lowers shard staging throughput.

### Pre-Import Compilation Cache

`configure_preimport_tpu_compile_cache()` in `scripts/laughlm/common.py` exports `TORCH_TPU_CACHE_DIR`, `TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT`, and `XLA_COMPILATION_CACHE_PATH` **before** importing `torch` or `torch_tpu`. Pass `--compile-cache-dir ~/.cache/trainlm/tpu_compile` (local NVMe/disk) or `--compile-cache-dir gs://<your-single-region-tpu-bucket>/tpu_compile` (shared single-region GCS cache across preemptions).

---

## 2. Multi-Chip Launch Commands (`v5e-8` / `v6e-8`) & Ceiling Probe

### How `TorchTPURuntime` Initializes Multi-Chip Runs

When `WORLD_SIZE > 1` or `LOCAL_WORLD_SIZE > 1`, `TorchTPURuntime` (`src/trainlm/runtime/torchtpu.py`):
1. Calls `torch.tpu.distributed.set_tpu_launch_env()` and binds `torch.tpu.set_device(local_rank)`.
2. Verifies TPU allocation via `discover_tpu(torch, verify_allocation=True, include_properties=True)`.
3. Initializes `torch.distributed.init_process_group(backend="tpu" | torch.tpu.distributed.BACKEND, init_method="env://", ...)`.
4. Wraps the model through `prepare_distributed_model()` (`src/trainlm/api.py`, `src/trainlm/runtime/distributed_overlap.py`) using `--distributed-strategy ddp` or `--distributed-strategy fsdp2` (or `auto`).

### Verified 8-Chip Slice Launcher (`scripts/laughlm/launch_tpu_slice.py`)

Use `launch_tpu_slice.py` (invokes `python -m torch.distributed.run --nproc_per_node=8`) with `--dry-run` first to inspect the exact command and pre-import cache variables:

```bash
python scripts/laughlm/launch_tpu_slice.py \
  --nproc-per-node 8 \
  --arch laughlm_loop \
  --loop-preset trc-35b-v6e8 \
  --distributed-strategy ddp \
  --gcs-shard-dir gs://<your-single-region-tpu-bucket>/shards/stage1 \
  --compile-cache-dir gs://<your-single-region-tpu-bucket>/tpu_compile \
  --loop-depth-schedule 2,4 \
  --deep-init-scale \
  --output-dir runs/laughlm_v6e8_ddp \
  --dry-run
```

Drop `--dry-run` to launch across all 8 chips, or invoke `torch.distributed.run` directly against `scripts/laughlm/stage1_base_30b.py` for custom `--nano-31m` / Hub shard slices:

```bash
python -m torch.distributed.run --nproc_per_node=8 \
  scripts/laughlm/stage1_base_30b.py \
  --nano-31m --vocab-size 8192 \
  --repo-id Dhiraj45/laughlm-ablation-8k-vs-49k --subfolder stage1_8k \
  --distributed-strategy ddp \
  --micro-batch-size 16 --grad-accum 1 \
  --loop-depth-schedule 2,4 --doc-boundary-mask \
  --compile-cache-dir gs://<your-single-region-tpu-bucket>/tpu_compile \
  --output-dir runs/nano_31m_v5e8
```

`src/trainlm/data/gcs.py` uses a node-local leader atomic `.staged.ok` marker plus a rank barrier so multi-rank launches stage GCS shards once per host without races.

### 5-Minute Host/Input Ceiling Check (`benchmarks/ablation_abc_ceiling.py`)

Before committing to a long slice run on a fresh TPU VM, verify that host tokenization/packing/H2D overhead is under the `3%` gate (`(T_RunA - T_RunC) / T_RunA <= 0.03` and `dataloader_wait_fraction <= 0.03`):

```bash
python benchmarks/ablation_abc_ceiling.py \
  --device native_tpu \
  --precision bf16 \
  --preset nano-31m \
  --vocab-size 8192 \
  --sequence-length 2048 \
  --micro-batch-size 16 \
  --grad-accum 4 \
  --steps 25 \
  --warmup-steps 5 \
  --torch-compile \
  --output-json runs/ablation_abc_tpu.json
```

---

## 3. Spot / Preemptible TPU Safety & Checkpoint Recovery

Preemptible / Spot TRC slices can terminate on short notice. Configure regular step checkpoints and keep the XLA compilation cache in persistent local or single-region `gs://` storage so restarts avoid cold recompilation.

### Save Cadence & Preemption Recovery

- **Cadence:** Pass `--save-steps 500` (or `2000` on large slices) to `scripts/laughlm/stage1_base_30b.py`. Only `rank == 0` emits periodic saves (`resolve_save_strategy_and_steps()` in `scripts/laughlm/common.py`).
- **Resume after preemption:** Re-run the exact same configuration with `--output-dir` pointing to the interrupted run directory and pass `--resume`:
  - `scripts/laughlm/stage1_base_30b.py` (and `stage2_anneal_5b.py` / `stage3_sft.py` / `stage4_dpo.py`): `--resume latest` or `--resume runs/my_run/checkpoint-1000`
  - `trainlm train` CLI (`src/trainlm/cli.py`): `--resume-from-checkpoint runs/my_run/checkpoint-1000`
  - Python API: `trainer.train(resume_from_checkpoint="latest")`

### Current Distributed `save_total_limit` Guard (`src/trainlm/api.py`)

> **Important Multi-Chip Limitation (`is_distributed=True`):**
> `TrainLMTrainingArguments.save_total_limit` is currently restricted to **single-device** runs. When `runtime.is_distributed` is `True` (`world_size > 1`, such as `v5e-8` / `v6e-8` DDP or FSDP2), passing a non-`None` `save_total_limit` raises:
> ```text
> ValueError: save_total_limit requires a single-device trainer.
> ```
> Leave `save_total_limit=None` (the default) on multi-chip TPU slices and prune older `checkpoint-*` directories externally or archive them to single-region GCS until distributed retention support lands in a follow-up hardening PR. Single-chip (`v5e-1` / `v6e-1`) runs support `save_total_limit` cleanly via `src/trainlm/checkpoint/retention.py`.
