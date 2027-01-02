# TrainLM notebooks

## Numbered `trainlm_nano_loop_47m` End-to-End Suite (`feat/nano-loop-clean`)

All notebooks use [`nb_utils.py`](nb_utils.py) to auto-detect `colab` / `kaggle` / `local`, compute exact `gbs = 131,072` batch geometry across `1`/`2`/`4` GPUs, and **discover every HF dataset repo, backup repo, model repo, tokenizer/vocab spec, and upstream checkpoint from `HF_TOKEN` login (`whoami()`)** — zero hardcoded usernames and zero raw secrets printed. Every notebook executes its declared task directly via **Run All** with zero manual boolean toggles or setup edits (cache-safe `importlib.invalidate_caches()` + `sys.modules.pop("nb_utils", None)` + `import nb_utils` ensures pulled helpers always load fresh). Optional run variants use env vars with safe defaults: `TRAINLM_RUN_PROFILE` (`"10b_gate"` default / `"20b"` in `02`–`03`), `TRAINLM_PREF_MODE` (`"simpo"` default in `05`), and `TRAINLM_RLVR_MODE` (`"grpo"` default in `06`).

| # | Notebook | Direct Run-All Task | Direct Colab Link | Deferred Gates |
|---|---|---|---|---|
| **01** | [`01_preflight_and_smoke_test.ipynb`](01_preflight_and_smoke_test.ipynb) | CUDA-13/`cuBLAS`/`sm_120` audit, shard check, `0→20→40` resume + 5-step Stage 2 handoff + `telemetry.jsonl` check | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/01_preflight_and_smoke_test.ipynb) | None |
| **02** | [`02_stage1_pretrain.ipynb`](02_stage1_pretrain.ipynb) | Stage 1 constant-LR `WSO` pretrain (`10b_gate`: `8.5B`/`64,850` steps or `20b`: `17B`/`129,700` steps) + idempotent HF backup repo creation + pinned pre-anneal snapshot | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/02_stage1_pretrain.ipynb) | None |
| **03** | [`03_stage2_anneal.ipynb`](03_stage2_anneal.ipynb) | Stage 2 linear anneal (`3.00e-3 → 0.0`, `1.5B`/`11,444` or `3B`/`22,888` steps) via `--init-optimizer-from` | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/03_stage2_anneal.ipynb) | None |
| **04** | [`04_stage3_sft.ipynb`](04_stage3_sft.ipynb) | Stage 3 SFT (`train_stage.py --stage stage3 --arch-preset trainlm_nano_loop_47m`) with dynamic HF dataset discovery | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/04_stage3_sft.ipynb) | `FIX-10` (if KD enabled) |
| **05** | [`05_stage4_dpo_preference.ipynb`](05_stage4_dpo_preference.ipynb) | Stage 4 Preference (`simpo` / `dpo` / `apo_zero` via `TRAINLM_PREF_MODE`) with `posttrain_stage.py` | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/05_stage4_dpo_preference.ipynb) | None |
| **06** | [`06_stage5_rlvr_posttrain.ipynb`](06_stage5_rlvr_posttrain.ipynb) | Stage 5 RLVR (`grpo` / `opd` / `sdpo` via `TRAINLM_RLVR_MODE`) — **fail-fast `RuntimeError` gate** | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/06_stage5_rlvr_posttrain.ipynb) | **`FIX-18..21` (raises `RuntimeError` until fixed)** |
| **07** | [`07_eval_export_and_hf_release.ipynb`](07_eval_export_and_hf_release.ipynb) | Cross-stage audit, model card, automated sanity-gated private HF model publish (`<namespace>/trainlm-nano-loop-47m`), Android readiness | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/07_eval_export_and_hf_release.ipynb) | `FIX-22..24` (read-only Android notice) |

## Storage & Resume Policy (HF-Only — No Local / No Drive)

- **HF-only persistence (no Google Drive, no persistent local storage):** Do not add or re-enable `USE_GOOGLE_DRIVE` or rely on Colab/Kaggle/CloudRift local disks surviving disconnects.
- **Ephemeral scratch only:** Local disk holds only in-flight shards and active checkpoint work; delete `.zst` archives immediately after decompression (`decompress_zst_tree(..., delete_archive=True)`) and prune old local checkpoints only after verified HF upload (`hf_verify_and_prune_local_checkpoints`: remote path exists + matching byte size).
- **~3–10 min recovery cadence:** Default `save_steps` to match roughly a ~3–10 min loss window (`1000` steps on `4× RTX 5090`, `500` steps on `1×–2× RTX 5090` / slower GPUs, or smoke-measured `TARGET_SAVE_MINUTES = 5`). Keep the last `2` rolling checkpoints on HF; protect `pinned_pre_anneal/`, `final_model/`, `telemetry.jsonl`, and `metrics.jsonl` from deletion.
- **Single authoritative HF uploader:** `scripts/qna/train_stage.py`'s native `HFCheckpointSyncCallback` (`--hf-checkpoint-repo`) is the **sole** checkpoint uploader (never run a notebook checkpoint-upload daemon concurrently). `nb_utils.start_hf_telemetry_watcher()` uploads **only** lightweight telemetry/metrics/logs (~90s) and flushes in `try ... finally` on exit/interrupt/error.
- **Native HF resume & dynamic discovery:** On startup, pull the newest complete checkpoint (`trainer_state.pt` / `manifest.json`) from HF and resume via `--resume-from-checkpoint`. Derive namespace, datasets, runs repo, and model repo from `HF_TOKEN` (`whoami()["name"]`)—never hardcode usernames in notebook code, and never print, log, or commit `HF_TOKEN`, `GH_TOKEN`, or raw `whoami()` dicts. When `HF_TOKEN` is unset in env or Colab/Kaggle Secrets during interactive sessions (including Colab/Jupyter kernels where `sys.stdin.isatty()` is `False`), `load_hf_token()` falls back to hidden `getpass` input and caches it in `os.environ` for the session.
- **Automated gates instead of manual toggles:** Backup and model repos are created idempotently with `hf_ensure_repo(..., private=True)`. Notebook `07` verifies required release artifacts (`model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`) exist and are non-empty before publishing. Notebook `06` fails fast with a `RuntimeError` listing deferred `FIX-18..21` rather than exposing an override flag.

### ~5-Min Recovery Cadence & Worst-Case Loss Window (`gbs = 131,072 tok/step`)

| GPU Tier | Est. Throughput | Default `SAVE_EVERY_STEPS` | Tokens / Save | Worst-Case Loss Window |
|---|---|---|---|---|
| `4× RTX 5090` (DDP) | ~`320k–400k tok/s` | `1000` (`500` optional) | `131.1M` (`65.5M`) | `~5.5–6.8 min` (`~2.7–3.4 min`) |
| `2× RTX 5090` (DDP) | ~`160k–200k tok/s` | `500` | `65.5M` | `~5.5–6.8 min` |
| `1× RTX 5090` | ~`95k–110k tok/s` | `500` | `65.5M` | `~9.9–11.5 min` (use `250` for `~5 min`) |

### Ephemeral Scratch Footprint (After `.zst` Cleanup)
- **Raw decompressed Stage 1 `10b_gate` (`~8.5B` uint16):** `~17 GB` (no doubled `.zst` archive overhead).
- **Raw decompressed Stage 1 `20b` (`~17B` uint16):** `~34 GB`.
- **Stage 2 anneal (`1.5B` / `3B` uint16):** `~3 GB` / `~6 GB`.
- **Active rolling `47M` checkpoint (`KEEP_LOCAL_CKPTS = 1`):** `~0.5–0.7 GB` (`model` + `HybridMuonAdamW` + RNG/cursor).

### Platform Notes
- **Colab:** Uses `/content/TrainLM_runs` and `/content/trainlm_data` as ephemeral scratch only. Never install `flash-attn` on CUDA 13 (`cu13`).
- **Kaggle:** Uses `/kaggle/temp/TrainLM_runs` and `/kaggle/temp/trainlm_data` to stay clear of `/kaggle/working` quota limits.
- **CloudRift / Local multi-GPU:** `build_launch_cmd()` automatically invokes `torchrun --nproc_per_node=<world_size>` when `gpu_count > 1`.

## User training quickstarts

- [Pretrain from scratch](TrainLM_Native_TorchTPU_From_Scratch.ipynb) ([open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/main/notebooks/TrainLM_Native_TorchTPU_From_Scratch.ipynb) · [open in Kaggle](https://kaggle.com/kernels/welcome?src=https://raw.githubusercontent.com/Dhiraj309/TrainLM/main/notebooks/TrainLM_Native_TorchTPU_From_Scratch.ipynb)) uses
  an HF model config and tokenizer, with random weights, continued pretraining,
  raw Hub text, or tokenized HF Dataset splits selected in the public API cell.
  Token input is pinned to the resolved Dataset revision and can be checked
  against a tokenizer vocabulary digest. Resume reloads the same splits. Its
  optional recovery archive includes checkpoints and prepared data and may be
  large or private. The notebook targets experimental single-device native
  TorchTPU and keeps the default smoke budget small.
- [LaughLM-Nano-31M (`V=8,192`) on `TPU v5e-1`](TrainLM_LaughLM_Nano_31M_v5e1.ipynb)
  ([open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/main/notebooks/TrainLM_LaughLM_Nano_31M_v5e1.ipynb))
  trains `LaughLM-Nano-31M` (`~30.7M` params, `V=8,192`, `head_dim=128`,
  `1+2×8+1` looped depth, `t+2` MTP, fused projections) on `TPU v5e-1` via
  the standard `TrainLMTrainer` + `TrainLMTrainingArguments` Python API against
  `Dhiraj45/laughlm-ablation-8k-vs-49k`, then runs held-out Bits-Per-Byte (`BPB`)
  loop-scaling evaluation (`R = 1, 2, 4, 6, 8`) and optionally uploads to HF Hub.
- [Fine-tune text](TrainLM_Text_Fine_Tuning.ipynb) starts from a pretrained
  causal-LM checkpoint and targets CPU or CUDA.

## Runtime and TPU validation

- [v5e-1 single-device probe](TorchTPU_T1_v5e1_Probe.ipynb) checks the
  installed environment, native device discovery, eager training, and optional
  compile/lifecycle behavior.
- [v5e-8 distributed probe](TorchTPU_T1_v5e8_Distributed_Probe.ipynb) checks
  single-host collective startup. It is intended for a suitable v5e-8 runtime.
- [Native single-device trainer smoke](TrainLM_Native_TorchTPU_Single_Device_Training.ipynb)
  checks TrainLM's experimental trainer using a pretrained DistilGPT-2
  checkpoint. It complements the standalone probe and the scratch workflow.
- [v5e-1 epoch evaluation and checkpoint validation](TrainLM_TPU_Epoch_Eval_Save_V5e1.ipynb)
  runs the focused CPU contracts and, on native TorchTPU, all four HF pretraining workflows with fresh-process Transformers reload. It then runs a tiny single-device
  epoch evaluation/checkpoint, and checkpoint-resume check. It prefers native
  TorchTPU when available and can select legacy PyTorch/XLA explicitly. The
  report labels which backend ran; a native run does not validate the XLA path.
- [v5e-1 full validation suite](TrainLM_Colab_v5e1_Full_Validation.ipynb)
  ([open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/main/notebooks/TrainLM_Colab_v5e1_Full_Validation.ipynb))
  provides one toggleable Colab v5e-1 checklist covering T1 probes (eager,
  optional `torch.compile`, and process lifecycle), 4-case GPT-2/Llama HF
  matrices, `trainlm pretrain`/`finetune` CLI workflows, `run_pretraining` and
  `run_finetuning` options (`bf16`, `fp32`, `gradient_checkpointing`,
  `load_best_model_at_end`, `early_stopping_patience`, `streaming=True` resume,
  VM-replacement recovery bundles, `chunked_linear` loss, and opt-in
  `push_to_hub`), and downloads one sanitized JSON evidence report.
- [v5e-1 LLM MFU benchmark](TrainLM_v5e1_MFU_Benchmark.ipynb)
  ([open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/main/notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb))
  runs a focused, standalone LLM training and MFU bottleneck check across
  `SmolLM2-135M`, `SmolLM2-360M`, `Qwen2.5-0.5B`, `Qwen3-0.6B`, and
  `LaughLM-Loop-135M` (including the PR #202 + PR #203 5-config opt-in
  architecture and Pallas Splash `SegmentIds` MFU gate) on a single `TPU v5e-1`
  or `v6e`, exporting pre-import Tier-3 `/tmp/tpu_compile_cache`, separating
  cold Window 1 from steady-state MFU, capturing `torch.profiler` host ops,
  using `jax.vmap` for Splash backward, and preferring XLA-fused `chunked_linear`
  during `torch.compile(backend="tpu")`.
- [LaughLM-Loop TPU pilot](LaughLM_Loop_TPU_Pilot.ipynb)
  ([open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/main/notebooks/LaughLM_Loop_TPU_Pilot.ipynb))
  runs an end-to-end Stage-1 pilot (`scripts/laughlm/stage1_base_30b.py`) on
  TPU with pre-import Tier-3 compile caching and toggleable PR #202 + PR #203
  features (`--deep-init-scale`, `--loop-depth-schedule`, `--doc-boundary-mask`,
  `--use-value-residual`, `--use-qk-norm`, `--use-attn-output-gate`), followed
  by held-out shard `29..30` loop-scaling evaluation (`R=1..8`, saving
  `eval_loop_scaling.json`) and qualitative `R=4` generation timing (`TTFT` and
  decode `tok/s`).

These notebooks collect evidence for their stated scope; CPU runs and
standalone probes do not certify end-to-end TPU training or performance.

## Historical notebook

[TrainLM TPU validation](TrainLM_TPU_Validation.ipynb) records an earlier
PyTorch/XLA workflow. It remains for historical reference and does not validate
the current native TorchTPU path.
