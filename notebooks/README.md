# TrainLM notebooks

## Numbered `trainlm_nano_loop_47m` End-to-End Suite (`feat/nano-loop-clean`)

All notebooks use [`nb_utils.py`](nb_utils.py) to auto-detect `colab` / `kaggle` / `local`, compute exact `gbs = 131,072` batch geometry across `1`/`2`/`4` GPUs, and **discover every HF dataset repo, backup repo, model repo, tokenizer/vocab spec, and upstream checkpoint from `HF_TOKEN` login (`whoami()`)** — zero hardcoded usernames and zero raw secrets printed. All mutating toggles default to `False`.

| # | Notebook | Stage / Purpose | Direct Colab Link | Deferred Gates |
|---|---|---|---|---|
| **01** | [`01_preflight_and_smoke_test.ipynb`](01_preflight_and_smoke_test.ipynb) | CUDA-13/`cuBLAS`/`sm_120` audit, shard check, `0→20→40` resume + 5-step Stage 2 handoff + `telemetry.jsonl` check | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/01_preflight_and_smoke_test.ipynb) | None |
| **02** | [`02_stage1_pretrain.ipynb`](02_stage1_pretrain.ipynb) | Stage 1 constant-LR `WSO` pretrain (`10b_gate`: `8.5B`/`64,850` steps or `20b`: `17B`/`129,700` steps) + pinned pre-anneal snapshot | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/02_stage1_pretrain.ipynb) | None |
| **03** | [`03_stage2_anneal.ipynb`](03_stage2_anneal.ipynb) | Stage 2 linear anneal (`3.00e-3 → 0.0`, `1.5B`/`11,444` or `3B`/`22,888` steps) via `--init-optimizer-from` | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/03_stage2_anneal.ipynb) | None |
| **04** | [`04_stage3_sft.ipynb`](04_stage3_sft.ipynb) | Stage 3 SFT (`train_stage.py --stage stage3 --arch-preset trainlm_nano_loop_47m`) | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/04_stage3_sft.ipynb) | `FIX-10` (if KD enabled) |
| **05** | [`05_stage4_dpo_preference.ipynb`](05_stage4_dpo_preference.ipynb) | Optional Stage 4 Preference (`simpo` / `dpo` / `apo_zero`) via `posttrain_stage.py` | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/05_stage4_dpo_preference.ipynb) | None |
| **06** | [`06_stage5_rlvr_posttrain.ipynb`](06_stage5_rlvr_posttrain.ipynb) | Optional Stage 5 RLVR (`grpo` / `opd` / `sdpo`) — **hard-gated** | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/06_stage5_rlvr_posttrain.ipynb) | **`FIX-18..21` (`ALLOW_DEFERRED_BLOCKERS=False`)** |
| **07** | [`07_eval_export_and_hf_release.ipynb`](07_eval_export_and_hf_release.ipynb) | Cross-stage audit, model card, private HF model publish (`<namespace>/trainlm-nano-loop-47m`), Android readiness | [Open in Colab](https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/feat/nano-loop-clean/notebooks/07_eval_export_and_hf_release.ipynb) | `FIX-22..24` (read-only Android notice) |

### Platform & HF Discovery Notes
- **Colab:** Set `USE_GOOGLE_DRIVE = True` only if you want run logs persisted to `/content/drive/MyDrive/TrainLM_runs`. Never install `flash-attn` on CUDA 13 (`cu13`).
- **Kaggle:** Keep decompressed shards in `/kaggle/temp/trainlm_data` (automatically selected by `nb_utils.resolve_work_paths`) and enable `ENABLE_HF_CKPT_SYNC = True` so rolling checkpoints sync to `<namespace>/nano-pretrain-20b-runs`.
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
