# TrainLM notebooks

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
  `1+2×8+1` looped depth, `t+2` MTP, fused projections) on `TPU v5e-1` (`16 GiB` HBM)
  with pre-import Tier-3 compile caching and live Colab log streaming against
  `Dhiraj45/laughlm-ablation-8k-vs-49k`, then runs held-out Bits-Per-Byte (`BPB`)
  loop-scaling evaluation across `R = 1, 2, 4, 6, 8` and optionally uploads to HF Hub.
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
