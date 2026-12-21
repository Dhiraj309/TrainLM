# TrainLM Nano-Loop Clean Core (`feat/nano-loop-clean`)

Lean, low-overhead core for training a **nano (`~47M–90M`) from-scratch Looped Transformer (`Prelude -> Core x R -> Coda`)** with a **custom `8K–16K` tied tokenizer (`SuperBPE`/BPE)**, general day-to-day conversation + `<|search|>`/`<|python|>` tool calling, and clean export toward Android (`GGUF` / `ExecuTorch` / `LiteRT-LM`).

## Archive Tags (Removed Code Preserved)
- `archive/moe-phase1` (`7a685d5`): MoE-to-Dense phase 1 baseline.
- `archive/v2-full-moe-rl` (`fdb894c`): Full v2 MoE-to-Dense, 30B/OLMoE/Qwen3-Coder recipes, SDPO/ExOPD/IW-OPD, Helion/2D-parallel, TPU/XLA/Pallas/Liger/LaughLM.

## Kept Core Architecture
- **Model & Loop:** `src/trainlm/model/trainlm/` (`modeling_trainlm.py`, `loop.py`, `attention.py`, `cache.py`, `decoder.py`, `mlp.py`, `rotary.py`, `fused_ops.py`) + `src/trainlm/model/mtp.py` (`Soft-MTP`).
- **Training Engine:** `src/trainlm/api.py`, `src/trainlm/pretraining.py`, `src/trainlm/training/` (`trainer.py`, `scheduler.py`, `performance.py`), `src/trainlm/tasks/chunked_loss.py`, `src/trainlm/optimization/optimizers.py` (`HybridMuonAdamW` 1D `dp`), `src/trainlm/optimization/quantized_training.py` (`--fp8-recipe`).
- **Data:** `src/trainlm/data/` (`manifest.py`, `public.py`, `writer.py` with `uint16`/`uint32` auto-selection, `reader.py`, `cursor.py`, `partition.py`).
- **Q&A & Post-Training:** `scripts/qna/train_stage.py`, `scripts/qna/posttrain_stage.py`, `src/trainlm/qna/` (`posttrain.py`, `data_prep.py`, `tool_loop.py`, `export.py`, `guards.py`, `presets.py`, `tokenizer.py`, `eval_harness.py`), `scripts/qna/eval_baseline.py`, `scripts/qna/verify_serving_targets.py`.
- **CI:** `.github/workflows/qna-tests.yml` & `.github/workflows/ci.yml`.

## Next Milestone
1. `SuperBPE 8K–16K` tied tokenizer preset (`tokenizer.py`, `configuration_trainlm.py`, `presets.py`).
2. `Nano-Loop ~47M` & `Micro-Loop ~90M` presets on `LaughLMLoopForCausalLM` (`loop.py`).
3. Android export path (`GGUF` / `ExecuTorch` / `LiteRT-LM`) in `src/trainlm/qna/export.py`.
