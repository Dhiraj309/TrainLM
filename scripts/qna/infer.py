"""CLI inference and side-by-side checkpoint comparison for TrainLM Q&A models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SIX_DOMAIN_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Science", "Explain why the sky appears blue during midday and red at sunset."),
    ("Q&A", "What are the key differences between TCP and UDP?"),
    ("Python", "Write a Python function to check if a string is a palindrome."),
    ("Math", "A train travels 180 km in 2.5 hours. What is its average speed in km/h?"),
    ("Systems", "Why does flash attention reduce GPU HBM memory traffic compared to standard attention?"),
    ("Narrative", "Write a short opening paragraph about an astronomer discovering an unexpected signal."),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run single-checkpoint or side-by-side inference on TrainLM checkpoints."
    )
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="One or more local checkpoint directories or Hugging Face repo IDs.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        default=None,
        help="Optional tokenizer directory/repo override (defaults to checkpoint dir, then parent dir).",
    )
    parser.add_argument(
        "--prompts-file",
        default=None,
        help="Optional .txt (one prompt per line), .json (list), or .jsonl file.",
    )
    parser.add_argument(
        "--suite",
        choices=("6domain",),
        default=None,
        help="Built-in prompt suite (6domain: Science, Q&A, Python, Math, Systems, Narrative).",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        default=None,
        help="Ad-hoc prompt (may be passed multiple times).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=140)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None, help="Optional device override (e.g. cuda, cpu).")
    parser.add_argument("--output-file", default=None, help="Optional path to save formatted outputs.")
    return parser.parse_args(argv)


def resolve_tokenizer_source(checkpoint: str, tokenizer_dir: str | None = None) -> str:
    if tokenizer_dir is not None:
        return str(tokenizer_dir)
    ckpt_path = Path(checkpoint).expanduser()
    if ckpt_path.is_dir():
        if (ckpt_path / "tokenizer.json").is_file() or (ckpt_path / "tokenizer_config.json").is_file():
            return str(ckpt_path)
        if (ckpt_path.parent / "tokenizer.json").is_file() or (ckpt_path.parent / "tokenizer_config.json").is_file():
            return str(ckpt_path.parent)
    return checkpoint


def load_prompts(args: argparse.Namespace) -> list[tuple[str, str]]:
    prompts: list[tuple[str, str]] = []
    if args.prompt:
        for idx, text in enumerate(args.prompt, start=1):
            prompts.append((f"Prompt {idx}", str(text)))
    if args.prompts_file is not None:
        p = Path(args.prompts_file).expanduser().resolve()
        raw = p.read_text(encoding="utf-8")
        if p.suffix == ".json":
            data = json.loads(raw)
            for idx, item in enumerate(data, start=1):
                if isinstance(item, dict):
                    prompts.append((str(item.get("domain", f"File {idx}")), str(item["prompt"])))
                else:
                    prompts.append((f"File {idx}", str(item)))
        elif p.suffix == ".jsonl":
            for idx, line in enumerate(raw.splitlines(), start=1):
                if not line.strip():
                    continue
                item = json.loads(line)
                prompts.append((str(item.get("domain", f"File {idx}")), str(item["prompt"])))
        else:
            for idx, line in enumerate(raw.splitlines(), start=1):
                if line.strip():
                    prompts.append((f"File {idx}", line.strip()))
    if args.suite == "6domain" or not prompts:
        prompts.extend(SIX_DOMAIN_PROMPTS)
    return prompts


def _load_model_and_tokenizer(checkpoint: str, *, tokenizer_dir: str | None, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok_src = resolve_tokenizer_source(checkpoint, tokenizer_dir)
    tokenizer = AutoTokenizer.from_pretrained(tok_src)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            torch_dtype=dtype,
        )
    except Exception:
        from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM

        model = TrainLMForCausalLM.from_pretrained(checkpoint, torch_dtype=dtype)
    model = model.to(device)
    model.eval()
    return model, tokenizer


def generate_for_prompt(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    *,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    repetition_penalty: float,
    no_repeat_ngram_size: int,
    seed: int,
) -> tuple[str, float, int]:
    import torch

    torch.manual_seed(int(seed))
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    encoded = tokenizer(prompt_text, return_tensors="pt")
    encoded.pop("token_type_ids", None)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    prompt_len = int(encoded["input_ids"].shape[-1])

    do_sample = float(temperature) > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": do_sample,
        "repetition_penalty": float(repetition_penalty),
        "no_repeat_ngram_size": int(no_repeat_ngram_size),
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
        "eos_token_id": tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(**encoded, **gen_kwargs)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)

    new_ids = output_ids[0, prompt_len:]
    num_tokens = int(new_ids.shape[-1])
    text = tokenizer.decode(new_ids, skip_special_tokens=True)
    return text, num_tokens / elapsed, num_tokens


def main(argv: list[str] | None = None) -> int:
    import torch

    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prompts = load_prompts(args)

    loaded = [
        (ckpt, *_load_model_and_tokenizer(ckpt, tokenizer_dir=args.tokenizer_dir, device=device))
        for ckpt in args.checkpoints
    ]

    blocks: list[str] = []
    for domain, prompt_text in prompts:
        lines = [f"=== [{domain}] ===", f"INPUT >>> {prompt_text}"]
        for ckpt, model, tokenizer in loaded:
            text, tok_s, n_tok = generate_for_prompt(
                model,
                tokenizer,
                prompt_text,
                device=device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                seed=args.seed,
            )
            lines.append(f"[{ckpt}] ({n_tok} tok, {tok_s:.1f} tok/s)")
            lines.append(f"OUTPUT >>> {text}")
        block = "\n".join(lines)
        blocks.append(block)
        print(block + "\n", flush=True)

    if args.output_file is not None:
        out_path = Path(args.output_file).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
