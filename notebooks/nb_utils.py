"""Shared helpers for TrainLM numbered Colab / Kaggle / Jupyter notebooks.

Design invariants:
- Never hardcode any Hugging Face namespace/username.
- Never print, echo, log, or return raw tokens or full ``whoami()`` dicts.
- Never install ``flash-attn`` on CUDA 13 (``cu13``).
- Pure Python stdlib + lazy-imported optional packages (``torch``, ``huggingface_hub``,
  ``zstandard``, ``matplotlib``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import getpass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence

GLOBAL_BATCH_TOKENS = 131_072
DEFAULT_SEQ_LEN = 2048
CHECKPOINT_MARKERS = ("trainer_state.pt", "manifest.json")
ROLLING_CKPT_RE = re.compile(r"^checkpoint-(\d+)$")
_SECRET_ENV_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")


# ---------------------------------------------------------------------------
# 1. Runtime, hardware, disk, and batch-geometry detection
# ---------------------------------------------------------------------------


def detect_runtime_env() -> str:
    """Return ``'colab'``, ``'kaggle'``, or ``'local'``."""
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        return "colab"
    try:
        import google.colab  # type: ignore[import-not-found]  # noqa: F401

        return "colab"
    except Exception:
        pass
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").is_dir():
        return "kaggle"
    return "local"


def resolve_work_paths(
    *,
    env_name: str | None = None,
    project_name: str = "TrainLM_runs",
) -> dict[str, Path]:
    """Return ephemeral scratch paths (``runs_root``, ``data_root``, ``cache_root``, ``logs_root``).

    Storage policy: HF-only persistence. Local disk is strictly ephemeral scratch
    (no Google Drive mounting or persistent local storage assumptions).
    """
    env = env_name or detect_runtime_env()
    if env == "colab":
        runs_root = Path("/content") / project_name
        data_root = Path("/content/trainlm_data")
        cache_root = Path("/content/hf_cache")
    elif env == "kaggle":
        runs_root = Path("/kaggle/temp") / project_name
        data_root = Path("/kaggle/temp/trainlm_data")
        cache_root = Path("/kaggle/temp/hf_cache")
    else:
        runs_root = Path.cwd() / "runs" / project_name
        data_root = Path.cwd() / "data"
        cache_root = Path.cwd() / ".hf_cache"

    logs_root = runs_root / "logs"
    for p in (runs_root, data_root, cache_root, logs_root):
        p.mkdir(parents=True, exist_ok=True)
    return {
        "env": Path(env),
        "runs_root": runs_root,
        "data_root": data_root,
        "cache_root": cache_root,
        "logs_root": logs_root,
    }


def _parse_version_tuple(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return ()
    parts = re.findall(r"\d+", str(raw))
    return tuple(int(x) for x in parts[:3])


def _probe_nvidia_driver() -> tuple[str | None, int | None]:
    if shutil.which("nvidia-smi") is None:
        return None, None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5.0,
        ).strip()
        if not out:
            return None, None
        ver = out.splitlines()[0].strip()
        major = int(ver.split(".")[0]) if ver.split(".")[0].isdigit() else None
        return ver, major
    except Exception:
        return None, None


def _probe_cublas_version() -> str | None:
    try:
        import torch

        cublas_ver = getattr(torch.backends.cuda, "cublas_version", None)
        if callable(cublas_ver):
            return str(cublas_ver())
    except Exception:
        pass
    try:
        import nvidia.cublas  # type: ignore[import-not-found]

        return str(getattr(nvidia.cublas, "__version__", None) or "")
    except Exception:
        pass
    return None


def inspect_hardware_and_env(*, print_report: bool = True) -> dict[str, Any]:
    """Audit runtime, GPUs, SM capability, driver, CUDA/cuBLAS, optional kernels, RAM, and disk."""
    env = detect_runtime_env()
    info: dict[str, Any] = {
        "env": env,
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "gpu_count": 0,
        "gpus": [],
        "min_vram_gb": 0.0,
        "is_sm120": False,
        "driver_version": None,
        "driver_major": None,
        "torch_version": None,
        "cuda_version": None,
        "cublas_version": None,
        "packages": {},
        "warnings": [],
    }
    driver_ver, driver_major = _probe_nvidia_driver()
    info["driver_version"] = driver_ver
    info["driver_major"] = driver_major

    for pkg in ("triton", "quack", "cut_cross_entropy", "torchao", "zstandard", "huggingface_hub", "transformers"):
        try:
            mod = __import__(pkg)
            info["packages"][pkg] = str(getattr(mod, "__version__", "installed"))
        except Exception:
            info["packages"][pkg] = None

    try:
        import torch

        info["torch_version"] = str(torch.__version__)
        info["cuda_version"] = str(torch.version.cuda) if torch.version.cuda else None
        info["cublas_version"] = _probe_cublas_version()
        if torch.cuda.is_available():
            count = int(torch.cuda.device_count())
            info["gpu_count"] = count
            vrams: list[float] = []
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                vram_gb = round(props.total_memory / (1024.0**3), 2)
                sm = f"{props.major}.{props.minor}"
                vrams.append(vram_gb)
                info["gpus"].append({"index": idx, "name": props.name, "vram_gb": vram_gb, "sm": sm})
                if props.major == 12 and props.minor == 0:
                    info["is_sm120"] = True
            info["min_vram_gb"] = min(vrams) if vrams else 0.0
    except Exception as exc:
        info["warnings"].append(f"torch inspection failed: {type(exc).__name__}")

    if info["is_sm120"]:
        cuda_t = _parse_version_tuple(info["cuda_version"])
        if cuda_t and cuda_t[0] < 13:
            info["warnings"].append(
                f"SM120 (Blackwell) detected with CUDA {info['cuda_version']}; upgrade to CUDA 13.x "
                "(cu130 or cu132 on driver >=580). Do NOT install flash-attn on cu13."
            )
        cublas_t = _parse_version_tuple(info["cublas_version"])
        if cublas_t and cublas_t < (13, 6, 1):
            info["warnings"].append(
                f"cuBLAS {info['cublas_version']} < 13.6.1 on SM120 (risk of strided-batched IMA, vllm#70328)."
            )
    if driver_major is not None and driver_major < 580 and info["is_sm120"]:
        info["warnings"].append(f"NVIDIA driver {driver_ver} < 580; CUDA 13.x wheels typically require driver >= 580.")
    if info["packages"].get("zstandard") is None and shutil.which("zstd") is None:
        info["warnings"].append("Neither python 'zstandard' nor 'zstd' CLI is installed; needed for .zst shard decompression.")

    # Disk space check
    check_path = Path("/kaggle/working") if env == "kaggle" else Path.cwd()
    du = shutil.disk_usage(check_path)
    info["disk_free_gb"] = round(du.free / (1024.0**3), 2)
    info["disk_total_gb"] = round(du.total / (1024.0**3), 2)
    if env == "kaggle" and info["disk_free_gb"] < 15.0:
        info["warnings"].append(
            f"Kaggle /kaggle/working free space is {info['disk_free_gb']:.1f} GiB; keep shards in /kaggle/temp and sync checkpoints to HF."
        )

    if print_report:
        print(f"[env] runtime={env} python={info['python']} torch={info['torch_version']} cuda={info['cuda_version']} cublas={info['cublas_version']}")
        print(f"[env] driver={driver_ver} gpus={info['gpu_count']} sm120={info['is_sm120']} disk_free={info['disk_free_gb']:.1f}/{info['disk_total_gb']:.1f} GiB")
        for g in info["gpus"]:
            print(f"  GPU {g['index']}: {g['name']} | {g['vram_gb']:.1f} GiB | SM {g['sm']}")
        print("[env] optional:", ", ".join(f"{k}={v or 'absent'}" for k, v in info["packages"].items()))
        for w in info["warnings"]:
            print(f"[WARNING] {w}")
    return info


def compute_batch_geometry(
    *,
    gpu_count: int,
    min_vram_gb: float,
    seq_len: int = DEFAULT_SEQ_LEN,
    global_batch_tokens: int = GLOBAL_BATCH_TOKENS,
    micro_batch_override: int | None = None,
    grad_accum_override: int | None = None,
) -> dict[str, int]:
    """Compute exact ``world_size * mb * ga * seq_len == global_batch_tokens`` geometry."""
    world_size = max(1, int(gpu_count))
    if micro_batch_override is not None:
        mb = int(micro_batch_override)
    elif min_vram_gb >= 24.0:
        mb = 16
    elif min_vram_gb >= 12.0:
        mb = 8
    else:
        mb = 4

    denom = world_size * mb * int(seq_len)
    if grad_accum_override is not None:
        ga = int(grad_accum_override)
    else:
        if global_batch_tokens % denom != 0:
            for cand in (16, 8, 4, 2, 1):
                if global_batch_tokens % (world_size * cand * int(seq_len)) == 0:
                    mb = cand
                    denom = world_size * mb * int(seq_len)
                    break
        ga = max(1, global_batch_tokens // denom)

    actual_gbs = world_size * mb * ga * int(seq_len)
    if actual_gbs != global_batch_tokens:
        raise ValueError(
            f"Batch geometry mismatch: world_size={world_size} * mb={mb} * ga={ga} * seq_len={seq_len} "
            f"= {actual_gbs} != {global_batch_tokens}."
        )
    return {
        "world_size": world_size,
        "micro_batch_size": mb,
        "gradient_accumulation_steps": ga,
        "seq_len": int(seq_len),
        "global_batch_tokens": actual_gbs,
    }


# ---------------------------------------------------------------------------
# 2. Secure token loading & HF login metadata / asset auto-discovery
# ---------------------------------------------------------------------------


def _has_interactive_ipython() -> bool:
    """Return True if running inside an active IPython/Jupyter kernel."""
    try:
        ip = get_ipython()  # type: ignore[name-defined]  # noqa: F821
    except NameError:
        try:
            from IPython import get_ipython as _get_ipython  # type: ignore[import-not-found]

            ip = _get_ipython()
        except Exception:
            return False
    except Exception:
        return False
    return ip is not None


def _is_non_interactive_batch(env: str) -> bool:
    if os.environ.get("CI", "").strip().lower() in {"1", "true"}:
        return True
    if env == "kaggle" and os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "").strip().lower() == "batch":
        return True
    return False


def _can_prompt_interactively(env: str) -> bool:
    if _is_non_interactive_batch(env):
        return False
    if env == "colab":
        return True
    if _has_interactive_ipython():
        return True
    return bool(sys.stdin is not None and sys.stdin.isatty())


def load_hf_token(
    env_var: str = "HF_TOKEN",
    *,
    required: bool = True,
    env_name: str | None = None,
    interactive: bool = True,
) -> str | None:
    """Load ``HF_TOKEN`` (or ``env_var``) securely without ever printing or echoing it.

    Resolution order:
    1. Environment variable ``env_var`` (plus ``HUGGING_FACE_HUB_TOKEN`` alias when ``env_var == "HF_TOKEN"``).
    2. Colab ``google.colab.userdata.get(...)`` (catches missing/unshared/timeout errors).
    3. Kaggle ``kaggle_secrets.UserSecretsClient().get_secret(...)`` (catches missing/backend errors).
    4. Hidden ``getpass.getpass(...)`` prompt when ``interactive=True`` and running interactively
       (including Colab/Jupyter kernels where ``sys.stdin.isatty()`` is ``False``).

    Caches resolved tokens into ``os.environ[env_var]`` so subsequent cells/subprocesses reuse them.
    """
    keys = (env_var, "HUGGING_FACE_HUB_TOKEN") if env_var == "HF_TOKEN" else (env_var,)

    for key in keys:
        val = os.environ.get(key)
        if val and val.strip():
            token = val.strip()
            os.environ[env_var] = token
            return token

    env = env_name or detect_runtime_env()
    if env == "colab":
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            for key in keys:
                try:
                    val = userdata.get(key)
                except Exception:
                    continue
                if val and str(val).strip():
                    token = str(val).strip()
                    os.environ[env_var] = token
                    return token
        except Exception:
            pass
    elif env == "kaggle":
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

            client = UserSecretsClient()
            for key in keys:
                try:
                    val = client.get_secret(key)
                except Exception:
                    continue
                if val and str(val).strip():
                    token = str(val).strip()
                    os.environ[env_var] = token
                    return token
        except Exception:
            pass

    if not required:
        return None
    if _is_non_interactive_batch(env):
        if env == "kaggle":
            raise RuntimeError(
                f"{env_var} secret is missing in non-interactive Kaggle batch mode. "
                f"Add '{env_var}' in Kaggle Notebook Secrets."
            )
        raise RuntimeError(
            f"{env_var} is missing in non-interactive CI environment. "
            f"Set '{env_var}' in environment variables."
        )
    if interactive and _can_prompt_interactively(env):
        try:
            raw = getpass.getpass(f"Enter {env_var} (hidden input): ")
        except (EOFError, KeyboardInterrupt) as exc:
            raise RuntimeError(
                f"Interactive {env_var} input was cancelled or unavailable. "
                f"Set '{env_var}' in environment variables or Colab/Kaggle Secrets."
            ) from exc
        except Exception as exc:
            if type(exc).__name__ == "StdinNotImplementedError":
                raise RuntimeError(
                    f"Interactive stdin is unavailable for {env_var} prompt. "
                    f"Set '{env_var}' in environment variables or Colab/Kaggle Secrets."
                ) from exc
            raise
        token = (raw or "").strip()
        if not token:
            raise RuntimeError(
                f"Empty {env_var} provided. Provide a valid token via prompt, "
                "environment variable, or Colab/Kaggle Secrets."
            )
        os.environ[env_var] = token
        return token

    raise RuntimeError(
        f"{env_var} not found in env, Colab userdata, or Kaggle Secrets "
        "(and interactive prompting is disabled or unavailable)."
    )


@dataclass
class TrainLMHFContext:
    """Resolved HF namespace, repositories, and remote JSON metadata (no secrets)."""

    hf_user: str
    orgs: list[str]
    namespace: str
    datasets: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    stage1_dataset_repo: str | None = None
    stage2_dataset_repo: str | None = None
    sft_dataset_candidates: list[str] = field(default_factory=list)
    dpo_dataset_candidates: list[str] = field(default_factory=list)
    rlvr_dataset_candidates: list[str] = field(default_factory=list)
    runs_repo: str = ""
    model_repo: str = ""
    tokenizer_meta: dict[str, Any] = field(default_factory=dict)
    val_holdout_stats: dict[str, Any] = field(default_factory=dict)
    stage1_manifest_summary: dict[str, Any] = field(default_factory=dict)
    stage2_manifest_summary: dict[str, Any] = field(default_factory=dict)


def _match_dataset_repo(datasets: Sequence[str], keywords: Sequence[str]) -> str | None:
    lowered = [(repo, repo.lower()) for repo in datasets]
    for kw in keywords:
        for repo, low in lowered:
            if kw in low:
                return repo
    return None


def _try_fetch_json(api: Any, repo_id: str, candidates: Sequence[str], token: str) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    for filename in candidates:
        try:
            local = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                token=token,
            )
            data = json.loads(Path(local).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return {}


def discover_trainlm_hf_context(
    token: str,
    *,
    namespace: str | None = None,
    runs_repo_name: str = "nano-pretrain-20b-runs",
    model_repo_name: str = "trainlm-nano-loop-47m",
    print_inventory: bool = True,
) -> TrainLMHFContext:
    """Discover all TrainLM datasets, models, and metadata directly from ``HF_TOKEN`` ``whoami()``.

    Extracts ONLY safe fields (``name``, org names) and never prints raw dicts or tokens.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    who = api.whoami(token=token)
    hf_user = str(who.get("name", "")).strip()
    if not hf_user:
        raise RuntimeError("HF whoami() did not return an account name.")
    raw_orgs = who.get("orgs") or []
    orgs = [str(o.get("name", "")).strip() for o in raw_orgs if isinstance(o, dict) and o.get("name")]
    resolved_ns = str(namespace).strip() if namespace else hf_user

    datasets = sorted(str(d.id) for d in api.list_datasets(author=resolved_ns, token=token))
    models = sorted(str(m.id) for m in api.list_models(author=resolved_ns, token=token))

    stage1_repo = _match_dataset_repo(datasets, ("nano-pretrain-20b-stage1", "pretrain-20b-stage1", "stage1"))
    stage2_repo = _match_dataset_repo(datasets, ("nano-anneal-3b", "anneal-3b", "stage2-anneal", "anneal"))
    sft_cands = [d for d in datasets if any(k in d.lower() for k in ("sft", "stage3", "chat", "instruct"))]
    dpo_cands = [d for d in datasets if any(k in d.lower() for k in ("dpo", "simpo", "apo", "pref", "stage4"))]
    rlvr_cands = [d for d in datasets if any(k in d.lower() for k in ("rlvr", "grpo", "sdpo", "tool", "stage5"))]

    ctx = TrainLMHFContext(
        hf_user=hf_user,
        orgs=orgs,
        namespace=resolved_ns,
        datasets=datasets,
        models=models,
        stage1_dataset_repo=stage1_repo,
        stage2_dataset_repo=stage2_repo,
        sft_dataset_candidates=sft_cands,
        dpo_dataset_candidates=dpo_cands,
        rlvr_dataset_candidates=rlvr_cands,
        runs_repo=f"{resolved_ns}/{runs_repo_name}",
        model_repo=f"{resolved_ns}/{model_repo_name}",
    )

    if stage1_repo:
        ctx.tokenizer_meta = _try_fetch_json(
            api,
            stage1_repo,
            ("tokenizer_v2/qna_special_tokens.json", "qna_special_tokens.json"),
            token,
        )
        ctx.val_holdout_stats = _try_fetch_json(
            api,
            stage1_repo,
            ("validation/val_holdout_stats.json", "val_holdout_stats.json", "val_meta.json"),
            token,
        )
        ctx.stage1_manifest_summary = _try_fetch_json(
            api,
            stage1_repo,
            ("domain_stats.json", "manifest.json", "train/manifest.json"),
            token,
        )
    if stage2_repo:
        ctx.stage2_manifest_summary = _try_fetch_json(
            api,
            stage2_repo,
            ("domain_stats.json", "manifest.json", "train/manifest.json"),
            token,
        )

    if print_inventory:
        print(f"[hf] authenticated user={hf_user} namespace={resolved_ns} orgs={orgs}")
        print(f"[hf] discovered {len(datasets)} datasets, {len(models)} models under '{resolved_ns}':")
        print(f"  stage1_dataset_repo : {ctx.stage1_dataset_repo}")
        print(f"  stage2_dataset_repo : {ctx.stage2_dataset_repo}")
        print(f"  runs_repo (backup)  : {ctx.runs_repo} ({'exists' if ctx.runs_repo in datasets else 'not yet created'})")
        print(f"  model_repo (release): {ctx.model_repo} ({'exists' if ctx.model_repo in models else 'not yet created'})")
        print(f"  sft_candidates      : {ctx.sft_dataset_candidates}")
        print(f"  dpo_candidates      : {ctx.dpo_dataset_candidates}")
        print(f"  rlvr_candidates     : {ctx.rlvr_dataset_candidates}")
        if ctx.tokenizer_meta:
            print(
                f"  tokenizer_meta      : vocab_size={ctx.tokenizer_meta.get('vocab_size')} "
                f"version={ctx.tokenizer_meta.get('tokenizer_version') or ctx.tokenizer_meta.get('version')}"
            )
    return ctx


# ---------------------------------------------------------------------------
# 3. Checkpoints, HF restore/sync, and .zst staging
# ---------------------------------------------------------------------------


def is_complete_checkpoint_dir(path: Path) -> bool:
    """Return True only when a checkpoint dir contains a verified completion marker."""
    if not path.is_dir() or path.is_symlink():
        return False
    return any((path / marker).is_file() for marker in CHECKPOINT_MARKERS)


def find_latest_complete_checkpoint(run_dir: str | Path) -> tuple[int | None, Path | None]:
    """Return ``(step, path)`` for the newest complete ``checkpoint-<step>`` dir."""
    root = Path(run_dir)
    if not root.is_dir():
        return None, None
    best: tuple[int, Path] | None = None
    for child in root.iterdir():
        m = ROLLING_CKPT_RE.match(child.name)
        if m is None or not is_complete_checkpoint_dir(child):
            continue
        step = int(m.group(1))
        if best is None or step > best[0]:
            best = (step, child)
    return (best[0], best[1]) if best is not None else (None, None)


def _list_remote_checkpoint_steps(repo_id: str, subdir: str, token: str) -> list[tuple[int, str]]:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    prefix = subdir.strip("/") + "/" if subdir.strip("/") else ""
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", token=token)
    except Exception:
        return []
    found: set[tuple[int, str]] = set()
    for rel in files:
        if not rel.startswith(prefix):
            continue
        tail = rel[len(prefix):]
        parts = tail.split("/")
        if len(parts) < 2:
            continue
        m = ROLLING_CKPT_RE.match(parts[0])
        if m and parts[1] in CHECKPOINT_MARKERS:
            found.add((int(m.group(1)), f"{prefix}{parts[0]}"))
    return sorted(found, key=lambda item: item[0])


def hf_restore_latest_checkpoint(
    repo_id: str,
    subdir: str,
    local_dir: str | Path,
    *,
    token: str,
) -> tuple[int | None, Path | None]:
    """Pull the newest complete remote checkpoint if strictly newer than local."""
    from huggingface_hub import snapshot_download

    target = Path(local_dir)
    target.mkdir(parents=True, exist_ok=True)
    local_step, local_path = find_latest_complete_checkpoint(target)
    remote_steps = _list_remote_checkpoint_steps(repo_id, subdir, token)
    if not remote_steps:
        return local_step, local_path
    remote_step, remote_prefix = remote_steps[-1]
    if local_step is not None and local_step >= remote_step:
        print(f"[resume] Local checkpoint step {local_step} >= remote step {remote_step}; keeping local.")
        return local_step, local_path

    print(f"[resume] Pulling remote checkpoint step {remote_step} from {repo_id}/{remote_prefix}...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=[f"{remote_prefix}/**", f"{subdir.strip('/')}/*.jsonl"],
        local_dir=str(target.parent if subdir.strip("/") else target),
        token=token,
    )
    pulled_dir = target / f"checkpoint-{remote_step}"
    if is_complete_checkpoint_dir(pulled_dir):
        return remote_step, pulled_dir
    return find_latest_complete_checkpoint(target)


def hf_restore_upstream_artifact(
    repo_id: str,
    subdir: str,
    local_dir: str | Path,
    *,
    token: str,
) -> Path | None:
    """Download an upstream stage artifact (e.g., ``pinned_pre_anneal/`` or ``final_model/``)."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi(token=token)
    clean_sub = subdir.strip("/")
    try:
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", token=token)
    except Exception:
        return None
    if not any(f.startswith(clean_sub + "/") for f in files):
        return None
    target = Path(local_dir)
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=[f"{clean_sub}/**"],
        local_dir=str(target),
        token=token,
    )
    out = target / clean_sub
    return out if out.is_dir() else None


def hf_ensure_repo(
    repo_id: str,
    *,
    token: str,
    repo_type: str = "dataset",
    private: bool = True,
) -> str:
    """Create a private HF repo only when explicitly called by a gated toggle."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=True)
    return repo_id


def recommended_save_steps(
    *,
    gpu_count: int = 1,
    measured_tokens_per_sec: float | None = None,
    target_minutes: float = 5.0,
    global_batch_tokens: int = GLOBAL_BATCH_TOKENS,
) -> int:
    """Return a ~3-10 minute recovery checkpoint cadence in optimizer steps."""
    if measured_tokens_per_sec is not None and measured_tokens_per_sec > 0:
        raw = (float(measured_tokens_per_sec) * float(target_minutes) * 60.0) / float(global_batch_tokens)
        if raw >= 750:
            return max(500, int(round(raw / 500.0)) * 500)
        return max(100, int(round(raw / 100.0)) * 100)
    if int(gpu_count) >= 4:
        return 1000
    return 500


def hf_verify_and_prune_local_checkpoints(
    run_dir: str | Path,
    repo_id: str,
    remote_subdir: str,
    *,
    token: str,
    keep_local: int = 1,
) -> list[str]:
    """Delete older local rolling checkpoints ONLY after remote existence + byte-size verification."""
    from huggingface_hub import HfApi

    root = Path(run_dir)
    if not root.is_dir():
        return []
    clean_sub = remote_subdir.strip("/")
    api = HfApi(token=token)
    try:
        tree = list(
            api.list_repo_tree(
                repo_id=repo_id,
                repo_type="dataset",
                path_in_repo=clean_sub,
                recursive=True,
                token=token,
            )
        )
    except Exception:
        return []

    remote_sizes: dict[str, int] = {}
    for entry in tree:
        rpath = getattr(entry, "rfilename", None) or getattr(entry, "path", None)
        size = getattr(entry, "size", None)
        if rpath and isinstance(size, int):
            remote_sizes[str(rpath)] = size

    local_ckpts: list[tuple[int, Path]] = []
    for child in root.iterdir():
        m = ROLLING_CKPT_RE.match(child.name)
        if m is not None and is_complete_checkpoint_dir(child):
            local_ckpts.append((int(m.group(1)), child))
    local_ckpts.sort(key=lambda item: item[0])

    if len(local_ckpts) <= max(0, int(keep_local)):
        return []

    candidates = local_ckpts[:-keep_local] if keep_local > 0 else local_ckpts
    pruned: list[str] = []
    for _, ckpt_dir in candidates:
        marker_file = next(
            (ckpt_dir / m for m in CHECKPOINT_MARKERS if (ckpt_dir / m).is_file()),
            None,
        )
        if marker_file is None:
            continue
        expected_rpath = f"{clean_sub}/{ckpt_dir.name}/{marker_file.name}"
        remote_size = remote_sizes.get(expected_rpath)
        local_size = marker_file.stat().st_size
        if remote_size is not None and remote_size == local_size:
            shutil.rmtree(ckpt_dir, ignore_errors=True)
            pruned.append(str(ckpt_dir))
    return pruned


def start_hf_telemetry_watcher(
    *,
    run_dir: str | Path,
    repo_id: str,
    remote_subdir: str,
    token: str,
    log_path: str | Path | None = None,
    poll_seconds: float = 90.0,
) -> tuple[threading.Event, threading.Thread, Callable[[], None]]:
    """Lightweight daemon uploading ONLY telemetry/metrics/logs (never checkpoints!).

    Single-uploader rule: ``scripts/qna/train_stage.py``'s ``HFCheckpointSyncCallback``
    is the sole authoritative checkpoint uploader, preventing HF commit races.
    Returns ``(stop_event, thread, final_sync_fn)`` for ``try ... finally`` flush.
    """
    from huggingface_hub import HfApi

    root = Path(run_dir)
    clean_sub = remote_subdir.strip("/")
    api = HfApi(token=token)
    stop_event = threading.Event()
    extra_log = Path(log_path) if log_path is not None else None

    def _sync_once() -> None:
        files_to_sync: list[tuple[Path, str]] = []
        if root.is_dir():
            for name in (
                "telemetry.jsonl",
                "metrics.jsonl",
                "val_bpb.json",
                "val_bpb_history.jsonl",
                "run_config.resolved.yaml",
            ):
                fp = root / name
                if fp.is_file():
                    files_to_sync.append((fp, f"{clean_sub}/{name}"))
        if extra_log is not None and extra_log.is_file():
            files_to_sync.append((extra_log, f"{clean_sub}/logs/{extra_log.name}"))
        for local_fp, remote_fp in files_to_sync:
            try:
                api.upload_file(
                    path_or_fileobj=str(local_fp),
                    path_in_repo=remote_fp,
                    repo_id=repo_id,
                    repo_type="dataset",
                    commit_message=f"Sync {local_fp.name}",
                )
            except Exception as exc:
                print(f"[hf-telemetry] skipped {local_fp.name}: {type(exc).__name__}")

    def _loop() -> None:
        while not stop_event.wait(poll_seconds):
            _sync_once()

    thread = threading.Thread(target=_loop, name="trainlm-hf-telemetry", daemon=True)
    thread.start()

    def _final_sync() -> None:
        stop_event.set()
        thread.join(timeout=15.0)
        _sync_once()

    return stop_event, thread, _final_sync


def decompress_zst_tree(directory: str | Path, *, delete_archive: bool = True) -> int:
    """Idempotently decompress all ``*.zst`` files and optionally remove archives immediately."""
    root = Path(directory)
    if not root.is_dir():
        return 0
    zstd_mod = None
    try:
        import zstandard as zstd_mod  # type: ignore[import-not-found]
    except Exception:
        zstd_mod = None

    count = 0
    for src in sorted(root.rglob("*.zst")):
        dst = src.with_suffix("")
        if not (dst.is_file() and dst.stat().st_size > 0):
            if zstd_mod is not None:
                dctx = zstd_mod.ZstdDecompressor()
                with src.open("rb") as fin, dst.open("wb") as fout:
                    dctx.copy_stream(fin, fout)
                count += 1
            elif shutil.which("zstd") is not None:
                subprocess.check_call(["zstd", "-d", "--keep", "-f", str(src), "-o", str(dst)])
                count += 1
            else:
                raise RuntimeError("Decompressing .zst shards requires 'zstandard' package or 'zstd' CLI.")
        if delete_archive and dst.is_file() and dst.stat().st_size > 0:
            try:
                src.unlink()
            except OSError:
                pass
    return count


# ---------------------------------------------------------------------------
# 4. Launch, streaming, and plotting helpers
# ---------------------------------------------------------------------------


def build_launch_cmd(
    script_path: str | Path,
    args: Sequence[str],
    *,
    world_size: int = 1,
) -> list[str]:
    """Use ``torchrun --nproc_per_node=<world_size>`` for multi-GPU, else ``sys.executable``."""
    ws = max(1, int(world_size))
    if ws > 1:
        return ["torchrun", f"--nproc_per_node={ws}", str(script_path), *[str(a) for a in args]]
    return [sys.executable, str(script_path), *[str(a) for a in args]]


def stream_subprocess(
    cmd: Sequence[str],
    *,
    cwd: str | Path | None = None,
    log_path: str | Path | None = None,
    hf_token: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> int:
    """Run a command with live line-by-line streaming, keeping tokens strictly in env."""
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "4")
    if hf_token:
        env["HF_TOKEN"] = hf_token
    if extra_env:
        env.update(extra_env)

    safe_cmd = [str(c) for c in cmd]
    for tok in _SECRET_ENV_KEYS:
        secret = env.get(tok)
        if secret:
            safe_cmd = [c.replace(secret, "***") for c in safe_cmd]
    print("[exec]", " ".join(safe_cmd), flush=True)

    fh = None
    if log_path is not None:
        lp = Path(log_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        fh = lp.open("a", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if fh is not None:
                fh.write(line)
                fh.flush()
        return int(proc.wait())
    finally:
        if fh is not None:
            fh.close()


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except json.JSONDecodeError:
            continue
    return rows


def plot_training_curves(
    telemetry_path: str | Path,
    *,
    val_bpb_history_path: str | Path | None = None,
    title: str = "TrainLM Run Curves",
) -> None:
    """Plot loss, val_bpb, lr, gnorm, tokens_per_sec, and mfu_bf16_pct cleanly."""
    rows = load_jsonl(telemetry_path)
    if not rows:
        print(f"[plot] No telemetry rows found at {telemetry_path}")
        return
    try:
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except Exception:
        print(f"[plot] matplotlib unavailable; last row: {rows[-1]}")
        return

    steps = [r.get("step", i) for i, r in enumerate(rows)]
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    fig.suptitle(title)

    def _series(key: str) -> list[float]:
        out: list[float] = []
        for r in rows:
            val = r.get(key)
            out.append(float(val) if isinstance(val, (int, float)) else float("nan"))
        return out

    axes[0, 0].plot(steps, _series("train_loss"))
    axes[0, 0].set_title("train_loss")
    if val_bpb_history_path and Path(val_bpb_history_path).is_file():
        vrows = load_jsonl(val_bpb_history_path)
        axes[0, 1].plot([r.get("step", i) for i, r in enumerate(vrows)], [r.get("val_bpb", float("nan")) for r in vrows])
    axes[0, 1].set_title("val_bpb")
    lr_vals = []
    for r in rows:
        lg = r.get("lr_groups")
        lr_vals.append(float(lg.get("group_0", float("nan"))) if isinstance(lg, dict) else float("nan"))
    axes[0, 2].plot(steps, lr_vals)
    axes[0, 2].set_title("lr (group_0)")
    axes[1, 0].plot(steps, _series("grad_norm"))
    axes[1, 0].set_title("grad_norm")
    axes[1, 1].plot(steps, _series("tokens_per_sec"))
    axes[1, 1].set_title("tokens_per_sec")
    axes[1, 2].plot(steps, _series("mfu_bf16_pct"))
    axes[1, 2].set_title("mfu_bf16_pct")
    for ax in axes.ravel():
        ax.set_xlabel("step")
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
