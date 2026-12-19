"""JIT loader and thin Python API for the CUDA LayerNorm extension.

Compilation happens on the first call to ``load()`` (or any API function) and
is cached under ``build/torch_ext``. Call ``load()`` before any timed region.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
from typing import Optional

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
CSRC = REPO_ROOT / "csrc"
BUILD_DIR = REPO_ROOT / "build" / "torch_ext"

VARIANTS = ("v0", "v1", "v2", "v3", "v4")
# Variants that enter performance results (V0 is a learning baseline only).
PERF_VARIANTS = ("v1", "v2", "v3", "v4")
DEFAULT_EPS = 1e-5
DEFAULT_THREADS = 256

SOURCES = [
    "bindings.cpp",
    "dispatch.cpp",
    "reference.cpp",
    "layernorm_v0.cu",
    "layernorm_v1.cu",
    "layernorm_v2.cu",
    "layernorm_v3.cu",
    "layernorm_v4.cu",
]
# -lineinfo lets Nsight Compute map metrics to source lines. No fast-math:
# the numerical contract is evaluated with IEEE division and rsqrtf.
NVCC_FLAGS = ["-O3", "-lineinfo"]
CXX_FLAGS = ["-O3"]

_module = None


def _ensure_arch_list() -> str:
    """Compile for the visible device unless TORCH_CUDA_ARCH_LIST is set."""
    import torch

    if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; the extension needs a GPU allocation")
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    return os.environ["TORCH_CUDA_ARCH_LIST"]


def load(verbose: bool = False):
    """Build (if needed) and import the extension module."""
    global _module
    if _module is not None:
        return _module
    from torch.utils.cpp_extension import load as _load

    _ensure_arch_list()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    _module = _load(
        name="ln_ext_cuda",
        sources=[str(CSRC / s) for s in SOURCES],
        extra_include_paths=[str(CSRC)],
        extra_cflags=CXX_FLAGS,
        extra_cuda_cflags=NVCC_FLAGS,
        build_directory=str(BUILD_DIR),
        verbose=verbose,
    )
    return _module


def layernorm_out(x, gamma, beta, out, eps: float = DEFAULT_EPS, variant: str = "v1",
                  threads: int = DEFAULT_THREADS) -> None:
    load().layernorm_out(x, gamma, beta, out, eps, variant, threads)


def layernorm(x, gamma, beta, eps: float = DEFAULT_EPS, variant: str = "v1",
              threads: int = DEFAULT_THREADS):
    return load().layernorm(x, gamma, beta, eps, variant, threads)


def plan_name(x, gamma, beta, out, variant: str, threads: int = DEFAULT_THREADS) -> str:
    return load().plan_name(x, gamma, beta, out, variant, threads)


def reference_cpu(x, gamma, beta, eps: float = DEFAULT_EPS):
    return load().reference_cpu(x, gamma, beta, eps)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def environment_metadata() -> dict:
    """Software/hardware facts recorded next to every result file."""
    import torch

    meta = {
        "commit": git_commit(),
        "job_id": os.environ.get("SLURM_JOB_ID", "none"),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST", ""),
        "nvcc_flags": " ".join(NVCC_FLAGS),
        "slurm_job_gpus": os.environ.get("SLURM_JOB_GPUS", ""),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        meta.update({
            "device_name": p.name,
            "compute_capability": f"{p.major}.{p.minor}",
            "sm_count": p.multi_processor_count,
            "total_memory_bytes": p.total_memory,
            "l2_cache_bytes": getattr(p, "L2_cache_size", None),
        })
        meta["driver_version"] = _driver_version()
    return meta


def _driver_version() -> Optional[str]:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None


def gpu_config_label(meta: dict) -> str:
    return (f"{meta.get('device_name', 'unknown')}|cc{meta.get('compute_capability', '?')}"
            f"|sm{meta.get('sm_count', '?')}|mem{meta.get('total_memory_bytes', '?')}")
