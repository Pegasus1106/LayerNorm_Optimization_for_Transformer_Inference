#!/usr/bin/env python3
"""Session-1 environment inventory. Writes a text report and a JSON summary.

    python scripts/env_check.py --out-dir results/raw

Records GPU model, memory, MIG mode, driver / toolkit / PyTorch versions, the
compiler, Slurm job facts, which profiling tools exist, and runs one PyTorch
GPU operation. Nothing on the system is modified.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

COMMANDS = [
    ["nvidia-smi"],
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap,mig.mode.current,"
     "clocks.sm,clocks.max.sm,clocks.mem,power.draw,power.limit,temperature.gpu,"
     "utilization.gpu", "--format=csv"],
    ["nvidia-smi", "-L"],
    ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"],
    ["nvcc", "--version"],
    ["c++", "--version"],
    ["nsys", "--version"],
    ["ncu", "--version"],
    ["compute-sanitizer", "--version"],
    [sys.executable, "-m", "pip", "show", "torch"],
]
SLURM_VARS = ["SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_ACCOUNT", "SLURM_JOB_QOS",
              "SLURM_JOB_GPUS", "SLURM_GPUS_ON_NODE", "SLURM_JOB_NODELIST", "SLURM_CPUS_ON_NODE",
              "SLURM_MEM_PER_NODE", "CUDA_VISIBLE_DEVICES", "SLURM_TRES_PER_JOB"]


def run(cmd):
    if shutil.which(cmd[0]) is None and not os.path.isabs(cmd[0]):
        return None, f"{cmd[0]}: not found"
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"{cmd[0]}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(REPO / "results" / "raw"))
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    job = os.environ.get("SLURM_JOB_ID", "local")
    lines, summary = [], {"job_id": job, "tools": {}, "slurm": {}}

    for cmd in COMMANDS:
        rc, text = run(cmd)
        lines += [f"$ {' '.join(cmd)}", text, ""]
        if cmd[0] in ("nsys", "ncu", "compute-sanitizer", "nvcc"):
            summary["tools"][cmd[0]] = shutil.which(cmd[0])
    for v in SLURM_VARS:
        summary["slurm"][v] = os.environ.get(v)
        lines.append(f"{v}={os.environ.get(v, '')}")
    lines.append("")
    for v in ("LOADEDMODULES", "CUDA_HOME", "CUDA_PATH"):
        lines.append(f"{v}={os.environ.get(v, '')}")

    try:
        import torch
        summary["torch_version"] = torch.__version__
        summary["torch_cuda_build"] = torch.version.cuda
        summary["cuda_available"] = torch.cuda.is_available()
        lines += ["", f"PyTorch: {torch.__version__}", f"PyTorch CUDA build: {torch.version.cuda}",
                  f"CUDA available: {torch.cuda.is_available()}"]
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            summary.update(device=torch.cuda.get_device_name(0),
                           compute_capability=list(torch.cuda.get_device_capability(0)),
                           total_memory_bytes=p.total_memory, sm_count=p.multi_processor_count,
                           l2_cache_bytes=getattr(p, "L2_cache_size", None))
            a = torch.randn(1024, 1024, device="cuda")
            ok = torch.allclose((a @ torch.eye(1024, device="cuda")).cpu(), a.cpu())
            torch.cuda.synchronize()
            summary["torch_gpu_op_ok"] = bool(ok)
            lines += [f"Device: {torch.cuda.get_device_name(0)}",
                      f"Compute capability: {torch.cuda.get_device_capability(0)}",
                      f"Properties: {p}", f"GPU matmul check: {'ok' if ok else 'FAILED'}"]
    except Exception as e:  # report, never hide
        summary["torch_error"] = repr(e)
        lines.append(f"PyTorch check failed: {e!r}")

    txt = out_dir / f"env_{job}.txt"
    txt.write_text("\n".join(lines) + "\n")
    (out_dir / f"env_{job}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {txt}")
    return 0 if summary.get("torch_gpu_op_ok") else 1


if __name__ == "__main__":
    sys.exit(main())
