#!/usr/bin/env python3
"""Single-shape profiling driver for Nsight Systems / Nsight Compute.

Performs exactly --warmup launches followed by exactly --steps launches of
the selected implementation (one kernel per call), inside NVTX ranges named
"warmup" and "measured". No other launch of a matching kernel happens: input
generation uses CPU tensors copied to the GPU, outputs are preallocated, and
no correctness check runs (use tests/ for that). Build the extension first
(python -c "import ln_ext; ln_ext.load()") so compilation is not profiled.

    nsys profile --trace=cuda,nvtx --sample=none -o results/profiles/v1_systems \\
        python bench/profile_case.py --variant v1 --rows 512 --hidden 1024 --warmup 100 --steps 10
    ncu --set basic --kernel-name-base function --kernel-name 'regex:ln_' \\
        --launch-skip 100 --launch-count 1 --export results/profiles/v1_compute \\
        python bench/profile_case.py --variant v1 --rows 512 --hidden 1024 --warmup 100 --steps 1

--variant torch profiles torch.nn.functional.layer_norm instead; select its
kernel by its actual name in ncu (e.g. regex:layer_norm), not the ln_ filter.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import ln_ext  # noqa: E402
import ln_testlib as L  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=list(ln_ext.VARIANTS) + ["torch"])
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--hidden", type=int, required=True)
    ap.add_argument("--threads", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eps", type=float, default=L.EPS)
    args = ap.parse_args()

    ext = ln_ext.load()
    x = L.make_input(args.rows, args.hidden, args.seed, "cuda")
    gamma, beta = L.make_params(args.hidden, args.seed, "cuda")
    out = torch.empty_like(x)

    if args.variant == "torch":
        def step():
            F.layer_norm(x, (args.hidden,), gamma, beta, args.eps)
        label = "torch.nn.functional.layer_norm"
    else:
        label = ext.plan_name(x, gamma, beta, out, args.variant, args.threads)

        def step():
            ext.layernorm_out(x, gamma, beta, out, args.eps, args.variant, args.threads)
    print(f"profiling {label} rows={args.rows} hidden={args.hidden} "
          f"warmup={args.warmup} steps={args.steps}", file=sys.stderr)

    torch.cuda.synchronize()
    with torch.inference_mode():
        torch.cuda.nvtx.range_push("warmup")
        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("measured")
        for _ in range(args.steps):
            step()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
