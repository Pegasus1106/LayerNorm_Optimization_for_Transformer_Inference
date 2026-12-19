#!/usr/bin/env python3
"""Small standalone cases for Compute Sanitizer runs.

    PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck \\
        python tests/sanitizer_case.py --variant v2 --rows 17 --hidden 769

Set PYTORCH_NO_CUDA_MEMORY_CACHING=1 for memcheck: with PyTorch's caching
allocator a small out-of-bounds access can land inside another cached block and
go unreported. Exit status is nonzero if any result mismatches PyTorch.
The extension is built (or loaded from cache) before any case runs.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import ln_ext  # noqa: E402
import ln_testlib as L  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="all", help="v0..v4 or 'all'")
    ap.add_argument("--rows", type=int, nargs="+", default=[17])
    ap.add_argument("--hidden", type=int, nargs="+", default=[769])
    ap.add_argument("--threads", type=int, nargs="+", default=[256])
    ap.add_argument("--misaligned", action="store_true",
                    help="also run with a 4-byte-offset input view (scalar register path)")
    args = ap.parse_args()

    ext = ln_ext.load()
    variants = ln_ext.VARIANTS if args.variant == "all" else (args.variant,)
    failures = 0
    with torch.inference_mode():
        for variant in variants:
            for rows in args.rows:
                for hidden in args.hidden:
                    for threads in args.threads:
                        for misaligned in ((False, True) if args.misaligned else (False,)):
                            x = L.make_input(rows, hidden, 0, "cuda")
                            if misaligned:
                                base = torch.empty(rows * hidden + 1, device="cuda")
                                base[1:].copy_(x.view(-1))
                                x = base[1:].view(rows, hidden)
                            g, b = L.make_params(hidden, 0, "cuda")
                            out = torch.empty(rows, hidden, device="cuda")
                            plan = ext.plan_name(x, g, b, out, variant, threads)
                            ext.layernorm_out(x, g, b, out, L.EPS, variant, threads)
                            torch.cuda.synchronize()
                            st = L.error_stats(out, F.layer_norm(x, (hidden,), g, b, L.EPS))
                            status = "ok" if st.passed() else "MISMATCH"
                            failures += 0 if st.passed() else 1
                            print(f"{status} {plan} rows={rows} hidden={hidden} "
                                  f"misaligned={misaligned} max_abs={st.max_abs_error:.2e}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
