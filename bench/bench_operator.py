#!/usr/bin/env python3
"""Operator/API benchmark (benchmark mode 2): functional custom op vs PyTorch.

Both sides allocate their output (custom: ln_ext.layernorm, PyTorch:
torch.nn.functional.layer_norm), run under torch.inference_mode on the
current stream, and are measured in the same batches with two clocks:

  * operator_host_wall  : perf_counter around the batch, ending after the end
                          event has completed (synchronized host wall time)
  * operator_gpu_stream : CUDA-event elapsed time on the stream

Both are reported as batch-average microseconds per call, in separate rows
(timing_mode column). Do not compare these numbers with bench_kernel's
preallocated-output kernel timings as if they were the same measurement.

    python bench/bench_operator.py --out results/raw/operator_reuse.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import random
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import ln_ext  # noqa: E402
import ln_testlib as L  # noqa: E402

REGULAR = [(r, h) for r in (1, 32, 512, 4096) for h in (256, 768, 1024, 4096)]
# Application-shaped cases: [B, T, H] viewed as [B*T, H].
APPLICATION = [((1, 1, 4096), "decode_like"), ((1, 128, 768), "moderate_seq"),
               ((4, 512, 1024), "many_rows"), ((8, 128, 4096), "wide_feature")]

FIELDS = ["commit", "job_id", "gpu_config", "torch_version", "cuda_version", "driver_version",
          "shape_R", "shape_H", "shape_label", "dtype", "eps", "variant", "block_threads",
          "kernel_config", "timing_mode", "cache_mode", "n_buffers", "working_set_bytes", "seed",
          "batch_id", "round_position", "iterations", "total_ms", "avg_us", "max_abs_error",
          "rms_error", "fail_count", "passed"]


def parse_shapes(text):
    shapes = []
    for item in text.split(","):
        r, h = item.lower().split("x")
        shapes.append(((int(r), int(h)), f"{r}x{h}"))
    return shapes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default="v1,v2,v3,v4", help="custom variants to include")
    ap.add_argument("--threads", type=int, default=256)
    ap.add_argument("--shapes", default=None, help="RxH,RxH,... (default: 16 regular + 4 application)")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--target-ms", type=float, default=30.0)
    ap.add_argument("--batches", type=int, default=15)
    ap.add_argument("--cache-mode", choices=("reuse", "rotate"), default="reuse")
    ap.add_argument("--rotate-factor", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--eps", type=float, default=L.EPS)
    ap.add_argument("--out", default=None)
    ap.add_argument("--meta", default=None)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("CUDA is not available; run inside the GPU allocation", file=sys.stderr)
        return 1
    ext = ln_ext.load()  # JIT compile outside every timed region
    meta = ln_ext.environment_metadata()
    meta.update(vars(args))
    if args.meta:
        pathlib.Path(args.meta).write_text(json.dumps(meta, indent=2, default=str) + "\n")
    gpu_config = ln_ext.gpu_config_label(meta)
    l2 = meta.get("l2_cache_bytes") or 40 * 1024 * 1024

    if args.shapes:
        cases = parse_shapes(args.shapes)
    else:
        cases = [((r, h), f"{r}x{h}") for r, h in REGULAR]
        cases += [((b * t, h), f"{label}[{b},{t},{h}]") for (b, t, h), label in APPLICATION]

    out_f = open(args.out, "w", newline="") if args.out else sys.stdout
    writer = csv.DictWriter(out_f, fieldnames=FIELDS)
    writer.writeheader()
    order_rng = random.Random(args.seed)
    variants = [v for v in args.variants.split(",") if v]
    exit_code = 0

    for (rows, hidden), label in cases:
        x0 = L.make_input(rows, hidden, args.seed, "cuda")
        gamma, beta = L.make_params(hidden, args.seed, "cuda")
        bytes_per_set = 8 * rows * hidden
        n_buf = 1
        if args.cache_mode == "rotate":
            free_b, _ = torch.cuda.mem_get_info()
            n_buf = max(2, math.ceil(args.rotate_factor * l2 / bytes_per_set))
            n_buf = min(n_buf, max(1, int(0.4 * free_b) // bytes_per_set))
        xs = [x0] + [x0.clone() for _ in range(n_buf - 1)]
        working_set = n_buf * bytes_per_set + 8 * hidden
        oracle = ext.reference_cpu(x0, gamma, beta, args.eps)

        impls = {"torch": (lambda x: F.layer_norm(x, (hidden,), gamma, beta, args.eps), "pytorch")}
        for v in variants:
            probe_out = torch.empty_like(x0)
            cfg = ext.plan_name(x0, gamma, beta, probe_out, v, args.threads)
            impls[f"custom_{v}"] = (
                (lambda x, v=v: ext.layernorm(x, gamma, beta, args.eps, v, args.threads)), cfg)

        base = dict(commit=meta["commit"], job_id=meta["job_id"], gpu_config=gpu_config,
                    torch_version=meta["torch_version"],
                    cuda_version=f"torch_cuda{meta['torch_cuda_version']}",
                    driver_version=meta.get("driver_version"), shape_R=rows, shape_H=hidden,
                    shape_label=label, dtype="float32", eps=args.eps, cache_mode=args.cache_mode,
                    n_buffers=n_buf, working_set_bytes=working_set, seed=args.seed)

        state = {}
        with torch.inference_mode():
            for name, (fn, cfg) in impls.items():
                y = fn(x0)
                torch.cuda.synchronize()
                st = L.error_stats(y, oracle)
                threads = "" if name == "torch" else args.threads
                print(f"{'ok' if st.passed() else 'FAIL':4s} {label:28s} {name:10s} {cfg:36s} "
                      f"max_abs={st.max_abs_error:.2e}", file=sys.stderr)
                common = dict(base, variant=name, block_threads=threads, kernel_config=cfg,
                              max_abs_error=st.max_abs_error, rms_error=st.rms_error,
                              fail_count=st.fail_count, passed=st.passed())
                if not st.passed() and name != "torch":
                    exit_code = 3
                    writer.writerow(dict(common, timing_mode="not_timed_failed_check"))
                    continue
                state[name] = dict(fn=fn, common=common, counter=0, outs=[None] * n_buf)

            def calls(s, n):
                for _ in range(n):
                    i = s["counter"] % n_buf
                    s["outs"][i] = s["fn"](xs[i])  # holding outputs rotates output blocks too
                    s["counter"] += 1

            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.nvtx.range_push(f"warmup {label}")
            for s in state.values():
                calls(s, args.warmup)
                torch.cuda.synchronize()
                start.record()
                calls(s, 20)
                end.record()
                end.synchronize()
                per_call = max(start.elapsed_time(end) / 20, 1e-6)
                s["iters"] = max(1, math.ceil(args.target_ms / per_call))
            torch.cuda.nvtx.range_pop()

            torch.cuda.nvtx.range_push(f"measured {label}")
            for b in range(args.batches):
                names = list(state)
                order_rng.shuffle(names)
                for pos, name in enumerate(names):
                    s = state[name]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    start.record()
                    calls(s, s["iters"])
                    end.record()
                    end.synchronize()
                    host_ms = (time.perf_counter() - t0) * 1e3
                    gpu_ms = start.elapsed_time(end)
                    for mode, ms in (("operator_host_wall", host_ms), ("operator_gpu_stream", gpu_ms)):
                        writer.writerow(dict(s["common"], timing_mode=mode, batch_id=b,
                                             round_position=pos, iterations=s["iters"],
                                             total_ms=ms, avg_us=ms * 1e3 / s["iters"]))
            torch.cuda.nvtx.range_pop()
        out_f.flush()
        del xs, state
        torch.cuda.empty_cache()

    if args.out:
        out_f.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
