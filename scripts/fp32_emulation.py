#!/usr/bin/env python3
"""CPU emulation of the V1 kernel's FP32 arithmetic order (no GPU needed).

Emulates: per-thread block-strided serial FP32 sums, a power-of-two tree
reduction across threads, then the output formula, with and without the
per-row shift K = x[0]. Compares each against an FP64 oracle built from the
same FP32 inputs. This is evidence for the numerical design choice only; it is
NOT a GPU measurement (rsqrtf, FMA contraction and reduction order on the
device can differ slightly). GPU errors come from tests/test_correctness.py.

    python scripts/fp32_emulation.py [--threads 256] [--widths 769 4097]
"""

import argparse

import numpy as np

f32 = np.float32


def tree_sum(parts):
    p = parts.copy()
    n = len(p)
    while n > 1:
        n //= 2
        p[:n] = (p[:n] + p[n:2 * n]).astype(f32)
    return p[0]


def emulate_v1(x, g, b, eps, threads, shift):
    h = len(x)
    k = x[0] if shift else f32(0)
    xs = (x - k).astype(f32)
    parts = np.zeros(threads, f32)
    for t in range(threads):
        s = f32(0)
        for j in range(t, h, threads):
            s = f32(s + xs[j])
        parts[t] = s
    m = f32(tree_sum(parts) / f32(h))
    d = (xs - m).astype(f32)
    for t in range(threads):
        s = f32(0)
        for j in range(t, h, threads):
            s = f32(s + d[j] * d[j])
        parts[t] = s
    var = f32(tree_sum(parts) / f32(h))
    rstd = f32(1.0 / np.sqrt(np.float64(var + f32(eps))))
    return (d * rstd * g + b).astype(f32)


def oracle(x, g, b, eps):
    x = x.astype(np.float64)
    m = x.mean()
    v = ((x - m) ** 2).mean()
    return (x - m) / np.sqrt(v + eps) * g.astype(np.float64) + b.astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=256)
    ap.add_argument("--widths", type=int, nargs="+", default=[769, 4097])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    cases = {
        "normal": lambda n: rng.standard_normal(n),
        "offset_1e3": lambda n: 1e3 + rng.standard_normal(n),
        "offset_10_small": lambda n: 10 + 1e-2 * rng.standard_normal(n),
        "near_constant": lambda n: 0.5 + 1e-4 * rng.standard_normal(n),
        "scale_1e4": lambda n: 1e4 * rng.standard_normal(n),
        "const0.1": lambda n: np.full(n, 0.1),
    }
    print(f"{'case':16s} {'H':>5s} {'shifted':>10s} {'unshifted':>10s}   (max |y - fp64 oracle|)")
    for name, gen in cases.items():
        for h in args.widths:
            x = gen(h).astype(f32)
            g = (1 + 0.1 * rng.standard_normal(h)).astype(f32)
            b = (0.1 * rng.standard_normal(h)).astype(f32)
            o = oracle(x, g, b, 1e-5)
            e_s = np.abs(emulate_v1(x, g, b, 1e-5, args.threads, True) - o).max()
            e_u = np.abs(emulate_v1(x, g, b, 1e-5, args.threads, False) - o).max()
            print(f"{name:16s} {h:5d} {e_s:10.2e} {e_u:10.2e}")


if __name__ == "__main__":
    main()
