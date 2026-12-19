#!/usr/bin/env python3
"""Logical input/output bytes for every benchmark case (FP32), as Markdown.

    python scripts/byte_table.py [--l2-mib 40]

X and Y are R*H*4 bytes each; gamma and beta are H*4 bytes each. The L2 size
default is the A100's 40 MiB; pass the value recorded by the environment
check (l2_cache_bytes) for the actual device or MIG slice.
"""

import argparse

REGULAR = [(r, h, f"{r}x{h}") for r in (1, 32, 512, 4096) for h in (256, 768, 1024, 4096)]
APPLICATION = [(1, 4096, "[1,1,4096] decode-like"), (128, 768, "[1,128,768] moderate seq"),
               (2048, 1024, "[4,512,1024] many rows"), (1024, 4096, "[8,128,4096] wide feature")]
GENERALIZATION = [(512, 1536, "512x1536 holdout"), (512, 3072, "512x3072 holdout")]


def fmt_bytes(n):
    for unit, div in (("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return f"{n} B"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--l2-mib", type=float, default=40.0)
    ap.add_argument("--rotate-factor", type=float, default=4.0)
    a = ap.parse_args()
    l2 = a.l2_mib * (1 << 20)
    print("| case | R | H | X bytes | Y bytes | gamma+beta | activation bytes 8RH | "
          "fraction of L2 | rotate buffers |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r, h, label in REGULAR + APPLICATION + GENERALIZATION:
        x = 4 * r * h
        act = 2 * x
        nbuf = max(2, -(-int(a.rotate_factor * l2) // act))
        print(f"| {label} | {r} | {h} | {fmt_bytes(x)} | {fmt_bytes(x)} | {fmt_bytes(8 * h)} | "
              f"{fmt_bytes(act)} | {act / l2:.4f} | {nbuf} |")


if __name__ == "__main__":
    main()
