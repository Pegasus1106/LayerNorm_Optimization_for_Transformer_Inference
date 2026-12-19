#!/usr/bin/env python3
"""Summarize raw benchmark CSVs into per-configuration statistics and tables.

    python scripts/summarize.py --kernel results/raw/kernel_*.csv \\
        --operator results/raw/operator_*.csv --out-dir results/summary

Statistics are computed over batches: median and IQR of batch-average
microseconds per call. Effective activation bandwidth uses the declared
convention 8*R*H bytes (FP32 read X + write Y) / time; it is NOT measured HBM
throughput. Speedup = baseline median / candidate median, same shape, dtype,
timing mode and cache mode. A speedup is marked "separated" only when the
candidate's Q3 is below the baseline's Q1 (non-overlapping IQRs) in every job
that measured both; otherwise it is reported as "within variability".
Only standard-library modules are required; matplotlib is optional (plots).
"""

from __future__ import annotations

import argparse
import csv
import math
import pathlib
import statistics
from collections import defaultdict

REGULAR_SHAPES = [(r, h) for r in (1, 32, 512, 4096) for h in (256, 768, 1024, 4096)]


def read_rows(paths):
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                r["_file"] = str(p)
                rows.append(r)
    return rows


def timed(rows):
    out = []
    for r in rows:
        try:
            if int(r.get("iterations") or 0) > 0 and r.get("avg_us") not in (None, ""):
                r["_us"] = float(r["avg_us"])
                out.append(r)
        except ValueError:
            continue
    return out


def quartiles(values):
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, q2, q3


def stats_table(rows, key_fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in key_fields)].append(r)
    table = []
    for key, rs in sorted(groups.items(), key=lambda kv: [_sortable(v) for v in kv[0]]):
        us = [r["_us"] for r in rs]
        q1, med, q3 = quartiles(us)
        R, H = int(rs[0]["shape_R"]), int(rs[0]["shape_H"])
        rec = dict(zip(key_fields, key))
        rec.update(
            n_batches=len(us), median_us=med, q1_us=q1, q3_us=q3, iqr_us=q3 - q1,
            min_us=min(us), max_us=max(us),
            eff_activation_GBps=8 * R * H / (med * 1e-6) / 1e9,
            kernel_config=";".join(sorted({r.get("kernel_config", "") for r in rs})),
            max_abs_error=max(float(r.get("max_abs_error") or 0) for r in rs),
            passed=all(str(r.get("passed")).lower() == "true" for r in rs),
            working_set_bytes=rs[0].get("working_set_bytes", ""),
            iterations=rs[0].get("iterations", ""),
        )
        table.append(rec)
    return table


def _sortable(v):
    try:
        return (0, float(v), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(v))


def write_csv(path, table):
    if not table:
        return
    keys = list(table[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)


def compare(table, base_name, cand_names, match_fields, name_field):
    """Per-job speedups of candidates vs baseline with identical match_fields."""
    index = {}
    for rec in table:
        index[(rec[name_field],) + tuple(rec[k] for k in match_fields)] = rec
    out = []
    keys = sorted({tuple(rec[k] for k in match_fields) for rec in table},
                  key=lambda k: [_sortable(v) for v in k])
    for k in keys:
        base = index.get((base_name,) + k)
        if base is None:
            continue
        for c in cand_names:
            cand = index.get((c,) + k)
            if cand is None:
                continue
            out.append(dict(zip(match_fields, k), baseline=base_name, candidate=c,
                            baseline_median_us=base["median_us"],
                            candidate_median_us=cand["median_us"],
                            speedup=base["median_us"] / cand["median_us"],
                            separated=cand["q3_us"] < base["q1_us"] or base["q3_us"] < cand["q1_us"],
                            candidate_config=cand["kernel_config"]))
    return out


def aggregate_jobs(per_job, group_fields):
    """Combine per-job comparisons: report the range and whether every job agrees."""
    groups = defaultdict(list)
    for r in per_job:
        groups[tuple(r[k] for k in group_fields)].append(r)
    out = []
    for key, rs in groups.items():
        sp = [r["speedup"] for r in rs]
        all_sep = all(r["separated"] for r in rs)
        same_sign = all(s > 1 for s in sp) or all(s < 1 for s in sp)
        verdict = ("faster" if sp[0] > 1 else "slower") if (all_sep and same_sign) else "within variability"
        out.append(dict(zip(group_fields, key), jobs=len(rs), speedup_min=min(sp),
                        speedup_max=max(sp), speedup_median=statistics.median(sp),
                        verdict=verdict, candidate_config=rs[0]["candidate_config"]))
    out.sort(key=lambda r: [_sortable(r[k]) for k in group_fields])
    return out


def geomean(values):
    values = [v for v in values if v > 0]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float("nan")


def md_table(rows, cols, fmt=None):
    fmt = fmt or {}
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(fmt[c].format(v) if c in fmt and v != "" else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_speedups(rows, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    cands = sorted({r["candidate"] for r in rows})
    shapes = sorted({(int(r["shape_R"]), int(r["shape_H"])) for r in rows})
    if not cands or not shapes:
        return False
    fig, ax = plt.subplots(figsize=(max(8, len(shapes) * 0.7), 4))
    width = 0.8 / len(cands)
    for i, c in enumerate(cands):
        vals = []
        for s in shapes:
            m = [r["speedup_median"] for r in rows if r["candidate"] == c
                 and (int(r["shape_R"]), int(r["shape_H"])) == s]
            vals.append(m[0] if m else float("nan"))
        ax.bar([j + i * width for j in range(len(shapes))], vals, width, label=c)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xticks([j + 0.4 - width / 2 for j in range(len(shapes))])
    ax.set_xticklabels([f"{r}x{h}" for r, h in shapes], rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("speedup (baseline / candidate)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernel", nargs="*", default=[], help="bench_kernel CSV files")
    ap.add_argument("--operator", nargs="*", default=[], help="bench_operator CSV files")
    ap.add_argument("--out-dir", default="results/summary")
    ap.add_argument("--kernel-baseline", default="v1")
    ap.add_argument("--operator-baseline", default="torch")
    args = ap.parse_args()
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# Benchmark summary (generated by scripts/summarize.py)", "",
          "Batch-average microseconds per call: median [Q1, Q3] over batches. "
          "Effective activation bandwidth = 8·R·H bytes / median time (declared logical bytes, "
          "not measured HBM traffic).", ""]

    if args.kernel:
        rows = timed(read_rows(args.kernel))
        keys = ["job_id", "cache_mode", "timing_mode", "shape_R", "shape_H", "variant", "block_threads"]
        st = stats_table(rows, keys)
        write_csv(out / "kernel_stats.csv", st)
        cands = sorted({r["variant"] for r in st} - {args.kernel_baseline})
        per_job = compare(st, args.kernel_baseline, cands,
                          ["job_id", "cache_mode", "timing_mode", "shape_R", "shape_H", "block_threads"],
                          "variant")
        write_csv(out / "kernel_speedups_per_job.csv", per_job)
        agg = aggregate_jobs(per_job, ["cache_mode", "timing_mode", "shape_R", "shape_H",
                                       "block_threads", "candidate"])
        write_csv(out / "kernel_speedups.csv", agg)
        md += [f"## Custom-kernel mode: speedup vs {args.kernel_baseline} (same threads per block)", ""]
        for (cm, tm) in sorted({(r["cache_mode"], r["timing_mode"]) for r in agg}):
            sub = [r for r in agg if r["cache_mode"] == cm and r["timing_mode"] == tm]
            md += [f"### cache_mode={cm}, timing_mode={tm}", "",
                   md_table(sub, ["shape_R", "shape_H", "block_threads", "candidate", "jobs",
                                  "speedup_median", "speedup_min", "speedup_max", "verdict",
                                  "candidate_config"],
                            {"speedup_median": "{:.3f}", "speedup_min": "{:.3f}",
                             "speedup_max": "{:.3f}"}), ""]
            for c in sorted({r["candidate"] for r in sub}):
                for t in sorted({r["block_threads"] for r in sub}, key=_sortable):
                    vals = [r["speedup_median"] for r in sub if r["candidate"] == c
                            and r["block_threads"] == t
                            and (int(r["shape_R"]), int(r["shape_H"])) in REGULAR_SHAPES]
                    if len(vals) == len(REGULAR_SHAPES):
                        md.append(f"- Geometric mean of per-shape median speedup, {c} t{t}, "
                                  f"16 regular shapes (R in 1,32,512,4096 x H in 256,768,1024,4096): "
                                  f"{geomean(vals):.3f}")
            md.append("")
            if plot_speedups([r for r in sub if r["block_threads"] == "256"],
                             f"kernel mode vs {args.kernel_baseline}, t256, {cm}/{tm}",
                             out / f"kernel_speedup_{cm}_{tm}.png"):
                md += [f"![kernel speedups](kernel_speedup_{cm}_{tm}.png)", ""]
        md += ["### Per-configuration timing", "",
               md_table(st, ["job_id", "cache_mode", "timing_mode", "shape_R", "shape_H", "variant",
                             "block_threads", "kernel_config", "n_batches", "median_us", "q1_us",
                             "q3_us", "eff_activation_GBps", "max_abs_error"],
                        {"median_us": "{:.3f}", "q1_us": "{:.3f}", "q3_us": "{:.3f}",
                         "eff_activation_GBps": "{:.1f}", "max_abs_error": "{:.2e}"}), ""]

    if args.operator:
        rows = timed(read_rows(args.operator))
        keys = ["job_id", "cache_mode", "timing_mode", "shape_R", "shape_H", "shape_label", "variant"]
        st = stats_table(rows, keys)
        write_csv(out / "operator_stats.csv", st)
        cands = sorted({r["variant"] for r in st} - {args.operator_baseline})
        per_job = compare(st, args.operator_baseline, cands,
                          ["job_id", "cache_mode", "timing_mode", "shape_R", "shape_H", "shape_label"],
                          "variant")
        write_csv(out / "operator_speedups_per_job.csv", per_job)
        agg = aggregate_jobs(per_job, ["cache_mode", "timing_mode", "shape_R", "shape_H",
                                       "shape_label", "candidate"])
        write_csv(out / "operator_speedups.csv", agg)
        md += [f"## Operator/API mode: speedup vs {args.operator_baseline} (both allocate outputs)", ""]
        for (cm, tm) in sorted({(r["cache_mode"], r["timing_mode"]) for r in agg}):
            sub = [r for r in agg if r["cache_mode"] == cm and r["timing_mode"] == tm]
            md += [f"### cache_mode={cm}, timing_mode={tm}", "",
                   md_table(sub, ["shape_label", "shape_R", "shape_H", "candidate", "jobs",
                                  "speedup_median", "speedup_min", "speedup_max", "verdict"],
                            {"speedup_median": "{:.3f}", "speedup_min": "{:.3f}",
                             "speedup_max": "{:.3f}"}), ""]
            if plot_speedups(sub, f"operator mode vs {args.operator_baseline}, {cm}/{tm}",
                             out / f"operator_speedup_{cm}_{tm}.png"):
                md += [f"![operator speedups](operator_speedup_{cm}_{tm}.png)", ""]
        md += ["### Per-implementation timing", "",
               md_table(st, ["job_id", "cache_mode", "timing_mode", "shape_label", "variant",
                             "kernel_config", "n_batches", "median_us", "q1_us", "q3_us",
                             "eff_activation_GBps", "max_abs_error"],
                        {"median_us": "{:.3f}", "q1_us": "{:.3f}", "q3_us": "{:.3f}",
                         "eff_activation_GBps": "{:.1f}", "max_abs_error": "{:.2e}"}), ""]

    (out / "summary.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
