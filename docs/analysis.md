# LayerNorm forward on A100: hypotheses, evidence and conclusions

Status: **measured on an ASU Sol A100-SXM4-80GB (MIG disabled), December 18, 2026.**
Jobs: 4614560 (environment), 4614622 (build + tests), 4614683 (sanitizers, benchmarks,
profiles; node sg004), 4615316 (repeat benchmarks; node sg038). Every number below comes from
files under `results/`. Speedups are labelled "faster" only when the IQRs separate in
both benchmark jobs.

## 1. Workload and contract

FP32, contiguous, normalization over the last dimension, affine gamma/beta, eps = 1e-5,
biased (population) variance, forward inference only. A `[B, T, H]` tensor is processed as
`[B*T, H]`. See README "Numerical contract" and `csrc/layernorm.h`.

Benchmark cases (`scripts/byte_table.py`, A100 L2 = 40 MiB; the 4x-L2 rotation target is
160 MiB):

| case | R | H | X bytes | activation bytes 8RH | fraction of L2 | rotate buffers |
|---|---:|---:|---:|---:|---:|---:|
| 1x256 | 1 | 256 | 1.00 KiB | 2.00 KiB | 0.0000 | 81920 |
| 1x768 | 1 | 768 | 3.00 KiB | 6.00 KiB | 0.0001 | 27307 |
| 1x1024 | 1 | 1024 | 4.00 KiB | 8.00 KiB | 0.0002 | 20480 |
| 1x4096 | 1 | 4096 | 16.00 KiB | 32.00 KiB | 0.0008 | 5120 |
| 32x256 | 32 | 256 | 32.00 KiB | 64.00 KiB | 0.0016 | 2560 |
| 32x768 | 32 | 768 | 96.00 KiB | 192.00 KiB | 0.0047 | 854 |
| 32x1024 | 32 | 1024 | 128.00 KiB | 256.00 KiB | 0.0063 | 640 |
| 32x4096 | 32 | 4096 | 512.00 KiB | 1.00 MiB | 0.0250 | 160 |
| 512x256 | 512 | 256 | 512.00 KiB | 1.00 MiB | 0.0250 | 160 |
| 512x768 | 512 | 768 | 1.50 MiB | 3.00 MiB | 0.0750 | 54 |
| 512x1024 | 512 | 1024 | 2.00 MiB | 4.00 MiB | 0.1000 | 40 |
| 512x4096 | 512 | 4096 | 8.00 MiB | 16.00 MiB | 0.4000 | 10 |
| 4096x256 | 4096 | 256 | 4.00 MiB | 8.00 MiB | 0.2000 | 20 |
| 4096x768 | 4096 | 768 | 12.00 MiB | 24.00 MiB | 0.6000 | 7 |
| 4096x1024 | 4096 | 1024 | 16.00 MiB | 32.00 MiB | 0.8000 | 5 |
| 4096x4096 | 4096 | 4096 | 64.00 MiB | 128.00 MiB | 3.2000 | 2 |
| [1,1,4096] decode-like | 1 | 4096 | 16.00 KiB | 32.00 KiB | 0.0008 | 5120 |
| [1,128,768] moderate seq | 128 | 768 | 384.00 KiB | 768.00 KiB | 0.0187 | 214 |
| [4,512,1024] many rows | 2048 | 1024 | 8.00 MiB | 16.00 MiB | 0.4000 | 10 |
| [8,128,4096] wide feature | 1024 | 4096 | 16.00 MiB | 32.00 MiB | 0.8000 | 5 |
| 512x1536 holdout | 512 | 1536 | 3.00 MiB | 6.00 MiB | 0.1500 | 27 |
| 512x3072 holdout | 512 | 3072 | 6.00 MiB | 12.00 MiB | 0.3000 | 14 |

Consequences before any measurement:

* Every case except 4096x4096 fits in L2 under buffer reuse, so "reuse" timings measure an
  L2-resident operator. Only the "rotate" condition approximates data arriving from HBM.
  Results must carry the `cache_mode` label.
* Cases with R <= 32 move at most 1 MiB. At A100 HBM bandwidth, 1 MiB takes under 1 µs,
  which is below typical kernel launch overhead. These cases are expected to be
  launch/latency-bound, so the `kernel_graph` timing mode is included to separate GPU
  execution from host launch cost.
* R = 1 launches a single block in V1-V3 (one of 108 SMs busy). Per-row parallelism, not
  bandwidth, limits it.

## 2. Numerical design (pre-GPU evidence)

All variants use FP32 accumulation and a **shifted two-pass** computation: subtract the
row's first element K before both reductions, then compute the mean of the shifted values
and the centered sum of squares. This is algebraically identical to the definition and never
uses E[x²] − E[x]².

Evidence: `scripts/fp32_emulation.py` emulates V1's FP32 operation order on the CPU
(256-thread block-strided partial sums, power-of-two tree), max |y − FP64 oracle|. This is a
CPU emulation, not a GPU measurement:

| case | H | shifted | unshifted |
|---|---:|---:|---:|
| normal | 769 | 5.03e-07 | 3.53e-07 |
| normal | 4097 | 4.75e-07 | 5.39e-07 |
| offset_1e3 (1e3 + N(0,1)) | 769 | 2.95e-07 | 7.10e-06 |
| offset_1e3 | 4097 | 6.26e-07 | 5.73e-05 |
| offset_10_small (10 + 1e-2·N) | 769 | 4.67e-07 | 9.51e-05 |
| offset_10_small | 4097 | 4.42e-07 | 1.26e-05 |
| near_constant (0.5 + 1e-4·N) | 769 | 1.47e-08 | 1.02e-06 |
| near_constant | 4097 | 1.59e-08 | 1.21e-05 |
| scale_1e4 | 769 | 4.31e-07 | 3.12e-07 |
| scale_1e4 | 4097 | 4.45e-07 | 4.45e-07 |
| const0.1 | 769 | 0 | 0 |
| const0.1 | 4097 | 0 | 6.45e-06 |

On the same difficult inputs, PyTorch's CPU `layer_norm` (2.16) differs from the FP64 oracle by
1.5e-5 to 6.4e-5 at H = 769, which exceeds ATOL = 1e-5. For that reason the difficult-input
tests compare against the FP64 oracle only and log PyTorch's error next to it. The shift also
makes constant rows exact: every shifted value is 0, so y equals beta bit for bit.

Tolerances (`tests/ln_testlib.py`): |y − ref| <= 1e-5 + 1e-4·|ref| for every variant against
both PyTorch (ordinary inputs) and the FP64 oracle (all inputs). Emulated ordinary-case
error is about 5e-7, a 20x margin.

A100 evidence (job 4614622: `results/raw/pytest_4614622.xml`,
`results/raw/correctness_errors_4614622.csv`; job 4614683: `results/raw/sanitizer_4614683/`):

| check | result |
|---|---|
| pytest | 1120 passed, 0 failed, 2 skipped (the two tests need two visible GPUs) |
| largest max_abs vs PyTorch, ordinary inputs (normal/uniform, all variants, H 1–4097) | 4.77e-6 |
| largest max_abs vs FP64 oracle, ordinary inputs | 4.56e-6 |
| largest max_abs vs FP64 oracle, difficult inputs (custom kernels) | 5.71e-6 (offset_1e3) |
| PyTorch 2.11 GPU max_abs vs FP64 oracle on the same difficult inputs | 1.45e-4 (offset_10_small), 1.06e-4 (offset_1e3), 2.24e-5 (near_constant) |
| constant rows (zeros, 3.0, 0.1) | output equals beta bit for bit, all variants |
| compute-sanitizer 2025.1 memcheck / racecheck / synccheck / initcheck, harness, aligned and misaligned | all exit 0 |
| compute-sanitizer memcheck / racecheck / synccheck, PyTorch path, caching allocator off | all exit 0 |
| harness check for V0 at 1024x4096 (FP32 serial sum over 4096 elements) | **fails**: 3 of 4.2M elements exceed tolerance, max_abs 1.31e-5; V0 is excluded from performance results |

On the difficult inputs, the shifted two-pass kernels' worst error against the FP64 oracle is
19x (offset_1e3) to 110x (near_constant) smaller than PyTorch's GPU kernel, as the CPU
emulation predicted.

## 3. Variants and the question each answers

| version | design | hypothesis to test | expected cost |
|---|---|---|---|
| V0 | one thread per row | learning baseline only | uncoalesced; serial over H |
| V1 | block per row, block-strided loops, shared-memory tree, 3 reads of X | the parallel baseline | log2(T) barriers per reduction, 2 reductions |
| V2 | V1 + warp-shuffle reductions, 33-float cross-warp step | fewer barriers and shared-memory ops shorten each reduction | none expected; reductions may not be the bottleneck |
| V3 | row fragment in registers, float4 loads when aligned, scalar otherwise, V2 fallback when the row does not fit | one global read of X and 16-byte accesses cut memory instructions and L1/L2 traffic | registers: up to 32 floats per thread (vec4) or 16 (scalar) |
| V4 | warp per row (T/32 rows per block) when H <= 1024, else V3 | for small H, a 256-thread block leaves lanes idle and pays block barriers; a warp per row avoids both | R = 1 gets a single warp |

Registers per instantiation (`results/raw/ptxas_4614622.txt`, nvcc 12.8, sm_80): V1 23, V2 22,
V3 20–53 (53 for 8 float4 per thread), V4 20–66 (66 for 8 float4 per lane). No instantiation
spills.

## 4. Baseline bottleneck (V1)

**Counter access.** Nsight Compute failed for every kernel on node sg004 with "Profiling
failed because a driver resource was unavailable. Ensure that no other tool (like DCGM) is
concurrently collecting profiling data" (`results/profiles/4614683/*_ncu.log`). This means
no stall reasons, occupancy or DRAM/L2 counters were collected. The diagnosis below rests on
timing scaling, Nsight Systems kernel durations and ptxas resource counts. To get counters,
ask ASU Research Computing whether DCGM profiling can be paused for a job, or which nodes
allow `ncu`.

Nsight Systems kernel durations, median of 110 launches (`results/profiles/4614683/*_cuda_gpu_kern_sum.csv`).
These were measured under tracing, so the headline numbers in Sections 5 and 6 come from
unprofiled runs instead.

| case | PyTorch kernel | V1 | V2 | V3 | V4 |
|---|---:|---:|---:|---:|---:|
| 1x4096 (small row) | 8.35 µs | 9.63 µs | 8.93 µs | 4.10 µs | 4.10 µs (runs V3) |
| 4096x1024 (many rows) | 27.18 µs | 36.32 µs | 31.25 µs | 22.29 µs | 21.22 µs |
| 1024x4096 (large H) | 26.02 µs | 41.79 µs | 39.49 µs | 21.23 µs | 21.25 µs (runs V3) |

Evidence about V1, from `results/summary/kernel_stats.csv` (t256, reuse, ordinary launches):

* **Latency-bound at small R.** At R = 1, V1 goes from 4.31 µs (H = 256) to 10.40 µs
  (H = 4096), even though the 4096 case moves only 32 KiB. A single block runs, so the time
  is the length of the dependent chain: 16 sequential load-and-add steps per pass, three
  passes over X, and two 8-level shared-memory trees. V3 issues all 4 float4 loads per thread
  before the first reduction and takes 4.79 µs at H = 4096.
* **Re-reading X and per-element scalar loads cost time at large shapes.** At 4096x4096
  under rotation (working set at least 4x L2), V1 takes 149.5 µs, which is 0.90 TB/s of
  effective activation bandwidth. V3 reads X once with float4 loads, takes 84.1 µs and reaches
  1.60 TB/s, which is 78% of the A100-80GB's 2.04 TB/s HBM peak. Effective bandwidth counts
  logical bytes only; the real traffic is at least this much.
* **Small H wastes threads.** At H = 256, a 256-thread block gives each thread one element
  per pass. V1 takes 20.63 µs at 4096x256, while V4 (8 rows per block, one warp per row)
  takes 5.78 µs.

Without counters, stall reasons (long-scoreboard vs barrier) are inferred from these scaling
results, not measured.

## 5. Optimization experiments

All numbers are medians of batch-average µs per call, 15 batches per job, t256 unless noted.
Speedup = V1 time / candidate time. "Separated" means non-overlapping IQRs in both jobs.
Sources: `results/summary/kernel_speedups.csv` and `kernel_stats.csv`.

### 5.1 V2 vs V1 (warp-shuffle reductions)
Faster than V1 on all 16 regular shapes in reuse, rotate and CUDA Graph modes, separated in
both jobs. Geometric mean speedup over the 16 regular shapes: 1.18 (reuse, launch), 1.15
(rotate), 1.23 (graph); per-shape range 1.04–1.70. The largest gains are at H = 256
(4096x256: 20.63 → 12.57 µs), where reductions are a large share of the work. The smallest
are at H = 4096 (4096x4096: 150.9 → 145.5 µs), where the three passes over X dominate.

### 5.2 V3 vs V1 (register fragment + float4)
Geometric mean over the 16 regular shapes: 1.57 (reuse), 1.64 (rotate), 1.73 (graph);
per-shape range 1.20–2.89, separated on every shape in both jobs. The largest gains are at
H = 4096 (1x4096 rotate: 14.59 → 5.09 µs; 4096x4096: 149.5 → 84.1 µs). No spills; the 53-register
instantiation (8 float4 per thread) did not cause a regression on any measured shape.

### 5.3 V4 vs V3 (warp per row for H <= 1024)
* Faster when there are many short rows: 4096x256 10.78 → 5.78 µs (reuse) and 12.58 → 9.00 µs
  (rotate); 512x256 4.32 → 3.80 µs; 4096x768 13.76 → 10.64 µs (reuse).
* **Slower when there are few rows:** 1x1024 3.60 → 4.23 µs, 32x1024 3.86 → 4.91 µs,
  1x768 3.60 → 3.99 µs. With R <= 32, one warp per row leaves almost the whole GPU idle and
  serializes 8 float4 loads per lane.
* Mixed at 4096x1024: 23.05 → 22.16 µs (reuse) but 25.30 → 25.72 µs (rotate).
* Identical for H > 1024, where V4 runs the V3 kernel.

The H-only threshold is wrong for small R. The data supports dispatching on both R and H, for
example a warp per row only when R is large enough to fill the SMs. This is not implemented.

### 5.4 Threads per block
Across the best-of-three-thread-count results, 256 threads was best most often for every
variant, with 128 or 512 close behind (V2: 10 shapes at 256 vs 9 at 512; V4: 9 at 256 vs 8 at 128). Per-shape winners are in `results/summary/kernel_stats.csv`.

### 5.5 Launch overhead (CUDA Graph vs ordinary launches)
For the smallest shapes, capturing launches in a graph lowers the per-call time by about 1.3 µs
(V4 1x256: 3.35 → 2.03 µs; V3 1x1024: 3.60 → 2.32 µs). Ordinary-launch numbers below about
5 µs therefore include host launch rate, not only kernel execution.

### Ablation (reuse, ordinary launches, t256, median µs)

| shape | V1 | V2 | V3 | V4 | best |
|---|---:|---:|---:|---:|---|
| 1x256 | 4.31 | 3.60 | 3.45 | 3.35 | V4 |
| 1x1024 | 5.40 | 4.86 | 3.60 | 4.23 | V3 |
| 1x4096 | 10.40 | 9.70 | 4.79 | 4.81 | V3/V4 (same kernel) |
| 32x1024 | 5.63 | 5.08 | 3.86 | 4.91 | V3 |
| 512x1024 | 7.21 | 6.32 | 5.16 | 5.61 | V3 |
| 512x4096 | 14.94 | 13.31 | 9.53 | 9.53 | V3/V4 (same kernel) |
| 2048x1024 | 16.89 | 13.23 | 9.49 | 8.87 | V4 |
| 4096x256 | 20.63 | 12.57 | 10.78 | 5.78 | V4 |
| 4096x768 | 26.68 | 19.84 | 13.76 | 10.64 | V4 |
| 4096x1024 | 36.58 | 31.73 | 23.05 | 22.16 | V4 |
| 4096x4096 | 150.85 | 145.49 | 84.15 | 84.17 | V3/V4 (same kernel) |

Full tables for all 16 regular shapes, both cache modes and graph mode:
`results/summary/summary.md`.

## 6. Comparison with PyTorch (operator/API mode)

Functional `ln_ext.layernorm` vs `torch.nn.functional.layer_norm` (PyTorch 2.11.0+cu128).
Both allocate outputs, run under `inference_mode`, and are timed in the same shuffled batches.
GPU-stream and host-wall times agree within 0.1 µs, so only GPU-stream times are shown.
Source: `results/summary/operator_speedups.csv` (2 jobs).

* **V3 and V4 are faster than PyTorch on all 20 shapes in both cache modes, separated in both
  jobs.** Best custom variant vs PyTorch: 1.04x (wide_feature [8,128,4096], reuse) to
  2.39x (4096x256, reuse). Under rotation the range is 1.17x (4096x1024) to 2.08x (1x4096).
* **V1 is slower than PyTorch on 10 of 20 shapes** (0.63x at [8,128,4096], 0.65x at 4096x256,
  0.88x at 1x4096). The baseline only wins where both are near the launch-overhead floor.
* For R <= 512 and H <= 1024, PyTorch's call takes about 8.8–9.1 µs and the custom op
  about 5.3–5.5 µs (reuse). Nsight Systems profiled only one of these small shapes, 1x4096,
  where PyTorch's kernel itself takes 8.35 µs vs 4.10 µs for V3. For the other small shapes the
  split between kernel time and per-call overhead was not measured.
* The smallest margin is at [8,128,4096] (reuse 25.8 vs 26.8 µs; rotate 27.0 vs 32.2 µs).

| shape | PyTorch µs | best custom µs | speedup (reuse) | speedup (rotate) |
|---|---:|---:|---:|---:|
| decode_like [1,1,4096] | 9.15 | 5.35 (V3) | 1.71x | 1.92x |
| moderate_seq [1,128,768] | 9.09 | 5.35 (V3) | 1.70x | 1.65x |
| many_rows [4,512,1024] | 14.06 | 9.00 (V4) | 1.56x | 1.23x |
| wide_feature [8,128,4096] | 26.77 | 25.82 (V4) | 1.04x | 1.19x |
| 4096x256 | 13.39 | 5.60 (V4) | 2.39x | 1.56x |
| 4096x4096 | 121.25 | 84.22 (V4) | 1.44x | 1.44x |

## 7. Recommendation

* For contiguous FP32 forward inference on A100: use V3 when R <= 512 or H > 1024, and V4
  (warp per row) when R is in the thousands and H <= 1024. Change V4's dispatch to depend
  on R before relying on it for small batches.
* Keep PyTorch's implementation for anything outside this contract: autograd/backward,
  FP16/BF16, non-contiguous inputs, and shapes not measured here. At [8,128,4096] the measured
  margin (1.04x reuse) is too small to justify a custom op.
* Do not use V1 or V2 in production; V1 is slower than PyTorch on half the shapes.

## 8. Limitations

* FP32 forward only; no backward, mixed precision, residual fusion or model-level integration.
* Nsight Compute counters were unavailable (driver resource held, likely by DCGM), so
  bottleneck statements rest on timing scaling, not on stall or occupancy counters.
* `reuse` timings are L2-resident for 15 of the 16 regular shapes; `rotate` timings exceed 4x
  L2 for every shape.
* Batch-average times are not per-request latency distributions.
* Both benchmark jobs ran on single A100s on shared nodes (sg004, sg038). nvidia-smi showed no
  other process on the allocated GPU at job start; clocks were not locked (SM 1410 MHz at the
  environment check).
* V0 misses the tolerance at 1024x4096 because of its FP32 serial sum. It is a learning
  baseline only.

## 9. Five-minute explanation outline

1. What LayerNorm computes, and why the shifted two-pass form was chosen (5.7e-6 vs PyTorch's 1.45e-4 worst error on offset inputs).
2. Mapping: one block per row (V1-V3) or one warp per row (V4); thread t handles features
   t, t+T, ...; reductions via shared memory (V1) or shuffles (V2+).
3. Baseline bottleneck: V1 is latency-bound at small R (10.4 µs for one 4096-wide row) and re-reads X with scalar loads at large shapes (0.90 TB/s effective).
4. The change that mattered: register fragment + float4 (V3), 1.57–1.73x geometric mean over V1; warp per row helps many short rows (4096x256: 2.39x vs PyTorch) and hurts R <= 32.
5. Controls: FP64 oracle, sanitizers, shuffled interleaved batches, IQR, cache modes,
   graph vs launch timing, repeat in a second allocation.
6. Recommendation (Section 7), including where PyTorch stays the right choice.
