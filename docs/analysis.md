# LayerNorm forward on A100: hypotheses, evidence and conclusions

Status: **design and pre-GPU evidence complete; A100 measurements not yet collected.**
Every section marked _A100 evidence_ must be filled from files under `results/` produced by
`scripts/run_gpu_job.sh`. Until then this document contains no performance claims. Nothing
here should be copied into a resume before those sections are filled with measured values.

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

_A100 evidence:_ `results/raw/correctness_errors_<job>.csv` (max abs, RMS, failure counts per
case), `results/raw/pytest_<job>.xml`, `results/raw/sanitizer_<job>/summary.txt`.

| check | result (fill from job) |
|---|---|
| pytest (passed / failed / skipped) | |
| largest max_abs vs PyTorch, ordinary inputs | |
| largest max_abs vs FP64 oracle, difficult inputs | |
| PyTorch GPU max_abs vs oracle on the same difficult inputs | |
| memcheck / racecheck / synccheck / initcheck (harness) | |
| memcheck / racecheck / synccheck (PyTorch path) | |

## 3. Variants and the question each answers

| version | design | hypothesis to test | expected cost |
|---|---|---|---|
| V0 | one thread per row | learning baseline only | uncoalesced; serial over H |
| V1 | block per row, block-strided loops, shared-memory tree, 3 reads of X | the parallel baseline | log2(T) barriers per reduction, 2 reductions |
| V2 | V1 + warp-shuffle reductions, 33-float cross-warp step | fewer barriers and shared-memory ops shorten each reduction | none expected; reductions may not be the bottleneck |
| V3 | row fragment in registers, float4 loads when aligned, scalar otherwise, V2 fallback when the row does not fit | one global read of X and 16-byte accesses cut memory instructions and L1/L2 traffic | registers: up to 32 floats per thread (vec4) or 16 (scalar) |
| V4 | warp per row (T/32 rows per block) when H <= 1024, else V3 | for small H, a 256-thread block leaves lanes idle and pays block barriers; a warp per row avoids both | R = 1 gets a single warp |

Registers and spills per instantiation: `results/raw/ptxas_<job>.txt` (`make ptxas`).

## 4. Baseline bottleneck (V1) — _A100 evidence_

Profile cases: small-row 1x4096, many-row 4096x1024, large-H 1024x4096
(`scripts/run_profiles.sh`, outputs in `results/profiles/<job>/`).

For each case record from Nsight Compute: duration, DRAM and L2 throughput (% of peak), L1
hit rate, achieved occupancy and its limiter, registers per thread, top warp stall reasons.
From Nsight Systems, record the gap between consecutive kernels in the measured NVTX range.

| case | duration | DRAM % | L2 % | occupancy | top stalls | launch gap | interpretation |
|---|---|---|---|---|---|---|---|
| 1x4096 | | | | | | | |
| 4096x1024 | | | | | | | |
| 1024x4096 | | | | | | | |

Explain the bottleneck from the combined evidence. A single high utilization percentage is
not a diagnosis.

## 5. Optimization experiments — _A100 evidence_

For each change: hypothesis, what changed (one thing), correctness status, measured result
per shape (`results/summary/kernel_speedups.csv`), and whether the IQRs separate in every job.

### 5.1 V2 vs V1 (reductions)
### 5.2 V3 vs V2 (register fragment + vector loads)
### 5.3 V4 vs V3 (small-H dispatch)
### 5.4 Threads-per-block sweep (128 / 256 / 512)

Ablation table (fill from `results/summary/kernel_speedups.csv`, reuse and rotate):

| shape | V1 µs | V2/V1 | V3/V2 | V4/V3 | best config | separated in all jobs? |
|---|---|---|---|---|---|---|

## 6. Comparison with PyTorch — _A100 evidence_

Operator/API mode only (both sides allocate outputs): `results/summary/operator_speedups.csv`,
host wall and GPU stream time reported separately. List the shapes where PyTorch is faster,
and give the reason when the profile supports one.

## 7. Recommendation

State which variant you would use for which shapes, and where you would keep the framework
kernel. Base each statement on a measured, repeatable difference.

## 8. Limitations

* FP32 only; no backward, mixed precision, residual fusion or model-level integration.
* `reuse` timings are L2-resident for 15 of the 16 regular shapes.
* Batch-average times are not per-request latency distributions.
* Profiles replay kernels and change execution conditions; headline numbers come from
  unprofiled runs.
* Record here any counter restrictions, GPU sharing, or MIG configuration found in
  `results/raw/env_<job>.txt`.

## 9. Five-minute explanation outline

1. What LayerNorm computes and why the shifted two-pass form was chosen (Section 2 table).
2. Mapping: one block per row (V1-V3) or one warp per row (V4); thread t handles features
   t, t+T, ...; reductions via shared memory (V1) or shuffles (V2+).
3. Baseline bottleneck from Section 4.
4. The change that mattered, with per-shape numbers and the regressions.
5. Controls: FP64 oracle, sanitizers, shuffled interleaved batches, IQR, cache modes,
   graph vs launch timing, repeat in a second allocation.
6. Recommendation for which workload.
