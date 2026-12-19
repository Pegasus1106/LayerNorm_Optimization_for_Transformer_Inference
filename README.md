# CUDA C++ LayerNorm forward for transformer inference

A FP32 LayerNorm forward operator in CUDA C++ with five kernel variants, a PyTorch
extension, an FP64 reference, a correctness and sanitizer suite, two benchmark modes, and
profiling scripts. The project plan is in `NVIDIA_JR2014130_CUDA_Project_Plan.md`.

**Status.** Built and measured on an ASU Sol A100-SXM4-80GB (jobs 4614560, 4614622, 4614683,
4615316). 1120 GPU tests pass, compute-sanitizer reports no errors, and the benchmarks were
repeated on two nodes. Nsight Compute counters were unavailable on the node (see Limitations).
Interpretation: `docs/analysis.md`. Generated tables: `results/summary/summary.md`.

## Numerical contract

| item | contract |
|---|---|
| x | contiguous CUDA float32, any rank >= 1, last dim H >= 1, at least one row; viewed as [R, H] |
| gamma, beta | contiguous CUDA float32, shape [H], same device as x |
| out | same shape, float32, contiguous, same device, must not overlap x/gamma/beta |
| math | mean and biased variance over the last dim; y = (x − mean)·(var + eps)^−½·gamma + beta |
| eps | finite, >= 0 (default 1e-5) |
| scope | forward inference; call under `torch.inference_mode()` |
| stream | launches on PyTorch's current CUDA stream for x's device |
| rejected | wrong dtype, CPU tensors, non-contiguous tensors, shape mismatch, aliasing output, empty tensors, mismatched devices, unknown variant, threads not a power of two in [32, 1024] |

All variants accumulate in FP32 with a shifted two-pass method: subtract the row's first
element, reduce the mean of the shifted values, then reduce the centered squares. See
`docs/analysis.md` Section 2 for why.

Tolerance: |y − ref| <= 1e-5 + 1e-4·|ref| against PyTorch (ordinary inputs) and against the
FP64 oracle (all inputs, including large-offset and near-constant rows). Justification is in
`tests/ln_testlib.py`.

## Variants

| name | kernel(s) | design |
|---|---|---|
| v0 | `ln_v0_thread_per_row` | one thread per row (learning baseline, not benchmarked by default) |
| v1 | `ln_v1_block_smem` | one block per row, shared-memory tree reductions (baseline) |
| v2 | `ln_v2_block_warp` | v1 with warp-shuffle reductions and a 33-float cross-warp step |
| v3 | `ln_v3_block_regs<ITEMS,VEC4>` | row held in registers, float4 loads when aligned; falls back to v2 when the row does not fit |
| v4 | `ln_v4_warp_per_row<ITEMS,VEC4>` | one warp per row for H <= 1024, otherwise the v3 kernel |

`plan_name()` returns the exact kernel a call will run (for example
`v3:block_regs:vec4:items4:t256` or `v3:block_warp:t128` for a fallback). Every result row
records it in `kernel_config`.

## Layout

| path | purpose |
|---|---|
| `csrc/layernorm.h`, `csrc/dispatch.cpp` | contract, validation, plan selection, launch dispatch (no PyTorch dependency) |
| `csrc/reductions.cuh`, `csrc/row_fragment.cuh` | warp/block reductions, register-fragment row code |
| `csrc/layernorm_v0.cu` … `layernorm_v4.cu` | kernels |
| `csrc/reference.cpp` | FP64 CPU oracle (plain C++, also loadable with ctypes) |
| `csrc/bindings.cpp` | PyTorch tensor validation, device guard, current stream, Python API |
| `ln_ext/` | JIT build/loader (`ln_ext.load()`), environment metadata |
| `tests/test_correctness.py` | GPU tests: PyTorch and FP64 comparisons, tails, difficult inputs, layouts, streams, error messages |
| `tests/test_reference_cpu.py` | CPU-only tests of the oracle |
| `tests/sanitizer_case.py` | small cases for compute-sanitizer through PyTorch |
| `bench/bench_kernel.cu` | custom-kernel timing harness (preallocated buffers, CUDA events, optional CUDA Graph) |
| `bench/bench_operator.py` | functional custom op vs `torch.nn.functional.layer_norm`, host wall and GPU stream time |
| `bench/profile_case.py` | exact warmup/measured launch counts with NVTX ranges for nsys/ncu |
| `scripts/run_gpu_job.sh` | all stages on the allocation (env, build, test, sanitize, bench, profile, summarize) |
| `scripts/asu_config.example.sh` | template for your Slurm account/partition/GPU request and modules |
| `scripts/run_sanitizers.sh`, `scripts/run_profiles.sh` | sanitizer and profiler sweeps |
| `scripts/summarize.py` | medians, IQR, effective bandwidth, speedups, geometric means, plots |
| `scripts/env_check.py`, `scripts/hello_cuda.cu` | session-1 inventory and smoke test |
| `scripts/byte_table.py`, `scripts/fp32_emulation.py` | bytes-per-case table; CPU emulation of the FP32 arithmetic |
| `results/raw/`, `results/profiles/`, `results/summary/` | measurements, profiler captures, generated tables |
| `docs/analysis.md` | hypotheses, evidence, interpretation, recommendation (A100 sections to fill) |

## Running on the A100

1. **Configure the job.** `cp scripts/asu_config.example.sh scripts/asu_config.sh`, then fill
   in the account, partition, GPU request and `module load` lines that worked in your A100
   lab. The file is git-ignored.
2. **Commit** so result files carry a clean commit hash (`git commit`).
3. **Submit** everything: `scripts/run_gpu_job.sh submit`
   or, inside an interactive GPU allocation: `scripts/run_gpu_job.sh run`.
   Run individual stages with e.g. `scripts/run_gpu_job.sh run env build test`.
4. **Check stage status** in `results/raw/stages_<job>.txt`. A failing stage does not stop
   later stages and is never reported as passed.
5. **Repeat** the `bench_kernel bench_operator summarize` stages in a second allocation.
   `summarize.py` marks a speedup "faster" only when the IQRs separate in every job.
6. **Fill** the _A100 evidence_ sections of `docs/analysis.md` from `results/summary/` and
   `results/profiles/<job>/`.

Stage order follows the plan's gates: no variant enters the timing results unless it passes
the correctness check inside the harness, and the test and sanitizer stages run before
benchmarking.

### Individual commands

```bash
python scripts/env_check.py                      # inventory -> results/raw/env_<job>.{txt,json}
make hello && build/hello_cuda                   # CUDA smoke test
python -c "import ln_ext; ln_ext.load(verbose=True)"   # build the extension (arch from the device)
python -m pytest tests -v -rs                    # correctness suite
make bench                                       # build/bench_kernel
build/bench_kernel --cache-mode reuse --out results/raw/k.csv --meta results/raw/k.json
build/bench_kernel --check-only --variants v0,v1,v2,v3,v4 --shapes 17x769,3x4097
python bench/bench_operator.py --cache-mode reuse --out results/raw/op.csv
scripts/run_sanitizers.sh; scripts/run_profiles.sh
python scripts/summarize.py --kernel results/raw/kernel_*.csv --operator results/raw/operator_*.csv
```

### CPU-only checks (no GPU)

```bash
python -m pip install numpy pytest
make cpu-check            # FP64 oracle tests + Python syntax
python scripts/fp32_emulation.py
```

## Benchmark modes

* **Custom kernel** (`bench_kernel`): preallocated buffers, plan chosen before timing, CUDA
  events on one non-blocking stream, 100 warmup calls, calls per batch calibrated to about
  30 ms, 15 batches, configurations shuffled within every round. `timing_mode` is
  `kernel_launch` (ordinary launches) or `kernel_graph` (the same launches captured in a CUDA
  Graph, which removes host launch gaps). `cache_mode` is `reuse` (one buffer set) or `rotate`
  (enough buffer sets that the X+Y working set is at least 4x L2; gamma/beta are reused).
* **Operator/API** (`bench_operator.py`): `ln_ext.layernorm` vs
  `torch.nn.functional.layer_norm`; both allocate their output. Rows with
  `timing_mode=operator_host_wall` (synchronized host time) and `operator_gpu_stream`
  (CUDA events) come from the same batches. These numbers are not comparable with
  custom-kernel timings.

Reported statistic: median and IQR over batches of batch-average µs per call. Effective
activation bandwidth = 8·R·H bytes / time. This is a declared logical-byte count, not measured
HBM traffic, and it can exceed the HBM peak when data stays in L2.

## Environment record

| item | value |
|---|---|
| GPU | NVIDIA A100-SXM4-80GB, cc 8.0, 108 SMs, 40 MiB L2, MIG disabled |
| driver / CUDA | driver 615.71.09 (supports CUDA 13.4); toolkit module cuda-12.8.1-gcc-12.1.0 (runtime 12080) |
| PyTorch | 2.11.0+cu128 (conda env `gpulab`), Python 3.12 |
| host compiler | GCC 12.5.0 (`module load gcc/12.5.0`; system GCC 8.5 is too old for PyTorch headers) |
| Slurm request | `-A class_cse543spring2026 -p public -q class -G a100:1 -c 8 --mem=32G` (`scripts/asu_config.sh`) |
| jobs | 4614560 env, 4614622 build + tests, 4614683 sanitize/bench/profile (sg004), 4615316 repeat bench (sg038) |
| GPU sharing | 1 GPU on a shared node; no other process on the GPU at job start; clocks not locked (SM 1410 MHz) |
| profiler access | Nsight Systems works; Nsight Compute fails with "driver resource unavailable" (DCGM likely active) |

## Results

From two benchmark jobs, FP32, eps 1e-5. "Faster" means non-overlapping IQRs in both jobs.

* **Correctness:** max abs error 4.8e-6 vs PyTorch on ordinary inputs, and 5.7e-6 vs an FP64
  oracle on large-offset and near-constant inputs, where PyTorch's own error reaches 1.45e-4.
* **Kernel mode, vs the V1 baseline** (geometric mean over the 16 regular shapes, t256):
  V2 1.18x, V3 1.57x, V4 1.60x with ordinary launches and reused buffers; V3 1.64x when
  rotating buffers beyond L2. 4096x4096: 150.9 → 84.2 µs, 1.60 TB/s effective.
* **Operator mode, vs `torch.nn.functional.layer_norm`:** the best custom variant is faster
  on all 20 shapes in both cache modes, by 1.04x ([8,128,4096], reuse) to 2.39x (4096x256,
  reuse). V1 alone is slower than PyTorch on 10 of the 20 shapes.
* **Regression found:** V4's warp-per-row path is slower than V3 when R <= 32 (for example
  1x1024: 4.23 vs 3.60 µs). Its dispatch rule should also depend on R.

## Limitations

FP32 forward only. Nsight Compute counters were not available, so bottleneck statements rest on timing scaling and Nsight Systems durations. V0 misses the tolerance at 1024x4096. Full list: `docs/analysis.md` Section 8.
