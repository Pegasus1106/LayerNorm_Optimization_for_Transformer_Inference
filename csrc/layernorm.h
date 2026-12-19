// Shared host-side interface for the LayerNorm forward kernels.
//
// Numerical contract (see README.md, "Numerical contract"):
//   X: contiguous FP32 [R, H], gamma/beta: contiguous FP32 [H], Y: contiguous FP32 [R, H]
//   mean_r = sum_j X[r,j] / H
//   var_r  = sum_j (X[r,j] - mean_r)^2 / H          (biased / population variance)
//   Y[r,j] = (X[r,j] - mean_r) * rsqrt(var_r + eps) * gamma[j] + beta[j]
// Every variant uses FP32 accumulation and the same shifted two-pass
// computation. With K = X[r,0] (any value from the row works):
//   m   = sum_j (X[r,j] - K) / H                 (mean_r = K + m)
//   var = sum_j ((X[r,j] - K) - m)^2 / H
//   Y   = ((X[r,j] - K) - m) * rsqrt(var + eps) * gamma[j] + beta[j]
// This is algebraically identical to the definition above. The shift removes
// a large common offset before accumulation, so the FP32 sums do not lose the
// row's spread to cancellation (x - K is exact when x and K are within a
// factor of two). The cost is one broadcast load and one subtract per element.
// The naive E[x^2] - E[x]^2 formula is never used. Y must not overlap X,
// gamma or beta.
//
// This header must stay free of PyTorch includes so the standalone C++
// timing harness (bench/bench_kernel.cu) can use the same kernels.
#pragma once

#include <cstdint>
#include <string>

#include <cuda_runtime_api.h>

namespace ln {

enum class Variant : int {
  V0 = 0,  // one thread per row (learning baseline)
  V1 = 1,  // one block per row, shared-memory tree reductions
  V2 = 2,  // one block per row, warp-shuffle reductions + small cross-warp step
  V3 = 3,  // one block per row, row fragment held in registers, guarded float4 loads
  V4 = 4,  // shape dispatch: warp-per-row for small H, V3 otherwise
};

// The concrete kernel that a (variant, shape, threads, alignment) request runs.
enum class Kernel : int {
  ThreadPerRow = 0,   // ln_v0_thread_per_row
  BlockSmem = 1,      // ln_v1_block_smem
  BlockWarp = 2,      // ln_v2_block_warp
  BlockRegs = 3,      // ln_v3_block_regs<ITEMS, VEC4>
  WarpPerRow = 4,     // ln_v4_warp_per_row<ITEMS, VEC4>
};

// Register-fragment limits. A thread holds at most ITEMS units, where a unit
// is one float4 (vectorized path) or one float (scalar path).
constexpr int kMaxItemsVec4 = 8;     // 32 floats per thread
constexpr int kMaxItemsScalar = 16;  // 16 floats per thread
// V4 uses one warp per row when H <= this value and the row fits in a warp's
// registers. This threshold is a hypothesis to be checked by measurement.
constexpr int64_t kV4SmallHMax = 1024;

struct Args {
  const float* x;
  const float* gamma;
  const float* beta;
  float* y;
  int64_t rows;    // R
  int64_t hidden;  // H
  float eps;
};

// Resolved launch configuration.
struct Plan {
  Variant variant;
  Kernel kernel;
  int threads;  // threads per block
  int items;    // register units per thread (BlockRegs / WarpPerRow only)
  bool vec4;    // float4 path (BlockRegs / WarpPerRow only)
};

// Returns an empty string when the request is supported, otherwise a
// human-readable reason. Checks only scalar parameters (not pointers).
std::string validate(Variant v, int64_t rows, int64_t hidden, int threads, float eps);

// True when every row of X/Y and gamma/beta can be read as float4:
// H % 4 == 0 and all four base pointers are 16-byte aligned. Because the row
// stride is H floats, H % 4 == 0 plus an aligned base implies aligned rows.
bool vec4_compatible(const Args& a);

// Chooses the concrete kernel. Call validate() first.
Plan make_plan(Variant v, const Args& a, int threads);

// Short label such as "v3:block_regs:vec4:items4:t256" for result files.
std::string plan_name(const Plan& p);

// Launches the planned kernel on `stream`. Returns the launch error (if any).
cudaError_t launch(const Plan& p, const Args& a, cudaStream_t stream);

// Convenience: validate + plan + launch. Returns cudaErrorInvalidValue and
// fills *why when the request is invalid.
cudaError_t forward(Variant v, const Args& a, int threads, cudaStream_t stream,
                    std::string* why = nullptr);

bool parse_variant(const std::string& s, Variant* out);
const char* variant_name(Variant v);

// Per-kernel launchers, defined in layernorm_v*.cu.
cudaError_t launch_v0(const Args& a, int threads, cudaStream_t s);
cudaError_t launch_v1(const Args& a, int threads, cudaStream_t s);
cudaError_t launch_v2(const Args& a, int threads, cudaStream_t s);
cudaError_t launch_v3(const Args& a, int threads, int items, bool vec4, cudaStream_t s);
cudaError_t launch_v4(const Args& a, int threads, int items, bool vec4, cudaStream_t s);

}  // namespace ln
