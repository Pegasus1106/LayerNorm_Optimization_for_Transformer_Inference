// V4 small-H strategy: one warp per row, several rows per block, register
// fragment with guarded float4 loads, warp-shuffle reductions only (no shared
// memory, no __syncthreads). Used by the V4 dispatcher when H <= kV4SmallHMax;
// larger rows use the V3 kernel. Hypothesis: for small H, a 256-thread block
// per row leaves most threads idle and pays two block barriers per reduction,
// while a warp per row keeps all lanes busy and synchronizes only within a warp.
#include "layernorm.h"
#include "reductions.cuh"
#include "row_fragment.cuh"

namespace ln {
namespace {

struct WarpReduce {
  __device__ __forceinline__ float operator()(float v) const { return dev::warp_sum(v); }
};

}  // namespace

template <int ITEMS, bool VEC4>
__global__ void ln_v4_warp_per_row(const float* __restrict__ x,
                                   const float* __restrict__ gamma,
                                   const float* __restrict__ beta,
                                   float* __restrict__ y, int64_t rows, int hidden,
                                   float eps) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
  // The whole warp leaves together, so the full-mask shuffles below always
  // see all 32 lanes. There are no block-level barriers in this kernel.
  if (row >= rows) return;
  dev::normalize_row_regs<ITEMS, VEC4>(x + row * hidden, gamma, beta, y + row * hidden, hidden,
                                       eps, lane, 32, WarpReduce{});
}

namespace {

template <int ITEMS, bool VEC4>
cudaError_t launch_t(const Args& a, int threads, cudaStream_t s) {
  const int rows_per_block = threads / 32;
  const int64_t blocks = (a.rows + rows_per_block - 1) / rows_per_block;
  ln_v4_warp_per_row<ITEMS, VEC4><<<static_cast<unsigned>(blocks), threads, 0, s>>>(
      a.x, a.gamma, a.beta, a.y, a.rows, static_cast<int>(a.hidden), a.eps);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_v4(const Args& a, int threads, int items, bool vec4, cudaStream_t s) {
  if (vec4) {
    switch (items) {
      case 1: return launch_t<1, true>(a, threads, s);
      case 2: return launch_t<2, true>(a, threads, s);
      case 4: return launch_t<4, true>(a, threads, s);
      case 8: return launch_t<8, true>(a, threads, s);
    }
  } else {
    switch (items) {
      case 1: return launch_t<1, false>(a, threads, s);
      case 2: return launch_t<2, false>(a, threads, s);
      case 4: return launch_t<4, false>(a, threads, s);
      case 8: return launch_t<8, false>(a, threads, s);
      case 16: return launch_t<16, false>(a, threads, s);
    }
  }
  return cudaErrorInvalidValue;
}

}  // namespace ln
