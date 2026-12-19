// V3: one block per row, row fragment held in registers, guarded float4 loads.
// Hypothesis: reading X once (instead of three times as in V1/V2) and issuing
// 16-byte loads reduces memory instructions enough to outweigh the extra
// registers per thread. The dispatcher selects ITEMS (units per thread) at
// launch time and only uses float4 when every row and parameter pointer is
// 16-byte aligned; otherwise it uses the scalar register path. Rows that do
// not fit in registers are routed to V2 by the dispatcher.
#include "layernorm.h"
#include "reductions.cuh"
#include "row_fragment.cuh"

namespace ln {
namespace {

struct BlockReduce {
  float* smem;
  __device__ __forceinline__ float operator()(float v) const { return dev::block_sum_warp(v, smem); }
};

}  // namespace

template <int ITEMS, bool VEC4>
__global__ void ln_v3_block_regs(const float* __restrict__ x,
                                 const float* __restrict__ gamma,
                                 const float* __restrict__ beta,
                                 float* __restrict__ y, int hidden, float eps) {
  __shared__ float smem[33];
  const int64_t row = blockIdx.x;
  dev::normalize_row_regs<ITEMS, VEC4>(x + row * hidden, gamma, beta, y + row * hidden, hidden,
                                       eps, threadIdx.x, blockDim.x, BlockReduce{smem});
}

namespace {

template <int ITEMS, bool VEC4>
cudaError_t launch_t(const Args& a, int threads, cudaStream_t s) {
  ln_v3_block_regs<ITEMS, VEC4><<<static_cast<unsigned>(a.rows), threads, 0, s>>>(
      a.x, a.gamma, a.beta, a.y, static_cast<int>(a.hidden), a.eps);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_v3(const Args& a, int threads, int items, bool vec4, cudaStream_t s) {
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
