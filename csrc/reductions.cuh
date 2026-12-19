// Device-side reduction helpers shared by the LayerNorm kernels.
#pragma once

#include <cuda_runtime.h>

namespace ln {
namespace dev {

constexpr unsigned kFullMask = 0xffffffffu;

// Butterfly sum across the 32 lanes of a warp. Every lane of the warp must
// call this (the kernels guarantee full-warp participation because block
// sizes are multiples of 32 and no lane exits before the reduction).
// After the loop every lane holds the full sum.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(kFullMask, v, offset);
  }
  return v;
}

// Classic shared-memory tree reduction (V1).
// Requirements: blockDim.x is a power of two; `smem` holds blockDim.x floats.
// Every thread of the block must call this; the result is returned to all.
__device__ __forceinline__ float block_sum_smem(float v, float* smem) {
  const int tid = threadIdx.x;
  smem[tid] = v;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (tid < s) smem[tid] += smem[tid + s];
    __syncthreads();
  }
  const float total = smem[0];
  // Keep a slow thread's read of smem[0] from racing with the next call's
  // smem[tid] write.
  __syncthreads();
  return total;
}

// Warp-shuffle reduction plus one small cross-warp step (V2, V3).
// Requirements: blockDim.x is a multiple of 32 and <= 1024; `smem` holds 33
// floats (32 per-warp partials + one broadcast slot). Every thread of the
// block must call this; the result is returned to all.
//
// Synchronization argument (two barriers per call):
//  * barrier A orders the per-warp partial writes before warp 0 reads them;
//  * barrier B orders the broadcast-slot write before every thread reads it.
//  * Partials live in smem[0..31] and the result in smem[32]. In a following
//    call, partial writes happen after this call's barrier B (so warp 0 has
//    finished reading partials), and the new broadcast write happens after the
//    next call's barrier A (so every thread has read this call's result).
__device__ __forceinline__ float block_sum_warp(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;

  v = warp_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();  // barrier A

  if (warp == 0) {
    float p = (lane < nwarps) ? smem[lane] : 0.0f;  // neutral value for absent warps
    p = warp_sum(p);
    if (lane == 0) smem[32] = p;
  }
  __syncthreads();  // barrier B
  return smem[32];
}

}  // namespace dev
}  // namespace ln
