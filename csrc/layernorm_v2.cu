// V2: same work distribution and passes as V1, but each block reduction uses
// warp shuffles plus one cross-warp step through 33 floats of shared memory.
// Question: does removing the log2(blockDim) shared-memory/barrier steps of
// the V1 tree change duration for these shapes?
#include "layernorm.h"
#include "reductions.cuh"

namespace ln {

__global__ void ln_v2_block_warp(const float* __restrict__ x,
                                 const float* __restrict__ gamma,
                                 const float* __restrict__ beta,
                                 float* __restrict__ y, int hidden, float eps) {
  __shared__ float smem[33];
  const int64_t row = blockIdx.x;
  const float* xr = x + row * hidden;
  float* yr = y + row * hidden;
  const float h = static_cast<float>(hidden);
  const float k = xr[0];

  float sum = 0.0f;
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) sum += xr[j] - k;
  const float m = dev::block_sum_warp(sum, smem) / h;

  float sq = 0.0f;
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
    const float d = (xr[j] - k) - m;
    sq += d * d;
  }
  const float rstd = rsqrtf(dev::block_sum_warp(sq, smem) / h + eps);

  for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
    yr[j] = ((xr[j] - k) - m) * rstd * gamma[j] + beta[j];
  }
}

cudaError_t launch_v2(const Args& a, int threads, cudaStream_t s) {
  ln_v2_block_warp<<<static_cast<unsigned>(a.rows), threads, 0, s>>>(
      a.x, a.gamma, a.beta, a.y, static_cast<int>(a.hidden), a.eps);
  return cudaGetLastError();
}

}  // namespace ln
