// V1 (required baseline): one block per row, block-strided feature loop,
// shifted two-pass statistics with shared-memory tree reductions.
//
// Thread t visits features t, t + blockDim.x, t + 2*blockDim.x, ...
// Pass 1 reduces sum(x - K) -> m. Pass 2 reduces sum(((x - K) - m)^2) -> var.
// Pass 3 writes the affine-normalized output. X is read from global memory
// three times; the second and third reads are expected to hit L1/L2 for rows
// that fit in cache, which profiling should confirm.
#include "layernorm.h"
#include "reductions.cuh"

namespace ln {

__global__ void ln_v1_block_smem(const float* __restrict__ x,
                                 const float* __restrict__ gamma,
                                 const float* __restrict__ beta,
                                 float* __restrict__ y, int hidden, float eps) {
  extern __shared__ float smem[];  // blockDim.x floats
  const int64_t row = blockIdx.x;
  const float* xr = x + row * hidden;
  float* yr = y + row * hidden;
  const float h = static_cast<float>(hidden);
  const float k = xr[0];  // per-row shift; one broadcast load

  // Threads with no valid feature contribute the neutral value 0 and still
  // take part in every barrier.
  float sum = 0.0f;
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) sum += xr[j] - k;
  const float m = dev::block_sum_smem(sum, smem) / h;

  float sq = 0.0f;
  for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
    const float d = (xr[j] - k) - m;
    sq += d * d;
  }
  const float rstd = rsqrtf(dev::block_sum_smem(sq, smem) / h + eps);

  for (int j = threadIdx.x; j < hidden; j += blockDim.x) {
    yr[j] = ((xr[j] - k) - m) * rstd * gamma[j] + beta[j];
  }
}

cudaError_t launch_v1(const Args& a, int threads, cudaStream_t s) {
  const size_t smem_bytes = static_cast<size_t>(threads) * sizeof(float);
  ln_v1_block_smem<<<static_cast<unsigned>(a.rows), threads, smem_bytes, s>>>(
      a.x, a.gamma, a.beta, a.y, static_cast<int>(a.hidden), a.eps);
  return cudaGetLastError();
}

}  // namespace ln
