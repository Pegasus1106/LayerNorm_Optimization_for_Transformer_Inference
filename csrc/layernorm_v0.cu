// V0 (optional learning baseline): one thread computes one whole row.
// Expected to be slow: a thread serially walks H elements three times and
// neighbouring threads touch addresses H floats apart (uncoalesced).
//
// All variants use the same shifted two-pass statistics (see layernorm.h):
//   K = x[row, 0];  m = sum(x - K) / H;  var = sum(((x - K) - m)^2) / H
//   y = ((x - K) - m) * rsqrt(var + eps) * gamma + beta
#include "layernorm.h"

namespace ln {

__global__ void ln_v0_thread_per_row(const float* __restrict__ x,
                                     const float* __restrict__ gamma,
                                     const float* __restrict__ beta,
                                     float* __restrict__ y, int64_t rows,
                                     int64_t hidden, float eps) {
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  const float* xr = x + row * hidden;
  float* yr = y + row * hidden;
  const float h = static_cast<float>(hidden);
  const float k = xr[0];

  float sum = 0.0f;
  for (int64_t j = 0; j < hidden; ++j) sum += xr[j] - k;
  const float m = sum / h;

  float sq = 0.0f;
  for (int64_t j = 0; j < hidden; ++j) {
    const float d = (xr[j] - k) - m;
    sq += d * d;
  }
  const float rstd = rsqrtf(sq / h + eps);

  for (int64_t j = 0; j < hidden; ++j) {
    yr[j] = ((xr[j] - k) - m) * rstd * gamma[j] + beta[j];
  }
}

cudaError_t launch_v0(const Args& a, int threads, cudaStream_t s) {
  const int64_t blocks = (a.rows + threads - 1) / threads;
  ln_v0_thread_per_row<<<static_cast<unsigned>(blocks), threads, 0, s>>>(
      a.x, a.gamma, a.beta, a.y, a.rows, a.hidden, a.eps);
  return cudaGetLastError();
}

}  // namespace ln
