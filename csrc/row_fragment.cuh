// Register-resident row normalization shared by V3 (block per row) and V4
// (warp per row). A group of `nthreads` threads owns one row. Each thread
// loads up to ITEMS units (float4 when VEC4, float otherwise) into registers
// once (shifted by the row's first element, see layernorm.h), then computes
// the mean, centered variance and output from registers. X is therefore read
// from global memory once instead of three times.
#pragma once

#include <cuda_runtime.h>

namespace ln {
namespace dev {

__device__ __forceinline__ float unit_shift(float v, float k) { return v - k; }
__device__ __forceinline__ float4 unit_shift(float4 v, float k) {
  return make_float4(v.x - k, v.y - k, v.z - k, v.w - k);
}

__device__ __forceinline__ float unit_sum(float v) { return v; }
__device__ __forceinline__ float unit_sum(float4 v) { return (v.x + v.y) + (v.z + v.w); }

__device__ __forceinline__ float unit_sq_dev(float v, float m) {
  const float d = v - m;
  return d * d;
}
__device__ __forceinline__ float unit_sq_dev(float4 v, float m) {
  const float a = v.x - m, b = v.y - m, c = v.z - m, d = v.w - m;
  return (a * a + b * b) + (c * c + d * d);
}

__device__ __forceinline__ float unit_norm(float v, float m, float rstd, float g, float b) {
  return (v - m) * rstd * g + b;
}
__device__ __forceinline__ float4 unit_norm(float4 v, float m, float rstd, float4 g, float4 b) {
  float4 o;
  o.x = (v.x - m) * rstd * g.x + b.x;
  o.y = (v.y - m) * rstd * g.y + b.y;
  o.z = (v.z - m) * rstd * g.z + b.z;
  o.w = (v.w - m) * rstd * g.w + b.w;
  return o;
}

template <bool VEC4> struct UnitType { using type = float; };
template <> struct UnitType<true> { using type = float4; };

__device__ __forceinline__ float zero_unit(float*) { return 0.0f; }
__device__ __forceinline__ float4 zero_unit(float4*) { return make_float4(0.f, 0.f, 0.f, 0.f); }

// `reduce` must return the sum of its argument over all `nthreads` threads
// of the group, to every thread of the group.
//
// Preconditions (enforced by the host dispatcher):
//   * hidden_units <= ITEMS * nthreads
//   * VEC4: hidden % 4 == 0 and xr, yr, gamma, beta are 16-byte aligned
template <int ITEMS, bool VEC4, class Reduce>
__device__ __forceinline__ void normalize_row_regs(const float* __restrict__ xr,
                                                   const float* __restrict__ gamma,
                                                   const float* __restrict__ beta,
                                                   float* __restrict__ yr, int hidden,
                                                   float eps, int tid, int nthreads,
                                                   Reduce reduce) {
  using U = typename UnitType<VEC4>::type;
  const int units = VEC4 ? (hidden >> 2) : hidden;
  const U* xu = reinterpret_cast<const U*>(xr);
  const U* gu = reinterpret_cast<const U*>(gamma);
  const U* bu = reinterpret_cast<const U*>(beta);
  U* yu = reinterpret_cast<U*>(yr);
  const float h = static_cast<float>(hidden);
  const float k = xr[0];  // per-row shift; every thread reads the same address

  U v[ITEMS];  // shifted values x - k
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int j = i * nthreads + tid;  // coalesced: consecutive threads, consecutive units
    if (j < units) {
      v[i] = unit_shift(xu[j], k);
      sum += unit_sum(v[i]);
    } else {
      v[i] = zero_unit(static_cast<U*>(nullptr));
    }
  }
  const float m = reduce(sum) / h;  // mean of shifted values

  float sq = 0.0f;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int j = i * nthreads + tid;
    if (j < units) sq += unit_sq_dev(v[i], m);  // padded units are excluded
  }
  const float rstd = rsqrtf(reduce(sq) / h + eps);

#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int j = i * nthreads + tid;
    if (j < units) yu[j] = unit_norm(v[i], m, rstd, gu[j], bu[j]);
  }
}

}  // namespace dev
}  // namespace ln
