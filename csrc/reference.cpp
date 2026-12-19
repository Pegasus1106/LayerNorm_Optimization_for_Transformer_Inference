// High-precision CPU LayerNorm oracle. No CUDA or PyTorch dependency, so it
// can be built and tested on a CPU-only machine (see tests/test_reference_cpu.py).
#include "reference.h"

#include <cmath>

namespace {

template <class T>
int reference_impl(const T* x, const T* gamma, const T* beta, double* y, int64_t rows,
                   int64_t hidden, double eps) {
  if (!x || !gamma || !beta || !y || rows < 1 || hidden < 1 || !(eps >= 0.0) ||
      !std::isfinite(eps)) {
    return 1;
  }
  const double inv_h = 1.0 / static_cast<double>(hidden);
  for (int64_t r = 0; r < rows; ++r) {
    const T* xr = x + r * hidden;
    double* yr = y + r * hidden;
    double sum = 0.0;
    for (int64_t j = 0; j < hidden; ++j) sum += static_cast<double>(xr[j]);
    const double mean = sum * inv_h;
    double sq = 0.0;
    for (int64_t j = 0; j < hidden; ++j) {
      const double d = static_cast<double>(xr[j]) - mean;
      sq += d * d;
    }
    const double var = sq * inv_h;  // biased (population) variance, as in PyTorch
    const double rstd = 1.0 / std::sqrt(var + eps);
    for (int64_t j = 0; j < hidden; ++j) {
      yr[j] = (static_cast<double>(xr[j]) - mean) * rstd * static_cast<double>(gamma[j]) +
              static_cast<double>(beta[j]);
    }
  }
  return 0;
}

}  // namespace

extern "C" {

int ln_reference_f32in_f64out(const float* x, const float* gamma, const float* beta, double* y,
                              int64_t rows, int64_t hidden, double eps) {
  return reference_impl(x, gamma, beta, y, rows, hidden, eps);
}

int ln_reference_f64(const double* x, const double* gamma, const double* beta, double* y,
                     int64_t rows, int64_t hidden, double eps) {
  return reference_impl(x, gamma, beta, y, rows, hidden, eps);
}

}  // extern "C"
