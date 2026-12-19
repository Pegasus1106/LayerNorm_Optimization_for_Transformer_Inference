// High-precision CPU reference (FP64 accumulation, two-pass statistics).
// Inputs are the exact FP32 values given to the GPU, promoted to double, so
// the oracle separates input quantization from algorithmic error.
#pragma once

#include <cstdint>

extern "C" {

// y[r*H + j] = (x - mean_r) / sqrt(var_r + eps) * gamma[j] + beta[j], in double.
// Returns 0 on success, nonzero on invalid arguments.
int ln_reference_f32in_f64out(const float* x, const float* gamma, const float* beta, double* y,
                              int64_t rows, int64_t hidden, double eps);

int ln_reference_f64(const double* x, const double* gamma, const double* beta, double* y,
                     int64_t rows, int64_t hidden, double eps);

}  // extern "C"
