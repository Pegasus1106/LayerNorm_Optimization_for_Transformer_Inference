// PyTorch extension interface: tensor validation, device/stream integration.
//
//   layernorm_out(x, gamma, beta, out, eps, variant, threads)  -> None
//   layernorm(x, gamma, beta, eps, variant, threads)           -> Tensor (allocates)
//   plan_name(x, gamma, beta, out, variant, threads)           -> str
//   reference_cpu(x, gamma, beta, eps)                         -> float64 CPU Tensor
//
// x may have any number of dimensions >= 1; normalization is over the last
// dimension, and a contiguous [..., H] tensor is treated as [numel / H, H].
#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <string>

#include "layernorm.h"
#include "reference.h"

namespace {

ln::Variant parse_variant_or_throw(const std::string& name) {
  ln::Variant v;
  TORCH_CHECK(ln::parse_variant(name, &v), "layernorm: unknown variant '", name,
              "'; expected one of v0, v1, v2, v3, v4");
  return v;
}

bool ranges_overlap(const at::Tensor& a, const at::Tensor& b) {
  const auto* a0 = static_cast<const char*>(a.data_ptr());
  const auto* b0 = static_cast<const char*>(b.data_ptr());
  const auto* a1 = a0 + a.numel() * a.element_size();
  const auto* b1 = b0 + b.numel() * b.element_size();
  return a0 < b1 && b0 < a1;
}

void check_tensor(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.defined(), "layernorm: ", name, " is undefined");
  TORCH_CHECK(t.is_cuda(), "layernorm: ", name, " must be a CUDA tensor (got device ", t.device(),
              ")");
  TORCH_CHECK(t.scalar_type() == at::kFloat, "layernorm: ", name,
              " must be float32 (got ", t.scalar_type(), ")");
  TORCH_CHECK(t.is_contiguous(), "layernorm: ", name, " must be contiguous");
}

// Validates everything and returns the kernel arguments.
ln::Args check_and_make_args(const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta,
                             const at::Tensor& out, double eps, ln::Variant variant,
                             int64_t threads) {
  check_tensor(x, "x");
  check_tensor(gamma, "gamma");
  check_tensor(beta, "beta");
  check_tensor(out, "out");
  TORCH_CHECK(x.dim() >= 1, "layernorm: x must have at least 1 dimension");
  const int64_t hidden = x.size(-1);
  TORCH_CHECK(hidden >= 1, "layernorm: last dimension of x must be >= 1 (got ", hidden, ")");
  TORCH_CHECK(x.numel() >= 1, "layernorm: x must have at least one row");
  const int64_t rows = x.numel() / hidden;

  TORCH_CHECK(gamma.dim() == 1 && gamma.size(0) == hidden, "layernorm: gamma must have shape [",
              hidden, "] (got ", gamma.sizes(), ")");
  TORCH_CHECK(beta.dim() == 1 && beta.size(0) == hidden, "layernorm: beta must have shape [",
              hidden, "] (got ", beta.sizes(), ")");
  TORCH_CHECK(out.sizes() == x.sizes(), "layernorm: out must have shape ", x.sizes(), " (got ",
              out.sizes(), ")");
  TORCH_CHECK(gamma.device() == x.device() && beta.device() == x.device() &&
                  out.device() == x.device(),
              "layernorm: x, gamma, beta and out must be on the same device (got ", x.device(),
              ", ", gamma.device(), ", ", beta.device(), ", ", out.device(), ")");
  TORCH_CHECK(!ranges_overlap(out, x) && !ranges_overlap(out, gamma) && !ranges_overlap(out, beta),
              "layernorm: out must not share memory with x, gamma or beta");
  TORCH_CHECK(threads >= INT32_MIN && threads <= INT32_MAX, "layernorm: invalid threads");

  const std::string why =
      ln::validate(variant, rows, hidden, static_cast<int>(threads), static_cast<float>(eps));
  TORCH_CHECK(why.empty(), "layernorm: ", why);

  return ln::Args{x.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
                  out.data_ptr<float>(), rows, hidden, static_cast<float>(eps)};
}

void layernorm_out(const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta,
                   at::Tensor& out, double eps, const std::string& variant, int64_t threads) {
  const ln::Variant v = parse_variant_or_throw(variant);
  const ln::Args args = check_and_make_args(x, gamma, beta, out, eps, v, threads);
  const c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const ln::Plan plan = ln::make_plan(v, args, static_cast<int>(threads));
  const cudaError_t err = ln::launch(plan, args, stream);
  TORCH_CHECK(err == cudaSuccess, "layernorm: launch of ", ln::plan_name(plan),
              " failed: ", cudaGetErrorString(err));
}

at::Tensor layernorm(const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta,
                     double eps, const std::string& variant, int64_t threads) {
  // Validate x before allocating so that error messages name the input.
  check_tensor(x, "x");
  at::Tensor out = at::empty_like(x, at::MemoryFormat::Contiguous);
  layernorm_out(x, gamma, beta, out, eps, variant, threads);
  return out;
}

std::string plan_name(const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta,
                      const at::Tensor& out, const std::string& variant, int64_t threads) {
  const ln::Variant v = parse_variant_or_throw(variant);
  const ln::Args args = check_and_make_args(x, gamma, beta, out, 1e-5, v, threads);
  return ln::plan_name(ln::make_plan(v, args, static_cast<int>(threads)));
}

at::Tensor reference_cpu(const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& beta,
                         double eps) {
  TORCH_CHECK(x.dim() >= 1 && x.size(-1) >= 1 && x.numel() >= 1,
              "reference_cpu: x must be non-empty with last dimension >= 1");
  const int64_t hidden = x.size(-1);
  const int64_t rows = x.numel() / hidden;
  TORCH_CHECK(gamma.numel() == hidden && beta.numel() == hidden,
              "reference_cpu: gamma and beta must have ", hidden, " elements");
  // Promote the exact input values to double on the CPU.
  const at::Tensor xd = x.detach().to(at::kCPU).to(at::kDouble).contiguous();
  const at::Tensor gd = gamma.detach().to(at::kCPU).to(at::kDouble).contiguous();
  const at::Tensor bd = beta.detach().to(at::kCPU).to(at::kDouble).contiguous();
  at::Tensor y = at::empty(x.sizes(), at::TensorOptions().dtype(at::kDouble).device(at::kCPU));
  const int rc = ln_reference_f64(xd.data_ptr<double>(), gd.data_ptr<double>(),
                                  bd.data_ptr<double>(), y.data_ptr<double>(), rows, hidden, eps);
  TORCH_CHECK(rc == 0, "reference_cpu: invalid arguments");
  return y;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "CUDA LayerNorm forward experiments (FP32, last-dimension normalization)";
  m.def("layernorm_out", &layernorm_out, "LayerNorm forward into a preallocated output",
        py::arg("x"), py::arg("gamma"), py::arg("beta"), py::arg("out"), py::arg("eps") = 1e-5,
        py::arg("variant") = "v1", py::arg("threads") = 256);
  m.def("layernorm", &layernorm, "LayerNorm forward, allocates and returns the output",
        py::arg("x"), py::arg("gamma"), py::arg("beta"), py::arg("eps") = 1e-5,
        py::arg("variant") = "v1", py::arg("threads") = 256);
  m.def("plan_name", &plan_name, "Kernel configuration that layernorm_out would launch",
        py::arg("x"), py::arg("gamma"), py::arg("beta"), py::arg("out"), py::arg("variant"),
        py::arg("threads") = 256);
  m.def("reference_cpu", &reference_cpu, "FP64 CPU LayerNorm oracle", py::arg("x"),
        py::arg("gamma"), py::arg("beta"), py::arg("eps") = 1e-5);
}
