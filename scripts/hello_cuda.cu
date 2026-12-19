// Session-1 smoke test: device query plus a trivial kernel with a result check.
//   make hello && build/hello_cuda
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

__global__ void add_one(float* v, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) v[i] += 1.0f;
}

int main() {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess || count == 0) {
    std::printf("no CUDA device: %s\n", cudaGetErrorString(err));
    return 1;
  }
  cudaDeviceProp p;
  cudaGetDeviceProperties(&p, 0);
  int rt = 0, drv = 0;
  cudaRuntimeGetVersion(&rt);
  cudaDriverGetVersion(&drv);
  std::printf("device: %s  cc %d.%d  SMs %d  mem %.1f GiB  L2 %.1f MiB\n", p.name, p.major,
              p.minor, p.multiProcessorCount, p.totalGlobalMem / 1073741824.0,
              p.l2CacheSize / 1048576.0);
  std::printf("runtime %d  driver-supported CUDA %d\n", rt, drv);

  const int n = 1 << 20;
  std::vector<float> h(n, 41.0f);
  float* d = nullptr;
  cudaMalloc(&d, n * sizeof(float));
  cudaMemcpy(d, h.data(), n * sizeof(float), cudaMemcpyHostToDevice);
  add_one<<<(n + 255) / 256, 256>>>(d, n);
  err = cudaGetLastError();
  if (err == cudaSuccess) err = cudaDeviceSynchronize();
  cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(d);
  int bad = 0;
  for (float v : h) bad += (v != 42.0f);
  std::printf("kernel: %s, mismatches: %d\n", cudaGetErrorString(err), bad);
  return (err == cudaSuccess && bad == 0) ? 0 : 1;
}
