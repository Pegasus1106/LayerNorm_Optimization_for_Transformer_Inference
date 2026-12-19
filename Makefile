# Standalone builds (no PyTorch): the C++ timing harness and the CUDA smoke test.
# The PyTorch extension is JIT-built by ln_ext.load() instead.
#
#   make bench            # build/bench_kernel for the visible GPU
#   make hello            # build/hello_cuda (session-1 smoke test)
#   make ptxas            # per-kernel register / spill / shared-memory report
#   make cpu-check        # CPU-only checks (reference tests, Python syntax)
#
# CUDA_ARCH is derived from the visible device (e.g. 80 for an A100).
# Override with: make bench CUDA_ARCH=80

NVCC      ?= nvcc
PYTHON    ?= python
CUDA_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ')
BUILD     := build

GENCODE    = -gencode arch=compute_$(CUDA_ARCH),code=sm_$(CUDA_ARCH)
NVCCFLAGS ?= -O3 -lineinfo -std=c++17
INCLUDES   = -Icsrc

KERNEL_SRCS = csrc/layernorm_v0.cu csrc/layernorm_v1.cu csrc/layernorm_v2.cu \
              csrc/layernorm_v3.cu csrc/layernorm_v4.cu
HOST_SRCS   = csrc/dispatch.cpp csrc/reference.cpp
HEADERS     = csrc/layernorm.h csrc/reductions.cuh csrc/row_fragment.cuh csrc/reference.h

.PHONY: all bench hello ptxas cpu-check clean check-arch

all: bench hello

check-arch:
	@if [ -z "$(CUDA_ARCH)" ]; then \
	  echo "CUDA_ARCH is empty: no GPU visible via nvidia-smi. Run inside the GPU allocation or pass CUDA_ARCH=80."; \
	  exit 1; fi

bench: $(BUILD)/bench_kernel
$(BUILD)/bench_kernel: bench/bench_kernel.cu $(KERNEL_SRCS) $(HOST_SRCS) $(HEADERS) | check-arch
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(GENCODE) $(INCLUDES) bench/bench_kernel.cu $(KERNEL_SRCS) $(HOST_SRCS) -o $@
	@echo "$(NVCCFLAGS) $(GENCODE)" > $(BUILD)/bench_kernel.flags

hello: $(BUILD)/hello_cuda
$(BUILD)/hello_cuda: scripts/hello_cuda.cu | check-arch
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(GENCODE) $< -o $@

# Register count, spills and static shared memory for every kernel instantiation.
PTXAS_OUT ?= $(BUILD)/ptxas_report.txt
ptxas: | check-arch
	@mkdir -p $(BUILD) $(dir $(PTXAS_OUT))
	@rm -f $(PTXAS_OUT)
	@for f in $(KERNEL_SRCS); do \
	  echo "== $$f" >> $(PTXAS_OUT); \
	  $(NVCC) $(NVCCFLAGS) $(GENCODE) $(INCLUDES) -Xptxas -v -c $$f -o /dev/null 2>> $(PTXAS_OUT) || exit 1; \
	done
	@echo "wrote $(PTXAS_OUT)"

cpu-check:
	$(PYTHON) -m pytest tests/test_reference_cpu.py -q
	$(PYTHON) -m py_compile ln_ext/__init__.py tests/*.py bench/*.py scripts/*.py

clean:
	rm -rf $(BUILD)
