# Tiled CUDA GEMM Kernel

Custom FP16 matrix multiplication in CUDA C++, exposed through a PyTorch C++ extension. The tiled kernel uses shared-memory tiles and 2x2 register blocking: each 16x16 thread block computes a 32x32 output tile with four FP32 accumulators per thread. A separate naive global-memory CUDA kernel is the performance baseline.

## Repository layout

- `csrc/gemm_kernel.cu`: naive and shared-memory/register-blocked CUDA kernels.
- `csrc/bindings.cpp`: PyTorch C++ extension bindings and input validation.
- `src/tiled_gemm/`: Python API and lazy extension loader.
- `tests/`: correctness checks against PyTorch matmul and invalid-input handling.
- `benchmarks/bench_gemm.py`: repeated CUDA-event latency comparison.
- `benchmarks/profile_gemm.py`: isolated kernel launch for Nsight Compute.
- `docs/architecture.md`: kernel mapping and memory strategy.
- `notebooks/colab_gpu_validation.ipynb`: Colab GPU build/test/benchmark workflow.

## Build requirements

Linux or Colab, NVIDIA GPU, compatible NVIDIA driver and CUDA toolkit (`nvcc`), CUDA-enabled PyTorch, Python 3.10+, C++17 compiler, and CMake 3.24+ for the standalone CMake build.

Python extension (JIT-compiles the CUDA sources on first call):
```bash
pip install torch pytest
pip install -e '.[test]'
```

Standalone CMake build:
```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake --build build -j
```

## Usage

```python
import torch
from tiled_gemm import tiled_gemm

a = torch.randn(512, 768, device="cuda", dtype=torch.float16)
b = torch.randn(768, 256, device="cuda", dtype=torch.float16)
c = tiled_gemm(a, b)
torch.testing.assert_close(c, a @ b, atol=2e-2, rtol=2e-2)
```

## Tests and benchmark

```bash
pytest -q
python benchmarks/bench_gemm.py --m 1024 --n 1024 --k 1024 --warmup 20 --repeats 200 --output benchmark-results/colab_gpu.json
ncu --set full --target-processes all python benchmarks/profile_gemm.py --kernel naive --m 1024 --n 1024 --k 1024
ncu --set full --target-processes all python benchmarks/profile_gemm.py --kernel tiled --m 1024 --n 1024 --k 1024
```

The benchmark compares the tiled kernel with this project's own naive CUDA kernel on identical inputs and reports median latency reduction. PyTorch matmul is a correctness reference, not the performance baseline: it typically dispatches to highly optimized vendor libraries, so this educational custom kernel is not expected to win universally.

## Performance status

No GPU benchmark or Nsight Compute profile has been committed yet. The resume targets are **32% lower FP16 latency** and **18% higher achieved occupancy** versus the naive baseline. These are targets to validate, not assumed results. We will record actual measurements, GPU/software versions, and profiler output before treating either claim as verified.

## Scope and limitations

The implementation uses FP32 accumulators and shared-memory tiles with 2x2 register blocking. It does not implement Tensor Core MMA, autotuning, double buffering, split-K, or architecture-specific tuning. It is an educational kernel/profiling project, not a cuBLAS replacement.
