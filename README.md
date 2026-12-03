# Tiled CUDA GEMM Kernel

A custom FP16 matrix-multiplication project in CUDA C++, exposed through a lazily compiled PyTorch C++ extension. It includes a naive global-memory baseline and a shared-memory tiled kernel with 2x2 register blocking.

## Repository layout

- csrc/gemm_kernel.cu: naive and tiled CUDA kernels.
- csrc/bindings.cpp: PyTorch C++ bindings and input validation.
- src/tiled_gemm/: Python API and JIT extension loader.
- tests/test_gemm.py: correctness and input-validation tests.
- benchmarks/bench_gemm.py: paired, randomized CUDA-event latency benchmark.
- benchmarks/profile_gemm.py: isolated kernel launch for Nsight Compute.
- docs/architecture.md: kernel mapping and memory strategy.
- notebooks/colab_gpu_validation.ipynb: Colab GPU build/test/benchmark workflow.
- benchmark-results/: measured benchmark summary and methodology.

## Requirements and setup

Tested in Google Colab with an NVIDIA Tesla T4, CUDA 13.0, PyTorch 2.14.1+cu130, Python 3.13, and nvcc. The extension uses C++20 to match this PyTorch build.

    pip install ninja
    pip install -e '.[test]'
    pytest -q

The first call to either kernel JIT-compiles the C++/CUDA extension. A compatible NVIDIA driver, CUDA toolkit (nvcc), CUDA-enabled PyTorch, C++20-compatible compiler, and Ninja are required.

## Usage

    import torch
    from tiled_gemm import tiled_gemm

    a = torch.randn(512, 768, device="cuda", dtype=torch.float16)
    b = torch.randn(768, 256, device="cuda", dtype=torch.float16)
    c = tiled_gemm(a, b)
    torch.testing.assert_close(c, a @ b, atol=2e-2, rtol=2e-2)

Inputs must be compatible CUDA FP16 matrices. The operation returns an FP16 matrix; accumulation is performed in FP32.

## Tests

The Colab Tesla T4 validation run completed with **4 tests passed**. Tested shapes included non-multiples of the tile dimensions and larger square/rectangular matrices. This is a recorded Colab run, not a claim that every CUDA architecture or environment has been tested.

## Performance results

On a Tesla T4, for FP16 matrices of shape 1024×1024, the paired benchmark ran 30 warmup iterations per kernel and 200 randomized paired timing rounds:

| Metric | Result |
|---|---:|
| Tiled kernel median | 1.192 ms |
| Naive kernel median | 4.099 ms |
| Median of paired latency reductions | 71.03% |
| Approximate ratio of the two medians | 3.44× |
| GPU | NVIDIA Tesla T4 |
| PyTorch / CUDA | 2.14.1+cu130 / 13.0 |

A separate 256×256 run measured 0.0741 ms tiled versus 0.1876 ms naive (60.51% latency reduction). These comparisons are against this repository's own naive CUDA kernel—not against cuBLAS or optimized PyTorch matrix multiplication. Results are specific to the tested T4, shapes, and runtime conditions.

See benchmark-results/colab_gpu_1024_paired.md for the recorded methodology and profiler observations.

## Nsight Compute observations

Nsight Compute 2025.3.1 reports for the 1024×1024 launch showed:

| Metric | Naive | Tiled |
|---|---:|---:|
| Achieved occupancy | 98.78% | 94.90% |
| Active warps per SM | 31.61 | 30.37 |
| Registers per thread | 26 | 49 |
| Shared memory per block | 0 KB | 2.05 KB |
| SM throughput | 63.72% | 83.47% |

The tiled kernel's achieved occupancy was lower, not 18% higher. The tiled kernel nevertheless showed higher reported SM throughput and lower benchmark latency. Occupancy alone is not a performance score. Profiler-instrumented kernel durations should not be compared directly with ordinary CUDA-event benchmark timings.

## Scope and limitations

This is an educational CUDA kernel and profiling project, not a cuBLAS replacement. It does not currently implement Tensor Core MMA, autotuning, double buffering, split-K, or architecture-specific tuning. Performance is workload- and GPU-dependent.
