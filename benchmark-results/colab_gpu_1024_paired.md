# Tesla T4 validation record — 1024×1024 FP16

## Environment

- GPU: NVIDIA Tesla T4 (compute capability 7.5)
- PyTorch: 2.14.1+cu130
- CUDA: 13.0
- Nsight Compute: 2025.3.1
- Matrix dimensions: M=N=K=1024
- Warmup: 30 per kernel
- Paired benchmark rounds: 200
- Timing order: randomized within each pair

## CUDA-event benchmark

| Measurement | Result |
|---|---:|
| Tiled kernel median | 1.192 ms |
| Naive kernel median | 4.099 ms |
| Median paired latency reduction | 71.03% |
| Approximate ratio of medians | 3.44× |

The paired percentage is the median of per-round percentage reductions. The approximate ratio is the ratio of the separately reported medians; these are related but not mathematically identical statistics.

A separate 256×256 run measured 0.074096 ms tiled and 0.187648 ms naive, corresponding to 60.51% latency reduction.

These comparisons are only against the repository's naive CUDA kernel. They are not comparisons against cuBLAS or optimized PyTorch matmul.

## Nsight Compute observations

| Metric | Naive kernel | Tiled kernel |
|---|---:|---:|
| Achieved occupancy | 98.78% | 94.90% |
| Active warps per SM | 31.61 | 30.37 |
| Registers per thread | 26 | 49 |
| Shared memory per block | 0 KB | 2.05 KB |
| SM throughput | 63.72% | 83.47% |

The tiled kernel did **not** improve achieved occupancy in this run. Occupancy decreased by about 3.93% relative to the naive kernel, while reported SM throughput increased. Occupancy alone does not determine performance.

Nsight's instrumented kernel durations are intentionally omitted from the ordinary latency comparison because profiler instrumentation changes execution time.

## Validation

The Colab run completed with 4 pytest tests passing on the T4. The benchmark also checked both custom kernels against PyTorch matmul before collecting timings.

## Reproduction

    pip install ninja
    pip install -e '.[test]'
    pytest -q
    python benchmarks/bench_gemm.py --m 1024 --n 1024 --k 1024 --warmup 30 --repeats 200 --output benchmark-results/reproduced.json

Raw .ncu-rep reports and full JSON sample arrays were generated in the Colab runtime; they are not included in this summary file.
