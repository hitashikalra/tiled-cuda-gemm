# Kernel architecture

The naive baseline assigns one thread to each output element and accumulates the reduction in FP32. The tiled kernel uses a 16x16 thread block to stage 16-wide K slices of A and B in shared memory. Each thread owns four FP32 accumulators and computes a 2x2 patch of a 32x32 output tile. Edge tiles are zero-filled and stores are bounds-checked.

Both kernels accept contiguous FP16 matrices and return FP16. The benchmark validates against PyTorch matmul, then compares the two custom kernels using repeated CUDA-event timings and reports median latency plus raw samples. PyTorch is a correctness reference, not the performance baseline.

Nsight Compute metrics such as achieved occupancy, registers, and shared-memory bank conflicts must be collected from actual profiler output; they cannot be inferred from latency.
