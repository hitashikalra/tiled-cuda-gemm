# Benchmark results

The Tesla T4 validation summary is recorded in [colab_gpu_1024_paired.md](colab_gpu_1024_paired.md). It includes the measured 1024×1024 paired CUDA-event benchmark, a separate 256×256 run, environment details, correctness status, and Nsight Compute observations.

Raw per-iteration JSON outputs and Nsight Compute .ncu-rep reports were generated in the Colab runtime and are not committed here. Reproduce them using the notebook and benchmark scripts before comparing results on another GPU or software stack.

Do not treat the measured latency reduction against this project's naive CUDA baseline as a speedup over cuBLAS or optimized PyTorch GEMM. The tiled kernel's achieved occupancy was lower than the naive kernel in the recorded Nsight run.
