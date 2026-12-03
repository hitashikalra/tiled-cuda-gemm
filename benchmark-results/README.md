# Benchmark artifacts

- `colab_t4_summary.csv`: compact summary of the two measured Tesla T4 benchmark runs.
- `colab_gpu_1024_paired.md`: environment, methodology, measured paired results, and Nsight Compute metric summary.

## Why raw profiler reports are not committed

Nsight Compute `.ncu-rep` files are binary, tool-version-specific artifacts and can be large. They are useful for local inspection, but are not required to understand or reproduce the project. The measured metrics and profiler version are recorded in the Markdown report.

The full per-iteration JSON arrays were generated in the Colab runtime and are not currently part of this repository. The CSV intentionally records only verified summary values; it does not fabricate or reconstruct individual timing samples. To preserve the complete raw sample arrays, rerun the benchmark in Colab and commit its generated JSON after review.

## Reproduction

Run from the repository root in a compatible CUDA environment:

    python benchmarks/bench_gemm.py --m 1024 --n 1024 --k 1024 --warmup 30 --repeats 200 --output benchmark-results/reproduced.json

The generated JSON contains raw samples for that new run. Do not overwrite historical results with a new run; retain the GPU/software environment and measurement configuration with each result.
