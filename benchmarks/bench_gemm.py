import argparse
import json
import random
import statistics
from pathlib import Path

import torch
from tiled_gemm import tiled_gemm, naive_gemm


def timed_call(fn, start, end):
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def summarize(values):
    ordered = sorted(values)
    return {
        "median_ms": statistics.median(ordered),
        "p10_ms": ordered[max(0, int(0.10 * (len(ordered) - 1)))],
        "p90_ms": ordered[min(len(ordered) - 1, int(0.90 * (len(ordered) - 1)))],
    }


parser = argparse.ArgumentParser()
for key, default in [("m", 1024), ("n", 1024), ("k", 1024),
                     ("warmup", 30), ("repeats", 200), ("seed", 17)]:
    parser.add_argument("--" + key, type=int, default=default)
parser.add_argument("--output", default="")
args = parser.parse_args()

if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required")

torch.manual_seed(args.seed)
a = torch.randn(args.m, args.k, device="cuda", dtype=torch.float16)
b = torch.randn(args.k, args.n, device="cuda", dtype=torch.float16)
reference = a @ b

tiled_fn = lambda: tiled_gemm(a, b)
naive_fn = lambda: naive_gemm(a, b)

torch.testing.assert_close(tiled_fn(), reference, atol=2e-2, rtol=2e-2)
torch.testing.assert_close(naive_fn(), reference, atol=2e-2, rtol=2e-2)

# Warm up both kernels before collecting measurements.
for _ in range(args.warmup):
    tiled_fn()
    naive_fn()
torch.cuda.synchronize()

start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
rng = random.Random(args.seed)
tiled_samples = []
naive_samples = []
paired_reductions = []

# Measure both kernels in each round, randomizing order to reduce systematic
# bias from GPU clock, temperature, and runtime drift.
for _ in range(args.repeats):
    order = [("tiled", tiled_fn), ("naive", naive_fn)]
    rng.shuffle(order)
    round_times = {}
    for name, fn in order:
        round_times[name] = timed_call(fn, start, end)
    tiled_samples.append(round_times["tiled"])
    naive_samples.append(round_times["naive"])
    paired_reductions.append(
        (1.0 - round_times["tiled"] / round_times["naive"]) * 100.0
    )

tiled_stats = summarize(tiled_samples)
naive_stats = summarize(naive_samples)
result = {
    "gpu": torch.cuda.get_device_name(0),
    "compute_capability": list(torch.cuda.get_device_capability(0)),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "dtype": "float16",
    "shape_mnk": [args.m, args.n, args.k],
    "warmup_per_kernel": args.warmup,
    "paired_repeats": args.repeats,
    "measurement_order": "randomized within each paired round",
    "tiled": tiled_stats,
    "naive": naive_stats,
    "median_paired_latency_reduction_pct": statistics.median(paired_reductions),
    "paired_reduction_p10_pct": sorted(paired_reductions)[max(0, int(0.10 * (len(paired_reductions) - 1)))],
    "paired_reduction_p90_pct": sorted(paired_reductions)[min(len(paired_reductions) - 1, int(0.90 * (len(paired_reductions) - 1)))],
    "tiled_samples_ms": tiled_samples,
    "naive_samples_ms": naive_samples,
    "paired_latency_reductions_pct": paired_reductions,
}
print(json.dumps(result, indent=2))
if args.output:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2))
