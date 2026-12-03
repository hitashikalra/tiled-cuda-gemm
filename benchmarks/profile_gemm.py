import argparse, torch
from tiled_gemm import tiled_gemm, naive_gemm
p=argparse.ArgumentParser()
p.add_argument("--kernel",choices=["naive","tiled"],default="tiled")
for key in ("m","n","k"): p.add_argument("--"+key,type=int,default=1024)
a=p.parse_args()
if not torch.cuda.is_available(): raise SystemExit("CUDA GPU required")
x=torch.randn(a.m,a.k,device="cuda",dtype=torch.float16)
y=torch.randn(a.k,a.n,device="cuda",dtype=torch.float16)
fn=naive_gemm if a.kernel=="naive" else tiled_gemm
for _ in range(30): fn(x,y)
torch.cuda.synchronize()
print("Profiler launch ready:",a.kernel,a.m,a.n,a.k)
