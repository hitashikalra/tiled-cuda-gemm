import argparse,json,statistics
from pathlib import Path
import torch
from tiled_gemm import tiled_gemm,naive_gemm
def measure(fn,warmup,repeats):
 for _ in range(warmup): fn()
 torch.cuda.synchronize(); start=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True); samples=[]
 for _ in range(repeats):
  start.record(); fn(); end.record(); end.synchronize(); samples.append(start.elapsed_time(end))
 return statistics.median(samples),samples
p=argparse.ArgumentParser()
for k,v in [("m",1024),("n",1024),("k",1024),("warmup",30),("repeats",200)]: p.add_argument("--"+k,type=int,default=v)
p.add_argument("--output",default=""); a=p.parse_args()
if not torch.cuda.is_available(): raise SystemExit("CUDA GPU required")
x=torch.randn(a.m,a.k,device="cuda",dtype=torch.float16); y=torch.randn(a.k,a.n,device="cuda",dtype=torch.float16); ref=x@y
torch.testing.assert_close(tiled_gemm(x,y),ref,atol=2e-2,rtol=2e-2); torch.testing.assert_close(naive_gemm(x,y),ref,atol=2e-2,rtol=2e-2)
t,ts=measure(lambda:tiled_gemm(x,y),a.warmup,a.repeats); n,ns=measure(lambda:naive_gemm(x,y),a.warmup,a.repeats)
result={"gpu":torch.cuda.get_device_name(0),"compute_capability":list(torch.cuda.get_device_capability(0)),"torch":torch.__version__,"cuda":torch.version.cuda,"dtype":"float16","shape_mnk":[a.m,a.n,a.k],"warmup":a.warmup,"repeats":a.repeats,"tiled_median_ms":t,"naive_median_ms":n,"latency_reduction_pct":(1-t/n)*100,"tiled_samples_ms":ts,"naive_samples_ms":ns}
print(json.dumps(result,indent=2))
if a.output:
 f=Path(a.output); f.parent.mkdir(parents=True,exist_ok=True); f.write_text(json.dumps(result,indent=2))
