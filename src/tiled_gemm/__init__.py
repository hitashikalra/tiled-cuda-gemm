import torch
_ext=None
def _load():
 global _ext
 if _ext is None:
  if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU required")
  from pathlib import Path
  from torch.utils.cpp_extension import load
  root=Path(__file__).resolve().parents[2]
  csrc=root/"csrc"
  _ext=load(name="tiled_gemm_ext",sources=[str(csrc/"bindings.cpp"),str(csrc/"gemm_kernel.cu")],
            extra_cflags=["-O3","-std=c++20"],extra_cuda_cflags=["-O3","-std=c++20"],verbose=True)
 return _ext
def _validate(a,b):
 if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor): raise TypeError("inputs must be torch tensors")
 if not a.is_cuda or not b.is_cuda: raise ValueError("CUDA tensors required")
 if a.dtype!=torch.float16 or b.dtype!=torch.float16: raise TypeError("FP16 inputs required")
 if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[0]: raise ValueError("expected compatible 2D matrices")
 if a.device!=b.device: raise ValueError("inputs must share a device")
def tiled_gemm(a,b):
 _validate(a,b); return _load().forward_tiled(a.contiguous(),b.contiguous())
def naive_gemm(a,b):
 _validate(a,b); return _load().forward_naive(a.contiguous(),b.contiguous())
__all__=["tiled_gemm","naive_gemm"]
