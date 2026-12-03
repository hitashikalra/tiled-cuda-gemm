import pytest
import torch
from tiled_gemm import tiled_gemm,naive_gemm

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
@pytest.mark.parametrize("m,n,k",[(31,47,29),(128,128,128),(64,256,96)])
def test_custom_kernels_match_torch(m,n,k):
 torch.manual_seed(5)
 a=torch.randn(m,k,device="cuda",dtype=torch.float16)
 b=torch.randn(k,n,device="cuda",dtype=torch.float16)
 expected=a@b
 torch.testing.assert_close(tiled_gemm(a,b),expected,atol=2e-2,rtol=2e-2)
 torch.testing.assert_close(naive_gemm(a,b),expected,atol=2e-2,rtol=2e-2)

def test_rejects_cpu_input():
 with pytest.raises(ValueError): tiled_gemm(torch.randn(2,3),torch.randn(3,4))
