#include <torch/extension.h>
torch::Tensor tiled_gemm_cuda(torch::Tensor a,torch::Tensor b);
torch::Tensor naive_gemm_cuda(torch::Tensor a,torch::Tensor b);
void validate(torch::Tensor a,torch::Tensor b){
 TORCH_CHECK(a.is_cuda()&&b.is_cuda(),"CUDA tensors required");
 TORCH_CHECK(a.scalar_type()==at::kHalf&&b.scalar_type()==at::kHalf,"FP16 inputs required");
 TORCH_CHECK(a.dim()==2&&b.dim()==2&&a.size(1)==b.size(0),"expected compatible 2D matrices");
 TORCH_CHECK(a.device()==b.device(),"inputs must be on same device");
 TORCH_CHECK(a.is_contiguous()&&b.is_contiguous(),"extension expects contiguous inputs");
}
torch::Tensor forward_tiled(torch::Tensor a,torch::Tensor b){validate(a,b);return tiled_gemm_cuda(a,b);}
torch::Tensor forward_naive(torch::Tensor a,torch::Tensor b){validate(a,b);return naive_gemm_cuda(a,b);}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
 m.def("forward_tiled",&forward_tiled,"Tiled FP16 GEMM");
 m.def("forward_naive",&forward_naive,"Naive FP16 GEMM");
}
