#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace {
constexpr int T = 16;

__global__ void naive_kernel(const half* A, const half* B, half* C, int M, int N, int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < M && col < N) {
    float sum = 0.f;
    for (int k = 0; k < K; ++k)
      sum += __half2float(A[row * K + k]) * __half2float(B[k * N + col]);
    C[row * N + col] = __float2half(sum);
  }
}

__global__ void tiled_kernel(const half* A, const half* B, half* C, int M, int N, int K) {
  // A 16x16 CTA computes a 32x32 output tile; each thread owns 2x2 FP32 accumulators.
  __shared__ half As[2 * T][T];
  __shared__ half Bs[T][2 * T];
  int row0 = blockIdx.y * (2*T) + threadIdx.y, row1 = row0 + T;
  int col0 = blockIdx.x * (2*T) + threadIdx.x, col1 = col0 + T;
  float c00=0.f,c01=0.f,c10=0.f,c11=0.f;
  for (int tile=0; tile<(K+T-1)/T; ++tile) {
    int ak=tile*T+threadIdx.x, bk=tile*T+threadIdx.y;
    As[threadIdx.y][threadIdx.x]=(row0<M && ak<K)?A[row0*K+ak]:__float2half(0.f);
    As[threadIdx.y+T][threadIdx.x]=(row1<M && ak<K)?A[row1*K+ak]:__float2half(0.f);
    Bs[threadIdx.y][threadIdx.x]=(bk<K && col0<N)?B[bk*N+col0]:__float2half(0.f);
    Bs[threadIdx.y][threadIdx.x+T]=(bk<K && col1<N)?B[bk*N+col1]:__float2half(0.f);
    __syncthreads();
    #pragma unroll
    for(int j=0;j<T;++j){
      float a0=__half2float(As[threadIdx.y][j]);
      float a1=__half2float(As[threadIdx.y+T][j]);
      float b0=__half2float(Bs[j][threadIdx.x]);
      float b1=__half2float(Bs[j][threadIdx.x+T]);
      c00+=a0*b0; c01+=a0*b1; c10+=a1*b0; c11+=a1*b1;
    }
    __syncthreads();
  }
  if(row0<M && col0<N) C[row0*N+col0]=__float2half(c00);
  if(row0<M && col1<N) C[row0*N+col1]=__float2half(c01);
  if(row1<M && col0<N) C[row1*N+col0]=__float2half(c10);
  if(row1<M && col1<N) C[row1*N+col1]=__float2half(c11);
}

torch::Tensor run(torch::Tensor a, torch::Tensor b, bool tiled) {
  int M=a.size(0), K=a.size(1), N=b.size(1);
  auto c=torch::empty({M,N},a.options());
  dim3 block(T,T);
  dim3 grid=tiled?dim3((N+2*T-1)/(2*T),(M+2*T-1)/(2*T))
                 :dim3((N+T-1)/T,(M+T-1)/T);
  auto stream=at::cuda::getCurrentCUDAStream();
  const half* ap=reinterpret_cast<const half*>(a.data_ptr<at::Half>());
  const half* bp=reinterpret_cast<const half*>(b.data_ptr<at::Half>());
  half* cp=reinterpret_cast<half*>(c.data_ptr<at::Half>());
  if(tiled) tiled_kernel<<<grid,block,0,stream>>>(ap,bp,cp,M,N,K);
  else naive_kernel<<<grid,block,0,stream>>>(ap,bp,cp,M,N,K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return c;
}
}
torch::Tensor tiled_gemm_cuda(torch::Tensor a,torch::Tensor b){return run(a,b,true);}
torch::Tensor naive_gemm_cuda(torch::Tensor a,torch::Tensor b){return run(a,b,false);}
