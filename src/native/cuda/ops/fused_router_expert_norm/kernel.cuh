#ifndef INFINI_OPS_CUDA_FUSED_ROUTER_EXPERT_NORM_KERNEL_CUH_
#define INFINI_OPS_CUDA_FUSED_ROUTER_EXPERT_NORM_KERNEL_CUH_

#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>

#include "native/cuda/caster.cuh"

namespace infini::ops::gemma4_router_norm {

template <unsigned int Threads, Device::Type kDev, typename BF>
__global__ void Normalize(const BF* input, const BF* scale, const BF* weight,
                          float epsilon, float multiplier, BF* router,
                          BF* expert, size_t width, int64_t sx, int64_t sr,
                          int64_t se) {
  input += blockIdx.x * sx;
  router += blockIdx.x * sr;
  expert += blockIdx.x * se;
  // Match `CudaRmsNorm`'s block size, summation order and rsqrt.
  float partial = 0;
  for (size_t i = threadIdx.x; i < width; i += Threads) {
    float x = Caster<kDev>::template Cast<float>(input[i]);
    partial += x * x;
  }
  using Reduce = cub::BlockReduce<float, Threads>;
  __shared__ typename Reduce::TempStorage storage;
  __shared__ float inv;
  const float ss = Reduce(storage).Sum(partial);
  if (threadIdx.x == 0) inv = rsqrtf(ss / static_cast<float>(width) + epsilon);
  __syncthreads();
  for (size_t i = threadIdx.x; i < width; i += Threads) {
    const float x = Caster<kDev>::template Cast<float>(input[i]);
    const BF norm = Caster<kDev>::template Cast<BF>(x * inv);
    const BF scaled = Caster<kDev>::template Cast<BF>(
        Caster<kDev>::template Cast<float>(norm) *
        Caster<kDev>::template Cast<float>(scale[i]));
    router[i] = Caster<kDev>::template Cast<BF>(
        Caster<kDev>::template Cast<float>(scaled) * multiplier);
    expert[i] = Caster<kDev>::template Cast<BF>(
        x * Caster<kDev>::template Cast<float>(weight[i]) * inv);
  }
}

}  // namespace infini::ops::gemma4_router_norm

#endif
