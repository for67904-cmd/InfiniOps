#ifndef INFINI_OPS_CUDA_FUSED_RMS_NORM_ADD_RMS_NORM_KERNEL_CUH_
#define INFINI_OPS_CUDA_FUSED_RMS_NORM_ADD_RMS_NORM_KERNEL_CUH_

#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <unsigned int block_size, Device::Type kDev, typename TCompute,
          typename TData>
__global__ void FusedRmsNormAddRmsNormKernel(
    const TData* __restrict__ input, int64_t stride_input,
    TData* __restrict__ residual, int64_t stride_residual,
    TData* __restrict__ out, int64_t stride_out,
    const TData* __restrict__ weight1, const TData* __restrict__ weight2,
    size_t dim, float epsilon1, float epsilon2, float scale) {
  const TData* input_ptr = input + blockIdx.x * stride_input;
  TData* residual_ptr = residual + blockIdx.x * stride_residual;
  TData* out_ptr = out + blockIdx.x * stride_out;
  using BlockReduce = cub::BlockReduce<TCompute, block_size>;

  TCompute ss1 = 0;
  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    const TCompute value = Caster<kDev>::template Cast<TCompute>(input_ptr[i]);
    ss1 += value * value;
  }
  __shared__ typename BlockReduce::TempStorage temp_storage1;
  ss1 = BlockReduce(temp_storage1).Sum(ss1);

  __shared__ TCompute rms1;
  if (threadIdx.x == 0) {
    rms1 = Caster<kDev>::template Cast<TCompute>(
        rsqrtf(ss1 / Caster<kDev>::template Cast<TCompute>(dim) + epsilon1));
  }
  __syncthreads();

  TCompute ss2 = 0;
  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    const TCompute x = Caster<kDev>::template Cast<TCompute>(input_ptr[i]);
    const TCompute w1 = Caster<kDev>::template Cast<TCompute>(weight1[i]);
    const TData normalized_stored =
        Caster<kDev>::template Cast<TData>(x * w1 * rms1);
    const TData summed = Caster<kDev>::template Cast<TData>(
        Caster<kDev>::template Cast<TCompute>(normalized_stored) +
        Caster<kDev>::template Cast<TCompute>(residual_ptr[i]));
    const TData scaled = Caster<kDev>::template Cast<TData>(
        Caster<kDev>::template Cast<TCompute>(summed) * scale);
    residual_ptr[i] = scaled;
    const TCompute stored = Caster<kDev>::template Cast<TCompute>(scaled);
    ss2 += stored * stored;
  }
  __shared__ typename BlockReduce::TempStorage temp_storage2;
  ss2 = BlockReduce(temp_storage2).Sum(ss2);

  __shared__ TCompute rms2;
  if (threadIdx.x == 0) {
    rms2 = Caster<kDev>::template Cast<TCompute>(
        rsqrtf(ss2 / Caster<kDev>::template Cast<TCompute>(dim) + epsilon2));
  }
  __syncthreads();

  for (size_t i = threadIdx.x; i < dim; i += block_size) {
    const TCompute value =
        Caster<kDev>::template Cast<TCompute>(residual_ptr[i]);
    const TCompute w2 = Caster<kDev>::template Cast<TCompute>(weight2[i]);
    out_ptr[i] = Caster<kDev>::template Cast<TData>(value * w2 * rms2);
  }
}

}  // namespace infini::ops

#endif
