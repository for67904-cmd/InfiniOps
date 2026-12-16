#ifndef INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_CUH_

#include <cmath>

#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <Device::Type kDev, typename T, unsigned int BLOCK_SIZE>
__global__ void GeluTanhMulKernel(T* __restrict__ out,
                                  const T* __restrict__ input,
                                  const T* __restrict__ up,
                                  const size_t* __restrict__ shape,
                                  const ptrdiff_t* __restrict__ out_strides,
                                  const ptrdiff_t* __restrict__ input_strides,
                                  const ptrdiff_t* __restrict__ up_strides,
                                  size_t output_size, size_t ndim,
                                  bool out_contiguous, bool input_contiguous,
                                  bool up_contiguous) {
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= output_size) {
    return;
  }

  const size_t out_idx =
      out_contiguous ? idx : IndexToOffset(idx, ndim, shape, out_strides);
  const size_t input_idx =
      input_contiguous ? idx : IndexToOffset(idx, ndim, shape, input_strides);
  const size_t up_idx =
      up_contiguous ? idx : IndexToOffset(idx, ndim, shape, up_strides);

  if constexpr (IsFP16<kDev, T> || IsBFloat16<kDev, T>) {
    const float gatef = Caster<kDev>::template Cast<float>(input[input_idx]);
    const float upf = Caster<kDev>::template Cast<float>(up[up_idx]);
    const float inner =
        0.7978845608028654f * (gatef + 0.044715f * gatef * gatef * gatef);
    const float gelu = 0.5f * gatef * (1.0f + tanhf(inner));
    // Match the former Gelu(Mul) composition: round activation to T first.
    const T gelu_stored = Caster<kDev>::template Cast<T>(gelu);
    out[out_idx] = Caster<kDev>::template Cast<T>(__fmul_rn(
        Caster<kDev>::template Cast<float>(gelu_stored), upf));
  } else if constexpr (std::is_same_v<T, float>) {
    const float gate = input[input_idx];
    const float upf = up[up_idx];
    const float inner =
        0.7978845608028654f * (gate + 0.044715f * gate * gate * gate);
    const float gelu = 0.5f * gate * (1.0f + tanhf(inner));
    out[out_idx] = __fmul_rn(gelu, upf);
  } else {
    const T gate = input[input_idx];
    const float gatef = Caster<kDev>::template Cast<float>(gate);
    const float inner =
        0.7978845608028654f * (gatef + 0.044715f * gatef * gatef * gatef);
    const float gelu = 0.5f * gatef * (1.0f + tanhf(inner));
    out[out_idx] =
        Caster<kDev>::template Cast<T>(gelu * Caster<kDev>::template Cast<float>(
                                                 up[up_idx]));
  }
}

}  // namespace infini::ops

#endif
