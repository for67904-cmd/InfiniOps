#ifndef INFINI_OPS_CUDA_GEMV_GELU_TANH_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_GEMV_GELU_TANH_MUL_KERNEL_CUH_

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {
namespace gemv_detail {

template <Device::Type kDev, typename T>
__device__ __forceinline__ T GeluTanhRounded(float gatef) {
  const float inner =
      0.7978845608028654f * (gatef + 0.044715f * gatef * gatef * gatef);
  const float gelu = 0.5f * gatef * (1.0f + tanhf(inner));
  return Caster<kDev>::template Cast<T>(gelu);
}

template <Device::Type kDev, typename T, int kVec>
__device__ __forceinline__ void LoadVecAsFloat(const T* ptr, float* dst) {
  if constexpr (sizeof(T) == 2) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const T* elems = reinterpret_cast<const T*>(&raw);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      dst[i] = Caster<kDev>::template Cast<float>(elems[i]);
    }
  } else {
    const float4 raw = *reinterpret_cast<const float4*>(ptr);
    const float* elems = reinterpret_cast<const float*>(&raw);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      dst[i] = elems[i];
    }
  }
}

}  // namespace gemv_detail

template <unsigned int BLOCK_SIZE, Device::Type kDev, typename T>
__global__ void GemvGeluTanhMulKernel(const T* __restrict__ input,
                                      const T* __restrict__ weight,
                                      int64_t weight_row_stride,
                                      const T* __restrict__ up,
                                      T* __restrict__ out, size_t k, size_t n) {
  constexpr unsigned kWarps = BLOCK_SIZE / 32;
  extern __shared__ float s_x[];
  for (size_t i = threadIdx.x; i < k; i += blockDim.x) {
    s_x[i] = Caster<kDev>::template Cast<float>(input[i]);
  }
  __syncthreads();

  const size_t warp = threadIdx.x / 32;
  const size_t lane = threadIdx.x % 32;
  const size_t row = blockIdx.x * kWarps + warp;
  if (row >= n) {
    return;
  }

  const T* w_row = weight + row * weight_row_stride;
  constexpr int kVec = 16 / sizeof(T);
  const size_t chunk = 32 * kVec;
  float acc = 0.0f;
  size_t pos = 0;
  const bool aligned = (reinterpret_cast<uintptr_t>(w_row) & 15) == 0;
  if (aligned) {
    for (; pos + chunk <= k; pos += chunk) {
      float wf[kVec];
      const size_t idx = pos + lane * kVec;
      gemv_detail::LoadVecAsFloat<kDev, T, kVec>(w_row + idx, wf);
#pragma unroll
      for (int v = 0; v < kVec; ++v) {
        acc += s_x[idx + v] * wf[v];
      }
    }
  }
  for (size_t idx = pos + lane; idx < k; idx += 32) {
    acc += s_x[idx] * Caster<kDev>::template Cast<float>(w_row[idx]);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, offset, 32);
  }
  if (lane == 0) {
    const T gate_t = Caster<kDev>::template Cast<T>(acc);
    const float gatef = Caster<kDev>::template Cast<float>(gate_t);
    const T gelu_t = gemv_detail::GeluTanhRounded<kDev, T>(gatef);
    const float upf = Caster<kDev>::template Cast<float>(up[row]);
    out[row] = Caster<kDev>::template Cast<T>(
        __fmul_rn(Caster<kDev>::template Cast<float>(gelu_t), upf));
  }
}

template <unsigned int BLOCK_SIZE, Device::Type kDev, typename T>
__global__ void GemvGateUpGeluTanhMulKernel(
    const T* __restrict__ input, const T* __restrict__ weight_gate,
    int64_t gate_row_stride, const T* __restrict__ weight_up,
    int64_t up_row_stride, T* __restrict__ out, size_t k, size_t n) {
  constexpr unsigned kWarps = BLOCK_SIZE / 32;
  extern __shared__ float s_x[];
  for (size_t i = threadIdx.x; i < k; i += blockDim.x) {
    s_x[i] = Caster<kDev>::template Cast<float>(input[i]);
  }
  __syncthreads();

  const size_t warp = threadIdx.x / 32;
  const size_t lane = threadIdx.x % 32;
  const size_t row = blockIdx.x * kWarps + warp;
  if (row >= n) {
    return;
  }

  const T* gate_row = weight_gate + row * gate_row_stride;
  const T* up_row = weight_up + row * up_row_stride;
  constexpr int kVec = 16 / sizeof(T);
  const size_t chunk = 32 * kVec;
  float acc_gate = 0.0f;
  float acc_up = 0.0f;
  size_t pos = 0;
  const bool aligned = ((reinterpret_cast<uintptr_t>(gate_row) |
                         reinterpret_cast<uintptr_t>(up_row)) &
                        15) == 0;
  if (aligned) {
    for (; pos + chunk <= k; pos += chunk) {
      float wg[kVec];
      float wu[kVec];
      const size_t idx = pos + lane * kVec;
      gemv_detail::LoadVecAsFloat<kDev, T, kVec>(gate_row + idx, wg);
      gemv_detail::LoadVecAsFloat<kDev, T, kVec>(up_row + idx, wu);
#pragma unroll
      for (int v = 0; v < kVec; ++v) {
        const float xv = s_x[idx + v];
        acc_gate += xv * wg[v];
        acc_up += xv * wu[v];
      }
    }
  }
  for (size_t idx = pos + lane; idx < k; idx += 32) {
    const float xv = s_x[idx];
    acc_gate += xv * Caster<kDev>::template Cast<float>(gate_row[idx]);
    acc_up += xv * Caster<kDev>::template Cast<float>(up_row[idx]);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc_gate += __shfl_down_sync(0xffffffffu, acc_gate, offset, 32);
    acc_up += __shfl_down_sync(0xffffffffu, acc_up, offset, 32);
  }
  if (lane == 0) {
    const T gate_t = Caster<kDev>::template Cast<T>(acc_gate);
    const T up_t = Caster<kDev>::template Cast<T>(acc_up);
    const float gatef = Caster<kDev>::template Cast<float>(gate_t);
    const T gelu_t = gemv_detail::GeluTanhRounded<kDev, T>(gatef);
    const float upf = Caster<kDev>::template Cast<float>(up_t);
    out[row] = Caster<kDev>::template Cast<T>(
        __fmul_rn(Caster<kDev>::template Cast<float>(gelu_t), upf));
  }
}

}  // namespace infini::ops

#endif
