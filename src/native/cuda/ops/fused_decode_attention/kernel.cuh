#ifndef INFINI_OPS_CUDA_FUSED_DECODE_ATTENTION_KERNEL_CUH_
#define INFINI_OPS_CUDA_FUSED_DECODE_ATTENTION_KERNEL_CUH_

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {
namespace fused_decode_attention_detail {

struct MaxOp {
  __device__ __forceinline__ float operator()(float a, float b) const {
    return a > b ? a : b;
  }
};

}  // namespace fused_decode_attention_detail

template <unsigned int block_size, Device::Type kDev, typename T,
          typename TCompute>
__global__ void FusedDecodeAttentionKernel(
    const T* __restrict__ q, int64_t q_head_stride,
    const T* __restrict__ k_cache, int64_t k_head_stride, int64_t k_seq_stride,
    const T* __restrict__ v_cache, int64_t v_head_stride, int64_t v_seq_stride,
    T* __restrict__ out, int64_t out_head_stride, size_t group_size,
    size_t head_dim, size_t kv_len, float scale) {
  const size_t h = blockIdx.x;
  const size_t kv_head = h / group_size;
  extern __shared__ unsigned char smem[];
  T* s_prob = reinterpret_cast<T*>(smem);
  T* s_q = s_prob + kv_len;

  const T* q_row = q + h * q_head_stride;
  for (size_t d = threadIdx.x; d < head_dim; d += block_size) {
    s_q[d] = q_row[d];
  }
  __syncthreads();

  constexpr unsigned kWarps = block_size / 32;
  const unsigned warp_id = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  const T* k_base = k_cache + kv_head * k_head_stride;
  for (size_t j = warp_id; j < kv_len; j += kWarps) {
    const T* k_row = k_base + j * k_seq_stride;
    TCompute acc = 0;
    for (size_t d = lane; d < head_dim; d += 32) {
      acc += Caster<kDev>::template Cast<TCompute>(s_q[d]) *
             Caster<kDev>::template Cast<TCompute>(k_row[d]);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      acc += __shfl_down_sync(0xffffffffu, acc, offset, 32);
    }
    if (lane == 0) {
      // Match the bf16 logits stored by the former QK^T GEMM.
      s_prob[j] = Caster<kDev>::template Cast<T>(acc * scale);
    }
  }
  __syncthreads();

  using BlockReduce = cub::BlockReduce<float, block_size>;
  float thread_max = -FLT_MAX;
  for (size_t i = threadIdx.x; i < kv_len; i += block_size) {
    const float value = Caster<kDev>::template Cast<float>(s_prob[i]);
    thread_max = thread_max > value ? thread_max : value;
  }
  __shared__ float max_value;
  {
    __shared__ typename BlockReduce::TempStorage max_temp;
    const float block_max = BlockReduce(max_temp).Reduce(
        thread_max, fused_decode_attention_detail::MaxOp());
    if (threadIdx.x == 0) {
      max_value = block_max;
    }
  }
  __syncthreads();

  // The eager reference rounds the normalized probabilities, not exp(logit).
  // Retain the first exponent in a register so short rows compute it once.
  float first_exp = 0.0f;
  float thread_sum = 0.0f;
  for (size_t i = threadIdx.x; i < kv_len; i += block_size) {
    const float value = Caster<kDev>::template Cast<float>(s_prob[i]);
    const float exp_value = expf(value - max_value);
    thread_sum += exp_value;
    if (i == threadIdx.x) first_exp = exp_value;
  }
  __shared__ float sum_value;
  {
    __shared__ typename BlockReduce::TempStorage sum_temp;
    const float block_sum = BlockReduce(sum_temp).Sum(thread_sum);
    if (threadIdx.x == 0) {
      sum_value = block_sum;
    }
  }
  __syncthreads();
  for (size_t i = threadIdx.x; i < kv_len; i += block_size) {
    const float numerator =
        i == threadIdx.x
            ? first_exp
            : expf(Caster<kDev>::template Cast<float>(s_prob[i]) - max_value);
    s_prob[i] = Caster<kDev>::template Cast<T>(numerator / sum_value);
  }
  __syncthreads();

  const T* v_base = v_cache + kv_head * v_head_stride;
  T* out_row = out + h * out_head_stride;
  for (size_t d = threadIdx.x; d < head_dim; d += block_size) {
    TCompute acc = 0;
    for (size_t j = 0; j < kv_len; ++j) {
      acc +=
          Caster<kDev>::template Cast<TCompute>(s_prob[j]) *
          Caster<kDev>::template Cast<TCompute>(v_base[j * v_seq_stride + d]);
    }
    out_row[d] = Caster<kDev>::template Cast<T>(acc);
  }
}

}  // namespace infini::ops

#endif
