#ifndef INFINI_OPS_CUDA_FUSED_QKV_NORM_ROPE_CACHE_KERNEL_CUH_
#define INFINI_OPS_CUDA_FUSED_QKV_NORM_ROPE_CACHE_KERNEL_CUH_

#include <cstddef>
#include <cstdint>
#include <cub/block/block_reduce.cuh>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

template <unsigned int kBlockSize, Device::Type kDev, typename TData,
          typename TCompute>
__global__ void FusedQkvNormRopeCacheKernel(
    const TData* __restrict__ q, const TData* __restrict__ k,
    const TData* __restrict__ v, const TData* __restrict__ q_weight,
    const TData* __restrict__ k_weight, const TData* __restrict__ cos_sin_cache,
    const int64_t* __restrict__ positions, TData* __restrict__ q_out,
    TData* __restrict__ k_cache, TData* __restrict__ v_cache,
    int64_t q_token_stride, int64_t q_head_stride, int64_t q_out_token_stride,
    int64_t q_out_head_stride, int64_t k_token_stride, int64_t k_head_stride,
    int64_t v_token_stride, int64_t v_head_stride, int64_t k_cache_head_stride,
    int64_t k_cache_seq_stride, int64_t v_cache_head_stride,
    int64_t v_cache_seq_stride, int64_t cos_sin_row_stride, size_t q_heads,
    size_t kv_heads, size_t head_dim, float epsilon, int64_t cache_pos,
    bool has_k, bool has_v, bool has_k_weight, size_t table_rows) {
  const size_t token = blockIdx.x;
  const size_t row_id = blockIdx.y;
  const int64_t pos = positions[token];
  if (pos < 0 || static_cast<uint64_t>(pos) >= table_rows) {
    return;
  }

  const TData* src = nullptr;
  TData* dst = nullptr;
  const TData* weight = nullptr;
  bool apply_rope = true;

  if (row_id < q_heads) {
    const size_t head = row_id;
    src = q + static_cast<int64_t>(token) * q_token_stride +
          static_cast<int64_t>(head) * q_head_stride;
    dst = q_out + static_cast<int64_t>(token) * q_out_token_stride +
          static_cast<int64_t>(head) * q_out_head_stride;
    weight = q_weight;
    apply_rope = true;
  } else if (has_k && row_id < q_heads + kv_heads) {
    const size_t head = row_id - q_heads;
    src = k + static_cast<int64_t>(token) * k_token_stride +
          static_cast<int64_t>(head) * k_head_stride;
    dst = k_cache + static_cast<int64_t>(head) * k_cache_head_stride +
          (cache_pos + static_cast<int64_t>(token)) * k_cache_seq_stride;
    weight = has_k_weight ? k_weight : nullptr;
    apply_rope = true;
  } else {
    if (!has_v) {
      return;
    }
    const size_t head = row_id - q_heads - (has_k ? kv_heads : 0);
    if (head >= kv_heads) {
      return;
    }
    src = v + static_cast<int64_t>(token) * v_token_stride +
          static_cast<int64_t>(head) * v_head_stride;
    dst = v_cache + static_cast<int64_t>(head) * v_cache_head_stride +
          (cache_pos + static_cast<int64_t>(token)) * v_cache_seq_stride;
    weight = nullptr;
    apply_rope = false;
  }

  using BlockReduce = cub::BlockReduce<TCompute, kBlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ TCompute shared_rms;

  TCompute ss = 0;
  for (size_t i = threadIdx.x; i < head_dim; i += kBlockSize) {
    const TCompute value = Caster<kDev>::template Cast<TCompute>(src[i]);
    ss += value * value;
  }
  const TCompute total = BlockReduce(temp_storage).Sum(ss);
  if (threadIdx.x == 0) {
    shared_rms = Caster<kDev>::template Cast<TCompute>(
        rsqrtf(Caster<kDev>::template Cast<float>(total) /
                   static_cast<float>(head_dim) +
               epsilon));
  }
  __syncthreads();
  const TCompute rms = shared_rms;

  if (apply_rope) {
    const size_t half_dim = head_dim / 2;
    const TData* cache_row = cos_sin_cache + pos * cos_sin_row_stride;
    for (size_t i = threadIdx.x; i < half_dim; i += kBlockSize) {
      // Match the intermediate casts in Gemma4RMSNorm and
      // apply_rotary_pos_emb from eager Transformers.
      const TCompute x_w =
          weight != nullptr ? Caster<kDev>::template Cast<TCompute>(weight[i])
                            : TCompute{1};
      const TCompute y_w =
          weight != nullptr
              ? Caster<kDev>::template Cast<TCompute>(weight[i + half_dim])
              : TCompute{1};
      const auto normalize = [rms](TData value, TCompute scale) {
        const TCompute raw = Caster<kDev>::template Cast<TCompute>(value);
        if constexpr (kDev == Device::Type::kMars ||
                      kDev == Device::Type::kMetax) {
          // Match the order of the native RmsNorm call this path replaces.
          return Caster<kDev>::template Cast<TData>(raw * scale * rms);
        }
        return Caster<kDev>::template Cast<TData>(raw * rms * scale);
      };
      const TData x_norm = normalize(src[i], x_w);
      const TData y_norm = normalize(src[i + half_dim], y_w);
      const TCompute x = Caster<kDev>::template Cast<TCompute>(x_norm);
      const TCompute y = Caster<kDev>::template Cast<TCompute>(y_norm);
      const TCompute cos_val =
          Caster<kDev>::template Cast<TCompute>(cache_row[i]);
      const TCompute sin_val =
          Caster<kDev>::template Cast<TCompute>(cache_row[half_dim + i]);
      const auto product = [](TCompute a, TCompute b) {
        const auto rounded =
            Caster<kDev>::template Cast<TData>(__fmul_rn(a, b));
        return Caster<kDev>::template Cast<TCompute>(rounded);
      };
      dst[i] = Caster<kDev>::template Cast<TData>(product(x, cos_val) -
                                                  product(y, sin_val));
      dst[i + half_dim] = Caster<kDev>::template Cast<TData>(
          product(y, cos_val) + product(x, sin_val));
    }
  } else {
    for (size_t i = threadIdx.x; i < head_dim; i += kBlockSize) {
      const TCompute value =
          Caster<kDev>::template Cast<TCompute>(src[i]) * rms;
      dst[i] = Caster<kDev>::template Cast<TData>(value);
    }
  }
}

}  // namespace infini::ops

#endif
