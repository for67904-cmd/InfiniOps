#ifndef INFINI_OPS_CUDA_FUSED_QKV_NORM_ROPE_CACHE_KERNEL_H_
#define INFINI_OPS_CUDA_FUSED_QKV_NORM_ROPE_CACHE_KERNEL_H_

#include <cstdint>
#include <optional>

#include "base/fused_qkv_norm_rope_cache.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/fused_qkv_norm_rope_cache/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaFusedQkvNormRopeCache : public FusedQkvNormRopeCache {
 public:
  using FusedQkvNormRopeCache::FusedQkvNormRopeCache;

  void operator()(Tensor q, Tensor q_weight, const std::optional<Tensor> k,
                  const std::optional<Tensor> k_weight,
                  const std::optional<Tensor> v, Tensor cos_sin_cache,
                  Tensor positions, const std::optional<Tensor> k_cache,
                  const std::optional<Tensor> v_cache, float, int64_t,
                  Tensor q_out) const override {
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const int block_size =
        RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(q.dtype()), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using TCompute = float;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          const size_t total_rows =
              q_heads_ + (has_k_ ? kv_heads_ : 0) + (has_v_ ? kv_heads_ : 0);
          const dim3 grid(static_cast<unsigned>(total_rows),
                          static_cast<unsigned>(num_tokens_));

          const T* k_ptr =
              has_k_ ? reinterpret_cast<const T*>(k->data()) : nullptr;
          const T* v_ptr =
              has_v_ ? reinterpret_cast<const T*>(v->data()) : nullptr;
          const T* k_weight_ptr =
              has_k_weight_ ? reinterpret_cast<const T*>(k_weight->data())
                            : nullptr;
          T* k_cache_ptr =
              has_k_ ? const_cast<T*>(reinterpret_cast<const T*>(
                           k_cache->data()))
                     : nullptr;
          T* v_cache_ptr =
              has_v_ ? const_cast<T*>(reinterpret_cast<const T*>(
                           v_cache->data()))
                     : nullptr;

          FusedQkvNormRopeCacheKernel<kBlockSize, Backend::kDeviceType, T,
                                     TCompute>
              <<<grid, kBlockSize, 0, cuda_stream>>>(
                  reinterpret_cast<const T*>(q.data()), k_ptr, v_ptr,
                  reinterpret_cast<const T*>(q_weight.data()), k_weight_ptr,
                  reinterpret_cast<const T*>(cos_sin_cache.data()),
                  reinterpret_cast<const int64_t*>(positions.data()),
                  reinterpret_cast<T*>(q_out.data()), k_cache_ptr, v_cache_ptr,
                  q_token_stride_, q_head_stride_, q_out_token_stride_,
                  q_out_head_stride_, k_token_stride_, k_head_stride_,
                  v_token_stride_, v_head_stride_, k_cache_head_stride_,
                  k_cache_seq_stride_, v_cache_head_stride_,
                  v_cache_seq_stride_, cos_sin_row_stride_, q_heads_, kv_heads_,
                  head_dim_, epsilon_, cache_pos_, has_k_, has_v_,
                  has_k_weight_);
        },
        "CudaFusedQkvNormRopeCache::operator()");
  }
};

}  // namespace infini::ops

#endif
