#ifndef INFINI_OPS_CUDA_FUSED_DECODE_ATTENTION_KERNEL_H_
#define INFINI_OPS_CUDA_FUSED_DECODE_ATTENTION_KERNEL_H_

#include <algorithm>
#include <cstdint>

#include "base/fused_decode_attention.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/fused_decode_attention/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaFusedDecodeAttention : public FusedDecodeAttention {
 public:
  using FusedDecodeAttention::FusedDecodeAttention;

  void operator()(const Tensor q, const Tensor k_cache, const Tensor v_cache,
                  float, Tensor out) const override {
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const int block_size = std::min(
        RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize(), 1024);

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(q.dtype()), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using TCompute = float;
          constexpr int kBlockSize = ListGet<1>(list_tag);
          const size_t shared_bytes = (kv_len_ + head_dim_) * sizeof(T);
          const size_t group_size = num_heads_ / num_kv_heads_;

          FusedDecodeAttentionKernel<kBlockSize, Backend::kDeviceType, T,
                                     TCompute>
              <<<static_cast<unsigned>(num_heads_), kBlockSize, shared_bytes,
                 cuda_stream>>>(
                  reinterpret_cast<const T*>(q.data()), q_head_stride_,
                  reinterpret_cast<const T*>(k_cache.data()), k_head_stride_,
                  k_seq_stride_, reinterpret_cast<const T*>(v_cache.data()),
                  v_head_stride_, v_seq_stride_,
                  reinterpret_cast<T*>(out.data()), out_head_stride_,
                  group_size, head_dim_, kv_len_, scale_);
        },
        "CudaFusedDecodeAttention::operator()");
  }
};

}  // namespace infini::ops

#endif
