#ifndef INFINI_OPS_BASE_FUSED_DECODE_ATTENTION_H_
#define INFINI_OPS_BASE_FUSED_DECODE_ATTENTION_H_

#include <cassert>
#include <cstddef>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

namespace infini::ops {

/// Fused single-token decode attention (GQA/MHA):
///   logits[j] = scale * dot(q[h], k[kv_head][j])
///   out[h]    = softmax(logits) @ v[kv_head]
/// where `kv_head = h / (num_heads / num_kv_heads)`. Logits and softmax
/// probabilities are rounded to the element dtype to match the former
/// GEMM -> Softmax -> GEMM composition.
class FusedDecodeAttention : public Operator<FusedDecodeAttention> {
 public:
  FusedDecodeAttention(const Tensor q, const Tensor k_cache,
                       const Tensor v_cache, float scale, Tensor out)
      : dtype_{q.dtype()},
        scale_{scale},
        num_heads_{q.size(0)},
        head_dim_{q.size(1)},
        num_kv_heads_{k_cache.size(0)},
        kv_len_{k_cache.size(1)},
        q_head_stride_{q.stride(0)},
        k_head_stride_{k_cache.stride(0)},
        k_seq_stride_{k_cache.stride(1)},
        v_head_stride_{v_cache.stride(0)},
        v_seq_stride_{v_cache.stride(1)},
        out_head_stride_{out.stride(0)} {
    assert(q.ndim() == 2 && "`FusedDecodeAttention` requires rank-2 `q`");
    assert(k_cache.ndim() == 3 && v_cache.ndim() == 3 &&
           "`FusedDecodeAttention` requires rank-3 K/V caches");
    assert(out.ndim() == 2 && out.shape() == q.shape() &&
           "`FusedDecodeAttention` requires `out` matching `q`");
    assert(q.dtype() == k_cache.dtype() && q.dtype() == v_cache.dtype() &&
           q.dtype() == out.dtype() &&
           "`FusedDecodeAttention` requires matching dtypes");
    assert(q.device() == k_cache.device() &&
           q.device() == v_cache.device() && q.device() == out.device() &&
           "`FusedDecodeAttention` requires matching devices");
    assert(num_heads_ > 0 && num_kv_heads_ > 0 && head_dim_ > 0 &&
           kv_len_ > 0 &&
           "`FusedDecodeAttention` requires non-empty dimensions");
    assert(num_heads_ % num_kv_heads_ == 0 &&
           "`FusedDecodeAttention` requires num_heads divisible by "
           "num_kv_heads");
    assert(k_cache.size(2) == head_dim_ &&
           v_cache.size(0) == num_kv_heads_ &&
           v_cache.size(1) == kv_len_ && v_cache.size(2) == head_dim_ &&
           "`FusedDecodeAttention` requires K/V cache shapes to match");
    assert(q.stride(1) == 1 && out.stride(1) == 1 &&
           k_cache.stride(2) == 1 && v_cache.stride(2) == 1 &&
           "`FusedDecodeAttention` requires contiguous head dimensions");
    assert(kv_len_ <= 4096 &&
           "`FusedDecodeAttention` supports at most 4096 KV positions");
  }

  virtual void operator()(const Tensor q, const Tensor k_cache,
                          const Tensor v_cache, float scale,
                          Tensor out) const = 0;

 protected:
  DataType dtype_;

  float scale_{1.0f};

  Tensor::Size num_heads_{0};

  Tensor::Size head_dim_{0};

  Tensor::Size num_kv_heads_{0};

  Tensor::Size kv_len_{0};

  int64_t q_head_stride_{0};

  int64_t k_head_stride_{0};

  int64_t k_seq_stride_{0};

  int64_t v_head_stride_{0};

  int64_t v_seq_stride_{0};

  int64_t out_head_stride_{0};
};

}  // namespace infini::ops

#endif
