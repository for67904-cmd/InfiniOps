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
  static bool supports(const Tensor& q, const Tensor& k_cache,
                       const Tensor& v_cache, float, const Tensor& out) {
    if (q.ndim() != 2 || k_cache.ndim() != 3 || v_cache.ndim() != 3 ||
        out.shape() != q.shape() || k_cache.shape() != v_cache.shape()) {
      return false;
    }
    const auto dtype = q.dtype();
    if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 &&
        dtype != DataType::kFloat32 &&
        !(dtype == DataType::kFloat64 &&
          q.device().type() == Device::Type::kCpu)) {
      return false;
    }
    if (k_cache.size(1) == 0 || k_cache.size(1) > 4096) return false;
    // Leave room for the two CUB block reductions in a 48 KiB block.
    const size_t elements = 44 * 1024 / (dtype == DataType::kFloat32 ? 4 : 2);
    if (q.device().type() != Device::Type::kCpu &&
        (q.size(0) > 2147483647 || q.size(1) > elements - k_cache.size(1))) {
      return false;
    }
    return q.size(0) != 0 && q.size(1) != 0 && k_cache.size(0) != 0 &&
           q.size(0) % k_cache.size(0) == 0 && k_cache.size(2) == q.size(1) &&
           q.device() == k_cache.device() && q.device() == v_cache.device() &&
           q.device() == out.device() && dtype == k_cache.dtype() &&
           dtype == v_cache.dtype() && dtype == out.dtype() &&
           q.stride(1) == 1 && out.stride(1) == 1 && k_cache.stride(2) == 1 &&
           v_cache.stride(2) == 1 &&
           (q.size(0) == 1 || out.stride(0) >= static_cast<int64_t>(q.size(1)));
  }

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
    assert(supports(q, k_cache, v_cache, scale, out) &&
           "Invalid `FusedDecodeAttention` metadata.");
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
