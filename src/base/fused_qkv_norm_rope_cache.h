#ifndef INFINI_OPS_BASE_FUSED_QKV_NORM_ROPE_CACHE_H_
#define INFINI_OPS_BASE_FUSED_QKV_NORM_ROPE_CACHE_H_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

// Lets existing clients distinguish the trailing writable-cache signature.
#define INFINI_OPS_FUSED_QKV_NORM_ROPE_CACHE_OUTPUTS_LAST 1

namespace infini::ops {

/// Fused Gemma4 attention preprocessing:
///   * Q: RMSNorm(q, q_weight, eps) followed by RoPE -> q_out
///   * K: RMSNorm(k, k_weight, eps) followed by RoPE -> k_cache at cache_pos
///   * V: RMSNorm(v, no weight, eps) -> v_cache at cache_pos
/// All tensors are laid out as [tokens, heads, head_dim] for q/k/v/q_out and
/// [heads, max_seq, head_dim] for the K/V caches (last stride must be 1).
/// RoPE uses the non-interleaved (NeoX) pair convention and a packed
/// `cos_sin_cache` whose rows contain `head_dim/2` cosines followed by
/// `head_dim/2` sines. K and V (and their caches/weights) may be omitted for
/// KV-shared layers that only normalize and rotate Q. Each provided cache
/// is an in/out tensor. For out-of-range RoPE positions the corresponding
/// Q, K and V destination rows are preserved, including on device.
class FusedQkvNormRopeCache : public Operator<FusedQkvNormRopeCache> {
 public:
  // Validate metadata before dispatch even when assertions are compiled out.
  // Position values can change between invocations of a cached descriptor.
  static bool supports(
      const Tensor& q, const Tensor& q_weight, const std::optional<Tensor>& k,
      const std::optional<Tensor>& k_weight, const std::optional<Tensor>& v,
      const Tensor& cos_sin_cache, const Tensor& positions, float,
      int64_t cache_pos, const std::optional<Tensor>& k_cache,
      const std::optional<Tensor>& v_cache, const Tensor& q_out) {
    if (q.ndim() != 3 || !q.size(0) || !q.size(1) || !q.size(2) ||
        q.size(2) % 2 || q.stride(2) != 1 || cache_pos < 0) {
      return false;
    }
    const auto dtype = q.dtype();
    const auto cpu = q.device().type() == Device::Type::kCpu;
    if (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 &&
        dtype != DataType::kFloat32 && !(cpu && dtype == DataType::kFloat64)) {
      return false;
    }
    const auto matches = [&](const Tensor& t) {
      return t.dtype() == dtype && t.device() == q.device();
    };
    const auto weight = [&](const Tensor& t) {
      return matches(t) && t.ndim() == 1 && t.size(0) == q.size(2) &&
             t.stride(0) == 1;
    };
    if (!weight(q_weight) || (k_weight && (!k || !weight(*k_weight))) ||
        !matches(q_out) || q_out.shape() != q.shape() || !WritableRows(q_out) ||
        positions.device() != q.device() ||
        positions.dtype() != DataType::kInt64 || positions.ndim() != 1 ||
        positions.size(0) != q.size(0) || positions.stride(0) != 1 ||
        !matches(cos_sin_cache) || cos_sin_cache.ndim() != 2 ||
        !cos_sin_cache.size(0) || cos_sin_cache.size(1) != q.size(2) ||
        cos_sin_cache.stride(1) != 1) {
      return false;
    }
    const auto fits = [&](const std::optional<Tensor>& x,
                          const std::optional<Tensor>& cache) {
      if (!x) return !cache;
      return cache && matches(*x) && x->ndim() == 3 &&
             x->size(0) == q.size(0) && x->size(1) && x->size(2) == q.size(2) &&
             x->stride(2) == 1 && matches(*cache) && cache->ndim() == 3 &&
             cache->size(0) == x->size(1) && cache->size(2) == q.size(2) &&
             static_cast<uint64_t>(cache_pos) <= cache->size(1) &&
             q.size(0) <= cache->size(1) - static_cast<uint64_t>(cache_pos) &&
             WritableRows(*cache);
    };
    if (!fits(k, k_cache) || !fits(v, v_cache) ||
        (k && v && k->size(1) != v->size(1))) {
      return false;
    }
    // CUDA uses the wider x axis for the token index.
    return cpu ||
           (q.size(0) <= 2147483647 && q.size(1) <= 65535 &&
            (!k || k->size(1) <= 65535) && (!v || v->size(1) <= 65535) &&
            q.size(1) + (k ? k->size(1) : 0) + (v ? v->size(1) : 0) <= 65535);
  }

  FusedQkvNormRopeCache(Tensor q, Tensor q_weight,
                        const std::optional<Tensor> k,
                        const std::optional<Tensor> k_weight,
                        const std::optional<Tensor> v, Tensor cos_sin_cache,
                        Tensor positions, float epsilon, int64_t cache_pos,
                        std::optional<Tensor> k_cache,
                        std::optional<Tensor> v_cache, Tensor q_out)
      : num_tokens_{q.size(0)},
        head_dim_{q.size(2)},
        epsilon_{epsilon},
        cache_pos_{cache_pos} {
    assert(supports(q, q_weight, k, k_weight, v, cos_sin_cache, positions,
                    epsilon, cache_pos, k_cache, v_cache, q_out) &&
           "Invalid FusedQkvNormRopeCache metadata.");
    q_heads_ = q.size(1);
    q_token_stride_ = q.stride(0);
    q_head_stride_ = q.stride(1);
    q_out_token_stride_ = q_out.stride(0);
    q_out_head_stride_ = q_out.stride(1);
    cos_sin_row_stride_ = cos_sin_cache.stride(0);
    has_k_ = k.has_value();
    has_v_ = v.has_value();
    has_k_weight_ = k_weight.has_value();
    // A captured scalar offset cannot follow a moving cache cursor. Only
    // whole-output writes can be replayed with a separate slot writer.
    writes_full_outputs_ = cache_pos == 0 &&
                           (!k_cache || k_cache->size(1) == num_tokens_) &&
                           (!v_cache || v_cache->size(1) == num_tokens_);
    if (k) {
      kv_heads_ = k->size(1);
      k_token_stride_ = k->stride(0);
      k_head_stride_ = k->stride(1);
      k_cache_head_stride_ = k_cache->stride(0);
      k_cache_seq_stride_ = k_cache->stride(1);
    }
    if (v) {
      kv_heads_ = v->size(1);
      v_token_stride_ = v->stride(0);
      v_head_stride_ = v->stride(1);
      v_cache_head_stride_ = v_cache->stride(0);
      v_cache_seq_stride_ = v_cache->stride(1);
    }
  }

  virtual void operator()(Tensor q, Tensor q_weight,
                          const std::optional<Tensor> k,
                          const std::optional<Tensor> k_weight,
                          const std::optional<Tensor> v, Tensor cos_sin_cache,
                          Tensor positions, float epsilon, int64_t cache_pos,
                          std::optional<Tensor> k_cache,
                          std::optional<Tensor> v_cache,
                          Tensor q_out) const = 0;

 private:
  // Accept padded views and transposed head/token axes. Independent blocks
  // must never update overlapping rows, even for expanded tensor views.
  static bool WritableRows(const Tensor& t) {
    if (t.stride(2) != 1) return false;
    const int inner = t.stride(0) < t.stride(1) ? 0 : 1;
    const int outer = 1 - inner;
    const auto width = static_cast<int64_t>(t.size(2));
    if (t.size(inner) > 1 && t.stride(inner) < width) return false;
    if (t.size(outer) == 1) return true;
    if (t.stride(outer) < width) return false;
    return t.size(inner) == 1 ||
           static_cast<uint64_t>((t.stride(outer) - width) / t.stride(inner)) >=
               t.size(inner) - 1;
  }

 protected:
  Tensor::Size num_tokens_{0};
  Tensor::Size q_heads_{0};
  Tensor::Size kv_heads_{0};
  Tensor::Size head_dim_{0};
  float epsilon_{0.0f};
  int64_t cache_pos_{0};

  bool has_k_{false};
  bool has_v_{false};
  bool has_k_weight_{false};
  bool writes_full_outputs_{false};

  int64_t q_token_stride_{0};
  int64_t q_head_stride_{0};
  int64_t q_out_token_stride_{0};
  int64_t q_out_head_stride_{0};
  int64_t k_token_stride_{0};
  int64_t k_head_stride_{0};
  int64_t v_token_stride_{0};
  int64_t v_head_stride_{0};
  int64_t k_cache_head_stride_{0};
  int64_t k_cache_seq_stride_{0};
  int64_t v_cache_head_stride_{0};
  int64_t v_cache_seq_stride_{0};
  int64_t cos_sin_row_stride_{0};
};

}  // namespace infini::ops

#endif
