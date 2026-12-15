#ifndef INFINI_OPS_BASE_FUSED_QKV_NORM_ROPE_CACHE_H_
#define INFINI_OPS_BASE_FUSED_QKV_NORM_ROPE_CACHE_H_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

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
/// KV-shared layers that only normalize and rotate Q.
class FusedQkvNormRopeCache : public Operator<FusedQkvNormRopeCache> {
 public:
  FusedQkvNormRopeCache(Tensor q, Tensor q_weight,
                        const std::optional<Tensor> k,
                        const std::optional<Tensor> k_weight,
                        const std::optional<Tensor> v, Tensor cos_sin_cache,
                        Tensor positions,
                        const std::optional<Tensor> k_cache,
                        const std::optional<Tensor> v_cache, float epsilon,
                        int64_t cache_pos, Tensor q_out)
      : num_tokens_{q.size(0)},
        head_dim_{q.size(2)},
        epsilon_{epsilon},
        cache_pos_{cache_pos} {
    assert(q.ndim() == 3 && q.stride(2) == 1 &&
           "`FusedQkvNormRopeCache` requires rank-3 `q` with a contiguous last dim");
    assert(q.size(0) > 0 && q.size(1) > 0 && q.size(2) > 0 &&
           q.size(2) % 2 == 0 &&
           "`FusedQkvNormRopeCache` requires a non-empty even head_dim");
    assert(q_out.ndim() == 3 && q_out.shape() == q.shape() &&
           q_out.stride(2) == 1 &&
           "`FusedQkvNormRopeCache` requires rank-3 `q_out` matching `q`");
    assert(q_out.dtype() == q.dtype() && q_out.device() == q.device() &&
           "`FusedQkvNormRopeCache` requires matching `q`/`q_out` dtypes and devices");
    assert(q_weight.ndim() == 1 && q_weight.size(0) == q.size(2) &&
           q_weight.stride(0) == 1 &&
           "`FusedQkvNormRopeCache` requires contiguous `q_weight[head_dim]`");
    assert(q_weight.dtype() == q.dtype() && q_weight.device() == q.device() &&
           "`FusedQkvNormRopeCache` requires matching `q`/`q_weight` dtypes and devices");
    assert(positions.dtype() == DataType::kInt64 && positions.ndim() == 1 &&
           positions.size(0) == q.size(0) && positions.stride(0) == 1 &&
           "`FusedQkvNormRopeCache` requires contiguous int64 `positions[tokens]`");
    assert(cos_sin_cache.ndim() == 2 &&
           cos_sin_cache.size(1) == q.size(2) &&
           cos_sin_cache.stride(1) == 1 &&
           "`FusedQkvNormRopeCache` requires contiguous `cos_sin_cache[seq, head_dim]`");
    assert(cos_sin_cache.dtype() == q.dtype() &&
           cos_sin_cache.device() == q.device() &&
           "`FusedQkvNormRopeCache` requires matching cos/sin cache dtype and device");

    q_heads_ = q.size(1);
    q_token_stride_ = q.stride(0);
    q_head_stride_ = q.stride(1);
    q_out_token_stride_ = q_out.stride(0);
    q_out_head_stride_ = q_out.stride(1);
    cos_sin_row_stride_ = cos_sin_cache.stride(0);

    if (k.has_value()) {
      has_k_ = true;
      assert(k->ndim() == 3 && k->size(0) == q.size(0) &&
             k->size(2) == q.size(2) && k->stride(2) == 1 &&
             "`FusedQkvNormRopeCache` requires rank-3 `k` matching `q` tokens/head_dim");
      assert(k->dtype() == q.dtype() && k->device() == q.device() &&
             "`FusedQkvNormRopeCache` requires matching `k` dtype and device");
      kv_heads_ = k->size(1);
      k_token_stride_ = k->stride(0);
      k_head_stride_ = k->stride(1);
      assert(k_cache.has_value() &&
             "`FusedQkvNormRopeCache` requires `k_cache` when `k` is provided");
      const auto& kc = k_cache.value();
      assert(kc.ndim() == 3 && kc.size(0) == kv_heads_ &&
             kc.size(2) == q.size(2) && kc.stride(2) == 1 &&
             "`FusedQkvNormRopeCache` requires `k_cache[heads, max_seq, head_dim]`");
      assert(kc.dtype() == q.dtype() && kc.device() == q.device() &&
             "`FusedQkvNormRopeCache` requires matching `k_cache` dtype and device");
      assert(cache_pos >= 0 &&
             static_cast<Tensor::Size>(cache_pos) + num_tokens_ <= kc.size(1) &&
             "`FusedQkvNormRopeCache` cache position is out of range");
      k_cache_head_stride_ = kc.stride(0);
      k_cache_seq_stride_ = kc.stride(1);
      if (k_weight.has_value()) {
        has_k_weight_ = true;
        assert(k_weight->ndim() == 1 && k_weight->size(0) == q.size(2) &&
               k_weight->stride(0) == 1 &&
               "`FusedQkvNormRopeCache` requires contiguous `k_weight[head_dim]`");
        assert(k_weight->dtype() == q.dtype() &&
               k_weight->device() == q.device() &&
               "`FusedQkvNormRopeCache` requires matching `k_weight` dtype and device");
      }
    } else {
      assert(!k_weight.has_value() && !k_cache.has_value() &&
             "`FusedQkvNormRopeCache` requires `k` when `k_weight`/`k_cache` are provided");
    }

    if (v.has_value()) {
      has_v_ = true;
      assert(v->ndim() == 3 && v->size(0) == q.size(0) &&
             v->size(2) == q.size(2) && v->stride(2) == 1 &&
             "`FusedQkvNormRopeCache` requires rank-3 `v` matching `q` tokens/head_dim");
      assert(v->dtype() == q.dtype() && v->device() == q.device() &&
             "`FusedQkvNormRopeCache` requires matching `v` dtype and device");
      if (!has_k_) {
        kv_heads_ = v->size(1);
      } else {
        assert(v->size(1) == kv_heads_ &&
               "`FusedQkvNormRopeCache` requires matching K/V head counts");
      }
      v_token_stride_ = v->stride(0);
      v_head_stride_ = v->stride(1);
      assert(v_cache.has_value() &&
             "`FusedQkvNormRopeCache` requires `v_cache` when `v` is provided");
      const auto& vc = v_cache.value();
      assert(vc.ndim() == 3 && vc.size(0) == kv_heads_ &&
             vc.size(2) == q.size(2) && vc.stride(2) == 1 &&
             "`FusedQkvNormRopeCache` requires `v_cache[heads, max_seq, head_dim]`");
      assert(vc.dtype() == q.dtype() && vc.device() == q.device() &&
             "`FusedQkvNormRopeCache` requires matching `v_cache` dtype and device");
      assert(cache_pos >= 0 &&
             static_cast<Tensor::Size>(cache_pos) + num_tokens_ <= vc.size(1) &&
             "`FusedQkvNormRopeCache` cache position is out of range");
      v_cache_head_stride_ = vc.stride(0);
      v_cache_seq_stride_ = vc.stride(1);
    } else {
      assert(!v_cache.has_value() &&
             "`FusedQkvNormRopeCache` requires `v` when `v_cache` is provided");
    }
  }

  virtual void operator()(Tensor q, Tensor q_weight,
                          const std::optional<Tensor> k,
                          const std::optional<Tensor> k_weight,
                          const std::optional<Tensor> v, Tensor cos_sin_cache,
                          Tensor positions,
                          const std::optional<Tensor> k_cache,
                          const std::optional<Tensor> v_cache, float epsilon,
                          int64_t cache_pos, Tensor q_out) const = 0;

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
