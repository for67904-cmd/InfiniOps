#pragma once

#include "base/flash_attn_with_kvcache.h"
#include "native_flash.hpp"
#include "split_policy.hpp"

namespace infini::ops {
#define INFINI_STATIC_PARAMS(Lengths)                                      \
  const Tensor q, Tensor k_cache, Tensor v_cache,                          \
      const std::optional<Tensor> k, const std::optional<Tensor> v,        \
      const std::optional<Tensor> rotary_cos,                              \
      const std::optional<Tensor> rotary_sin, const Lengths cache_seqlens, \
      const std::optional<Tensor> cache_batch_idx,                         \
      const std::optional<Tensor> cache_leftpad,                           \
      const std::optional<Tensor> block_table,                             \
      const std::optional<Tensor> alibi_slopes,                            \
      const std::optional<double> softmax_scale, const bool causal,        \
      const std::vector<int64_t> window_size, const double softcap,        \
      const bool rotary_interleaved, const int64_t num_splits,             \
      const bool return_softmax_lse, Tensor out,                           \
      std::optional<Tensor> softmax_lse
#define INFINI_STATIC_VALUES                                           \
  q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,    \
      cache_batch_idx, cache_leftpad, block_table, alibi_slopes,       \
      softmax_scale, causal, window_size, softcap, rotary_interleaved, \
      num_splits, return_softmax_lse, out, softmax_lse

class StaticFlashDecode : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::operator();
  template <class Lengths>
  static bool supports(INFINI_STATIC_PARAMS(Lengths)) {
    if constexpr (!std::is_same_v<Lengths, std::optional<Tensor>>)
      return false;
    else {
      if (!FlashAttnWithKvcache::supports(INFINI_STATIC_VALUES) ||
          !cache_seqlens || k || v || rotary_cos || rotary_sin ||
          cache_batch_idx || cache_leftpad || block_table || alibi_slopes ||
          softmax_scale != 1.0 || !causal || softcap != 0 || num_splits < 0 ||
          num_splits > 32 || return_softmax_lse || window_size[1] != -1 ||
          q.dtype() != DataType::kBFloat16 || q.size(0) != 1 ||
          q.size(1) != 1 || !q.IsContiguous() || !out.IsContiguous() ||
          q.size(2) > 65535 || (q.size(3) != 256 && q.size(3) != 512) ||
          k_cache.size(0) != 1 || k_cache.size(1) > INT32_MAX - 1024 ||
          k_cache.shape() != v_cache.shape())
        return false;
      const auto hnd = [](const Tensor& x) {
        return x.stride(1) == static_cast<ptrdiff_t>(x.size(3)) &&
               (x.size(2) == 1 ||
                x.stride(2) == static_cast<ptrdiff_t>(x.size(1) * x.size(3)));
      };
      if (k_cache.size(1) > INT32_MAX / k_cache.size(2) / q.size(3) ||
          window_size[0] > INT32_MAX)
        return false;
      return hnd(k_cache) && hnd(v_cache);
    }
  }
  template <class Lengths>
  StaticFlashDecode(INFINI_STATIC_PARAMS(Lengths))
      : FlashAttnWithKvcache(INFINI_STATIC_VALUES) {
    if (!supports(INFINI_STATIC_VALUES))
      throw std::invalid_argument("unsupported static decode layout");
    heads_ = static_cast<int>(q.size(2));
    kv_ = static_cast<int>(k_cache.size(2));
    dim_ = static_cast<int>(q.size(3));
    capacity_ = static_cast<int>(k_cache.size(1));
    if (num_splits) {
      splits_ = static_cast<int>(num_splits);
    } else {
      char name[256] = {};
      if (native_flash::DeviceName(name, sizeof(name), q.device().index()))
        splits_ = native_flash::SelectSplits(name, heads_, kv_, dim_, capacity_,
                                             window_size[0]);
    }
  }
  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override {
    return native_flash::Workspace(heads_, dim_, splits_);
  }
  void operator()(INFINI_STATIC_PARAMS(int64_t)) const override {
    throw std::invalid_argument("static decode requires device lengths");
  }
  void operator()(INFINI_STATIC_PARAMS(std::optional<Tensor>)) const override {
    if (!workspace_ || workspace_size_in_bytes_ < workspace_size_in_bytes() ||
        !cache_seqlens || !cache_seqlens->data() || !q.data() ||
        !k_cache.data() || !v_cache.data() || !out.data())
      throw std::invalid_argument(
          "static decode needs buffers and FlashAttention workspace");
    native_flash::Run(q.data(), k_cache.data(), v_cache.data(),
                      cache_seqlens->data(), out.data(), workspace_, heads_,
                      kv_, dim_, capacity_, static_cast<int>(window_size[0]),
                      stream_, splits_);
  }

 private:
  int heads_, kv_, dim_, capacity_;
  int splits_ = 1;
};
// A full, already populated prefix. Lengths must be absent: the cache
// view itself describes the valid extent, including shared KV layers.
class StaticFlashPrefill : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::operator();
  template <class Lengths>
  static bool supports(INFINI_STATIC_PARAMS(Lengths)) {
    if constexpr (!std::is_same_v<Lengths, std::optional<Tensor>>) {
      return false;
    } else {
      if (!FlashAttnWithKvcache::supports(INFINI_STATIC_VALUES) ||
          cache_seqlens || k || v || rotary_cos || rotary_sin ||
          cache_batch_idx || cache_leftpad || block_table || alibi_slopes ||
          softmax_scale != 1.0 || !causal || softcap != 0 || num_splits ||
          return_softmax_lse || window_size[1] != -1 ||
          window_size[0] > INT32_MAX || q.dtype() != DataType::kBFloat16 ||
          q.size(0) != 1 || q.size(1) < 2 || !q.IsContiguous() ||
          !out.IsContiguous() || (q.size(3) != 256 && q.size(3) != 512) ||
          k_cache.size(0) != 1 || k_cache.size(1) != q.size(1) ||
          k_cache.shape() != v_cache.shape() ||
          q.size(1) > INT32_MAX / q.size(2) / q.size(3))
        return false;
      const auto stride = k_cache.stride(2);
      return k_cache.stride(1) == static_cast<ptrdiff_t>(q.size(3)) &&
             v_cache.stride(1) == k_cache.stride(1) &&
             v_cache.stride(2) == stride &&
             stride >= static_cast<ptrdiff_t>(q.size(1) * q.size(3)) &&
             size_t(stride) <= INT32_MAX / k_cache.size(2);
    }
  }
  template <class Lengths>
  StaticFlashPrefill(INFINI_STATIC_PARAMS(Lengths))
      : FlashAttnWithKvcache(INFINI_STATIC_VALUES) {
    if (!supports(INFINI_STATIC_VALUES))
      throw std::invalid_argument("unsupported static prefill layout");
    lse_bytes_ = native_flash::Aligned(q.size(1) * q.size(2) * sizeof(float));
  }
  bool capture_safe() const override { return false; }
  size_t workspace_size_in_bytes() const override { return lse_bytes_; }
  void operator()(INFINI_STATIC_PARAMS(int64_t)) const override {
    throw std::invalid_argument("prefill requires a full cache view");
  }
  void operator()(INFINI_STATIC_PARAMS(std::optional<Tensor>)) const override {
    if (!workspace_ || workspace_size_in_bytes_ < lse_bytes_ || !q.data() ||
        !k_cache.data() || !v_cache.data() || !out.data())
      throw std::invalid_argument("missing FlashAttention prefill buffers");
    native_flash::Prefill(q.data(), k_cache.data(), v_cache.data(), out.data(),
                          workspace_, q.size(1), q.size(2), k_cache.size(2),
                          q.size(3), k_cache.stride(2), window_size[0], stream_);
  }

 private:
  size_t lse_bytes_;
};
#undef INFINI_STATIC_PARAMS
#undef INFINI_STATIC_VALUES
}  // namespace infini::ops
