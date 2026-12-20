#pragma once

#if defined(WITH_MARS) && defined(INFINIOPS_MARS_HC_FLASH)
#include "base/flash_attn_with_kvcache.h"
#include "hc_flash.hpp"
#include "native/cuda/mars/runtime_.h"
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

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kMars, 1>
    : public FlashAttnWithKvcache {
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
  Operator(INFINI_STATIC_PARAMS(Lengths))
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
      if (hcDeviceGetName(name, sizeof(name), q.device().index()) == hcSuccess)
        splits_ = mars_flash::SelectSplits(name, heads_, kv_, dim_, capacity_,
                                           window_size[0]);
    }
  }
  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override {
    return mars_flash::Workspace(heads_, dim_, splits_);
  }
  void operator()(INFINI_STATIC_PARAMS(int64_t)) const override {
    throw std::invalid_argument("static decode requires device lengths");
  }
  void operator()(INFINI_STATIC_PARAMS(std::optional<Tensor>)) const override {
    if (!workspace_ || workspace_size_in_bytes_ < workspace_size_in_bytes() ||
        !cache_seqlens || !cache_seqlens->data() || !q.data() ||
        !k_cache.data() || !v_cache.data() || !out.data())
      throw std::invalid_argument(
          "static decode needs buffers and hcFlashAttn workspace");
    mars_flash::Run(q.data(), k_cache.data(), v_cache.data(),
                    cache_seqlens->data(), out.data(), workspace_, heads_, kv_,
                    dim_, capacity_, static_cast<int>(window_size[0]), stream_,
                    splits_);
  }

 private:
  int heads_, kv_, dim_, capacity_;
  int splits_ = 1;
};
#undef INFINI_STATIC_PARAMS
#undef INFINI_STATIC_VALUES
}  // namespace infini::ops
#endif
