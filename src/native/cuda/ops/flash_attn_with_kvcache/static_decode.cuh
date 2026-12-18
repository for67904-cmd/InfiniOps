#pragma once
#include <algorithm>
#include <cmath>

#include "base/flash_attn_with_kvcache.h"
#include "native/cuda/ops/softmax_infinilm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops::static_decode {

// Single-row HND cache exposed as [1, S, Hkv, D]. Only the length
// changes at replay. The caller has already appended the current token.
struct Layout {
  int heads, groups, dim, capacity, limit;
  __device__ int length(const int32_t* total) const {
    int n = *total;
    return n > 0 && n <= capacity ? n : 0;
  }
  __device__ int begin(int end) const { return end > limit ? end - limit : 0; }
  __device__ size_t offset(int head, int token) const {
    return (size_t(head / groups) * capacity + token) * dim;
  }
};

template <Device::Type Dev, class T>
__global__ void Scores(Layout l, const int32_t* total, const T* q, const T* k,
                       T* scores) {
  using C = Caster<Dev>;
  int h = blockIdx.y, i = blockIdx.x;
  int end = l.length(total), pos = l.begin(end) + i;
  if (pos >= end) return;
  float dot = 0;
  for (int j = threadIdx.x; j < l.dim; j += 128)
    dot += C::template Cast<float>(q[h * l.dim + j]) *
           C::template Cast<float>(k[l.offset(h, pos) + j]);
  float sum = BlockSum<128>(dot);
  if (threadIdx.x == 0)
    scores[size_t(h) * l.limit + i] = C::template Cast<T>(sum);
}

// Match the eager BF16 rounding boundaries, including the stored exponential.
template <Device::Type Dev, class T>
__global__ void Normalize(Layout l, const int32_t* total, T* scores) {
  using C = Caster<Dev>;
  int end = l.length(total), n = end - l.begin(end);
  if (!n) return;
  T* row = scores + size_t(blockIdx.x) * l.limit;
  __shared__ float maximum, denom;
  float m = -FLT_MAX;
  for (int i = threadIdx.x; i < n; i += 1024)
    m = fmaxf(m, C::template Cast<float>(row[i]));
  float top = BlockMax<1024>(m);
  if (threadIdx.x == 0) maximum = top;
  __syncthreads();
  float sum = 0;
  for (int i = threadIdx.x; i < n; i += 1024) {
    float e = expf(C::template Cast<float>(row[i]) - maximum);
    sum += e;
    row[i] = C::template Cast<T>(e);
  }
  float s = BlockSum<1024>(sum);
  if (threadIdx.x == 0) denom = s;
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += 1024)
    row[i] = C::template Cast<T>(C::template Cast<float>(row[i]) / denom);
}

template <Device::Type Dev, class T>
__global__ void Values(Layout l, const int32_t* total, const T* scores,
                       const T* v, T* out) {
  using C = Caster<Dev>;
  int h = blockIdx.y, j = blockIdx.x * 64 + threadIdx.x;
  int end = l.length(total), start = l.begin(end);
  float sum = 0;
  for (int pos = start; pos < end; ++pos)
    sum += C::template Cast<float>(scores[size_t(h) * l.limit + pos - start]) *
           C::template Cast<float>(v[l.offset(h, pos) + j]);
  out[h * l.dim + j] = C::template Cast<T>(sum);
}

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

template <class Backend, class Flash = void>
class Decode : public FlashAttnWithKvcache {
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
          softmax_scale != 1.0 || !causal || softcap != 0 ||
          (std::is_void_v<Flash> ? num_splits != 0
                                 : (num_splits < 0 || num_splits > 32)) ||
          return_softmax_lse || window_size[1] != -1 ||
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
      if constexpr (!std::is_void_v<Flash>) {
        if (k_cache.size(1) > INT32_MAX / k_cache.size(2) / q.size(3) ||
            window_size[0] > INT32_MAX)
          return false;
      }
      return hnd(k_cache) && hnd(v_cache);
    }
  }
  template <class Lengths>
  Decode(INFINI_STATIC_PARAMS(Lengths))
      : FlashAttnWithKvcache(INFINI_STATIC_VALUES) {
    if (!supports(INFINI_STATIC_VALUES))
      throw std::invalid_argument("unsupported static decode layout");
    const int capacity = static_cast<int>(k_cache.size(1));
    int limit = window_size[0] < 0 || window_size[0] >= capacity
                    ? capacity
                    : int(window_size[0]) + 1;
    if constexpr (!std::is_void_v<Flash>) {
      splits_ = num_splits ? static_cast<int>(num_splits)
                           : Flash::DefaultSplits(q.device().index(), q.size(2),
                                                  k_cache.size(2), q.size(3),
                                                  capacity, window_size[0]);
    }
    layout_ = {int(q.size(2)), int(q.size(2) / k_cache.size(2)), int(q.size(3)),
               capacity, limit};
  }
  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override {
    if constexpr (!std::is_void_v<Flash>) {
      return Flash::Workspace(layout_.heads, layout_.dim, splits_);
    }
    return size_t(layout_.heads) * layout_.limit * 2;
  }
  void operator()(INFINI_STATIC_PARAMS(int64_t)) const override {
    throw std::invalid_argument("static decode requires device lengths");
  }
  void operator()(INFINI_STATIC_PARAMS(std::optional<Tensor>)) const override {
    if (!workspace_ || workspace_size_in_bytes_ < workspace_size_in_bytes() ||
        !cache_seqlens || !cache_seqlens->data() || !q.data() ||
        !k_cache.data() || !v_cache.data() || !out.data())
      throw std::invalid_argument(
          "static decode needs buffers and score workspace");
    if constexpr (!std::is_void_v<Flash>) {
      Flash::Run(q.data(), k_cache.data(), v_cache.data(),
                 cache_seqlens->data(), out.data(), workspace_, layout_.heads,
                 layout_.heads / layout_.groups, layout_.dim, layout_.capacity,
                 static_cast<int>(window_size[0]), stream_, splits_);
      return;
    }
    constexpr auto dev = Backend::kDeviceType;
    using T = TypeMapType<dev, DataType::kBFloat16>;
    auto stream = static_cast<typename Backend::Stream>(stream_);
    auto scores = static_cast<T*>(workspace_);
    auto total = reinterpret_cast<const int32_t*>(cache_seqlens->data());
    Scores<dev, T><<<dim3(layout_.limit, layout_.heads), 128, 0, stream>>>(
        layout_, total, reinterpret_cast<const T*>(q.data()),
        reinterpret_cast<const T*>(k_cache.data()), scores);
    Normalize<dev, T>
        <<<layout_.heads, 1024, 0, stream>>>(layout_, total, scores);
    Values<dev, T><<<dim3(layout_.dim / 64, layout_.heads), 64, 0, stream>>>(
        layout_, total, scores, reinterpret_cast<const T*>(v_cache.data()),
        reinterpret_cast<T*>(out.data()));
  }

 private:
  Layout layout_{};
  int splits_ = 1;
};
#undef INFINI_STATIC_PARAMS
#undef INFINI_STATIC_VALUES
}  // namespace infini::ops::static_decode
