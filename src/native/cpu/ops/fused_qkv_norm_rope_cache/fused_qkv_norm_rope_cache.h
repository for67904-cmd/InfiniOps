#ifndef INFINI_OPS_CPU_FUSED_QKV_NORM_ROPE_CACHE_H_
#define INFINI_OPS_CPU_FUSED_QKV_NORM_ROPE_CACHE_H_

#include <cmath>
#include <cstdint>
#include <optional>
#include <type_traits>

#include "base/fused_qkv_norm_rope_cache.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cpu/caster_.h"
#include "tensor.h"

namespace infini::ops {

template <>
class Operator<FusedQkvNormRopeCache, Device::Type::kCpu>
    : public FusedQkvNormRopeCache, Caster<Device::Type::kCpu> {
 public:
  using FusedQkvNormRopeCache::FusedQkvNormRopeCache;

  void operator()(Tensor q, Tensor q_weight, const std::optional<Tensor> k,
                  const std::optional<Tensor> k_weight,
                  const std::optional<Tensor> v, Tensor cos_sin_cache,
                  Tensor positions, float epsilon, int64_t cache_pos,
                  std::optional<Tensor> k_cache, std::optional<Tensor> v_cache,
                  Tensor q_out) const override {
    DispatchFunc<Device::Type::kCpu, AllFloatTypes>(
        q.dtype(),
        [&](auto tag) {
          using T = typename decltype(tag)::type;
          Compute<T>(q, q_weight, k, k_weight, v, cos_sin_cache, positions,
                     k_cache, v_cache, q_out);
        },
        "`Operator<FusedQkvNormRopeCache, Device::Type::kCpu>::operator()`");
  }

 private:
  template <typename T>
  void Compute(Tensor q, Tensor q_weight, const std::optional<Tensor> k,
               const std::optional<Tensor> k_weight,
               const std::optional<Tensor> v, Tensor cos_sin_cache,
               Tensor positions, std::optional<Tensor> k_cache,
               std::optional<Tensor> v_cache, Tensor q_out) const {
    const auto* q_ptr = static_cast<const T*>(q.data());
    const auto* q_weight_ptr = static_cast<const T*>(q_weight.data());
    const auto* k_ptr = has_k_ ? static_cast<const T*>(k->data()) : nullptr;
    const auto* k_weight_ptr =
        has_k_weight_ ? static_cast<const T*>(k_weight->data()) : nullptr;
    const auto* v_ptr = has_v_ ? static_cast<const T*>(v->data()) : nullptr;
    const auto* cache_ptr = static_cast<const T*>(cos_sin_cache.data());
    const auto* pos_ptr = static_cast<const int64_t*>(positions.data());
    auto* q_out_ptr = static_cast<T*>(q_out.data());
    auto* k_cache_ptr = has_k_ ? static_cast<T*>(k_cache->data()) : nullptr;
    auto* v_cache_ptr = has_v_ ? static_cast<T*>(v_cache->data()) : nullptr;

    using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
    const size_t table_rows = cos_sin_cache.size(0);
    const size_t total_heads =
        q_heads_ + (has_k_ ? kv_heads_ : 0) + (has_v_ ? kv_heads_ : 0);
    const size_t total_rows = num_tokens_ * total_heads;

#pragma omp parallel for
    for (int64_t row_index = 0; row_index < static_cast<int64_t>(total_rows);
         ++row_index) {
      const size_t token = static_cast<size_t>(row_index) / total_heads;
      const size_t row_id = static_cast<size_t>(row_index) % total_heads;

      const int64_t pos = pos_ptr[token];
      if (pos < 0 || static_cast<uint64_t>(pos) >= table_rows) {
        continue;
      }
      const T* src = nullptr;
      T* dst = nullptr;
      const T* weight = nullptr;
      bool apply_rope = true;

      if (row_id < q_heads_) {
        const size_t head = row_id;
        src = q_ptr + static_cast<int64_t>(token) * q_token_stride_ +
              static_cast<int64_t>(head) * q_head_stride_;
        dst = q_out_ptr + static_cast<int64_t>(token) * q_out_token_stride_ +
              static_cast<int64_t>(head) * q_out_head_stride_;
        weight = q_weight_ptr;
        apply_rope = true;
      } else if (has_k_ && row_id < q_heads_ + kv_heads_) {
        const size_t head = row_id - q_heads_;
        src = k_ptr + static_cast<int64_t>(token) * k_token_stride_ +
              static_cast<int64_t>(head) * k_head_stride_;
        dst = k_cache_ptr + static_cast<int64_t>(head) * k_cache_head_stride_ +
              (cache_pos_ + static_cast<int64_t>(token)) * k_cache_seq_stride_;
        weight = has_k_weight_ ? k_weight_ptr : nullptr;
        apply_rope = true;
      } else {
        if (!has_v_) {
          continue;
        }
        const size_t head = row_id - q_heads_ - (has_k_ ? kv_heads_ : 0);
        if (head >= kv_heads_) {
          continue;
        }
        src = v_ptr + static_cast<int64_t>(token) * v_token_stride_ +
              static_cast<int64_t>(head) * v_head_stride_;
        dst = v_cache_ptr + static_cast<int64_t>(head) * v_cache_head_stride_ +
              (cache_pos_ + static_cast<int64_t>(token)) * v_cache_seq_stride_;
        weight = nullptr;
        apply_rope = false;
      }

      Acc sum_squared = 0.0f;
      for (size_t i = 0; i < head_dim_; ++i) {
        const Acc value = Cast<Acc>(src[i]);
        sum_squared += value * value;
      }
      const Acc rms =
          1.0f /
          std::sqrt(sum_squared / static_cast<Acc>(head_dim_) + epsilon_);

      if (apply_rope) {
        const size_t half_dim = head_dim_ / 2;
        const T* cache_row = cache_ptr + pos * cos_sin_row_stride_;
        for (size_t i = 0; i < half_dim; ++i) {
          // Transformers applies the scale after normalization and rounds
          // both rotary products to the element dtype before adding them.
          const Acc x_w = weight != nullptr ? Cast<Acc>(weight[i]) : 1.0f;
          const Acc y_w =
              weight != nullptr ? Cast<Acc>(weight[i + half_dim]) : 1.0f;
          const T x_norm = Cast<T>(Cast<Acc>(src[i]) * rms * x_w);
          const T y_norm = Cast<T>(Cast<Acc>(src[i + half_dim]) * rms * y_w);
          const Acc x = Cast<Acc>(x_norm);
          const Acc y = Cast<Acc>(y_norm);
          const Acc cos_val = Cast<Acc>(cache_row[i]);
          const Acc sin_val = Cast<Acc>(cache_row[half_dim + i]);
          const auto product = [](Acc a, Acc b) {
            return Cast<Acc>(Cast<T>(a * b));
          };
          dst[i] = Cast<T>(product(x, cos_val) - product(y, sin_val));
          dst[i + half_dim] =
              Cast<T>(product(y, cos_val) + product(x, sin_val));
        }
      } else {
        for (size_t i = 0; i < head_dim_; ++i) {
          const Acc value = Cast<Acc>(src[i]) * rms;
          dst[i] = Cast<T>(value);
        }
      }
    }
  }
};

}  // namespace infini::ops

#endif
