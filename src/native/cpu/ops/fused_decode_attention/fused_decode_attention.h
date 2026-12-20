#ifndef INFINI_OPS_CPU_FUSED_DECODE_ATTENTION_H_
#define INFINI_OPS_CPU_FUSED_DECODE_ATTENTION_H_

#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>

#include "base/fused_decode_attention.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cpu/caster_.h"
#include "tensor.h"

namespace infini::ops {

template <>
class Operator<FusedDecodeAttention, Device::Type::kCpu>
    : public FusedDecodeAttention, Caster<Device::Type::kCpu> {
 public:
  using FusedDecodeAttention::FusedDecodeAttention;

  void operator()(const Tensor q, const Tensor k_cache, const Tensor v_cache,
                  float scale, Tensor out) const override {
    DispatchFunc<Device::Type::kCpu, AllFloatTypes>(
        q.dtype(),
        [&](auto tag) {
          using T = typename decltype(tag)::type;
          Compute<T>(q, k_cache, v_cache, scale, out);
        },
        "`Operator<FusedDecodeAttention, Device::Type::kCpu>::operator()`");
  }

 private:
  template <typename T>
  void Compute(const Tensor q, const Tensor k_cache, const Tensor v_cache,
               float scale, Tensor out) const {
    using Acc = std::conditional_t<std::is_same_v<T, double>, double, float>;
    const auto* q_ptr = static_cast<const T*>(q.data());
    const auto* k_ptr = static_cast<const T*>(k_cache.data());
    const auto* v_ptr = static_cast<const T*>(v_cache.data());
    auto* out_ptr = static_cast<T*>(out.data());
    const size_t group_size = num_heads_ / num_kv_heads_;
    std::vector<Acc> probs(kv_len_);

    for (Tensor::Size h = 0; h < num_heads_; ++h) {
      const size_t kv_head = h / group_size;
      const T* q_row = q_ptr + h * q_head_stride_;
      const T* k_base = k_ptr + kv_head * k_head_stride_;
      const T* v_base = v_ptr + kv_head * v_head_stride_;

      for (Tensor::Size j = 0; j < kv_len_; ++j) {
        const T* k_row = k_base + j * k_seq_stride_;
        Acc acc = 0;
        for (Tensor::Size d = 0; d < head_dim_; ++d) {
          acc += Cast<Acc>(q_row[d]) * Cast<Acc>(k_row[d]);
        }
        probs[j] = Cast<Acc>(Cast<T>(acc * scale));
      }

      Acc max_value = std::numeric_limits<Acc>::lowest();
      for (Tensor::Size j = 0; j < kv_len_; ++j) {
        max_value = max_value > probs[j] ? max_value : probs[j];
      }

      Acc sum_value = 0;
      for (Tensor::Size j = 0; j < kv_len_; ++j) {
        probs[j] = std::exp(probs[j] - max_value);
        sum_value += probs[j];
      }
      for (Tensor::Size j = 0; j < kv_len_; ++j) {
        probs[j] = Cast<Acc>(Cast<T>(probs[j] / sum_value));
      }

      T* out_row = out_ptr + h * out_head_stride_;
      for (Tensor::Size d = 0; d < head_dim_; ++d) {
        Acc acc = 0;
        for (Tensor::Size j = 0; j < kv_len_; ++j) {
          acc += probs[j] * Cast<Acc>(v_base[j * v_seq_stride_ + d]);
        }
        out_row[d] = Cast<T>(acc);
      }
    }
  }
};

}  // namespace infini::ops

#endif
