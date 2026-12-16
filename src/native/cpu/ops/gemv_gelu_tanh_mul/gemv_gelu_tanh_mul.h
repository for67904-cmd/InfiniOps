#ifndef INFINI_OPS_CPU_GEMV_GELU_TANH_MUL_H_
#define INFINI_OPS_CPU_GEMV_GELU_TANH_MUL_H_

#include <cmath>

#include "base/gemv_gelu_tanh_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cpu/caster_.h"
#include "tensor.h"

namespace infini::ops {

template <>
class Operator<GemvGeluTanhMul, Device::Type::kCpu>
    : public GemvGeluTanhMul,
      Caster<Device::Type::kCpu> {
 public:
  using GemvGeluTanhMul::GemvGeluTanhMul;

  void operator()(const Tensor input, const Tensor weight, const Tensor up,
                  Tensor out) const override {
    DispatchFunc<Device::Type::kCpu, AllFloatTypes>(
        input.dtype(),
        [&](auto tag) {
          using T = typename decltype(tag)::type;
          Compute<T>(input, weight, up, out);
        },
        "`Operator<GemvGeluTanhMul, Device::Type::kCpu>::operator()`");
  }

 private:
  template <typename T>
  void Compute(const Tensor input, const Tensor weight, const Tensor up,
               Tensor out) const {
    const auto* x = static_cast<const T*>(input.data());
    const auto* w = static_cast<const T*>(weight.data());
    const auto* up_ptr = static_cast<const T*>(up.data());
    auto* out_ptr = static_cast<T*>(out.data());

#pragma omp parallel for
    for (int64_t i = 0; i < static_cast<int64_t>(n_); ++i) {
      const T* row = w + i * weight_row_stride_;
      float acc = 0.0f;
      for (Tensor::Size k = 0; k < k_; ++k) {
        acc += Cast<float>(x[k]) * Cast<float>(row[k]);
      }
      const T gate_t = Cast<T>(acc);
      const float gatef = Cast<float>(gate_t);
      const double inner =
          0.7978845608028654 * (gatef + 0.044715 * gatef * gatef * gatef);
      const float gelu = static_cast<float>(
          0.5 * gatef * (1.0 + std::tanh(inner)));
      const T gelu_stored = Cast<T>(gelu);
      out_ptr[i] = Cast<T>(Cast<float>(gelu_stored) * Cast<float>(up_ptr[i]));
    }
  }
};

}  // namespace infini::ops

#endif
