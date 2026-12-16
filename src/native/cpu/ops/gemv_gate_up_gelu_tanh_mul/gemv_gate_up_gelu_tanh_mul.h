#ifndef INFINI_OPS_CPU_GEMV_GATE_UP_GELU_TANH_MUL_H_
#define INFINI_OPS_CPU_GEMV_GATE_UP_GELU_TANH_MUL_H_

#include <cmath>

#include "base/gemv_gate_up_gelu_tanh_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cpu/caster_.h"
#include "tensor.h"

namespace infini::ops {

template <>
class Operator<GemvGateUpGeluTanhMul, Device::Type::kCpu>
    : public GemvGateUpGeluTanhMul,
      Caster<Device::Type::kCpu> {
 public:
  using GemvGateUpGeluTanhMul::GemvGateUpGeluTanhMul;

  void operator()(const Tensor input, const Tensor weight_gate,
                  const Tensor weight_up, Tensor out) const override {
    DispatchFunc<Device::Type::kCpu, AllFloatTypes>(
        input.dtype(),
        [&](auto tag) {
          using T = typename decltype(tag)::type;
          Compute<T>(input, weight_gate, weight_up, out);
        },
        "`Operator<GemvGateUpGeluTanhMul, Device::Type::kCpu>::operator()`");
  }

 private:
  template <typename T>
  void Compute(const Tensor input, const Tensor weight_gate,
               const Tensor weight_up, Tensor out) const {
    const auto* x = static_cast<const T*>(input.data());
    const auto* wg = static_cast<const T*>(weight_gate.data());
    const auto* wu = static_cast<const T*>(weight_up.data());
    auto* out_ptr = static_cast<T*>(out.data());

#pragma omp parallel for
    for (int64_t i = 0; i < static_cast<int64_t>(n_); ++i) {
      const T* gate_row = wg + i * gate_row_stride_;
      const T* up_row = wu + i * up_row_stride_;
      float acc_gate = 0.0f;
      float acc_up = 0.0f;
      for (Tensor::Size k = 0; k < k_; ++k) {
        const float xv = Cast<float>(x[k]);
        acc_gate += xv * Cast<float>(gate_row[k]);
        acc_up += xv * Cast<float>(up_row[k]);
      }
      const T gate_t = Cast<T>(acc_gate);
      const T up_t = Cast<T>(acc_up);
      const float gatef = Cast<float>(gate_t);
      const double inner =
          0.7978845608028654 * (gatef + 0.044715 * gatef * gatef * gatef);
      const float gelu = static_cast<float>(
          0.5 * gatef * (1.0 + std::tanh(inner)));
      const T gelu_stored = Cast<T>(gelu);
      out_ptr[i] =
          Cast<T>(Cast<float>(gelu_stored) * Cast<float>(up_t));
    }
  }
};

}  // namespace infini::ops

#endif
