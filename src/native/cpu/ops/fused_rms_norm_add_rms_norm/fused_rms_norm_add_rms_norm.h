#ifndef INFINI_OPS_CPU_FUSED_RMS_NORM_ADD_RMS_NORM_H_
#define INFINI_OPS_CPU_FUSED_RMS_NORM_ADD_RMS_NORM_H_

#include <cmath>

#include "base/fused_rms_norm_add_rms_norm.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cpu/caster_.h"
#include "tensor.h"

namespace infini::ops {

template <>
class Operator<FusedRmsNormAddRmsNorm, Device::Type::kCpu>
    : public FusedRmsNormAddRmsNorm,
      Caster<Device::Type::kCpu> {
 public:
  using FusedRmsNormAddRmsNorm::FusedRmsNormAddRmsNorm;

  void operator()(Tensor input, Tensor residual, Tensor weight1,
                  Tensor weight2, float epsilon1, float epsilon2, float scale,
                  Tensor out) const override {
    DispatchFunc<Device::Type::kCpu, AllFloatTypes>(
        input.dtype(),
        [&](auto tag) {
          using T = typename decltype(tag)::type;
          Compute<T>(input, residual, weight1, weight2, epsilon1, epsilon2,
                     scale, out);
        },
        "`Operator<FusedRmsNormAddRmsNorm, Device::Type::kCpu>::operator()`");
  }

 private:
  template <typename T>
  void Compute(Tensor input, Tensor residual, Tensor weight1,
               Tensor weight2, float epsilon1, float epsilon2, float scale,
               Tensor out) const {
    const auto* input_rows = static_cast<const T*>(input.data());
    auto* residual_rows = static_cast<T*>(residual.data());
    auto* out_rows = static_cast<T*>(out.data());
    const auto* weight1_data = static_cast<const T*>(weight1.data());
    const auto* weight2_data = static_cast<const T*>(weight2.data());
    const auto input_row_stride = input_strides_[input_strides_.size() - 2];
    const auto residual_row_stride =
        residual_strides_[residual_strides_.size() - 2];
    const auto out_row_stride = out_strides_[out_strides_.size() - 2];

#pragma omp parallel for
    for (Tensor::Size row = 0; row < num_tokens_; ++row) {
      const T* input_row = input_rows + row * input_row_stride;
      T* residual_row = residual_rows + row * residual_row_stride;
      T* out_row = out_rows + row * out_row_stride;

      float sum_squared1 = 0.0f;
      for (Tensor::Size column = 0; column < dim_; ++column) {
        const float value = Cast<float>(input_row[column]);
        sum_squared1 += value * value;
      }
      const float rms1 =
          1.0f / std::sqrt(sum_squared1 / static_cast<float>(dim_) + epsilon1);

      float sum_squared2 = 0.0f;
      for (Tensor::Size column = 0; column < dim_; ++column) {
        const float normalized =
            Cast<float>(input_row[column]) *
            Cast<float>(weight1_data[column]) * rms1;
        const T normalized_stored = Cast<T>(normalized);
        const T summed = Cast<T>(Cast<float>(normalized_stored) +
                                 Cast<float>(residual_row[column]));
        const T scaled = Cast<T>(Cast<float>(summed) * scale);
        residual_row[column] = scaled;
        const float stored = Cast<float>(scaled);
        sum_squared2 += stored * stored;
      }
      const float rms2 =
          1.0f / std::sqrt(sum_squared2 / static_cast<float>(dim_) + epsilon2);

      for (Tensor::Size column = 0; column < dim_; ++column) {
        const float normalized =
            Cast<float>(residual_row[column]) *
            Cast<float>(weight2_data[column]) * rms2;
        out_row[column] = Cast<T>(normalized);
      }
    }
  }
};

}  // namespace infini::ops

#endif
