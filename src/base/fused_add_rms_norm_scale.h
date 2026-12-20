#ifndef INFINI_OPS_BASE_FUSED_ADD_RMS_NORM_SCALE_H_
#define INFINI_OPS_BASE_FUSED_ADD_RMS_NORM_SCALE_H_

#include <cstddef>
#include <optional>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

/// Fused residual add, scalar scale and RMSNorm:
///   residual_out = scale * (input + residual)
///   out = rms_norm(residual_out, weight, epsilon)
/// `input` receives the normalized output and `residual` receives
/// `residual_out` in place. With `scale == 1` this is `FusedAddRmsNorm`.
class FusedAddRmsNormScale : public Operator<FusedAddRmsNormScale> {
 public:
  FusedAddRmsNormScale(Tensor input, Tensor residual,
                       const std::optional<Tensor> weight, float epsilon,
                       float scale)
      : input_strides_{input.strides()},
        residual_strides_{residual.strides()},
        epsilon_{epsilon},
        scale_{scale},
        dim_{input.size(-1)},
        num_tokens_{dim_ == 0 ? 0 : input.numel() / dim_} {
    assert(input.ndim() >= 2 &&
           "`FusedAddRmsNormScale` requires `input` to have at least 2 "
           "dimensions");
    assert(dim_ > 0 &&
           "`FusedAddRmsNormScale` requires a non-empty normalized dimension");
    assert(input.shape() == residual.shape() &&
           "`FusedAddRmsNormScale` requires `input` and `residual` to have the "
           "same shape");
    assert(input.dtype() == residual.dtype() &&
           "`FusedAddRmsNormScale` requires `input` and `residual` to have the "
           "same dtype");
    assert(input.stride(-1) == 1 &&
           "`FusedAddRmsNormScale` requires the last dimension of `input` to "
           "be contiguous");
    assert(residual.stride(-1) == 1 &&
           "`FusedAddRmsNormScale` requires the last dimension of `residual` "
           "to be contiguous");

    for (Tensor::Size i = 0; i + 2 < input.ndim(); ++i) {
      assert(input.stride(i) == input.size(i + 1) * input.stride(i + 1) &&
             "`FusedAddRmsNormScale` requires `input` rows to have a uniform "
             "stride");
      assert(residual.stride(i) ==
                 residual.size(i + 1) * residual.stride(i + 1) &&
             "`FusedAddRmsNormScale` requires `residual` rows to have a "
             "uniform stride");
    }

    if (weight.has_value()) {
      assert(weight->ndim() == 1 && weight->size(0) == dim_ &&
             "`FusedAddRmsNormScale` requires 1D `weight` with size equal to "
             "the normalized dimension");
      assert(weight->dtype() == input.dtype() &&
             "`FusedAddRmsNormScale` requires `input` and `weight` to have the "
             "same dtype");
      assert(weight->stride(0) == 1 &&
             "`FusedAddRmsNormScale` requires `weight` to be contiguous");
    }
  }

  virtual void operator()(Tensor input, Tensor residual,
                          const std::optional<Tensor> weight, float epsilon,
                          float scale) const = 0;

 protected:
  Tensor::Strides input_strides_;

  Tensor::Strides residual_strides_;

  float epsilon_{};

  float scale_{1.0f};

  Tensor::Size dim_{0};

  Tensor::Size num_tokens_{0};
};

}  // namespace infini::ops

#endif
