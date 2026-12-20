#ifndef INFINI_OPS_BASE_FUSED_RMS_NORM_ADD_RMS_NORM_H_
#define INFINI_OPS_BASE_FUSED_RMS_NORM_ADD_RMS_NORM_H_

#include <cassert>
#include <cstddef>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

/// Fused RMSNorm -> residual accumulate (scaled) -> RMSNorm chain:
///   norm1 = rms_norm(input, weight1, epsilon1)
///   residual = scale * (residual + norm1)
///   out = rms_norm(residual, weight2, epsilon2)
/// `input` is read only; `residual` is updated in place; `out` may alias
/// `input` (but must not alias `residual` when `scale != 1`).
class FusedRmsNormAddRmsNorm : public Operator<FusedRmsNormAddRmsNorm> {
 public:
  FusedRmsNormAddRmsNorm(Tensor input, Tensor residual, Tensor weight1,
                         Tensor weight2, float epsilon1, float epsilon2,
                         float scale, Tensor out)
      : input_strides_{input.strides()},
        residual_strides_{residual.strides()},
        out_strides_{out.strides()},
        epsilon1_{epsilon1},
        epsilon2_{epsilon2},
        scale_{scale},
        dim_{input.size(-1)},
        num_tokens_{dim_ == 0 ? 0 : input.numel() / dim_} {
    assert(input.ndim() >= 2 &&
           "`FusedRmsNormAddRmsNorm` requires `input` to have at least 2 "
           "dimensions");
    assert(
        dim_ > 0 &&
        "`FusedRmsNormAddRmsNorm` requires a non-empty normalized dimension");
    assert(input.shape() == residual.shape() &&
           "`FusedRmsNormAddRmsNorm` requires `input` and `residual` to have "
           "the same shape");
    assert(input.shape() == out.shape() &&
           "`FusedRmsNormAddRmsNorm` requires `input` and `out` to have the "
           "same shape");
    assert(input.dtype() == residual.dtype() &&
           "`FusedRmsNormAddRmsNorm` requires `input` and `residual` dtypes to "
           "match");
    assert(input.dtype() == out.dtype() &&
           "`FusedRmsNormAddRmsNorm` requires `input` and `out` dtypes to "
           "match");
    assert(input.device() == residual.device() &&
           input.device() == out.device() &&
           "`FusedRmsNormAddRmsNorm` requires matching tensor devices");
    assert(input.stride(-1) == 1 &&
           "`FusedRmsNormAddRmsNorm` requires the last dimension of `input` to "
           "be contiguous");
    assert(residual.stride(-1) == 1 &&
           "`FusedRmsNormAddRmsNorm` requires the last dimension of `residual` "
           "to be contiguous");
    assert(out.stride(-1) == 1 &&
           "`FusedRmsNormAddRmsNorm` requires the last dimension of `out` to "
           "be contiguous");

    for (Tensor::Size i = 0; i + 2 < input.ndim(); ++i) {
      assert(input.stride(i) == input.size(i + 1) * input.stride(i + 1) &&
             "`FusedRmsNormAddRmsNorm` requires `input` rows to have a uniform "
             "stride");
      assert(residual.stride(i) ==
                 residual.size(i + 1) * residual.stride(i + 1) &&
             "`FusedRmsNormAddRmsNorm` requires `residual` rows to have a "
             "uniform stride");
      assert(out.stride(i) == out.size(i + 1) * out.stride(i + 1) &&
             "`FusedRmsNormAddRmsNorm` requires `out` rows to have a uniform "
             "stride");
    }

    assert(weight1.ndim() == 1 && weight1.size(0) == dim_ &&
           "`FusedRmsNormAddRmsNorm` requires 1D `weight1` sized to `dim`");
    assert(weight2.ndim() == 1 && weight2.size(0) == dim_ &&
           "`FusedRmsNormAddRmsNorm` requires 1D `weight2` sized to `dim`");
    assert(weight1.dtype() == input.dtype() &&
           weight2.dtype() == input.dtype() &&
           "`FusedRmsNormAddRmsNorm` requires weight dtype to match input");
    assert(weight1.stride(0) == 1 && weight2.stride(0) == 1 &&
           "`FusedRmsNormAddRmsNorm` requires contiguous weights");
  }

  virtual void operator()(Tensor input, Tensor residual, Tensor weight1,
                          Tensor weight2, float epsilon1, float epsilon2,
                          float scale, Tensor out) const = 0;

 protected:
  Tensor::Strides input_strides_;

  Tensor::Strides residual_strides_;

  Tensor::Strides out_strides_;

  float epsilon1_{};

  float epsilon2_{};

  float scale_{1.0f};

  Tensor::Size dim_{0};

  Tensor::Size num_tokens_{0};
};

}  // namespace infini::ops

#endif
