#ifndef INFINI_OPS_BASE_GELU_TANH_MUL_H_
#define INFINI_OPS_BASE_GELU_TANH_MUL_H_

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

/// Fused gated activation with separate gate/up tensors:
///   out = gelu_tanh(input) * up
/// where `gelu_tanh` matches PyTorch's `gelu(approximate="tanh")`.
/// The activation is rounded to the element dtype before multiplying by `up`,
/// matching the former `Gelu(tanh)` followed by `Mul` composition.
class GeluTanhMul : public Operator<GeluTanhMul> {
 public:
  GeluTanhMul(const Tensor input, const Tensor up, Tensor out)
      : ndim_{out.ndim()},
        output_size_{out.numel()},
        input_type_{input.dtype()},
        out_type_{out.dtype()},
        input_shape_{input.shape()},
        up_shape_{up.shape()},
        out_shape_{out.shape()},
        input_strides_{input.strides()},
        up_strides_{up.strides()},
        out_strides_{out.strides()},
        is_input_contiguous_{input.IsContiguous()},
        is_up_contiguous_{up.IsContiguous()},
        is_out_contiguous_{out.IsContiguous()} {
    assert(input.shape() == up.shape() &&
           "`GeluTanhMul` requires input and up shapes to match");
    assert(input.shape() == out.shape() &&
           "`GeluTanhMul` requires input and output shapes to match");
    assert(input_type_ == up.dtype() && input_type_ == out_type_ &&
           "`GeluTanhMul` requires matching input/up/output dtypes");
    assert(input.device() == up.device() && input.device() == out.device() &&
           "`GeluTanhMul` requires matching input/up/output devices");
  }

  virtual void operator()(const Tensor input, const Tensor up,
                          Tensor out) const = 0;

  template <typename TensorLike>
  static auto MakeReturnValue(const TensorLike& input,
                              const TensorLike& up) {
    assert(input.shape() == up.shape() &&
           "`GeluTanhMul` requires input and up shapes to match");
    return TensorLike::Empty(input.shape(), input.dtype(), input.device());
  }

 protected:
  Tensor::Size ndim_{0};

  Tensor::Size output_size_{0};

  DataType input_type_;

  DataType out_type_;

  Tensor::Shape input_shape_;

  Tensor::Shape up_shape_;

  Tensor::Shape out_shape_;

  Tensor::Strides input_strides_;

  Tensor::Strides up_strides_;

  Tensor::Strides out_strides_;

  bool is_input_contiguous_{false};

  bool is_up_contiguous_{false};

  bool is_out_contiguous_{false};
};

}  // namespace infini::ops

#endif
