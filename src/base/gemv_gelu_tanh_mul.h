#ifndef INFINI_OPS_BASE_GEMV_GELU_TANH_MUL_H_
#define INFINI_OPS_BASE_GEMV_GELU_TANH_MUL_H_

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

namespace infini::ops {

/// Fused GEMV (single-token linear) plus gated activation:
///   gate[i] = round_to_dtype(dot(weight[i], input))
///   out[i]  = round_to_dtype(gelu_tanh(gate[i]) * up[i])
/// which matches the former GEMM -> Gelu(tanh) -> Mul chain including the
/// intermediate element-dtype rounding.
class GemvGeluTanhMul : public Operator<GemvGeluTanhMul> {
 public:
  GemvGeluTanhMul(const Tensor input, const Tensor weight, const Tensor up,
                  Tensor out)
      : dtype_{input.dtype()},
        k_{weight.size(1)},
        n_{weight.size(0)},
        weight_row_stride_{weight.stride(0)} {
    assert(input.IsContiguous() && up.IsContiguous() && out.IsContiguous() &&
           "`GemvGeluTanhMul` requires contiguous vectors");
    assert(weight.ndim() == 2 && weight.stride(1) == 1 &&
           "`GemvGeluTanhMul` requires a rank-2 weight with a contiguous row");
    assert(input.numel() == k_ &&
           "`GemvGeluTanhMul` supports a single vector input");
    assert(up.shape() == out.shape() && up.numel() == n_ &&
           "`GemvGeluTanhMul` requires up/out vectors of length N");
    assert(input.dtype() == weight.dtype() && input.dtype() == up.dtype() &&
           input.dtype() == out.dtype() &&
           "`GemvGeluTanhMul` requires matching dtypes");
    assert(input.device() == weight.device() &&
           input.device() == up.device() && input.device() == out.device() &&
           "`GemvGeluTanhMul` requires matching devices");
    assert(k_ * sizeof(float) <= 48 * 1024 &&
           "`GemvGeluTanhMul` K exceeds shared-memory capacity");
  }

  virtual void operator()(const Tensor input, const Tensor weight,
                          const Tensor up, Tensor out) const = 0;

 protected:
  DataType dtype_;

  Tensor::Size k_{0};

  Tensor::Size n_{0};

  int64_t weight_row_stride_{0};
};

}  // namespace infini::ops

#endif
