#ifndef INFINI_OPS_BASE_GEMV_GATE_UP_GELU_TANH_MUL_H_
#define INFINI_OPS_BASE_GEMV_GATE_UP_GELU_TANH_MUL_H_

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

namespace infini::ops {

/// Fused single-token gate/up GEMV with gated activation:
///   gate[i] = round_to_dtype(dot(weight_gate[i], input))
///   up[i]   = round_to_dtype(dot(weight_up[i], input))
///   out[i]  = round_to_dtype(gelu_tanh(gate[i]) * up[i])
/// matching the former gate_up GEMM -> GeluTanhAndMul chain.
class GemvGateUpGeluTanhMul : public Operator<GemvGateUpGeluTanhMul> {
 public:
  GemvGateUpGeluTanhMul(const Tensor input, const Tensor weight_gate,
                        const Tensor weight_up, Tensor out)
      : dtype_{input.dtype()},
        k_{weight_gate.size(1)},
        n_{weight_gate.size(0)},
        gate_row_stride_{weight_gate.stride(0)},
        up_row_stride_{weight_up.stride(0)} {
    assert(input.IsContiguous() && out.IsContiguous() &&
           "`GemvGateUpGeluTanhMul` requires contiguous vectors");
    assert(weight_gate.ndim() == 2 && weight_up.ndim() == 2 &&
           weight_gate.shape() == weight_up.shape() &&
           "`GemvGateUpGeluTanhMul` requires matching rank-2 weights");
    assert(weight_gate.stride(1) == 1 && weight_up.stride(1) == 1 &&
           "`GemvGateUpGeluTanhMul` requires contiguous weight rows");
    assert(input.numel() == k_ &&
           "`GemvGateUpGeluTanhMul` input length must equal weight K");
    assert(out.numel() == n_ &&
           "`GemvGateUpGeluTanhMul` requires an output vector of length N");
    assert(input.dtype() == weight_gate.dtype() &&
           input.dtype() == weight_up.dtype() && input.dtype() == out.dtype() &&
           "`GemvGateUpGeluTanhMul` requires matching dtypes");
    assert(input.device() == weight_gate.device() &&
           input.device() == weight_up.device() &&
           input.device() == out.device() &&
           "`GemvGateUpGeluTanhMul` requires matching devices");
    assert(k_ * sizeof(float) <= 48 * 1024 &&
           "`GemvGateUpGeluTanhMul` K exceeds shared-memory capacity");
  }

  virtual void operator()(const Tensor input, const Tensor weight_gate,
                          const Tensor weight_up, Tensor out) const = 0;

 protected:
  DataType dtype_;

  Tensor::Size k_{0};

  Tensor::Size n_{0};

  int64_t gate_row_stride_{0};

  int64_t up_row_stride_{0};
};

}  // namespace infini::ops

#endif
