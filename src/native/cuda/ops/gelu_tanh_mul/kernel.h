#ifndef INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_H_

#include "base/gelu_tanh_mul.h"
#include "native/cuda/ops/gelu_tanh_mul/kernel.cuh"

namespace infini::ops {

template <typename Backend>
class CudaGeluTanhMul : public GeluTanhMul {
 public:
  using GeluTanhMul::GeluTanhMul;

  void operator()(const Tensor input, const Tensor up,
                  Tensor out) const override {
    const auto stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    gelu_mul_detail::Launch<Backend>(input, up, out, 0,
                                     gelu_mul_detail::Dense{}, stream);
  }
};

}  // namespace infini::ops

#endif
