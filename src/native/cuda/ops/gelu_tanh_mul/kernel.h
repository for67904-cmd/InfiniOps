#ifndef INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_H_

#include "base/gelu_tanh_mul.h"
#include "native/cuda/ops/fusion_support.h"
#include "native/cuda/ops/gelu_tanh_mul/kernel.cuh"

namespace infini::ops {

template <typename Backend>
class CudaGeluTanhMul : public GeluTanhMul {
 public:
  using GeluTanhMul::GeluTanhMul;

  static bool supports(const Tensor& x, const Tensor& up, const Tensor& out) {
    return fusion_support::Floating(x) && fusion_support::Matches(x, up) &&
           fusion_support::Matches(x, out) && x.shape() == up.shape() &&
           x.shape() == out.shape();
  }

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
