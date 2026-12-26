#ifndef INFINI_OPS_CUDA_GELU_TANH_AND_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_GELU_TANH_AND_MUL_KERNEL_H_

#include "base/gelu_tanh_and_mul.h"
#include "native/cuda/ops/fusion_support.h"
#include "native/cuda/ops/gelu_tanh_and_mul/kernel.cuh"

namespace infini::ops {

template <typename Backend>
class CudaGeluTanhAndMul : public GeluTanhAndMul {
 public:
  using GeluTanhAndMul::GeluTanhAndMul;

  static bool supports(const Tensor& x, const Tensor& out) {
    if (!fusion_support::Floating(x) || !fusion_support::Matches(x, out) ||
        !x.ndim() || x.ndim() != out.ndim() || x.size(-1) != 2 * out.size(-1))
      return false;
    for (size_t i = 0; i + 1 < x.ndim(); ++i) {
      if (x.size(i) != out.size(i)) return false;
    }
    return true;
  }

  void operator()(const Tensor input, Tensor out) const override {
    const auto stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const auto offset = static_cast<ptrdiff_t>(hidden_size_) * input.stride(-1);
    gelu_mul_detail::Launch<Backend>(input, input, out, offset,
                                     gelu_mul_detail::Packed{hidden_size_},
                                     stream);
  }
};

}  // namespace infini::ops

#endif
