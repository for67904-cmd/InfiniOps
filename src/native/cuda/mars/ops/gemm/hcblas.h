#ifndef INFINI_OPS_MARS_GEMM_HCBLAS_H_
#define INFINI_OPS_MARS_GEMM_HCBLAS_H_

#include <cstdlib>
#include <string_view>

#include "native/cuda/mars/blas.h"
#include "native/cuda/mars/ops/gemm/decode_gemv.cuh"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMars>
    : public BlasGemm<Blas<Device::Type::kMars>> {
 public:
  using BlasGemm<Blas<Device::Type::kMars>>::BlasGemm;

  using Base = BlasGemm<Blas<Device::Type::kMars>>;
  using Base::operator();

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    static const bool enabled = [] {
      const char* flag = std::getenv("INFINIOPS_MARS_DECODE_GEMV");
      return flag && std::string_view(flag) == "1";
    }();
    if (enabled && capture_safe() &&
        ((k_ == 10240 && n_ == 2560) || (k_ == 21504 && n_ == 5376)) && !c &&
        alpha.value_or(alpha_) == 1 && beta.value_or(beta_) == 0 &&
        !trans_a.value_or(trans_a_) && a.stride(-1) == 1 && y.stride(-1) == 1 &&
        (trans_b.value_or(trans_b_)
             ? (b.stride(-1) == 1 && b.stride(-2) == k_)
             : (b.stride(-2) == 1 && b.stride(-1) == k_)) &&
        ((reinterpret_cast<uintptr_t>(a.data()) |
          reinterpret_cast<uintptr_t>(b.data())) %
             16 ==
         0)) {
      using namespace mars_gemv;
      auto w = static_cast<const Pack*>(b.data());
      auto x = static_cast<const Pack*>(a.data());
      auto out = static_cast<B*>(y.data());
      auto stream = static_cast<hcStream_t>(stream_);
      if (k_ == 10240)
        FixedGemv<10240, 256><<<n_, 256, 0, stream>>>(w, x, out);
      else
        FixedGemv<21504, 256><<<n_, 256, 0, stream>>>(w, x, out);
      if (hcGetLastError() != hcSuccess)
        throw std::runtime_error("Mars decode GEMV launch failed");
      return;
    }
    Base::operator()(a, b, c, alpha, beta, trans_a, trans_b, y);
  }

  // Only warmed single-token BF16 projections, without accumulation.
  bool capture_safe() const override {
    return m_ == 1 && batch_count_ == 1 && beta_ == 0.0F &&
           a_type_ == DataType::kBFloat16 && b_type_ == DataType::kBFloat16 &&
           y_type_ == DataType::kBFloat16;
  }
};

}  // namespace infini::ops

#endif
