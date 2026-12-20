#ifndef INFINI_OPS_MARS_GEMM_HCBLAS_H_
#define INFINI_OPS_MARS_GEMM_HCBLAS_H_

#include "native/cuda/mars/blas.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMars>
    : public BlasGemm<Blas<Device::Type::kMars>> {
 public:
  using BlasGemm<Blas<Device::Type::kMars>>::BlasGemm;

  // Only warmed single-token BF16 projections, without accumulation.
  bool capture_safe() const override {
    return m_ == 1 && batch_count_ == 1 && beta_ == 0.0F &&
           a_type_ == DataType::kBFloat16 && b_type_ == DataType::kBFloat16 &&
           y_type_ == DataType::kBFloat16;
  }
};

}  // namespace infini::ops

#endif
