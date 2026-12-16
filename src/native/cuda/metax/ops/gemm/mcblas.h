#ifndef INFINI_OPS_METAX_GEMM_MCBLAS_H_
#define INFINI_OPS_METAX_GEMM_MCBLAS_H_

#include "native/cuda/metax/blas.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMetax>
    : public BlasGemm<Blas<Device::Type::kMetax>> {
 public:
  using BlasGemm<Blas<Device::Type::kMetax>>::BlasGemm;

  // Only warmed single-token BF16 projections, without accumulation.
  bool capture_safe() const override {
    return m_ == 1 && batch_count_ == 1 && beta_ == 0.0F &&
           a_type_ == DataType::kBFloat16 && b_type_ == DataType::kBFloat16 &&
           y_type_ == DataType::kBFloat16;
  }
};

}  // namespace infini::ops

#endif
