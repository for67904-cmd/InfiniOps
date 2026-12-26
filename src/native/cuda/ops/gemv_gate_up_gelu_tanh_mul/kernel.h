#ifndef INFINI_OPS_CUDA_GEMV_GATE_UP_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_GEMV_GATE_UP_GELU_TANH_MUL_KERNEL_H_

#include <cstdint>

#include "base/gemv_gate_up_gelu_tanh_mul.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/fusion_support.h"
#include "native/cuda/ops/gemv_gelu_tanh_mul/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaGemvGateUpGeluTanhMul : public GemvGateUpGeluTanhMul {
 public:
  using GemvGateUpGeluTanhMul::GemvGateUpGeluTanhMul;

  static bool supports(const Tensor& x, const Tensor& gate, const Tensor& up,
                       const Tensor& out) {
    return fusion_support::Projection(x, gate, out) &&
           fusion_support::Projection(x, up, out);
  }

  void operator()(const Tensor input, const Tensor weight_gate,
                  const Tensor weight_up, Tensor out) const override {
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const size_t shared_bytes = k_ * sizeof(float);
    constexpr int kBlockSize = 128;

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(input.dtype()), kBlockSize},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr unsigned kBlock = ListGet<1>(list_tag);
          constexpr unsigned kWarps = kBlock / 32;
          const unsigned grid =
              static_cast<unsigned>((n_ + kWarps - 1) / kWarps);
          GemvGateUpGeluTanhMulKernel<kBlock, Backend::kDeviceType, T>
              <<<grid, kBlock, shared_bytes, cuda_stream>>>(
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<const T*>(weight_gate.data()),
                  gate_row_stride_,
                  reinterpret_cast<const T*>(weight_up.data()), up_row_stride_,
                  reinterpret_cast<T*>(out.data()), k_, n_);
        },
        "CudaGemvGateUpGeluTanhMul::operator()");
  }
};

}  // namespace infini::ops

#endif
