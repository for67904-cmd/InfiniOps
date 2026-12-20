#ifndef INFINI_OPS_CUDA_FUSED_ROUTER_EXPERT_NORM_KERNEL_H_
#define INFINI_OPS_CUDA_FUSED_ROUTER_EXPERT_NORM_KERNEL_H_

#include <cassert>

#include "base/fused_router_expert_norm.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/fused_router_expert_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaFusedRouterExpertNorm : public FusedRouterExpertNorm {
 public:
  using FusedRouterExpertNorm::FusedRouterExpertNorm;

  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, const Tensor scale, const Tensor weight,
                  float epsilon, float multiplier, Tensor router,
                  Tensor expert) const override {
    assert(
        supports(input, scale, weight, epsilon, multiplier, router, expert) &&
        input.device().type() == Backend::kDeviceType &&
        "Invalid `FusedRouterExpertNorm` operands");
    using BF = TypeMapType<Backend::kDeviceType, DataType::kBFloat16>;
    const int threads =
        RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    auto stream = static_cast<typename Backend::Stream>(stream_);
    DispatchFunc<AllCudaBlockSizes>(
        {threads},
        [&](auto tag) {
          constexpr int block = ListGet<0>(tag);
          gemma4_router_norm::Normalize<block, Backend::kDeviceType, BF>
              <<<static_cast<unsigned>(input.size(0)), block, 0, stream>>>(
                  static_cast<const BF*>(input.data()),
                  static_cast<const BF*>(scale.data()),
                  static_cast<const BF*>(weight.data()), epsilon, multiplier,
                  static_cast<BF*>(router.data()),
                  static_cast<BF*>(expert.data()), input.size(1),
                  input.stride(0), router.stride(0), expert.stride(0));
        },
        "FusedRouterExpertNorm::operator()");
  }
};

}  // namespace infini::ops

#endif
