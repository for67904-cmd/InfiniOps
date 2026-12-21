#ifndef INFINI_OPS_METAX_LOGIT_SOFTCAP_KERNEL_H_
#define INFINI_OPS_METAX_LOGIT_SOFTCAP_KERNEL_H_

#include "base/logit_softcap.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/metax/ops/logit_softcap/kernel.cuh"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops {

template <>
class Operator<LogitSoftcap, Device::Type::kMetax> : public LogitSoftcap {
 public:
  using LogitSoftcap::LogitSoftcap;

  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, float cap, Tensor out) const override {
    if (!supports(input, cap, out) ||
        out.device().type() != Device::Type::kMetax) {
      assert(false && "Expected an in-place MetaX BF16 softcap");
      return;
    }
    using BF = TypeMapType<Device::Type::kMetax, DataType::kBFloat16>;
    using Stream = Runtime<Device::Type::kMetax>::Stream;
    constexpr int threads = 256;
    const int n = static_cast<int>(out.numel());
    metax_logit_softcap::Apply<BF>
        <<<1 + (n - 1) / threads, threads, 0, static_cast<Stream>(stream_)>>>(
            static_cast<BF*>(out.data()), n, cap);
  }
};

}  // namespace infini::ops
#endif
