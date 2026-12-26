#ifndef INFINI_OPS_CUDA_FUSION_SUPPORT_H_
#define INFINI_OPS_CUDA_FUSION_SUPPORT_H_

#include <optional>

#include "config.h"
#include "tensor.h"

namespace infini::ops::fusion_support {

inline bool Floating(const Tensor& x) {
  return x.dtype() == DataType::kFloat32 || x.dtype() == DataType::kFloat16 ||
         x.dtype() == DataType::kBFloat16;
}

inline bool Matches(const Tensor& x, const Tensor& y) {
  return x.device() == y.device() && x.dtype() == y.dtype();
}

inline bool Rows(const Tensor& x) {
  if (x.ndim() < 2 || !x.numel() || x.stride(-1) != 1 ||
      x.stride(-2) < static_cast<int64_t>(x.size(-1)) ||
      x.numel() / x.size(-1) > 2147483647)
    return false;
  for (size_t i = 0; i + 2 < x.ndim(); ++i) {
    if (x.stride(i) != x.size(i + 1) * x.stride(i + 1)) return false;
  }
  return true;
}

inline bool Weight(const Tensor& x, const Tensor& w) {
  return Matches(x, w) && w.ndim() == 1 && w.size(0) == x.size(-1) &&
         w.stride(0) == 1;
}

inline bool Residual(const Tensor& x, const Tensor& residual) {
  return Floating(x) && Matches(x, residual) && x.shape() == residual.shape() &&
         Rows(x) && Rows(residual) && x.data() != residual.data();
}

// The kernels stage the input in FP32. Stay within the portable block
// shared-memory budget without an opt-in device attribute change.
inline bool Projection(const Tensor& x, const Tensor& w, const Tensor& out) {
  constexpr size_t kSharedBytes = 48 * 1024;
  return Floating(x) && Matches(x, w) && Matches(x, out) && x.IsContiguous() &&
         out.IsContiguous() && w.ndim() == 2 && w.stride(1) == 1 &&
         w.stride(0) >= static_cast<int64_t>(w.size(1)) && x.numel() &&
         x.numel() <= kSharedBytes / sizeof(float) && w.size(1) == x.numel() &&
         w.size(0) == out.numel() && out.numel() && out.numel() <= 2147483647;
}

// Keep standalone projection kernels callable and capturable, but let
// automatic model dispatch retain the BLAS reduction order. A fused dot
// product uses a different reduction tree and can change BF16 logits.
template <class Provider>
class ExplicitProjection : public Provider {
 public:
  using Provider::Provider;

  static bool supports(const Config& config, const Tensor& x,
                       const Tensor& gate, const Tensor& up,
                       const Tensor& out) {
    return config.implementation_index() != Config::kAutomaticImplementation &&
           !config.requires_config_aware_provider() &&
           Provider::supports(x, gate, up, out);
  }
};

}  // namespace infini::ops::fusion_support

#endif
