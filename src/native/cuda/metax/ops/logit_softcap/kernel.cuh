#ifndef INFINI_OPS_METAX_LOGIT_SOFTCAP_KERNEL_CUH_
#define INFINI_OPS_METAX_LOGIT_SOFTCAP_KERNEL_CUH_

#include <cmath>
#include <cstdint>

#include "native/cuda/metax/caster.cuh"

namespace infini::ops::metax_logit_softcap {

template <typename BF>
__global__ void Apply(BF* data, int n, float cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  using Convert = Caster<Device::Type::kMetax>;
  const float x = Convert::Cast<float>(data[i]);
  const BF scaled = Convert::Cast<BF>(x / cap);
  const BF y = Convert::Cast<BF>(tanhf(Convert::Cast<float>(scaled)));
  data[i] = Convert::Cast<BF>(Convert::Cast<float>(y) * cap);
}

}  // namespace infini::ops::metax_logit_softcap
#endif
