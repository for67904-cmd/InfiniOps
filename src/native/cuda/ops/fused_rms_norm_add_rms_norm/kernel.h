#ifndef INFINI_OPS_CUDA_FUSED_RMS_NORM_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_CUDA_FUSED_RMS_NORM_ADD_RMS_NORM_KERNEL_H_

#include <cstdint>

#include "base/fused_rms_norm_add_rms_norm.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/fused_rms_norm_add_rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaFusedRmsNormAddRmsNorm : public FusedRmsNormAddRmsNorm {
 public:
  using FusedRmsNormAddRmsNorm::FusedRmsNormAddRmsNorm;

  void operator()(Tensor input, Tensor residual, Tensor weight1, Tensor weight2,
                  float epsilon1, float epsilon2, float scale,
                  Tensor out) const override {
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const int block_size =
        RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(input.dtype()), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          FusedRmsNormAddRmsNormKernel<kBlockSize, Backend::kDeviceType, float,
                                       T>
              <<<static_cast<uint32_t>(num_tokens_), kBlockSize, 0,
                 cuda_stream>>>(reinterpret_cast<const T*>(input.data()),
                                input_strides_[input_strides_.size() - 2],
                                reinterpret_cast<T*>(residual.data()),
                                residual_strides_[residual_strides_.size() - 2],
                                reinterpret_cast<T*>(out.data()),
                                out_strides_[out_strides_.size() - 2],
                                reinterpret_cast<const T*>(weight1.data()),
                                reinterpret_cast<const T*>(weight2.data()),
                                dim_, epsilon1_, epsilon2_, scale_);
        },
        "CudaFusedRmsNormAddRmsNorm::operator()");
  }
};

}  // namespace infini::ops

#endif
