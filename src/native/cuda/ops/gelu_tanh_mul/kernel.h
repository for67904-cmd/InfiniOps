#ifndef INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_GELU_TANH_MUL_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "base/gelu_tanh_mul.h"
#include "common/generic_utils.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/gelu_tanh_mul/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaGeluTanhMul : public GeluTanhMul {
 public:
  CudaGeluTanhMul(const Tensor input, const Tensor up, Tensor out)
      : GeluTanhMul{input, up, out} {
    if (output_size_ == 0 ||
        (is_input_contiguous_ && is_up_contiguous_ && is_out_contiguous_)) {
      return;
    }

    const size_t shape_size = ndim_ * sizeof(*d_shape_);
    const size_t strides_size = ndim_ * sizeof(*d_input_strides_);
    const size_t metadata_size = shape_size + 3 * strides_size;
    std::vector<std::byte> metadata(metadata_size);

    auto* d_metadata_ = metadata_.Allocate(metadata_size);

    size_t offset = 0;
    d_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_strides_.data(),
                strides_size);
    offset += strides_size;

    d_up_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, up_strides_.data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);

    if (Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess) {
      throw std::runtime_error("CudaGeluTanhMul metadata copy failed");
    }
  }

  void operator()(const Tensor input, const Tensor up,
                  Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    DispatchFunc<AllFloatTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          auto cuda_stream =
              static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
          const dim3 blockDims(
              std::min(static_cast<Tensor::Size>(block_size_), output_size_));
          const dim3 gridDims(utils::CeilDiv(output_size_, blockDims.x));

          T* d_out = reinterpret_cast<T*>(out.data());
          const T* d_input = reinterpret_cast<const T*>(input.data());
          const T* d_up = reinterpret_cast<const T*>(up.data());
          GeluTanhMulKernel<Backend::kDeviceType, T, kBlockSize>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  d_out, d_input, d_up, d_shape_, d_out_strides_,
                  d_input_strides_, d_up_strides_, output_size_, ndim_,
                  is_out_contiguous_, is_input_contiguous_, is_up_contiguous_);
        },
        "CudaGeluTanhMul::operator()");
  }

 private:
  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_up_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
