#pragma once

#include "base/cast.h"
#include "native/cuda/mars/float_transform.cuh"

namespace infini::ops {

template <>
class Operator<Cast, Device::Type::kMars, 0> : public Cast {
 public:
  using Cast::Cast;

  bool capture_safe() const override {
    return output_size_ > 0 && is_input_contiguous_ && is_out_contiguous_ &&
           ((input_dtype_ == DataType::kBFloat16 &&
             out_dtype_ == DataType::kFloat32) ||
            (input_dtype_ == DataType::kFloat32 &&
             out_dtype_ == DataType::kBFloat16));
  }

  static bool supports(const Tensor input, Tensor out) {
    return mars_transform::Compatible(input, out);
  }

  void operator()(const Tensor input, Tensor out) const override {
    using namespace mars_transform;
    DispatchFunc<Types, Types>(
        {static_cast<int64_t>(input.dtype()),
         static_cast<int64_t>(out.dtype())},
        [&](auto tag) {
          using In = TypeMapType<Device::Type::kMars, ListGet<0>(tag)>;
          using Out = TypeMapType<Device::Type::kMars, ListGet<1>(tag)>;
          Launch<In, Out>(input, out, static_cast<hcStream_t>(stream_),
                          Identity{});
        },
        "Mars Cast");
  }

 private:
  struct Identity {
    __device__ float operator()(float x) const { return x; }
  };
};

}  // namespace infini::ops
