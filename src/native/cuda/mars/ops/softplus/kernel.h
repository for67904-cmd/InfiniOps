#pragma once

#include "base/softplus.h"
#include "native/cuda/mars/float_transform.cuh"

namespace infini::ops {

template <>
class Operator<Softplus, Device::Type::kMars, 0> : public Softplus {
 public:
  using Softplus::Softplus;

  static bool supports(const Tensor input, double, double, Tensor out) {
    return mars_transform::Compatible(input, out) &&
           input.dtype() == out.dtype();
  }

  void operator()(const Tensor input, const double beta, const double threshold,
                  Tensor out) const override {
    mars_transform::Unary(
        input, out, static_cast<hcStream_t>(stream_),
        Fn{static_cast<float>(beta), static_cast<float>(threshold)});
  }

 private:
  struct Fn {
    float beta, threshold;

    __device__ float operator()(float x) const {
      const float z = beta * x;
      if (z > threshold) return x;
      return ((z > 0 ? z : 0.0f) + log1pf(expf(-fabsf(z)))) / beta;
    }
  };
};

}  // namespace infini::ops
