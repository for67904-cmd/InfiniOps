#pragma once

#include "base/clip.h"
#include "native/cuda/metax/float_transform.cuh"

namespace infini::ops {

template <>
class Operator<Clip, Device::Type::kMetax, 0> : public Clip {
 public:
  using Clip::Clip;

  static bool supports(const Tensor x, const std::optional<double> lo,
                       const std::optional<double> hi, Tensor out) {
    return (lo || hi) && metax_transform::Compatible(x, out) &&
           x.dtype() == out.dtype();
  }

  static bool supports(const Tensor x, const std::optional<Tensor> lo,
                       const std::optional<Tensor> hi, Tensor out) {
    const auto valid = [&](const std::optional<Tensor>& t) {
      return !t || (t->numel() == 1 && t->device() == x.device() &&
                    t->dtype() == x.dtype());
    };
    return (lo || hi) && valid(lo) && valid(hi) &&
           metax_transform::Compatible(x, out) && x.dtype() == out.dtype();
  }

  void operator()(const Tensor input, const std::optional<double> lo,
                  const std::optional<double> hi, Tensor out) const override {
    Run(input, nullptr, nullptr, static_cast<float>(lo.value_or(-INFINITY)),
        static_cast<float>(hi.value_or(INFINITY)), out);
  }

  void operator()(const Tensor input, const std::optional<Tensor> lo,
                  const std::optional<Tensor> hi, Tensor out) const override {
    Run(input, lo ? lo->data() : nullptr, hi ? hi->data() : nullptr, -INFINITY,
        INFINITY, out);
  }

 private:
  template <typename T>
  struct Bounds {
    const T *lower, *upper;
    float lo, hi;

    __device__ float operator()(float x) const {
      const float a =
          lower ? metax_transform::Convert::Cast<float>(*lower) : lo;
      const float b =
          upper ? metax_transform::Convert::Cast<float>(*upper) : hi;
      if (a != a || b != b) return a != a ? a : b;
      const float y = x < a ? a : x;
      return y > b ? b : y;
    }
  };

  void Run(const Tensor input, const void* lower, const void* upper, float lo,
           float hi, Tensor out) const {
    DispatchFunc<metax_transform::Types>(
        {static_cast<int64_t>(input.dtype())},
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMetax, ListGet<0>(tag)>;
          metax_transform::Launch<T, T>(
              input, out, static_cast<mcStream_t>(stream_),
              Bounds<T>{static_cast<const T*>(lower),
                        static_cast<const T*>(upper), lo, hi});
        },
        "MetaX Clip");
  }
};

}  // namespace infini::ops
