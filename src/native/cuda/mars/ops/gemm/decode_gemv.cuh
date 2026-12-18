#pragma once
#include <common/hpcc_bfloat16.h>
#include <hcr/hc_runtime.h>

namespace infini::ops::mars_gemv {
using B = __hpcc_bfloat16;
struct alignas(16) Pack {
  B v[8];
};
// One block per output, each wave reduces a disjoint part of K.
template <int K, int Threads>
__global__ void FixedGemv(const Pack* __restrict__ w,
                          const Pack* __restrict__ x, B* y) {
  static_assert(K % 8 == 0 && Threads % 64 == 0);
  constexpr int stride = K / 8;
  int lane = threadIdx.x;
  float sums[8] = {};
#pragma unroll
  for (int i = lane; i < stride; i += Threads) {
    Pack a = w[blockIdx.x * stride + i], b = x[i];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      sums[j] += __bfloat162float(a.v[j]) * __bfloat162float(b.v[j]);
  }
  float sum = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) sum += sums[j];
#pragma unroll
  for (int i = 32; i; i /= 2) sum += __shfl_down(sum, i, 64);
  __shared__ float partial[Threads / 64];
  if (lane % 64 == 0) partial[lane / 64] = sum;
  __syncthreads();
  if (lane == 0) {
    sum = partial[0];
#pragma unroll
    for (int j = 1; j < Threads / 64; ++j) sum += partial[j];
    y[blockIdx.x] = __float2bfloat16(sum);
  }
}
}  // namespace infini::ops::mars_gemv
