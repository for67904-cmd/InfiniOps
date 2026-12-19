#include <common/hpcc_bfloat16.h>
#include <hcblas/hcblas.h>
#include <hcr/hc_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "native/cuda/mars/ops/gemm/decode_gemv.cuh"

#define CHECK(x)                                  \
  do {                                            \
    if ((x) != 0) {                               \
      printf("error %s line %d\n", #x, __LINE__); \
      exit(1);                                    \
    }                                             \
  } while (0)
using namespace infini::ops::mars_gemv;
template <int Width, int Threads>
__global__ void DecodeGemv(const Pack* __restrict__ w,
                           const Pack* __restrict__ x, B* y, int k) {
  int row = (blockIdx.x * Threads + threadIdx.x) / Width;
  int lane = threadIdx.x % Width;
  float sum = 0;
  for (int i = lane; i < k; i += Width) {
    Pack a = w[row * k + i], b = x[i];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      sum += __bfloat162float(a.v[j]) * __bfloat162float(b.v[j]);
  }
#pragma unroll
  for (int i = Width / 2; i; i /= 2) sum += __shfl_down(sum, i, Width);
  if (!lane) y[row] = __float2bfloat16(sum);
}
int main(int argc, char** argv) {
  hcStream_t stream;
  CHECK(hcStreamCreate(&stream));
  hcblasHandle_t h;
  CHECK(hcblasCreate(&h));
  CHECK(hcblasSetStream(h, stream));
  hcEvent_t a, b;
  CHECK(hcEventCreate(&a));
  CHECK(hcEventCreate(&b));
  B *w, *x, *y;
  CHECK(hcMalloc(&w, 2ULL * 43008 * 5376));
  CHECK(hcMalloc(&x, 2 * 21504));
  CHECK(hcMalloc(&y, 2 * 43008));
  // Pass "vendor" after the seed to compare only hcBLAS entry points.
  const bool vendor = argc > 2 && std::string(argv[2]) == "vendor";
  B** pointers = nullptr;
  if (vendor) {
    B* buffers[] = {w, x, y};
    CHECK(hcMalloc(&pointers, sizeof(buffers)));
    CHECK(hcMemcpy(pointers, buffers, sizeof(buffers), hcMemcpyHostToDevice));
  }
  std::mt19937 rng(argc > 1 ? std::stoul(argv[1]) : 42);
  std::vector<B> data(43008 * 5376);
  for (auto& v : data) v = __float2bfloat16((int(rng() % 201) - 100) * 0.001f);
  CHECK(hcMemcpy(w, data.data(), 2 * data.size(), hcMemcpyHostToDevice));
  CHECK(hcMemcpy(x, data.data() + data.size() - 21504, 2 * 21504,
                 hcMemcpyHostToDevice));
  puts("N,K,impl,us,GBs,max_abs,mismatch");
  for (auto shape : std::vector<std::pair<int, int>>{{12288, 1536},
                                                     {1536, 6144},
                                                     {24576, 1536},
                                                     {1536, 12288},
                                                     {20480, 2560},
                                                     {2560, 10240},
                                                     {43008, 5376},
                                                     {5376, 21504}}) {
    const int n = shape.first, k = shape.second;
    std::vector<B> ref(n), out(n);
    auto bench = [&](const char* name, auto launch) {
      CHECK(hcMemset(y, 0xff, n * sizeof(B)));
      launch();
      CHECK(hcStreamSynchronize(stream));
      CHECK(hcStreamBeginCapture(stream, hcStreamCaptureModeRelaxed));
      for (int i = 0; i < 10; i++) launch();
      hcGraph_t graph;
      hcGraphExec_t exec;
      CHECK(hcStreamEndCapture(stream, &graph));
      CHECK(hcGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      CHECK(hcGraphLaunch(exec, stream));
      float times[5];
      for (float& ms : times) {
        CHECK(hcEventRecord(a, stream));
        for (int i = 0; i < 5; ++i) CHECK(hcGraphLaunch(exec, stream));
        CHECK(hcEventRecord(b, stream));
        CHECK(hcEventSynchronize(b));
        CHECK(hcEventElapsedTime(&ms, a, b));
      }
      std::sort(times, times + 5);
      // Five graph launches of ten projections per measured interval.
      float us = times[2] * 1000 / 50;
      CHECK(hcMemcpy(out.data(), y, n * 2, hcMemcpyDeviceToHost));
      if (name[0] == 'h') ref = out;
      float diff = 0;
      int bad = 0;
      for (int i = 0; i < n; i++) {
        float d = std::abs(__bfloat162float(out[i]) - __bfloat162float(ref[i]));
        // Allow BF16 rounding differences for the bounded random inputs.
        if (!std::isfinite(d) || d > 0.015625f) {
          fprintf(stderr, "%s N=%d K=%d index=%d abs_error=%g\n", name, n, k, i,
                  d);
          exit(2);
        }
        diff = std::max(diff, d);
        bad += d != 0;
      }
      printf("%d,%d,%s,%.3f,%.1f,%g,%d\n", n, k, name, us,
             2.0 * n * k / us / 1000, diff, bad);
      fflush(stdout);
      CHECK(hcGraphExecDestroy(exec));
      CHECK(hcGraphDestroy(graph));
    };
    float alpha = 1, beta = 0;
    bench("hcblas", [&] {
      CHECK(hcblasGemmStridedBatchedEx(
          h, HCBLAS_OP_T, HCBLAS_OP_N, n, 1, k, &alpha, w, HPCC_R_16BF, k, 0, x,
          HPCC_R_16BF, k, 0, &beta, y, HPCC_R_16BF, n, 0, 1, HCBLAS_COMPUTE_32F,
          HCBLAS_GEMM_DEFAULT));
    });
    if (vendor) {
      // The row-major [N, K] weights are column-major [K, N].
      bench("TST-strided", [&] {
        CHECK(hcblasTSTgemvStridedBatched(h, HCBLAS_OP_T, k, n, &alpha, w, k, 0,
                                          x, 1, 0, &beta, y, 1, 0, 1));
      });
      bench("TST-batched", [&] {
        CHECK(hcblasTSTgemvBatched(h, HCBLAS_OP_T, k, n, &alpha, pointers, k,
                                   pointers + 1, 1, &beta, pointers + 2, 1, 1));
      });
      continue;
    }
#define TRY(W, T)                                                      \
  bench(#W "-" #T, [&] {                                               \
    DecodeGemv<W, T>                                                   \
        <<<n / (T / W), T, 0, stream>>>((Pack*)w, (Pack*)x, y, k / 8); \
  })
    TRY(16, 128);
    TRY(32, 128);
    TRY(32, 256);
    TRY(64, 128);
    TRY(64, 256);
#define FIX(K, T)    \
  bench("fixed-" #T, \
        [&] { FixedGemv<K, T><<<n, T, 0, stream>>>((Pack*)w, (Pack*)x, y); })
#define SCAN(K)  \
  if (k == K) {  \
    FIX(K, 128); \
    FIX(K, 256); \
    FIX(K, 512); \
  }
    SCAN(1536)
    SCAN(2560)
    SCAN(5376)
    SCAN(6144)
    SCAN(12288)
    SCAN(10240)
    SCAN(21504)
  }
  if (pointers) CHECK(hcFree(pointers));
  CHECK(hcFree(w));
  CHECK(hcFree(x));
  CHECK(hcFree(y));
  CHECK(hcEventDestroy(a));
  CHECK(hcEventDestroy(b));
  CHECK(hcblasDestroy(h));
  CHECK(hcStreamDestroy(stream));
}
