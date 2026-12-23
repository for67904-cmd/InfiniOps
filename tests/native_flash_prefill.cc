// Standalone SDK regression. Build like native_flash_splits.cc.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "native/cuda/ops/flash_attn_with_kvcache/native_flash.hpp"

#if defined(WITH_METAX)
#define RT(name) mc##name
#else
#define RT(name) hc##name
#endif
#define OK(x) if ((x) != RT(Success)) throw std::runtime_error(#x)
namespace {
using namespace infini::ops::native_flash;
float decode(uint16_t word) {
  uint32_t bits = uint32_t(word) << 16;
  float x;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

void test(int n, int d, int left, int heads, int kv) {
  const int cap = 4096;
  int a = n * heads * d, b = cap * kv * d;
  size_t bytes = Aligned(size_t(n) * heads * sizeof(float));
  void *p, *work;
  OK(RT(Malloc)(&p, 4 * (a + b)));
  OK(RT(Malloc)(&work, bytes + 4096));
  OK(RT(Memset)(work, 0, bytes + 4096));
  auto q = static_cast<uint16_t*>(p);
  auto k = q + a, v = k + b, out = v + b;
  std::vector<uint16_t> src(a + 2 * b), result(a);
  std::mt19937 rng(123);
  for (int i = 0; i < a + 2 * b; ++i)
    src[i] = (rng() % 2 ? 0x8000 : 0) + (i < a + b ? 0x3d00 : 0x3e00) +
             rng() % 384;
  OK(RT(Memcpy)(q, src.data(), 2 * src.size(), RT(MemcpyHostToDevice)));
  Stream stream;
  OK(RT(StreamCreate)(&stream));
  auto run = [&] {
    Prefill(q, k, v, out, work, n, heads, kv, d, cap * d, left, stream);
  };
  run();
  OK(RT(StreamSynchronize)(stream));
  OK(RT(Memcpy)(result.data(), out, 2 * a, RT(MemcpyDeviceToHost)));
  // Check both sides of the window boundary and the last partial tile.
  float worst = 0;
  for (int r : {0, 1, left, left + 1, n - 1}) {
    if (r < 0 || r >= n) continue;
    for (int h : {0, heads / 2, heads - 1}) {
      int lo = left < 0 ? 0 : std::max(0, r - left);
      int qi = (r * heads + h) * d, ki = a + h / (heads / kv) * cap * d;
      std::vector<double> scores;
      for (int i = lo; i <= r; ++i) {
        double dot = 0;
        for (int j = 0; j < d; ++j)
          dot += decode(src[qi + j]) * decode(src[ki + i * d + j]);
        scores.push_back(dot);
      }
      double high = *std::max_element(scores.begin(), scores.end());
      double sum = 0;
      for (auto& x : scores) sum += (x = std::exp(x - high));
      for (int j = 0; j < d; ++j) {
        double ref = 0;
        for (int i = lo; i <= r; ++i)
          ref += scores[i - lo] * decode(src[ki + b + i * d + j]);
        float got = decode(result[qi + j]);
        if (!std::isfinite(got)) throw std::runtime_error("nonfinite output");
        worst = std::max(worst, std::abs(got - float(ref / sum)));
      }
    }
  }
  RT(Event_t) start, stop;
  OK(RT(EventCreate)(&start));
  OK(RT(EventCreate)(&stop));
  std::vector<float> samples;
  for (int i = 0; i < 7; ++i) {
    OK(RT(EventRecord)(start, stream));
    for (int j = 0; j < 10; ++j) run();
    OK(RT(EventRecord)(stop, stream));
    OK(RT(EventSynchronize)(stop));
    float ms;
    OK(RT(EventElapsedTime)(&ms, start, stop));
    samples.push_back(ms * 100);
  }
  std::sort(samples.begin(), samples.end());
  std::vector<unsigned char> guard(4096);
  OK(RT(Memcpy)(guard.data(), static_cast<char*>(work) + bytes, guard.size(),
                RT(MemcpyDeviceToHost)));
  std::cout << n << ',' << d << ',' << heads << ',' << kv << ',' << left
            << ',' << worst << ',' << samples[3] << std::endl;
  if (worst > 0.01f ||
      std::any_of(guard.begin(), guard.end(), [](auto x) { return x != 0; }))
    throw std::runtime_error("invalid attention output or workspace overrun");
  OK(RT(EventDestroy)(start));
  OK(RT(EventDestroy)(stop));
  OK(RT(StreamDestroy)(stream));
  OK(RT(Free)(work));
  OK(RT(Free)(p));
}
}  // namespace

int main() {
  for (int n : {2, 511, 512, 513, 1875, 4095}) {
    test(n, 256, 511, 8, 1);
    test(n, 512, -1, 8, 1);
  }
  for (int h : {8, 16, 32}) {
    int w = h == 8 ? 511 : 1023;
    int kv = h == 8 ? 2 : h / 2;
    test(1875, 256, -1, h, kv);
    test(1875, 256, w, h, kv);
    test(1875, 512, -1, h, h == 8 ? 2 : h / 8);
  }
}
