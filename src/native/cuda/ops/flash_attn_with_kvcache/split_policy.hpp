#pragma once
#include <string_view>
namespace infini::ops::native_flash {
#if defined(WITH_MARS) && defined(INFINIOPS_MARS_HC_FLASH)
// X203, static single-row BF16 decode. Only dispatch measured layouts.
constexpr int SelectSplits(std::string_view device, int heads, int kv, int dim,
                           int capacity, int left) {
  if (device != "Mars X203") return 1;
  // 31B TP=2 uses rank-local Q/KV heads.
  if (heads == 16 && capacity == 2048) {
    if (dim == 256 && kv == 8 && left == 1023) return 32;
    if (dim == 512 && kv == 2 && left == -1) return 6;
  }
  if (heads == 8 && (kv == 1 || kv == 2) && capacity == 4096) {
    if (dim == 256 && left == 511) return 32;
    if (dim == 512 && left == -1) return 12;
  }
  if (heads == 32 && capacity == 2048) {
    if (dim == 256 && kv == 16 && left == 1023) return 16;
    if (dim == 512 && kv == 4 && left == -1) return 3;
  }
  return 1;
}
#elif defined(WITH_METAX) && defined(INFINIOPS_METAX_MC_FLASH)
// C550, MACA 3.10.2.6. Unmeasured layouts use the single-split path.
constexpr int SelectSplits(std::string_view device, int heads, int kv, int dim,
                           int capacity, int left) {
  if (device != "MetaX C550") return 1;
  if (heads == 8 && (kv == 1 || kv == 2) && capacity == 4096) {
    if (dim == 256 && left == 511) return 24;
    if (dim == 512 && left == -1) return 8;
  }
  if (heads == 32 && capacity == 2048) {
    if (dim == 256 && kv == 16 && left == 1023) return 12;
    if (dim == 512 && kv == 4 && left == -1) return 3;
  }
  return 1;
}
#else
// No native static decode provider. Leave num_splits at the framework default.
constexpr int SelectSplits(std::string_view, int, int, int, int, int) {
  return 0;
}
#endif
}  // namespace infini::ops::native_flash
