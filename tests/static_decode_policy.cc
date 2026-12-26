#include "native/cuda/ops/flash_attn_with_kvcache/split_policy.hpp"

#include <climits>

using infini::ops::native_flash::SelectSplits;

#if defined(WITH_MARS) && defined(INFINIOPS_MARS_HC_FLASH)
constexpr auto device = "Mars X203";
static_assert(SelectSplits(device, 8, 1, 256, 4096, 511) == 32);
static_assert(SelectSplits(device, 8, 2, 512, 4096, -1) == 12);
static_assert(SelectSplits(device, 16, 8, 256, 2048, 1023) == 32);
static_assert(SelectSplits(device, 16, 2, 512, 2048, -1) == 6);
static_assert(SelectSplits(device, 32, 16, 256, 2048, 1023) == 16);
static_assert(SelectSplits(device, 32, 4, 512, 2048, -1) == 3);
#elif defined(WITH_METAX) && defined(INFINIOPS_METAX_MC_FLASH)
constexpr auto device = "MetaX C550";
static_assert(SelectSplits(device, 8, 2, 256, 4096, 511) == 24);
static_assert(SelectSplits(device, 8, 1, 512, 4096, -1) == 8);
static_assert(SelectSplits(device, 32, 16, 256, 2048, 1023) == 12);
static_assert(SelectSplits(device, 32, 4, 512, 2048, -1) == 3);
#else
static_assert(SelectSplits("Mars X203", 8, 1, 256, 4096, 511) == 0);
static_assert(SelectSplits("MetaX C550", 32, 4, 512, 2048, -1) == 0);
#endif

#if (defined(WITH_MARS) && defined(INFINIOPS_MARS_HC_FLASH)) || \
    (defined(WITH_METAX) && defined(INFINIOPS_METAX_MC_FLASH))
static_assert(SelectSplits("unknown", 8, 2, 256, 4096, 511) == 1);
static_assert(SelectSplits(device, 0, 1, 256, 4096, 511) == 1);
static_assert(SelectSplits(device, 8, 1, 512, 0, -1) == 1);
static_assert(SelectSplits(device, 8, 1, 512, 4096, -2) == 1);
static_assert(SelectSplits(device, 8, 0, 256, 4096, 511) == 1);
static_assert(SelectSplits(device, 8, 3, 256, 4096, 511) == 1);
static_assert(SelectSplits(device, 8, 1, 128, 4096, 511) == 1);
static_assert(SelectSplits(device, 8, 1, 256, INT_MAX, INT_MAX) ==
              SelectSplits(device, 8, 1, 256, INT_MAX, -1));
static_assert(SelectSplits(device, 8, 1, 256, 4096, 0) == 1);
static_assert(SelectSplits(device, 8, 1, 256, 4096, 31) == 2);

// Non-power-of-two layouts and capacities outside the calibration set.
constexpr bool check_budget(int dim) {
  int last_target = 32;
  for (int heads : {4, 8, 12, 16, 24, 32, 48, 128, 65535}) {
    const int left = dim == 256 ? 767 : -1;
    const int target = SelectSplits(device, heads, 1, dim, 4096, left);
    if (target > last_target || (heads <= 32 && target <= 1)) return false;
    last_target = target;
    int previous = 1;
    for (int capacity : {1, 15, 32, 255, 513, 1537, 2048, 4095, 4096, 4097, 8192}) {
      const int s = SelectSplits(device, heads, heads, dim, capacity, left);
      if (s < previous || s > 32 || s > capacity ||
          (capacity >= 1537 && s != target))
        return false;
      previous = s;
    }
  }
  return true;
}
static_assert(check_budget(256) && check_budget(512));
#endif

int main() {}
