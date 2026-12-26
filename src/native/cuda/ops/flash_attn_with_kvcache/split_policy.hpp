#pragma once

#include <algorithm>
#include <string_view>

namespace infini::ops::native_flash {

// Target parallel work (local query heads x splits), capped per head.
// Calibrated on the single-row BF16 decode scans. These are tuning
// parameters, not limits on the supported shapes or the explicit API.
struct SplitBudget {
  int target;
  int limit;
};

constexpr int SelectSplits(std::string_view device, int heads, int kv, int dim,
                           int capacity, int left) {
#if defined(WITH_MARS) && defined(INFINIOPS_MARS_HC_FLASH)
  if (device != "Mars X203") return 1;
  constexpr SplitBudget narrow{512, 32}, wide{96, 12};
#elif defined(WITH_METAX) && defined(INFINIOPS_METAX_MC_FLASH)
  if (device != "MetaX C550") return 1;
  constexpr SplitBudget narrow{384, 24}, wide{96, 8};
#else
  constexpr SplitBudget narrow{}, wide{};
  (void)device;
  return 0;
#endif

  if (heads <= 0 || kv <= 0 || heads % kv != 0 || capacity <= 0 ||
      left < -1 || (dim != 256 && dim != 512))
    return 1;

  // Replay changes the device length. Use only the static upper bound on
  // visible keys so capture, workspace sizing and replay agree. Compare
  // before adding one because left may be INT_MAX.
  const int span = left < 0 || left >= capacity ? capacity : left + 1;
  constexpr int min_keys_per_split = 16;
  const auto budget = dim == 256 ? narrow : wide;
  return std::max(1, std::min({budget.limit, budget.target / heads,
                               span / min_keys_per_split}));
}

}  // namespace infini::ops::native_flash
