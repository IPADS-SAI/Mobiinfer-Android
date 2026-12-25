#pragma once

#include <cstddef>
#include <cstdint>

namespace llama_unified {

// At graph boundaries preserve one chunk of slack before repaying a
// released page. Always allow immediate shrink. Never grow mid-Verify.
inline size_t pager_deficit(size_t used, size_t cap, size_t available, size_t floor) {
    const size_t logical = used > cap ? used-cap : 0;
    const size_t physical = available < floor ? floor-available : 0;
    return logical > physical ? logical : physical;
}

inline bool pager_repay(size_t used, size_t cap, size_t available, size_t floor, size_t unit) {
    return unit && used <= cap && available >= floor &&
           (cap-used)/unit >= 2 && (available-floor)/unit >= 2;
}

} // namespace llama_unified
