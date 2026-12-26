#pragma once

#include <cstddef>
#include <atomic>
#include <algorithm>
#include <cstdint>

namespace llama_unified {

// A zero Ready pager budget means all chunks are eligible. An explicit
// smaller budget, including one from a low-memory boot, remains binding.
inline int32_t window_ceiling(int32_t budget, int32_t full) {
    return budget == 0 ? full : std::min(budget, full);
}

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

// A failed unmap can be reported by the asynchronous preallocator.
// The owner of this descriptor calls this under its lock or before publication.
inline void quarantine_bank(bool & quarantined, size_t bytes, std::atomic<size_t> & retained,
                            std::atomic<bool> & blocked) {
    if (quarantined) return;
    quarantined = true;
    blocked.store(true, std::memory_order_release);
    retained.fetch_add(bytes, std::memory_order_release);
}

inline size_t bank_charge(size_t primary_needed, size_t primary_mapped, size_t all_mapped) {
    // Count both banks, plus any missing slots on the required bank.
    return all_mapped + (primary_needed - std::min(primary_needed, primary_mapped));
}

} // namespace llama_unified
