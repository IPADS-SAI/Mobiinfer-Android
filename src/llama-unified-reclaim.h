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

// Reprice only the required primary bank against the post-reclaim mappings.
// The physical debt comes from the original watermark sample. Credit the
// release once and never charge it for the increase in logical workspace.
inline size_t pager_shortfall(size_t committed, size_t cap, size_t chunks, size_t unit,
                              size_t physical_debt, size_t freed) {
    if (chunks && unit > (SIZE_MAX - committed) / chunks) return SIZE_MAX;
    const size_t used = committed + chunks * unit;
    return std::max(used - std::min(used, cap), physical_debt - std::min(physical_debt, freed));
}

inline bool pager_repay(size_t used, size_t cap, size_t available, size_t floor, size_t unit) {
    return unit && used <= cap && available >= floor &&
           (cap-used)/unit >= 2 && (available-floor)/unit >= 2;
}

inline size_t charge_sum(size_t used, size_t bytes) {
    return bytes > SIZE_MAX - used ? SIZE_MAX : used + bytes;
}

// A partial shrink can grow standalone KV storage while dropping index
// blocks. Credit only the net decrease, once both caches have settled.
inline size_t trim_credit(size_t before, size_t before_blocks, size_t after, size_t after_blocks) {
    const size_t previous = charge_sum(before, before_blocks);
    const size_t current  = charge_sum(after, after_blocks);
    return previous - std::min(previous, current);
}

// A failed unmap can be reported by the asynchronous preallocator.
// The owner of this descriptor calls this under its lock or before publication.
inline void quarantine_bank(bool & quarantined, size_t bytes, std::atomic<size_t> & retained,
                            std::atomic<bool> & blocked) {
    if (quarantined) return;
    quarantined = true;
    blocked.store(true, std::memory_order_release);
    size_t previous = retained.load(std::memory_order_relaxed);
    while (!retained.compare_exchange_weak(previous, charge_sum(previous, bytes),
                                          std::memory_order_release, std::memory_order_relaxed)) {}
}

inline size_t bank_charge(size_t primary_needed, size_t primary_mapped, size_t all_mapped) {
    // Count both banks, plus any missing slots on the required bank.
    return charge_sum(all_mapped, primary_needed - std::min(primary_needed, primary_mapped));
}

// A graph boundary publishes the space left for temporary prefill mappings.
// Both the async preallocator and synchronous top-ups spend this same limit.
// Avoid starting an optional bank if only a partial second bank would fit.
struct bank_window {
    size_t capacity = 0;
    size_t primary = 0;

    bool overlap() const {
        return primary && primary <= capacity / 2;
    }

    size_t qsa_room(size_t charged, bool two_banks) const {
        // A late asynchronous top-up can fill both banks after this check.
        // Protect the primary and every existing mapping in either mode.
        const size_t target = two_banks && overlap() ? primary * 2 : primary;
        return capacity - std::min(capacity, std::max(charged, target));
    }

    bool drop_optional(size_t charged, size_t available, size_t floor) const {
        return charged > primary && (charged > capacity || available < floor);
    }

    bool allows(size_t mapped, size_t bytes, bool secondary) const {
        return (!secondary || overlap()) && mapped <= capacity && bytes <= capacity - mapped;
    }
};

inline bank_window plan_banks(size_t cap, size_t other, size_t primary) {
    return {cap - std::min(cap, other), primary};
}

} // namespace llama_unified
