#pragma once

// Directory reservation for the semi-global expert pool.
//
// restore_chunk_pool_one() maps a DSP backing before it publishes the entry.
// Both the entry vector and the free stack can allocate while publishing, so
// reserve their capacity *before* the mapping exists. A bad_alloc then leaves
// no mapped buffer outside the directory and no half-updated ledger: the caller
// still holds the vacant index and can retry on a later boundary.
//
// The publish step itself is allocation-free on the success path:
//   - chunk_pool push_back/assignment moves a chunk_pool_entry, whose raw
//     pointers and unique_ptr members are nothrow-movable;
//   - chunk_pool_ledger.free.push_back() of int32_t uses the reserved space;
//   - restoring a popped vacant index never allocates (capacity only grows).
// Do not add allocating work between the mapping and the directory publish.

#include <cstdint>
#include <new>
#include <vector>

namespace llama_moe {

template <typename Entry, typename EntryAlloc, typename FreeAlloc>
bool reserve_pool_publish_slot(std::vector<Entry, EntryAlloc> & entries,
                               std::vector<int32_t, FreeAlloc> & free_stack,
                               bool append_entry) {
    try {
        if (append_entry) entries.reserve(entries.size() + 1);
        free_stack.reserve(free_stack.size() + 1);
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

// trim_chunk_pool_one() removes the free index and calls ext_unmap() before it
// knows whether the chunk is committed to vacant, quarantined, or unmapped.
// Reserve all three possible destinations first: if any of them cannot grow,
// the caller returns with the free stack and the DSP mapping untouched. After
// this succeeds, the branch commit is allocation-free (int32_t push_back into
// reserved capacity), so a bad_alloc can no longer strand an unmapped backing
// outside the ledger or skip the mapped-bytes recompute.
template <typename VacantAlloc, typename QuarantinedAlloc, typename UnmappedAlloc>
bool reserve_pool_trim_slots(std::vector<int32_t, VacantAlloc> & vacant,
                             std::vector<int32_t, QuarantinedAlloc> & quarantined,
                             std::vector<int32_t, UnmappedAlloc> & unmapped) {
    try {
        vacant.reserve(vacant.size() + 1);
        quarantined.reserve(quarantined.size() + 1);
        unmapped.reserve(unmapped.size() + 1);
        return true;
    } catch (const std::bad_alloc &) {
        return false;
    }
}

} // namespace llama_moe
