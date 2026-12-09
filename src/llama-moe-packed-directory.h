#pragma once

// Directory reservation for the direct packed expert chunks.
//
// The directory node is the only step of the publish sequence that allocates on
// the host (std::unordered_map may need a hash node or a bucket array). Reserve
// it *before* asking the backend for a DSP mapping so a bad_alloc can never
// escape after a mapping exists, leaving mapped bytes outside the directory and
// outside the unmap/quarantine rollback paths.

#include <cstdint>
#include <new>
#include <unordered_map>

namespace llama_moe {

template <typename Map, typename Id>
bool reserve_packed_directory_node(Map & chunks, Id id, typename Map::iterator & out) {
    try {
        out = chunks.emplace(id, typename Map::mapped_type{}).first;
        return true;
    } catch (const std::bad_alloc &) {
        out = chunks.end();
        return false;
    }
}

} // namespace llama_moe
