#pragma once

#include "ggml-backend.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace llama_moe {

// Normalized split boundaries include the output layer, just like the GGUF
// allocator. Android probes the same split before creating a model.
inline int layer_device_index(int il, int count, const std::vector<float> & splits) {
    return int(std::upper_bound(splits.begin(), splits.end(), float(il) / count) - splits.begin());
}

// The manifest describes the source matrix. A tiled read and its allocated
// tensor can have different sizes (e.g. F32 stored as FP16 on Hexagon).
struct expert_bank_key {
    int family; // index in expert_families (physical bank order), never a family mask
    ggml_backend_dev_t device;
    ggml_type type;
    int64_t ne0, ne1;
    bool compact;
    size_t raw, packed, alignment;

    auto fields() const {
        return std::tie(family, device, type, ne0, ne1, compact, raw, packed, alignment);
    }
    bool operator<(const expert_bank_key & other) const { return fields() < other.fields(); }

    int64_t bytes(int64_t slots) const { return storage_bytes(raw, packed, alignment, slots); }

    static int64_t storage_bytes(size_t raw, size_t packed, size_t alignment, int64_t slots) {
        const auto stride = std::max(raw, packed);
        if (slots < 0 || !stride || !alignment || alignment > INT64_MAX ||
            uint64_t(slots) > (INT64_MAX - alignment + 1) / stride) {
            throw std::overflow_error("invalid MoE bank allocation size");
        }
        return (slots * stride + alignment - 1) / alignment * alignment;
    }
};

inline int64_t bank_slots(int64_t prefill, int64_t decode, bool phase_reuse) {
    return phase_reuse ? std::max(prefill, decode) : prefill + decode;
}

// Keys are physical backing identities. Layers are absolute GGUF indices,
// including gaps for dense layers. A shared base is charged exactly once.
struct expert_layout {
    std::map<expert_bank_key, std::vector<int32_t>> groups;
    std::map<int32_t, int64_t> layer_bytes;
    int64_t slot_bytes = 0;   // adding one Decode slot on every routed layer
    int64_t delta_stride = 0; // one temporary Prefill slot per compatible pack

    bool supports_shared_prefill() const;

    void add(int32_t il, const expert_bank_key & key) {
        auto & members = groups[key];
        members.push_back(il);
        const int64_t bytes = key.bytes(1);
        if (bytes > INT64_MAX - slot_bytes) {
            throw std::overflow_error("MoE slot size overflow");
        }
        slot_bytes += bytes;
        layer_bytes[il] += bytes;
    }

    void finish() {
        // The delta pool holds all families of a layer together. Two layers
        // sharing only their gate and up banks still need separate delta pages.
        std::map<int32_t, std::vector<size_t>> packs;
        size_t id = 0;
        for (auto & group : groups) {
            std::sort(group.second.begin(), group.second.end());
            for (int32_t il : group.second) packs[il].push_back(id);
            ++id;
        }
        std::set<std::vector<size_t>> seen;
        delta_stride = 0;
        for (const auto & pack : packs) {
            if (seen.insert(pack.second).second) delta_stride += layer_bytes.at(pack.first);
        }
    }

    // Extra Prefill storage beyond the windows that are actually reusable.
    int64_t bank_bytes(int64_t slots, int reused_width = 0,
                       const std::vector<int32_t> & layer_widths = {}) const {
        int64_t bytes = 0;
        for (const auto & group : groups) {
            int64_t overlap = int64_t(group.second.size()) * reused_width;
            if (!layer_widths.empty()) {
                overlap = 0;
                for (int32_t il : group.second) overlap += layer_widths.at(il);
            }
            const int64_t extra = group.first.bytes(std::max(slots, overlap)) - group.first.bytes(overlap);
            if (extra > INT64_MAX - bytes) throw std::overflow_error("MoE bank size overflow");
            bytes += extra;
        }
        return bytes;
    }
};

} // namespace llama_moe
