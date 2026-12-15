#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <list>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace llama_moe {

// One caller serializes directory updates. Backing ids refer to physical
// allocations; they have no layer or graph-input semantics.
class global_slot_pool {
public:
    struct location { uint32_t chunk; uint32_t offset; };

    explicit global_slot_pool(uint32_t slots) : width(slots) {
        if (!width) throw std::invalid_argument("zero slots per expert chunk");
    }

    void attach(uint32_t id) {
        // Build the slots and their free-list nodes locally first: every
        // allocation that can throw happens before the chunk becomes visible.
        // The nodes are then published with splice(), which does not allocate.
        std::vector<slot> slots(width);
        queue pending;
        for (uint32_t i = 0; i < width; ++i) {
            pending.push_back({id, i});
            slots[i].pos = std::prev(pending.end());
        }
        auto result = chunks.emplace(id, std::move(slots));
        if (!result.second) throw std::logic_error("duplicate expert chunk");
        free_slots.splice(free_slots.end(), pending);
    }

    bool contains(uint32_t layer, uint32_t expert) const {
        return resident.count(key(layer, expert)) != 0;
    }

    bool find(uint32_t layer, uint32_t expert, location & out) {
        auto it = resident.find(key(layer, expert));
        if (it == resident.end()) return false;
        out = *it->second;
        if (!at(out).readers) lru.splice(lru.end(), lru, it->second);
        return true;
    }

    void pin(location where) {
        auto & s = at(where);
        if (s.status != state::live) throw std::logic_error("pin requires a resident expert");
        if (!s.readers++) pinned.splice(pinned.end(), lru, s.pos);
    }

    void unpin(location where) {
        auto & s = at(where);
        if (!s.readers) throw std::logic_error("unbalanced expert pin");
        if (!--s.readers) lru.splice(lru.end(), pinned, s.pos);
    }

    // Reserve an empty slot or evict the least recently used expert globally.
    // Publish only after all weight families have been installed successfully.
    bool acquire(location & out) {
        if (free_slots.empty() && lru.empty()) return false;
        auto & source = free_slots.empty() ? lru : free_slots;
        out = source.front();
        auto & s = at(out);
        if (s.status == state::live) resident.erase(s.key);
        reserved.splice(reserved.end(), source, s.pos);
        s.status = state::reserved;
        return true;
    }

    void publish(location where, uint32_t layer, uint32_t expert) {
        auto & s = at(where);
        if (s.status != state::reserved) throw std::logic_error("unreserved expert slot");
        s.key = key(layer, expert);
        if (!resident.emplace(s.key, s.pos).second) throw std::logic_error("duplicate expert");
        lru.splice(lru.end(), reserved, s.pos);
        s.status = state::live;
    }

    void cancel(location where) {
        auto & s = at(where);
        if (s.status != state::reserved) throw std::logic_error("unreserved expert slot");
        free_slots.splice(free_slots.end(), reserved, s.pos);
        s.status = state::empty;
    }

    bool can_detach(uint32_t id) const {
        auto it = chunks.find(id);
        if (it == chunks.end()) return false;
        for (const auto & s : it->second) if (s.status == state::reserved || s.readers) return false;
        return true;
    }

    bool detach(uint32_t id) {
        if (!can_detach(id)) return false;
        auto it = chunks.find(id);
        for (auto & s : it->second) {
            if (s.status == state::live) {
                resident.erase(s.key);
                lru.erase(s.pos);
            } else {
                free_slots.erase(s.pos);
            }
        }
        chunks.erase(it);
        return true;
    }

    size_t available() const { return free_slots.size(); }
    size_t size() const { return chunks.size(); }

    global_slot_pool(const global_slot_pool &) = delete;
    global_slot_pool & operator=(const global_slot_pool &) = delete;

private:
    using queue = std::list<location>;
    enum class state { empty, reserved, live };
    struct slot {
        state status = state::empty;
        uint32_t readers = 0;
        uint64_t key = 0;
        queue::iterator pos;
    };
    static uint64_t key(uint32_t layer, uint32_t expert) {
        return (uint64_t(layer) << 32) | expert;
    }
    slot & at(location where) { return chunks.at(where.chunk).at(where.offset); }

    uint32_t width;
    queue free_slots, reserved, lru, pinned;
    std::unordered_map<uint32_t, std::vector<slot>> chunks;
    std::unordered_map<uint64_t, queue::iterator> resident;
};
}
