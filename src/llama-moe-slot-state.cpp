#include "llama-moe-slot-state.h"

#include <algorithm>
#include <atomic>
#include <string>
#include <vector>

namespace llama_moe {

namespace {

uint64_t next_table_id() {
    static std::atomic<uint64_t> seq{0};
    return seq.fetch_add(1, std::memory_order_relaxed) + 1;
}

void set_error(std::string & err, std::string message) {
    if (err.empty()) err = std::move(message);
}

} // namespace

const char * slot_table::state_name(slot_state s) {
    switch (s) {
        case slot_state::UNBACKED: return "UNBACKED";
        case slot_state::EMPTY:    return "EMPTY";
        case slot_state::LOADING:  return "LOADING";
        case slot_state::READY:    return "READY";
        case slot_state::EVICTING: return "EVICTING";
    }
    return "?";
}

bool slot_table::can_init() const {
    // R2: init() must never silently forget physical backings that are still bound.
    if (!backings_.empty()) return false;
    for (const auto & s : slots_) {
        if (s.state != slot_state::UNBACKED && s.state != slot_state::EMPTY) return false;
        if (s.refs != 0 || s.io_refs != 0) return false;
    }
    return true;
}

bool slot_table::init(int32_t n_slots, uint8_t required_families) {
    const uint8_t all_families = (uint8_t) FAM_ALL;
    if (n_slots <= 0) return false;
    if ((required_families & (uint8_t) ~all_families) != 0) return false;
    // S1: never clear a live table.  EMPTY/UNBACKED slots are safe to drop;
    // READY/LOADING/EVICTING or any outstanding ref means an in-flight user.
    if (!slots_.empty() && !can_init()) return false;

    if (table_id_ == 0) table_id_ = next_table_id();
    slots_.assign((size_t) n_slots, {});
    expert_to_slot_.clear();
    backings_.clear();
    required_families_ = required_families ? required_families : all_families;
    // Keep epoch_seq_ monotonic across re-init: a load_token minted before
    // init() must not be able to complete a slot of the new generation.
    free_ = 0;
    // R8: slot_stats_ is cumulative across init; long-run AB/leak accounting must
    // not silently reset when the table is re-initialized.
    for (auto & s : slots_) {
        s.state = slot_state::UNBACKED;
        s.expert = -1;
    }
    return true;
}

bool slot_table::bind_backing(uint64_t backing_id, int32_t first, int32_t count) {
    // R7: backing_id 0 is the UNBACKED sentinel in slot_info.
    if (backing_id == 0) return false;
    const int32_t n = (int32_t) slots_.size();
    // Overflow-safe range check: first + count must not wrap int32.
    if (count <= 0 || first < 0 || count > n || first > n - count) return false;
    if (backings_.count(backing_id)) return false;
    for (int32_t i = 0; i < count; ++i) {
        if (slots_[(size_t) (first + i)].state != slot_state::UNBACKED) return false;
    }
    for (int32_t i = 0; i < count; ++i) {
        auto & s = slots_[(size_t) (first + i)];
        s = {};
        s.state = slot_state::EMPTY;
        s.backing_id = backing_id;
        s.backing_offset = (uint32_t) i;
        s.expert = -1;
        ++free_;
    }
    backings_[backing_id] = backing_info{ first, count, false };
    return true;
}

bool slot_table::unbind_backing(uint64_t backing_id) {
    auto it = backings_.find(backing_id);
    if (it == backings_.end()) return false;
    if (it->second.release_state != backing_release_state::none) return false;
    for (int32_t i = 0; i < it->second.count; ++i) {
        const auto & s = slots_[(size_t) (it->second.first + i)];
        if (s.state != slot_state::EMPTY || s.refs || s.io_refs) return false;
    }
    for (int32_t i = 0; i < it->second.count; ++i) {
        auto & s = slots_[(size_t) (it->second.first + i)];
        if (s.expert >= 0) unmap_expert(s.expert);
        --free_;
        s = {};
        s.state = slot_state::UNBACKED;
    }
    backings_.erase(it);
    return true;
}

bool slot_table::backing_all_releasable(uint64_t backing_id) const {
    auto it = backings_.find(backing_id);
    if (it == backings_.end()) return false;
    for (int32_t i = 0; i < it->second.count; ++i) {
        const auto & s = slots_[(size_t) (it->second.first + i)];
        if (s.refs || s.io_refs) return false;
        if (s.state != slot_state::EMPTY && s.state != slot_state::UNBACKED) return false;
    }
    return true;
}

bool slot_table::can_release_backing(uint64_t backing_id) const {
    return backing_all_releasable(backing_id);
}

bool slot_table::begin_release_backing(uint64_t backing_id) {
    auto it = backings_.find(backing_id);
    if (it == backings_.end()) {
        ++stats_.release_refused;
        return false;
    }
    if (it->second.release_state != backing_release_state::none) {
        ++stats_.release_begin_refused;
        return false;
    }
    if (!backing_all_releasable(backing_id)) {
        ++stats_.release_refused;
        return false;
    }
    it->second.release_state = backing_release_state::release_in_progress;
    return true;
}

bool slot_table::confirm_physical_release(uint64_t backing_id) {
    auto it = backings_.find(backing_id);
    if (it == backings_.end() ||
        it->second.release_state != backing_release_state::release_in_progress) {
        ++stats_.release_confirm_refused;
        return false;
    }
    it->second.release_state = backing_release_state::physical_done;
    return true;
}

bool slot_table::cancel_release_backing(uint64_t backing_id) {
    auto it = backings_.find(backing_id);
    if (it == backings_.end() ||
        it->second.release_state != backing_release_state::release_in_progress) {
        ++stats_.release_cancel_refused;
        return false;
    }
    // Note: quarantine is intentionally preserved; callers using quarantine as a
    // prefetch-stop must call unquarantine_backing() after cancel.
    it->second.release_state = backing_release_state::none;
    return true;
}

bool slot_table::commit_release_backing(uint64_t backing_id) {
    auto it = backings_.find(backing_id);
    if (it == backings_.end()) {
        ++stats_.release_commit_refused;
        return false;
    }
    const backing_release_state st = it->second.release_state;
    if (st != backing_release_state::physical_done) {
        // Legacy direct commit from state==none is retired: the caller must open
        // begin_release_backing and confirm_physical_release first.  This keeps
        // the release window frozen and prevents "physical freed but metadata
        // still bound" after a refill.
        ++stats_.release_commit_refused;
        return false;
    }

    bool forced = false;
    for (int32_t i = 0; i < it->second.count; ++i) {
        auto & s = slots_[(size_t) (it->second.first + i)];
        if (s.state == slot_state::EMPTY) {
            --free_;
        } else if (s.state != slot_state::UNBACKED) {
            // Force+assert: physical memory is gone, never leave a slot bound to it.
            forced = true;
        }
        s = {};
        s.state = slot_state::UNBACKED;
    }
    if (forced) ++stats_.release_forced;
    backings_.erase(it);
    ++stats_.backing_released;
    return true;
}

bool slot_table::force_commit_release_backing(uint64_t backing_id) {
    auto it = backings_.find(backing_id);
    // Only physical_done may be force-committed.  release_in_progress means the
    // adapter has not confirmed the physical release; dropping metadata then
    // would leak/alias a live backing.
    if (it == backings_.end() ||
        it->second.release_state != backing_release_state::physical_done) {
        ++stats_.release_force_refused;
        return false;
    }
    for (int32_t i = 0; i < it->second.count; ++i) {
        auto & s = slots_[(size_t) (it->second.first + i)];
        if (s.state == slot_state::EMPTY) --free_;
        s = {};
        s.state = slot_state::UNBACKED;
    }
    ++stats_.release_forced;
    backings_.erase(it);
    ++stats_.backing_released;
    return true;
}

backing_release_state slot_table::release_state(uint64_t backing_id) const {
    auto it = backings_.find(backing_id);
    return it == backings_.end() ? backing_release_state::none : it->second.release_state;
}

bool slot_table::quarantine_backing(uint64_t backing_id) {
    auto it = backings_.find(backing_id);
    if (it == backings_.end()) return false;
    it->second.quarantined = true;
    return true;
}

bool slot_table::unquarantine_backing(uint64_t backing_id) {
    auto it = backings_.find(backing_id);
    if (it == backings_.end()) return false;
    it->second.quarantined = false;
    return true;
}

bool slot_table::is_quarantined(uint64_t backing_id) const {
    auto it = backings_.find(backing_id);
    return it != backings_.end() && it->second.quarantined;
}

bool slot_table::backing_quarantined(uint64_t backing_id) const {
    auto it = backings_.find(backing_id);
    return it != backings_.end() && it->second.quarantined;
}

int32_t slot_table::find_free_in_backing(uint64_t backing_id) const {
    auto it = backings_.find(backing_id);
    if (it == backings_.end()) return -1;
    for (int32_t i = 0; i < it->second.count; ++i) {
        const int32_t slot = it->second.first + i;
        if (slots_[(size_t) slot].state == slot_state::EMPTY) return slot;
    }
    return -1;
}

int32_t slot_table::find_free_slot(uint64_t preferred_backing) const {
    if (preferred_backing != no_preferred_backing) {
        // R1: preferred must not bypass an active release window.  Reject, do
        // not fall back: the caller explicitly asked for a frozen slab.
        if (release_state(preferred_backing) != backing_release_state::none) return -1;
        // Explicit preference wins over quarantine: the caller asked for it.
        const int32_t slot = find_free_in_backing(preferred_backing);
        if (slot >= 0) return slot;
    }
    // S4/R1: quarantined or release-window slabs do not participate in the
    // global lowest-EMPTY selection, otherwise demand loads immediately refill
    // them and release idles forever.
    for (int32_t i = 0; i < (int32_t) slots_.size(); ++i) {
        const auto & s = slots_[(size_t) i];
        if (s.state != slot_state::EMPTY) continue;
        if (backing_quarantined(s.backing_id)) continue;
        if (release_state(s.backing_id) != backing_release_state::none) continue;
        return i;
    }
    return -1;
}

load_token slot_table::begin_load(int64_t expert, uint64_t now, uint64_t preferred_backing) {
    load_token t;
    if (expert < 0) return t;
    // At most one LOADING/READY slot per expert.  Otherwise expert_to_slot_
    // could only reference one of them, and evicting that one would hide a
    // still-READY duplicate from find_ready() (stale mapping).
    for (const auto & s : slots_) {
        if (s.expert == expert &&
            (s.state == slot_state::LOADING || s.state == slot_state::READY)) {
            return t;
        }
    }
    const int32_t slot = find_free_slot(preferred_backing);
    if (slot < 0) return t;
    auto & s = slots_[(size_t) slot];
    s.expert = expert;
    s.state = slot_state::LOADING;
    s.refs = 0;
    s.io_refs = 0;
    s.families = 0;
    s.content_epoch = ++epoch_seq_;
    s.last_use = now;
    --free_;
    t.slot = slot;
    t.epoch = s.content_epoch;
    t.expert = expert;
    t.table = table_id_;
    ++stats_.loads;
    return t;
}

bool slot_table::complete_family(load_token token, uint8_t family) {
    const uint8_t all_families = (uint8_t) FAM_ALL;
    if (family == 0 || (family & (uint8_t) ~all_families) != 0) return false;
    if (token.slot < 0 || token.slot >= (int32_t) slots_.size()) return false;
    auto & s = slots_[(size_t) token.slot];
    if (token.table != table_id_ || token.expert < 0) {
        ++stats_.token_mismatch;
        return false;
    }
    if (s.content_epoch == token.epoch && s.expert != token.expert) {
        ++stats_.token_mismatch;
        return false;
    }
    if (s.state == slot_state::LOADING && s.content_epoch == token.epoch) {
        if (s.families & family) ++stats_.duplicate_family_completions;
        s.families |= family;
        if ((s.families & required_families_) == required_families_) {
            s.state = slot_state::READY;
            map_expert(s.expert, token.slot);
            ++stats_.loads_ready;
        }
        return true;
    }
    // Same epoch but already READY: a duplicate completion, not a stale token.
    if (s.state == slot_state::READY && s.content_epoch == token.epoch) return false;
    // Slot was evicted/released/reused: the token no longer owns this slot.
    ++stats_.stale_completions;
    return false;
}

bool slot_table::complete_load(load_token token, uint8_t families) {
    return complete_family(token, families);
}

bool slot_table::abort_load(load_token token, abort_mode mode) {
    if (token.slot < 0 || token.slot >= (int32_t) slots_.size()) return false;
    auto & s = slots_[(size_t) token.slot];
    if (token.table != table_id_ || token.expert < 0) {
        ++stats_.token_mismatch;
        return false;
    }
    if (s.content_epoch == token.epoch && s.expert != token.expert) {
        ++stats_.token_mismatch;
        return false;
    }
    if (s.state != slot_state::LOADING || s.content_epoch != token.epoch) {
        ++stats_.abort_stale;
        return false;
    }
    if (mode == abort_mode::normal && (s.refs || s.io_refs)) {
        if (s.io_refs) ++stats_.abort_blocked_io;
        return false;
    }
    // Slot stays backed; only the in-progress load is discarded.
    const uint64_t backing_id = s.backing_id;
    const uint32_t backing_offset = s.backing_offset;
    s = {};
    s.state = slot_state::EMPTY;
    s.backing_id = backing_id;
    s.backing_offset = backing_offset;
    ++free_;
    ++stats_.loads_aborted;
    if (mode == abort_mode::after_drain) ++stats_.forced_aborts;
    return true;
}

bool slot_table::touch(int32_t slot, uint64_t now) {
    if (slot < 0 || slot >= (int32_t) slots_.size()) return false;
    auto & s = slots_[(size_t) slot];
    if (s.state != slot_state::READY) return false;
    if (now != 0) {
        s.last_use = now;
    } else if (s.last_use != UINT64_MAX) {
        ++s.last_use;
    }
    return true;
}

ref_token slot_table::add_ref(int32_t slot, uint64_t now) {
    ref_token t;
    if (slot < 0 || slot >= (int32_t) slots_.size()) return t;
    auto & s = slots_[(size_t) slot];
    if (s.state != slot_state::READY) return t;
    if (s.refs == UINT32_MAX) return t;
    ++s.refs;
    // S10: a reader is a use for LRU purposes.  now==0 keeps the API usable
    // without a clock by bumping monotonically; real callers pass now_ns.
    if (now != 0) {
        s.last_use = now;
    } else if (s.last_use != UINT64_MAX) {
        ++s.last_use;
    }
    t.slot = slot;
    t.epoch = s.content_epoch;
    t.table = table_id_;
    return t;
}

bool slot_table::release_ref(ref_token token) {
    if (token.slot < 0 || token.slot >= (int32_t) slots_.size()) return false;
    auto & s = slots_[(size_t) token.slot];
    if (token.table != table_id_ || token.epoch != s.content_epoch) {
        ++stats_.ref_stale;
        return false;
    }
    if (s.state != slot_state::READY || s.refs == 0) {
        ++stats_.ref_underflow;
        return false;
    }
    --s.refs;
    return true;
}

ref_token slot_table::add_io_ref(int32_t slot) {
    ref_token t;
    if (slot < 0 || slot >= (int32_t) slots_.size()) return t;
    auto & s = slots_[(size_t) slot];
    // S5: EVICTING must not accept new I/O; the adapter may already be
    // unmapping/clearing this slot.
    if (s.state != slot_state::LOADING && s.state != slot_state::READY) return t;
    if (s.io_refs == UINT32_MAX) return t;
    ++s.io_refs;
    t.slot = slot;
    t.epoch = s.content_epoch;
    t.table = table_id_;
    return t;
}

bool slot_table::release_io_ref(ref_token token) {
    if (token.slot < 0 || token.slot >= (int32_t) slots_.size()) return false;
    auto & s = slots_[(size_t) token.slot];
    if (token.table != table_id_ || token.epoch != s.content_epoch) {
        ++stats_.ref_stale;
        return false;
    }
    if (s.io_refs == 0) {
        ++stats_.ref_underflow;
        return false;
    }
    --s.io_refs;
    return true;
}

int32_t slot_table::find_ready(int64_t expert) const {
    auto it = expert_to_slot_.find(expert);
    if (it == expert_to_slot_.end()) return -1;
    const auto & s = slots_[(size_t) it->second];
    return s.state == slot_state::READY && s.expert == expert ? it->second : -1;
}

bool slot_table::begin_evict(int32_t slot) {
    if (slot < 0 || slot >= (int32_t) slots_.size()) return false;
    auto & s = slots_[(size_t) slot];
    if (s.refs || s.io_refs) return false;
    if (s.state != slot_state::READY && s.state != slot_state::EMPTY) return false;
    // R1: release window freezes the backing; no evict/unbind while pending.
    if (release_state(s.backing_id) != backing_release_state::none) return false;
    if (s.state == slot_state::EMPTY) {
        // An EMPTY slot is currently counted in free_; it stops being free
        // while EVICTING and becomes free again in finish_evict().
        if (free_ <= 0) return false;
        --free_;
    }
    if (s.expert >= 0) {
        unmap_expert(s.expert);
        s.expert = -1;
    }
    s.state = slot_state::EVICTING;
    s.content_epoch = ++epoch_seq_;
    s.families = 0;
    ++stats_.evictions;
    return true;
}

bool slot_table::finish_evict(int32_t slot) {
    if (slot < 0 || slot >= (int32_t) slots_.size()) return false;
    auto & s = slots_[(size_t) slot];
    if (s.state != slot_state::EVICTING || s.refs || s.io_refs) return false;
    // EMPTY means "backed but unused": keep the backing binding across eviction.
    const uint64_t backing_id = s.backing_id;
    const uint32_t backing_offset = s.backing_offset;
    s = {};
    s.state = slot_state::EMPTY;
    s.backing_id = backing_id;
    s.backing_offset = backing_offset;
    ++free_;
    ++stats_.evictions_done;
    return true;
}

std::vector<int32_t> slot_table::evict_candidates(size_t budget) const {
    std::vector<int32_t> cand;
    for (int32_t i = 0; i < (int32_t) slots_.size(); ++i) {
        const auto & s = slots_[(size_t) i];
        if (s.state != slot_state::READY || s.refs || s.io_refs) continue;
        cand.push_back(i);
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
        return slots_[(size_t) a].last_use < slots_[(size_t) b].last_use;
    });
    if (cand.size() > budget) cand.resize(budget);
    return cand;
}

slot_info slot_table::get(int32_t slot) const {
    if (slot < 0 || slot >= (int32_t) slots_.size()) return {};
    return slots_[(size_t) slot];
}

int32_t slot_table::capacity() const {
    int32_t n = 0;
    for (const auto & s : slots_) if (s.state != slot_state::UNBACKED) ++n;
    return n;
}

int32_t slot_table::usable_slots() const {
    int32_t n = 0;
    for (const auto & s : slots_) {
        if (s.state == slot_state::EMPTY || s.state == slot_state::LOADING ||
            s.state == slot_state::READY) {
            ++n;
        }
    }
    return n;
}

int32_t slot_table::allocatable_slots() const {
    int32_t n = 0;
    for (const auto & s : slots_) {
        if (s.state != slot_state::EMPTY) continue;
        if (backing_quarantined(s.backing_id)) continue;
        if (release_state(s.backing_id) != backing_release_state::none) continue;
        ++n;
    }
    return n;
}

int32_t slot_table::stuck_evicting() const {
    int32_t n = 0;
    for (const auto & s : slots_) if (s.state == slot_state::EVICTING) ++n;
    return n;
}

int32_t slot_table::loading_with_io_refs() const {
    int32_t n = 0;
    for (const auto & s : slots_) {
        if (s.state == slot_state::LOADING && s.io_refs > 0) ++n;
    }
    return n;
}

std::string slot_table::validate() const {
    std::string err;
    const int32_t n = (int32_t) slots_.size();
    if (!slots_.empty() && table_id_ == 0) {
        set_error(err, "table_id is zero");
    }

    int32_t free_count = 0;
    int32_t cap_count = 0;
    int32_t ready_count = 0;
    int32_t evict_count = 0;
    for (int32_t i = 0; i < n; ++i) {
        const slot_info & s = slots_[(size_t) i];
        if (s.state == slot_state::UNBACKED) {
            if (s.expert != -1 || s.refs != 0 || s.io_refs != 0 || s.families != 0 ||
                s.backing_id != 0 || s.backing_offset != 0 || s.content_epoch != 0 ||
                s.last_use != 0) {
                set_error(err, "UNBACKED slot " + std::to_string(i) + " has residual fields");
            }
            continue;
        }
        ++cap_count;
        const auto bit = backings_.find(s.backing_id);
        if (bit == backings_.end()) {
            set_error(err, "slot " + std::to_string(i) + " references unknown backing " +
                             std::to_string(s.backing_id));
            continue;
        }
        if (s.backing_offset >= (uint32_t) bit->second.count ||
            bit->second.first + (int32_t) s.backing_offset != i) {
            set_error(err, "slot " + std::to_string(i) + " backing_offset mismatch");
        }
        switch (s.state) {
            case slot_state::EMPTY:
                ++free_count;
                if (s.expert != -1 || s.refs != 0 || s.io_refs != 0 ||
                    s.families != 0 || s.content_epoch != 0 || s.last_use != 0) {
                    set_error(err, "EMPTY slot " + std::to_string(i) + " has residual fields");
                }
                break;
            case slot_state::LOADING:
                if (s.expert < 0) set_error(err, "LOADING slot " + std::to_string(i) + " has no expert");
                if (s.refs != 0) set_error(err, "LOADING slot " + std::to_string(i) + " has refs");
                if (s.content_epoch == 0) set_error(err, "LOADING slot " + std::to_string(i) + " has epoch 0");
                if ((s.families & (uint8_t) ~(uint8_t) FAM_ALL) != 0) {
                    set_error(err, "LOADING slot " + std::to_string(i) + " has bad family bits");
                }
                break;
            case slot_state::READY:
                ++ready_count;
                if (s.expert < 0) set_error(err, "READY slot " + std::to_string(i) + " has no expert");
                if ((s.families & required_families_) != required_families_) {
                    set_error(err, "READY slot " + std::to_string(i) + " misses required families");
                }
                if ((s.families & (uint8_t) ~(uint8_t) FAM_ALL) != 0) {
                    set_error(err, "READY slot " + std::to_string(i) + " has bad family bits");
                }
                if (s.content_epoch == 0) set_error(err, "READY slot " + std::to_string(i) + " has epoch 0");
                break;
            case slot_state::EVICTING:
                ++evict_count;
                if (s.expert != -1 || s.families != 0 || s.refs != 0 || s.io_refs != 0) {
                    set_error(err, "EVICTING slot " + std::to_string(i) + " has residual fields");
                }
                if (s.content_epoch == 0) set_error(err, "EVICTING slot " + std::to_string(i) + " has epoch 0");
                break;
            case slot_state::UNBACKED:
                break;
        }
    }

    if (free_ != free_count) {
        set_error(err, "free_=" + std::to_string(free_) + " but EMPTY count=" + std::to_string(free_count));
    }
    if (capacity() != cap_count) {
        set_error(err, "capacity()=" + std::to_string(capacity()) + " but non-UNBACKED count=" +
                         std::to_string(cap_count));
    }
    if (stuck_evicting() != evict_count) {
        set_error(err, "stuck_evicting()=" + std::to_string(stuck_evicting()) +
                         " but EVICTING count=" + std::to_string(evict_count));
    }

    // Backing ranges: non-overlapping, fully covered, offsets consistent.
    std::vector<int32_t> cover((size_t) n, 0);
    int32_t backed = 0;
    for (const auto & kv : backings_) {
        const backing_info & b = kv.second;
        if (b.first < 0 || b.count <= 0 || b.count > n || b.first > n - b.count) {
            set_error(err, "backing " + std::to_string(kv.first) + " has invalid range");
            continue;
        }
        for (int32_t j = 0; j < b.count; ++j) {
            const int32_t slot = b.first + j;
            ++cover[(size_t) slot];
            ++backed;
            const slot_info & s = slots_[(size_t) slot];
            if (s.state == slot_state::UNBACKED) {
                set_error(err, "backing " + std::to_string(kv.first) + " covers UNBACKED slot " +
                                 std::to_string(slot));
            }
            if (s.backing_id != kv.first || s.backing_offset != (uint32_t) j) {
                set_error(err, "backing " + std::to_string(kv.first) + " slot " +
                                 std::to_string(slot) + " binding mismatch");
            }
            if (b.release_state != backing_release_state::none && s.state != slot_state::EMPTY) {
                set_error(err, "release-window backing " + std::to_string(kv.first) +
                                 " has non-EMPTY slot " + std::to_string(slot));
            }
        }
    }
    if (allocatable_slots() > usable_slots()) {
        set_error(err, "allocatable_slots > usable_slots");
    }
    for (int32_t i = 0; i < n; ++i) {
        if (cover[(size_t) i] > 1) {
            set_error(err, "slot " + std::to_string(i) + " covered by multiple backings");
        }
        const bool backed_slot = slots_[(size_t) i].state != slot_state::UNBACKED;
        if ((cover[(size_t) i] != 0) != backed_slot) {
            set_error(err, "slot " + std::to_string(i) + " backing coverage mismatch");
        }
    }
    if (backed != cap_count) {
        set_error(err, "backing slot sum=" + std::to_string(backed) +
                         " but non-UNBACKED count=" + std::to_string(cap_count));
    }

    // expert_to_slot_ is a bijection onto READY slots.
    int32_t mapped = 0;
    for (const auto & kv : expert_to_slot_) {
        const int32_t slot = kv.second;
        if (slot < 0 || slot >= n) {
            set_error(err, "expert " + std::to_string(kv.first) + " maps to invalid slot");
            continue;
        }
        const slot_info & s = slots_[(size_t) slot];
        if (s.state != slot_state::READY || s.expert != kv.first) {
            set_error(err, "expert " + std::to_string(kv.first) + " maps to non-READY slot");
        }
        ++mapped;
    }
    if (mapped != ready_count) {
        set_error(err, "expert_to_slot size=" + std::to_string(mapped) +
                         " but READY count=" + std::to_string(ready_count));
    }
    for (int32_t i = 0; i < n; ++i) {
        const slot_info & s = slots_[(size_t) i];
        if (s.state != slot_state::READY) continue;
        const auto it = expert_to_slot_.find(s.expert);
        if (it == expert_to_slot_.end() || it->second != i) {
            set_error(err, "READY slot " + std::to_string(i) + " is not in expert_to_slot");
        }
    }

    return err;
}

void slot_table::map_expert(int64_t expert, int32_t slot) {
    expert_to_slot_[expert] = slot;
}

void slot_table::unmap_expert(int64_t expert) {
    auto it = expert_to_slot_.find(expert);
    if (it != expert_to_slot_.end() && it->second >= 0 &&
        slots_[(size_t) it->second].expert == expert) {
        expert_to_slot_.erase(it);
    }
}

} // namespace llama_moe
