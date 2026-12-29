// Pure decision helpers for pool reclaim / prepare rollback. Kept backend-agnostic
// so host tests can cover failure branches without a Hexagon device.
#pragma once
#include <cstddef>
#include <cstdint>

namespace llama_moe {

enum class trim_action {
    skip_disabled,
    skip_no_free,
    skip_decode_active,
    quarantine,   // unmap 未确认：保留 buffer，不报 reclaim
    unmap_only,   // 诊断：DSP unmap 成功，host buffer 保留
    free_buffer,  // 正常 trim：确认 unmap 后可 free
};

inline trim_action classify_trim(bool trim_enabled, bool free_available,
                                 bool decode_active, bool unmap_ok, bool unmap_only) {
    if (!trim_enabled) return trim_action::skip_disabled;
    if (decode_active) return trim_action::skip_decode_active;
    if (!free_available) return trim_action::skip_no_free;
    if (!unmap_ok) return trim_action::quarantine;
    if (unmap_only) return trim_action::unmap_only;
    return trim_action::free_buffer;
}

enum class prepare_action {
    keep,        // prepare 成功：正常发布
    free_buffer, // prepare 失败但 unmap 已确认：可以 free
    quarantine,  // unmap 未确认：保留 buffer/ctx，避免 UAF
};

inline prepare_action classify_prepare(bool prepare_ok, bool unmap_ok) {
    if (prepare_ok) return prepare_action::keep;
    return unmap_ok ? prepare_action::free_buffer : prepare_action::quarantine;
}

// ── 压力控制器的时间门（release / restore 各自截止时间）──────────────────────
// 曾经的压力路径把"释放"也用 pressure_next_release_us 放行，而释放成功后只更新
// pressure_next_restore_us：连续的低水位回调会在同一 cooldown 内反复释放；增长分支
// 读的也是 release 时钟，刚收缩完就能绕过已经设置的恢复等待期。这里把两种操作
// 分别按各自的截止时间放行，冷却中直接 hold。
enum class pressure_gate {
    hold,     // 冷却中 / 时钟回拨：本轮不做任何映射变更
    release,  // 低水位，允许释放一个 chunk
    restore,  // 高水位，允许恢复一个 chunk
};

struct pressure_gate_state {
    int64_t next_release_us = 0;   // 下一次允许释放的时间
    int64_t next_restore_us = 0;   // 下一次允许恢复的时间
};

// Explicit urgent zero-cooldown reclaim (e.g. pre-allocation before lazy
// mmproj load) bypasses a stale release cooldown left behind by a routine poll.
inline bool pressure_should_bypass_release_cooldown(int32_t cooldown_ms, int32_t need_mb) {
    return cooldown_ms == 0 && need_mb > 0;
}

// low  = MemAvailable 低于释放下沿（调用方统一判据已给出 free_one）
// high = 当前映射字节低于满额且 headroom 足够（判据已给出 grow_one）
inline pressure_gate pressure_time_gate(int64_t now_us, const pressure_gate_state & st,
                                        bool want_release, bool want_restore,
                                        bool bypass_release_cooldown = false) {
    if (want_release) {
        return (bypass_release_cooldown || now_us >= st.next_release_us)
                ? pressure_gate::release : pressure_gate::hold;
    }
    if (want_restore) {
        return now_us >= st.next_restore_us ? pressure_gate::restore : pressure_gate::hold;
    }
    return pressure_gate::hold;
}

// 成功执行一次操作后推进时钟：释放只推 next_release，恢复只推 next_restore。
// 不把已有更晚的截止时间往回拨（例如紧急 cooldown_ms=0 绕过释放冷却时，
// 保持原有更晚的常规释放/恢复截止时间不变）。
inline void pressure_note_release(pressure_gate_state & st, int64_t now_us, int64_t cooldown_us) {
    const int64_t next = now_us + (cooldown_us > 0 ? cooldown_us : 0);
    if (next > st.next_release_us) {
        st.next_release_us = next;
    }
}

inline void pressure_note_restore(pressure_gate_state & st, int64_t now_us, int64_t gap_us) {
    const int64_t next = now_us + (gap_us > 0 ? gap_us : 0);
    if (next > st.next_restore_us) {
        st.next_restore_us = next;
    }
}

// ── Non-paging memory pressure policy (Issue #28 B10) ─────────────────────
// Consolidates watermark evaluation, release/restore cooldowns, restore settle
// hysteresis, and idle fallback-pool trim checks for the !chunk_paging path.
enum class non_paging_action {
    hold,
    release,
    restore,
};

struct non_paging_pressure_input {
    int64_t now_us = 0;
    long avail_mb = 0;
    int32_t low_mb = 0;
    int32_t high_mb = 0;
    int32_t need_mb = 0;
    int32_t restore_delay_ms = 0;
    int32_t restore_step_mb = 0;
    size_t current_bytes = 0;
    size_t full_bytes = 0;
    bool bypass_release_cooldown = false;
};

struct non_paging_pressure_state {
    pressure_gate_state gate;
    int64_t high_since_us = 0;
};

struct non_paging_decision {
    non_paging_action action = non_paging_action::hold;
    size_t target_bytes = 0;
};

inline non_paging_decision decide_non_paging_pressure(
        const non_paging_pressure_input & in,
        non_paging_pressure_state & st) {
    const bool want_release = in.avail_mb < in.low_mb;
    const bool want_restore = !want_release && in.current_bytes < in.full_bytes &&
            in.avail_mb - in.need_mb >= in.high_mb;
    const auto g = pressure_time_gate(in.now_us, st.gate, want_release, want_restore,
            in.bypass_release_cooldown);
    if (g == pressure_gate::release) {
        st.high_since_us = 0;
        return { non_paging_action::release, (size_t) (in.low_mb - in.avail_mb) << 20 };
    }
    // An interrupted high interval cannot satisfy the restore delay. Leave
    // both cooldown deadlines and any in-progress cooldown untouched.
    if (!want_restore && in.now_us >= st.gate.next_restore_us) {
        st.high_since_us = 0;
    }
    if (g == pressure_gate::restore) {
        bool settle = true;
        if (in.restore_delay_ms > 0) {
            if (st.high_since_us == 0) {
                st.high_since_us = in.now_us;
            }
            settle = in.now_us - st.high_since_us >= (int64_t) in.restore_delay_ms * 1000;
        }
        if (settle) {
            const size_t target = in.restore_step_mb > 0 ? ((size_t) in.restore_step_mb << 20) : 0;
            return { non_paging_action::restore, target };
        }
    }
    return { non_paging_action::hold, 0 };
}

inline void note_non_paging_release_result(
        non_paging_pressure_state & st,
        int64_t now_us,
        int64_t cooldown_us,
        size_t freed_bytes) {
    pressure_note_release(st.gate, now_us, cooldown_us);
    if (freed_bytes > 0) {
        pressure_note_restore(st.gate, now_us, cooldown_us);
    }
}

inline void note_non_paging_restore_result(
        non_paging_pressure_state & st,
        int64_t now_us,
        size_t target_bytes,
        int32_t restore_gap_ms,
        int32_t cooldown_ms,
        size_t alloc_bytes) {
    if (alloc_bytes == 0) {
        return;
    }
    st.high_since_us = 0;
    const int64_t gap_us = (target_bytes > 0 ? (int64_t) restore_gap_ms
                                             : (int64_t) cooldown_ms) * 1000;
    pressure_note_restore(st.gate, now_us, gap_us);
    pressure_note_release(st.gate, now_us, gap_us);
}

inline bool should_trim_idle_fallback_pool(
        int32_t pool_base_depth,
        size_t pool_size,
        long avail_mb,
        int32_t low_mb,
        int32_t pool_trim_mb,
        int64_t now_us,
        int64_t next_trim_us) {
    return pool_base_depth >= 0 &&
            (int32_t) pool_size > pool_base_depth &&
            avail_mb >= (long) low_mb + (long) pool_trim_mb &&
            now_us >= next_trim_us;
}

} // namespace llama_moe
