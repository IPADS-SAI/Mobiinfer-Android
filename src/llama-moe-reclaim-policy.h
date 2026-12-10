// Pure decision helpers for pool reclaim / prepare rollback. Kept backend-agnostic
// so host tests can cover failure branches without a Hexagon device.
#pragma once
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

// low  = MemAvailable 低于释放下沿（调用方统一判据已给出 free_one）
// high = 当前映射字节低于满额且 headroom 足够（判据已给出 grow_one）
inline pressure_gate pressure_time_gate(int64_t now_us, const pressure_gate_state & st,
                                        bool want_release, bool want_restore) {
    if (want_release) {
        return now_us >= st.next_release_us ? pressure_gate::release : pressure_gate::hold;
    }
    if (want_restore) {
        return now_us >= st.next_restore_us ? pressure_gate::restore : pressure_gate::hold;
    }
    return pressure_gate::hold;
}

// 成功执行一次操作后推进时钟：释放只推 next_release，恢复只推 next_restore。
inline void pressure_note_release(pressure_gate_state & st, int64_t now_us, int64_t cooldown_us) {
    st.next_release_us = now_us + (cooldown_us > 0 ? cooldown_us : 0);
}

inline void pressure_note_restore(pressure_gate_state & st, int64_t now_us, int64_t gap_us) {
    st.next_restore_us = now_us + (gap_us > 0 ? gap_us : 0);
}

} // namespace llama_moe
