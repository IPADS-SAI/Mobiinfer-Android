// Host test: reclaim/prepare decision branches (unmap failure, decode active, ...)
#include "../src/llama-moe-reclaim-policy.h"
#include <cstdio>

using namespace llama_moe;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

int main() {
    CHECK(classify_trim(false, true, false, true, false) == trim_action::skip_disabled);
    CHECK(classify_trim(true, false, false, true, false) == trim_action::skip_no_free);
    CHECK(classify_trim(true, true, true, true, false) == trim_action::skip_decode_active);
    CHECK(classify_trim(true, true, false, false, false) == trim_action::quarantine);
    CHECK(classify_trim(true, true, false, true, true) == trim_action::unmap_only);
    CHECK(classify_trim(true, true, false, true, false) == trim_action::free_buffer);

    CHECK(classify_prepare(true, true) == prepare_action::keep);
    CHECK(classify_prepare(false, true) == prepare_action::free_buffer);
    CHECK(classify_prepare(false, false) == prepare_action::quarantine);

    // ── 压力控制器时间门（P1）：0 和 1 ms 连续低水位只释放一次；2 ms 的高水位
    //    不能绕过释放时设置的恢复等待期。
    {
        pressure_gate_state st;
        const int64_t cooldown_us = 5000 * 1000;   // 5 s
        // t=0：低水位 → 释放，之后 5 s 内都 hold
        CHECK(pressure_time_gate(0, st, true, false) == pressure_gate::release);
        pressure_note_release(st, 0, cooldown_us);
        CHECK(pressure_time_gate(1000, st, true, false) == pressure_gate::hold);
        CHECK(pressure_time_gate(2000, st, true, false) == pressure_gate::hold);
        // 释放成功后立即可恢复（恢复有自己的等待期，尚未设置）
        CHECK(pressure_time_gate(1000, st, false, true) == pressure_gate::restore);
        pressure_note_restore(st, 1000, 5000 * 1000);
        // 刚恢复完：高水位也不能马上再恢复；低水位也不能绕过恢复期
        CHECK(pressure_time_gate(2000, st, false, true) == pressure_gate::hold);
        CHECK(pressure_time_gate(2000, st, true, false) == pressure_gate::hold);
        // 冷却结束
        CHECK(pressure_time_gate(cooldown_us, st, true, false) == pressure_gate::release);
        CHECK(pressure_time_gate(1000 + cooldown_us, st, false, true) == pressure_gate::restore);
        // 时钟回拨 / 负 cooldown 不改变已有截止时间
        pressure_gate_state z;
        pressure_note_release(z, 5000, -1);
        CHECK(z.next_release_us == 5000);
        CHECK(pressure_time_gate(4999, z, true, false) == pressure_gate::hold);
        // 两者都不请求 → hold
        CHECK(pressure_time_gate(1ll << 60, z, false, false) == pressure_gate::hold);
    }

    // ── 非 paging 路径（release_window_slabs / k8_release_one）的同一时间门：
    //    旧代码低水位只用 release 时钟放行、释放成功却只推 restore 时钟。
    //    这里复刻 pressure_step 的驱动顺序：t=0 低水位释放一次，t=1ms 低水位
    //    必须 hold（不能在同一 cooldown 内再释放），t=2ms 高水位也必须 hold
    //    （释放时已经设了恢复等待期）。
    {
        auto drive = [](int64_t now_us, bool low, llama_moe::pressure_gate_state & st,
                        int64_t cooldown_us, int64_t restore_gap_us) {
            const bool want_release = low;
            const bool want_restore = !low;
            const auto g = llama_moe::pressure_time_gate(now_us, st, want_release, want_restore);
            if (g == llama_moe::pressure_gate::release) {
                llama_moe::pressure_note_release(st, now_us, cooldown_us);
                llama_moe::pressure_note_restore(st, now_us, cooldown_us);
            } else if (g == llama_moe::pressure_gate::restore) {
                // P1: restore must also protect the freshly restored window from an
                // immediate release; the old code only advanced next_restore_us.
                llama_moe::pressure_note_restore(st, now_us, restore_gap_us);
                llama_moe::pressure_note_release(st, now_us, restore_gap_us);
            }
            return g;
        };
        const int64_t cooldown_us = 5000 * 1000;   // 5 s
        const int64_t restore_gap_us = 7000 * 1000; // deliberately different from cooldown
        llama_moe::pressure_gate_state st;
        CHECK(drive(0,/*low=*/true, st, cooldown_us, restore_gap_us) == llama_moe::pressure_gate::release);
        CHECK(st.next_release_us == cooldown_us);
        CHECK(st.next_restore_us == cooldown_us);       // 释放也设了恢复等待期
        CHECK(drive(1000, true, st, cooldown_us, restore_gap_us) == llama_moe::pressure_gate::hold);
        CHECK(drive(2000, false, st, cooldown_us, restore_gap_us) == llama_moe::pressure_gate::hold);
        CHECK(st.next_restore_us == cooldown_us);       // hold 不改时钟
        CHECK(drive(cooldown_us, false, st, cooldown_us, restore_gap_us) == llama_moe::pressure_gate::restore);
        CHECK(st.next_release_us == cooldown_us + restore_gap_us);
        CHECK(st.next_restore_us == cooldown_us + restore_gap_us);
        // restore 成功后 1 ms 再次低水位：必须 hold，不能在同一 gap 内释放。
        CHECK(drive(cooldown_us + 1000, true, st, cooldown_us, restore_gap_us) == llama_moe::pressure_gate::hold);
        CHECK(drive(cooldown_us + 1000, false, st, cooldown_us, restore_gap_us) == llama_moe::pressure_gate::hold);
        CHECK(drive(cooldown_us + restore_gap_us, true, st, cooldown_us, restore_gap_us) == llama_moe::pressure_gate::release);
    }

    std::printf("MOE-RECLAIM-POLICY %s (%d failure(s))\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
