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

    // ── Non-paging pressure controller (Issue #28 B10): release, empty-release cooldown,
    //    restore settle hysteresis, post-restore gap protection, and idle pool trim.
    {
        non_paging_pressure_state pst;
        non_paging_pressure_input in;
        in.low_mb = 1200;
        in.high_mb = 2000;
        in.need_mb = 200;
        in.restore_delay_ms = 3000;
        in.restore_step_mb = 256;
        in.current_bytes = 4ull << 30;
        in.full_bytes = 4ull << 30;
        const int64_t cooldown_us = 5000 * 1000;

        // Low memory -> release target = (low_mb - avail_mb) MiB.
        in.now_us = 10'000'000;
        in.avail_mb = 900;
        auto d = decide_non_paging_pressure(in, pst);
        CHECK(d.action == non_paging_action::release);
        CHECK(d.target_bytes == (300ull << 20));
        // Empty release pushes release cooldown only, leaving restore untouched.
        note_non_paging_release_result(pst, in.now_us, cooldown_us, /*freed=*/0);
        CHECK(pst.gate.next_release_us == in.now_us + cooldown_us);
        CHECK(pst.gate.next_restore_us == 0);
        // Immediate retry during cooldown -> hold.
        in.now_us += 1000;
        CHECK(decide_non_paging_pressure(in, pst).action == non_paging_action::hold);

        // After cooldown, successful release pushes BOTH release and restore clocks.
        in.now_us = 15'000'000;
        d = decide_non_paging_pressure(in, pst);
        CHECK(d.action == non_paging_action::release);
        note_non_paging_release_result(pst, in.now_us, cooldown_us, /*freed=*/256ull << 20);
        in.current_bytes -= (256ull << 20);
        CHECK(pst.gate.next_release_us == in.now_us + cooldown_us);
        CHECK(pst.gate.next_restore_us == in.now_us + cooldown_us);

        // Memory recovers above high+need (2200 MB), but still inside release-induced restore cooldown.
        in.avail_mb = 2400;
        in.now_us = 18'000'000;
        CHECK(decide_non_paging_pressure(in, pst).action == non_paging_action::hold);

        // Restore cooldown elapsed, now restore_delay_ms (3s) hysteresis begins.
        in.now_us = 20'000'000;
        CHECK(decide_non_paging_pressure(in, pst).action == non_paging_action::hold);
        CHECK(pst.high_since_us == 20'000'000);
        in.now_us = 22'999'999;
        CHECK(decide_non_paging_pressure(in, pst).action == non_paging_action::hold);

        // Settle delay met -> restore fires with restore_step_mb target.
        in.now_us = 23'000'000;
        d = decide_non_paging_pressure(in, pst);
        CHECK(d.action == non_paging_action::restore);
        CHECK(d.target_bytes == (256ull << 20));
        // Failed restore (alloc == 0) leaves high_since_us and both gate clocks untouched.
        const auto saved_gate = pst.gate;
        note_non_paging_restore_result(pst, in.now_us, d.target_bytes,
                                       /*restore_gap_ms=*/7000, /*cooldown_ms=*/5000, /*alloc=*/0);
        CHECK(pst.high_since_us == 20'000'000);
        CHECK(pst.gate.next_restore_us == saved_gate.next_restore_us);
        CHECK(pst.gate.next_release_us == saved_gate.next_release_us);
        // Successful restore resets high_since_us and advances both clocks by restore_gap_ms.
        note_non_paging_restore_result(pst, in.now_us, d.target_bytes,
                                       /*restore_gap_ms=*/7000, /*cooldown_ms=*/5000, /*alloc=*/256ull << 20);
        CHECK(pst.high_since_us == 0);
        CHECK(pst.gate.next_restore_us == 23'000'000 + 7'000'000);
        CHECK(pst.gate.next_release_us == 23'000'000 + 7'000'000);
        // Immediate low-memory dip during restore_gap -> hold (no thrash, high_since_us untouched).
        pst.high_since_us = 12345;
        in.avail_mb = 900;
        in.now_us = 25'000'000;
        CHECK(decide_non_paging_pressure(in, pst).action == non_paging_action::hold);
        CHECK(pst.high_since_us == 12345);
        // Full restore (target_bytes == 0, i.e. restore_step_mb == 0) uses cooldown_ms, not restore_gap_ms.
        non_paging_pressure_state pst2;
        pst2.high_since_us = 40'000'000;
        note_non_paging_restore_result(pst2, 45'000'000, /*target_bytes=*/0,
                                       /*restore_gap_ms=*/7000, /*cooldown_ms=*/5000, /*alloc=*/512ull << 20);
        CHECK(pst2.high_since_us == 0);
        CHECK(pst2.gate.next_restore_us == 45'000'000 + 5'000'000);
        CHECK(pst2.gate.next_release_us == 45'000'000 + 5'000'000);

        // Separate high samples must not count as a continuous high interval.
        non_paging_pressure_state interrupted;
        in.now_us = 50'000'000;
        in.avail_mb = in.high_mb + in.need_mb;
        CHECK(decide_non_paging_pressure(in, interrupted).action == non_paging_action::hold);
        in.now_us += 1'000'000;
        --in.avail_mb;
        CHECK(decide_non_paging_pressure(in, interrupted).action == non_paging_action::hold);
        CHECK(interrupted.high_since_us == 0);
        in.now_us += 2'000'000;
        ++in.avail_mb;
        CHECK(decide_non_paging_pressure(in, interrupted).action == non_paging_action::hold);
        CHECK(interrupted.high_since_us == in.now_us);
        in.now_us += 2'999'999;
        CHECK(decide_non_paging_pressure(in, interrupted).action == non_paging_action::hold);
        ++in.now_us;
        CHECK(decide_non_paging_pressure(in, interrupted).action == non_paging_action::restore);

        // Idle fallback pool trim predicate checks base depth, headroom, and trim cooldown.
        CHECK(!should_trim_idle_fallback_pool(/*base=*/-1, /*size=*/2, 2000, 1200, 300, 100, 0));
        CHECK(!should_trim_idle_fallback_pool(/*base=*/2,  /*size=*/2, 2000, 1200, 300, 100, 0));
        CHECK(!should_trim_idle_fallback_pool(/*base=*/1,  /*size=*/3, 1499, 1200, 300, 100, 0));
        CHECK(!should_trim_idle_fallback_pool(/*base=*/1,  /*size=*/3, 1500, 1200, 300,  99, 100));
        CHECK( should_trim_idle_fallback_pool(/*base=*/1,  /*size=*/3, 1500, 1200, 300, 100, 100));
    }

    // ── Urgent zero-cooldown reclaim (cooldown_ms == 0 && need_mb > 0) bypasses an
    //    active release cooldown without bypassing restore cooldown or rewinding later deadlines.
    {
        CHECK( pressure_should_bypass_release_cooldown(/*cooldown_ms=*/0,   /*need_mb=*/980));
        CHECK( pressure_should_bypass_release_cooldown(/*cooldown_ms=*/0,   /*need_mb=*/1));
        CHECK(!pressure_should_bypass_release_cooldown(/*cooldown_ms=*/0,   /*need_mb=*/0));
        CHECK(!pressure_should_bypass_release_cooldown(/*cooldown_ms=*/0,   /*need_mb=*/-10));
        CHECK(!pressure_should_bypass_release_cooldown(/*cooldown_ms=*/500, /*need_mb=*/980));
        CHECK(!pressure_should_bypass_release_cooldown(/*cooldown_ms=*/1,   /*need_mb=*/1));

        pressure_gate_state st;
        const int64_t cooldown_us = 5000 * 1000;
        pressure_note_release(st, 1000, cooldown_us);
        pressure_note_restore(st, 1000, cooldown_us);
        // Active release cooldown blocks routine polls, but urgent bypass allows release.
        CHECK(pressure_time_gate(2000, st, true, false, false) == pressure_gate::hold);
        CHECK(pressure_time_gate(2000, st, true, false, true)  == pressure_gate::release);
        // Urgent release-cooldown bypass must NEVER bypass restore cooldown.
        CHECK(pressure_time_gate(2000, st, false, true, true)  == pressure_gate::hold);
        // Recording an urgent zero-cooldown release must not rewind existing later deadlines.
        pressure_note_release(st, 2000, 0);
        pressure_note_restore(st, 2000, 0);
        CHECK(st.next_release_us == 1000 + cooldown_us);
        CHECK(st.next_restore_us == 1000 + cooldown_us);

        // Non-paging path obeys the same urgent release-cooldown bypass.
        non_paging_pressure_state pst;
        pst.gate.next_release_us = 15'000'000;
        pst.gate.next_restore_us = 15'000'000;
        pst.high_since_us = 9'000'000;
        non_paging_pressure_input in;
        in.now_us = 11'000'000;
        in.avail_mb = 1272;
        in.low_mb = 1876;
        in.high_mb = 2388;
        in.need_mb = 980;
        in.current_bytes = 4ull << 30;
        in.full_bytes = 4ull << 30;
        in.bypass_release_cooldown = false;
        CHECK(decide_non_paging_pressure(in, pst).action == non_paging_action::hold);
        in.bypass_release_cooldown = true;
        const auto d = decide_non_paging_pressure(in, pst);
        CHECK(d.action == non_paging_action::release);
        CHECK(d.target_bytes == ((size_t) (1876 - 1272) << 20));
        CHECK(pst.high_since_us == 0);
        note_non_paging_release_result(pst, in.now_us, /*cooldown_us=*/0, /*freed=*/d.target_bytes);
        CHECK(pst.gate.next_release_us == 15'000'000);
        CHECK(pst.gate.next_restore_us == 15'000'000);
    }

    std::printf("MOE-RECLAIM-POLICY %s (%d failure(s))\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
