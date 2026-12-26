// Host regression tests for Hexagon profiling RPC failure, PMU mode gating,
// unknown profiler mode rejection, and response-sync dbuf flag contracts.

#include "htp-ops.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            ++g_pass;                                                          \
        } else {                                                               \
            ++g_fail;                                                          \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);        \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
        }                                                                      \
    } while (0)

constexpr uint32_t kSyncFlags = 0x3u; // mock FLUSH_SENDER | INVALIDATE_RECIPIENT

// Simulates the host op_queue ring-buffer slot + per-session profiler_mode
// contract across RPC failure and batch error statuses.
struct MockSession {
    uint32_t                 profiler_mode = HTP_PROF_DISABLED;
    std::vector<int>         op_cache_slot;
    int                      consumed_descs = 0;
    bool                     disable_rpc_called = false;

    void start_profiler(uint32_t req_mode, int rpc_err) {
        const uint32_t sanitized = htp_prof_sanitize_mode(req_mode);
        if (sanitized != HTP_PROF_DISABLED) {
            profiler_mode = htp_prof_session_mode_after_rpc(sanitized, rpc_err);
        } else {
            profiler_mode = HTP_PROF_DISABLED;
        }
    }

    void push(uint32_t n_ops) {
        if (htp_prof_mode_is_active(profiler_mode)) {
            op_cache_slot.assign(n_ops, 1);
        } else {
            op_cache_slot.clear();
        }
    }

    void pop(uint32_t rsp_status, uint32_t n_ops, const std::vector<htp_prof_desc> & dbuf_pds) {
        if (htp_prof_should_consume_response(profiler_mode, rsp_status, n_ops) &&
            n_ops <= op_cache_slot.size() && n_ops <= dbuf_pds.size()) {
            for (uint32_t i = 0; i < n_ops; ++i) {
                if (dbuf_pds[i].opcode != 0u || dbuf_pds[i].usecs != 0u) {
                    ++consumed_descs;
                }
            }
        }
        // Cleanup of cached opnodes must always stay intact.
        op_cache_slot.clear();
    }

    void release() {
        if (htp_prof_mode_is_active(profiler_mode)) {
            disable_rpc_called = true;
            profiler_mode = HTP_PROF_DISABLED;
        }
    }
};

void test_rpc_failure_never_consumes_stale_descriptors() {
    // Seed a reused ring-buffer slot with 108 stale descriptors from an earlier
    // request (mirrors maintainer fault-injection reproducer).
    constexpr uint32_t kStaleOps = 108;
    std::vector<htp_prof_desc> stale_pds(kStaleOps);
    for (uint32_t i = 0; i < kStaleOps; ++i) {
        stale_pds[i].opcode       = HTP_OP_MUL_MAT;
        stale_pds[i].usecs        = 100u + i;
        stale_pds[i].cycles_start = 1000u + i;
        stale_pds[i].cycles_stop  = 2000u + i;
        for (int j = 0; j < HTP_PROF_PMU_NCNT; ++j) {
            stale_pds[i].pmu[j] = 0xBAD00000u | i;
        }
    }

    // Sibling session 0 succeeds while session 1 hits an RPC failure.
    for (uint32_t mode : { (uint32_t) HTP_PROF_BASIC, (uint32_t) HTP_PROF_PMU, (uint32_t) HTP_PROF_TRACE }) {
        MockSession s_ok;
        MockSession s_fail;
        s_ok.start_profiler(mode, /*rpc_err=*/0);
        s_fail.start_profiler(mode, /*rpc_err=*/-1);

        CHECK(s_ok.profiler_mode == mode, "healthy session retains mode %u", mode);
        CHECK(s_fail.profiler_mode == HTP_PROF_DISABLED,
              "failed profiler RPC forces session profiler_mode=DISABLED (mode=%u)", mode);

        s_ok.push(kStaleOps);
        s_fail.push(kStaleOps);
        CHECK(s_fail.op_cache_slot.empty(), "failed RPC session does not populate op_cache");

        // Even if dbuf still contains 108 stale descriptors and write_dbuf.flags=0,
        // the failed session must read 0 profiling entries.
        s_fail.pop(HTP_STATUS_OK, kStaleOps, stale_pds);
        CHECK(s_fail.consumed_descs == 0,
              "failed RPC session must consume 0 stale descriptors (got %d, mode=%u)",
              s_fail.consumed_descs, mode);

        // Healthy session on batch error must also skip consuming entries while
        // still cleaning up op_cache_slot.
        s_ok.pop(HTP_STATUS_INTERNAL_ERR, kStaleOps, stale_pds);
        CHECK(s_ok.consumed_descs == 0, "error rsp.status consumes 0 descriptors (mode=%u)", mode);
        CHECK(s_ok.op_cache_slot.empty(), "error rsp.status keeps op_cache cleanup intact (mode=%u)", mode);

        // Healthy session on OK consumes all 108 entries and keeps release cleanup intact.
        s_ok.push(kStaleOps);
        s_ok.pop(HTP_STATUS_OK, kStaleOps, stale_pds);
        CHECK(s_ok.consumed_descs == (int) kStaleOps,
              "healthy OK batch consumes %u descriptors (got %d, mode=%u)",
              kStaleOps, s_ok.consumed_descs, mode);
        CHECK(s_ok.op_cache_slot.empty(), "healthy OK pop clears op_cache (mode=%u)", mode);

        s_ok.release();
        s_fail.release();
        CHECK(s_ok.disable_rpc_called && s_ok.profiler_mode == HTP_PROF_DISABLED,
              "healthy sibling keeps teardown disable RPC intact (mode=%u)", mode);
        CHECK(!s_fail.disable_rpc_called,
              "failed session skips redundant disable RPC (mode=%u)", mode);
    }

    // HTP_STATUS_MOE_MISS is recoverable (tail zeroed on DSP) and remains consumable
    // when profiling is active, but NOT when disabled.
    CHECK(htp_prof_should_consume_response(HTP_PROF_BASIC, HTP_STATUS_MOE_MISS, 4) == 1,
          "active profiling allows HTP_STATUS_MOE_MISS consumption");
    CHECK(htp_prof_should_consume_response(HTP_PROF_DISABLED, HTP_STATUS_MOE_MISS, 4) == 0,
          "disabled profiling blocks HTP_STATUS_MOE_MISS consumption");
    CHECK(htp_prof_should_consume_response(HTP_PROF_BASIC, HTP_STATUS_INVAL_PARAMS, 4) == 0,
          "INVAL_PARAMS blocks profiling consumption");
}

void test_basic_and_trace_never_copy_pmu_counters() {
    uint32_t poison_pmu[HTP_PROF_PMU_NCNT];
    for (int j = 0; j < HTP_PROF_PMU_NCNT; ++j) {
        poison_pmu[j] = 0xCAFE0000u | (uint32_t) j;
    }

    // Basic and Trace do not collect PMU fields: dst.pmu must be zeroed even if
    // dst previously held stale bytes and caller passes a non-null PMU buffer.
    for (uint32_t mode : { (uint32_t) HTP_PROF_BASIC, (uint32_t) HTP_PROF_TRACE }) {
        CHECK(htp_prof_mode_has_pmu(mode) == 0, "mode %u must not report PMU support", mode);

        htp_prof_desc dst;
        std::memset(&dst, 0xA5, sizeof(dst));
        const int wrote = htp_prof_write_desc(
            mode, &dst, HTP_OP_MUL_MAT, 42u, 1000u, 2500u, poison_pmu);
        CHECK(wrote == 1, "mode %u writes timing descriptor", mode);
        CHECK(dst.opcode == HTP_OP_MUL_MAT && dst.usecs == 42u &&
              dst.cycles_start == 1000u && dst.cycles_stop == 2500u,
              "mode %u preserves timing fields", mode);
        bool all_zero = true;
        for (int j = 0; j < HTP_PROF_PMU_NCNT; ++j) {
            if (dst.pmu[j] != 0u) {
                all_zero = false;
            }
        }
        CHECK(all_zero, "mode %u must zero-fill pmu[] instead of copying uninitialized counters", mode);
        CHECK(htp_prof_response_dbuf_flags(mode, kSyncFlags) == kSyncFlags,
              "mode %u keeps response dbuf cache sync enabled", mode);
    }

    // PMU mode copies all 8 counters verbatim.
    {
        CHECK(htp_prof_mode_has_pmu(HTP_PROF_PMU) == 1, "PMU mode reports PMU support");
        htp_prof_desc dst;
        std::memset(&dst, 0x5A, sizeof(dst));
        const int wrote = htp_prof_write_desc(
            HTP_PROF_PMU, &dst, HTP_OP_ADD, 17u, 500u, 900u, poison_pmu);
        CHECK(wrote == 1, "PMU mode writes descriptor");
        bool all_match = true;
        for (int j = 0; j < HTP_PROF_PMU_NCNT; ++j) {
            if (dst.pmu[j] != poison_pmu[j]) {
                all_match = false;
            }
        }
        CHECK(all_match, "PMU mode copies all 8 PMU counters");
        CHECK(htp_prof_response_dbuf_flags(HTP_PROF_PMU, kSyncFlags) == kSyncFlags,
              "PMU mode keeps response dbuf cache sync enabled");
    }
}

void test_disabled_and_unknown_modes_fail_closed() {
    CHECK(htp_prof_mode_is_valid(HTP_PROF_DISABLED) == 1, "DISABLED is valid");
    CHECK(htp_prof_mode_is_active(HTP_PROF_DISABLED) == 0, "DISABLED is inactive");
    CHECK(htp_prof_response_dbuf_flags(HTP_PROF_DISABLED, kSyncFlags) == 0u,
          "DISABLED skips response dbuf cache sync");

    const uint32_t unknown_modes[] = { 4u, 5u, 99u, 0x7FFFFFFFu, 0xFFFFFFFFu };
    for (uint32_t bad : unknown_modes) {
        CHECK(htp_prof_mode_is_valid(bad) == 0, "unknown mode %u rejected by is_valid", bad);
        CHECK(htp_prof_mode_is_active(bad) == 0, "unknown mode %u rejected by is_active", bad);
        CHECK(htp_prof_sanitize_mode(bad) == HTP_PROF_DISABLED,
              "unknown mode %u sanitized to DISABLED", bad);
        CHECK(htp_prof_session_mode_after_rpc(bad, 0) == HTP_PROF_DISABLED,
              "unknown mode %u stays DISABLED even if rpc_err==0", bad);
        CHECK(htp_prof_should_consume_response(bad, HTP_STATUS_OK, 108) == 0,
              "unknown mode %u cannot consume profiling descriptors", bad);
        CHECK(htp_prof_response_dbuf_flags(bad, kSyncFlags) == 0u,
              "unknown mode %u skips response dbuf cache sync", bad);

        htp_prof_desc dst;
        std::memset(&dst, 0xCC, sizeof(dst));
        htp_prof_desc before = dst;
        const int wrote = htp_prof_write_desc(bad, &dst, HTP_OP_MUL_MAT, 1u, 2u, 3u, nullptr);
        CHECK(wrote == 0 && std::memcmp(&dst, &before, sizeof(dst)) == 0,
              "unknown mode %u does not write uninitialized profiling data", bad);
    }
}

} // namespace

int main() {
    test_rpc_failure_never_consumes_stale_descriptors();
    test_basic_and_trace_never_copy_pmu_counters();
    test_disabled_and_unknown_modes_fail_closed();

    std::printf("test-htp-prof-contract: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
