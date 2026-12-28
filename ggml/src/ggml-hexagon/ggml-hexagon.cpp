#define _USE_MATH_DEFINES

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <iomanip>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#       define NOMINMAX
#    endif
#    include <windows.h>
#    include <sal.h>
#endif

#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-hexagon-internal.h"
#include "ggml-hexagon-skel.h"

// Single-point immutable-at-init Hexagon backend configuration (populated in ggml_hexagon_init).
ggml_hexagon_config g_hexagon_config;

// ---- P0 profiling & P1a mmap/batch counters (opt-in via LLAMA_MOE_RESIZE_PROFILE) ----
bool hex_p0_profile() {
    static const bool on = [] {
        return g_hexagon_config.moe_resize_profile ||
               ggml_hexagon_cfg_resolve_bool_flag("LLAMA_MOE_RESIZE_PROFILE", false);
    }();
    return on;
}

int64_t hex_p0_now_ns() {
#ifdef _WIN32
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000LL + ts.tv_nsec;
#endif
}

void hex_p0_log(const char * fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[moe-p0-htp] %s\n", buf);
    fflush(stderr);
}

std::atomic<uint64_t> g_p1a_live_mapped{0};
std::atomic<uint64_t> g_p1a_peak_mapped{0};
std::atomic<uint64_t> g_p1a_live_rpcmem{0};
std::atomic<uint64_t> g_p1a_flushes{0};
std::atomic<uint64_t> g_p1a_fit_flush{0};
std::atomic<uint64_t> g_p1a_fit_empty_fail{0};
std::atomic<uint64_t> g_p1a_batches{0};
std::atomic<uint64_t> g_p1a_batch_ops{0};
std::atomic<uint64_t> g_p1a_max_batch_ops{0};
std::atomic<uint64_t> g_p1a_noop_flushes{0};
std::atomic<uint64_t> g_p1a_max_batch_bufs{0};
std::atomic<uint64_t> g_p1a_max_batch_tens{0};
std::atomic<uint64_t> g_p1a_fit_ops{0};
std::atomic<uint64_t> g_p1a_fit_bufs{0};
std::atomic<uint64_t> g_p1a_fit_tens{0};
std::atomic<uint64_t> g_p1a_fit_vmem{0};

void p1a_note_map(int delta) {
    const uint64_t cur = delta > 0 ? g_p1a_live_mapped.fetch_add(1) + 1
                                   : (g_p1a_live_mapped.load() > 0 ? g_p1a_live_mapped.fetch_sub(1) - 1 : 0);
    uint64_t peak = g_p1a_peak_mapped.load(std::memory_order_relaxed);
    while (cur > peak && !g_p1a_peak_mapped.compare_exchange_weak(peak, cur)) {
    }
}

const char * p1a_stats_json(char * buf, size_t n) {
    snprintf(buf, n,
        "\"live_mapped\":%llu,\"peak_mapped\":%llu,\"live_rpcmem\":%llu,"
        "\"flushes\":%llu,\"noop_flushes\":%llu,\"fit_flush\":%llu,\"fit_empty_fail\":%llu,"
        "\"batches\":%llu,\"batch_ops\":%llu,\"max_batch_ops\":%llu,"
        "\"max_batch_bufs\":%llu,\"max_batch_tens\":%llu,"
        "\"fit_ops\":%llu,\"fit_bufs\":%llu,\"fit_tens\":%llu,\"fit_vmem\":%llu",
        (unsigned long long) g_p1a_live_mapped.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_peak_mapped.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_live_rpcmem.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_flushes.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_noop_flushes.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_fit_flush.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_fit_empty_fail.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_batches.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_batch_ops.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_max_batch_ops.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_max_batch_bufs.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_max_batch_tens.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_fit_ops.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_fit_bufs.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_fit_tens.load(std::memory_order_relaxed),
        (unsigned long long) g_p1a_fit_vmem.load(std::memory_order_relaxed));
    return buf;
}

void p1a_dsp_mmap_json(remote_handle64 handle, char * buf, size_t n) {
    if (!handle) {
        snprintf(buf, n, "\"dsp_mmap_err\":\"no-handle\"");
        return;
    }
    htp_iface_mmap_counters st{};
    const int err = htp_iface_mmap_stats(handle, &st);
    if (err != AEE_SUCCESS) {
        snprintf(buf, n, "\"dsp_mmap_err\":%d", err);
        return;
    }
    snprintf(buf, n,
        "\"dsp_live_mmaps\":%u,\"dsp_peak_mmaps\":%u,\"dsp_mmap_table\":%u,"
        "\"dsp_live_mmap_bytes\":%llu,\"dsp_peak_mmap_bytes\":%llu,"
        "\"dsp_mmap_calls\":%llu,\"dsp_munmap_calls\":%llu,\"dsp_mmap_reuse\":%llu,"
        "\"dsp_mmap_defrag\":%llu,\"dsp_mmap_drop\":%llu,\"dsp_mmap_full\":%llu,"
        "\"dsp_mmap_fail\":%llu,\"dsp_mmap_batches\":%llu,"
        "\"dsp_map_us\":%llu,\"dsp_unmap_us\":%llu",
        (unsigned) st.live_mmaps, (unsigned) st.peak_mmaps, (unsigned) st.table_size,
        (unsigned long long) st.live_bytes, (unsigned long long) st.peak_bytes,
        (unsigned long long) st.mmap_calls, (unsigned long long) st.munmap_calls,
        (unsigned long long) st.reuse, (unsigned long long) st.defrag,
        (unsigned long long) st.drop, (unsigned long long) st.full,
        (unsigned long long) st.fail, (unsigned long long) st.batches,
        (unsigned long long) st.map_us, (unsigned long long) st.unmap_us);
}


using u32vec  = std::vector<uint32_t>;

ggml_hexagon_device_config opt_device_configs[GGML_HEXAGON_MAX_SESSIONS];

int    opt_arch       = 0; // autodetect
size_t opt_ndev       = 1;
size_t opt_nhvx       = 0; // use all
int    opt_nhmx       = 1; // when set, enable HMX; when 0, use HVX only
size_t opt_vtcm_size  = 0; // VTCM size override in bytes; 0 = auto-detect
size_t opt_vmem       = HTP_OP_MAX_VMEM_DEFAULT;  // max available va space for buffer mappings
int    opt_etm        = 0;
int    opt_verbose    = 0;
int    opt_profile    = 0; // profiling mode (0-disabled, 1-basic, 2-pmu)
int    opt_opbufstat  = 0; // GGML_HEXAGON_OPBUFSTAT: emit per-batch op-buffer JSONL
int    opt_graph_cache_entries = (int) GGML_HEXAGON_GRAPH_CACHE_DEFAULT_ENTRIES; // GGML_HEXAGON_GRAPH_CACHE_ENTRIES: per-split-uid LRU capacity (default 512, 1 = legacy)
int    opt_compiled_batch_cache = 1; // GGML_HEXAGON_COMPILED_BATCH_CACHE: cache pre-fused, pre-sorted opbatch wire descriptors per split uid (default 1)
bool   opt_hostbuf    = true;
bool   opt_dma64      = false;
int    opt_power_mode = HTP_POWER_MODE_BURST; // DCVS/HMX power profile requested at session start

const char * htp_power_mode_to_str(int mode) {
    return ggml_hexagon_power_mode_to_str(mode);
}

size_t opt_mbuf_dyn    = 512ul * 1024 * 1024;      // max dynamic (compute) buffer size
size_t opt_mbuf_static = 1ul * 1024 * 1024 * 1024; // max static (weight/KV) buffer size
size_t opt_mbuf_total  = 0;                        // total buffer space limit (0 = unconstrained)

int    opt_mm_select     = 2; // 2 = HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU (unsupported)
bool   opt_moe_hmx_pipeline = true;
bool   opt_moe_hmx_serial   = false; // opt-in A/B escape hatch: legacy serial HMX skeleton for compact Q3_K experts
// MUL_MAT_ID HVX-first window. 0 = auto: derive from the number of HVX contexts the
// session reports (v81/SM8850: 8 -> 32, v79/SM8750: 6 -> 12, i.e. unchanged vs #27).
// Override with GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS so one binary can sweep the
// crossover. The window only ever *tries* HVX first; shapes HVX cannot stage still
// fall back to HMX in the same solver.
int    opt_mm_moe_hvx_first_max_nrows = 0;
// PR-06: dense MUL_MAT narrow-batch window (-1 = derive from n_hvx, 0 = never,
// >0 = explicit m limit).  Independent of the MUL_MAT_ID window above.
int    opt_mm_dense_hvx_max_rows   = -1;
int    opt_fa_select     = 2; // 2 = HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU (unsupported)
int    opt_fa_split      = 1; // 1 = head-split + team-split when n_kv_heads < N_cores (default), 0 = off
int    opt_li_select     = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
int    opt_gdn_select    = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
int    opt_ar_select     = 2; // 2 = fused ALLREDUCE+ADD (default), 1 = unfused ALLREDUCE, 0 = fallback to CPY+FENCE
int    opt_ar_scatter    = 1; // 1 = reduce-scatter the fused ALLREDUCE+ADD (default), 0 = full reduction

// Default PMU events, if profiling with PMU (mode=2) is enabled
// See https://docs.qualcomm.com/doc/80-N2040-60/topic/pmu-events.html
//     https://docs.qualcomm.com/doc/80-N2040-61/topic/hvx-pmu-events.html
u32vec opt_pmu_evt { 0x3, 0x111, 0x100, 0x105, 0x240, 0x256, 0x7D, 0x8C };

int    opt_opbatch   = 2048; // max number of ops in a batch
int    opt_opqueue   = 8;    // max number of pending batches
int    opt_optrace   = 0;    // trace buffer size per thread (0 means default)
int    opt_oppoll    = 0;    // batch completion polling: 0=block, 1=spin, 2=auto (decode spin, prefill/load block)
int    opt_q4_dsp_boundary = 0; // probe: tagged DFlash ops only
int    opt_q4_boundary_op_mask = 0; // 0=all; CONT1 FILL2 CONCAT4 CPY8 PAD16 SET_ROWS32
uint64_t opt_opfusion  = 1;    // enable/disable op fusion (0=off, 1=all, >1=64-bit bitmask)
int    opt_vtcm_pin  = 1;    // enable/disable single-HTP inter-op VTCM transient pinning
// MoE top-k weight normalisation fusion (SUM_ROWS+CLAMP+DIV -> one op). Verified on op13 v79:
// 3 ops -> 1 op per layer, output bit-identical to the unfused chain (exps/op-bench-20261120/
// SMALL_OPS.md §18/§19). Only fires when the SUM_ROWS -> CLAMP -> DIV triple is in the same graph and
// the clamp bounds come from the CLAMP node's own op_params (guards in htp-fusion.cpp).
// GGML_HEXAGON_FUSE_WNORM=0 disables it (kept for bisection).
int    opt_fuse_wnorm       = 1;

int    opt_rt_repack = 1;    // runtime repacking: 0 = disabled, 1 = all tileable weights (default)

// Host-only RTT trace (GGML_HEXAGON_RTT_TRACE=<path>, read from g_hexagon_config.rtt_trace).
// Empty = disabled; the hot path then only costs one branch and performs no clock/IO/allocation.
// GGML_HEXAGON_RTT_TRACE_V2=1 additionally emits the v2 graph attribution
// fields and the exit summary; unset/0 keeps v1 byte-identical.
int                              opt_rtt_trace_v2 = 0;

static std::optional<std::regex> opt_opfilter; // regex of ops to not claim

// P1-I.1: Adaptive DMA transfer / bus-master pacing configuration & runtime mode
htp_bw_config     opt_dma_bw_cfg;
std::atomic<int>  g_dma_pace_mode{0};
std::atomic<bool> g_dma_pace_mode_explicit{false};

// Opt-in one-shot non-fatal DSP error fault-injection hook (dormant = 0 by default).
// When armed to a valid non-fatal HTP_STATUS_* code (e.g. HTP_STATUS_VTCM_TOO_SMALL=5),
// the next healthy DSP opbatch response in flush_pending() atomically consumes the code
// and overrides rsp.status so stickiness (PR #469) and teardown recovery (PR #544) run
// through the exact production path.
std::atomic<uint32_t> g_test_inject_error_once{0};


void ggml_hexagon_set_dma_pace_mode(int mode) {
    const int clamped = std::clamp(mode, 0, 3);
    g_dma_pace_mode.store(clamped, std::memory_order_release);
    g_dma_pace_mode_explicit.store(true, std::memory_order_release);
}

int ggml_hexagon_get_dma_pace_mode(void) {
    return g_dma_pace_mode.load(std::memory_order_acquire);
}

const char * ggml_hexagon_status_to_str(uint32_t status) {
    switch (status) {
        case HTP_STATUS_OK:
            return "OK";
        case HTP_STATUS_NO_SUPPORT:
            return "NO-SUPPORT";
        case HTP_STATUS_INVAL_PARAMS:
            return "INVAL-PARAMS";
        case HTP_STATUS_VTCM_TOO_SMALL:
            return "VTCM-TOO-SMALL";
        case HTP_STATUS_MOE_MISS:
            return "MOE-MISS";
        case HTP_STATUS_INTERNAL_ERR:
            return "INTERNAL-ERROR";
        default:
            return "UNKNOWN";
    }
}

// ** debug helpers

void ggml_hexagon_dump_op_exec(const char * sess_name, const htp_opnode & node, const uint32_t req_flags) {
    if (!opt_verbose) return;

    GGML_LOG_DEBUG("ggml-hex: %s execute-op %s|flags 0x%x\n",
                   sess_name, htp_format_op(node, HTP_OPFMT_EXEC).c_str(), req_flags);
}

void ggml_hexagon_dump_op_supp(const char * sess_name, const struct ggml_tensor * op, bool supp) {
    if (!opt_verbose) return;

    GGML_LOG_DEBUG("ggml-hex: %s supports-op %s|%s\n",
                   sess_name, htp_format_op(op, HTP_OPFMT_SUPP).c_str(), supp ? "yes" : "no");
}

static const char * htp_event_name(uint16_t id) {
    switch (id) {
        case HTP_TRACE_EVT_DMA:            return "DMA";
        case HTP_TRACE_EVT_DMA_WAIT:       return "DMA_WAIT";
        case HTP_TRACE_EVT_HVX_COMP:       return "HVX_COMP";
        case HTP_TRACE_EVT_HVX_A_QUANT:    return "HVX_A_QUANT";
        case HTP_TRACE_EVT_HVX_A_PREP:     return "HVX_A_PREP";
        case HTP_TRACE_EVT_HVX_W_DEQUANT:  return "HVX_W_DEQUANT";
        case HTP_TRACE_EVT_HVX_W_PREP:     return "HVX_W_PREP";
        case HTP_TRACE_EVT_HVX_O_PROC:     return "HVX_O_PROC";
        case HTP_TRACE_EVT_HVX_FA_QK:      return "HVX_QK_FA";
        case HTP_TRACE_EVT_HVX_FA_SFM:     return "HVX_SFM_FA";
        case HTP_TRACE_EVT_HVX_FA_Q_PREP:  return "HVX_Q_PREP";
        case HTP_TRACE_EVT_HVX_FA_K_PREP:  return "HVX_K_PREP";
        case HTP_TRACE_EVT_HVX_FA_V_PREP:  return "HVX_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_PREP:   return "HVX_GDN_PREP";
        case HTP_TRACE_EVT_HVX_GDN_SOLVE:  return "HVX_GDN_SOLVE";
        case HTP_TRACE_EVT_HVX_GDN_V_PREP: return "HVX_GDN_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_D_PREP: return "HVX_GDN_D_PREP";
        case HTP_TRACE_EVT_HVX_GDN_OUT:    return "HVX_GDN_OUT";
        case HTP_TRACE_EVT_HVX_GDN_STATE:  return "HVX_GDN_STATE";
        case HTP_TRACE_EVT_HVX_GDN_REM:    return "HVX_GDN_REM";
        case HTP_TRACE_EVT_HMX_COMP:       return "HMX_COMP";
        case HTP_TRACE_EVT_HMX_WAIT:       return "HMX_WAIT";
        case HTP_TRACE_EVT_L2FLUSH:        return "L2FLUSH";
        case HTP_TRACE_EVT_INIT:           return "INIT";
        case HTP_TRACE_EVT_BUFF:           return "BUFF";
        case HTP_TRACE_EVT_FENCE:          return "FENCE";
        default:                           return "UNKNOWN";
    }
}

void ggml_hexagon_dump_op_prof(const char * sess_name, uint32_t prof_mode, const htp_opnode & node, const htp_prof_desc & pd) {
    if (!htp_prof_mode_is_active(prof_mode)) return;

    // Explicit investigation-only raw DSP records. Disabled unless the app
    // bridge supplies a path; ordinary profiling behavior stays unchanged.
    static FILE * q4_raw = []() -> FILE * {
        if (g_hexagon_config.q4_dsp_profile_path.empty()) return nullptr;
        FILE * file = std::fopen(g_hexagon_config.q4_dsp_profile_path.c_str(), "w");
        if (file) std::setvbuf(file, nullptr, _IOLBF, 0);
        return file;
    }();
    if (q4_raw) {
        const auto now = std::chrono::system_clock::now().time_since_epoch();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
        const std::string desc = htp_format_op(node, HTP_OPFMT_PROF);
        std::fprintf(q4_raw, "%lld\t%u\t%s|q4_boundary_steps=%u|q4_boundary_applied=%u\n", (long long) ms,
                pd.usecs, desc.c_str(),
                ((pd.opcode & HTP_PROF_Q4_BOUNDARY_HMX) ? 1u : 0u) |
                ((pd.opcode & HTP_PROF_Q4_BOUNDARY_CACHE) ? 2u : 0u) |
                ((pd.opcode & HTP_PROF_Q4_BOUNDARY_RANGE) ? 4u : 0u),
                (pd.opcode & HTP_PROF_Q4_BOUNDARY_APPLIED) ? 1u : 0u);
    }

    uint32_t op_usec = pd.usecs;
    uint32_t op_cycles = pd.cycles_stop - pd.cycles_start;
    const uint32_t * pmu = pd.pmu;

    char pmu_str[256] = "";
    if (htp_prof_mode_has_pmu(prof_mode)) {
        static_assert(HTP_PROF_PMU_NCNT == 8, "current implementation assumes 8 PMU counters");
        snprintf(pmu_str, sizeof(pmu_str), " pmu [%u,%u,%u,%u,%u,%u,%u,%u]",
                pmu[0], pmu[1], pmu[2], pmu[3], pmu[4], pmu[5], pmu[6], pmu[7]);
    }

    float mhz = op_usec > 0 ? (float) op_cycles / op_usec : 0.0f;
    const uint32_t int_hmx = (pd.opcode >> HTP_PROF_INT_HMX_SHIFT) & HTP_PROF_INT_HMX_MAX;
    static_assert(HTP_OP_INVALID < HTP_PROF_MOE_F16_DOWN, "HTP profiler flags overlap the opcode");
    char int_hmx_str[80] = "";
    if (int_hmx) {
        snprintf(int_hmx_str, sizeof(int_hmx_str), " int_hmx=%u%s%s%s%s", int_hmx,
                 (pd.opcode & HTP_PROF_INT_HMX_PAIR)  ? " int_pair=1"  : "",
                 (pd.opcode & HTP_PROF_INT_HMX_GLU)   ? " int_glu=1"   : "",
                 (pd.opcode & HTP_PROF_INT_HMX_CACHE) ? " int_cache=1" : "",
                 (pd.opcode & HTP_PROF_INT_HMX_DDR)   ? " int_ddr=1"   : "");
    } else if (pd.opcode & HTP_PROF_MOE_F16_DOWN) {
        snprintf(int_hmx_str, sizeof(int_hmx_str), " half_down=1");
    }
    GGML_LOG_DEBUG("ggml-hex: %s profile-op %s|usec %u cycles %u start %u mhz %.1f%s%s\n",
                   sess_name, htp_format_op(node, HTP_OPFMT_PROF).c_str(), op_usec, op_cycles, pd.cycles_start, mhz, pmu_str, int_hmx_str);
}

void ggml_hexagon_dump_batch_prof(const char * sess_name, uint32_t prof_mode, const htp_opbatch_rsp & rsp) {
    uint64_t batch_cycles = rsp.cycles_stop - rsp.cycles_start;
    float batch_mhz = rsp.usecs > 0 ? (float) batch_cycles / rsp.usecs : 0.0f;

    char evt_str[256] = "----";
    if (prof_mode == HTP_PROF_TRACE) {
        static_assert(HTP_OP_MAX_NTHREADS == 10, "current implementation assumes 10 trace counters");
        snprintf(evt_str, sizeof(evt_str), "evt-cnt %u,%u,%u,%u,%u,%u,%u,%u,%u,%u",
                rsp.n_traces[0], rsp.n_traces[1], rsp.n_traces[2], rsp.n_traces[3],
                rsp.n_traces[4], rsp.n_traces[5], rsp.n_traces[6], rsp.n_traces[7],
                rsp.n_traces[8], rsp.n_traces[9]);
    }

    GGML_LOG_DEBUG("ggml-hex: %s profile-op OPBATCH|----|n-ops %u|%s|----|----|usec %u cycles %llu start %llu mhz %.1f\n",
                   sess_name, rsp.n_ops, evt_str, rsp.usecs, (unsigned long long) batch_cycles, (unsigned long long) rsp.cycles_start, batch_mhz);
}

void ggml_hexagon_dump_trace_events(const char * sess_name, uint32_t prof_mode, const htp_opbatch_rsp & rsp,
                                           const htp_trace_desc * trace_events, uint32_t n_threads, uint32_t n_traces) {
    if (prof_mode == HTP_PROF_TRACE && trace_events) {
        for (uint32_t t = 0; t < n_threads; t++) {
            uint32_t count = std::min(rsp.n_traces[t], n_traces);
            for (uint32_t idx = 0; idx < count; idx++) {
                const auto & e = trace_events[t * n_traces + idx];
                bool is_stop = (e.info & 0x8000) != 0;
                uint16_t info = e.info & 0x7FFF;
                GGML_LOG_DEBUG("ggml-hex: %s trace-evt %s: thread %u info %u %s %u\n",
                               sess_name, htp_event_name(e.id), t, info, is_stop ? "stop" : "start", e.cycles);
            }
        }
    }
}

// ** host-side P0 op-buffer counters (GGML_HEXAGON_OPBUFSTAT, T-0304)
//
// Disabled by default: when opt_opbufstat == 0 nothing below is called, no
// line is formatted and no aggregate is updated.  When enabled, every batch
// response produces one pure-JSON line on stderr (no "ggml-hex:" prefix, so
// bench/opbuf_stats.py can parse the stream directly) and process exit emits
// one aggregate line.
//
// Fields mirror struct htp_opbuf_stats.  The aggregate sums every counter
// except max_vmem, which is reported as the maximum observed (it is a
// per-session constant, not an additive quantity).

struct ggml_hexagon_opbuf_totals {
    uint64_t              batches = 0;
    struct htp_opbuf_stats sums   = {};
    uint64_t              max_vmem_max = 0;
};

static ggml_hexagon_opbuf_totals g_opbuf_totals;
static std::mutex                g_opbuf_mutex;

void ggml_hexagon_opbufstat_emit(const htp_opbatch_rsp & rsp) {
    const htp_opbuf_stats & s = rsp.opbuf;

    std::lock_guard<std::mutex> lock(g_opbuf_mutex);
    fprintf(stderr,
            "{\"seq\":%llu,\"n_bufs\":%u,\"reuse\":%u,\"drop_n\":%u,\"drop_bytes\":%llu,"
            "\"map_n\":%u,\"map_bytes\":%llu,\"m_vmem\":%llu,\"e_vmem\":%llu,"
            "\"max_vmem\":%llu,\"defrag\":%u,\"scan_cmp\":%llu}\n",
            (unsigned long long) rsp.seq,
            s.n_bufs, s.b_reuse, s.drop_n, (unsigned long long) s.drop_bytes,
            s.map_n, (unsigned long long) s.map_bytes,
            (unsigned long long) s.m_vmem, (unsigned long long) s.e_vmem,
            (unsigned long long) s.max_vmem, s.defrag_n,
            (unsigned long long) s.scan_cmp);
    fflush(stderr);

    g_opbuf_totals.batches++;
    htp_opbuf_stats_add(&g_opbuf_totals.sums, &s);
    if (s.max_vmem > g_opbuf_totals.max_vmem_max) {
        g_opbuf_totals.max_vmem_max = s.max_vmem;
    }
}

static void ggml_hexagon_opbufstat_total(void) {
    if (!opt_opbufstat) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_opbuf_mutex);
    const htp_opbuf_stats & s = g_opbuf_totals.sums;
    fprintf(stderr,
            "{\"opbuf_total\":{\"batches\":%llu,\"n_bufs\":%llu,\"reuse\":%llu,"
            "\"drop_n\":%llu,\"drop_bytes\":%llu,\"map_n\":%llu,\"map_bytes\":%llu,"
            "\"m_vmem\":%llu,\"e_vmem\":%llu,\"max_vmem\":%llu,\"defrag\":%llu,"
            "\"scan_cmp\":%llu}}\n",
            (unsigned long long) g_opbuf_totals.batches,
            (unsigned long long) s.n_bufs, (unsigned long long) s.b_reuse,
            (unsigned long long) s.drop_n, (unsigned long long) s.drop_bytes,
            (unsigned long long) s.map_n, (unsigned long long) s.map_bytes,
            (unsigned long long) s.m_vmem, (unsigned long long) s.e_vmem,
            (unsigned long long) g_opbuf_totals.max_vmem_max,
            (unsigned long long) s.defrag_n, (unsigned long long) s.scan_cmp);
    fflush(stderr);
}

void ggml_hexagon_opbufstat_register(void) {
    static bool registered = false;
    if (!registered) {
        atexit(ggml_hexagon_opbufstat_total);
        registered = true;
    }
}


std::mutex                                         g_session_lifecycle_mtx;
std::vector<ggml_backend_hexagon_device_context *> g_dev_ctxs;


static const char * ggml_backend_hexagon_name(ggml_backend_t backend) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    return sess->c_name();
}

static void ggml_backend_hexagon_free(ggml_backend_t backend) {
    // Sessions are owned by the device context; track backend lifetime so
    // sticky non-fatal DSP errors clear cleanly once the failing context unloads.
    auto * dev_ctx = (backend && backend->device)
        ? static_cast<ggml_backend_hexagon_device_context *>(backend->device->context)
        : nullptr;
    delete backend;
    if (dev_ctx) {
        dev_ctx->release_backend();
    }
}


// scheduler can stop before handing this split's outputs to another backend.
bool ggml_backend_hexagon_synchronize_checked(ggml_backend_t backend) {
    if (!backend || !backend->context) {
        return false;
    }
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    try {
        sess->flush_sync();
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s synchronize_checked exception: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s synchronize_checked unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    }
    if (!sess->has_error()) {
        return true;
    }
    if (!sess->sync_error_reported.exchange(true, std::memory_order_acq_rel) && !sess->is_dsp_fatal()) {
        GGML_LOG_ERROR("ggml-hex: %s synchronize failed : dsp-error %s\n",
                       sess->c_name(), ggml_hexagon_status_to_str(sess->last_error));
    }
    return false;
}

static void ggml_backend_hexagon_synchronize(ggml_backend_t backend) {
    if (!backend || !backend->context) {
        return;
    }
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    HEX_VERBOSE("ggml-hex: %s synchronize\n", sess->c_name());

    // Wait until all pending ops complete; keep any DSP error sticky rather
    // than aborting so checked callers and teardown paths can recover cleanly.
    (void) ggml_backend_hexagon_synchronize_checked(backend);
}


static uint64_t ggml_hexagon_session_key(const ggml_hexagon_session * sess) {
    return ((uint64_t) (uint32_t) sess->phys_idx << 32) | (uint32_t) sess->virt_idx;
}

static bool ggml_hexagon_cpy_tensor_async_phys(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    htp_opnode probe_node(HTP_OP_CPY);
    if (!htp_prepare_cpy_opnode(sess_src, src, dst, nullptr, 0, probe_node, nullptr)) {
        return false;
    }

    sess_src->mmap_tensor(src);
    auto sbuf_dst = sess_dst->mmap_tensor(dst);

    if (!sess_src->clone_buffer(sbuf_dst)) { return false; }

    const uint64_t src_key = ggml_hexagon_session_key(sess_src);
    auto & fence_slot = sess_dst->cpy_fence_slots[src_key];
    if (!fence_slot) {
        fence_slot = (volatile uint32_t *) sess_dst->alloc_fence(1);
    }

    if (!sess_src->clone_buffer(sess_dst->fence_buf)) { return false; }

    uint32_t fence_seq = sess_dst->next_fence_seq();

    HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu : seq 0x%x\n",
                sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src), fence_seq);

    ggml_tensor fence_tensor = sess_dst->make_fence_tensor(fence_slot);

    // Cross-physical-NPU copy uses hardware fences to order execution, so keep
    // `sess_src`'s batch open to coalesce the copy+signal op while still
    // flushing `sess_dst` first if both sessions hold pending work.
    sess_dst->prepare_peer_dependency(sess_src, /*flush_peer_batch=*/ false);
    if (sess_src->has_error() || sess_dst->has_error()) {
        return false;
    }

    if (!sess_src->enqueue_cpy(src, dst, &fence_tensor, fence_seq)) {
        return false;
    }
    sess_dst->enqueue_fence(&fence_tensor, fence_seq, /* wait = */ true);

    sess_dst->add_peer(sess_src);

    return true;
}

static bool ggml_hexagon_cpy_tensor_async_virt(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    htp_opnode probe_node(HTP_OP_CPY);
    if (!htp_prepare_cpy_opnode(sess_dst, src, dst, nullptr, 0, probe_node, nullptr)) {
        return false;
    }

    auto sbuf_src = sess_src->mmap_tensor(src);
    sess_dst->mmap_tensor(dst);

    if (!sess_dst->clone_buffer(sbuf_src)) { return false; }

    HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu\n",
                sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src));

    // Virtual peers share one physical NPU without hardware fences, so seal
    // any pending producer batch before `sess_dst` consumes `src` to prevent
    // round-trip splits from merging later ops into `sess_src`'s earlier batch.
    sess_dst->prepare_peer_dependency(sess_src, /*flush_peer_batch=*/ true);
    if (sess_src->has_error() || sess_dst->has_error()) {
        return false;
    }

    if (!sess_dst->enqueue_cpy(src, dst)) {
        return false;
    }
    sess_dst->add_peer(sess_src);

    return true;
}

static bool ggml_backend_hexagon_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_hexagon(backend_src) || !ggml_backend_is_hexagon(backend_dst) || !src || !dst) {
        return false;
    }

    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);
    if (!sess_src || !sess_dst || sess_src->has_error() || sess_dst->has_error()) {
        return false;
    }

    if (ggml_hexagon_tensor_find_tiled_base(src, nullptr) != nullptr ||
        ggml_hexagon_tensor_find_tiled_base(dst, nullptr) != nullptr) {
        return false;
    }

    void * const prev_dst_extra = dst->extra;
    dst->extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(src) &
        ~(HTP_TENSOR_FUSEABLE | HTP_TENSOR_HOST_DUAL_FA_ONLY | HTP_TENSOR_HOST_PINNABLE));

    try {
        bool ok = false;
        if (sess_src == sess_dst) {
            HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu\n", sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src));
            ok = sess_src->enqueue_cpy(src, dst) && !sess_src->has_error();
        } else if (sess_src->phys_idx != sess_dst->phys_idx) {
            ok = ggml_hexagon_cpy_tensor_async_phys(backend_src, backend_dst, src, dst) &&
                 !sess_src->has_error() && !sess_dst->has_error();
        } else {
            ok = ggml_hexagon_cpy_tensor_async_virt(backend_src, backend_dst, src, dst) &&
                 !sess_src->has_error() && !sess_dst->has_error();
        }
        if (!ok) {
            dst->extra = prev_dst_extra;
        }
        return ok;
    } catch (const std::exception & exc) {
        dst->extra = prev_dst_extra;
        GGML_LOG_ERROR("ggml-hex: %s cpy-tensor-async exception: %s\n", sess_dst->c_name(), exc.what());
        sess_dst->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    } catch (...) {
        dst->extra = prev_dst_extra;
        GGML_LOG_ERROR("ggml-hex: %s cpy-tensor-async unknown exception\n", sess_dst->c_name());
        sess_dst->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    }
}

static ggml_backend_event_t ggml_backend_hexagon_device_event_new(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    try {
        auto sess = dev_ctx->acquire_session_for_event();
        struct event_ref_guard {
            ggml_backend_hexagon_device_context * ctx;
            ggml_hexagon_session *                sess       = nullptr;
            volatile uint32_t *                   fence_slot = nullptr;
            bool                                  armed      = true;
            ~event_ref_guard() {
                if (armed) {
                    if (sess && fence_slot) {
                        sess->free_fence((void *) fence_slot, 1);
                    }
                    if (ctx) {
                        ctx->release_event_ref();
                    }
                }
            }
        } ref_guard { dev_ctx, sess, nullptr, true };

        std::unique_ptr<ggml_hexagon_event> hex_event(new ggml_hexagon_event());
        hex_event->fence_sess       = sess;
        hex_event->sess             = sess;
        hex_event->owner_dev_ctx    = dev_ctx;
        hex_event->recorded_dev_ctx = nullptr;
        hex_event->recovery_gen     = sess->recovery_gen.load(std::memory_order_acquire);
        hex_event->fence_slot       = (volatile uint32_t *) sess->alloc_fence(1);
        ref_guard.fence_slot        = hex_event->fence_slot;
        hex_event->fence_tensor     = sess->make_fence_tensor(hex_event->fence_slot);

        HEX_VERBOSE("ggml-hex: %s event-new : event %p fence %p\n",
                    ggml_backend_dev_name(dev), (void *) hex_event.get(), (void *) hex_event->fence_slot);

        ggml_backend_event_t ev = new ggml_backend_event {
            /* .device  = */ dev,
            /* .context = */ hex_event.get(),
        };
        hex_event.release();
        ref_guard.armed = false;
        return ev;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s event-new failed: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s event-new failed: unknown exception\n", dev_ctx->c_name());
        return nullptr;
    }
}

static bool ggml_hexagon_event_synchronize(ggml_backend_dev_t dev, ggml_hexagon_event * hex_event, bool for_teardown = false) noexcept {
    if (!hex_event || !hex_event->sess) {
        return true;
    }
    auto * sess = hex_event->sess;
    if (hex_event->recovery_gen != sess->recovery_gen.load(std::memory_order_acquire)) {
        // Session already drained and recovered from an earlier non-fatal error
        // after this event was recorded (e.g. scheduler freeing events after backends).
        return for_teardown;
    }

    try {
        if (!hex_event->use_batch_seq && hex_event->seq != 0) {
            HEX_VERBOSE("ggml-hex: %s event-synchronize : event %p seq 0x%x batch_seq %llu fence %p\n",
                        ggml_backend_dev_name(dev), (void *) hex_event, hex_event->seq,
                        (unsigned long long) hex_event->batch_seq, (void *) hex_event->fence_slot);
        }

        auto * fence = reinterpret_cast<const volatile std::atomic<uint32_t> *>(hex_event->fence_slot);
        const ggml_hexagon_wait_policy wait_policy{};
        const auto wait_res = ggml_hexagon_run_event_sync_wait(
            hex_event->use_batch_seq,
            hex_event->batch_seq,
            hex_event->seq,
            wait_policy,
            [sess]() { return sess->is_dsp_fatal(); },
            [sess]() { return sess->has_error(); },
            [sess, hex_event]() {
                return hex_event->recovery_gen != sess->recovery_gen.load(std::memory_order_acquire);
            },
            [sess]() { return sess->batch_req_seq.load(std::memory_order_acquire); },
            [sess]() { return sess->min_batch_rsp_seq(); },
            [fence](uint32_t & seq_out, uint32_t & status_out) {
                seq_out    = fence[0].load(std::memory_order_acquire);
                status_out = fence[1].load(std::memory_order_acquire);
            },
            [sess, hex_event]() {
                return hex_event->use_batch_seq ? sess->want_spin_for_next_seq() : true;
            },
            [sess, hex_event](uint64_t target_batch_seq) {
                std::lock_guard<std::mutex> lk(sess->flush_mtx);
                if (sess->has_error()) {
                    return;
                }
                if (hex_event->use_batch_seq) {
                    if (sess->batch_req_seq.load(std::memory_order_acquire) < target_batch_seq &&
                        sess->op_batch && sess->op_batch->n_ops > 0) {
                        sess->flush_async();
                    }
                } else {
                    if (sess->batch_req_seq.load(std::memory_order_acquire) < target_batch_seq ||
                        (sess->op_batch && sess->op_batch->n_ops > 0)) {
                        sess->flush_async();
                    } else {
                        sess->flush_peers();
                    }
                }
            },
            [sess](uint64_t target_batch_seq, bool blocking) -> int {
                std::lock_guard<std::mutex> lk(sess->flush_mtx);
                if (sess->has_error()) {
                    return 0;
                }
                const uint64_t cur_req = sess->batch_req_seq.load(std::memory_order_acquire);
                const uint64_t cap     = std::min(target_batch_seq, cur_req);
                if (sess->min_batch_rsp_seq() >= cap) {
                    return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
                }
                return sess->poll_one_response_locked(blocking);
            },
            [sess](uint32_t status) {
                sess->set_nonfatal_error(status);
            },
            [sess, hex_event]() {
                sess->mark_dsp_fatal(GGML_HEXAGON_AEE_EEXPIRED,
                                     hex_event->use_batch_seq ? "event-synchronize batch timeout"
                                                              : "event-synchronize fence timeout");
            },
            [](bool use_blocking_sleep) {
                if (use_blocking_sleep) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                } else {
                    std::this_thread::yield();
                }
            },
            []() { return ggml_hexagon_rtt_now_ns() / 1000000ULL; });

        switch (wait_res.status) {
            case ggml_hexagon_event_sync_status::OK:
                return true;
            case ggml_hexagon_event_sync_status::RECOVERY_GEN_CHANGED:
                return for_teardown;
            case ggml_hexagon_event_sync_status::RECOVERABLE_ERROR:
                if (!sess->sync_error_reported.exchange(true, std::memory_order_acq_rel) && !sess->is_dsp_fatal()) {
                    const uint32_t err_status = wait_res.fence_status > HTP_STATUS_OK
                        ? wait_res.fence_status
                        : sess->last_error.load(std::memory_order_acquire);
                    GGML_LOG_ERROR("ggml-hex: %s event-synchronize failed : dsp-error %s\n",
                                   sess->c_name(), ggml_hexagon_status_to_str(err_status));
                }
                return false;
            case ggml_hexagon_event_sync_status::FATAL_ERROR:
                return false;
        }
        return false;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s event-synchronize exception: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s event-synchronize unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    }
}

bool ggml_backend_hexagon_event_synchronize_checked(ggml_backend_event_t event) {
    if (!event || !event->context) {
        return false;
    }
    auto * hex_event = static_cast<ggml_hexagon_event *>(event->context);
    return ggml_hexagon_event_synchronize(event->device, hex_event, /*for_teardown=*/false);
}

static void ggml_backend_hexagon_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    auto * hex_event = static_cast<ggml_hexagon_event *>(event->context);
    (void) ggml_hexagon_event_synchronize(dev, hex_event, /*for_teardown=*/true);
    HEX_VERBOSE("ggml-hex: %s event-free : event %p\n", ggml_backend_dev_name(dev), (void *)hex_event);
    hex_event->fence_sess->free_fence((void *) hex_event->fence_slot, 1);
    auto * owner_ctx = hex_event->owner_dev_ctx;
    auto * rec_ctx   = hex_event->recorded_dev_ctx;
    delete hex_event;
    delete event;
    if (rec_ctx && rec_ctx != owner_ctx) {
        rec_ctx->release_event_ref();
    }
    if (owner_ctx) {
        owner_ctx->release_event_ref();
    }
}

static void ggml_backend_hexagon_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    if (!event || !event->context) {
        return;
    }
    auto * hex_event = static_cast<ggml_hexagon_event *>(event->context);
    (void) ggml_hexagon_event_synchronize(dev, hex_event, /*for_teardown=*/false);
}

static void ggml_backend_hexagon_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    if (!backend || !backend->context || !event || !event->context) {
        return;
    }
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    auto hex_event = static_cast<ggml_hexagon_event *>(event->context);

    try {
        auto * new_dev_ctx = sess->dev_ctx;
        if (hex_event->recorded_dev_ctx != new_dev_ctx) {
            if (hex_event->recorded_dev_ctx && hex_event->recorded_dev_ctx != hex_event->owner_dev_ctx) {
                hex_event->recorded_dev_ctx->release_event_ref();
            }
            if (new_dev_ctx && new_dev_ctx != hex_event->owner_dev_ctx) {
                new_dev_ctx->add_existing_event_ref();
            }
            hex_event->recorded_dev_ctx = new_dev_ctx;
        }
        hex_event->sess         = sess;
        hex_event->recovery_gen = sess->recovery_gen.load(std::memory_order_acquire);

        // Single-HTP FIFO fast-path: when only one physical HTP session exists,
        // event_wait() on the same device is a no-op and host-side event_synchronize()
        // only needs the opbatch sequence number. Skipping HTP_OP_FENCE eliminates
        // 40+ redundant DSP dcache dirty-range flushes and fence descriptors per step
        // across CPU<->HTP MoE splits.
        if (opt_ndev == 1 && sess->mdev.count == 1) {
            const uint64_t req_seq = sess->batch_req_seq.load(std::memory_order_acquire);
            const bool has_pending = sess->op_batch && sess->op_batch->n_ops > 0;
            hex_event->use_batch_seq = true;
            hex_event->seq           = 0;
            hex_event->batch_seq     = req_seq + (has_pending ? 1ULL : 0ULL);
            HEX_VERBOSE("ggml-hex: %s event-record (batch-seq) : event %p batch_seq %llu\n",
                        sess->c_name(), (void *) hex_event, (unsigned long long) hex_event->batch_seq);
            return;
        }

        hex_event->use_batch_seq = false;
        hex_event->batch_seq     = 0;
        if (sess->has_error()) {
            hex_event->seq = 0;
            return;
        }
        hex_event->seq           = sess->next_fence_seq();

        sess->enqueue_fence(&hex_event->fence_tensor, hex_event->seq, /* wait = */ false);
        if (sess->has_error()) {
            hex_event->seq       = 0;
            hex_event->batch_seq = 0;
            return;
        }
        const uint64_t req_seq = sess->batch_req_seq.load(std::memory_order_acquire);
        const bool has_pending = sess->op_batch && sess->op_batch->n_ops > 0;
        hex_event->batch_seq   = req_seq + (has_pending ? 1ULL : 0ULL);

        HEX_VERBOSE("ggml-hex: %s event-record : event %p seq 0x%x batch_seq %llu fence %p\n",
                    sess->c_name(), (void *)hex_event, hex_event->seq,
                    (unsigned long long) hex_event->batch_seq, (void *)hex_event->fence_slot);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s event-record exception: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s event-record unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    }
}

static void ggml_backend_hexagon_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    if (!backend || !backend->context || !event || !event->context) {
        return;
    }
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    auto hex_event = static_cast<ggml_hexagon_event *>(event->context);

    if ((!hex_event->use_batch_seq && hex_event->seq == 0) || !hex_event->sess || sess->has_error()) {
        return;
    }

    HEX_VERBOSE("ggml-hex: %s event-wait : event %p seq 0x%x fence %p\n",
                sess->c_name(), (void *)hex_event, hex_event->seq, (void *)hex_event->fence_slot);

    try {
        // same physical NPU runs sequentially in FIFO order
        if (sess->phys_idx == hex_event->sess->phys_idx) {
            if (sess != hex_event->sess) {
                sess->prepare_peer_dependency(hex_event->sess, /*flush_peer_batch=*/ true);
                if (sess->has_error() || hex_event->sess->has_error()) {
                    if (!sess->has_error()) {
                        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
                    }
                    return;
                }
                sess->add_peer(hex_event->sess);
            }
            return;
        }

        if (!sess->clone_buffer(hex_event->fence_sess->fence_buf)) {
            sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
            return;
        }
        sess->prepare_peer_dependency(hex_event->sess, /*flush_peer_batch=*/ false);
        if (sess->has_error() || hex_event->sess->has_error()) {
            if (!sess->has_error()) {
                sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
            }
            return;
        }
        sess->add_peer(hex_event->sess);
        sess->enqueue_fence(&hex_event->fence_tensor, hex_event->seq, /* wait = */ true);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s event-wait exception: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s event-wait unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    }
}

static void ggml_backend_hexagon_set_tensor_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s set-tensor-async %s : data %p offset %zu size %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, tensor->buffer ? (int) tensor->buffer->usage : -1);
    ggml_backend_tensor_set(tensor, data, offset, size);
}

static void ggml_backend_hexagon_get_tensor_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s get-tensor-async %s : data %p offset %zu size %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, tensor->buffer ? (int) tensor->buffer->usage : -1);
    try {
        sess->flush_sync();
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s get-tensor-async exception: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s get-tensor-async unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    }
    if (sess->has_error()) {
        if (!sess->sync_error_reported.exchange(true, std::memory_order_acq_rel) && !sess->is_dsp_fatal()) {
            GGML_LOG_ERROR("ggml-hex: %s get-tensor-async failed : dsp-error %s\n",
                           sess->c_name(), ggml_hexagon_status_to_str(sess->last_error));
        }
        if (data && size > 0) {
            memset(data, 0, size);
        }
        return;
    }
    ggml_backend_tensor_get(tensor, data, offset, size);
}

static void ggml_backend_hexagon_set_tensor_2d_async(ggml_backend_t backend,
                                                     struct ggml_tensor * tensor,
                                                     const void * data,
                                                     size_t offset,
                                                     size_t size,
                                                     size_t n_copies,
                                                     size_t stride_tensor,
                                                     size_t stride_data) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s set-tensor-2d-async %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, tensor->buffer ? (int) tensor->buffer->usage : -1);
    ggml_backend_tensor_set_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

static void ggml_backend_hexagon_get_tensor_2d_async(ggml_backend_t backend,
                                                     const struct ggml_tensor * tensor,
                                                     void * data,
                                                     size_t offset,
                                                     size_t size,
                                                     size_t n_copies,
                                                     size_t stride_tensor,
                                                     size_t stride_data) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s get-tensor-2d-async %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, tensor->buffer ? (int) tensor->buffer->usage : -1);
    try {
        sess->flush_sync();
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s get-tensor-2d-async exception: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s get-tensor-2d-async unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    }
    if (sess->has_error()) {
        if (!sess->sync_error_reported.exchange(true, std::memory_order_acq_rel) && !sess->is_dsp_fatal()) {
            GGML_LOG_ERROR("ggml-hex: %s get-tensor-2d-async failed : dsp-error %s\n",
                           sess->c_name(), ggml_hexagon_status_to_str(sess->last_error));
        }
        if (data && size > 0) {
            for (size_t i = 0; i < n_copies; ++i) {
                memset(static_cast<uint8_t *>(data) + i * stride_data, 0, size);
            }
        }
        return;
    }
    ggml_backend_tensor_get_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

static struct ggml_backend_i hexagon_backend_i = {
    /* .get_name                = */ ggml_backend_hexagon_name,
    /* .free                    = */ ggml_backend_hexagon_free,
    /* .set_tensor_async        = */ ggml_backend_hexagon_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_hexagon_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_hexagon_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_hexagon_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_hexagon_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_hexagon_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_hexagon_graph_compute,
    /* .event_record            = */ ggml_backend_hexagon_event_record,
    /* .event_wait              = */ ggml_backend_hexagon_event_wait,
    /* .graph_optimize          = */ ggml_backend_hexagon_graph_optimize,
};

static ggml_guid_t ggml_backend_hexagon_guid() {
    static ggml_guid guid = { 0x7b, 0x57, 0xdc, 0xaf, 0xde, 0x12, 0x1d, 0x49,
                              0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11 };
    return &guid;
}

bool ggml_backend_is_hexagon(ggml_backend_t backend) {
    return backend && backend->iface.get_name == ggml_backend_hexagon_name;
}

// device interface

static ggml_backend_t ggml_backend_hexagon_device_init(ggml_backend_dev_t dev, const char * params) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    try {
        auto sess = dev_ctx->acquire_session_for_backend();
        struct backend_ref_guard {
            ggml_backend_hexagon_device_context * ctx;
            bool armed = true;
            ~backend_ref_guard() { if (armed && ctx) ctx->release_backend(); }
        } ref_guard { dev_ctx };

        ggml_backend_t backend = new ggml_backend{
            /* .guid      = */ ggml_backend_hexagon_guid(),
            /* .interface = */ hexagon_backend_i,
            /* .device    = */ dev,
            /* .context   = */ sess,
        };
        ref_guard.armed = false;
        return backend;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to initialize backend session: %s\n",
                       dev_ctx->c_name(), exc.what());
        return nullptr;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s failed to initialize backend session: unknown exception\n",
                       dev_ctx->c_name());
        return nullptr;
    }

    GGML_UNUSED(params);
}

static const char * ggml_backend_hexagon_device_get_name(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return dev_ctx->c_name();

    GGML_UNUSED(dev);
}

static const char * ggml_backend_hexagon_device_get_description(ggml_backend_dev_t dev) {
    return "Hexagon";
    GGML_UNUSED(dev);
}

static void ggml_backend_hexagon_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = opt_mbuf_total;
    *total = opt_mbuf_total;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_hexagon_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_hexagon_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_hexagon_device_get_name(dev);
    props->description = ggml_backend_hexagon_device_get_description(dev);
    props->type        = ggml_backend_hexagon_device_get_type(dev);
    ggml_backend_hexagon_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ true,
        /* .mmap_support          = */ false,
    };
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->buffer_type;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    if (!opt_hostbuf) {
        return NULL;
    }
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->host_buffer_type;
}

// IMPORTANT: supports_op runs before buffer allocation and before tensor data is populated.
// Never check buffer usage, buffer properties, or repacking state (is_tiled) here,
// with one deliberate local exception: MUL_MAT_ID weights on the fork's alloc-only
// slot bank are always uploaded pre-tiled, so they are claimed as tiled before the
// backend's own lazy repacking can see them.
// Support must depend only on static tensor properties (shape, type, strides).
static bool ggml_backend_hexagon_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    try {
        auto sess = dev_ctx->acquire_session_borrow();

        // reject ops that match the filter
        if (opt_opfilter && std::regex_match(ggml_op_desc(op), *opt_opfilter)) {
            return false;
        }

        if (op->op == GGML_OP_CUSTOM && opt_ndev > 1) {
            return false;
        }

        if (op->op == GGML_OP_MUL_MAT_ID) {
            // Runtime MoE slot-bank weights are pre-packed in the tiled layout on an
            // alloc-only buffer; claim that layout before the op is checked/encoded.
            const struct ggml_tensor * w = op->src[0];
            if (w && w->buffer && w->buffer->buft == &dev_ctx->alloc_only_buffer_type &&
                htp_is_tiled_weight_type(w->type)) {
                ggml_hexagon_tensor_set_flags(const_cast<struct ggml_tensor *>(w), HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
            }
        }

        bool supp = false;
        if (ggml_op_is_empty(op->op) || ggml_is_empty(op)) {
            supp = true;
        } else {
            supp = ggml_backend_hexagon_buffer_type_get_alloc_size(&dev_ctx->buffer_type, op) <= sess->max_vmem;
            for (int i = 0; supp && i < GGML_MAX_SRC; i++) {
                if (!op->src[i]) {
                    continue;
                }
                if ((ggml_hexagon_tensor_is_q3k_compact(op->src[i]) && (i != 0 || op->op != GGML_OP_MUL_MAT_ID)) ||
                        ggml_hexagon_tensor_has_tiled_base(op->src[i]) ||
                        ggml_backend_hexagon_buffer_type_get_alloc_size(&dev_ctx->buffer_type, op->src[i]) > sess->max_vmem) {
                    supp = false;
                }
            }
            if (supp) {
                supp = htp_kparams_check(sess.get(), op);
            }
        }

        ggml_hexagon_dump_op_supp(sess->c_name(), op, supp);
        return supp;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s supports_op failed: %s\n", dev_ctx->c_name(), exc.what());
        return false;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s supports_op failed: unknown exception\n", dev_ctx->c_name());
        return false;
    }
}

static bool ggml_backend_hexagon_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);

    bool supp = (buft == &dev_ctx->host_buffer_type) || (buft == &dev_ctx->buffer_type) ||
                (buft == &dev_ctx->alloc_only_buffer_type);

    HEX_VERBOSE("ggml-hex: %s device-supports-buft %s %s\n", dev_ctx->c_name(), ggml_backend_buft_name(buft), supp ? "yes" : "no");
    return supp;
}

static const struct ggml_backend_device_i ggml_backend_hexagon_device_i = {
    /* .get_name             = */ ggml_backend_hexagon_device_get_name,
    /* .get_description      = */ ggml_backend_hexagon_device_get_description,
    /* .get_memory           = */ ggml_backend_hexagon_device_get_memory,
    /* .get_type             = */ ggml_backend_hexagon_device_get_type,
    /* .get_props            = */ ggml_backend_hexagon_device_get_props,
    /* .init_backend         = */ ggml_backend_hexagon_device_init,
    /* .get_buffer_type      = */ ggml_backend_hexagon_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_hexagon_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ NULL,  // ggml_backend_hexagon_device_buffer_from_ptr,
    /* .supports_op          = */ ggml_backend_hexagon_device_supports_op,
    /* .supports_buft        = */ ggml_backend_hexagon_device_supports_buft,
    /* .offload_op           = */ NULL,  // ggml_backend_hexagon_device_offload_op,
    /* .event_new            = */ ggml_backend_hexagon_device_event_new,
    /* .event_free           = */ ggml_backend_hexagon_device_event_free,
    /* .event_synchronize    = */ ggml_backend_hexagon_device_event_synchronize,
};

//** backend registry

ggml_hexagon_registry::ggml_hexagon_registry(ggml_backend_reg_t reg) {
    GGML_LOG_INFO("ggml-hex: Hexagon backend (experimental) : allocating new registry : ndev %zu\n", opt_ndev);

    GGML_LOG_INFO("ggml-hex: Hexagon Arch version v%d, DMA64 %s\n", opt_arch, opt_dma64 ? "enabled" : "disabled");

    // Create devices
    for (size_t i = 0; i < opt_ndev; i++) {
        const auto & cfg = opt_device_configs[i];
        if (cfg.mdev_group.empty()) {
            GGML_LOG_INFO("ggml-hex: device %zu: %s (phys=%d, virt=%d, domain=%s:%d)\n",
                          i, cfg.name.c_str(), cfg.physical_idx, cfg.virtual_idx, cfg.domain_name.c_str(), cfg.domain_id);
        } else {
            std::string peers_str;
            for (const auto & p : cfg.mdev_group) {
                if (!peers_str.empty()) peers_str += ", ";
                peers_str += p.name + " (phys=" + std::to_string(p.physical_idx) + ")";
            }
            GGML_LOG_INFO("ggml-hex: device %zu: %s (phys=%d, virt=%d, domain=%s:%d) [mdev peers: %s]\n",
                          i, cfg.name.c_str(), cfg.physical_idx, cfg.virtual_idx, cfg.domain_name.c_str(), cfg.domain_id, peers_str.c_str());
        }
        devices[i].iface   = ggml_backend_hexagon_device_i;
        devices[i].reg     = reg;
        devices[i].context = new ggml_backend_hexagon_device_context(i, opt_device_configs[i], &devices[i]);
    }

}

ggml_hexagon_registry::~ggml_hexagon_registry() {
    GGML_LOG_INFO("ggml-hex: releasing registry\n");

    // Release devices
    for (size_t i = 0; i < opt_ndev; i++) {
        auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(devices[i].context);
        delete dev_ctx;
    }
}

static const char * ggml_backend_hexagon_reg_get_name(ggml_backend_reg_t reg) {
    return "HTP";
    GGML_UNUSED(reg);
}

static size_t ggml_backend_hexagon_reg_get_device_count(ggml_backend_reg_t reg) {
    return opt_ndev;
    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_hexagon_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    if (!reg || !reg->context) {
        return nullptr;
    }
    auto hreg = static_cast<ggml_hexagon_registry *>(reg->context);

    if (index >= opt_ndev || !hreg->devices[index].context) {
        return nullptr;
    }

    return &hreg->devices[index];
}


template<typename T, int BASE=10> std::string vec_to_str(const std::vector<T> & v) {
    std::stringstream ss;
    ss << std::setbase(BASE) << std::showbase;
    for (auto i : v) { ss << i << ','; }
    auto str = ss.str();
    if (!str.empty()) {
        str.pop_back(); // drop last comma
    }
    return str;
}

static void ggml_hexagon_resolve_device_domain(ggml_hexagon_device_config & cfg, bool discovery_supported, const std::unordered_map<int, fastrpc_domain> & cdsp_map) {
    if (discovery_supported) {
        auto it = cdsp_map.find(cfg.physical_idx);
        if (it != cdsp_map.end()) {
            cfg.domain_id   = it->second.id;
            cfg.domain_name = it->second.name;
        } else {
            GGML_LOG_ERROR("ggml-hex: physical CDSP core %d not found on device (%zu CDSP core(s) available)\n",
                           cfg.physical_idx, cdsp_map.size());
            cfg.domain_id   = -1;
            cfg.domain_name = "";
        }
    } else {
        switch (cfg.physical_idx) {
            case 0:
                cfg.domain_id   = 3;
                cfg.domain_name = CDSP_DOMAIN_NAME;
                break;
            case 1:
                cfg.domain_id   = 4;
                cfg.domain_name = "cdsp1";
                break;
            default:
                GGML_LOG_ERROR("ggml-hex: physical CDSP core %d not supported without dynamic discovery\n",
                               cfg.physical_idx);
                cfg.domain_id   = -1;
                cfg.domain_name = "";
                break;
        }
    }
    for (auto & sub_cfg : cfg.mdev_group) {
        ggml_hexagon_resolve_device_domain(sub_cfg, discovery_supported, cdsp_map);
    }
}

// Enumerate NPU (aka CDSP) domains via FASTRPC_GET_DOMAINS if supported,
// and populate domain_id and domain_name for all configured devices.
static void ggml_hexagon_discover_devices() {
    std::unordered_map<int, fastrpc_domain> cdsp_map;
    bool discovery_supported = false;

    system_req_payload domain_info = {};
    domain_info.id              = FASTRPC_GET_DOMAINS;
    domain_info.sys.domains     = nullptr;
    domain_info.sys.max_domains = 0;
    domain_info.sys.flags       = DOMAINS_LIST_FLAGS_SET_TYPE(0, FASTRPC_NSP);

    int err = remote_system_request(&domain_info);
    if (err == AEE_SUCCESS && domain_info.sys.num_domains > 0) {
        std::vector<fastrpc_domain> domains(domain_info.sys.num_domains);
        domain_info.sys.domains     = domains.data();
        domain_info.sys.max_domains = (int) domains.size();

        err = remote_system_request(&domain_info);
        if (err == AEE_SUCCESS) {
            discovery_supported = true;
            const int n_domains = std::min(domain_info.sys.num_domains, (int) domains.size());
            for (int i = 0; i < n_domains; i++) {
                HEX_VERBOSE("ggml-hex: FASTRPC_GET_DOMAINS[%d]: type %d id %d name '%s' status %d instance-id %d\n",
                            i, (int) domains[i].type, domains[i].id, domains[i].name, domains[i].status, domains[i].instance_id);
                if (domains[i].type != FASTRPC_NSP) {
                    GGML_LOG_DEBUG("ggml-hex:   skipping non-CDSP domain (type=%d)\n", (int) domains[i].type);
                    continue;
                }
                if (!domains[i].status) {
                    GGML_LOG_WARN("ggml-hex:   skipping CDSP domain id=%d (status=down)\n", domains[i].id);
                    continue;
                }
                cdsp_map[domains[i].instance_id] = domains[i];
                GGML_LOG_INFO("ggml-hex: using CDSP domain: instance-id %d id %d name '%s'\n",
                              domains[i].instance_id, domains[i].id, domains[i].name);
            }
        } else {
            HEX_VERBOSE("ggml-hex: FASTRPC_GET_DOMAINS fetch failed (0x%x), using static CDSP domains\n", (unsigned) err);
        }
    } else if (err != AEE_SUCCESS) {
        HEX_VERBOSE("ggml-hex: FASTRPC_GET_DOMAINS query failed (0x%x), using static CDSP domains\n", (unsigned) err);
    }

    // Populate domain IDs and names for all configured devices
    for (size_t i = 0; i < opt_ndev; i++) {
        ggml_hexagon_resolve_device_domain(opt_device_configs[i], discovery_supported, cdsp_map);
    }
}

static void ggml_hexagon_init(ggml_backend_reg * reg) {
    // Basic sanity checks to make sure definitions match
    static_assert((unsigned int) HTP_TYPE_Q4_0 == (unsigned int) GGML_TYPE_Q4_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q4_1 == (unsigned int) GGML_TYPE_Q4_1,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q5_0 == (unsigned int) GGML_TYPE_Q5_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q5_1 == (unsigned int) GGML_TYPE_Q5_1,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q8_0 == (unsigned int) GGML_TYPE_Q8_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_MXFP4 == (unsigned int) GGML_TYPE_MXFP4,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ3_XXS == (unsigned int) GGML_TYPE_IQ3_XXS,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ4_NL == (unsigned int) GGML_TYPE_IQ4_NL,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q4_K == (unsigned int) GGML_TYPE_Q4_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q5_K == (unsigned int) GGML_TYPE_Q5_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q6_K == (unsigned int) GGML_TYPE_Q6_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q3_K == (unsigned int) GGML_TYPE_Q3_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q2_K == (unsigned int) GGML_TYPE_Q2_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q1_0 == (unsigned int) GGML_TYPE_Q1_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q2_0 == (unsigned int) GGML_TYPE_Q2_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ2_NL == (unsigned int) GGML_TYPE_IQ2_NL,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ3_NL == (unsigned int) GGML_TYPE_IQ3_NL,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ2_NL_G16 == (unsigned int) GGML_TYPE_IQ2_NL_G16,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ3_NL_G16 == (unsigned int) GGML_TYPE_IQ3_NL_G16,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ5_NL_G16 == (unsigned int) GGML_TYPE_IQ5_NL_G16,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_TQ4_0 == (unsigned int) GGML_TYPE_TQ4_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_TQ3_0 == (unsigned int) GGML_TYPE_TQ3_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_BF16 == (unsigned int) GGML_TYPE_BF16,
                  "please update hexagon_type to match ggml_type");

    // Step 1: Resolve Hexagon arch first since it determines vmem/dma64/device defaults.
#if defined(__ANDROID__)
    constexpr bool kIsAndroid = true;
#else
    constexpr bool kIsAndroid = false;
#endif
    // Any invalid GGML_HEXAGON_ARCH warning is reported once by Step 2 below.
    bool arch_override = false;
    const int requested = ggml_hexagon_config_parse_arch_override(nullptr, &arch_override, nullptr);
    int raw_arch = 0;
    auto probe_arch = [&]() {
        GGML_LOG_INFO("htp-probe arch begin\n");
        const int err = htpdrv_get_arch(CDSP_DOMAIN_ID, &raw_arch);
        GGML_LOG_INFO("htp-probe arch rc=0x%x arch=v%d\n", (unsigned) err, raw_arch);
        return err == 0 ? raw_arch : 0;
    };
    int resolved_arch = ggml_hexagon_resolve_arch(
            kIsAndroid, arch_override ? std::make_optional(requested) : std::nullopt, probe_arch);
    if (resolved_arch == 0) {
        GGML_LOG_ERROR("ggml-hex: no compatible HTP architecture (raw v%d, requested v%d), disabling devices\n",
                       raw_arch, requested);
        // Keep registry functions available to offline tools without publishing HTP0.
        opt_arch = 0;
        opt_ndev = 0;
        reg->context = new ggml_hexagon_registry(reg);
        return;
    }
    if (!arch_override) {
        if (raw_arch > resolved_arch) {
            GGML_LOG_WARN("ggml-hex: Hexagon arch v%d is over supported range, capping at v%d\n", raw_arch, resolved_arch);
        }
        const std::string lib_dir = htp_lib_dir();
        const std::vector<int> avail_skels = ggml_hexagon_discover_skel_arches(lib_dir);
        const int selected_arch = ggml_hexagon_select_skel_arch(resolved_arch, avail_skels);
        if (selected_arch != resolved_arch) {
            std::string avail_str;
            for (size_t i = 0; i < avail_skels.size(); ++i) {
                if (i > 0) avail_str += ",";
                avail_str += "v" + std::to_string(avail_skels[i]);
            }
            GGML_LOG_WARN("ggml-hex: no skel for detected arch v%d (raw v%d) in '%s' (available: %s); falling back to v%d\n",
                          resolved_arch, raw_arch, lib_dir.c_str(), avail_str.c_str(), selected_arch);
            resolved_arch = selected_arch;
        } else {
            GGML_LOG_INFO("ggml-hex: detected Hexagon arch v%d (raw v%d)\n", resolved_arch, raw_arch);
        }
    }

    // Step 2: Single-point environment parse into immutable-at-init ggml_hexagon_config.
    g_hexagon_config = ggml_hexagon_config_parse(resolved_arch, nullptr, kIsAndroid);
    const ggml_hexagon_config & cfg = g_hexagon_config;

    for (const auto & w : cfg.warnings) {
        GGML_LOG_WARN("%s\n", w.c_str());
    }

    // Populate backend-internal opt_* state from the single canonical config struct.
    opt_arch                      = cfg.arch;
    opt_vmem                      = cfg.vmem;
    opt_dma64                     = cfg.dma64;
    opt_opfilter.reset();
    if (!cfg.opfilter.empty()) {
        try {
            opt_opfilter.emplace(cfg.opfilter, std::regex_constants::icase);
        } catch (const std::regex_error & e) {
            GGML_LOG_WARN("ggml-hex: invalid GGML_HEXAGON_OPFILTER='%s' (%s); ignoring filter\n",
                          cfg.opfilter.c_str(), e.what());
        }
    }
    opt_verbose                   = cfg.verbose;
    opt_opbatch                   = cfg.opbatch;
    opt_opqueue                   = cfg.opqueue;
    opt_optrace                   = cfg.optrace;
    opt_oppoll                    = cfg.oppoll;
    opt_opfusion                  = cfg.opfusion;
    opt_vtcm_pin                  = cfg.vtcm_pin;
    opt_q4_dsp_boundary           = cfg.q4_dsp_boundary;
    opt_q4_boundary_op_mask       = cfg.q4_boundary_op_mask;
    opt_fuse_wnorm                = cfg.fuse_wnorm;
    opt_fuse_router               = cfg.fuse_router;
    opt_fuse_attn_rope            = cfg.fuse_attn_rope;
    opt_fuse_qsa_expand_add       = cfg.fuse_qsa_expand_add;
    opt_rt_repack                 = cfg.rt_repack;
    opt_profile                   = cfg.profile;
    opt_pmu_evt                   = cfg.pmu_evt;
    opt_opbufstat                 = cfg.opbufstat;
    opt_graph_cache_entries       = cfg.graph_cache_entries;
    opt_compiled_batch_cache      = cfg.compiled_batch_cache;
    opt_etm                       = cfg.etm;
    opt_power_mode                = cfg.power_mode;
    opt_nhvx                      = cfg.nhvx;
    opt_nhmx                      = cfg.nhmx;
    opt_vtcm_size                 = cfg.vtcm_size;
    opt_mm_select                 = cfg.mm_select;
    opt_moe_hmx_pipeline          = cfg.moe_hmx_pipeline;
    opt_int_hmx                   = cfg.int_hmx;
    opt_moe_hmx_serial            = cfg.moe_hmx_serial;
    opt_hmx_smallm_pipeline       = cfg.hmx_smallm_pipeline;
    opt_disable_vec_dot_32x4      = cfg.disable_vec_dot_32x4;
    opt_mm_moe_hvx_first_max_nrows = cfg.mm_moe_hvx_first_max_nrows;
    opt_mm_dense_hvx_max_rows     = cfg.mm_dense_hvx_max_rows;
    opt_fa_select                 = cfg.fa_select;
    opt_fa_split                  = cfg.fa_split;
    opt_li_select                 = cfg.li_select;
    opt_gdn_select                = cfg.gdn_select;
    opt_ar_select                 = cfg.ar_select;
    opt_ar_scatter                = cfg.ar_scatter;
    opt_mbuf_dyn                  = cfg.mbuf_dyn;
    opt_mbuf_static               = cfg.mbuf_static;
    opt_mbuf_total                = cfg.mbuf_total;
    opt_hostbuf                   = cfg.hostbuf;
    opt_rtt_trace_v2              = cfg.rtt_trace_v2;
    opt_q4_fa_numerics            = cfg.q4_fa_numerics;
    opt_q4_fa_fixed_bc            = cfg.q4_fa_fixed_bc;
    opt_q4_indexer_numerics       = cfg.q4_indexer_numerics;
    opt_dma_bw_cfg                = cfg.dma_bw;
    g_test_inject_error_once.store(cfg.test_inject_error_once, std::memory_order_release);

    if (opt_q4_dsp_boundary) {
        GGML_LOG_INFO("ggml-hex: Q4 DSP boundary probe mode=%d for tagged DFlash ops\n", opt_q4_dsp_boundary);
    }
    if (opt_opbufstat) {
        ggml_hexagon_opbufstat_register();
        GGML_LOG_INFO("ggml-hex: opbuf stats enabled (GGML_HEXAGON_OPBUFSTAT=1): per-batch JSONL on stderr\n");
    }
    GGML_LOG_INFO("ggml-hex: split graph cache entries=%d (GGML_HEXAGON_GRAPH_CACHE_ENTRIES)\n",
                  opt_graph_cache_entries);
    if (cfg.has_mm_dense_hvx_override) {
        GGML_LOG_INFO("ggml-hex: dense HVX-first max rows = %d%s\n", opt_mm_dense_hvx_max_rows,
                      opt_mm_dense_hvx_max_rows <  0 ? " (auto)"      :
                      opt_mm_dense_hvx_max_rows == 0 ? " (disabled)"  : "");
    }
    if (!g_dma_pace_mode_explicit.load(std::memory_order_acquire)) {
        g_dma_pace_mode.store(opt_dma_bw_cfg.pace_mode, std::memory_order_release);
    }
    if (opt_dma_bw_cfg.pace_mode > 0 || opt_dma_bw_cfg.pace_force > 0) {
        GGML_LOG_INFO("ggml-hex: adaptive DMA pacing mode=%d l1=%u l2=%u force=%u sf=%d auto_max=%u\n",
                      opt_dma_bw_cfg.pace_mode, opt_dma_bw_cfg.pace_l1, opt_dma_bw_cfg.pace_l2,
                      opt_dma_bw_cfg.pace_force, opt_dma_bw_cfg.single_flight ? 1 : 0,
                      opt_dma_bw_cfg.auto_max_pace);
    }

    opt_ndev = std::min(cfg.devices.size(), (size_t) GGML_HEXAGON_MAX_SESSIONS);
    for (size_t i = 0; i < opt_ndev; ++i) {
        opt_device_configs[i] = cfg.devices[i];
    }

    // Emit one deterministic effective-config summary line.
    GGML_LOG_INFO("ggml-hex: %s\n", ggml_hexagon_config_format_summary(cfg).c_str());

    // Resolve domain info for all configured devices
    GGML_LOG_INFO("htp-probe discover begin\n");
    ggml_hexagon_discover_devices();
    GGML_LOG_INFO("htp-probe discover done\n");

    if (cfg.has_profile_override) {
        GGML_LOG_INFO("ggml-hex: Profiling mode %u : pmu-evt [ %s ]\n", opt_profile,
                      vec_to_str<uint32_t, 16>(opt_pmu_evt).c_str());
    }

    reg->context = new ggml_hexagon_registry(reg);
}

static const struct ggml_backend_reg_i ggml_backend_hexagon_reg_i = {
    /* .get_name         = */ ggml_backend_hexagon_reg_get_name,
    /* .get_device_count = */ ggml_backend_hexagon_reg_get_device_count,
    /* .get_device       = */ ggml_backend_hexagon_reg_get_device,
    /* .get_proc_address = */ ggml_backend_hexagon_get_proc_address,
};

ggml_backend_reg_t ggml_backend_hexagon_reg(void) {
    static bool initialized = false;

    static ggml_backend_reg reg = { /* .api_version = */ GGML_BACKEND_API_VERSION,
                                    /* .iface       = */ ggml_backend_hexagon_reg_i,
                                    /* .context     = */ NULL };

    try {
        static std::mutex           mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            GGML_LOG_INFO("htp-probe drv-init begin\n");
            auto nErr = htpdrv_init();
            GGML_LOG_INFO("htp-probe drv-init rc=0x%x\n", (unsigned) nErr);
            if (nErr != AEE_SUCCESS) {
                return NULL;
            }

            ggml_hexagon_init(&reg);
            initialized = true;
        }
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: backend registration failed: %s\n", exc.what());
        return NULL;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: backend registration failed: unknown exception\n");
        return NULL;
    }

    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_hexagon_reg)
