#define _USE_MATH_DEFINES

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <atomic>
#include <memory>
#include <chrono>
#include <mutex>
#include <thread>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <sstream>
#include <iomanip>
#include <unordered_set>
#include <map>
#include <unordered_map>
#include <optional>
#include <regex>
#include <queue>
#include <deque>
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <cstdarg>

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#       define NOMINMAX
#    endif
#    include <windows.h>
#    include <sal.h>
#else
#    include <semaphore.h>
#    include <unistd.h>
#endif

#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wlanguage-extension-token"
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wmicrosoft-enum-value"

#include <AEEStdErr.h>
#include <dspqueue.h>
#include <rpcmem.h>

#define GGML_COMMON_IMPL_CPP
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-common.h"
#include "ggml-hexagon.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "htp-opnode.h"
#include "htp/htp-ops.h"
#include "htp_iface.h"
#include "htp-drv.h"
#include "ggml-hexagon-oppoll.h"
#include "ggml-hexagon-wait.h"
#include "ggml-hexagon-rtt.h"
#include "ggml-hexagon-config.h"
#include "ggml-hexagon-graph-cache.h"
#include "ggml-hexagon-stage2-replay.h"
#include "ggml-hexagon-skel.h"
#include "htp-bw-controller.h"
#include "htp-repack.h"
#include "htp-common.h"
#include "htp-kparams.h"
#include "htp-fusion.h"
#include "htp-caps.h"
#include "htp/htp-slab-table.h"
#include "ggml-hexagon-elastic.h"

// Single-point immutable-at-init Hexagon backend configuration (populated in ggml_hexagon_init).
static ggml_hexagon_config g_hexagon_config;

// ---- P0 profiling & P1a mmap/batch counters (opt-in via LLAMA_MOE_RESIZE_PROFILE) ----
static bool hex_p0_profile() {
    static const bool on = [] {
        return g_hexagon_config.moe_resize_profile ||
               ggml_hexagon_cfg_resolve_bool_flag("LLAMA_MOE_RESIZE_PROFILE", false);
    }();
    return on;
}

static int64_t hex_p0_now_ns() {
#ifdef _WIN32
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000LL + ts.tv_nsec;
#endif
}

static void hex_p0_log(const char * fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[moe-p0-htp] %s\n", buf);
    fflush(stderr);
}

static std::atomic<uint64_t> g_p1a_live_mapped{0};
static std::atomic<uint64_t> g_p1a_peak_mapped{0};
static std::atomic<uint64_t> g_p1a_live_rpcmem{0};
static std::atomic<uint64_t> g_p1a_flushes{0};
static std::atomic<uint64_t> g_p1a_fit_flush{0};
static std::atomic<uint64_t> g_p1a_fit_empty_fail{0};
static std::atomic<uint64_t> g_p1a_batches{0};
static std::atomic<uint64_t> g_p1a_batch_ops{0};
static std::atomic<uint64_t> g_p1a_max_batch_ops{0};
static std::atomic<uint64_t> g_p1a_noop_flushes{0};
static std::atomic<uint64_t> g_p1a_max_batch_bufs{0};
static std::atomic<uint64_t> g_p1a_max_batch_tens{0};
static std::atomic<uint64_t> g_p1a_fit_ops{0};
static std::atomic<uint64_t> g_p1a_fit_bufs{0};
static std::atomic<uint64_t> g_p1a_fit_tens{0};
static std::atomic<uint64_t> g_p1a_fit_vmem{0};

static void p1a_note_map(int delta) {
    const uint64_t cur = delta > 0 ? g_p1a_live_mapped.fetch_add(1) + 1
                                   : (g_p1a_live_mapped.load() > 0 ? g_p1a_live_mapped.fetch_sub(1) - 1 : 0);
    uint64_t peak = g_p1a_peak_mapped.load(std::memory_order_relaxed);
    while (cur > peak && !g_p1a_peak_mapped.compare_exchange_weak(peak, cur)) {
    }
}

static const char * p1a_stats_json(char * buf, size_t n) {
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

static void p1a_dsp_mmap_json(remote_handle64 handle, char * buf, size_t n) {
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

// ---- M1/M2 slab binding side table ----
static std::mutex                                                      g_hexagon_slab_meta_mutex;
static std::unordered_map<const ggml_tensor *, ggml_hexagon_slab_meta> g_hexagon_slab_meta;
static std::atomic<uint64_t>                                           g_hexagon_slab_binding_gen{0};
// Bumped whenever a Hexagon shared buffer is freed, uncloned, or has its
// elastic DSP VA mapping altered, so cached compiled opbatches never retain a
// stale fd/base/fixed_va descriptor.
static std::atomic<uint64_t>                                           g_hexagon_buffer_gen{0};

bool ggml_hexagon_slab_meta_get(const ggml_tensor * t, ggml_hexagon_slab_meta * out) {
    if (!t || !out) return false;
    std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
    auto it = g_hexagon_slab_meta.find(t);
    if (it == g_hexagon_slab_meta.end()) return false;
    if (t->buffer != it->second.bind_buffer) {
        const void * stale_bind = it->second.bind_buffer;
        g_hexagon_slab_meta.erase(it);
        g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
        HEX_VERBOSE("ggml-hex: slab-bind dropped stale side-table entry %s (buffer %p != bind %p)\n",
                    t->name, (void *) t->buffer, (void *) (uintptr_t) stale_bind);
        return false;
    }
    *out = it->second;
    return true;
}

void ggml_hexagon_slab_meta_purge_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer) return;
    size_t n_dropped = 0;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        for (auto it = g_hexagon_slab_meta.begin(); it != g_hexagon_slab_meta.end(); ) {
            const ggml_hexagon_slab_meta & meta = it->second;
            bool match = (meta.bind_buffer == buffer);
            if (!match) {
                for (const void * b : meta.member_buffers) {
                    if (b == buffer) { match = true; break; }
                }
            }
            if (match) {
                it = g_hexagon_slab_meta.erase(it);
                ++n_dropped;
            } else {
                ++it;
            }
        }
    }
    if (n_dropped > 0) {
        g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
        HEX_VERBOSE("ggml-hex: slab side table purged %zu binding(s) on buffer free %p\n",
                    n_dropped, (void *) buffer);
    }
}

// ---- elastic extended/fixed map tracker (fail-closed) ----
struct ggml_hexagon_elastic_map {
    ggml_backend_buffer_t buffer = nullptr;
    uint64_t              va     = 0;
    uint64_t              size   = 0;
    bool                  direct_hap    = false;
    bool                  dsp_confirmed = false;
};

static std::mutex g_elastic_maps_mutex;
static std::unordered_map<int, ggml_hexagon_elastic_map> g_elastic_maps;

static void elastic_map_note_alloc(ggml_backend_buffer_t buffer, int fd, uint64_t size, uint64_t va) noexcept {
    try {
        if (!buffer || fd < 0) return;
        std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
        auto it = g_elastic_maps.find(fd);
        if (it != g_elastic_maps.end()) return;
        ggml_hexagon_elastic_map & m = g_elastic_maps[fd];
        m.buffer = buffer;
        m.va     = va;
        m.size   = size;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: elastic map tracker insert failed (fd %d); unmap will fail closed\n", fd);
    }
}

static bool elastic_map_confirm(int fd, ggml_backend_buffer_t buffer, uint64_t va, uint64_t size, bool direct_hap) {
    std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
    auto it = g_elastic_maps.find(fd);
    if (it == g_elastic_maps.end()) return false;
    if (it->second.buffer != buffer) return false;
    it->second.va            = va;
    it->second.size          = size;
    it->second.dsp_confirmed = true;
    if (!direct_hap && it->second.direct_hap) {
        HEX_VERBOSE("ggml-hex: map tracker fd=%d keeps direct-HAP authority (skel confirm ignored)\n", fd);
    } else {
        it->second.direct_hap = direct_hap;
    }
    g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    return true;
}

static bool elastic_map_set_va(int fd, ggml_backend_buffer_t buffer, uint64_t va, uint64_t size) {
    std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
    auto it = g_elastic_maps.find(fd);
    if (it == g_elastic_maps.end()) return false;
    if (it->second.buffer != buffer) return false;
    it->second.va   = va;
    it->second.size = size;
    g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    return true;
}

static bool elastic_map_lookup(int fd, ggml_backend_buffer_t buffer, ggml_hexagon_elastic_map * out) {
    std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
    auto it = g_elastic_maps.find(fd);
    if (it == g_elastic_maps.end()) return false;
    if (buffer && it->second.buffer != buffer) return false;
    *out = it->second;
    return true;
}

static bool elastic_map_has(int fd, ggml_backend_buffer_t buffer) {
    ggml_hexagon_elastic_map rec{};
    return elastic_map_lookup(fd, buffer, &rec);
}

static void elastic_map_erase(int fd) {
    std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
    if (g_elastic_maps.erase(fd) > 0) {
        g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    }
}

static void elastic_map_purge_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer) return;
    bool erased = false;
    std::lock_guard<std::mutex> lock(g_elastic_maps_mutex);
    for (auto it = g_elastic_maps.begin(); it != g_elastic_maps.end(); ) {
        if (it->second.buffer == buffer) {
            if (it->second.dsp_confirmed) {
                GGML_LOG_ERROR("ggml-hex: buffer freed with tracked DSP mapping fd=%d va=0x%llx size=%llu "
                        "(direct_hap=%d) still recorded; unmap was not confirmed\n",
                        it->first, (unsigned long long) it->second.va,
                        (unsigned long long) it->second.size, (int) it->second.direct_hap);
            }
            it = g_elastic_maps.erase(it);
            erased = true;
        } else {
            ++it;
        }
    }
    if (erased) {
        g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    }
}

static std::atomic<int32_t>  g_hexagon_nx_fuse_enabled{1};
static std::atomic<uint64_t> g_hexagon_mmid_nx_fusions{0};
static std::atomic<uint64_t> g_hexagon_mmid_slab_nx_fusions{0};

bool ggml_hexagon_slab_nx_fuse_enabled() {
    return g_hexagon_nx_fuse_enabled.load(std::memory_order_relaxed) != 0;
}

void ggml_hexagon_slab_note_nx_fusion(bool slab) {
    g_hexagon_mmid_nx_fusions.fetch_add(1, std::memory_order_relaxed);
    if (slab) {
        g_hexagon_mmid_slab_nx_fusions.fetch_add(1, std::memory_order_relaxed);
    }
}

using intvec  = std::vector<int>;
using uintvec = std::vector<unsigned int>;
using u32vec  = std::vector<uint32_t>;

static ggml_hexagon_device_config opt_device_configs[GGML_HEXAGON_MAX_SESSIONS];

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

static const char * htp_power_mode_to_str(int mode) {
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
static u32vec opt_pmu_evt { 0x3, 0x111, 0x100, 0x105, 0x240, 0x256, 0x7D, 0x8C };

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
static int                       opt_rtt_trace_v2 = 0;

static std::optional<std::regex> opt_opfilter; // regex of ops to not claim

// P1-I.1: Adaptive DMA transfer / bus-master pacing configuration & runtime mode
static htp_bw_config     opt_dma_bw_cfg;
static std::atomic<int>  g_dma_pace_mode{0};
static std::atomic<bool> g_dma_pace_mode_explicit{false};

// Opt-in one-shot non-fatal DSP error fault-injection hook (dormant = 0 by default).
// When armed to a valid non-fatal HTP_STATUS_* code (e.g. HTP_STATUS_VTCM_TOO_SMALL=5),
// the next healthy DSP opbatch response in flush_pending() atomically consumes the code
// and overrides rsp.status so stickiness (PR #469) and teardown recovery (PR #544) run
// through the exact production path.
static std::atomic<uint32_t> g_test_inject_error_once{0};

static inline uint32_t ggml_hexagon_consume_test_inject_error_once() {
    if (__builtin_expect(g_test_inject_error_once.load(std::memory_order_relaxed) == 0u, 1)) {
        return 0u;
    }
    return g_test_inject_error_once.exchange(0u, std::memory_order_acq_rel);
}

void ggml_hexagon_set_dma_pace_mode(int mode) {
    const int clamped = std::clamp(mode, 0, 3);
    g_dma_pace_mode.store(clamped, std::memory_order_release);
    g_dma_pace_mode_explicit.store(true, std::memory_order_release);
}

int ggml_hexagon_get_dma_pace_mode(void) {
    return g_dma_pace_mode.load(std::memory_order_acquire);
}

static const char * status_to_str(uint32_t status) {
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

static void ggml_hexagon_dump_op_exec(const char * sess_name, const htp_opnode & node, const uint32_t req_flags) {
    if (!opt_verbose) return;

    GGML_LOG_DEBUG("ggml-hex: %s execute-op %s|flags 0x%x\n",
                   sess_name, htp_format_op(node, HTP_OPFMT_EXEC).c_str(), req_flags);
}

static void ggml_hexagon_dump_op_supp(const char * sess_name, const struct ggml_tensor * op, bool supp) {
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

static void ggml_hexagon_dump_op_prof(const char * sess_name, uint32_t prof_mode, const htp_opnode & node, const htp_prof_desc & pd) {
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
    GGML_LOG_DEBUG("ggml-hex: %s profile-op %s|usec %u cycles %u start %u mhz %.1f%s\n",
                   sess_name, htp_format_op(node, HTP_OPFMT_PROF).c_str(), op_usec, op_cycles, pd.cycles_start, mhz, pmu_str);
}

static void ggml_hexagon_dump_batch_prof(const char * sess_name, uint32_t prof_mode, const htp_opbatch_rsp & rsp) {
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

static void ggml_hexagon_dump_trace_events(const char * sess_name, uint32_t prof_mode, const htp_opbatch_rsp & rsp,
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

static void ggml_hexagon_opbufstat_emit(const htp_opbatch_rsp & rsp) {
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

static void ggml_hexagon_opbufstat_register(void) {
    static bool registered = false;
    if (!registered) {
        atexit(ggml_hexagon_opbufstat_total);
        registered = true;
    }
}

// ** backend sessions

struct ggml_hexagon_opbatch;
struct ggml_hexagon_opqueue;
struct ggml_hexagon_shared_buffer;
struct ggml_hexagon_fence_buffer;
struct ggml_hexagon_session;
struct ggml_backend_hexagon_device_context;

struct ggml_hexagon_mdev_group {
    uint32_t idx   = 0;
    uint32_t count = 1;
    std::vector<std::unique_ptr<ggml_hexagon_session>> sessions;
};

struct ggml_backend_hexagon_comm_context {
    std::vector<ggml_backend_t> backends;
    size_t                      n_backends = 0;
    volatile uint32_t *         fence_slots[GGML_HEXAGON_MAX_SESSIONS] = {};
    ggml_tensor                 fence_tensors[GGML_HEXAGON_MAX_SESSIONS] = {};
};

struct ggml_hexagon_compiled_slice {
    uint32_t                  start_op = 0;
    std::vector<htp_buf_desc> h_bufs;
    std::vector<htp_tensor>   h_tens;
    std::vector<htp_op_desc>  h_ops;
};

struct ggml_hexagon_compiled_batch {
    std::vector<htp_buf_desc>                        h_bufs;
    std::vector<htp_tensor>                          h_tens;
    std::vector<htp_op_desc>                         h_ops;
    size_t                                           b_vmem = 0;
    mutable std::vector<ggml_hexagon_compiled_slice> suffix_slices;

    const ggml_hexagon_compiled_slice * get_or_build_suffix_slice(uint32_t start_op) const {
        if (start_op == 0 || start_op >= h_ops.size()) {
            return nullptr;
        }
        for (const auto & s : suffix_slices) {
            if (s.start_op == start_op) {
                return &s;
            }
        }
        ggml_hexagon_compiled_slice built;
        if (!ggml_hexagon_compact_compiled_slice(*this, start_op, built)) {
            return nullptr;
        }
        suffix_slices.push_back(std::move(built));
        return &suffix_slices.back();
    }
};

struct ggml_hexagon_cached_graph {
    std::vector<htp_opnode>                                    nodes;
    size_t                                                     node_count       = 0;
    ggml_hexagon_oppoll_hint                                   oppoll_hint{};
    ggml_hexagon_bw_decode_hint                                bw_hint{};
    bool                                                       has_moe_slot_map = false;
    bool                                                       has_dynamic_tree = false;
    bool                                                       compiled_valid   = false;
    std::vector<ggml_hexagon_compiled_batch>                   compiled_batches;
    std::vector<ggml_hexagon_moe_slot_map_ref<const ggml_tensor *>> moe_slot_map_nodes;

    size_t size() const { return node_count; }
};

struct ggml_hexagon_event {
    ggml_hexagon_session *                sess             = nullptr;
    ggml_hexagon_session *                fence_sess       = nullptr;
    ggml_backend_hexagon_device_context * owner_dev_ctx    = nullptr;
    ggml_backend_hexagon_device_context * recorded_dev_ctx = nullptr;
    volatile uint32_t *                   fence_slot       = nullptr;
    ggml_tensor                           fence_tensor     = {};
    uint32_t                              seq              = 0;
    uint64_t                              batch_seq        = 0;
    uint64_t                              recovery_gen     = 0;
    bool                                  use_batch_seq    = false;
};

// ** host-only RTT trace (GGML_HEXAGON_RTT_TRACE, schema ggml.hex.rtt.v1)
//
// v1 measures the wall-clock interval between the host handing a batch to
// dspqueue_write() and dspqueue_read() returning the matching rsp.seq.  It is
// an upper bound for DSP execution: it also contains host submit bookkeeping
// and queue wait.  It is NOT the pure DSP execution time.
//
// The slot struct and the JSON formatters live in ggml-hexagon-rtt.h so the
// v1/v2 wire format can be unit-tested on the host (tests/test-hexagon-rtt.cpp).
// v2 is opt-in via GGML_HEXAGON_RTT_TRACE_V2=1 and only appends fields.

static inline uint64_t ggml_hexagon_rtt_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

struct ggml_hexagon_rpcmem_block;   // defined below; session keeps a quarantine list

// Dedicated atomic fatal-error block passed as dspqueue error_callback context.
// Keeping it decoupled from ggml_hexagon_session guarantees that an asynchronous
// FastRPC callback never touches session fields (e.g. name, mdev.sessions) and,
// if dspqueue_close() fails on a dead DSP, we can safely retain this 8-byte block
// instead of deleting it while a callback could still be in-flight.
struct ggml_hexagon_dsp_fatal_state {
    std::atomic<bool>     fatal{false};
    std::atomic<uint32_t> err{0};
};

struct ggml_hexagon_session {
    std::string      name;
    remote_handle64  handle;
    dspqueue_t       queue;
    uint32_t         session_id;
    uint32_t         domain_id;
    uint64_t         queue_id;
    int              phys_idx;
    int              virt_idx;
    bool             valid_session;
    bool             valid_handle;
    bool             valid_queue;
    bool             valid_iface;

    ggml_hexagon_opbatch* op_batch;
    ggml_hexagon_opqueue* op_queue;

    std::unordered_map<int, std::unique_ptr<ggml_hexagon_shared_buffer>> cloned_buffers;
    std::unique_ptr<std::vector<std::shared_ptr<ggml_hexagon_rpcmem_block>>> quarantined_rpcmem;
    mutable std::mutex                                                   peers_mtx;
    std::unordered_set<ggml_hexagon_session *>                           virt_peers;
    std::unordered_set<ggml_hexagon_session *>                           phys_peers;

    uint32_t n_threads   = 0;
    uint32_t n_hvx       = 0;
    uint32_t n_hmx       = 0;
    mutable uint32_t capabilities = 0;
    mutable std::once_flag capabilities_once;
    uint64_t vtcm_size   = 0;
    size_t   max_vmem    = 0;
    uint32_t fence_seq   = 0;

    std::atomic<uint64_t> batch_req_seq{0};
    std::atomic<uint64_t> batch_rsp_seq{0};
    std::atomic<uint64_t> recovery_gen{0};
    std::atomic<uint32_t> last_error{HTP_STATUS_OK};
    std::atomic<bool>     sync_error_reported{false};
    std::unique_ptr<ggml_hexagon_dsp_fatal_state> dsp_fatal_state;
    std::atomic<bool>     quarantine_requires_leak{false};
    mutable std::mutex    flush_mtx;

    bool is_dsp_fatal() const {
        if (dsp_fatal_state && dsp_fatal_state->fatal.load(std::memory_order_acquire)) {
            return true;
        }
        for (const auto & sub : mdev.sessions) {
            if (sub && sub->is_dsp_fatal()) {
                return true;
            }
        }
        return false;
    }

    bool is_queue_quiesced(uint64_t * out_req = nullptr, uint64_t * out_rsp = nullptr) const {
        // Load rsp_seq BEFORE req_seq (acquire) so a concurrent submit cannot be missed.
        const uint64_t rsp_seq = batch_rsp_seq.load(std::memory_order_acquire);
        const uint64_t req_seq = batch_req_seq.load(std::memory_order_acquire);
        if (rsp_seq < req_seq) {
            if (out_req) *out_req = req_seq;
            if (out_rsp) *out_rsp = rsp_seq;
            return false;
        }
        for (const auto & sub : mdev.sessions) {
            if (sub && !sub->is_queue_quiesced(out_req, out_rsp)) {
                return false;
            }
        }
        return true;
    }

    uint32_t get_dsp_fatal_err() const {
        if (dsp_fatal_state && dsp_fatal_state->fatal.load(std::memory_order_acquire)) {
            return dsp_fatal_state->err.load(std::memory_order_acquire);
        }
        for (const auto & sub : mdev.sessions) {
            if (sub && sub->is_dsp_fatal()) {
                return sub->get_dsp_fatal_err();
            }
        }
        return 0;
    }

    bool has_error() const {
        if (is_dsp_fatal() || last_error.load(std::memory_order_acquire) > HTP_STATUS_OK) {
            return true;
        }
        for (const auto & sub : mdev.sessions) {
            if (sub && sub->has_error()) {
                return true;
            }
        }
        return false;
    }

    void mark_dsp_fatal(uint32_t err, const char * where) noexcept {
        last_error.store(HTP_STATUS_INTERNAL_ERR, std::memory_order_release);
        for (auto & sub : mdev.sessions) {
            if (sub) {
                sub->last_error.store(HTP_STATUS_INTERNAL_ERR, std::memory_order_release);
            }
        }
        if (dsp_fatal_state) {
            dsp_fatal_state->err.store(err, std::memory_order_release);
            if (!dsp_fatal_state->fatal.exchange(true, std::memory_order_acq_rel)) {
                GGML_LOG_ERROR("ggml-hex: %s fatal DSP error 0x%08x in %s (aborting pending/future waits)\n",
                               this->c_name(), (unsigned) err, where ? where : "unknown");
            }
        }
    }

    void set_nonfatal_error(uint32_t status) noexcept {
        if (status <= HTP_STATUS_OK) {
            status = HTP_STATUS_INTERNAL_ERR;
        }
        uint32_t expected = HTP_STATUS_OK;
        last_error.compare_exchange_strong(expected, status, std::memory_order_acq_rel);
        for (auto & sub : mdev.sessions) {
            if (sub) {
                uint32_t sub_expected = HTP_STATUS_OK;
                sub->last_error.compare_exchange_strong(sub_expected, status, std::memory_order_acq_rel);
            }
        }
    }

    // GGML_HEXAGON_OPPOLL=2 (auto).  n_tokens/poll_decode describe the graph
    // currently being enqueued; flush_batch() snapshots poll_decode per
    // response sequence (batch_spin) so a batch keeps the hint it was
    // submitted with, and sub-sessions inherit exactly that hint.  If an open
    // op batch already holds ops from an earlier graph, open_batch_poll is
    // ANDed in so a prefill+decode mix never spins.
    uint32_t n_tokens        = 0;
    bool     poll_decode     = false;
    bool     open_batch_poll = false;
    ggml_hexagon_seq_flag_ring<256> batch_spin;

    // P1-I.1: Per-session adaptive DMA transfer pacing controller
    htp_bw_controller bw_ctrl;
    bool     bw_decode            = false;
    bool     open_batch_bw_decode = false;
    ggml_hexagon_seq_flag_ring<256> batch_bw_decode;
    int      bw_last_logged_level = 0;

    // Host-only RTT trace.  Everything is inert when rtt_enabled == false:
    // no FILE, no ring allocation, no clock_gettime, no fprintf.
    bool        rtt_enabled    = false;
    FILE *      rtt_fp         = nullptr;
    std::string rtt_path;
    uint32_t    rtt_session_id = 0;
    uint64_t    rtt_dropped    = 0;
    std::unique_ptr<ggml_hexagon_rtt_slot[]> rtt_ring;

    // v2 (GGML_HEXAGON_RTT_TRACE_V2=1) graph attribution.  cur_graph_* is the
    // graph currently being enqueued (graph_compute entry).  batch_graph_* is
    // snapshotted when a batch opens, so a batch that spans several graphs is
    // attributed to the first graph (the one that opened it).  Nothing here is
    // touched unless rtt_enabled && opt_rtt_trace_v2.
    uint64_t cur_graph_uid         = 0;
    uint64_t cur_graph_prep_ns     = 0;
    uint32_t cur_graph_nodes       = 0;
    bool     cur_graph_cache_hit   = false;

    uint64_t batch_graph_uid       = 0;
    uint64_t batch_graph_prep_ns   = 0;
    uint32_t batch_graph_nodes     = 0;
    bool     batch_graph_cache_hit = false;

    uint64_t rtt_n_graphs     = 0;
    uint64_t rtt_n_cache_hits = 0;
    uint64_t rtt_prep_ns      = 0;
    std::unordered_set<uint64_t> rtt_unique_uids;

    void rtt_init();
    void rtt_close();
    void rtt_note_write(uint64_t seq, uint64_t t_write_ns, uint64_t t_write_ret_ns, uint32_t n_ops, uint32_t oppoll);
    void rtt_note_poll(uint64_t seq);
    void rtt_note_done(const htp_opbatch_rsp & rsp, uint64_t t_done_ns);

    // Per-split-uid prepared node cache. Capacity is fixed at session
    // construction from GGML_HEXAGON_GRAPH_CACHE_ENTRIES (default 512, clamped
    // 1..1024; =1 reproduces legacy single-slot cached_uid behavior; mdev
    // sub-sessions use 1). Bounded by both entry count and total cached nodes;
    // not thread-safe (graph_compute is serial per session).
    ggml_hexagon_graph_cache<ggml_hexagon_cached_graph> graph_cache;
    uint64_t                                            cached_slab_gen = 0;
    uint64_t                                            cached_buf_gen  = 0;
    std::vector<ggml_hexagon_compiled_batch> *          compile_sink    = nullptr;

    ggml_hexagon_mdev_group                mdev;
    ggml_backend_dev_t                     dev           = nullptr;
    ggml_backend_hexagon_device_context *  dev_ctx       = nullptr;
    ggml_hexagon_fence_buffer *            fence_buf     = nullptr;
    uint32_t                               profiler_mode = HTP_PROF_DISABLED;

    ggml_hexagon_session(const ggml_hexagon_device_config & config, ggml_backend_dev_t dev = nullptr, uint32_t mdev_idx = 0, uint32_t mdev_count = 0) noexcept(false);
    ~ggml_hexagon_session() noexcept(true);

    const char* c_name() const { return name.c_str(); }

    uint32_t query_capabilities() const {
        std::call_once(capabilities_once, [this] {
            uint32_t flags  = 0;
            const int caps_err = htp_iface_capabilities(handle, &flags);
            if (caps_err == AEE_SUCCESS) {
                capabilities = flags;
            } else {
                // A mixed host/skel deployment can load a skel that predates the query. Keep the
                // legacy unfused chain rather than assuming the new descriptor variant exists.
                capabilities = 0;
                HEX_VERBOSE("ggml-hex: %s skel capabilities unavailable (0x%x); ROWNORM fusion disabled\n",
                            this->c_name(), (unsigned) caps_err);
            }
        });
        return capabilities;
    }

    bool supports_compact_q3k() const {
        return query_capabilities() & HTP_CAP_BIT_Q3K_COMPACT;
    }

    void allocate(const ggml_hexagon_device_config & config) noexcept(false);
    void release() noexcept(true);

    uint8_t *   alloc_fence(uint32_t n_slots = 1);
    void        free_fence(void * ptr, uint32_t n_slots = 1);
    ggml_tensor make_fence_tensor(const volatile void * slot, uint32_t n_slots = 1) const;
    uint32_t    next_fence_seq() {
        if (++fence_seq == 0) fence_seq = 1;
        return fence_seq;
    }

    uint8_t *                                         mdev_fence_slot = nullptr;
    std::unordered_map<uint64_t, volatile uint32_t *> cpy_fence_slots;

    // Stage-2 HTP_OP_MOE_MAP_SLOTS early-break state (single-HTP only, consumed
    // by the synchronous resume loop inside ggml_backend_hexagon_graph_compute).
    bool     moe_miss_pending  = false;
    uint32_t moe_miss_node_idx = 0;

    void prepare_node_buffers(const htp_opnode & node);
    void enqueue_mdev_group();
    void enqueue_op(const htp_opnode & node);
    void enqueue_cpy(const ggml_tensor * src, ggml_tensor * dst, const ggml_tensor * sync_tensor = nullptr, uint32_t fence_seq = 0);
    void enqueue_fence(const ggml_tensor * sync_tensor, uint32_t fence_seq = 0, bool wait = true);
    void enqueue_allreduce(const ggml_tensor * dst, const std::vector<const ggml_tensor *> & src_tensors,
                           const std::vector<const ggml_tensor *> & sync_tensors, uint32_t rank, uint32_t n_ranks,
                           uint32_t fence_seq_entry = 0, uint32_t fence_seq_exit = 0);

    void start_batch();
    void flush_sync(bool all = true);
    void flush_sync_if_needed();
    void flush_async();
    void flush_batch(size_t min_ops = 1);
    void flush_batch_slice(uint32_t start_op, bool keep_batch);
    void flush_compiled_batch(const ggml_hexagon_compiled_batch & cb, uint32_t start_op = 0);
    void flush_peers();
    bool want_spin_for_next_seq(bool yield_cpu_poll = false) const;
    uint64_t min_batch_rsp_seq() const;
    int poll_one_self_response_locked(bool blocking, bool yield_cpu_poll = false);
    int poll_one_response_locked(bool blocking, bool yield_cpu_poll = false);
    void flush_pending(bool all = true, bool yield_cpu_poll = false);
    bool is_idle() const;

    static void record_p1a_batch_stats(uint64_t n_ops, uint64_t n_bufs, uint64_t n_tens) {
        g_p1a_batches.fetch_add(1, std::memory_order_relaxed);
        g_p1a_batch_ops.fetch_add(n_ops, std::memory_order_relaxed);
        uint64_t mx = g_p1a_max_batch_ops.load(std::memory_order_relaxed);
        while (n_ops > mx && !g_p1a_max_batch_ops.compare_exchange_weak(mx, n_ops)) {
        }
        mx = g_p1a_max_batch_bufs.load(std::memory_order_relaxed);
        while (n_bufs > mx && !g_p1a_max_batch_bufs.compare_exchange_weak(mx, n_bufs)) {
        }
        mx = g_p1a_max_batch_tens.load(std::memory_order_relaxed);
        while (n_tens > mx && !g_p1a_max_batch_tens.compare_exchange_weak(mx, n_tens)) {
        }
    }

    void snapshot_rtt_graph_v2() {
        if (this->rtt_enabled && opt_rtt_trace_v2) {
            this->batch_graph_uid       = this->cur_graph_uid;
            this->batch_graph_prep_ns   = this->cur_graph_prep_ns;
            this->batch_graph_nodes     = this->cur_graph_nodes;
            this->batch_graph_cache_hit = this->cur_graph_cache_hit;
        }
    }

    void prepare_batch_pacing(uint64_t seq, bool broadcast_subs, uint32_t & pace_ap, uint32_t & pace_flags) {
        this->sync_bw_mode();
        const bool bw_active    = this->bw_ctrl.is_active();
        const bool track_decode = (opt_oppoll == 2) || bw_active;

        // =2 auto / adaptive DMA pacing: snapshot this batch's decode classification
        // on the parent and (when flushing a live slice) on every sub-session that
        // will dspqueue_read() the same seq.
        if (track_decode) {
            const uint8_t spin = this->poll_decode ? 1 : 0;
            this->batch_spin.set(seq, spin);
            if (broadcast_subs) {
                for (auto & sub : this->mdev.sessions) {
                    sub->batch_spin.set(seq, spin);
                }
            }
        }
        if (bw_active && this->mdev.idx == 0) {
            this->batch_bw_decode.set(seq, this->bw_decode ? 1 : 0);
        }

        pace_ap    = bw_active ? this->bw_ctrl.desired_pace_ap(this->bw_decode)    : 0u;
        pace_flags = bw_active ? this->bw_ctrl.desired_pace_flags(this->bw_decode) : 0u;
    }

    void write_primary_opbatch(htp_opbatch_req & req, dspqueue_buffer & dbuf,
                               uint64_t seq, uint32_t n_ops,
                               uint32_t pace_ap, uint32_t pace_flags) {
        req.dma_pace_ap    = pace_ap;
        req.dma_pace_flags = pace_flags;

        HEX_VERBOSE("ggml-hex: %s queue-opbatch: %p size %u\n", this->c_name(), dbuf.ptr, dbuf.size);

        uint64_t rtt_t_write_ns = 0;
        if (this->rtt_enabled) {
            rtt_t_write_ns = ggml_hexagon_rtt_now_ns();
        }

        if (this->has_error()) {
            this->batch_spin.erase(seq);
            if (this->mdev.idx == 0) {
                this->batch_bw_decode.erase(seq);
            }
            return;
        }

        int err = dspqueue_write(this->queue, 0, 1, &dbuf, sizeof(req), (const uint8_t *) &req, DSPQUEUE_TIMEOUT);
        if (err != 0) {
            this->batch_spin.erase(seq);
            if (this->mdev.idx == 0) {
                this->batch_bw_decode.erase(seq);
            }
            this->mark_dsp_fatal((uint32_t) err, "dspqueue_write");
            return;
        }

        this->batch_req_seq.store(seq, std::memory_order_release);

        if (this->rtt_enabled) {
            this->rtt_note_write(seq, rtt_t_write_ns, ggml_hexagon_rtt_now_ns(),
                                 n_ops, (uint32_t) opt_oppoll);
        }

        // The next ops (if any) still belong to the graph that was just being
        // enqueued, so its combined hint describes the newly opened batch.
        this->open_batch_poll      = this->poll_decode;
        this->open_batch_bw_decode = this->bw_decode;
    }

    // Synchronize runtime DMA pacing mode without wiping the current graph split's
    // decode/prefill classification (`bw_decode` / `open_batch_bw_decode`).
    void sync_bw_mode() {
        const bool changed = this->bw_ctrl.sync_mode(g_dma_pace_mode.load(std::memory_order_acquire));
        if (changed || !this->bw_ctrl.is_active()) {
            this->bw_last_logged_level = 0;
        }
    }

    ggml_hexagon_shared_buffer * mmap_tensor(const ggml_tensor * t);
    bool clone_buffer(const ggml_hexagon_shared_buffer*);
    void release_buffer(const ggml_hexagon_shared_buffer*);
    void unclone_buffer(const ggml_hexagon_shared_buffer*);

    void add_peer(ggml_hexagon_session * peer) {
        std::lock_guard<std::mutex> lk(peers_mtx);
        if (this->phys_idx == peer->phys_idx) {
            virt_peers.insert(peer);
        } else {
            phys_peers.insert(peer);
        }
    }

    // Drain any remaining queued DSP responses and clear sticky non-fatal
    // error state once no ggml_backend handle is active on this session.
    // Returns true if the session is healthy and ready for reuse; returns
    // false (and marks fatal on transport/timeout failure) otherwise.
    bool drain_and_clear_nonfatal_error();
};

const char * htp_session_name(const struct ggml_hexagon_session * sess) { return sess->c_name(); }
size_t       htp_session_vtcm_size(const struct ggml_hexagon_session * sess) { return sess->vtcm_size; }
uint32_t     htp_session_n_hvx(const struct ggml_hexagon_session * sess) { return sess->n_hvx; }
uint32_t     htp_session_n_hmx(const struct ggml_hexagon_session * sess) { return sess->n_hmx; }
uint32_t     htp_session_mdev_count(const struct ggml_hexagon_session * sess) { return sess->mdev.count; }

bool htp_session_has_capability(const struct ggml_hexagon_session * sess, uint32_t cap) {
    if (!sess || (sess->query_capabilities() & cap) != cap) {
        return false;
    }
    for (const auto & sub : sess->mdev.sessions) {
        if (!sub || (sub->query_capabilities() & cap) != cap) {
            return false;
        }
    }
    return true;
}

// ** backend buffers

static std::mutex                                         g_session_lifecycle_mtx;
static std::vector<ggml_backend_hexagon_device_context *> g_dev_ctxs;

struct ggml_backend_hexagon_device_context {
    int                        dev_id;
    ggml_hexagon_device_config config;
    ggml_backend_dev_t         dev = nullptr;

    ggml_backend_buffer_type buffer_type       = {};
    ggml_backend_buffer_type host_buffer_type  = {};
    ggml_backend_buffer_type fence_buffer_type = {};
    ggml_backend_buffer_type alloc_only_buffer_type = {};

    std::unique_ptr<ggml_hexagon_session> sess;
    std::atomic<uint32_t>                 live_backends{0};
    std::atomic<uint32_t>                 live_buffers{0};
    std::atomic<uint32_t>                 live_events{0};
    std::atomic<uint32_t>                 live_borrows{0};

    ggml_backend_hexagon_device_context(int dev_id, const ggml_hexagon_device_config & config, ggml_backend_dev_t dev);
    ~ggml_backend_hexagon_device_context();

    const char * c_name() const { return config.name.c_str(); }

    bool is_quiescent_locked() const {
        return live_backends.load(std::memory_order_acquire) == 0 &&
               live_buffers.load(std::memory_order_acquire)  == 0 &&
               live_events.load(std::memory_order_acquire)   == 0 &&
               live_borrows.load(std::memory_order_acquire)  == 0;
    }

    static bool all_devices_quiescent_locked() {
        for (const auto * ctx : g_dev_ctxs) {
            if (ctx && !ctx->is_quiescent_locked()) {
                return false;
            }
        }
        return true;
    }

    // When all Hexagon devices are globally quiescent (zero backends, buffers,
    // events, and borrows across every device), reset every fatal session in a
    // single pass so multi-HTP peer sessions cannot leave stale cross-device
    // clones or block sibling devices from recreating after the first acquire.
    static void reset_all_fatal_sessions_locked() {
        if (!all_devices_quiescent_locked()) {
            return;
        }
        for (auto * ctx : g_dev_ctxs) {
            if (ctx && ctx->sess && ctx->sess->is_dsp_fatal()) {
                GGML_LOG_WARN("ggml-hex: %s recreating session after fatal DSP error 0x%08x\n",
                              ctx->c_name(), (unsigned) ctx->sess->get_dsp_fatal_err());
                ctx->sess.reset();
            }
        }
    }

    void recover_session_locked(bool allow_recreate) {
        if (allow_recreate) {
            reset_all_fatal_sessions_locked();
        }
        if (!sess) {
            return;
        }
        const bool dsp_fatal  = sess->is_dsp_fatal();
        const bool nonfatal   = !dsp_fatal && sess->has_error();
        const bool all_quiesc = all_devices_quiescent_locked();
        const auto action     = ggml_hexagon_plan_session_recovery(
                nonfatal, dsp_fatal,
                live_backends.load(std::memory_order_acquire),
                live_buffers.load(std::memory_order_acquire),
                live_events.load(std::memory_order_acquire),
                live_borrows.load(std::memory_order_acquire),
                all_quiesc);
        switch (action) {
            case ggml_hexagon_session_recovery_action::drain_and_clear_error:
                if (!sess->drain_and_clear_nonfatal_error() && allow_recreate &&
                    sess->is_dsp_fatal()) {
                    reset_all_fatal_sessions_locked();
                }
                break;
            case ggml_hexagon_session_recovery_action::recreate_session:
                if (allow_recreate) {
                    reset_all_fatal_sessions_locked();
                }
                break;
            case ggml_hexagon_session_recovery_action::none:
            case ggml_hexagon_session_recovery_action::keep_sticky_active:
            case ggml_hexagon_session_recovery_action::keep_fatal_referenced:
                break;
        }
    }

    ggml_hexagon_session * session_locked() {
        recover_session_locked(/*allow_recreate=*/true);
        if (!sess) {
            sess = std::make_unique<ggml_hexagon_session>(config, dev);
        }
        return sess.get();
    }

    struct scoped_session_borrow {
        ggml_backend_hexagon_device_context * ctx  = nullptr;
        ggml_hexagon_session *                sess = nullptr;

        scoped_session_borrow(ggml_backend_hexagon_device_context * c, ggml_hexagon_session * s)
            : ctx(c), sess(s) {}
        scoped_session_borrow(const scoped_session_borrow &) = delete;
        scoped_session_borrow & operator=(const scoped_session_borrow &) = delete;
        ~scoped_session_borrow() {
            if (ctx) {
                ctx->release_borrow();
            }
        }

        ggml_hexagon_session * get() const { return sess; }
        ggml_hexagon_session * operator->() const { return sess; }
    };

    scoped_session_borrow acquire_session_borrow() {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        ggml_hexagon_session * s = session_locked();
        live_borrows.fetch_add(1, std::memory_order_acq_rel);
        return scoped_session_borrow(this, s);
    }

    void release_borrow() {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        const uint32_t prev = live_borrows.fetch_sub(1, std::memory_order_acq_rel);
        GGML_ASSERT(prev > 0);
    }

    ggml_hexagon_session * acquire_session_for_backend() {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        ggml_hexagon_session * s = session_locked();
        live_backends.fetch_add(1, std::memory_order_acq_rel);
        return s;
    }

    void release_backend() {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        const uint32_t prev = live_backends.fetch_sub(1, std::memory_order_acq_rel);
        GGML_ASSERT(prev > 0);
        if (prev == 1) {
            // Drain/clear non-fatal sticky errors immediately at context teardown;
            // fatal sessions are recreated lazily on the next acquire once all
            // buffers/events/borrows are released so process shutdown does not respawn CDSP.
            recover_session_locked(/*allow_recreate=*/false);
        }
    }

    ggml_hexagon_session * acquire_session_for_buffer() {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        ggml_hexagon_session * s = session_locked();
        live_buffers.fetch_add(1, std::memory_order_acq_rel);
        return s;
    }

    void release_buffer_ref() {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        const uint32_t prev = live_buffers.fetch_sub(1, std::memory_order_acq_rel);
        GGML_ASSERT(prev > 0);
    }

    ggml_hexagon_session * acquire_session_for_event() {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        ggml_hexagon_session * s = session_locked();
        live_events.fetch_add(1, std::memory_order_acq_rel);
        return s;
    }

    void add_existing_event_ref() {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        live_events.fetch_add(1, std::memory_order_acq_rel);
    }

    void release_event_ref() {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        const uint32_t prev = live_events.fetch_sub(1, std::memory_order_acq_rel);
        GGML_ASSERT(prev > 0);
    }
};

struct ggml_backend_hexagon_buffer_type_context {
    ggml_backend_hexagon_buffer_type_context(const std::string & name, ggml_backend_hexagon_device_context * dev_ctx) {
        this->dev_ctx = dev_ctx;
        this->name    = name;
    }

    ggml_backend_hexagon_device_context * dev_ctx;
    std::string                           name;
};

// Pre-allocation compact marker. A tensor's `extra` field is shared with other
// backends, so an unallocated tensor must not be classified by arbitrary bits
// there. The mark API stores a unique token instead; buffer_init_tensor()
// consumes it and converts it into real HTP_TENSOR_* flags.
static std::mutex g_pending_compact_mutex;
static std::unordered_map<const struct ggml_tensor *, uintptr_t> g_pending_compact;
static std::atomic<size_t> g_pending_compact_count{0};
static std::atomic<uintptr_t> g_pending_compact_next{0};

static uintptr_t ggml_hexagon_pending_compact_token() {
    constexpr uintptr_t high_bit = (uintptr_t) 1 << (sizeof(uintptr_t) * 8 - 1);
    uintptr_t token = 0;
    do {
        token = g_pending_compact_next.fetch_add(1, std::memory_order_relaxed) + 1;
    } while (token == 0);
    return high_bit | token;
}

bool ggml_hexagon_tensor_is_pending_compact(const struct ggml_tensor * t) {
    if (!t || g_pending_compact_count.load(std::memory_order_relaxed) == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_pending_compact_mutex);
    const auto it = g_pending_compact.find(t);
    return it != g_pending_compact.end() && it->second != 0 && (uintptr_t) t->extra == it->second;
}

void ggml_hexagon_tensor_mark_pending_compact(struct ggml_tensor * t) {
    const uintptr_t token = ggml_hexagon_pending_compact_token();
    {
        std::lock_guard<std::mutex> lock(g_pending_compact_mutex);
        const auto inserted = g_pending_compact.emplace(t, token).second;
        if (inserted) {
            g_pending_compact_count.fetch_add(1, std::memory_order_relaxed);
        } else {
            g_pending_compact[t] = token;
        }
        t->extra = (void *) token;
    }
}

void ggml_hexagon_tensor_forget_pending_compact(struct ggml_tensor * t) {
    std::lock_guard<std::mutex> lock(g_pending_compact_mutex);
    if (g_pending_compact.erase(t) != 0) {
        g_pending_compact_count.fetch_sub(1, std::memory_order_relaxed);
    }
}

struct ggml_hexagon_rpcmem_block {
    uint8_t * base = nullptr;
    int       fd   = -1;
    size_t    size = 0;
    // Set when DSP unmap could not be confirmed and the quarantine vector
    // cannot retain another entry: leak backing RAM rather than freeing memory
    // that the CDSP may still DMA into (zero UAF, zero abort).
    std::atomic<bool> leak_on_destroy{false};

    std::unordered_set<ggml_hexagon_session *> mapped_clones;

    ggml_hexagon_rpcmem_block(size_t size) {
        g_p1a_live_rpcmem.fetch_add(1, std::memory_order_relaxed);
        base = (uint8_t *) rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size);
        if (!base) {
            g_p1a_live_rpcmem.fetch_sub(1, std::memory_order_relaxed);
            throw std::runtime_error("ggml-hex: rpcmem_alloc failed");
        }
        fd = rpcmem_to_fd(base);
        if (fd < 0) {
            rpcmem_free(base);
            base = nullptr;
            g_p1a_live_rpcmem.fetch_sub(1, std::memory_order_relaxed);
            throw std::runtime_error("ggml-hex: rpcmem_to_fd failed");
        }
        this->size = size;
    }

    ~ggml_hexagon_rpcmem_block() {
        if (base) {
            if (leak_on_destroy.load(std::memory_order_acquire)) {
                return;
            }
            const bool    prof = hex_p0_profile();
            const int64_t t0   = prof ? hex_p0_now_ns() : 0;
            rpcmem_free(base);
            g_p1a_live_rpcmem.fetch_sub(1, std::memory_order_relaxed);
            if (prof) {
                char st[512];
                hex_p0_log("{\"ev\":\"rpcmem-free\",\"bytes\":%zu,\"ns\":%lld,%s}",
                           size, (long long) (hex_p0_now_ns() - t0),
                           p1a_stats_json(st, sizeof(st)));
            }
        }
    }
};

struct ggml_hexagon_shared_buffer {
    ggml_hexagon_session *                     sess;
    std::shared_ptr<ggml_hexagon_rpcmem_block> mem;
    bool     mapped;
    bool     pinned;
    bool     extended;
    bool     dsp_munmap_failed = false;
    size_t   req_size = 0;
    uint64_t fixed_va { 0 };
    bool     fixed_va_ext { true };
    bool     use_32bit_mapping { false };

    const char * c_name() const { return sess->c_name(); }
    uint8_t *    base()   const { return mem ? mem->base : nullptr; }
    size_t       size()   const { return mem ? mem->size : 0;  }
    int          fd()     const { return mem ? mem->fd   : -1; }

    void mmap(bool extended = false) {
        if (!this->mem)   return;
        if (this->mapped) return;

        GGML_ASSERT(!this->pinned || !extended);

        if (this->fixed_va) {
            extended = this->fixed_va_ext;
        }
        this->extended = extended;
        fastrpc_map_flags flags = this->pinned ? FASTRPC_MAP_FD : (extended ? FASTRPC_MAP_FD_DELAYED_EXTENDED : FASTRPC_MAP_FD_DELAYED);

        const bool    prof    = hex_p0_profile();
        const int64_t t0      = prof ? hex_p0_now_ns() : 0;
        const int64_t t_fixed = this->fixed_va ? hex_p0_now_ns() : 0;
        int err = fastrpc_mmap(sess->domain_id, fd(), (void *) base(), 0, size(), flags);
        if (this->fixed_va) {
            GGML_LOG_INFO("ggml-hex: %s fastrpc-mmap FIXED addr=%p fixed_va=0x%llx size=%zu flags=%d err=0x%08x ns=%lld\n",
                    sess->c_name(), (void *) base(), (unsigned long long) this->fixed_va,
                    size(), (int) flags, (unsigned) err, (long long) (hex_p0_now_ns() - t_fixed));
        }
        if (err != 0) {
            if (ggml_hexagon_is_fatal_fastrpc_err(err)) {
                sess->mark_dsp_fatal((uint32_t) err, "fastrpc_mmap");
            }
            GGML_LOG_ERROR("ggml-hex: %s buffer mapping failed : domain_id %d size %zu fd %d error 0x%08x\n", sess->c_name(),
                    sess->domain_id, size(), fd(), (unsigned) err);
            if (!this->pinned) {
                GGML_LOG_ERROR("ggml-hex: %s possibly out of IOVA space, try --no-host\n", sess->c_name());
            }
            throw std::runtime_error("ggml-hex: fastrpc_mmap failed (see log for details)");
        }

        HEX_VERBOSE("ggml-hex: %s mapped buffer: base %p size %zu fd %d pinned %u extended %u\n",
                sess->c_name(), (void *) base(), size(), fd(), pinned, extended);

        this->mapped = true;
        p1a_note_map(+1);
        if (prof) {
            char st[512];
            hex_p0_log("{\"ev\":\"fastrpc-mmap\",\"sess\":\"%s\",\"bytes\":%zu,"
                       "\"pinned\":%d,\"extended\":%d,\"ns\":%lld,%s}",
                       sess->c_name(), size(), (int) pinned, (int) extended,
                       (long long) (hex_p0_now_ns() - t0), p1a_stats_json(st, sizeof(st)));
        }
    }

    void unmap() {
        if (!this->mapped) return;
        g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);

        const bool    prof = hex_p0_profile();
        const int64_t t0   = prof ? hex_p0_now_ns() : 0;
        if (!this->pinned && mem) {
            if (sess->is_dsp_fatal()) {
                this->dsp_munmap_failed = true;
                GGML_LOG_ERROR("ggml-hex: %s DSP munmap skipped fd=%d: DSP session is already fatal; "
                        "quarantining rpcmem (not freeing, not reusing fd)\n",
                        sess->c_name(), fd());
                return;
            }
            const int dsp_err = htp_iface_munmap(sess->handle, fd());
            if (dsp_err != AEE_SUCCESS) {
                if (ggml_hexagon_is_fatal_fastrpc_err(dsp_err)) {
                    sess->mark_dsp_fatal((uint32_t) dsp_err, "unmap htp_iface_munmap");
                }
                this->dsp_munmap_failed = true;
                GGML_LOG_ERROR("ggml-hex: %s DSP munmap failed fd=%d err=0x%x; "
                        "quarantining rpcmem (not freeing, not reusing fd)\n",
                        sess->c_name(), fd(), (unsigned) dsp_err);
                return;
            }
        }

        if (mem) {
            fastrpc_munmap(sess->domain_id, fd(), (void *) base(), size());
        }

        HEX_VERBOSE("ggml-hex: %s unmapped buffer: base %p size %zu fd %d\n", sess->c_name(),
                (void *) base(), size(), fd());

        this->mapped = false;
        p1a_note_map(-1);
        if (prof) {
            char st[512];
            hex_p0_log("{\"ev\":\"fastrpc-munmap\",\"sess\":\"%s\",\"bytes\":%zu,"
                       "\"pinned\":%d,\"ns\":%lld,%s}",
                       sess->c_name(), size(), (int) pinned,
                       (long long) (hex_p0_now_ns() - t0), p1a_stats_json(st, sizeof(st)));
        }
    }

    void alloc(size_t size) {
        if (this->mem) return;

        const bool     prof = hex_p0_profile();
        const int64_t  t0   = prof ? hex_p0_now_ns() : 0;
        this->mem = std::make_shared<ggml_hexagon_rpcmem_block>(size);
        if (prof) {
            char st[512];
            hex_p0_log("{\"ev\":\"rpcmem-alloc\",\"sess\":\"%s\",\"req_bytes\":%zu,"
                       "\"alloc_bytes\":%zu,\"pinned\":%d,\"ns\":%lld,%s}",
                       sess->c_name(), req_size, this->size(), (int) pinned,
                       (long long) (hex_p0_now_ns() - t0), p1a_stats_json(st, sizeof(st)));
        }

        HEX_VERBOSE("ggml-hex: %s allocated buffer: base %p size %zu fd %d pinned %d\n", sess->c_name(),
                    (void *) base(), this->size(), fd(), (int) pinned);
        if (this->pinned) {
            mmap();
        }
    }

    void free() {
        unmap();
        if (this->dsp_munmap_failed) {
            if (mem) {
                bool stored = false;
                if (sess && sess->quarantined_rpcmem) {
                    auto & q = *sess->quarantined_rpcmem;
                    if (q.size() < q.capacity()) {
                        q.push_back(std::move(mem));
                        stored = true;
                    }
                }
                if (!stored && mem) {
                    // Quarantine list reached capacity: intentionally leak the
                    // backing block and mark session fatal (no rpcmem_free UAF,
                    // no heap allocation, no process abort).
                    mem->leak_on_destroy.store(true, std::memory_order_release);
                    if (sess) {
                        sess->quarantine_requires_leak.store(true, std::memory_order_relaxed);
                        sess->mark_dsp_fatal(GGML_HEXAGON_AEE_EBADSTATE, "quarantine list overflow");
                    }
                    GGML_LOG_ERROR("ggml-hex: %s quarantine list full; leaking unconfirmed DSP mapping fd=%d size=%zu\n",
                                   sess ? sess->c_name() : "HTP", mem->fd, mem->size);
                }
            }
            this->mem = nullptr;
            HEX_VERBOSE("ggml-hex: %s quarantined buffer (DSP unmap unconfirmed) fd released to session leak list\n",
                    sess ? sess->c_name() : "HTP");
            return;
        }
        // The memory is freed when the shared_ptr refcount drops to 0.
        HEX_VERBOSE("ggml-hex: %s release ref on buffer: base %p size %zu fd %d\n", sess->c_name(),
                    (void *) base(), size(), fd());
        this->mem  = nullptr;
    }

    ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, size_t size, bool pinned = false, bool allow_extended = true) {
        this->sess     = sess;
        this->mapped   = false;
        this->pinned   = pinned;
        this->extended = false;
        this->req_size = size;
        this->use_32bit_mapping = !allow_extended;

        // Size adjustment inside the buffer class: 4K aligned data size + 4K guard page
        size_t guard_offset = (size + 4095) & ~4095;
        size_t total_size   = guard_offset + 4096;
        if (!pinned && opt_dma64 && allow_extended) {
            constexpr size_t extended_align = 2 * 1024 * 1024;
            total_size = (total_size + extended_align - 1) & ~(extended_align - 1);
        }

        alloc(total_size);
    }

    // Clone constructor for cross-session mapping
    ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, const ggml_hexagon_shared_buffer & other) {
        this->sess              = sess;
        this->mem               = other.mem;
        this->mapped            = false;
        this->pinned            = other.pinned;
        this->extended          = other.extended;
        this->use_32bit_mapping = other.use_32bit_mapping;
    }

    ~ggml_hexagon_shared_buffer() {
        free();
    }
};

struct ggml_hexagon_fence_buffer : public ggml_hexagon_shared_buffer {
    uint32_t              slot_count = 0;
    uint32_t              slot_head  = 0;
    std::vector<uint32_t> free_slots;
    ggml_backend_buffer   backend_buffer{};

    ggml_hexagon_fence_buffer(ggml_hexagon_session * sess, ggml_backend_buffer_type_t buft, size_t size)
        : ggml_hexagon_shared_buffer(sess, size, false /* pinned */, false /* allow_extended */),
          slot_count(size / HTP_FENCE_SLOT_SIZE),
          slot_head(0) {
        backend_buffer.buft    = buft;
        backend_buffer.context = static_cast<ggml_hexagon_shared_buffer *>(this);
        backend_buffer.size    = size;
        mmap(false);
    }

    uint8_t * alloc_slot(uint32_t n_slots = 1) {
        uint8_t * ptr = nullptr;
        if (n_slots == 1 && !free_slots.empty()) {
            uint32_t slot = free_slots.back();
            free_slots.pop_back();
            ptr = base() + (size_t) slot * HTP_FENCE_SLOT_SIZE;
        } else if (slot_head + n_slots <= slot_count) {
            uint32_t slot = slot_head;
            slot_head += n_slots;
            ptr = base() + (size_t) slot * HTP_FENCE_SLOT_SIZE;
        }
        if (ptr) {
            memset(ptr, 0, (size_t) n_slots * HTP_FENCE_SLOT_SIZE);
        }
        return ptr;
    }

    void free_slot(void * ptr, uint32_t n_slots = 1) {
        if (!ptr) return;
        uint32_t slot = ((uint8_t *) ptr - base()) / HTP_FENCE_SLOT_SIZE;
        for (uint32_t i = 0; i < n_slots; i++) {
            free_slots.push_back(slot + i);
        }
    }
};

inline uint8_t * ggml_hexagon_session::alloc_fence(uint32_t n_slots) {
    uint8_t * ptr = fence_buf->alloc_slot(n_slots);
    GGML_ASSERT(ptr);
    return ptr;
}

inline void ggml_hexagon_session::free_fence(void * ptr, uint32_t n_slots) {
    if (fence_buf) {
        fence_buf->free_slot(ptr, n_slots);
    }
}

inline ggml_tensor ggml_hexagon_session::make_fence_tensor(const volatile void * slot, uint32_t n_slots) const {
    ggml_tensor t {};
    t.buffer = &this->fence_buf->backend_buffer;
    t.extra  = (void *) (uintptr_t) HTP_TENSOR_FENCE;
    t.data   = const_cast<void *>(slot);
    t.type   = GGML_TYPE_I8;
    t.ne[0]  = HTP_FENCE_SLOT_SIZE;
    t.ne[1]  = (int64_t) n_slots;
    t.ne[2]  = 1;
    t.ne[3]  = 1;
    t.nb[0]  = 1;
    t.nb[1]  = HTP_FENCE_SLOT_SIZE;
    t.nb[2]  = t.nb[1] * t.ne[1];
    t.nb[3]  = t.nb[2];
    t.op     = GGML_OP_NONE;
    return t;
}

static bool hex_trace_buffer() {
    return g_hexagon_config.trace_buf;
}

static void ggml_backend_hexagon_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (hex_trace_buffer()) {
        GGML_LOG_INFO("ggml-hex: TRACE buffer-free buffer=%p ctx=%p sess=%p mem=%p base=%p size=%zu mapped=%d\n",
                (void *) buffer, (void *) sbuf,
                sbuf ? (void *) sbuf->sess : nullptr,
                sbuf ? (void *) sbuf->mem.get() : nullptr,
                sbuf ? (void *) sbuf->base() : nullptr,
                sbuf ? sbuf->size() : 0,
                sbuf ? (int) sbuf->mapped : -1);
    }
    {
        ggml_hexagon_elastic_map rec;
        if (elastic_map_lookup(sbuf->fd(), buffer, &rec) && rec.direct_hap && rec.dsp_confirmed) {
            sbuf->dsp_munmap_failed = true;
            if (sbuf->sess) {
                sbuf->sess->quarantine_requires_leak.store(true, std::memory_order_relaxed);
            }
            GGML_LOG_ERROR("ggml-hex: freeing buffer fd=%d with unconfirmed direct-HAP mapping va=0x%llx; "
                    "quarantining backing (leak, no UAF)\n",
                    sbuf->fd(), (unsigned long long) rec.va);
        }
    }
    ggml_hexagon_slab_meta_purge_buffer(buffer);
    elastic_map_purge_buffer(buffer);
    auto * dev_ctx = sbuf->sess ? sbuf->sess->dev_ctx : nullptr;
    sbuf->sess->unclone_buffer(sbuf);
    g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    delete sbuf;
    if (dev_ctx) {
        dev_ctx->release_buffer_ref();
    }
}

static void * ggml_backend_hexagon_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    return sbuf->base();
}

static size_t ggml_hexagon_tiled_row_size(ggml_type type, int64_t ne0, bool compact) {
    return compact ? htp_q3k_compact_slab_size((uint32_t) ne0) / 32 :
        htp_tiled_row_size(type, hex_round_up(ne0, 32));
}

static size_t ggml_hexagon_expert_slot_size(const ggml_tensor * tensor) {
    return ggml_hexagon_tiled_row_size(tensor->type, tensor->ne[0], ggml_hexagon_tensor_is_q3k_compact(tensor)) *
        hex_round_up(tensor->ne[1], 32);
}

static enum ggml_status ggml_backend_hexagon_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    auto sess = sbuf->sess;

    HEX_VERBOSE("ggml-hex: %s init-tensor %s : base %p data %p nbytes %zu\n", sess->c_name(),
                tensor->name, (void *) sbuf->base(), tensor->data, ggml_nbytes(tensor));

    // Capture the compact state (including a pending token) before consuming
    // the mark. The token is not a flag word; it is converted to the real
    // HTP_TENSOR_Q3K_COMPACT bit after `extra` is cleared.
    const bool compact = ggml_hexagon_tensor_is_q3k_compact(tensor);
    ggml_hexagon_tensor_forget_pending_compact(tensor);
    tensor->extra = nullptr;

    // Runtime MoE expert slots are uploaded pre-tiled (see upload_moe_expert):
    // mark them up-front so graph repacking leaves them alone and the op
    // encoding uses the tiled layout.
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer->buft->context)->dev_ctx;
    if (buffer->buft == &dev_ctx->alloc_only_buffer_type && htp_is_tiled_weight_type(tensor->type)) {
        ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
        if (compact) {
            ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_Q3K_COMPACT);
        }
        if (tensor->view_src) {
            const size_t raw_stride   = ggml_row_size(tensor->type, tensor->ne[0]) * tensor->ne[1];
            const size_t tiled_stride = ggml_hexagon_expert_slot_size(tensor);
            GGML_ASSERT(raw_stride && tensor->view_offs % raw_stride == 0);
            tensor->data = (uint8_t *) tensor->view_src->data + (tensor->view_offs / raw_stride) * tiled_stride;
        }
    } else if (compact && buffer->buft == &dev_ctx->buffer_type && tensor->type == GGML_TYPE_Q3_K) {
        // Resident single-file MoE Q3_K expert tensor: retain HTP_TENSOR_Q3K_COMPACT
        // without HTP_TENSOR_TILED so buffer_set_tensor copies raw GGUF bytes and
        // ggml_hexagon_tensor_repack_with_buf repacks all slices into Q3_K_COMPACT
        // layout on first graph execution.
        ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_Q3K_COMPACT | HTP_TENSOR_WEIGHT);
    }

    return GGML_STATUS_SUCCESS;
}

static bool ggml_hexagon_buffer_is_alloc_only(ggml_backend_buffer_t buffer) {
    if (!buffer || !buffer->buft || !buffer->buft->context) {
        return false;
    }
    auto * bt_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer->buft->context);
    return bt_ctx && buffer->buft == &bt_ctx->dev_ctx->alloc_only_buffer_type;
}

static void ggml_hexagon_unpack_tensor_bytes(void * data, const ggml_tensor * tiled_base, size_t offset, size_t size) {
    const uint32_t flags = ggml_hexagon_tensor_get_flags(tiled_base);
    if (flags & HTP_TENSOR_Q3K_COMPACT) {
        htp_unpack_q3k_compact(data, tiled_base, offset, size);
    } else {
        htp_unpack_tensor_tiled(data, tiled_base, offset, size);
    }
}

static void ggml_hexagon_write_tensor_bytes(ggml_backend_buffer_t buffer,
                                            ggml_tensor *         tensor,
                                            const void *          data,
                                            size_t                offset,
                                            size_t                size) {
    if (size == 0) {
        return;
    }
    // Pre-tiled alloc-only MoE expert banks stay tiled across uploads so graph
    // repacking never packs them a second time.
    if (ggml_hexagon_buffer_is_alloc_only(buffer)) {
        memcpy((char *) tensor->data + offset, data, size);
        return;
    }

    size_t tiled_offs = 0;
    ggml_tensor * tiled_base = const_cast<ggml_tensor *>(ggml_hexagon_tensor_find_tiled_base(tensor, &tiled_offs));
    if (!tiled_base) {
        memcpy((char *) tensor->data + offset, data, size);
        return;
    }

    const size_t base_nbytes = ggml_nbytes(tiled_base);
    if (tensor == tiled_base && offset == 0 && size == base_nbytes) {
        // Full re-upload of a previously tiled weight: clear HTP_TENSOR_TILED and
        // invalidate cached graphs so subsequent reads see raw bytes and the next
        // MUL_MAT repacks cleanly once.
        ggml_hexagon_tensor_clear_flags(tiled_base, HTP_TENSOR_TILED);
        g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
        memcpy((char *) tiled_base->data, data, size);
        return;
    }

    // Partial re-upload or write through a view over a tiled tensor: materialize
    // logical bytes first, patch the target range, and return the base to raw layout.
    GGML_ASSERT(tiled_offs + offset + size <= base_nbytes);
    std::vector<uint8_t> raw(base_nbytes);
    ggml_hexagon_unpack_tensor_bytes(raw.data(), tiled_base, 0, base_nbytes);
    memcpy(raw.data() + tiled_offs + offset, data, size);
    memcpy((char *) tiled_base->data, raw.data(), base_nbytes);
    ggml_hexagon_tensor_clear_flags(tiled_base, HTP_TENSOR_TILED);
    g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
}

static void ggml_backend_hexagon_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                   ggml_tensor *         tensor,
                                                   const void *          data,
                                                   size_t                offset,
                                                   size_t                size) {
    try {
        auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
        auto sess = sbuf->sess;

        sess->flush_sync_if_needed();

        if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_WEIGHT);
        }

        HEX_VERBOSE("ggml-hex: %s set-tensor %s : data %p offset %zu size %zu usage %d flags 0x%x\n",
            sess->c_name(), tensor->name, data, offset, size, (int) buffer->usage, ggml_hexagon_tensor_get_flags(tensor));

        ggml_hexagon_write_tensor_bytes(buffer, tensor, data, offset, size);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: buffer_set_tensor failed: %s\n", exc.what());
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: buffer_set_tensor failed: unknown exception\n");
    }
}

static void ggml_backend_hexagon_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                   const ggml_tensor *   tensor,
                                                   void *                data,
                                                   size_t                offset,
                                                   size_t                size) {
    try {
        auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
        auto sess = sbuf->sess;

        sess->flush_sync_if_needed();

        const uint32_t flags = ggml_hexagon_tensor_get_flags(tensor);

        HEX_VERBOSE("ggml-hex: %s get-tensor %s : data %p offset %zu size %zu usage %d flags 0x%x\n",
                sess->c_name(), tensor->name, data, offset, size, (int) buffer->usage, flags);

        size_t tiled_offs = 0;
        const ggml_tensor * tiled_base = ggml_hexagon_tensor_find_tiled_base(tensor, &tiled_offs);
        if (!tiled_base) {
            memcpy(data, (const char *) tensor->data + offset, size);
            return;
        }

        ggml_hexagon_unpack_tensor_bytes(data, tiled_base, tiled_offs + offset, size);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: buffer_get_tensor failed: %s\n", exc.what());
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: buffer_get_tensor failed: unknown exception\n");
    }
}

static bool ggml_backend_hexagon_buffer_cpy_tensor(ggml_backend_buffer_t      buffer,
                                                   const struct ggml_tensor * src,
                                                   struct ggml_tensor *       dst) {
    // we might optimize this later, for now take the slow path (ie get/set_tensor)
    return false;

    GGML_UNUSED(buffer);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
}

static void ggml_backend_hexagon_buffer_set_tensor_2d(ggml_backend_buffer_t buffer,
                                                      ggml_tensor *         tensor,
                                                      const void *          data,
                                                      size_t                offset,
                                                      size_t                size,
                                                      size_t                n_copies,
                                                      size_t                stride_tensor,
                                                      size_t                stride_data) {
    try {
        auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
        auto sess = sbuf->sess;

        sess->flush_sync_if_needed();

        if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_WEIGHT);
        }

        HEX_VERBOSE("ggml-hex: %s set-tensor-2d %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d flags 0x%x\n",
                    sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, (int) buffer->usage, ggml_hexagon_tensor_get_flags(tensor));

        if (n_copies == 0 || size == 0) {
            return;
        }

        if (!ggml_hexagon_buffer_is_alloc_only(buffer)) {
            size_t tiled_offs = 0;
            ggml_tensor * tiled_base = const_cast<ggml_tensor *>(ggml_hexagon_tensor_find_tiled_base(tensor, &tiled_offs));
            if (tiled_base) {
                const size_t base_nbytes = ggml_nbytes(tiled_base);
                const size_t span_end = tiled_offs + offset + (n_copies - 1) * stride_tensor + size;
                GGML_ASSERT(span_end <= base_nbytes);
                std::vector<uint8_t> raw(base_nbytes);
                const bool full_overwrite = (tensor == tiled_base && offset == 0 &&
                                             stride_tensor == size && n_copies * size == base_nbytes);
                if (!full_overwrite) {
                    ggml_hexagon_unpack_tensor_bytes(raw.data(), tiled_base, 0, base_nbytes);
                }
                for (size_t i = 0; i < n_copies; i++) {
                    memcpy(raw.data() + tiled_offs + offset + i * stride_tensor, (const uint8_t *) data + i * stride_data, size);
                }
                memcpy((char *) tiled_base->data, raw.data(), base_nbytes);
                ggml_hexagon_tensor_clear_flags(tiled_base, HTP_TENSOR_TILED);
                g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
                return;
            }
        }

        for (size_t i = 0; i < n_copies; i++) {
            memcpy((uint8_t *) tensor->data + offset + i * stride_tensor, (const uint8_t *) data + i * stride_data, size);
        }
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: buffer_set_tensor_2d failed: %s\n", exc.what());
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: buffer_set_tensor_2d failed: unknown exception\n");
    }
}

static void ggml_backend_hexagon_buffer_get_tensor_2d(ggml_backend_buffer_t buffer,
                                                      const ggml_tensor *   tensor,
                                                      void *                data,
                                                      size_t                offset,
                                                      size_t                size,
                                                      size_t                n_copies,
                                                      size_t                stride_tensor,
                                                      size_t                stride_data) {
    auto * sbuf = buffer ? static_cast<ggml_hexagon_shared_buffer *>(buffer->context) : nullptr;
    auto * sess = sbuf ? sbuf->sess : nullptr;
    if (!sess) {
        return;
    }
    try {
        sess->flush_sync_if_needed();

        HEX_VERBOSE("ggml-hex: %s get-tensor-2d %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                    sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, (int) buffer->usage);

        size_t tiled_offs = 0;
        const ggml_tensor * tiled_base = ggml_hexagon_tensor_find_tiled_base(tensor, &tiled_offs);
        if (!tiled_base) {
            for (size_t i = 0; i < n_copies; i++) {
                memcpy((uint8_t *)data + i * stride_data, (const uint8_t *)tensor->data + offset + i * stride_tensor, size);
            }
            return;
        }

        if (n_copies == 0 || size == 0) {
            return;
        }

        const size_t temp_size     = (n_copies - 1) * stride_tensor + size;
        const size_t logical_off   = tiled_offs + offset;
        const uint32_t base_flags  = ggml_hexagon_tensor_get_flags(tiled_base);
        GGML_ASSERT((logical_off + temp_size) <= ggml_nbytes(tiled_base));
        if (base_flags & HTP_TENSOR_Q3K_COMPACT) {
            const size_t row_size_bytes = ggml_row_size(tiled_base->type, tiled_base->ne[0]);
            const size_t slice_size     = (size_t) tiled_base->ne[1] * row_size_bytes;
            const size_t slice_offset   = logical_off % slice_size;
            GGML_ASSERT((slice_offset % row_size_bytes) == 0 && "offset must be aligned to row boundary");
            GGML_ASSERT((temp_size % row_size_bytes)    == 0 && "temp_size must be a multiple of row size");
        }

        std::vector<uint8_t> temp_buf(temp_size);
        ggml_hexagon_unpack_tensor_bytes(temp_buf.data(), tiled_base, logical_off, temp_size);

        for (size_t i = 0; i < n_copies; i++) {
            memcpy((uint8_t *) data + i * stride_data, temp_buf.data() + i * stride_tensor, size);
        }
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s get-tensor-2d failed: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        if (data && size > 0) {
            for (size_t i = 0; i < n_copies; ++i) {
                memset(static_cast<uint8_t *>(data) + i * stride_data, 0, size);
            }
        }
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s get-tensor-2d failed: unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        if (data && size > 0) {
            for (size_t i = 0; i < n_copies; ++i) {
                memset(static_cast<uint8_t *>(data) + i * stride_data, 0, size);
            }
        }
    }
}

static void ggml_backend_hexagon_buffer_set_tensor_n(ggml_backend_buffer_t buffer,
                                                     struct ggml_tensor * const * tensors,
                                                     const void * const * data,
                                                     const size_t * offsets,
                                                     const size_t * sizes,
                                                     size_t n_tensors) {
    try {
        const bool is_weights = ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
        auto sess = sbuf->sess;

        sess->flush_sync_if_needed();

        for (size_t i = 0; i < n_tensors; i++) {
            if (sizes[i] == 0) {
                continue;
            }
            if (is_weights) {
                ggml_hexagon_tensor_set_flags(tensors[i], HTP_TENSOR_WEIGHT);
            }
            ggml_hexagon_write_tensor_bytes(buffer, tensors[i], data[i], offsets[i], sizes[i]);
        }
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: buffer_set_tensor_n failed: %s\n", exc.what());
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: buffer_set_tensor_n failed: unknown exception\n");
    }
}

static void ggml_backend_hexagon_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;
    HEX_VERBOSE("ggml-hex: %s clear-buff base %p size %zu\n", sess->c_name(), (void *) sbuf->base(), sbuf->size());
    memset(sbuf->base(), value, sbuf->size());
}

static ggml_backend_buffer_i ggml_backend_hexagon_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_hexagon_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_hexagon_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_hexagon_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_hexagon_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_hexagon_buffer_clear,
    /* .reset           = */ NULL,
};

// ** backend buffer type

static void ggml_backend_hexagon_host_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                        ggml_tensor *         tensor,
                                                        const void *          data,
                                                        size_t                offset,
                                                        size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync_if_needed();

    memcpy((char *) tensor->data + offset, data, size);
}

static void ggml_backend_hexagon_host_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                        const ggml_tensor *   tensor,
                                                        void *                data,
                                                        size_t                offset,
                                                        size_t                size) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync_if_needed();

    memcpy(data, (const char *) tensor->data + offset, size);
}

static void ggml_backend_hexagon_host_buffer_set_tensor_n(ggml_backend_buffer_t buffer,
                                                          struct ggml_tensor * const * tensors,
                                                          const void * const * data,
                                                          const size_t * offsets,
                                                          const size_t * sizes,
                                                          size_t n_tensors) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;

    sess->flush_sync_if_needed();

    for (size_t i = 0; i < n_tensors; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
    }
}

static ggml_backend_buffer_i ggml_backend_hexagon_host_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_hexagon_host_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_hexagon_host_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_hexagon_buffer_clear,
    /* .reset           = */ NULL,
};

// ** backend buffer type

static const char * ggml_backend_hexagon_buffer_type_name(ggml_backend_buffer_type_t buffer_type) {
    return static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer(
            ggml_backend_buffer_type_t buffer_type, size_t size) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->dev_ctx;
    try {
        auto sess = dev_ctx->acquire_session_for_buffer();
        struct buf_ref_guard {
            ggml_backend_hexagon_device_context * ctx;
            bool armed = true;
            ~buf_ref_guard() { if (armed && ctx) ctx->release_buffer_ref(); }
        } ref_guard { dev_ctx };

        if (size > sess->max_vmem) {
            GGML_LOG_ERROR("ggml-hex: %s buffer size %zu exceeds max_vmem %zu\n",
                           dev_ctx->c_name(), size, sess->max_vmem);
            return nullptr;
        }
        std::unique_ptr<ggml_hexagon_shared_buffer> sbuf(new ggml_hexagon_shared_buffer(sess, size, false));
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buffer_type, ggml_backend_hexagon_buffer_interface, sbuf.get(), size);
        elastic_map_note_alloc(buffer, sbuf->fd(), sbuf->size(), sbuf->fixed_va);
        sbuf.release();
        ref_guard.armed = false;
        return buffer;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate device buffer context: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate device buffer context: unknown exception\n", dev_ctx->c_name());
        return nullptr;
    }
}

static ggml_backend_buffer_t ggml_backend_hexagon_host_buffer_type_alloc_buffer(
            ggml_backend_buffer_type_t buffer_type, size_t size) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->dev_ctx;
    try {
        auto sess = dev_ctx->acquire_session_for_buffer();
        struct buf_ref_guard {
            ggml_backend_hexagon_device_context * ctx;
            bool armed = true;
            ~buf_ref_guard() { if (armed && ctx) ctx->release_buffer_ref(); }
        } ref_guard { dev_ctx };

        if (size > sess->max_vmem) {
            GGML_LOG_ERROR("ggml-hex: %s host buffer size %zu exceeds max_vmem %zu\n",
                           dev_ctx->c_name(), size, sess->max_vmem);
            return nullptr;
        }
        // Small HTP-HOST buffers (output logits, host compute scratch, small state) do not need
        // 36-bit extended IOVA; keeping them on 32-bit mapping avoids 2 MiB THP padding waste.
        constexpr size_t k_small_host_32bit_limit = 2u * 1024u * 1024u;
        const bool allow_extended = size > k_small_host_32bit_limit;
        std::unique_ptr<ggml_hexagon_shared_buffer> sbuf(new ggml_hexagon_shared_buffer(sess, size, false, allow_extended));
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buffer_type, ggml_backend_hexagon_host_buffer_interface, sbuf.get(), size);
        elastic_map_note_alloc(buffer, sbuf->fd(), sbuf->size(), sbuf->fixed_va);
        sbuf.release();
        ref_guard.armed = false;
        return buffer;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate host buffer context: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate host buffer context: unknown exception\n", dev_ctx->c_name());
        return nullptr;
    }
}

static size_t ggml_backend_hexagon_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;  // HVX alignment
    GGML_UNUSED(buft);
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * t) {
    auto bt_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buft->context);
    if (bt_ctx && buft == &bt_ctx->dev_ctx->alloc_only_buffer_type && htp_is_tiled_weight_type(t->type)) {
        // Runtime MoE expert slots are always uploaded pre-tiled: claim the
        // tiled layout at allocation time so supports_op/op encoding agree
        // before the first expert is uploaded. A pending compact mark stores a
        // token in `extra`; keep it intact until buffer_init_tensor() converts
        // it, otherwise a compact slot would be sized as the larger tiled one.
        if (!ggml_hexagon_tensor_is_pending_compact(t)) {
            ggml_hexagon_tensor_set_flags(const_cast<struct ggml_tensor *>(t), HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
        }
        const size_t tiled_size = ggml_hexagon_expert_slot_size(t) * t->ne[2] * t->ne[3];
        // F16/BF16/F32 tiles are stored as fp16: a small F32 tensor can shrink.
        return std::max(tiled_size, ggml_nbytes(t));
    }
    if (ggml_hexagon_tensor_is_q3k_compact(t)) {
        const size_t compact_size = ggml_hexagon_expert_slot_size(t) * t->ne[2] * t->ne[3];
        return std::max(compact_size, ggml_nbytes(t));
    }
    if (opt_rt_repack != 0 && !ggml_backend_buft_is_host(buft) && ggml_op_is_empty(t->op) && htp_is_tiled_weight_tensor(t)) {
        int64_t ne0 = hex_round_up(t->ne[0], 32);
        int64_t ne1 = hex_round_up(t->ne[1], 32);
        int64_t ne2 = t->ne[2];
        int64_t ne3 = t->ne[3];
        size_t tiled_size = htp_tiled_row_size(t->type, ne0) * ne1 * ne2 * ne3;
        return std::max(tiled_size, ggml_nbytes(t));
    }
    return ggml_nbytes(t);
}

static size_t ggml_backend_hexagon_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    return opt_mbuf_dyn;
    GGML_UNUSED(buft);
}

static bool ggml_backend_hexagon_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;
    GGML_UNUSED(buft);
}

static bool ggml_backend_hexagon_host_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;
    GGML_UNUSED(buft);
}

struct ggml_backend_hexagon_alloc_buffer_n_plan_item {
    size_t size;
    int    first;
    int    last;
};

using ggml_backend_hexagon_alloc_buffer_n_plan_t = std::vector<ggml_backend_hexagon_alloc_buffer_n_plan_item>;

static const char * ggml_hexagon_kv_layer_suffix(const struct ggml_tensor * t) {
    if (strncmp(t->name, "cache_", 6) != 0) {
        return NULL;
    }
    const char * p = strstr(t->name, "_l");
    if (!p || !isdigit((unsigned char)p[2])) {
        return NULL;
    }
    return p;
}

struct ggml_backend_hexagon_alloc_unit {
    size_t size;
    int    first;
    int    last;
};

static ggml_backend_hexagon_alloc_buffer_n_plan_t ggml_backend_hexagon_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_hexagon_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = opt_mbuf_static > 0 ? opt_mbuf_static : SIZE_MAX;

    std::vector<ggml_backend_hexagon_alloc_unit> units;

    int i = 0;
    while (i < n_tensors) {
        struct ggml_tensor * t = tensors[i];
        size_t unit_size = 0;
        int unit_first = i;
        int unit_last = i + 1;

        if (t->data == NULL && t->view_src == NULL) {
            unit_size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        const char * layer_suffix = ggml_hexagon_kv_layer_suffix(t);

        while (unit_last < n_tensors) {
            struct ggml_tensor * next = tensors[unit_last];

            if (next->view_src != NULL) {
                unit_last++;
                continue;
            }

            if (layer_suffix != NULL) {
                const char * next_suffix = ggml_hexagon_kv_layer_suffix(next);
                if (next_suffix != NULL && strcmp(layer_suffix, next_suffix) == 0) {
                    if (next->data == NULL) {
                        unit_size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, next), alignment);
                    }
                    unit_last++;
                    continue;
                }
            }

            break;
        }

        units.push_back({ unit_size, unit_first, unit_last });
        i = unit_last;
    }

    size_t cur_buf_size  = 0;
    int    cur_buf_first = 0;

    for (const auto & unit : units) {
        if (unit.size == 0) {
            continue;
        }

        if (cur_buf_size > 0 && (cur_buf_size + unit.size) > max_size) {
            plan.push_back({ cur_buf_size, cur_buf_first, unit.first });
            cur_buf_size  = 0;
            cur_buf_first = unit.first;
        }

        cur_buf_size += unit.size;
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, cur_buf_first, n_tensors });
    }

    return plan;
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_hexagon_alloc_buffer_n_plan_t plan = ggml_backend_hexagon_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const auto & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_hexagon_alloc_buffer_n_plan_t plan = ggml_backend_hexagon_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const auto & item : plan) {
        total += item.size;
    }
    return total;
}

static bool ggml_backend_hexagon_buffer_type_is_host_addressable(ggml_backend_buffer_type_t buft) {
    // rpcmem exposes a writable CPU mapping of shared DSP memory.
    GGML_UNUSED(buft);
    return true;
}

static ggml_backend_buffer_type_i ggml_backend_hexagon_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_hexagon_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_hexagon_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_hexagon_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_hexagon_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_hexagon_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_hexagon_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_hexagon_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_hexagon_buffer_type_is_host,
    /* .is_host_addressable = */ ggml_backend_hexagon_buffer_type_is_host_addressable,
};

static ggml_backend_buffer_type_i ggml_backend_hexagon_host_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_hexagon_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_hexagon_host_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_hexagon_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_hexagon_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_hexagon_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_hexagon_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_hexagon_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_hexagon_host_buffer_type_is_host,
};

ggml_backend_hexagon_device_context::ggml_backend_hexagon_device_context(int dev_id, const ggml_hexagon_device_config & config, ggml_backend_dev_t dev)
    : dev_id(dev_id), config(config), dev(dev) {
    buffer_type.device  = dev;
    buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name, this);

    host_buffer_type.device  = dev;
    host_buffer_type.iface   = ggml_backend_hexagon_host_buffer_type_interface;
    host_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-HOST", this);

    fence_buffer_type.device  = dev;
    fence_buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    fence_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-FENCE", this);

    alloc_only_buffer_type.device  = dev;
    alloc_only_buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    alloc_only_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-ALLOC", this);

    std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
    g_dev_ctxs.push_back(this);
}

ggml_backend_hexagon_device_context::~ggml_backend_hexagon_device_context() {
    {
        std::lock_guard<std::mutex> lk(g_session_lifecycle_mtx);
        g_dev_ctxs.erase(std::remove(g_dev_ctxs.begin(), g_dev_ctxs.end(), this), g_dev_ctxs.end());
    }
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(host_buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(fence_buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(alloc_only_buffer_type.context);
}

static bool ggml_backend_buffer_is_hexagon(const struct ggml_backend_buffer * b) {
    if (!b || !b->buft) {
        return false;
    }
    if (b->buft->iface.get_alignment != ggml_backend_hexagon_buffer_type_get_alignment) {
        return false;
    }
    return b->iface.free_buffer == nullptr ||
           b->iface.free_buffer == ggml_backend_hexagon_buffer_free_buffer;
}

bool ggml_hexagon_tensor_extra_is_owned(const struct ggml_tensor * t) {
    if (!t || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) {
        return false;
    }
    auto * bt_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(t->buffer->buft->context);
    return bt_ctx && (t->buffer->buft == &bt_ctx->dev_ctx->alloc_only_buffer_type ||
                      t->buffer->buft == &bt_ctx->dev_ctx->buffer_type);
}

struct ggml_hexagon_opbatch {
    ggml_hexagon_session*            sess;

    std::vector<htp_opnode>          ops;       // htp_opnode of ops

    std::vector<htp_buf_desc>        h_bufs;    // htp buffer descriptors
    std::vector<htp_tensor>          h_tens;    // htp tensor descriptors
    std::vector<htp_op_desc>         h_ops;     // htp op descriptors

    std::unordered_map<uint64_t, int> t_map; // tensor hash to index

    unsigned int n_bufs;     // num buffers in the batch
    unsigned int n_tens;     // num tensors ...
    unsigned int n_ops;      // num ops ...
    size_t       b_vmem;     // sum of non-extended buffer sizes

    unsigned int n_bufs_max;
    unsigned int n_tens_max;
    unsigned int n_ops_max;
    size_t       b_vmem_max;

    void reset() {
        n_bufs = 0;
        n_tens = 0;
        n_ops  = 0;
        b_vmem = 0;

        t_map.clear();
        ops.resize(n_ops_max);
    }

    ggml_hexagon_opbatch(ggml_hexagon_session *sess, size_t batch_size, size_t max_vmem) {
        this->sess = sess;

        n_bufs_max = HTP_OP_MAX_BUFS;
        n_ops_max  = batch_size;
        n_tens_max = std::min<size_t>(n_ops_max * 4 + HTP_OP_MAX_INPUTS + HTP_OP_MAX_OUTPUTS, HTP_OP_MAX_TENSORS);

        b_vmem_max = max_vmem;

        ops.resize(n_ops_max);

        h_bufs.resize(n_bufs_max);
        h_tens.resize(n_tens_max);
        h_ops.resize(n_ops_max);

        t_map.reserve(n_tens_max);

        GGML_LOG_INFO("ggml-hex: %s op batching: n-bufs %u n-tensors %u n-ops %u vmem %zu\n",
                sess->c_name(), n_bufs_max, n_tens_max, n_ops_max, b_vmem_max);

        reset();
    }

    bool empty() const { return n_ops == 0; }
    bool full()  const { return n_ops >= n_ops_max; }

    int find_buffer(int fd) const {
        for (unsigned int i = 0; i < n_bufs; i++) {
            if ((int) h_bufs[i].fd == fd) {
                return (int) i;
            }
        }
        return -1;
    }

    // add buffer and return its index
    int add_buffer(ggml_hexagon_shared_buffer * sbuf) {
        // Lookup by fd
        int bi = find_buffer(sbuf->fd());
        if (bi >= 0) { return bi; }

        // Add new buffer to the batch
        GGML_ASSERT(n_bufs < HTP_OP_MAX_BUFS);
        bi = n_bufs++;

        htp_buf_desc &b = h_bufs[bi];
        b.base     = (uint64_t) sbuf->base();
        b.fd       = sbuf->fd();
        b.size     = sbuf->size();
        b.flags    = sbuf->extended ? HTP_BUF_EXTENDED : 0;
        b.fixed_va = sbuf->fixed_va;
        if (b.fixed_va) {
            GGML_LOG_INFO("ggml-hex: %s add-buffer #%u FIXED fd %d base %p size %zu fixed_va 0x%llx\n",
                    sess->c_name(), bi, b.fd, (void *) sbuf->base(), (size_t) b.size,
                    (unsigned long long) b.fixed_va);
        }

        if (!sbuf->extended) {
            b_vmem += b.size;
        }

        HEX_VERBOSE("ggml-hex: %s add-buffer #%u : fd %d base %p size %zu : vmem %zu\n", sess->c_name(), bi, b.fd, (void*) sbuf->base(), (size_t) b.size, b_vmem);

        return bi;
    }

    static void init_tensor_shape(htp_tensor & h, const ggml_tensor * t, bool allow_vtcm_pin = false) {
        const uint32_t flags = ggml_hexagon_tensor_get_flags(t);

        h.type  = t->type;
        h.ne[0] = t->ne[0];
        h.ne[1] = t->ne[1];
        h.ne[2] = t->ne[2];
        h.ne[3] = t->ne[3];

        if (flags & HTP_TENSOR_TILED) {
            if (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_BF16) {
                h.type  = GGML_TYPE_F16;
                h.nb[0] = sizeof(ggml_fp16_t);
            } else {
                h.nb[0] = t->nb[0];
            }
            const int64_t ne1_padded = hex_round_up(t->ne[1], 32);
            h.nb[1] = ggml_hexagon_tiled_row_size(t->type, t->ne[0], flags & HTP_TENSOR_Q3K_COMPACT);
            h.nb[2] = h.nb[1] * ne1_padded;
            h.nb[3] = h.nb[2] * h.ne[2];
            h.size  = h.nb[3] * h.ne[3];
        } else {
            h.nb[0] = t->nb[0];
            h.nb[1] = t->nb[1];
            h.nb[2] = t->nb[2];
            h.nb[3] = t->nb[3];
            h.size  = ggml_nbytes(t);
        }

        h.flags = flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED | HTP_TENSOR_FENCE | HTP_TENSOR_Q3K_COMPACT);
        if (allow_vtcm_pin && (flags & HTP_TENSOR_HOST_PINNABLE) != 0 &&
            (flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_TILED | HTP_TENSOR_FENCE)) == 0) {
            h.flags |= HTP_TENSOR_FUSEABLE;
        }
    }

    static uint64_t hash_tensor(const ggml_tensor * t, const htp_tensor & shape) {
        uint64_t hash = 1469598103934665603ull;
        auto hash_value = [&hash](uint64_t value) {
            hash ^= value;
            hash *= 1099511628211ull;
        };

        hash_value((uintptr_t) t->data);
        hash_value(shape.type);
        hash_value(shape.size);
        hash_value(shape.flags);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            hash_value(shape.ne[i]);
            hash_value(shape.nb[i]);
        }

        // avalanche high bits down to low bits for power-of-two table indexing
        hash ^= hash >> 33;
        hash *= 0xff51afd7ed558ccdull;
        hash ^= hash >> 33;

        return hash;
    }

    // add tensor and return its index
    int add_tensor(const ggml_tensor * t) {
        htp_tensor shape {};
        const bool allow_vtcm_pin = (opt_vtcm_pin != 0) &&
                                    (htp_session_mdev_count(sess) <= 1) &&
                                    !htp_session_tensor_is_extended(sess, t);
        init_tensor_shape(shape, t, allow_vtcm_pin);

        const uint64_t hash = hash_tensor(t, shape);
        auto it = t_map.find(hash);
        if (it != t_map.end()) {
            return it->second;
        }

        auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);

        // Add new tensor to the batch
        int ti = n_tens++;
        GGML_ASSERT(n_tens <= n_tens_max);

        t_map[hash] = ti;

        uint64_t t_offset = (uint8_t *) t->data - sbuf->base();

        htp_tensor & h = h_tens[ti];
        h      = shape;
        h.bi   = add_buffer(sbuf);
        h.ti   = ti;
        h.data = t_offset;

        HEX_VERBOSE("ggml-hex: %s add-tensor #%u %s : bi %d data %p offset %zu size %zu flags 0x%x : %zu:%zu:%zu:%zu\n", sess->c_name(),
                ti, t->name, h.bi, (void*) t->data, (size_t) t_offset, (size_t) h.size, h.flags,
                (size_t) h.ne[0], (size_t) h.ne[1], (size_t) h.ne[2], (size_t) h.ne[3]);

        return ti;
    }

    bool fit_tensors(const htp_opnode & node, const char ** why = nullptr) const {
        if (why) *why = "ok";
        // check how much extras we will need
        size_t extra_bufs = 0;
        size_t extra_vmem = 0;
        size_t extra_tens = 0;

        const bool check_tens = (n_tens + node.inputs.size() + node.outputs.size()) > n_tens_max;

        int seen_bufs[HTP_OP_MAX_BUFS];
        int n_seen_bufs = 0;

        auto fit_tensor = [&](const ggml_tensor * t) {
            if (!t) return;

            if (check_tens) {
                htp_tensor shape {};
                const bool allow_vtcm_pin = (opt_vtcm_pin != 0) &&
                                            (htp_session_mdev_count(sess) <= 1) &&
                                            !htp_session_tensor_is_extended(sess, t);
                init_tensor_shape(shape, t, allow_vtcm_pin);
                if (t_map.count(hash_tensor(t, shape))) return;
                extra_tens++;
            }

            auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
            int fd = sbuf->fd();
            if (find_buffer(fd) < 0) {
                for (int i = 0; i < n_seen_bufs; i++) {
                    if (seen_bufs[i] == fd) return;
                }
                if (n_seen_bufs < HTP_OP_MAX_BUFS) {
                    seen_bufs[n_seen_bufs++] = fd;
                }
                if (!sbuf->extended) {
                    extra_vmem += sbuf->size();
                }
                extra_bufs += 1;
            }
        };

        for (const auto * src : node.get_inputs()) {
            fit_tensor(src);
        }
        for (const auto * output : node.get_outputs()) {
            fit_tensor(output);
        }

        if ((extra_bufs + n_bufs) > n_bufs_max) { if (why) *why = "bufs"; return false; }
        if (check_tens && (extra_tens + n_tens) > n_tens_max) { if (why) *why = "tens"; return false; }
        if ((extra_vmem + b_vmem) > b_vmem_max) { if (why) *why = "vmem"; return false; }

        return true;
    }

    bool fit_tensors_empty(const htp_opnode & node) const {
        int seen_bufs[HTP_OP_MAX_BUFS];
        int n_seen_bufs = 0;
        size_t total_bufs = 0;
        size_t need_vmem = 0;
        size_t need_tens = 0;

        auto account = [&](const ggml_tensor * t) {
            if (!t) return;
            need_tens++;
            auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
            int fd = sbuf->fd();
            for (int i = 0; i < n_seen_bufs; ++i) {
                if (seen_bufs[i] == fd) return;
            }
            total_bufs++;
            if (n_seen_bufs < HTP_OP_MAX_BUFS) {
                seen_bufs[n_seen_bufs++] = fd;
            }
            if (!sbuf->extended) {
                need_vmem += sbuf->size();
            }
        };

        for (const auto * src : node.get_inputs()) {
            account(src);
        }
        for (const auto * output : node.get_outputs()) {
            account(output);
        }

        return total_bufs <= n_bufs_max &&
               need_tens <= n_tens_max &&
               need_vmem <= b_vmem_max;
    }

    // Preserve 2-op fusion (e.g., SWIGLU+MUL_MAT_ID or MUL_MAT_ID_NX) across a forced
    // !fit_tensors batch flush by popping the trailing op from the outgoing batch and
    // fusing it with `node` so the fused op opens the fresh batch.
    bool try_pop_and_fuse_across_flush(const htp_opnode & node, htp_opnode & fused_out) {
        const unsigned int min_ops = (n_ops > 0 && ops[0].opcode == HTP_OP_MDEV_GROUP) ? 3u : 2u;
        if (n_ops < min_ops || h_ops[n_ops - 1].flags != 0) {
            return false;
        }
        if (opt_q4_dsp_boundary && node.node && strstr(node.node->name, "/q4_nf")) {
            return false;
        }
        htp_opnode cand = ops[n_ops - 1];
        if (!htp_fusion_try_fuse(sess, cand, node)) {
            return false;
        }
        if (!fit_tensors_empty(cand)) {
            return false;
        }
        n_ops--;
        fused_out = std::move(cand);
        HEX_VERBOSE("ggml-hex: %s carry-fused %s across batch flush (N=%zu)\n",
                    sess->c_name(), fused_out.name().c_str(), fused_out.fused.size() + 1);
        return true;
    }

    void sync_op_desc(unsigned int n) {
        const htp_opnode & node = ops[n];
        htp_op_desc & o = h_ops[n];

        memcpy(o.params,        node.params,        sizeof(o.params));
        memcpy(o.kernel_params, node.kernel_params, sizeof(o.kernel_params));
        o.opcode = node.opcode;

        const auto & inputs = node.get_inputs();
        for (unsigned int i = 0; i < HTP_OP_MAX_INPUTS; i++) {
            o.src[i] = (i < inputs.size() && inputs[i]) ? add_tensor(inputs[i]) : 0xffff;
        }

        const auto & outputs = node.get_outputs();
        for (unsigned int i = 0; i < HTP_OP_MAX_OUTPUTS; i++) {
            o.dst[i] = (i < outputs.size() && outputs[i]) ? add_tensor(outputs[i]) : 0xffff;
        }
    }

    // caller must ensure the op fits
    void add_op(const htp_opnode & node) {
        unsigned int n = n_ops++;
        GGML_ASSERT(n_ops <= n_ops_max);

        ops[n] = node;
        const bool movement = node.node && (node.node->op == GGML_OP_CONT || node.node->op == GGML_OP_CPY ||
            node.node->op == GGML_OP_CONCAT || node.node->op == GGML_OP_SET_ROWS ||
            node.node->op == GGML_OP_PAD || node.node->op == GGML_OP_FILL);
        h_ops[n].flags = opt_q4_dsp_boundary && node.node && strstr(node.node->name, "/q4_nf") &&
            (opt_q4_dsp_boundary == 1 || (opt_q4_dsp_boundary == 2 && movement) ||
             (opt_q4_dsp_boundary == 3 && node.node->op == GGML_OP_SET_ROWS) ||
             (opt_q4_dsp_boundary >= 4 && movement && node.node->op != GGML_OP_SET_ROWS))
            ? HTP_OPFLAGS_Q4_DSP_BOUNDARY : 0;
        if (opt_q4_boundary_op_mask && (h_ops[n].flags & HTP_OPFLAGS_Q4_DSP_BOUNDARY)) {
            const unsigned q4_move_bit = node.node ?
                (node.node->op == GGML_OP_CONT ? 1u : node.node->op == GGML_OP_FILL ? 2u :
                 node.node->op == GGML_OP_CONCAT ? 4u : node.node->op == GGML_OP_CPY ? 8u :
                 node.node->op == GGML_OP_PAD ? 16u : node.node->op == GGML_OP_SET_ROWS ? 32u : 0u) : 0u;
            if (!(q4_move_bit & (unsigned) opt_q4_boundary_op_mask)) h_ops[n].flags = 0;
        }
        if (h_ops[n].flags & HTP_OPFLAGS_Q4_DSP_BOUNDARY) {
            if (opt_q4_dsp_boundary == 5) h_ops[n].flags |= HTP_OPFLAGS_Q4_SKIP_CACHE;
            if (opt_q4_dsp_boundary == 6) h_ops[n].flags |= HTP_OPFLAGS_Q4_SKIP_HMX;
            if (opt_q4_dsp_boundary == 7) h_ops[n].flags |= HTP_OPFLAGS_Q4_RANGE_CACHE;
        }

        ggml_hexagon_dump_op_exec(sess->c_name(), ops[n], h_ops[n].flags);
        sync_op_desc(n);
    }

    void sort_buffers() {
        if (n_bufs <= 1) return;
        GGML_ASSERT(n_bufs <= HTP_OP_MAX_BUFS);

        int order[HTP_OP_MAX_BUFS];
        for (unsigned int i = 0; i < n_bufs; i++) { order[i] = (int) i; }

        std::stable_sort(order, order + n_bufs, [&](int a, int b) {
            return h_bufs[a].size > h_bufs[b].size;
        });

        bool already_sorted = true;
        for (unsigned int i = 0; i < n_bufs; i++) {
            if (order[i] != (int) i) {
                already_sorted = false;
                break;
            }
        }
        if (already_sorted) return;

        uint16_t remap[HTP_OP_MAX_BUFS];
        htp_buf_desc sorted_bufs[HTP_OP_MAX_BUFS];
        for (unsigned int new_bi = 0; new_bi < n_bufs; new_bi++) {
            int old_bi = order[new_bi];
            remap[old_bi] = (uint16_t) new_bi;
            sorted_bufs[new_bi] = h_bufs[old_bi];
        }

        memcpy(h_bufs.data(), sorted_bufs, sizeof(htp_buf_desc) * n_bufs);

        for (unsigned int i = 0; i < n_tens; i++) {
            h_tens[i].bi = remap[h_tens[i].bi];
        }
    }

    void update_mdev_group(uint32_t mdev_idx) {
        if (n_ops > 0 && h_ops[0].opcode == HTP_OP_MDEV_GROUP) {
            h_ops[0].params[0] = (int32_t) mdev_idx;
        }
    }

    bool try_fuse(const htp_opnode & node) {
        if (n_ops == 0) {
            return false;
        }

        htp_opnode & last_node = ops[n_ops - 1];
        if (!htp_fusion_try_fuse(sess, last_node, node)) {
            return false;
        }

        if (n_ops >= 2 && h_ops[n_ops - 2].flags == 0 && h_ops[n_ops - 1].flags == 0 &&
            (htp_fusion_try_fuse_weighted_sum(sess, ops[n_ops - 2], ops[n_ops - 1]) ||
             htp_fusion_try_fuse_rms_norm_sigmoid(sess, ops[n_ops - 2], ops[n_ops - 1]) ||
             htp_fusion_try_fuse_wsum_shexp(sess, ops[n_ops - 2], ops[n_ops - 1]) ||
             htp_fusion_try_fuse_nx_swiglu(sess, ops[n_ops - 2], ops[n_ops - 1]) ||
             htp_fusion_try_fuse_ffn_sgate(sess, ops[n_ops - 2], ops[n_ops - 1]))) {
            n_ops--;
            sync_op_desc(n_ops - 1);
            HEX_VERBOSE("ggml-hex: %s fused %s (N=%zu, #%u)\n",
                        sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
            return true;
        }

        if (last_node.opcode == HTP_OP_MUL_MAT_ADD && try_fuse_residual_proj()) {
            return true;
        }
        if (last_node.opcode == HTP_OP_ADD && try_fuse_dflash2_conv()) {
            return true;
        }
        if (last_node.opcode == HTP_OP_SSM_CONV && try_fuse_concat_cpy_ssm_conv()) {
            return true;
        }
        if (last_node.opcode == HTP_OP_DIV && try_fuse_moe_router()) {
            return true;
        }
        if (last_node.opcode == HTP_OP_GLU_SIGMOID) {
            bool fused_any = try_fuse_cont_glu_sigmoid();
            fused_any |= try_fuse_hadamard_glu_sigmoid();
            if (fused_any) {
                return true;
            }
        }

        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused %s (N=%zu, #%u)\n",
                    sess->c_name(), last_node.name().c_str(), last_node.fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_l2_gdn() {
        if (n_ops < 2 || n_tens + 2u > n_tens_max) return false;
        uint32_t flags_buf[16];
        const unsigned int start = n_ops > 16u ? (n_ops - 16u) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int rm0 = 0, rm1 = 0;
        if (!htp_fusion_try_fuse_l2_gdn(sess, &ops[start], count, flags_buf, rm0, rm1)) {
            return false;
        }
        const unsigned int abs0 = start + rm0;
        const unsigned int abs1 = start + rm1;
        unsigned int dst_i = abs0;
        for (unsigned int src_i = abs0; src_i < n_ops; ++src_i) {
            if (src_i == abs0 || src_i == abs1) continue;
            if (dst_i != src_i) {
                ops[dst_i]   = std::move(ops[src_i]);
                h_ops[dst_i] = h_ops[src_i];
            }
            ++dst_i;
        }
        n_ops = dst_i;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused l2-gdn %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_concat_cpy_ssm_conv() {
        if (n_ops < 3 || n_tens + 3u > n_tens_max) return false;
        uint32_t flags_buf[16];
        const unsigned int start = n_ops > 16u ? (n_ops - 16u) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int rm0 = 0, rm1 = 0;
        if (!htp_fusion_try_fuse_concat_cpy_ssm_conv(sess, &ops[start], count, flags_buf, rm0, rm1)) {
            return false;
        }
        const unsigned int abs0 = start + rm0;
        const unsigned int abs1 = start + rm1;
        unsigned int dst_i = abs0;
        for (unsigned int src_i = abs0; src_i < n_ops; ++src_i) {
            if (src_i == abs0 || src_i == abs1) continue;
            if (dst_i != src_i) {
                ops[dst_i]   = std::move(ops[src_i]);
                h_ops[dst_i] = h_ops[src_i];
            }
            ++dst_i;
        }
        n_ops = dst_i;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused concat-cpy-ssm-conv %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_conv_snap() {
        if (n_ops < 6) return false;
        uint32_t flags_buf[64];
        const unsigned int start = n_ops > 64 ? (n_ops - 64) : 0;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = count;
        if (!htp_fusion_try_fuse_conv_snap(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused conv-snap %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_dflash2_conv() {
        if (n_ops < 7 || n_tens + 4u > n_tens_max) return false;
        uint32_t flags_buf[16];
        const unsigned int start = n_ops > 16u ? (n_ops - 16u) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = count;
        if (!htp_fusion_try_fuse_dflash2_conv(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused dflash2-conv %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_top_k_mask() {
        if (n_ops < 4 || n_tens + 2u > n_tens_max) return false;
        const unsigned int max_win = (n_tens + 6u <= n_tens_max) ? 12u : 4u;
        uint32_t flags_buf[12];
        const unsigned int start = n_ops > max_win ? (n_ops - max_win) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = count;
        if (!htp_fusion_try_fuse_top_k_mask(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused top-k-mask %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_qsa_mean_pool() {
        if (n_ops < 5 || n_tens + 3u > n_tens_max) return false;
        uint32_t flags_buf[40];
        const unsigned int start = n_ops > 40u ? (n_ops - 40u) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = count;
        if (!htp_fusion_try_fuse_qsa_mean_pool(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused qsa-mean-pool %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_qsa_lightning_indexer() {
        if (n_ops < 4 || n_tens + 3u > n_tens_max) return false;
        uint32_t flags_buf[5];
        const unsigned int start = n_ops > 5u ? (n_ops - 5u) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = count;
        if (!htp_fusion_try_fuse_qsa_lightning_indexer(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused qsa-lightning-indexer %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_qsa_expand_add() {
        if (!opt_fuse_qsa_expand_add || n_ops < 4 || n_tens + 4u > n_tens_max) return false;
        uint32_t flags_buf[5];
        const unsigned int start = n_ops > 5u ? (n_ops - 5u) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = count;
        if (!htp_fusion_try_fuse_qsa_expand_add(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused qsa-expand-add %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_moe_router() {
        if (n_ops < 3 || n_tens + 2u > n_tens_max) return false;
        uint32_t flags_buf[8];
        const unsigned int start = n_ops > 8u ? (n_ops - 8u) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = count;
        if (!htp_fusion_try_fuse_moe_router(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused moe-router %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_topk_concat() {
        if (n_ops < 3) return false;
        uint32_t flags_buf[3];
        const unsigned int start = n_ops - 3u;
        for (unsigned int i = 0; i < 3u; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = 3u;
        if (!htp_fusion_try_fuse_topk_concat(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused topk-concat %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_fa_qsa_stats() {
        if (n_ops < 18u || n_tens + 2u > n_tens_max) return false;
        uint32_t flags_buf[18];
        const unsigned int start = n_ops - 18u;
        for (unsigned int i = 0; i < 18u; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = 18u;
        if (!htp_fusion_try_fuse_fa_qsa_stats(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused fa-qsa-stats %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_clsm_gate() {
        if (n_ops < 5u || n_tens + 2u > n_tens_max) return false;
        uint32_t flags_buf[5];
        const unsigned int start = n_ops - 5u;
        for (unsigned int i = 0; i < 5u; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = 5u;
        if (!htp_fusion_try_fuse_clsm_gate(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused clsm-gate %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_residual_proj() {
        if (n_ops < 3 || n_tens + 2u > n_tens_max) return false;
        uint32_t flags_buf[4];
        const unsigned int start = n_ops > 4u ? (n_ops - 4u) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int sub_n = count;
        if (!htp_fusion_try_fuse_residual_proj(sess, &ops[start], sub_n, flags_buf)) {
            return false;
        }
        n_ops = start + sub_n;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused residual-proj %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_cont_glu_sigmoid() {
        if (n_ops < 2 || n_tens + 3u > n_tens_max) return false;
        uint32_t flags_buf[16];
        const unsigned int start = n_ops > 16u ? (n_ops - 16u) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int rm_idx = 0;
        if (!htp_fusion_try_fuse_cont_glu_sigmoid(sess, &ops[start], count, flags_buf, rm_idx)) {
            return false;
        }
        const unsigned int abs_rm = start + rm_idx;
        for (unsigned int i = abs_rm; i + 1u < n_ops; ++i) {
            ops[i]   = std::move(ops[i + 1u]);
            h_ops[i] = h_ops[i + 1u];
        }
        n_ops--;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused cont-glu-sigmoid %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }

    bool try_fuse_hadamard_glu_sigmoid() {
        if (n_ops < 2 || n_tens + 1u > n_tens_max) return false;
        uint32_t flags_buf[16];
        const unsigned int start = n_ops > 16u ? (n_ops - 16u) : 0u;
        const unsigned int count = n_ops - start;
        for (unsigned int i = 0; i < count; ++i) {
            flags_buf[i] = h_ops[start + i].flags;
        }
        unsigned int rm_idx = 0;
        if (!htp_fusion_try_fuse_hadamard_glu_sigmoid(sess, &ops[start], count, flags_buf, rm_idx)) {
            return false;
        }
        const unsigned int abs_rm = start + rm_idx;
        for (unsigned int i = abs_rm; i + 1u < n_ops; ++i) {
            ops[i]   = std::move(ops[i + 1u]);
            h_ops[i] = h_ops[i + 1u];
        }
        n_ops--;
        sync_op_desc(n_ops - 1);
        HEX_VERBOSE("ggml-hex: %s fused hadamard-glu-sigmoid %s (N=%zu, #%u)\n",
                    sess->c_name(), ops[n_ops - 1].name().c_str(), ops[n_ops - 1].fused.size() + 1, n_ops - 1);
        return true;
    }
};

struct ggml_hexagon_registry {
    ggml_hexagon_registry(ggml_backend_reg_t reg);
    ~ggml_hexagon_registry();

    ggml_backend_device devices[GGML_HEXAGON_MAX_SESSIONS];
};

struct ggml_hexagon_opqueue {
    // Shared buffer for storing batches
    ggml_hexagon_shared_buffer *shm_buf;
    size_t                      shm_blk_size;
    size_t                      depth;

    using opvec = std::vector<htp_opnode>;

    std::vector<opvec>          op_cache;       // per batch op cache

    ggml_hexagon_opqueue(ggml_hexagon_session *sess, size_t batch_size, size_t depth) : depth(depth) {
        size_t n_bufs    = HTP_OP_MAX_BUFS;
        size_t n_ops     = batch_size;
        size_t n_tensors = std::min<size_t>(n_ops * 4 + HTP_OP_MAX_INPUTS + HTP_OP_MAX_OUTPUTS, HTP_OP_MAX_TENSORS);

        size_t tr_size = 0;
        if (htp_prof_sanitize_mode((uint32_t) opt_profile) == HTP_PROF_TRACE) {
            tr_size = sess->n_threads * opt_optrace * sizeof(htp_trace_desc);
        }

        shm_blk_size = sizeof(htp_buf_desc)  * n_bufs    +
                       sizeof(htp_tensor)    * n_tensors +
                       sizeof(htp_op_desc)   * n_ops     +
                       sizeof(htp_prof_desc) * n_ops     +
                       tr_size;

        shm_buf = new ggml_hexagon_shared_buffer(sess, shm_blk_size * depth, true /* pinned */);

        op_cache.resize(depth);

        if (opt_verbose) {
            GGML_LOG_INFO("ggml-hex: %s allocated opqueue : batch-size %zu depth %zu shm-size %zu shm-block-size %zu\n",
                    sess->c_name(), batch_size, depth, shm_buf->size(), shm_blk_size);
        }
    }

    ~ggml_hexagon_opqueue() {
        delete shm_buf;
    }

    size_t shm_size() const { return shm_buf ? shm_buf->size() : 0; }

    // push new batch (or zero-repack resume slice starting at start_op)
    bool push(htp_opbatch_req& req, dspqueue_buffer& dbuf, const ggml_hexagon_opbatch* op_batch, uint64_t seq, uint32_t start_op = 0) {
        static_assert(sizeof(htp_opbatch_req) % 8 == 0, "sizeof(htp_opbatch_req) must be multiple of 8");
        static_assert(sizeof(htp_opbatch_rsp) % 8 == 0, "sizeof(htp_opbatch_rsp) must be multiple of 8");
        static_assert(sizeof(htp_buf_desc)    % 8 == 0, "sizeof(htp_buf_desc) must be multiple of 8");
        static_assert(sizeof(htp_tensor)      % 8 == 0, "sizeof(htp_tensor) must be multiple of 8");
        static_assert(sizeof(htp_op_desc)     % 8 == 0, "sizeof(htp_op_desc) must be multiple of 8");
        static_assert(sizeof(htp_prof_desc)   % 8 == 0, "sizeof(htp_prof_desc) must be multiple of 8");

        if (seq - shm_buf->sess->batch_rsp_seq > depth) { return false; }
        GGML_ASSERT(start_op < op_batch->n_ops);

        const uint32_t slot    = (uint32_t) ((seq - 1) % depth);
        const uint32_t rem_ops = op_batch->n_ops - start_op;

        req.seq       = seq;
        req.n_bufs    = op_batch->n_bufs;
        req.n_tensors = op_batch->n_tens;
        req.n_ops     = rem_ops;

        const uint32_t prof_mode = shm_buf->sess->profiler_mode;
        if (htp_prof_mode_is_active(prof_mode)) {
            op_cache[slot].assign(op_batch->ops.begin() + start_op, op_batch->ops.begin() + op_batch->n_ops);
        } else if (!op_cache[slot].empty()) {
            op_cache[slot].clear();
        }

        const size_t b_size = sizeof(htp_buf_desc)  * req.n_bufs;
        const size_t t_size = sizeof(htp_tensor)    * req.n_tensors;
        const size_t o_size = sizeof(htp_op_desc)   * req.n_ops;
        const size_t p_size = sizeof(htp_prof_desc) * req.n_ops;

        size_t tr_size = 0;
        if (prof_mode == HTP_PROF_TRACE) {
            req.n_traces = opt_optrace;
            tr_size = shm_buf->sess->n_threads * req.n_traces * sizeof(htp_trace_desc);
        } else {
            req.n_traces = 0;
        }

        dbuf.ptr      = shm_buf->base() + ((size_t) slot * shm_blk_size);
        dbuf.fd       = shm_buf->fd();
        dbuf.flags    = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
        dbuf.offset   = (uint8_t*) dbuf.ptr - (uint8_t*) shm_buf->base();
        dbuf.size     = b_size + t_size + o_size + p_size + tr_size;

        GGML_ASSERT(dbuf.size <= shm_blk_size);

        uint8_t * m_ptr = (uint8_t*) dbuf.ptr;
        uint8_t * b_ptr = m_ptr; m_ptr += b_size;
        uint8_t * t_ptr = m_ptr; m_ptr += t_size;
        uint8_t * o_ptr = m_ptr;

        memcpy(b_ptr, (void *) op_batch->h_bufs.data(), b_size);
        memcpy(t_ptr, (void *) op_batch->h_tens.data(), t_size);
        memcpy(o_ptr, (const void *) (op_batch->h_ops.data() + start_op), o_size);

        HEX_VERBOSE("ggml-hex: %s opqueue-push batch #%llu : n-bufs %u n-tensors %u n-ops %u vmem %zu : b-size %zu t-size %zu o-size %zu m-size %zu\n",
                shm_buf->sess->c_name(), (unsigned long long) req.seq, req.n_bufs, req.n_tensors, req.n_ops, op_batch->b_vmem,
                b_size, t_size, o_size, (size_t) dbuf.size);

        if (opt_verbose > 1) {
            htp_buf_desc *b = (htp_buf_desc*) b_ptr;
            for (unsigned int i=0; i < req.n_bufs; i++) {
                GGML_LOG_DEBUG("ggml-hex: %s htp-buf #%u : fd %d base %p size %zu\n", shm_buf->sess->c_name(), i,
                            b[i].fd, (void *) b[i].base, (size_t) b[i].size);
            }
            htp_tensor *t = (htp_tensor*) t_ptr;
            for (unsigned int i=0; i < req.n_tensors; i++) {
                GGML_LOG_DEBUG("ggml-hex: %s htp-tensor #%u : bi %u offset %llu size %u : %zu:%zu:%zu:%zu\n",
                            shm_buf->sess->c_name(), i, t[i].bi, (unsigned long long) t[i].data, t[i].size,
                            (size_t) t[i].ne[0], (size_t) t[i].ne[1], (size_t) t[i].ne[2], (size_t) t[i].ne[3]);
            }
        }

        return true;
    }

    // Fast path for pre-compiled, pre-sorted cached opbatches (single-HTP, non-profile/verbose),
    // with suffix-compacted zero-repack slice resume starting at `start_op` for Stage-2 MoE miss recovery.
    bool push_compiled(htp_opbatch_req & req, dspqueue_buffer & dbuf,
                       const ggml_hexagon_compiled_batch & cb, uint64_t seq,
                       uint32_t start_op = 0) {
        if (seq - shm_buf->sess->batch_rsp_seq > depth) { return false; }
        GGML_ASSERT(start_op < cb.h_ops.size());

        const uint32_t slot = (uint32_t) ((seq - 1) % depth);

        const ggml_hexagon_compiled_slice * slice =
            (start_op > 0) ? cb.get_or_build_suffix_slice(start_op) : nullptr;
        const htp_buf_desc * bufs_src = slice ? slice->h_bufs.data() : cb.h_bufs.data();
        const htp_tensor   * tens_src = slice ? slice->h_tens.data() : cb.h_tens.data();
        const htp_op_desc  * ops_src  = slice ? slice->h_ops.data()  : (cb.h_ops.data() + start_op);

        req.seq       = seq;
        req.n_bufs    = (uint32_t) (slice ? slice->h_bufs.size() : cb.h_bufs.size());
        req.n_tensors = (uint32_t) (slice ? slice->h_tens.size() : cb.h_tens.size());
        req.n_ops     = (uint32_t) (slice ? slice->h_ops.size()  : (cb.h_ops.size() - start_op));
        req.n_traces  = 0;

        const size_t b_size = sizeof(htp_buf_desc)  * req.n_bufs;
        const size_t t_size = sizeof(htp_tensor)    * req.n_tensors;
        const size_t o_size = sizeof(htp_op_desc)   * req.n_ops;
        const size_t p_size = sizeof(htp_prof_desc) * req.n_ops;

        dbuf.ptr    = shm_buf->base() + ((size_t) slot * shm_blk_size);
        dbuf.fd     = shm_buf->fd();
        dbuf.flags  = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
        dbuf.offset = (uint8_t *) dbuf.ptr - (uint8_t *) shm_buf->base();
        dbuf.size   = b_size + t_size + o_size + p_size;

        GGML_ASSERT(dbuf.size <= shm_blk_size);

        uint8_t * m_ptr = (uint8_t *) dbuf.ptr;
        memcpy(m_ptr, bufs_src, b_size); m_ptr += b_size;
        memcpy(m_ptr, tens_src, t_size); m_ptr += t_size;
        memcpy(m_ptr, ops_src,  o_size);

        return true;
    }

    void pop(htp_opbatch_rsp rsp, dspqueue_buffer dbuf) {
        const uint32_t slot      = (uint32_t) ((rsp.seq - 1) % depth);
        const uint32_t prof_mode = shm_buf->sess->profiler_mode;

        const size_t b_size = sizeof(htp_buf_desc)  * rsp.n_bufs;
        const size_t t_size = sizeof(htp_tensor)    * rsp.n_tensors;
        const size_t o_size = sizeof(htp_op_desc)   * rsp.n_ops;
        const size_t p_size = sizeof(htp_prof_desc) * rsp.n_ops;

        size_t tr_size = 0;
        uint32_t n_traces = 0;
        if (prof_mode == HTP_PROF_TRACE) {
            n_traces = opt_optrace;
            tr_size = shm_buf->sess->n_threads * n_traces * sizeof(htp_trace_desc);
        }

        const size_t m_size = b_size + t_size + o_size + p_size + tr_size;
        GGML_ASSERT(m_size <= shm_blk_size);

        HEX_VERBOSE("ggml-hex: %s opqueue-pop batch #%llu : n-bufs %u n-tensors %u n-ops %u : m-size %zu b-size %zu t-size %zu o-size %zu\n",
                shm_buf->sess->c_name(), (unsigned long long) rsp.seq, rsp.n_bufs, rsp.n_tensors, rsp.n_ops,
                (size_t) dbuf.size, b_size, t_size, o_size);

        uint8_t * m_ptr = (uint8_t*) dbuf.ptr;
        uint8_t * p_ptr = m_ptr + (b_size + t_size + o_size);

        auto & ops = op_cache[slot];
        if (htp_prof_should_consume_response(prof_mode, rsp.status, rsp.n_ops) &&
            rsp.n_ops <= ops.size()) {
            const htp_prof_desc * pd = (const htp_prof_desc *) p_ptr;
            const htp_trace_desc * trace_events = nullptr;
            if (prof_mode == HTP_PROF_TRACE) {
                trace_events = (const htp_trace_desc *) (p_ptr + p_size);
            }

            ggml_hexagon_dump_batch_prof(shm_buf->sess->c_name(), prof_mode, rsp);

            for (uint32_t i = 0; i < rsp.n_ops; i++) {
                ggml_hexagon_dump_op_prof(shm_buf->sess->c_name(), prof_mode, ops[i], pd[i]);
            }

            ggml_hexagon_dump_trace_events(shm_buf->sess->c_name(), prof_mode, rsp, trace_events, shm_buf->sess->n_threads, n_traces);
        }
        ops.clear();
    }

    void clear_op_cache() {
        for (auto & slot : op_cache) {
            slot.clear();
        }
    }
};

void ggml_hexagon_session::flush_peers() {
    std::unordered_set<ggml_hexagon_session *> vpeers;
    std::unordered_set<ggml_hexagon_session *> ppeers;
    {
        std::lock_guard<std::mutex> lk(peers_mtx);
        vpeers.swap(virt_peers);
        ppeers.swap(phys_peers);
    }
    for (auto * peer : vpeers) {
        peer->flush_sync();
        // An event on this session can be the only completion check for a
        // producer-side copy. Preserve the producer's sticky failure here.
        if (peer->has_error()) {
            set_nonfatal_error(peer->last_error.load(std::memory_order_acquire));
        }
    }

    for (auto * peer : ppeers) {
        peer->flush_async();
    }

    for (auto & sub : this->mdev.sessions) {
        sub->flush_peers();
    }
}

void ggml_hexagon_session::flush_async() {
    const uint64_t nfl = g_p1a_flushes.fetch_add(1, std::memory_order_relaxed) + 1;
    if (hex_p0_profile() && (nfl % 256) == 0) {
        char st[512];
        char mm[768];
        p1a_dsp_mmap_json(this->valid_handle ? this->handle : 0, mm, sizeof(mm));
        hex_p0_log("{\"ev\":\"p1a-snapshot\",%s,%s}", p1a_stats_json(st, sizeof(st)), mm);
    }
    flush_peers();
    flush_batch();
}

static_assert(GGML_HEXAGON_HTP_STATUS_OK == HTP_STATUS_OK,
              "GGML_HEXAGON_HTP_STATUS_OK must match HTP_STATUS_OK");

bool ggml_hexagon_session::want_spin_for_next_seq(bool yield_cpu_poll) const {
    bool batch_poll_decode = false;
    if (!this->batch_spin.empty()) {
        const uint64_t next_seq = this->batch_rsp_seq.load(std::memory_order_acquire) + 1;
        batch_poll_decode = this->batch_spin.get_nonzero(next_seq);
    }
    return ggml_hexagon_oppoll_spin(opt_oppoll, batch_poll_decode) &&
           !(yield_cpu_poll || this->bw_ctrl.should_yield_cpu_poll());
}

uint64_t ggml_hexagon_session::min_batch_rsp_seq() const {
    uint64_t rsp = this->batch_rsp_seq.load(std::memory_order_acquire);
    for (const auto & sub : this->mdev.sessions) {
        if (sub) {
            rsp = std::min(rsp, sub->batch_rsp_seq.load(std::memory_order_acquire));
        }
    }
    return rsp;
}

int ggml_hexagon_session::poll_one_response_locked(bool blocking, bool yield_cpu_poll) {
    if (this->has_error()) {
        return 0;
    }

    const bool sub_yield_poll = yield_cpu_poll || this->bw_ctrl.should_yield_cpu_poll();
    bool any_sub_pending = false;
    for (auto & sub : this->mdev.sessions) {
        if (!sub) {
            continue;
        }
        if (sub->batch_rsp_seq.load(std::memory_order_acquire) < sub->batch_req_seq.load(std::memory_order_acquire)) {
            any_sub_pending = true;
            const int sub_err = sub->poll_one_response_locked(/*blocking=*/false, sub_yield_poll);
            if (sub->last_error > HTP_STATUS_OK) {
                this->set_nonfatal_error(sub->last_error.load(std::memory_order_acquire));
            }
            if (sub->is_dsp_fatal()) {
                this->mark_dsp_fatal(sub->get_dsp_fatal_err(), "sub-session fatal");
                return sub_err != 0 ? sub_err : (int) GGML_HEXAGON_AEE_EBADSTATE;
            }
            if (sub_err == 0 || this->has_error()) {
                return 0;
            }
            if (!ggml_hexagon_is_retryable_read_err(sub_err)) {
                this->mark_dsp_fatal((uint32_t) sub_err, "sub-session dspqueue_read");
                return sub_err;
            }
        }
    }

    if (this->batch_rsp_seq.load(std::memory_order_acquire) >= this->batch_req_seq.load(std::memory_order_acquire)) {
        if (any_sub_pending && blocking) {
            for (auto & sub : this->mdev.sessions) {
                if (sub && sub->batch_rsp_seq.load(std::memory_order_acquire) < sub->batch_req_seq.load(std::memory_order_acquire)) {
                    const int sub_err = sub->poll_one_response_locked(/*blocking=*/true, sub_yield_poll);
                    if (sub->last_error > HTP_STATUS_OK) {
                        this->set_nonfatal_error(sub->last_error.load(std::memory_order_acquire));
                    }
                    if (sub->is_dsp_fatal()) {
                        this->mark_dsp_fatal(sub->get_dsp_fatal_err(), "sub-session fatal");
                        return sub_err != 0 ? sub_err : (int) GGML_HEXAGON_AEE_EBADSTATE;
                    }
                    return sub_err;
                }
            }
        }
        return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
    }

    return this->poll_one_self_response_locked(blocking, yield_cpu_poll);
}

int ggml_hexagon_session::poll_one_self_response_locked(bool blocking, bool yield_cpu_poll) {
    GGML_UNUSED(yield_cpu_poll);
    if (this->has_error()) {
        return 0;
    }
    if (this->batch_rsp_seq.load(std::memory_order_acquire) >= this->batch_req_seq.load(std::memory_order_acquire)) {
        return static_cast<int>(GGML_HEXAGON_AEE_EWOULDBLOCK);
    }

    struct htp_opbatch_rsp rsp;
    uint32_t               rsp_size;
    uint32_t               flags;

    struct dspqueue_buffer dbuf;
    uint32_t               n_dbufs;

    bool batch_poll_decode = false;
    if (!this->batch_spin.empty()) {
        const uint64_t next_seq = this->batch_rsp_seq.load(std::memory_order_acquire) + 1;
        batch_poll_decode = this->batch_spin.get_nonzero(next_seq);
    }
    bool batch_is_bw_decode = batch_poll_decode;
    if (this->mdev.idx == 0 && !this->batch_bw_decode.empty()) {
        const uint64_t next_seq = this->batch_rsp_seq.load(std::memory_order_acquire) + 1;
        batch_is_bw_decode = this->batch_bw_decode.get_nonzero(next_seq);
    }
    const uint32_t timeo = blocking ? DSPQUEUE_TIMEOUT : 0;

    // Record the first host poll for the next expected sequence only once;
    // busy polling must not keep overwriting this timestamp.
    if (this->rtt_enabled) {
        this->rtt_note_poll(this->batch_rsp_seq.load(std::memory_order_acquire) + 1);
    }

    const int err = dspqueue_read(this->queue, &flags, 1, &n_dbufs, &dbuf, sizeof(rsp), &rsp_size, (uint8_t *) &rsp, timeo);
    if (ggml_hexagon_is_retryable_read_err(err)) {
        return err;
    }

    if (err != 0) {
        this->mark_dsp_fatal((uint32_t) err, "dspqueue_read");
        return err;
    }

    // Basic sanity checks.  A size mismatch is also what an old skel
    // (built before the T-0304 counters were appended) returns; say so
    // explicitly instead of silently reading a shorter structure.
    if (!htp_opbatch_rsp_size_ok(rsp_size, n_dbufs)) {
        GGML_LOG_ERROR("ggml-hex: %s dspcall : response ABI mismatch: got size %u dspbufs %u, "
                       "expected size %zu (abi_magic 0x%08x v%u); host lib and DSP skel were built "
                       "from different headers -- rebuild libggml-htp-v79.so/libggml-htp-v81.so "
                       "and the host library together\n",
                       this->c_name(), rsp_size, n_dbufs, sizeof(rsp),
                       (unsigned) HTP_OPBATCH_ABI_MAGIC, (unsigned) HTP_OPBUF_STATS_VERSION);
        this->mark_dsp_fatal(GGML_HEXAGON_AEE_EBADSTATE, "dspcall response ABI size mismatch");
        return static_cast<int>(GGML_HEXAGON_AEE_EBADSTATE);
    }
    if (!htp_opbatch_rsp_magic_ok(rsp.abi_magic)) {
        GGML_LOG_ERROR("ggml-hex: %s dspcall : response ABI magic mismatch: got 0x%08x, expected "
                       "0x%08x (v%u, size %u); stale DSP skel -- rebuild the skel and host lib "
                       "from the same headers\n",
                       this->c_name(), (unsigned) rsp.abi_magic,
                       (unsigned) HTP_OPBATCH_ABI_MAGIC, (unsigned) HTP_OPBUF_STATS_VERSION, rsp_size);
        this->mark_dsp_fatal(GGML_HEXAGON_AEE_EBADSTATE, "dspcall response ABI magic mismatch");
        return static_cast<int>(GGML_HEXAGON_AEE_EBADSTATE);
    }

    const uint64_t expected_seq = this->batch_rsp_seq.load(std::memory_order_acquire) + 1;
    if (rsp.seq != expected_seq) {
        GGML_LOG_ERROR("ggml-hex: %s dspcall : response seq mismatch: got %llu expected %llu\n",
                       this->c_name(), (unsigned long long) rsp.seq, (unsigned long long) expected_seq);
        this->mark_dsp_fatal(GGML_HEXAGON_AEE_EBADSTATE, "dspcall response seq mismatch");
        return static_cast<int>(GGML_HEXAGON_AEE_EBADSTATE);
    }

    const uint64_t rtt_t_done_ns = this->rtt_enabled ? ggml_hexagon_rtt_now_ns() : 0;

    if (rsp.status == HTP_STATUS_OK) {
        const uint32_t injected = ggml_hexagon_consume_test_inject_error_once();
        if (injected > HTP_STATUS_OK) {
            GGML_LOG_WARN("ggml-hex: %s test-fault-inject overriding dsp-rsp OK -> %s (%u)\n",
                          this->c_name(), status_to_str(injected), (unsigned) injected);
            rsp.status = injected;
        }
    }

    if (rsp.status == HTP_STATUS_MOE_MISS) {
        this->moe_miss_pending  = true;
        this->moe_miss_node_idx = rsp.miss_node_idx;
    } else if (rsp.status > HTP_STATUS_OK) {
        GGML_LOG_ERROR("ggml-hex: %s dspcall : dsp-rsp %s\n", this->c_name(), status_to_str(rsp.status));
        this->set_nonfatal_error(rsp.status);
    }

    op_queue->pop(rsp, dbuf);

    this->batch_rsp_seq.store(rsp.seq, std::memory_order_release);

    if (opt_opbufstat) {
        ggml_hexagon_opbufstat_emit(rsp);
    }

    // P1-I.1: Update/calibrate adaptive DMA pacing ONLY on primary session decode batches
    // (prefill guard prevents prefill chunks from poisoning the decode baseline;
    // mdev sub-sessions receive pacing flags broadcast from the primary session).
    if (this->mdev.idx == 0) {
        this->sync_bw_mode();
        if (this->bw_ctrl.is_active()) {
            this->bw_ctrl.on_batch_complete(rsp.dma_stats, rsp.usecs, batch_is_bw_decode);
            if (this->bw_ctrl.ddr_level != this->bw_last_logged_level) {
                GGML_LOG_INFO("ggml-hex: %s DMA pacing ddr_level %d->%d (fg_ddr=%.1f GB/s dsp_wait=%.1f/%.1f cyc/KiB pace_ap=%u yield_poll=%d)\n",
                              this->c_name(), this->bw_last_logged_level, this->bw_ctrl.ddr_level,
                              this->bw_ctrl.ewma_fg_ddr_gbps,
                              this->bw_ctrl.ewma_dsp_wait_cyc_kb, this->bw_ctrl.dsp_wait_base_cyc_kb,
                              this->bw_ctrl.desired_pace_ap(true),
                              this->bw_ctrl.should_yield_cpu_poll() ? 1 : 0);
                this->bw_last_logged_level = this->bw_ctrl.ddr_level;
            }
        }
    }

    if (!this->batch_spin.empty()) {
        this->batch_spin.erase(rsp.seq);
    }
    if (this->mdev.idx == 0 && !this->batch_bw_decode.empty()) {
        this->batch_bw_decode.erase(rsp.seq);
    }

    if (this->rtt_enabled) {
        this->rtt_note_done(rsp, rtt_t_done_ns);
    }

    return 0;
}

void ggml_hexagon_session::flush_pending(bool all, bool yield_cpu_poll) {
    const bool sub_yield_poll = yield_cpu_poll || this->bw_ctrl.should_yield_cpu_poll();
    for (auto & sub : this->mdev.sessions) {
        sub->flush_pending(all, sub_yield_poll);
        if (sub->last_error > HTP_STATUS_OK) {
            this->set_nonfatal_error(sub->last_error.load(std::memory_order_acquire));
        }
        if (sub->is_dsp_fatal()) {
            this->mark_dsp_fatal(sub->get_dsp_fatal_err(), "sub-session fatal");
        }
    }

    ggml_hexagon_wait_state wait_state;
    while (this->batch_rsp_seq.load(std::memory_order_acquire) < this->batch_req_seq.load(std::memory_order_acquire)) {
        if (this->has_error()) {
            break;
        }
        const bool spin_poll = this->want_spin_for_next_seq(yield_cpu_poll);
        const bool blocking  = wait_state.should_block(spin_poll);
        const int err = this->poll_one_self_response_locked(blocking, yield_cpu_poll);
        if (ggml_hexagon_is_retryable_read_err(err)) {
            if (this->has_error()) {
                break;
            }
            const auto dec = wait_state.on_empty(spin_poll, blocking, []() {
                return ggml_hexagon_rtt_now_ns() / 1000000ULL;
            });
            if (dec.timed_out) {
                this->mark_dsp_fatal(GGML_HEXAGON_AEE_EEXPIRED, "flush_pending watchdog timeout");
                break;
            }
            continue;
        }
        if (err != 0) {
            break;
        }
        wait_state.reset_for_next_seq();
        if (!all) {
            break;
        }
    }
}

void ggml_hexagon_session::flush_sync(bool all) {
    flush_async();
    flush_pending(all);
}

void ggml_hexagon_session::flush_sync_if_needed() {
    std::lock_guard<std::mutex> lk(flush_mtx);
    if (!is_idle()) {
        try {
            flush_sync();
        } catch (const std::exception & exc) {
            GGML_LOG_ERROR("ggml-hex: %s flush_sync_if_needed exception: %s\n", this->c_name(), exc.what());
            this->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        } catch (...) {
            GGML_LOG_ERROR("ggml-hex: %s flush_sync_if_needed unknown exception\n", this->c_name());
            this->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        }
    }
}

bool ggml_hexagon_session::drain_and_clear_nonfatal_error() {
    std::lock_guard<std::mutex> lk(flush_mtx);
    bool all_ok = true;
    for (auto & sub : this->mdev.sessions) {
        if (sub && !sub->drain_and_clear_nonfatal_error()) {
            all_ok = false;
            if (sub->is_dsp_fatal()) {
                this->mark_dsp_fatal(sub->get_dsp_fatal_err(), "sub-session error drain");
            }
        }
    }

    {
        std::lock_guard<std::mutex> plk(peers_mtx);
        this->virt_peers.clear();
        this->phys_peers.clear();
    }
    if (this->op_batch) {
        this->op_batch->reset();
    }
    if (this->op_queue) {
        // Never invoke op_queue->pop() during post-teardown error drain: with
        // opt_profile != 0, op_cache holds raw ggml_tensor* from freed graphs.
        this->op_queue->clear_op_cache();
    }
    this->moe_miss_pending  = false;
    this->moe_miss_node_idx = 0;
    this->graph_cache.clear();

    if (this->is_dsp_fatal() || !all_ok) {
        return false;
    }

    // Drain any in-flight batches that flush_pending() left unread after
    // surfacing an earlier non-fatal DSP op error on a pipelined batch.
    if (this->valid_queue && this->queue) {
        ggml_hexagon_wait_state wait_state;
        while (this->batch_rsp_seq < this->batch_req_seq) {
            if (this->is_dsp_fatal()) {
                return false;
            }
            struct htp_opbatch_rsp rsp;
            uint32_t               rsp_size = 0;
            uint32_t               flags    = 0;
            struct dspqueue_buffer dbuf{};
            uint32_t               n_dbufs  = 0;

            int err = dspqueue_read(this->queue, &flags, 1, &n_dbufs, &dbuf,
                                    sizeof(rsp), &rsp_size, (uint8_t *) &rsp, DSPQUEUE_TIMEOUT);
            if (ggml_hexagon_is_retryable_read_err(err)) {
                if (this->is_dsp_fatal()) {
                    return false;
                }
                const auto dec = wait_state.on_empty(/*want_spin=*/false, /*was_blocking=*/true, []() {
                    return ggml_hexagon_rtt_now_ns() / 1000000ULL;
                });
                if (dec.timed_out) {
                    this->mark_dsp_fatal(GGML_HEXAGON_AEE_EEXPIRED, "drain_and_clear_nonfatal_error timeout");
                    return false;
                }
                continue;
            }
            if (err != 0) {
                this->mark_dsp_fatal((uint32_t) err, "drain_and_clear_nonfatal_error dspqueue_read");
                return false;
            }
            wait_state.reset_for_next_seq();
            if (!htp_opbatch_rsp_size_ok(rsp_size, n_dbufs) || !htp_opbatch_rsp_magic_ok(rsp.abi_magic)) {
                this->mark_dsp_fatal(GGML_HEXAGON_AEE_EBADSTATE, "drain_and_clear_nonfatal_error ABI mismatch");
                return false;
            }
            if (rsp.seq != this->batch_rsp_seq.load(std::memory_order_acquire) + 1) {
                this->mark_dsp_fatal(GGML_HEXAGON_AEE_EBADSTATE, "drain_and_clear_nonfatal_error seq mismatch");
                return false;
            }
            const uint64_t rtt_t_done_ns = this->rtt_enabled ? ggml_hexagon_rtt_now_ns() : 0;
            this->batch_rsp_seq.store(rsp.seq, std::memory_order_release);
            if (this->rtt_enabled) {
                this->rtt_note_done(rsp, rtt_t_done_ns);
            }
        }
    }

    this->batch_spin.clear();
    if (this->mdev.idx == 0) {
        this->batch_bw_decode.clear();
    }

    const uint64_t drained_seq = this->batch_rsp_seq.load(std::memory_order_acquire);
    for (const auto & sub : this->mdev.sessions) {
        if (sub && sub->batch_rsp_seq.load(std::memory_order_acquire) != drained_seq) {
            this->mark_dsp_fatal(GGML_HEXAGON_AEE_EBADSTATE, "drain_and_clear_nonfatal_error mdev seq divergence");
            return false;
        }
    }

    const uint32_t prev_err = this->last_error.exchange(HTP_STATUS_OK, std::memory_order_acq_rel);
    this->sync_error_reported.store(false, std::memory_order_release);
    this->recovery_gen.fetch_add(1, std::memory_order_acq_rel);
    if (prev_err > HTP_STATUS_OK) {
        GGML_LOG_WARN("ggml-hex: %s cleared sticky non-fatal DSP error (%s) after backend teardown\n",
                      this->c_name(), status_to_str(prev_err));
    }
    return true;
}

bool ggml_hexagon_session::is_idle() const {
    {
        std::lock_guard<std::mutex> lk(peers_mtx);
        if (!virt_peers.empty() || !phys_peers.empty()) {
            return false;
        }
    }
    if (op_batch && op_batch->n_ops != 0) {
        return false;
    }
    if (batch_rsp_seq.load(std::memory_order_acquire) != batch_req_seq.load(std::memory_order_acquire)) {
        return false;
    }
    for (const auto & sub : mdev.sessions) {
        if (!sub->is_idle()) {
            return false;
        }
    }
    return true;
}

void ggml_hexagon_session::start_batch() {
    if (this->mdev.count > 1) {
        enqueue_mdev_group();
    }
}

void ggml_hexagon_session::flush_batch(size_t min_ops) {
    if (op_batch->n_ops < min_ops) {
        g_p1a_noop_flushes.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    flush_batch_slice(0, /*keep_batch=*/false);
}

void ggml_hexagon_session::flush_batch_slice(uint32_t start_op, bool keep_batch) {
    if (start_op >= op_batch->n_ops || this->has_error()) {
        if (!keep_batch) {
            op_batch->reset();
        }
        return;
    }

    const uint32_t rem_ops = op_batch->n_ops - start_op;
    record_p1a_batch_stats(rem_ops, op_batch->n_bufs, op_batch->n_tens);

    if (start_op == 0) {
        op_batch->sort_buffers();
        if (this->compile_sink != nullptr) {
            ggml_hexagon_compiled_batch cb;
            cb.h_bufs.assign(op_batch->h_bufs.begin(), op_batch->h_bufs.begin() + op_batch->n_bufs);
            cb.h_tens.assign(op_batch->h_tens.begin(), op_batch->h_tens.begin() + op_batch->n_tens);
            cb.h_ops.assign(op_batch->h_ops.begin(), op_batch->h_ops.begin() + op_batch->n_ops);
            cb.b_vmem = op_batch->b_vmem;
            this->compile_sink->push_back(std::move(cb));
        }
    }

    htp_opbatch_req req {};
    dspqueue_buffer dbuf{};

    // Compute candidate sequence without committing batch_req_seq until all
    // op_queue pushes succeed and dspqueue_write() accepts the batch, so an
    // error surfaced during flush_pending() never leaves a ghost request seq.
    const uint64_t seq = this->batch_req_seq.load(std::memory_order_acquire) + 1;

    if (start_op == 0) {
        op_batch->update_mdev_group(this->mdev.idx);
    }

    if (!op_queue->push(req, dbuf, op_batch, seq, start_op)) {
        flush_pending(false);
        if (this->has_error()) {
            if (!keep_batch) {
                op_batch->reset();
            }
            return;
        }
        op_queue->push(req, dbuf, op_batch, seq, start_op);
    }

    const size_t n_subs = this->mdev.sessions.size();
    std::vector<htp_opbatch_req> sub_reqs(n_subs);
    std::vector<dspqueue_buffer> sub_dbufs(n_subs);

    for (size_t i = 0; i < n_subs; ++i) {
        auto & sub = this->mdev.sessions[i];
        if (start_op == 0) {
            op_batch->update_mdev_group(sub->mdev.idx);
        }

        if (!sub->op_queue->push(sub_reqs[i], sub_dbufs[i], op_batch, seq, start_op)) {
            sub->flush_pending(false, this->bw_ctrl.should_yield_cpu_poll());
            if (sub->has_error() || this->has_error()) {
                if (sub->is_dsp_fatal()) {
                    this->mark_dsp_fatal(sub->get_dsp_fatal_err(), "sub-session flush_pending");
                } else {
                    const uint32_t sub_err = sub->last_error.load(std::memory_order_acquire);
                    if (sub_err > HTP_STATUS_OK) {
                        this->last_error.store(sub_err, std::memory_order_release);
                    }
                }
                if (!keep_batch) {
                    op_batch->reset();
                }
                return;
            }
            sub->op_queue->push(sub_reqs[i], sub_dbufs[i], op_batch, seq, start_op);
        }
    }

    uint32_t pace_ap = 0u;
    uint32_t pace_flags = 0u;
    this->prepare_batch_pacing(seq, /*broadcast_subs=*/true, pace_ap, pace_flags);

    for (size_t i = 0; i < n_subs; ++i) {
        auto & sub = this->mdev.sessions[i];
        sub_reqs[i].dma_pace_ap    = pace_ap;
        sub_reqs[i].dma_pace_flags = pace_flags;

        HEX_VERBOSE("ggml-hex: %s queue-opbatch: %p size %u\n", sub->c_name(), sub_dbufs[i].ptr, sub_dbufs[i].size);

        int err = dspqueue_write(sub->queue, 0, 1, &sub_dbufs[i], sizeof(sub_reqs[i]), (const uint8_t *) &sub_reqs[i], DSPQUEUE_TIMEOUT);
        if (err != 0) {
            for (size_t j = i; j < n_subs; ++j) {
                this->mdev.sessions[j]->batch_spin.erase(seq);
            }
            this->batch_spin.erase(seq);
            if (this->mdev.idx == 0) {
                this->batch_bw_decode.erase(seq);
            }
            sub->mark_dsp_fatal((uint32_t) err, "sub dspqueue_write");
            this->mark_dsp_fatal((uint32_t) err, "sub dspqueue_write");
            if (!keep_batch) {
                op_batch->reset();
            }
            return;
        }
        sub->batch_req_seq.store(seq, std::memory_order_release);
    }

    this->write_primary_opbatch(req, dbuf, seq, rem_ops, pace_ap, pace_flags);

    if (!keep_batch) {
        op_batch->reset();
    }
}

void ggml_hexagon_session::flush_compiled_batch(const ggml_hexagon_compiled_batch & cb, uint32_t start_op) {
    if (start_op >= cb.h_ops.size() || this->has_error()) {
        return;
    }

    const uint32_t rem_ops = (uint32_t) cb.h_ops.size() - start_op;
    const uint64_t nfl     = g_p1a_flushes.fetch_add(1, std::memory_order_relaxed) + 1;
    if (hex_p0_profile() && (nfl % 256) == 0) {
        char st[512];
        char mm[768];
        p1a_dsp_mmap_json(this->valid_handle ? this->handle : 0, mm, sizeof(mm));
        hex_p0_log("{\"ev\":\"p1a-snapshot\",%s,%s}", p1a_stats_json(st, sizeof(st)), mm);
    }
    this->snapshot_rtt_graph_v2();

    htp_opbatch_req req {};
    dspqueue_buffer dbuf{};

    const uint64_t seq = this->batch_req_seq.load(std::memory_order_acquire) + 1;

    if (!op_queue->push_compiled(req, dbuf, cb, seq, start_op)) {
        flush_pending(false);
        if (this->has_error()) {
            return;
        }
        op_queue->push_compiled(req, dbuf, cb, seq, start_op);
    }
    record_p1a_batch_stats(req.n_ops, req.n_bufs, req.n_tensors);

    uint32_t pace_ap = 0u;
    uint32_t pace_flags = 0u;
    this->prepare_batch_pacing(seq, /*broadcast_subs=*/false, pace_ap, pace_flags);

    this->write_primary_opbatch(req, dbuf, seq, rem_ops, pace_ap, pace_flags);
}

void ggml_hexagon_session::prepare_node_buffers(const htp_opnode & node) {
    auto clone_tensor_buffer = [this](const ggml_tensor * t) {
        auto sbuf = this->mmap_tensor(t);
        if (!sbuf) return;
        if (sbuf->sess != this) {
            this->clone_buffer(sbuf);
        }
        for (auto & sub : this->mdev.sessions) {
            sub->clone_buffer(sbuf);
        }
    };

    for (auto t : node.get_inputs()) {
        clone_tensor_buffer(t);
    }
    for (auto t : node.get_outputs()) {
        clone_tensor_buffer(t);
    }
}

void ggml_hexagon_session::enqueue_op(const htp_opnode & node) {
    if (this->has_error()) {
        return;
    }

    prepare_node_buffers(node);

    const bool fits_tensors = op_batch->fit_tensors(node);
    if (opt_opfusion && fits_tensors && op_batch->try_fuse(node)) {
        return;
    }

    htp_opnode carried_fused;
    const htp_opnode * pending = &node;
    if (op_batch->full() || !fits_tensors) {
        if (!fits_tensors) {
            const char * why = "ok";
            op_batch->fit_tensors(node, &why);
            g_p1a_fit_flush.fetch_add(1, std::memory_order_relaxed);
            if      (strcmp(why, "bufs") == 0) g_p1a_fit_bufs.fetch_add(1, std::memory_order_relaxed);
            else if (strcmp(why, "tens") == 0) g_p1a_fit_tens.fetch_add(1, std::memory_order_relaxed);
            else if (strcmp(why, "vmem") == 0) g_p1a_fit_vmem.fetch_add(1, std::memory_order_relaxed);
            if (opt_opfusion && op_batch->try_pop_and_fuse_across_flush(node, carried_fused)) {
                pending = &carried_fused;
            }
        }
        flush_async();
        if (this->has_error()) {
            return;
        }
    }

    if (op_batch->empty()) {
        // v2: a batch belongs to the graph that opened it.  Snapshot here (not
        // at flush time) so ops from a following graph cannot retag a batch
        // that is still open; rtt_note_write() copies this into the slot.
        this->snapshot_rtt_graph_v2();
        start_batch();
        if (!op_batch->fit_tensors(*pending)) {
            g_p1a_fit_empty_fail.fetch_add(1, std::memory_order_relaxed);
            GGML_LOG_ERROR("ggml-hex: %s op does not fit into empty batch (vmem/tensor/buffer limit exceeded)\n", c_name());
            op_batch->reset();
            this->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
            return;
        }
    }

    op_batch->add_op(*pending);
    if (opt_opfusion && pending->opcode == HTP_OP_GATED_DELTA_NET) {
        op_batch->try_fuse_l2_gdn();
    } else if (opt_opfusion && pending->opcode == HTP_OP_CPY && pending->node && pending->node->op == GGML_OP_CPY) {
        op_batch->try_fuse_conv_snap();
    } else if (opt_opfusion && pending->opcode == HTP_OP_ADD) {
        if (!op_batch->try_fuse_clsm_gate() &&
            !op_batch->try_fuse_residual_proj() &&
            !op_batch->try_fuse_top_k_mask() &&
            !op_batch->try_fuse_qsa_expand_add()) {
            op_batch->try_fuse_dflash2_conv();
        }
    } else if (opt_opfusion && pending->opcode == HTP_OP_SCALE) {
        op_batch->try_fuse_qsa_mean_pool();
    } else if (opt_opfusion && pending->opcode == HTP_OP_SUM_ROWS) {
        op_batch->try_fuse_qsa_lightning_indexer();
    } else if (opt_opfusion && pending->opcode == HTP_OP_DIV) {
        op_batch->try_fuse_moe_router();
    } else if (opt_opfusion && pending->opcode == HTP_OP_CONCAT) {
        if (!op_batch->try_fuse_topk_concat()) {
            op_batch->try_fuse_fa_qsa_stats();
        }
    } else if (opt_opfusion && pending->opcode == HTP_OP_GLU_SIGMOID) {
        op_batch->try_fuse_cont_glu_sigmoid();
        op_batch->try_fuse_hadamard_glu_sigmoid();
    }
}

void ggml_hexagon_session::enqueue_mdev_group() {
    htp_opnode group_node(HTP_OP_MDEV_GROUP);

    ggml_tensor dummy_t = make_fence_tensor(this->mdev_fence_slot, this->mdev.count);
    dummy_t.op_params[0] = (int32_t) this->mdev.idx;

    ggml_tensor * node = group_node.add_dummy(dummy_t);
    node->src[0] = node;
    group_node.init(node);
    group_node.outputs.clear();

    for (auto & sub : this->mdev.sessions) {
        sub->clone_buffer(this->fence_buf);
    }

    op_batch->add_op(group_node);
}

void ggml_hexagon_session::enqueue_cpy(const ggml_tensor * src, ggml_tensor * dst, const ggml_tensor * sync_tensor, uint32_t fence_seq) {
    const bool with_fence = sync_tensor != nullptr;
    htp_opnode cpy_node(with_fence ? HTP_OP_CPY_FENCE : HTP_OP_CPY);

    ggml_tensor* node = cpy_node.add_dummy(*dst);
    node->op     = GGML_OP_CPY;
    node->src[0] = const_cast<ggml_tensor *>(src);
    node->src[1] = with_fence ? cpy_node.add_dummy(*sync_tensor) : nullptr;
    if (with_fence) {
        node->op_params[0] = (int32_t) fence_seq;
    }

    cpy_node.init(node);
    const bool ok = htp_kparams_solve(this, node, cpy_node.kernel_params);
    if (ok && !with_fence && cpy_node.kparams<htp_copy_kernel_params>()->total_elems == 0) {
        return;
    }
    this->enqueue_op(cpy_node);
}

void ggml_hexagon_session::enqueue_fence(const ggml_tensor * sync_tensor, uint32_t fence_seq, bool wait) {
    htp_opnode sync_node(HTP_OP_FENCE);

    ggml_tensor* node = sync_node.add_dummy(*sync_tensor);
    node->op           = GGML_OP_NONE;
    node->src[0]       = node;
    node->op_params[0] = (int32_t) fence_seq;
    node->op_params[1] = wait ? 0 : 1;

    sync_node.init(node);
    this->enqueue_op(sync_node);
}

void ggml_hexagon_session::enqueue_allreduce(
    const ggml_tensor * dst,
    const std::vector<const ggml_tensor *> & src_tensors,
    const std::vector<const ggml_tensor *> & sync_tensors,
    uint32_t rank,
    uint32_t n_ranks,
    uint32_t fence_seq_entry,
    uint32_t fence_seq_exit
) {
    htp_opnode ar_node(HTP_OP_ALLREDUCE);

    ggml_tensor* node = ar_node.add_dummy(*dst);
    node->op           = GGML_OP_NONE;
    node->op_params[0] = (int32_t) fence_seq_entry;
    node->op_params[1] = (int32_t) fence_seq_exit;

    ar_node.init(node);

    ar_node.inputs.clear();
    for (size_t i = 0; i < src_tensors.size(); i++) {
        ar_node.inputs.push_back(src_tensors[i]);
    }
    for (size_t i = 0; i < sync_tensors.size(); i++) {
        ar_node.inputs.push_back(ar_node.add_dummy(*sync_tensors[i]));
    }

    ar_node.outputs.clear();
    for (size_t i = 0; i < src_tensors.size(); i++) {
        ar_node.outputs.push_back(src_tensors[i]);
    }

    htp_kparams_solve_allreduce(
        this, dst, rank, n_ranks, false, false, /*is_shard_ok=*/ false,
        ar_node.kparams<htp_allreduce_kernel_params>());

    this->enqueue_op(ar_node);
}

ggml_hexagon_shared_buffer * ggml_hexagon_session::mmap_tensor(const ggml_tensor * t) {
    if (!t) return nullptr;

    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
    if (!sbuf->mapped) {
        const bool is_weight = ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        const bool extended  = opt_dma64 && is_weight && !sbuf->use_32bit_mapping;
        sbuf->mmap(extended);
    }
    return sbuf;
}

// Fusion runs before enqueue_op() maps the tensors, so mirror mmap_tensor()'s choice for an
// unmapped buffer. Once mapped, report the actual flag: the fused kernel cannot access extended
// (DMA64) buffers and must not replace a chain whose destination is one of them.
bool htp_session_tensor_is_extended(const struct ggml_hexagon_session * sess, const struct ggml_tensor * t) {
    if (!sess || !t || !t->buffer || !t->buffer->context) {
        return false;
    }
    const auto * sbuf = static_cast<const ggml_hexagon_shared_buffer *>(t->buffer->context);
    if (sbuf->mapped) {
        return sbuf->extended;
    }
    const bool is_weight = ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    return opt_dma64 && !sbuf->pinned && is_weight && !sbuf->use_32bit_mapping;
}

bool ggml_hexagon_session::clone_buffer(const ggml_hexagon_shared_buffer * sbuf)
{
    GGML_ASSERT(sbuf && sbuf->mem);
    if (sbuf->sess == this) return true;

    auto mem = sbuf->mem;
    int   fd = mem->fd;

    GGML_ASSERT(fd >= 0);

    if (this->cloned_buffers.find(fd) != this->cloned_buffers.end()) return true;

    GGML_ASSERT(sbuf->mapped);

    HEX_VERBOSE("ggml-hex: %s clone-buffer: %s base %p size %zu fd %d\n", this->name.c_str(),
                sbuf->c_name(), sbuf->base(), sbuf->size(), fd);

    auto clone = std::make_unique<ggml_hexagon_shared_buffer>(this, *sbuf);
    try {
        clone->mmap(sbuf->extended);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s lazy mapping of buffer context failed: %s\n", this->c_name(), exc.what());
        return false;
    }

    this->cloned_buffers[fd] = std::move(clone);
    mem->mapped_clones.insert(this);
    return true;
}

void ggml_hexagon_session::release_buffer(const ggml_hexagon_shared_buffer * sbuf) {
    GGML_ASSERT(sbuf && sbuf->mem);

    auto mem = sbuf->mem;
    int   fd = mem->fd;

    GGML_ASSERT(fd >= 0);

    auto it = this->cloned_buffers.find(fd);
    if (it != this->cloned_buffers.end()) {
        auto clone = std::move(it->second);
        this->cloned_buffers.erase(it);
        g_hexagon_buffer_gen.fetch_add(1, std::memory_order_release);
    }
    mem->mapped_clones.erase(this);
}

void ggml_hexagon_session::unclone_buffer(const ggml_hexagon_shared_buffer * sbuf) {
    GGML_ASSERT(sbuf && sbuf->mem);

    auto mem = sbuf->mem;
    std::vector<ggml_hexagon_session *> sessions(mem->mapped_clones.begin(), mem->mapped_clones.end());

    for (auto * sess : sessions) {
        sess->release_buffer(sbuf);
    }
}

static size_t ggml_hexagon_measure_max_vmem(ggml_hexagon_session *sess) {
    // Allocate a bunch pinned buffers till failure.
    // This is kind of expensive but handy for figuring out exactly how much we can mmap on a specific device.
    // Typically we're going to allocate all/most of these buffers anyway for the model weights.

    std::vector<ggml_hexagon_shared_buffer *> sbufs;

    const size_t MiB = 1024 * 1024;
    const size_t GiB = MiB  * 1024;

    size_t vmem = 0;
    size_t step = 256u * MiB;

    try {
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;

        while (1) {
            sbufs.push_back(new ggml_hexagon_shared_buffer(sess, step, true));
            vmem += step;
        }
    } catch (...) { }

    for (auto b : sbufs) { delete b; }

    return vmem - step; // backoff to account for overhead from internal mappings
}

static void ggml_hexagon_dspqueue_error_cb(dspqueue_t queue, AEEResult error, void * context) {
    GGML_UNUSED(queue);
    auto * st = static_cast<ggml_hexagon_dsp_fatal_state *>(context);
    if (!st) {
        return;
    }
    st->err.store((uint32_t) error, std::memory_order_release);
    if (!st->fatal.exchange(true, std::memory_order_acq_rel)) {
        GGML_LOG_ERROR("ggml-hex: dspqueue error_callback reported fatal DSP error 0x%08x\n",
                       (unsigned) error);
    }
}

void ggml_hexagon_session::allocate(const ggml_hexagon_device_config & config) noexcept(false) {
    int phys_idx = config.physical_idx;
    int virt_idx = config.virtual_idx;

    this->valid_session = false;
    this->valid_handle  = false;
    this->valid_queue   = false;
    this->valid_iface   = false;

    this->name          = config.name;
    this->phys_idx      = phys_idx;
    this->virt_idx      = virt_idx;
    this->domain_id     = config.domain_id;
    this->session_id    = 0;
    this->batch_req_seq = 0;
    this->batch_rsp_seq = 0;
    this->last_error    = HTP_STATUS_OK;
    this->sync_error_reported = false;
    if (!this->dsp_fatal_state) {
        this->dsp_fatal_state = std::make_unique<ggml_hexagon_dsp_fatal_state>();
    } else {
        this->dsp_fatal_state->fatal.store(false, std::memory_order_relaxed);
        this->dsp_fatal_state->err.store(0, std::memory_order_relaxed);
    }

    GGML_LOG_DEBUG("ggml-hex: %s allocating new session : domain %u phys-idx %u virt-idx %u\n", this->name.c_str(), this->domain_id, phys_idx, virt_idx);

    if (config.domain_id < 0 || config.domain_name.empty()) {
        GGML_LOG_ERROR("ggml-hex: %s: invalid physical CDSP core %d\n", config.name.c_str(), config.physical_idx);
        throw std::runtime_error("ggml-hex: invalid physical CDSP core");
    }

    const std::string & dom_name = config.domain_name;

    // Create new session if virtual_idx > 0
    if (virt_idx > 0) {
        struct remote_rpc_reserve_new_session n {};
        n.domain_name_len  = dom_name.size();
        n.domain_name      = const_cast<char *>(dom_name.c_str());
        n.session_name     = const_cast<char *>(this->name.c_str());
        n.session_name_len = this->name.size();
        n.session_id       = virt_idx;

        GGML_LOG_INFO("htp-probe reserve begin\n");
        int err = remote_session_control(FASTRPC_RESERVE_NEW_SESSION, (void *) &n, sizeof(n));
        GGML_LOG_INFO("htp-probe reserve rc=0x%x\n", (unsigned) err);
        if (err != AEE_SUCCESS) {
            GGML_LOG_ERROR("ggml-hex: %s failed to reserve new session (physical %d, virtual %d) : error 0x%x\n",
                           this->c_name(), phys_idx, virt_idx, err);
            throw std::runtime_error("ggml-hex: remote_session_control(new-sess) failed (see log for details)");
        }

        // Save the IDs
        this->session_id    = n.session_id;
        this->domain_id     = n.effective_domain_id;
        this->valid_session = true;
    } else {
        struct remote_rpc_effective_domain_id eff {};
        eff.domain_name     = const_cast<char *>(dom_name.c_str());
        eff.domain_name_len = dom_name.size();
        eff.session_id      = 0;

        GGML_LOG_INFO("htp-probe domain begin\n");
        int err = remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, (void *) &eff, sizeof(eff));
        GGML_LOG_INFO("htp-probe domain rc=0x%x\n", (unsigned) err);
        if (err == AEE_SUCCESS) {
            this->domain_id = eff.effective_domain_id;
        } else {
            GGML_LOG_DEBUG("ggml-hex: %s FASTRPC_GET_EFFECTIVE_DOMAIN_ID returned 0x%x, using domain_id %d\n",
                           this->name.c_str(), err, this->domain_id);
        }
    }

    // Enable unsigned modules
    {
        struct remote_rpc_control_unsigned_module u;
        u.domain = this->domain_id;
        u.enable = 1;
        GGML_LOG_INFO("htp-probe unsigned begin\n");
        int err  = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *) &u, sizeof(u));
        GGML_LOG_INFO("htp-probe unsigned rc=0x%x\n", (unsigned) err);
        if (err != AEE_SUCCESS) {
            GGML_LOG_ERROR("ggml-hex: %s failed to enable unsigned PD : error 0x%x\n", this->c_name(), err);
            throw std::runtime_error("ggml-hex: remote_session_control(unsign) failed (see log for details)");
        }
    }

    auto open_session = [&](const char * strategy, const std::string & prefix, std::string & uri_out) -> int {
        const std::string htp_uri = prefix + "libggml-htp-v" + std::to_string(opt_arch) +
                                    ".so?htp_iface_skel_handle_invoke&_modver=1.0";

        std::vector<char> session_uri(htp_uri.size() + 256);

        struct remote_rpc_get_uri u = {};
        u.session_id      = this->session_id;
        u.domain_name     = const_cast<char *>(dom_name.c_str());
        u.domain_name_len = dom_name.size();
        u.module_uri      = const_cast<char *>(htp_uri.c_str());
        u.module_uri_len  = htp_uri.size();
        u.uri             = session_uri.data();
        u.uri_len         = session_uri.size();

        GGML_LOG_INFO("htp-probe uri begin\n");
        int err = remote_session_control(FASTRPC_GET_URI, (void *) &u, sizeof(u));
        GGML_LOG_INFO("htp-probe uri rc=0x%x\n", (unsigned) err);
        if (err != AEE_SUCCESS) {
            snprintf(session_uri.data(), session_uri.size(), "%s&_dom=%s&_session=%u",
                     htp_uri.c_str(), dom_name.c_str(), this->session_id);

            HEX_VERBOSE("ggml-hex: %s failed to get URI (physical %d, virtual %d) : error 0x%x. Falling back to single session URI: %s\n",
                        this->c_name(), phys_idx, virt_idx, err, session_uri.data());
        }

        uri_out = session_uri.data();
        GGML_LOG_INFO("htp-probe open %s domain=%u arch=v%d begin\n", strategy, this->domain_id, opt_arch);
        err = htp_iface_open(session_uri.data(), &this->handle);
        GGML_LOG_INFO("htp-probe open %s rc=0x%x\n", strategy, (unsigned) err);
        return err;
    };

    const std::string lib_dir = htp_lib_dir();

    std::string session_uri;
    int err = AEE_EFAILED;

    // 1. Try opening session with absolute path in URI
    if (!lib_dir.empty()) {
        std::string abs_prefix = "file:///" + lib_dir;
        if (abs_prefix.back() != '/' && abs_prefix.back() != '\\') {
            abs_prefix += "/";
        }

        HEX_VERBOSE("ggml-hex: %s trying absolute path URI: %s\n", this->c_name(), abs_prefix.c_str());
        err = open_session("absolute", abs_prefix, session_uri);
        if (err != AEE_SUCCESS) {
            HEX_VERBOSE("ggml-hex: %s failed to open session with absolute path : uri %s error 0x%x\n",
                        this->c_name(), session_uri.c_str(), err);
        }
    }

    bool skip_env_open = false;
    // 2. Fallback to DSP search path via FASTRPC_MANAGE_DSP_LIBRARY_PATH
    if (err != AEE_SUCCESS && !lib_dir.empty()) {
        GGML_LOG_INFO("htp-probe search-path begin\n");
        int sp_err = htpdrv_set_dsp_search_path(this->domain_id, lib_dir, this->c_name());
        GGML_LOG_INFO("htp-probe search-path rc=0x%x\n", (unsigned) sp_err);
        if (sp_err == AEE_SUCCESS) {
            const int absolute_err = err;
            err = open_session("search", "file:///", session_uri);
#if defined(__ANDROID__)
            skip_env_open = ggml_hexagon_skip_env_open(absolute_err, err);
#else
            (void) absolute_err;
#endif
            if (err != AEE_SUCCESS) {
                HEX_VERBOSE("ggml-hex: %s failed to open session with search path : uri %s error 0x%x\n",
                            this->c_name(), session_uri.c_str(), err);
            }
        }
    }

    // 3. Fallback to process environment variables
    if (skip_env_open) {
        GGML_LOG_WARN("htp-probe skip env open after repeated session error 0x%x\n", (unsigned) err);
    } else if (err != AEE_SUCCESS && !lib_dir.empty()) {
        HEX_VERBOSE("ggml-hex: %s falling back to process env for DSP search path\n", this->c_name());
        htpdrv_set_dsp_env_path(lib_dir, this->c_name());
        err = open_session("env", "file:///", session_uri);
    }

    // Bare name attempt if lib_dir is empty and nothing was tried yet
    if (err != AEE_SUCCESS && lib_dir.empty()) {
        err = open_session("bare", "file:///", session_uri);
    }

    if (err != AEE_SUCCESS) {
        char err_buf[512];
        snprintf(err_buf, sizeof(err_buf),
                 "ggml-hex: %s failed to open session (arch=v%d, err=0x%x, uri=%s)",
                 this->c_name(), opt_arch, (unsigned) err, session_uri.c_str());
        GGML_LOG_ERROR("%s\n", err_buf);
        throw std::runtime_error(err_buf);
    }

    this->valid_handle = true;

    // Wire-ABI pairing: refuse to run against a mismatched skel revision.
    {
        uint32_t skel_abi = 0;
        const int abi_err = htp_iface_abi_version(this->handle, &skel_abi);
        if (abi_err != AEE_SUCCESS || skel_abi != HTP_IFACE_ABI_VERSION) {
            GGML_LOG_ERROR("ggml-hex: %s host/skel wire ABI mismatch: host=%u skel=%u (err=0x%x); "
                    "rebuild/redeploy host and skel from the same revision\n",
                    this->c_name(), (unsigned) HTP_IFACE_ABI_VERSION, (unsigned) skel_abi, (unsigned) abi_err);
            htp_iface_close(this->handle);
            this->handle = 0;
            this->valid_handle = false;
            throw std::runtime_error("ggml-hex: host/skel wire ABI mismatch (see log)");
        }
        GGML_LOG_INFO("ggml-hex: %s host/skel wire ABI negotiated: abi=%u\n",
                this->c_name(), (unsigned) skel_abi);
    }

    // Query HW info and resolve session options
    {
        unsigned int hw_n_threads = 0;
        unsigned int hw_n_hvx     = 0;
        unsigned int hw_n_hmx     = 0;
        unsigned long long hw_vtcm_size = 0;
        int hw_err = htp_iface_hwinfo(this->handle, &hw_n_threads, &hw_n_hvx, &hw_n_hmx, &hw_vtcm_size);
        if (hw_err == 0) {
            this->n_threads          = (std::min)((uint32_t) HTP_OP_MAX_NTHREADS, (uint32_t) hw_n_threads);
            const uint32_t max_n_hvx = (std::min)({this->n_threads - 1, (uint32_t) hw_n_hvx, (uint32_t) HTP_OP_MAX_NHVX});
            this->n_hvx              = opt_nhvx > 0 ? (uint32_t) (std::min)(opt_nhvx, (size_t) max_n_hvx) : max_n_hvx;
            this->n_hmx              = (opt_nhmx != 0) ? (uint32_t)hw_n_hmx : 0;
            this->vtcm_size          = (uint64_t)hw_vtcm_size;
            if (opt_vtcm_size > 0) {
                if (opt_vtcm_size > hw_vtcm_size) {
                    GGML_LOG_WARN("ggml-hex: %s VTCM override %zu exceeds HW size %llu\n", this->c_name(), opt_vtcm_size, hw_vtcm_size);
                }
                this->vtcm_size = opt_vtcm_size;
            }
            GGML_LOG_INFO("ggml-hex: %s hwinfo: threads %u, hvx %u, hmx %u, vtcm %llu MB\n",
                          this->c_name(), this->n_threads, this->n_hvx, this->n_hmx,
                          (unsigned long long)(this->vtcm_size / (1024 * 1024)));
        } else {
            GGML_LOG_WARN("ggml-hex: %s failed to query hwinfo (0x%x), using defaults\n", this->c_name(), hw_err);
            this->n_threads          = (std::min)(8u, (uint32_t) HTP_OP_MAX_NTHREADS);
            const uint32_t max_n_hvx = (std::min)(this->n_threads - 1, (uint32_t) HTP_OP_MAX_NHVX);
            this->n_hvx              = opt_nhvx > 0 ? (uint32_t) (std::min)(opt_nhvx, (size_t) max_n_hvx) : (std::min)(4u, max_n_hvx);
            this->n_hmx              = (opt_nhmx != 0) ? 1 : 0;
            this->vtcm_size          = opt_vtcm_size > 0 ? opt_vtcm_size : 8 * 1024 * 1024;
        }

        // Qwen4 diagnostic: the effective GDN select (cached from the env at
        // backend registration) and whether this session really has HMX.
        GGML_LOG_INFO("ggml-hex: %s Q4 GDN select=%d (%s), HMX available=%s (n_hmx=%u, GGML_HEXAGON_NHMX=%d)\n",
                      this->c_name(), opt_gdn_select,
                      opt_gdn_select >= 2 ? "hmx->hvx" : (opt_gdn_select == 1 ? "hvx" : "cpu"),
                      this->n_hmx > 0 ? "yes" : "no", this->n_hmx, opt_nhmx);

        // Logged here (not in ggml_hexagon_init) because llama.cpp installs its ggml log
        // callback only after backend registration, so init-time INFO lines are dropped.
        // Same policy function as the kparams solver -> the log states what will be used.
        const int moe_hvx_window = htp_moe_hvx_first_window(this->n_hvx);
        if (opt_mm_moe_hvx_first_max_nrows > 0) {
            GGML_LOG_INFO("ggml-hex: %s MoE HVX-first window = %d (env GGML_HEXAGON_MOE_HVX_FIRST_MAX_NROWS)\n",
                          this->c_name(), moe_hvx_window);
        } else {
            GGML_LOG_INFO("ggml-hex: %s MoE HVX-first window = %d (auto: n_hvx %u %s %d)\n",
                          this->c_name(), moe_hvx_window, this->n_hvx,
                          this->n_hvx >= HTP_MOE_HVX_WINDOW_NHVX_PLATEAU ? ">=" : "<",
                          HTP_MOE_HVX_WINDOW_NHVX_PLATEAU);
        }

        GGML_LOG_INFO("ggml-hex: %s split graph cache: entries=%zu max_nodes=%zu (GGML_HEXAGON_GRAPH_CACHE_ENTRIES=%d)\n",
                      this->c_name(), this->graph_cache.capacity(), this->graph_cache.max_total_nodes(),
                      opt_graph_cache_entries);
    }

    // Enable FastRPC QoS mode
    {
        struct remote_rpc_control_latency l;
        l.enable = 1;

        int err = remote_handle64_control(this->handle, DSPRPC_CONTROL_LATENCY, (void *) &l, sizeof(l));
        if (err != 0) {
            GGML_LOG_WARN("ggml-hex: failed to enable fastrpc QOS mode: 0x%08x\n", (unsigned) err);
        }
    }

    GGML_LOG_INFO("ggml-hex: %s new session : session-id %d domain-id %d uri %s handle 0x%lx\n", this->c_name(),
                  this->session_id, this->domain_id, session_uri.c_str(), (unsigned long) this->handle);

    const size_t req_q_size = (sizeof(htp_opbatch_req) * opt_opqueue * 2) + 1024;
    const size_t rsp_q_size = (sizeof(htp_opbatch_rsp) * opt_opqueue * 2) + 1024;

    // Now let's setup the DSP queue
    err = dspqueue_create(this->domain_id,
                          0,                                    // Flags
                          req_q_size,                           // Request  queue size (in bytes)
                          rsp_q_size,                           // Response queue size (in bytes)
                          nullptr,                              // Read packet callback (we handle reads explicitly)
                          ggml_hexagon_dspqueue_error_cb,       // Error callback (surfaces CDSP SSR even during noblock spin)
                          (void *) this->dsp_fatal_state.get(), // Dedicated atomic state (never accesses session fields)
                          &queue);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: %s dspqueue_create failed: 0x%08x\n", this->name.c_str(), (unsigned) err);
        throw std::runtime_error("ggml-hex: failed to create dspqueue (see log for details)");
    }

    this->valid_queue = true;

    // Export queue for use on the DSP
    err = dspqueue_export(queue, &this->queue_id);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: dspqueue_export failed: 0x%08x\n", (unsigned) err);
        throw std::runtime_error("ggml-hex: dspqueue export failed (see log for details)");
    }

    if (opt_etm) {
        err = htp_iface_etm(this->handle, 1);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: failed to enable ETM tracing: 0x%08x\n", (unsigned) err);
        }
    }

    // Allocate buffers and state for op batching
    this->op_queue = new ggml_hexagon_opqueue(this, opt_opbatch, opt_opqueue);

    this->fence_buf = new ggml_hexagon_fence_buffer(this, &dev_ctx->fence_buffer_type, 64 * 1024);
    if (this->mdev.count > 1) {
        this->mdev_fence_slot = this->alloc_fence(this->mdev.count);
    }

    if (!opt_vmem) {
        opt_vmem = ggml_hexagon_measure_max_vmem(this);
        GGML_LOG_INFO("ggml-hex: %s measured max vmem %zu\n", this->c_name(), opt_vmem);
    }
    const size_t shm_size = this->op_queue->shm_size();
    this->max_vmem = (opt_vmem > shm_size) ? (opt_vmem - shm_size) : opt_vmem;

    this->op_batch = new ggml_hexagon_opbatch(this, opt_opbatch, this->max_vmem);

    // Start dspqueue/opbatch processing
    err = htp_iface_start(this->handle, this->session_id, this->queue_id, this->n_hvx, opt_nhmx, opt_vtcm_size, this->max_vmem,
                          (uint32_t) opt_power_mode);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: %s failed to start session: 0x%08x\n", this->c_name(), (unsigned) err);
        throw std::runtime_error("ggml-hex: iface start failed (see log for details)");
    }
    this->valid_iface = true;
    if (opt_q4_dsp_boundary) {
        if (!(query_capabilities() & HTP_CAP_Q4_DSP_BOUNDARY)) {
            throw std::runtime_error("Q4 DSP boundary probe requires matching skel capability");
        }
        if (opt_q4_dsp_boundary >= 5 && !(query_capabilities() & HTP_CAP_Q4_BOUNDARY_STEPS)) {
            throw std::runtime_error("Q4 boundary step probe requires matching skel capability");
        }
        GGML_LOG_INFO("ggml-hex: Q4 DSP boundary skel capability confirmed\n");
    }
    GGML_LOG_INFO("ggml-hex: %s power mode: %s\n", this->c_name(), htp_power_mode_to_str(opt_power_mode));

    this->profiler_mode = HTP_PROF_DISABLED;
    const uint32_t req_prof_mode = htp_prof_sanitize_mode((uint32_t) opt_profile);
    if (req_prof_mode != HTP_PROF_DISABLED) {
        htp_iface_pmu_conf pmu_conf{};
        const size_t n_evt = std::min<size_t>(opt_pmu_evt.size(), HTP_PROF_PMU_NCNT);
        std::copy(opt_pmu_evt.begin(), opt_pmu_evt.begin() + n_evt, pmu_conf.events);

        err = htp_iface_profiler(this->handle, req_prof_mode, &pmu_conf);
        this->profiler_mode = htp_prof_session_mode_after_rpc(req_prof_mode, err);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: %s failed to enable profiling (mode=%u): 0x%08x\n",
                           this->c_name(), (unsigned) req_prof_mode, (unsigned) err);
        }
    }
}

void ggml_hexagon_session::rtt_init() {
    if (this->rtt_enabled) {
        return;
    }
    if (g_hexagon_config.rtt_trace.empty()) {
        return; // disabled: no allocation, no open, no log
    }
    const char * path = g_hexagon_config.rtt_trace.c_str();

    FILE * fp = fopen(path, "a");
    if (fp == NULL) {
        GGML_LOG_WARN("ggml-hex: %s cannot open GGML_HEXAGON_RTT_TRACE '%s'; RTT tracing disabled\n",
                      this->c_name(), path);
        return;
    }
    // Line buffering keeps each JSONL record in one append write when multiple
    // sessions share a path (v1 does not add cross-session locking).
    setvbuf(fp, NULL, _IOLBF, 0);

    std::unique_ptr<ggml_hexagon_rtt_slot[]> ring(
        new (std::nothrow) ggml_hexagon_rtt_slot[GGML_HEXAGON_RTT_RING]());
    if (!ring) {
        fclose(fp);
        GGML_LOG_WARN("ggml-hex: %s cannot allocate RTT ring; RTT tracing disabled\n", this->c_name());
        return;
    }

    this->rtt_ring       = std::move(ring);
    this->rtt_fp         = fp;
    this->rtt_path       = path;
    this->rtt_session_id = this->session_id;
    this->rtt_dropped    = 0;
    this->rtt_enabled    = true;

    GGML_LOG_INFO("ggml-hex: %s RTT trace -> %s\n", this->c_name(), path);
}

void ggml_hexagon_session::rtt_close() {
    if (!this->rtt_enabled) {
        return;
    }
    this->rtt_enabled = false;
    if (this->rtt_fp != NULL) {
        fflush(this->rtt_fp);
        fclose(this->rtt_fp);
        this->rtt_fp = NULL;
    }
    if (this->rtt_dropped > 0) {
        GGML_LOG_WARN("ggml-hex: %s RTT trace dropped %llu record(s)\n",
                      this->c_name(), (unsigned long long) this->rtt_dropped);
    } else {
        GGML_LOG_INFO("ggml-hex: %s RTT trace closed: %s\n", this->c_name(), this->rtt_path.c_str());
    }
    // v2-only exit summary; v1 keeps the default log byte-identical (no new line).
    if (opt_rtt_trace_v2) {
        GGML_LOG_INFO("ggml-hex: %s RTT graph summary: graphs=%llu cache_hits=%llu prep_ms=%.3f unique_uids=%zu\n",
                      this->c_name(),
                      (unsigned long long) this->rtt_n_graphs,
                      (unsigned long long) this->rtt_n_cache_hits,
                      (double) this->rtt_prep_ns / 1e6,
                      this->rtt_unique_uids.size());
    }
    this->rtt_ring.reset();
}

void ggml_hexagon_session::rtt_note_write(uint64_t seq, uint64_t t_write_ns, uint64_t t_write_ret_ns,
                                          uint32_t n_ops, uint32_t oppoll) {
    if (!this->rtt_enabled || !this->rtt_ring) {
        return;
    }
    ggml_hexagon_rtt_slot & slot = this->rtt_ring[seq % GGML_HEXAGON_RTT_RING];
    if (slot.used) {
        // Ring wrap: the oldest batch never got a response record.
        ++this->rtt_dropped;
    }
    slot = ggml_hexagon_rtt_slot();
    slot.seq            = seq;
    slot.t_write_ns     = t_write_ns;
    slot.t_write_ret_ns = t_write_ret_ns;
    slot.n_ops          = n_ops;
    slot.oppoll         = oppoll;
    slot.used           = true;
    if (opt_rtt_trace_v2) {
        // Snapshot of the graph that opened this batch (see enqueue_op()).
        slot.graph_uid       = this->batch_graph_uid;
        slot.graph_prep_ns   = this->batch_graph_prep_ns;
        slot.graph_nodes     = this->batch_graph_nodes;
        slot.graph_cache_hit = this->batch_graph_cache_hit;
    }
}

void ggml_hexagon_session::rtt_note_poll(uint64_t seq) {
    if (!this->rtt_enabled || !this->rtt_ring) {
        return;
    }
    ggml_hexagon_rtt_slot & slot = this->rtt_ring[seq % GGML_HEXAGON_RTT_RING];
    if (!slot.used || slot.seq != seq || slot.has_first_poll) {
        return;
    }
    slot.t_first_poll_ns = ggml_hexagon_rtt_now_ns();
    slot.has_first_poll  = true;
}

void ggml_hexagon_session::rtt_note_done(const htp_opbatch_rsp & rsp, uint64_t t_done_ns) {
    if (!this->rtt_enabled || !this->rtt_ring || this->rtt_fp == NULL) {
        return;
    }
    ggml_hexagon_rtt_slot & slot = this->rtt_ring[rsp.seq % GGML_HEXAGON_RTT_RING];

    if (!slot.used || slot.seq != rsp.seq) {
        // Missing slot (ring wrapped or unexpected seq): never fabricate times
        // or graph identity.  v2 emits the same record with null graph fields.
        ++this->rtt_dropped;
        ggml_hexagon_rtt_slot dropped;
        dropped.seq        = rsp.seq;
        dropped.n_ops_rsp  = rsp.n_ops;
        dropped.rsp_status = rsp.status;
        dropped.oppoll     = (uint32_t) opt_oppoll;
        dropped.dropped    = true;
        const std::string line = opt_rtt_trace_v2
                                     ? ggml_hexagon_rtt_json_v2(dropped, this->rtt_session_id)
                                     : ggml_hexagon_rtt_json_v1(dropped, this->rtt_session_id);
        fwrite(line.data(), 1, line.size(), this->rtt_fp);
        return;
    }

    slot.t_done_ns  = t_done_ns;
    slot.n_ops_rsp  = rsp.n_ops;
    slot.rsp_status = rsp.status;

    const std::string line = opt_rtt_trace_v2
                                 ? ggml_hexagon_rtt_json_v2(slot, this->rtt_session_id)
                                 : ggml_hexagon_rtt_json_v1(slot, this->rtt_session_id);
    fwrite(line.data(), 1, line.size(), this->rtt_fp);

    slot.used = false;
}

static std::mutex                                g_active_sessions_mtx;
static std::unordered_set<ggml_hexagon_session *> g_active_sessions;

void ggml_hexagon_session::release() noexcept(true) {
    GGML_LOG_INFO("ggml-hex: releasing session: %s\n", this->name.c_str());

    {
        std::lock_guard<std::mutex> lk(g_active_sessions_mtx);
        g_active_sessions.erase(this);
        for (ggml_hexagon_session * other : g_active_sessions) {
            std::lock_guard<std::mutex> other_lk(other->peers_mtx);
            other->virt_peers.erase(this);
            other->phys_peers.erase(this);
        }
    }
    {
        std::lock_guard<std::mutex> plk(peers_mtx);
        this->virt_peers.clear();
        this->phys_peers.clear();
    }

    // Drop every cached split graph before the DSP queue / buffers go away.
    // Entries hold non-owning ggml_tensor* pointers; clearing here keeps the
    // cache lifetime strictly bounded by the session.
    HEX_VERBOSE("ggml-hex: %s graph-cache stats: cap=%zu size=%zu nodes=%zu/%zu hits=%llu misses=%llu puts=%llu evictions=%llu oversized_skips=%llu\n",
                this->name.c_str(), this->graph_cache.capacity(), this->graph_cache.size(),
                this->graph_cache.total_nodes(), this->graph_cache.max_total_nodes(),
                (unsigned long long) this->graph_cache.hits(),
                (unsigned long long) this->graph_cache.misses(),
                (unsigned long long) this->graph_cache.puts(),
                (unsigned long long) this->graph_cache.evictions(),
                (unsigned long long) this->graph_cache.oversized_skips());
    this->graph_cache.clear();

    this->mdev.sessions.clear();

    int err;

    if (this->valid_iface) {
        // Stop dspqueue/opbatch processing
        err = htp_iface_stop(this->handle);
        if ((uint32_t) err == HTP_ERR_UNMAP_UNCONFIRMED) {
            GGML_LOG_ERROR("ggml-hex: %s stop reported unconfirmed DSP unmap (0x%08x); "
                    "continuing so close can retry\n", this->c_name(), (unsigned) err);
        } else if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: %s htp_iface_stop failed: 0x%08x (continuing teardown)\n",
                           this->c_name(), (unsigned) err);
            this->mark_dsp_fatal((uint32_t) err, "htp_iface_stop");
        }
    }

    // Flush/close the host-only RTT trace after the DSP queue is stopped and
    // before dspqueue_close().
    this->rtt_close();

    delete this->op_batch;
    delete this->op_queue;
    for (auto & it : this->cpy_fence_slots) {
        free_fence((void *) it.second, 1);
    }
    this->cpy_fence_slots.clear();

    if (this->fence_buf) {
        unclone_buffer(this->fence_buf);
        delete this->fence_buf;
        this->fence_buf = nullptr;
    }
    while (!this->cloned_buffers.empty()) {
        release_buffer(this->cloned_buffers.begin()->second.get());
    }

    if (opt_etm) {
        err = htp_iface_etm(this->handle, 0);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: warn : failed to disable ETM tracing: 0x%08x\n", (unsigned) err);
        }
    }

    if (this->valid_handle && htp_prof_mode_is_active(this->profiler_mode)) {
        htp_iface_pmu_conf pmu_conf{};
        err = htp_iface_profiler(this->handle, HTP_PROF_DISABLED, &pmu_conf);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: warn : failed to disable profiling: 0x%08x\n", (unsigned) err);
        }
        this->profiler_mode = HTP_PROF_DISABLED;
    }

    if (this->valid_queue) {
        err = dspqueue_close(queue);
        this->valid_queue = false;
        if (err != 0) {
            // Intentionally retain the 8-byte atomic state block if dspqueue_close
            // failed so any lingering FastRPC callback cannot UAF it.
            if (this->dsp_fatal_state) {
                (void) this->dsp_fatal_state.release();
            }
            GGML_LOG_ERROR("ggml-hex: %s dspqueue_close failed: 0x%08x (continuing teardown)\n",
                           this->c_name(), (unsigned) err);
        }
    }

    int close_err = AEE_SUCCESS;
    if (this->valid_handle) {
        close_err = htp_iface_close(this->handle);
    }

    if (this->quarantined_rpcmem && !this->quarantined_rpcmem->empty()) {
        const size_t n = this->quarantined_rpcmem->size();
        const bool direct_hap = this->quarantine_requires_leak.load(std::memory_order_relaxed);
        const bool unconfirmed = !this->valid_handle || close_err != AEE_SUCCESS || direct_hap;
        if (unconfirmed) {
            this->quarantined_rpcmem.release();
            GGML_LOG_ERROR("ggml-hex: %s leaked %zu quarantined rpcmem block(s) "
                    "(close=0x%x, direct_hap_unconfirmed=%d)\n",
                    this->c_name(), n, (unsigned) close_err, (int) direct_hap);
        } else {
            GGML_LOG_WARN("ggml-hex: %s close confirmed quarantined DSP unmaps; releasing %zu rpcmem block(s)\n",
                    this->c_name(), n);
        }
    }
}

ggml_hexagon_session::ggml_hexagon_session(const ggml_hexagon_device_config & config, ggml_backend_dev_t dev, uint32_t mdev_idx, uint32_t mdev_count) noexcept(false)
    : graph_cache(mdev_idx > 0 ? (size_t) 1 : (size_t) opt_graph_cache_entries) {
    this->dsp_fatal_state = std::make_unique<ggml_hexagon_dsp_fatal_state>();
    this->quarantined_rpcmem = std::make_unique<std::vector<std::shared_ptr<ggml_hexagon_rpcmem_block>>>();
    this->quarantined_rpcmem->reserve(8192);
    this->dev        = dev;
    this->dev_ctx    = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    this->mdev.idx   = mdev_idx;
    this->mdev.count = mdev_count > 0 ? mdev_count : (uint32_t) (1 + config.mdev_group.size());
    {
        std::lock_guard<std::mutex> lk(g_active_sessions_mtx);
        g_active_sessions.insert(this);
    }
    op_batch         = nullptr;
    op_queue         = nullptr;
    fence_buf        = nullptr;
    fence_seq        = ((uintptr_t)this) & 0xFFFF;
    {
        htp_bw_config bw_cfg = opt_dma_bw_cfg;
        bw_cfg.pace_mode     = g_dma_pace_mode.load(std::memory_order_acquire);
        this->bw_ctrl.init(bw_cfg);
    }

    try {
        allocate(config);
        // v1 traces the main queue only; mdev sub-sessions are not traced.
        if (this->mdev.idx == 0) {
            this->rtt_init();
        }
        if (this->mdev.idx == 0 && !config.mdev_group.empty()) {
            for (size_t i = 0; i < config.mdev_group.size(); i++) {
                this->mdev.sessions.push_back(std::make_unique<ggml_hexagon_session>(
                    config.mdev_group[i], this->dev, (uint32_t) (i + 1), this->mdev.count));
            }
        }
    } catch (const std::exception & exc) {
        release();
        throw;
    }
}

ggml_hexagon_session::~ggml_hexagon_session() noexcept(true) {
    if (hex_p0_profile()) {
        char st[512];
        char mm[768];
        p1a_dsp_mmap_json(this->valid_handle ? this->handle : 0, mm, sizeof(mm));
        hex_p0_log("{\"ev\":\"p1a-summary\",\"sess\":\"%s\",\"phase\":\"dtor\",%s,%s}",
                   c_name(), p1a_stats_json(st, sizeof(st)), mm);
    }
    release();
}

// ** backend interface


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

static inline bool ggml_hexagon_op_is_compute(const struct ggml_tensor * node) {
    return !ggml_op_is_empty(node->op) && !ggml_is_empty(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE);
}

static void ggml_hexagon_tensor_repack_with_buf(ggml_tensor * tensor, ggml_hexagon_session * sess,
                                                std::vector<uint8_t> & raw, bool single_thread) {
    if (tensor->data == nullptr || ggml_hexagon_tensor_is_tiled(tensor) || !ggml_hexagon_tensor_can_tile(tensor)) {
        return;
    }
    const size_t nbytes = ggml_nbytes(tensor);
    HEX_VERBOSE("ggml-hex: %s rt-repack %s|size %zu\n", sess->c_name(), htp_format_tensor(tensor, HTP_OPFMT_TENSOR).c_str(), nbytes);
    if (ggml_hexagon_tensor_is_q3k_compact(tensor)) {
        const size_t raw_slice     = ggml_row_size(tensor->type, tensor->ne[0]) * (size_t) tensor->ne[1];
        const size_t compact_slice = ggml_hexagon_expert_slot_size(tensor);
        const int64_t n_slices     = tensor->ne[2] * tensor->ne[3];
        GGML_ASSERT(compact_slice >= raw_slice);
        if (raw.size() < raw_slice) {
            raw.resize(raw_slice);
        }
        auto * base = static_cast<uint8_t *>(tensor->data);
        // Repack slices back-to-front using a single-slice scratch buffer:
        // because compact_slice >= raw_slice, slice s writes at s * compact_slice >= s * raw_slice
        // and never overwrites any unread lower slice [0 .. s - 1].
        for (int64_t s = n_slices - 1; s >= 0; --s) {
            memcpy(raw.data(), base + (size_t) s * raw_slice, raw_slice);
            htp_repack_q3k_compact(base + (size_t) s * compact_slice, raw.data(), tensor->ne[0], tensor->ne[1]);
        }
    } else {
        if (raw.size() < nbytes) {
            raw.resize(nbytes);
        }
        memcpy(raw.data(), tensor->data, nbytes);
        if (single_thread) {
            htp_repack_tensor_tiled_st(tensor, raw.data(), nbytes);
        } else {
            htp_repack_tensor_tiled(tensor, raw.data(), nbytes);
        }
    }
    ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_TILED);
}

static void ggml_hexagon_graph_repack(const ggml_cgraph * graph, ggml_hexagon_session * sess) {
    std::vector<ggml_tensor *> small_tensors;
    std::vector<ggml_tensor *> large_tensors;
    std::unordered_set<ggml_tensor *> seen;
    size_t small_total_bytes = 0;

    // Bound per-worker scratch memory to <= 32 MiB; larger tensors (e.g., lm_head)
    // repack sequentially using multi-threaded column-tile splitting.
    constexpr size_t kParallelTensorMaxBytes = 32u * 1024u * 1024u;

    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * n = graph->nodes[i];
        if (!ggml_hexagon_op_is_compute(n)) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) {
            ggml_tensor * w = n->src[0];
            if (!w || w->data == nullptr || ggml_hexagon_tensor_is_tiled(w) || !ggml_hexagon_tensor_can_tile(w)) {
                continue;
            }
            if (!seen.insert(w).second) {
                continue;
            }
            const size_t nbytes = ggml_nbytes(w);
            const size_t scratch_bytes = ggml_hexagon_tensor_is_q3k_compact(w)
                ? ggml_row_size(w->type, w->ne[0]) * (size_t) w->ne[1]
                : nbytes;
            if (scratch_bytes <= kParallelTensorMaxBytes) {
                small_tensors.push_back(w);
                small_total_bytes += nbytes;
            } else {
                large_tensors.push_back(w);
            }
        }
    }

    if (small_tensors.empty() && large_tensors.empty()) {
        return;
    }

    if (!small_tensors.empty()) {
        const size_t n_workers = (small_tensors.size() >= 2 && small_total_bytes >= 512u * 1024u)
            ? std::min<size_t>(4, small_tensors.size())
            : 1;

        if (n_workers <= 1) {
            std::vector<uint8_t> raw;
            for (ggml_tensor * w : small_tensors) {
                ggml_hexagon_tensor_repack_with_buf(w, sess, raw, /*single_thread=*/false);
            }
        } else {
            // Process larger tensors first for better load balance across workers.
            std::sort(small_tensors.begin(), small_tensors.end(),
                [](const ggml_tensor * a, const ggml_tensor * b) {
                    return ggml_nbytes(a) > ggml_nbytes(b);
                });
            std::atomic<size_t> next_idx{0};
            std::mutex exc_mtx;
            std::exception_ptr worker_exc;
            std::atomic<bool> failed{false};
            auto worker_fn = [&]() {
                try {
                    std::vector<uint8_t> raw;
                    while (!failed.load(std::memory_order_relaxed)) {
                        const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= small_tensors.size()) {
                            break;
                        }
                        ggml_hexagon_tensor_repack_with_buf(small_tensors[idx], sess, raw, /*single_thread=*/true);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(exc_mtx);
                    if (!worker_exc) {
                        worker_exc = std::current_exception();
                    }
                    failed.store(true, std::memory_order_relaxed);
                }
            };
            std::vector<std::thread> workers;
            workers.reserve(n_workers - 1);
            for (size_t t = 0; t + 1 < n_workers; ++t) {
                workers.emplace_back(worker_fn);
            }
            worker_fn();
            for (auto & th : workers) {
                th.join();
            }
            if (worker_exc) {
                std::rethrow_exception(worker_exc);
            }
        }
    }

    if (!large_tensors.empty()) {
        std::vector<uint8_t> raw;
        for (ggml_tensor * w : large_tensors) {
            ggml_hexagon_tensor_repack_with_buf(w, sess, raw, /*single_thread=*/false);
        }
    }
}

static bool ggml_hexagon_opnode_try_slab(htp_opnode & node) {
    if (!node.node || node.node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * w0 = node.node->src[0];
    if (!w0 || !w0->buffer || !ggml_backend_buffer_is_hexagon(w0->buffer)) {
        return false;
    }
    ggml_hexagon_slab_meta meta;
    if (!ggml_hexagon_slab_meta_get(w0, &meta)) {
        return false;
    }
    HEX_VERBOSE("ggml-hex: check-slab tensor=%s group=%zu peer=%p slots=%u\n",
                w0->name, meta.group.size(), (void *) meta.peer, meta.n_slots);
    if (meta.chunk_routes) {
        node.inputs.push_back(meta.chunk_routes);
        node.opcode = HTP_OP_MUL_MAT_ID_CHUNKS;
        return true;
    }
    if (meta.registry_id != 0 && meta.registry_slots > 0) {
        node.opcode = HTP_OP_MUL_MAT_ID_REGISTRY;
        return true;
    }
    if (meta.group.size() > 1) {
        const size_t n = meta.group.size();
        GGML_ASSERT(n + 2 <= HTP_OP_MAX_INPUTS);
        GGML_ASSERT(node.inputs.size() == 3);
        node.opcode = HTP_OP_MUL_MAT_ID_SLAB_N;
        HEX_VERBOSE("ggml-hex: slab-N-op tensor=%s weights=%zu local0=%lld\n",
                    w0->name, n, (long long) w0->ne[2]);
        for (size_t i = 1; i < n; ++i) {
            node.inputs.push_back(meta.group[i] ? meta.group[i] : w0);
        }
        return true;
    }
    if (!meta.peer || meta.n_slots == 0) {
        return false;
    }
    node.opcode = HTP_OP_MUL_MAT_ID_SLAB;
    GGML_ASSERT(node.inputs.size() == 3);
    node.inputs.push_back(meta.peer);
    return true;
}

static bool ggml_hexagon_opnode_solve_slab_kparams(htp_opnode & node) {
    const ggml_tensor * w0 = node.node ? node.node->src[0] : nullptr;
    if (!w0) {
        GGML_LOG_ERROR("ggml-hex: slab op without weight tensor\n");
        return false;
    }
    if (node.opcode == HTP_OP_MUL_MAT_ID_SLAB_NX || node.opcode == HTP_OP_MUL_MAT_ID_CHUNKS_NX) {
        return true;
    }
    ggml_hexagon_slab_meta meta;
    if (!ggml_hexagon_slab_meta_get(w0, &meta)) {
        GGML_LOG_ERROR("ggml-hex: slab op %s missing slab metadata\n", w0->name);
        return false;
    }
    auto * mkp = node.kparams<htp_mm_kernel_params>();
    if (node.opcode == HTP_OP_MUL_MAT_ID_CHUNKS) {
        mkp->slab_n_slots  = meta.n_slots;
        mkp->slab_n_local0 = meta.n_local0;
    } else if (node.opcode == HTP_OP_MUL_MAT_ID_REGISTRY) {
        mkp->slab_n_slots    = meta.registry_slots;
        mkp->slab_n_local0   = meta.registry_id;
        mkp->slab_n_local0_1 = meta.registry_family;
        mkp->slab_n_weights  = 0;
    } else if (node.opcode == HTP_OP_MUL_MAT_ID_SLAB_N) {
        uint32_t inactive = 0;
        for (size_t i = 1; i < meta.group.size(); ++i) {
            if (!meta.group[i]) inactive |= 1u << i;
        }
        mkp->slab_n_slots    = meta.n_slots;
        mkp->slab_n_local0   = (uint32_t) w0->ne[2];
        mkp->slab_n_local0_1 = inactive;
        mkp->slab_n_weights  = (uint32_t) meta.group.size();
    } else {
        mkp->slab_n_slots   = meta.n_slots;
        mkp->slab_n_local0  = meta.n_local0;
        mkp->slab_n_weights = 0;
    }
    return true;
}

// GGML_HEXAGON_OPPOLL=2: collect the activation row count of a compute node.
// MUL_MAT keeps src[1] = activations (src[0] = weights) also after op fusion
// (_NX/_ADD only changes the opcode, not node->op).  For MUL_MAT, ne[1..3] are
// the token/batch dims; their product is the number of rows the DSP processes.
//
// MUL_MAT_ID is different: src[1] is the expert activation, e.g. the down
// projection's [n_ff, n_expert_used, n_tokens], so src[1]->ne[1] is the number
// of experts used (top-8 => 8), not the token count.  The token count is the
// ids tensor src[2]->ne[1] ([n_expert_used, n_tokens, 1, 1]).  A missing ids
// tensor is recorded as 0 rows (block); it must not fall back to src[1].
// Any conflicting row count makes the hint conservative (block), see
// ggml-hexagon-oppoll.h.  The batch-level AND in graph_compute() stays as the
// conservative amplification it always was.
static void ggml_hexagon_oppoll_add_htp_node(ggml_hexagon_oppoll_hint & hint, const htp_opnode & node) {
    const ggml_tensor * t = node.node;
    if (t == nullptr || t->src[1] == nullptr) {
        return;
    }
    if (t->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = t->src[2];
        ggml_hexagon_oppoll_add_node(hint, GGML_HEXAGON_OPPOLL_OP_MUL_MAT_ID,
                                     t->src[1]->ne, ids ? ids->ne : nullptr);
        return;
    }
    if (t->op != GGML_OP_MUL_MAT) {
        return;
    }
    ggml_hexagon_oppoll_add_node(hint, GGML_HEXAGON_OPPOLL_OP_MUL_MAT, t->src[1]->ne, nullptr);
}

static void ggml_hexagon_bw_decode_add_htp_node(ggml_hexagon_bw_decode_hint & hint, const htp_opnode & node) {
    const ggml_tensor * t = node.node;
    if (t == nullptr || t->src[0] == nullptr || t->src[1] == nullptr) {
        return;
    }
    if (t->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = t->src[2];
        ggml_hexagon_bw_decode_add_node(hint, GGML_HEXAGON_OPPOLL_OP_MUL_MAT_ID,
                                        t->src[0]->ne, t->src[1]->ne, ids ? ids->ne : nullptr);
        return;
    }
    if (t->op != GGML_OP_MUL_MAT) {
        return;
    }
    ggml_hexagon_bw_decode_add_node(hint, GGML_HEXAGON_OPPOLL_OP_MUL_MAT,
                                    t->src[0]->ne, t->src[1]->ne, nullptr);
}

// C++ graph preparation may allocate. Only the checked backend callback below
// converts the opaque backend handle and translates exceptions to ggml_status.
static ggml_status hexagon_session_compute_graph(ggml_hexagon_session * sess, ggml_cgraph * graph) {
    if (sess->has_error()) {
        return GGML_STATUS_FAILED;
    }

    HEX_VERBOSE("ggml-hex: %s graph-compute n_nodes %d\n", sess->c_name(), graph->n_nodes);

    ggml_hexagon_cached_graph local_entry;

    // Invalidate all cached split graphs whenever slab bindings or buffer mappings change.
    const uint64_t slab_gen = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
    const uint64_t buf_gen  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
    if (slab_gen != sess->cached_slab_gen || buf_gen != sess->cached_buf_gen) {
        sess->graph_cache.clear();
        sess->cached_slab_gen = slab_gen;
        sess->cached_buf_gen  = buf_gen;
    }

    // Look up the split uid before repack/fusion/kparams. The hit flag used by
    // RTT v2 and the nodes actually enqueued come from the same lookup. With
    // capacity 1 this reproduces the legacy `cached_uid == graph->uid` test;
    // uid == 0 is never cached and always returns nullptr.
    ggml_hexagon_cached_graph * entry_ptr = sess->graph_cache.get_mut(graph->uid);
    const bool compiled_replay_allowed =
        opt_compiled_batch_cache != 0 &&
        !htp_prof_mode_is_active(sess->profiler_mode) &&
        !opt_verbose &&
        sess->mdev.count == 1;
    // If a cached entry released its raw htp_opnode vector after compiling wire
    // batches, but compiled replay is unavailable for this call, rebuild cleanly.
    if (entry_ptr != nullptr && entry_ptr->nodes.empty() && entry_ptr->node_count > 0 &&
        !(compiled_replay_allowed && entry_ptr->compiled_valid &&
          !entry_ptr->has_dynamic_tree)) {
        entry_ptr = nullptr;
    }
    const bool cache_hit = (entry_ptr != nullptr);
    if (entry_ptr != nullptr && entry_ptr->has_dynamic_tree &&
        !htp_kparams_refresh_dynamic_tree(entry_ptr->nodes.data(), entry_ptr->nodes.size())) {
        GGML_LOG_ERROR("ggml-hex: %s invalid dynamic tree_parent in cached split uid=%" PRIu64 "\n",
                       sess->c_name(), graph->uid);
        return GGML_STATUS_FAILED;
    }

    // v2 graph attribution.  Only reached with the trace on and V2=1, so the
    // disabled path keeps its single `if (rtt_enabled)` checks and never calls
    // clock_gettime()/allocates/formats a string.
    const bool rtt_graph_v2 = sess->rtt_enabled && opt_rtt_trace_v2;
    if (rtt_graph_v2) {
        sess->cur_graph_uid       = graph->uid;
        sess->cur_graph_cache_hit = cache_hit;
        sess->cur_graph_nodes     = (uint32_t) graph->n_nodes;
        sess->cur_graph_prep_ns   = 0;
        ++sess->rtt_n_graphs;
        if (graph->uid != 0) {
            sess->rtt_unique_uids.insert(graph->uid);
        }
        if (cache_hit) {
            ++sess->rtt_n_cache_hits;
        }
    }

    if (!cache_hit) {
        uint64_t rtt_prep_t0_ns = 0;
        if (rtt_graph_v2) {
            rtt_prep_t0_ns = ggml_hexagon_rtt_now_ns();
        }

        ggml_hexagon_graph_repack(graph, sess);

        htp_fusion_tag_graph(graph);

        size_t n_compute = 0;
        for (int i = 0; i < graph->n_nodes; ++i) {
            if (ggml_hexagon_op_is_compute(graph->nodes[i])) {
                ++n_compute;
            }
        }
        local_entry.nodes.reserve(n_compute);

        for (int i = 0; i < graph->n_nodes; ++i) {
            ggml_tensor * n = graph->nodes[i];
            if (!ggml_hexagon_op_is_compute(n)) {
                continue;
            }

            const htp_op_code opcode = htp_op_remap(n);
            if (opcode == HTP_OP_INVALID) {
                GGML_LOG_ERROR("ggml-hex: %s graph-compute %s is not supported\n", sess->c_name(), ggml_op_desc(n));
                sess->set_nonfatal_error(HTP_STATUS_NO_SUPPORT);
                return GGML_STATUS_FAILED;
            }

            htp_opnode node(opcode, n);
            if (!htp_kparams_solve(sess, node)) {
                GGML_LOG_ERROR("ggml-hex: %s graph-compute kparams solve failed for %s\n", sess->c_name(), ggml_op_desc(n));
                sess->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
                return GGML_STATUS_FAILED;
            }

            if (opcode == HTP_OP_MOE_MAP_SLOTS) {
                const auto * desc = ggml_hexagon_get_moe_slot_map_desc(n);
                if (!desc || local_entry.nodes.size() > 0xFFFFu) {
                    GGML_LOG_ERROR("ggml-hex: %s invalid Stage-2 MOE_MAP_SLOTS node descriptor\n", sess->c_name());
                    sess->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
                    return GGML_STATUS_FAILED;
                }
                memset(node.params, 0, sizeof(node.params));
                node.params[0] = desc->layer;
                node.params[1] = (int32_t) local_entry.nodes.size();
                node.params[2] = (int32_t) desc->n_slots;
                node.params[3] = (int32_t) ggml_nelements(n);
                local_entry.has_moe_slot_map = true;
                local_entry.moe_slot_map_nodes.push_back({ (uint32_t) local_entry.nodes.size(), n });
            } else if (opcode == HTP_OP_GATED_DELTA_NET) {
                if ((node.kparams<htp_gdn_kernel_params>()->flags & HTP_GDN_FLAG_TREE_VERIFY) != 0u) {
                    local_entry.has_dynamic_tree = true;
                }
            } else if (opcode == HTP_OP_SSM_CONV) {
                if ((node.kparams<htp_ssm_conv_kernel_params>()->flags & HTP_SSM_CONV_FLAG_TREE_VERIFY) != 0u) {
                    local_entry.has_dynamic_tree = true;
                }
            }

            if (ggml_hexagon_opnode_try_slab(node)) {
                if (!ggml_hexagon_opnode_solve_slab_kparams(node)) {
                    sess->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
                    return GGML_STATUS_FAILED;
                }
            }

            ggml_hexagon_oppoll_add_htp_node(local_entry.oppoll_hint, node);
            ggml_hexagon_bw_decode_add_htp_node(local_entry.bw_hint, node);

            local_entry.nodes.push_back(std::move(node));
        }

        local_entry.node_count = local_entry.nodes.size();

        if (graph->uid != 0) {
            entry_ptr = sess->graph_cache.put_mut(graph->uid, std::move(local_entry));
        }
        if (entry_ptr == nullptr) {
            entry_ptr = &local_entry;
        }

        if (rtt_graph_v2) {
            const uint64_t rtt_prep_ns = ggml_hexagon_rtt_now_ns() - rtt_prep_t0_ns;
            sess->cur_graph_prep_ns = rtt_prep_ns;
            sess->rtt_prep_ns      += rtt_prep_ns;
        }
    }

    const std::vector<htp_opnode> * nodes_ptr = &entry_ptr->nodes;

    // =2 auto / adaptive DMA pacing: decide before enqueue_op()/flush_batch()
    // can submit the first batch.  The hint is per graph (and snapshot per
    // batch in flush_batch), so a 4-row verify graph is classified as decode
    // while a 128-token prefill is classified as non-decode.  A graph with no
    // compute nodes leaves the open batch state untouched.
    sess->sync_bw_mode();
    const bool bw_active = sess->bw_ctrl.is_active();
    if (entry_ptr->node_count > 0) {
        const ggml_hexagon_bw_decode_hint & bw_hint = entry_ptr->bw_hint;
        bool graph_bw_decode = bw_hint.is_decode();
        if (sess->op_batch->n_ops > 0) {
            graph_bw_decode = graph_bw_decode && sess->open_batch_bw_decode;
        }
        sess->bw_decode            = graph_bw_decode;
        sess->open_batch_bw_decode = graph_bw_decode;

        if (opt_oppoll == 2 || bw_active) {
            const ggml_hexagon_oppoll_hint & hint = entry_ptr->oppoll_hint;
            bool graph_poll = ggml_hexagon_oppoll_decode_from_hints(hint, bw_hint);
            if (sess->op_batch->n_ops > 0) {
                // Ops from an earlier graph are still open in this batch; spin only
                // if both graphs are decode-sized (conservative if either is not).
                graph_poll = graph_poll && sess->open_batch_poll;
            }
            sess->poll_decode     = graph_poll;
            sess->open_batch_poll = graph_poll;
            sess->n_tokens        = bw_hint.have_candidate
                ? (uint32_t) bw_hint.max_rows
                : (hint.have_candidate ? (uint32_t) hint.n_tokens : 0);
            HEX_VERBOSE("ggml-hex: oppoll=%d poll_decode=%d bw_decode=%d n_tokens=%d\n",
                        opt_oppoll, sess->poll_decode ? 1 : 0, sess->bw_decode ? 1 : 0, (int) sess->n_tokens);
        }
    }

    const bool has_moe_slot_map = entry_ptr->has_moe_slot_map;

    if (!has_moe_slot_map) {
        const bool can_use_compiled_entry =
            compiled_replay_allowed &&
            graph->uid != 0 &&
            entry_ptr != &local_entry &&
            entry_ptr->node_count > 0 &&
            !entry_ptr->has_dynamic_tree;

        if (can_use_compiled_entry && entry_ptr->compiled_valid) {
            // Preserve exact FIFO ordering if a previous non-compiled split left
            // ops open in op_batch before replaying this split's compiled batches.
            if (!sess->op_batch->empty()) {
                sess->flush_async();
            } else {
                sess->flush_peers();
            }
            for (const auto & cb : entry_ptr->compiled_batches) {
                sess->flush_compiled_batch(cb);
            }
            if (sess->has_error()) {
                return GGML_STATUS_FAILED;
            }
            return GGML_STATUS_SUCCESS;
        }

        const bool can_capture_compiled = can_use_compiled_entry && sess->op_batch->empty();

        struct compile_sink_guard {
            ggml_hexagon_session * sess;
            ~compile_sink_guard() { sess->compile_sink = nullptr; }
        } sink_guard { sess };

        if (can_capture_compiled) {
            entry_ptr->compiled_batches.clear();
            entry_ptr->compiled_valid = false;
            sess->compile_sink = &entry_ptr->compiled_batches;
        }

        for (const auto & node : *nodes_ptr) {
            sess->enqueue_op(node);
        }

        if (can_capture_compiled) {
            if (!sess->op_batch->empty()) {
                sess->flush_async();
            }
            sess->compile_sink = nullptr;
            if (!sess->has_error() && !entry_ptr->compiled_batches.empty()) {
                entry_ptr->compiled_valid = true;
                // Release redundant ~900 B/node htp_opnode vector once compiled wire
                // batches are sealed, cutting per-graph Hexagon cache RAM by ~90%.
                std::vector<htp_opnode>().swap(entry_ptr->nodes);
            } else {
                entry_ptr->compiled_batches.clear();
            }
        }

        if (sess->has_error()) {
            return GGML_STATUS_FAILED;
        }

        return GGML_STATUS_SUCCESS;
    }

    // Stage-2 HTP_OP_MOE_MAP_SLOTS execution loop:
    // Keep at most one opbatch in flight so an early-break HTP_STATUS_MOE_MISS
    // at layer `il` never races with a pre-queued subsequent batch. On miss,
    // handle ONLY layer `il` on CPU and resume seamlessly at `miss_idx + 1`
    // (layer `il`'s MUL_MAT_ID) with zero recomputation of layers 0..il-1 or
    // layer `il`'s attention/GDN/router.
    sess->flush_sync();
    if (sess->moe_miss_pending) {
        sess->moe_miss_pending = false;
        sess->last_error = HTP_STATUS_INTERNAL_ERR;
        return GGML_STATUS_FAILED;
    }
    if (sess->has_error()) {
        return GGML_STATUS_FAILED;
    }

    const bool can_use_compiled_stage2 =
        compiled_replay_allowed &&
        graph->uid != 0 &&
        entry_ptr != &local_entry &&
        entry_ptr->node_count > 0 &&
        !entry_ptr->has_dynamic_tree;

    if (can_use_compiled_stage2 && entry_ptr->compiled_valid) {
        ggml_hexagon_stage2_replay_diag diag{};
        const auto replay_status = ggml_hexagon_stage2_replay_batches(
                entry_ptr->compiled_batches,
                entry_ptr->node_count,
                entry_ptr->moe_slot_map_nodes,
                (uint32_t) HTP_OP_MOE_MAP_SLOTS,
                [sess]() { sess->flush_peers(); },
                [sess](const ggml_hexagon_compiled_batch & cb, uint32_t slice_start,
                       bool & miss_pending, uint32_t & miss_packed, bool & backend_error) {
                    sess->flush_compiled_batch(cb, slice_start);
                    sess->flush_pending(true);
                    if (sess->moe_miss_pending) {
                        sess->moe_miss_pending = false;
                        miss_pending = true;
                        miss_packed  = sess->moe_miss_node_idx;
                        return;
                    }
                    backend_error = sess->has_error();
                },
                [sess](const ggml_tensor * miss_tensor, uint32_t miss_node_idx, bool & gen_changed) -> bool {
                    const auto * desc = ggml_hexagon_get_moe_slot_map_desc(miss_tensor);
                    if (!desc || !desc->on_miss || !miss_tensor->src[1]) {
                        GGML_LOG_ERROR("ggml-hex: %s missing Stage-2 miss callback at node_idx=%u\n",
                                       sess->c_name(), (unsigned) miss_node_idx);
                        return false;
                    }
                    const uint64_t slab_before = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
                    const uint64_t buf_before  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
                    // sess->op_batch->n_ops is already 0 and batch_rsp_seq == batch_req_seq,
                    // so sess->is_idle() is true while on_miss() calls ggml_backend_tensor_get/set.
                    const bool ok = desc->on_miss(
                            desc->runtime_ctx,
                            desc->layer,
                            miss_tensor->src[1],
                            const_cast<ggml_tensor *>(miss_tensor));
                    if (!ok) {
                        GGML_LOG_ERROR("ggml-hex: %s Stage-2 miss handler failed at layer=%d node_idx=%u\n",
                                       sess->c_name(), (int) desc->layer, (unsigned) miss_node_idx);
                        return false;
                    }
                    const uint64_t slab_after = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
                    const uint64_t buf_after  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
                    gen_changed = (slab_after != slab_before || buf_after != buf_before);
                    return true;
                },
                &diag);

        if (replay_status == ggml_hexagon_stage2_replay_status::OK) {
            return GGML_STATUS_SUCCESS;
        }
        if (replay_status == ggml_hexagon_stage2_replay_status::INVALID_MISS_PAYLOAD ||
            replay_status == ggml_hexagon_stage2_replay_status::MISSING_SLOT_MAP_REF) {
            GGML_LOG_ERROR("ggml-hex: %s invalid Stage-2 compiled HTP_STATUS_MOE_MISS batch=%zu rel_op=%u abs_op=%u/%u node_idx=%u/%zu\n",
                           sess->c_name(), diag.batch_idx, (unsigned) diag.miss_rel_op,
                           (unsigned) diag.miss_abs_op, (unsigned) diag.batch_n_ops,
                           (unsigned) diag.miss_node_idx, entry_ptr->node_count);
            sess->last_error = HTP_STATUS_INTERNAL_ERR;
        } else if (replay_status == ggml_hexagon_stage2_replay_status::GEN_CHANGED_MID_GRAPH) {
            GGML_LOG_ERROR("ggml-hex: %s Stage-2 on_miss mutated slab/buffer mappings mid-graph at node_idx=%u; invalidating graph cache\n",
                           sess->c_name(), (unsigned) diag.miss_node_idx);
            sess->graph_cache.clear();
            sess->cached_slab_gen = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
            sess->cached_buf_gen  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
            sess->last_error = HTP_STATUS_INTERNAL_ERR;
        } else if (replay_status == ggml_hexagon_stage2_replay_status::ON_MISS_FAILED) {
            sess->last_error = HTP_STATUS_INTERNAL_ERR;
        }
        return GGML_STATUS_FAILED;
    }

    const bool can_capture_compiled_stage2 = can_use_compiled_stage2 && sess->op_batch->empty();

    struct stage2_compile_sink_guard {
        ggml_hexagon_session * sess;
        ~stage2_compile_sink_guard() { sess->compile_sink = nullptr; }
    } stage2_sink_guard { sess };

    if (can_capture_compiled_stage2) {
        entry_ptr->compiled_batches.clear();
        entry_ptr->compiled_valid = false;
        sess->compile_sink = &entry_ptr->compiled_batches;
    }

    const auto & nodes = *nodes_ptr;
    size_t cursor = 0;
    bool has_carried = false;
    htp_opnode carried_node;
    while (true) {
        if (has_carried || cursor < nodes.size()) {
            const htp_opnode & node = has_carried ? carried_node : nodes[cursor];
            if (!has_carried) {
                sess->prepare_node_buffers(node);
            }

            const bool fits_tensors = sess->op_batch->fit_tensors(node);
            if (opt_opfusion && fits_tensors && sess->op_batch->try_fuse(node)) {
                if (has_carried) { has_carried = false; } else { ++cursor; }
                continue;
            }
            if (!sess->op_batch->full() && fits_tensors) {
                if (sess->op_batch->empty()) {
                    sess->snapshot_rtt_graph_v2();
                    sess->start_batch();
                    if (!sess->op_batch->fit_tensors(node)) {
                        g_p1a_fit_empty_fail.fetch_add(1, std::memory_order_relaxed);
                        GGML_LOG_ERROR("ggml-hex: %s op does not fit into empty batch (vmem/tensor/buffer limit exceeded)\n", sess->c_name());
                        sess->op_batch->reset();
                        if (can_capture_compiled_stage2) {
                            entry_ptr->compiled_batches.clear();
                        }
                        sess->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
                        return GGML_STATUS_FAILED;
                    }
                }
                sess->op_batch->add_op(node);
                if (opt_opfusion && node.opcode == HTP_OP_GATED_DELTA_NET) {
                    sess->op_batch->try_fuse_l2_gdn();
                } else if (opt_opfusion && node.opcode == HTP_OP_CPY && node.node && node.node->op == GGML_OP_CPY) {
                    sess->op_batch->try_fuse_conv_snap();
                } else if (opt_opfusion && node.opcode == HTP_OP_ADD) {
                    if (!sess->op_batch->try_fuse_clsm_gate() &&
                        !sess->op_batch->try_fuse_residual_proj() &&
                        !sess->op_batch->try_fuse_top_k_mask() &&
                        !sess->op_batch->try_fuse_qsa_expand_add()) {
                        sess->op_batch->try_fuse_dflash2_conv();
                    }
                } else if (opt_opfusion && node.opcode == HTP_OP_SCALE) {
                    sess->op_batch->try_fuse_qsa_mean_pool();
                } else if (opt_opfusion && node.opcode == HTP_OP_SUM_ROWS) {
                    sess->op_batch->try_fuse_qsa_lightning_indexer();
                } else if (opt_opfusion && node.opcode == HTP_OP_DIV) {
                    sess->op_batch->try_fuse_moe_router();
                } else if (opt_opfusion && node.opcode == HTP_OP_CONCAT) {
                    if (!sess->op_batch->try_fuse_topk_concat()) {
                        sess->op_batch->try_fuse_fa_qsa_stats();
                    }
                } else if (opt_opfusion && node.opcode == HTP_OP_GLU_SIGMOID) {
                    sess->op_batch->try_fuse_cont_glu_sigmoid();
                    sess->op_batch->try_fuse_hadamard_glu_sigmoid();
                }
                if (has_carried) { has_carried = false; } else { ++cursor; }
                continue;
            }
            if (sess->op_batch->empty()) {
                g_p1a_fit_empty_fail.fetch_add(1, std::memory_order_relaxed);
                GGML_LOG_ERROR("ggml-hex: %s op does not fit into empty batch (vmem/tensor/buffer limit exceeded)\n", sess->c_name());
                sess->op_batch->reset();
                if (can_capture_compiled_stage2) {
                    entry_ptr->compiled_batches.clear();
                }
                sess->set_nonfatal_error(HTP_STATUS_INVAL_PARAMS);
                return GGML_STATUS_FAILED;
            }
            if (!fits_tensors) {
                const char * why = "ok";
                sess->op_batch->fit_tensors(node, &why);
                g_p1a_fit_flush.fetch_add(1, std::memory_order_relaxed);
                if      (strcmp(why, "bufs") == 0) g_p1a_fit_bufs.fetch_add(1, std::memory_order_relaxed);
                else if (strcmp(why, "tens") == 0) g_p1a_fit_tens.fetch_add(1, std::memory_order_relaxed);
                else if (strcmp(why, "vmem") == 0) g_p1a_fit_vmem.fetch_add(1, std::memory_order_relaxed);
                if (!has_carried && opt_opfusion &&
                    sess->op_batch->try_pop_and_fuse_across_flush(node, carried_node)) {
                    has_carried = true;
                    ++cursor;
                }
            }
        } else if (sess->op_batch->empty()) {
            break;
        }

        // Execute the packed op_batch with zero-repack slice resume on HTP_STATUS_MOE_MISS.
        sess->flush_peers();
        uint32_t slice_start = 0;
        while (slice_start < sess->op_batch->n_ops) {
            sess->flush_batch_slice(slice_start, /*keep_batch=*/true);
            sess->flush_pending(true);
            if (sess->moe_miss_pending) {
                sess->moe_miss_pending = false;
                const uint32_t packed        = sess->moe_miss_node_idx;
                const uint32_t miss_rel_op   = htp_moe_unpack_miss_rel_op(packed);
                const uint32_t miss_node_idx = htp_moe_unpack_miss_node_idx(packed);
                const uint32_t miss_abs_op   = slice_start + miss_rel_op;
                if (miss_abs_op >= sess->op_batch->n_ops ||
                    miss_node_idx >= nodes.size() ||
                    nodes[miss_node_idx].opcode != HTP_OP_MOE_MAP_SLOTS ||
                    sess->op_batch->h_ops[miss_abs_op].opcode != HTP_OP_MOE_MAP_SLOTS ||
                    (uint32_t) sess->op_batch->h_ops[miss_abs_op].params[1] != miss_node_idx) {
                    GGML_LOG_ERROR("ggml-hex: %s invalid HTP_STATUS_MOE_MISS rel_op=%u abs_op=%u/%u node_idx=%u/%zu\n",
                                   sess->c_name(), (unsigned) miss_rel_op, (unsigned) miss_abs_op,
                                   (unsigned) sess->op_batch->n_ops, (unsigned) miss_node_idx, nodes.size());
                    sess->op_batch->reset();
                    if (can_capture_compiled_stage2) {
                        entry_ptr->compiled_batches.clear();
                    }
                    sess->last_error = HTP_STATUS_INTERNAL_ERR;
                    return GGML_STATUS_FAILED;
                }
                const ggml_tensor * miss_tensor = nodes[miss_node_idx].node;
                const auto * desc = ggml_hexagon_get_moe_slot_map_desc(miss_tensor);
                if (!desc || !desc->on_miss || !miss_tensor->src[1]) {
                    GGML_LOG_ERROR("ggml-hex: %s missing Stage-2 miss callback at node_idx=%u\n",
                                   sess->c_name(), (unsigned) miss_node_idx);
                    sess->op_batch->reset();
                    if (can_capture_compiled_stage2) {
                        entry_ptr->compiled_batches.clear();
                    }
                    sess->last_error = HTP_STATUS_INTERNAL_ERR;
                    return GGML_STATUS_FAILED;
                }
                // Temporarily expose n_ops == 0 to is_idle() and detach compile_sink
                // while on_miss() calls ggml_backend_tensor_get/set (which call
                // flush_sync_if_needed()). RAII guard restores state and resets the
                // batch on exception unwind without resurrecting n_ops after an
                // explicit reset() on error return.
                struct stage2_nops_guard {
                    ggml_hexagon_session *       sess;
                    uint32_t                     saved_n_ops;
                    decltype(sess->compile_sink) saved_compile_sink;
                    bool                         completed;
                    ~stage2_nops_guard() {
                        if (!completed) {
                            sess->op_batch->n_ops = saved_n_ops;
                            sess->op_batch->reset();
                            sess->compile_sink = saved_compile_sink;
                        }
                    }
                } nops_guard { sess, sess->op_batch->n_ops, sess->compile_sink, false };
                sess->op_batch->n_ops = 0;
                sess->compile_sink    = nullptr;
                const uint64_t slab_before = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
                const uint64_t buf_before  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
                const bool ok = desc->on_miss(
                        desc->runtime_ctx,
                        desc->layer,
                        miss_tensor->src[1],
                        const_cast<ggml_tensor *>(miss_tensor));
                nops_guard.completed  = true;
                sess->op_batch->n_ops = nops_guard.saved_n_ops;
                sess->compile_sink    = nops_guard.saved_compile_sink;
                if (!ok) {
                    GGML_LOG_ERROR("ggml-hex: %s Stage-2 miss handler failed at layer=%d node_idx=%u\n",
                                   sess->c_name(), (int) desc->layer, (unsigned) miss_node_idx);
                    sess->op_batch->reset();
                    if (can_capture_compiled_stage2) {
                        entry_ptr->compiled_batches.clear();
                    }
                    sess->last_error = HTP_STATUS_INTERNAL_ERR;
                    return GGML_STATUS_FAILED;
                }
                const uint64_t slab_after = g_hexagon_slab_binding_gen.load(std::memory_order_acquire);
                const uint64_t buf_after  = g_hexagon_buffer_gen.load(std::memory_order_acquire);
                if (slab_after != slab_before || buf_after != buf_before) {
                    GGML_LOG_ERROR("ggml-hex: %s Stage-2 on_miss mutated slab/buffer mappings mid-graph at node_idx=%u; aborting batch\n",
                                   sess->c_name(), (unsigned) miss_node_idx);
                    sess->op_batch->reset();
                    sess->compile_sink = nullptr;
                    sess->graph_cache.clear();
                    sess->cached_slab_gen = slab_after;
                    sess->cached_buf_gen  = buf_after;
                    sess->last_error = HTP_STATUS_INTERNAL_ERR;
                    return GGML_STATUS_FAILED;
                }
                slice_start = miss_abs_op + 1;
                continue;
            }
            if (sess->has_error()) {
                sess->op_batch->reset();
                if (can_capture_compiled_stage2) {
                    entry_ptr->compiled_batches.clear();
                }
                return GGML_STATUS_FAILED;
            }
            break;
        }
        sess->op_batch->reset();
    }

    if (can_capture_compiled_stage2) {
        sess->compile_sink = nullptr;
        if (!sess->has_error() && !entry_ptr->compiled_batches.empty()) {
            entry_ptr->compiled_valid = true;
            // Release redundant ~900 B/node htp_opnode vector once compiled wire
            // batches are sealed; moe_slot_map_nodes preserves all Stage-2 callbacks.
            std::vector<htp_opnode>().swap(entry_ptr->nodes);
        } else {
            entry_ptr->compiled_batches.clear();
        }
    }

    return GGML_STATUS_SUCCESS;
}

static ggml_status ggml_backend_hexagon_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    if (!backend || !backend->context || !graph) {
        return GGML_STATUS_FAILED;
    }
    auto * sess = static_cast<ggml_hexagon_session *>(backend->context);
    try {
        return hexagon_session_compute_graph(sess, graph);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s graph-compute exception: %s\n", sess->c_name(), exc.what());
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s graph-compute unknown exception\n", sess->c_name());
    }
    // Both exception paths invalidate the same partial batch and capture state.
    sess->compile_sink     = nullptr;
    sess->moe_miss_pending = false;
    sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    if (sess->op_batch) {
        sess->op_batch->reset();
    }
    return GGML_STATUS_FAILED;
}

// A split wait is the first place an asynchronous DSP rejection may surface.
// Keep the session error sticky so later graph submissions also fail. The
// scheduler can stop before handing this split's outputs to another backend.
static bool ggml_backend_hexagon_synchronize_checked(ggml_backend_t backend) {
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
                       sess->c_name(), status_to_str(sess->last_error));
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

enum ggml_hexagon_mem_range_type {
    HEXAGON_MEM_RANGE_TYPE_SRC,
    HEXAGON_MEM_RANGE_TYPE_DST,
};

struct ggml_hexagon_mem_range {
    uint64_t pb;
    uint64_t p0;
    uint64_t p1;
    ggml_hexagon_mem_range_type pt;
};

struct ggml_hexagon_mem_ranges {
    std::vector<ggml_hexagon_mem_range> ranges;

    void reset() {
        ranges.clear();
    }

    void add(const ggml_hexagon_mem_range & mr) {
        ranges.push_back(mr);
    }

    bool check(const ggml_hexagon_mem_range & mr) const {
        for (const auto & cmp : ranges) {
            if (mr.pb != cmp.pb) {
                continue;
            }
            if (mr.pt == HEXAGON_MEM_RANGE_TYPE_SRC && cmp.pt == HEXAGON_MEM_RANGE_TYPE_SRC) {
                continue;
            }
            if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {
                return false;
            }
        }
        return true;
    }
};

static ggml_hexagon_mem_range ggml_hexagon_mem_range_from_tensor(const ggml_tensor * tensor, ggml_hexagon_mem_range_type pt) {
    const ggml_tensor * base = tensor->view_src ? tensor->view_src : tensor;
    ggml_hexagon_mem_range mr;
    if (tensor->buffer) {
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        mr = {
            /*.pb =*/ (uint64_t) base,
            /*.p0 =*/ 0,
            /*.p1 =*/ 1024,
            /*.pt =*/ pt,
        };
    }
    return mr;
}

struct node_info {
    ggml_tensor * node;
    htp_opvec<ggml_tensor *, HTP_OP_MAX_FUSED> fused;

    const ggml_tensor * dst() const { return fused.empty() ? node : fused.back(); }

    bool is_empty() const {
        return ggml_op_is_empty(node->op);
    }

    void add_fused(ggml_tensor * t) {
        fused.push_back(t);
    }
};

static void ggml_hexagon_mem_ranges_add_node(ggml_hexagon_mem_ranges & mrs, const node_info & node) {
    if (node.is_empty()) return;

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node.node->src[i]) {
            mrs.add(ggml_hexagon_mem_range_from_tensor(node.node->src[i], HEXAGON_MEM_RANGE_TYPE_SRC));
        }
    }
    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (fused->src[i]) {
                mrs.add(ggml_hexagon_mem_range_from_tensor(fused->src[i], HEXAGON_MEM_RANGE_TYPE_SRC));
            }
        }
    }
    mrs.add(ggml_hexagon_mem_range_from_tensor(node.dst(), HEXAGON_MEM_RANGE_TYPE_DST));
}

static bool ggml_hexagon_mem_ranges_check_node(const ggml_hexagon_mem_ranges & mrs, const node_info & node) {
    if (node.is_empty()) return true;

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node.node->src[i]) {
            if (!mrs.check(ggml_hexagon_mem_range_from_tensor(node.node->src[i], HEXAGON_MEM_RANGE_TYPE_SRC))) {
                return false;
            }
        }
    }
    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (fused->src[i]) {
                if (!mrs.check(ggml_hexagon_mem_range_from_tensor(fused->src[i], HEXAGON_MEM_RANGE_TYPE_SRC))) {
                    return false;
                }
            }
        }
    }
    return mrs.check(ggml_hexagon_mem_range_from_tensor(node.dst(), HEXAGON_MEM_RANGE_TYPE_DST));
}

static std::vector<int> ggml_hexagon_graph_optimize_reorder(const std::vector<node_info> & nodes) {
    const int n = nodes.size();

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    ggml_hexagon_mem_ranges mrs;

    // The main goal here is to stack the MUL_MAT ops with the same src1 input.
    // This allows us to reuse dynamically quantized src1 in VTCM.

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        if (!htp_fusion_can_stack(node0.node)) {
            res.push_back(i0);
            used[i0] = true;
            continue;
        }

        // Look ahead far enough to stack sibling MUL_MATs sharing src1 across
        // speculative-verify GDN snapshot chains (e.g. ssm_beta/alpha/qkv + attn_gate).
        constexpr int N_FORWARD = 192;

        htp_opvec<int, N_FORWARD> stack;
        stack.push_back(i0);

        mrs.reset();

        for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
            if (used[i1]) {
                continue;
            }

            const auto & node1 = nodes[i1];

            if (htp_fusion_can_stack(node0.node, node1.node) && ggml_hexagon_mem_ranges_check_node(mrs, node1)) {
                stack.push_back(i1);
            } else {
                ggml_hexagon_mem_ranges_add_node(mrs, node1);
            }
        }

        for (int idx : stack) {
            res.push_back(idx);
            used[idx] = true;
        }
    }

    return res;
}

static void ggml_backend_hexagon_graph_optimize(ggml_backend_t backend, ggml_cgraph * gf, ggml_backend_graph_optimize_params * params) {
    GGML_UNUSED(params);
    if (!backend || !backend->context || !gf) {
        return;
    }
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    if (sess->has_error()) {
        return;
    }

    HEX_VERBOSE("ggml-hex: %s graph-optimize n_nodes %d\n", sess->c_name(), gf->n_nodes);

    try {
        ggml_hexagon_graph_repack(gf, sess);

        const int n = gf->n_nodes;

        std::vector<node_info> nodes;
        nodes.reserve(gf->n_nodes);

        // Pack nodes for reordering
        for (int i = 0; i < n; i++) {
            node_info node = { gf->nodes[i], {} };

            const int f = htp_fusion_max(gf, i);
            for (int k = 1; k < f; k++) {
                node.add_fused(gf->nodes[++i]);
            }

            nodes.push_back(std::move(node));
        }

        const auto order = ggml_hexagon_graph_optimize_reorder(nodes);

        // unfuse
        {
            int j = 0;
            for (const auto i : order) {
                const auto & node = nodes[i];

                gf->nodes[j++] = node.node;

                for (auto * fused : node.fused) {
                    gf->nodes[j++] = fused;
                }
            }
        }
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s graph-optimize exception: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s graph-optimize unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
    }
}

static uint64_t ggml_hexagon_session_key(const ggml_hexagon_session * sess) {
    return ((uint64_t) (uint32_t) sess->phys_idx << 32) | (uint32_t) sess->virt_idx;
}

static bool ggml_hexagon_cpy_tensor_async_phys(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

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

    sess_src->enqueue_cpy(src, dst, &fence_tensor, fence_seq);
    sess_dst->enqueue_fence(&fence_tensor, fence_seq, /* wait = */ true);

    sess_dst->add_peer(sess_src);

    return true;
}

static bool ggml_hexagon_cpy_tensor_async_virt(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    static const int virtual_copy_mode = ggml_hexagon_cfg_resolve_virtual_copy_mode();
    if (virtual_copy_mode == 1) {
        // Use the scheduler's synchronized host copy across virtual sessions.
        return false;
    }
    if (virtual_copy_mode == 2) {
        // The producer writes directly into the destination buffer. Finish
        // earlier reads and writes on the destination before scheduling it.
        // Otherwise flush_peers() can run the overwrite before the old work.
        sess_dst->flush_sync_if_needed();
        if (sess_dst->has_error() || sess_src->has_error()) {
            return false;
        }
        sess_src->mmap_tensor(src);
        auto * dst_buf = sess_dst->mmap_tensor(dst);
        if (!sess_src->clone_buffer(dst_buf)) {
            return false;
        }
        sess_src->enqueue_cpy(src, dst);
        sess_dst->add_peer(sess_src);
        return true;
    }

    auto sbuf_src = sess_src->mmap_tensor(src);
    sess_dst->mmap_tensor(dst);

    if (!sess_dst->clone_buffer(sbuf_src)) { return false; }

    HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu\n",
                sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src));

    sess_dst->enqueue_cpy(src, dst);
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

    dst->extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(src) & ~HTP_TENSOR_FUSEABLE);

    try {
        if (sess_src == sess_dst) {
            HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu\n", sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src));
            sess_src->enqueue_cpy(src, dst);
            return !sess_src->has_error();
        }

        if (sess_src->phys_idx != sess_dst->phys_idx) {
            return ggml_hexagon_cpy_tensor_async_phys(backend_src, backend_dst, src, dst) &&
                   !sess_src->has_error() && !sess_dst->has_error();
        }

        return ggml_hexagon_cpy_tensor_async_virt(backend_src, backend_dst, src, dst) &&
               !sess_src->has_error() && !sess_dst->has_error();
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s cpy-tensor-async exception: %s\n", sess_dst->c_name(), exc.what());
        sess_dst->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    } catch (...) {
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
                                   sess->c_name(), status_to_str(err_status));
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

static bool ggml_backend_hexagon_event_synchronize_checked(ggml_backend_event_t event) {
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

        static const bool virtual_event_seq = [] {
            const auto & devices = g_hexagon_config.devices;
            return ggml_hexagon_cfg_resolve_virtual_event_seq() && !devices.empty() &&
                std::all_of(devices.begin(), devices.end(), [&](const auto & device) {
                    return device.physical_idx == devices.front().physical_idx && device.mdev_group.empty();
                });
        }();
        // Single-HTP FIFO fast-path: when only one physical HTP device is used,
        // event_wait() on the same device is a no-op and host-side event_synchronize()
        // only needs the opbatch sequence number. Skipping HTP_OP_FENCE eliminates
        // 40+ redundant DSP dcache dirty-range flushes and fence descriptors per step
        // across CPU<->HTP MoE splits.
        if ((opt_ndev == 1 || virtual_event_seq) && sess->mdev.count == 1) {
            // A producer-side copy is not counted in the destination's batch
            // sequence. Resolve peers before taking a local completion snapshot,
            // including when the destination has no queued operations of its own.
            if (opt_ndev > 1) {
                sess->flush_peers();
            }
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
                sess->add_peer(hex_event->sess);
            }
            return;
        }

        if (!sess->clone_buffer(hex_event->fence_sess->fence_buf)) {
            sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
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
                           sess->c_name(), status_to_str(sess->last_error));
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
                           sess->c_name(), status_to_str(sess->last_error));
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

// ** communication context for tensor-split allreduce

static void * ggml_backend_hexagon_comm_init(ggml_backend_t * backends, size_t n_backends) {
    if (!backends || n_backends < 2 || n_backends > 4) {
        return nullptr;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_hexagon(backends[i])) {
            return nullptr;
        }
    }

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
        for (size_t j = i + 1; j < n_backends; j++) {
            auto sess_j = static_cast<ggml_hexagon_session *>(backends[j]->context);
            if (sess_i->phys_idx == sess_j->phys_idx) {
                return nullptr;
            }
        }
    }

    try {
        std::unique_ptr<ggml_backend_hexagon_comm_context> ctx(new ggml_backend_hexagon_comm_context());
        ctx->backends.assign(backends, backends + n_backends);
        ctx->n_backends = n_backends;

        size_t allocated_fences = 0;
        try {
            for (size_t i = 0; i < n_backends; i++) {
                auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
                ctx->fence_slots[i]   = (volatile uint32_t *) sess_i->alloc_fence(1);
                allocated_fences      = i + 1;
                ctx->fence_tensors[i] = sess_i->make_fence_tensor(ctx->fence_slots[i]);
            }
        } catch (...) {
            for (size_t i = 0; i < allocated_fences; i++) {
                auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
                sess_i->free_fence((void *) ctx->fence_slots[i], 1);
            }
            throw;
        }

        return ctx.release();
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: comm_init failed: %s\n", exc.what());
        return nullptr;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: comm_init failed: unknown exception\n");
        return nullptr;
    }
}

static void ggml_backend_hexagon_comm_free(void * comm_ctx_v) {
    if (!comm_ctx_v) return;
    auto * ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    for (size_t i = 0; i < ctx->n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(ctx->backends[i]->context);
        sess_i->free_fence((void *) ctx->fence_slots[i], 1);
    }
    delete ctx;
}

static bool ggml_backend_hexagon_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (opt_ar_select == 0 || !comm_ctx_v) return false;
    auto * comm_ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    const size_t n_backends = comm_ctx->n_backends;

    if (n_backends < 2 || n_backends > 4) return false;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        for (size_t j = i + 1; j < n_backends; j++) {
            auto sess_j = static_cast<ggml_hexagon_session *>(comm_ctx->backends[j]->context);
            if (sess_i->phys_idx == sess_j->phys_idx) {
                return false;
            }
        }
    }

    for (size_t i = 0; i < n_backends; i++) {
        if (!tensors[i] || !tensors[i]->buffer || !ggml_backend_buffer_is_hexagon(tensors[i]->buffer)) {
            return false;
        }
        if (tensors[i]->type != tensors[0]->type) {
            return false;
        }
        if (!ggml_is_contiguous(tensors[i])) {
            return false;
        }
        if (ggml_nelements(tensors[i]) != ggml_nelements(tensors[0])) {
            return false;
        }
    }

    if (tensors[0]->type != GGML_TYPE_F16 && tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    for (size_t r = 0; r < n_backends; r++) {
        auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
        if (!htp_kparams_check<htp_kparams_solve_allreduce>(sess, tensors[r], (uint32_t) r, (uint32_t) n_backends, false, false, false)) {
            return false;
        }
    }

    uint32_t max_seq = static_cast<ggml_hexagon_session *>(comm_ctx->backends[0]->context)->fence_seq;
    for (size_t i = 1; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        if ((int32_t)(sess_i->fence_seq - max_seq) > 0) {
            max_seq = sess_i->fence_seq;
        }
    }
    if (++max_seq == 0) max_seq = 1;
    uint32_t fence_seq_entry = max_seq;
    if (++max_seq == 0) max_seq = 1;
    uint32_t fence_seq_exit  = max_seq;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        sess_i->fence_seq = max_seq;
    }

    try {
        std::vector<const ggml_tensor *> data_tensors(n_backends);
        std::vector<const ggml_tensor *> sync_tensors(n_backends);
        for (size_t i = 0; i < n_backends; i++) {
            data_tensors[i] = tensors[i];
            sync_tensors[i] = &comm_ctx->fence_tensors[i];
        }

        for (size_t r = 0; r < n_backends; r++) {
            auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
            if (sess->has_error()) {
                return false;
            }
            sess->enqueue_allreduce(tensors[r], data_tensors, sync_tensors, (uint32_t) r, (uint32_t) n_backends, fence_seq_entry, fence_seq_exit);
            if (sess->has_error()) {
                return false;
            }
            for (size_t j = 0; j < n_backends; j++) {
                if (r != j) {
                    sess->add_peer(static_cast<ggml_hexagon_session *>(comm_ctx->backends[j]->context));
                }
            }
        }

        return true;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: comm_allreduce_tensor exception: %s\n", exc.what());
        for (size_t r = 0; r < n_backends; r++) {
            auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
            sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        }
        return false;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: comm_allreduce_tensor unknown exception\n");
        for (size_t r = 0; r < n_backends; r++) {
            auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
            sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        }
        return false;
    }
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_split_buffer_type(int main_device, const float * tensor_split) {
    GGML_UNUSED(tensor_split);
    auto reg = ggml_backend_hexagon_reg();
    if (!reg) return nullptr;
    auto dev = ggml_backend_reg_dev_get(reg, main_device);
    if (!dev) {
        dev = ggml_backend_reg_dev_get(reg, 0);
    }
    if (!dev) return nullptr;
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->buffer_type;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_buffer_type_alloc_only(size_t device) {
    auto reg = ggml_backend_hexagon_reg();
    if (!reg || device >= ggml_backend_reg_dev_count(reg)) return nullptr;
    auto dev = ggml_backend_reg_dev_get(reg, device);
    if (!dev) return nullptr;
    auto ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &ctx->alloc_only_buffer_type;
}

// Offline conversion uses the exact same layout as live expert upload.
static size_t ggml_backend_hexagon_pack_moe_expert(void * dst, const void * src, int type, int64_t ne0, int64_t ne1) {
    if (ne0 <= 0 || ne1 <= 0 || !htp_is_tiled_weight_type((ggml_type) type) ||
            ne0 % ggml_blck_size((ggml_type) type) != 0) return 0;
    const int64_t tile_k = ggml_is_quantized((ggml_type) type) ? (int64_t) htp_tensor_get_tile_k(type) : 32;
    if (ggml_is_quantized((ggml_type) type) && (ne0 % tile_k != 0)) return 0;
    const int64_t ne0_pad = hex_round_up(ne0, tile_k);
    const int64_t ne1_pad = hex_round_up(ne1, 32);
    const size_t bytes = htp_tiled_row_size((ggml_type) type, ne0_pad) * ne1_pad;
    if (dst && src) {
        ggml_tensor tensor = {};
        tensor.type = (ggml_type) type;
        tensor.ne[0] = ne0; tensor.ne[1] = ne1; tensor.ne[2] = tensor.ne[3] = 1;
        tensor.nb[0] = ggml_type_size(tensor.type);
        tensor.nb[1] = ggml_row_size(tensor.type, ne0);
        tensor.nb[2] = tensor.nb[3] = tensor.nb[1] * (size_t) ne1;
        tensor.data = dst;
        htp_repack_tensor_tiled(&tensor, src, tensor.nb[2]);
    }
    return bytes;
}

static size_t ggml_backend_hexagon_pack_moe_expert_compact(void * dst, const void * src, int type, int64_t ne0, int64_t ne1) {
    if (type != GGML_TYPE_Q3_K) {
        return ggml_backend_hexagon_pack_moe_expert(dst, src, type, ne0, ne1);
    }
    if (ne0 <= 0 || ne0 > UINT32_MAX || ne0 % ggml_blck_size(GGML_TYPE_Q3_K) != 0 ||
            ne1 <= 0 || ne1 > UINT32_MAX - 31 || ((dst == nullptr) != (src == nullptr))) {
        return 0;
    }
    const size_t slab_size = htp_q3k_compact_slab_size((uint32_t) ne0);
    const uint64_t slab_count = ((uint64_t) ne1 + 31) / 32;
    if (!slab_size || slab_count > SIZE_MAX / slab_size) {
        return 0;
    }
    if (dst) {
        htp_repack_q3k_compact(dst, src, ne0, ne1);
    }
    return slab_count * slab_size;
}

static bool ggml_backend_hexagon_mark_moe_expert_compact(ggml_backend_buffer_type_t buft, ggml_tensor * tensor) {
    if (!buft || buft->iface.get_alloc_size != ggml_backend_hexagon_buffer_type_get_alloc_size ||
            !tensor || tensor->type != GGML_TYPE_Q3_K || tensor->buffer || tensor->view_src ||
            tensor->ne[2] <= 0 || tensor->ne[3] != 1 || !ggml_is_contiguous(tensor)) {
        return false;
    }
    auto * bt_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buft->context);
    if (!bt_ctx) {
        return false;
    }
    const bool is_alloc_only = buft == &bt_ctx->dev_ctx->alloc_only_buffer_type;
    const bool is_resident   = buft == &bt_ctx->dev_ctx->buffer_type;
    if (!is_alloc_only && !is_resident) {
        return false;
    }
    if (is_resident) {
        // Resident single-file MoE Q3_K tensors rely on lazy runtime repack and
        // pipelined HMX MUL_MAT_ID admission (ne0 <= ROUTED_MAX_K, ne1 % 32 == 0).
        if (opt_rt_repack == 0 || opt_mm_select < 1 ||
                !ggml_hexagon_cfg_resolve_moe_hmx_pipeline(opt_moe_hmx_pipeline) ||
                tensor->ne[0] > (int64_t) HTP_MM_HMX_ROUTED_MAX_K || tensor->ne[1] % 32 != 0) {
            return false;
        }
    }
    const size_t slot_size = ggml_backend_hexagon_pack_moe_expert_compact(
        nullptr, nullptr, tensor->type, tensor->ne[0], tensor->ne[1]);
    if (!slot_size || (uint64_t) tensor->ne[2] > UINT32_MAX / slot_size) {
        return false;
    }
    try {
        auto sess = bt_ctx->dev_ctx->acquire_session_borrow();
        if (!sess->supports_compact_q3k() ||
                std::any_of(sess->mdev.sessions.begin(), sess->mdev.sessions.end(),
                        [](const auto & peer) { return !peer->supports_compact_q3k(); })) {
            if (is_alloc_only) {
                GGML_LOG_ERROR("ggml-hex: compact Q3_K requires a compatible DSP skeleton\n");
            }
            return false;
        }
        ggml_hexagon_tensor_mark_pending_compact(tensor);
        return true;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s mark_moe_expert_compact failed: %s\n",
                       bt_ctx->dev_ctx->c_name(), exc.what());
        return false;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s mark_moe_expert_compact failed: unknown exception\n",
                       bt_ctx->dev_ctx->c_name());
        return false;
    }
}

static void ggml_backend_hexagon_unmark_moe_expert_compact(ggml_backend_buffer_type_t buft, ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    if (!tensor || !ggml_hexagon_tensor_is_pending_compact(tensor)) {
        return;
    }
    ggml_hexagon_tensor_forget_pending_compact(tensor);
    tensor->extra = nullptr;
}

static size_t ggml_backend_hexagon_moe_expert_slot_size(const ggml_tensor * tensor) {
    if (!tensor || !tensor->buffer || !ggml_backend_buffer_is_hexagon(tensor->buffer) ||
            tensor->ne[2] <= 0 || tensor->ne[3] != 1 || !htp_is_tiled_weight_type(tensor->type)) {
        return 0;
    }
    auto * buft = tensor->buffer->buft;
    auto * bt_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buft->context);
    return buft == &bt_ctx->dev_ctx->alloc_only_buffer_type ? ggml_hexagon_expert_slot_size(tensor) : 0;
}

static bool ggml_backend_hexagon_upload_moe_expert(ggml_tensor * tensor, int32_t slot, const void * data, size_t size) {
    const size_t stride = ggml_backend_hexagon_moe_expert_slot_size(tensor);
    if (!stride || slot < 0 || slot >= tensor->ne[2] || size != (size_t) tensor->nb[2]) {
        return false;
    }
    ggml_tensor slice = *tensor;
    slice.ne[2] = slice.ne[3] = 1;
    slice.data = (uint8_t *) tensor->data + (size_t) slot * stride;
    ggml_hexagon_tensor_set_flags(&slice, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
    if (ggml_hexagon_tensor_is_q3k_compact(tensor)) {
        htp_repack_q3k_compact(slice.data, data, slice.ne[0], slice.ne[1]);
    } else {
        htp_repack_tensor_tiled(&slice, data, size);
    }
    // flags live in `tensor->extra` (an integer now), so mirror them onto the
    // real tensor: a slice copy would not update it and graph repacking would
    // otherwise re-tile already-tiled bytes.
    ggml_hexagon_tensor_set_flags(tensor, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
    return true;
}

// Arch accessor for the Android app: it decides between the full and the
// reduced (low-vmem) MoE layout from the DSP version, so it must be queryable
// without opening a session. Kept as a get_proc_address export because the
// backend is loaded as a shared library.
static int ggml_backend_hexagon_get_arch(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return opt_arch;
}

// Extended buffer preparation is registered on all architectures, but requires
// DMA64. Report the resolved setting, including any runtime opt-out.
static bool ggml_backend_hexagon_has_dma64(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return opt_dma64;
}

// Qwen4 diagnostic: report the GDN select value cached by ggml_hexagon_init().
// The Android app uses this to prove that debug.mobiinfer.q4_gdn_select was
// exported before backend registration.
static int ggml_backend_hexagon_gdn_select(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return opt_gdn_select;
}

// ---- Elastic-window & chunk-paging backend procs ----

#if defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
static bool ggml_backend_hexagon_slab_bind(ggml_tensor * w0, ggml_tensor * w1, int32_t n_local0) {
    if (!w0 || !w1 || w0 == w1) return false;
    if (!w0->buffer || !ggml_backend_buffer_is_hexagon(w0->buffer)) return false;
    if (!w1->buffer || !ggml_backend_buffer_is_hexagon(w1->buffer)) return false;
    if (w0->ne[3] != 1 || w1->ne[3] != 1) return false;
    if (w0->type != w1->type || w0->ne[0] != w1->ne[0] || w0->ne[1] != w1->ne[1]) return false;
    if (ggml_hexagon_tensor_is_q3k_compact(w0) != ggml_hexagon_tensor_is_q3k_compact(w1)) return false;
    if (n_local0 < 0 || n_local0 > w0->ne[2]) return false;
    const int64_t n_slots = (int64_t) n_local0 + w1->ne[2];
    if (n_slots <= 0 || n_slots > HTP_SLAB_TABLE_MAX) return false;

    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        auto & meta = g_hexagon_slab_meta[w0];
        meta.peer            = w1;
        meta.n_local0        = (uint32_t) n_local0;
        meta.n_slots         = (uint32_t) n_slots;
        meta.group.clear();
        meta.chunk_routes    = nullptr;
        meta.registry_id     = 0;
        meta.registry_family = 0;
        meta.registry_slots  = 0;
        meta.bind_buffer     = w0->buffer;
        meta.member_buffers  = { w0->buffer, w1->buffer };
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);

    HEX_VERBOSE("ggml-hex: slab-bind %s (%lld slots, local0 %d) + %s (%lld slots) => %lld logical slots\n",
                w0->name, (long long) w0->ne[2], (int) n_local0, w1->name, (long long) w1->ne[2],
                (long long) n_slots);
    return true;
}

static bool ggml_backend_hexagon_slab_unbind(ggml_tensor * w0) {
    if (!w0) return false;
    ggml_hexagon_slab_meta meta;
    if (!ggml_hexagon_slab_meta_get(w0, &meta) || !meta.peer) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        g_hexagon_slab_meta.erase(w0);
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    HEX_VERBOSE("ggml-hex: slab-unbind %s\n", w0->name);
    return true;
}

struct ggml_hexagon_slab_table_stats {
    uint32_t n_slots;
    uint32_t n_local0;
    uint32_t valid_now;
    uint32_t max_slots;
    uint32_t n_weights;
    uint32_t n_local0_1;
    uint32_t reserved;
    uint32_t reserved2;
    uint64_t base0;
    uint64_t base1;
    uint64_t base0_1;
    uint64_t base1_1;
    uint64_t publishes;
    uint64_t releases;
};

static bool ggml_backend_hexagon_slab_stats(ggml_backend_t backend, struct ggml_hexagon_slab_table_stats * stats) {
    if (!backend || !stats) return false;
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    if (!sess || !sess->valid_handle) return false;

    htp_iface_slab_table_stats st{};
    if (htp_iface_slab_table(sess->handle, &st) != AEE_SUCCESS) return false;
    stats->n_slots    = st.n_slots;
    stats->n_local0   = st.n_local0;
    stats->valid_now  = st.valid_now;
    stats->max_slots  = st.max_slots;
    stats->n_weights  = st.n_weights;
    stats->n_local0_1 = st.n_local0_1;
    stats->reserved   = 0;
    stats->reserved2  = 0;
    stats->base0      = st.base0;
    stats->base1      = st.base1;
    stats->base0_1    = st.base0_1;
    stats->base1_1    = st.base1_1;
    stats->publishes  = st.publishes;
    stats->releases   = st.releases;
    return true;
}
#endif // defined(GGML_HEXAGON_ENABLE_TEST_PROCS)

static bool ggml_backend_hexagon_tiled_layout(ggml_tensor * t, uint64_t * row, uint64_t * slot) {
    if (!t || !row || !slot) return false;
    const bool compact = ggml_hexagon_tensor_is_q3k_compact(t);
    const int64_t ne1  = hex_round_up(t->ne[1], 32);
    const size_t  r    = ggml_hexagon_tiled_row_size(t->type, t->ne[0], compact);
    if (!r) return false;
    *row  = (uint64_t) r;
    *slot = (uint64_t) r * (uint64_t) ne1;
    return true;
}

static bool ggml_backend_hexagon_slab_bind_n_impl(ggml_tensor * w0, ggml_tensor ** weights,
                                                  int32_t n_weights, bool sparse) {
    if (!w0 || !weights || n_weights < 2 || n_weights + 2 > HTP_OP_MAX_INPUTS) return false;
    if (weights[0] != w0) return false;
    const ggml_tensor * ref = w0;
    uint32_t total = 0;
    for (int32_t i = 0; i < n_weights; ++i) {
        ggml_tensor * t = weights[i];
        if (sparse && !t) {
            total += (uint32_t) ref->ne[2];
            continue;
        }
        if (!t || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
        if (t->ne[3] != 1 || t->type != ref->type || t->ne[0] != ref->ne[0] || t->ne[1] != ref->ne[1]) return false;
        if (ggml_hexagon_tensor_is_q3k_compact(t) != ggml_hexagon_tensor_is_q3k_compact(ref)) return false;
        if (t->ne[2] <= 0 || (sparse && t->ne[2] != ref->ne[2])) return false;
        total += (uint32_t) t->ne[2];
    }
    if (total == 0 || total > HTP_SLAB_TABLE_MAX) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        auto & meta = g_hexagon_slab_meta[w0];
        HEX_VERBOSE("ggml-hex: slab-bind-N tensor=%s n=%d per=%lld total=%u\n",
                    w0->name, (int) n_weights, (long long) w0->ne[2], (unsigned) total);
        meta.group.assign(weights, weights + n_weights);
        meta.peer         = nullptr;
        meta.chunk_routes = nullptr;
        meta.n_local0     = (uint32_t) w0->ne[2];
        meta.n_slots      = total;
        meta.bind_buffer  = w0->buffer;
        meta.member_buffers.clear();
        meta.member_buffers.reserve((size_t) n_weights);
        for (int32_t i = 0; i < n_weights; ++i) {
            if (weights[i] && weights[i]->buffer) {
                meta.member_buffers.push_back(weights[i]->buffer);
            }
        }
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    return true;
}

static bool ggml_backend_hexagon_slab_bind_n(ggml_tensor * w0, ggml_tensor ** weights, int32_t n_weights) {
    return ggml_backend_hexagon_slab_bind_n_impl(w0, weights, n_weights, false);
}

static bool ggml_backend_hexagon_slab_bind_sparse(ggml_tensor * w0, ggml_tensor ** weights, int32_t n_weights) {
    return ggml_backend_hexagon_slab_bind_n_impl(w0, weights, n_weights, true);
}

#if defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
static bool ggml_backend_hexagon_slab_unbind_n(ggml_tensor * w0) {
    if (!w0) return false;
    ggml_hexagon_slab_meta meta;
    if (!ggml_hexagon_slab_meta_get(w0, &meta) || meta.group.size() < 2) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        g_hexagon_slab_meta.erase(w0);
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    HEX_VERBOSE("ggml-hex: slab-unbind-N %s\n", w0->name);
    return true;
}

struct ggml_hexagon_nx_fusion_stats {
    int32_t  enabled;
    uint32_t reserved;
    uint64_t mmid_nx;
    uint64_t mmid_slab_nx;
};

static void ggml_backend_hexagon_nx_fuse_enable(int32_t enable) {
    g_hexagon_nx_fuse_enabled.store(enable ? 1 : 0, std::memory_order_relaxed);
}

static bool ggml_backend_hexagon_nx_fusion_stats(ggml_backend_t backend, struct ggml_hexagon_nx_fusion_stats * stats) {
    GGML_UNUSED(backend);
    if (!stats) return false;
    stats->enabled      = g_hexagon_nx_fuse_enabled.load(std::memory_order_relaxed);
    stats->reserved     = 0;
    stats->mmid_nx      = g_hexagon_mmid_nx_fusions.load(std::memory_order_relaxed);
    stats->mmid_slab_nx = g_hexagon_mmid_slab_nx_fusions.load(std::memory_order_relaxed);
    return true;
}

struct ggml_hexagon_hap_cmd {
    uint32_t op;
    uint32_t flags;
    int32_t  fd;
    uint32_t seed;
    uint32_t write;
    int32_t  status;
    uint32_t aux0;
    uint32_t aux1;
    uint64_t len;
    uint64_t addr;
    uint64_t out_va;
    uint64_t out_pa;
    uint64_t out_len;
    uint64_t out_bad;
    uint64_t heap_bytes_free;
    uint64_t heap_bytes_used;
    uint64_t heap_seg_free;
    uint64_t heap_seg_used;
};

static bool ggml_backend_hexagon_hap_cmd(ggml_backend_t backend,
                                         const struct ggml_hexagon_hap_cmd * in,
                                         struct ggml_hexagon_hap_cmd * out) {
    if (!in || !out) return false;
    *out = *in;

    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    if (in->op == 90) {
        const uint32_t reg_mode = in->flags & 0xffu;
        const bool     uncached = (in->flags & 0x100u) != 0;
        const uint32_t alloc_flags = uncached ? (uint32_t) RPCMEM_FLAG_UNCACHED : (uint32_t) RPCMEM_DEFAULT_FLAGS;
        void * p = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, alloc_flags, (size_t) in->len);
        if (!p) {
            out->status = -1;
            return true;
        }
        const int fd = rpcmem_to_fd(p);
        if (fd < 0) {
            rpcmem_free(p);
            out->status = -2;
            return true;
        }
        out->status  = 0;
        out->fd      = fd;
        out->out_va  = (uint64_t) (uintptr_t) p;
        out->out_len = in->len;
        out->aux1    = in->flags;
        if (sess) {
            fastrpc_map_flags mmap_flags = FASTRPC_MAP_FD_DELAYED;
            bool do_register = true;
            switch (reg_mode) {
                case 0: mmap_flags = FASTRPC_MAP_FD_DELAYED;          break;
                case 1: mmap_flags = FASTRPC_MAP_FD_DELAYED_EXTENDED; break;
                case 2: mmap_flags = FASTRPC_MAP_FD_EXTENDED;         break;
                case 3: mmap_flags = FASTRPC_MAP_FD;                  break;
                default: do_register = false;                         break;
            }
            int err = 0;
            if (do_register) {
                err = fastrpc_mmap(sess->domain_id, fd, p, 0, (size_t) in->len, mmap_flags);
            }
            out->aux0 = (uint32_t) err;
            if (err != 0) {
                out->status = -4;
            }
        } else {
            out->aux0 = 0xffffffffu;
        }
        return true;
    }
    if (in->op == 91) {
        void * p = (void *) (uintptr_t) in->addr;
        if (p) {
            const int fd = rpcmem_to_fd(p);
            if (sess && fd >= 0) {
                fastrpc_munmap(sess->domain_id, fd, p, (size_t) in->len);
            }
            rpcmem_free(p);
        }
        out->status = 0;
        return true;
    }

    if (!sess || !sess->valid_handle) {
        out->status = -3;
        return false;
    }

    htp_iface_hap_payload cin{};
    cin.op     = in->op;
    cin.flags  = in->flags;
    cin.fd     = in->fd;
    cin.seed   = in->seed;
    cin.write  = in->write;
    cin.len    = in->len;
    cin.addr   = in->addr;
    cin.aux0   = in->aux0;
    cin.aux1   = in->aux1;
    cin.out_pa = in->out_pa;
    htp_iface_hap_payload cout{};
    const int err = htp_iface_hap_cmd(sess->handle, &cin, &cout);
    out->op              = cout.op;
    out->flags           = cout.flags;
    out->fd              = cout.fd;
    out->seed            = cout.seed;
    out->write           = cout.write;
    out->status          = (err == AEE_SUCCESS) ? cout.status : err;
    out->aux0            = cout.aux0;
    out->aux1            = cout.aux1;
    out->len             = cout.len;
    out->addr            = cout.addr;
    out->out_va          = cout.out_va;
    out->out_pa          = cout.out_pa;
    out->out_len         = cout.out_len;
    out->out_bad         = cout.out_bad;
    out->heap_bytes_free = cout.heap_bytes_free;
    out->heap_bytes_used = cout.heap_bytes_used;
    out->heap_seg_free   = cout.heap_seg_free;
    out->heap_seg_used   = cout.heap_seg_used;
    return err == AEE_SUCCESS;
}
#endif // defined(GGML_HEXAGON_ENABLE_TEST_PROCS)

static bool ggml_backend_hexagon_fixedva_reserve_buffer(ggml_backend_buffer_t buffer, uint64_t bytes, uint64_t * out_va) {
    if (!buffer || !out_va || bytes == 0 || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle) return false;
    htp_iface_hap_payload cin{};
    htp_iface_hap_payload cout{};
    cin.op    = 1;
    cin.len   = bytes;
    cin.flags = 2;
    const int err = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
    if (err != AEE_SUCCESS || cout.status != 0 || cout.out_va == 0) {
        return false;
    }
    *out_va = cout.out_va;
    return true;
}

static bool ggml_backend_hexagon_fixedva_unreserve_buffer(ggml_backend_buffer_t buffer, uint64_t va, uint64_t bytes) {
    if (!buffer || va == 0 || bytes == 0 || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle) return false;
    htp_iface_hap_payload cin{};
    htp_iface_hap_payload cout{};
    cin.op   = 4;
    cin.addr = va;
    cin.len  = bytes;
    const int err = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
    return err == AEE_SUCCESS && cout.status == 0;
}

static bool ggml_backend_hexagon_fixedva_premap_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess) return false;
    try {
        sbuf->mmap(true);
    } catch (...) {
        GGML_LOG_WARN("ggml-hex: fixedva premap failed fd=%d size=%zu fixed_va=0x%llx; "
                      "clearing stale host registration and retrying once\n",
                sbuf->fd(), sbuf->size(), (unsigned long long) sbuf->fixed_va);
        const int rc = fastrpc_munmap(sbuf->sess->domain_id, sbuf->fd(), (void *) sbuf->base(), sbuf->size());
        if (rc != 0) {
            GGML_LOG_WARN("ggml-hex: fixedva premap cleanup fastrpc_munmap returned 0x%08x (ignored)\n",
                    (unsigned) rc);
        }
        try {
            sbuf->mmap(true);
        } catch (...) {
            return false;
        }
    }
    if (!sbuf->mapped) return false;
    if (!elastic_map_confirm(sbuf->fd(), buffer, sbuf->fixed_va, sbuf->size(), false)) {
        GGML_LOG_ERROR("ggml-hex: fixedva premap fd=%d has no map-tracker entry (fail closed)\n", sbuf->fd());
        return false;
    }
    return true;
}

static uint64_t ggml_backend_hexagon_fixedva_map_size(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return 0;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    return sbuf ? (uint64_t) sbuf->size() : 0;
}

static bool ggml_backend_hexagon_use_32bit_mapping(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (sbuf->mapped || sbuf->fixed_va) return false;
    sbuf->use_32bit_mapping = true;
    return true;
}

static bool ggml_backend_hexagon_extended_prepare_buffer(ggml_backend_buffer_t buffer) {
    if (!opt_dma64 || !buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle || sbuf->fixed_va || sbuf->pinned) return false;
    uint64_t req_seq = 0;
    uint64_t rsp_seq = 0;
    const bool quiesced = sbuf->sess->is_queue_quiesced(&req_seq, &rsp_seq);
    const auto gate = ggml_hexagon_check_map_op_gate(
            sbuf->sess->is_dsp_fatal(), quiesced ? 0 : req_seq, quiesced ? 0 : rsp_seq);
    if (gate == ggml_hexagon_map_op_gate::refuse_dsp_fatal) {
        GGML_LOG_ERROR("ggml-hex: extended_prepare refused fd=%d: DSP session is already fatal\n", sbuf->fd());
        return false;
    }
    if (gate == ggml_hexagon_map_op_gate::refuse_not_quiesced) {
        GGML_LOG_ERROR("ggml-hex: extended_prepare refused fd=%d: DSP queue not quiesced (req=%llu rsp=%llu)\n",
                sbuf->fd(), (unsigned long long) req_seq, (unsigned long long) rsp_seq);
        return false;
    }
    try {
        sbuf->mmap(true);
    } catch (const std::exception &) {
        return false;
    }
    const bool inject = g_hexagon_config.test_fail_k8_map ||
                        ggml_hexagon_cfg_resolve_bool_flag("LLAMA_MOE_TEST_FAIL_K8_MAP", false);
    const int err = inject ? AEE_EFAILED :
        htp_iface_mmap_extended(sbuf->sess->handle, sbuf->fd(), sbuf->size());
    HEX_VERBOSE("ggml-hex: extended_prepare fd=%d bytes=%zu err=0x%08x\n",
                sbuf->fd(), sbuf->size(), (unsigned) err);
    if (err != AEE_SUCCESS) {
        if (!inject && ggml_hexagon_is_fatal_fastrpc_err(err)) {
            sbuf->sess->mark_dsp_fatal((uint32_t) err, "htp_iface_mmap_extended");
        }
        return false;
    }
    if (!elastic_map_confirm(sbuf->fd(), buffer, 0, sbuf->size(), false)) {
        GGML_LOG_ERROR("ggml-hex: extended_prepare fd=%d has no map-tracker entry; mapping left untracked\n",
                sbuf->fd());
        return false;
    }
    return true;
}

static bool ggml_backend_hexagon_extended_unmap_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (hex_trace_buffer()) {
        GGML_LOG_INFO("ggml-hex: TRACE ext-unmap enter buffer=%p ctx=%p sess=%p mapped=%d mem=%p\n",
                (void *) buffer, (void *) sbuf,
                sbuf ? (void *) sbuf->sess : nullptr,
                sbuf ? (int) sbuf->mapped : -1,
                sbuf ? (void *) sbuf->mem.get() : nullptr);
    }
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle) return false;
    if (!sbuf->mapped) {
        elastic_map_erase(sbuf->fd());
        return true;
    }
    {
        uint64_t req_seq = 0;
        uint64_t rsp_seq = 0;
        const bool quiesced = sbuf->sess->is_queue_quiesced(&req_seq, &rsp_seq);
        const auto gate = ggml_hexagon_check_map_op_gate(
                sbuf->sess->is_dsp_fatal(), quiesced ? 0 : req_seq, quiesced ? 0 : rsp_seq);
        if (gate == ggml_hexagon_map_op_gate::refuse_dsp_fatal) {
            GGML_LOG_ERROR("ggml-hex: extended_unmap refused fd=%d: DSP session is already fatal (fail closed)\n",
                    sbuf->fd());
            return false;
        }
        if (gate == ggml_hexagon_map_op_gate::refuse_not_quiesced) {
            GGML_LOG_ERROR("ggml-hex: extended_unmap refused fd=%d: DSP queue not quiesced (req=%llu rsp=%llu, fail closed)\n",
                    sbuf->fd(), (unsigned long long) req_seq, (unsigned long long) rsp_seq);
            return false;
        }
    }

    ggml_hexagon_elastic_map rec;
    if (!elastic_map_lookup(sbuf->fd(), buffer, &rec)) {
        GGML_LOG_ERROR("ggml-hex: extended_unmap fd=%d has no tracked DSP mapping; "
                "refusing to clear mapped (fail closed)\n", sbuf->fd());
        return false;
    }

    bool dsp_ok = false;
    if (rec.direct_hap) {
        if (rec.va == 0) {
            GGML_LOG_ERROR("ggml-hex: extended_unmap fd=%d direct-HAP mapping has no VA; "
                    "cannot confirm unmap (fail closed)\n", sbuf->fd());
            return false;
        }
        htp_iface_hap_payload cin{}, cout{};
        cin.op   = 3;
        cin.addr = rec.va;
        cin.len  = rec.size;
        const int err = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
        if (ggml_hexagon_is_fatal_fastrpc_err(err)) {
            sbuf->sess->mark_dsp_fatal((uint32_t) err, "extended_unmap htp_iface_hap_cmd");
        }
        dsp_ok = (err == AEE_SUCCESS && cout.status == 0);
        HEX_VERBOSE("ggml-hex: extended_unmap DIRECT-HAP fd=%d size=%llu va=0x%llx err=0x%08x status=%d\n",
                    sbuf->fd(), (unsigned long long) rec.size, (unsigned long long) rec.va,
                    (unsigned) err, cout.status);
    } else {
        const int err = htp_iface_munmap(sbuf->sess->handle, sbuf->fd());
        if (ggml_hexagon_is_fatal_fastrpc_err(err)) {
            sbuf->sess->mark_dsp_fatal((uint32_t) err, "extended_unmap htp_iface_munmap");
        }
        dsp_ok = (err == AEE_SUCCESS);
        HEX_VERBOSE("ggml-hex: extended_unmap fd=%d size=%zu htp_iface_munmap err=0x%08x\n",
                    sbuf->fd(), sbuf->size(), (unsigned) err);
    }
    if (!dsp_ok) {
        GGML_LOG_WARN("ggml-hex: extended_unmap DSP unmap NOT confirmed fd=%d; keeping mapped\n", sbuf->fd());
        return false;
    }

    const int herr = fastrpc_munmap(sbuf->sess->domain_id, sbuf->fd(), (void *) sbuf->base(), sbuf->size());
    if (herr != 0) {
        GGML_LOG_WARN("ggml-hex: extended_unmap fastrpc_munmap best-effort failed fd=%d err=0x%08x\n",
                sbuf->fd(), (unsigned) herr);
    }
    elastic_map_erase(sbuf->fd());
    sbuf->mapped = false;
    p1a_note_map(-1);
    return true;
}

static bool ggml_backend_hexagon_fixedva_unmap_buffer(ggml_backend_buffer_t buffer, uint64_t va, uint64_t bytes) {
    if (!buffer || va == 0 || bytes == 0 || !ggml_backend_buffer_is_hexagon(buffer)) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap invalid args buffer=%p va=0x%llx bytes=%llu\n",
                (void *) buffer, (unsigned long long) va, (unsigned long long) bytes);
        return false;
    }
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap no session\n");
        return false;
    }
    if (sbuf->fixed_va != va) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap va mismatch sbuf=0x%llx want=0x%llx\n",
                (unsigned long long) sbuf->fixed_va, (unsigned long long) va);
        return false;
    }
    if (!sbuf->mapped) {
        elastic_map_erase(sbuf->fd());
        return true;
    }
    {
        uint64_t req_seq = 0;
        uint64_t rsp_seq = 0;
        const bool quiesced = sbuf->sess->is_queue_quiesced(&req_seq, &rsp_seq);
        const auto gate = ggml_hexagon_check_map_op_gate(
                sbuf->sess->is_dsp_fatal(), quiesced ? 0 : req_seq, quiesced ? 0 : rsp_seq);
        if (gate == ggml_hexagon_map_op_gate::refuse_dsp_fatal) {
            GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap refused fd=%d: DSP session is already fatal (fail closed)\n",
                    sbuf->fd());
            return false;
        }
        if (gate == ggml_hexagon_map_op_gate::refuse_not_quiesced) {
            GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap refused fd=%d: DSP queue not quiesced (req=%llu rsp=%llu, fail closed)\n",
                    sbuf->fd(), (unsigned long long) req_seq, (unsigned long long) rsp_seq);
            return false;
        }
    }

    ggml_hexagon_elastic_map rec;
    if (!elastic_map_lookup(sbuf->fd(), buffer, &rec)) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap fd=%d has no tracked DSP mapping; "
                "refusing to clear mapped (fail closed)\n", sbuf->fd());
        return false;
    }
    if (rec.va != va || rec.size != bytes) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_unmap tracker mismatch va=0x%llx/0x%llx size=%llu/%llu (fail closed)\n",
                (unsigned long long) rec.va, (unsigned long long) va,
                (unsigned long long) rec.size, (unsigned long long) bytes);
        return false;
    }

    bool dsp_ok = false;
    if (rec.direct_hap) {
        htp_iface_hap_payload cin{}, cout{};
        cin.op   = 3;
        cin.addr = va;
        cin.len  = bytes;
        const int oerr = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
        if (ggml_hexagon_is_fatal_fastrpc_err(oerr)) {
            sbuf->sess->mark_dsp_fatal((uint32_t) oerr, "fixedva_hap_unmap htp_iface_hap_cmd");
        }
        dsp_ok = (oerr == AEE_SUCCESS && cout.status == 0);
    } else {
        const int ierr = htp_iface_munmap(sbuf->sess->handle, sbuf->fd());
        if (ggml_hexagon_is_fatal_fastrpc_err(ierr)) {
            sbuf->sess->mark_dsp_fatal((uint32_t) ierr, "fixedva_hap_unmap htp_iface_munmap");
        }
        dsp_ok = (ierr == AEE_SUCCESS);
    }
    if (!dsp_ok) {
        GGML_LOG_WARN("ggml-hex: fixedva_hap_unmap DSP side NOT confirmed fd=%d va=0x%llx; keeping mapped\n",
                sbuf->fd(), (unsigned long long) va);
        return false;
    }

    const int herr = fastrpc_munmap(sbuf->sess->domain_id, sbuf->fd(), (void *) sbuf->base(), sbuf->size());
    if (herr != 0) {
        GGML_LOG_WARN("ggml-hex: fixedva_hap_unmap fastrpc_munmap best-effort failed fd=%d size=%zu err=0x%08x\n",
                sbuf->fd(), sbuf->size(), (unsigned) herr);
    }
    elastic_map_erase(sbuf->fd());
    sbuf->mapped = false;
    p1a_note_map(-1);
    if (hex_p0_profile()) {
        char st[512];
        hex_p0_log("{\"ev\":\"fixedva-hap-unmap\",\"fd\":%d,\"bytes\":%llu,\"va\":\"0x%llx\",%s}",
                sbuf->fd(), (unsigned long long) bytes, (unsigned long long) va,
                p1a_stats_json(st, sizeof(st)));
    }
    return true;
}

static bool ggml_backend_hexagon_fixedva_hap_map_buffer(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle || sbuf->fixed_va == 0) return false;
    if (!elastic_map_has(sbuf->fd(), buffer)) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_map fd=%d has no map-tracker entry; refusing direct HAP map\n", sbuf->fd());
        return false;
    }
    htp_iface_hap_payload cin{}, cout{};
    cin.op    = 2;
    cin.fd    = sbuf->fd();
    cin.len   = sbuf->size();
    cin.addr  = sbuf->fixed_va;
    cin.flags = 2;
    cin.aux0  = 0x21;
    const int err = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
    if (ggml_hexagon_is_fatal_fastrpc_err(err)) {
        sbuf->sess->mark_dsp_fatal((uint32_t) err, "fixedva_hap_map htp_iface_hap_cmd");
    }
    const bool ok = err == AEE_SUCCESS && cout.status == 0 && cout.out_va == sbuf->fixed_va;
    if (!ok) {
        if (err == AEE_SUCCESS && cout.status == 0 && cout.out_va != 0) {
            htp_iface_hap_payload uin{}, uout{};
            uin.op = 3; uin.addr = cout.out_va; uin.len = sbuf->size();
            const int uerr = htp_iface_hap_cmd(sbuf->sess->handle, &uin, &uout);
            if (uerr != AEE_SUCCESS || uout.status != 0) {
                sbuf->dsp_munmap_failed = true;
                sbuf->sess->quarantine_requires_leak.store(true, std::memory_order_relaxed);
                GGML_LOG_ERROR("ggml-hex: fixedva_hap_map unexpected va=0x%llx rollback failed 0x%x/%d; quarantining\n",
                        (unsigned long long) cout.out_va, (unsigned) uerr, uout.status);
            }
        }
        return false;
    }
    if (!elastic_map_confirm(sbuf->fd(), buffer, sbuf->fixed_va, sbuf->size(), true)) {
        GGML_LOG_ERROR("ggml-hex: fixedva_hap_map fd=%d has no map-tracker entry; rolling back\n", sbuf->fd());
        htp_iface_hap_payload uin{}, uout{};
        uin.op = 3; uin.addr = sbuf->fixed_va; uin.len = sbuf->size();
        const int uerr = htp_iface_hap_cmd(sbuf->sess->handle, &uin, &uout);
        if (uerr != AEE_SUCCESS || uout.status != 0) {
            sbuf->dsp_munmap_failed = true;
            sbuf->sess->quarantine_requires_leak.store(true, std::memory_order_relaxed);
            GGML_LOG_ERROR("ggml-hex: untracked direct-HAP map rollback failed fd=%d; quarantining backing\n", sbuf->fd());
        }
        return false;
    }
    return true;
}

static bool ggml_backend_hexagon_fixedva_set_buffer(ggml_backend_buffer_t buffer, uint64_t va) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || sbuf->mapped) return false;
    if (va == 0 || (va & ((1ull << 20) - 1ull)) != 0) return false;
    sbuf->fixed_va     = va;
    sbuf->fixed_va_ext = true;
    if (!elastic_map_set_va(sbuf->fd(), buffer, va, sbuf->size())) {
        GGML_LOG_ERROR("ggml-hex: fixedva_set_buffer fd=%d has no map-tracker entry (fail closed)\n", sbuf->fd());
        return false;
    }
    return true;
}

#if defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
static bool ggml_backend_slab_registry_create(ggml_backend_t backend, uint64_t max_entries,
                                              uint64_t epoch, uint64_t * out_id) {
    if (!backend || !out_id || !ggml_backend_is_hexagon(backend)) return false;
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    if (!sess || !sess->valid_handle) return false;
    htp_iface_hap_payload cin{}, cout{};
    cin.op   = 40;
    cin.len  = max_entries;
    cin.addr = epoch;
    const int err = htp_iface_hap_cmd(sess->handle, &cin, &cout);
    if (err != AEE_SUCCESS || cout.status != 0 || cout.out_va == 0) return false;
    *out_id = cout.out_va;
    return true;
}

static bool ggml_backend_slab_registry_register(ggml_tensor * t, uint64_t id, int32_t family,
                                                int32_t slot, uint64_t * out_base) {
    if (!t || !t->buffer || !out_base || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
    if (!sbuf || !sbuf->sess || !sbuf->sess->valid_handle) return false;
    try {
        if (!sbuf->mapped) sbuf->mmap(false);
    } catch (...) {
        return false;
    }
    htp_iface_hap_payload cin{}, cout{};
    cin.op    = 41;
    cin.fd    = sbuf->fd();
    cin.len   = sbuf->size();
    cin.addr  = id;
    cin.flags = 0;
    cin.aux0  = (uint32_t) family;
    cin.aux1  = (uint32_t) slot;
    const int err = htp_iface_hap_cmd(sbuf->sess->handle, &cin, &cout);
    if (err != AEE_SUCCESS || cout.status != 0 || cout.out_va == 0) return false;
    *out_base = cout.out_va;
    return true;
}
#endif // defined(GGML_HEXAGON_ENABLE_TEST_PROCS)

static bool ggml_backend_chunk_routes_wide_supported(ggml_backend_buffer_type_t buft) {
    return opt_dma64 && buft && buft->iface.get_alignment == ggml_backend_hexagon_buffer_type_get_alignment;
}

static bool ggml_backend_chunk_routes_bind_impl(ggml_tensor * bank, ggml_tensor * routes, bool wide) {
    if (!bank || !routes || !bank->buffer || !routes->buffer ||
            !ggml_backend_buffer_is_hexagon(bank->buffer) || !ggml_backend_buffer_is_hexagon(routes->buffer) ||
            routes->type != GGML_TYPE_I32 || routes->ne[0] != 2 || routes->ne[1] < 1 ||
            routes->ne[1] > HTP_SLAB_TABLE_MAX || (!wide && routes->ne[1] > bank->ne[2]) ||
            (wide && !opt_dma64) || !ggml_is_contiguous(routes)) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        ggml_hexagon_slab_meta meta;
        meta.chunk_routes   = routes;
        meta.n_slots        = (uint32_t) routes->ne[1];
        meta.n_local0       = wide ? HTP_CHUNK_ROUTES_FLAG_WIDE : 0u;
        meta.bind_buffer    = bank->buffer;
        meta.member_buffers = { bank->buffer, routes->buffer };
        g_hexagon_slab_meta[bank] = std::move(meta);
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    return true;
}

static bool ggml_backend_chunk_routes_bind(ggml_tensor * bank, ggml_tensor * routes) {
    return ggml_backend_chunk_routes_bind_impl(bank, routes, false);
}

static bool ggml_backend_chunk_routes_bind_wide(ggml_tensor * bank, ggml_tensor * routes) {
    return ggml_backend_chunk_routes_bind_impl(bank, routes, true);
}

static bool ggml_backend_chunk_routes_unbind(ggml_tensor * bank) {
    if (!bank) return false;
    ggml_hexagon_slab_meta meta;
    if (!ggml_hexagon_slab_meta_get(bank, &meta) || !meta.chunk_routes) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        g_hexagon_slab_meta.erase(bank);
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    return true;
}

static int ggml_backend_chunk_fd(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return -1;
    auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    return sbuf && sbuf->mapped ? sbuf->fd() : -1;
}

static bool ggml_backend_hexagon_buffer_sync(ggml_backend_buffer_t buffer) {
    if (!buffer || !ggml_backend_buffer_is_hexagon(buffer)) return false;
    auto * sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    if (!sbuf || !sbuf->sess) return false;
    auto * sess = sbuf->sess;
    try {
        std::vector<ggml_hexagon_session *> peers;
        {
            std::lock_guard<std::mutex> lk(sess->flush_mtx);
            {
                std::lock_guard<std::mutex> plk(sess->peers_mtx);
                peers.assign(sess->phys_peers.begin(), sess->phys_peers.end());
            }
            sess->flush_sync(true);
        }
        bool ok = !sess->has_error();
        for (auto * peer : peers) {
            if (peer && peer != sess) {
                std::lock_guard<std::mutex> plk(peer->flush_mtx);
                peer->flush_sync(true);
                if (peer->has_error()) {
                    ok = false;
                }
            }
        }
        return ok;
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s buffer_sync exception: %s\n", sess->c_name(), exc.what());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    } catch (...) {
        GGML_LOG_ERROR("ggml-hex: %s buffer_sync unknown exception\n", sess->c_name());
        sess->set_nonfatal_error(HTP_STATUS_INTERNAL_ERR);
        return false;
    }
}

#if defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
static bool ggml_backend_slab_registry_bind(ggml_tensor * w0, uint64_t id, int64_t family, int64_t slots) {
    if (!w0 || id == 0 || slots <= 0) return false;
    {
        std::lock_guard<std::mutex> lock(g_hexagon_slab_meta_mutex);
        auto & meta = g_hexagon_slab_meta[w0];
        meta.registry_id     = (uint32_t) id;
        meta.registry_family = (uint32_t) family;
        meta.registry_slots  = (uint32_t) slots;
        meta.bind_buffer     = w0->buffer;
        meta.member_buffers  = { w0->buffer };
    }
    g_hexagon_slab_binding_gen.fetch_add(1, std::memory_order_release);
    return true;
}

struct ggml_hexagon_fixedva_info {
    uint64_t buf_size;
    uint64_t fixed_va;
    int32_t  mapped;
    int32_t  extended;
};

static bool ggml_backend_hexagon_fixedva_set(ggml_tensor * t, uint64_t va, int32_t extended) {
    if (!t || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
    if (!sbuf || sbuf->mapped) return false;
    if (va != 0 && (va & ((1ull << 20) - 1ull)) != 0) return false;
    sbuf->fixed_va     = va;
    sbuf->fixed_va_ext = extended != 0;
    return true;
}

static bool ggml_backend_hexagon_fixedva_info_get(ggml_tensor * t, struct ggml_hexagon_fixedva_info * out) {
    if (!t || !out || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
    if (!sbuf) return false;
    out->buf_size = sbuf->size();
    out->fixed_va = sbuf->fixed_va;
    out->mapped   = sbuf->mapped ? 1 : 0;
    out->extended = sbuf->extended ? 1 : 0;
    return true;
}

static bool ggml_backend_hexagon_tiled_adopt(ggml_tensor * t) {
    if (!t || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    if (!htp_is_tiled_weight_type(t->type) || t->ne[3] != 1) return false;
    ggml_hexagon_tensor_set_flags(t, HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
    const int64_t ne0 = hex_round_up(t->ne[0], 32);
    const int64_t ne1 = hex_round_up(t->ne[1], 32);
    const size_t  row = htp_tiled_row_size(t->type, ne0);
    t->nb[1] = row;
    t->nb[2] = row * (size_t) ne1;
    t->nb[3] = t->nb[2] * (size_t) t->ne[2];
    return true;
}

static bool ggml_backend_hexagon_tiled_import(ggml_tensor * t, int32_t slot, const void * src, size_t size) {
    if (!t || !src || !t->buffer || !ggml_backend_buffer_is_hexagon(t->buffer)) return false;
    if (slot < 0 || slot >= t->ne[2]) return false;
    if (!ggml_hexagon_tensor_is_tiled(t)) return false;
    if (size != (size_t) t->nb[2]) return false;
    memcpy((uint8_t *) t->data + (size_t) slot * (size_t) t->nb[2], src, size);
    return true;
}

static bool ggml_backend_hexagon_test_inject_error_once(uint32_t htp_status) {
    if (htp_status == 0u) {
        g_test_inject_error_once.store(0u, std::memory_order_release);
        return true;
    }
    if (!ggml_hexagon_is_valid_test_inject_status(htp_status)) {
        return false;
    }
    g_test_inject_error_once.store(htp_status, std::memory_order_release);
    return true;
}
#endif // defined(GGML_HEXAGON_ENABLE_TEST_PROCS)

static void * ggml_backend_hexagon_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_synchronize_checked") == 0) {
        return (void *) ggml_backend_hexagon_synchronize_checked;
    }
    if (strcmp(name, "ggml_backend_event_synchronize_checked") == 0) {
        return (void *) ggml_backend_hexagon_event_synchronize_checked;
    }
    if (strcmp(name, "ggml_backend_hexagon_get_arch") == 0) {
        return (void *) ggml_backend_hexagon_get_arch;
    }
    if (strcmp(name, "ggml_backend_hexagon_has_dma64") == 0) {
        return (void *) ggml_backend_hexagon_has_dma64;
    }
    if (strcmp(name, "ggml_backend_hexagon_gdn_select") == 0) {
        return (void *) ggml_backend_hexagon_gdn_select;
    }
    if (strcmp(name, "ggml_hexagon_set_dma_pace_mode") == 0) {
        return (void *) ggml_hexagon_set_dma_pace_mode;
    }
    if (strcmp(name, "ggml_hexagon_get_dma_pace_mode") == 0) {
        return (void *) ggml_hexagon_get_dma_pace_mode;
    }
    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *) ggml_backend_hexagon_split_buffer_type;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *) ggml_backend_hexagon_comm_init;
    }
    if (strcmp(name, "ggml_backend_dev_buffer_type_alloc_only") == 0) {
        return (void *) ggml_backend_hexagon_buffer_type_alloc_only;
    }
    if (strcmp(name, "ggml_backend_pack_moe_expert") == 0) {
        return (void *) ggml_backend_hexagon_pack_moe_expert;
    }
    if (strcmp(name, "ggml_backend_pack_moe_expert_compact") == 0) {
        return (void *) ggml_backend_hexagon_pack_moe_expert_compact;
    }
    if (strcmp(name, "ggml_backend_mark_moe_expert_compact") == 0) {
        return (void *) ggml_backend_hexagon_mark_moe_expert_compact;
    }
    if (strcmp(name, "ggml_backend_unmark_moe_expert_compact") == 0) {
        return (void *) ggml_backend_hexagon_unmark_moe_expert_compact;
    }
    if (strcmp(name, "ggml_backend_moe_expert_slot_size") == 0) {
        return (void *) ggml_backend_hexagon_moe_expert_slot_size;
    }
    if (strcmp(name, "ggml_backend_upload_moe_expert") == 0) {
        return (void *) ggml_backend_hexagon_upload_moe_expert;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *) ggml_backend_hexagon_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *) ggml_backend_hexagon_comm_allreduce_tensor;
    }
    // Elastic-window & chunk-paging procs (production)
    if (strcmp(name, "ggml_backend_tiled_layout") == 0) {
        return (void *) ggml_backend_hexagon_tiled_layout;
    }
    if (strcmp(name, "ggml_backend_slab_bind_n") == 0) {
        return (void *) ggml_backend_hexagon_slab_bind_n;
    }
    if (strcmp(name, "ggml_backend_slab_bind_sparse") == 0) {
        return (void *) ggml_backend_hexagon_slab_bind_sparse;
    }
    if (strcmp(name, "ggml_backend_fixedva_reserve_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_reserve_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_unreserve_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_unreserve_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_unmap_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_unmap_buffer;
    }
    if (strcmp(name, "ggml_backend_extended_unmap_buffer") == 0) {
        return (void *) ggml_backend_hexagon_extended_unmap_buffer;
    }
    if (strcmp(name, "ggml_backend_use_32bit_mapping") == 0) {
        return (void *) ggml_backend_hexagon_use_32bit_mapping;
    }
    if (strcmp(name, "ggml_backend_extended_prepare_buffer") == 0) {
        return (void *) ggml_backend_hexagon_extended_prepare_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_set_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_set_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_premap_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_premap_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_hap_map_buffer") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_hap_map_buffer;
    }
    if (strcmp(name, "ggml_backend_fixedva_map_size") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_map_size;
    }
    if (strcmp(name, "ggml_backend_chunk_routes_bind") == 0) {
        return (void *) ggml_backend_chunk_routes_bind;
    }
    if (strcmp(name, "ggml_backend_chunk_routes_bind_wide") == 0) {
        return (void *) ggml_backend_chunk_routes_bind_wide;
    }
    if (strcmp(name, "ggml_backend_chunk_routes_unbind") == 0) {
        return (void *) ggml_backend_chunk_routes_unbind;
    }
    if (strcmp(name, "ggml_backend_chunk_routes_wide_supported") == 0) {
        return (void *) ggml_backend_chunk_routes_wide_supported;
    }
    if (strcmp(name, "ggml_backend_chunk_fd") == 0) {
        return (void *) ggml_backend_chunk_fd;
    }
    if (strcmp(name, "ggml_backend_buffer_sync") == 0) {
        return (void *) ggml_backend_hexagon_buffer_sync;
    }
#if defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
    // Test-only probe & raw fastrpc_mmap/slab/fixedva RPC procs (disabled in release APK builds)
    if (strcmp(name, "ggml_backend_slab_bind") == 0) {
        return (void *) ggml_backend_hexagon_slab_bind;
    }
    if (strcmp(name, "ggml_backend_slab_unbind") == 0) {
        return (void *) ggml_backend_hexagon_slab_unbind;
    }
    if (strcmp(name, "ggml_backend_slab_stats") == 0) {
        return (void *) ggml_backend_hexagon_slab_stats;
    }
    if (strcmp(name, "ggml_backend_slab_unbind_n") == 0) {
        return (void *) ggml_backend_hexagon_slab_unbind_n;
    }
    if (strcmp(name, "ggml_backend_fixedva_set") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_set;
    }
    if (strcmp(name, "ggml_backend_slab_registry_create") == 0) {
        return (void *) ggml_backend_slab_registry_create;
    }
    if (strcmp(name, "ggml_backend_slab_registry_register") == 0) {
        return (void *) ggml_backend_slab_registry_register;
    }
    if (strcmp(name, "ggml_backend_slab_registry_bind") == 0) {
        return (void *) ggml_backend_slab_registry_bind;
    }
    if (strcmp(name, "ggml_backend_fixedva_info") == 0) {
        return (void *) ggml_backend_hexagon_fixedva_info_get;
    }
    if (strcmp(name, "ggml_backend_tiled_adopt") == 0) {
        return (void *) ggml_backend_hexagon_tiled_adopt;
    }
    if (strcmp(name, "ggml_backend_tiled_import") == 0) {
        return (void *) ggml_backend_hexagon_tiled_import;
    }
    if (strcmp(name, "ggml_backend_nx_fuse_enable") == 0) {
        return (void *) ggml_backend_hexagon_nx_fuse_enable;
    }
    if (strcmp(name, "ggml_backend_nx_fusion_stats") == 0) {
        return (void *) ggml_backend_hexagon_nx_fusion_stats;
    }
    if (strcmp(name, "ggml_backend_hap_cmd") == 0) {
        return (void *) ggml_backend_hexagon_hap_cmd;
    }
    if (strcmp(name, "ggml_backend_hexagon_test_inject_error_once") == 0) {
        return (void *) ggml_backend_hexagon_test_inject_error_once;
    }
#endif // defined(GGML_HEXAGON_ENABLE_TEST_PROCS)
    return NULL;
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
    static_assert((unsigned int) HTP_TYPE_BF16 == (unsigned int) GGML_TYPE_BF16,
                  "please update hexagon_type to match ggml_type");

    // Step 1: Resolve Hexagon arch first since it determines vmem/dma64/device defaults.
    // Any invalid GGML_HEXAGON_ARCH warning is reported once by Step 2 below.
    bool arch_override = false;
    int resolved_arch = ggml_hexagon_config_parse_arch_override(nullptr, &arch_override, nullptr);
    if (!arch_override) {
        GGML_LOG_INFO("htp-probe arch begin\n");
        int err = htpdrv_get_arch(CDSP_DOMAIN_ID, &resolved_arch);
        GGML_LOG_INFO("htp-probe arch rc=0x%x arch=v%d\n", (unsigned) err, resolved_arch);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: failed to query HTP version (err %d) defaulting to v73\n", err);
            resolved_arch = 73;
        } else {
            const int raw_arch = resolved_arch;
            if (resolved_arch < 73) {
                GGML_LOG_WARN("ggml-hex: Hexagon arch v%d is under supported range, capping at v73\n", resolved_arch);
                resolved_arch = 73;
            } else if (resolved_arch > 85) {
                GGML_LOG_WARN("ggml-hex: Hexagon arch v%d is over supported range, capping at v85\n", resolved_arch);
                resolved_arch = 85;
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
    }

    // Step 2: Single-point environment parse into immutable-at-init ggml_hexagon_config.
#if defined(__ANDROID__)
    constexpr bool kIsAndroid = true;
#else
    constexpr bool kIsAndroid = false;
#endif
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
