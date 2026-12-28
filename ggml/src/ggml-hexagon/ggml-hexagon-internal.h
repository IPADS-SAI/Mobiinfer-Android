#pragma once

// Private cross-TU internal definitions for the ggml-hexagon host backend.
// Public ABI remains solely in ggml/include/ggml-hexagon.h.

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <time.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef __clang__
#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wlanguage-extension-token"
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wmicrosoft-enum-value"
#endif

#include <AEEStdErr.h>
#include <dspqueue.h>
#include <rpcmem.h>

#include "ggml-backend-impl.h"
#include "ggml-hexagon.h"
#include "ggml-impl.h"
#include "htp-opnode.h"
#include "htp/htp-ops.h"
#include "htp_iface.h"
#include "htp-drv.h"
#include "ggml-hexagon-oppoll.h"
#include "ggml-hexagon-wait.h"
#include "ggml-hexagon-sync.h"
#include "ggml-hexagon-rtt.h"
#include "ggml-hexagon-config.h"
#include "ggml-hexagon-graph-cache.h"
#include "ggml-hexagon-stage2-replay.h"
#include "htp-bw-controller.h"
#include "htp-repack.h"
#include "htp-common.h"
#include "htp-kparams.h"
#include "htp-fusion.h"
#include "htp-caps.h"
#include "ggml-hexagon-elastic.h"

// ---- Forward declarations ----
struct ggml_hexagon_opbatch;
struct ggml_hexagon_opqueue;
struct ggml_hexagon_shared_buffer;
struct ggml_hexagon_fence_buffer;
struct ggml_hexagon_session;
struct ggml_backend_hexagon_device_context;
struct ggml_hexagon_rpcmem_block;

// ---- Shared globals (owned by ggml-hexagon.cpp) ----
extern ggml_hexagon_config        g_hexagon_config;
extern ggml_hexagon_device_config opt_device_configs[GGML_HEXAGON_MAX_SESSIONS];

extern size_t                opt_vtcm_size;
extern int                   opt_opbufstat;
extern int                   opt_graph_cache_entries;
extern int                   opt_compiled_batch_cache;
extern int                   opt_q4_dsp_boundary;
extern int                   opt_q4_boundary_op_mask;
extern std::vector<uint32_t> opt_pmu_evt;
extern int                   opt_rtt_trace_v2;
extern htp_bw_config         opt_dma_bw_cfg;
extern std::atomic<int>      g_dma_pace_mode;
extern std::atomic<bool>     g_dma_pace_mode_explicit;
extern std::atomic<uint32_t> g_test_inject_error_once;

extern std::mutex                                         g_session_lifecycle_mtx;
extern std::vector<ggml_backend_hexagon_device_context *> g_dev_ctxs;

extern std::atomic<uint64_t> g_p1a_live_mapped;
extern std::atomic<uint64_t> g_p1a_peak_mapped;
extern std::atomic<uint64_t> g_p1a_live_rpcmem;
extern std::atomic<uint64_t> g_p1a_flushes;
extern std::atomic<uint64_t> g_p1a_fit_flush;
extern std::atomic<uint64_t> g_p1a_fit_empty_fail;
extern std::atomic<uint64_t> g_p1a_batches;
extern std::atomic<uint64_t> g_p1a_batch_ops;
extern std::atomic<uint64_t> g_p1a_max_batch_ops;
extern std::atomic<uint64_t> g_p1a_noop_flushes;
extern std::atomic<uint64_t> g_p1a_max_batch_bufs;
extern std::atomic<uint64_t> g_p1a_max_batch_tens;
extern std::atomic<uint64_t> g_p1a_fit_ops;
extern std::atomic<uint64_t> g_p1a_fit_bufs;
extern std::atomic<uint64_t> g_p1a_fit_tens;
extern std::atomic<uint64_t> g_p1a_fit_vmem;

// ---- Core logging, profiling & counter helpers (ggml-hexagon.cpp) ----
bool         hex_p0_profile();
int64_t      hex_p0_now_ns();
void         hex_p0_log(const char * fmt, ...);
void         p1a_note_map(int delta);
const char * p1a_stats_json(char * buf, size_t n);
void         p1a_dsp_mmap_json(remote_handle64 handle, char * buf, size_t n);

const char * htp_power_mode_to_str(int mode);
const char * ggml_hexagon_status_to_str(uint32_t status);
void         ggml_hexagon_dump_op_exec(const char * sess_name, const htp_opnode & node, uint32_t req_flags);
void         ggml_hexagon_dump_op_supp(const char * sess_name, const struct ggml_tensor * op, bool supp);
void         ggml_hexagon_dump_op_prof(const char * sess_name, uint32_t prof_mode, const htp_opnode & node, const htp_prof_desc & pd);
void         ggml_hexagon_dump_batch_prof(const char * sess_name, uint32_t prof_mode, const htp_opbatch_rsp & rsp);
void         ggml_hexagon_dump_trace_events(const char * sess_name, uint32_t prof_mode, const htp_opbatch_rsp & rsp,
                                            const htp_trace_desc * trace_events, uint32_t n_threads, uint32_t n_traces);
void         ggml_hexagon_opbufstat_emit(const htp_opbatch_rsp & rsp);
void         ggml_hexagon_opbufstat_register(void);

bool         ggml_backend_hexagon_synchronize_checked(ggml_backend_t backend);
bool         ggml_backend_hexagon_event_synchronize_checked(ggml_backend_event_t event);

static inline uint32_t ggml_hexagon_consume_test_inject_error_once() {
    if (__builtin_expect(g_test_inject_error_once.load(std::memory_order_relaxed) == 0u, 1)) {
        return 0u;
    }
    return g_test_inject_error_once.exchange(0u, std::memory_order_acq_rel);
}

static inline uint64_t ggml_hexagon_rtt_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
}

static inline bool ggml_hexagon_op_is_compute(const struct ggml_tensor * node) {
    return !ggml_op_is_empty(node->op) && !ggml_is_empty(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE);
}

// ---- Slab metadata, elastic map & buffer helpers (ggml-hexagon-buffer.cpp) ----
extern std::mutex                                                      g_hexagon_slab_meta_mutex;
extern std::unordered_map<const ggml_tensor *, ggml_hexagon_slab_meta> g_hexagon_slab_meta;
extern std::atomic<uint64_t>                                           g_hexagon_slab_binding_gen;
extern std::atomic<uint64_t>                                           g_hexagon_buffer_gen;

extern std::atomic<int32_t>  g_hexagon_nx_fuse_enabled;
extern std::atomic<uint64_t> g_hexagon_mmid_nx_fusions;
extern std::atomic<uint64_t> g_hexagon_mmid_slab_nx_fusions;

struct ggml_hexagon_elastic_map {
    ggml_backend_buffer_t buffer        = nullptr;
    uint64_t              va            = 0;
    uint64_t              size          = 0;
    bool                  direct_hap    = false;
    bool                  dsp_confirmed = false;
};

void elastic_map_note_alloc(ggml_backend_buffer_t buffer, int fd, uint64_t size, uint64_t va) noexcept;
bool elastic_map_confirm(int fd, ggml_backend_buffer_t buffer, uint64_t va, uint64_t size, bool direct_hap);
bool elastic_map_set_va(int fd, ggml_backend_buffer_t buffer, uint64_t va, uint64_t size);
bool elastic_map_lookup(int fd, ggml_backend_buffer_t buffer, ggml_hexagon_elastic_map * out);
bool elastic_map_has(int fd, ggml_backend_buffer_t buffer);
void elastic_map_erase(int fd);
void elastic_map_purge_buffer(ggml_backend_buffer_t buffer);

bool   hex_trace_buffer();
size_t ggml_hexagon_tiled_row_size(ggml_type type, int64_t ne0, bool compact);
size_t ggml_hexagon_expert_slot_size(const ggml_tensor * tensor);
size_t ggml_backend_hexagon_buffer_type_get_alignment(ggml_backend_buffer_type_t buft);
size_t ggml_backend_hexagon_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
bool   ggml_backend_buffer_is_hexagon(const struct ggml_backend_buffer * b);

// ---- Graph compute & optimize entry points (ggml-hexagon-graph.cpp) ----
ggml_status ggml_backend_hexagon_graph_compute(ggml_backend_t backend, ggml_cgraph * graph);
void        ggml_backend_hexagon_graph_optimize(ggml_backend_t backend, ggml_cgraph * gf, ggml_backend_graph_optimize_params * params);

// ---- Backend extension proc dispatch (ggml-hexagon-procs.cpp) ----
void * ggml_backend_hexagon_get_proc_address(ggml_backend_reg_t reg, const char * name);

// ---- Shared session, buffer, opbatch & opqueue structures ----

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
    bool enqueue_cpy(const ggml_tensor * src, ggml_tensor * dst, const ggml_tensor * sync_tensor = nullptr, uint32_t fence_seq = 0);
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

    void prepare_batch_pacing(uint64_t seq, bool broadcast_subs, uint32_t & pace_ap, uint32_t & pace_flags);
    void write_primary_opbatch(htp_opbatch_req & req, dspqueue_buffer & dbuf,
                               uint64_t seq, uint32_t n_ops,
                               uint32_t pace_ap, uint32_t pace_flags);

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

    // Break open-batch / pending-peer cycles before adding a new dependency
    // edge `this -> peer` (consumer depends on producer).
    void prepare_peer_dependency(ggml_hexagon_session * peer, bool flush_peer_batch = true);

    // Drain any remaining queued DSP responses and clear sticky non-fatal
    // error state once no ggml_backend handle is active on this session.
    // Returns true if the session is healthy and ready for reuse; returns
    // false (and marks fatal on transport/timeout failure) otherwise.
    bool drain_and_clear_nonfatal_error();
};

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


struct ggml_hexagon_rpcmem_block {
    uint8_t * base = nullptr;
    int       fd   = -1;
    size_t    size = 0;
    // Set when DSP unmap could not be confirmed and the quarantine vector
    // cannot retain another entry: leak backing RAM rather than freeing memory
    // that the CDSP may still DMA into (zero UAF, zero abort).
    std::atomic<bool> leak_on_destroy{false};

    std::unordered_set<ggml_hexagon_session *> mapped_clones;

    explicit ggml_hexagon_rpcmem_block(size_t size);
    ~ggml_hexagon_rpcmem_block();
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

    void mmap(bool extended = false);
    void unmap();
    void alloc(size_t size);
    void free();

    ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, size_t size, bool pinned = false, bool allow_extended = true);
    ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, const ggml_hexagon_shared_buffer & other);
    ~ggml_hexagon_shared_buffer();
};

struct ggml_hexagon_fence_buffer : public ggml_hexagon_shared_buffer {
    uint32_t              slot_count = 0;
    uint32_t              slot_head  = 0;
    std::vector<uint32_t> free_slots;
    ggml_backend_buffer   backend_buffer{};

    ggml_hexagon_fence_buffer(ggml_hexagon_session * sess, ggml_backend_buffer_type_t buft, size_t size);

    uint8_t * alloc_slot(uint32_t n_slots = 1);
    void      free_slot(void * ptr, uint32_t n_slots = 1);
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

struct ggml_hexagon_registry {
    ggml_hexagon_registry(ggml_backend_reg_t reg);
    ~ggml_hexagon_registry();

    ggml_backend_device devices[GGML_HEXAGON_MAX_SESSIONS];
};

struct ggml_hexagon_opbatch {
    ggml_hexagon_session *            sess;

    std::vector<htp_opnode>           ops;       // htp_opnode of ops

    std::vector<htp_buf_desc>         h_bufs;    // htp buffer descriptors
    std::vector<htp_tensor>           h_tens;    // htp tensor descriptors
    std::vector<htp_op_desc>          h_ops;     // htp op descriptors

    std::unordered_map<uint64_t, int> t_map;     // tensor hash to index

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

    ggml_hexagon_opbatch(ggml_hexagon_session * sess, size_t batch_size, size_t max_vmem);

    bool empty() const { return n_ops == 0; }
    bool full()  const { return n_ops >= n_ops_max; }

    int  find_buffer(int fd) const;
    int  add_buffer(ggml_hexagon_shared_buffer * sbuf);
    static void     init_tensor_shape(htp_tensor & h, const ggml_tensor * t, bool allow_vtcm_pin = false);
    static uint64_t hash_tensor(const ggml_tensor * t, const htp_tensor & shape);
    int  add_tensor(const ggml_tensor * t);
    bool fit_tensors(const htp_opnode & node, const char ** why = nullptr) const;
    bool fit_tensors_empty(const htp_opnode & node) const;
    bool try_pop_and_fuse_across_flush(const htp_opnode & node, htp_opnode & fused_out);
    void sync_op_desc(unsigned int n);
    void add_op(const htp_opnode & node);
    void sort_buffers();
    void update_mdev_group(uint32_t mdev_idx);

    bool try_fuse(const htp_opnode & node);
    bool try_fuse_l2_gdn();
    bool try_fuse_concat_cpy_ssm_conv();
    bool try_fuse_conv_snap();
    bool try_fuse_dflash2_conv();
    bool try_fuse_top_k_mask();
    bool try_fuse_qsa_mean_pool();
    bool try_fuse_qsa_lightning_indexer();
    bool try_fuse_qsa_expand_add();
    bool try_fuse_moe_router();
    bool try_fuse_topk_concat();
    bool try_fuse_fa_qsa_stats();
    bool try_fuse_fa_qsa_gather(bool after_qsa_stats);
    bool try_fuse_clsm_gate();
    bool try_fuse_residual_proj();
    bool try_fuse_cont_glu_sigmoid();
    bool try_fuse_hadamard_glu_sigmoid();
};

struct ggml_hexagon_opqueue {
    // Shared buffer for storing batches
    ggml_hexagon_shared_buffer * shm_buf;
    size_t                       shm_blk_size;
    size_t                       depth;

    using opvec = std::vector<htp_opnode>;

    std::vector<opvec>           op_cache;       // per batch op cache

    ggml_hexagon_opqueue(ggml_hexagon_session * sess, size_t batch_size, size_t depth);
    ~ggml_hexagon_opqueue();

    size_t shm_size() const { return shm_buf ? shm_buf->size() : 0; }

    bool push(htp_opbatch_req & req, dspqueue_buffer & dbuf, const ggml_hexagon_opbatch * op_batch,
              uint64_t seq, uint32_t start_op = 0);
    bool push_compiled(htp_opbatch_req & req, dspqueue_buffer & dbuf,
                       const ggml_hexagon_compiled_batch & cb, uint64_t seq, uint32_t start_op = 0);
    void pop(htp_opbatch_rsp rsp, dspqueue_buffer dbuf);

    void clear_op_cache() {
        for (auto & slot : op_cache) {
            slot.clear();
        }
    }
};
