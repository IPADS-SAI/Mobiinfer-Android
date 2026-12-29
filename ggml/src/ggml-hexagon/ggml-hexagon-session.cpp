// Hexagon DSP session lifecycle, OpQueue transport, batch polling/submission, and RTT tracing.

#include "ggml-hexagon-internal.h"
#include "ggml-hexagon-rpcmem-quarantine.h"
#include "ggml-hexagon-skel.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <thread>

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

ggml_hexagon_opqueue::ggml_hexagon_opqueue(ggml_hexagon_session *sess, size_t batch_size, size_t depth) : depth(depth) {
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

ggml_hexagon_opqueue::~ggml_hexagon_opqueue() {
    delete shm_buf;
}


// push new batch (or zero-repack resume slice starting at start_op)
bool ggml_hexagon_opqueue::push(htp_opbatch_req& req, dspqueue_buffer& dbuf, const ggml_hexagon_opbatch* op_batch, uint64_t seq, uint32_t start_op) {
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
bool ggml_hexagon_opqueue::push_compiled(htp_opbatch_req & req, dspqueue_buffer & dbuf,
                   const ggml_hexagon_compiled_batch & cb, uint64_t seq,
                   uint32_t start_op) {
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

void ggml_hexagon_opqueue::pop(htp_opbatch_rsp rsp, dspqueue_buffer dbuf) {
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


void ggml_hexagon_session::prepare_batch_pacing(uint64_t seq, bool broadcast_subs, uint32_t & pace_ap, uint32_t & pace_flags) {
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

void ggml_hexagon_session::write_primary_opbatch(htp_opbatch_req & req, dspqueue_buffer & dbuf,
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


// Before adding a new dependency edge `this -> peer`, break any unflushed
// open-batch or pending-peer chain that could turn a dual-HTP round-trip
// (e.g. HTP1[B1] -> HTP0[A1] -> HTP1[B2]) into a cyclic or inverted batch
// submission. Lock snapshots are taken independently and released before
// flushing so no two `peers_mtx` locks are ever held simultaneously.
void ggml_hexagon_session::prepare_peer_dependency(ggml_hexagon_session * peer, bool flush_peer_batch) {
    if (!peer || peer == this) {
        return;
    }

    bool self_has_peers = false;
    {
        std::lock_guard<std::mutex> lk(this->peers_mtx);
        self_has_peers = !this->virt_peers.empty() || !this->phys_peers.empty();
    }
    bool peer_has_peers = false;
    {
        std::lock_guard<std::mutex> lk(peer->peers_mtx);
        peer_has_peers = !peer->virt_peers.empty() || !peer->phys_peers.empty();
    }

    const bool self_has_open_batch = this->op_batch && !this->op_batch->empty();
    const bool peer_has_open_batch = peer->op_batch && !peer->op_batch->empty();

    bool flush_self       = false;
    bool flush_peer       = false;
    bool flush_peer_peers = false;
    ggml_hexagon_plan_peer_dependency_flushes(
        self_has_open_batch || self_has_peers,
        peer_has_open_batch,
        peer_has_peers,
        flush_peer_batch,
        flush_self,
        flush_peer,
        flush_peer_peers);

    if (flush_self) {
        this->flush_async();
    }
    if (flush_peer) {
        peer->flush_async();
    } else if (flush_peer_peers) {
        peer->flush_peers();
    }
}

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
                          this->c_name(), ggml_hexagon_status_to_str(injected), (unsigned) injected);
            rsp.status = injected;
        }
    }

    if (rsp.status == HTP_STATUS_MOE_MISS) {
        this->moe_miss_pending  = true;
        this->moe_miss_node_idx = rsp.miss_node_idx;
    } else if (rsp.status > HTP_STATUS_OK) {
        GGML_LOG_ERROR("ggml-hex: %s dspcall : dsp-rsp %s\n", this->c_name(), ggml_hexagon_status_to_str(rsp.status));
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
                const uint64_t rsp_seq = this->batch_rsp_seq.load(std::memory_order_acquire);
                const uint64_t req_seq = this->batch_req_seq.load(std::memory_order_acquire);
                const uint64_t elapsed_ms = ggml_hexagon_rtt_now_ns() / 1000000ULL - wait_state.start_ms;
                const char * poll_mode = blocking ? (wait_state.escalated ? "blocking_after_spin" : "blocking") : "spin";
                char reason[256];
                std::snprintf(reason, sizeof(reason),
                    "flush_pending watchdog timeout rsp_seq=%" PRIu64 " req_seq=%" PRIu64
                    " pending_count=%" PRIu64 " elapsed_ms=%" PRIu64 " poll_mode=%s",
                    rsp_seq, req_seq, req_seq - std::min(rsp_seq, req_seq), elapsed_ms, poll_mode);
                this->mark_dsp_fatal(GGML_HEXAGON_AEE_EEXPIRED, reason);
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
                      this->c_name(), ggml_hexagon_status_to_str(prev_err));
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
    } else if (opt_opfusion && pending->opcode == HTP_OP_FLASH_ATTN_EXT) {
        op_batch->try_fuse_fa_qsa_gather(/*after_qsa_stats=*/false);
    } else if (opt_opfusion && pending->opcode == HTP_OP_CONCAT) {
        if (!op_batch->try_fuse_topk_concat()) {
            if (op_batch->try_fuse_fa_qsa_stats()) {
                op_batch->try_fuse_fa_qsa_gather(/*after_qsa_stats=*/true);
            }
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

bool ggml_hexagon_session::enqueue_cpy(const ggml_tensor * src, ggml_tensor * dst, const ggml_tensor * sync_tensor, uint32_t fence_seq) {
    if (this->has_error()) {
        return false;
    }
    htp_opnode cpy_node(sync_tensor ? HTP_OP_CPY_FENCE : HTP_OP_CPY);
    bool skip_empty = false;
    if (!htp_prepare_cpy_opnode(this, src, dst, sync_tensor, fence_seq, cpy_node, &skip_empty)) {
        return false;
    }
    if (skip_empty) {
        return true;
    }
    this->enqueue_op(cpy_node);
    return !this->has_error();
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
                sbuf->c_name(), (void *) sbuf->base(), sbuf->size(), fd);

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
        const bool unconfirmed = ggml_hexagon_quarantine_close_is_unconfirmed(
                this->valid_handle, close_err, direct_hap);
        if (unconfirmed) {
            uint64_t newly_blocks = 0;
            const uint64_t newly_bytes = ggml_hexagon_account_unconfirmed_quarantine_blocks(
                    ggml_hexagon_rpcmem_quarantine_global(), *this->quarantined_rpcmem, &newly_blocks);
            this->quarantined_rpcmem.release();
            GGML_LOG_ERROR("ggml-hex: %s leaked %zu quarantined rpcmem block(s) "
                    "(newly_accounted=%llu blocks, %llu bytes; total=%llu bytes; "
                    "close=0x%x, direct_hap_unconfirmed=%d)\n",
                    this->c_name(), n,
                    (unsigned long long) newly_blocks,
                    (unsigned long long) newly_bytes,
                    (unsigned long long) ggml_hexagon_get_quarantined_rpcmem_bytes(),
                    (unsigned) close_err, (int) direct_hap);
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

