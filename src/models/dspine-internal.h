#pragma once

#include "models.h"

#include "llama-context.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__aarch64__) && !defined(__ARM_FEATURE_DOTPROD) && defined(__linux__) && (defined(__clang__) || defined(__GNUC__))
#define DSPINE_ARM64_DOTPROD_RUNTIME 1
#endif

#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(DSPINE_ARM64_DOTPROD_RUNTIME))
#if defined(DSPINE_ARM64_DOTPROD_RUNTIME)
#define DSPINE_ARM64_DOTPROD_ATTR __attribute__((target("+dotprod,+fp16")))
#else
#define DSPINE_ARM64_DOTPROD_ATTR
#endif
#endif

namespace llama_dspine_detail {

// Device, GDN, and target-memory helpers
bool dspine_same_htp_dev(const ggml_tensor * a, const ggml_tensor * b);
bool dspine_tensor_is_htp_dev(const ggml_tensor * t);
int32_t resolve_dspine_gdn_lid0(const std::vector<int32_t> & gdn_target_layers);
bool dspine_model_uses_gdn(const llama_model & model);
void dspine_resolve_target_memory(
        const llama_memory_i          * mem,
        const llama_kv_cache         *& out_kv,
        const llama_memory_recurrent *& out_recr,
        bool                          & out_has_hybrid_idx);

// Host table, row dequantization, and CPU/NEON kernels
bool dspine_host_table_readable(const ggml_tensor * t);
const float * dspine_dequant_row(const ggml_tensor * t, int32_t row_idx, std::vector<float> & scratch);
float dspine_sel_dot_f32(const float * a, const float * b, int32_t n);

#if defined(__aarch64__) && (defined(__ARM_FEATURE_DOTPROD) || defined(DSPINE_ARM64_DOTPROD_RUNTIME))
#if defined(DSPINE_ARM64_DOTPROD_RUNTIME)
bool dspine_arm64_has_dotprod();
#else
inline bool dspine_arm64_has_dotprod() {
    return true;
}
#endif

DSPINE_ARM64_DOTPROD_ATTR
void dspine_mt_matvec_q8_0_q8_0_neon(
        float         * dst,
        const uint8_t * w_base,
        size_t          w_nb1,
        const uint8_t * x_q8,
        int32_t         n_in,
        int32_t         n_out,
        const float   * bias);
#endif

// Persistent micro-pool guard shared by Block-Mean Sparse Selector and MiniTail Walk
inline void dspine_mt_cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#endif
}

struct dspine_mt_walk_guard {
    llama_dspine_step_state::mt_pool_state * pool = nullptr;
    int32_t n_threads = 1;

    dspine_mt_walk_guard(llama_dspine_step_state & st, int32_t want_threads) {
        n_threads = std::min<int32_t>(8, std::max<int32_t>(1, want_threads));
        if (n_threads <= 1) {
            return;
        }
        const int32_t want_workers = n_threads - 1;
        if (!st.mt_pool) {
            st.mt_pool = std::make_unique<llama_dspine_step_state::mt_pool_state>();
        }
        pool = st.mt_pool.get();
        if (pool->n_workers < want_workers) {
            const uint64_t init_gen = pool->gen.load(std::memory_order_acquire);
            for (int32_t wid = pool->n_workers; wid < want_workers; ++wid) {
                try {
                    pool->workers.emplace_back([p = pool, init_gen]() {
                        uint64_t seen_gen = init_gen;
                        for (;;) {
                            {
                                std::unique_lock<std::mutex> lock(p->mtx);
                                p->cv.wait(lock, [&]() {
                                    return p->stop.load(std::memory_order_acquire) ||
                                           p->in_walk.load(std::memory_order_acquire);
                                });
                                if (p->stop.load(std::memory_order_acquire)) {
                                    return;
                                }
                            }
                            while (p->in_walk.load(std::memory_order_acquire) &&
                                   !p->stop.load(std::memory_order_acquire)) {
                                const uint64_t cur_gen = p->gen.load(std::memory_order_acquire);
                                if (cur_gen != seen_gen) {
                                    seen_gen = cur_gen;
                                    // Non-blocking gate entry: only participate if the task is still open.
                                    // Prevents any convoy if this worker woke late or was preempted.
                                    uint32_t s = p->gate_state.load(std::memory_order_acquire);
                                    bool entered = false;
                                    while (s & 1u) {
                                        if (p->gate_state.compare_exchange_weak(
                                                s, s + 2u, std::memory_order_acq_rel, std::memory_order_acquire)) {
                                            entered = true;
                                            break;
                                        }
                                    }
                                    if (entered) {
                                        try {
                                            const int32_t n     = p->n_items;
                                            const int32_t chunk = p->chunk_rows;
                                            if (p->task_fn != nullptr) {
                                                for (;;) {
                                                    const int32_t r0 = p->next_row.fetch_add(chunk, std::memory_order_relaxed);
                                                    if (r0 >= n) {
                                                        break;
                                                    }
                                                    p->task_fn(p->task_ctx, r0, std::min<int32_t>(r0 + chunk, n));
                                                }
                                            }
                                        } catch (...) {
                                        }
                                        p->gate_state.fetch_sub(2u, std::memory_order_release);
                                    }
                                } else {
                                    dspine_mt_cpu_relax();
                                }
                            }
                        }
                    });
                    pool->n_workers = wid + 1;
                } catch (...) {
                    break;
                }
            }
        }
        {
            std::lock_guard<std::mutex> lock(pool->mtx);
            pool->in_walk.store(true, std::memory_order_release);
        }
        pool->cv.notify_all();
    }

    template <typename Fn>
    void parallel_items(int32_t n_items, int32_t min_items, int32_t chunk, Fn && fn) const {
        if (pool == nullptr || pool->n_workers <= 0 || n_items < min_items) {
            fn(0, n_items);
            return;
        }
        using FnVal = typename std::remove_reference<Fn>::type;
        struct ctx_t {
            FnVal * fn;
        } ctx{ &fn };
        auto tramp = [](void * p, int32_t r0, int32_t r1) {
            (*static_cast<ctx_t *>(p)->fn)(r0, r1);
        };
        const int32_t step = std::max<int32_t>(1, chunk);

        pool->task_fn    = tramp;
        pool->task_ctx   = &ctx;
        pool->n_items    = n_items;
        pool->chunk_rows = step;
        pool->next_row.store(0, std::memory_order_relaxed);
        pool->gate_state.store(1u, std::memory_order_release);
        pool->gen.fetch_add(1, std::memory_order_release);

        struct gate_close_guard {
            llama_dspine_step_state::mt_pool_state * p;
            ~gate_close_guard() {
                p->gate_state.fetch_and(~1u, std::memory_order_acq_rel);
                while ((p->gate_state.load(std::memory_order_acquire) >> 1) != 0) {
                    dspine_mt_cpu_relax();
                }
                p->task_fn  = nullptr;
                p->task_ctx = nullptr;
            }
        } close_guard{ pool };

        for (;;) {
            const int32_t r0 = pool->next_row.fetch_add(step, std::memory_order_relaxed);
            if (r0 >= n_items) {
                break;
            }
            fn(r0, std::min<int32_t>(r0 + step, n_items));
        }
    }

    template <typename Fn>
    void parallel_rows(int32_t n_rows, Fn && fn) const {
        const int32_t chunk = (n_rows >= 1024) ? 64 : 32;
        parallel_items(n_rows, 64, chunk, std::forward<Fn>(fn));
    }

    ~dspine_mt_walk_guard() {
        if (pool != nullptr) {
            std::lock_guard<std::mutex> lock(pool->mtx);
            pool->in_walk.store(false, std::memory_order_release);
        }
    }
};


// Block-Mean Key Proxy sparse KV cell selector (LLAMA_DSPINE_FALLBACK_MODE=2/3)
bool dspine_select_block_mean_kv_cells(
        const llama_model          & model_dft,
        const llama_model          * model_tgt,
        const llama_kv_cache       * tgt_kv,
        llama_dspine_step_state    & st,
        int32_t                      slot_idx,
        int32_t                      tgt_lid,
        llama_seq_id                 seq_id,
        int32_t                      kv_stream_off,
        int32_t                      anc_pos,
        const float                * aux_prev,
        bool                         valid_prev,
        const std::vector<int32_t> & cells_in,
        int32_t                      k_sel,
        int32_t                      env_fallback_wloc,
        int32_t                      n_threads,
        std::vector<int32_t>       & out_cells);

// Quest (K_min, K_max) + FWHT rotated-domain sparse KV cell selector (LLAMA_DSPINE_FALLBACK_MODE=4/5)
bool dspine_select_quest_kv_cells(
        const llama_model          & model_dft,
        const llama_model          * model_tgt,
        const llama_kv_cache       * tgt_kv,
        llama_dspine_step_state    & st,
        int32_t                      slot_idx,
        int32_t                      tgt_lid,
        llama_seq_id                 seq_id,
        int32_t                      kv_stream_off,
        int32_t                      anc_pos,
        const float                * aux_prev,
        bool                         valid_prev,
        const std::vector<int32_t> & cells_in,
        int32_t                      k_sel,
        int32_t                      env_fallback_wloc,
        int32_t                      n_threads,
        std::vector<int32_t>       & out_cells);

// MarkovR256 shortlist selector & MiniTail-GRU walk
bool dspine_run_selector_walk(
        const llama_model       & model,
        llama_dspine_step_state & st,
        int32_t                   n_prop,
        int32_t                   n_walk,
        int32_t                   top_k,
        int32_t                   rank,
        const int32_t           * shortlist,
        int64_t                   n_shortlist,
        int32_t                   anc_tok,
        int32_t                 * out_tokens,
        float                   * out_probs,
        const int32_t           * cand_data  = nullptr,
        const float             * unary_data = nullptr,
        const float             * gate_data  = nullptr);

bool dspine_run_minitail_walk(
        const llama_model       & model,
        const llama_model       * model_tgt,
        llama_dspine_step_state & st,
        int32_t                   n_threads,
        int32_t                   n_prop,
        int32_t                   n_walk,
        int32_t                   top_k,
        int32_t                   markov_rank,
        const int32_t           * shortlist,
        int64_t                   n_shortlist,
        int32_t                   anc_tok,
        int32_t                 * out_tokens,
        float                   * out_probs,
        const int32_t           * cand_data         = nullptr,
        const float             * unary_data        = nullptr,
        const float             * h_raw_data        = nullptr,
        const float             * gate_data         = nullptr,
        const float             * anc_embd_host_opt = nullptr);

// Graph input carrier for one DSpine2 draft step (single sequence, B = num_proposals = 7)
class llm_graph_input_dspine : public llm_graph_input_i {
public:
    llm_graph_input_dspine(
            const llama_dspine_step_state * state,
            int64_t n_layer,
            int64_t n_embd,
            int64_t n_prop,
            int64_t qsa_n_kv,
            int64_t qsp_nh,
            int64_t tail_nh,
            bool    use_ext_clsm,
            bool    has_gdn_state,
            bool    use_host_embd,
            bool    valid_prev_graph,
            int32_t qsa_rot_k_n,
            int32_t qsa_rot_v_n,
            uint64_t tgt_kv_gen,
            uint64_t tgt_recr_gen,
            uint32_t tgt_kv_alloc,
            uint32_t tgt_kv_n_stream)
        : state(state),
          n_layer(n_layer),
          n_embd(n_embd),
          n_prop(n_prop),
          qsa_n_kv(qsa_n_kv),
          qsp_nh(qsp_nh),
          tail_nh(tail_nh),
          use_ext_clsm(use_ext_clsm),
          has_gdn_state(has_gdn_state),
          use_host_embd(use_host_embd),
          valid_prev_graph(valid_prev_graph),
          qsa_rot_k_n(qsa_rot_k_n),
          qsa_rot_v_n(qsa_rot_v_n),
          tgt_kv_gen(tgt_kv_gen),
          tgt_recr_gen(tgt_recr_gen),
          tgt_kv_alloc(tgt_kv_alloc),
          tgt_kv_n_stream(tgt_kv_n_stream) {}

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    const llama_dspine_step_state * state;
    const int64_t n_layer;
    const int64_t n_embd;
    const int64_t n_prop;
    const int64_t qsa_n_kv;
    const int64_t qsp_nh;
    const int64_t tail_nh;
    const bool    use_ext_clsm;
    const bool    has_gdn_state;
    const bool    use_host_embd;
    const bool    valid_prev_graph;
    const int32_t  qsa_rot_k_n;
    const int32_t  qsa_rot_v_n;
    const uint64_t tgt_kv_gen;
    const uint64_t tgt_recr_gen;
    const uint32_t tgt_kv_alloc;
    const uint32_t tgt_kv_n_stream;

    ggml_tensor * t_anc_tok    = nullptr; // I32 [1] (when !use_host_embd)
    ggml_tensor * t_raw_e_a    = nullptr; // F32 [n_embd, 1] (when use_host_embd)
    ggml_tensor * t_anc_rms    = nullptr; // F32 [1] (host-computed RMS when use_host_embd)
    ggml_tensor * t_pos        = nullptr; // I32 [n_prop]
    ggml_tensor * t_valid_prev = nullptr; // F32 [1] (when !valid_prev_graph)
    ggml_tensor * t_taps6      = nullptr; // F32 [n_embd, 6] combined [aux_prev(5), h_prev(1)]
    ggml_tensor * t_res_ctx_5  = nullptr; // F32 [n_embd, n_layer] host-computed taps6_t @ softmax(layer_fusion_weights)
    ggml_tensor * t_h_prev     = nullptr; // F32 [n_embd, 1]
    ggml_tensor * t_aux_prev   = nullptr; // F32 [n_embd, 5]
    ggml_tensor * t_gdn_bnd    = nullptr; // F32 [n_embd, 6] combined [bnd_34(3), bnd_38(3)]
    ggml_tensor * t_qsa_mask     = nullptr; // F32 [qsa_n_kv + n_prop, n_prop]
    ggml_tensor * t_qsa_mask_f16 = nullptr; // F16 [qsa_n_kv + n_prop, n_prop] (for FLASH_ATTN_EXT)
    ggml_tensor * t_qsp_alibi  = nullptr; // F32 [n_prop, n_prop, qsp_nh]
    ggml_tensor * t_tail_alibi = nullptr; // F32 [n_prop, n_prop, tail_nh]

    std::array<ggml_tensor *, 5> t_qsa_cells = {}; // I32 [qsa_n_kv]
    std::array<ggml_tensor *, 5> t_qsa_k_ext = {}; // F32 [256, 2, qsa_n_kv]
    std::array<ggml_tensor *, 5> t_qsa_v_ext = {}; // F32 [256, 2, qsa_n_kv]
    std::array<ggml_tensor *, 2> t_gdn_s_ext = {}; // F32 [128, 128, 32, 1]
    ggml_tensor *                t_gdn_slot  = nullptr; // I32 [1] direct runtime slot for HTP GDN
    ggml_tensor *                t_gdn_rows  = nullptr; // I32 [64] chunked GDN state row indices (when n_rs > 1)

    // Persistent scratch buffers & mask cache (zero per-step heap allocations)
    int64_t                  last_mask_n_valid = -1;
    int64_t                  last_mask_n_tot   = -1;
    std::vector<int32_t>     buf_pos;
    std::vector<float>       buf_taps6;
    std::vector<float>       buf_res_ctx;
    std::vector<float>       buf_bnd;
    std::vector<float>       buf_mask;
    std::vector<ggml_fp16_t> buf_mask_f16;
    std::vector<int32_t>     buf_cells;
};

// Graph input carrier for batched multi-sequence DSpine2 draft step (N > 1 active sequences,
// each with B = num_proposals = 7 draft slots; packed as [*, B, N] / [*, B * N]).
class llm_graph_input_dspine_batch : public llm_graph_input_i {
public:
    llm_graph_input_dspine_batch(
            const llama_dspine_step_state * state,
            int64_t  n_seq,
            int64_t  n_layer,
            int64_t  n_embd,
            int64_t  n_prop,
            int64_t  qsa_n_kv,
            int64_t  qsp_nh,
            int64_t  tail_nh,
            bool     any_gdn_state,
            bool     all_gdn_graph,
            bool     gdn_from_snap,
            int32_t  gdn_snap_base,
            bool     use_host_embd,
            int32_t  qsa_rot_k_n,
            int32_t  qsa_rot_v_n,
            uint64_t tgt_kv_gen,
            uint64_t tgt_recr_gen,
            uint32_t tgt_kv_alloc,
            uint32_t tgt_kv_n_stream)
        : state(state),
          n_seq(n_seq),
          n_layer(n_layer),
          n_embd(n_embd),
          n_prop(n_prop),
          qsa_n_kv(qsa_n_kv),
          qsp_nh(qsp_nh),
          tail_nh(tail_nh),
          any_gdn_state(any_gdn_state),
          all_gdn_graph(all_gdn_graph),
          gdn_from_snap(gdn_from_snap),
          gdn_snap_base(gdn_snap_base),
          use_host_embd(use_host_embd),
          qsa_rot_k_n(qsa_rot_k_n),
          qsa_rot_v_n(qsa_rot_v_n),
          tgt_kv_gen(tgt_kv_gen),
          tgt_recr_gen(tgt_recr_gen),
          tgt_kv_alloc(tgt_kv_alloc),
          tgt_kv_n_stream(tgt_kv_n_stream) {}

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    const llama_dspine_step_state * state;
    const int64_t  n_seq;
    const int64_t  n_layer;
    const int64_t  n_embd;
    const int64_t  n_prop;
    const int64_t  qsa_n_kv;
    const int64_t  qsp_nh;
    const int64_t  tail_nh;
    const bool     any_gdn_state;
    const bool     all_gdn_graph;
    const bool     gdn_from_snap;
    const int32_t  gdn_snap_base;
    const bool     use_host_embd;
    const int32_t  qsa_rot_k_n;
    const int32_t  qsa_rot_v_n;
    const uint64_t tgt_kv_gen;
    const uint64_t tgt_recr_gen;
    const uint32_t tgt_kv_alloc;
    const uint32_t tgt_kv_n_stream;

    ggml_tensor * t_anc_tok      = nullptr; // I32 [n_seq]
    ggml_tensor * t_raw_e_a      = nullptr; // F32 [n_embd, n_seq]
    ggml_tensor * t_anc_rms      = nullptr; // F32 [1, 1, n_seq]
    ggml_tensor * t_pos          = nullptr; // I32 [n_prop * n_seq]
    ggml_tensor * t_valid_prev   = nullptr; // F32 [1, n_seq]
    ggml_tensor * t_taps6        = nullptr; // F32 [n_embd, 6, n_seq]
    ggml_tensor * t_res_ctx_5    = nullptr; // F32 [n_embd, n_layer, n_seq]
    ggml_tensor * t_gdn_bnd_0    = nullptr; // F32 [n_embd, 3, n_seq]
    ggml_tensor * t_gdn_bnd_1    = nullptr; // F32 [n_embd, 3, n_seq]
    ggml_tensor * t_qsa_mask     = nullptr; // F32 [qsa_n_kv + n_prop, n_prop, 1, n_seq]
    ggml_tensor * t_qsa_mask_f16 = nullptr; // F16 [qsa_n_kv + n_prop, n_prop, 1, n_seq]
    ggml_tensor * t_qsp_alibi    = nullptr; // F32 [n_prop, n_prop, qsp_nh]
    ggml_tensor * t_tail_alibi   = nullptr; // F32 [n_prop, n_prop, tail_nh]
    std::array<ggml_tensor *, 5> t_qsa_cells = {}; // I32 [qsa_n_kv * n_seq]
    ggml_tensor * t_gdn_rows     = nullptr; // I32 [64 * n_seq]
    ggml_tensor * t_has_gdn      = nullptr; // F32 [1, 1, 1, n_seq]

    std::vector<int32_t>     buf_anc_tok;
    std::vector<int32_t>     buf_pos;
    std::vector<float>       buf_vp;
    std::vector<float>       buf_taps6;
    std::vector<float>       buf_res_ctx;
    std::vector<float>       buf_bnd_0;
    std::vector<float>       buf_bnd_1;
    std::vector<float>       buf_mask;
    std::vector<ggml_fp16_t> buf_mask_f16;
    std::vector<int32_t>     buf_cells;
    std::vector<int32_t>     buf_gdn_rows;
    std::vector<float>       buf_has_gdn;
};

} // namespace llama_dspine_detail
