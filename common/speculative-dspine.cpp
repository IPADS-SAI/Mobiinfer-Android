#include "speculative-internal.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace {

constexpr int32_t k_dspine_qsa_sel_cap = 2048;

// Attention over prefix slots [0..n-1] is permutation-invariant;
// O(N) LSD radix sort restores ascending KV cache runs for 1D DMA coalescing.
void dspine_sort_qsa_slots(std::vector<int32_t> & vec, int32_t max_cell, int32_t (&radix_tmp)[k_dspine_qsa_sel_cap]) {
    const size_t n = vec.size();
    if (n <= 1) {
        return;
    }
    if (n > static_cast<size_t>(k_dspine_qsa_sel_cap)) {
        std::sort(vec.begin(), vec.end());
        return;
    }
    const uint32_t max_u = static_cast<uint32_t>(max_cell);
    const int n_passes = (max_u < 256u) ? 1 : (max_u < 65536u ? 2 : 3);
    int32_t * src_p = vec.data();
    int32_t * dst_p = radix_tmp;
    for (int pass = 0; pass < n_passes; ++pass) {
        uint32_t cnt[256] = {};
        const int shift = pass * 8;
        for (size_t i = 0; i < n; ++i) {
            cnt[(static_cast<uint32_t>(src_p[i]) >> shift) & 0xFFu]++;
        }
        uint32_t sum = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t c = cnt[b];
            cnt[b] = sum;
            sum += c;
        }
        for (size_t i = 0; i < n; ++i) {
            const int32_t v = src_p[i];
            dst_p[cnt[(static_cast<uint32_t>(v) >> shift) & 0xFFu]++] = v;
        }
        std::swap(src_p, dst_p);
    }
    if (src_p != vec.data()) {
        std::memcpy(vec.data(), src_p, n * sizeof(int32_t));
    }
}

// ===========================================================================
// DSpine2 speculative implementation (zero-KV CLSM + QSP-Bridge + CausalTail)
// ===========================================================================
struct common_speculative_impl_draft_dspine : public common_speculative_impl {
    common_params_speculative_draft params;

    int32_t n_embd        = 0;
    int32_t n_tgt_expert  = 0;
    int32_t num_proposals = 7;
    std::vector<uint32_t> aux_cap_lids; // target capture layers (target_layer_ids[i] + 1)
    std::vector<uint32_t> qsa_lids = { 23, 27, 31, 35, 39 }; // dynamic per-layer QSA target map (3L/4L/5L)
    uint32_t gdn_lid_0 = 34;
    uint32_t gdn_lid_1 = 38;
    bool     has_gdn   = false;
    bool     use_qsa_topk_tap = true;

    struct seq_state {
        bool valid_prev = false;
        std::vector<float> h_prev;     // [n_embd]
        std::vector<float> aux_prev;   // [5 * n_embd]
        std::vector<float> gdn_bnd_34; // [3 * n_embd]
        std::vector<float> gdn_bnd_38; // [3 * n_embd]
        int32_t gdn_bnd_valid[3] = { 0, 0, 0 };
        int32_t qsa_n_kv = -1;
        std::array<std::vector<int32_t>, 5> qsa_sel_slots;
        std::vector<uint32_t> qsa_seen_stamp;
        uint32_t qsa_seen_gen = 0;
        llama_pos last_pos = -1;
    };

    bool tgt_configured = false;

    std::vector<seq_state> seq_states;

    // MoE I/O-aware online adaptive speculative depth controller (default ON for MoE, matching draft-dflash)
    common_speculative_adaptive_config    adapt_cfg;
    common_speculative_io_adaptive_config io_adapt_cfg;
    common_speculative_io_tracker         io;

    // Per-step selector confidence cutoff (hit-rate-gated in AUTO mode)
    common_speculative_dspine_conf_config                  conf_cfg;
    common_speculative_dspine_conf_stats                   conf_stats;
    std::vector<common_speculative_dspine_conf_gate_state> conf_gate_state;

    // Zero-cost prompt N-gram pre-matcher (LLAMA_SPEC_NGRAM_PREMATCH, default OFF)
    common_speculative_ngram_config                        ngram_cfg;
    std::vector<common_speculative_ngram_state>            ngram_state;
    std::vector<uint8_t>                                   ngram_last_step;

    common_speculative_impl_draft_dspine(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_DSPINE, n_seq)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;
        if (!ctx_dft || !ctx_tgt) {
            throw std::invalid_argument("draft-dspine requires both target and draft contexts");
        }

        const auto * model_dft = llama_get_model(ctx_dft);
        const auto * model_tgt = llama_get_model(ctx_tgt);
        if (!llama_model_is_dspine(model_dft)) {
            throw std::invalid_argument("draft-dspine requires a DSpine2 GGUF draft model");
        }

        n_embd = llama_model_n_embd(model_tgt);
        if (llama_model_n_embd(model_dft) != n_embd) {
            throw std::invalid_argument("draft-dspine embedding dimension mismatch with target model");
        }
        n_tgt_expert = llama_model_n_expert(model_tgt);
        const uint32_t n_tgt_layer = (uint32_t) llama_model_n_layer(model_tgt);

        num_proposals = llama_model_dspine_num_proposals(model_dft);
        const int32_t pre_rs_n_max = common_speculative_dspine_resolve_n_max(
                this->params.n_max, this->params.n_max_explicit, num_proposals, /*tgt_n_rs=*/ 0);
        const uint32_t tgt_n_rs = llama_n_rs_seq(ctx_tgt);
        this->params.n_max = common_speculative_dspine_resolve_n_max(
                this->params.n_max, this->params.n_max_explicit, num_proposals, tgt_n_rs);
        if (tgt_n_rs > 0 && pre_rs_n_max > this->params.n_max) {
            LOG_WRN("%s: clamping draft-dspine n_max from %d to target n_rs_seq=%u to avoid rollback overflow\n",
                    __func__, pre_rs_n_max, tgt_n_rs);
        }

        // Read GGUF target capture layers (already 1-based shifted, default [20,24,28,32,36])
        const uint32_t n_aux_lids = llama_model_target_layer_ids_n(model_dft);
        const int32_t * aux_lids_ptr = llama_model_target_layer_ids(model_dft);
        if (aux_lids_ptr && n_aux_lids == 5) {
            for (uint32_t i = 0; i < 5; ++i) {
                if (aux_lids_ptr[i] < 0 || (uint32_t) aux_lids_ptr[i] >= n_tgt_layer) {
                    throw std::invalid_argument("draft-dspine target_layer_id out of range for target model");
                }
                aux_cap_lids.push_back((uint32_t) aux_lids_ptr[i]);
            }
        } else {
            const std::array<uint32_t, 5> fallback_lids = { 20, 24, 28, 32, 36 };
            for (uint32_t lid : fallback_lids) {
                if (lid >= n_tgt_layer) {
                    throw std::invalid_argument("draft-dspine fallback target_layer_id out of range for target model");
                }
                aux_cap_lids.push_back(lid);
            }
        }

        uint32_t n_gdn = 0;
        const int32_t * gdn_lids = llama_model_dspine_gdn_target_layers(model_dft, &n_gdn);
        if (gdn_lids && n_gdn > 0) {
            std::vector<int32_t> uniq;
            for (uint32_t i = 0; i < n_gdn; ++i) {
                if (gdn_lids[i] >= 0 && std::find(uniq.begin(), uniq.end(), gdn_lids[i]) == uniq.end()) {
                    uniq.push_back(gdn_lids[i]);
                }
            }
            if (!uniq.empty()) {
                has_gdn   = true;
                gdn_lid_0 = (uint32_t) uniq[0];
                gdn_lid_1 = (uint32_t) (uniq.size() >= 2 ? uniq[1] : uniq[0]);
            }
        }
        if (has_gdn && (gdn_lid_0 >= n_tgt_layer || gdn_lid_1 >= n_tgt_layer)) {
            throw std::invalid_argument("draft-dspine gdn_target_layer out of range for target model");
        }

        uint32_t n_qsa = 0;
        const int32_t * qsa_tgt = llama_model_dspine_qsa_target_layers(model_dft, &n_qsa);
        if (qsa_tgt && n_qsa >= 1 && n_qsa <= 5) {
            qsa_lids.clear();
            qsa_lids.reserve(n_qsa);
            for (uint32_t i = 0; i < n_qsa; ++i) {
                if (qsa_tgt[i] < 0 || (uint32_t) qsa_tgt[i] >= n_tgt_layer) {
                    throw std::invalid_argument("draft-dspine qsa_target_layer out of range for target model");
                }
                qsa_lids.push_back((uint32_t) qsa_tgt[i]);
            }
        } else if (qsa_tgt && n_qsa > 5) {
            throw std::invalid_argument("draft-dspine supports at most 5 QSA draft layers");
        } else {
            for (uint32_t lid : qsa_lids) {
                if (lid >= n_tgt_layer) {
                    throw std::invalid_argument("draft-dspine fallback qsa_target_layer out of range for target model");
                }
            }
        }

        use_qsa_topk_tap = common_runtime_config::parse_bool_env(
                common_runtime_config::raw_env("LLAMA_DSPINE_QSA_TOPK_TAP"), true);

        // Configure target post-HC layer-input capture on aux_cap_lids U {gdn_lid_0, gdn_lid_1},
        // masked post-HC embeddings (output rows only, never forcing output_all on prefill chunks),
        // and sparse QSA indexer top-k capture on qsa_lids.
        // DSpine2 is zero-KV and only reads the last <= max(3, n_max+1) rows of each single-sequence batch,
        // so capping captured rows to tail_cap avoids reserving ~45 MiB HTP0 compute + ~28 MiB HTP0-HOST output ION.
        const uint32_t tail_cap = (n_seq == 1)
                ? (uint32_t) std::max<int32_t>(8, this->params.n_max + 2)
                : 0u;
        llama_set_embeddings_masked(ctx_tgt, true);
        llama_set_embeddings_layer_inp_post_hc(ctx_tgt, true);
        llama_set_embeddings_layer_inp_tail_rows(ctx_tgt, tail_cap);
        for (uint32_t lid : aux_cap_lids) {
            llama_set_embeddings_layer_inp(ctx_tgt, lid, true);
        }
        if (has_gdn) {
            llama_set_embeddings_layer_inp(ctx_tgt, gdn_lid_0, true);
            llama_set_embeddings_layer_inp(ctx_tgt, gdn_lid_1, true);
        }
        if (use_qsa_topk_tap) {
            for (uint32_t lid : qsa_lids) {
                llama_set_qsa_topk_capture(ctx_tgt, lid, true);
            }
        }
        tgt_configured = true;
        llama_sched_reserve(ctx_tgt);

        // Eagerly stage persistent device-resident token_embd mirror and QSP-Bridge core tables
        // at init so Draft Call #1 incurs zero one-time materialization latency.
        llama_dspine_warmup(ctx_dft);

        seq_states.resize(n_seq);
        for (auto & st : seq_states) {
            st.h_prev.assign((size_t) n_embd, 0.0f);
            st.aux_prev.assign((size_t) 5 * n_embd, 0.0f);
            st.gdn_bnd_34.assign((size_t) 3 * n_embd, 0.0f);
            st.gdn_bnd_38.assign((size_t) 3 * n_embd, 0.0f);
        }

        // Configure MoE I/O-aware adaptive depth controller (default ON matching draft-dflash;
        // LLAMA_DSPINE_IO_ADAPTIVE overrides LLAMA_SPEC_IO_ADAPTIVE when explicitly set).
        adapt_cfg.enabled     = false;
        adapt_cfg.n_max_cap   = std::max<int32_t>(1, this->params.n_max);
        adapt_cfg.n_base      = adapt_cfg.n_max_cap;
        adapt_cfg.n_min_adapt = std::min<int32_t>(3, adapt_cfg.n_base);
        adapt_cfg.p_min_base  = this->params.p_min;

        io_adapt_cfg = common_speculative_resolve_io_adaptive_config();
        // CLSM-DFlash / DFlashSpine 0-KV draft forward pass reads live target QSA KV + GDN state
        // (~5-7 ms vs ~55-65 ms base, ~9-11%). Use 0.11f as initial/fallback fraction (while
        // live interactive steps calibrate continuously from measured t_draft_ms) so deterministic
        // runs and >=4K contexts do not falsely collapse to k=1 or k=0 blackouts.
        io_adapt_cfg.draft_overhead_frac = 0.11f;
        if (!io_adapt_cfg.depth_mode_explicit) {
            if (const char * env_io = common_runtime_config::raw_env("LLAMA_DSPINE_IO_ADAPTIVE");
                env_io != nullptr && *env_io != '\0') {
                io_adapt_cfg.enabled = common_runtime_config::parse_bool_env(env_io, io_adapt_cfg.enabled);
            }
        }
        if (this->params.n_max < 1) {
            io_adapt_cfg.enabled = false;
        }
        io.init(n_seq, n_tgt_expert);

        conf_cfg = common_speculative_dspine_conf_apply_env(common_speculative_dspine_conf_config{});
        conf_gate_state.resize(n_seq);
        for (auto & gs : conf_gate_state) {
            gs.reset();
        }

        // Configure zero-cost prompt N-gram pre-matcher (default OFF).
        ngram_cfg = common_speculative_resolve_ngram_prematch_config();
        if (this->params.n_max < 1) {
            ngram_cfg.enabled = false;
        }
        ngram_state.resize(n_seq);
        ngram_last_step.assign(n_seq, 0);

        LOG_INF("%s: adding speculative implementation 'draft-dspine'\n", __func__);
        LOG_INF("%s: - n_layer=%zu, num_proposals=%d, n_max=%d, selector=%s, gdn=%s [%d, %d]\n",
                __func__, qsa_lids.size(), num_proposals, this->params.n_max,
                llama_model_dspine_has_selector(model_dft) ? "on" : "off",
                has_gdn ? "on" : "off",
                has_gdn ? (int) gdn_lid_0 : -1,
                has_gdn ? (int) gdn_lid_1 : -1);
        common_speculative_log_io_adaptive_init(__func__, ctx_tgt, io_adapt_cfg);
        common_speculative_log_ngram_init(__func__, ngram_cfg);
        float hit_gate_en = 0.0f;
        float hit_gate_dis = 0.0f;
        conf_cfg.effective_hit_gate_thresholds(hit_gate_en, hit_gate_dis);
        LOG_INF("%s: - conf-cutoff spec: mode=%s, p_min_tok=%.2f, p_min_cum=%.2f, min_keep=%d, bypass_p_geo=%.2f, hit_gate=[<=%.2f on, >=%.2f off, min_upd=%u, low_res<%.2f]\n",
                __func__, common_speculative_dspine_conf_mode_name(conf_cfg.mode),
                (double) conf_cfg.p_min_tok, (double) conf_cfg.p_min_cum,
                conf_cfg.min_keep, (double) conf_cfg.bypass_p_geo,
                (double) hit_gate_en, (double) hit_gate_dis,
                conf_cfg.effective_hit_gate_min_updates(),
                (double) conf_cfg.effective_low_residency_ratio());
    }

    ~common_speculative_impl_draft_dspine() override {
        if (!tgt_configured || !this->params.ctx_tgt) {
            return;
        }
        auto * ctx_tgt = this->params.ctx_tgt;
        llama_set_embeddings_masked(ctx_tgt, false);
        llama_set_embeddings_layer_inp_post_hc(ctx_tgt, false);
        llama_set_embeddings_layer_inp_tail_rows(ctx_tgt, 0);
        for (uint32_t lid : aux_cap_lids) {
            llama_set_embeddings_layer_inp(ctx_tgt, lid, false);
        }
        if (has_gdn) {
            llama_set_embeddings_layer_inp(ctx_tgt, gdn_lid_0, false);
            llama_set_embeddings_layer_inp(ctx_tgt, gdn_lid_1, false);
        }
        if (use_qsa_topk_tap) {
            for (uint32_t lid : qsa_lids) {
                llama_set_qsa_topk_capture(ctx_tgt, lid, false);
            }
        }
    }

    bool need_embd() const override { return false; }
    bool can_defer_process() const override { return true; }

    void reset_seq(llama_seq_id seq_id) {
        if (seq_id < 0 || (size_t) seq_id >= seq_states.size()) {
            return;
        }
        auto & st = seq_states[seq_id];
        st.valid_prev = false;
        st.last_pos   = -1;
        std::fill(st.h_prev.begin(), st.h_prev.end(), 0.0f);
        std::fill(st.aux_prev.begin(), st.aux_prev.end(), 0.0f);
        std::fill(st.gdn_bnd_34.begin(), st.gdn_bnd_34.end(), 0.0f);
        std::fill(st.gdn_bnd_38.begin(), st.gdn_bnd_38.end(), 0.0f);
        st.gdn_bnd_valid[0] = st.gdn_bnd_valid[1] = st.gdn_bnd_valid[2] = 0;
        st.qsa_n_kv = -1;
        for (auto & slots : st.qsa_sel_slots) {
            slots.clear();
        }
    }

    void reset_io_adapt_seq(llama_seq_id seq_id) {
        if (seq_id < 0 || (size_t) seq_id >= io.state.size()) {
            return;
        }
        io.reset_seq((size_t) seq_id);
        if ((size_t) seq_id < conf_gate_state.size()) {
            conf_gate_state[seq_id].reset();
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || (size_t) seq_id >= seq_states.size()) {
            return;
        }
        // Always reset per-request IO-adaptive controller so previous prompts' EMA/n_kv never leak.
        reset_io_adapt_seq(seq_id);
        ngram_last_step[seq_id] = 0;
        if (ngram_cfg.enabled) {
            ngram_state[seq_id].reset(ngram_cfg, prompt);
        }

        if (prompt.empty()) {
            // Explicit reset signal from server SLOT_RESTORE / SLOT_ERASE.
            reset_seq(seq_id);
            return;
        }

        // Preserve prompt-captured target state when process_rows() already populated
        // the exact prompt tail (matches draft_dflash / draft_mtp lifecycle).
        const auto & st = seq_states[seq_id];
        if (st.valid_prev && st.last_pos == (llama_pos) prompt.size() - 1) {
            return;
        }
        reset_seq(seq_id);
    }

    bool process(const llama_batch & batch) override {
        return process_rows(batch, nullptr);
    }

    bool process_rows(const llama_batch & batch, const int32_t * src_rows) override {
        if (batch.n_tokens <= 0) {
            return true;
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        const size_t H = (size_t) n_embd;

        std::array<const float *, 5> aux_ptrs = {};
        for (int t = 0; t < 5; ++t) {
            aux_ptrs[t] = llama_get_embeddings_layer_inp(ctx_tgt, aux_cap_lids[t]);
            if (!aux_ptrs[t]) {
                return false;
            }
        }
        const float * gdn34_ptr = has_gdn ? llama_get_embeddings_layer_inp(ctx_tgt, gdn_lid_0) : nullptr;
        const float * gdn38_ptr = has_gdn ? llama_get_embeddings_layer_inp(ctx_tgt, gdn_lid_1) : nullptr;
        if (has_gdn && (!gdn34_ptr || !gdn38_ptr)) {
            return false;
        }

        const uint32_t row_off = llama_get_embeddings_layer_inp_row_offset(ctx_tgt);

        // Group batch row indices by seq_id
        std::map<llama_seq_id, std::vector<int32_t>> seq_rows;
        for (int32_t r = 0; r < batch.n_tokens; ++r) {
            const int32_t n_sid = batch.n_seq_id ? batch.n_seq_id[r] : 1;
            for (int32_t s = 0; s < n_sid; ++s) {
                const llama_seq_id sid = (batch.seq_id && batch.seq_id[r]) ? batch.seq_id[r][s] : 0;
                if (sid >= 0 && (size_t) sid < seq_states.size()) {
                    seq_rows[sid].push_back(r);
                }
            }
        }

        for (const auto & kv : seq_rows) {
            const llama_seq_id sid = kv.first;
            const auto & rows = kv.second;
            if (rows.empty()) {
                continue;
            }
            auto & st = seq_states[sid];

            // Detect fresh prompt start (pos == 0) or non-monotonic position jump
            // (.kvsnap restore, checkpoint rollback, or multi-turn prefix switch)
            // so the 3-token GDN boundary ring is never contaminated by stale states.
            if (batch.pos && common_speculative_dspine_should_reset_seq(
                    (int32_t) batch.pos[rows.front()], (int32_t) st.last_pos)) {
                reset_seq(sid);
            }

            // Update 3-token rolling GDN boundary rings from the last min(3, rows.size()) tokens (only when GDN is active)
            if (has_gdn) {
                const size_t n_push = std::min<size_t>(3, rows.size());
                if (n_push == 3) {
                    for (size_t k = 0; k < 3; ++k) {
                        const int32_t r = rows[rows.size() - 3 + k];
                        const int32_t sr = src_rows ? src_rows[r] : r;
                        if (sr < (int32_t) row_off) {
                            return false;
                        }
                        const size_t loc = (size_t) (sr - (int32_t) row_off);
                        std::memcpy(st.gdn_bnd_34.data() + k * H, gdn34_ptr + loc * H, H * sizeof(float));
                        std::memcpy(st.gdn_bnd_38.data() + k * H, gdn38_ptr + loc * H, H * sizeof(float));
                        st.gdn_bnd_valid[k] = 1;
                    }
                } else {
                    for (size_t k = 0; k < n_push; ++k) {
                        const int32_t r = rows[rows.size() - n_push + k];
                        const int32_t sr = src_rows ? src_rows[r] : r;
                        if (sr < (int32_t) row_off) {
                            return false;
                        }
                    }
                    const size_t keep = 3 - n_push;
                    std::memmove(st.gdn_bnd_34.data(), st.gdn_bnd_34.data() + n_push * H, keep * H * sizeof(float));
                    std::memmove(st.gdn_bnd_38.data(), st.gdn_bnd_38.data() + n_push * H, keep * H * sizeof(float));
                    for (size_t k = 0; k < keep; ++k) {
                        st.gdn_bnd_valid[k] = st.gdn_bnd_valid[k + n_push];
                    }
                    for (size_t k = 0; k < n_push; ++k) {
                        const int32_t r = rows[rows.size() - n_push + k];
                        const int32_t sr = src_rows ? src_rows[r] : r;
                        const size_t loc = (size_t) (sr - (int32_t) row_off);
                        std::memcpy(st.gdn_bnd_34.data() + (keep + k) * H, gdn34_ptr + loc * H, H * sizeof(float));
                        std::memcpy(st.gdn_bnd_38.data() + (keep + k) * H, gdn38_ptr + loc * H, H * sizeof(float));
                        st.gdn_bnd_valid[keep + k] = 1;
                    }
                }
            }

            // Capture last row's aux_prev[0..4] and h_prev (when logits/embeddings are enabled for that row)
            const int32_t last_r   = rows.back();
            const int32_t last_src = src_rows ? src_rows[last_r] : last_r;
            if (last_src < (int32_t) row_off) {
                return false;
            }
            const size_t last_loc = (size_t) (last_src - (int32_t) row_off);
            for (int t = 0; t < 5; ++t) {
                std::memcpy(st.aux_prev.data() + (size_t) t * H, aux_ptrs[t] + last_loc * H, H * sizeof(float));
            }
            const bool row_has_embd = (batch.logits == nullptr)
                    ? (last_r == batch.n_tokens - 1)
                    : (batch.logits[last_r] != 0);
            if (row_has_embd) {
                const float * embd_row = llama_get_embeddings_ith(ctx_tgt, last_src);
                if (embd_row) {
                    std::memcpy(st.h_prev.data(), embd_row, H * sizeof(float));
                    st.valid_prev = true;
                }

                // Capture exact target QSA indexer top-k cell indices when sparse QSA ran (L_c > 2048)
                st.qsa_n_kv = -1;
                if (use_qsa_topk_tap && !qsa_lids.empty()) {
                    const size_t n_qsa_layers = qsa_lids.size();
                    std::array<const int32_t *, 5> tk_ptrs = {};
                    std::array<uint32_t, 5>        tk_w    = {};
                    bool all_sparse = true;
                    for (size_t li = 0; li < n_qsa_layers; ++li) {
                        tk_ptrs[li] = llama_get_qsa_topk_ith(ctx_tgt, qsa_lids[li], last_src, &tk_w[li]);
                        if (!tk_ptrs[li] || tk_w[li] == 0) {
                            all_sparse = false;
                            break;
                        }
                    }
                    if (all_sparse) {
                        int32_t min_n = k_dspine_qsa_sel_cap;
                        std::array<int32_t, 5> layer_max_cell = {};
                        for (size_t li = 0; li < n_qsa_layers; ++li) {
                            auto & dst = st.qsa_sel_slots[li];
                            dst.clear();
                            dst.reserve(std::min<uint32_t>(tk_w[li], (uint32_t) k_dspine_qsa_sel_cap));
                            if (++st.qsa_seen_gen == 0) {
                                std::fill(st.qsa_seen_stamp.begin(), st.qsa_seen_stamp.end(), 0u);
                                st.qsa_seen_gen = 1;
                            }
                            const uint32_t gen = st.qsa_seen_gen;
                            const int32_t * tk_row = tk_ptrs[li];
                            const uint32_t w = tk_w[li];
                            int32_t max_cell = 0;
                            for (uint32_t k = 0; k < w && (int32_t) dst.size() < k_dspine_qsa_sel_cap; ++k) {
                                const int32_t cell = tk_row[k];
                                if (cell < 0 || cell >= (1 << 24)) {
                                    continue;
                                }
                                const size_t ucell = (size_t) cell;
                                if (ucell >= st.qsa_seen_stamp.size()) {
                                    st.qsa_seen_stamp.resize(ucell + 256u, 0u);
                                }
                                if (st.qsa_seen_stamp[ucell] != gen) {
                                    st.qsa_seen_stamp[ucell] = gen;
                                    dst.push_back(cell);
                                    if (cell > max_cell) {
                                        max_cell = cell;
                                    }
                                }
                            }
                            layer_max_cell[li] = max_cell;
                            min_n = std::min<int32_t>(min_n, (int32_t) dst.size());
                        }
                        if (min_n > 0) {
                            int32_t radix_tmp[k_dspine_qsa_sel_cap];
                            for (size_t li = 0; li < n_qsa_layers; ++li) {
                                auto & vec = st.qsa_sel_slots[li];
                                vec.resize((size_t) min_n);
                                dspine_sort_qsa_slots(vec, layer_max_cell[li], radix_tmp);
                            }
                            st.qsa_n_kv = min_n;
                        }
                    }
                }
            }
            if (batch.pos) {
                st.last_pos = batch.pos[last_r];
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        struct pending_slot {
            size_t                  sid      = 0;
            int32_t                 n_draft  = 0;
            bool                    use_io   = false;
            bool                    det_spec = false;
            llama_dspine_step_input inp      = {};
        };
        std::vector<pending_slot> pending;
        pending.reserve(dparams.size());

        for (size_t sid = 0; sid < dparams.size(); ++sid) {
            auto & dp = dparams[sid];
            if (sid < ngram_last_step.size()) {
                ngram_last_step[sid] = 0;
            }
            if (!dp.drafting || sid >= seq_states.size()) {
                if (sid < io.step_active.size()) {
                    io.step_active[sid]      = 0;
                    io.zero_step_active[sid] = 0;
                }
                continue;
            }
            dp.result->clear();
            const auto & st = seq_states[sid];

            llama_moe_io_telemetry io_snap{};
            const bool moe_io_available = llama_moe_get_io_telemetry(ctx_tgt, &io_snap);
            const bool use_io_adapt     = io_adapt_cfg.enabled && moe_io_available && n_seq == 1;
            const bool det_spec         = common_speculative_io_tracker::is_deterministic_active(
                    io_adapt_cfg, dp.deterministic);
            const float window_ratio    = (moe_io_available && n_tgt_expert > 0 && io_snap.window_width >= 0)
                    ? (float) io_snap.window_width / (float) n_tgt_expert
                    : -1.0f;

            if (use_io_adapt) {
                io.settle_zero_step(io_adapt_cfg, io_snap, sid, dp.deterministic,
                        std::max<int32_t>(0, (int32_t) dp.n_past));
                if (det_spec) {
                    conf_gate_state[sid].set_deterministic_residency(conf_cfg, window_ratio);
                } else if (io.state[sid].has_io_sample) {
                    const uint32_t n_upd = (uint32_t) std::min<uint64_t>(
                            io.state[sid].stats.n_updates,
                            (uint64_t) std::numeric_limits<uint32_t>::max());
                    conf_gate_state[sid].update_hit_rate(
                            conf_cfg, 1.0f - io.state[sid].miss_rate_ema, n_upd, window_ratio);
                }
            } else {
                io.step_active[sid]        = 0;
                io.zero_step_active[sid]   = 0;
                io.step_deterministic[sid] = 0;
                if (moe_io_available) {
                    if (det_spec) {
                        conf_gate_state[sid].set_deterministic_residency(conf_cfg, window_ratio);
                    } else {
                        conf_gate_state[sid].observe_telemetry_counters(
                                conf_cfg, io_snap.total_unique, io_snap.total_miss, window_ratio);
                    }
                } else {
                    conf_gate_state[sid].on_no_telemetry();
                }
            }

            int32_t n_draft = this->params.n_max > 0 ? this->params.n_max : num_proposals;
            if (dp.n_max > 0) {
                n_draft = std::min(n_draft, dp.n_max);
            }
            n_draft = std::min(n_draft, num_proposals);

            // Zero-cost prompt N-gram pre-matcher runs BEFORE llama_dspine_draft_step / _batch.
            if (ngram_cfg.enabled && dp.prompt != nullptr) {
                int32_t ngram_cap = n_draft;
                common_speculative_ngram_context ng_ctx{};
                ng_ctx.n_kv = std::max<int32_t>(
                        std::max<int32_t>(0, (int32_t) dp.n_past),
                        static_cast<int32_t>(dp.prompt->size()));
                io.populate_ngram_ctx(io_adapt_cfg, io_snap, moe_io_available, type,
                        sid, n_draft, ng_ctx, ngram_cap);
                if (ngram_cap > 0 &&
                    ngram_state[sid].try_draft(ngram_cfg, *dp.prompt, dp.id_last, ngram_cap, *dp.result, ng_ctx)) {
                    ngram_last_step[sid] = 1;
                    io.clear_step_for_ngram_hit(sid);
                    continue;
                }
            }

            if (use_io_adapt) {
                const int64_t now_us = det_spec ? 0 : ggml_time_us();
                int32_t caller_cap = 0;
                const common_speculative_step_plan plan = common_speculative_plan_step_io_adaptive(
                        adapt_cfg, io_adapt_cfg, io.state[sid],
                        n_draft, dp.p_min,
                        io_snap.window_width, io_snap.window_max_rows,
                        &caller_cap);
                io.step_start_us[sid]      = now_us;
                io.step_snap[sid]          = io_snap;
                io.step_caller_cap[sid]    = caller_cap;
                io.last_verified[sid]      = 0;
                io.step_draft_ms[sid]      = 0.0f;
                io.step_n_kv[sid]          = std::max<int32_t>(0, (int32_t) dp.n_past);
                io.step_deterministic[sid] = det_spec ? 1 : 0;
                n_draft                    = std::min(plan.n_max, num_proposals);
                io.step_k_planned[sid]     = n_draft;
                io.step_pruned_prob[sid]   = -1.0f;
                if (n_draft <= 0) {
                    io.step_active[sid]      = 0;
                    io.zero_step_active[sid] = 1;
                    continue;
                }
                io.step_active[sid] = 1;
            } else {
                // Multi-seq (--parallel >= 2) or non-io-adapt path: still enforce the hard
                // window_max_rows - 1 hardware clamp whenever MoE telemetry is active so
                // verify batches never drop to cold bank mode.
                if (io_adapt_cfg.enabled && moe_io_available && n_draft > 0) {
                    const int32_t clamped = common_speculative_io_adaptive_state::compute_win_cap(
                            io_adapt_cfg, n_draft, io_snap.window_width, io_snap.window_max_rows);
                    if (clamped < n_draft) {
                        ++io.state[sid].stats.n_win_clamps;
                    }
                    n_draft = clamped;
                }
                io.step_k_planned[sid]   = n_draft;
                io.step_pruned_prob[sid] = -1.0f;
                io.last_verified[sid]    = 0;
                if (n_draft <= 0) {
                    continue;
                }
            }

            pending_slot ps;
            ps.sid      = sid;
            ps.n_draft  = n_draft;
            ps.use_io   = use_io_adapt;
            ps.det_spec = det_spec;
            ps.inp.anc_tok    = dp.id_last;
            ps.inp.anc_pos    = dp.n_past;
            ps.inp.seq_id     = (llama_seq_id) sid;
            ps.inp.valid_prev = st.valid_prev;
            ps.inp.h_prev     = st.valid_prev ? st.h_prev.data() : nullptr;
            ps.inp.aux_prev   = st.valid_prev ? st.aux_prev.data() : nullptr;
            ps.inp.gdn_bnd_34 = st.gdn_bnd_34.data();
            ps.inp.gdn_bnd_38 = st.gdn_bnd_38.data();
            for (int k = 0; k < 3; ++k) {
                ps.inp.gdn_bnd_valid[k] = st.gdn_bnd_valid[k];
            }
            ps.inp.qsa_n_kv = st.qsa_n_kv;
            if (st.qsa_n_kv > 0) {
                for (size_t li = 0; li < qsa_lids.size(); ++li) {
                    ps.inp.qsa_sel_slots[li] = st.qsa_sel_slots[li].data();
                }
            }
            ps.inp.use_ext_clsm  = false;
            ps.inp.tail_steps    = -1; // default (or LLAMA_DSPINE_TAIL_STEPS env override)
            ps.inp.pass1_topk    = -1; // default (or LLAMA_DSPINE_TOPK_CAND env override)
            ps.inp.no_bridge     = false;
            ps.inp.capture_debug = false;
            pending.push_back(ps);
        }

        if (pending.empty()) {
            return;
        }

        auto apply_conf_and_store = [&](size_t sid, int32_t n_draft, const llama_token * toks, int32_t n_out, const float * valid_probs) {
            if (n_out <= 0) {
                return;
            }
            auto & dp = dparams[sid];
            const float obs_p_geo = (io.state[sid].acc_samples >= 3u)
                    ? io.state[sid].p_geo()
                    : -1.0f;
            const bool gate_bypassed = (conf_cfg.mode == COMMON_SPEC_DSPINE_CONF_MODE_AUTO) &&
                    !conf_gate_state[sid].should_apply(conf_cfg);
            const float coupled_row_cost = common_speculative_coupled_row_cost_ratio(
                    conf_cfg.row_cost_ratio, conf_cfg.row_cost_explicit,
                    io_adapt_cfg, io.state[sid], std::max<int32_t>(0, (int32_t) dp.n_past));
            const int32_t n_take = common_speculative_dspine_conf_truncate(
                    conf_cfg, valid_probs, n_out, n_draft, obs_p_geo, &conf_gate_state[sid],
                    coupled_row_cost);
            if (valid_probs != nullptr && n_take >= 0 && n_take < n_out) {
                const float p_cut = valid_probs[n_take];
                if (std::isfinite(p_cut)) {
                    io.step_pruned_prob[sid] = std::min(1.0f, std::max(0.0f, p_cut));
                }
            }
            conf_stats.record(n_out, n_take, gate_bypassed);
            if (n_take > 0) {
                dp.result->assign(toks, toks + n_take);
            }
        };

        // Fastpath: single active slot routes directly to llama_dspine_draft_step() (zero overhead for B == 1).
        if (pending.size() == 1) {
            const auto & ps = pending[0];
            std::vector<llama_token> buf((size_t) num_proposals);
            const bool measure_draft = ps.use_io && !ps.det_spec;
            const int64_t t_draft0 = measure_draft ? ggml_time_us() : 0;
            const int32_t n_out = llama_dspine_draft_step(ctx_dft, &ps.inp, buf.data(), ps.n_draft);
            if (measure_draft && t_draft0 > 0) {
                io.step_draft_ms[ps.sid] = std::max(0.0f, (float) (ggml_time_us() - t_draft0) / 1000.0f);
            }
            if (n_out > 0) {
                size_t n_probs = 0;
                const float * probs = llama_dspine_get_last_probs(ctx_dft, &n_probs);
                const float * valid_probs = (probs != nullptr && n_probs >= (size_t) n_out) ? probs : nullptr;
                apply_conf_and_store(ps.sid, ps.n_draft, buf.data(), n_out, valid_probs);
            }
            return;
        }

        // Batched multi-sequence path: execute all active slots in ONE batched ggml graph.
        const int32_t n_active = (int32_t) pending.size();
        std::vector<llama_dspine_step_input> inps((size_t) n_active);
        std::vector<llama_token>             tok_storage((size_t) n_active * (size_t) num_proposals);
        std::vector<float>                   prob_storage((size_t) n_active * (size_t) num_proposals, 1.0f);
        std::vector<llama_token *>           tok_ptrs((size_t) n_active);
        std::vector<float *>                 prob_ptrs((size_t) n_active);
        std::vector<int32_t>                 max_outs((size_t) n_active);
        std::vector<int32_t>                 out_counts((size_t) n_active, 0);

        for (int32_t i = 0; i < n_active; ++i) {
            inps[i]      = pending[i].inp;
            tok_ptrs[i]  = tok_storage.data()  + (size_t) i * (size_t) num_proposals;
            prob_ptrs[i] = prob_storage.data() + (size_t) i * (size_t) num_proposals;
            max_outs[i]  = pending[i].n_draft;
        }

        const int32_t rc = llama_dspine_draft_batch(
                ctx_dft, n_active, inps.data(), tok_ptrs.data(), max_outs.data(), out_counts.data(), prob_ptrs.data());
        if (rc == n_active) {
            for (int32_t i = 0; i < n_active; ++i) {
                apply_conf_and_store(pending[i].sid, pending[i].n_draft, tok_ptrs[i], out_counts[i], prob_ptrs[i]);
            }
        }
    }

    void set_verified(llama_seq_id seq_id, uint16_t n_verified) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_verified((int32_t) n_verified);
        } else {
            io.last_verified[seq_id] = (int32_t) n_verified;
        }
    }

    void draft_empty(llama_seq_id seq_id) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (ngram_last_step[seq_id]) {
            ngram_state[seq_id].on_verified(0);
            ngram_last_step[seq_id] = 0;
        }
        io.clear_step_on_empty((size_t) seq_id);
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (!is_other) {
            if (ngram_last_step[seq_id]) {
                ngram_state[seq_id].on_accept(ngram_cfg, (int32_t) n_accepted);
                ngram_last_step[seq_id] = 0;
            } else if (io_adapt_cfg.enabled && io.step_active[seq_id]) {
                io.observe_accept(io_adapt_cfg, params.ctx_tgt, (size_t) seq_id, (int32_t) n_accepted);
            } else if (io.last_verified[seq_id] > 0) {
                // Multi-seq (--parallel >= 2) or non-MoE path: keep lightweight per-seq p_geo EMA live
                // so conf-cutoff bypass_p_geo continues to work.
                io.state[seq_id].observe_acceptance_only(
                        io.last_verified[seq_id], (int32_t) n_accepted,
                        io.step_k_planned[seq_id], io.step_pruned_prob[seq_id]);
            }
            io.clear_step_after_accept((size_t) seq_id);
        }
    }

    void print_extra_stats() const override {
        if (conf_stats.n_calls > 0) {
            LOG_INF("statistics %16s: conf-cutoff calls=%" PRIu64 " trunc=%" PRIu64
                    " hit_bypass=%" PRIu64
                    " avg_k_in=%.2f avg_k_out=%.2f rows_saved=%.1f%%\n",
                    "draft-dspine",
                    conf_stats.n_calls, conf_stats.n_truncated,
                    conf_stats.n_hit_bypass,
                    conf_stats.avg_k_in(), conf_stats.avg_k_out(),
                    conf_stats.rows_saved_ratio() * 100.0);
        }
        io.print_stats("draft-dspine", io_adapt_cfg);
        common_speculative_print_ngram_stats("draft-dspine", ngram_cfg, ngram_state, /*include_neural_preempt=*/true);
    }
};

} // namespace

std::unique_ptr<common_speculative_impl> common_speculative_make_draft_dspine(
        const common_params_speculative & params, uint32_t n_seq) {
    return std::make_unique<common_speculative_impl_draft_dspine>(params, n_seq);
}
