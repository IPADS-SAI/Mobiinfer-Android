#include "common.h"
#include "common-runtime-config.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "sampling.h"
#include "../src/llama-ext.h"
#include "../tools/server/server-greedy-argmax.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, ...) do {                                           \
    if (cond) {                                                         \
        ++g_pass;                                                       \
    } else {                                                            \
        ++g_fail;                                                       \
        std::fprintf(stderr, "FAIL [line %d]: ", __LINE__);             \
        std::fprintf(stderr, __VA_ARGS__);                              \
        std::fprintf(stderr, "\n");                                     \
    }                                                                   \
} while (0)

struct ref_better {
    bool operator()(const llama_token_data & a, const llama_token_data & b) const noexcept {
        const bool na = std::isnan(a.logit);
        const bool nb = std::isnan(b.logit);
        if (na != nb) return !na;
        if (na) return a.id < b.id;
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    }
};

static std::vector<llama_token_data> ref_topk(
        const float                                * logits,
        int32_t                                      n_vocab,
        int32_t                                      k,
        const std::unordered_map<llama_token, int> * pen_counts,
        float                                        pen_repeat,
        float                                        pen_freq,
        float                                        pen_present) {
    std::vector<llama_token_data> cur((size_t) n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        float lg = logits[i];
        if (pen_counts) {
            auto it = pen_counts->find(i);
            if (it != pen_counts->end()) {
                if (lg <= 0.0f) {
                    lg *= pen_repeat;
                } else {
                    lg /= pen_repeat;
                }
                lg -= float(it->second) * pen_freq + float(it->second > 0) * pen_present;
            }
        }
        cur[(size_t) i] = { i, lg, 0.0f };
    }
    const size_t k_lim = (size_t) std::min<int32_t>(k, n_vocab);
    std::partial_sort(cur.begin(), cur.begin() + k_lim, cur.end(), ref_better{});
    cur.resize(k_lim);
    return cur;
}

static bool token_data_vec_eq(const std::vector<llama_token_data> & a, const std::vector<llama_token_data> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].id != b[i].id) return false;
        const bool na = std::isnan(a[i].logit);
        const bool nb = std::isnan(b[i].logit);
        if (na != nb) return false;
        if (!na && a[i].logit != b[i].logit) return false;
    }
    return true;
}

static void test_fast_topk_differential_and_edges() {
    std::printf("[1/5] common_sampler_fast_topk_f32 differential & edge-case tests...\n");

    std::mt19937 rng(20261217);
    std::normal_distribution<float> ndist(0.0f, 3.5f);

    // 1a. Vocab sizes (smaller than k, equal, unaligned tail, full 248,320) x k x penalties
    const int32_t vocabs[] = { 10, 40, 257, 4099, 248320 };
    const int32_t ks[]     = { 1, 20, 40, 128 };
    struct pen_cfg { const char * name; float rep; float freq; float pres; };
    const pen_cfg pens[] = {
        { "off",       1.00f,  0.00f,  0.00f },
        { "demote",    1.15f,  0.25f,  0.50f },
        { "heavy",     1.50f,  0.70f,  1.20f },
        { "boost",     0.80f, -0.20f, -0.50f },
    };

    std::vector<llama_token_data> got;
    for (int32_t V : vocabs) {
        std::vector<float> logits((size_t) V);
        for (float & x : logits) x = ndist(rng);

        // Include raw top tokens + arbitrary tokens + out-of-range sentinel IDs in penalty_counts
        std::unordered_map<llama_token, int> pen_map;
        const int n_pen = std::min<int>(64, V);
        for (int p = 0; p < n_pen; ++p) {
            pen_map[(llama_token) ((p * 997 + 3) % V)] = 1 + (p % 4);
        }
        pen_map[-1] = 2;
        pen_map[V]  = 1;

        for (int32_t K : ks) {
            for (const auto & pc : pens) {
                const bool use_pen = (pc.rep != 1.0f || pc.freq != 0.0f || pc.pres != 0.0f);
                const auto * pmap  = use_pen ? &pen_map : nullptr;
                common_sampler_fast_topk_f32(logits.data(), V, K, pmap, pc.rep, pc.freq, pc.pres, got);
                const auto ref = ref_topk(logits.data(), V, K, pmap, pc.rep, pc.freq, pc.pres);
                CHECK(token_data_vec_eq(got, ref),
                      "fast_topk mismatch V=%d K=%d pen=%s", V, K, pc.name);
            }
        }
    }

    // 1b. Adversarial: ALL raw top-K tokens heavily penalized so ranks K..2K-1 MUST win!
    {
        constexpr int32_t V = 4096;
        constexpr int32_t K = 40;
        std::vector<float> logits(V, -5.0f);
        std::unordered_map<llama_token, int> pen_map;
        for (int32_t i = 0; i < K; ++i) {
            logits[(size_t) (i * 17)] = 20.0f - 0.1f * i;
            pen_map[i * 17] = 5; // crushed to (20/2) - 5*4 - 5 = -15
        }
        for (int32_t i = 0; i < K; ++i) {
            logits[(size_t) (2000 + i * 3)] = 10.0f - 0.05f * i;
        }
        common_sampler_fast_topk_f32(logits.data(), V, K, &pen_map, 2.0f, 4.0f, 5.0f, got);
        const auto ref = ref_topk(logits.data(), V, K, &pen_map, 2.0f, 4.0f, 5.0f);
        CHECK(token_data_vec_eq(got, ref), "all raw top-K heavily penalized mismatch");
        CHECK(got[0].id == 2000 && got[K - 1].id == 2000 + (K - 1) * 3,
              "unpenalized second tier did not promote cleanly (got[0]=%d)", got[0].id);
    }

    // 1c. Exact ties, -0.0/+0.0, -inf, +inf, and NaNs (initial K, mid-array, all-NaN)
    {
        const float nan_v = std::numeric_limits<float>::quiet_NaN();
        const float inf_v = std::numeric_limits<float>::infinity();

        // Exact ties across adjacent and distant IDs
        std::vector<float> ties(1024, 1.25f);
        ties[5] = 2.0f; ties[500] = 2.0f; ties[999] = 2.0f;
        common_sampler_fast_topk_f32(ties.data(), 1024, 20, nullptr, 1.0f, 0.0f, 0.0f, got);
        auto ref = ref_topk(ties.data(), 1024, 20, nullptr, 1.0f, 0.0f, 0.0f);
        CHECK(token_data_vec_eq(got, ref), "exact ties mismatch");
        CHECK(got[0].id == 5 && got[1].id == 500 && got[2].id == 999 && got[3].id == 0,
              "tie-breaking must preserve ascending token id");

        // NaNs in first K + -inf + +inf + negative zero
        std::vector<float> nasty(256, -inf_v);
        for (int i = 0; i < 12; ++i) nasty[(size_t) i] = nan_v;
        nasty[13] = -0.0f;
        nasty[40] = +0.0f;
        nasty[77] = inf_v;
        nasty[150] = nan_v;
        nasty[200] = 3.5f;
        common_sampler_fast_topk_f32(nasty.data(), 256, 20, nullptr, 1.0f, 0.0f, 0.0f, got);
        ref = ref_topk(nasty.data(), 256, 20, nullptr, 1.0f, 0.0f, 0.0f);
        CHECK(token_data_vec_eq(got, ref), "NaN / +/-inf / -0.0 mismatch");
        CHECK(got[0].id == 77 && got[1].id == 200 && got[2].id == 13 && got[3].id == 40,
              "NaN/+inf/-0.0 ordering wrong");

        // All-NaN vocab (must not UB)
        std::vector<float> all_nan(64, nan_v);
        common_sampler_fast_topk_f32(all_nan.data(), 64, 16, nullptr, 1.0f, 0.0f, 0.0f, got);
        ref = ref_topk(all_nan.data(), 64, 16, nullptr, 1.0f, 0.0f, 0.0f);
        CHECK(token_data_vec_eq(got, ref), "all-NaN vocab mismatch");
    }

    std::printf("  PASS\n");
}

static void test_penalties_direct_index_clone_and_min_p() {
    std::printf("[2/5] llama_sampler_penalties (direct-index, fallback, clone) & min_p (in-place)...\n");

    constexpr int32_t V = 248320;
    std::mt19937 rng(777);
    std::normal_distribution<float> ndist(0.0f, 4.0f);

    std::vector<float> base_logits(V);
    for (float & x : base_logits) x = ndist(rng);

    auto * smpl = llama_sampler_init_penalties(/*last_n=*/64, /*repeat=*/1.2f, /*freq=*/0.3f, /*present=*/0.7f);
    std::unordered_map<llama_token, int> ref_counts;
    for (int t = 0; t < 80; ++t) {
        const llama_token tok = (t * 4001 + 19) % V;
        llama_sampler_accept(smpl, tok);
        // Mirror ring buffer of last 64
        if (t >= 16) {
            ref_counts[tok]++;
        }
    }

    // 2a. Identity-indexed full 248K array (hits O(|token_count|) direct path)
    std::vector<llama_token_data> cur_fast(V), cur_ref(V);
    for (int32_t i = 0; i < V; ++i) {
        cur_fast[(size_t) i] = { i, base_logits[(size_t) i], 0.0f };
        cur_ref [(size_t) i] = { i, base_logits[(size_t) i], 0.0f };
    }
    llama_token_data_array arr_fast = { cur_fast.data(), cur_fast.size(), -1, false };
    llama_sampler_apply(smpl, &arr_fast);

    for (auto & d : cur_ref) {
        auto it = ref_counts.find(d.id);
        if (it != ref_counts.end()) {
            d.logit = d.logit <= 0.0f ? d.logit * 1.2f : d.logit / 1.2f;
            d.logit -= float(it->second) * 0.3f + 0.7f;
        }
    }
    CHECK(token_data_vec_eq(cur_fast, cur_ref), "penalties direct-index 248K mismatch");

    // 2b. Permuted / filtered subset (must fall back atomically to linear scan with exact parity)
    std::vector<llama_token_data> sub_fast, sub_ref;
    for (int32_t i = 0; i < 120; ++i) {
        const llama_token id = (i * 4001 + 19) % V;
        sub_fast.push_back({ id, base_logits[(size_t) id], 0.0f });
        sub_ref .push_back({ id, base_logits[(size_t) id], 0.0f });
    }
    llama_token_data_array arr_sub = { sub_fast.data(), sub_fast.size(), -1, false };
    llama_sampler_apply(smpl, &arr_sub);
    for (auto & d : sub_ref) {
        auto it = ref_counts.find(d.id);
        if (it != ref_counts.end()) {
            d.logit = d.logit <= 0.0f ? d.logit * 1.2f : d.logit / 1.2f;
            d.logit -= float(it->second) * 0.3f + 0.7f;
        }
    }
    CHECK(token_data_vec_eq(sub_fast, sub_ref), "penalties non-identity fallback mismatch");

    // 2b-2. Large (>256) array with matching endpoints [0, size-1] but swapped interior element
    // (must detect mismatch during pre-check before mutating anything and fall back atomically)
    {
        constexpr int32_t M = 1024;
        std::vector<llama_token_data> big_fast(M), big_ref(M);
        for (int32_t i = 0; i < M; ++i) {
            big_fast[(size_t) i] = { i, base_logits[(size_t) i], 0.0f };
        }
        // Swap two interior tokens so endpoints still match 0 and M-1, while a penalized token
        // is displaced (or out-of-range penalized tokens exist in smpl->token_count).
        std::swap(big_fast[5], big_fast[19]);
        big_ref = big_fast;

        llama_token_data_array arr_big = { big_fast.data(), big_fast.size(), -1, false };
        llama_sampler_apply(smpl, &arr_big);
        for (auto & d : big_ref) {
            auto it = ref_counts.find(d.id);
            if (it != ref_counts.end()) {
                d.logit = d.logit <= 0.0f ? d.logit * 1.2f : d.logit / 1.2f;
                d.logit -= float(it->second) * 0.3f + 0.7f;
            }
        }
        CHECK(token_data_vec_eq(big_fast, big_ref), "penalties large non-identity atomic fallback mismatch");
    }

    // 2c. Clone must preserve token_count!
    auto * cloned = llama_sampler_clone(smpl);
    std::vector<llama_token_data> cur_clone(V);
    for (int32_t i = 0; i < V; ++i) {
        cur_clone[(size_t) i] = { i, base_logits[(size_t) i], 0.0f };
    }
    llama_token_data_array arr_clone = { cur_clone.data(), cur_clone.size(), -1, false };
    llama_sampler_apply(cloned, &arr_clone);
    CHECK(token_data_vec_eq(cur_clone, cur_ref), "llama_sampler_penalties_clone must preserve token_count");

    llama_sampler_free(cloned);
    llama_sampler_free(smpl);

    // 2d. min_p in-place compaction (both single-pass min_keep<=1 and fallback min_keep=10)
    {
        auto test_min_p = [&](float p, size_t min_keep, bool expect_sorted_fallback) {
            std::vector<llama_token_data> data(256);
            for (int i = 0; i < 256; ++i) {
                data[(size_t) i] = { i, (i == 100) ? 10.0f : (i == 200 ? 9.5f : -10.0f + 0.01f * i), 0.0f };
            }
            auto * mp = llama_sampler_init_min_p(p, min_keep);
            llama_token_data_array arr = { data.data(), data.size(), -1, false };
            llama_sampler_apply(mp, &arr);
            CHECK(arr.size >= std::max<size_t>(1, min_keep), "min_p size >= min_keep (got %zu)", arr.size);
            CHECK(arr.sorted == expect_sorted_fallback, "min_p sorted flag mismatch (p=%g min_keep=%zu)", p, min_keep);
            if (!expect_sorted_fallback) {
                CHECK(arr.size == 2 && arr.data[0].id == 100 && arr.data[1].id == 200,
                      "min_p unsorted in-place survivors mismatch (size=%zu)", arr.size);
            } else {
                CHECK(arr.size == min_keep && arr.data[0].id == 100 && arr.data[1].id == 200,
                      "min_p fallback sorted survivors mismatch (size=%zu)", arr.size);
            }
            llama_sampler_free(mp);
        };
        test_min_p(0.05f, 0, false);
        test_min_p(0.05f, 1, false);
        test_min_p(0.05f, 2, false);
        test_min_p(0.05f, 10, true); // only 2 tokens pass threshold < min_keep=10 -> sorted fallback!
    }

    std::printf("  PASS\n");
}

// Build a minimal valid in-memory GGUF llama model for end-to-end common_sampler_sample testing.
static std::unique_ptr<gguf_context, decltype(&gguf_free)> build_tiny_llama_gguf(uint32_t n_vocab) {
    gguf_context * g = gguf_init_empty();
    const uint32_t n_embd = 32;
    const uint32_t n_ff   = 64;
    const uint32_t n_head = 2;

    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_str(g, "general.name", "tiny-sampling-test");
    gguf_set_val_u32(g, "llama.context_length", 128);
    gguf_set_val_u32(g, "llama.embedding_length", n_embd);
    gguf_set_val_u32(g, "llama.block_count", 1);
    gguf_set_val_u32(g, "llama.feed_forward_length", n_ff);
    gguf_set_val_u32(g, "llama.attention.head_count", n_head);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", n_head);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(g, "llama.rope.dimension_count", n_embd / n_head);

    gguf_set_val_str(g, "tokenizer.ggml.model", "llama");
    gguf_set_val_u32(g, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(g, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(g, "tokenizer.ggml.unknown_token_id", 0);

    std::vector<std::string> tok_strs(n_vocab);
    std::vector<const char *> tok_ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> ttypes(n_vocab, 1);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        tok_strs[i] = "t" + std::to_string(i);
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    ttypes[0] = 2; ttypes[1] = 3; ttypes[2] = 3;
    gguf_set_arr_str (g, "tokenizer.ggml.tokens",     tok_ptrs.data(), n_vocab);
    gguf_set_arr_data(g, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(g, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   ttypes.data(), n_vocab);

    ggml_init_params gp = { ggml_tensor_overhead() * 32u, nullptr, true };
    ggml_context * tc = ggml_init(gp);
    auto add_1d = [&](const char * name, int64_t n0) {
        ggml_tensor * t = ggml_new_tensor_1d(tc, GGML_TYPE_F32, n0);
        ggml_set_name(t, name);
        gguf_add_tensor(g, t);
    };
    auto add_2d = [&](const char * name, int64_t n0, int64_t n1) {
        ggml_tensor * t = ggml_new_tensor_2d(tc, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name);
        gguf_add_tensor(g, t);
    };
    add_2d("token_embd.weight",          n_embd, n_vocab);
    add_1d("output_norm.weight",         n_embd);
    add_2d("output.weight",              n_embd, n_vocab);
    add_1d("blk.0.attn_norm.weight",     n_embd);
    add_2d("blk.0.attn_q.weight",        n_embd, n_embd);
    add_2d("blk.0.attn_k.weight",        n_embd, n_embd);
    add_2d("blk.0.attn_v.weight",        n_embd, n_embd);
    add_2d("blk.0.attn_output.weight",   n_embd, n_embd);
    add_1d("blk.0.ffn_norm.weight",      n_embd);
    add_2d("blk.0.ffn_gate.weight",      n_embd, n_ff);
    add_2d("blk.0.ffn_up.weight",        n_embd, n_ff);
    add_2d("blk.0.ffn_down.weight",      n_ff,   n_embd);
    ggml_free(tc);

    return { g, gguf_free };
}

static void fill_det_weights(ggml_tensor * cur, void * ud) {
    (void) ud;
    const char * name = cur->name;
    const size_t n = ggml_nelements(cur);
    std::vector<float> buf(n);
    const bool is_norm = std::strstr(name, "norm") != nullptr;
    uint32_t h = 2166136261u;
    for (const char * p = name; *p; ++p) h = (h ^ (uint8_t) *p) * 16777619u;
    for (size_t i = 0; i < n; ++i) {
        h = h * 1664525u + 1013904223u;
        const float u = ((float) (h >> 8) / 16777216.0f) * 2.0f - 1.0f;
        buf[i] = is_norm ? 1.0f : (u * 0.25f);
    }
    ggml_backend_tensor_set(cur, buf.data(), 0, n * sizeof(float));
}

static llama_model_ptr load_tiny_cpu_model(gguf_context * gguf, llama_model_set_tensor_data_t fill) {
    ggml_backend_dev_t devs[] = { ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices = devs;
    mp.progress_callback = [](float, void *) { return true; };
    return llama_model_ptr(llama_model_init_from_user(gguf, fill, nullptr, mp));
}

static void test_end_to_end_common_sampler_parity() {
    std::printf("[3/5] End-to-end common_sampler_sample fast_topk vs reference parity...\n");

    auto gguf = build_tiny_llama_gguf(256);
    auto model = load_tiny_cpu_model(gguf.get(), fill_det_weights);
    CHECK(model != nullptr, "init tiny model");
    if (!model) return;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 32;
    cp.n_threads = 1;
    cp.n_threads_batch = 1;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    CHECK(ctx != nullptr, "init tiny ctx");
    if (!ctx) return;

    auto run_case = [&](const char * label, float temp, int32_t top_k, float pen_rep, float pen_freq, float pen_pres) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);

        common_params_sampling p_fast;
        p_fast.seed            = 123456;
        p_fast.temp            = temp;
        p_fast.top_k           = top_k;
        p_fast.top_p           = 0.95f;
        p_fast.min_p           = 0.05f;
        p_fast.penalty_last_n  = 64;
        p_fast.penalty_repeat  = pen_rep;
        p_fast.penalty_freq    = pen_freq;
        p_fast.penalty_present = pen_pres;

        // Reference forces slow set_logits + full llama_sampler_chain path via n_probs=1
        // (same chain, same RNG seed, same order — only bypasses fast_topk!).
        common_params_sampling p_ref = p_fast;
        p_ref.n_probs = 1;

        common_sampler_ptr s_fast(common_sampler_init(model.get(), p_fast));
        common_sampler_ptr s_ref (common_sampler_init(model.get(), p_ref));

        llama_token tok = 1;
        llama_batch batch = llama_batch_init(1, 0, 1);
        for (int step = 0; step < 24; ++step) {
            batch.n_tokens     = 1;
            batch.token[0]     = tok;
            batch.pos[0]       = step;
            batch.n_seq_id[0]  = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0]    = 1;
            CHECK(llama_decode(ctx.get(), batch) == 0, "%s decode step %d", label, step);

            const llama_token id_fast = common_sampler_sample(s_fast.get(), ctx.get(), 0);
            const llama_token id_ref  = common_sampler_sample(s_ref.get(),  ctx.get(), 0);
            CHECK(id_fast == id_ref, "%s step=%d token mismatch fast=%d ref=%d", label, step, id_fast, id_ref);

            // Also verify clone at step 10 yields identical next token!
            if (step == 10) {
                common_sampler_ptr s_cl(common_sampler_clone(s_fast.get()));
                common_sampler_accept(s_cl.get(), id_fast, true);
                common_sampler_accept(s_fast.get(), id_fast, true);
                common_sampler_accept(s_ref.get(),  id_ref,  true);
                tok = id_fast;
                // Next step compare clone on same logits
                batch.token[0] = tok;
                batch.pos[0]   = ++step;
                CHECK(llama_decode(ctx.get(), batch) == 0, "%s clone decode step %d", label, step);
                const llama_token id_c  = common_sampler_sample(s_cl.get(),   ctx.get(), 0);
                const llama_token id_f2 = common_sampler_sample(s_fast.get(), ctx.get(), 0);
                const llama_token id_r2 = common_sampler_sample(s_ref.get(),  ctx.get(), 0);
                CHECK(id_c == id_f2 && id_f2 == id_r2,
                      "%s clone step=%d mismatch clone=%d fast=%d ref=%d", label, step, id_c, id_f2, id_r2);
                common_sampler_accept(s_fast.get(), id_f2, true);
                common_sampler_accept(s_ref.get(),  id_r2, true);
                tok = id_f2;
                continue;
            }

            common_sampler_accept(s_fast.get(), id_fast, true);
            common_sampler_accept(s_ref.get(),  id_ref,  true);
            tok = id_fast;
        }
        llama_batch_free(batch);
    };

    run_case("default-app-chat",     0.80f, 40, 1.00f, 0.00f, 0.00f);
    run_case("qwen-penalties-on",    0.60f, 20, 1.15f, 0.20f, 0.50f);
    run_case("boost-penalties",      0.70f, 20, 0.85f, 0.00f, 0.00f);
    run_case("greedy-with-penalty",  0.00f, 40, 1.20f, 0.30f, 0.60f);

    std::printf("  PASS\n");
}

// Two equal winning tokens in distinct HVX lanes. A negative input chooses 65 instead.
static void fill_argmax_weights(ggml_tensor * t, void *) {
    std::vector<float> data(ggml_nelements(t), 0.0f);
    // The virtual loader also creates optional tensors absent from GGUF metadata.
    // RoPE divides by the frequency factors, so their neutral value is one.
    if (std::strstr(t->name, "norm") || std::strstr(t->name, "rope_freqs") || std::strstr(t->name, "scale")) {
        std::fill(data.begin(), data.end(), 1.0f);
    } else if (std::strcmp(t->name, "token_embd.weight") == 0) {
        data[3 * t->ne[0]] =  1.0f;
        data[4 * t->ne[0]] = -1.0f;
    } else if (std::strcmp(t->name, "output.weight") == 0) {
        data[31 * t->ne[0]] = data[32 * t->ne[0]] = 1.0f;
        data[65 * t->ne[0]] = -1.0f;
    }
    ggml_backend_tensor_set(t, data.data(), 0, data.size() * sizeof(float));
}

static void test_argmax_real_context() {
    std::printf("[4/5] Greedy argmax eligibility, token parity and logits lifetime...\n");

    auto gguf = build_tiny_llama_gguf(256);
    auto model = load_tiny_cpu_model(gguf.get(), fill_argmax_weights);
    CHECK(model != nullptr, "create argmax model");
    if (!model) return;
    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = 32;
    cp.n_ubatch = 2; // one public decode covers four ubatches
    cp.n_threads = cp.n_threads_batch = 1;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    CHECK(ctx != nullptr, "create argmax context");
    if (!ctx) return;

    common_params_sampling p;
    p.seed = 42;
    p.temp = 0.0f;
    p.top_k = 40;
    p.penalty_last_n = 64;
    p.penalty_repeat = 1.0f;
    common_sampler_ptr greedy(common_sampler_init(model.get(), p));
    const bool expect_argmax = !common_runtime_config::q4_rs_rows_from_env();
    CHECK(greedy && common_sampler_is_greedy_argmax_eligible(greedy.get()) == expect_argmax,
          "greedy eligibility with RS probe=%d", !expect_argmax);
    if (!greedy) return;
    auto reject = [&](common_params_sampling other, const char * label) {
        common_sampler_ptr s(common_sampler_init(model.get(), other));
        CHECK(s && !common_sampler_is_greedy_argmax_eligible(s.get()), "%s must require logits", label);
    };
    auto other = p;
    other.temp = 0.7f;
    reject(other, "temperature");
    other = p;
    other.penalty_repeat = 1.1f;
    reject(other, "repeat penalty");
    other = p;
    other.grammar = common_grammar(COMMON_GRAMMAR_TYPE_USER, R"(root ::= "t17")");
    reject(other, "grammar");
    other = p;
    other.reasoning_budget_tokens = 2;
    other.reasoning_budget_start = { 7 };
    other.reasoning_budget_end = { 8 };
    other.reasoning_budget_forced = { 8 };
    reject(other, "reasoning budget");
    other = p;
    other.n_probs = 2;
    reject(other, "n_probs");
    other = p;
    other.logit_bias = { { 99, 1000.0f } };
    common_sampler_ptr biased(common_sampler_init(model.get(), other));
    CHECK(biased && !common_sampler_is_greedy_argmax_eligible(biased.get()), "bias must require logits");
    if (!biased) return;

    constexpr int rows = 8;
    llama_batch b = llama_batch_init(rows, 0, 1);
    auto decode = [&](llama_token token, bool enabled, common_sampler * s, int count, int pos = 0) {
        if (pos == 0) {
            llama_memory_clear(llama_get_memory(ctx.get()), true);
        }
        b.n_tokens = count;
        for (int i = 0; i < b.n_tokens; ++i) {
            b.token[i] = token;
            b.pos[i] = pos + i;
            b.n_seq_id[i] = 1;
            b.seq_id[i][0] = 0;
            b.logits[i] = 1;
        }
        const bool armed = server_batch_greedy_argmax_eligible(enabled, false, b,
            [&](llama_seq_id sid) { return sid == 0 && common_sampler_is_greedy_argmax_eligible(s); });
        llama_set_greedy_argmax(ctx.get(), armed);
        const int ret = llama_decode(ctx.get(), b);
        llama_set_greedy_argmax(ctx.get(), false);
        CHECK(ret == 0, "argmax decode token=%d enabled=%d", token, enabled);
        return ret == 0;
    };
    do {
        if (!decode(3, false, greedy.get(), rows)) break;
        const llama_token ref = common_sampler_sample(greedy.get(), ctx.get(), 0);
        const float * logits = llama_get_logits_ith(ctx.get(), 0);
        const bool tie_ok = logits && std::isfinite(logits[31]) && logits[31] == logits[32] &&
                            logits[31] > 0 && (ref == 31 || (!expect_argmax && ref == 32));
        CHECK(tie_ok, "fixture expected a top tie at 31/32, got token %d", ref);
        if (!tie_ok) break;
        if (!decode(4, false, greedy.get(), rows)) break;
        const llama_token prime = common_sampler_sample(greedy.get(), ctx.get(), 0);
        CHECK(prime == 65, "prime previous logits with token 65, got %d", prime);
        if (prime != 65) break;
        // Skip reading one backend result before growing the destination to eight rows.
        if (!decode(4, true, greedy.get(), 1)) break;
        if (!decode(3, true, greedy.get(), rows, 1)) break;
        for (int i = 0; i < b.n_tokens; ++i) {
            const llama_token sampled = llama_get_sampled_token_ith(ctx.get(), i);
            const llama_token id = common_sampler_sample(greedy.get(), ctx.get(), i);
            CHECK(sampled == (expect_argmax ? ref : LLAMA_TOKEN_NULL) && id == ref,
                  "greedy row %d backend=%d sampled=%d expected=%d", i, sampled, id, ref);
        }
        const float * row = llama_get_logits_ith(ctx.get(), 0);
        const float * all = llama_get_logits(ctx.get());
        CHECK(expect_argmax ? !row : (row && row[31] > row[65]), "wrong logits_ith after greedy decode");
        CHECK(expect_argmax ? !all : (all && all[31] > all[65]), "wrong get_logits after greedy decode");
        CHECK(llama_get_sampled_logits_count_ith(ctx.get(), -1) == (expect_argmax ? 0u : 256u),
              "wrong logit count after greedy decode");
        if (!decode(4, true, biased.get(), rows)) break;
        CHECK(llama_get_sampled_token_ith(ctx.get(), 0) == LLAMA_TOKEN_NULL, "argmax leaked into next decode");
        const float * restored = llama_get_logits_ith(ctx.get(), -1);
        CHECK(restored && restored[65] > restored[31], "raw logits missing after argmax");
        CHECK(common_sampler_sample(biased.get(), ctx.get(), 0) == 99, "real logit bias must run after greedy");
    } while (false);
    llama_batch_free(b);
}

static void bench_248k_spec_6_rows() {
    std::printf("[5/5] 248,320-vocab x 6 speculative verify rows benchmark...\n");

    constexpr int32_t V      = 248320;
    constexpr int32_t K      = 40;
    constexpr int32_t N_ROWS = 6;
    constexpr int     ITERS  = 30;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<float> logits((size_t) V * N_ROWS);
    for (float & x : logits) x = dist(rng);

    std::unordered_map<llama_token, int> pen_map;
    for (int i = 0; i < 64; ++i) pen_map[(llama_token) ((i * 3877 + 13) % V)] = 1 + (i % 3);

    std::vector<llama_token_data> cur(V), out;
    volatile float sink = 0.0f;

    // Baseline (penalties ON, old O(n_vocab) hash-map scan + full 248K struct fill + partial_sort)
    const auto tp0 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        for (int r = 0; r < N_ROWS; ++r) {
            const float * lg = logits.data() + (size_t) r * V;
            for (int32_t i = 0; i < V; ++i) {
                float v = lg[i];
                auto mit = pen_map.find(i);
                if (mit != pen_map.end()) {
                    v = v <= 0.0f ? v * 1.15f : v / 1.15f;
                    v -= float(mit->second) * 0.20f + 0.50f;
                }
                cur[(size_t) i] = { i, v, 0.0f };
            }
            std::partial_sort(cur.begin(), cur.begin() + K, cur.end(),
                [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; });
            sink += cur[0].logit;
        }
    }
    const auto tp1 = std::chrono::steady_clock::now();

    // Baseline: full 248K struct fill + partial_sort(K=40) (penalties OFF)
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        for (int r = 0; r < N_ROWS; ++r) {
            const float * lg = logits.data() + (size_t) r * V;
            for (int32_t i = 0; i < V; ++i) cur[(size_t) i] = { i, lg[i], 0.0f };
            std::partial_sort(cur.begin(), cur.begin() + K, cur.end(),
                [](const llama_token_data & a, const llama_token_data & b) { return a.logit > b.logit; });
            sink += cur[0].logit;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();

    // Fast path (penalties OFF)
    const auto t2 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        for (int r = 0; r < N_ROWS; ++r) {
            const float * lg = logits.data() + (size_t) r * V;
            common_sampler_fast_topk_f32(lg, V, K, nullptr, 1.0f, 0.0f, 0.0f, out);
            sink += out[0].logit;
        }
    }
    const auto t3 = std::chrono::steady_clock::now();

    // Fast path (penalties ON, 64 active tokens)
    const auto t4 = std::chrono::steady_clock::now();
    for (int it = 0; it < ITERS; ++it) {
        for (int r = 0; r < N_ROWS; ++r) {
            const float * lg = logits.data() + (size_t) r * V;
            common_sampler_fast_topk_f32(lg, V, K, &pen_map, 1.15f, 0.20f, 0.50f, out);
            sink += out[0].logit;
        }
    }
    const auto t5 = std::chrono::steady_clock::now();

    const double base_pen_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count() / ITERS;
    const double base_ms     = std::chrono::duration<double, std::milli>(t1 - t0).count() / ITERS;
    const double fast_ms     = std::chrono::duration<double, std::milli>(t3 - t2).count() / ITERS;
    const double pen_ms      = std::chrono::duration<double, std::milli>(t5 - t4).count() / ITERS;
    std::printf("  248K x 6 rows:\n"
                "    penalties OFF: baseline=%.2f ms/step -> fast_topk=%.2f ms/step (%.2fx)\n"
                "    penalties  64: baseline=%.2f ms/step -> fast_topk=%.2f ms/step (%.2fx)\n",
                base_ms, fast_ms, base_ms / fast_ms,
                base_pen_ms, pen_ms, base_pen_ms / pen_ms);
    (void) sink;
}

} // namespace

int main() {
    // The synthetic vocabulary intentionally omits normal tokenizer metadata.
    llama_log_set([](ggml_log_level level, const char * msg, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(msg, stderr);
    }, nullptr);
    llama_backend_init();

    test_fast_topk_differential_and_edges();
    test_penalties_direct_index_clone_and_min_p();
    test_end_to_end_common_sampler_parity();
    test_argmax_real_context();
    bench_248k_spec_6_rows();

    llama_backend_free();

    std::printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
