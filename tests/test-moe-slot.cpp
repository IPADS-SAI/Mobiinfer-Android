// Host unit & integration tests for MoE Scheme A:
//   - Per-layer hot-expert history persistence (round-trip, atomic write,
//     blended exponential decay, malformed / dimension-mismatch rejection)
//   - Synchronous empty-slot pre-fill priority (static -> history -> sequential 0..E-1)
//     with zero duplicates and clean no-op when W == 0
//   - PIN=0 LRU/LRFU evictability (pre-filled slots evict cleanly when uncached
//     experts arrive, sequential fillers before hot history/static experts)
//   - End-to-end llama_moe_slot_runtime cold -> save -> warm-history round-trip

#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-graph.h"
#include "llama-moe-env.h"
#include "llama-moe-hot-cache.h"
#include "llama-moe-slot.h"
#include "llama-moe-slot-manager.h"
#include "moe-fixture-common.h"
#include "ggml-cpp.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace moe_fixture;

int g_failures = 0;

void check_cond(const char * expr, bool ok, int line) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(expr) check_cond(#expr, (bool) (expr), __LINE__)

void require(bool ok, const std::string & why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}

struct ScopedEnv {
    std::string key;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnv(const char * k, const char * val) : key(k) {
        if (const char * old = std::getenv(k)) {
            had_prev = true;
            prev_val = old;
        }
        set(val);
    }

    ~ScopedEnv() {
        if (had_prev) {
            set(prev_val.c_str());
        } else {
            unset();
        }
    }

    void set(const char * val) const {
#ifdef _WIN32
        _putenv_s(key.c_str(), val ? val : "");
#else
        if (val) {
            setenv(key.c_str(), val, 1);
        } else {
            unsetenv(key.c_str());
        }
#endif
    }

    void unset() const {
#ifdef _WIN32
        _putenv_s(key.c_str(), "");
#else
        unsetenv(key.c_str());
#endif
    }

    ScopedEnv(const ScopedEnv &) = delete;
    ScopedEnv & operator=(const ScopedEnv &) = delete;
};

// ── 1. Pure hot-cache file format, atomic write, blending, & validation ─────

void test_hot_cache_roundtrip_and_atomic_write() {
    TempDir tmp("moe-hot-rt");
    const std::string path = tmp.file("moe_hot_experts.v1.prewarm");

    const std::vector<std::vector<int32_t>> input = {
        { 19, 3, 7, 19, 0, 12 },   // duplicate 19 should be deduplicated
        {},                        // empty/inactive layer -> "-"
        { 31, 30, 29, 28, 27 },
    };
    size_t saved_bytes = 0;
    std::string err;
    CHECK(llama_moe::save_hot_cache_file(path, 3, 32, input, &saved_bytes, &err));
    CHECK(saved_bytes > 0);
    CHECK(err.empty());

    // Confirm atomic rename left zero .tmp.* artifacts behind.
    int tmp_leftovers = 0;
    for (const auto & entry : std::filesystem::directory_iterator(tmp.path)) {
        const std::string fname = entry.path().filename().string();
        if (fname.find(".tmp.") != std::string::npos) {
            ++tmp_leftovers;
        }
    }
    CHECK(tmp_leftovers == 0);

    // Check exact header format.
    {
        std::ifstream in(path);
        std::string first_line;
        CHECK((bool) std::getline(in, first_line));
        CHECK(first_line == "# mobiinfer-moe-hot v1 n_layer=3 n_expert=32");
    }

    // Reload and verify exact deduplicated round-trip.
    std::vector<std::vector<int32_t>> loaded;
    CHECK(llama_moe::load_hot_cache_file(path, 3, 32, loaded, err));
    CHECK(loaded.size() == 3);
    CHECK((loaded[0] == std::vector<int32_t>{ 19, 3, 7, 0, 12 }));
    CHECK(loaded[1].empty());
    CHECK((loaded[2] == std::vector<int32_t>{ 31, 30, 29, 28, 27 }));

    // Overwrite existing file atomically with updated order.
    const std::vector<std::vector<int32_t>> updated = {
        { 5, 4, 3 },
        { 1, 2 },
        { 9 },
    };
    CHECK(llama_moe::save_hot_cache_file(path, 3, 32, updated, &saved_bytes, &err));
    CHECK(llama_moe::load_hot_cache_file(path, 3, 32, loaded, err));
    CHECK((loaded[0] == std::vector<int32_t>{ 5, 4, 3 }));
    CHECK((loaded[1] == std::vector<int32_t>{ 1, 2 }));
    CHECK((loaded[2] == std::vector<int32_t>{ 9 }));
}

void test_hot_cache_blended_heat_decay() {
    // Long-term hot experts from previous session: 10 (rank 0), 11 (rank 1), 12 (rank 2).
    const std::vector<int32_t> prev = { 10, 11, 12, 13 };
    // Short turn hits expert 20 only 8 times -> must NOT wipe long-term #1 hot expert 10!
    std::vector<uint32_t> short_hits(32, 0);
    short_hits[20] = 8;
    const auto after_short = llama_moe::blend_hot_expert_order(prev, short_hits, 32);
    CHECK(!after_short.empty());
    CHECK(after_short[0] == 10);
    CHECK(std::find(after_short.begin(), after_short.end(), 20) != after_short.end());

    // Heavy new-domain turn hits expert 25 200 times -> rises cleanly to #1!
    std::vector<uint32_t> heavy_hits(32, 0);
    heavy_hits[25] = 200;
    heavy_hits[26] = 150;
    const auto after_heavy = llama_moe::blend_hot_expert_order(prev, heavy_hits, 32);
    CHECK(after_heavy.size() >= 6);
    CHECK(after_heavy[0] == 25);
    CHECK(after_heavy[1] == 26);
    CHECK(after_heavy[2] == 10);
}

void test_hot_cache_malformed_and_mismatch_rejection() {
    TempDir tmp("moe-hot-bad");
    std::vector<std::vector<int32_t>> out;
    std::string err;

    // 1. Missing file
    CHECK(!llama_moe::load_hot_cache_file(tmp.file("missing.prewarm"), 3, 32, out, err));
    CHECK(out.empty());

    // 2. Empty file
    const std::string empty_f = tmp.file("empty.prewarm");
    CHECK(write_text(empty_f, ""));
    CHECK(!llama_moe::load_hot_cache_file(empty_f, 3, 32, out, err));

    // 3. Invalid header
    const std::string bad_hdr = tmp.file("bad_hdr.prewarm");
    CHECK(write_text(bad_hdr, "# wrong header\n1 2 3\n4 5\n6\n"));
    CHECK(!llama_moe::load_hot_cache_file(bad_hdr, 3, 32, out, err));

    // 4. Dimension mismatch (n_layer)
    const std::string mismatch_l = tmp.file("mismatch_l.prewarm");
    CHECK(write_text(mismatch_l, "# mobiinfer-moe-hot v1 n_layer=4 n_expert=32\n1 2\n3 4\n5 6\n7 8\n"));
    CHECK(!llama_moe::load_hot_cache_file(mismatch_l, 3, 32, out, err));

    // 5. Dimension mismatch (n_expert)
    const std::string mismatch_e = tmp.file("mismatch_e.prewarm");
    CHECK(write_text(mismatch_e, "# mobiinfer-moe-hot v1 n_layer=3 n_expert=64\n1 2\n3 4\n5 6\n"));
    CHECK(!llama_moe::load_hot_cache_file(mismatch_e, 3, 32, out, err));

    // 6. Truncated (fewer layer lines than header)
    const std::string trunc_f = tmp.file("trunc.prewarm");
    CHECK(write_text(trunc_f, "# mobiinfer-moe-hot v1 n_layer=3 n_expert=32\n1 2\n3 4\n"));
    CHECK(!llama_moe::load_hot_cache_file(trunc_f, 3, 32, out, err));

    // 7. Out-of-range expert ID
    const std::string oor_f = tmp.file("oor.prewarm");
    CHECK(write_text(oor_f, "# mobiinfer-moe-hot v1 n_layer=3 n_expert=32\n1 99\n2\n3\n"));
    CHECK(!llama_moe::load_hot_cache_file(oor_f, 3, 32, out, err));

    // 8. Malformed non-numeric token
    const std::string junk_f = tmp.file("junk.prewarm");
    CHECK(write_text(junk_f, "# mobiinfer-moe-hot v1 n_layer=3 n_expert=32\n1 foo 2\n3\n4\n"));
    CHECK(!llama_moe::load_hot_cache_file(junk_f, 3, 32, out, err));

    // 9. Extra trailing layer line
    const std::string extra_f = tmp.file("extra.prewarm");
    CHECK(write_text(extra_f, "# mobiinfer-moe-hot v1 n_layer=3 n_expert=32\n1\n2\n3\n4\n"));
    CHECK(!llama_moe::load_hot_cache_file(extra_f, 3, 32, out, err));

    // 10. Oversized file (> 16 MiB cap) rejected before line scanning
    const std::string big_f = tmp.file("oversized.prewarm");
    CHECK(write_text(big_f, "# mobiinfer-moe-hot v1 n_layer=3 n_expert=32\n1\n2\n3\n"));
    std::error_code ec;
    std::filesystem::resize_file(big_f, llama_moe::kHotCacheMaxFileBytes + 1, ec);
    CHECK(!ec);
    CHECK(!llama_moe::load_hot_cache_file(big_f, 3, 32, out, err));
    CHECK(err.find("too large") != std::string::npos);
}

void test_prewarm_fill_plan_priority_and_dedup() {
    // Priority: static -> history -> sequential 0..n-1, skipping duplicates & already-resident.
    const std::vector<int32_t> static_ids  = { 7, 2, 7, 999, -1 };
    const std::vector<int32_t> history_ids = { 2, 5, 0, 5, 11 };
    std::vector<uint8_t> resident(16, 0);
    resident[1] = 1; // already resident -> must be skipped by sequential fill

    const auto plan = llama_moe::build_layer_prewarm_fill_plan(
            /*n_expert=*/16, /*target_slots=*/8, static_ids, history_ids, resident, /*fill_empty=*/true);
    CHECK(plan.items.size() == 8);
    CHECK(plan.from_static == 2);   // 7, 2
    CHECK(plan.from_history == 3);  // 5, 0, 11 (2 skipped as dup)
    CHECK(plan.from_seq == 3);      // 3, 4, 6 (0, 2, 5 taken; 1 already resident)

    std::vector<int32_t> got;
    std::set<int32_t> uniq;
    for (const auto & it : plan.items) {
        got.push_back(it.expert);
        uniq.insert(it.expert);
    }
    CHECK(uniq.size() == got.size()); // 0 duplicates!
    CHECK((got == std::vector<int32_t>{ 7, 2, 5, 0, 11, 3, 4, 6 }));

    // W == 0 -> clean no-op
    const auto noop = llama_moe::build_layer_prewarm_fill_plan(16, 0, static_ids, history_ids, resident, true);
    CHECK(noop.items.empty());
    CHECK(noop.from_static == 0 && noop.from_history == 0 && noop.from_seq == 0);
}

void test_env_knobs_and_prop_override() {
    using kv_map = std::unordered_map<std::string, std::string>;
    auto parse = [](const kv_map & env_map, const kv_map & prop_map = {}) {
        return llama_moe_env_config::from_lookup(
            [&](const char * k) -> const char * {
                auto it = env_map.find(k ? k : "");
                return it == env_map.end() ? nullptr : it->second.c_str();
            },
            [&](const char * p) -> std::string {
                auto it = prop_map.find(p ? p : "");
                return it == prop_map.end() ? std::string() : it->second;
            });
    };

    // Defaults
    const auto def_cfg = parse({});
    CHECK(!def_cfg.prewarm_fill_empty);
    CHECK(def_cfg.hot_cache_path.empty());

    // Env enabled + path set
    const auto on_cfg = parse({
        { "LLAMA_MOE_PREWARM_FILL_EMPTY", "1" },
        { "LLAMA_MOE_HOT_CACHE_PATH", "/tmp/test_hot.prewarm" },
    });
    CHECK(on_cfg.prewarm_fill_empty);
    CHECK(on_cfg.hot_cache_path == "/tmp/test_hot.prewarm");
    const std::string summary = on_cfg.format_summary();
    CHECK(summary.find("prewarm_fill_empty=1") != std::string::npos);
    CHECK(summary.find("hot_cache=set") != std::string::npos);

    // Disabled tokens for hot_cache_path
    for (const char * off : { "off", "OFF", "0", "false", "none" }) {
        const auto c = parse({ { "LLAMA_MOE_HOT_CACHE_PATH", off } });
        CHECK(c.hot_cache_path.empty());
    }

    // Android debug property overrides env
    const auto prop_off = parse(
        { { "LLAMA_MOE_PREWARM_FILL_EMPTY", "1" } },
        { { "debug.mobiinfer.prewarm_fill_empty", "0" } });
    CHECK(!prop_off.prewarm_fill_empty);

    const auto prop_on = parse(
        { { "LLAMA_MOE_PREWARM_FILL_EMPTY", "0" } },
        { { "debug.mobiinfer.prewarm_fill_empty", "1" } });
    CHECK(prop_on.prewarm_fill_empty);
}

// ── 2. Direct slot_manager PIN=0 LRU & LRFU eviction check ──────────────────

void test_slot_manager_prefill_evictable_lru_and_lrfu() {
    for (auto pol : { llama_moe::slot_manager::evict_policy::lru,
                      llama_moe::slot_manager::evict_policy::lrfu }) {
        std::mutex mtx;
        constexpr int32_t E = 32;
        constexpr int32_t W = 8;
        llama_moe::slot_manager mgr(mtx, E, W, W, /*unified=*/true, /*pf_limit=*/0,
                                    /*pf_probation=*/false, pol, 24);
        // Pre-fill 8 slots in priority order: [10, 11] (hot) + [0, 1, 2, 3, 4, 5] (seq).
        // Claim in forward order, complete in REVERSE order so seq filler 5 is LRU tail
        // and hot expert 10 is MRU head — all with PIN=0 (set_persistent never called).
        const std::vector<int32_t> plan = { 10, 11, 0, 1, 2, 3, 4, 5 };
        std::vector<llama_moe::slot_manager::ticket> tickets;
        for (int32_t e : plan) {
            auto r = mgr.acquire_free_no_evict(e, { 1, 0 }, llama_moe::slot_manager::origin::prewarm, false);
            CHECK(r.owner);
            tickets.push_back(r.request);
        }
        for (size_t ri = tickets.size(); ri > 0; --ri) {
            CHECK(mgr.complete(tickets[ri - 1]));
        }
        CHECK(mgr.pins() == 0);
        for (int32_t e : plan) {
            CHECK(mgr.resident_slot(e) >= 0);
            CHECK(!mgr.is_pinned(e));
        }

        // Now demand 4 uncached experts (20..23): sequential fillers (5, 4, 3, 2) must
        // be evicted FIRST while hot experts (10, 11) remain resident!
        mgr.begin_step(1);
        for (int32_t e = 20; e < 24; ++e) {
            auto r = mgr.acquire(e, { 2, 0 }, llama_moe::slot_manager::origin::demand, false);
            CHECK(r.owner);
            CHECK(r.victim.expert >= 0);
            CHECK(mgr.complete(r.request));
            mgr.touch(e, nullptr, 0);
        }
        CHECK(mgr.resident_slot(10) >= 0);
        CHECK(mgr.resident_slot(11) >= 0);
        CHECK(mgr.resident_slot(5) < 0);
        CHECK(mgr.resident_slot(4) < 0);
        CHECK(mgr.resident_slot(3) < 0);
        CHECK(mgr.resident_slot(2) < 0);
        for (int32_t e = 20; e < 24; ++e) {
            CHECK(mgr.resident_slot(e) >= 0);
        }
    }

    // Single-thread warm_from_prefill reverse-priority MRU touch parity (P1-4):
    // When was_warmed=false && allow_evict=true (e.g., cold sequential fill followed
    // by first prefill warm), already-resident prompt candidates (ji < 0) must still
    // be touched in reverse priority order so cands[0] lands at MRU head and survives
    // subsequent LRU eviction ahead of untouched sequential placeholders.
    {
        std::mutex mtx;
        constexpr int32_t E = 32;
        constexpr int32_t W = 6;
        llama_moe::slot_manager mgr(mtx, E, W, W, /*unified=*/true, /*pf_limit=*/0,
                                    /*pf_probation=*/false, llama_moe::slot_manager::evict_policy::lru, 0);
        // Simulate cold sequential pre-fill [0..5] (5 is LRU tail, 0 is MRU head).
        std::vector<llama_moe::slot_manager::ticket> init_t;
        for (int32_t e = 0; e < W; ++e) {
            auto r = mgr.acquire_free_no_evict(e, { 1, 0 }, llama_moe::slot_manager::origin::prewarm, true);
            CHECK(r.owner);
            init_t.push_back(r.request);
        }
        for (size_t ri = init_t.size(); ri > 0; --ri) {
            CHECK(mgr.complete(init_t[ri - 1]));
        }
        // Simulate warm_from_prefill(n_th=1, was_warmed=false, allow_evict=true) with
        // cands = [5 (already resident at LRU tail!), 20 (new), 21 (new)].
        const std::vector<int32_t> cands = { 5, 20, 21 };
        mgr.pin(5);
        auto r20 = mgr.acquire(20, { 2, 0 }, llama_moe::slot_manager::origin::prewarm, true);
        auto r21 = mgr.acquire(21, { 2, 0 }, llama_moe::slot_manager::origin::prewarm, true);
        CHECK(r20.owner && r21.owner);
        mgr.unpin(5);
        // Reverse-order single-thread completion + touch for already-resident cands[0]=5:
        CHECK(mgr.complete(r21.request));
        CHECK(mgr.complete(r20.request));
        (void) mgr.touch(5); // P1-4: updates MRU age even when was_warmed=false && allow_evict=true

        // Now demand 5 uncached experts (25..29): 5 (at MRU head!) MUST be the sole survivor!
        for (int32_t e = 25; e < 30; ++e) {
            auto r = mgr.acquire(e, { 3, 0 }, llama_moe::slot_manager::origin::demand, false);
            CHECK(r.owner);
            CHECK(mgr.complete(r.request));
        }
        CHECK(mgr.resident_slot(5) >= 0);
        CHECK(mgr.resident_slot(20) < 0);
        CHECK(mgr.resident_slot(21) < 0);
    }
}

// ── 3. End-to-end synthetic external MoE slot runtime tests ─────────────────

constexpr int D = 8, F = 8, E = 32, K = 4, V = 16, TRUNK = 3;

struct synthetic_moe : llama_model_base {
    explicit synthetic_moe(const llama_model_params & p) : llama_model_base(p) {
        arch = LLM_ARCH_QWEN35MOE;
    }

    void load_arch_hparams(llama_model_loader & loader) override {
        loader.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
        loader.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers);
        hparams.n_expert_groups = 4;
        hparams.n_group_used = 2;
    }

    void load_arch_tensors(llama_model_loader & loader) override {
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { D, V }, 0);
        output   = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { D, V }, 0);
        for (int i = 0; i < TRUNK; ++i) {
            auto & l = layers[i];
            l.ffn_gate_inp       = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), { D, hparams.n_expert }, 0);
            l.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", i), { D, 1 }, 0);
            l.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", i), { D, D }, 0);
        }
        load_routed_expert_tensors(loader, TRUNK, TRUNK, 0);
        auto & mtp = layers[TRUNK];
        mtp.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", TRUNK), { D, F, hparams.n_expert }, 0);
        mtp.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS, "weight", TRUNK), { D, F, hparams.n_expert }, 0);
        mtp.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", TRUNK), { F, D, hparams.n_expert }, 0);
    }

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override {
        return nullptr;
    }
};

std::string build_external_moe_fixture(const TempDir & tmp) {
    GgufBuilder b;
    LLM_KV kv(LLM_ARCH_QWEN35MOE);
    b.set_str("general.architecture", "qwen35moe");
    b.set_str("tokenizer.ggml.model", "no_vocab");
    auto set = [&](llm_kv key, int val) { b.set_u32(kv(key).c_str(), (uint32_t) val); };
    set(LLM_KV_VOCAB_SIZE, V);
    set(LLM_KV_CONTEXT_LENGTH, 64);
    set(LLM_KV_EMBEDDING_LENGTH, D);
    set(LLM_KV_BLOCK_COUNT, TRUNK + 1);
    set(LLM_KV_NEXTN_PREDICT_LAYERS, 1);
    set(LLM_KV_FEED_FORWARD_LENGTH, F * K);
    set(LLM_KV_ATTENTION_HEAD_COUNT, 1);
    set(LLM_KV_EXPERT_COUNT, E);
    set(LLM_KV_EXPERT_USED_COUNT, K);
    set(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, F);

    auto add = [&](std::string name, int a, int c) {
        require(b.add_f32(name.c_str(), { a, c }, gen_matrix(name, a, c)), name);
    };
    add("token_embd.weight", D, V);
    add("output.weight", D, V);

    nlohmann::json doc = {
        { "schema_version", 1 },
        { "experts_kind", "omni_moe_gguf" },
        { "layout", "layer_major_expert" },
        { "model", { { "arch", "qwen35moe" }, { "expert_count", E }, { "expert_used_count", K } } }
    };
    std::vector<int> order(E);
    std::iota(order.begin(), order.end(), 0);
    doc["expert_order"]["direction"] = "position_to_logical";

    for (int i = 0; i < TRUNK; ++i) {
        auto name = [i](const std::string & role) {
            return "blk." + std::to_string(i) + ".ffn_" + role + ".weight";
        };
        add(name("gate_inp"), D, E);
        add(name("gate_inp_shexp"), D, 1);
        add(name("up_shexp"), D, D);
        const auto gate = gen_matrix(name("gate_exps"), D, F, E);
        const auto up   = gen_matrix(name("up_exps"), D, F, E);
        const auto down = gen_matrix(name("down_exps"), F, D, E);
        const std::string shard = "expert" + std::to_string(i) + ".bin";
        const size_t stride = 3 * D * F;
        std::vector<float> data((size_t) E * stride);

        auto add_role = [&](const char * key, int a, int c, size_t offset, const std::vector<float> & w) {
            require(b.add_f32(name(key).c_str(), { a, c, E }, std::vector<float>(w.size(), -1.0f)), key);
            for (int e = 0; e < E; ++e) {
                std::copy_n(w.data() + (size_t) e * a * c, (size_t) a * c, data.data() + (size_t) e * stride + offset);
            }
            doc["entries"].push_back({
                { "layer", i },
                { "tensor_family", "ffn_" + std::string(key) },
                { "tensor_name", name(key) },
                { "quant_type", "F32" },
                { "shape", { a, c, E } },
                { "exact_byte_length", E * a * c * 4 },
                { "bytes_per_expert", a * c * 4 },
                { "repacked_file", shard },
                { "repacked_offset", offset * 4 },
                { "expert_stride", stride * 4 },
            });
        };
        add_role("gate_exps", D, F, 0, gate);
        add_role("up_exps", D, F, D * F, up);
        add_role("down_exps", F, D, 2 * D * F, down);
        doc["expert_order"]["orders"][std::to_string(i)] = order;
        require(write_file(tmp.file(shard.c_str()), data.data(), data.size() * sizeof(float)), shard);
    }

    for (const auto * role : { "gate_exps", "up_exps", "down_exps" }) {
        const std::string name = "blk." + std::to_string(TRUNK) + ".ffn_" + role + ".weight";
        const bool down = role[0] == 'd';
        require(b.add_f32(name.c_str(), { down ? F : D, down ? D : F, E },
                std::vector<float>((size_t) (D * F) * E, 0.25f)), name);
    }

    require(write_text(tmp.file("manifest.json"), doc.dump()), "manifest");
    const std::string gguf_path = tmp.file("fixture.gguf");
    require(b.write(gguf_path), "GGUF");
    return gguf_path;
}

std::unique_ptr<synthetic_moe> load_fixture_model(const std::string & gguf_path, const std::string & experts_dir) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_mmap = false;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.moe_experts_path = experts_dir.c_str();
    mp.moe_slot_bank = E;

    auto m = std::make_unique<synthetic_moe>(mp);
    std::vector<std::string> splits;
    llama_model_loader ml(nullptr, nullptr, nullptr, gguf_path, splits, nullptr, false, false, false, false, nullptr, nullptr);
    m->load_hparams(ml);
    m->load_vocab(ml);
    m->load_stats(ml);
    require(m->load_tensors(ml), "fixture load_tensors failed");
    return m;
}

void run_decode_step(llama_moe_slot_runtime & rt, int32_t token_id, const std::vector<std::vector<int32_t>> & layer_experts) {
    ggml_context_ptr gctx(ggml_init({ 65536, nullptr, true }));
    auto * ids    = ggml_new_tensor_2d(gctx.get(), GGML_TYPE_I32, K, 1);
    auto * mapped = ggml_dup_tensor(gctx.get(), ids);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(gctx.get(), ggml_backend_cpu_buffer_type()));
    require(buf != nullptr, "step tensor buffer");

    rt.begin_ubatch(&token_id, &token_id, 1);
    for (int il = 0; il < TRUNK; ++il) {
        auto * dst_e = static_cast<int32_t *>(ids->data);
        for (int j = 0; j < K; ++j) {
            dst_e[j] = layer_experts[(size_t) il][(size_t) j];
        }
        rt.process(il, ids, mapped, /*deferred=*/false);
        const auto * out_s = static_cast<const int32_t *>(mapped->data);
        for (int j = 0; j < K; ++j) {
            CHECK(out_s[j] >= 0);
        }
    }
    llama_moe::step_runtime_state st{};
    rt.capture_step_state(st);
    rt.finish_graph_step(1, true, st);
}

void test_runtime_prewarm_fill_priority_eviction_and_history_roundtrip() {
    TempDir tmp("moe-slot-rt");
    const std::string gguf_path = build_external_moe_fixture(tmp);
    const std::string static_path = tmp.file("static.prewarm");
    const std::string hist_path   = tmp.file("hot_history.v1.prewarm");

    // Static prewarm: 2 experts per layer; history: 4 experts per layer (with overlap!).
    // Remaining slots up to W=12 must be filled sequentially from 0..31 skipping duplicates.
    CHECK(write_text(static_path, "18 19\n18 19\n18 19\n"));
    CHECK(llama_moe::save_hot_cache_file(hist_path, TRUNK + 1, E, {
        { 19, 24, 25, 26, 27 },   // 19 overlaps static -> 4 unique history IDs: 24,25,26,27
        { 24, 25, 26, 27 },
        { 24, 25, 26, 27 },
        {},
    }));

    for (bool expert_ready : { false, true }) {
        ScopedEnv e_dw("LLAMA_MOE_DECODE_WINDOW", "12");
        ScopedEnv e_dyn("LLAMA_MOE_DYNAMIC_WINDOW", "1");
        ScopedEnv e_pr("LLAMA_MOE_PHASE_REUSE", "0");
        ScopedEnv e_cp("LLAMA_MOE_CHUNK_PAGING", "0");
        ScopedEnv e_od("LLAMA_MOE_O_DIRECT", "0");
        ScopedEnv e_rd("LLAMA_MOE_EXPERT_READY", expert_ready ? "1" : "0");
        ScopedEnv e_la("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
        ScopedEnv e_pw("LLAMA_MOE_PREWARM", static_path.c_str());
        ScopedEnv e_pp("LLAMA_MOE_PREWARM_PIN", "0");
        ScopedEnv e_fe("LLAMA_MOE_PREWARM_FILL_EMPTY", "1");
        ScopedEnv e_hc("LLAMA_MOE_HOT_CACHE_PATH", hist_path.c_str());

        auto model = load_fixture_model(gguf_path, tmp.path.string());
        llama_moe_slot_runtime rt(*model);

        // Verify every enabled layer has all 12 slots filled at load time.
        for (int il = 0; il < TRUNK; ++il) {
            CHECK(rt.layer_cached_experts(il) == 12);
        }

        // Step 1: route to static (18, 19) + history (24, 25) -> MUST be 0 misses!
        const int64_t miss_before = rt.counters_snapshot().miss;
        run_decode_step(rt, 1, {
            { 18, 19, 24, 25 },
            { 18, 19, 24, 25 },
            { 18, 19, 24, 25 },
        });
        CHECK(rt.counters_snapshot().miss == miss_before);

        // Step 2: route to remaining history (26, 27) + sequential filled (0, 1) -> MUST be 0 misses!
        run_decode_step(rt, 2, {
            { 26, 27, 0, 1 },
            { 26, 27, 0, 1 },
            { 26, 27, 0, 1 },
        });
        CHECK(rt.counters_snapshot().miss == miss_before);

        // Step 3: route to uncached experts (28, 29, 30, 31) -> PIN=0 allows clean LRU/LRFU eviction!
        run_decode_step(rt, 3, {
            { 28, 29, 30, 31 },
            { 28, 29, 30, 31 },
            { 28, 29, 30, 31 },
        });
        CHECK(rt.counters_snapshot().miss == miss_before + TRUNK * K);
        for (int il = 0; il < TRUNK; ++il) {
            CHECK(rt.layer_cached_experts(il) == 12);
        }
    }

    // End-to-end persistence round-trip: Session 1 (cold seq fill) -> save on teardown ->
    // Session 2 (warm history fill) hits the learned high-ID hot experts with 0 misses on Turn 1!
    const std::string learned_path = tmp.file("learned_hot.v1.prewarm");
    {
        ScopedEnv e_dw("LLAMA_MOE_DECODE_WINDOW", "12");
        ScopedEnv e_dyn("LLAMA_MOE_DYNAMIC_WINDOW", "1");
        ScopedEnv e_pr("LLAMA_MOE_PHASE_REUSE", "0");
        ScopedEnv e_cp("LLAMA_MOE_CHUNK_PAGING", "0");
        ScopedEnv e_od("LLAMA_MOE_O_DIRECT", "0");
        ScopedEnv e_rd("LLAMA_MOE_EXPERT_READY", "1");
        ScopedEnv e_la("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
        ScopedEnv e_pw("LLAMA_MOE_PREWARM", nullptr);
        ScopedEnv e_pp("LLAMA_MOE_PREWARM_PIN", "0");
        ScopedEnv e_fe("LLAMA_MOE_PREWARM_FILL_EMPTY", "1");
        ScopedEnv e_hc("LLAMA_MOE_HOT_CACHE_PATH", learned_path.c_str());

        auto model = load_fixture_model(gguf_path, tmp.path.string());
        {
            llama_moe_slot_runtime rt(*model);
            // Cold seq fill loaded 0..11; first access to {24, 25, 26, 27} must miss all 4*TRUNK.
            const int64_t m0 = rt.counters_snapshot().miss;
            for (int step = 0; step < 20; ++step) {
                const bool odd = (step & 1) != 0;
                const std::vector<int32_t> batch = odd
                    ? std::vector<int32_t>{ 28, 29, 30, 31 }
                    : std::vector<int32_t>{ 24, 25, 26, 27 };
                run_decode_step(rt, step + 1, { batch, batch, batch });
            }
            CHECK(rt.counters_snapshot().miss > m0);
        } // ~llama_moe_slot_runtime saves learned_path atomically (>=16 tokens!)
    }

    // Confirm file was written and ranks {24..31} as the top 8 experts in every trunk layer.
    {
        std::vector<std::vector<int32_t>> saved;
        std::string err;
        CHECK(llama_moe::load_hot_cache_file(learned_path, TRUNK + 1, E, saved, err));
        CHECK(saved.size() == TRUNK + 1);
        for (int il = 0; il < TRUNK; ++il) {
            CHECK(saved[(size_t) il].size() >= 8);
            std::set<int32_t> top8(saved[(size_t) il].begin(), saved[(size_t) il].begin() + 8);
            for (int32_t e = 24; e <= 31; ++e) {
                CHECK(top8.count(e) == 1);
            }
        }
    }

    // Session 2: reload learned_path -> Turn 1 accesses to {24..31} MUST have 0 misses!
    {
        ScopedEnv e_dw("LLAMA_MOE_DECODE_WINDOW", "12");
        ScopedEnv e_dyn("LLAMA_MOE_DYNAMIC_WINDOW", "1");
        ScopedEnv e_pr("LLAMA_MOE_PHASE_REUSE", "0");
        ScopedEnv e_cp("LLAMA_MOE_CHUNK_PAGING", "0");
        ScopedEnv e_od("LLAMA_MOE_O_DIRECT", "0");
        ScopedEnv e_rd("LLAMA_MOE_EXPERT_READY", "1");
        ScopedEnv e_la("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
        ScopedEnv e_pw("LLAMA_MOE_PREWARM", nullptr);
        ScopedEnv e_pp("LLAMA_MOE_PREWARM_PIN", "0");
        ScopedEnv e_fe("LLAMA_MOE_PREWARM_FILL_EMPTY", "1");
        ScopedEnv e_hc("LLAMA_MOE_HOT_CACHE_PATH", learned_path.c_str());

        auto model = load_fixture_model(gguf_path, tmp.path.string());
        llama_moe_slot_runtime rt(*model);
        const int64_t m0 = rt.counters_snapshot().miss;
        run_decode_step(rt, 1, { { 24, 25, 26, 27 }, { 24, 25, 26, 27 }, { 24, 25, 26, 27 } });
        run_decode_step(rt, 2, { { 28, 29, 30, 31 }, { 28, 29, 30, 31 }, { 28, 29, 30, 31 } });
        CHECK(rt.counters_snapshot().miss == m0); // 100% first-turn hit rate from persisted history!
    }

    // Unwritable-path backoff (P1-3): failed non-forced save must latch throttle
    // timestamp so subsequent non-forced saves back off cleanly without retrying
    // every token, while forced save still succeeds once the directory exists.
    {
        const auto missing_dir = tmp.path / "missing_hot_dir";
        const std::string backoff_path = (missing_dir / "hot.v1.prewarm").string();
        ScopedEnv e_dw("LLAMA_MOE_DECODE_WINDOW", "12");
        ScopedEnv e_dyn("LLAMA_MOE_DYNAMIC_WINDOW", "1");
        ScopedEnv e_pr("LLAMA_MOE_PHASE_REUSE", "0");
        ScopedEnv e_cp("LLAMA_MOE_CHUNK_PAGING", "0");
        ScopedEnv e_od("LLAMA_MOE_O_DIRECT", "0");
        ScopedEnv e_rd("LLAMA_MOE_EXPERT_READY", "1");
        ScopedEnv e_la("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0");
        ScopedEnv e_pw("LLAMA_MOE_PREWARM", nullptr);
        ScopedEnv e_pp("LLAMA_MOE_PREWARM_PIN", "0");
        ScopedEnv e_fe("LLAMA_MOE_PREWARM_FILL_EMPTY", "1");
        ScopedEnv e_hc("LLAMA_MOE_HOT_CACHE_PATH", backoff_path.c_str());

        auto model = load_fixture_model(gguf_path, tmp.path.string());
        llama_moe_slot_runtime rt(*model);
        for (int step = 0; step < 18; ++step) {
            const std::vector<int32_t> batch = { 10, 11, 12, 13 };
            run_decode_step(rt, step + 1, { batch, batch, batch });
        }
        // Directory does not exist yet -> non-forced save fails cleanly & latches backoff.
        CHECK(!rt.save_hot_cache(/*force=*/false));
        CHECK(!std::filesystem::exists(backoff_path));

        // Create directory now: immediate non-forced save MUST still be throttled (backoff active!).
        std::error_code ec;
        std::filesystem::create_directories(missing_dir, ec);
        CHECK(!ec);
        CHECK(!rt.save_hot_cache(/*force=*/false));
        CHECK(!std::filesystem::exists(backoff_path));

        // Forced save bypasses throttle and writes the valid hot-cache file atomically.
        CHECK(rt.save_hot_cache(/*force=*/true));
        CHECK(std::filesystem::exists(backoff_path));
        std::vector<std::vector<int32_t>> loaded_bo;
        std::string bo_err;
        CHECK(llama_moe::load_hot_cache_file(backoff_path, TRUNK + 1, E, loaded_bo, bo_err));
    }

    // W == 0 clean no-op guard
    {
        ScopedEnv e_dw("LLAMA_MOE_DECODE_WINDOW", "0");
        ScopedEnv e_dyn("LLAMA_MOE_DYNAMIC_WINDOW", "0");
        ScopedEnv e_cp("LLAMA_MOE_CHUNK_PAGING", "0");
        ScopedEnv e_od("LLAMA_MOE_O_DIRECT", "0");
        ScopedEnv e_fe("LLAMA_MOE_PREWARM_FILL_EMPTY", "1");
        ScopedEnv e_hc("LLAMA_MOE_HOT_CACHE_PATH", learned_path.c_str());

        auto model = load_fixture_model(gguf_path, tmp.path.string());
        llama_moe_slot_runtime rt(*model);
        CHECK(rt.decode_window() == 0);
        run_decode_step(rt, 1, { { 0, 1, 2, 3 }, { 0, 1, 2, 3 }, { 0, 1, 2, 3 } });
    }
}

} // namespace

int main() {
    llama_backend_init();
    test_hot_cache_roundtrip_and_atomic_write();
    test_hot_cache_blended_heat_decay();
    test_hot_cache_malformed_and_mismatch_rejection();
    test_prewarm_fill_plan_priority_and_dedup();
    test_env_knobs_and_prop_override();
    test_slot_manager_prefill_evictable_lru_and_lrfu();
    test_runtime_prewarm_fill_priority_eviction_and_history_roundtrip();
    llama_backend_free();

    if (g_failures == 0) {
        std::printf("test-moe-slot: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "test-moe-slot: %d FAILURE(S)\n", g_failures);
    return 1;
}
