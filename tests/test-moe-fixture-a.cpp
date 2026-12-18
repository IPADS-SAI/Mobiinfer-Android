// Production-path MoE adapter fixture A adapted to origin/dev.
// Exercises external split/fused expert packs, non-self-inverse expert_order,
// MTP weight preservation, matmul rank split + cancellation, prefetch + decode
// split overlap, dynamic window slab shrink/restore/resize rollback, step_ledger
// history, and logical-expert LoRA indexing against an embedded GGUF reference.
#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-graph.h"
#include "moe-fixture-common.h"
#include "llama-cpp.h"
#include "llama-context.h"
#include "llama-adapter.h"
#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "llama-moe-slot.h"
#include "llama-moe-env.h"
#include "llama-moe-experts.h"
#include "llama-moe-step.h"
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>

namespace {
using namespace moe_fixture;
using namespace llama_moe;
constexpr int D = 16, F = 12, E = 256, K = 8, V = 32, TRUNK = 3;

void require(bool ok, const std::string & why) {
    if (!ok) throw std::runtime_error(why);
}

struct synthetic_moe : llama_model_base {
    explicit synthetic_moe(const llama_model_params & p) : llama_model_base(p) {
        arch = LLM_ARCH_QWEN35MOE;
    }

    void load_arch_hparams(llama_model_loader & loader) override {
        loader.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp);
        loader.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.nextn_predict_layers);
        hparams.n_expert_groups = 8;
        hparams.n_group_used = 2;
    }

    void load_arch_tensors(llama_model_loader & loader) override {
        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {D, V}, 0);
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), {D, V}, 0);
        for (int i = 0; i < TRUNK; ++i) {
            auto & l = layers[i];
            l.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {D, hparams.n_expert}, 0);
            l.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", i), {D, 1}, 0);
            l.ffn_up_shexp = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", i), {D, D}, 0);
        }
        load_routed_expert_tensors(loader, TRUNK, TRUNK, 0);
        // MTP layer keeps its own embedded GGUF weights even when trunk layers are external.
        auto & mtp = layers[TRUNK];
        mtp.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", TRUNK), {D, F, hparams.n_expert}, 0);
        mtp.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", TRUNK), {D, F, hparams.n_expert}, 0);
        mtp.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", TRUNK), {F, D, hparams.n_expert}, 0);
    }

    struct graph : llm_graph_context {
        graph(const synthetic_moe & m, const llm_graph_params & p) : llm_graph_context(p) {
            auto * x = build_inp_embd(m.tok_embd);
            for (int i = 0; i < TRUNK; ++i) {
                const auto & l = m.layers[i];
                auto * logits = build_expert_lookahead(m, x, i, TRUNK, l.ffn_gate_inp);
                const bool use_dec_window = use_moe_decode_window(x);
                const auto w = moe_routed_views(m, i, use_dec_window);
                auto * out = build_moe_ffn(x, l.ffn_gate_inp, w.up, w.gate, w.down, nullptr,
                    n_expert, n_expert_used, LLM_FFN_SILU, true, 1.0f,
                    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, i, logits, w.gate_up);
                cb(out, "fixture_routed", i);
                auto * gate = ggml_sigmoid(ctx0, build_lora_mm(l.ffn_gate_inp_shexp, x));
                auto * shared = ggml_mul(ctx0, build_lora_mm(l.ffn_up_shexp, x), gate);
                x = ggml_add(ctx0, x, ggml_add(ctx0, out, shared));
            }
            if (auto * ids = build_inp_out_ids()) x = ggml_get_rows(ctx0, x, ids);
            res->t_embd = x;
            res->t_logits = build_lora_mm(m.output, x);
            ggml_build_forward_expand(gf, res->t_logits);
        }
    };
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & p) const override {
        return std::make_unique<graph>(*this, p);
    }
};

std::string make_model(const TempDir & tmp, bool external, bool fused, bool inverse, int experts, int padding = 0) {
    GgufBuilder b;
    LLM_KV kv(LLM_ARCH_QWEN35MOE);
    b.set_str("general.architecture", "qwen35moe");
    b.set_str("tokenizer.ggml.model", "no_vocab");
    auto set = [&](llm_kv key, int value) { b.set_u32(kv(key).c_str(), value); };
    set(LLM_KV_VOCAB_SIZE, V);
    set(LLM_KV_CONTEXT_LENGTH, 64);
    set(LLM_KV_EMBEDDING_LENGTH, D);
    set(LLM_KV_BLOCK_COUNT, TRUNK + 1);
    set(LLM_KV_NEXTN_PREDICT_LAYERS, 1);
    set(LLM_KV_FEED_FORWARD_LENGTH, F * K);
    set(LLM_KV_ATTENTION_HEAD_COUNT, 1);
    set(LLM_KV_EXPERT_COUNT, experts);
    set(LLM_KV_EXPERT_USED_COUNT, K);
    set(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, F);

    auto add = [&](std::string name, int a, int c) {
        require(b.add_f32(name.c_str(), {a, c}, gen_matrix(name, a, c)), name);
    };
    add("token_embd.weight", D, V);
    add("output.weight", D, V);
    nlohmann::json doc = {{"schema_version", 1}, {"experts_kind", "omni_moe_gguf"},
        {"layout", "layer_major_expert"}, {"model", {{"arch", "qwen35moe"}, {"expert_count", experts}, {"expert_used_count", K}}}};
    // Non-self-inverse permutation. Never put a logical expert at its own offset.
    std::vector<int> order(experts);
    for (int i = 0; i < experts; ++i) order[i] = (i + (inverse ? experts - 17 : 17)) % experts;
    doc["expert_order"]["direction"] = inverse ? "logical_to_position" : "position_to_logical";
    for (int i = 0; i < TRUNK; ++i) {
        auto name = [i](std::string role) { return "blk." + std::to_string(i) + ".ffn_" + role + ".weight"; };
        add(name("gate_inp"), D, experts);
        add(name("gate_inp_shexp"), D, 1);
        add(name("up_shexp"), D, D);
        const auto gate = gen_matrix(name("gate_exps"), D, F, experts);
        const auto up = gen_matrix(name("up_exps"), D, F, experts);
        const auto down = gen_matrix(name("down_exps"), F, D, experts);
        const std::string shard = "expert" + std::to_string(i) + ".bin";
        // Padding is in float words. Prefix/suffix bytes are legal raw record padding.
        const size_t lead = padding ? 32 : 0;
        const size_t stride = 3 * D * F + 2 * lead;
        std::vector<float> data(experts * stride);
        auto role = [&](const char * key, int a, int c, size_t offset, const std::vector<float> & w) {
            if (!external) {
                require(b.add_f32(name(key).c_str(), {a, c, experts}, w), key);
                return;
            }
            offset += lead;
            // CPU has no alloc-only buffer. Poison the placeholder so a direct fallback fails.
            require(b.add_f32(name(key).c_str(), {a, c, experts}, std::vector<float>(w.size(), -1.f)), key);
            for (int pos = 0; pos < experts; ++pos) {
                std::copy_n(w.data() + ((pos + 17) % experts) * a * c, a * c, data.data() + pos * stride + offset);
            }
            doc["entries"].push_back({{"layer", i}, {"tensor_family", "ffn_" + std::string(key)},
                {"tensor_name", name(key)}, {"quant_type", "F32"}, {"shape", {a, c, experts}},
                {"exact_byte_length", experts * a * c * 4}, {"bytes_per_expert", a * c * 4}, {"repacked_file", shard},
                {"repacked_offset", offset * 4}, {"expert_stride", stride * 4}});
        };
        if (fused) {
            role("gate_up_exps", D, 2 * F, 0, make_fused_gate_up(gate, up, D, F, experts));
        } else {
            role("gate_exps", D, F, 0, gate);
            role("up_exps", D, F, D * F, up);
        }
        role("down_exps", F, D, 2 * D * F, down);
        if (external) {
            doc["expert_order"]["orders"][std::to_string(i)] = order;
            require(write_file(tmp.file(shard.c_str()), data.data(), data.size() * 4), shard);
        }
    }
    // MTP controls its own GGUF weights even if every trunk layer is external.
    for (const auto * role : {"gate_exps", "up_exps", "down_exps"}) {
        const std::string name = "blk." + std::to_string(TRUNK) + ".ffn_" + role + ".weight";
        const bool down = role[0] == 'd';
        require(b.add_f32(name.c_str(), {down ? F : D, down ? D : F, experts},
                std::vector<float>(size_t(D * F) * experts, 0.25f)), name);
    }
    if (external) require(write_text(tmp.file("manifest.json"), doc.dump()), "manifest");
    const auto path = tmp.file("fixture.gguf");
    require(b.write(path), "GGUF");
    return path;
}

struct trace {
    std::vector<int32_t> ids;
    std::vector<float> weights, routed, logits;
    bool cancel = false;
    int split_a = 0, split_b = 0;
    int pf_a = 0, pf_b = 0, dec_a = 0, dec_b = 0;
    int pf_ready = 0, pf_patch = 0, dec_hits = 0, dec_misses = 0;

    static bool observe(ggml_tensor * t, bool ask, void * ud) {
        auto & tr = *static_cast<trace *>(ud);
        const std::string name = ggml_get_name(t);
        const auto matches = [&](const std::string & prefix) {
            return name.size() == prefix.size() + 1 && name.compare(0, prefix.size(), prefix) == 0;
        };
        const bool ids = matches("ffn_moe_topk-");
        const bool weights = matches("ffn_moe_weights_norm-");
        const bool output = matches("fixture_routed-");
        const bool a = matches("ffn_moe_split_a-"), b = matches("ffn_moe_split_b-");
        const bool pa = matches("ffn_moe_slots_a-"), pb = matches("ffn_moe_slots_b-");
        const bool da = matches("ffn_moe_slots_dec_a-"), db = matches("ffn_moe_slots_dec_b-");
        if (ask) return ids || weights || output || a || b || pa || pb || da || db;
        if (pa || pb || da || db) {
            ++(pa ? tr.pf_a : pb ? tr.pf_b : da ? tr.dec_a : tr.dec_b);
            auto * values = static_cast<const int32_t *>(t->data);
            int & active = pa ? tr.pf_ready : pb ? tr.pf_patch : da ? tr.dec_hits : tr.dec_misses;
            active += (int) std::count_if(values, values + ggml_nelements(t), [](int32_t x) { return x >= 0; });
            return true;
        }
        if (a || b) {
            ++(a ? tr.split_a : tr.split_b);
            return true;
        }
        if (tr.cancel && output) return false;
        // The CPU backend can expose strided argsort views.
        for (int64_t row = 0; row < t->ne[1]; ++row) {
            const auto * data = static_cast<const uint8_t *>(t->data) + row * t->nb[1];
            if (ids) {
                auto * p = reinterpret_cast<const int32_t *>(data);
                tr.ids.insert(tr.ids.end(), p, p + t->ne[0]);
            } else {
                auto * p = reinterpret_cast<const float *>(data);
                auto & v = weights ? tr.weights : tr.routed;
                v.insert(v.end(), p, p + t->ne[0]);
            }
        }
        return true;
    }
};

// Exercise real slot_runtime + step_ledger lifecycle across delayed/immediate drains and cancellation.
void check_step_history(const synthetic_moe & model) {
    llama_moe_slot_runtime slots(model);
    step_ledger<3> ledger;
    ggml_context_ptr ctx(ggml_init({65536, nullptr, true}));
    auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, K, 2);
    auto * mapped = ggml_dup_tensor(ctx.get(), ids);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    require(buf != nullptr, "history buffer");
    int settled = 0;
    int committed_count = 0;
    auto finish = [&](step_result & s) {
        ++settled;
        if (s.committed) ++committed_count;
        slots.finish_graph_step(s.epoch, s.committed, s.runtime);
    };
    for (bool delayed : {false, true}) {
        for (bool cancel_last : {false, true}) {
            settled = 0;
            committed_count = 0;
            const auto before_unique = slots.counters_snapshot().unique;
            for (int i = 0; i < 3; ++i) {
                const int32_t tokens[] = {2 * i + 1, 2 * i + 2};
                slots.begin_ubatch(tokens, tokens, 2);
                auto * s = ledger.begin();
                require(s && !slots.begin_graph_step(s->epoch, 2), "unexpected stage 2");
                for (int layer = 0; layer < TRUNK; ++layer) {
                    std::iota(static_cast<int32_t *>(ids->data), static_cast<int32_t *>(ids->data) + 2 * K, layer + 2 * i * K);
                    slots.process(layer, ids, mapped, false);
                }
                s->note_submitted(GGML_STATUS_SUCCESS);
                if (cancel_last && i == 2) s->note_eval(false, false);
                slots.capture_step_state(s->runtime);
                if (!delayed) ledger.settle_ready(true, finish);
            }
            if (delayed) require(settled == 0, "premature delayed settle");
            ledger.settle_ready(true, finish);
            require(settled == 3, "missing settled steps");
            require(committed_count == (cancel_last ? 2 : 3), "wrong committed step count");
            require(slots.counters_snapshot().unique > before_unique, "missing unique expert accounting");
        }
    }
}

trace run(bool external, bool fused, bool inverse, bool prefetch, int expert = -1, int experts = E,
          bool dynamic = false, bool run_history = false, int padding = 0) {
    TempDir tmp("moe-adapter-a");
    const auto path = make_model(tmp, external, fused, inverse, experts, padding);
    const bool dual_bank = prefetch && experts <= 3 * 32;
    const auto pack = tmp.path.string();
    // Also request splitting on fused and LoRA paths. Their fallback must
    // complete all reads even though the global split option is set.
    const bool pinned = dynamic && fused;
    if (pinned) require(write_text(tmp.file("pins"), "0,1,2,3\n-1\n-1\n"), "pin table");
    setenv("LLAMA_MOE_PREWARM", pinned ? tmp.file("pins").c_str() : "", 1);
    setenv("LLAMA_MOE_PREWARM_PIN", "1", 1);
    setenv("LLAMA_MOE_LIVE_UNION", pinned ? "0" : "1", 1);
    setenv("LLAMA_MOE_MATMUL_SPLIT", prefetch || pinned ? "0" : "3", 1);
    setenv("LLAMA_MOE_WINDOW_MAX_ROWS", pinned ? "3" : "1", 1);
    setenv("LLAMA_MOE_DECODE_SPLIT_OVERLAP", prefetch ? "1" : "0", 1);
    setenv("LLAMA_MOE_PREFILL_BANKS", prefetch ? "2" : "1", 1);
    setenv("LLAMA_MOE_PREFILL_PREFETCH", prefetch ? "1" : "0", 1);
    setenv("LLAMA_MOE_PREFILL_SPLIT", prefetch ? "1" : "0", 1);
    setenv("LLAMA_MOE_DECODE_WINDOW", "24", 1);
    setenv("LLAMA_MOE_LAYER_WINDOWS", "0:20,1:21,2:22", 1);
    setenv("LLAMA_MOE_DYNAMIC_WINDOW", dynamic ? "1" : "0", 1);
    setenv("LLAMA_MOE_OWNERSHIP_GROUP", "1", 1);
    const bool pool = dynamic && prefetch;
    setenv("LLAMA_MOE_EXPERT_READY", pool || pinned ? "1" : "0", 1);
    setenv("LLAMA_MOE_SLAB_EXPERIMENT", dynamic ? "1" : "0", 1);
    setenv("LLAMA_MOE_SLAB_POOL", pool ? "1" : "0", 1);
    setenv("LLAMA_MOE_SLAB_FALLBACK_W", dynamic && !pinned ? "18" : "0", 1);
    setenv("LLAMA_MOE_SLAB_POOL_PREALLOC", pool ? "1" : "0", 1);
    setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", prefetch ? "1" : "0", 1);
    setenv("LLAMA_MOE_LOOKAHEAD_HORIZON", "2", 1);
    setenv("LLAMA_MOE_IO_THREADS", "2", 1);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_mmap = mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    if (external) {
        mp.moe_experts_path = pack.c_str();
        mp.moe_slot_bank = dual_bank ? experts : 32;
    }
    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, path, splits, nullptr, false, false, false, false, nullptr, nullptr);
    synthetic_moe m(mp);
    m.load_hparams(loader);
    const auto decl = m.moe_model_declaration();
    require(decl.layers.size() == TRUNK + 1, "declaration layer count");
    require(decl.trunk_routed_layer_count() == TRUNK, "declaration trunk routed count");
    require(decl.at(TRUNK)->stage == moe_layer_stage::MOE_LAYER_STAGE_MTP, "declaration MTP stage");
    if (external) {
        llama_moe_experts catalog(pack.c_str());
        const auto plan = catalog.compile_execution(decl);
        require(plan.size() == TRUNK + 1 && !plan[TRUNK].slots, "MTP entered trunk slot plan");
        require(plan[0].slots && plan[0].standard_split == !fused && plan[0].paging == !fused,
                "manifest execution plan");
        require(bool(paging_rejection(plan)) == fused, "paging admission");
    }
    m.load_vocab(loader);
    m.load_stats(loader);
    require(m.load_tensors(loader), "tensor load");
    const auto * mtp = m.layers[TRUNK].ffn_down_exps;
    if (run_history) check_step_history(m);
    require(mtp && mtp->ne[2] == experts && ggml_get_f32_1d(mtp, D * F * experts - 1) == 0.25f,
            "MTP weights were virtualized or left unloaded");
    if (external) {
        const auto widths = m.moe_layer_windows();
        const std::vector<int32_t> expected_widths = {20, 21, 22};
        require(widths == expected_widths, "layer windows");
    }

    trace tr;
    auto cp = llama_context_default_params();
    cp.n_ctx = 32;
    cp.n_batch = cp.n_ubatch = 8;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.offload_kqv = cp.op_offload = false;
    cp.cb_eval = trace::observe;
    cp.cb_eval_user_data = &tr;
    llama_adapter_lora adapter(&m);
    llama_context_ptr ctx(llama_init_from_model(&m, cp));
    require(ctx != nullptr, "context init");
    auto check_model_views = [&] {
        if (!dynamic) return;
        for (const auto & layer : m.layers) {
            require(!layer.ffn_gate_up_exps_dec && !layer.ffn_gate_exps_dec &&
                    !layer.ffn_up_exps_dec && !layer.ffn_down_exps_dec,
                    "dynamic context changed model decode views");
        }
    };
    check_model_views();
    if (expert >= 0) {
        // Rank-one update for ONE logical expert. Its slot and file position
        // both differ from its ID, so using either as a LoRA index is observable.
        adapter.alpha = 1;
        adapter.ctxs.emplace_back(ggml_init({4096, nullptr, true}));
        auto * gc = adapter.ctxs.front().get();
        auto * a = ggml_new_tensor_3d(gc, GGML_TYPE_F32, D, 1, E);
        auto * b = ggml_new_tensor_3d(gc, GGML_TYPE_F32, 1, F, E);
        adapter.bufs.emplace_back(ggml_backend_alloc_ctx_tensors_from_buft(gc, ggml_backend_cpu_buffer_type()));
        require(adapter.bufs.back() != nullptr, "adapter buffer");
        ggml_backend_buffer_clear(adapter.bufs.back().get(), 0);
        std::fill_n(static_cast<float *>(a->data) + D * expert, D, 0.5f);
        std::fill_n(static_cast<float *>(b->data) + F * expert, F, 0.5f);
        adapter.ab_map.emplace("blk.0.ffn_up_exps.weight", llama_adapter_lora_weight{a, b});
        auto * ptr = &adapter;
        float scale = 1;
        require(llama_set_adapters_lora(ctx.get(), &ptr, 1, &scale) == 0, "activate LoRA");
    }
    // A preallocated arena for layer 0 is handed to the coldest full
    // window (layer 2). Both layers must still use their own experts.
    if (pool) require(ctx->moe_release_window_slabs(0) > 0, "pool shrink");
    int pos = 0;
    for (const std::vector<llama_token> & batch : { std::vector<llama_token>{3, 19, 7}, {2}, {4} }) {
        std::string err;
        std::vector<float> logits;
        require(decode_all_logits(ctx.get(), &m, batch, pos, logits, err), err);
        tr.logits.insert(tr.logits.end(), logits.begin(), logits.end());
        pos += (int) batch.size();
        if (pool && pos == 4) require(ctx->moe_restore_window_slabs(0) > 0, "pool restore");
        check_model_views();
    }
    require(tr.ids.size() == TRUNK * 5 * K && tr.weights.size() == tr.ids.size() &&
            tr.routed.size() == TRUNK * 5 * D && tr.logits.size() == 5 * V, "missing graph observations");
    const bool split = external && !fused && expert < 0 && !prefetch;
    if (prefetch) {
        std::printf("prefill A/B %d/%d active %d/%d, decode A/B %d/%d active %d/%d\n",
            tr.pf_a, tr.pf_b, tr.pf_ready, tr.pf_patch, tr.dec_a, tr.dec_b, tr.dec_hits, tr.dec_misses);
        if (dual_bank) require(tr.pf_a == TRUNK && tr.pf_b == TRUNK && tr.pf_ready + tr.pf_patch == TRUNK * 3 * K, "prefill split");
        require(tr.dec_a == 2 * TRUNK && tr.dec_b == 2 * TRUNK && tr.dec_hits + tr.dec_misses == TRUNK * 2 * K, "decode split");
    }
    const int expected = split ? 2 * TRUNK : 0;
    require(tr.split_a == expected && tr.split_b == expected, "wrong rank split path");
    if (split) {
        tr.cancel = true;
        std::string err;
        std::vector<float> logits;
        require(!decode_all_logits(ctx.get(), &m, {9}, pos, logits, err), "ignored cancellation");
        tr.cancel = false;
        require(decode_all_logits(ctx.get(), &m, {9}, pos, logits, err), err);
        tr.ids.resize(TRUNK * 5 * K);
        tr.weights.resize(TRUNK * 5 * K);
        tr.routed.resize(TRUNK * 5 * D);
    }
    const auto result = tr;
    if (dynamic && !prefetch) {
        const auto full = llama_moe_window_bytes(ctx.get());
        require(ctx->moe_release_window_slabs(0) > 0, "nonuniform slab shrink");
        const auto reduced = llama_moe_window_bytes(ctx.get());
        require(reduced < full, "slab shrink did not reduce physical bytes");
        if (pinned) {
            // A second release includes a narrower layer. A failed restore
            // must not affect the remaining full-width window.
            require(ctx->moe_release_window_slabs(0) > 0, "second slab shrink");
            const auto last = llama_moe_window_bytes(ctx.get());
            for (const char * point : {"LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "LLAMA_MOE_TEST_FAIL_BIND"}) {
                setenv(point, "1", 1);
                const auto allocated = ctx->moe_restore_window_slabs(0);
                unsetenv(point);
                require(!allocated && last == llama_moe_window_bytes(ctx.get()), "restore rollback");
            }
        }
        require(ctx->moe_restore_window_slabs(0) > 0 && llama_moe_window_bytes(ctx.get()) == full,
                "nonuniform slab widths changed on restore");
        llama_context_ptr duplicate(llama_init_from_model(&m, cp));
        require(!duplicate, "dynamic context lease was not exclusive");
        check_model_views();
        const auto generation = llama_moe_window_generation(ctx.get());
        const int32_t widths[] = {20, 21, 23, 0};
        for (const char * point : {"LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "LLAMA_MOE_TEST_FAIL_BIND"}) {
            setenv(point, "1", 1);
            const int failed = llama_moe_resize_window_layers(ctx.get(), widths, TRUNK + 1);
            unsetenv(point);
            require(failed != 0 && llama_moe_window_width(ctx.get()) == 22 &&
                    llama_moe_window_generation(ctx.get()) == generation,
                    "failed partial resize changed the published window");
        }
        require(llama_moe_resize_window_layers(ctx.get(), widths, TRUNK + 1) == 0 &&
                llama_moe_window_generation(ctx.get()) > generation,
                "partial resize failed");
        check_model_views();
        require(llama_moe_resize_window(ctx.get(), 0) == 0 &&
                llama_moe_window_width(ctx.get()) == 0 && llama_moe_window_bytes(ctx.get()) == 0,
                "bank-only transition failed");
        std::string err;
        std::vector<float> bank_logits, restored_logits;
        const int next_pos = pos + (split ? 1 : 0);
        require(decode_all_logits(ctx.get(), &m, {11}, next_pos, bank_logits, err), err);
        require(llama_moe_resize_window(ctx.get(), 24) == 0, "window restore failed");
        require(decode_all_logits(ctx.get(), &m, {11}, next_pos + 1, restored_logits, err), err);
        require(max_abs_diff(bank_logits, restored_logits) < 1e-6, "resize logits changed");
        check_model_views();
        ctx.reset();
        check_model_views();
        ctx.reset(llama_init_from_model(&m, cp));
        require(ctx != nullptr, "context reinitialization failed");
        require(decode_all_logits(ctx.get(), &m, {11}, 0, restored_logits, err), err);
        require(max_abs_diff(bank_logits, restored_logits) < 1e-6, "reinitialized logits changed");
        if (pinned) {
            // Removing the narrowest layer must not allow 3*8 demanded
            // experts in a 24-slot layer already holding four permanent pins.
            const int32_t limits[] = {24, 24, 20, 0};
            require(llama_moe_resize_window_layers(ctx.get(), limits, TRUNK + 1) == 0, "pin setup");
            require(llama_moe_window_max_rows(ctx.get()) == 2, "initial pin limit");
            require(ctx->moe_release_window_slabs(0) > 0 && llama_moe_window_max_rows(ctx.get()) == 2,
                    "release raised rows beyond the pinned layer capacity");
        }
    }
    ctx.reset();
    check_model_views();
    return result;
}

void reject_invalid_raw_packs() {
    TempDir tmp("moe-invalid-raw");
    make_model(tmp, true, false, false, E);
    const auto manifest = tmp.file("manifest.json");
    const auto original = nlohmann::json::parse(std::ifstream(manifest));
    const auto decl = moe_model_declare(LLM_ARCH_QWEN35MOE, {TRUNK + 1, 1, E, K, D, F});
    for (int mutation : {0, 1, 2}) {
        auto doc = original;
        if (mutation == 0) doc["entries"][1]["tensor_name"] = "blk.0.ffn_down_exps.wrong";
        if (mutation == 1) doc["entries"][1]["bytes_per_expert"] = 16;
        if (mutation == 2) doc["entries"][1]["shape"] = {D, F + 4, E};
        require(write_text(manifest, doc.dump()), "bad manifest write");
        bool rejected = false;
        try { llama_moe_experts(tmp.path.c_str()).compile_execution(decl); }
        catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "invalid raw pack accepted");
    }
}
void test_full_resident_identity_and_shrink() {
    const int experts = 64;
    const auto ref = run(false, false, false, false, -1, experts);

    auto run_identity_case = [&](bool dynamic, bool managed, bool disable_fastpath, bool do_shrink, bool do_park) {
        TempDir tmp("moe-full-res-id");
        const std::string path = make_model(tmp, true, false, /*inverse_order=*/true, experts);
        const std::string & pack = tmp.path;
        unsetenv("LLAMA_MOE_PREWARM");
        unsetenv("LLAMA_MOE_PREWARM_PIN");
        unsetenv("LLAMA_MOE_LAYER_WINDOWS");
        setenv("LLAMA_MOE_MATMUL_SPLIT", "0", 1);
        setenv("LLAMA_MOE_WINDOW_MAX_ROWS", "1", 1);
        setenv("LLAMA_MOE_DECODE_SPLIT_OVERLAP", "0", 1);
        setenv("LLAMA_MOE_PREFILL_BANKS", "1", 1);
        setenv("LLAMA_MOE_PREFILL_PREFETCH", "0", 1);
        setenv("LLAMA_MOE_PREFILL_SPLIT", "0", 1);
        setenv("LLAMA_MOE_DECODE_WINDOW", std::to_string(experts).c_str(), 1);
        setenv("LLAMA_MOE_DYNAMIC_WINDOW", dynamic ? "1" : "0", 1);
        setenv("LLAMA_MOE_OWNERSHIP_GROUP", "1", 1);
        setenv("LLAMA_MOE_EXPERT_READY", managed ? "1" : "0", 1);
        setenv("LLAMA_MOE_SLAB_EXPERIMENT", "0", 1);
        setenv("LLAMA_MOE_SLAB_POOL", "0", 1);
        setenv("LLAMA_MOE_SLAB_FALLBACK_W", "0", 1);
        setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0", 1);
        setenv("LLAMA_MOE_IO_THREADS", "2", 1);
        setenv("LLAMA_MOE_DSP_SLOT_FASTPATH", disable_fastpath ? "0" : "1", 1);
        setenv("LLAMA_MOE_PARK_WINDOW", do_park ? "1" : "0", 1);

        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        mp.use_mmap = mp.use_extra_bufts = false;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        mp.moe_experts_path = pack.c_str();
        mp.moe_slot_bank = experts;

        std::vector<std::string> splits;
        llama_model_loader loader(nullptr, nullptr, nullptr, path, splits, nullptr, false, false, false, false, nullptr, nullptr);
        synthetic_moe m(mp);
        m.load_hparams(loader);
        m.load_vocab(loader);
        m.load_stats(loader);
        require(m.load_tensors(loader), "full-resident tensor load");

        struct obs_ctx {
            trace tr;
            int slot_op_count = 0;
            static bool cb(ggml_tensor * t, bool ask, void * ud) {
                auto * self = static_cast<obs_ctx *>(ud);
                if (ask && t && (std::strncmp(t->name, "ffn_moe_slots", 13) == 0)) {
                    ++self->slot_op_count;
                }
                return trace::observe(t, ask, &self->tr);
            }
        } obs;

        auto cp = llama_context_default_params();
        cp.n_ctx = 32;
        cp.n_batch = cp.n_ubatch = 8;
        cp.n_threads = cp.n_threads_batch = 2;
        cp.offload_kqv = cp.op_offload = false;
        cp.cb_eval = obs_ctx::cb;
        cp.cb_eval_user_data = &obs;

        llama_context_ptr ctx(llama_init_from_model(&m, cp));
        require(ctx != nullptr, "full-resident context init");

        llama_moe_io_telemetry telem{};
        const bool io_active_init = llama_moe_get_io_telemetry(ctx.get(), &telem);
        if (disable_fastpath) {
            require(io_active_init, "DSP_SLOT_FASTPATH=0 must keep full-resident identity off");
            return;
        }
        require(!io_active_init, "W == n_expert must activate full-resident identity bypass");
        require(llama_moe_window_max_rows(ctx.get()) == 0, "full-resident identity must lift window_max_rows cap");
        require(llama_moe_window_width(ctx.get()) == experts, "full-resident window width mismatch");

        // Run exact same prefill(3) + decode(1) + decode(1) sequence as run()
        auto run_seq = [&]() {
            int pos = 0;
            for (const std::vector<llama_token> & batch : { std::vector<llama_token>{3, 19, 7}, {2}, {4} }) {
                std::string err;
                std::vector<float> logits;
                require(decode_all_logits(ctx.get(), &m, batch, pos, logits, err), err);
                obs.tr.logits.insert(obs.tr.logits.end(), logits.begin(), logits.end());
                pos += (int) batch.size();
            }
            // Also verify a 2-row speculative verify batch runs cleanly with 0 slot ops
            // when full-resident identity is active (and matches post-shrink/post-park).
            std::string err;
            std::vector<float> verify_logits;
            require(decode_all_logits(ctx.get(), &m, {5, 6}, pos, verify_logits, err), err);
        };
        run_seq();

        require(obs.slot_op_count == 0, "full-resident identity must emit zero ffn_moe_slots ops");
        require(obs.tr.ids.size() >= ref.ids.size() &&
                std::equal(ref.ids.begin(), ref.ids.end(), obs.tr.ids.begin()),
                "full-resident expert IDs mismatch");
        obs.tr.weights.resize(ref.weights.size());
        obs.tr.routed.resize(ref.routed.size());
        require(max_abs_diff(obs.tr.weights, ref.weights) < 1e-6, "full-resident router weights mismatch");
        require(max_abs_diff(obs.tr.routed, ref.routed) < 1e-6, "full-resident routed outputs mismatch");
        require(max_abs_diff(obs.tr.logits, ref.logits) < 1e-6, "full-resident logits mismatch");

        if (do_shrink) {
            require(llama_moe_resize_window(ctx.get(), 24) == 0, "elastic shrink 64 -> 24 failed");
            require(llama_moe_window_width(ctx.get()) == 24, "shrunk window width mismatch");
            require(llama_moe_get_io_telemetry(ctx.get(), &telem), "shrink below n_expert must exit full-resident identity");
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            obs.tr = {};
            obs.slot_op_count = 0;
            run_seq();
            require(obs.slot_op_count > 0, "shrunk mode must re-attach ffn_moe_slots ops");
            require(max_abs_diff(obs.tr.logits, ref.logits) < 1e-6, "post-shrink logits mismatch");
        }
        if (do_park) {
            llama_moe_park_expert_memory(ctx.get());
            require(llama_moe_get_io_telemetry(ctx.get(), &telem), "park must exit full-resident identity");
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            obs.tr = {};
            obs.slot_op_count = 0;
            run_seq();
            require(obs.slot_op_count > 0, "post-park mode must re-attach ffn_moe_slots ops");
            require(max_abs_diff(obs.tr.logits, ref.logits) < 1e-6, "post-park logits mismatch");
        }
    };

    // Static bank + inverse expert_order + park recovery
    run_identity_case(/*dynamic=*/false, /*managed=*/false, /*disable_fastpath=*/false, /*do_shrink=*/false, /*do_park=*/true);
    // Dynamic window + managed slot_manager + elastic shrink 64 -> 24
    run_identity_case(/*dynamic=*/true,  /*managed=*/true,  /*disable_fastpath=*/false, /*do_shrink=*/true,  /*do_park=*/false);
    // Kill switch LLAMA_MOE_DSP_SLOT_FASTPATH=0
    run_identity_case(/*dynamic=*/false, /*managed=*/false, /*disable_fastpath=*/true,  /*do_shrink=*/false, /*do_park=*/false);
    unsetenv("LLAMA_MOE_DSP_SLOT_FASTPATH");
    unsetenv("LLAMA_MOE_PARK_WINDOW");
}

struct mock_compact_state {
    std::unordered_set<ggml_tensor *> pending;
    std::unordered_set<ggml_tensor *> freed;
    int mark_calls = 0;
    int unmark_calls = 0;
    int uaf_hits = 0;
};

static mock_compact_state * g_mock_compact = nullptr;

static bool mock_compact_mark(ggml_backend_buffer_type_t /*buft*/, ggml_tensor * t) {
    if (!g_mock_compact || !t) {
        return false;
    }
    ++g_mock_compact->mark_calls;
    g_mock_compact->pending.insert(t);
    return true;
}

static void mock_compact_unmark(ggml_backend_buffer_type_t /*buft*/, ggml_tensor * t) {
    if (!g_mock_compact || !t) {
        return;
    }
    ++g_mock_compact->unmark_calls;
    if (g_mock_compact->freed.count(t)) {
        ++g_mock_compact->uaf_hits;
        return;
    }
    g_mock_compact->pending.erase(t);
}

static void * mock_compact_get_proc_address(ggml_backend_reg_t /*reg*/, const char * name) {
    if (std::strcmp(name, "ggml_backend_mark_moe_expert_compact") == 0) {
        return (void *) &mock_compact_mark;
    }
    if (std::strcmp(name, "ggml_backend_unmark_moe_expert_compact") == 0) {
        return (void *) &mock_compact_unmark;
    }
    return nullptr;
}

static const char * mock_compact_reg_name(ggml_backend_reg_t /*reg*/) { return "MOCK_COMPACT"; }
static size_t mock_compact_reg_dev_count(ggml_backend_reg_t /*reg*/) { return 0; }
static ggml_backend_dev_t mock_compact_reg_dev(ggml_backend_reg_t /*reg*/, size_t /*i*/) { return nullptr; }

static const char * mock_compact_dev_name(ggml_backend_dev_t /*dev*/) { return "MOCK_DEV"; }
static const char * mock_compact_dev_desc(ggml_backend_dev_t /*dev*/) { return "Mock compact device"; }
static void mock_compact_dev_mem(ggml_backend_dev_t /*dev*/, size_t * f, size_t * t) { *f = 0; *t = 0; }
static enum ggml_backend_dev_type mock_compact_dev_type(ggml_backend_dev_t /*dev*/) { return GGML_BACKEND_DEVICE_TYPE_GPU; }
static void mock_compact_dev_props(ggml_backend_dev_t /*dev*/, ggml_backend_dev_props * p) {
    *p = {};
    p->name = "MOCK_DEV";
    p->description = "Mock compact device";
    p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
}
static ggml_backend_buffer_type_t mock_compact_dev_buft(ggml_backend_dev_t dev) {
    return (ggml_backend_buffer_type_t) dev->context;
}

static void mock_buf_free(ggml_backend_buffer_t buf) {
    std::free(buf->context);
}
static void * mock_buf_base(ggml_backend_buffer_t buf) {
    return buf->context;
}
static void mock_buf_memset(ggml_backend_buffer_t, ggml_tensor *, uint8_t, size_t, size_t) {}
static void mock_buf_set(ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t) {}
static void mock_buf_get(ggml_backend_buffer_t, const ggml_tensor *, void *, size_t, size_t) {}
static void mock_buf_clear(ggml_backend_buffer_t, uint8_t) {}
static enum ggml_status mock_buf_init_tensor(ggml_backend_buffer_t, ggml_tensor * t) {
    if (g_mock_compact && t) {
        // Real backend consumes pending marker in buffer_init_tensor().
        g_mock_compact->pending.erase(t);
    }
    return GGML_STATUS_SUCCESS;
}

static const char * mock_buft_name(ggml_backend_buffer_type_t buft) {
    return (const char *) buft->context;
}
static size_t mock_buft_align(ggml_backend_buffer_type_t /*buft*/) { return 32; }
static bool mock_buft_is_host(ggml_backend_buffer_type_t /*buft*/) { return false; }

static ggml_backend_buffer_t mock_buft_alloc_ok(ggml_backend_buffer_type_t buft, size_t size) {
    // Match mock_buft_align() (32B): ggml_tallocr aligns the returned base pointer up to 32B.
    void * mem = nullptr;
    if (size > 0) {
        const size_t alloc_size = ((size + 31) / 32) * 32;
        if (posix_memalign(&mem, 32, alloc_size) != 0) {
            mem = nullptr;
        } else {
            std::memset(mem, 0, alloc_size);
        }
    }
    ggml_backend_buffer_i iface = {};
    iface.free_buffer   = mock_buf_free;
    iface.get_base      = mock_buf_base;
    iface.init_tensor   = mock_buf_init_tensor;
    iface.memset_tensor = mock_buf_memset;
    iface.set_tensor    = mock_buf_set;
    iface.get_tensor    = mock_buf_get;
    iface.clear         = mock_buf_clear;
    return ggml_backend_buffer_init(buft, iface, mem, size);
}

static ggml_backend_buffer_t mock_buft_alloc_fail(ggml_backend_buffer_type_t /*buft*/, size_t /*size*/) {
    return nullptr;
}

struct compact_probe_model : synthetic_moe {
    ggml_backend_buffer_type_t buft_ok   = nullptr;
    ggml_backend_buffer_type_t buft_fail = nullptr;
    ggml_tensor * marked_ok   = nullptr;
    ggml_tensor * marked_fail = nullptr;

    compact_probe_model(const llama_model_params & p,
                        ggml_backend_buffer_type_t ok,
                        ggml_backend_buffer_type_t fail)
        : synthetic_moe(p), buft_ok(ok), buft_fail(fail) {}

    void load_arch_tensors(llama_model_loader & loader) override {
        synthetic_moe::load_arch_tensors(loader);
        auto add_probe = [&](ggml_backend_buffer_type_t buft, const char * name) -> ggml_tensor * {
            if (!buft) return nullptr;
            ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(ip));
            ggml_tensor * t = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K, 256, 32, 4);
            ggml_set_name(t, name);
            loader.ctx_map.emplace(buft, std::move(ctx));
            require(loader.try_mark_resident_expert_compact(t), "mock compact mark failed");
            return t;
        };
        marked_ok   = add_probe(buft_ok,   "mock.compact.ok");
        marked_fail = add_probe(buft_fail, "mock.compact.fail");
    }
};

void test_pending_compact_no_alloc_and_unwind() {
    TempDir tmp("moe-fixture-a-compact-life");
    const std::string path = make_model(tmp, false, false, false, 16);

    ggml_backend_reg reg = {};
    reg.api_version = GGML_BACKEND_API_VERSION;
    reg.iface.get_name         = mock_compact_reg_name;
    reg.iface.get_device_count = mock_compact_reg_dev_count;
    reg.iface.get_device       = mock_compact_reg_dev;
    reg.iface.get_proc_address = mock_compact_get_proc_address;

    static char kNameOk[]   = "MOCK_COMPACT_0_OK";
    static char kNameFail[] = "MOCK_COMPACT_1_FAIL";

    ggml_backend_buffer_type buft_ok = {};
    buft_ok.iface.get_name      = mock_buft_name;
    buft_ok.iface.alloc_buffer  = mock_buft_alloc_ok;
    buft_ok.iface.get_alignment = mock_buft_align;
    buft_ok.iface.is_host       = mock_buft_is_host;
    buft_ok.context             = kNameOk;

    ggml_backend_buffer_type buft_fail = {};
    buft_fail.iface.get_name      = mock_buft_name;
    buft_fail.iface.alloc_buffer  = mock_buft_alloc_fail;
    buft_fail.iface.get_alignment = mock_buft_align;
    buft_fail.iface.is_host       = mock_buft_is_host;
    buft_fail.context             = kNameFail;

    ggml_backend_device dev = {};
    dev.iface.get_name        = mock_compact_dev_name;
    dev.iface.get_description = mock_compact_dev_desc;
    dev.iface.get_memory      = mock_compact_dev_mem;
    dev.iface.get_type        = mock_compact_dev_type;
    dev.iface.get_props       = mock_compact_dev_props;
    dev.iface.get_buffer_type = mock_compact_dev_buft;
    dev.reg                   = &reg;
    dev.context               = &buft_ok;

    buft_ok.device   = &dev;
    buft_fail.device = &dev;

    // 1. no_alloc == true (llama_params_fit path): pending stays live while model is alive,
    //    is unmarked on ~llama_model() even though tensor->buffer == dummy_buf != nullptr,
    //    and ~llama_model_loader() never dereferences freed tensor metadata (zero UAF).
    {
        mock_compact_state st;
        g_mock_compact = &st;
        llama_model_params mp = llama_model_default_params();
        mp.use_mmap = false;
        mp.no_alloc = true;

        {
            std::vector<std::string> splits;
            llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr, false, false, false, false, nullptr, nullptr);
            ml.no_alloc = true;
            ggml_tensor * moved_t = nullptr;
            {
                auto model = std::make_unique<compact_probe_model>(mp, &buft_ok, nullptr);
                model->load_hparams(ml);
                model->load_vocab(ml);
                model->load_tensors(ml);
                moved_t = model->marked_ok;
                require(moved_t != nullptr && moved_t->buffer != nullptr, "no_alloc dummy buffer must be assigned");
                require(st.pending.size() == 1 && st.pending.count(moved_t) == 1,
                        "no_alloc pending marker must stay live until ~llama_model()");
            } // model destroyed BEFORE ml (matching llama_model_load() stack order)
            st.freed.insert(moved_t);
            require(st.pending.empty(), "no_alloc pending marker leaked across ~llama_model()");
            require(st.unmark_calls == 1 && st.uaf_hits == 0, "expected single clean unmark in ~llama_model()");
        } // ~llama_model_loader() runs here: must not touch moved_t
        require(st.pending.empty() && st.unmark_calls == 1 && st.uaf_hits == 0,
                "~llama_model_loader() touched freed moved tensor under no_alloc");
        g_mock_compact = nullptr;
    }
    g_mock_compact = nullptr;

    // 2. Mid-load allocation failure after buft_ok moved to model while buft_fail remains in ml.ctx_map:
    //    destroying model BEFORE ml must cause zero UAF and leave zero leaked pending markers.
    {
        mock_compact_state st;
        g_mock_compact = &st;
        llama_model_params mp = llama_model_default_params();
        mp.use_mmap = false;
        mp.no_alloc = false;

        ggml_tensor * moved_t = nullptr;
        ggml_tensor * unmoved_t = nullptr;
        {
            std::vector<std::string> splits;
            llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr, false, false, false, false, nullptr, nullptr);
            {
                auto model = std::make_unique<compact_probe_model>(mp, &buft_ok, &buft_fail);
                model->load_hparams(ml);
                model->load_vocab(ml);
                bool threw = false;
                try {
                    model->load_tensors(ml);
                } catch (const std::runtime_error &) {
                    threw = true;
                }
                require(threw, "expected mid-load allocation failure on buft_fail");
                moved_t   = model->marked_ok;
                unmoved_t = model->marked_fail;
                require(st.pending.count(moved_t) == 0, "buft_ok pending marker must already be consumed");
                require(st.pending.count(unmoved_t) == 1, "buft_fail pending marker must await ~llama_model_loader()");
            } // model destroyed BEFORE ml
            st.freed.insert(moved_t);
        } // ~llama_model_loader() runs here: must unmark unmoved_t and never touch moved_t
        require(st.pending.empty(), "mid-load unwind leaked pending marker");
        require(st.uaf_hits == 0, "UAF detected in ~llama_model_loader()");
        g_mock_compact = nullptr;
    }
}
} // namespace

int main() {
    llama_backend_init();
    try {
        setenv("LLAMA_MOE_L0_LUT_PREFETCH", "1", 1);
        reject_invalid_raw_packs();
        const auto ref = run(false, false, false, false);
        auto compare = [](const trace & ref, const trace & out) {
            require(out.ids == ref.ids, "expert IDs");
            require(max_abs_diff(out.weights, ref.weights) < 1e-6, "router weights");
            require(max_abs_diff(out.routed, ref.routed) < 1e-6, "expert outputs");
            require(max_abs_diff(out.logits, ref.logits) < 1e-6, "logits");
        };
        compare(ref, run(true, false, false, false, -1, E, false, false, 1));
        compare(ref, run(true, false, false, false, -1, E, false, true));
        compare(ref, run(true, false, false, false, -1, E, true));
        compare(ref, run(true, false, true, true));
        compare(ref, run(true, false, true, true, -1, E, true));
        compare(ref, run(true, true, false, false));
        compare(ref, run(true, true, false, false, -1, E, true));
        // A full prefill bank is legal for 64 experts under the 32 slots
        // per routed layer limit. The 256-expert variant must fall back.
        compare(run(false, false, false, false, -1, 64), run(true, false, false, true, -1, 64));
        test_full_resident_identity_and_shrink();
        test_pending_compact_no_alloc_and_unwind();
        const int expert = ref.ids[TRUNK * 3 * K]; // first decode token, first routed layer
        const auto adapted = run(false, false, false, false, expert);
        require(max_abs_diff(adapted.logits, ref.logits) > 1e-6, "inactive LoRA");
        compare(adapted, run(true, false, true, false, expert));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "adapter A: %s\n", e.what());
        return 1;
    }
    llama_backend_free();
    std::puts("ok   MoE fixture A: split, inverse order, fused, dynamic slabs, LoRA, full-resident identity and cancellation");
}
