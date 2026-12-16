// Test-only adapter. Reuse LLAMA tensor names and metadata, without changing
// the production model registry or adding a test hook to the loader.
#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-graph.h"
#include "moe-fixture-common.h"
#include "llama-cpp.h"
#include "llama-context.h"
#include "llama-adapter.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "llama-moe-slot.h"
#include "llama-moe-env.h"
#include "llama-moe-experts.h"
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>

namespace {
using namespace moe_fixture;
using namespace llama_moe;
constexpr int D = 16, F = 12, E = 256, K = 8, V = 32, TRUNK = 7;

void require(bool ok, const std::string & why) {
    if (!ok) throw std::runtime_error(why);
}

struct interleaved : llama_model_base {
    explicit interleaved(const llama_model_params & p) : llama_model_base(p) { arch = LLM_ARCH_LLAMA; }

    static moe_model_registration registration() {
        auto reg = qwen_hybrid_registration(LLM_ARCH_LLAMA);
        reg.spec.hybrid_gdn = false;
        moe_layer_decl dense;
        dense.ffn = moe_layer_ffn::MOE_LAYER_FFN_DENSE;
        dense.has_gate = dense.has_router = false;
        for (int i : {0, 1, 3, 5}) reg.overrides.emplace_back(i, dense);
        return reg;
    }

    const std::vector<int32_t> * moe_prediction_edges(int source) const override {
        static const std::vector<int32_t> from2{4, 6}, from4{6};
        return source == 2 ? &from2 : source == 4 ? &from4 : nullptr;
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
            if (moe_layer_info(i)->ffn == moe_layer_ffn::MOE_LAYER_FFN_DENSE) {
                l.ffn_up = create_tensor(tn(LLM_TENSOR_FFN_UP, "weight", i), {D, D}, 0);
            } else {
                l.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {D, hparams.n_expert}, 0);
                l.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", i), {D, 1}, 0);
                l.ffn_up_shexp = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP, "weight", i), {D, D}, 0);
            }
        }
        load_routed_expert_tensors(loader, TRUNK + 1, TRUNK, 0);
    }

    struct graph : llm_graph_context {
        graph(const interleaved & m, const llm_graph_params & p) : llm_graph_context(p) {
            auto * x = build_inp_embd(m.tok_embd);
            for (int i = 0; i < TRUNK; ++i) {
                const auto & l = m.layers[i];
                if (l.ffn_up) {
                    x = ggml_add(ctx0, x, build_lora_mm(l.ffn_up, x));
                    continue;
                }
                auto * logits = build_expert_lookahead(m, x, i, TRUNK, l.ffn_gate_inp);
                const auto w = moe_routed_views(m, i, x);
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
    LLM_KV kv(LLM_ARCH_LLAMA);
    b.set_str("general.architecture", "llama");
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
        {"layout", "layer_major_expert"}, {"model", {{"arch", "llama"}, {"expert_count", experts}, {"expert_used_count", K}}}};
    // Non-self-inverse permutation. Never put a logical expert at its own offset.
    std::vector<int> order(experts);
    for (int i = 0; i < experts; ++i) order[i] = (i + (inverse ? experts - 17 : 17)) % experts;
    doc["expert_order"]["direction"] = inverse ? "logical_to_position" : "position_to_logical";
    for (int i = 0; i < TRUNK; ++i) {
        auto name = [i](std::string role) { return "blk." + std::to_string(i) + ".ffn_" + role + ".weight"; };
        if (!i || i % 2) {
            add(name("up"), D, D);
            continue;
        }
        add(name("gate_inp"), D, experts);
        add(name("gate_inp_shexp"), D, 1);
        add(name("up_shexp"), D, D);
        const auto gate = gen_matrix(name("gate_exps"), D, F, experts);
        const auto up = gen_matrix(name("up_exps"), D, F, experts);
        const auto down = gen_matrix(name("down_exps"), F, D, experts);
        const std::string shard = "expert" + std::to_string(i) + ".bin";
        // Padding is in float words. Prefix/suffix bytes are legal raw record padding.
        const size_t lead = padding ? 32 : 0;
        const size_t gap = padding == 2 ? 32 : 0;
        const size_t stride = 3 * D * F + 2*lead + gap;
        std::vector<float> data(experts * stride);
        auto role = [&](const char * key, int a, int c, size_t offset, const std::vector<float> & w) {
            if (!external) {
                require(b.add_f32(name(key).c_str(), {a, c, experts}, w), key);
                return;
            }
            offset += lead + (offset >= D*F ? gap : 0);
            // CPU has no alloc-only buffer. Poison the placeholder so a direct fallback fails.
            require(b.add_f32(name(key).c_str(), {a, c, experts}, std::vector<float>(w.size(), -1.f)), key);
            for (int pos = 0; pos < experts; ++pos) {
                std::copy_n(w.data() + ((pos + 17) % experts) * a * c, a * c, data.data() + pos * stride + offset);
            }
            doc["entries"].push_back({{"layer", i}, {"tensor_family", "ffn_" + std::string(key)},
                {"tensor_name", name(key)}, {"quant_type", "F32"}, {"shape", {a, c, experts}},
                {"exact_byte_length", experts*a*c*4}, {"bytes_per_expert", a*c*4}, {"repacked_file", shard},
                {"repacked_offset", offset*4}, {"expert_stride", stride*4}});
        };
        if (fused) {
            role("gate_up_exps", D, 2*F, 0, make_fused_gate_up(gate, up, D, F, experts));
        } else {
            role("gate_exps", D, F, 0, gate);
            role("up_exps", D, F, D*F, up);
        }
        role("down_exps", F, D, 2*D*F, down);
        if (external) {
            doc["expert_order"]["orders"][std::to_string(i)] = order;
            require(write_file(tmp.file(shard.c_str()), data.data(), data.size()*4), shard);
        }
    }
    // MTP controls its own GGUF weights even if every trunk layer is external.
    for (const auto * role : {"gate_exps", "up_exps", "down_exps"}) {
        const std::string name = "blk." + std::to_string(TRUNK) + ".ffn_" + role + ".weight";
        const bool down = role[0] == 'd';
        require(b.add_f32(name.c_str(), {down ? F : D, down ? D : F, experts},
                std::vector<float>(size_t(D*F)*experts, 0.25f)), name);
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
            return name.size() == prefix.size()+1 && name.compare(0, prefix.size(), prefix) == 0;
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
                auto * a = reinterpret_cast<const int32_t *>(data);
                tr.ids.insert(tr.ids.end(), a, a + t->ne[0]);
            } else {
                auto * a = reinterpret_cast<const float *>(data);
                auto & v = weights ? tr.weights : tr.routed;
                v.insert(v.end(), a, a + t->ne[0]);
            }
        }
        return true;
    }
};

// Exercise real L0 observations without relying on which backend happens to
// synchronize each graph. Reuse the ledger across drains to cover slot reuse.
void check_step_history(const interleaved & model) {
    llama_moe_slot_runtime slots(model, 16);
    step_ledger<3> ledger;
    ggml_context_ptr ctx(ggml_init({65536, nullptr, true}));
    auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, K, 2);
    auto * mapped = ggml_dup_tensor(ctx.get(), ids);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    require(buf != nullptr, "history buffer");
    auto finish = [&](step_result & s) {
        slots.finish_graph_step(s.epoch, s.committed, s.runtime);
    };
    for (bool delayed : {false, true}) {
        for (bool cancel_last : {false, true}) {
            const auto before = slots.counters_snapshot().l0_updates;
            for (int i = 0; i < 3; ++i) {
                const int32_t tokens[] = {2*i+1, 2*i+2};
                slots.begin_ubatch(tokens, tokens, 2);
                auto * s = ledger.begin();
                require(s && !slots.begin_graph_step(s->epoch, 2), "unexpected stage 2");
                for (int layer : {2, 4, 6}) {
                    std::iota(static_cast<int32_t *>(ids->data), static_cast<int32_t *>(ids->data) + 2*K, layer + 2*i*K);
                    slots.process(layer, ids, mapped, false);
                }
                require(!slots.required_io_error_count(), "history read");
                s->note_submitted(GGML_STATUS_SUCCESS);
                if (cancel_last && i == 2) s->note_eval(false, false);
                slots.capture_step_state(s->runtime);
                if (!delayed) ledger.settle_ready(true, finish);
            }
            if (delayed) require(slots.counters_snapshot().l0_updates == before, "premature L0 publish");
            ledger.settle_ready(true, finish);
            require(slots.counters_snapshot().l0_updates - before == (cancel_last ? 4 : 6), "lost L0 updates");
        }
    }
}

trace run(bool external, bool fused, bool inverse, bool prefetch, int expert = -1, int experts = E,
          bool dynamic = false, bool change_after_load = false, int padding = 0) {
    TempDir tmp("moe-adapter-a");
    const auto path = make_model(tmp, external, fused, inverse, experts, padding);
    const bool dual_bank = prefetch && experts <= 3*32;
    const auto pack = tmp.path.string();
    // Also request splitting on fused and LoRA paths. Their fallback must
    // complete all reads even though the global split option is set.
    const bool pinned = dynamic && fused;
    if (pinned) require(write_text(tmp.file("pins"), "-1\n-1\n0,1,2,3\n"), "pin table");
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
    interleaved m(mp);
    const auto reg = interleaved::registration();
    const auto preflight = moe_model_declare(m.arch, {TRUNK+1, 1, (uint32_t) experts, K, D, F}, &reg);
    if (external && (inverse || fused)) {
        loader.moe_catalog = std::make_shared<llama_moe_experts>(pack.c_str(), nullptr);
        const auto plan = loader.moe_catalog->compile_execution(preflight);
        require(bool(paging_rejection(plan)) == fused, "paging admission");
        const auto layout = loader.moe_catalog->plan_layout(preflight, std::vector<ggml_backend_dev_t>(TRUNK));
        require(layout.groups.size() == (fused ? 2u : 3u) && layout.slot_bytes == 3*3*D*F*4 &&
                layout.layer_bytes.size() == 3 && layout.layer_bytes.count(6), "preflight layout");
    }
    m.load_hparams(loader, &reg);
    for (int i = 0; i <= TRUNK; ++i) {
        const auto * actual = m.moe_layer_info(i);
        const auto & expected = preflight.layers[i];
        require(actual && actual->ffn == expected.ffn && actual->stage == expected.stage &&
                actual->allowed_layouts == expected.allowed_layouts, "adapter differs from preflight");
    }
    m.load_vocab(loader);
    m.load_stats(loader);
    require(m.load_tensors(loader), "tensor load");
    const auto * mtp = m.layers[TRUNK].ffn_down_exps;
    if (change_after_load) check_step_history(m);
    require(mtp && mtp->ne[2] == experts && ggml_get_f32_1d(mtp, D*F*experts-1) == 0.25f,
            "MTP weights were virtualized or left unloaded");
    if (external) {
        require(m.moe_layer_execution(TRUNK) && !m.moe_layer_execution(TRUNK)->slots, "MTP entered trunk slot plan");
        require(m.moe_layer_execution(0) && !m.moe_layer_execution(0)->slots, "dense layer entered slot plan");
        const auto * execution = m.moe_layer_execution(2);
        require(execution && execution->slots && execution->standard_split == !fused &&
                execution->paging == !fused && m.moe_paging_supported() == !fused, "manifest execution plan");
        const auto widths = m.moe_layer_windows();
        require(widths == std::vector<int32_t>({0, 0, 20, 0, 21, 0, 22, 0}), "interleaved windows");
    }

    if (external && change_after_load) {
        setenv("LLAMA_MOE_DECODE_WINDOW", "0", 1);
        setenv("LLAMA_MOE_LAYER_WINDOWS", "", 1);
        setenv("LLAMA_MOE_DYNAMIC_WINDOW", "1", 1);
        setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "1", 1);
        setenv("LLAMA_MOE_PREFILL_BANKS", "2", 1);
        setenv("LLAMA_MOE_MATMUL_SPLIT", "0", 1);
        setenv("LLAMA_MOE_IO_THREADS", "1", 1);
        require(m.moe_decode_window() == 24 && !m.moe_dynamic_window(), "model configuration changed after load");
        require(m.moe_layer_windows() == std::vector<int32_t>({0, 0, 20, 0, 21, 0, 22, 0}), "layer windows changed after load");
        require(m.moe_prefetch_slots() == 0 && m.moe_prefill_banks() == 1, "allocation configuration changed after load");
        require(m.moe_config().matmul_split == 3 && m.moe_config().io_threads == 2, "slot configuration not captured at load");
        interleaved next(mp);
        require(next.moe_config().decode_window_raw == "0" && next.moe_config().dynamic_window &&
                next.moe_config().io_threads == 1, "new model did not capture new settings");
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
        adapter.ab_map.emplace("blk.2.ffn_up_exps.weight", llama_adapter_lora_weight{a, b});
        auto * ptr = &adapter;
        float scale = 1;
        require(llama_set_adapters_lora(ctx.get(), &ptr, 1, &scale) == 0, "activate LoRA");
    }
    // A preallocated arena for layer 2 is handed to the coldest full
    // window (layer 6). Both layers must still use their own experts.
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
    require(tr.ids.size() == 3*5*K && tr.weights.size() == tr.ids.size() &&
            tr.routed.size() == 3*5*D && tr.logits.size() == 5*V, "missing graph observations");
    const bool split = external && !fused && expert < 0 && !prefetch;
    if (prefetch) {
        std::printf("prefill A/B %d/%d active %d/%d, decode A/B %d/%d active %d/%d\n",
            tr.pf_a, tr.pf_b, tr.pf_ready, tr.pf_patch, tr.dec_a, tr.dec_b, tr.dec_hits, tr.dec_misses);
        if (dual_bank) require(tr.pf_a == 3 && tr.pf_b == 3 && tr.pf_ready + tr.pf_patch == 3*3*K, "prefill split");
        require(tr.dec_a == 6 && tr.dec_b == 6 && tr.dec_hits + tr.dec_misses == 3*2*K, "decode split");
    }
    const int expected = split ? 6 : 0;
    require(tr.split_a == expected && tr.split_b == expected, "wrong rank split path");
    if (split) {
        tr.cancel = true;
        std::string err;
        std::vector<float> logits;
        require(!decode_all_logits(ctx.get(), &m, {9}, pos, logits, err), "ignored cancellation");
        tr.cancel = false;
        require(decode_all_logits(ctx.get(), &m, {9}, pos, logits, err), err);
        tr.ids.resize(3*5*K);
        tr.weights.resize(3*5*K);
        tr.routed.resize(3*5*D);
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
            for (auto * point : {"LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "LLAMA_MOE_TEST_FAIL_BIND"}) {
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
        const int32_t widths[] = {0, 0, 20, 0, 21, 0, 23, 0};
        setenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE", "1", 1);
        const int failed = llama_moe_resize_window_layers(ctx.get(), widths, TRUNK + 1);
        unsetenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
        require(failed != 0 && llama_moe_window_width(ctx.get()) == 22 &&
                llama_moe_window_generation(ctx.get()) == generation,
                "failed partial resize changed the published window");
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
            const int32_t limits[] = {0, 0, 24, 0, 24, 0, 20, 0};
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
    const auto reg = interleaved::registration();
    const auto decl = moe_model_declare(LLM_ARCH_LLAMA, {TRUNK+1, 1, E, K, D, F}, &reg);
    std::filesystem::copy_file(tmp.file("expert2.bin"), tmp.file("separate.bin"));
    for (int mutation : {0, 1, 2}) {
        auto doc = original;
        if (mutation == 0) doc["entries"][1]["repacked_file"] = "separate.bin";
        if (mutation == 1) doc["entries"][1]["repacked_offset"] = 0;
        if (mutation == 2) doc["entries"][1]["tensor_name"] = "blk.2.ffn_down_exps.wrong";
        require(write_text(manifest, doc.dump()), "bad manifest write");
        bool rejected = false;
        try { llama_moe_experts(tmp.path.c_str(), nullptr).compile_execution(decl); }
        catch (const std::runtime_error &) { rejected = true; }
        require(rejected, "invalid raw pack accepted");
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
        bool gap_rejected = false;
        try { (void) run(true, false, false, false, -1, E, false, false, 2); }
        catch (const std::runtime_error & e) {
            gap_rejected = std::string(e.what()).find("expert families require one file") != std::string::npos;
        }
        require(gap_rejected, "raw family gap accepted");
        compare(ref, run(true, false, false, false, -1, E, false, true));
        compare(ref, run(true, false, false, false, -1, E, true));
        compare(ref, run(true, false, true, true));
        compare(ref, run(true, false, true, true, -1, E, true));
        compare(ref, run(true, true, false, false));
        compare(ref, run(true, true, false, false, -1, E, true));
        // A full prefill bank is legal for 64 experts under the 32 slots
        // per routed layer limit. The 256-expert variant must fall back.
        compare(run(false, false, false, false, -1, 64), run(true, false, false, true, -1, 64));
        const int expert = ref.ids[3*3*K]; // first decode token, first routed layer
        const auto adapted = run(false, false, false, false, expert);
        require(max_abs_diff(adapted.logits, ref.logits) > 1e-6, "inactive LoRA");
        compare(adapted, run(true, false, true, false, expert));
    } catch (const std::exception & e) {
        std::fprintf(stderr, "adapter A: %s\n", e.what());
        return 1;
    }
    llama_backend_free();
    std::puts("ok   interleaved MoE GGUF, split, inverse order, fused and cancellation");
}
