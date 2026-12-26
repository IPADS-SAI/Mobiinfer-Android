// ARCH-04 + ARCH-07 host regression tests:
// 1. Real MoE custom-op callback C-boundary exception containment and recovery
//    across pure-C ggml-cpu.c for:
//    - map_custom (standard demand slot mapping)
//    - map_custom_deferred (LLAMA_MOE_MATMUL_SPLIT=3)
//    - map_custom_decode_a / map_custom_decode_b (LLAMA_MOE_DECODE_SPLIT_OVERLAP=1)
// 2. Multi-threaded LLAMA_MOE_DUMMY_READ=1 (mode == 1) thread_local scratch
//    concurrent stress (no shared static std::vector<uint8_t> heap race).
// 3. Pure-C ggml-cpu GGML_OP_MUL_MAT_ID with op_params[0] == 0 and -1 masked
//    slot IDs (no GGML_ASSERT abort, deterministic zero output).
// 4. ggml_backend_load_all_from_path C-ABI exception containment on missing
//    and unreadable directories.

#include "llama-model.h"
#include "llama-model-loader.h"
#include "llama-graph.h"
#include "moe-fixture-common.h"
#include "llama-cpp.h"
#include "llama-context.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "llama-moe-slot.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace moe_fixture;

constexpr int D = 16;
constexpr int F = 12;
constexpr int E = 64;
constexpr int K = 8;
constexpr int V = 32;
constexpr int TRUNK = 3;

void require(bool ok, const std::string & why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}

void reset_moe_env() {
    static const char * const vars[] = {
        "LLAMA_MOE_DECODE_WINDOW",
        "LLAMA_MOE_DYNAMIC_WINDOW",
        "LLAMA_MOE_LAYER_WINDOWS",
        "LLAMA_MOE_LOOKAHEAD_PREFETCH",
        "LLAMA_MOE_LOOKAHEAD_HORIZON",
        "LLAMA_MOE_IO_THREADS",
        "LLAMA_MOE_SHARED_DECODE",
        "LLAMA_MOE_MATMUL_SPLIT",
        "LLAMA_MOE_WINDOW_MAX_ROWS",
        "LLAMA_MOE_DECODE_SPLIT_OVERLAP",
        "LLAMA_MOE_PREFILL_BANKS",
        "LLAMA_MOE_PREFILL_PREFETCH",
        "LLAMA_MOE_PREFILL_SPLIT",
        "LLAMA_MOE_EXPERT_READY",
        "LLAMA_MOE_OWNERSHIP_GROUP",
        "LLAMA_MOE_SLAB_EXPERIMENT",
        "LLAMA_MOE_SLAB_POOL",
        "LLAMA_MOE_SLAB_FALLBACK_W",
        "LLAMA_MOE_SLAB_POOL_PREALLOC",
        "LLAMA_MOE_PREWARM",
        "LLAMA_MOE_PREWARM_PIN",
        "LLAMA_MOE_LIVE_UNION",
        "LLAMA_MOE_MERGE_READS",
        "LLAMA_MOE_MERGE_PREFETCH",
        "LLAMA_MOE_DUMMY_READ",
        "LLAMA_MOE_SKIP_READ",
        "LLAMA_MOE_O_DIRECT",
        "LLAMA_MOE_VERIFY_CRC",
        "LLAMA_MOE_TEST_FAIL_DEFER_ALLOC",
    };
    for (const char * v : vars) {
        unsetenv(v);
    }
    setenv("LLAMA_MOE_O_DIRECT", "0", 1);
    setenv("LLAMA_MOE_MERGE_READS", "0", 1);
    setenv("LLAMA_MOE_VERIFY_CRC", "0", 1);
}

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

    struct graph : llm_graph_context {
        graph(const synthetic_moe & m, const llm_graph_params & p) : llm_graph_context(p) {
            auto * x = build_inp_embd(m.tok_embd);
            for (int i = 0; i < TRUNK; ++i) {
                const auto & l = m.layers[i];
                auto * logits = build_expert_lookahead(m, x, i, TRUNK, l.ffn_gate_inp);
                const bool use_dec_window = use_moe_decode_window(x);
                const auto w = moe_routed_views(m, i, use_dec_window);
                auto * out = build_moe_ffn(
                    x, l.ffn_gate_inp, w.up, w.gate, w.down, nullptr,
                    n_expert, n_expert_used, LLM_FFN_SILU, true, 1.0f,
                    LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, i, logits, w.gate_up);
                auto * gate   = ggml_sigmoid(ctx0, build_lora_mm(l.ffn_gate_inp_shexp, x));
                auto * shared = ggml_mul(ctx0, build_lora_mm(l.ffn_up_shexp, x), gate);
                x = ggml_add(ctx0, x, ggml_add(ctx0, out, shared));
            }
            if (auto * ids = build_inp_out_ids()) {
                x = ggml_get_rows(ctx0, x, ids);
            }
            res->t_embd = x;
            res->t_logits = build_lora_mm(m.output, x);
            ggml_build_forward_expand(gf, res->t_logits);
        }
    };

    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params & p) const override {
        return std::make_unique<graph>(*this, p);
    }
};

struct ExternalFixture {
    std::string gguf_path;
    std::string pack_dir;
    std::vector<std::string> shard_paths;
    std::vector<std::vector<uint8_t>> shard_bytes;
};

ExternalFixture build_external_fixture(const TempDir & tmp) {
    ExternalFixture out;
    out.pack_dir = tmp.path.string();

    GgufBuilder b;
    LLM_KV kv(LLM_ARCH_QWEN35MOE);
    b.set_str("general.architecture", "qwen35moe");
    b.set_str("tokenizer.ggml.model", "no_vocab");
    auto set = [&](llm_kv key, int value) { b.set_u32(kv(key).c_str(), (uint32_t) value); };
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

    auto add = [&](const std::string & name, int a, int c) {
        require(b.add_f32(name.c_str(), { a, c }, gen_matrix(name, a, c)), name);
    };
    add("token_embd.weight", D, V);
    add("output.weight", D, V);

    nlohmann::json doc = {
        { "schema_version", 1 },
        { "experts_kind", "omni_moe_gguf" },
        { "layout", "layer_major_expert" },
        { "model", { { "arch", "qwen35moe" }, { "expert_count", E }, { "expert_used_count", K } } },
    };
    std::vector<int> order(E);
    for (int i = 0; i < E; ++i) {
        order[(size_t) i] = (i + 7) % E;
    }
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
        const size_t stride = 3u * (size_t) D * (size_t) F;
        std::vector<float> data((size_t) E * stride, 0.0f);

        auto role = [&](const char * key, int a, int c, size_t offset, const std::vector<float> & w) {
            require(b.add_f32(name(key).c_str(), { a, c, E }, std::vector<float>(w.size(), -1.0f)), key);
            for (int pos = 0; pos < E; ++pos) {
                const int logical = (pos + 7) % E;
                std::copy_n(
                    w.data() + (size_t) logical * (size_t) a * (size_t) c,
                    (size_t) a * (size_t) c,
                    data.data() + (size_t) pos * stride + offset);
            }
            doc["entries"].push_back({
                { "layer", i },
                { "tensor_family", "ffn_" + std::string(key) },
                { "tensor_name", name(key) },
                { "quant_type", "F32" },
                { "shape", { a, c, E } },
                { "exact_byte_length", (size_t) E * (size_t) a * (size_t) c * 4u },
                { "bytes_per_expert", (size_t) a * (size_t) c * 4u },
                { "repacked_file", shard },
                { "repacked_offset", offset * 4u },
                { "expert_stride", stride * 4u },
            });
        };
        role("gate_exps", D, F, 0, gate);
        role("up_exps", D, F, (size_t) D * (size_t) F, up);
        role("down_exps", F, D, 2u * (size_t) D * (size_t) F, down);

        doc["expert_order"]["orders"][std::to_string(i)] = order;
        const std::string shard_path = tmp.file(shard.c_str());
        require(write_file(shard_path, data.data(), data.size() * sizeof(float)), shard);
        out.shard_paths.push_back(shard_path);
        const auto * raw = reinterpret_cast<const uint8_t *>(data.data());
        out.shard_bytes.emplace_back(raw, raw + data.size() * sizeof(float));
    }

    for (const auto * role : { "gate_exps", "up_exps", "down_exps" }) {
        const std::string name = "blk." + std::to_string(TRUNK) + ".ffn_" + role + ".weight";
        const bool down = role[0] == 'd';
        require(b.add_f32(name.c_str(), { down ? F : D, down ? D : F, E },
                          std::vector<float>((size_t) D * (size_t) F * (size_t) E, 0.25f)), name);
    }

    require(write_text(tmp.file("manifest.json"), doc.dump()), "manifest");
    out.gguf_path = tmp.file("fixture.gguf");
    require(b.write(out.gguf_path), "GGUF write");
    return out;
}

bool write_same_inode(const std::string & path, const std::vector<uint8_t> & bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_TRUNC);
    if (fd < 0) {
        return false;
    }
    size_t off = 0;
    bool ok = true;
    while (off < bytes.size()) {
        const ssize_t n = ::write(fd, bytes.data() + off, bytes.size() - off);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            ok = false;
            break;
        }
        off += (size_t) n;
    }
    if (ok && ::fsync(fd) != 0) {
        ok = false;
    }
    if (::close(fd) != 0) {
        ok = false;
    }
    return ok;
}

bool truncate_same_inode(const std::string & path, off_t new_size) {
    if (::truncate(path.c_str(), new_size) != 0) {
        return false;
    }
    const int fd = ::open(path.c_str(), O_WRONLY);
    if (fd >= 0) {
        (void) ::fsync(fd);
        ::close(fd);
    }
    return true;
}

struct LoadedSession {
    std::unique_ptr<synthetic_moe> model;
    llama_context_ptr ctx;
};

LoadedSession open_session(const ExternalFixture & fx, int32_t slot_bank = 32, int32_t n_threads = 2) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_mmap = false;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.moe_experts_path = fx.pack_dir.c_str();
    mp.moe_slot_bank = slot_bank;

    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, fx.gguf_path, splits,
                              nullptr, false, false, false, false, nullptr, nullptr);
    auto m = std::make_unique<synthetic_moe>(mp);
    m->load_hparams(loader);
    m->load_vocab(loader);
    m->load_stats(loader);
    require(m->load_tensors(loader), "load_tensors failed");

    auto cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.offload_kqv = false;
    cp.op_offload = false;

    llama_context_ptr ctx(llama_init_from_model(m.get(), cp));
    require(ctx != nullptr, "llama_init_from_model failed");
    return { std::move(m), std::move(ctx) };
}

std::vector<float> run_sequence(llama_context * ctx, llama_model * model) {
    std::vector<float> all;
    int32_t pos = 0;
    for (const std::vector<llama_token> & batch : { std::vector<llama_token>{ 3, 19, 7 }, { 2 }, { 4 } }) {
        std::vector<float> logits;
        std::string err;
        require(decode_all_logits(ctx, model, batch, pos, logits, err), err);
        all.insert(all.end(), logits.begin(), logits.end());
        pos += (int32_t) batch.size();
    }
    return all;
}

int32_t decode_expect_no_throw(llama_context * ctx, const std::vector<llama_token> & tokens, int32_t pos_start,
                               bool & threw) {
    threw = false;
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    batch.n_tokens = (int32_t) tokens.size();
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i]    = tokens[i];
        batch.pos[i]      = pos_start + (int32_t) i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]   = 1;
    }
    int32_t rc = 0;
    try {
        rc = llama_decode(ctx, batch);
    } catch (...) {
        threw = true;
    }
    llama_batch_free(batch);
    return rc;
}

void clear_kv(llama_context * ctx) {
    if (auto * mem = llama_get_memory(ctx)) {
        llama_memory_clear(mem, false);
    }
}

void test_map_custom_short_read_and_recovery(const ExternalFixture & fx, const std::vector<float> & golden) {
    std::printf("[case 1] map_custom short-read C-boundary containment + recovery\n");
    reset_moe_env();
    setenv("LLAMA_MOE_DECODE_WINDOW", "0", 1);
    setenv("LLAMA_MOE_MATMUL_SPLIT", "0", 1);
    setenv("LLAMA_MOE_IO_THREADS", "2", 1);

    auto s = open_session(fx, /*slot_bank=*/32);
    require(truncate_same_inode(fx.shard_paths[0], 64), "truncate shard 0");

    bool threw = false;
    const int32_t rc = decode_expect_no_throw(s.ctx.get(), { 3, 19, 7 }, 0, threw);
    require(!threw, "case 1: exception escaped pure-C custom-op boundary");
    require(rc < 0, "case 1: expected llama_decode rc < 0, got " + std::to_string(rc));

    llama_synchronize(s.ctx.get());
    require(write_same_inode(fx.shard_paths[0], fx.shard_bytes[0]), "restore shard 0");
    clear_kv(s.ctx.get());

    const auto recovered = run_sequence(s.ctx.get(), s.model.get());
    const double diff = max_abs_diff(recovered, golden);
    require(diff < 1e-5, "case 1: recovered logits diverged, max_abs_diff=" + std::to_string(diff));
    std::printf("  PASS (rc=%d, threw=0, recovery_max_diff=%.3e)\n", (int) rc, diff);
}

void test_deferred_split_short_read_and_recovery(const ExternalFixture & fx, const std::vector<float> & golden) {
    std::printf("[case 2] map_custom_deferred (MATMUL_SPLIT=3) containment + recovery\n");
    reset_moe_env();
    setenv("LLAMA_MOE_DECODE_WINDOW", "32", 1);
    setenv("LLAMA_MOE_WINDOW_MAX_ROWS", "4", 1);
    setenv("LLAMA_MOE_MATMUL_SPLIT", "3", 1);
    setenv("LLAMA_MOE_IO_THREADS", "2", 1);

    auto s = open_session(fx, /*slot_bank=*/32);
    require(truncate_same_inode(fx.shard_paths[1], 64), "truncate shard 1");

    bool threw = false;
    const int32_t rc = decode_expect_no_throw(s.ctx.get(), { 3, 19, 7 }, 0, threw);
    require(!threw, "case 2: exception escaped map_custom_deferred C boundary");
    require(rc < 0, "case 2: expected llama_decode rc < 0, got " + std::to_string(rc));

    llama_synchronize(s.ctx.get());
    require(write_same_inode(fx.shard_paths[1], fx.shard_bytes[1]), "restore shard 1");
    clear_kv(s.ctx.get());

    const auto recovered = run_sequence(s.ctx.get(), s.model.get());
    const double diff = max_abs_diff(recovered, golden);
    require(diff < 1e-5, "case 2: recovered logits diverged, max_abs_diff=" + std::to_string(diff));
    std::printf("  PASS (rc=%d, threw=0, recovery_max_diff=%.3e)\n", (int) rc, diff);
}

void test_decode_split_overlap_short_read_and_recovery(const ExternalFixture & fx, const std::vector<float> & golden) {
    std::printf("[case 3] map_custom_decode_a/b (DECODE_SPLIT_OVERLAP=1) containment + recovery\n");
    reset_moe_env();
    setenv("LLAMA_MOE_DECODE_WINDOW", "12", 1);
    setenv("LLAMA_MOE_WINDOW_MAX_ROWS", "1", 1);
    setenv("LLAMA_MOE_DECODE_SPLIT_OVERLAP", "1", 1);
    setenv("LLAMA_MOE_EXPERT_READY", "1", 1);
    setenv("LLAMA_MOE_MATMUL_SPLIT", "0", 1);
    setenv("LLAMA_MOE_IO_THREADS", "2", 1);

    auto s = open_session(fx, /*slot_bank=*/32);
    // Prefill succeeds cleanly first.
    {
        std::vector<float> pf_logits;
        std::string err;
        require(decode_all_logits(s.ctx.get(), s.model.get(), { 3, 19, 7 }, 0, pf_logits, err), err);
    }

    // Now truncate shard 0 and shard 1 before single-token decode so decode phase A/B
    // misses hit a real short read inside the overlapped worker / phase B trampoline.
    require(truncate_same_inode(fx.shard_paths[0], 64), "truncate shard 0");
    require(truncate_same_inode(fx.shard_paths[1], 64), "truncate shard 1");

    bool threw = false;
    int32_t rc = 0;
    int32_t pos = 3;
    for (llama_token tok : { 2, 4, 9, 15, 21, 27 }) {
        rc = decode_expect_no_throw(s.ctx.get(), { tok }, pos++, threw);
        require(!threw, "case 3: exception escaped map_custom_decode_a/b C boundary");
        if (rc < 0) {
            break;
        }
    }
    require(rc < 0, "case 3: expected decode split short-read rc < 0");

    llama_synchronize(s.ctx.get());
    require(write_same_inode(fx.shard_paths[0], fx.shard_bytes[0]), "restore shard 0");
    require(write_same_inode(fx.shard_paths[1], fx.shard_bytes[1]), "restore shard 1");
    clear_kv(s.ctx.get());

    const auto recovered = run_sequence(s.ctx.get(), s.model.get());
    const double diff = max_abs_diff(recovered, golden);
    require(diff < 1e-5, "case 3: recovered logits diverged, max_abs_diff=" + std::to_string(diff));
    std::printf("  PASS (rc=%d, threw=0, recovery_max_diff=%.3e)\n", (int) rc, diff);
}

void test_dummy_read_thread_local_scratch_stress(const ExternalFixture & fx) {
    std::printf("[case 4] LLAMA_MOE_DUMMY_READ=1 multi-threaded thread_local scratch stress\n");
    reset_moe_env();
    setenv("LLAMA_MOE_DECODE_WINDOW", "0", 1);
    setenv("LLAMA_MOE_MATMUL_SPLIT", "0", 1);
    setenv("LLAMA_MOE_DUMMY_READ", "1", 1);
    setenv("LLAMA_MOE_IO_THREADS", "8", 1);

    auto s = open_session(fx, /*slot_bank=*/64, /*n_threads=*/4);
    for (int round = 0; round < 6; ++round) {
        clear_kv(s.ctx.get());
        std::vector<llama_token> batch;
        for (int i = 0; i < 8; ++i) {
            batch.push_back((llama_token) ((round * 5 + i) % V));
        }
        bool threw = false;
        const int32_t rc = decode_expect_no_throw(s.ctx.get(), batch, 0, threw);
        require(!threw, "case 4: dummy read threw");
        require(rc == 0, "case 4: dummy read decode failed rc=" + std::to_string(rc));
    }
    std::printf("  PASS (6 x 8-token batches across 8 IO threads under dummy read)\n");
}

void test_cpu_mul_mat_id_negative_slot_mask() {
    std::printf("[case 5] pure-C ggml-cpu MUL_MAT_ID -1 masked slot with op_params[0]==0\n");
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "ggml_backend_cpu_init failed");

    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    require(ctx != nullptr, "ggml_init failed");

    constexpr int64_t ne00 = 16;
    constexpr int64_t ne01 = 8;
    constexpr int64_t n_exp = 4;
    constexpr int64_t n_used = 4;
    constexpr int64_t n_tok = 2;

    ggml_tensor * as  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, ne00, ne01, n_exp);
    ggml_tensor * b   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, ne00, 1, n_tok);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tok);
    ggml_tensor * bias = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne01, n_exp);
    ggml_tensor * dst = ggml_mul_mat_id(ctx.get(), as, b, ids);
    require(dst->op_params[0] == 0, "expected default non-split op_params[0] == 0");
    ggml_tensor * biased = ggml_add_id(ctx.get(), dst, bias, ids);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu));
    require(buf != nullptr, "alloc cpu tensors failed");

    std::fill_n(static_cast<float *>(as->data), (size_t) ggml_nelements(as), 1.0f);
    std::fill_n(static_cast<float *>(b->data),  (size_t) ggml_nelements(b),  1.0f);
    std::fill_n(static_cast<float *>(bias->data), (size_t) ggml_nelements(bias), 7.0f);
    std::fill_n(static_cast<int32_t *>(ids->data), (size_t) ggml_nelements(ids), -1);
    std::fill_n(static_cast<float *>(dst->data), (size_t) ggml_nelements(dst), 123.0f);
    std::fill_n(static_cast<float *>(biased->data), (size_t) ggml_nelements(biased), 456.0f);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, biased);

    const ggml_status st = ggml_backend_graph_compute(cpu, gf);
    require(st == GGML_STATUS_SUCCESS, "CPU MUL_MAT_ID+ADD_ID with -1 ids returned status=" + std::to_string((int) st));

    const float * out = static_cast<const float *>(dst->data);
    const float * out_b = static_cast<const float *>(biased->data);
    for (int64_t i = 0; i < ggml_nelements(dst); ++i) {
        require(std::isfinite(out[i]) && out[i] == 0.0f,
                "expected masked MUL_MAT_ID output == 0.0f at idx " + std::to_string(i));
        require(std::isfinite(out_b[i]) && out_b[i] == 0.0f,
                "expected masked ADD_ID output == 0.0f at idx " + std::to_string(i));
    }

    ggml_backend_free(cpu);
    std::printf("  PASS (op_params[0]==0, all -1 ids skipped cleanly in MUL_MAT_ID + ADD_ID)\n");
}

void test_backend_reg_unreadable_dir_no_throw() {
    std::printf("[case 6] ggml_backend_load_all_from_path C-ABI no-throw containment\n");
    TempDir tmp("backend-reg-safety");
    const std::string missing = (tmp.path / "does-not-exist").string();
    bool threw = false;
    try {
        ggml_backend_load_all_from_path(missing.c_str());
    } catch (...) {
        threw = true;
    }
    require(!threw, "case 6: ggml_backend_load_all_from_path threw on missing directory");

    if (::geteuid() != 0) {
        const std::string locked = (tmp.path / "unreadable").string();
        require(::mkdir(locked.c_str(), 0700) == 0, "mkdir unreadable");
        require(::chmod(locked.c_str(), 0000) == 0, "chmod 0000");
        try {
            ggml_backend_load_all_from_path(locked.c_str());
        } catch (...) {
            threw = true;
        }
        (void) ::chmod(locked.c_str(), 0700);
        require(!threw, "case 6: ggml_backend_load_all_from_path threw on chmod 0000 directory");
    }
    std::printf("  PASS (no uncaught std::filesystem::filesystem_error)\n");
}

struct TopKObserver {
    int32_t unique_counts[TRUNK] = { 0, 0, 0 };

    static bool observe(ggml_tensor * t, bool ask, void * ud) {
        const char * name = ggml_get_name(t);
        if (!name || std::strncmp(name, "ffn_moe_topk-", 13) != 0) {
            return false;
        }
        if (ask) {
            return true;
        }
        const int layer = std::atoi(name + 13);
        if (layer < 0 || layer >= TRUNK) {
            return true;
        }
        auto * obs = static_cast<TopKObserver *>(ud);
        std::vector<uint8_t> seen(E, 0);
        int32_t uniq = 0;
        for (int64_t row = 0; row < t->ne[1]; ++row) {
            const auto * ids = reinterpret_cast<const int32_t *>(
                static_cast<const uint8_t *>(t->data) + row * t->nb[1]);
            for (int64_t col = 0; col < t->ne[0]; ++col) {
                const int32_t e = ids[col];
                if (e >= 0 && e < E && !seen[(size_t) e]) {
                    seen[(size_t) e] = 1;
                    ++uniq;
                }
            }
        }
        obs->unique_counts[layer] = uniq;
        return true;
    }
};

struct FullBankProbe {
    std::vector<llama_token> tokens;
    std::vector<float>       golden_logits;
    int32_t                  layer0_unique = 0;
};

FullBankProbe find_full_16_slot_batch(const ExternalFixture & fx) {
    reset_moe_env();
    setenv("LLAMA_MOE_DECODE_WINDOW", "0", 1);
    setenv("LLAMA_MOE_MATMUL_SPLIT", "0", 1);
    setenv("LLAMA_MOE_IO_THREADS", "2", 1);

    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_mmap = false;
    mp.use_extra_bufts = false;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.moe_experts_path = fx.pack_dir.c_str();
    mp.moe_slot_bank = 32;

    std::vector<std::string> splits;
    llama_model_loader loader(nullptr, nullptr, nullptr, fx.gguf_path, splits,
                              nullptr, false, false, false, false, nullptr, nullptr);
    auto m = std::make_unique<synthetic_moe>(mp);
    m->load_hparams(loader);
    m->load_vocab(loader);
    m->load_stats(loader);
    require(m->load_tensors(loader), "full-bank probe load_tensors failed");

    TopKObserver obs{};
    auto cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.cb_eval = TopKObserver::observe;
    cp.cb_eval_user_data = &obs;

    llama_context_ptr ctx(llama_init_from_model(m.get(), cp));
    require(ctx != nullptr, "full-bank probe llama_init_from_model failed");

    for (llama_token a = 0; a < V; ++a) {
        for (llama_token b = a + 1; b < V; ++b) {
            clear_kv(ctx.get());
            obs = TopKObserver{};
            std::vector<float> logits;
            std::string err;
            require(decode_all_logits(ctx.get(), m.get(), { a, b }, 0, logits, err), err);
            if (obs.unique_counts[0] == 16 &&
                obs.unique_counts[1] <= 16 &&
                obs.unique_counts[2] <= 16) {
                return { { a, b }, std::move(logits), obs.unique_counts[0] };
            }
        }
    }
    throw std::runtime_error("failed to find a 2-token batch occupying all 16 slots on layer 0");
}

void test_build_pending_slot_overflow_rollback_and_recovery(
        const ExternalFixture & fx,
        const std::vector<float> & golden,
        const FullBankProbe & full_bank) {
    std::printf("[case 7] process_build_pending overflow & first-deferred-alloc rollback + full 16-slot bank recovery\n");
    require(full_bank.layer0_unique == 16, "full-bank probe must occupy all 16 slots on layer 0");

    // 7a: Overflow (> 16 unique experts in 16-slot decode window) with matmul_split=0 and 3.
    for (int matmul_split : { 0, 3 }) {
        reset_moe_env();
        setenv("LLAMA_MOE_DECODE_WINDOW", "16", 1);
        setenv("LLAMA_MOE_WINDOW_MAX_ROWS", "4", 1);
        setenv("LLAMA_MOE_MATMUL_SPLIT", matmul_split ? "3" : "0", 1);
        setenv("LLAMA_MOE_IO_THREADS", "2", 1);

        auto s = open_session(fx, /*slot_bank=*/16);

        // 3 tokens * K=8 selects > 16 unique experts, throwing mid-loop inside
        // process_build_pending AFTER eagerly populating the first 16 slots
        // (and kSlotPending deferred entries when matmul_split=3) before any disk read.
        bool threw = false;
        const int32_t rc = decode_expect_no_throw(s.ctx.get(), { 3, 19, 7 }, 0, threw);
        require(!threw, "case 7a: slot-bank overflow exception escaped pure-C boundary");
        require(rc < 0, "case 7a: expected slot-bank overflow rc < 0, got " + std::to_string(rc));

        llama_synchronize(s.ctx.get());
        clear_kv(s.ctx.get());

        // Verify the SAME context can still use ALL 16 slots in a single graph
        // (no lost kSlotPending slots) and matches the reference logits.
        {
            std::vector<float> fb_logits;
            std::string err;
            require(decode_all_logits(s.ctx.get(), s.model.get(), full_bank.tokens, 0, fb_logits, err),
                    "case 7a full-bank (split=" + std::to_string(matmul_split) + "): " + err);
            const double fb_diff = max_abs_diff(fb_logits, full_bank.golden_logits);
            require(fb_diff < 1e-5,
                    "case 7a full-bank (split=" + std::to_string(matmul_split) +
                    "): logits diverged, max_abs_diff=" + std::to_string(fb_diff));
        }

        clear_kv(s.ctx.get());
        std::vector<float> recovered;
        int32_t pos = 0;
        for (llama_token tok : { 3, 19, 7, 2, 4 }) {
            std::vector<float> logits;
            std::string err;
            require(decode_all_logits(s.ctx.get(), s.model.get(), { tok }, pos++, logits, err),
                    "case 7a seq (split=" + std::to_string(matmul_split) + "): " + err);
            recovered.insert(recovered.end(), logits.begin(), logits.end());
        }
        const double diff = max_abs_diff(recovered, golden);
        require(diff < 1e-5,
                "case 7a (split=" + std::to_string(matmul_split) +
                "): recovered logits diverged (unread slot leak), max_abs_diff=" + std::to_string(diff));
        std::printf("  PASS 7a (matmul_split=%d, rc=%d, threw=0, full16_ok=1, recovery_max_diff=%.3e)\n",
                    matmul_split, (int) rc, diff);
    }

    // 7b: Failure on the VERY FIRST deferred allocation (defer_list capacity 0 -> N)
    // inside unmanaged split-window (matmul_split=3, decode_window=16).
    // Before the fix, kSlotPending was written to state.slot_to_expert[slot] BEFORE
    // defer_list.push_back(), leaking that slot permanently (invisible to rollback guards
    // and ineligible for eviction). Retrying ONLY 8 experts hides the lost slot; retrying
    // a 2-token batch that requires all 16 unique experts on layer 0 catches any lost slot.
    {
        reset_moe_env();
        setenv("LLAMA_MOE_DECODE_WINDOW", "16", 1);
        setenv("LLAMA_MOE_WINDOW_MAX_ROWS", "4", 1);
        setenv("LLAMA_MOE_MATMUL_SPLIT", "3", 1);
        setenv("LLAMA_MOE_IO_THREADS", "2", 1);

        auto s = open_session(fx, /*slot_bank=*/16);

        setenv("LLAMA_MOE_TEST_FAIL_DEFER_ALLOC", "1", 1);
        bool threw = false;
        const int32_t rc = decode_expect_no_throw(s.ctx.get(), { 3 }, 0, threw);
        unsetenv("LLAMA_MOE_TEST_FAIL_DEFER_ALLOC");

        require(!threw, "case 7b: first deferred allocation failure escaped pure-C boundary");
        require(rc < 0, "case 7b: expected rc < 0 on first deferred allocation failure, got " + std::to_string(rc));

        llama_synchronize(s.ctx.get());
        clear_kv(s.ctx.get());

        // Retry on the SAME context using the FULL 16-slot bank (16 unique experts on layer 0).
        std::vector<float> fb_logits;
        std::string err;
        require(decode_all_logits(s.ctx.get(), s.model.get(), full_bank.tokens, 0, fb_logits, err),
                "case 7b full-16-slot retry failed (leaked kSlotPending slot!): " + err);
        const double fb_diff = max_abs_diff(fb_logits, full_bank.golden_logits);
        require(fb_diff < 1e-5,
                "case 7b full-16-slot retry logits diverged, max_abs_diff=" + std::to_string(fb_diff));
        std::printf("  PASS 7b (first_defer_alloc_fail rc=%d, threw=0, full16_tokens={%d,%d}, layer0_uniq=%d, max_diff=%.3e)\n",
                    (int) rc, (int) full_bank.tokens[0], (int) full_bank.tokens[1],
                    (int) full_bank.layer0_unique, fb_diff);
    }
}

} // namespace

int main() {
    try {
        TempDir tmp("moe-c-boundary-safety");
        const ExternalFixture fx = build_external_fixture(tmp);

        reset_moe_env();
        setenv("LLAMA_MOE_DECODE_WINDOW", "0", 1);
        setenv("LLAMA_MOE_MATMUL_SPLIT", "0", 1);
        setenv("LLAMA_MOE_IO_THREADS", "2", 1);
        std::vector<float> golden;
        {
            auto s = open_session(fx, /*slot_bank=*/32);
            golden = run_sequence(s.ctx.get(), s.model.get());
            require(!golden.empty(), "golden logits empty");
        }
        const FullBankProbe full_bank = find_full_16_slot_batch(fx);

        test_map_custom_short_read_and_recovery(fx, golden);
        test_deferred_split_short_read_and_recovery(fx, golden);
        test_decode_split_overlap_short_read_and_recovery(fx, golden);
        test_dummy_read_thread_local_scratch_stress(fx);
        test_cpu_mul_mat_id_negative_slot_mask();
        test_backend_reg_unreadable_dir_no_throw();
        test_build_pending_slot_overflow_rollback_and_recovery(fx, golden, full_bank);

        std::printf("ALL 7 C-BOUNDARY SAFETY TESTS PASSED\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "FAIL: unknown exception\n");
        return 1;
    }
}
