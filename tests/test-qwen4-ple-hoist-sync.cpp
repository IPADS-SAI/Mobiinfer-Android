// Host unit test for Roofline Wave-2 WT-4:
//   (a) Topological node order & ggml_backend_sched split structure when hoisting
//       per_layer_tok_embd GET_ROWS before Layer 0 (collapses 4 splits -> 2 splits).
//   (b) ple_embd exact byte size on n=7 and n=1024 (n_embd=1024 & n_embd=2048).
//   (c) LLAMA_Q4_TARGET_SYNC_SCOPE mode 0/1/2/3 guard predicate and
//       LLAMA_QWEN4_PLE_HOIST mode 0/1/2 threshold predicate.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "../src/qwen4-ple-prefetch.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <thread>
#include <vector>

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__,    \
                         (msg));                                              \
            return 1;                                                         \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Minimal mock HTP backend (distinct buffer type, rejects GET_ROWS like HTP,
// accepts compute ops like MUL_MAT / RMS_NORM / REPEAT / ADD / MUL).
// ---------------------------------------------------------------------------
namespace {

struct mock_htp_buffer_ctx {
    void * ptr  = nullptr;
    size_t size = 0;
    ~mock_htp_buffer_ctx() { std::free(ptr); }
};

const char * mock_htp_buft_get_name(ggml_backend_buffer_type_t) {
    return "MOCK_HTP";
}

void mock_htp_buf_free(ggml_backend_buffer_t buf) {
    delete static_cast<mock_htp_buffer_ctx *>(buf->context);
}

void * mock_htp_buf_get_base(ggml_backend_buffer_t buf) {
    auto * ctx = static_cast<mock_htp_buffer_ctx *>(buf->context);
    return ctx->ptr;
}

void mock_htp_buf_memset(ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    std::memset(static_cast<uint8_t *>(tensor->data) + offset, value, size);
}

void mock_htp_buf_set(ggml_backend_buffer_t, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, data, size);
}

void mock_htp_buf_get(ggml_backend_buffer_t, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    std::memcpy(data, static_cast<const uint8_t *>(tensor->data) + offset, size);
}

void mock_htp_buf_clear(ggml_backend_buffer_t buf, uint8_t value) {
    auto * ctx = static_cast<mock_htp_buffer_ctx *>(buf->context);
    if (ctx->ptr && ctx->size > 0) {
        std::memset(ctx->ptr, value, ctx->size);
    }
}

ggml_backend_buffer_t mock_htp_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * ctx = new mock_htp_buffer_ctx();
    const size_t alloc_sz = ((size > 0 ? size : 128) + 127) & ~size_t(127);
    void * p = nullptr;
    if (posix_memalign(&p, 128, alloc_sz) != 0) {
        delete ctx;
        return nullptr;
    }
    std::memset(p, 0, alloc_sz);
    ctx->ptr  = p;
    ctx->size = alloc_sz;
    ggml_backend_buffer_i iface{};
    iface.free_buffer   = mock_htp_buf_free;
    iface.get_base      = mock_htp_buf_get_base;
    iface.memset_tensor = mock_htp_buf_memset;
    iface.set_tensor    = mock_htp_buf_set;
    iface.get_tensor    = mock_htp_buf_get;
    iface.clear         = mock_htp_buf_clear;
    return ggml_backend_buffer_init(buft, iface, ctx, size);
}

size_t mock_htp_buft_alignment(ggml_backend_buffer_type_t) {
    return 128;
}

bool mock_htp_buft_is_host(ggml_backend_buffer_type_t) {
    return false;
}

const char * mock_htp_dev_get_name(ggml_backend_dev_t) { return "MOCK_HTP0"; }
const char * mock_htp_dev_get_desc(ggml_backend_dev_t) { return "Mock Hexagon HTP"; }
void mock_htp_dev_get_mem(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free  = 1ULL << 30;
    *total = 1ULL << 30;
}
enum ggml_backend_dev_type mock_htp_dev_get_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}
void mock_htp_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    std::memset(props, 0, sizeof(*props));
    props->name        = mock_htp_dev_get_name(dev);
    props->description = mock_htp_dev_get_desc(dev);
    props->type        = mock_htp_dev_get_type(dev);
}

ggml_backend_buffer_type_t mock_htp_dev_get_buft(ggml_backend_dev_t dev) {
    return static_cast<ggml_backend_buffer_type_t>(dev->context);
}

bool mock_htp_dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    // Mirrors ggml-hexagon.cpp: HTP does not execute GET_ROWS; CPU executes it.
    return op->op != GGML_OP_GET_ROWS;
}

bool mock_htp_dev_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    return buft == mock_htp_dev_get_buft(dev);
}

const char * mock_htp_backend_name(ggml_backend_t) { return "MOCK_HTP0"; }
void mock_htp_backend_free(ggml_backend_t) {}
enum ggml_status mock_htp_backend_compute(ggml_backend_t, ggml_cgraph *) {
    return GGML_STATUS_SUCCESS;
}

struct mock_htp_env {
    ggml_backend_buffer_type buft{};
    ggml_backend_device      dev{};
    ggml_backend             backend{};
    ggml_guid                guid{};

    mock_htp_env() {
        buft.iface.get_name      = mock_htp_buft_get_name;
        buft.iface.alloc_buffer  = mock_htp_buft_alloc;
        buft.iface.get_alignment = mock_htp_buft_alignment;
        buft.iface.is_host       = mock_htp_buft_is_host;
        buft.device              = &dev;

        dev.iface.get_name        = mock_htp_dev_get_name;
        dev.iface.get_description = mock_htp_dev_get_desc;
        dev.iface.get_memory      = mock_htp_dev_get_mem;
        dev.iface.get_type        = mock_htp_dev_get_type;
        dev.iface.get_props       = mock_htp_dev_get_props;
        dev.iface.get_buffer_type = mock_htp_dev_get_buft;
        dev.iface.supports_op     = mock_htp_dev_supports_op;
        dev.iface.supports_buft   = mock_htp_dev_supports_buft;
        dev.context               = &buft;

        guid[0] = 0x48; guid[1] = 0x54; guid[2] = 0x50; guid[3] = 0x34;
        backend.guid                = &guid;
        backend.iface.get_name      = mock_htp_backend_name;
        backend.iface.free          = mock_htp_backend_free;
        backend.iface.graph_compute = mock_htp_backend_compute;
        backend.device              = &dev;
    }
};

struct graph_probe_result {
    int tok_get_rows_idx;
    int ple_get_rows_idx;
    int ple_reshape_idx;
    int first_l0_idx;
    int last_l0_idx;
    int ple_key_mm_idx;
    int ple_val_mm_idx;
    int total_ple_get_rows;
    int n_nodes;
    int n_splits;
    const char * tok_backend;
    const char * ple_backend;
    const char * l0_backend;
    const char * ple_key_backend;
};

// Mirrors llama_model_qwen4exp::graph::graph() node construction & expand order:
//   - build_inp_embd() expands tok_embd GET_ROWS first
//   - hoist == true: builds & expands ple_embd = reshape(get_rows(per_layer_tok_embd, ple_rows)) BEFORE Layer 0
//   - hoist == false: builds ple_embd inside Layer 1 (legacy path)
int run_topology_and_sched_probe(bool hoist, int64_t n_tokens, graph_probe_result & out) {
    mock_htp_env htp;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr, "cpu backend init failed");

    const int64_t n_embd       = 1024;
    const int64_t hc           = 4;
    const int64_t hc_dim       = n_embd * hc;
    const int64_t ple_n_heads  = 8;
    const int64_t ple_head_dim = n_embd / ple_n_heads; // 128

    // Allocate weight tensors: tok_embd & per_layer_tok_embd on CPU, layer weights on HTP
    ggml_init_params w_params = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * w_cpu_ctx = ggml_init(w_params);
    ggml_context * w_htp_ctx = ggml_init(w_params);

    ggml_tensor * tok_embd           = ggml_new_tensor_2d(w_cpu_ctx, GGML_TYPE_F32, n_embd, 64);
    ggml_tensor * per_layer_tok_embd = ggml_new_tensor_2d(w_cpu_ctx, GGML_TYPE_F32, ple_head_dim, 128);
    ggml_set_name(tok_embd, "token_embd.weight");
    ggml_set_name(per_layer_tok_embd, "per_layer_token_embd.weight");

    ggml_tensor * l0_w    = ggml_new_tensor_2d(w_htp_ctx, GGML_TYPE_F32, n_embd, n_embd);
    ggml_tensor * ple_kw  = ggml_new_tensor_2d(w_htp_ctx, GGML_TYPE_F32, n_embd, hc_dim);
    ggml_tensor * ple_vw  = ggml_new_tensor_2d(w_htp_ctx, GGML_TYPE_F32, n_embd, n_embd);
    ggml_tensor * l1_w    = ggml_new_tensor_2d(w_htp_ctx, GGML_TYPE_F32, n_embd, n_embd);
    ggml_set_name(l0_w,   "blk.0.attn_q.weight");
    ggml_set_name(ple_kw, "blk.1.ple_key.weight");
    ggml_set_name(ple_vw, "blk.1.ple_value.weight");
    ggml_set_name(l1_w,   "blk.1.attn_q.weight");

    ggml_backend_buffer_t cpu_wbuf = ggml_backend_alloc_ctx_tensors_from_buft(w_cpu_ctx, ggml_backend_cpu_buffer_type());
    ggml_backend_buffer_t htp_wbuf = ggml_backend_alloc_ctx_tensors_from_buft(w_htp_ctx, &htp.buft);
    ggml_backend_buffer_set_usage(cpu_wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(htp_wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_init_params g_params = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx0 = ggml_init(g_params);
    ggml_cgraph  * gf   = ggml_new_graph_custom(ctx0, 256, false);

    // 1. build_inp_embd(model.tok_embd) -> expands tok_embd GET_ROWS first
    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens);
    ggml_tensor * tok_rows = ggml_get_rows(ctx0, tok_embd, inp_tokens);
    ggml_set_name(tok_rows, "tok_get_rows");
    ggml_build_forward_expand(gf, tok_rows);

    // 2. Optional hoist of PLE GET_ROWS before Layer 0
    ggml_tensor * ple_get_rows = nullptr;
    ggml_tensor * hoisted_ple_embd = nullptr;
    auto build_ple_embd = [&]() -> ggml_tensor * {
        ggml_tensor * ple_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ple_n_heads * n_tokens);
        ggml_set_input(ple_rows);
        ggml_set_name(ple_rows, "ple_rows");
        ple_get_rows = ggml_get_rows(ctx0, per_layer_tok_embd, ple_rows);
        ggml_set_name(ple_get_rows, "ple_get_rows");
        ggml_tensor * emb = ggml_reshape_2d(ctx0, ple_get_rows, ple_head_dim * ple_n_heads, n_tokens);
        ggml_set_name(emb, "ple_embd-1");
        return emb;
    };

    if (hoist) {
        hoisted_ple_embd = build_ple_embd();
        ggml_build_forward_expand(gf, hoisted_ple_embd);
    }

    // 3. Layer 0 (HTP ops)
    ggml_tensor * l0_norm = ggml_rms_norm(ctx0, tok_rows, 1e-6f);
    ggml_set_name(l0_norm, "l0_rms_norm");
    ggml_tensor * l0_mm = ggml_mul_mat(ctx0, l0_w, l0_norm);
    ggml_set_name(l0_mm, "l0_mul_mat");
    ggml_tensor * l0_out = ggml_add(ctx0, tok_rows, l0_mm);
    ggml_set_name(l0_out, "l0_out");
    ggml_build_forward_expand(gf, l0_out);

    // 4. Layer 1: PLE + Layer 1 compute (HTP ops)
    ggml_tensor * ple_emb = hoisted_ple_embd ? hoisted_ple_embd : build_ple_embd();
    ggml_tensor * ple_key = ggml_mul_mat(ctx0, ple_kw, ple_emb);
    ggml_set_name(ple_key, "ple_key");
    ggml_tensor * ple_val = ggml_mul_mat(ctx0, ple_vw, ple_emb);
    ggml_set_name(ple_val, "ple_val");
    ggml_tensor * ple_k_red = ggml_view_2d(ctx0, ple_key, n_embd, n_tokens, ple_key->nb[1], 0);
    ggml_tensor * ple_mix = ggml_add(ctx0, ple_val, ple_k_red);
    ggml_tensor * l1_in   = ggml_add(ctx0, l0_out, ple_mix);
    ggml_tensor * l1_out  = ggml_mul_mat(ctx0, l1_w, l1_in);
    ggml_set_name(l1_out, "l1_out");
    ggml_build_forward_expand(gf, l1_out);

    // Inspect exact topological node indices
    out = {};
    out.tok_get_rows_idx = -1;
    out.ple_get_rows_idx = -1;
    out.ple_reshape_idx  = -1;
    out.first_l0_idx     = -1;
    out.last_l0_idx      = -1;
    out.ple_key_mm_idx   = -1;
    out.ple_val_mm_idx   = -1;
    out.n_nodes          = ggml_graph_n_nodes(gf);

    for (int i = 0; i < out.n_nodes; ++i) {
        ggml_tensor * n = ggml_graph_node(gf, i);
        if (n == tok_rows)     out.tok_get_rows_idx = i;
        if (n == ple_get_rows) out.ple_get_rows_idx = i;
        if (n == ple_emb)      out.ple_reshape_idx  = i;
        if (n == l0_norm)      out.first_l0_idx     = i;
        if (n == l0_out)       out.last_l0_idx      = i;
        if (n == ple_key)      out.ple_key_mm_idx   = i;
        if (n == ple_val)      out.ple_val_mm_idx   = i;
        if (n->op == GGML_OP_GET_ROWS && n->src[0] == per_layer_tok_embd) {
            out.total_ple_get_rows++;
        }
    }

    // Run real ggml_backend_sched_alloc_graph with [MOCK_HTP, CPU]
    ggml_backend_t backends[2] = { &htp.backend, cpu };
    ggml_backend_buffer_type_t bufts[2] = { &htp.buft, ggml_backend_cpu_buffer_type() };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, bufts, 2, 256, false, true);
    CHECK(sched != nullptr, "sched creation failed");
    CHECK(ggml_backend_sched_alloc_graph(sched, gf), "sched alloc_graph failed");

    out.n_splits        = ggml_backend_sched_get_n_splits(sched);
    out.tok_backend     = ggml_backend_name(ggml_backend_sched_get_tensor_backend(sched, tok_rows));
    out.ple_backend     = ggml_backend_name(ggml_backend_sched_get_tensor_backend(sched, ple_get_rows));
    out.l0_backend      = ggml_backend_name(ggml_backend_sched_get_tensor_backend(sched, l0_mm));
    out.ple_key_backend = ggml_backend_name(ggml_backend_sched_get_tensor_backend(sched, ple_key));

    ggml_backend_sched_free(sched);
    ggml_free(ctx0);
    ggml_backend_buffer_free(cpu_wbuf);
    ggml_backend_buffer_free(htp_wbuf);
    ggml_free(w_cpu_ctx);
    ggml_free(w_htp_ctx);
    ggml_backend_free(cpu);
    return 0;
}

// Mirrors src/llama-context.cpp LLAMA_Q4_TARGET_SYNC_SCOPE parsing & guard predicate
int parse_q4_target_sync_mode(const char * scope) {
    return scope && std::strcmp(scope, "3") == 0 ? 3 :
           scope && std::strcmp(scope, "2") == 0 ? 2 :
           scope && std::strcmp(scope, "1") == 0 ? 1 : 0;
}

bool q4_target_sync_guarded(const char * scope, uint32_t n_tokens) {
    const int mode = parse_q4_target_sync_mode(scope);
    return !((mode == 1 && n_tokens <= 4) ||
             (mode == 2 && n_tokens == 4) ||
             (mode == 3 && n_tokens <= 8));
}

// Mirrors src/models/qwen4exp.cpp LLAMA_QWEN4_PLE_HOIST parsing & predicate
int parse_q4_ple_hoist_mode(const char * env) {
    if (!env || !*env) return 1;
    if (env[0] == '0') return 0;
    if (env[0] == '2') return 2;
    return 1;
}

bool q4_should_hoist_ple_pred(const char * env, int64_t ple_rows_total) {
    const int mode = parse_q4_ple_hoist_mode(env);
    return (mode == 2) || (mode == 1 && ple_rows_total <= 256);
}

} // namespace

int main() {
    // -----------------------------------------------------------------------
    // (a) Topological node order & ggml_backend_sched split collapse proof
    // -----------------------------------------------------------------------
    graph_probe_result legacy{};
    CHECK(run_topology_and_sched_probe(/*hoist=*/false, /*n_tokens=*/7, legacy) == 0,
          "legacy probe failed");

    graph_probe_result hoisted{};
    CHECK(run_topology_and_sched_probe(/*hoist=*/true, /*n_tokens=*/7, hoisted) == 0,
          "hoisted probe failed");

    std::printf("=== (a) Topological Order & Scheduler Split Proof (n_tokens=7) ===\n");
    std::printf("Legacy  : tok_get_rows=%d, L0=[%d..%d], ple_get_rows=%d, ple_reshape=%d, ple_key=%d, ple_val=%d | splits=%d\n",
                legacy.tok_get_rows_idx, legacy.first_l0_idx, legacy.last_l0_idx,
                legacy.ple_get_rows_idx, legacy.ple_reshape_idx,
                legacy.ple_key_mm_idx, legacy.ple_val_mm_idx, legacy.n_splits);
    std::printf("Hoisted : tok_get_rows=%d, ple_get_rows=%d, ple_reshape=%d, L0=[%d..%d], ple_key=%d, ple_val=%d | splits=%d\n",
                hoisted.tok_get_rows_idx, hoisted.ple_get_rows_idx, hoisted.ple_reshape_idx,
                hoisted.first_l0_idx, hoisted.last_l0_idx,
                hoisted.ple_key_mm_idx, hoisted.ple_val_mm_idx, hoisted.n_splits);

    // Legacy puts PLE GET_ROWS AFTER Layer 0 -> 4 splits: CPU(tok) -> HTP(L0) -> CPU(PLE) -> HTP(L1)
    CHECK(legacy.total_ple_get_rows == 1, "legacy must have exactly 1 PLE GET_ROWS");
    CHECK(legacy.ple_get_rows_idx > legacy.last_l0_idx,
          "legacy PLE GET_ROWS should sit after Layer 0");
    CHECK(legacy.n_splits == 4, "legacy graph should have 4 splits (CPU -> HTP -> CPU -> HTP)");

    // Hoisted puts PLE GET_ROWS at index 1 (right after tok_embd GET_ROWS at 0), strictly BEFORE Layer 0
    // -> 2 splits: CPU(tok + PLE) -> HTP(L0 + L1)
    CHECK(hoisted.total_ple_get_rows == 1, "hoisted must have exactly 1 PLE GET_ROWS (no duplicate)");
    CHECK(hoisted.tok_get_rows_idx == 0, "tok_embd GET_ROWS must be node 0");
    CHECK(hoisted.ple_get_rows_idx == 1, "hoisted PLE GET_ROWS must be node 1");
    CHECK(hoisted.ple_reshape_idx == 2, "hoisted PLE RESHAPE must be node 2");
    CHECK(hoisted.ple_reshape_idx < hoisted.first_l0_idx,
          "hoisted PLE nodes must precede all Layer 0 nodes");
    CHECK(hoisted.ple_key_mm_idx > hoisted.last_l0_idx && hoisted.ple_val_mm_idx > hoisted.last_l0_idx,
          "PLE key/value projections must remain in Layer 1 after Layer 0");
    CHECK(hoisted.n_splits == 2, "hoisted graph must collapse splits from 4 -> 2 (CPU -> HTP)");
    CHECK(std::strcmp(hoisted.tok_backend, "CPU") == 0, "tok GET_ROWS on CPU");
    CHECK(std::strcmp(hoisted.ple_backend, "CPU") == 0, "ple GET_ROWS on CPU");
    CHECK(std::strcmp(hoisted.l0_backend, "MOCK_HTP0") == 0, "Layer 0 on HTP");
    CHECK(std::strcmp(hoisted.ple_key_backend, "MOCK_HTP0") == 0, "Layer 1 PLE key on HTP");

    // -----------------------------------------------------------------------
    // (b) Exact ple_embd byte size verification on n=7 and n=1024
    // -----------------------------------------------------------------------
    std::printf("\n=== (b) ple_embd Tensor Byte Size Verification ===\n");
    const int64_t embd_configs[] = { 1024, 2048 };
    const int64_t token_counts[] = { 7, 1024 };
    const int64_t n_heads = 8;

    ggml_init_params sz_params = { 1024 * 1024, nullptr, true };
    ggml_context * sz_ctx = ggml_init(sz_params);
    for (int64_t n_embd : embd_configs) {
        const int64_t head_dim = n_embd / n_heads;
        ggml_tensor * table = ggml_new_tensor_2d(sz_ctx, GGML_TYPE_F16, head_dim, 64);
        for (int64_t nt : token_counts) {
            ggml_tensor * rows = ggml_new_tensor_1d(sz_ctx, GGML_TYPE_I32, n_heads * nt);
            ggml_tensor * raw  = ggml_get_rows(sz_ctx, table, rows);
            ggml_tensor * emb  = ggml_reshape_2d(sz_ctx, raw, head_dim * n_heads, nt);
            const size_t expected = (size_t) nt * (size_t) n_embd * sizeof(float);
            const size_t actual   = ggml_nbytes(emb);
            std::printf("n_embd=%4lld (heads=%lld, head_dim=%3lld), n_tokens=%4lld -> ple_embd type=%s shape=[%lld, %lld] bytes=%zu (%.2f KiB / %.2f MiB)\n",
                        (long long) n_embd, (long long) n_heads, (long long) head_dim,
                        (long long) nt, ggml_type_name(emb->type),
                        (long long) emb->ne[0], (long long) emb->ne[1],
                        actual, actual / 1024.0, actual / (1024.0 * 1024.0));
            CHECK(emb->type == GGML_TYPE_F32, "ggml_get_rows output must be F32");
            CHECK(actual == expected, "ple_embd byte size mismatch");
            CHECK(ggml_nbytes(raw) == expected, "raw get_rows byte size mismatch");
        }
    }
    ggml_free(sz_ctx);

    // -----------------------------------------------------------------------
    // (c) LLAMA_Q4_TARGET_SYNC_SCOPE mode 0/1/2/3 guard predicate
    // -----------------------------------------------------------------------
    std::printf("\n=== (c) LLAMA_Q4_TARGET_SYNC_SCOPE Mode 0/1/2/3 Predicate ===\n");
    const uint32_t test_nt[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 64, 512, 1024 };

    // mode 0 (unset, "0", invalid): always guarded
    for (const char * s : { (const char *) nullptr, "", "0", "4", "invalid" }) {
        CHECK(parse_q4_target_sync_mode(s) == 0, "default/invalid scope must map to mode 0");
        for (uint32_t nt : test_nt) {
            CHECK(q4_target_sync_guarded(s, nt) == true, "mode 0 must always guard");
        }
    }
    // mode 1: unguarded for n_tokens <= 4, guarded for > 4
    CHECK(parse_q4_target_sync_mode("1") == 1, "scope '1' must map to mode 1");
    for (uint32_t nt : test_nt) {
        CHECK(q4_target_sync_guarded("1", nt) == (nt > 4), "mode 1 predicate mismatch");
    }
    // mode 2: unguarded only for n_tokens == 4
    CHECK(parse_q4_target_sync_mode("2") == 2, "scope '2' must map to mode 2");
    for (uint32_t nt : test_nt) {
        CHECK(q4_target_sync_guarded("2", nt) == (nt != 4), "mode 2 predicate mismatch");
    }
    // mode 3: unguarded for n_tokens <= 8 (decode + DFlash2 n=5..7/8), guarded for > 8 (prefill)
    CHECK(parse_q4_target_sync_mode("3") == 3, "scope '3' must map to mode 3");
    for (uint32_t nt : test_nt) {
        CHECK(q4_target_sync_guarded("3", nt) == (nt > 8), "mode 3 predicate mismatch");
    }
    std::printf("mode=0: all n_tokens guarded=true\n");
    std::printf("mode=1: unguarded for n_tokens<=4, guarded for n_tokens>=5\n");
    std::printf("mode=2: unguarded for n_tokens==4, guarded otherwise\n");
    std::printf("mode=3: unguarded for n_tokens<=8 (covers DFlash2 n=5..7), guarded for n_tokens>=9 (prefill)\n");

    // Also verify LLAMA_QWEN4_PLE_HOIST mode 0/1/2 policy
    std::printf("\n=== (d) LLAMA_QWEN4_PLE_HOIST Mode 0/1/2 Policy ===\n");
    CHECK(!q4_should_hoist_ple_pred("0", 8 * 7),    "mode 0 disables decode hoist");
    CHECK(!q4_should_hoist_ple_pred("0", 8 * 1024), "mode 0 disables prefill hoist");
    CHECK( q4_should_hoist_ple_pred(nullptr, 8 * 1),    "default hoists decode n=1");
    CHECK( q4_should_hoist_ple_pred(nullptr, 8 * 7),    "default hoists decode n=7");
    CHECK( q4_should_hoist_ple_pred("1",     8 * 32),   "mode 1 hoists up to 256 rows");
    CHECK(!q4_should_hoist_ple_pred("1",     8 * 33),   "mode 1 preserves Layer-1 overlap for >256 rows");
    CHECK(!q4_should_hoist_ple_pred(nullptr, 8 * 1024), "default preserves Layer-1 overlap for prefill n=1024");
    CHECK( q4_should_hoist_ple_pred("2",     8 * 7),    "mode 2 hoists decode");
    CHECK( q4_should_hoist_ple_pred("2",     8 * 1024), "mode 2 hoists prefill unconditionally");
    std::printf("mode=0: off | mode=1 (default): hoist <=256 rows (decode/verify), preserve Layer-1 async madvise overlap on prefill | mode=2: always hoist\n");

#if defined(__linux__)
    // -----------------------------------------------------------------------
    // (e) Persistent async q4_ple_madvise_pool (submit_async / run_sync / drain)
    // -----------------------------------------------------------------------
    std::printf("\n=== (e) Persistent Async q4_ple_madvise_pool ===\n");
    {
        struct mock_advise_ctx {
            std::mutex mu;
            std::vector<uint32_t> hits;
            std::set<std::thread::id> worker_tids;
            std::atomic<int> delay_us{0};
            std::atomic<size_t> total_calls{0};
        } mctx;

        auto mock_advise = [](uintptr_t begin, size_t bytes, void * ud) {
            auto * c = static_cast<mock_advise_ctx *>(ud);
            const int d = c->delay_us.load(std::memory_order_relaxed);
            if (d > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(d));
            }
            const size_t idx = (size_t) (begin / 4096u);
            if (bytes == 4096u) {
                std::lock_guard<std::mutex> lk(c->mu);
                if (idx < c->hits.size()) {
                    c->hits[idx]++;
                }
                c->worker_tids.insert(std::this_thread::get_id());
            }
            c->total_calls.fetch_add(1, std::memory_order_relaxed);
        };

        auto make_spans = [](size_t n) {
            std::vector<q4_ple_prefetch_span> s(n);
            for (size_t i = 0; i < n; ++i) {
                s[i] = { (uintptr_t) (i * 4096u), 4096u };
            }
            return s;
        };

        {
            q4_ple_madvise_pool pool(mock_advise, &mctx);
            const std::thread::id main_tid = std::this_thread::get_id();

            // 1. 40 consecutive submit_async() batches: exact 1x coverage per span,
            //    worker pool never grows past kMaxWorkers, zero new threads spawned after warmup.
            std::set<std::thread::id> seen_after_warmup;
            for (int iter = 0; iter < 40; ++iter) {
                const size_t n = (iter % 5 == 0) ? 3u : (iter % 5 == 1) ? 16u : (iter % 5 == 2) ? 64u : 257u;
                {
                    std::lock_guard<std::mutex> lk(mctx.mu);
                    mctx.hits.assign(n, 0);
                }
                const int used = pool.submit_async(make_spans(n));
                CHECK(used == (int) std::min<size_t>(q4_ple_madvise_pool::kMaxWorkers, n),
                      "submit_async returned unexpected thread count");
                pool.drain();
                for (size_t i = 0; i < n; ++i) {
                    CHECK(mctx.hits[i] == 1u, "submit_async span must be advised exactly once");
                }
                CHECK(pool.worker_count() <= (size_t) q4_ple_madvise_pool::kMaxWorkers,
                      "persistent worker_count exceeded kMaxWorkers");
                if (iter == 5) {
                    std::lock_guard<std::mutex> lk(mctx.mu);
                    seen_after_warmup = mctx.worker_tids;
                    CHECK(seen_after_warmup.count(main_tid) == 0,
                          "submit_async must execute strictly on background worker threads");
                }
            }
            {
                std::lock_guard<std::mutex> lk(mctx.mu);
                CHECK(mctx.worker_tids.size() <= (size_t) q4_ple_madvise_pool::kMaxWorkers,
                      "no thread churn: distinct worker thread IDs must stay <= kMaxWorkers");
            }

            // 2. Alternating submit_async -> run_sync -> submit_async without explicit drain between them
            //    (each call must internally drain the previous in-flight async job).
            mctx.delay_us.store(100, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(mctx.mu);
                mctx.hits.assign(48, 0);
            }
            pool.submit_async(make_spans(48));

            std::vector<q4_ple_prefetch_span> sync_spans = make_spans(32);
            // Offset sync_spans indices to [48..79] so we can check both async and sync coverage cleanly.
            for (size_t i = 0; i < 32; ++i) sync_spans[i].begin = (uintptr_t) ((48 + i) * 4096u);
            {
                std::lock_guard<std::mutex> lk(mctx.mu);
                mctx.hits.resize(80, 0);
            }
            mctx.delay_us.store(0, std::memory_order_relaxed);
            const int sync_th = pool.run_sync(sync_spans.data(), sync_spans.size());
            CHECK(sync_th == q4_ple_madvise_pool::kMaxWorkers, "run_sync must use persistent workers");
            for (size_t i = 0; i < 80; ++i) {
                CHECK(mctx.hits[i] == 1u, "alternating async->sync must complete every span once");
            }
        }

        // 3. Destructor drains an in-flight slow async job before returning (safe against table unmap).
        {
            mock_advise_ctx dctx;
            dctx.hits.assign(32, 0);
            dctx.delay_us.store(200, std::memory_order_relaxed);
            {
                q4_ple_madvise_pool pool(mock_advise, &dctx);
                pool.submit_async(make_spans(32));
                // Immediately destroy pool while workers are sleeping inside advise_fn!
            }
            CHECK(dctx.total_calls.load() == 32u,
                  "destructor must drain all in-flight async madvise spans before returning");
            for (size_t i = 0; i < 32; ++i) {
                CHECK(dctx.hits[i] == 1u, "destructor-drained span must complete exactly once");
            }
        }
        std::printf("persistent async pool: 40x submit_async, async<->sync alternation, destructor drain PASS\n");
    }
#endif

    std::printf("\nALL TESTS PASSED\n");
    return 0;
}
