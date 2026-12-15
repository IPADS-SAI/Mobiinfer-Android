// Host-only contract test for Wide Indirect Chunk Routing (Design A+ Shared Prefill/Decode Pool):
//   1. HTP_OP_MUL_MAT_ID_CHUNKS with HTP_CHUNK_ROUTES_FLAG_WIDE fuses into
//      HTP_OP_MUL_MAT_ID_CHUNKS_NX for M = 256, 512, 1024 even on a 1-slot stub bank (ne[2] == 1).
//   2. htp_kparams_solve_mmidnx solves identical HMX 2D + moe_hmx_pipeline kparams
//      for a 1-slot stub bank with slab_n_slots=256 as for a full 256-slot bank!
//   3. Mismatched HTP_CHUNK_ROUTES_FLAG_WIDE flags reject fusion cleanly.
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-hexagon-elastic.h"
#include "htp-common.h"
#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/matmul-ops.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

int    opt_arch                       = 81;
size_t opt_ndev                       = 1;
size_t opt_nhvx                       = 8;
int    opt_nhmx                       = 1;
size_t opt_vmem                       = 0;
int    opt_etm                        = 0;
int    opt_verbose                    = 0;
int    opt_profile                    = 0;
bool   opt_hostbuf                    = false;
bool   opt_dma64                      = true;
int    opt_power_mode                 = 0;
size_t opt_mbuf_dyn                   = 0;
size_t opt_mbuf_static                = 0;
size_t opt_mbuf_total                 = 0;
int    opt_mm_select                  = 3;
bool   opt_moe_hmx_pipeline           = true;
bool   opt_moe_hmx_serial             = false;
int    opt_mm_moe_hvx_first_max_nrows = 0;
int    opt_mm_dense_hvx_max_rows      = -1;
int    opt_fa_select                  = 0;
int    opt_fa_split                   = 0;
int    opt_li_select                  = 0;
int    opt_gdn_select                 = 0;
int    opt_ar_select                  = 0;
int    opt_ar_scatter                 = 0;
int    opt_opbatch                    = 1024;
int    opt_opqueue                    = 16;
int    opt_optrace                    = 0;
int    opt_oppoll                     = 0;
uint64_t opt_opfusion                   = HTP_FUSE_MUL_MAT_ID_NX;
int    opt_rt_repack                  = 0;
int    opt_fuse_wnorm                 = 1;

struct ggml_hexagon_session {
    const char * name       = "HTP0-mock";
    size_t       vtcm_size  = 8u * 1024u * 1024u;
    uint32_t     n_hvx      = 8;
    uint32_t     n_hmx      = 1;
    uint32_t     mdev_count = 1;
    uint32_t     caps       = 0xffffffffu;
};

static std::unordered_map<const ggml_tensor *, ggml_hexagon_slab_meta> g_mock_meta;

const char * htp_session_name(const ggml_hexagon_session * s) { return s->name; }
size_t       htp_session_vtcm_size(const ggml_hexagon_session * s) { return s->vtcm_size; }
uint32_t     htp_session_n_hvx(const ggml_hexagon_session * s) { return s->n_hvx; }
uint32_t     htp_session_n_hmx(const ggml_hexagon_session * s) { return s->n_hmx; }
uint32_t     htp_session_mdev_count(const ggml_hexagon_session * s) { return s->mdev_count; }
bool         htp_session_has_capability(const ggml_hexagon_session * s, uint32_t cap) { return (s->caps & cap) != 0; }
bool         htp_session_tensor_is_extended(const ggml_hexagon_session *, const ggml_tensor *) { return false; }

bool ggml_hexagon_tensor_extra_is_owned(const ggml_tensor *) { return false; }
bool ggml_hexagon_tensor_is_pending_compact(const ggml_tensor *) { return false; }
void ggml_hexagon_tensor_mark_pending_compact(ggml_tensor *) {}
void ggml_hexagon_tensor_forget_pending_compact(ggml_tensor *) {}
bool ggml_hexagon_slab_meta_get(const ggml_tensor * t, ggml_hexagon_slab_meta * out) {
    auto it = g_mock_meta.find(t);
    if (it == g_mock_meta.end()) return false;
    *out = it->second;
    return true;
}
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}

extern "C" {
void ggml_critical_section_start(void) {}
void ggml_critical_section_end(void) {}
bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return false; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) { return GGML_BACKEND_BUFFER_USAGE_WEIGHTS; }
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "mock-htp"; }
void ggml_backend_tensor_memset(ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    std::memset((uint8_t *) t->data + offset, value, size);
}
void ggml_backend_tensor_set(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    std::memcpy((uint8_t *) t->data + offset, data, size);
}
}

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

int main() {
    ggml_hexagon_session sess{};
    std::vector<uint8_t> mem(32 * 1024 * 1024, 0);
    ggml_init_params ip = { mem.size(), mem.data(), true };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx != nullptr, "ggml_init");

    // Qwen4 MoE dimensions: K=2048, N=512, 256 experts, top-8, Q2_K tiled weights.
    const int64_t K = 2048;
    const int64_t N = 512;
    const int64_t top_k = 8;

    for (int64_t M : { 256, 512, 1024 }) {
        g_mock_meta.clear();

        // 1-slot stub prefill banks (ne[2] == 1) vs full 256-slot reference banks.
        ggml_tensor * w_gate_stub = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, K, N, 1);
        ggml_tensor * w_up_stub   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, K, N, 1);
        ggml_tensor * w_gate_full = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, K, N, 256);
        ggml_tensor * w_up_full   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q2_K, K, N, 256);
        ggml_tensor * act         = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, M);
        ggml_tensor * ids         = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, M);
        ggml_tensor * r_gate      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 256);
        ggml_tensor * r_up        = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, 256);

        w_gate_stub->extra = (void *) (uintptr_t) (HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
        w_up_stub->extra   = (void *) (uintptr_t) (HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
        w_gate_full->extra = (void *) (uintptr_t) (HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);
        w_up_full->extra   = (void *) (uintptr_t) (HTP_TENSOR_TILED | HTP_TENSOR_WEIGHT);

        ggml_hexagon_slab_meta meta_g{};
        meta_g.chunk_routes = r_gate;
        meta_g.n_slots      = 256;
        meta_g.n_local0     = HTP_CHUNK_ROUTES_FLAG_WIDE;
        g_mock_meta[w_gate_stub] = meta_g;

        ggml_hexagon_slab_meta meta_u{};
        meta_u.chunk_routes = r_up;
        meta_u.n_slots      = 256;
        meta_u.n_local0     = HTP_CHUNK_ROUTES_FLAG_WIDE;
        g_mock_meta[w_up_stub] = meta_u;

        ggml_tensor * out_g_stub = ggml_mul_mat_id(ctx, w_gate_stub, act, ids);
        ggml_tensor * out_u_stub = ggml_mul_mat_id(ctx, w_up_stub, act, ids);
        ggml_tensor * out_u_full = ggml_mul_mat_id(ctx, w_up_full, act, ids);

        // Solve kparams for full 256-slot reference vs 1-slot wide-routed stub.
        htp_mm_kernel_params kp_full{};
        htp_mm_kernel_params kp_stub{};
        CHECK(htp_kparams_solve_mmidnx(&sess, w_gate_full, act, out_u_full, 2, &kp_full),
              "M=%lld full kparams solved", (long long) M);
        CHECK(htp_kparams_solve_mmidnx(&sess, w_gate_stub, act, out_u_stub, 2, &kp_stub),
              "M=%lld stub kparams solved", (long long) M);
        CHECK(kp_stub.n_hmx == 1 && kp_stub.pipeline == 1,
              "M=%lld stub uses HMX + moe_hmx_pipeline (n_hmx=%u pipe=%u)",
              (long long) M, kp_stub.n_hmx, kp_stub.pipeline);
        CHECK(kp_stub.kernel_type == kp_full.kernel_type &&
              kp_stub.m_chunk == kp_full.m_chunk &&
              kp_stub.n_chunk == kp_full.n_chunk &&
              kp_stub.vtcm_size == kp_full.vtcm_size,
              "M=%lld stub HMX kparams match full 256-slot bank identically (mc=%d/%d nc=%d/%d)",
              (long long) M, kp_stub.m_chunk, kp_full.m_chunk, kp_stub.n_chunk, kp_full.n_chunk);

        // Verify HTP_OP_MUL_MAT_ID_CHUNKS + HTP_OP_MUL_MAT_ID_CHUNKS fuses to CHUNKS_NX!
        htp_opnode prev{};
        prev.node   = out_g_stub;
        prev.opcode = HTP_OP_MUL_MAT_ID_CHUNKS;
        prev.inputs = { w_gate_stub, act, ids, r_gate };
        prev.outputs = { out_g_stub };

        htp_opnode cur{};
        cur.node   = out_u_stub;
        cur.opcode = HTP_OP_MUL_MAT_ID_CHUNKS;
        cur.inputs = { w_up_stub, act, ids, r_up };
        cur.outputs = { out_u_stub };

        const bool fused = htp_fusion_try_fuse(&sess, prev, cur);
        CHECK(fused, "M=%lld CHUNKS + CHUNKS fused into CHUNKS_NX", (long long) M);
        CHECK(prev.opcode == HTP_OP_MUL_MAT_ID_CHUNKS_NX,
              "M=%lld fused opcode is HTP_OP_MUL_MAT_ID_CHUNKS_NX", (long long) M);
        const auto * fkp = prev.kparams<htp_mm_kernel_params>();
        CHECK(fkp->slab_n_slots == 256 &&
              (fkp->slab_n_local0 & HTP_CHUNK_ROUTES_FLAG_WIDE) != 0 &&
              fkp->n_hmx == 1 && fkp->pipeline == 1,
              "M=%lld fused CHUNKS_NX carries wide flag + 256 slots + HMX pipeline", (long long) M);

        // Verify mismatched wide flags reject fusion cleanly.
        g_mock_meta[w_up_stub].n_local0 = 0;
        htp_opnode prev2{};
        prev2.node = out_g_stub; prev2.opcode = HTP_OP_MUL_MAT_ID_CHUNKS;
        prev2.inputs = { w_gate_stub, act, ids, r_gate }; prev2.outputs = { out_g_stub };
        htp_opnode cur2{};
        cur2.node = out_u_stub; cur2.opcode = HTP_OP_MUL_MAT_ID_CHUNKS;
        cur2.inputs = { w_up_stub, act, ids, r_up }; cur2.outputs = { out_u_stub };
        CHECK(!htp_fusion_try_fuse(&sess, prev2, cur2),
              "M=%lld mismatched wide flag rejects CHUNKS_NX fusion", (long long) M);
    }

    ggml_free(ctx);
    std::printf("test-wide-chunk-routes: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
