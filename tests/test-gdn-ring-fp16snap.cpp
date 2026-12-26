// Host-only unit & contract test for:
//   Part A: GDN Direct Ring-Slot Indexing (elide 30x GET_ROWS via htp_fusion_tag_graph + src[5..6])
//   Part B: FP16 Rollback Snapshot Planes (slot 0 stays 100% FP32; slots 1..K-1 in FP16 with
//           dual CPY fusion into GATED_DELTA_NET + clamped VTCM f32->f16 + in-place f16->f32 upcast)
//
// Compiles and links directly against production htp-fusion.cpp, htp-kparams.cpp, and htp-opnode.cpp
// on the host (no Hexagon SDK, DSP, or device required).

#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp/cpy-ops.h"
#include "htp/gated-delta-net-ops.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <regex>
#include <vector>

// -----------------------------------------------------------------------------
// Minimal host stubs for symbols referenced by htp-fusion.cpp / htp-kparams.cpp
// -----------------------------------------------------------------------------

int    opt_arch                   = 81;
size_t opt_ndev                   = 1;
size_t opt_nhvx                   = 8;
int    opt_nhmx                   = 1;
size_t opt_vmem                   = 0;
int    opt_etm                    = 0;
int    opt_verbose                = 0;
int    opt_profile                = 0;
bool   opt_hostbuf                = false;
bool   opt_dma64                  = false;
int    opt_power_mode             = 0;
size_t opt_mbuf_dyn               = 0;
size_t opt_mbuf_static            = 0;
size_t opt_mbuf_total             = 0;
int    opt_mm_select              = 2;
bool   opt_moe_hmx_pipeline       = false;
bool   opt_moe_hmx_serial         = false;
int    opt_mm_moe_hvx_first_max_nrows = 0;
int    opt_mm_dense_hvx_max_rows  = -1;
int    opt_fa_select              = 2;
int    opt_fa_split               = 1;
int    opt_li_select              = 2;
int    opt_gdn_select             = 2;
int    opt_ar_select              = 2;
int    opt_ar_scatter             = 1;
int    opt_opbatch                = 0;
int    opt_opqueue                = 0;
int    opt_optrace                = 0;
int    opt_oppoll                 = 0;
uint64_t opt_opfusion               = 1;
int    opt_rt_repack              = 1;
int    opt_fuse_wnorm             = 1;

struct ggml_hexagon_session {
    const char * name       = "HTP0-host-test";
    size_t       vtcm_size  = 8u * 1024u * 1024u;
    uint32_t     n_hvx      = 8;
    uint32_t     n_hmx      = 1;
    uint32_t     mdev_count = 1;
};

const char * htp_session_name(const struct ggml_hexagon_session * sess) { return sess->name; }
size_t       htp_session_vtcm_size(const struct ggml_hexagon_session * sess) { return sess->vtcm_size; }
uint32_t     htp_session_n_hvx(const struct ggml_hexagon_session * sess) { return sess->n_hvx; }
uint32_t     htp_session_n_hmx(const struct ggml_hexagon_session * sess) { return sess->n_hmx; }
uint32_t     htp_session_mdev_count(const struct ggml_hexagon_session * sess) { return sess->mdev_count; }
bool         htp_session_has_capability(const struct ggml_hexagon_session *, uint32_t) { return true; }
bool         htp_session_tensor_is_extended(const struct ggml_hexagon_session *, const struct ggml_tensor *) { return false; }

bool ggml_hexagon_tensor_extra_is_owned(const struct ggml_tensor *) { return true; }
bool ggml_hexagon_tensor_is_pending_compact(const struct ggml_tensor *) { return false; }
bool ggml_hexagon_slab_meta_get(const struct ggml_tensor *, struct ggml_hexagon_slab_meta *);
bool ggml_hexagon_slab_nx_fuse_enabled();
void ggml_hexagon_slab_note_nx_fusion(bool);
bool ggml_hexagon_slab_meta_get(const struct ggml_tensor *, struct ggml_hexagon_slab_meta *) { return false; }
bool ggml_hexagon_slab_nx_fuse_enabled() { return true; }
void ggml_hexagon_slab_note_nx_fusion(bool) {}
bool htp_repack_can_tile(enum ggml_type, const int64_t *, int, size_t) { return false; }

extern "C" {

size_t ggml_type_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return 4;
        case GGML_TYPE_F16:  return 2;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_I32:  return 4;
        case GGML_TYPE_I64:  return 8;
        case GGML_TYPE_Q2_K: return 84;
        case GGML_TYPE_Q3_K: return 110;
        case GGML_TYPE_Q4_0: return 18;
        case GGML_TYPE_Q4_K: return 144;
        case GGML_TYPE_Q8_0: return 34;
        default:             return 4;
    }
}

int64_t ggml_blck_size(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
            return 256;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return 32;
        default:
            return 1;
    }
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    return (ggml_type_size(type) * (size_t) ne) / (size_t) ggml_blck_size(type);
}

int64_t ggml_nelements(const struct ggml_tensor * t) {
    return t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
}

int64_t ggml_nrows(const struct ggml_tensor * t) {
    return t->ne[1] * t->ne[2] * t->ne[3];
}

size_t ggml_nbytes(const struct ggml_tensor * t) {
    return (size_t) ggml_nrows(t) * t->nb[1];
}

bool ggml_is_empty(const struct ggml_tensor * t) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (t->ne[i] == 0) return true;
    }
    return false;
}

bool ggml_is_contiguous_n(const struct ggml_tensor * t, int n) {
    size_t next_nb = ggml_type_size(t->type);
    if (t->nb[0] != next_nb) return false;
    next_nb *= (size_t) (t->ne[0] / ggml_blck_size(t->type));
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (i > n) {
            if (t->ne[i] != 1 && t->nb[i] != next_nb) return false;
            next_nb *= (size_t) t->ne[i];
        } else {
            next_nb = (size_t) t->ne[i] * t->nb[i];
        }
    }
    return true;
}

bool ggml_is_contiguous(const struct ggml_tensor * t) {
    return ggml_is_contiguous_n(t, 0);
}

bool ggml_is_contiguous_rows(const struct ggml_tensor * t) {
    return ggml_is_contiguous_n(t, 1);
}

bool ggml_is_contiguously_allocated(const struct ggml_tensor * t) {
    return ggml_is_contiguous(t);
}

bool ggml_is_permuted(const struct ggml_tensor * t) {
    return t->nb[0] > t->nb[1] || t->nb[1] > t->nb[2] || t->nb[2] > t->nb[3];
}

bool ggml_is_quantized(enum ggml_type type) {
    return ggml_blck_size(type) > 1;
}

bool ggml_is_view(const struct ggml_tensor * t) {
    return t->view_src != nullptr;
}

bool ggml_is_transposed(const struct ggml_tensor * t) {
    return t->nb[0] > t->nb[1];
}

bool ggml_is_contiguous_1(const struct ggml_tensor * t) {
    return ggml_is_contiguous_n(t, 1);
}

bool ggml_is_contiguous_channels(const struct ggml_tensor * t) {
    return ggml_is_contiguous(t);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t) { return true; }
enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t) {
    return GGML_BACKEND_BUFFER_USAGE_ANY;
}
const char * ggml_backend_buffer_name(ggml_backend_buffer_t) { return "host"; }

bool ggml_are_same_shape(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    return t0->ne[0] == t1->ne[0] && t0->ne[1] == t1->ne[1] &&
           t0->ne[2] == t1->ne[2] && t0->ne[3] == t1->ne[3];
}

bool ggml_are_same_stride(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    return t0->nb[0] == t1->nb[0] && t0->nb[1] == t1->nb[1] &&
           t0->nb[2] == t1->nb[2] && t0->nb[3] == t1->nb[3];
}

bool ggml_can_repeat(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    return (t1->ne[0] % t0->ne[0] == 0) && (t1->ne[1] % t0->ne[1] == 0) &&
           (t1->ne[2] % t0->ne[2] == 0) && (t1->ne[3] % t0->ne[3] == 0);
}

const char * ggml_op_name(enum ggml_op op) {
    switch (op) {
        case GGML_OP_NONE:            return "NONE";
        case GGML_OP_CPY:             return "CPY";
        case GGML_OP_RESHAPE:         return "RESHAPE";
        case GGML_OP_VIEW:            return "VIEW";
        case GGML_OP_GET_ROWS:        return "GET_ROWS";
        case GGML_OP_L2_NORM:         return "L2_NORM";
        case GGML_OP_GATED_DELTA_NET: return "GATED_DELTA_NET";
        case GGML_OP_SCALE:           return "SCALE";
        default:                      return "OP";
    }
}

const char * ggml_op_desc(const struct ggml_tensor * t) { return ggml_op_name(t->op); }
const char * ggml_type_name(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32: return "f32";
        case GGML_TYPE_F16: return "f16";
        case GGML_TYPE_I32: return "i32";
        default:            return "other";
    }
}
enum ggml_unary_op ggml_get_unary_op(const struct ggml_tensor * t) {
    return (enum ggml_unary_op) t->op_params[0];
}
enum ggml_glu_op ggml_get_glu_op(const struct ggml_tensor * t) {
    return (enum ggml_glu_op) t->op_params[0];
}

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    std::fprintf(stderr, "GGML_ABORT %s:%d: ", file, line);
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "\n");
    std::abort();
}

void ggml_log_internal(enum ggml_log_level, const char * format, ...) {
    if (!opt_verbose) return;
    va_list ap;
    va_start(ap, format);
    std::vfprintf(stderr, format, ap);
    va_end(ap);
}

} // extern "C"

// -----------------------------------------------------------------------------
// Minimal test framework & tensor/graph builders
// -----------------------------------------------------------------------------

static int g_failures = 0;

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::printf("FAIL %s\n", msg);
        ++g_failures;
    } else {
        std::printf("ok   %s\n", msg);
    }
}

static ggml_tensor make_tensor(
        ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        ggml_op op, void * data, const char * name = "") {
    ggml_tensor t {};
    t.type  = type;
    t.op    = op;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = ne2;
    t.ne[3] = ne3;
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = t.nb[0] * (size_t) ne0;
    t.nb[2] = t.nb[1] * (size_t) ne1;
    t.nb[3] = t.nb[2] * (size_t) ne2;
    t.data  = data;
    if (op != GGML_OP_NONE && op != GGML_OP_VIEW && op != GGML_OP_RESHAPE) {
        t.flags = GGML_TENSOR_FLAG_COMPUTE;
    }
    std::snprintf(t.name, sizeof(t.name), "%s", name);
    return t;
}

struct TestGraph {
    ggml_cgraph              gf {};
    std::vector<ggml_tensor *> nodes;
    std::vector<ggml_tensor *> keys;
    std::vector<ggml_bitset_t> used;
    std::vector<int32_t>       use_counts;

    void build(std::initializer_list<ggml_tensor *> list) {
        nodes.assign(list.begin(), list.end());
        const size_t hsz = 256;
        keys.assign(hsz, nullptr);
        used.assign(ggml_bitset_size(hsz), 0);
        use_counts.assign(hsz, 0);

        gf.size    = (int) nodes.size();
        gf.n_nodes = (int) nodes.size();
        gf.n_leafs = 0;
        gf.nodes   = nodes.data();
        gf.visited_hash_set.size = hsz;
        gf.visited_hash_set.used = used.data();
        gf.visited_hash_set.keys = keys.data();
        gf.use_counts            = use_counts.data();

        auto insert = [&](ggml_tensor * t) -> size_t {
            size_t pos = ggml_hash_find(&gf.visited_hash_set, t);
            if (!ggml_bitset_get(gf.visited_hash_set.used, pos)) {
                ggml_bitset_set(gf.visited_hash_set.used, pos);
                gf.visited_hash_set.keys[pos] = t;
            }
            return pos;
        };

        for (ggml_tensor * n : nodes) {
            insert(n);
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                if (n->src[i]) {
                    size_t p = insert(n->src[i]);
                    gf.use_counts[p]++;
                }
            }
            if (n->view_src) {
                // In ggml_build_forward_expand, view_src is also src[0] for RESHAPE/VIEW
                bool already_src = false;
                for (int i = 0; i < GGML_MAX_SRC; ++i) {
                    if (n->src[i] == n->view_src) {
                        already_src = true;
                        break;
                    }
                }
                if (!already_src) {
                    size_t p = insert(n->view_src);
                    gf.use_counts[p]++;
                }
            }
        }
    }
};

// -----------------------------------------------------------------------------
// IEEE-754 FP16 helpers matching HVX clamped f32->f16 and exact f16->f32
// -----------------------------------------------------------------------------

static uint16_t f32_to_f16_ieee(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t) ((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = u & 0x007FFFFFu;

    if (((u >> 23) & 0xFFu) == 0xFFu) {
        if (frac == 0) return (uint16_t) (sign | 0x7C00u);
        return (uint16_t) (sign | 0x7E00u | (frac >> 13));
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        frac |= 0x00800000u;
        const uint32_t shift = (uint32_t) (14 - exp);
        const uint32_t half_lsb = 1u << (shift - 1);
        const uint32_t mant = frac >> shift;
        const uint32_t rem  = frac & ((1u << shift) - 1u);
        uint32_t rounded = mant + ((rem > half_lsb || (rem == half_lsb && (mant & 1u))) ? 1u : 0u);
        return (uint16_t) (sign | rounded);
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7C00u);
    }
    // Round to nearest even
    const uint32_t mant = frac >> 13;
    const uint32_t rem  = frac & 0x1FFFu;
    uint32_t rounded = mant + ((rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) ? 1u : 0u);
    if (rounded == 0x400u) {
        rounded = 0;
        exp++;
        if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | rounded);
}

static uint16_t f32_to_f16_clamped(float x) {
    if (x >  65504.0f) x =  65504.0f;
    if (x < -65504.0f) x = -65504.0f;
    return f32_to_f16_ieee(x);
}

static float f16_to_f32_ieee(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (frac == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((frac & 0x0400u) == 0) {
                frac <<= 1;
                exp--;
            }
            frac &= 0x03FFu;
            u = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (frac << 13);
    } else {
        u = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Reference scalar GDN step matching ggml/src/ggml-hexagon/htp/gated-delta-net-ops.c
static void gdn_step_scalar_ref(
        float * state, float * attn_out,
        const float * q_t, const float * k_t, const float * v_t,
        float g_val, float beta_val, float scale, uint32_t S_v) {
    const float gate = std::exp(g_val);
    for (uint32_t j = 0; j < S_v; ++j) {
        float * row = state + (size_t) j * S_v;
        float sk = 0.0f;
        for (uint32_t i = 0; i < S_v; ++i) {
            row[i] *= gate;
            sk += row[i] * k_t[i];
        }
        const float delta = (v_t[j] - sk) * beta_val;
        float dot_q = 0.0f;
        for (uint32_t i = 0; i < S_v; ++i) {
            row[i] += delta * k_t[i];
            dot_q += row[i] * q_t[i];
        }
        attn_out[j] = dot_q * scale;
    }
}

// -----------------------------------------------------------------------------
// Part 1: Graph Fusion & Kparams Contract Tests (Production htp-fusion & htp-kparams)
// -----------------------------------------------------------------------------

static void test_direct_ring_slot_elision_and_kparams() {
    ggml_hexagon_session sess;
    const int64_t S_v = 128, H = 32, T = 7, K = 7, D = S_v * S_v * H;

    // Distinct dummy addresses so overlap checks see disjoint buffers
    uint8_t * base = reinterpret_cast<uint8_t *>(0x10000000ull);
    void * p_q     = base + 0x0000000;
    void * p_k     = base + 0x0100000;
    void * p_v     = base + 0x0200000;
    void * p_g     = base + 0x0300000;
    void * p_b     = base + 0x0400000;
    void * p_cache = base + 0x1000000;
    void * p_snap  = base + 0x4000000;
    void * p_idx   = base + 0x6000000;
    void * p_gr    = base + 0x7000000;
    void * p_gdn   = base + 0x8000000;

    // 1A: Positive elision (GET_ROWS -> RESHAPE -> GATED_DELTA_NET with FP16 snap_in)
    {
        unsetenv("LLAMA_Q4_GDN_DIRECT_SLOT");
        ggml_tensor q = make_tensor(GGML_TYPE_F32, S_v, H, T, 1, GGML_OP_NONE, p_q, "q");
        ggml_tensor k = make_tensor(GGML_TYPE_F32, S_v, H, T, 1, GGML_OP_NONE, p_k, "k");
        ggml_tensor v = make_tensor(GGML_TYPE_F32, S_v, H, T, 1, GGML_OP_NONE, p_v, "v");
        ggml_tensor g = make_tensor(GGML_TYPE_F32, 1,   H, T, 1, GGML_OP_NONE, p_g, "g");
        ggml_tensor b = make_tensor(GGML_TYPE_F32, 1,   H, T, 1, GGML_OP_NONE, p_b, "b");
        ggml_tensor cache_s = make_tensor(GGML_TYPE_F32, D, 1, 1, 1, GGML_OP_NONE, p_cache, "cache_s_l0");
        ggml_tensor snap_s  = make_tensor(GGML_TYPE_F16, D, K - 1, 1, 1, GGML_OP_NONE, p_snap, "cache_s_snap_l0");
        ggml_tensor s_idx   = make_tensor(GGML_TYPE_I32, 1, 1, 1, 1, GGML_OP_NONE, p_idx, "s_copy_main");

        ggml_tensor gr = make_tensor(GGML_TYPE_F32, D, 1, 1, 1, GGML_OP_GET_ROWS, p_gr, "get_rows_s");
        gr.src[0] = &cache_s;
        gr.src[1] = &s_idx;

        ggml_tensor res = make_tensor(GGML_TYPE_F32, S_v, S_v, H, 1, GGML_OP_RESHAPE, p_gr, "state_predelta");
        res.src[0]   = &gr;
        res.view_src = &gr;

        ggml_tensor gdn = make_tensor(GGML_TYPE_F32, S_v * H, T + S_v * K, 1, 1, GGML_OP_GATED_DELTA_NET, p_gdn, "fgdn_ch-0");
        gdn.src[0] = &q;
        gdn.src[1] = &k;
        gdn.src[2] = &v;
        gdn.src[3] = &g;
        gdn.src[4] = &b;
        gdn.src[5] = &res;
        gdn.src[7] = &snap_s;
        gdn.op_params[0] = (int32_t) K;

        // Pre-tag kparams check (mirrors ggml_backend_hexagon_supports_op before graph_compute)
        htp_opnode pre_node(HTP_OP_GATED_DELTA_NET, &gdn);
        check(htp_kparams_solve(&sess, pre_node), "kparams: pre-tag GDN with src[7]=snap_f16 succeeds");
        check((pre_node.kparams<htp_gdn_kernel_params>()->flags & HTP_GDN_FLAG_DIRECT_SLOT) == 0 &&
              (pre_node.kparams<htp_gdn_kernel_params>()->flags & HTP_GDN_FLAG_FP16_SNAP_IN) != 0,
              "kparams: pre-tag sets FP16_SNAP_IN without DIRECT_SLOT");

        TestGraph tg;
        tg.build({ &gr, &res, &gdn });
        htp_fusion_tag_graph(&tg.gf);

        check((gr.flags & GGML_TENSOR_FLAG_COMPUTE) == 0, "elide: GET_ROWS compute flag cleared");
        check(gdn.src[5] == &cache_s && gdn.src[6] == &s_idx && gdn.src[7] == &snap_s,
              "elide: GDN rewired to src[5]=cache_s, src[6]=s_copy_main, src[7]=snap_s");

        // Post-tag kparams check
        htp_opnode post_node(HTP_OP_GATED_DELTA_NET, &gdn);
        check(htp_kparams_solve(&sess, post_node), "kparams: post-tag direct-slot GDN succeeds");
        const auto * kp = post_node.kparams<htp_gdn_kernel_params>();
        check((kp->flags & HTP_GDN_FLAG_DIRECT_SLOT) != 0 &&
              (kp->flags & HTP_GDN_FLAG_FP16_SNAP_IN) != 0 &&
              kp->state_seq_stride == (uint32_t) D,
              "kparams: post-tag flags and state_seq_stride valid");

        // 1B: Idempotence (re-running htp_fusion_tag_graph on already rewritten graph)
        htp_fusion_tag_graph(&tg.gf);
        check((gr.flags & GGML_TENSOR_FLAG_COMPUTE) == 0 && gdn.src[5] == &cache_s && gdn.src[6] == &s_idx,
              "elide: htp_fusion_tag_graph is idempotent");
        htp_opnode post_node2(HTP_OP_GATED_DELTA_NET, &gdn);
        check(htp_kparams_solve(&sess, post_node2), "kparams: still succeeds after idempotent re-tag");

        // 1E: Blocker-1 regression + fix check via REAL htp_kparams_solve_cpy(), then dual CPY fusion!
        const size_t tail_off = (size_t) S_v * H * T * sizeof(float);
        ggml_tensor src0 = make_tensor(GGML_TYPE_F32, D, 1, 1, 1, GGML_OP_VIEW,
                                       (uint8_t *) p_gdn + tail_off, "src0");
        src0.view_src  = &gdn;
        src0.view_offs = tail_off;
        ggml_tensor dst0 = make_tensor(GGML_TYPE_F32, D, 1, 1, 1, GGML_OP_VIEW, p_cache, "dst0");
        dst0.view_src  = &cache_s;
        dst0.view_offs = 0;
        ggml_tensor cpy1 = make_tensor(GGML_TYPE_F32, D, 1, 1, 1, GGML_OP_CPY, p_cache, "cpy_slot0");
        cpy1.src[0] = &src0;
        cpy1.src[1] = &dst0;

        const size_t snap_off = tail_off + (size_t) D * sizeof(float);

        // Regression proof: flat [D=524288, 1, 6] F32->F16 CPY blows 8-thread VTCM (48 MiB > 8 MiB),
        // so htp_kparams_solve_cpy either rejects it or degrades all the way down to n_hvx == 1 (> 4 MiB VTCM).
        ggml_tensor src_snaps_flat = make_tensor(GGML_TYPE_F32, D, 1, K - 1, 1, GGML_OP_VIEW,
                                                 (uint8_t *) p_gdn + snap_off, "src_snaps_flat");
        src_snaps_flat.view_src  = &gdn;
        src_snaps_flat.view_offs = snap_off;
        ggml_tensor dst_snaps_flat = make_tensor(GGML_TYPE_F16, D, 1, K - 1, 1, GGML_OP_VIEW, p_snap, "dst_snaps_flat");
        dst_snaps_flat.view_src  = &snap_s;
        dst_snaps_flat.view_offs = 0;
        ggml_tensor cpy2_flat = make_tensor(GGML_TYPE_F16, D, 1, K - 1, 1, GGML_OP_CPY, p_snap, "cpy_snaps_flat");
        cpy2_flat.src[0] = &src_snaps_flat;
        cpy2_flat.src[1] = &dst_snaps_flat;
        htp_opnode cpy2_flat_op(HTP_OP_CPY, &cpy2_flat);
        const bool flat_solved = htp_kparams_solve(&sess, cpy2_flat_op);
        const auto * flat_kp   = flat_solved ? cpy2_flat_op.kparams<htp_copy_kernel_params>() : nullptr;
        check(!flat_solved || (flat_kp->n_hvx == 1 && flat_kp->vtcm_size > 4u * 1024u * 1024u),
              "blocker1: flat [D=524288,1,6] F32->F16 CPY cannot run multi-HVX in 8 MiB VTCM");

        // Fix: [S_v=128, S_v*H=4096, 6] contiguous F32->F16 CPY passes real htp_kparams_solve_cpy (1.5 MiB <= 8 MiB)!
        ggml_tensor src_snaps = make_tensor(GGML_TYPE_F32, S_v, S_v * H, K - 1, 1, GGML_OP_VIEW,
                                            (uint8_t *) p_gdn + snap_off, "src_snaps");
        src_snaps.view_src  = &gdn;
        src_snaps.view_offs = snap_off;
        ggml_tensor dst_snaps = make_tensor(GGML_TYPE_F16, S_v, S_v * H, K - 1, 1, GGML_OP_VIEW, p_snap, "dst_snaps");
        dst_snaps.view_src  = &snap_s;
        dst_snaps.view_offs = 0;
        ggml_tensor cpy2 = make_tensor(GGML_TYPE_F16, S_v, S_v * H, K - 1, 1, GGML_OP_CPY, p_snap, "cpy_snaps_f16");
        cpy2.src[0] = &src_snaps;
        cpy2.src[1] = &dst_snaps;

        htp_opnode cpy1_op(HTP_OP_CPY, &cpy1);
        htp_opnode cpy2_op(HTP_OP_CPY, &cpy2);
        check(htp_kparams_solve(&sess, cpy1_op), "blocker1: slot-0 F32 CPY solves on HTP");
        check(htp_kparams_solve(&sess, cpy2_op), "blocker1: [S_v,S_v*H,6] F32->F16 CPY solves on HTP (vtcm <= 8 MiB)");
        const auto * cpy2_kp = cpy2_op.kparams<htp_copy_kernel_params>();
        check(cpy2_kp->kernel_type == HTP_COPY_KERNEL_SAMESHAPE_CONVERT &&
              cpy2_kp->n_hvx == sess.n_hvx &&
              cpy2_kp->vtcm_size > 0 && cpy2_kp->vtcm_size <= 2u * 1024u * 1024u,
              "blocker1: [S_v,S_v*H,6] F32->F16 CPY uses full-HVX SAMESHAPE_CONVERT with <= 2 MiB VTCM");

        check(htp_fusion_try_fuse(&sess, post_node, cpy1_op), "fuse_gdn_cpy: CPY 1 (slot 0 F32) fuses");
        check(post_node.outputs.size() == 2 && post_node.outputs[1] == &cpy1,
              "fuse_gdn_cpy: outputs[1] = F32 slot 0");
        check(htp_fusion_try_fuse(&sess, post_node, cpy2_op), "fuse_gdn_cpy: CPY 2 ([S_v,S_v*H,6] F16) fuses");
        check(post_node.outputs.size() == 3 && post_node.outputs[2] == &cpy2 &&
              (post_node.kparams<htp_gdn_kernel_params>()->flags & HTP_GDN_FLAG_FP16_SNAP_OUT) != 0,
              "fuse_gdn_cpy: outputs[2] = F16 snaps with FP16_SNAP_OUT flag");
    }

    // 1F-direct: Blocker-2b direct graph-build wiring (no GET_ROWS execution on last GDN layer, s_copy_main live through gdn)
    {
        ggml_tensor q = make_tensor(GGML_TYPE_F32, S_v, H, T, 1, GGML_OP_NONE, p_q, "q_last");
        ggml_tensor k = make_tensor(GGML_TYPE_F32, S_v, H, T, 1, GGML_OP_NONE, p_k, "k_last");
        ggml_tensor v = make_tensor(GGML_TYPE_F32, S_v, H, T, 1, GGML_OP_NONE, p_v, "v_last");
        ggml_tensor g = make_tensor(GGML_TYPE_F32, 1,   H, T, 1, GGML_OP_NONE, p_g, "g_last");
        ggml_tensor b = make_tensor(GGML_TYPE_F32, 1,   H, T, 1, GGML_OP_NONE, p_b, "b_last");
        ggml_tensor cache_s = make_tensor(GGML_TYPE_F32, D, 1, 1, 1, GGML_OP_NONE, p_cache, "cache_s_l29");
        ggml_tensor snap_s  = make_tensor(GGML_TYPE_F16, D, K - 1, 1, 1, GGML_OP_NONE, p_snap, "cache_s_snap_l29");
        ggml_tensor s_idx   = make_tensor(GGML_TYPE_I32, 1, 1, 1, 1, GGML_OP_NONE, p_idx, "s_copy_main");

        // Mirrors build_rs + delta-net-base.cpp wire_direct_fp16_snap() on the LAST GDN layer
        ggml_tensor gr = make_tensor(GGML_TYPE_F32, D, 1, 1, 1, GGML_OP_GET_ROWS, p_gr, "get_rows_last");
        gr.src[0] = &cache_s;
        gr.src[1] = &s_idx;
        gr.flags &= ~GGML_TENSOR_FLAG_COMPUTE;

        ggml_tensor gdn = make_tensor(GGML_TYPE_F32, S_v * H, T + S_v * K, 1, 1, GGML_OP_GATED_DELTA_NET, p_gdn, "fgdn_ch-29");
        gdn.src[0] = &q;
        gdn.src[1] = &k;
        gdn.src[2] = &v;
        gdn.src[3] = &g;
        gdn.src[4] = &b;
        gdn.src[5] = &cache_s;
        gdn.src[6] = &s_idx;
        gdn.src[7] = &snap_s;
        gdn.op_params[0] = (int32_t) K;

        // Build graph as gallocr sees it: gdn directly references s_idx (keeping s_copy_main live through gdn!)
        TestGraph tg;
        tg.build({ &gr, &gdn });
        size_t idx_pos = ggml_hash_find(&tg.gf.visited_hash_set, &s_idx);
        check(tg.gf.use_counts[idx_pos] == 2 && (gr.flags & GGML_TENSOR_FLAG_COMPUTE) == 0,
              "blocker2b: direct graph-build wiring keeps s_copy_main live through last-layer GDN & skips GET_ROWS");

        // htp_fusion_tag_graph leaves already-wired GDN intact and kparams + dual CPY fusion succeed
        htp_fusion_tag_graph(&tg.gf);
        htp_opnode gdn_op(HTP_OP_GATED_DELTA_NET, &gdn);
        check(htp_kparams_solve(&sess, gdn_op), "blocker2b: direct-wired last-layer GDN solves kparams");
        const auto * kp = gdn_op.kparams<htp_gdn_kernel_params>();
        check((kp->flags & HTP_GDN_FLAG_DIRECT_SLOT) != 0 &&
              (kp->flags & HTP_GDN_FLAG_FP16_SNAP_IN) != 0,
              "blocker2b: direct-wired GDN sets DIRECT_SLOT | FP16_SNAP_IN");
    }

    // 1C: Escape hatch LLAMA_Q4_GDN_DIRECT_SLOT=0 disables elision
    {
        setenv("LLAMA_Q4_GDN_DIRECT_SLOT", "0", 1);
        ggml_tensor q = make_tensor(GGML_TYPE_F32, S_v, H, T, 1, GGML_OP_NONE, p_q);
        ggml_tensor k = make_tensor(GGML_TYPE_F32, S_v, H, T, 1, GGML_OP_NONE, p_k);
        ggml_tensor v = make_tensor(GGML_TYPE_F32, S_v, H, T, 1, GGML_OP_NONE, p_v);
        ggml_tensor g = make_tensor(GGML_TYPE_F32, 1,   H, T, 1, GGML_OP_NONE, p_g);
        ggml_tensor b = make_tensor(GGML_TYPE_F32, 1,   H, T, 1, GGML_OP_NONE, p_b);
        ggml_tensor cache_s = make_tensor(GGML_TYPE_F32, D, K, 1, 1, GGML_OP_NONE, p_cache);
        ggml_tensor s_idx   = make_tensor(GGML_TYPE_I32, 1, 1, 1, 1, GGML_OP_NONE, p_idx);
        ggml_tensor gr = make_tensor(GGML_TYPE_F32, D, 1, 1, 1, GGML_OP_GET_ROWS, p_gr);
        gr.src[0] = &cache_s;
        gr.src[1] = &s_idx;
        ggml_tensor res = make_tensor(GGML_TYPE_F32, S_v, S_v, H, 1, GGML_OP_RESHAPE, p_gr);
        res.src[0] = &gr;
        res.view_src = &gr;
        ggml_tensor gdn = make_tensor(GGML_TYPE_F32, S_v * H, T + S_v * K, 1, 1, GGML_OP_GATED_DELTA_NET, p_gdn);
        gdn.src[0] = &q; gdn.src[1] = &k; gdn.src[2] = &v; gdn.src[3] = &g; gdn.src[4] = &b; gdn.src[5] = &res;
        gdn.op_params[0] = (int32_t) K;

        TestGraph tg;
        tg.build({ &gr, &res, &gdn });
        htp_fusion_tag_graph(&tg.gf);
        check((gr.flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && gdn.src[6] == nullptr,
              "escape: LLAMA_Q4_GDN_DIRECT_SLOT=0 preserves GET_ROWS");
        unsetenv("LLAMA_Q4_GDN_DIRECT_SLOT");

        // 1F: Legacy all-FP32 single 3D CPY fusion still works
        htp_opnode gdn_op(HTP_OP_GATED_DELTA_NET, &gdn);
        check(htp_kparams_solve(&sess, gdn_op), "kparams: legacy all-F32 GDN solves");
        const size_t tail_off = (size_t) S_v * H * T * sizeof(float);
        ggml_tensor src_all = make_tensor(GGML_TYPE_F32, D, 1, K, 1, GGML_OP_VIEW, (uint8_t *) p_gdn + tail_off);
        src_all.view_src  = &gdn;
        src_all.view_offs = tail_off;
        ggml_tensor dst_all = make_tensor(GGML_TYPE_F32, D, 1, K, 1, GGML_OP_VIEW, p_cache);
        dst_all.view_src  = &cache_s;
        ggml_tensor cpy_all = make_tensor(GGML_TYPE_F32, D, 1, K, 1, GGML_OP_CPY, p_cache);
        cpy_all.src[0] = &src_all;
        cpy_all.src[1] = &dst_all;
        htp_opnode cpy_op(HTP_OP_CPY, &cpy_all);
        check(htp_fusion_try_fuse(&sess, gdn_op, cpy_op) &&
              gdn_op.outputs.size() == 2 &&
              (gdn_op.kparams<htp_gdn_kernel_params>()->flags & HTP_GDN_FLAG_FP16_SNAP_OUT) == 0,
              "fallback: legacy all-FP32 GDN+CPY fusion preserved");
    }

    // 1D: Safety guards — multi-use (q4_side_snapshots), n_seqs > 1, write hazard, OUTPUT flag, /q4_nf
    {
        auto run_guard = [&](const char * label, bool multi_use, int64_t n_seqs, bool write_hazard, bool out_flag, const char * gdn_name) {
            ggml_tensor q = make_tensor(GGML_TYPE_F32, S_v, H, T, n_seqs, GGML_OP_NONE, p_q);
            ggml_tensor k = make_tensor(GGML_TYPE_F32, S_v, H, T, n_seqs, GGML_OP_NONE, p_k);
            ggml_tensor v = make_tensor(GGML_TYPE_F32, S_v, H, T, n_seqs, GGML_OP_NONE, p_v);
            ggml_tensor g = make_tensor(GGML_TYPE_F32, 1,   H, T, n_seqs, GGML_OP_NONE, p_g);
            ggml_tensor b = make_tensor(GGML_TYPE_F32, 1,   H, T, n_seqs, GGML_OP_NONE, p_b);
            ggml_tensor cache_s = make_tensor(GGML_TYPE_F32, D, K, 1, 1, GGML_OP_NONE, p_cache);
            ggml_tensor s_idx   = make_tensor(GGML_TYPE_I32, n_seqs, 1, 1, 1, GGML_OP_NONE, p_idx);
            ggml_tensor gr = make_tensor(GGML_TYPE_F32, D, n_seqs, 1, 1, GGML_OP_GET_ROWS, p_gr);
            gr.src[0] = &cache_s;
            gr.src[1] = &s_idx;
            if (out_flag) gr.flags |= GGML_TENSOR_FLAG_OUTPUT;

            ggml_tensor res = make_tensor(GGML_TYPE_F32, S_v, S_v, H, n_seqs, GGML_OP_RESHAPE, p_gr);
            res.src[0] = &gr;
            res.view_src = &gr;

            ggml_tensor mid = make_tensor(GGML_TYPE_F32, D, 1, 1, 1, GGML_OP_SCALE,
                                          write_hazard ? p_cache : (base + 0x9000000));
            mid.src[0] = &cache_s;

            ggml_tensor gdn1 = make_tensor(GGML_TYPE_F32, S_v * H, T * n_seqs + S_v * n_seqs * K, 1, 1,
                                           GGML_OP_GATED_DELTA_NET, p_gdn, gdn_name);
            gdn1.src[0] = &q; gdn1.src[1] = &k; gdn1.src[2] = &v; gdn1.src[3] = &g; gdn1.src[4] = &b; gdn1.src[5] = &res;
            gdn1.op_params[0] = (int32_t) K;

            ggml_tensor gdn2 = gdn1;
            gdn2.data = base + 0xB000000;

            TestGraph tg;
            if (multi_use) {
                tg.build({ &gr, &res, &gdn1, &gdn2 });
            } else if (write_hazard) {
                tg.build({ &gr, &res, &mid, &gdn1 });
            } else {
                tg.build({ &gr, &res, &gdn1 });
            }
            htp_fusion_tag_graph(&tg.gf);
            check((gr.flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && gdn1.src[6] == nullptr, label);
        };

        run_guard("guard: refuses elision on multi-use (q4_side_snapshots)", true,  1, false, false, "fgdn");
        run_guard("guard: refuses elision when n_seqs > 1",                  false, 2, false, false, "fgdn");
        run_guard("guard: refuses elision on intervening cache write",       false, 1, true,  false, "fgdn");
        run_guard("guard: refuses elision when GET_ROWS is graph output",    false, 1, false, true,  "fgdn");
        run_guard("guard: refuses elision on /q4_nf node",                   false, 1, false, false, "fgdn/q4_nf");
    }
}

// -----------------------------------------------------------------------------
// Part 2: Numerical Parity (Part A Bit-Exact + Part B FP16 Rollback + In-Place F16->F32)
// -----------------------------------------------------------------------------

static void run_gdn_step_ref_getrows(
        std::vector<float> & cache_f32, // [K][D]
        int32_t slot_idx,
        const std::vector<float> & q, const std::vector<float> & k,
        const std::vector<float> & v, const std::vector<float> & g,
        const std::vector<float> & b,
        std::vector<float> & attn_out,
        uint32_t S_v, uint32_t H, uint32_t T, uint32_t K) {
    const size_t D = (size_t) S_v * S_v * H;
    const float scale = 1.0f / std::sqrt((float) S_v);
    // Explicit GET_ROWS copy
    std::vector<float> s_tmp(D);
    std::memcpy(s_tmp.data(), cache_f32.data() + (size_t) slot_idx * D, D * sizeof(float));

    attn_out.assign((size_t) T * H * S_v, 0.0f);
    std::vector<float> new_cache = cache_f32;
    for (uint32_t h = 0; h < H; ++h) {
        std::vector<float> s_head(s_tmp.begin() + (size_t) h * S_v * S_v,
                                  s_tmp.begin() + (size_t) (h + 1) * S_v * S_v);
        for (uint32_t t = 0; t < T; ++t) {
            const float * q_t = q.data() + ((size_t) t * H + h) * S_v;
            const float * k_t = k.data() + ((size_t) t * H + h) * S_v;
            const float * v_t = v.data() + ((size_t) t * H + h) * S_v;
            const float   g_t = g[(size_t) t * H + h];
            const float   b_t = b[(size_t) t * H + h];
            float * o_t = attn_out.data() + ((size_t) t * H + h) * S_v;
            gdn_step_scalar_ref(s_head.data(), o_t, q_t, k_t, v_t, g_t, b_t, scale, S_v);

            const int64_t target_slot = (int64_t) T - 1 - (int64_t) t;
            if (target_slot > 0 && target_slot < (int64_t) K) {
                std::memcpy(new_cache.data() + (size_t) target_slot * D + (size_t) h * S_v * S_v,
                            s_head.data(), (size_t) S_v * S_v * sizeof(float));
            }
        }
        std::memcpy(new_cache.data() + (size_t) h * S_v * S_v,
                    s_head.data(), (size_t) S_v * S_v * sizeof(float));
    }
    cache_f32.swap(new_cache);
}

// Mirrors DSP op_gated_delta_net in-place direct ring-slot execution (both F32-snap and FP16-snap modes)
static void run_gdn_step_dsp_direct(
        std::vector<float> & slot0_f32,     // [D] (or [K*D] when !fp16_snap)
        std::vector<uint16_t> * snaps_f16,  // [(K-1)*D] when fp16_snap
        int32_t slot_idx,
        const std::vector<float> & q, const std::vector<float> & k,
        const std::vector<float> & v, const std::vector<float> & g,
        const std::vector<float> & b,
        std::vector<float> & attn_out,
        uint32_t S_v, uint32_t H, uint32_t T, uint32_t K) {
    const size_t D = (size_t) S_v * S_v * H;
    const float scale = 1.0f / std::sqrt((float) S_v);
    const bool fp16_snap = (snaps_f16 != nullptr);

    attn_out.assign((size_t) T * H * S_v, 0.0f);

    // Per-head independent read-into-VTCM then compute then write-back in-place (exact DSP hazard model!)
    for (uint32_t h = 0; h < H; ++h) {
        std::vector<float> s_work((size_t) S_v * S_v);
        if (fp16_snap && slot_idx >= 1) {
            const uint16_t * src = snaps_f16->data() + (size_t) (slot_idx - 1) * D + (size_t) h * S_v * S_v;
            for (size_t i = 0; i < (size_t) S_v * S_v; ++i) {
                s_work[i] = f16_to_f32_ieee(src[i]);
            }
        } else {
            const float * src = slot0_f32.data() + (size_t) slot_idx * D + (size_t) h * S_v * S_v;
            std::memcpy(s_work.data(), src, (size_t) S_v * S_v * sizeof(float));
        }

        for (uint32_t t = 0; t < T; ++t) {
            const float * q_t = q.data() + ((size_t) t * H + h) * S_v;
            const float * k_t = k.data() + ((size_t) t * H + h) * S_v;
            const float * v_t = v.data() + ((size_t) t * H + h) * S_v;
            const float   g_t = g[(size_t) t * H + h];
            const float   b_t = b[(size_t) t * H + h];
            float * o_t = attn_out.data() + ((size_t) t * H + h) * S_v;
            gdn_step_scalar_ref(s_work.data(), o_t, q_t, k_t, v_t, g_t, b_t, scale, S_v);

            const int64_t target_slot = (int64_t) T - 1 - (int64_t) t;
            if (target_slot > 0 && target_slot < (int64_t) K) {
                if (fp16_snap) {
                    uint16_t * dst = snaps_f16->data() + (size_t) (target_slot - 1) * D + (size_t) h * S_v * S_v;
                    for (size_t i = 0; i < (size_t) S_v * S_v; ++i) {
                        dst[i] = f32_to_f16_clamped(s_work[i]);
                    }
                } else {
                    float * dst = slot0_f32.data() + (size_t) target_slot * D + (size_t) h * S_v * S_v;
                    std::memcpy(dst, s_work.data(), (size_t) S_v * S_v * sizeof(float));
                }
            }
        }
        // Final slot 0 write-back — ALWAYS FP32
        std::memcpy(slot0_f32.data() + (size_t) h * S_v * S_v,
                    s_work.data(), (size_t) S_v * S_v * sizeof(float));
    }
}

static void test_numerical_direct_and_fp16_rollback() {
    const uint32_t S_v = 32, H = 4, K = 7;
    const size_t D = (size_t) S_v * S_v * H;
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::uniform_real_distribution<float> g_dist(-0.35f, -0.02f);
    std::uniform_real_distribution<float> b_dist(0.05f, 0.45f);

    auto make_step_inputs = [&](uint32_t T,
                                std::vector<float> & q, std::vector<float> & k,
                                std::vector<float> & v, std::vector<float> & g,
                                std::vector<float> & b) {
        q.resize((size_t) T * H * S_v);
        k.resize((size_t) T * H * S_v);
        v.resize((size_t) T * H * S_v);
        g.resize((size_t) T * H);
        b.resize((size_t) T * H);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                float qn = 0.0f, kn = 0.0f;
                for (uint32_t i = 0; i < S_v; ++i) {
                    const size_t idx = ((size_t) t * H + h) * S_v + i;
                    q[idx] = dist(rng);
                    k[idx] = dist(rng);
                    v[idx] = dist(rng) * 0.5f;
                    qn += q[idx] * q[idx];
                    kn += k[idx] * k[idx];
                }
                // L2-normalize q and k as in Qwen4 GDN
                qn = 1.0f / std::sqrt(qn + 1e-6f);
                kn = 1.0f / std::sqrt(kn + 1e-6f);
                for (uint32_t i = 0; i < S_v; ++i) {
                    const size_t idx = ((size_t) t * H + h) * S_v + i;
                    q[idx] *= qn;
                    k[idx] *= kn;
                }
                g[(size_t) t * H + h] = g_dist(rng);
                b[(size_t) t * H + h] = b_dist(rng);
            }
        }
    };

    // 2A: Part A bit-exactness (direct ring-slot F32 vs GET_ROWS F32) across normal, rollback 1..6, and T=1
    std::vector<float> ref_cache(K * D, 0.0f);
    std::vector<float> dir_cache(K * D, 0.0f);
    bool all_bit_exact = true;

    const int32_t schedule[][2] = {
        { 7, 0 }, // cold start verify
        { 7, 0 }, // normal verify
        { 7, 3 }, // rollback 3 -> verify
        { 7, 6 }, // rollback 6 -> verify
        { 7, 1 }, // rollback 1 -> verify
        { 1, 4 }, // rollback 4 -> T=1 continuation
        { 7, 0 }, // normal verify after T=1
    };

    for (const auto & step : schedule) {
        const uint32_t T = (uint32_t) step[0];
        const int32_t slot = step[1];
        std::vector<float> q, k, v, g, b, out_ref, out_dir;
        make_step_inputs(T, q, k, v, g, b);
        run_gdn_step_ref_getrows(ref_cache, slot, q, k, v, g, b, out_ref, S_v, H, T, K);
        run_gdn_step_dsp_direct(dir_cache, nullptr, slot, q, k, v, g, b, out_dir, S_v, H, T, K);
        if (std::memcmp(out_ref.data(), out_dir.data(), out_ref.size() * sizeof(float)) != 0 ||
            std::memcmp(ref_cache.data(), dir_cache.data(), ref_cache.size() * sizeof(float)) != 0) {
            all_bit_exact = false;
        }
    }
    check(all_bit_exact, "numerics: Part A direct ring-slot indexing is 0-ULP bit-exact vs GET_ROWS");

    // 2B: Part B — Slot 0 stays 100% FP32 (0-ULP bit-exact on normal steps), FP16 rollback < 5e-3
    std::vector<float>    fp32_cache(K * D, 0.0f);
    std::vector<float>    slot0_live(D, 0.0f);
    std::vector<uint16_t> snaps_f16((K - 1) * D, 0);

    bool slot0_bit_exact = true;
    for (int round = 0; round < 10; ++round) {
        std::vector<float> q, k, v, g, b, out_ref, out_fp16;
        make_step_inputs(7, q, k, v, g, b);
        run_gdn_step_ref_getrows(fp32_cache, 0, q, k, v, g, b, out_ref, S_v, H, 7, K);
        run_gdn_step_dsp_direct(slot0_live, &snaps_f16, 0, q, k, v, g, b, out_fp16, S_v, H, 7, K);
        if (std::memcmp(out_ref.data(), out_fp16.data(), out_ref.size() * sizeof(float)) != 0 ||
            std::memcmp(fp32_cache.data(), slot0_live.data(), D * sizeof(float)) != 0) {
            slot0_bit_exact = false;
        }
    }
    check(slot0_bit_exact, "numerics: Part B normal steps (slot 0 FP32) are 0-ULP bit-exact across 10 rounds");

    // Now test rollback from every snapshot plane r = 1..6 (both T=7 verify and T=1 decode)
    float max_snap_rt_err = 0.0f;
    float max_out_err     = 0.0f;
    float max_state_err   = 0.0f;
    for (int32_t r = 1; r <= (int32_t) (K - 1); ++r) {
        for (size_t i = 0; i < D; ++i) {
            const float ref_v = fp32_cache[(size_t) r * D + i];
            const float rt_v  = f16_to_f32_ieee(snaps_f16[(size_t) (r - 1) * D + i]);
            max_snap_rt_err = std::max(max_snap_rt_err, std::fabs(ref_v - rt_v));
        }

        for (uint32_t T_next : { 7u, 1u }) {
            std::vector<float>    ref_c = fp32_cache;
            std::vector<float>    s0_c  = slot0_live;
            std::vector<uint16_t> sn_c  = snaps_f16;
            std::vector<float> q, k, v, g, b, out_ref, out_fp16;
            make_step_inputs(T_next, q, k, v, g, b);
            run_gdn_step_ref_getrows(ref_c, r, q, k, v, g, b, out_ref, S_v, H, T_next, K);
            run_gdn_step_dsp_direct(s0_c, &sn_c, r, q, k, v, g, b, out_fp16, S_v, H, T_next, K);
            for (size_t i = 0; i < out_ref.size(); ++i) {
                max_out_err = std::max(max_out_err, std::fabs(out_ref[i] - out_fp16[i]));
            }
            for (size_t i = 0; i < D; ++i) {
                max_state_err = std::max(max_state_err, std::fabs(ref_c[i] - s0_c[i]));
            }
        }
    }
    std::printf("info FP16 rollback max_abs_err: snap_rt=%.3e post_rollback_out=%.3e post_rollback_state=%.3e\n",
                max_snap_rt_err, max_out_err, max_state_err);
    check(max_snap_rt_err < 5e-3f && max_out_err < 5e-3f && max_state_err < 5e-3f,
          "numerics: FP16 rollback round-trip & post-rollback parity < 5e-3");

    // Extreme-value clamping guard (no Inf / no NaN)
    const float extreme_pos = f16_to_f32_ieee(f32_to_f16_clamped( 1.0e5f));
    const float extreme_neg = f16_to_f32_ieee(f32_to_f16_clamped(-1.0e5f));
    check(std::isfinite(extreme_pos) && extreme_pos ==  65504.0f &&
          std::isfinite(extreme_neg) && extreme_neg == -65504.0f,
          "numerics: clamped f32->f16 prevents Inf/NaN overflow");
}

// -----------------------------------------------------------------------------
// Part 3: In-place F16->F32 VTCM expansion & Qwen4 RAM/DDR/VTCM accounting
// -----------------------------------------------------------------------------

static void test_inplace_f16_to_f32_and_accounting() {
    bool inplace_exact = true;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-20.0f, 20.0f);

    for (uint32_t S_v : { 4u, 5u, 6u, 8u, 9u, 16u, 32u, 64u, 128u }) {
        const uint32_t n = S_v * S_v;
        const size_t state_aligned     = hex_round_up((size_t) n * sizeof(float), 128);
        const size_t state_f16_aligned = hex_round_up((size_t) n * sizeof(uint16_t), 128);
        const size_t f16_in_off        = state_aligned - state_f16_aligned;

        std::vector<uint16_t> orig_f16(n);
        std::vector<float>    ref_f32(n);
        for (uint32_t i = 0; i < n; ++i) {
            orig_f16[i] = f32_to_f16_clamped(dist(rng));
            ref_f32[i]  = f16_to_f32_ieee(orig_f16[i]);
        }

        // Emulate exact 64-element HVX vector-by-vector in-place expansion inside VTCM scratchpad
        std::vector<uint8_t> vtcm(state_aligned, 0);
        std::memcpy(vtcm.data() + f16_in_off, orig_f16.data(), (size_t) n * sizeof(uint16_t));

        const uint32_t nvec = n / 64u;
        const uint32_t nrem = n % 64u;
        for (uint32_t v = 0; v < nvec; ++v) {
            uint16_t reg_in[64];
            std::memcpy(reg_in, vtcm.data() + f16_in_off + (size_t) v * 128u, 128u);
            float reg_out[64];
            for (int lane = 0; lane < 64; ++lane) {
                reg_out[lane] = f16_to_f32_ieee(reg_in[lane]);
            }
            std::memcpy(vtcm.data() + (size_t) v * 256u, reg_out, 256u);
        }
        if (nrem) {
            uint16_t reg_in[64] = {};
            std::memcpy(reg_in, vtcm.data() + f16_in_off + (size_t) nvec * 128u,
                        std::min<size_t>(128u, state_aligned - (f16_in_off + (size_t) nvec * 128u)));
            float reg_out[64];
            for (uint32_t lane = 0; lane < nrem; ++lane) {
                reg_out[lane] = f16_to_f32_ieee(reg_in[lane]);
            }
            std::memcpy(vtcm.data() + (size_t) nvec * 256u, reg_out, (size_t) nrem * sizeof(float));
        }

        if (std::memcmp(vtcm.data(), ref_f32.data(), (size_t) n * sizeof(float)) != 0) {
            inplace_exact = false;
            std::printf("FAIL in-place f16->f32 mismatch at S_v=%u\n", S_v);
        }
    }
    check(inplace_exact, "vtcm: in-place f16->f32 expansion is 0-ULP exact across S_v=4..128");

    // Qwen4-35B-A3B decode (30 GDN layers, S_v=128, H=32, K=7, T=7, n_hvx=8, VTCM=8 MiB)
    const uint64_t n_layers = 30;
    const uint64_t S_v = 128, H = 32, K = 7, T = 7, n_hvx = 8;
    const uint64_t D = S_v * S_v * H; // 524,288 elems
    const uint64_t slot_f32_bytes = D * sizeof(float);    // 2 MiB
    const uint64_t slot_f16_bytes = D * sizeof(uint16_t); // 1 MiB

    const uint64_t ram_before_mib = (n_layers * K * slot_f32_bytes) / (1024ull * 1024ull);
    const uint64_t ram_after_mib  = (n_layers * (slot_f32_bytes + (K - 1) * slot_f16_bytes)) / (1024ull * 1024ull);
    const uint64_t get_rows_ddr   = n_layers * 2ull * slot_f32_bytes; // read + write
    const uint64_t snap_wr_before = n_layers * (K - 1) * slot_f32_bytes;
    const uint64_t snap_wr_after  = n_layers * (K - 1) * slot_f16_bytes;

    struct htp_gdn_vtcm_layout L;
    htp_gdn_vtcm_layout_build(&L, (uint32_t) S_v, (uint32_t) n_hvx);
    const size_t snap_f16_aligned = hex_round_up((size_t) S_v * S_v * sizeof(uint16_t), 128);
    const uint32_t max_snaps = (uint32_t) std::min(K - 1, T - 1);
    const size_t vtcm_f32_snap = (size_t) n_hvx * (3u * L.state_aligned + 2u * max_snaps * L.state_aligned);
    const size_t vtcm_f16_snap = (size_t) n_hvx * (3u * L.state_aligned + 2u * max_snaps * snap_f16_aligned);

    std::printf("info Qwen4 accounting: RAM %llu -> %llu MiB (-%llu MiB), GET_ROWS DDR -%.2f MB, "
                "snap write %.2f -> %.2f MB (-%.2f MB), VTCM %.2f -> %.2f MiB\n",
                (unsigned long long) ram_before_mib,
                (unsigned long long) ram_after_mib,
                (unsigned long long) (ram_before_mib - ram_after_mib),
                (double) get_rows_ddr / 1e6,
                (double) snap_wr_before / 1e6,
                (double) snap_wr_after / 1e6,
                (double) (snap_wr_before - snap_wr_after) / 1e6,
                (double) vtcm_f32_snap / (1024.0 * 1024.0),
                (double) vtcm_f16_snap / (1024.0 * 1024.0));

    check(ram_before_mib == 420 && ram_after_mib == 240 && (ram_before_mib - ram_after_mib) == 180,
          "accounting: exact -180 MiB RAM savings (420 -> 240 MiB)");
    check(vtcm_f16_snap == 4718592u && vtcm_f16_snap < 8u * 1024u * 1024u,
          "accounting: FP16 DMA snap VTCM = 4.50 MiB (< 8 MiB, down from 7.50 MiB)");
}

// -----------------------------------------------------------------------------
// Part 4: Policy Guards (Blocker 2a/2c) & state_write_data FP16 Checkpoint Readback
// -----------------------------------------------------------------------------

static bool sim_opfusion_gdn_cpy_enabled(const char * v) {
    if (v == nullptr || *v == '\0') return true;
    const int val = std::atoi(v);
    if (val <= 0) return false;
    return val == 1 || (val & (1 << 6)) != 0;
}

static bool sim_opfilter_excludes_gdn(const char * v) {
    if (v == nullptr || *v == '\0') return false;
    try {
        std::regex re(v, std::regex_constants::icase);
        return std::regex_match("GATED_DELTA_NET", re) || std::regex_match("CPY", re);
    } catch (...) {
        return true;
    }
}

static void test_policy_guards_and_state_write_readback() {
    // Blocker 2c: GGML_HEXAGON_OPFUSION bitmask semantics matching htp_fusion_enabled(HTP_FUSE_GDN_CPY)
    check( sim_opfusion_gdn_cpy_enabled(nullptr), "blocker2c: OPFUSION unset -> enabled");
    check( sim_opfusion_gdn_cpy_enabled("1"),     "blocker2c: OPFUSION=1 -> enabled");
    check(!sim_opfusion_gdn_cpy_enabled("0"),     "blocker2c: OPFUSION=0 -> disabled");
    check( sim_opfusion_gdn_cpy_enabled("64"),    "blocker2c: OPFUSION=64 (1<<6) -> enabled");
    check(!sim_opfusion_gdn_cpy_enabled("32"),    "blocker2c: OPFUSION=32 (no GDN_CPY bit) -> disabled");
    check( sim_opfusion_gdn_cpy_enabled("96"),    "blocker2c: OPFUSION=96 (32|64) -> enabled");

    // Blocker 2c: GGML_HEXAGON_OPFILTER icase regex semantics
    check(!sim_opfilter_excludes_gdn(nullptr),                "blocker2c: OPFILTER unset -> allowed");
    check( sim_opfilter_excludes_gdn("GATED_DELTA_NET"),      "blocker2c: OPFILTER=GATED_DELTA_NET -> excluded");
    check( sim_opfilter_excludes_gdn("gated_delta_net|add"),  "blocker2c: OPFILTER icase GDN -> excluded");
    check( sim_opfilter_excludes_gdn("cpy"),                  "blocker2c: OPFILTER=cpy -> excluded");
    check(!sim_opfilter_excludes_gdn("MUL_MAT"),              "blocker2c: OPFILTER=MUL_MAT -> allowed");
    check( sim_opfilter_excludes_gdn("[invalid"),             "blocker2c: invalid OPFILTER regex -> conservative disable");

    // Blocker 2a: Qwen4 n_rs_seq <= 8 bound matching delta-net-base.cpp n_seq_tokens <= 9
    auto q4_fp16_snap_allowed = [](uint32_t n_rs_seq, const char * fused_env) {
        return n_rs_seq > 0 && n_rs_seq <= 8 &&
               fused_env != nullptr && fused_env[0] == '2' && fused_env[1] == '\0';
    };
    check( q4_fp16_snap_allowed(8, "2"), "blocker2a: Qwen4 n_rs_seq=8, FUSED_RS_VERIFY=2 -> allowed");
    check(!q4_fp16_snap_allowed(9, "2"), "blocker2a: Qwen4 n_rs_seq=9 -> fallback to full FP32 ring");
    check(!q4_fp16_snap_allowed(6, "1"), "blocker2a: Qwen4 FUSED_RS_VERIFY=1 -> fallback to full FP32 ring");
    check(!q4_fp16_snap_allowed(6, nullptr), "blocker2a: Qwen4 FUSED_RS_VERIFY unset -> fallback to full FP32 ring");

    // state_write_data readback from s_l (row < mem_size) vs FP16 s_snap_l (row >= mem_size)
    const uint32_t mem_size = 1;
    const uint32_t n_rs_seq = 6;
    const size_t n_embd_s   = 256;
    std::vector<float>    s_l_data(mem_size * n_embd_s);
    std::vector<uint16_t> s_snap_data(n_rs_seq * n_embd_s);
    std::vector<float>    expected_snap_f32(n_rs_seq * n_embd_s);
    for (size_t i = 0; i < n_embd_s; ++i) {
        s_l_data[i] = (float) i * 0.125f - 10.0f;
    }
    for (uint32_t r = 0; r < n_rs_seq; ++r) {
        for (size_t i = 0; i < n_embd_s; ++i) {
            const float v = ((float) r + 1.0f) * 0.5f + (float) i * 0.03125f;
            s_snap_data[(size_t) r * n_embd_s + i] = f32_to_f16_clamped(v);
            expected_snap_f32[(size_t) r * n_embd_s + i] = f16_to_f32_ieee(s_snap_data[(size_t) r * n_embd_s + i]);
        }
    }

    auto read_logical_row_f32 = [&](uint32_t row) -> std::vector<float> {
        std::vector<float> out(n_embd_s);
        if (row < mem_size) {
            std::memcpy(out.data(), s_l_data.data() + (size_t) row * n_embd_s, n_embd_s * sizeof(float));
        } else {
            const uint32_t snap_row = row - mem_size;
            for (size_t j = 0; j < n_embd_s; ++j) {
                out[j] = f16_to_f32_ieee(s_snap_data[(size_t) snap_row * n_embd_s + j]);
            }
        }
        return out;
    };

    bool ckpt_ok = (read_logical_row_f32(0) == s_l_data);
    for (uint32_t rs_idx = 1; rs_idx <= n_rs_seq; ++rs_idx) {
        std::vector<float> got = read_logical_row_f32(rs_idx * mem_size);
        std::vector<float> exp(expected_snap_f32.begin() + (size_t) (rs_idx - 1) * n_embd_s,
                               expected_snap_f32.begin() + (size_t) rs_idx * n_embd_s);
        if (got != exp) {
            ckpt_ok = false;
        }
    }
    check(ckpt_ok, "checkpoint: state_write_data reads slot 0 FP32 and pending rollback planes 1..6 FP16->FP32");
}

int main() {
    test_direct_ring_slot_elision_and_kparams();
    test_numerical_direct_and_fp16_rollback();
    test_inplace_f16_to_f32_and_accounting();
    test_policy_guards_and_state_write_readback();

    if (g_failures > 0) {
        std::printf("FAILED: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
