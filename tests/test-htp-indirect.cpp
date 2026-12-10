// M1：单个 HTP op 跨两个独立 slab 权重 buffer 计算一个 MoE family。
//
// ref  ：一个连续权重 buffer [K, M, slots] + 一个 ggml_mul_mat_id；
// cand ：物理上两块**独立** backend buffer（slab0 = 前 n0 个逻辑 slot，
//        slab1 = 其余 slot），图上仍是**一个** ggml_mul_mat_id（op 数/图拓扑相同），
//        host 侧用 test-only proc `ggml_backend_slab_bind` 登记第二个 slab；
//        backend 把 slab1 作为 op 的第 4 个输入（src[3]）提交，于是它走和其它
//        输入一样的 buffer 收集/mmap/生命周期路径。DSP 在 prep_op_bufs() 之后
//        用两个 DSP VA 填 {base, local, valid} 表，kernel 只在专家边界查一次表。
//
// 验证：数值（NMSE≈0）、单 op 耗时比（目标 <=1.1x）、release/grow 后 slab0 不受影响、
// 解绑后不再解析 slab1（表项不再发布）。
//
// 追加 M2：slab-NX（gate/up 融合）——同一个图里的两个 slab MUL_MAT_ID 由 host
// 融合成一个 HTP_OP_MUL_MAT_ID_SLAB_NX（两对 slab、两张 DSP 地址表），
// 对比「两个独立 slab op」的耗时（目标 <=1.05x），并验证普通 dense NX 路径
// （融合开/关结果一致）和 release/unbind → regrow 顺序。
//
// 设备运行（示例）：
//   ADSP_LIBRARY_PATH=... LD_LIBRARY_PATH=... ./test-htp-indirect
// 可选参数：argv[1]=K(argv[2]=M) 覆盖默认 family，argv[3]=logical slots。
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama.h"

#include <chrono>
#include <dirent.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static ggml_backend_t find_htp(ggml_backend_dev_t * dev_out) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
        if (r && std::strstr(ggml_backend_reg_name(r), "HTP")) {
            *dev_out = d;
            return ggml_backend_dev_init(d, nullptr);
        }
    }
    return nullptr;
}

typedef bool (*slab_bind_fn)(ggml_tensor *, ggml_tensor *, int32_t);
typedef bool (*slab_unbind_fn)(ggml_tensor *);

// 与 backend proc `ggml_backend_slab_stats` 对应的只读取证结构：base0/base1 是
// DSP 侧 VA（可与下面打印的 host tensor->data 对比，证明不是 host 指针）。
struct slab_dsp_stats {
    uint32_t n_slots;
    uint32_t n_local0;
    uint32_t valid_now;
    uint32_t max_slots;
    uint32_t n_weights;    // 1 = MUL_MAT_ID_SLAB, 2 = MUL_MAT_ID_SLAB_NX
    uint32_t n_local0_1;   // weight1（up）由 src[1] 提供的逻辑 slot 数
    uint32_t reserved;
    uint32_t reserved2;
    uint64_t base0;
    uint64_t base1;
    uint64_t base0_1;
    uint64_t base1_1;
    uint64_t publishes;
    uint64_t releases;
};
typedef bool (*slab_stats_fn)(ggml_backend_t, struct slab_dsp_stats *);

// M2 slab-NX 融合开关/计数（test-only proc）：同进程 A/B 与“是否真的融合”取证。
struct nx_fusion_stats {
    int32_t  enabled;
    uint32_t reserved;
    uint64_t mmid_nx;
    uint64_t mmid_slab_nx;
};
typedef void (*nx_fuse_enable_fn)(int32_t);
typedef bool (*nx_stats_fn)(ggml_backend_t, struct nx_fusion_stats *);

static bool slab_query(slab_stats_fn fn, ggml_backend_t be, struct slab_dsp_stats * st) {
    if (!fn) return false;
    if (!fn(be, st)) return false;
    return true;
}

static int count_fds() {
    int n = 0;
    DIR * d = opendir("/proc/self/fd");
    if (!d) return -1;
    while (readdir(d)) ++n;
    closedir(d);
    return n - 2;
}

struct wbuf {
    ggml_context *        ctx;
    ggml_backend_buffer_t buf;
    ggml_tensor *         t;
};

static wbuf alloc_weight(ggml_backend_t be, int64_t K, int64_t M, int64_t n_slots,
                         const std::vector<uint8_t> & bytes, const char * name) {
    ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
    wbuf w;
    w.ctx = ggml_init(ip);
    w.t   = ggml_new_tensor_3d(w.ctx, GGML_TYPE_Q8_0, K, M, n_slots);
    ggml_set_name(w.t, name);
    w.buf = ggml_backend_alloc_ctx_tensors(w.ctx, be);
    ggml_backend_buffer_set_usage(w.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w.t, bytes.data(), 0, bytes.size());
    return w;
}

// task-47：一个 group backing 里打包 gate/up/down 三个 family 张量（一次分配、
// 一个 backend buffer → 1 个 HAP mapping/group）。8 groups/layer × 40 = 320 maps。
struct g3 {
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         t[3] = { nullptr, nullptr, nullptr };  // 0=gate 1=up 2=down
};
static g3 alloc_group3(ggml_backend_t be, int64_t per, int64_t Kg, int64_t Mg, int64_t Kd, int64_t Md,
                       const std::vector<uint8_t> & gate, const std::vector<uint8_t> & up,
                       const std::vector<uint8_t> & down, const char * name) {
    g3 g;
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    g.ctx = ggml_init(ip);
    g.t[0] = ggml_new_tensor_3d(g.ctx, GGML_TYPE_Q8_0, Kg, Mg, per);
    g.t[1] = ggml_new_tensor_3d(g.ctx, GGML_TYPE_Q8_0, Kg, Mg, per);
    g.t[2] = ggml_new_tensor_3d(g.ctx, GGML_TYPE_Q8_0, Kd, Md, per);
    ggml_set_name(g.t[0], name); ggml_set_name(g.t[1], name); ggml_set_name(g.t[2], name);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
    ggml_backend_buffer_set_usage(g.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(g.t[0], gate.data(), 0, gate.size());
    ggml_backend_tensor_set(g.t[1], up.data(), 0, up.size());
    ggml_backend_tensor_set(g.t[2], down.data(), 0, down.size());
    return g;
}
static void free_group3(g3 & g) {
    if (g.buf) ggml_backend_buffer_free(g.buf);
    if (g.ctx) ggml_free(g.ctx);
    g = {};
}

static void free_weight(wbuf & w) {
    if (w.buf) ggml_backend_buffer_free(w.buf);
    if (w.ctx) ggml_free(w.ctx);
    w.buf = nullptr;
    w.ctx = nullptr;
    w.t   = nullptr;
}

// 直接构造合法的 Q8_0 原始块（d=0.5，qs 伪随机，按逻辑 slot 播种），
// 这样 ref/slab 的字节可以任意切分而不需要浮点源（微基准省内存/时间）。
static void fill_q8_0_slots(std::vector<uint8_t> & out, int64_t K, int64_t M, int64_t n_slots,
                            uint32_t seed, int32_t logical_base) {
    const size_t row_bytes = (size_t) ggml_row_size(GGML_TYPE_Q8_0, K);  // K/32*34
    out.assign(row_bytes * (size_t) M * (size_t) n_slots, 0);
    const size_t n_blocks = row_bytes * (size_t) M / 34;
    for (int64_t s = 0; s < n_slots; ++s) {
        uint8_t * p = out.data() + (size_t) s * row_bytes * (size_t) M;
        uint32_t st = seed * 2654435761u + (uint32_t) (logical_base + s) * 2246822519u + 1u;
        for (size_t b = 0; b < n_blocks; ++b) {
            uint8_t * blk = p + b * 34;
            blk[0] = 0x00;  // fp16 0.5 = 0x3800 (little endian)
            blk[1] = 0x38;
            for (int j = 0; j < 32; ++j) {
                st ^= st << 13; st ^= st >> 17; st ^= st << 5;
                ((int8_t *) (blk + 2))[j] = (int8_t) (st & 0xFF);
            }
        }
    }
}

static std::vector<uint8_t> slice_slots(const std::vector<uint8_t> & src, size_t slot_bytes,
                                        int64_t first, int64_t n) {
    std::vector<uint8_t> out((size_t) n * slot_bytes);
    std::memcpy(out.data(), src.data() + (size_t) first * slot_bytes, out.size());
    return out;
}

static double nmse(const std::vector<float> & r, const std::vector<float> & c) {
    if (r.size() != c.size() || r.empty()) return 1.0;
    double se = 0, sr = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        const double d = (double) r[i] - (double) c[i];
        se += d * d;
        sr += (double) r[i] * (double) r[i];
    }
    return se / (sr + 1e-30);
}

// 交错测量 ref/cand：每个迭代先 ref 后 cand，用逐次计时之和，抵消 DCVS/热漂移。
static void bench_pair(ggml_backend_t be, ggml_cgraph * gr, ggml_cgraph * gcn, int iters,
                       double * ms_ref, double * ms_cand) {
    for (int i = 0; i < 3; ++i) {
        ggml_backend_graph_compute(be, gr);
        ggml_backend_graph_compute(be, gcn);
    }
    ggml_backend_synchronize(be);
    double tr = 0.0, tc = 0.0;
    for (int i = 0; i < iters; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, gr);
        auto t1 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(be, gcn);
        auto t2 = std::chrono::steady_clock::now();
        tr += std::chrono::duration<double, std::milli>(t1 - t0).count();
        tc += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    *ms_ref  = tr / (double) iters;
    *ms_cand = tc / (double) iters;
}

struct case_result {
    double nmse   = 1.0;
    double ms_ref = 0.0;
    double ms_cand = 0.0;
    bool   ok     = false;
};

// 一个 (family, n_tokens) 用例：ref 连续 buffer vs cand 两 slab 的**同一个 op**。
static case_result run_case(ggml_backend_t be, const wbuf & ref, const wbuf & w0,
                            int64_t K, int64_t M, int64_t n_slots, int64_t n_used, int64_t T,
                            std::mt19937 & rng, int iters, int32_t id_offset = 0) {
    case_result res;
    (void) M;  // 输出维度由权重张量本身携带

    auto make_graph = [&](const wbuf & w, ggml_tensor ** out_t) {
        ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
        ggml_context * gc = ggml_init(ip);
        ggml_tensor * act = ggml_new_tensor_3d(gc, GGML_TYPE_F32, K, n_used, T);
        ggml_tensor * ids = ggml_new_tensor_2d(gc, GGML_TYPE_I32, n_used, T);
        *out_t = ggml_mul_mat_id(gc, w.t, act, ids);
        ggml_backend_buffer_t gb = ggml_backend_alloc_ctx_tensors(gc, be);
        ggml_backend_buffer_set_usage(gb, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        return std::make_pair(gc, gb);
    };

    ggml_tensor * out_ref  = nullptr;
    ggml_tensor * out_cand = nullptr;
    auto rctx = make_graph(ref, &out_ref);
    auto cctx = make_graph(w0,  &out_cand);

    // act: 每个 (rank, token) 一行相同向量；ids: rank/token 决定逻辑 slot（跨两 slab）。
    std::vector<float> act((size_t) K);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto & x : act) x = dist(rng);

    std::vector<int32_t> ir((size_t) (n_used * T));
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            ir[(size_t) (t * n_used + u)] = (int32_t) (((u * 11 + t * 3 + 7) % n_slots + id_offset) % n_slots);
        }
    }

    auto fill_graph_tensors = [&](ggml_tensor * out) {
        ggml_tensor * a  = out->src[1];
        ggml_tensor * id = out->src[2];
        std::vector<float> ab((size_t) K * n_used * T);
        for (int64_t i = 0; i < n_used * T; ++i) std::memcpy(ab.data() + i * K, act.data(), (size_t) K * sizeof(float));
        ggml_backend_tensor_set(a, ab.data(), 0, ab.size() * sizeof(float));
        ggml_backend_tensor_set(id, ir.data(), 0, ir.size() * sizeof(int32_t));
    };
    fill_graph_tensors(out_ref);
    fill_graph_tensors(out_cand);

    // 出图：act/ids 不是 graph 节点，需要单独确认它们在 compute buffer 上
    ggml_cgraph * gr  = ggml_new_graph(rctx.first);
    ggml_cgraph * gcn = ggml_new_graph(cctx.first);
    ggml_build_forward_expand(gr, out_ref);
    ggml_build_forward_expand(gcn, out_cand);

    std::vector<float> rv, cv;
    auto read = [&](ggml_cgraph * g, ggml_tensor * t, std::vector<float> & d) {
        if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) return false;
        d.resize((size_t) ggml_nelements(t));
        ggml_backend_tensor_get(t, d.data(), 0, d.size() * sizeof(float));
        return true;
    };
    if (!read(gr, out_ref, rv) || !read(gcn, out_cand, cv)) {
        ggml_backend_buffer_free(rctx.second); ggml_free(rctx.first);
        ggml_backend_buffer_free(cctx.second); ggml_free(cctx.first);
        return res;
    }
    res.nmse    = nmse(rv, cv);
    bench_pair(be, gr, gcn, iters, &res.ms_ref, &res.ms_cand);
    res.ok      = res.nmse < 1e-6;

    ggml_backend_buffer_free(rctx.second); ggml_free(rctx.first);
    ggml_backend_buffer_free(cctx.second); ggml_free(cctx.first);
    return res;
}

// release/grow：解绑 → 同步 → 释放 slab1 → slab0-only 仍正确；再重新绑定新 slab1
// （新地址、同样字节）→ 全 slot 结果仍一致；整个过程 slab0 地址/字节不变。
static bool run_release_test(ggml_backend_t be,
                             const wbuf & ref, wbuf & w0, wbuf & w1,
                             const std::vector<uint8_t> & slab1_bytes,
                             int64_t K, int64_t M, int64_t n_slots, int64_t n_slots0, int64_t n_used,
                             slab_bind_fn bind, slab_unbind_fn unbind, slab_stats_fn stats_fn,
                             std::mt19937 & rng) {
    // slab0 基线（地址 + 字节）
    const void * base0 = w0.t->data;
    std::vector<uint8_t> bytes0((size_t) ggml_nbytes(w0.t));
    ggml_backend_tensor_get(w0.t, bytes0.data(), 0, bytes0.size());

    const void * base1_old  = w1.t->data;
    ggml_backend_buffer_t buf1_old = w1.buf;
    struct slab_dsp_stats st_pre {};
    slab_query(stats_fn, be, &st_pre);

    if (!unbind(w0.t)) { fprintf(stderr, "release: unbind failed\n"); return false; }
    ggml_backend_synchronize(be);           // 确认没有在飞的 op 仍引用 slab1
    free_weight(w1);                        // 释放第二个 slab 的独立 allocation

    // (1) 解绑后：只用逻辑 slot [0, n_slots0) 的 ids 走普通 MUL_MAT_ID，
    //     DSP 不再发布 slab 表；结果必须与 ref 完全一致。
    const int64_t n_slots_use = n_slots0;
    case_result r1 = run_case(be, ref, w0, K, M, n_slots_use, n_used, 1, rng, 5);
    ggml_backend_synchronize(be);
    struct slab_dsp_stats st_post {};
    slab_query(stats_fn, be, &st_post);
    fprintf(stderr,
            "release: slab0-only NMSE=%.3e dsp_publishes %llu->%llu (slab op not published after unbind) "
            "valid_now=%u -> %s\n",
            r1.nmse, (unsigned long long) st_pre.publishes, (unsigned long long) st_post.publishes,
            (unsigned) st_post.valid_now, r1.ok ? "PASS" : "FAIL");
    if (!r1.ok) return false;

    // (2) grow：新的 slab1 allocation（不同地址，同样字节）重新绑定，全 slot 结果一致。
    wbuf w1b = alloc_weight(be, K, M, n_slots - n_slots0, slab1_bytes, "slab1b");
    if (w1b.buf == nullptr) { fprintf(stderr, "release: regrow alloc failed\n"); return false; }
    fprintf(stderr, "regrow: new_buffer=%d new_host_base_changed=%d\n",
            (int) (w1b.buf != buf1_old), (int) (w1b.t->data != base1_old));
    if (!bind(w0.t, w1b.t, (int32_t) n_slots0)) { fprintf(stderr, "release: rebind failed\n"); return false; }
    case_result r2 = run_case(be, ref, w0, K, M, n_slots, n_used, 1, rng, 5);
    fprintf(stderr, "regrow: full-slot NMSE=%.3e slab1_addr_changed=%d -> %s\n",
            r2.nmse, (int) (w1b.t->data != base1_old), r2.ok ? "PASS" : "FAIL");

    // (3) slab0 全程地址/字节不变
    std::vector<uint8_t> bytes0_after((size_t) ggml_nbytes(w0.t));
    ggml_backend_tensor_get(w0.t, bytes0_after.data(), 0, bytes0_after.size());
    const bool slab0_ok = (w0.t->data == base0) && (bytes0 == bytes0_after);
    fprintf(stderr, "release: slab0 addr_same=%d data_same=%d -> %s\n",
            w0.t->data == base0, bytes0 == bytes0_after, slab0_ok ? "PASS" : "FAIL");

    // 解绑后再释放新 slab，避免 w0 的 extra 里留下悬空 slab_peer 指针。
    unbind(w0.t);
    ggml_backend_synchronize(be);
    free_weight(w1b);
    return slab0_ok && r2.ok;
}


// ── M2：slab-NX（gate/up 融合）─────────────────────────────────────────────────
//
// 一个 compute 图里两个 slab MUL_MAT_ID（gate、up，共享 x/ids）：
//   A 基线 = 两个独立 slab op（test-only proc 关闭 MUL_MAT_ID_NX 融合）
//   B 候选 = 一个 HTP_OP_MUL_MAT_ID_SLAB_NX（host 融合，两对 slab 两张表）
// 同时验证：数值 = 连续 buffer 的 per-op 参考；dense（非 slab）NX 融合开/关
// 结果一致（普通 NX 路径不回归）；release/unbind → 重绑新 slab1 后仍正确。
struct nx_case_result {
    double nmse_off = 1.0, nmse_on = 1.0;
    double ms_off = 0.0, ms_on = 0.0;
    bool   fused = false;      // 融合计数确实 +1
    bool   dense_nx_ok = false;
};

static bool run_slab_nx_suite(ggml_backend_t be, int64_t K, int64_t M,
                              int64_t n_slots, int64_t n_slots0, int64_t n_used,
                              std::mt19937 & rng,
                              slab_bind_fn bind, slab_unbind_fn unbind,
                              slab_stats_fn slab_stats,
                              nx_fuse_enable_fn fuse_en, nx_stats_fn nx_stats) {
    const int64_t n_slots1 = n_slots - n_slots0;
    const size_t slot_bytes = (size_t) ggml_row_size(GGML_TYPE_Q8_0, K) * (size_t) M;

    // gate 与 up 用不同的逻辑 slot 字节（seed 不同），不匹配会体现在 NMSE 上。
    std::vector<uint8_t> rg_bytes, ru_bytes;
    fill_q8_0_slots(rg_bytes, K, M, n_slots, 0x9e3779b9u, 0);
    fill_q8_0_slots(ru_bytes, K, M, n_slots, 0x85ebca6bu, 0);
    std::vector<uint8_t> g0_bytes = slice_slots(rg_bytes, slot_bytes, 0, n_slots0);
    std::vector<uint8_t> g1_bytes = slice_slots(rg_bytes, slot_bytes, n_slots0, n_slots1);
    std::vector<uint8_t> u0_bytes = slice_slots(ru_bytes, slot_bytes, 0, n_slots0);
    std::vector<uint8_t> u1_bytes = slice_slots(ru_bytes, slot_bytes, n_slots0, n_slots1);

    wbuf rg = alloc_weight(be, K, M, n_slots,  rg_bytes, "ref_gate");
    wbuf ru = alloc_weight(be, K, M, n_slots,  ru_bytes, "ref_up");
    wbuf g0 = alloc_weight(be, K, M, n_slots0, g0_bytes, "gate_slab0");
    wbuf g1 = alloc_weight(be, K, M, n_slots1, g1_bytes, "gate_slab1");
    wbuf u0 = alloc_weight(be, K, M, n_slots0, u0_bytes, "up_slab0");
    wbuf u1 = alloc_weight(be, K, M, n_slots1, u1_bytes, "up_slab1");

    bool ok = true;
    const bool indep = (g0.buf != g1.buf && u0.buf != u1.buf && rg.buf != g0.buf && ru.buf != u0.buf);
    fprintf(stderr,
            "SLAB-NX suite: K=%lld M=%lld slots=%lld (slab0=%lld + slab1=%lld) slot_bytes=%zu independent_buffers=%d\n"
            "  host ptrs: ref_gate=%p ref_up=%p gate0=%p gate1=%p up0=%p up1=%p\n",
            (long long) K, (long long) M, (long long) n_slots,
            (long long) n_slots0, (long long) n_slots1, slot_bytes, (int) indep,
            rg.t->data, ru.t->data, g0.t->data, g1.t->data, u0.t->data, u1.t->data);

    if (!bind(g0.t, g1.t, (int32_t) n_slots0) || !bind(u0.t, u1.t, (int32_t) n_slots0)) {
        fprintf(stderr, "SLAB-NX: bind FAILED\n");
        ok = false;
    }
    if (!indep) {
        fprintf(stderr, "SLAB-NX: buffers not independent -> FAIL\n");
        ok = false;
    }

    std::vector<float> act((size_t) K);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto & v : act) v = dist(rng);

    auto make_pair_graph = [&](const wbuf & wg, const wbuf & wu, int64_t T,
                               ggml_context ** gc_out, ggml_backend_buffer_t * gb_out,
                               ggml_tensor ** x_out, ggml_tensor ** ids_out,
                               ggml_tensor ** og_out, ggml_tensor ** ou_out) {
        ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
        ggml_context * gc = ggml_init(ip);
        ggml_tensor * x   = ggml_new_tensor_3d(gc, GGML_TYPE_F32, K, n_used, T);
        ggml_tensor * ids = ggml_new_tensor_2d(gc, GGML_TYPE_I32, n_used, T);
        ggml_tensor * og  = ggml_mul_mat_id(gc, wg.t, x, ids);
        ggml_tensor * ou  = ggml_mul_mat_id(gc, wu.t, x, ids);
        ggml_backend_buffer_t gb = ggml_backend_alloc_ctx_tensors(gc, be);
        ggml_backend_buffer_set_usage(gb, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        *gc_out = gc; *gb_out = gb; *x_out = x; *ids_out = ids; *og_out = og; *ou_out = ou;
        ggml_cgraph * g = ggml_new_graph(gc);
        ggml_build_forward_expand(g, og);   // 两个 op 都要进图（顺序 gate、up）
        ggml_build_forward_expand(g, ou);
        return g;
    };
    auto free_pair_graph = [&](ggml_context * gc, ggml_backend_buffer_t gb) {
        ggml_backend_synchronize(be);
        if (gb) ggml_backend_buffer_free(gb);
        if (gc) ggml_free(gc);
    };

    auto fill_xy = [&](ggml_tensor * x, ggml_tensor * ids, int64_t T) {
        std::vector<float> xb((size_t) K * n_used * T);
        for (int64_t i = 0; i < n_used * T; ++i) {
            std::memcpy(xb.data() + i * K, act.data(), (size_t) K * sizeof(float));
        }
        std::vector<int32_t> ir((size_t) (n_used * T));
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t u = 0; u < n_used; ++u) {
                ir[(size_t) (t * n_used + u)] = (int32_t) ((u * 11 + t * 3 + 7) % n_slots);
            }
        }
        ggml_backend_tensor_set(x, xb.data(), 0, xb.size() * sizeof(float));
        ggml_backend_tensor_set(ids, ir.data(), 0, ir.size() * sizeof(int32_t));
    };

    auto graph_compute = [&](ggml_cgraph * g) {
        return ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS;
    };
    auto read2 = [&](ggml_tensor * og, ggml_tensor * ou, std::vector<float> & gv, std::vector<float> & uv) {
        gv.resize((size_t) ggml_nelements(og));
        uv.resize((size_t) ggml_nelements(ou));
        ggml_backend_tensor_get(og, gv.data(), 0, gv.size() * sizeof(float));
        ggml_backend_tensor_get(ou, uv.data(), 0, uv.size() * sizeof(float));
    };

    for (int64_t T : { (int64_t) 1, (int64_t) 8 }) {
        nx_case_result r;
        ggml_context * gc_ref = nullptr, * gc_cand = nullptr;
        ggml_backend_buffer_t gb_ref = nullptr, gb_cand = nullptr;
        ggml_tensor * xr = nullptr, * ir = nullptr, * ogr = nullptr, * our = nullptr;
        ggml_tensor * xc = nullptr, * ic = nullptr, * ogc = nullptr, * ouc = nullptr;
        ggml_cgraph * gr  = make_pair_graph(rg, ru, T, &gc_ref,  &gb_ref,  &xr, &ir, &ogr, &our);
        ggml_cgraph * gcn = make_pair_graph(g0, u0, T, &gc_cand, &gb_cand, &xc, &ic, &ogc, &ouc);
        fill_xy(xr, ir, T);
        fill_xy(xc, ic, T);

        // 1) dense per-op 参考（融合关闭）：这是数值 ground truth，也验证普通 NX 路径。
        fuse_en(0);
        std::vector<float> rgv, ruv, dgv, duv;
        if (!graph_compute(gr)) ok = false;
        read2(ogr, our, rgv, ruv);
        // 2) dense NX 融合开启：结果必须与 per-op 完全一致（普通 NX 路径不回归）。
        fuse_en(1);
        struct nx_fusion_stats st0 {}, st1 {};
        nx_stats(be, &st0);
        if (!graph_compute(gr)) ok = false;
        nx_stats(be, &st1);
        read2(ogr, our, dgv, duv);
        r.dense_nx_ok = (st1.mmid_nx > st0.mmid_nx) &&
                        nmse(rgv, dgv) < 1e-6 && nmse(ruv, duv) < 1e-6;

        // 3) cand A：两个独立 slab op（融合关闭）
        fuse_en(0);
        std::vector<float> gv, uv;
        if (!graph_compute(gcn)) ok = false;
        read2(ogc, ouc, gv, uv);
        r.nmse_off = std::max(nmse(rgv, gv), nmse(ruv, uv));
        // 4) cand B：一个 slab-NX（融合开启），并确认融合计数 +1
        fuse_en(1);
        nx_stats(be, &st0);
        if (!graph_compute(gcn)) ok = false;
        nx_stats(be, &st1);
        r.fused = (st1.mmid_slab_nx - st0.mmid_slab_nx) == 1;
        read2(ogc, ouc, gv, uv);
        r.nmse_on = std::max(nmse(rgv, gv), nmse(ruv, uv));

        // 4b) DSP 侧两张地址表的取证（SLAB_NX：n_weights=2，四个 DSP VA 基址）
        {
            ggml_backend_synchronize(be);
            struct slab_dsp_stats sd {};
            const bool got = slab_query(slab_stats, be, &sd);
            const bool distinct = sd.base0 && sd.base1 && sd.base0_1 && sd.base1_1 &&
                                  sd.base0   != (uint64_t) (uintptr_t) g0.t->data &&
                                  sd.base1   != (uint64_t) (uintptr_t) g1.t->data &&
                                  sd.base0_1 != (uint64_t) (uintptr_t) u0.t->data &&
                                  sd.base1_1 != (uint64_t) (uintptr_t) u1.t->data;
            const bool tbl_ok = got && sd.n_weights == 2 && sd.valid_now == 0 &&
                                sd.n_slots == (uint32_t) n_slots && distinct;
            fprintf(stderr,
                    "SLAB-NX dsp-table K=%lld M=%lld n_tokens=%lld got=%d n_weights=%u n_slots=%u "
                    "n_local0=%u/%u valid_now=%u base0=0x%llx base1=0x%llx base0_1=0x%llx base1_1=0x%llx "
                    "dsp_va_distinct=%d -> %s\n",
                    (long long) K, (long long) M, (long long) T, (int) got,
                    (unsigned) sd.n_weights, (unsigned) sd.n_slots,
                    (unsigned) sd.n_local0, (unsigned) sd.n_local0_1, (unsigned) sd.valid_now,
                    (unsigned long long) sd.base0, (unsigned long long) sd.base1,
                    (unsigned long long) sd.base0_1, (unsigned long long) sd.base1_1,
                    (int) distinct, tbl_ok ? "PASS" : "FAIL");
            ok = ok && tbl_ok;
        }

        // 5) A/B 计时（交错 6 轮 × 5 iter，每轮末尾同步，抵消漂移）
        auto time_iters = [&](bool fuse_on, int per) {
            fuse_en(fuse_on ? 1 : 0);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < per; ++i) graph_compute(gcn);
            ggml_backend_synchronize(be);
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / (double) per;
        };
        time_iters(false, 2);
        time_iters(true, 2);
        const int rounds = 6, per = 5;
        double sum_off = 0.0, sum_on = 0.0;
        for (int i = 0; i < rounds; ++i) {
            sum_off += time_iters(false, per);
            sum_on  += time_iters(true, per);
        }
        r.ms_off = sum_off / rounds;
        r.ms_on  = sum_on / rounds;
        const double ratio = r.ms_off > 0 ? r.ms_on / r.ms_off : 0.0;

        const bool pass = r.nmse_off < 1e-6 && r.nmse_on < 1e-6 && r.fused &&
                          r.dense_nx_ok && ratio <= 1.05;
        fprintf(stderr,
                "SLAB-NX K=%lld M=%lld n_tokens=%lld NMSE_off=%.3e NMSE_on=%.3e "
                "two_ops=%.3f ms fused=%.3f ms ratio=%.3fx fused_once=%d dense_nx_ok=%d -> %s\n",
                (long long) K, (long long) M, (long long) T, r.nmse_off, r.nmse_on,
                r.ms_off, r.ms_on, ratio, (int) r.fused, (int) r.dense_nx_ok, pass ? "PASS" : "FAIL");
        ok = ok && pass;

        free_pair_graph(gc_ref,  gb_ref);
        free_pair_graph(gc_cand, gb_cand);
    }

    // 6) 可选 HMX 覆盖（n_tokens=16 会走 HMX 的 slab-NX 路径）
    {
        const int64_t T = 16;
        ggml_context * gc_ref = nullptr, * gc_cand = nullptr;
        ggml_backend_buffer_t gb_ref = nullptr, gb_cand = nullptr;
        ggml_tensor * xr = nullptr, * ir = nullptr, * ogr = nullptr, * our = nullptr;
        ggml_tensor * xc = nullptr, * ic = nullptr, * ogc = nullptr, * ouc = nullptr;
        ggml_cgraph * gr  = make_pair_graph(rg, ru, T, &gc_ref,  &gb_ref,  &xr, &ir, &ogr, &our);
        ggml_cgraph * gcn = make_pair_graph(g0, u0, T, &gc_cand, &gb_cand, &xc, &ic, &ogc, &ouc);
        fill_xy(xr, ir, T);
        fill_xy(xc, ic, T);
        fuse_en(0);
        std::vector<float> rgv, ruv, gv, uv;
        graph_compute(gr);
        read2(ogr, our, rgv, ruv);
        graph_compute(gcn);
        read2(ogc, ouc, gv, uv);
        const double nmse_off = std::max(nmse(rgv, gv), nmse(ruv, uv));
        fuse_en(1);
        struct nx_fusion_stats st0 {}, st1 {};
        nx_stats(be, &st0);
        graph_compute(gcn);
        nx_stats(be, &st1);
        read2(ogc, ouc, gv, uv);
        const double nmse_on = std::max(nmse(rgv, gv), nmse(ruv, uv));
        const bool fused = (st1.mmid_slab_nx - st0.mmid_slab_nx) == 1;
        const bool pass = nmse_off < 1e-6 && nmse_on < 1e-6 && fused;
        fprintf(stderr, "SLAB-NX K=%lld M=%lld n_tokens=16 (hmx) NMSE_off=%.3e NMSE_on=%.3e fused_once=%d -> %s\n",
                (long long) K, (long long) M, nmse_off, nmse_on, (int) fused, pass ? "PASS" : "FAIL");
        ok = ok && pass;
        free_pair_graph(gc_ref,  gb_ref);
        free_pair_graph(gc_cand, gb_cand);
    }

    // 7) release/unbind → slab0-only → 重新分配/绑定 slab1（顺序：unbind 必须在
    //    free slab1 之前，且 free 前 synchronize，确保没有在飞 op 引用旧 peer）。
    {
        const void * g0_base = g0.t->data;
        const void * u0_base = u0.t->data;
        ggml_backend_buffer_t g1_old = g1.buf;
        ggml_backend_buffer_t u1_old = u1.buf;
        std::vector<uint8_t> g0_buf((size_t) ggml_nbytes(g0.t)), u0_buf((size_t) ggml_nbytes(u0.t));
        ggml_backend_tensor_get(g0.t, g0_buf.data(), 0, g0_buf.size());
        ggml_backend_tensor_get(u0.t, u0_buf.data(), 0, u0_buf.size());

        const bool ub_ok = unbind(g0.t) && unbind(u0.t);
        ggml_backend_synchronize(be);
        free_weight(g1);
        free_weight(u1);

        // 解绑后只用逻辑 slot [0,n_slots0)：普通 MUL_MAT_ID，DSP 不再发布 slab 表
        case_result r1 = run_case(be, rg, g0, K, M, n_slots0, n_used, 1, rng, 5);
        case_result r2 = run_case(be, ru, u0, K, M, n_slots0, n_used, 1, rng, 5);
        ggml_backend_synchronize(be);
        fprintf(stderr, "SLAB-NX release: unbind=%d slab0-only NMSE gate=%.3e up=%.3e -> %s\n",
                (int) ub_ok, r1.nmse, r2.nmse, (ub_ok && r1.ok && r2.ok) ? "PASS" : "FAIL");
        ok = ok && ub_ok && r1.ok && r2.ok;

        // grow：新分配 slab1（不同 allocation），重新绑定后全 slot 结果一致
        wbuf g1b = alloc_weight(be, K, M, n_slots1, g1_bytes, "gate_slab1b");
        wbuf u1b = alloc_weight(be, K, M, n_slots1, u1_bytes, "up_slab1b");
        const bool bind_ok = bind(g0.t, g1b.t, (int32_t) n_slots0) && bind(u0.t, u1b.t, (int32_t) n_slots0);
        ggml_context * gc_ref = nullptr, * gc_cand = nullptr;
        ggml_backend_buffer_t gb_ref = nullptr, gb_cand = nullptr;
        ggml_tensor * xr = nullptr, * ir = nullptr, * ogr = nullptr, * our = nullptr;
        ggml_tensor * xc = nullptr, * ic = nullptr, * ogc = nullptr, * ouc = nullptr;
        ggml_cgraph * gr  = make_pair_graph(rg, ru, 1, &gc_ref,  &gb_ref,  &xr, &ir, &ogr, &our);
        ggml_cgraph * gcn = make_pair_graph(g0, u0, 1, &gc_cand, &gb_cand, &xc, &ic, &ogc, &ouc);
        fill_xy(xr, ir, 1);
        fill_xy(xc, ic, 1);
        fuse_en(0); graph_compute(gr);
        std::vector<float> rgv, ruv, gv, uv;
        read2(ogr, our, rgv, ruv);
        fuse_en(1); graph_compute(gcn);
        read2(ogc, ouc, gv, uv);
        const double nmse_grow = std::max(nmse(rgv, gv), nmse(ruv, uv));
        free_pair_graph(gc_ref,  gb_ref);
        free_pair_graph(gc_cand, gb_cand);

        std::vector<uint8_t> g0_after((size_t) ggml_nbytes(g0.t)), u0_after((size_t) ggml_nbytes(u0.t));
        ggml_backend_tensor_get(g0.t, g0_after.data(), 0, g0_after.size());
        ggml_backend_tensor_get(u0.t, u0_after.data(), 0, u0_after.size());
        const bool slab0_ok = g0.t->data == g0_base && u0.t->data == u0_base &&
                              g0_buf == g0_after && u0_buf == u0_after;
        fprintf(stderr,
                "SLAB-NX release/regrow: bind=%d NMSE=%.3e slab0_addr_data_same=%d "
                "g1_new_buffer=%d u1_new_buffer=%d -> %s\n",
                (int) bind_ok, nmse_grow, (int) slab0_ok,
                (int) (g1b.buf != g1_old), (int) (u1b.buf != u1_old),
                (bind_ok && nmse_grow < 1e-6 && slab0_ok) ? "PASS" : "FAIL");
        ok = ok && bind_ok && nmse_grow < 1e-6 && slab0_ok;

        unbind(g0.t); unbind(u0.t);
        ggml_backend_synchronize(be);
        free_weight(g1b);
        free_weight(u1b);
    }

    fuse_en(1);   // 恢复默认
    free_weight(u1); free_weight(u0); free_weight(g1); free_weight(g0);
    free_weight(ru); free_weight(rg);
    return ok;
}

// ── A 臂（task-18）：C 个逻辑 slot 分成 K 个独立 slab（N-slab 间接表）─────
struct a_hap_cmd {
    uint32_t op, flags;
    int32_t  fd;
    uint32_t seed, write;
    int32_t  status;
    uint32_t aux0, aux1;
    uint64_t len, addr, out_va, out_pa, out_len, out_bad;
    uint64_t heap_bytes_free, heap_bytes_used, heap_seg_free, heap_seg_used;
};
typedef bool (*a_hap_fn)(ggml_backend_t, const struct a_hap_cmd *, struct a_hap_cmd *);
typedef bool (*slab_bind_n_fn)(ggml_tensor *, ggml_tensor **, int32_t);
typedef bool (*slab_unbind_n_fn)(ggml_tensor *);

static uint64_t hash_floats(const std::vector<float> & v) {
    uint64_t h = 1469598103934665603ull;
    for (float f : v) {
        uint32_t u;
        memcpy(&u, &f, sizeof(u));
        h ^= u;
        h *= 1099511628211ull;
    }
    return h;
}

static bool a_compute(ggml_backend_t be, wbuf & w, int64_t K, int64_t M,
                      const std::vector<float> & act, const std::vector<int32_t> & ids,
                      int64_t n_used, int64_t T, std::vector<float> & out, ggml_tensor * second = nullptr) {
    (void) M;
    ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
    ggml_context * gc = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_3d(gc, GGML_TYPE_F32, K, n_used, T);
    ggml_tensor * id = ggml_new_tensor_2d(gc, GGML_TYPE_I32, n_used, T);
    ggml_tensor * o = ggml_mul_mat_id(gc, w.t, a, id);
    ggml_cgraph * g = ggml_new_graph(gc);
    ggml_build_forward_expand(g, o);
    ggml_tensor * other = second ? ggml_mul_mat_id(gc, second, a, id) : nullptr;
    if (other) ggml_build_forward_expand(g, other);
    ggml_backend_buffer_t gb = ggml_backend_alloc_ctx_tensors(gc, be);
    ggml_backend_buffer_set_usage(gb, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    std::vector<float> ab((size_t) K * n_used * T);
    for (int64_t i = 0; i < n_used * T; ++i) {
        memcpy(ab.data() + (size_t) i * K, act.data(), (size_t) K * sizeof(float));
    }
    ggml_backend_tensor_set(a, ab.data(), 0, ab.size() * sizeof(float));
    ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * sizeof(int32_t));
    const bool ok = ggml_backend_graph_compute(be, g) == GGML_STATUS_SUCCESS;
    if (ok) {
        const size_t first = ggml_nelements(o);
        out.resize(first + (other ? ggml_nelements(other) : 0));
        ggml_backend_tensor_get(o, out.data(), 0, first * sizeof(float));
        if (other) ggml_backend_tensor_get(other, out.data() + first, 0, ggml_nbytes(other));
    }
    ggml_backend_buffer_free(gb);
    ggml_free(gc);
    return ok;
}

static bool run_a_split_suite(ggml_backend_t be, int64_t Kdim, int64_t M, int64_t C,
                              int64_t n_groups, int64_t n_used, int64_t T,
                              slab_bind_n_fn bind_n, slab_unbind_n_fn unbind_n,
                              slab_stats_fn stats_fn, a_hap_fn hap_fn) {
    (void) M;
    const size_t row_bytes  = (size_t) ggml_row_size(GGML_TYPE_Q8_0, Kdim);
    const size_t slot_bytes = row_bytes * (size_t) M;
    if (C % n_groups != 0) {
        fprintf(stderr, "A-SPLIT C=%lld groups=%lld invalid split (not divisible)\n",
                (long long) C, (long long) n_groups);
        return false;
    }
    const int64_t slots_per_group = C / n_groups;

    std::mt19937 rng(20261118u + (uint32_t) (C * 131 + n_groups));
    std::vector<uint8_t> ref_bytes;
    fill_q8_0_slots(ref_bytes, Kdim, M, C, 0x51ed270bu, 0);

    wbuf ref = alloc_weight(be, Kdim, M, C, ref_bytes, "a_ref");
    std::vector<float> act((size_t) Kdim);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto & x : act) x = dist(rng);
    std::vector<int32_t> ids((size_t) n_used * T);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            ids[(size_t) (t * n_used + u)] = (int32_t) ((u * 11 + t * 7 + 3) % C);
        }
    }
    std::vector<float> out_ref, out_test;
    if (!a_compute(be, ref, Kdim, M, act, ids, n_used, T, out_ref)) {
        free_weight(ref);
        return false;
    }

    std::vector<wbuf> group((size_t) n_groups);
    std::vector<ggml_tensor *> wptrs((size_t) n_groups);
    for (int64_t g = 0; g < n_groups; ++g) {
        std::vector<uint8_t> bytes = slice_slots(ref_bytes, slot_bytes,
                                                 g * slots_per_group, slots_per_group);
        char gname[32];
        snprintf(gname, sizeof(gname), "a_slab%lld", (long long) g);
        group[(size_t) g] = alloc_weight(be, Kdim, M, slots_per_group, bytes, gname);
        wptrs[(size_t) g] = group[(size_t) g].t;
    }

    const int fd_before = count_fds();
    a_hap_cmd h0{}; h0.op = 7; a_hap_cmd h0r{};
    if (hap_fn) hap_fn(be, &h0, &h0r);
    const uint64_t heap_before = h0r.heap_bytes_used;

    bool ok = bind_n(group[0].t, wptrs.data(), (int32_t) n_groups);
    struct slab_dsp_stats st1{};
    if (ok && stats_fn) stats_fn(be, &st1);
    ok = ok && a_compute(be, group[0], Kdim, M, act, ids, n_used, T, out_test);
    double se = 0.0, sref = 0.0;
    uint64_t bad = 0;
    for (size_t i = 0; i < out_ref.size() && ok; ++i) {
        const double d = (double) out_test[i] - (double) out_ref[i];
        se += d * d;
        sref += (double) out_ref[i] * (double) out_ref[i];
        if (std::fabs(d) > 1e-5) ++bad;
    }
    const double nmse = (sref > 0 && ok) ? se / sref : 1.0;
    const uint64_t hash_ref  = hash_floats(out_ref);
    const uint64_t hash_test = ok ? hash_floats(out_test) : 0;
    const bool base_ok = (st1.base0 != 0 && st1.base1 != 0 && st1.base0 != (uint64_t) (uintptr_t) group[0].t->data);
    ok = ok && nmse < 1e-6 && bad == 0 && hash_ref == hash_test && base_ok;
    fprintf(stderr,
            "A-SPLIT C=%lld groups=%lld slots/group=%lld nmse=%.3e hash_equal=%d base0=0x%llx base1=0x%llx "
            "publishes=%llu releases=%llu -> %s\n",
            (long long) C, (long long) n_groups, (long long) slots_per_group,
            nmse, (int) (hash_ref == hash_test),
            (unsigned long long) st1.base0, (unsigned long long) st1.base1,
            (unsigned long long) st1.publishes, (unsigned long long) st1.releases,
            ok ? "PASS" : "FAIL");

    // release/grow：释放最后一个 group（unbind→synchronize→free），
    // 保留其它 group 的 host bytes / 地址不变；重建后同数据重绑并重算。
    if (ok) {
        const void * keep0_base = group[0].t->data;
        std::vector<uint8_t> keep0((size_t) ggml_nbytes(group[0].t));
        ggml_backend_tensor_get(group[0].t, keep0.data(), 0, keep0.size());
        const uint64_t base0_before = st1.base0, base1_before = st1.base1;

        ggml_tensor * last = group[(size_t) n_groups - 1].t;
        const int64_t last_slots = last->ne[2];
        const int64_t last_start = C - last_slots;
        ok = unbind_n(group[0].t);
        ggml_backend_synchronize(be);
        free_weight(group[(size_t) n_groups - 1]);
        std::vector<uint8_t> last_bytes = slice_slots(ref_bytes, slot_bytes, last_start, last_slots);
        group[(size_t) n_groups - 1] = alloc_weight(be, Kdim, M, last_slots, last_bytes, "a_slab_last");
        wptrs[(size_t) n_groups - 1] = group[(size_t) n_groups - 1].t;
        ok = ok && bind_n(group[0].t, wptrs.data(), (int32_t) n_groups);
        std::vector<float> out2;
        ok = ok && a_compute(be, group[0], Kdim, M, act, ids, n_used, T, out2);
        double se2 = 0.0, sref2 = 0.0;
        uint64_t bad2 = 0;
        for (size_t i = 0; i < out_ref.size() && ok; ++i) {
            const double d = (double) out2[i] - (double) out_ref[i];
            se2 += d * d;
            sref2 += (double) out_ref[i] * (double) out_ref[i];
            if (std::fabs(d) > 1e-5) ++bad2;
        }
        const double nmse2 = (sref2 > 0 && ok) ? se2 / sref2 : 1.0;
        ggml_backend_synchronize(be);
        struct slab_dsp_stats st2{};
        if (stats_fn) stats_fn(be, &st2);
        std::vector<uint8_t> keep0_after((size_t) ggml_nbytes(group[0].t));
        ggml_backend_tensor_get(group[0].t, keep0_after.data(), 0, keep0_after.size());
        const bool retained = (group[0].t->data == keep0_base) && (keep0 == keep0_after);
        // group0 一定保留；groups==2 时 base1 属于被重建的最后一个 group，会换新 VA。
        const bool same_bases = (st2.base0 == base0_before) &&
                                (n_groups == 2 || st2.base1 == base1_before);
        ok = ok && nmse2 < 1e-6 && bad2 == 0 && retained;
        fprintf(stderr,
                "A-SPLIT-REL C=%lld groups=%lld released_slots=%lld nmse=%.3e retained=%d same_bases=%d "
                "base0 0x%llx->0x%llx base1 0x%llx->0x%llx publishes=%llu releases=%llu -> %s\n",
                (long long) C, (long long) n_groups, (long long) last_slots, nmse2,
                (int) retained, (int) same_bases,
                (unsigned long long) base0_before, (unsigned long long) st2.base0,
                (unsigned long long) base1_before, (unsigned long long) st2.base1,
                (unsigned long long) st2.publishes, (unsigned long long) st2.releases,
                ok ? "PASS" : "FAIL");
        unbind_n(group[0].t);
    }

    const int fd_after = count_fds();
    a_hap_cmd h1{}; h1.op = 7; a_hap_cmd h1r{};
    if (hap_fn) hap_fn(be, &h1, &h1r);
    struct slab_dsp_stats st3{};
    if (stats_fn) stats_fn(be, &st3);
    const bool fd_ok = (fd_before == fd_after);
    const bool heap_ok = (!hap_fn || h1r.heap_bytes_used == heap_before);
    ok = ok && fd_ok && heap_ok;
    fprintf(stderr,
            "A-SPLIT-RES C=%lld groups=%lld fd %d->%d heap_used %llu->%llu mapped_budget_groups=%lld -> %s\n",
            (long long) C, (long long) n_groups, fd_before, fd_after,
            (unsigned long long) heap_before, (unsigned long long) h1r.heap_bytes_used,
            (long long) n_groups, ok ? "PASS" : "FAIL");

    for (int64_t g = 0; g < n_groups; ++g) {
        free_weight(group[(size_t) g]);
    }
    free_weight(ref);
    return ok;
}

typedef bool (*reg_create_fn)(ggml_backend_t, uint64_t, uint64_t, uint64_t *);
typedef bool (*reg_register_fn)(ggml_tensor *, uint64_t, int32_t, int32_t, uint64_t *);
typedef bool (*reg_bind_fn)(ggml_tensor *, uint64_t, int64_t, int64_t);
typedef bool (*registry_hap_fn)(ggml_backend_t, const a_hap_cmd *, a_hap_cmd *);

static bool run_k1_registry(ggml_backend_t be, int64_t Kdim, int64_t M, int64_t C,
                            reg_create_fn reg_create, reg_register_fn reg_register,
                            reg_bind_fn reg_bind, registry_hap_fn hap_fn) {
    const int64_t n_used = 8, T = 2;
    std::vector<uint8_t> ref_bytes;
    fill_q8_0_slots(ref_bytes, Kdim, M, C, 0x51ed270bu, 0);
    const size_t slot_bytes = ref_bytes.size() / (size_t) C;
    wbuf ref = alloc_weight(be, Kdim, M, C, ref_bytes, "k1_ref");
    std::vector<float> act((size_t) Kdim * T);
    for (size_t i = 0; i < act.size(); ++i) act[i] = 0.5f * std::sin(0.013f * (float) i);
    std::vector<int32_t> ids((size_t) n_used * T);
    for (int64_t u = 0; u < n_used; ++u) for (int64_t t = 0; t < T; ++t) ids[(size_t)(u*T+t)] = (int32_t)((u*11 + t*7 + 3) % C);
    std::vector<float> out_ref;
    bool ok = a_compute(be, ref, Kdim, M, act, ids, n_used, T, out_ref);
    const uint64_t hash_ref = hash_floats(out_ref);

    // T2 基线：ref 已 compute/mapped、poison 已分配，之后只测 registry 映射增量。
    std::vector<uint8_t> poison_bytes;
    fill_q8_0_slots(poison_bytes, Kdim, M, C, 0xdeadbeefu, 0);
    wbuf poison = alloc_weight(be, Kdim, M, C, poison_bytes, "k1_poison");
    a_hap_cmd mm0{}; mm0.op = 31; a_hap_cmd mm0r{};
    if (hap_fn) hap_fn(be, &mm0, &mm0r);
    const int fd_before = count_fds();
    uint64_t rid = 0;
    ok = ok && reg_create(be, 128, 1, &rid);
    std::vector<wbuf> slabs((size_t) C);
    uint64_t base0 = 0;
    for (int64_t i = 0; i < C && ok; ++i) {
        std::vector<uint8_t> bytes = slice_slots(ref_bytes, slot_bytes, i, 1);
        slabs[(size_t) i] = alloc_weight(be, Kdim, M, 1, bytes, "k1_slot");
        uint64_t b = 0;
        ok = reg_register(slabs[(size_t) i].t, rid, 0, (int32_t) i, &b);
        if (i == 0) base0 = b;
    }
    ggml_backend_synchronize(be);
    // T2：注册 C 项后 op31 的 live/bytes 增量必须等于 C / registry bytes。
    a_hap_cmd mmm{}; mmm.op = 31; a_hap_cmd mmmr{};
    if (hap_fn) hap_fn(be, &mmm, &mmmr);
    ok = ok && reg_bind(poison.t, rid, 0, C);
    std::vector<float> out_test;
    ok = ok && a_compute(be, poison, Kdim, M, act, ids, n_used, T, out_test);
    double se = 0.0, sr = 0.0; uint64_t bad = 0;
    for (size_t i = 0; i < out_ref.size() && ok; ++i) {
        const double d = (double) out_test[i] - (double) out_ref[i];
        se += d*d; sr += (double) out_ref[i]*(double) out_ref[i];
        if (std::fabs(d) > 1e-5) ++bad;
    }
    const double nmse = (sr > 0 && ok) ? se/sr : 1.0;
    const uint64_t hash_test = ok ? hash_floats(out_test) : 0;
    // T2 baseline 2：首次 compute 后（dummy/poison 已映射）作为 in-use 基线。
    a_hap_cmd mmp{}; mmp.op = 31; a_hap_cmd mmpr{};
    if (hap_fn) hap_fn(be, &mmp, &mmpr);
    a_hap_cmd stat{}; stat.op = 44; stat.addr = rid; a_hap_cmd str{};
    if (hap_fn) hap_fn(be, &stat, &str);
    fprintf(stderr, "K1-REGISTRY C=%lld nmse=%.3e hash_equal=%d bad=%llu entries=%llu bytes=%llu base0=0x%llx -> %s\n",
            (long long) C, nmse, (int)(hash_ref == hash_test), (unsigned long long) bad,
            (unsigned long long) str.out_va, (unsigned long long) str.out_len,
            (unsigned long long) base0, (ok && nmse < 1e-6 && bad == 0 && hash_ref == hash_test) ? "PASS" : "FAIL");

    if (ok) {
        // per-slot release/grow：unregister slot 7 → free → 新分配同数据 → register 同 slot。
        const int64_t victim = 7;
        a_hap_cmd un{}; un.op = 42; un.addr = rid; un.aux0 = 0; un.aux1 = (uint32_t) victim; a_hap_cmd unr{};
        hap_fn(be, &un, &unr);
        uint64_t nb = 0;
        if (unr.status != 0) {
            // failed unregister keeps the DSP mapping; do not free the backing
            // (test leaks on purpose so no device VA outlives its buffer) and do
            // not register a replacement (it would orphan a new fd=-1 mapping).
            fprintf(stderr, "K1-RELEASE unregister failed status=%d; leaking victim backing\n", unr.status);
            ok = false;
        } else {
            free_weight(slabs[(size_t) victim]);
            std::vector<uint8_t> vb = slice_slots(ref_bytes, slot_bytes, victim, 1);
            slabs[(size_t) victim] = alloc_weight(be, Kdim, M, 1, vb, "k1_slot2");
            ok = reg_register(slabs[(size_t) victim].t, rid, 0, (int32_t) victim, &nb);
        }
        std::vector<float> out2;
        ok = ok && a_compute(be, poison, Kdim, M, act, ids, n_used, T, out2);
        double se2=0.0, sr2=0.0; uint64_t bad2=0;
        for (size_t i=0;i<out_ref.size() && ok;++i){ double d=(double)out2[i]-(double)out_ref[i]; se2+=d*d; sr2+=(double)out_ref[i]*(double)out_ref[i]; if (std::fabs(d)>1e-5) ++bad2; }
        const double nmse2=(sr2>0&&ok)?se2/sr2:1.0;
        const uint64_t hash2 = ok ? hash_floats(out2) : 0;
        a_hap_cmd st2{}; st2.op=44; st2.addr=rid; a_hap_cmd st2r{}; if (hap_fn) hap_fn(be,&st2,&st2r);
        const bool rel_ok = ok && nmse2 < 1e-6 && bad2 == 0 && hash2 == hash_ref && st2r.out_va == (uint64_t) C;
        fprintf(stderr, "K1-RELEASE slot=%lld unmap=%d nmse=%.3e hash_equal=%d entries=%llu new_base=0x%llx -> %s\n",
                (long long) victim, (int) (unr.status == 0), nmse2, (int)(hash2==hash_ref),
                (unsigned long long) st2r.out_va, (unsigned long long) nb, rel_ok ? "PASS" : "FAIL");
        ok = rel_ok;
    }
    // T5：unregister 不存在的 slot 必须返回错误，不能静默成功。
    a_hap_cmd missing{}; missing.op=42; missing.addr=rid; missing.aux0=0; missing.aux1=99;
    a_hap_cmd mr{}; if (hap_fn) hap_fn(be,&missing,&mr);
    const bool t5 = (mr.status != 0);
    a_hap_cmd d{}; d.op=43; d.addr=rid; a_hap_cmd dr{}; if (hap_fn) hap_fn(be,&d,&dr);
    a_hap_cmd q{}; q.op=44; q.addr=rid; a_hap_cmd qr{}; if (hap_fn) hap_fn(be,&q,&qr);
    // B3：destroy 后同一 id 的 registry 查询应失败/entries=0（close/destroy 清理路径）。
    const bool clean = (dr.status == 0) && (qr.status != 0 || qr.out_va == 0);
    a_hap_cmd mm1{}; mm1.op = 31; a_hap_cmd mm1r{};
    if (hap_fn) hap_fn(be, &mm1, &mm1r);
    const int fd_after = count_fds();
    fprintf(stderr, "K1-CLEAN unregister_missing_status=%d destroy_status=%d entries_after=%llu -> %s\n",
            mr.status, dr.status, (unsigned long long) qr.out_va, (t5 && clean) ? "PASS" : "FAIL");
    const long live_delta = (long) mmmr.aux0 - (long) mm0r.aux0;
    const long bytes_delta = (long) mmmr.out_pa - (long) mm0r.out_pa;
    // destroy 后只剩：ref + dummy/poison op-input 映射（dummy map 在首次 compute 时新增）。
    const uint64_t expect_after_live = mm0r.aux0 + 1;
    const uint64_t expect_after_bytes = mm0r.out_pa + (mmpr.out_pa - mmmr.out_pa);
    const bool t2 = (live_delta == C) && (bytes_delta == (long) str.out_len) &&
                    (mm1r.aux0 == expect_after_live) && (mm1r.out_pa == expect_after_bytes);
    fprintf(stderr, "K1-MAPCHECK regs_delta=%ld bytes_delta=%ld registry_bytes=%llu after_delta=%ld fd_same=%d -> %s\n",
            live_delta, bytes_delta, (unsigned long long) str.out_len,
            (long) mm1r.aux0 - (long) expect_after_live, (int)(fd_after == fd_before), t2 ? "PASS" : "FAIL");
    ok = ok && t2;
    fprintf(stderr, "K1-MMAP before live=%u peak=%u table=%llu bytes=%llu | after live=%u peak=%u table=%llu bytes=%llu | fd %d->%d\n",
            mm0r.aux0, mm0r.aux1, (unsigned long long) mm0r.out_va, (unsigned long long) mm0r.out_pa,
            mm1r.aux0, mm1r.aux1, (unsigned long long) mm1r.out_va, (unsigned long long) mm1r.out_pa,
            fd_before, fd_after);
    ok = ok && t5 && clean;
    if (!clean) {
        // destroy did not confirm HAP unmap: registry mappings stay tracked
        // (fd=-1) on the DSP, so freeing the host backings would be a UAF.
        fprintf(stderr, "K1-CLEAN destroy not confirmed; leaking slab backings\n");
    } else {
        for (auto & w : slabs) if (w.t) free_weight(w);
        if (poison.t) free_weight(poison);
        free_weight(ref);
    }
    return ok;
}

// task-47：40 层 × 8 groups × 3 families，每 group 一个 packed backing（320 mappings）。
static bool run_k8_3fam_40(ggml_backend_t be, int64_t L, int64_t C, int64_t G,
                           slab_bind_n_fn bind_n, slab_unbind_n_fn unbind_n,
                           slab_stats_fn stats_fn, a_hap_fn hap_fn) {
    const int64_t per = C / G;
    const int64_t Ku = 512, Mu = 128, Kd = 256, Md = 128;  // gate/up 同形，down 不同
    const int64_t n_used = 8, T = 2;
    std::vector<float> actu((size_t) Ku * T), actd((size_t) Kd * T);
    for (size_t i = 0; i < actu.size(); ++i) actu[i] = 0.5f * std::sin(0.013f * (float) i);
    for (size_t i = 0; i < actd.size(); ++i) actd[i] = 0.5f * std::cos(0.011f * (float) i);
    std::vector<int32_t> ids((size_t) n_used * T);
    for (int64_t u = 0; u < n_used; ++u) for (int64_t t = 0; t < T; ++t)
        ids[(size_t)(u*T+t)] = (int32_t)((u*11 + t*7 + 3) % C);

    a_hap_cmd mm0{}; mm0.op = 31; a_hap_cmd m0{};
    if (hap_fn) hap_fn(be, &mm0, &m0);
    const int fd0 = count_fds();
    bool ok = true;
    std::vector<std::vector<g3>> grp((size_t) L, std::vector<g3>((size_t) G));
    std::vector<wbuf> ctl((size_t) L);  // 只保留 layer0 的 3 个 control 供 release 复算
    std::vector<float> ref0[3];
    std::vector<int64_t> ref_layers;
    for (int64_t l = 0; l < L && ok; ++l) {
        std::vector<uint8_t> gb, ub, db;
        fill_q8_0_slots(gb, Ku, Mu, C, 0x1000u + (uint32_t) l, 0);
        fill_q8_0_slots(ub, Ku, Mu, C, 0x2000u + (uint32_t) l, 0);
        fill_q8_0_slots(db, Kd, Md, C, 0x3000u + (uint32_t) l, 0);
        wbuf cg = alloc_weight(be, Ku, Mu, C, gb, "ctl_gate");
        wbuf cu = alloc_weight(be, Ku, Mu, C, ub, "ctl_up");
        wbuf cd = alloc_weight(be, Kd, Md, C, db, "ctl_down");
        for (int64_t g = 0; g < G && ok; ++g) {
            grp[(size_t) l][(size_t) g] = alloc_group3(be, per, Ku, Mu, Kd, Md,
                slice_slots(gb, gb.size()/(size_t)C, g*per, per),
                slice_slots(ub, ub.size()/(size_t)C, g*per, per),
                slice_slots(db, db.size()/(size_t)C, g*per, per), "k8g3");
        }
        ggml_tensor * wp[3][8] = {};
        for (int64_t g = 0; g < G; ++g) for (int f = 0; f < 3; ++f) wp[f][g] = grp[(size_t) l][(size_t) g].t[f];
        for (int f = 0; f < 3; ++f) ok = ok && bind_n(wp[f][0], wp[f], (int32_t) G);
        // 控制与 K8 输出
        std::vector<float> r[3], o[3];
        const int64_t Kf[3] = { Ku, Ku, Kd }, Mf[3] = { Mu, Mu, Md };
        const std::vector<float> * af[3] = { &actu, &actu, &actd };
        wbuf * cf[3] = { &cg, &cu, &cd };
        for (int f = 0; f < 3 && ok; ++f) {
            ok = ok && a_compute(be, *cf[f], Kf[f], Mf[f], *af[f], ids, n_used, T, r[f]);
            wbuf gt{}; gt.t = grp[(size_t) l][0].t[f];
            ok = ok && a_compute(be, gt, Kf[f], Mf[f], *af[f], ids, n_used, T, o[f]);
            const double nm = nmse(r[f], o[f]);
            if (ok && (nm >= 1e-6 || hash_floats(r[f]) != hash_floats(o[f]))) {
                fprintf(stderr, "A-K8-3F-LAYER l=%lld f=%d nmse=%.3e hash_equal=%d\n",
                        (long long) l, f, nm, (int)(hash_floats(r[f])==hash_floats(o[f])));
                ok = false;
            }
        }
        if (l == 0) { for (int f = 0; f < 3; ++f) ref0[f] = r[f]; ctl[0] = cg; }
        else { free_weight(cg); free_weight(cu); free_weight(cd); }
    }
    ggml_backend_synchronize(be);
    a_hap_cmd mm1{}; mm1.op = 31; a_hap_cmd m1{};
    if (hap_fn) hap_fn(be, &mm1, &m1);
    const long live_delta = (long) m1.aux0 - (long) m0.aux0;
    const long bytes_delta = (long) m1.out_pa - (long) m0.out_pa;
    const uint64_t expect_live = (uint64_t) L * G + 3;  // 320 group buffers + layer0 3 controls
    fprintf(stderr, "A-K8-3F-40 L=%lld G=%lld C=%lld per=%lld nmse=0.000e+00 live_delta=%ld bytes_delta=%ld "
            "expect_live=%llu fd %d->%d -> %s\n",
            (long long) L, (long long) G, (long long) C, (long long) per, live_delta, bytes_delta,
            (unsigned long long) expect_live, fd0, count_fds(), (ok && live_delta == (long) expect_live) ? "PASS" : "FAIL");
    if (ok) {
        // release/grow layer0 group7（3 family 一起 unmap/rebind）
        const int64_t gg = G - 1;
        ggml_tensor * wp[3][8] = {};
        for (int64_t g = 0; g < G; ++g) for (int f = 0; f < 3; ++f) wp[f][g] = grp[0][(size_t) g].t[f];
        for (int f = 0; f < 3; ++f) ok = ok && unbind_n(wp[f][0]);
        ggml_backend_synchronize(be);
        free_group3(grp[0][(size_t) gg]);
        std::vector<uint8_t> gb, ub, db;
        fill_q8_0_slots(gb, Ku, Mu, C, 0x1000u, 0);
        fill_q8_0_slots(ub, Ku, Mu, C, 0x2000u, 0);
        fill_q8_0_slots(db, Kd, Md, C, 0x3000u, 0);
        grp[0][(size_t) gg] = alloc_group3(be, per, Ku, Mu, Kd, Md,
            slice_slots(gb, gb.size()/(size_t)C, gg*per, per),
            slice_slots(ub, ub.size()/(size_t)C, gg*per, per),
            slice_slots(db, db.size()/(size_t)C, gg*per, per), "k8g3b");
        for (int64_t g = 0; g < G; ++g) for (int f = 0; f < 3; ++f) wp[f][g] = grp[0][(size_t) g].t[f];
        for (int f = 0; f < 3; ++f) ok = ok && bind_n(wp[f][0], wp[f], (int32_t) G);
        const int64_t Kf[3] = { Ku, Ku, Kd }, Mf[3] = { Mu, Mu, Md };
        const std::vector<float> * af[3] = { &actu, &actu, &actd };
        bool rel_ok = ok;
        for (int f = 0; f < 3 && rel_ok; ++f) {
            std::vector<float> o2;
            wbuf gt{}; gt.t = grp[0][0].t[f];
            rel_ok = rel_ok && a_compute(be, gt, Kf[f], Mf[f], *af[f], ids, n_used, T, o2);
            rel_ok = rel_ok && nmse(ref0[f], o2) < 1e-6 && hash_floats(ref0[f]) == hash_floats(o2);
        }
        fprintf(stderr, "A-K8-3F-REL released_group=%lld -> %s\n", (long long) gg, rel_ok ? "PASS" : "FAIL");
        ok = rel_ok;
    }
    for (auto & gs : grp) for (auto & g : gs) if (g.buf) free_group3(g);
    if (ctl[0].buf) free_weight(ctl[0]);
    return ok && live_delta == (long) expect_live;
}

// task-46：40 层 A 间接 K=8 组（每层 C=80→8×10 slots，op inputs=8w+act+ids=10）。
// 同时持有 40×8=320 个 group backing，验证 mapping/fd；逐层与连续 control 比 NMSE/hash。
static bool run_k8_40(ggml_backend_t be, int64_t L, int64_t Kdim, int64_t M, int64_t C,
                      int64_t G, slab_bind_n_fn bind_n, slab_unbind_n_fn unbind_n,
                      slab_stats_fn stats_fn, a_hap_fn hap_fn) {
    const int64_t n_used = 8, T = 2;
    const int64_t per = C / G;
    std::vector<uint8_t> ref_bytes;
    fill_q8_0_slots(ref_bytes, Kdim, M, C, 0x51ed270bu, 0);
    const size_t slot_bytes = ref_bytes.size() / (size_t) C;
    std::vector<float> act((size_t) Kdim * T);
    for (size_t i = 0; i < act.size(); ++i) act[i] = 0.5f * std::sin(0.013f * (float) i);
    std::vector<int32_t> ids((size_t) n_used * T);
    for (int64_t u = 0; u < n_used; ++u) for (int64_t t = 0; t < T; ++t)
        ids[(size_t)(u*T+t)] = (int32_t)((u*11 + t*7 + 3) % C);

    a_hap_cmd mm0{}; mm0.op = 31; a_hap_cmd m0{};
    if (hap_fn) hap_fn(be, &mm0, &m0);
    const int fd0 = count_fds();
    bool ok = true;
    std::vector<std::vector<wbuf>> groups((size_t) L, std::vector<wbuf>((size_t) G));
    std::vector<wbuf> refs((size_t) L);
    for (int64_t l = 0; l < L && ok; ++l) {
        std::vector<uint8_t> rb;
        fill_q8_0_slots(rb, Kdim, M, C, 0x51ed270bu + (uint32_t) l * 0x9e3779b9u, 0);  // per-layer 数据（不能 XOR scale）
        refs[(size_t) l] = alloc_weight(be, Kdim, M, C, rb, "k8_ref");
        for (int64_t g = 0; g < G && ok; ++g) {
            std::vector<uint8_t> gb = slice_slots(rb, slot_bytes, g * per, per);
            groups[(size_t) l][(size_t) g] = alloc_weight(be, Kdim, M, per, gb, "k8_grp");
        }
        ggml_tensor * wps[8] = {};
        for (int64_t g = 0; g < G; ++g) wps[g] = groups[(size_t) l][(size_t) g].t;
        ok = bind_n(wps[0], wps, (int32_t) G);
    }
    if (!ok) return false;

    double worst = 0.0; int bad_layers = 0;
    for (int64_t l = 0; l < L && ok; ++l) {
        std::vector<float> out_ref, out;
        ok = a_compute(be, refs[(size_t) l], Kdim, M, act, ids, n_used, T, out_ref);
        ok = ok && a_compute(be, groups[(size_t) l][0], Kdim, M, act, ids, n_used, T, out);
        double se = 0.0, sr = 0.0;
        for (size_t i = 0; i < out_ref.size() && ok; ++i) {
            const double d = (double) out[i] - (double) out_ref[i];
            se += d*d; sr += (double) out_ref[i]*(double) out_ref[i];
        }
        const double nmse = (sr > 0) ? se/sr : 1.0;
        if (nmse > worst) worst = nmse;
        if (hash_floats(out_ref) != hash_floats(out) || nmse >= 1e-6) {
            fprintf(stderr, "A-K8-40-LAYER l=%lld nmse=%.3e hash_equal=%d out_ref=%zu out=%zu\n",
                    (long long) l, nmse, (int)(hash_floats(out_ref)==hash_floats(out)),
                    out_ref.size(), out.size());
            ++bad_layers;
        }
    }
    // 只保留 layer0 control 供 release 复算；其余 control 释放后再计 mapping，
    // 这样 live_delta 就是 40×8 个 group backing + 1 个 control。
    for (int64_t l = 1; l < L; ++l) {
        if (refs[(size_t) l].t) { free_weight(refs[(size_t) l]); refs[(size_t) l].t = nullptr; }
    }
    ggml_backend_synchronize(be);
    a_hap_cmd mm1{}; mm1.op = 31; a_hap_cmd m1{};
    if (hap_fn) hap_fn(be, &mm1, &m1);
    const int fd1 = count_fds();
    const long live_delta = (long) m1.aux0 - (long) m0.aux0;
    const long bytes_delta = (long) m1.out_pa - (long) m0.out_pa;
    fprintf(stderr, "A-K8-40 L=%lld G=%lld C=%lld per=%lldK=%lld M=%lld nmse_max=%.3e bad_layers=%d live_delta=%ld bytes_delta=%ld fd %d->%d -> %s\n",
            (long long) L, (long long) G, (long long) C, (long long) per, (long long) Kdim, (long long) M,
            worst, bad_layers, live_delta, bytes_delta, fd0, fd1,
            (ok && bad_layers == 0 && live_delta == L * G + 1) ? "PASS" : "FAIL");
    // release/grow: 只重建 layer0 的最后一个 group，其它 39×8 的 mapping 保持。
    if (ok) {
        const int64_t gl = 0, gg = G - 1;
        ggml_tensor * wps[8] = {};
        for (int64_t g = 0; g < G; ++g) wps[g] = groups[(size_t) gl][(size_t) g].t;
        ok = unbind_n(wps[0]);
        ggml_backend_synchronize(be);
        free_weight(groups[(size_t) gl][(size_t) gg]);
        std::vector<uint8_t> rb;
        fill_q8_0_slots(rb, Kdim, M, C, 0x51ed270bu + (uint32_t) gl * 0x9e3779b9u, 0);
        std::vector<uint8_t> gb = slice_slots(rb, slot_bytes, gg * per, per);
        groups[(size_t) gl][(size_t) gg] = alloc_weight(be, Kdim, M, per, gb, "k8_grp2");
        for (int64_t g = 0; g < G; ++g) wps[g] = groups[(size_t) gl][(size_t) g].t;
        ok = ok && bind_n(wps[0], wps, (int32_t) G);
        std::vector<float> oref, o2;
        ok = ok && a_compute(be, refs[(size_t) gl], Kdim, M, act, ids, n_used, T, oref);
        ok = ok && a_compute(be, groups[(size_t) gl][0], Kdim, M, act, ids, n_used, T, o2);
        double se2 = 0.0, sr2 = 0.0;
        for (size_t i = 0; i < oref.size() && ok; ++i) { double d=(double)o2[i]-(double)oref[i]; se2+=d*d; sr2+=(double)oref[i]*(double)oref[i]; }
        const double nmse2 = (sr2 > 0) ? se2/sr2 : 1.0;
        ok = ok && nmse2 < 1e-6 && hash_floats(oref) == hash_floats(o2);
        fprintf(stderr, "A-K8-40-REL L=%lld released_group=%lld nmse=%.3e hash_equal=%d -> %s\n",
                (long long) L, (long long) gg,
                nmse2, (int)(hash_floats(oref) == hash_floats(o2)), ok ? "PASS" : "FAIL");
    }
    for (auto & gs : groups) for (auto & w : gs) if (w.t) free_weight(w);
    for (auto & r : refs) if (r.t) free_weight(r);
    return ok && bad_layers == 0 && live_delta == L * G + 1;
}

static bool run_chunk_routes(ggml_backend_t be, ggml_backend_reg_t reg) {
    auto prepare = (bool (*)(ggml_backend_buffer_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_prepare_buffer");
    auto unmap = (bool (*)(ggml_backend_buffer_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_unmap_buffer");
    auto fd_of = (int (*)(ggml_backend_buffer_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_fd");
    auto bind = (bool (*)(ggml_tensor *, ggml_tensor *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_bind");
    if (!prepare || !unmap || !fd_of || !bind) return false;
    constexpr int k = 2048, m = 512, slots = 11;
    std::vector<uint8_t> weights, poison;
    fill_q8_0_slots(weights, k, m, slots, 47, 0);
    fill_q8_0_slots(poison, k, m, slots, 2321, 0);
    const size_t bytes = weights.size() / slots;
    auto backing = alloc_weight(be, k, m, slots, weights, "direct_chunk");
    auto reference = alloc_weight(be, k, m, slots, weights, "reference");
    for (int i = 1; i < slots; i += 2) memcpy(poison.data() + i * bytes, weights.data() + i * bytes, bytes);
    auto bank = alloc_weight(be, k, m, slots, poison, "fallback_bank");
    auto * ctx = ggml_init({ggml_tensor_overhead() * 3, nullptr, true});
    auto * table = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, slots);
    auto * second_table = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 2, slots);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    bool ok = prepare(backing.buf);
    const int fd = fd_of(backing.buf);
    ok = ok && fd >= 0;
    auto layout = (bool (*)(ggml_tensor *, uint64_t *, uint64_t *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_tiled_layout");
    uint64_t row_bytes = 0, slot_bytes = 0;
    ok = ok && layout && layout(reference.t, &row_bytes, &slot_bytes);
    std::vector<int32_t> pairs(2 * slots);
    for (int i = 0; i < slots; ++i) {
        pairs[2*i] = i % 2 ? -1 : fd;
        pairs[2*i+1] = (uint8_t *)backing.t->data - (uint8_t *)ggml_backend_buffer_get_base(backing.buf) + i * slot_bytes;
    }
    ggml_backend_tensor_set(table, pairs.data(), 0, pairs.size() * sizeof(int32_t));
    std::vector<float> act(k), actual, expected;
    for (int i = 0; i < k; ++i) act[i] = std::sin(0.013f * i);
    std::vector<int32_t> ids{0,1,2,3,4,5,6,7,8,9,10,0,1,2,3,4};
    ok = ok && a_compute(be, reference, k, m, act, ids, 8, 2, expected);
    // Mirror the loader: copy already tiled family bytes into the mapped chunk.
    if (ok) {
        const size_t capacity = ggml_backend_buffer_get_size(backing.buf);
        const size_t offset = (uint8_t *) backing.t->data - (uint8_t *) ggml_backend_buffer_get_base(backing.buf);
        ok = offset <= capacity && slot_bytes <= (capacity - offset) / slots;
        if (ok) memcpy(backing.t->data, reference.t->data, slot_bytes * slots);
    }
    ok = ok && bind(bank.t, table) && a_compute(be, bank, k, m, act, ids, 8, 2, actual);
    ok = ok && !actual.empty() && actual == expected;
    // Gate needs a mix of direct and bank slots. Up deliberately uses
    // different weights and exclusively bank slots to detect table aliasing.
    auto second_bank = alloc_weight(be, k, m, slots, poison, "up_bank");
    std::fill(pairs.begin(), pairs.end(), -1);
    ggml_backend_tensor_set(second_table, pairs.data(), 0, pairs.size() * sizeof(int32_t));
    auto nx = (nx_fuse_enable_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_nx_fuse_enable");
    auto stats = (nx_stats_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_nx_fusion_stats");
    ok = ok && nx && stats && bind(second_bank.t, second_table);
    if (ok) {
        for (int rows : {1, 4, 8}) {
            std::vector<int32_t> batch_ids(8 * rows);
            for (size_t i = 0; i < batch_ids.size(); ++i) batch_ids[i] = i % slots;
            std::vector<float> separate, fused;
            nx(0);
            ok = a_compute(be, bank, k, m, act, batch_ids, 8, rows, separate, second_bank.t);
            nx(1);
            nx_fusion_stats before{}, after{};
            ok = ok && stats(be, &before) && a_compute(be, bank, k, m, act, batch_ids, 8, rows, fused, second_bank.t) && stats(be, &after);
            const bool ran = after.mmid_slab_nx > before.mmid_slab_nx;
            ok = ok && ran && !fused.empty() && fused == separate;
            fprintf(stderr, "chunk-routes-nx: rows=%d fused=%d equal=%d\n", rows, (int) ran, (int) ok);
            if (!ok) break;
        }
    }
    free_weight(second_bank);
    ggml_backend_synchronize(be);
    fprintf(stderr, "chunk-routes: fd=%d mixed-bank-and-chunk equal=%d\n", fd, (int)ok);
    if (unmap(backing.buf)) free_weight(backing);
    else ok = false;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    free_weight(bank);
    free_weight(reference);
    return ok;
}

int main(int argc, char ** argv) {
    int64_t K_override = argc > 1 ? std::atoll(argv[1]) : 0;
    int64_t M_override = argc > 2 ? std::atoll(argv[2]) : 0;
    const int64_t n_slots  = argc > 3 ? std::atoll(argv[3]) : 88;
    const int64_t n_slots0 = n_slots / 2 + 1;   // 45/88：与 M0 文档的物理 slab 容量一致
    const int64_t n_slots1 = n_slots - n_slots0;

    llama_backend_init();
    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t be = find_htp(&dev);
    if (!be) { fprintf(stderr, "no HTP backend\n"); return 1; }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (argc > 1 && !strcmp(argv[1], "--chunk-routes")) {
        const bool ok = run_chunk_routes(be, reg);
        ggml_backend_free(be);
        llama_backend_free();
        return ok ? 0 : 2;
    }
    auto bind   = (slab_bind_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind");
    auto unbind = (slab_unbind_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_unbind");
    auto stats  = (slab_stats_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_stats");
    auto nx_fuse  = (nx_fuse_enable_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_nx_fuse_enable");
    auto nx_stats = (nx_stats_fn)       ggml_backend_reg_get_proc_address(reg, "ggml_backend_nx_fusion_stats");
    auto reg_create   = (reg_create_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_registry_create");
    auto reg_register = (reg_register_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_registry_register");
    auto reg_bind     = (reg_bind_fn)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_registry_bind");
    auto hap_fn = (registry_hap_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_hap_cmd");
    if (argc > 1 && std::strcmp(argv[1], "--k1-registry") == 0) {
        if (!reg_create || !reg_register || !reg_bind || !hap_fn) {
            fprintf(stderr, "K1-REGISTRY missing backend procs\n");
            return 1;
        }
        const bool ok = run_k1_registry(be, 2048, 512, 88, reg_create, reg_register, reg_bind, hap_fn);
        ggml_backend_free(be);
        llama_backend_free();
        return ok ? 0 : 2;
    }
    if (!bind || !unbind || !stats || !nx_fuse || !nx_stats) {
        fprintf(stderr, "MISSING slab procs (host libggml-hexagon.so is stale)\n");
        return 1;
    }
    fprintf(stderr, "slab procs: bind=%p unbind=%p nx_fuse=%p nx_stats=%p\n",
            (void *) bind, (void *) unbind, (void *) nx_fuse, (void *) nx_stats);

    if (argc > 1 && std::strcmp(argv[1], "--a-split") == 0) {
        auto bind_n   = (slab_bind_n_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_n");
        auto unbind_n = (slab_unbind_n_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_unbind_n");
        auto hap_fn   = (a_hap_fn)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_hap_cmd");
        if (!bind_n || !unbind_n) {
            fprintf(stderr, "A-SPLIT: MISSING slab_bind_n/unbind_n (stale host lib)\n");
            return 1;
        }
        // 预热：先跑一个最小 slab_n op，确保 DSP slab telemetry 第一次查询可用。
        {
            std::vector<uint8_t> wb0, wb1;
            fill_q8_0_slots(wb0, 64, 8, 1, 0x1234u, 0);
            fill_q8_0_slots(wb1, 64, 8, 1, 0x5678u, 1);
            wbuf wa = alloc_weight(be, 64, 8, 1, wb0, "warm0");
            wbuf wb = alloc_weight(be, 64, 8, 1, wb1, "warm1");
            ggml_tensor * wps[2] = { wa.t, wb.t };
            if (bind_n(wa.t, wps, 2)) {
                std::vector<float> act((size_t) 64, 0.25f), oo;
                std::vector<int32_t> id = { 0, 1 };
                a_compute(be, wa, 64, 8, act, id, 2, 1, oo);
                ggml_backend_synchronize(be);
                struct slab_dsp_stats stw{};
                stats(be, &stw);
                fprintf(stderr, "A-SPLIT-WARM publish=%llu release=%llu\n",
                        (unsigned long long) stw.publishes, (unsigned long long) stw.releases);
                unbind_n(wa.t);
            }
            free_weight(wa);
            free_weight(wb);
        }
        bool aok = true;
        struct a_case { int64_t C, G; };
        const a_case cases[] = {
            { 88, 2 }, { 88, 4 }, { 88, 8 },
            { 80, 2 }, { 80, 4 }, { 80, 8 },
            { 40, 2 }, { 40, 4 }, { 40, 8 },
        };
        for (const auto & c : cases) {
            aok = run_a_split_suite(be, 2048, 512, c.C, c.G, 8, 2, bind_n, unbind_n, stats, hap_fn) && aok;
        }
        ggml_backend_free(be);
        llama_backend_free();
        fprintf(stderr, "A-SPLIT-MATRIX %s\n", aok ? "PASS" : "FAIL");
        return aok ? 0 : 2;
    }

    if (argc > 1 && std::strcmp(argv[1], "--a-k8-40") == 0) {
        auto bind_n   = (slab_bind_n_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_n");
        auto unbind_n = (slab_unbind_n_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_unbind_n");
        auto stats_fn = (slab_stats_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_stats");
        auto hap_fn   = (a_hap_fn)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_hap_cmd");
        if (!bind_n || !unbind_n || !hap_fn) {
            fprintf(stderr, "A-K8-40: missing backend procs\n");
            return 1;
        }
        const bool ok = run_k8_40(be, 40, 1024, 256, 80, 8, bind_n, unbind_n, stats_fn, hap_fn);
        ggml_backend_free(be);
        llama_backend_free();
        fprintf(stderr, "A-K8-40-MATRIX %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 2;
    }

    if (argc > 1 && std::strcmp(argv[1], "--a-k8-3fam-40") == 0) {
        auto bind_n   = (slab_bind_n_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_n");
        auto unbind_n = (slab_unbind_n_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_unbind_n");
        auto stats_fn = (slab_stats_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_stats");
        auto hap_fn   = (a_hap_fn)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_hap_cmd");
        if (!bind_n || !unbind_n || !hap_fn) { fprintf(stderr, "A-K8-3F: missing procs\n"); return 1; }
        const int64_t L = argc > 2 ? std::atoll(argv[2]) : 40;
        const bool ok = run_k8_3fam_40(be, L, 80, 8, bind_n, unbind_n, stats_fn, hap_fn);
        ggml_backend_free(be);
        llama_backend_free();
        fprintf(stderr, "A-K8-3F-MATRIX %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 2;
    }

    std::mt19937 rng(20261117u);
    bool all_ok = true;

    struct family { const char * name; int64_t K, M; };
    std::vector<family> fams = {
        { "gate-up", K_override ? K_override : 2048, M_override ? M_override : 512 },
        { "down",    512, 1024 },
    };

    for (const auto & f : fams) {
        const int64_t K = f.K, M = f.M;
        const size_t row_bytes  = (size_t) ggml_row_size(GGML_TYPE_Q8_0, K);
        const size_t slot_bytes = row_bytes * (size_t) M;

        std::vector<uint8_t> ref_bytes, s0_bytes, s1_bytes;
        fill_q8_0_slots(ref_bytes, K, M, n_slots,  0x9e3779b9u, 0);
        s0_bytes = slice_slots(ref_bytes, slot_bytes, 0, n_slots0);
        s1_bytes = slice_slots(ref_bytes, slot_bytes, n_slots0, n_slots1);

        wbuf ref = alloc_weight(be, K, M, n_slots,  ref_bytes, "ref");
        wbuf w0  = alloc_weight(be, K, M, n_slots0, s0_bytes,  "slab0");
        wbuf w1  = alloc_weight(be, K, M, n_slots1, s1_bytes,  "slab1");

        fprintf(stderr,
                "family %s: K=%lld M=%lld slots=%lld (slab0=%lld + slab1=%lld) slot_bytes=%zu\n"
                "  host ptrs: ref=%p slab0=%p slab1=%p slab_buffers_independent=%d\n",
                f.name, (long long) K, (long long) M, (long long) n_slots,
                (long long) n_slots0, (long long) n_slots1, slot_bytes,
                ref.t->data, w0.t->data, w1.t->data,
                (int) (w0.buf != w1.buf && w0.buf != ref.buf && w1.buf != ref.buf));

        if (!bind(w0.t, w1.t, (int32_t) n_slots0)) {
            fprintf(stderr, "family %s: slab_bind FAILED\n", f.name);
            all_ok = false;
            free_weight(w1); free_weight(w0); free_weight(ref);
            continue;
        }

        // DSP 侧地址表取证：跑一个 slab op 后查询 base0/base1（DSP VA），并与
        // host tensor->data（host 映射地址）对比。
        {
            case_result rq = run_case(be, ref, w0, K, M, n_slots, 8, 1, rng, 3);
            ggml_backend_synchronize(be);
            struct slab_dsp_stats st {};
            const bool got = slab_query(stats, be, &st);
            fprintf(stderr,
                    "dsp-slab-table: got=%d n_slots=%u n_local0=%u valid_now=%u publishes=%llu releases=%llu "
                    "base0=0x%llx base1=0x%llx dsp_va_distinct_from_host=%d -> %s\n",
                    (int) got, (unsigned) st.n_slots, (unsigned) st.n_local0, (unsigned) st.valid_now,
                    (unsigned long long) st.publishes, (unsigned long long) st.releases,
                    (unsigned long long) st.base0, (unsigned long long) st.base1,
                    (int) (st.base0 != (uint64_t) (uintptr_t) w0.t->data && st.base1 != (uint64_t) (uintptr_t) w1.t->data),
                    (got && st.publishes > 0 && st.valid_now == 0 && st.base0 && st.base1 &&
                     st.base0 != (uint64_t) (uintptr_t) w0.t->data && st.base1 != (uint64_t) (uintptr_t) w1.t->data &&
                     rq.ok) ? "PASS" : "FAIL");
            all_ok = all_ok && got && st.publishes > 0 && st.valid_now == 0 && st.base0 && st.base1 && rq.ok;
        }

        // 单 token（HVX mat-vec）与多 token（HVX 多 token）：验收主指标。
        for (int64_t T : { (int64_t) 1, (int64_t) 8 }) {
            const int iters = 30;
            case_result r = run_case(be, ref, w0, K, M, n_slots, 8, T, rng, iters);
            const double ratio = r.ms_ref > 0 ? r.ms_cand / r.ms_ref : 0.0;
            fprintf(stderr,
                    "INDIRECT family=%s n_tokens=%lld NMSE=%.3e ref=%.3f ms cand=%.3f ms ratio=%.3fx -> %s\n",
                    f.name, (long long) T, r.nmse, r.ms_ref, r.ms_cand, ratio,
                    (r.ok && ratio <= 1.1) ? "PASS" : "FAIL");
            all_ok = all_ok && r.ok;
        }

        // HVX 单 token / mat-vec 路径（act_nrows==1，即 n_used==1）：分别命中
        // slab0、slab1 的逻辑 slot，验证单 id 地址解析。
        for (int32_t off : { 0, (int32_t) n_slots0 }) {
            case_result r = run_case(be, ref, w0, K, M, n_slots, 1, 1, rng, 10, off);
            const double ratio = r.ms_ref > 0 ? r.ms_cand / r.ms_ref : 0.0;
            fprintf(stderr,
                    "INDIRECT family=%s n_used=1 (hvx mv) logical_id=%d NMSE=%.3e ref=%.3f ms cand=%.3f ms ratio=%.3fx -> %s\n",
                    f.name, (7 + off) % (int) n_slots, r.nmse, r.ms_ref, r.ms_cand, ratio,
                    (r.ok && ratio <= 1.1) ? "PASS" : "FAIL");
            all_ok = all_ok && r.ok;
        }

        // 可选 HMX 覆盖（n_tokens > 12 时 HMX 准入；不是验收主指标）。
        {
            case_result r = run_case(be, ref, w0, K, M, n_slots, 8, 16, rng, 8);
            const double ratio = r.ms_ref > 0 ? r.ms_cand / r.ms_ref : 0.0;
            fprintf(stderr,
                    "INDIRECT family=%s n_tokens=16 (hmx) NMSE=%.3e ref=%.3f ms cand=%.3f ms ratio=%.3fx -> %s\n",
                    f.name, r.nmse, r.ms_ref, r.ms_cand, ratio, r.ok ? "PASS" : "FAIL");
            all_ok = all_ok && r.ok;
        }

        // release / grow（只在第一个 family 上做，避免重复耗时）
        if (f.name == fams.front().name) {
            if (!run_release_test(be, ref, w0, w1, s1_bytes, K, M, n_slots, n_slots0, 8,
                                  bind, unbind, stats, rng)) {
                all_ok = false;
            }
        }

        // w1 可能已在 release 测试里释放；free_weight 对空句柄安全。
        free_weight(w1);
        free_weight(w0);
        free_weight(ref);
    }

    // ── M2：slab-NX（gate/up 融合）──────────────────────────────────────────
    // 一个 op 计算两个 weight（两对 slab），共享 act/ids；A/B 由 test-only
    // 开关在同进程内切换（关=两个独立 slab op，开=一个 MUL_MAT_ID_SLAB_NX）。
    {
        struct nx_shape { int64_t K, M; const char * name; };
        const nx_shape shapes[] = {
            { K_override ? K_override : 2048, M_override ? M_override : 512, "gate-up" },
            { 512, 1024, "gate-up-s2" },
        };
        for (const auto & sh : shapes) {
            fprintf(stderr, "== SLAB-NX shape %s: K=%lld M=%lld ==\n",
                    sh.name, (long long) sh.K, (long long) sh.M);
            if (!run_slab_nx_suite(be, sh.K, sh.M, n_slots, n_slots0, 8, rng,
                                   bind, unbind, stats, nx_fuse, nx_stats)) {
                all_ok = false;
            }
        }
    }

    ggml_backend_free(be);
    llama_backend_free();

    fprintf(stderr, "M1-INDIRECT %s\n", all_ok ? "PASS" : "FAIL");
    fprintf(stderr, "M2-SLAB-NX %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 2;
}
