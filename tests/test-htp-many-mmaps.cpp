// DSP mapping 表容量探针（512 默认；1024 实验构建同源）。
//
// 创建 N 个独立 weight backend buffer，全部进入 HTP 图并读回结果；
// N=256/384/510/512 验证扩容后仍可被 DSP 同时访问（DSP 实测 live==N：
// input/output 所在的 gctx buffer 不单独占用 ctx->mmap[] 项）；
// N=513 起在当前 512 表上应暴露容量边界（mmap 失败 → defrag → 仍失败 → abort/SSR）。
//
// 除了 host 侧读回，还通过 backend test-only proc `ggml_backend_hap_cmd`
// 查询 DSP 实际状态（不参与生产 op 路径）：
//   op 7  = HAP heap stats（DSP 系统堆 bytes/seg free/used）
//   op 30 = ctx->mmap[] 中 EXTENDED 映射数/总占用/VA 范围
//   op 31 = ctx->mmap_stats 占用（live/peak/table/live_bytes/peak_bytes/max_vmem）
//   op 32 = 生命周期计数（calls/munmap/reuse/defrag/drop/full/fail/batches）
//   op 33 = DSP 侧 map/unmap 累计耗时（us）
// 这样能区分「host 读回碰巧正确」与「DSP 表里确实同时存在 N+2 条映射」。
//
// 运行（设备，devlock）：
//   ./test-htp-many-mmaps [N=64] [reuse=0|1]
// 例：./test-htp-many-mmaps 256 1 / 384 1 / 510 1 / 512 1
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// 与 ggml-hexagon.cpp / test-htp-hap-va.cpp 的 test-only proc 布局保持一致。
enum hap_op {
    HAP_OP_HEAP_STATS = 7,
    HAP_OP_MMAP_EXT   = 30,
    HAP_OP_MMAP_TABLE = 31,
    HAP_OP_MMAP_LIFE  = 32,
    HAP_OP_MMAP_LAT   = 33,
};

struct hap_cmd {
    uint32_t op;
    uint32_t flags;
    int32_t  fd;
    uint32_t seed;
    uint32_t write;
    int32_t  status;
    uint32_t aux0;
    uint32_t aux1;
    uint64_t len;
    uint64_t addr;
    uint64_t out_va;
    uint64_t out_pa;
    uint64_t out_len;
    uint64_t out_bad;
    uint64_t heap_bytes_free;
    uint64_t heap_bytes_used;
    uint64_t heap_seg_free;
    uint64_t heap_seg_used;
};
typedef bool (*hap_cmd_fn)(ggml_backend_t, const struct hap_cmd *, struct hap_cmd *);

static hap_cmd_fn g_hap = nullptr;

struct dsp_mmap {
    bool     ok = false;
    uint32_t live = 0, peak = 0, table = 0;
    uint64_t live_bytes = 0, peak_bytes = 0, max_vmem = 0;
    uint64_t calls = 0, munmap = 0, reuse = 0, defrag = 0, drop = 0, full = 0, fail = 0, batches = 0;
    uint64_t map_us = 0, unmap_us = 0;
};

static bool dsp_query(ggml_backend_t be, struct hap_cmd in, struct hap_cmd * out) {
    if (!g_hap) return false;
    struct hap_cmd o{};
    if (!g_hap(be, &in, &o)) return false;
    if (o.status != 0) return false;
    *out = o;
    return true;
}

static void dsp_heap(ggml_backend_t be, const char * tag) {
    if (!g_hap) return;
    struct hap_cmd in{}, out{};
    in.op = HAP_OP_HEAP_STATS;
    if (dsp_query(be, in, &out)) {
        std::fprintf(stderr, "DSP-HEAP %s bytes_free=%llu bytes_used=%llu seg_free=%llu seg_used=%llu\n",
                     tag,
                     (unsigned long long) out.heap_bytes_free, (unsigned long long) out.heap_bytes_used,
                     (unsigned long long) out.heap_seg_free, (unsigned long long) out.heap_seg_used);
    } else {
        std::fprintf(stderr, "DSP-HEAP %s query-failed\n", tag);
    }
}

static struct dsp_mmap dsp_mmap_stats(ggml_backend_t be) {
    struct dsp_mmap s;
    struct hap_cmd in{}, out{};
    in.op = HAP_OP_MMAP_TABLE;
    if (dsp_query(be, in, &out)) {
        s.ok         = true;
        s.live       = out.aux0;
        s.peak       = out.aux1;
        s.table      = (uint32_t) out.out_va;
        s.live_bytes = out.out_pa;
        s.peak_bytes = out.out_len;
        s.max_vmem   = out.out_bad;
    }
    in = {}; out = {};
    in.op = HAP_OP_MMAP_LIFE;
    if (dsp_query(be, in, &out)) {
        s.calls   = out.out_va;
        s.munmap  = out.out_pa;
        s.reuse   = out.out_len;
        s.defrag  = out.out_bad;
        s.drop    = out.heap_bytes_free;
        s.full    = out.heap_bytes_used;
        s.fail    = out.heap_seg_free;
        s.batches = out.heap_seg_used;
    }
    in = {}; out = {};
    in.op = HAP_OP_MMAP_LAT;
    if (dsp_query(be, in, &out)) {
        s.map_us   = out.out_va;
        s.unmap_us = out.out_pa;
    }
    return s;
}

static void dsp_print(const char * tag, ggml_backend_t be, int expect_mappings) {
    const struct dsp_mmap s = dsp_mmap_stats(be);
    if (!s.ok) {
        std::fprintf(stderr, "DSP-MMAP %s query-failed (stale host/skel?)\n", tag);
        return;
    }
    const double map_avg_us   = s.calls  ? (double) s.map_us   / (double) s.calls  : 0.0;
    const double unmap_avg_us = s.munmap ? (double) s.unmap_us / (double) s.munmap : 0.0;
    std::fprintf(stderr,
                 "DSP-MMAP %s expect_mappings=%d live=%u peak=%u table=%u live_bytes=%llu "
                 "peak_bytes=%llu max_vmem=%llu calls=%llu munmap=%llu reuse=%llu defrag=%llu "
                 "drop=%llu full=%llu fail=%llu batches=%llu map_us=%llu unmap_us=%llu "
                 "map_avg_us=%.2f unmap_avg_us=%.2f\n",
                 tag, expect_mappings, s.live, s.peak, s.table,
                 (unsigned long long) s.live_bytes, (unsigned long long) s.peak_bytes,
                 (unsigned long long) s.max_vmem,
                 (unsigned long long) s.calls, (unsigned long long) s.munmap,
                 (unsigned long long) s.reuse, (unsigned long long) s.defrag,
                 (unsigned long long) s.drop, (unsigned long long) s.full,
                 (unsigned long long) s.fail, (unsigned long long) s.batches,
                 (unsigned long long) s.map_us, (unsigned long long) s.unmap_us,
                 map_avg_us, unmap_avg_us);
}

static ggml_backend_t find_htp(ggml_backend_reg_t * reg_out) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
        if (r && std::strstr(ggml_backend_reg_name(r), "HTP")) {
            if (reg_out) *reg_out = r;
            return ggml_backend_dev_init(d, nullptr);
        }
    }
    return nullptr;
}

struct wbuf { ggml_context * ctx = nullptr; ggml_backend_buffer_t buf = nullptr; ggml_tensor * w = nullptr; };

static int64_t now_us() {
    return (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char ** argv) {
    const int N = argc > 1 ? std::atoi(argv[1]) : 64;
    if (N <= 0 || N > 8192) { std::fprintf(stderr, "bad N\n"); return 2; }
    llama_backend_init(); ggml_backend_load_all();
    ggml_backend_reg_t reg = nullptr;
    ggml_backend_t be = find_htp(&reg);
    if (!be) { std::fprintf(stderr, "no HTP\n"); return 1; }
    g_hap = (hap_cmd_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_hap_cmd");
    if (!g_hap) { std::fprintf(stderr, "MISSING ggml_backend_hap_cmd (stale host libggml-hexagon.so)\n"); return 1; }

    // gctx 里放 input/output 的元数据 + N 个 add 节点；N 大时按 N 线性放大。
    const size_t gctx_bytes = (size_t) 16 * 1024 * 1024 + (size_t) N * 8192;
    ggml_init_params gp = { gctx_bytes, nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    if (!gctx) { std::fprintf(stderr, "ggml_init failed\n"); return 1; }
    ggml_tensor * input = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 64);
    ggml_set_name(input, "mm-input");

    // weight0 与 input/output 共用 gctx 的那一块 buffer，使 N 个 buffer 恰好
    // 对应 N 个 mapping；否则 512 项表只能测到 510 个 weight。
    std::vector<wbuf> ws((size_t) N);
    ws[0].w = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 64);
    ggml_set_name(ws[0].w, "mm-w0");
    for (int i = 1; i < N; ++i) {
        ggml_init_params wp = { 64u * 1024, nullptr, true };
        ws[(size_t) i].ctx = ggml_init(wp);
        ws[(size_t) i].w = ggml_new_tensor_1d(ws[(size_t) i].ctx, GGML_TYPE_F32, 64);
        ggml_set_name(ws[(size_t) i].w, "mm-w");
        ws[(size_t) i].buf = ggml_backend_alloc_ctx_tensors(ws[(size_t) i].ctx, be);
        ggml_backend_buffer_set_usage(ws[(size_t) i].buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<float> v(64, (float) (i + 1));
        ggml_backend_tensor_set(ws[(size_t) i].w, v.data(), 0, v.size() * sizeof(float));
    }

    // N 大时必须显式给图容量：默认 ggml_new_graph 的 size 不够 N 个 leaf。
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, (size_t) N * 2 + 1024, false);
    std::vector<ggml_tensor *> outs;
    for (int i = 0; i < N; ++i) {
        ggml_tensor * o = ggml_add(gctx, ws[(size_t) i].w, input);
        char name[32]; std::snprintf(name, sizeof(name), "mm-out-%d", i);
        ggml_set_name(o, name);
        outs.push_back(o);
        ggml_build_forward_expand(gf, o);
    }
    ggml_backend_buffer_t gobuf = ggml_backend_alloc_ctx_tensors(gctx, be);
    std::vector<float> ones(64, 1.0f);
    ggml_backend_tensor_set(input, ones.data(), 0, ones.size() * sizeof(float));
    std::vector<float> w0(64, 1.0f);
    ggml_backend_tensor_set(ws[0].w, w0.data(), 0, w0.size() * sizeof(float));

    dsp_heap(be, "before");
    {
        const struct dsp_mmap pre = dsp_mmap_stats(be);
        if (pre.ok) {
            std::fprintf(stderr, "DSP-MMAP preflight table=%u live=%u (N=%d %s capacity)\n",
                         pre.table, pre.live, N,
                         (uint32_t) N <= pre.table ? "within" : "EXCEEDS");
        }
    }
    const int64_t t0 = now_us();
    const ggml_status st = ggml_backend_graph_compute(be, gf);
    const int64_t t1 = now_us();
    const int expect_mappings = N;   // 实测：N 个 weight buffer 各占一条 DSP 映射
    if (st != GGML_STATUS_SUCCESS) {
        dsp_print("compute-failed", be, expect_mappings);
        std::fprintf(stderr,
                     "MANY-MMAPS N=%d expect_mappings=%d compute_status=%d FAIL-CAPACITY "
                     "(超过 DSP 表容量；DSP 侧 defrag 后仍失败会 abort/SSR)\n",
                     N, expect_mappings, (int) st);
        return 5;
    }
    dsp_print("after-compute", be, expect_mappings);
    dsp_heap(be, "after");

    int bad = 0;
    for (int i = 0; i < N; ++i) {
        std::vector<float> v(64, 0.0f);
        ggml_backend_tensor_get(outs[(size_t) i], v.data(), 0, v.size() * sizeof(float));
        for (float x : v) if (x != (float) (i + 2)) { ++bad; break; }
    }
    // DSP 表里必须真的同时存在至少 N 条映射（N 个 weight buffer），否则“读回正确”
    // 可能只是分批/复用造成的假象。
    const struct dsp_mmap s0 = dsp_mmap_stats(be);
    const bool dsp_ok = s0.ok && s0.live >= (uint32_t) N && s0.live <= s0.table && s0.table >= (uint32_t) N;
    std::fprintf(stderr,
                 "MANY-MMAPS N=%d expected_mappings=%d read_bad=%d compute_us=%lld "
                 "dsp_live=%u dsp_table=%u %s\n",
                 N, expect_mappings, bad, (long long) (t1 - t0),
                 s0.live, s0.table,
                 (bad == 0 && dsp_ok) ? "PASS" : "FAIL");

    // 可选：释放一半独立 buffer，再分配同样数量，构建第二个图并读回。
    // 覆盖“高索引访问 + unmap/复用 + 保留数据”；reuse 计数与 munmap 计数应从
    // DSP 遥测里看到增长。
    const bool do_reuse = argc > 2 && std::atoi(argv[2]) != 0;
    int reuse_bad = 0;
    if (do_reuse && N >= 32) {
        const int drop = N / 2;
        for (int i = 1; i <= drop; ++i) {
            if (ws[(size_t) i].buf) ggml_backend_buffer_free(ws[(size_t) i].buf);
            if (ws[(size_t) i].ctx) ggml_free(ws[(size_t) i].ctx);
            ws[(size_t) i] = {};
        }
        ggml_init_params g2p = { (size_t) 16 * 1024 * 1024 + (size_t) drop * 8192, nullptr, true };
        ggml_context * g2 = ggml_init(g2p);
        std::vector<wbuf> nw((size_t) drop);
        for (int i = 0; i < drop; ++i) {
            ggml_init_params wp = { 64u * 1024, nullptr, true };
            nw[(size_t) i].ctx = ggml_init(wp);
            nw[(size_t) i].w = ggml_new_tensor_1d(nw[(size_t) i].ctx, GGML_TYPE_F32, 64);
            ggml_set_name(nw[(size_t) i].w, "mm-neww");
            nw[(size_t) i].buf = ggml_backend_alloc_ctx_tensors(nw[(size_t) i].ctx, be);
            ggml_backend_buffer_set_usage(nw[(size_t) i].buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            std::vector<float> v(64, (float) (1000 + i));
            ggml_backend_tensor_set(nw[(size_t) i].w, v.data(), 0, v.size() * sizeof(float));
        }
        ggml_cgraph * g2g = ggml_new_graph_custom(g2, (size_t) N * 2 + 1024, false);
        std::vector<ggml_tensor *> o2;
        std::vector<int> exp2;
        for (int i = drop + 1; i < N; ++i) {
            ggml_tensor * o = ggml_add(g2, ws[(size_t) i].w, input);
            o2.push_back(o); exp2.push_back(i + 2);
            ggml_build_forward_expand(g2g, o);
        }
        for (int i = 0; i < drop; ++i) {
            ggml_tensor * o = ggml_add(g2, nw[(size_t) i].w, input);
            o2.push_back(o); exp2.push_back(1001 + i);
            ggml_build_forward_expand(g2g, o);
        }
        ggml_backend_buffer_t g2buf = ggml_backend_alloc_ctx_tensors(g2, be);
        const ggml_status st2 = ggml_backend_graph_compute(be, g2g);
        if (st2 != GGML_STATUS_SUCCESS) reuse_bad = 1;
        else for (size_t k = 0; k < o2.size(); ++k) {
            std::vector<float> v(64, 0.0f);
            ggml_backend_tensor_get(o2[k], v.data(), 0, v.size() * sizeof(float));
            for (float x : v) if (x != (float) exp2[k]) { ++reuse_bad; break; }
        }
        const struct dsp_mmap s1 = dsp_mmap_stats(be);
        std::fprintf(stderr,
                     "MANY-MMAPS-REUSE N=%d dropped=%d read_bad=%d dsp_live=%u dsp_peak=%u "
                     "calls=%llu munmap=%llu reuse=%llu defrag=%llu drop=%llu full=%llu fail=%llu "
                     "map_us=%llu unmap_us=%llu unmap_avg_us=%.2f %s\n",
                     N, drop, reuse_bad, s1.live, s1.peak,
                     (unsigned long long) s1.calls, (unsigned long long) s1.munmap,
                     (unsigned long long) s1.reuse, (unsigned long long) s1.defrag,
                     (unsigned long long) s1.drop, (unsigned long long) s1.full,
                     (unsigned long long) s1.fail,
                     (unsigned long long) s1.map_us, (unsigned long long) s1.unmap_us,
                     s1.munmap ? (double) s1.unmap_us / (double) s1.munmap : 0.0,
                     (reuse_bad == 0) ? "PASS" : "FAIL");
        ggml_backend_buffer_free(g2buf);
        for (auto & w : nw) { if (w.buf) ggml_backend_buffer_free(w.buf); if (w.ctx) ggml_free(w.ctx); }
        ggml_free(g2);
    }
    bad += reuse_bad;
    ggml_backend_buffer_free(gobuf);
    for (auto & w : ws) { if (w.buf) ggml_backend_buffer_free(w.buf); if (w.ctx) ggml_free(w.ctx); }
    ggml_free(gctx);
    ggml_backend_free(be); llama_backend_free();
    return bad == 0 ? 0 : 4;
}
