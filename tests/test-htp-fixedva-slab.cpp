// B fixed-VA 单层闭环（task-17，test-only）。
//
// 用部署的 Q3_K 单层专家权重（experts-htp-tiled/layer_000.bin）：
//   control : 每个 family 一个连续 weight tensor（2K 个专家）
//   fixed-VA: 每个 family 两个 slab tensor（各 K 个专家），分别固定映射到
//             预先 reserve 的 extended VA（>=4GiB），用现有 slab 间接寻址
//             op（MUL_MAT_ID_SLAB）计算；
//   然后按 B 设计做 release→unmap/free→rebuild→reload→同 VA 重映射，
//   重复 >=20 轮；每轮对比 control 的 NMSE，检查 retained slab 的 host bytes
//   与固定 VA 不变、DSP slab table base 精确、fd/heap 无漂移。
//
// 运行（设备，devlock）：
//   FIXEDVA_LAYER_BIN=~/csm/moe-exp/models/MiniCPM-V-4.7-35B-A3B-gguf-hexagon/experts-htp-tiled/layer_000.bin \
//   ./test-htp-fixedva-slab [K=4|8] [cycles=20]
//
// 注意：Q4_K 只按设计公式评估（family 1,769,472 B，slab 2/4/7/14 MiB），
// 本测试不实现 Q4_K tiled；当前实际运行 Q3_K（family 1,572,864 B tiled stride）。
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <dirent.h>

// ── HAP test-only cmd（与 test-htp-hap-va 保持一致）──────────────────────────
struct hap_cmd {
    uint32_t op, flags;
    int32_t  fd;
    uint32_t seed, write;
    int32_t  status;
    uint32_t aux0, aux1;
    uint64_t len, addr, out_va, out_pa, out_len, out_bad;
    uint64_t heap_bytes_free, heap_bytes_used, heap_seg_free, heap_seg_used;
};
enum { HAP_OP_RESERVE = 1, HAP_OP_UNMAP = 3, HAP_OP_UNRESERVE = 4, HAP_OP_HEAP_STATS = 7,
       HAP_OP_MMAP_EXT = 30, HAP_OP_RPCMEM_FREE = 91 };
typedef bool (*hap_cmd_fn)(ggml_backend_t, const struct hap_cmd *, struct hap_cmd *);

struct slab_dsp_stats {
    uint32_t n_slots, n_local0, valid_now, max_slots;
    uint32_t n_weights, n_local0_1, reserved, reserved2;
    uint64_t base0, base1, base0_1, base1_1;
    uint64_t publishes, releases;
};
typedef bool (*slab_bind_fn)(ggml_tensor *, ggml_tensor *, int32_t);
typedef bool (*slab_unbind_fn)(ggml_tensor *);
typedef bool (*slab_stats_fn)(ggml_backend_t, struct slab_dsp_stats *);

struct fixedva_info {
    uint64_t buf_size, fixed_va;
    int32_t  mapped, extended;
};
typedef bool (*fixedva_set_fn)(ggml_tensor *, uint64_t, int32_t);
typedef bool (*fixedva_info_fn)(ggml_tensor *, struct fixedva_info *);
typedef bool (*tiled_adopt_fn)(ggml_tensor *);
typedef bool (*tiled_import_fn)(ggml_tensor *, int32_t, const void *, size_t);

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

static bool read_experts(const char * path, int64_t first, int64_t n, size_t stride,
                         std::vector<uint8_t> & out) {
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "fixedva: cannot open %s\n", path); return false; }
    out.resize((size_t) n * stride);
    const long off = (long) ((uint64_t) first * stride);
    if (fseek(f, off, SEEK_SET) != 0 || fread(out.data(), 1, out.size(), f) != out.size()) {
        fprintf(stderr, "fixedva: short read (expert %lld, n %lld)\n", (long long) first, (long long) n);
        fclose(f);
        return false;
    }
    fclose(f);
    return true;
}

struct q3k_family {
    const char * name;
    int64_t ne0, ne1;   // gate/up: 2048x512；down: 512x2048
};

// tiled Q3_K family 字节数（与 backend tiled_row_size 一致：per 32 vals 16 B）
static inline size_t family_tiled_bytes(const q3k_family & f) {
    const size_t row = (size_t) (f.ne0 / 32) * (16u);
    return row * (size_t) f.ne1;
}

struct wbuf {
    ggml_context *        ctx { nullptr };
    ggml_backend_buffer_t buf { nullptr };
    ggml_tensor *         t   { nullptr };
};

static int count_fds() {
    int n = 0;
    DIR * d = opendir("/proc/self/fd");
    if (!d) return -1;
    while (readdir(d)) ++n;
    closedir(d);
    return n - 2;   // 去掉 . 和 ..
}

int main(int argc, char ** argv) {
    const int K = argc > 1 ? std::atoi(argv[1]) : 8;
    const int cycles = argc > 2 ? std::atoi(argv[2]) : 20;
    if (K != 4 && K != 8) {
        fprintf(stderr, "fixedva: K must be 4 or 8 (mapping budget, task-13 §7)\n");
        return 1;
    }
    const char * layer_bin = std::getenv("FIXEDVA_LAYER_BIN");
    if (!layer_bin || !*layer_bin) {
        layer_bin = "/data/data/com.termux/files/home/csm/moe-exp/models/MiniCPM-V-4.7-35B-A3B-gguf-hexagon/experts-htp-tiled/layer_000.bin";
    }

    llama_backend_init();
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t be = find_htp(&dev);
    if (!be) { fprintf(stderr, "fixedva: no HTP backend\n"); return 1; }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto hap_proc      = (hap_cmd_fn)      ggml_backend_reg_get_proc_address(reg, "ggml_backend_hap_cmd");
    auto bind          = (slab_bind_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind");
    auto unbind        = (slab_unbind_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_unbind");
    auto slab_stats_p  = (slab_stats_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_stats");
    auto fva_set       = (fixedva_set_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_set");
    auto fva_info      = (fixedva_info_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_info");
    auto tiled_adopt   = (tiled_adopt_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_tiled_adopt");
    auto tiled_import  = (tiled_import_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_tiled_import");
    if (!hap_proc || !bind || !unbind || !slab_stats_p || !fva_set || !fva_info || !tiled_adopt || !tiled_import) {
        fprintf(stderr, "fixedva: MISSING test-only procs (stale host lib?)\n");
        return 1;
    }

    const q3k_family fams[3] = {
        { "gate", 2048, 512 },
        { "up",   2048, 512 },
        { "down", 512,  2048 },
    };
    size_t fam_bytes[3];
    size_t stride = 0;
    for (int i = 0; i < 3; ++i) {
        fam_bytes[i] = family_tiled_bytes(fams[i]);
        stride += fam_bytes[i];
    }
    if (stride != 1572864u) {
        fprintf(stderr, "fixedva: unexpected tiled stride %zu (want 1572864)\n", stride);
        return 1;
    }
    const int64_t n_experts = 2 * K;   // control 覆盖 2K 个专家；两个 slab 各 K 个

    // ── 读真实 layer 权重：每个 expert 块 = [gate|up|down] tiled ────────────
    std::vector<uint8_t> raw;
    if (!read_experts(layer_bin, 0, n_experts, stride, raw)) return 1;
    auto expert_bytes = [&](int64_t e) { return raw.data() + (size_t) e * stride; };

    // ── control：每个 family 连续 2K 个专家 ─────────────────────────────────
    wbuf ctl[3];
    for (int f = 0; f < 3; ++f) {
        ggml_init_params ip = { 32u * 1024 * 1024, nullptr, true };
        ctl[f].ctx = ggml_init(ip);
        ctl[f].t   = ggml_new_tensor_3d(ctl[f].ctx, GGML_TYPE_Q3_K, fams[f].ne0, fams[f].ne1, n_experts);
        ctl[f].buf = ggml_backend_alloc_ctx_tensors(ctl[f].ctx, be);
        ggml_backend_buffer_set_usage(ctl[f].buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (!tiled_adopt(ctl[f].t)) { fprintf(stderr, "fixedva: tiled_adopt control failed\n"); return 1; }
        for (int64_t e = 0; e < n_experts; ++e) {
            if (!tiled_import(ctl[f].t, (int32_t) e, expert_bytes(e) + (size_t) f * fam_bytes[f], fam_bytes[f])) {
                fprintf(stderr, "fixedva: control import failed fam=%d expert=%lld\n", f, (long long) e);
                return 1;
            }
        }
    }

    // ── test slabs：每个 family 两个独立 allocation（各 K 个专家）──────────
    wbuf slab[3][2];
    for (int f = 0; f < 3; ++f) {
        for (int s = 0; s < 2; ++s) {
            ggml_init_params ip = { 32u * 1024 * 1024, nullptr, true };
            slab[f][s].ctx = ggml_init(ip);
            slab[f][s].t   = ggml_new_tensor_3d(slab[f][s].ctx, GGML_TYPE_Q3_K, fams[f].ne0, fams[f].ne1, K);
            slab[f][s].buf = ggml_backend_alloc_ctx_tensors(slab[f][s].ctx, be);
            ggml_backend_buffer_set_usage(slab[f][s].buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (!tiled_adopt(slab[f][s].t)) { fprintf(stderr, "fixedva: tiled_adopt slab failed\n"); return 1; }
            for (int64_t j = 0; j < K; ++j) {
                const int64_t e = s * K;
                if (!tiled_import(slab[f][s].t, (int32_t) j,
                                  expert_bytes(e + j) + (size_t) f * fam_bytes[f], fam_bytes[f])) {
                    fprintf(stderr, "fixedva: slab import failed fam=%d slab=%d j=%lld\n", f, s, (long long) j);
                    return 1;
                }
            }
        }
    }

    // ── 固定 extended VA arena：6 个 slab buffer，每个 >=1MiB 对齐 ──────────
    struct fixedva_info fi0{};
    if (!fva_info(slab[0][0].t, &fi0)) { fprintf(stderr, "fixedva: info failed\n"); return 1; }
    const uint64_t slab_unit = (fi0.buf_size + (1ull << 20) - 1) & ~((1ull << 20) - 1);
    const uint64_t arena_bytes = slab_unit * 6;
    hap_cmd rsv{};
    rsv.op = HAP_OP_RESERVE; rsv.len = arena_bytes; rsv.flags = 2;  // HAP_MEM_FLAGS_EXTENDED_MAP
    hap_cmd rsv_r{};
    if (!hap_proc(be, &rsv, &rsv_r) || rsv_r.status != 0 || rsv_r.out_va < 0x100000000ull) {
        fprintf(stderr, "fixedva: reserve EXT arena failed status=%d va=0x%llx\n",
                rsv_r.status, (unsigned long long) rsv_r.out_va);
        return 1;
    }
    const uint64_t arena = rsv_r.out_va;
    uint64_t va_of[3][2];
    for (int f = 0; f < 3; ++f) {
        for (int s = 0; s < 2; ++s) {
            va_of[f][s] = arena + (uint64_t) (f * 2 + s) * slab_unit;
            if (!fva_set(slab[f][s].t, va_of[f][s], 1)) {
                fprintf(stderr, "fixedva: set fixed va failed fam=%d slab=%d\n", f, s);
                return 1;
            }
        }
    }
    fprintf(stderr, "fixedva: arena=0x%llx unit=%llu (%.2f MiB) slabs=6 stride=%zu; va[gate]=0x%llx/0x%llx va[down]=0x%llx/0x%llx\n",
            (unsigned long long) arena, (unsigned long long) slab_unit, (double) slab_unit / 1048576.0,
            stride, (unsigned long long) va_of[0][0], (unsigned long long) va_of[0][1],
            (unsigned long long) va_of[2][0], (unsigned long long) va_of[2][1]);

    // ── compute buffers / graphs ───────────────────────────────────────────
    struct graph_set {
        ggml_context * ctx;
        ggml_backend_buffer_t buf;
        ggml_tensor * act[3];
        ggml_tensor * ids;
        ggml_tensor * out[3];
        ggml_cgraph * gf;
    };
    auto make_graphs = [&](wbuf w[3], ggml_context * wctx) -> graph_set {
        ggml_init_params ip = { 64u * 1024 * 1024, nullptr, true };
        graph_set g{};
        g.ctx = ggml_init(ip);
        g.ids = ggml_new_tensor_2d(g.ctx, GGML_TYPE_I32, 2, 4);
        g.gf  = ggml_new_graph(g.ctx);
        for (int f = 0; f < 3; ++f) {
            // gate/up 输入 hidden=2048，down 输入 moe-intermediate=512（与模型一致）
            g.act[f] = ggml_new_tensor_3d(g.ctx, GGML_TYPE_F32, w[f].t->ne[0], 2, 4);
            g.out[f] = ggml_mul_mat_id(g.ctx, w[f].t, g.act[f], g.ids);
            ggml_build_forward_expand(g.gf, g.out[f]);
        }
        g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, be);
        ggml_backend_buffer_set_usage(g.buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        GGML_UNUSED(wctx);
        return g;
    };
    graph_set gc = make_graphs(ctl, nullptr);
    // 注意：test graph 必须在 slab_bind 之后构建（backend 在 graph 构建时固化肥
    // 皂 slab_peer；绑定变化会让缓存失效）。gt 在 bind 之后创建。
    graph_set gt{};

    // act/ids 数据（control 与 test 各一份，值相同）
    std::vector<float> act[3];
    for (int f = 0; f < 3; ++f) {
        act[f].resize((size_t) fams[f].ne0 * 2 * 4);
        for (size_t i = 0; i < act[f].size(); ++i) {
            act[f][i] = (float) ((int32_t) ((i * 2654435761u + (uint32_t) f * 7919u) & 0x3ffu) - 512) / 512.0f;
        }
    }
    std::vector<int32_t> ids((size_t) 2 * 4);
    for (int t = 0; t < 4; ++t) {
        for (int u = 0; u < 2; ++u) {
            ids[(size_t) (t * 2 + u)] = (int32_t) (((u * 7 + t * 3 + 5) % n_experts));
        }
    }
    for (int f = 0; f < 3; ++f) {
        ggml_backend_tensor_set(gc.act[f], act[f].data(), 0, act[f].size() * sizeof(float));
    }
    ggml_backend_tensor_set(gc.ids, ids.data(), 0, ids.size() * sizeof(int32_t));

    // 绑定 slab 对（每个 family 一个 slab op）
    for (int f = 0; f < 3; ++f) {
        if (!bind(slab[f][0].t, slab[f][1].t, K)) {
            fprintf(stderr, "fixedva: slab_bind failed fam=%d\n", f);
            return 1;
        }
    }

    // bind 之后再构建 test graph（固化 slab_peer）。
    {
        wbuf cur[3] = { slab[0][0], slab[1][0], slab[2][0] };
        gt = make_graphs(cur, nullptr);
        for (int f = 0; f < 3; ++f) {
            ggml_backend_tensor_set(gt.act[f], act[f].data(), 0, act[f].size() * sizeof(float));
        }
        ggml_backend_tensor_set(gt.ids, ids.data(), 0, ids.size() * sizeof(int32_t));
    }

    // ── control 计算 ──────────────────────────────────────────────────────
    if (ggml_backend_graph_compute(be, gc.gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "fixedva: control compute failed\n");
        return 1;
    }
    std::vector<float> out_ref[3];
    for (int f = 0; f < 3; ++f) {
        out_ref[f].resize((size_t) ggml_nelements(gc.out[f]));
        ggml_backend_tensor_get(gc.out[f], out_ref[f].data(), 0, out_ref[f].size() * sizeof(float));
    }

    auto run_test_and_compare = [&](const char * phase, int cycle, bool print) -> bool {
        if (ggml_backend_graph_compute(be, gt.gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "fixedva: %s compute failed cycle=%d\n", phase, cycle);
            return false;
        }
        bool ok = true;
        double nmse_max = 0.0;
        for (int f = 0; f < 3; ++f) {
            std::vector<float> got((size_t) ggml_nelements(gt.out[f]));
            ggml_backend_tensor_get(gt.out[f], got.data(), 0, got.size() * sizeof(float));
            double se = 0.0, sref = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double d = (double) got[i] - (double) out_ref[f][i];
                se += d * d;
                sref += (double) out_ref[f][i] * (double) out_ref[f][i];
            }
            const double nmse = sref > 0 ? se / sref : se;
            if (nmse > nmse_max) nmse_max = nmse;
            ok = ok && nmse < 1e-6;
        }
        struct slab_dsp_stats st{};
        const bool st_ok = slab_stats_p(be, &st);
        if (print || !ok) {
            fprintf(stderr, "fixedva: %s cycle=%d nmse_max=%.3e slab(base0=0x%llx base1=0x%llx n_weights=%u "
                            "publishes=%llu releases=%llu valid_now=%u) -> %s\n",
                    phase, cycle, nmse_max,
                    (unsigned long long) st.base0, (unsigned long long) st.base1,
                    st.n_weights, (unsigned long long) st.publishes, (unsigned long long) st.releases,
                    st.valid_now, ok ? "PASS" : "FAIL");
        }
        return ok && st_ok;
    };

    // ── 第一次计算 + 检查 slab 固定 VA 是否精确 ───────────────────────────
    if (!run_test_and_compare("initial", 0, true)) return 1;
    {
        struct slab_dsp_stats st{};
        slab_stats_p(be, &st);
        // 最近一次发布的 down family（f=2）
        if (st.base0 != va_of[2][0] || st.base1 != va_of[2][1] || st.base0 < 0x100000000ull) {
            fprintf(stderr, "fixedva: slab table VA mismatch base0=0x%llx(want 0x%llx) base1=0x%llx(want 0x%llx)\n",
                    (unsigned long long) st.base0, (unsigned long long) va_of[2][0],
                    (unsigned long long) st.base1, (unsigned long long) va_of[2][1]);
            return 1;
        }
        fprintf(stderr, "fixedva: DSP slab table uses fixed extended VAs (base0=0x%llx base1=0x%llx) -> PASS\n",
                (unsigned long long) st.base0, (unsigned long long) st.base1);
    }

    // retained slab（slab0）host bytes 快照（tiled 布局）
    std::vector<uint8_t> retained0[3];
    std::vector<size_t>   retained0_size(3);
    for (int f = 0; f < 3; ++f) {
        retained0_size[f] = (size_t) slab[f][0].t->nb[2] * K;
        retained0[f].resize(retained0_size[f]);
        memcpy(retained0[f].data(), slab[f][0].t->data, retained0_size[f]);
    }

    // ── 失败注入（host 校验）：非 1MiB 对齐的固定 VA 必须被拒绝 ──────────
    {
        ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
        ggml_context * tctx = ggml_init(ip);
        ggml_tensor * tt = ggml_new_tensor_3d(tctx, GGML_TYPE_Q3_K, 2048, 512, K);
        ggml_backend_buffer_t tb = ggml_backend_alloc_ctx_tensors(tctx, be);
        ggml_backend_buffer_set_usage(tb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        tiled_adopt(tt);
        const bool rej = !fva_set(tt, arena + 512, 1);
        fprintf(stderr, "fixedva: inject unaligned fixed VA -> %s\n", rej ? "PASS(rejected)" : "FAIL(accepted)");
        ggml_backend_buffer_free(tb);
        ggml_free(tctx);
        if (!rej) return 1;
    }

    // ── 闭环：release slab1(family) -> unmap/free -> rebuild -> reload -> same VA ─
    const int fd_before = count_fds();
    hap_cmd h0{}; h0.op = HAP_OP_HEAP_STATS; hap_cmd h0r{};
    hap_proc(be, &h0, &h0r);
    const uint64_t heap_before = h0r.heap_bytes_used;

    bool all_ok = true;
    for (int c = 1; c <= cycles; ++c) {
        for (int f = 0; f < 3; ++f) {
            // release：先解绑（避免 w0 extra 里悬空 peer），同步，再 free/unmap
            unbind(slab[f][0].t);
            ggml_backend_synchronize(be);
            const uint64_t va1 = va_of[f][1];
            ggml_backend_buffer_free(slab[f][1].buf);
            ggml_free(slab[f][1].ctx);
            slab[f][1] = wbuf{};

            // rebuild：新 allocation（新 fd/host base），同一批专家字节
            ggml_init_params ip = { 32u * 1024 * 1024, nullptr, true };
            slab[f][1].ctx = ggml_init(ip);
            slab[f][1].t   = ggml_new_tensor_3d(slab[f][1].ctx, GGML_TYPE_Q3_K, fams[f].ne0, fams[f].ne1, K);
            slab[f][1].buf = ggml_backend_alloc_ctx_tensors(slab[f][1].ctx, be);
            ggml_backend_buffer_set_usage(slab[f][1].buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (!tiled_adopt(slab[f][1].t)) { all_ok = false; break; }
            for (int64_t j = 0; j < K; ++j) {
                if (!tiled_import(slab[f][1].t, (int32_t) j,
                                  expert_bytes(K + j) + (size_t) f * fam_bytes[f], fam_bytes[f])) {
                    all_ok = false;
                }
            }
            // reload@same VA：固定映射到原 extended VA，再重新绑定
            if (!fva_set(slab[f][1].t, va1, 1) || !bind(slab[f][0].t, slab[f][1].t, K)) {
                fprintf(stderr, "fixedva: rebuild/set/bind failed cycle=%d fam=%d\n", c, f);
                all_ok = false;
            }
            if (!all_ok) break;
        }
        if (!all_ok) break;
        // gt 图引用的是旧 w1 指针，重建后必须重新构建 test 图
        ggml_backend_buffer_free(gt.buf);
        ggml_free(gt.ctx);
        // 复用 make_graphs：传 slab[f][0] 数组（lambda 只用 w[f].t）
        {
            wbuf cur[3] = { slab[0][0], slab[1][0], slab[2][0] };
            gt = make_graphs(cur, nullptr);
            for (int f = 0; f < 3; ++f) {
                ggml_backend_tensor_set(gt.act[f], act[f].data(), 0, act[f].size() * sizeof(float));
            }
            ggml_backend_tensor_set(gt.ids, ids.data(), 0, ids.size() * sizeof(int32_t));
        }
        if (!run_test_and_compare("cycle", c, true)) { all_ok = false; break; }
        // retained slab（slab0）VA/host bytes 不变
        for (int f = 0; f < 3; ++f) {
            struct fixedva_info fi{};
            fva_info(slab[f][0].t, &fi);
            if (fi.fixed_va != va_of[f][0] || fi.mapped != 1 ||
                memcmp(retained0[f].data(), slab[f][0].t->data, retained0_size[f]) != 0 ||
                slab[f][0].t->data == nullptr) {
                fprintf(stderr, "fixedva: retained slab changed cycle=%d fam=%d (fixed=0x%llx mapped=%d)\n",
                        c, f, (unsigned long long) fi.fixed_va, fi.mapped);
                all_ok = false;
            }
        }
        if (!all_ok) break;
    }

    // ── 结尾指标：fd / DSP heap / slab table / mapped 状态 ────────────────
    const int fd_after = count_fds();
    hap_cmd h1{}; h1.op = HAP_OP_HEAP_STATS; hap_cmd h1r{};
    hap_proc(be, &h1, &h1r);
    struct slab_dsp_stats st_end{};
    slab_stats_p(be, &st_end);
    int mapped_now = 0;
    for (int f = 0; f < 3; ++f) {
        for (int s = 0; s < 2; ++s) {
            struct fixedva_info fi{};
            if (fva_info(slab[f][s].t, &fi) && fi.mapped) ++mapped_now;
        }
    }
    fprintf(stderr,
            "fixedva: cycles=%d K=%d slab_unit=%.2fMiB arena=%.2fMiB fd %d->%d heap_used %llu->%llu "
            "slab_publishes=%llu releases=%llu mapped_now=%d/6 -> %s\n",
            cycles, K, (double) slab_unit / 1048576.0, (double) arena_bytes / 1048576.0,
            fd_before, fd_after,
            (unsigned long long) heap_before, (unsigned long long) h1r.heap_bytes_used,
            (unsigned long long) st_end.publishes, (unsigned long long) st_end.releases,
            mapped_now, all_ok ? "PASS" : "FAIL");

    // 清理：解绑/释放/取消 VA 保留
    for (int f = 0; f < 3; ++f) {
        unbind(slab[f][0].t);
    }
    ggml_backend_synchronize(be);
    ggml_backend_buffer_free(gt.buf);
    ggml_free(gt.ctx);
    ggml_backend_buffer_free(gc.buf);
    ggml_free(gc.ctx);
    for (int f = 0; f < 3; ++f) {
        for (int s = 0; s < 2; ++s) {
            if (slab[f][s].buf) ggml_backend_buffer_free(slab[f][s].buf);
            if (slab[f][s].ctx) ggml_free(slab[f][s].ctx);
        }
        if (ctl[f].buf) ggml_backend_buffer_free(ctl[f].buf);
        if (ctl[f].ctx) ggml_free(ctl[f].ctx);
    }
    // 清理后 DSP mmap 表应为空（n_total=0；extended 映射 0），再释放 VA 保留。
    hap_cmd q{}; q.op = HAP_OP_MMAP_EXT; hap_cmd q_r{};
    hap_proc(be, &q, &q_r);
    fprintf(stderr, "fixedva: cleanup DSP mmaps: n_total=%u n_ext=%u ext_bytes=%llu (expect 0)\n",
            q_r.aux1, q_r.aux0, (unsigned long long) q_r.out_len);
    const bool mmap_clean = (q_r.status == 0 && q_r.aux1 == 0);
    all_ok = all_ok && mmap_clean;
    hap_cmd un{}; un.op = HAP_OP_UNRESERVE; un.len = arena_bytes;
    hap_cmd un_r{};
    hap_proc(be, &un, &un_r);
    fprintf(stderr, "fixedva: unreserve status=%d\n", un_r.status);

    ggml_backend_free(be);
    llama_backend_free();
    return all_ok ? 0 : 2;
}
