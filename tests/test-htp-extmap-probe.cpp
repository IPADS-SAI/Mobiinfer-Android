// Extended-mapping 容量探针：独立测「DSP extended prepare 最多能同时存在多少个」。
//
// 背景：W80 K=16 预映射在第 497 个 8 MiB 扩展映射处失败
// （`extended_prepare ... err=0x80000401`）。本探针把这条路径单独拆出来：
// 分配 N 个 size 字节的 Hexagon weight buffer，逐个调用
// `ggml_backend_extended_prepare_buffer`（与 K8 premap 完全同一原语），
// 记录第一个失败点，并通过 test-only `ggml_backend_hap_cmd` 查询 DSP 侧
// ctx->mmap[] 表的 live/table/bytes，区分「host 分配失败」「host 注册失败」
// 「DSP HAP map 失败」。
//
// 用法（设备，devlock）：
//   LD_LIBRARY_PATH=<release>/lib ./test-htp-extmap-probe <size_bytes> [max_n] [free_all=0|1]
// 例：
//   ./test-htp-extmap-probe 7864320 1200 1     # 7.5 MiB（K=16 的 group 大小）
//   ./test-htp-extmap-probe 8388608 1200 1     # 8 MiB（rpcmem 分配粒度）
//   ./test-htp-extmap-probe 15728640 800 1     # 15 MiB（K=8 的 group 大小）
//   ./test-htp-extmap-probe 65536 2000 1       # 64 KiB（小映射，看表容量）
//
// 输出（stdout）：
//   EXTMAP size=<S> max_n=<N> ok=<n_ok> first_fail=<idx|-1> fail_kind=<alloc|prepare|none>
//   EXTMAP-DSP live=<..> table=<..> live_bytes=<..> calls=<..> fail=<..>
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static int64_t now_us() {
    return (int64_t) std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

enum hap_op {
    HAP_OP_MMAP_TABLE = 31,
    HAP_OP_MMAP_LIFE  = 32,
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
typedef bool (*prep_fn)(ggml_backend_buffer_t);

static bool query(ggml_backend_t be, hap_cmd_fn fn, uint32_t op, struct hap_cmd * out) {
    if (!fn) return false;
    struct hap_cmd in{};
    in.op = op;
    struct hap_cmd o{};
    if (!fn(be, &in, &o)) return false;
    if (o.status != 0) return false;
    *out = o;
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    const size_t size = argc > 1 ? (size_t) std::strtoull(argv[1], nullptr, 0) : (size_t) 8 * 1024 * 1024;
    const int max_n   = argc > 2 ? std::atoi(argv[2]) : 1200;
    if (size == 0 || max_n <= 0 || max_n > 8192) {
        std::fprintf(stderr, "usage: %s <size_bytes> [max_n] [free_all]\n", argv[0]);
        return 2;
    }

    llama_backend_init();
    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    ggml_backend_reg_t reg = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        ggml_backend_reg_t r = ggml_backend_dev_backend_reg(d);
        if (r && std::strstr(ggml_backend_reg_name(r), "HTP")) { dev = d; reg = r; break; }
    }
    if (!dev) { std::fprintf(stderr, "no HTP device\n"); return 1; }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) { std::fprintf(stderr, "HTP init failed\n"); return 1; }
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    if (!buft) { std::fprintf(stderr, "no HTP buft\n"); return 1; }

    prep_fn prepare = (prep_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_prepare_buffer");
    prep_fn unprepare = (prep_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_unmap_buffer");
    if (!prepare) { std::fprintf(stderr, "MISSING ggml_backend_extended_prepare_buffer (stale host lib)\n"); return 1; }
    hap_cmd_fn hap = (hap_cmd_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_hap_cmd");

    const int cycles = argc > 3 ? std::atoi(argv[3]) : 1;
    if (cycles <= 0 || cycles > 20) { std::fprintf(stderr, "bad cycles\n"); return 2; }

    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve((size_t) max_n);
    int ok = 0, first_fail = -1;
    const char * fail_kind = "none";

    for (int c = 0; c < cycles; ++c) {
        ok = 0; first_fail = -1; fail_kind = "none";
        int64_t alloc_us = 0, prep_us = 0;
        const int64_t t0 = now_us();
        for (int i = 0; i < max_n; ++i) {
            const int64_t a0 = now_us();
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, size);
            alloc_us += now_us() - a0;
            if (!buf) { first_fail = i; fail_kind = "alloc"; break; }
            bufs.push_back(buf);
            const int64_t p0 = now_us();
            const bool pok = prepare(buf);
            prep_us += now_us() - p0;
            if (!pok) { first_fail = i; fail_kind = "prepare"; break; }
            ok++;
        }
        const int64_t map_ms = (now_us() - t0) / 1000;
        struct hap_cmd cst{};
        const bool have = query(be, hap, HAP_OP_MMAP_TABLE, &cst);
        std::printf("CYCLE %d ok=%d first_fail=%d fail_kind=%s map_ms=%lld alloc_us/map=%lld prep_us/map=%lld dsp_live=%u dsp_bytes=%llu\n",
                    c, ok, first_fail, fail_kind, (long long) map_ms,
                    (long long) (ok ? alloc_us / ok : 0), (long long) (ok ? prep_us / ok : 0),
                    have ? cst.aux0 : 0, have ? (unsigned long long) cst.out_pa : 0ULL);
        if (c + 1 < cycles) {
            const int64_t f0 = now_us();
            for (auto * b : bufs) { if (unprepare) unprepare(b); }
            struct hap_cmd after{};
            const bool have_after = query(be, hap, HAP_OP_MMAP_TABLE, &after);
            for (auto * b : bufs) ggml_backend_buffer_free(b);
            bufs.clear();
            const int64_t free_ms = (now_us() - f0) / 1000;
            std::printf("CYCLE %d freed=%d free_ms=%lld dsp_live=%u dsp_bytes=%llu\n",
                        c, ok, (long long) free_ms,
                        have_after ? after.aux0 : 0,
                        have_after ? (unsigned long long) after.out_pa : 0ULL);
        }
    }

    struct hap_cmd st{};
    const bool have_dsp = query(be, hap, HAP_OP_MMAP_TABLE, &st);
    uint64_t calls = 0, fail = 0;
    struct hap_cmd life{};
    if (query(be, hap, HAP_OP_MMAP_LIFE, &life)) { calls = life.out_va; fail = life.heap_seg_free; }

    std::printf("EXTMAP size=%zu max_n=%d ok=%d first_fail=%d fail_kind=%s\n",
                size, max_n, ok, first_fail, fail_kind);
    if (have_dsp) {
        std::printf("EXTMAP-DSP live=%u peak=%u table=%u live_bytes=%llu peak_bytes=%llu max_vmem=%llu\n",
                    st.aux0, st.aux1, (unsigned) st.out_va,
                    (unsigned long long) st.out_pa,
                    (unsigned long long) st.out_len,
                    (unsigned long long) st.out_bad);
    } else {
        std::printf("EXTMAP-DSP query_failed\n");
    }
    std::printf("EXTMAP-LIFE calls=%llu fail=%llu\n",
                (unsigned long long) calls, (unsigned long long) fail);

    for (auto * b : bufs) ggml_backend_buffer_free(b);
    ggml_backend_free(be);
    llama_backend_free();
    return ok > 0 ? 0 : 1;
}
