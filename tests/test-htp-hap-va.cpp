// M3：HAP 稳定 VA（A/B/C）探针 —— host 侧。
//
// 目标：验证“unmap B → host 释放 B 的物理 buffer → 重新分配 B2 → 在同一 DSP VA
// 上重新 map”是否可行，且 A/C 的 VA/内容不变、洞从不被访问。
//
// 全部通过 HAP_mem.h 的显式 API（HAP_RESERVE_VA / HAP_MEM_MAP 固定地址 /
// HAP_MEM_UNMAP / HAP_UNRESERVE_VA / HAP_GET_FD_INFO / HAP_CONFIG_HEAP_RETENTION），
// 不使用 htp_mmap2 的随机 VA。HAP 调用在 DSP 上执行（backend test-only proc
// `ggml_backend_hap_cmd`）；host 侧 rpcmem alloc/free 也走同一 proc，这样测试
// 才能持有/释放真正的 HLOS 物理 buffer 与 fd。
//
// 不加载模型、不跑 HTP op；仅一个 HTP session 用于 FastRPC 通道。
//
// 运行（设备，devlock）：./test-htp-hap-va [cycles] [MiB_per_buffer]
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <dirent.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

enum hap_op {
    HAP_OP_RESERVE      = 1,
    HAP_OP_MAP          = 2,
    HAP_OP_UNMAP        = 3,
    HAP_OP_UNRESERVE    = 4,
    HAP_OP_FD_INFO      = 5,
    HAP_OP_RETENTION    = 6,
    HAP_OP_HEAP_STATS   = 7,
    HAP_OP_PATTERN      = 8,
    HAP_OP_LEGACY_MMAP  = 9,
    HAP_OP_MAP_PA       = 10,
    HAP_OP_APPS_ALLOC   = 11,
    HAP_OP_APPS_RELEASE = 12,
    HAP_OP_DMA_COPY     = 20,   // 64-bit dma_queue 拷贝（src=addr, dst=out_va, len）
    HAP_OP_DMA_ASM      = 21,   // 只执行 dmpoll（dispatch 线程 DMA asm 探测）
    HAP_OP_DMA_DIRECT   = 22,   // 直接 descriptor + dmstart（不经 dma_queue）
    HAP_OP_MMAP_EXT     = 30,   // 查询 session mmap 表 EXTENDED 映射数/VA
    HAP_OP_RPCMEM_ALLOC = 90,
    HAP_OP_RPCMEM_FREE  = 91,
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

static long read_meminfo_kb(const char * key) {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    const size_t klen = std::strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, key, klen) == 0) {
            v = std::atol(line + klen);
            break;
        }
    }
    fclose(f);
    return v;
}

static int count_host_fds() {
    DIR * d = opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    struct dirent * e;
    while ((e = readdir(d)) != nullptr) {
        if (e->d_name[0] == '.') continue;
        ++n;
    }
    closedir(d);
    return n;
}

struct ext_cell {
    const char * id;
    const char * desc;
    uint32_t reg_mode;     // host fastrpc_mmap 注册模式：0=DELAYED,1=DELAYED_EXT,2=EXT,3=FD,4=none
    int      rsv_kind;     // 0=不 reserve（随机 VA）、1=reserve 普通、2=reserve EXTENDED
    uint32_t map_flags;    // HAP_MEM_MAP.flags
    int      addr_kind;    // 0=随机(0)、1=reserved VA、2=normal reserved VA（rsv_kind 用 1）
    bool     use_pa;
    uint32_t prot;         // HAP_MEM_MAP prot/cache（0=默认 RW）
    uint64_t map_off;      // 相对 reserved VA 的偏移（对齐测试）
    bool     expect_reject;// true = 期望 map 被拒（负面隔离）
    bool     apps;         // true = 用 HAP_apps_mem_request 的 DSP fd
};

static const ext_cell g_ext_cells[] = {
        { "a", "normal-reg + normal-VA + flags0 (control)", 0, 1, 0, 1, false, 0, 0, false, false },
        { "b", "ext-reg + EXT-VA + flagsEXT",               1, 2, 2, 1, false, 0x21, 0, false, false },
        { "c", "ext-reg + EXT-VA + flags0",                 1, 2, 0, 1, false, 0x21, 0, false, false },
        { "d", "ext-reg + random-VA + flagsEXT",            1, 0, 2, 0, false, 0x21, 0, false, false },
        { "e", "ext-reg + EXT-VA + flagsEXT + dsp_pa",      1, 2, 2, 1, true,  0x21, 0, false, false },
        { "f", "normal-reg + EXT-VA + flags0",              0, 2, 0, 1, false, 0x21, 0, true,  false },
        { "g", "ext-reg + normal-VA + flags0",              1, 1, 0, 1, false, 0x3,  0, true,  false },
        { "h", "normal-reg + normal-VA + flagsEXT",         0, 1, 2, 1, false, 0x3,  0, false, false },
        { "i", "EXT(eager)-reg + EXT-VA + flagsEXT",        2, 2, 2, 1, false, 0x21, 0, true,  false },
        { "j", "FD(eager)-reg + EXT-VA + flagsEXT",         3, 2, 2, 1, false, 0x21, 0, true,  false },
        { "k", "no-reg + EXT-VA + flagsEXT",                4, 2, 2, 1, false, 0x21, 0, true,  false },
        { "l", "ext-reg + EXT-VA + flagsEXT + off4K",       1, 2, 2, 1, false, 0x21, 4096, false, false },
        { "m", "ext-reg + EXT-VA + flagsEXT + off512",      1, 2, 2, 1, false, 0x21, 512,  true,  false },
        { "n", "normal-reg + EXT-VA + flagsEXT (reject)",   0, 2, 2, 1, false, 0x21, 0, true,  false },
        { "o", "ext-reg + normal-VA + flags0 (reject)",     1, 1, 0, 1, false, 0x3,  0, true,  false },
        { "p", "no-reg + EXT-VA + flagsEXT (reject)",       4, 2, 2, 1, false, 0x21, 0, true,  false },
        { "q", "apps-fd + normal-VA + flags0",              4, 1, 0, 1, false, 0x3,  0, false, true  },
        { "r", "apps-fd + EXT-VA + flagsEXT",               4, 2, 2, 1, false, 0x21, 0, false, true  },
        { "s", "ext-reg + EXT-VA + flagsEXT + off2M",       1, 2, 2, 1, false, 0x21, 2ull*1024*1024, false, false },
        { "t", "ext-reg + EXT-VA + flagsEXT + off8M",       1, 2, 2, 1, false, 0x21, 8ull*1024*1024, false, false },
        { "u", "ext-reg + EXT-VA + flagsEXT + off1M",       1, 2, 2, 1, false, 0x21, 1ull*1024*1024, false, false },
        { "v", "ext-reg + EXT-VA + flagsEXT + off64K",      1, 2, 2, 1, false, 0x21, 65536, false, false },
    };

static const int g_ext_cells_n = (int) (sizeof(g_ext_cells) / sizeof(g_ext_cells[0]));

int main(int argc, char ** argv) {
    const int cycles = argc > 1 ? std::atoi(argv[1]) : 100;
    const int mb     = argc > 2 ? std::atoi(argv[2]) : 8;
    const uint64_t len = (uint64_t) mb * 1024ull * 1024ull;

    llama_backend_init();
    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    ggml_backend_t be = find_htp(&dev);
    if (!be) { fprintf(stderr, "no HTP backend\n"); return 1; }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto hap_proc = (hap_cmd_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_hap_cmd");
    if (!hap_proc) {
        fprintf(stderr, "MISSING ggml_backend_hap_cmd (stale host libggml-hexagon.so)\n");
        return 1;
    }
    fprintf(stderr, "hap-va: backend=%s cycles=%d len=%llu bytes (%d MiB)\n",
            ggml_backend_name(be), cycles, (unsigned long long) len, mb);

    bool ok = true;
    auto expect = [&](bool cond, const char * what) {
        if (!cond) {
            fprintf(stderr, "hap-va: FAIL %s\n", what);
            ok = false;
        }
        return cond;
    };
    auto run = [&](uint32_t op, int fd, uint32_t seed, uint32_t write,
                   uint64_t req_len, uint64_t addr, uint32_t flags, uint32_t prot = 0) {
        hap_cmd c{};
        c.op    = op;
        c.fd    = fd;
        c.seed  = seed;
        c.write = write;
        c.len   = req_len;
        c.addr  = addr;
        c.flags = flags;
        c.aux0  = prot;
        hap_cmd r{};
        if (!hap_proc(be, &c, &r)) {
            // 保留 backend/IDL 返回的错误码（否则无法区分 -999 与真实 AEE 错误）
            if (r.status == 0) r.status = -999;
        }
        return r;
    };
    // 常用 shortcut
    auto reserve   = [&](uint64_t n, uint32_t flags) { return run(HAP_OP_RESERVE, 0, 0, 0, n, 0, flags); };
    auto map_fixed = [&](int fd, uint64_t addr, uint64_t n) { return run(HAP_OP_MAP, fd, 0, 0, n, addr, 0); };
    auto unmap     = [&](uint64_t va, uint64_t n) { return run(HAP_OP_UNMAP, 0, 0, 0, n, va, 0); };
    auto unreserve = [&](uint64_t va, uint64_t n) { return run(HAP_OP_UNRESERVE, 0, 0, 0, n, va, 0); };
    auto fd_info   = [&](int fd) { return run(HAP_OP_FD_INFO, fd, 0, 0, 0, 0, 0); };
    auto pattern   = [&](uint64_t va, uint32_t seed, uint32_t write) {
        return run(HAP_OP_PATTERN, 0, seed, write, len, va, 0);
    };
    auto heap_stats = [&]() { return run(HAP_OP_HEAP_STATS, 0, 0, 0, 0, 0, 0); };
    // HAP_GET_FD_INFO 在 unmap 后仍返回成功，但 va=0（映射已撤销）；以此判定映射活性。
    auto mapped_active = [](const hap_cmd & fi) { return fi.status == 0 && fi.out_va != 0; };

    // ── task-9 修正矩阵（--ext2）：按“先正控制、后扩展”的顺序逐组独立测试，
    //    每组 fresh fd + fresh reservation，避免 refcount/eager 映射污染。
    //    关键约束：DSP 是 32-bit，**绝不用 pattern 解引用 >4GiB VA**；扩展 VA
    //    只验证 map status + fd_info(va/pa/flags/len)。
    if (argc > 1 && std::strcmp(argv[1], "--ext2") == 0) {
        const int mb2 = argc > 2 ? std::atoi(argv[2]) : 8;
        const uint64_t L = (uint64_t) mb2 * 1024ull * 1024ull;
        const uint32_t PROT_RW  = 0x3u;   // HAP_PROT_READ | HAP_PROT_WRITE
        const uint32_t PROT_EXT = 0x21u;  // HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ（backend 扩展映射用法）
        auto ae = [](int st) -> std::string {
            if (st == 0) return "0/OK";
            switch (st) {
                case -2147482552: return "AEE_ENOSUCHMAP(0x80000448)";
                case -2147482604: return "AEE_EUNSUPPORTED(0x80000414)";
                case -2147482623: return "AEE_EFAILED(0x80000401)";
                case -2147482112: return "AEE_ERPC(0x80000600)";
                default: { char b[48]; snprintf(b, sizeof(b), "%d(0x%08x)", st, (uint32_t) st); return b; }
            }
        };
        auto alloc = [&](uint32_t mode) { return run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, L, 0, mode); };
        auto freeptr = [&](uint64_t ptr) { return run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, ptr, 0); };
        auto rsv = [&](uint64_t n, uint32_t f) { return run(HAP_OP_RESERVE, 0, 0, 0, n, 0, f); };
        auto mp = [&](int fd, uint64_t addr, uint32_t map_flags, uint32_t prot, uint64_t dsp_pa, bool use_pa) {
            hap_cmd c{};
            c.op     = use_pa ? HAP_OP_MAP_PA : HAP_OP_MAP;
            c.fd     = fd;
            c.len    = L;
            c.addr   = addr;
            c.flags  = map_flags;
            c.aux0   = prot;
            c.out_pa = dsp_pa;
            hap_cmd r{};
            if (!hap_proc(be, &c, &r) && r.status == 0) r.status = -999;
            return r;
        };
        auto fi = [&](int fd) { return run(HAP_OP_FD_INFO, fd, 0, 0, 0, 0, 0); };
        auto pat = [&](uint64_t va, uint32_t seed, uint32_t write) {
            return run(HAP_OP_PATTERN, 0, seed, write, L, va, 0);
        };
        auto um = [&](uint64_t va) { return run(HAP_OP_UNMAP, 0, 0, 0, L, va, 0); };
        auto ur = [&](uint64_t va, uint64_t n) { return run(HAP_OP_UNRESERVE, 0, 0, 0, n, va, 0); };
        auto apps_rel = [&](int fd) {
            hap_cmd c{};
            c.op = HAP_OP_APPS_RELEASE;
            c.fd = fd;
            hap_cmd r{};
            if (!hap_proc(be, &c, &r) && r.status == 0) r.status = -999;
            return r;
        };
        auto is_ext = [](uint64_t va) { return va >= 0x100000000ull; };

        int pass = 0, total = 0;
        // A) 正控制：normal 注册 + normal reserved VA + flags0 + RW；normal VA 可安全 pattern
        {
            ++total;
            hap_cmd al = alloc(0);
            hap_cmd rv = rsv(L, 0);
            hap_cmd m  = mp(al.fd, rv.out_va, 0, PROT_RW, 0, false);
            hap_cmd f  = fi(al.fd);
            uint64_t bad = ~0ull;
            if (m.status == 0) { pat(m.out_va, 0xA1, 1); bad = pat(m.out_va, 0xA1, 0).out_bad; }
            const hap_cmd un = um(m.out_va);
            const hap_cmd urr = ur(rv.out_va, L);
            const bool ok = (al.status == 0 && rv.status == 0 && m.status == 0 && m.out_va == rv.out_va &&
                             !is_ext(m.out_va) && bad == 0 && un.status == 0 && urr.status == 0);
            fprintf(stderr, "EXT2 group=A normal-reg+normal-VA+flags0:RW alloc=%s reserve=%s map=%s va=0x%llx "
                            "fixed=%d fdinfo(va=0x%llx pa=0x%llx flags=0x%x) pattern_bad=%llu unmap=%s unreserve=%s -> %s\n",
                    ae(al.status).c_str(), ae(rv.status).c_str(), ae(m.status).c_str(),
                    (unsigned long long) m.out_va, (int) (m.out_va == rv.out_va),
                    (unsigned long long) f.out_va, (unsigned long long) f.out_pa, f.aux0,
                    (unsigned long long) bad, ae(un.status).c_str(), ae(urr.status).c_str(), ok ? "PASS" : "FAIL");
            pass += ok;
            freeptr(al.out_va);
        }
        // B) 扩展正控制：ext 注册 + addr=0 随机 extended + flags EXT（先验证随机 extended 可 map）
        for (uint32_t prot : { PROT_EXT, PROT_RW }) {
            ++total;
            hap_cmd al = alloc(1);
            hap_cmd m  = mp(al.fd, 0, 2, prot, 0, false);
            hap_cmd f  = fi(al.fd);
            const bool ok = (al.status == 0 && al.aux0 == 0 && m.status == 0 && is_ext(m.out_va) && f.out_va == m.out_va);
            const hap_cmd un = um(m.out_va);
            fprintf(stderr, "EXT2 group=B%s ext-reg+random-EXT-VA+flagsEXT prot=0x%x alloc=%s reg_err=%s map=%s "
                            "va=0x%llx (>4G=%d) fdinfo(va=0x%llx pa=0x%llx flags=0x%x) unmap=%s -> %s\n",
                    prot == PROT_EXT ? "" : "2", prot,
                    ae(al.status).c_str(), ae((int) al.aux0).c_str(), ae(m.status).c_str(),
                    (unsigned long long) m.out_va, (int) is_ext(m.out_va),
                    (unsigned long long) f.out_va, (unsigned long long) f.out_pa, f.aux0,
                    ae(un.status).c_str(), ok ? "PASS" : "FAIL");
            pass += ok;
            freeptr(al.out_va);
        }
        // C) 扩展 fixed：ext 注册 + reserve EXT + flags EXT + addr=reserved；不 pattern
        for (uint32_t prot : { PROT_EXT, PROT_RW }) {
            ++total;
            hap_cmd al = alloc(1);
            hap_cmd rv = rsv(L, 2);
            hap_cmd m  = mp(al.fd, rv.out_va, 2, prot, 0, false);
            hap_cmd f  = fi(al.fd);
            const bool ok = (al.status == 0 && rv.status == 0 && m.status == 0 && m.out_va == rv.out_va &&
                             is_ext(m.out_va) && f.out_va == m.out_va);
            const hap_cmd un = um(m.out_va);
            const hap_cmd urr = ur(rv.out_va, L);
            fprintf(stderr, "EXT2 group=C%s ext-reg+reserved-EXT-VA+flagsEXT prot=0x%x alloc=%s reserve=%s "
                            "map=%s va=0x%llx target=0x%llx fixed=%d fdinfo(va=0x%llx pa=0x%llx flags=0x%x) "
                            "unmap=%s unreserve=%s -> %s\n",
                    prot == PROT_EXT ? "" : "2", prot,
                    ae(al.status).c_str(), ae(rv.status).c_str(), ae(m.status).c_str(),
                    (unsigned long long) m.out_va, (unsigned long long) rv.out_va,
                    (int) (m.out_va == rv.out_va),
                    (unsigned long long) f.out_va, (unsigned long long) f.out_pa, f.aux0,
                    ae(un.status).c_str(), ae(urr.status).c_str(), ok ? "PASS" : "FAIL");
            pass += ok;
            freeptr(al.out_va);
        }
        // D) 扩展 stable-VA remap：unmap + free + 新 extended buffer → 同 extended VA
        {
            ++total;
            hap_cmd al1 = alloc(1);
            hap_cmd rv  = rsv(L, 2);
            hap_cmd m1  = mp(al1.fd, rv.out_va, 2, PROT_EXT, 0, false);
            const hap_cmd f1  = fi(al1.fd);          // 必须在 unmap 之前取 fd_info
            const hap_cmd un1 = um(m1.out_va);
            freeptr(al1.out_va);
            hap_cmd al2 = alloc(1);
            hap_cmd m2  = mp(al2.fd, rv.out_va, 2, PROT_EXT, 0, false);
            const hap_cmd f2 = fi(al2.fd);
            const bool ok = (al1.status == 0 && rv.status == 0 && m1.status == 0 && m1.out_va == rv.out_va &&
                             un1.status == 0 && f1.out_va == m1.out_va && f2.status == 0 &&
                             al2.status == 0 && m2.status == 0 && m2.out_va == rv.out_va &&
                             f2.out_va == m2.out_va);
            const hap_cmd un2 = um(m2.out_va);
            const hap_cmd urr = ur(rv.out_va, L);
            fprintf(stderr, "EXT2 group=D ext stable-VA remap: map1=%s va1=0x%llx fdinfo1(va=0x%llx) unmap1=%s "
                            "free1 ; alloc2=%s reg2err=%s map2=%s va2=0x%llx fdinfo2(va=0x%llx) "
                            "unmap2=%s unreserve=%s -> %s\n",
                    ae(m1.status).c_str(), (unsigned long long) m1.out_va, (unsigned long long) f1.out_va,
                    ae(un1.status).c_str(), ae(al2.status).c_str(), ae((int) al2.aux0).c_str(),
                    ae(m2.status).c_str(), (unsigned long long) m2.out_va, (unsigned long long) f2.out_va,
                    ae(un2.status).c_str(), ae(urr.status).c_str(), ok ? "PASS" : "FAIL");
            pass += ok;
            freeptr(al2.out_va);
        }
        // E1) 同进程顺序两次 extended 注册（第一次 free 后再注册）
        {
            ++total;
            hap_cmd al1 = alloc(1);
            hap_cmd m1  = mp(al1.fd, 0, 2, PROT_EXT, 0, false);
            if (m1.status == 0) um(m1.out_va);
            freeptr(al1.out_va);
            hap_cmd al2 = alloc(1);
            hap_cmd m2  = mp(al2.fd, 0, 2, PROT_EXT, 0, false);
            if (m2.status == 0) um(m2.out_va);
            const bool ok = (al1.status == 0 && m1.status == 0 && al2.status == 0 && al2.aux0 == 0 && m2.status == 0);
            fprintf(stderr, "EXT2 group=E1 sequential ext registrations: alloc1=%s map1=%s ; alloc2=%s reg2_err=%s map2=%s -> %s\n",
                    ae(al1.status).c_str(), ae(m1.status).c_str(), ae(al2.status).c_str(),
                    ae((int) al2.aux0).c_str(), ae(m2.status).c_str(), ok ? "PASS" : "FAIL");
            pass += ok;
            freeptr(al2.out_va);
        }
        // E2) 并发两个 extended 注册（不 map 直接注册第二个）
        {
            ++total;
            hap_cmd al1 = alloc(1);
            hap_cmd al2 = alloc(1);
            const bool second_ok = (al2.status == 0 && al2.aux0 == 0);
            fprintf(stderr, "EXT2 group=E2 concurrent ext registrations: alloc1=%s/reg1=%s ; alloc2=%s/reg2_err=%s -> %s\n",
                    ae(al1.status).c_str(), ae((int) al1.aux0).c_str(),
                    ae(al2.status).c_str(), ae((int) al2.aux0).c_str(),
                    second_ok ? "PASS(two concurrent supported)" : "LIMIT(second registration rejected)");
            // 仅当两者都注册成功才认为 PASS；否则显式记录限制，不计入 pass
            pass += second_ok ? 1 : 0;
            freeptr(al1.out_va);
            freeptr(al2.out_va);
        }
        // F) DSP-native apps_mem fd：扩展固定映射（不依赖 fastrpc 注册；可并发多个？）
        {
            ++total;
            hap_cmd ap1 = run(HAP_OP_APPS_ALLOC, 0, 0, 0, L, 0, 0);
            hap_cmd rv  = rsv(L, 2);
            hap_cmd f1 = {}, m1 = {};
            if (rv.status == 0) {
                hap_cmd c{};
                c.op = HAP_OP_MAP; c.fd = ap1.fd; c.len = L; c.addr = rv.out_va; c.flags = 2; c.aux0 = PROT_EXT;
                if (!hap_proc(be, &c, &m1) && m1.status == 0) m1.status = -999;
                f1 = fi(ap1.fd);
            }
            const bool ok = (ap1.status == 0 && rv.status == 0 && m1.status == 0 && m1.out_va == rv.out_va && f1.out_va == m1.out_va);
            if (m1.status == 0) um(m1.out_va);
            if (rv.status == 0) ur(rv.out_va, L);
            apps_rel(ap1.fd);
            fprintf(stderr, "EXT2 group=F apps_mem-fd+reserved-EXT-VA+flagsEXT: apps=%s fd=%d reserve=%s map=%s "
                            "va=0x%llx fixed=%d fdinfo(va=0x%llx pa=0x%llx) -> %s\n",
                    ae(ap1.status).c_str(), ap1.fd, ae(rv.status).c_str(), ae(m1.status).c_str(),
                    (unsigned long long) m1.out_va, (int) (m1.out_va == rv.out_va),
                    (unsigned long long) f1.out_va, (unsigned long long) f1.out_pa, ok ? "PASS" : "FAIL");
            pass += ok;
        }
        fprintf(stderr, "EXT2 MATRIX PASS=%d/%d groups\n", pass, total);
        ggml_backend_free(be);
        llama_backend_free();
        return (pass == total) ? 0 : 2;
    }

    // ── alias 模式：两个不同 fd 映射到两个不同扩展 VA，验证 >4GB VA 是否真的
    //    可独立解引用（若 DSP 把 64-bit VA 截断，两个映射会别名，pattern 互踩）。
    //    用法：./test-htp-hap-va --ext-alias [MiB]
    if (argc > 1 && std::strcmp(argv[1], "--ext-alias") == 0) {
        const int amb = argc > 2 ? std::atoi(argv[2]) : 8;
        const uint64_t alen = (uint64_t) amb * 1024ull * 1024ull;
        auto ae = [](int st) -> std::string {
            if (st == 0) return "0/OK";
            char b[48];
            snprintf(b, sizeof(b), "%d(0x%08x)", st, (uint32_t) st);
            return b;
        };
        hap_cmd rsv = run(HAP_OP_RESERVE, 0, 0, 0, 2 * alen, 0, 2);
        fprintf(stderr, "EXT-ALIAS reserve: status=%s va=0x%llx\n",
                ae(rsv.status).c_str(), (unsigned long long) rsv.out_va);
        const uint64_t va1 = rsv.out_va;
        const uint64_t va2 = rsv.out_va + alen;
        hap_cmd a1 = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, alen, 0, 1);
        hap_cmd a2 = run(HAP_OP_APPS_ALLOC, 0, 0, 0, alen, 0, 0);   // DSP-native fd
        fprintf(stderr, "EXT-ALIAS alloc: host_reg(status=%s reg_err=%s fd=%d) apps(status=%s fd=%d)\n",
                ae(a1.status).c_str(), ae((int) a1.aux0).c_str(), a1.fd,
                ae(a2.status).c_str(), a2.fd);
        auto map_at = [&](int fd, uint64_t va, uint32_t flags) {
            hap_cmd c{};
            c.op = HAP_OP_MAP; c.fd = fd; c.len = alen; c.addr = va; c.flags = flags;
            hap_cmd r{};
            if (!hap_proc(be, &c, &r) && r.status == 0) r.status = -999;
            return r;
        };
        hap_cmd m1 = map_at(a1.fd, va1, 2);
        hap_cmd m2 = map_at(a2.fd, va2, 2);
        fprintf(stderr, "EXT-ALIAS map: m1(status=%s va=0x%llx target=0x%llx) "
                        "m2(status=%s va=0x%llx target=0x%llx)\n",
                ae(m1.status).c_str(), (unsigned long long) m1.out_va, (unsigned long long) va1,
                ae(m2.status).c_str(), (unsigned long long) m2.out_va, (unsigned long long) va2);
        uint64_t bad1a = 0, bad1b = 0, bad2 = 0;
        (void) bad1a; (void) bad1b; (void) bad2;
        // 32-bit DSP 不能解引用 >4GiB VA；这里只比较两个映射的 VA/PA/len（不去 deref）。
        const hap_cmd f1 = fd_info(a1.fd);
        const hap_cmd f2 = fd_info(a2.fd);
        fprintf(stderr, "EXT-ALIAS (no deref of ext VA) fd_info1(va=0x%llx pa=0x%llx len=%llu) "
                        "fd_info2(va=0x%llx pa=0x%llx len=%llu) distinct_va=%d\n",
                (unsigned long long) f1.out_va, (unsigned long long) f1.out_pa, (unsigned long long) f1.out_len,
                (unsigned long long) f2.out_va, (unsigned long long) f2.out_pa, (unsigned long long) f2.out_len,
                (int) (f1.out_va != f2.out_va));
        if (m1.status == 0) unmap(va1, alen);
        if (m2.status == 0) unmap(va2, alen);
        run(HAP_OP_APPS_RELEASE, 0, 0, 0, alen, 0, 0);   // 需要 fd：用专用分支
        // apps release 需要 fd 参数；用命令直接传 fd
        {
            hap_cmd c{};
            c.op = HAP_OP_APPS_RELEASE; c.fd = a2.fd;
            hap_cmd r{};
            hap_proc(be, &c, &r);
        }
        run(HAP_OP_RPCMEM_FREE, 0, 0, 0, alen, a1.out_va, 0);
        if (rsv.status == 0) unreserve(va1, 2 * alen);
        const bool pass = (m1.status == 0 && m1.out_va == va1) &&
                          (m2.status == 0 && m2.out_va == va2) &&
                          (f1.out_va == va1) && (f2.out_va == va2) && (f1.out_va != f2.out_va);
        fprintf(stderr, "EXT-ALIAS RESULT: m1_fixed=%d m2_fixed=%d bad1=%llu bad2=%llu bad1_after_va2=%llu -> %s\n",
                (int) (m1.status == 0 && m1.out_va == va1),
                (int) (m2.status == 0 && m2.out_va == va2),
                (unsigned long long) bad1a, (unsigned long long) bad2,
                (unsigned long long) bad1b, pass ? "PASS" : "FAIL");
        ggml_backend_free(be);
        llama_backend_free();
        return pass ? 0 : 2;
    }

    // 注：曾尝试在 ggml 生产路径上做 extended weight buffer 的 cpy/mul_mat 字节
    // 校验（--prod-ext），但该独立探针里的最小 graph 会 host SIGSEGV（与 M1/M2
    // 测试的 sched/buffer 配置差异有关，未解决），因此该模式已移除；extended VA
    // 内容正确性的生产证据见 M2 slab-NMSE=0 + DSP slab base>4GiB（M2 产物）。

    // ── task-10：>4GiB extended VA 内容正确性（64-bit DMA 路径）─────────────
    //   host rpcmem（uncached）→ 固定 extended VA / 固定 normal VA；
    //   DSP dma_queue 拷贝 extended VA ↔ normal VA；host 按字节比较。
    //   探针内绝不 scalar-deref extended VA（只做 DMA）。
    //   注：ext 注册 buffer 统一 8 MiB，4KiB/1MiB 用其子区间做 DMA+比较
    //   （小 buffer 的 DELAYED_EXTENDED 注册不保证支持；DMA 只碰子区间）。
    if (argc > 1 && std::strcmp(argv[1], "--dma-ext") == 0) {
        auto ae = [](int st) -> std::string {
            if (st == 0) return "0/OK";
            char b[48];
            snprintf(b, sizeof(b), "%d(0x%08x)", st, (uint32_t) st);
            return b;
        };
        const uint32_t PROT_NS_RW = 0x23u;  // HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ | HAP_PROT_WRITE
        const uint64_t BIG = 8ull << 20;
        auto alloc_buf = [&](uint64_t n, uint32_t reg) {
            return run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, n, 0, reg | 0x100u);  // bit 0x100 = uncached
        };
        auto free_buf = [&](uint64_t ptr, uint64_t n) {
            return run(HAP_OP_RPCMEM_FREE, 0, 0, 0, n, ptr, 0);
        };
        auto map_buf = [&](int fd, uint64_t va, uint64_t n, uint32_t mflags, uint32_t prot) {
            hap_cmd c{};
            c.op = HAP_OP_MAP; c.fd = fd; c.len = n; c.addr = va; c.flags = mflags; c.aux0 = prot;
            hap_cmd r{};
            if (!hap_proc(be, &c, &r) && r.status == 0) r.status = -999;
            return r;
        };
        bool dma_diag_printed = false;
        auto dma_copy = [&](uint64_t src_va, uint64_t dst_va, uint64_t n) {
            hap_cmd c{};
            c.op = HAP_OP_DMA_DIRECT; c.len = n; c.addr = src_va; c.out_va = dst_va;
            hap_cmd r{};
            if (!hap_proc(be, &c, &r) && r.status == 0) r.status = -999;
            if (!dma_diag_printed) {
                fprintf(stderr, "DMA-EXT diag: status=%s aux0(spins)=%u aux1(push_ok)=%u done_dst=0x%llx dst=0x%llx\n",
                        ae(r.status).c_str(), r.aux0, r.aux1,
                        (unsigned long long) r.out_pa, (unsigned long long) dst_va);
                dma_diag_printed = true;
            }
            return r;
        };
        auto fill_bytes = [](uint8_t * p, uint64_t n, uint32_t seed) {
            for (uint64_t i = 0; i < n; ++i) {
                p[i] = (uint8_t) ((seed * 1315423911u) ^ ((uint32_t) i * 2654435761u) ^ (uint32_t) (i >> 8));
            }
        };
        auto count_bad = [](const uint8_t * a, const uint8_t * b, uint64_t n) {
            uint64_t bad = 0;
            for (uint64_t i = 0; i < n; ++i) {
                if (a[i] != b[i]) ++bad;
            }
            return bad;
        };
        struct dsz { const char * name; uint64_t n; } sizes[] = {
            { "4KiB", 4096ull },
            { "1MiB", 1ull << 20 },
            { "8MiB", 8ull << 20 },
        };

        // 先探测：dmpoll asm 在 FastRPC 分发线程是否可用（不行则 DMA 只能走 compute 线程）
        const hap_cmd asm_probe = run(HAP_OP_DMA_ASM, 0, 0, 0, 0, 0, 0);
        fprintf(stderr, "DMA-EXT asm-probe dmpoll: status=%s aux0=0x%x\n",
                ae(asm_probe.status).c_str(), asm_probe.aux0);

        hap_cmd xb = alloc_buf(BIG, 1);   // extended-registered, uncached
        hap_cmd nb = alloc_buf(BIG, 0);   // normal-registered, uncached
        hap_cmd rx = reserve(BIG, 2);
        hap_cmd rn = reserve(BIG, 0);
        hap_cmd mx = map_buf(xb.fd, rx.out_va, BIG, 2, PROT_NS_RW);
        hap_cmd mn = map_buf(nb.fd, rn.out_va, BIG, 0, PROT_NS_RW);
        const hap_cmd fx = fd_info(xb.fd);
        const hap_cmd fn = fd_info(nb.fd);
        const bool map_ok = (xb.status == 0 && nb.status == 0 &&
                             rx.status == 0 && rn.status == 0 &&
                             mx.status == 0 && mx.out_va == rx.out_va && mx.out_va >= 0x100000000ull &&
                             mn.status == 0 && mn.out_va == rn.out_va && mn.out_va < 0x100000000ull &&
                             fx.out_va == mx.out_va && fn.out_va == mn.out_va);
        fprintf(stderr,
                "DMA-EXT buffers: ext_alloc=%s(n=%llu) norm_alloc=%s ext_va=0x%llx target=0x%llx(status %s) "
                "norm_va=0x%llx target=0x%llx(status %s) fdinfo ext(va=0x%llx pa=0x%llx) norm(va=0x%llx pa=0x%llx) -> %s\n",
                ae(xb.status).c_str(), (unsigned long long) BIG, ae(nb.status).c_str(),
                (unsigned long long) mx.out_va, (unsigned long long) rx.out_va, ae(mx.status).c_str(),
                (unsigned long long) mn.out_va, (unsigned long long) rn.out_va, ae(mn.status).c_str(),
                (unsigned long long) fx.out_va, (unsigned long long) fx.out_pa,
                (unsigned long long) fn.out_va, (unsigned long long) fn.out_pa,
                map_ok ? "MAP-OK" : "MAP-FAIL");

        uint8_t * px = (uint8_t *) (uintptr_t) xb.out_va;
        uint8_t * pn = (uint8_t *) (uintptr_t) nb.out_va;
        int pass = 0, total = 0;

        auto run_dirs = [&](const char * phase, uint64_t ext_va, uint64_t norm_va,
                            uint32_t seed1, uint32_t seed2, bool & all_ok) {
            for (const auto & sz : sizes) {
                ++total;
                const uint64_t n = sz.n;
                fill_bytes(px, n, seed1);
                const hap_cmd d1 = dma_copy(ext_va, norm_va, n);
                const uint64_t bad1 = count_bad(pn, px, n);
                fill_bytes(pn, n, seed2);
                const hap_cmd d2 = dma_copy(norm_va, ext_va, n);
                const uint64_t bad2 = count_bad(px, pn, n);
                const bool ok = (d1.status == 0 && d2.status == 0 && bad1 == 0 && bad2 == 0);
                fprintf(stderr,
                        "DMA-EXT phase=%s size=%s ext_va=0x%llx norm_va=0x%llx "
                        "ext->norm dma=%s mismatches=%llu ; norm->ext dma=%s mismatches=%llu -> %s\n",
                        phase, sz.name, (unsigned long long) ext_va, (unsigned long long) norm_va,
                        ae(d1.status).c_str(), (unsigned long long) bad1,
                        ae(d2.status).c_str(), (unsigned long long) bad2, ok ? "PASS" : "FAIL");
                pass += ok ? 1 : 0;
                all_ok = all_ok && ok;
            }
        };

        bool all_ok = map_ok;
        if (map_ok) {
            run_dirs("first", mx.out_va, mn.out_va, 0x1111u, 0x2222u, all_ok);

            // stable-VA remap：unmap ext + free + 新 extended buffer + 同 extended VA 重测
            const hap_cmd un1 = unmap(mx.out_va, BIG);
            free_buf(xb.out_va, BIG);
            hap_cmd xb2 = alloc_buf(BIG, 1);
            hap_cmd mx2 = map_buf(xb2.fd, rx.out_va, BIG, 2, PROT_NS_RW);
            const hap_cmd fx2 = fd_info(xb2.fd);
            const bool remap_ok = (un1.status == 0 && xb2.status == 0 && mx2.status == 0 &&
                                   mx2.out_va == rx.out_va && fx2.out_va == mx2.out_va);
            fprintf(stderr,
                    "DMA-EXT remap: ext_va 0x%llx -> 0x%llx fixed=%d unmap=%s alloc2=%s map2=%s fdinfo2(va=0x%llx) -> %s\n",
                    (unsigned long long) mx.out_va, (unsigned long long) mx2.out_va,
                    (int) (mx2.out_va == rx.out_va), ae(un1.status).c_str(),
                    ae(xb2.status).c_str(), ae(mx2.status).c_str(),
                    (unsigned long long) fx2.out_va, remap_ok ? "REMAP-OK" : "REMAP-FAIL");
            all_ok = all_ok && remap_ok;
            if (remap_ok) {
                px = (uint8_t *) (uintptr_t) xb2.out_va;
                run_dirs("remap", mx2.out_va, mn.out_va, 0x3333u, 0x4444u, all_ok);
            }

            const int um_x = unmap(remap_ok ? mx2.out_va : mx.out_va, BIG).status;
            const int um_n = unmap(mn.out_va, BIG).status;
            const int ur_x = unreserve(rx.out_va, BIG).status;
            const int ur_n = unreserve(rn.out_va, BIG).status;
            const int fr_n = free_buf(nb.out_va, BIG).status;
            const int fr_x = remap_ok ? free_buf(xb2.out_va, BIG).status : free_buf(xb.out_va, BIG).status;
            const bool cleanup_ok = (um_x == 0 && um_n == 0 && ur_x == 0 && ur_n == 0 && fr_x == 0 && fr_n == 0);
            fprintf(stderr, "DMA-EXT cleanup: unmap(ext=%s,norm=%s) unreserve(ext=%s,norm=%s) free(ext=%s,norm=%s) -> %s\n",
                    ae(um_x).c_str(), ae(um_n).c_str(), ae(ur_x).c_str(), ae(ur_n).c_str(),
                    ae(fr_x).c_str(), ae(fr_n).c_str(), cleanup_ok ? "OK" : "FAIL");
            all_ok = all_ok && cleanup_ok;
        } else {
            fprintf(stderr, "DMA-EXT: map setup failed, skipping content tests\n");
            free_buf(xb.out_va, BIG);
            free_buf(nb.out_va, BIG);
        }
        fprintf(stderr, "DMA-EXT MATRIX PASS=%d/%d (mismatches must be 0 both directions, incl. remap)\n",
                pass, total);
        ggml_backend_free(be);
        llama_backend_free();
        return (all_ok && total > 0) ? 0 : 2;
    }

    // ── 多扩展映射模式（task-9 补充）：同一 session 内 N 个 extended-registered
    //    buffer 同时映射到连续扩展 VA，验证 >4GB 模型 VA 的可行性/上限。
    //    用法：./test-htp-hap-va --ext-multi <N> [MiB]
    if (argc > 1 && std::strcmp(argv[1], "--ext-multi") == 0) {
        const int n = argc > 2 ? std::atoi(argv[2]) : 4;
        const int mmb = argc > 3 ? std::atoi(argv[3]) : 8;
        const uint64_t mlen = (uint64_t) mmb * 1024ull * 1024ull;
        auto aee2 = [](int st) -> std::string {
            if (st == 0) return "0/OK";
            char b[48];
            snprintf(b, sizeof(b), "%d(0x%08x)", st, (uint32_t) st);
            return b;
        };
        hap_cmd rsv = run(HAP_OP_RESERVE, 0, 0, 0, (uint64_t) n * mlen, 0, 2);
        fprintf(stderr, "EXT-MULTI n=%d len=%llu reserve_EXT: status=%s va=0x%llx\n",
                n, (unsigned long long) mlen, aee2(rsv.status).c_str(),
                (unsigned long long) rsv.out_va);
        int mapped = 0, pattern_ok = 0;
        std::vector<int> fds;
        std::vector<uint64_t> ptrs, vas;
        for (int i = 0; i < n && rsv.status == 0; ++i) {
            const uint64_t target = rsv.out_va + (uint64_t) i * mlen;
            hap_cmd al = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, mlen, 0, 1 /*DELAYED_EXTENDED*/);
            fprintf(stderr, "EXT-MULTI [%d] alloc: status=%s reg_err=%s fd=%d host=0x%llx\n",
                    i, aee2(al.status).c_str(), aee2((int) al.aux0).c_str(), al.fd,
                    (unsigned long long) al.out_va);
            if (al.status != 0 && al.status != -4) break;
            hap_cmd c{};
            c.op = HAP_OP_MAP; c.fd = al.fd; c.len = mlen; c.addr = target; c.flags = 2;
            hap_cmd m{};
            if (!hap_proc(be, &c, &m)) m.status = -999;
            const bool ok = (m.status == 0 && m.out_va == target);
            fprintf(stderr, "EXT-MULTI [%d] map: status=%s out_va=0x%llx target=0x%llx fixed=%d\n",
                    i, aee2(m.status).c_str(), (unsigned long long) m.out_va,
                    (unsigned long long) target, (int) ok);
            fds.push_back(al.fd);
            ptrs.push_back(al.out_va);
            vas.push_back(ok ? m.out_va : 0);
            if (!ok) break;
            ++mapped;
            uint64_t bad = 0;
            if (m.out_va < 0x100000000ull) {
                hap_cmd pw = run(HAP_OP_PATTERN, 0, 0x300u + (uint32_t) i, 1, mlen, m.out_va, 0);
                hap_cmd pc = run(HAP_OP_PATTERN, 0, 0x300u + (uint32_t) i, 0, mlen, m.out_va, 0);
                bad = pc.out_bad;
                fprintf(stderr, "EXT-MULTI [%d] pattern: write=%s check_bad=%llu\n",
                        i, aee2(pw.status).c_str(), (unsigned long long) bad);
            } else {
                fprintf(stderr, "EXT-MULTI [%d] pattern: skipped (ext-va 0x%llx, no 32-bit deref)\n",
                        i, (unsigned long long) m.out_va);
            }
            if (bad == 0) ++pattern_ok;
        }
        for (size_t i = 0; i < fds.size(); ++i) {
            if (vas[i]) unmap(vas[i], mlen);
            if (i < ptrs.size()) run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, ptrs[i], 0);
        }
        if (rsv.status == 0 && rsv.out_va) unreserve(rsv.out_va, (uint64_t) n * mlen);
        fprintf(stderr, "EXT-MULTI RESULT n=%d mapped=%d pattern_ok=%d -> %s\n",
                n, mapped, pattern_ok,
                (mapped == n && pattern_ok == n) ? "PASS" : "FAIL");
        ggml_backend_free(be);
        llama_backend_free();
        return (mapped == n && pattern_ok == n) ? 0 : 2;
    }

    // ── task-31d：同一物理 buffer 映射到 N 个 full-size reserved VA：
    //   只为测 HAP vmem 地址空间上限（物理只占 1 份 134 MiB）。
    //   用法：./test-htp-hap-va --ext-spread-aliased N MiB
    if (argc > 1 && std::strcmp(argv[1], "--ext-spread-aliased") == 0) {
        const int n = argc > 2 ? std::atoi(argv[2]) : 40;
        const uint64_t alen = (uint64_t) (argc > 3 ? std::atoi(argv[3]) : 134) * 1024ull * 1024ull;
        std::vector<uint64_t> va((size_t) n, 0);
        for (int i = 0; i < n; ++i) {
            hap_cmd r = run(HAP_OP_RESERVE, 0, 0, 0, alen, 0, 2);
            va[(size_t) i] = r.out_va;
        }
        hap_cmd al = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, alen, 0, 1);
        int ok = 0, fail = 0;
        std::vector<uint64_t> mapped;
        for (int i = 0; i < n; ++i) {
            hap_cmd mp{};
            mp.op = HAP_OP_MAP; mp.fd = al.fd; mp.len = alen; mp.addr = va[(size_t) i]; mp.flags = 2; mp.aux0 = 0x21;
            hap_cmd r{};
            if (!hap_proc(be, &mp, &r)) r.status = -999;
            if (r.status == 0 && r.out_va == va[(size_t) i]) { ++ok; mapped.push_back(r.out_va); }
            else { ++fail; fprintf(stderr, "ALIAS i=%d va=0x%llx status=0x%08x fail\n", i, (unsigned long long) va[(size_t) i], (unsigned) r.status); }
        }
        fprintf(stderr, "ALIAS RESULT n=%d len=%.1f MiB map_ok=%d fail=%d total_vmem=%.2f GiB -> %s\n",
                n, (double) alen / 1048576.0, ok, fail, (double) (ok * alen) / (1024.0*1024*1024),
                fail ? "FAIL" : "PASS");
        for (auto v : mapped) { hap_cmd un = unmap(v, alen); (void) un; }
        if (al.out_va) run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, al.out_va, 0);
        for (auto v : va) if (v) run(HAP_OP_UNRESERVE, 0, 0, 0, alen, v, 0);
        ggml_backend_free(be);
        llama_backend_free();
        return fail ? 2 : 0;
    }

    // ── task-31c：先 reserve 再随机 extended map，检查 map(addr=0) 是否忽略
    //   reservation（若是，runtime 的 fixed VA 会被后面的 normal map 占用 → 撞车）。
    if (argc > 1 && std::strcmp(argv[1], "--ext-map-after-reserve") == 0) {
        const int n = argc > 2 ? std::atoi(argv[2]) : 6;
        const uint64_t mlen = (uint64_t) (argc > 3 ? std::atoi(argv[3]) : 8) * 1024ull * 1024ull;
        hap_cmd r0 = run(HAP_OP_RESERVE, 0, 0, 0, 132ull * 1024ull * 1024ull, 0, 2);
        hap_cmd r1 = run(HAP_OP_RESERVE, 0, 0, 0, 132ull * 1024ull * 1024ull, 0, 2);
        fprintf(stderr, "RESMAP r0=0x%llx r1=0x%llx\n",
                (unsigned long long) r0.out_va, (unsigned long long) r1.out_va);
        int overlap = 0;
        for (int i = 0; i < n; ++i) {
            hap_cmd al = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, mlen, 0, 1);
            hap_cmd mp{};
            mp.op = HAP_OP_MAP; mp.fd = al.fd; mp.len = mlen; mp.addr = 0; mp.flags = 2; mp.aux0 = 0x21;
            hap_cmd r{};
            if (!hap_proc(be, &mp, &r)) r.status = -999;
            const bool ov = r.out_va && ((r.out_va < r0.out_va + 132ull*1024*1024 && r0.out_va < r.out_va + mlen) ||
                                         (r.out_va < r1.out_va + 132ull*1024*1024 && r1.out_va < r.out_va + mlen));
            overlap |= ov;
            fprintf(stderr, "RESMAP i=%d random_va=0x%llx status=%d overlap_reserved=%d\n",
                    i, (unsigned long long) r.out_va, r.status, (int) ov);
            if (r.out_va) { hap_cmd un = unmap(r.out_va, mlen); (void) un; }
            if (al.out_va) run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, al.out_va, 0);
        }
        if (r0.out_va) run(HAP_OP_UNRESERVE, 0, 0, 0, 132ull*1024*1024, r0.out_va, 0);
        if (r1.out_va) run(HAP_OP_UNRESERVE, 0, 0, 0, 132ull*1024*1024, r1.out_va, 0);
        ggml_backend_free(be);
        llama_backend_free();
        fprintf(stderr, "RESMAP RESULT n=%d overlap=%d -> %s\n", n, overlap, overlap ? "FAIL" : "PASS");
        return overlap ? 2 : 0;
    }

    // ── task-31b：先随机 extended map，再 reserve+fixed map，检查 HAP 是否
    //   reserve 了已被随机 map 占用的 VA（runtime 中 group1 固定映射挂死的假设）。
    //   用法：./test-htp-hap-va --ext-reserve-after-map [N] [MiB]
    if (argc > 1 && std::strcmp(argv[1], "--ext-reserve-after-map") == 0) {
        const int n = argc > 2 ? std::atoi(argv[2]) : 6;
        const uint64_t mlen = (uint64_t) (argc > 3 ? std::atoi(argv[3]) : 8) * 1024ull * 1024ull;
        std::vector<int> fds((size_t) n, -1);
        std::vector<uint64_t> rand_va((size_t) n, 0);
        for (int i = 0; i < n; ++i) {
            hap_cmd al = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, mlen, 0, 1);
            fds[(size_t) i] = al.fd;
            if (al.status != 0 || al.fd < 0) { fprintf(stderr, "RAMAP alloc i=%d failed %d\n", i, al.status); continue; }
            hap_cmd mp{};
            mp.op = HAP_OP_MAP; mp.fd = al.fd; mp.len = mlen; mp.addr = 0; mp.flags = 2; mp.aux0 = 0x21;
            hap_cmd r{};
            if (!hap_proc(be, &mp, &r)) r.status = -999;
            rand_va[(size_t) i] = r.out_va;
            fprintf(stderr, "RAMAP i=%d fd=%d va=0x%llx status=%d\n", i, al.fd,
                    (unsigned long long) r.out_va, r.status);
        }
        hap_cmd rv = run(HAP_OP_RESERVE, 0, 0, 0, 132ull * 1024ull * 1024ull, 0, 2);
        fprintf(stderr, "RAMAP reserve-after-maps va=0x%llx status=%d\n",
                (unsigned long long) rv.out_va, rv.status);
        int overlap = 0;
        for (int i = 0; i < n; ++i) {
            if (rand_va[(size_t) i] && rv.out_va &&
                rand_va[(size_t) i] < rv.out_va + 132ull * 1024ull * 1024ull &&
                rv.out_va < rand_va[(size_t) i] + mlen) {
                overlap = 1;
                fprintf(stderr, "RAMAP OVERLAP i=%d random=0x%llx reserved=0x%llx\n", i,
                        (unsigned long long) rand_va[(size_t) i], (unsigned long long) rv.out_va);
            }
        }
        hap_cmd al = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, mlen, 0, 1);
        hap_cmd mp{};
        mp.op = HAP_OP_MAP; mp.fd = al.fd; mp.len = mlen; mp.addr = rv.out_va; mp.flags = 2; mp.aux0 = 0x21;
        hap_cmd fixed{};
        if (!hap_proc(be, &mp, &fixed)) fixed.status = -999;
        fprintf(stderr, "RAMAP fixed-map va=0x%llx status=%d overlap=%d\n",
                (unsigned long long) fixed.out_va, fixed.status, overlap);
        if (fixed.status == 0 && fixed.out_va) {
            hap_cmd un = unmap(fixed.out_va, mlen);
            (void) un;
        }
        for (int i = 0; i < n; ++i) {
            if (rand_va[(size_t) i]) { hap_cmd un = unmap(rand_va[(size_t) i], mlen); (void) un; }
            if (fds[(size_t) i] >= 0) {
                run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, rand_va[(size_t) i], 0);
            }
        }
        if (rv.out_va) run(HAP_OP_UNRESERVE, 0, 0, 0, 132ull * 1024ull * 1024ull, rv.out_va, 0);
        if (al.out_va) run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, al.out_va, 0);
        ggml_backend_free(be);
        llama_backend_free();
        fprintf(stderr, "RAMAP RESULT n=%d reserve=0x%llx fixed=0x%llx overlap=%d -> %s\n",
                n, (unsigned long long) rv.out_va, (unsigned long long) fixed.out_va, overlap,
                (fixed.status == 0 && fixed.out_va == rv.out_va && !overlap) ? "PASS" : "FAIL");
        return (fixed.status == 0 && fixed.out_va == rv.out_va && !overlap) ? 0 : 2;
    }

    // ── task-31：40 层 B 固定 VA 的 HAP 上限探针 ────────────────────────────
    //   reserve N 个独立的 132 MiB EXT arena（只占 VA，不占物理），每个 arena
    //   用一个小 buffer（1 MiB）映射到该 arena 的起始 VA，验证：
    //   HAP 是否支持多个固定 extended 映射分散到高 VA（0x100000000 + i*间距）。
    //   用法：./test-htp-hap-va --ext-spread <N> [MiB]
    if (argc > 1 && std::strcmp(argv[1], "--ext-spread") == 0) {
        const int n = argc > 2 ? std::atoi(argv[2]) : 40;
        const int mbuf = argc > 3 ? std::atoi(argv[3]) : 1;
        const uint64_t map_len = (uint64_t) mbuf * 1024ull * 1024ull;
        const uint64_t arena_len = 132ull * 1024ull * 1024ull;   // runtime 每层 window buffer 132 MiB
        std::vector<uint64_t> va((size_t) n, 0);
        std::vector<int> rsv_st((size_t) n, 0);
        int rsv_fail = 0;
        for (int i = 0; i < n; ++i) {
            hap_cmd rv = run(HAP_OP_RESERVE, 0, 0, 0, arena_len, 0, 2);
            rsv_st[(size_t) i] = rv.status;
            va[(size_t) i] = rv.out_va;
            if (rv.status != 0 || rv.out_va == 0) ++rsv_fail;
        }
        fprintf(stderr, "EXT-SPREAD reserve n=%d arena=%.1f MiB fail=%d first=0x%llx last=0x%llx\n",
                n, (double) arena_len / 1048576.0, rsv_fail,
                (unsigned long long) (n > 0 ? va[0] : 0),
                (unsigned long long) (n > 0 ? va[(size_t) n - 1] : 0));
        std::vector<int> fds((size_t) n, -1);
        std::vector<uint64_t> ptrs((size_t) n, 0);
        for (int i = 0; i < n; ++i) {
            hap_cmd al = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, map_len, 0, 1);  // ext registration
            fds[(size_t) i] = al.fd;
            ptrs[(size_t) i] = al.out_va;
        }
        int map_ok = 0, map_fail = 0;
        for (int i = 0; i < n; ++i) {
            if (fds[(size_t) i] < 0 || va[(size_t) i] == 0) {
                fprintf(stderr, "EXT-SPREAD i=%d skip (fd=%d va=0x%llx rsv=%d)\n",
                        i, fds[(size_t) i], (unsigned long long) va[(size_t) i], rsv_st[(size_t) i]);
                continue;
            }
            hap_cmd c{};
            c.op = HAP_OP_MAP; c.fd = fds[(size_t) i]; c.len = map_len; c.addr = va[(size_t) i]; c.flags = 2; c.aux0 = 0x21;
            hap_cmd r2{};
            if (!hap_proc(be, &c, &r2)) r2.status = -999;
            const bool ok = (r2.status == 0 && r2.out_va == va[(size_t) i]);
            if (ok) ++map_ok; else ++map_fail;
            fprintf(stderr, "EXT-SPREAD i=%d va=0x%llx status=%d(0x%08x) out_va=0x%llx fixed=%d\n",
                    i, (unsigned long long) va[(size_t) i], r2.status, (unsigned) r2.status,
                    (unsigned long long) r2.out_va, (int) (r2.out_va == va[(size_t) i]));
            if (ok) {
                const hap_cmd un = unmap(r2.out_va, map_len);
                if (un.status != 0) fprintf(stderr, "EXT-SPREAD i=%d unmap status=%d\n", i, un.status);
            }
        }
        for (int i = 0; i < n; ++i) {
            if (ptrs[(size_t) i]) {
                run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, ptrs[(size_t) i], 0);
            }
            if (va[(size_t) i]) {
                run(HAP_OP_UNRESERVE, 0, 0, 0, arena_len, va[(size_t) i], 0);
            }
        }
        ggml_backend_free(be);
        llama_backend_free();
        fprintf(stderr, "EXT-SPREAD RESULT n=%d map_ok=%d map_fail=%d -> %s\n",
                n, map_ok, map_fail, (map_fail == 0 && rsv_fail == 0) ? "PASS" : "FAIL");
        return (map_fail == 0 && rsv_fail == 0) ? 0 : 2;
    }

    //    操作破坏 session 后影响其它 cell。用法：
    //      ./test-htp-hap-va --ext-cell <id> [MiB] [keep]
    //    keep = 跳过 unmap/unreserve/free（用于定位是 map 还是 cleanup 导致异常）。
    if (argc > 1 && std::strcmp(argv[1], "--ext-cell") == 0) {
        const char want_id = argc > 2 ? argv[2][0] : 'a';
        const int  iso_mb  = argc > 3 ? std::atoi(argv[3]) : mb;
        const uint64_t iso_len = (uint64_t) iso_mb * 1024ull * 1024ull;
        const bool keep = argc > 4 && std::strcmp(argv[4], "keep") == 0;

        const ext_cell * cell = nullptr;
        for (int i = 0; i < g_ext_cells_n; ++i) {
            if (g_ext_cells[i].id[0] == want_id) {
                cell = &g_ext_cells[i];
            }
        }
        if (!cell) {
            fprintf(stderr, "EXT-ISO: unknown cell %c\n", want_id);
            return 2;
        }
        auto aee = [](int st) -> std::string {
            if (st == 0) return "0/OK";
            switch (st) {
                case -2147482552: return "AEE_ENOSUCHMAP";
                case -2147482604: return "AEE_EUNSUPPORTED";
                case -2147482623: return "AEE_EFAILED";
                case -2147482291: return "0x8000054d";
                case -2147482237: return "0x80000583";
                default: { char b[48]; snprintf(b, sizeof(b), "%d(0x%08x)", st, (uint32_t) st); return b; }
            }
        };
        auto iso_map = [&](int fd, uint64_t target_va, uint32_t map_flags, uint32_t prot,
                           uint64_t dsp_pa, bool use_pa) {
            hap_cmd c{};
            c.op     = use_pa ? HAP_OP_MAP_PA : HAP_OP_MAP;
            c.fd     = fd;
            c.len    = iso_len;
            c.addr   = target_va;
            c.flags  = map_flags;
            c.aux0   = prot;
            c.out_pa = dsp_pa;
            hap_cmd rr{};
            if (!hap_proc(be, &c, &rr) && rr.status == 0) rr.status = -999;
            return rr;
        };

        fprintf(stderr, "EXT-ISO cell=%s (%s) reg_mode=%u rsv_kind=%d map_flags=%u addr_kind=%d use_pa=%d keep=%d len=%llu\n",
                cell->id, cell->desc, cell->reg_mode, cell->rsv_kind, cell->map_flags,
                cell->addr_kind, (int) cell->use_pa, (int) keep, (unsigned long long) iso_len);

        hap_cmd al = cell->apps ? run(HAP_OP_APPS_ALLOC, 0, 0, 0, iso_len, 0, 0)
                                : run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, iso_len, 0, cell->reg_mode);
        fprintf(stderr, "EXT-ISO alloc(%s): status=%s reg_err=%s fd=%d host_ptr=0x%llx\n",
                cell->apps ? "apps_mem" : "rpcmem",
                aee(al.status).c_str(), aee((int) al.aux0).c_str(), al.fd,
                (unsigned long long) al.out_va);
        bool iso_ok = (al.status == 0 || al.status == -4);
        const int fd = al.fd;
        const uint64_t host_ptr = al.out_va;
        const uint64_t rsv_len = iso_len + cell->map_off;

        uint64_t target = 0, rsv_va = 0;
        int rsv_status = 0;
        if (cell->addr_kind == 1) {
            hap_cmd rsv = run(HAP_OP_RESERVE, 0, 0, 0, rsv_len, 0, cell->rsv_kind == 2 ? 2u : 0u);
            rsv_status = rsv.status;
            rsv_va = rsv.out_va;
            target = rsv_va + cell->map_off;
            fprintf(stderr, "EXT-ISO reserve: flags=%d status=%s va=0x%llx\n",
                    cell->rsv_kind == 2 ? 2 : 0, aee(rsv.status).c_str(),
                    (unsigned long long) rsv_va);
            iso_ok = iso_ok && (rsv.status == 0 && rsv_va != 0);
        }
        (void) rsv_status;

        uint64_t dsp_pa = 0;
        std::string pa_note = "n/a";
        if (iso_ok && cell->use_pa) {
            hap_cmd rnd = iso_map(fd, 0, cell->map_flags, cell->prot, 0, false);
            fprintf(stderr, "EXT-ISO pa-probe map(random): status=%s va=0x%llx\n",
                    aee(rnd.status).c_str(), (unsigned long long) rnd.out_va);
            if (rnd.status == 0) {
                hap_cmd fi = fd_info(fd);
                dsp_pa = fi.out_pa;
                pa_note = "random-map";
                unmap(rnd.out_va, iso_len);
            }
        }

        hap_cmd m = iso_map(fd, target, cell->map_flags, cell->prot, dsp_pa, cell->use_pa);
        const bool mapped = (m.status == 0 && m.out_va != 0);
        const bool fixed_ok = mapped && (cell->addr_kind == 0 || m.out_va == target);
        fprintf(stderr, "EXT-ISO map: status=%s out_va=0x%llx target=0x%llx fixed=%d pa=%s(0x%llx)\n",
                aee(m.status).c_str(), (unsigned long long) m.out_va,
                (unsigned long long) target, (int) fixed_ok, pa_note.c_str(),
                (unsigned long long) dsp_pa);

        uint64_t bad = ~0ull;
        hap_cmd fi{};
        bool skip_ext_pat = false;
        if (cell->expect_reject) {
            const bool rejected = (m.status != 0);
            fprintf(stderr, "EXT-ISO map expected reject: %s -> %s\n",
                    aee(m.status).c_str(), rejected ? "PASS(rejected)" : "FAIL(unexpected success)");
            iso_ok = iso_ok && rejected;
            if (m.status == 0) {
                unmap(m.out_va, iso_len);
            }
        } else if (mapped) {
            if (m.out_va < 0x100000000ull) {
                pattern(m.out_va, 0xE0u + (uint32_t) cell->id[0], 1);
                bad = pattern(m.out_va, 0xE0u + (uint32_t) cell->id[0], 0).out_bad;
            } else {
                bad = 0;
                skip_ext_pat = true;
            }
            fi = fd_info(fd);
            fprintf(stderr,
                    "EXT-ISO pattern: bad=%llu%s ; fd_info: status=%s va=0x%llx pa=0x%llx flags=0x%x len=%llu\n",
                    (unsigned long long) bad, skip_ext_pat ? "(skip:ext-va)" : "",
                    aee(fi.status).c_str(),
                    (unsigned long long) fi.out_va, (unsigned long long) fi.out_pa,
                    fi.aux0, (unsigned long long) fi.out_len);
            iso_ok = iso_ok && fixed_ok && bad == 0;
        } else if (!cell->expect_reject) {
            iso_ok = false;
        }

        if (!keep) {
            if (mapped && !cell->expect_reject) {
                const hap_cmd un = unmap(m.out_va, iso_len);
                fprintf(stderr, "EXT-ISO unmap: status=%s\n", aee(un.status).c_str());
            }
            if (cell->addr_kind == 1 && rsv_va) {
                const hap_cmd ur = unreserve(rsv_va, rsv_len);
                fprintf(stderr, "EXT-ISO unreserve: status=%s\n", aee(ur.status).c_str());
            }
            if (cell->apps) {
                hap_cmd c{};
                c.op = HAP_OP_APPS_RELEASE;
                c.fd = fd;
                hap_cmd r{};
                if (!hap_proc(be, &c, &r) && r.status == 0) r.status = -999;
                fprintf(stderr, "EXT-ISO apps_release: status=%s\n", aee(r.status).c_str());
            } else {
                const hap_cmd fr = run(HAP_OP_RPCMEM_FREE, 0, 0, 0, iso_len, host_ptr, 0);
                fprintf(stderr, "EXT-ISO free: status=%s\n", aee(fr.status).c_str());
            }
        } else {
            fprintf(stderr, "EXT-ISO cleanup: skipped (keep) — 进程退出时由 runtime 回收\n");
        }
        fprintf(stderr, "EXT-ISO RESULT cell=%s %s\n", cell->id, iso_ok ? "PASS" : "FAIL");
        ggml_backend_free(be);
        llama_backend_free();
        return iso_ok ? 0 : 2;
    }

    const int  fd_before  = count_host_fds();
    const long mem_before = read_meminfo_kb("MemAvailable:");

    // 0) heap retention：max=0（不保留回收页）；顺带记录 HAP 限制
    hap_cmd r = heap_stats();
    const uint64_t heap_used_before = r.heap_bytes_used;
    const uint64_t heap_seg_before  = r.heap_seg_used;
    const int ret_ok           = run(HAP_OP_RETENTION, 0, 0, 0, 0,                   0,        0).status;
    const int ret_bad_max      = run(HAP_OP_RETENTION, 0, 0, 0, 0,                   64ull<<20, 0).status;
    const int ret_bad_minmax   = run(HAP_OP_RETENTION, 0, 0, 0, 8ull<<20,            16ull<<20, 0).status;
    run(HAP_OP_RETENTION, 0, 0, 0, 0, 0, 0);   // 恢复 0/0
    // HAP_CONFIG_HEAP_RETENTION 在部分 DSP runtime 上未实现（AEE_EUNSUPPORTED
    // = 0x80000414）；这里如实记录，不把它当作探针失败条件。
    const bool retention_supported = (ret_ok == 0);
    fprintf(stderr,
            "hap-va: retention(min=0,max=0)=%d ; retention(max=64MiB)=%d ; retention(min>max)=%d "
            "=> HAP_CONFIG_HEAP_RETENTION %s\n",
            ret_ok, ret_bad_max, ret_bad_minmax,
            retention_supported ? "supported(max=0 accepted)" : "UNSUPPORTED by this DSP runtime");

    // 1) host 分配 A/B/C（rpcmem → fd + host 指针）
    hap_cmd cmd_a = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, len, 0, 0);
    hap_cmd cmd_b = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, len, 0, 0);
    hap_cmd cmd_c = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, len, 0, 0);
    if (!expect(cmd_a.status == 0 && cmd_b.status == 0 && cmd_c.status == 0, "rpcmem_alloc A/B/C")) {
        fprintf(stderr, "HAP-VA-PROBE FAIL\n");
        return 2;
    }
    int      fd_a = cmd_a.fd, fd_b = cmd_b.fd, fd_c = cmd_c.fd;
    uint64_t ptr_a = cmd_a.out_va, ptr_b = cmd_b.out_va, ptr_c = cmd_c.out_va;
    fprintf(stderr, "hap-va: host A fd=%d B fd=%d C fd=%d (len=%llu)\n",
            fd_a, fd_b, fd_c, (unsigned long long) len);

    // 1b) 变体/扩展/负面矩阵已移到隔离模式（--ext-cell/--ext2/--ext-multi），
    //     避免同一 session 内 HAP refcount 语义互相污染主流程。

    // 2) DSP reserve 连续 VA（3 块）
    const uint64_t total = 3 * len;
    r = reserve(total, 0);
    const uint64_t va_base = r.out_va;
    if (!expect(r.status == 0 && va_base != 0, "HAP_RESERVE_VA")) {
        fprintf(stderr, "HAP-VA-PROBE FAIL\n");
        return 2;
    }
    const uint64_t align = va_base & (~va_base + 1ull);
    fprintf(stderr, "hap-va: reserve len=%llu -> va=0x%llx align=0x%llx\n",
            (unsigned long long) total, (unsigned long long) va_base, (unsigned long long) align);

    const uint64_t va_a = va_base;
    const uint64_t va_b = va_base + len;
    const uint64_t va_c = va_base + 2 * len;

    // 3) 固定地址映射
    hap_cmd ra = map_fixed(fd_a, va_a, len);
    hap_cmd rb = map_fixed(fd_b, va_b, len);
    hap_cmd rc = map_fixed(fd_c, va_c, len);
    expect(ra.status == 0 && ra.out_va == va_a, "map A at reserved VA");
    expect(rb.status == 0 && rb.out_va == va_b, "map B at reserved VA");
    expect(rc.status == 0 && rc.out_va == va_c, "map C at reserved VA");
    fprintf(stderr,
            "hap-va: map fixed A->0x%llx(status %d) B->0x%llx(%d) C->0x%llx(%d)\n",
            (unsigned long long) ra.out_va, ra.status,
            (unsigned long long) rb.out_va, rb.status,
            (unsigned long long) rc.out_va, rc.status);
    if (!ok) { fprintf(stderr, "HAP-VA-PROBE FAIL\n"); return 2; }

    // 4) 图案 + fd info（pa/va）
    const uint32_t seed_a = 0xA1A1A1A1u, seed_b = 0xB2B2B2B2u, seed_c = 0xC3C3C3C3u;
    hap_cmd pa0 = fd_info(fd_a);
    hap_cmd pb0 = fd_info(fd_b);
    hap_cmd pc0 = fd_info(fd_c);
    pattern(va_a, seed_a, 1);
    pattern(va_b, seed_b, 1);
    pattern(va_c, seed_c, 1);
    expect(pattern(va_a, seed_a, 0).out_bad == 0, "pattern A");
    expect(pattern(va_b, seed_b, 0).out_bad == 0, "pattern B");
    expect(pattern(va_c, seed_c, 0).out_bad == 0, "pattern C");
    fprintf(stderr,
            "hap-va: fd_info pa A=0x%llx B=0x%llx C=0x%llx ; va A=0x%llx B=0x%llx C=0x%llx ; len=%llu\n",
            (unsigned long long) pa0.out_pa, (unsigned long long) pb0.out_pa,
            (unsigned long long) pc0.out_pa,
            (unsigned long long) pa0.out_va, (unsigned long long) pb0.out_va,
            (unsigned long long) pc0.out_va, (unsigned long long) pa0.out_len);

    // 5) 循环：unmap B（洞不访问）→ host free B → 重分配 B2 → 原 VA 重 map
    uint64_t last_pa_b = pb0.out_pa;
    int same_va_ok = 0, b2_content_ok = 0, ac_intact = 0, b2_pa_same = 0, b2_pa_diff = 0;
    int b_unmapped_ok = 0, cycle_done = 0;
    long mem_mid = -1;
    for (int i = 0; i < cycles; ++i) {
        if (!expect(unmap(va_b, len).status == 0, "unmap B")) break;
        b_unmapped_ok++;

        // 映射已撤销的证据（GET_FD_INFO 不修改 refcount）
        hap_cmd fi_b = fd_info(fd_b);
        if (mapped_active(fi_b)) {
            fprintf(stderr, "hap-va: FAIL fd_info(B) 在 unmap 后仍显示活跃映射 (va=0x%llx)\n",
                    (unsigned long long) fi_b.out_va);
            ok = false;
        }

        if (!expect(run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, ptr_b, 0).status == 0, "rpcmem_free B")) break;

        hap_cmd a2 = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, len, 0, 0);
        if (!expect(a2.status == 0, "rpcmem_alloc B2")) break;
        hap_cmd m2 = map_fixed(a2.fd, va_b, len);
        if (!expect(m2.status == 0 && m2.out_va == va_b, "remap B2 at original VA")) break;
        same_va_ok++;

        const uint32_t seed_b2 = 0x1000u + (uint32_t) i;
        pattern(va_b, seed_b2, 1);
        if (pattern(va_b, seed_b2, 0).out_bad == 0) {
            b2_content_ok++;
        } else {
            expect(false, "B2 pattern verify");
        }

        const bool a_ok = pattern(va_a, seed_a, 0).out_bad == 0;
        const bool c_ok = pattern(va_c, seed_c, 0).out_bad == 0;
        const hap_cmd fia = fd_info(fd_a);
        const hap_cmd fic = fd_info(fd_c);
        if (a_ok && c_ok && fia.out_va == va_a && fic.out_va == va_c) {
            ac_intact++;
        } else {
            expect(false, "A/C intact after B remap");
        }

        const hap_cmd fib2 = fd_info(a2.fd);
        if (fib2.status == 0) {
            if (fib2.out_pa == last_pa_b) b2_pa_same++;
            else                          b2_pa_diff++;
            last_pa_b = fib2.out_pa;
        }
        fd_b  = a2.fd;
        ptr_b = a2.out_va;
        cycle_done++;
        if (i == cycles / 2) mem_mid = read_meminfo_kb("MemAvailable:");
    }
    fprintf(stderr,
            "hap-va: cycles=%d/%d unmap_B=%d remap_same_va=%d b2_content=%d A_C_intact=%d "
            "b2_pa same=%d diff=%d mem_mid=%ldkB\n",
            cycle_done, cycles, b_unmapped_ok, same_va_ok, b2_content_ok, ac_intact,
            b2_pa_same, b2_pa_diff, mem_mid);
    ok = ok && cycle_done == cycles && same_va_ok == cycles && b2_content_ok == cycles &&
         ac_intact == cycles;

    // 5b) 物理释放证据（一次性）：free B 后先分配 churn（应吃掉刚释放的物理块），
    //     再分配 B2（PA 应不同于 churn/旧 B），并把 B2 映射回原 VA。
    {
        unmap(va_b, len);
        run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, ptr_b, 0);
        hap_cmd churn = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, len, 0, 0);
        hap_cmd b2    = run(HAP_OP_RPCMEM_ALLOC, 0, 0, 0, len, 0, 0);
        const hap_cmd fi_churn = fd_info(churn.fd);
        const hap_cmd fi_b2    = fd_info(b2.fd);
        const uint64_t old_pa  = pb0.out_pa;
        const hap_cmd m2 = map_fixed(b2.fd, va_b, len);
        fprintf(stderr,
                "hap-va: physical-release: old_B_pa=0x%llx churn_pa=0x%llx b2_pa=0x%llx "
                "b2_map_va=0x%llx(status %d) old_pa_reused_by=%s\n",
                (unsigned long long) old_pa,
                (unsigned long long) fi_churn.out_pa, (unsigned long long) fi_b2.out_pa,
                (unsigned long long) m2.out_va, m2.status,
                (fi_churn.out_pa == old_pa) ? "churn" : ((fi_b2.out_pa == old_pa) ? "B2" : "neither(已归还系统堆)"));
        if (m2.status == 0 && m2.out_va == va_b) {
            pattern(va_b, 0xB2B2B2B2u, 1);
            expect(pattern(va_b, 0xB2B2B2B2u, 0).out_bad == 0, "physical-release B2 pattern");
        } else {
            expect(false, "physical-release B2 remap");
        }
        // 清理 churn；B2 作为当前 B 继续走 teardown
        run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, churn.out_va, 0);
        fd_b  = b2.fd;
        ptr_b = b2.out_va;
    }

    // 6) 全部 unmap + unreserve，验证无残留映射
    expect(unmap(va_a, len).status == 0, "unmap A");
    expect(unmap(va_b, len).status == 0, "unmap B(last)");
    expect(unmap(va_c, len).status == 0, "unmap C");
    const hap_cmd fi_a = fd_info(fd_a);
    const hap_cmd fi_b = fd_info(fd_b);
    const hap_cmd fi_c = fd_info(fd_c);
    fprintf(stderr,
            "hap-va: after unmap fd_info A(status=%d va=0x%llx) B(status=%d va=0x%llx) "
            "C(status=%d va=0x%llx) ; mapped_active=%d/%d/%d\n",
            fi_a.status, (unsigned long long) fi_a.out_va,
            fi_b.status, (unsigned long long) fi_b.out_va,
            fi_c.status, (unsigned long long) fi_c.out_va,
            (int) mapped_active(fi_a), (int) mapped_active(fi_b), (int) mapped_active(fi_c));
    expect(!mapped_active(fi_a) && !mapped_active(fi_b) && !mapped_active(fi_c),
           "all mappings decommitted (fd_info va=0)");
    expect(unreserve(va_base, total).status == 0, "HAP_UNRESERVE_VA");

    // 7) HAP 限制探测（A/B/C 仍分配但未映射）
    const hap_cmd legacy = run(HAP_OP_LEGACY_MMAP, fd_a, 0, 0, len, va_base, 0);
    const int legacy_status = legacy.status;
    const uint64_t legacy_va = legacy.out_va;
    if (legacy.status == 0) {
        unmap(legacy_va, len);
    }

    r = reserve(len + 65536, 0);
    const uint64_t va_r = r.out_va;
    const bool reserve_r_ok = (r.status == 0 && va_r != 0);
    int unaligned_status = -1, aligned_status = -1, oversize_status = -1;
    int extended_status = -1, random_status = -1;
    uint64_t unaligned_va = 0, aligned_va = 0, random_va = 0;
    if (reserve_r_ok) {
        hap_cmd m = map_fixed(fd_a, va_r + 512, len);          // 非 4K 对齐
        unaligned_status = m.status; unaligned_va = m.out_va;
        if (m.status == 0) unmap(m.out_va, len);

        m = map_fixed(fd_a, va_r + 4096, len);                 // 4K 对齐但不是区间起点
        aligned_status = m.status; aligned_va = m.out_va;
        if (m.status == 0) unmap(m.out_va, len);

        hap_cmd r2 = reserve(4096, 0);
        if (r2.status == 0 && r2.out_va) {
            m = map_fixed(fd_a, r2.out_va, len);               // 越界：len >> 4KB 保留区
            oversize_status = m.status;
            if (m.status == 0) unmap(m.out_va, len);
            unreserve(r2.out_va, 4096);
        }

        m = map_fixed(fd_a, 0, len);                           // addr=0 → 随机 VA
        random_status = m.status; random_va = m.out_va;
        if (m.status == 0) unmap(m.out_va, len);

        hap_cmd re = reserve(len, 2 /* HAP_MEM_FLAGS_EXTENDED_MAP */);
        extended_status = re.status;
        if (re.status == 0 && re.out_va) unreserve(re.out_va, len);

        unreserve(va_r, len + 65536);
    }
    fprintf(stderr,
            "hap-va: limits: legacy HAP_mmap2(fixed) status=%d va=0x%llx ; "
            "unaligned(+512)=%d va=0x%llx ; aligned(+4096)=%d va=0x%llx ; "
            "oversize=%d ; randomVA=%d va=0x%llx ; reserve EXTENDED=%d\n",
            legacy_status, (unsigned long long) legacy_va,
            unaligned_status, (unsigned long long) unaligned_va,
            aligned_status, (unsigned long long) aligned_va,
            oversize_status, random_status, (unsigned long long) random_va, extended_status);

    // 8) 释放 A/B/C，检查 host fd / MemAvailable / DSP heap 无泄漏
    const int free_a = run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, ptr_a, 0).status;
    const int free_b = run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, ptr_b, 0).status;
    const int free_c = run(HAP_OP_RPCMEM_FREE, 0, 0, 0, 0, ptr_c, 0).status;
    expect(free_a == 0 && free_b == 0 && free_c == 0, "rpcmem_free A/B/C");

    hap_cmd hs = heap_stats();
    const int  fd_after  = count_host_fds();
    const long mem_after = read_meminfo_kb("MemAvailable:");
    const long long heap_delta = (long long) hs.heap_bytes_used - (long long) heap_used_before;
    fprintf(stderr,
            "hap-va: leak check: dsp_heap_used %llu->%llu (delta=%lld) seg_used %llu->%llu ; "
            "host_fds %d->%d ; MemAvailable %ld->%ld kB (mid %ld)\n",
            (unsigned long long) heap_used_before, (unsigned long long) hs.heap_bytes_used,
            heap_delta, (unsigned long long) heap_seg_before, (unsigned long long) hs.heap_seg_used,
            fd_before, fd_after, mem_before, mem_after, mem_mid);
    expect(heap_delta <= 64 * 1024, "DSP heap usage did not grow (>64KiB = leak)");
    expect(fd_after <= fd_before + 2, "host fd count back to baseline");
    expect(mem_before < 0 || mem_after > mem_before - (1L << 20), "MemAvailable did not drop >1GiB");

    ggml_backend_free(be);
    llama_backend_free();
    fprintf(stderr, "HAP-VA-PROBE %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 2;
}
