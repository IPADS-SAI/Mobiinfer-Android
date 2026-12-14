#include "llama-moe-slot.h"
#include "llama-moe-slot-manager.h"
#include "llama-moe-shared-cache.h"
#include "llama-moe-live-union.h"
#include "llama-moe-io-admission.h"
#include "llama-moe-prefetch-schedule.h"
#include "llama-moe-prefetch-merge.h"
#include "llama-moe-merge-read-hardening.h"
#include "llama-moe-merge-gate.h"
#include "llama-moe-io-timing.h"
#include "llama-moe-unmap-state.h"
#include "llama-moe-evict.h"
#include "llama-moe-chunk-pager.h"
#include "llama-moe-packed-directory.h"
#include "llama-moe-pool-publish.h"
#include "llama-moe-global-slot-pool.h"
#include "llama-moe-pool-plan.h"
#include "llama-moe-pool-ledger.h"
#include "llama-moe-reclaim-policy.h"
#include "llama-moe-release-compaction.h"
#include "llama-moe-shared-pf-pool.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-experts.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdarg>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <deque>
#include <functional>
#include <memory>
#include <new>
#include <map>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace pfmerge = llama_moe::prefetch_merge;

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <fcntl.h>
#include <dirent.h>
#include <sys/uio.h>
#include <unistd.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/mman.h>
extern "C" void ggml_print_backtrace(void);
#endif
#if defined(__ANDROID__)
#include <sys/system_properties.h>
#endif
#endif // _WIN32

namespace {

// K_backing：每层独立可回收 backing 数（默认 8，历史 K8 行为）。
// 由 LLAMA_MOE_K8_BACKINGS 覆盖；仅影响 A-indirect split/reclaim/view 的 peer 数。
static bool part_trace_enabled() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_MOE_DEBUG_PARTS");
        return v && *v && *v != '0';
    }();
    return on;
}

// 故障注入（仅测试）：让指定 part/leaf 的第一次 ext_unmap 假装失败，用来验证
// partial-failure 记账与下一次安全点重试；PERSIST=1 时每次都失败，用来验证
// premap quarantine 的 fail-closed 分支。默认关闭，不改变正常路径。
static bool test_unmap_fail_enabled() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_MOE_TEST_UNMAP_FAIL");
        return v && *v && *v != '0';
    }();
    return on;
}

static size_t test_unmap_fail_leaf() {
    static const size_t leaf = [] {
        const char * v = std::getenv("LLAMA_MOE_TEST_UNMAP_FAIL_LEAF");
        if (!v || !*v) return size_t{0};
        return (size_t) std::strtoul(v, nullptr, 10);
    }();
    return leaf;
}

static size_t test_unmap_fail_part() {
    static const size_t part = [] {
        const char * v = std::getenv("LLAMA_MOE_TEST_UNMAP_FAIL_PART");
        if (!v || !*v) return size_t{0};
        return (size_t) std::strtoul(v, nullptr, 10);
    }();
    return part;
}

static int test_unmap_fail_group() {
    static const int group = [] {
        const char * v = std::getenv("LLAMA_MOE_TEST_UNMAP_FAIL_GROUP");
        if (!v || !*v) return -1;
        return (int) std::strtol(v, nullptr, 10);
    }();
    return group;
}

static bool test_unmap_fail_persist() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_MOE_TEST_UNMAP_FAIL_PERSIST");
        return v && *v && *v != '0';
    }();
    return on;
}

static int moe_k8_backings() {
    const char * v = std::getenv("LLAMA_MOE_K8_BACKINGS");
    int k = (v && *v) ? std::atoi(v) : 8;
    if (k < 2 || k > 8) {
        throw std::runtime_error("LLAMA_MOE_K8_BACKINGS must be in [2,8]");
    }
    return k;
}

// The safe extended mapping count depends on the model and the device.
static int moe_k8_extended_backings() {
    static const int count = [] {
        const char * value = std::getenv("LLAMA_MOE_K8_EXTENDED_BACKINGS");
        if (!value || !*value) return 0;
        if (value[0] < '0' || value[0] > '7' || value[1] != '\0') {
            throw std::runtime_error("LLAMA_MOE_K8_EXTENDED_BACKINGS must be in [0,7]");
        }
        return value[0] - '0';
    }();
    return count;
}

// The K8/paging configuration helpers and the sparse-bind proc query below only
// depend on the standard library and ggml, so they stay outside the Linux-only
// signal-handling block: chunk_paging_init_config() and arena creation call
// them unconditionally on every platform.

// Parse the explicit paging override. Automatic selection needs the resolved window layout.
static bool moe_chunk_paging_enabled() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_PAGING");
    if (!v || !*v) return false;
    if (std::strcmp(v, "0") == 0) return false;
    if (std::strcmp(v, "1") != 0) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_PAGING must be 0 or 1");
    }
    return true;
}

static int32_t moe_chunk_paging_slots(bool default_global) {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_SLOTS");
    if (!v || !*v) return default_global ? 11 : 10;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 1 || n > 64) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_SLOTS must be an integer in [1,64]");
    }
    return (int32_t) n;
}

static int32_t moe_chunk_paging_budget_mb() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_BUDGET_MB");
    if (!v || !*v) return 0;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 0) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_BUDGET_MB must be >= 0 (0 = full window)");
    }
    return (int32_t) n;
}

static int32_t moe_chunk_paging_budget_chunks_env() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_BUDGET_CHUNKS");
    if (!v || !*v) return 0;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 0 || n > 100000) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_BUDGET_CHUNKS must be an integer in [0,100000]");
    }
    return (int32_t) n;
}

static int64_t moe_chunk_paging_hot_age() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_HOT_AGE");
    if (!v || !*v) return 0;
    char * end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (!end || *end || n < 0) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_HOT_AGE must be >= 0");
    }
    return (int64_t) n;
}

static bool moe_chunk_paging_trace() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_TRACE");
    return v && *v && *v != '0';
}

// 边界时间/操作预算：一个操作只处理一个 chunk，但一个边界可以串行做多个 op
// （每次 op 都是一次 ~ms 级的 map/unmap RPC）。给上限避免单次 decode 长尾，
// 同时保证 W80 从 base 长到满窗不需要几百个 token。
static int32_t moe_chunk_paging_ops_max(bool default_global) {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_OPS_MAX");
    if (!v || !*v) return default_global ? 16 : 4;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 1 || n > 64) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_OPS_MAX must be an integer in [1,64]");
    }
    return (int32_t) n;
}

// 每个 shortage 信号允许连续 alloc 的 chunk 数（默认 2 = 增长期一次长 2 个 chunk；
// 设 1 回到旧行为）。tick 仍受 OPS_MAX / TICK_MS / absent 约束。
// 常驻 chunk（= HAP 映射）数量上限：设备实测加上模型/KV/draft/bank ~40-48 个非专家映射，
// 总 DSP 映射在 ~256 附近会触发 CDSP user PD 崩溃。默认 200（减 reserve=8 得 192 专家映射，
// 192 + ~45 = ~237 < 256 留足余量）；显式设 LLAMA_MOE_CHUNK_MAX_MAPS 仍完全尊重，0 = 不限制。
static int32_t moe_chunk_paging_max_maps() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_MAX_MAPS");
    if (!v || !*v) return 200;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 0 || n > 100000) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_MAX_MAPS must be an integer in [0,100000] (0 = off)");
    }
    return (int32_t) n;
}

// init 时预分配所有预算内 growth chunk（仍保持独立 chunk backing，受压可逐块 1-3ms 回收）。
// 默认 0 保持 CLI/单测惰性起步；App runtime 开启 chunk_paging 时默认设 1 以消除首轮冷启动。
static bool moe_chunk_paging_prealloc() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_PREALLOC");
    return v && *v && *v != '0';
}

static int32_t moe_chunk_paging_grow_burst(bool default_global) {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_GROW_BURST");
    if (!v || !*v) return default_global ? 8 : 2;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 1 || n > 8) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_GROW_BURST must be an integer in [1,8]");
    }
    return (int32_t) n;
}

// 边界时间预算：默认 8 ms（够 burst=2 做两次 ~4 ms 的 16 MiB 映射；
// 设 2 可回到旧的“一 tick 基本只做 1 个 op”的行为）。
static int32_t moe_chunk_paging_tick_ms(bool default_global) {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_TICK_MS");
    if (!v || !*v) return default_global ? 16 : 8;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 0 || n > 100) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_TICK_MS must be an integer in [0,100] (0 = no time cap)");
    }
    return (int32_t) n;
}

// 内存富余门限（MiB）：一次 alloc 之后 MemAvailable 不得低于该值。
// 0（默认）= 关闭：增长判据与旧实现完全一致（只看 shortage / 预算 / 映射上限）。
// >0 = 开门限：内存紧张时即使有 shortage 也不增长，只做淘汰。
static int32_t moe_chunk_paging_grow_floor_mb() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_GROW_FLOOR_MB");
    if (!v || !*v) return 0;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 0 || n > 65536) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_GROW_FLOOR_MB must be an integer in [0,65536] (0 = off)");
    }
    return (int32_t) n;
}

// headroom 增长：没有 shortage 时，只要内存富余就主动长一个 chunk（P2）。
// 默认 0 = 关闭（与旧实现逐字节一致）；要配合 GROW_FLOOR_MB > 0 才有效。
static bool moe_chunk_paging_grow_headroom() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_GROW_HEADROOM");
    return v && *v && *v != '0';
}

// P2 统一水位：增长上沿（MiB）。MemAvailable 高于它才允许增长。
// 默认 3 GiB；0 = 用默认值。
static int32_t moe_chunk_paging_grow_high_mb() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_GROW_HIGH_MB");
    if (!v || !*v) return 3072;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 0 || n > 65536) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_GROW_HIGH_MB must be an integer in [0,65536]");
    }
    return (int32_t) n;
}

// P2 统一水位：释放下沿（MiB）。MemAvailable 低于它只释放、不增长。
// 默认 1536（1.5 GiB）。
static int32_t moe_chunk_paging_shrink_low_mb() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_SHRINK_LOW_MB");
    if (!v || !*v) return 1536;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 0 || n > 65536) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_SHRINK_LOW_MB must be an integer in [0,65536]");
    }
    return (int32_t) n;
}

// 批内映射加速的 env 占位：**强制拒绝**。decode 批内做显式映射已复现 DSP 0x2e
// （DESIGN §1.4 / DSH-W80-DIFFERENTIAL-RESULT），要等 P0 设备探针 PASS 后才能开。
// 现在留这个 env 只是为了让"以为开了"的配置在 init 就失败，而不是静默忽略。
static void moe_chunk_paging_check_inline_map() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_INLINE_MAP");
    if (v && *v && *v != '0') {
        throw std::runtime_error(
            "LLAMA_MOE_CHUNK_INLINE_MAP=1 is not supported: in-batch chunk mapping is known to "
            "trigger DSP 0x2e; it requires the P0 device probe. Keep it 0 (boundary-only paging).");
    }
}

// 半全局池：base 仍每层常驻，额外容量来自全局池（init 建好并 map 一次，不 unmap）。
// 0 = 关闭（现有行为）。
static int32_t moe_chunk_paging_pool_chunks(bool default_global) {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_POOL_CHUNKS");
    if (!v || !*v) return default_global ? 24 : 0;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 0 || n > 4096) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_POOL_CHUNKS must be an integer in [0,4096]");
    }
    return (int32_t) n;
}

// 半全局池的预算 churn：1 = 池满后允许 pager free→alloc 跨层重平衡（默认 0，
// 因为 v1 设备上出现挂住，见 DEVICE-RESULTS §16.4）。

static int32_t moe_chunk_paging_map_reserve() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_MAP_RESERVE");
    if (!v || !*v) return 8;   // 给非 MoE / clone / quarantine 映射留余量
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 0 || n > 128) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_MAP_RESERVE must be an integer in [0,128]");
    }
    return (int32_t) n;
}

static bool moe_chunk_paging_fail_pool_unmap() {
    const char * v = std::getenv("LLAMA_MOE_TEST_FAIL_POOL_UNMAP");
    return v && *v && *v != '0';
}

static bool moe_chunk_paging_pool_dormant_trim() {
    // 生产路径只做 dormant-only（只回收 free-list 空闲项）。
    // live trim（unassign live chunk）未完成 clone/HAP/worker 严格顺序，仅允许
    // test-only LLAMA_MOE_TEST_LIVE_TRIM=1 打开；DORMANT_TRIM 只用于文档兼容。
    const char * live = std::getenv("LLAMA_MOE_TEST_LIVE_TRIM");
    const bool want_live = live && *live && *live != '0';
    if (want_live) {
        std::fprintf(stderr, "chunk-pool: WARN TEST_LIVE_TRIM=1: live trim is experimental and "
                "does not yet satisfy the full clone/HAP/worker ordering contract\n");
        return false;
    }
    return true;
}

static bool moe_chunk_paging_pool_unmap_only() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_POOL_UNMAP_ONLY");
    return v && *v && *v != '0';
}

static bool moe_chunk_paging_pool_trim() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_POOL_TRIM");
    // 实验性：默认关闭。首次真机 pressure trim 在 unmap/free 池 buffer 后触发设备
    // reboot（见 DEVICE-RESULTS §16.6），根因未定位前不要默认开启。
    if (!v || !*v) return false;
    return *v != '0';
}

static int32_t moe_chunk_paging_pool_floor() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_POOL_FLOOR");
    if (!v || !*v) return 0;
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 0 || n > 4096) {
        throw std::runtime_error("LLAMA_MOE_CHUNK_POOL_FLOOR must be an integer in [0,4096]");
    }
    return (int32_t) n;
}

static bool moe_chunk_paging_release_compact_plan() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_PLAN");
    return v && *v && *v != '0';
}

static int moe_chunk_paging_release_compact_budget() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_BUDGET");
    if (!v || !*v) return 4;
    return std::max(0, std::atoi(v));
}

static int64_t moe_chunk_paging_release_compact_hot_age() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_POOL_RELEASE_COMPACT_HOT_AGE");
    if (!v || !*v) return 64;
    return std::max<int64_t>(1, std::atoll(v));
}

static bool moe_chunk_paging_pool_debug() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_POOL_DEBUG");
    return v && *v && *v != '0';
}

static bool moe_chunk_paging_pool_churn() {
    // 默认：池启用时开启池满 churn；LLAMA_MOE_CHUNK_POOL_CHURN=0 可关掉（固定池）。
    const char * v = std::getenv("LLAMA_MOE_CHUNK_POOL_CHURN");
    if (!v || !*v) return true;
    return *v != '0';
}

// 全局池（v1）：池满时允许从其它层 re-own 一个可回收 chunk（只改 slab 表/bind，
// 不 HAP remap）。默认 off；semi-global 仍是默认回退。
static bool moe_chunk_paging_global_pool() {
    const char * v = std::getenv("LLAMA_MOE_GLOBAL_POOL");
    return v && *v && *v != '0';
}

// test-only：每个 decode 边界给所有 pager 层注入 shortage，用于强制走
// alloc/global-steal 路径（不用于生产；默认 off）。
static bool moe_chunk_paging_test_force_shortage() {
    const char * v = std::getenv("LLAMA_MOE_TEST_FORCE_CHUNK_SHORTAGE");
    return v && *v && *v != '0';
}

static int32_t moe_chunk_paging_global_floor() {
    const char * v = std::getenv("LLAMA_MOE_GLOBAL_FLOOR");
    if (!v || !*v) return 2;   // base + one retained chunk (page8)
    char * end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (!end || *end || n < 1 || n > 8) {
        throw std::runtime_error("LLAMA_MOE_GLOBAL_FLOOR must be an integer in [1,8]");
    }
    return (int32_t) n;
}

// test-only：冻结 tick 的“短缺增长”，只允许 pressure/free 路径回收。用于在设备上
// 隔离验证 pressure release→restore：没有 tick 增长补回时，mapped 才会净下降/回升。
static bool moe_chunk_paging_test_no_tick_grow() {
    const char * v = std::getenv("LLAMA_MOE_CHUNK_TEST_NO_TICK_GROW");
    return v && *v && *v != '0';
}

// test-only：让后续 N 次池目录发布在映射前失败，用于验证 restore 失败路径
// 不会建立映射、不会改账本，并且下一轮还能重试成功。
static int32_t moe_chunk_paging_test_fail_pool_publish() {
    const char * v = std::getenv("LLAMA_MOE_TEST_FAIL_POOL_PUBLISH");
    if (!v || !*v) return 0;
    return std::max(0, std::atoi(v));
}

// fault injection：下一次 chunk alloc 的显式映射失败（验证回滚/不发布新容量）。
static bool moe_chunk_paging_fail_map() {
    const char * v = std::getenv("LLAMA_MOE_TEST_FAIL_CHUNK_MAP");
    return v && *v && *v != '0';
}

using moe_slab_bind_sparse_fn = bool (*)(ggml_tensor *, ggml_tensor **, int32_t);

// backend proc：sparse slab bind（nullptr peer = 该段 absent / inactive）。
static moe_slab_bind_sparse_fn moe_slab_bind_sparse_proc(ggml_tensor * t) {
    if (!t || !t->buffer) return nullptr;
    auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? (moe_slab_bind_sparse_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_sparse")
               : nullptr;
}

static bool moe_mark_compact_if_needed(ggml_backend_buffer_type_t buft, ggml_tensor * t, bool compact_q3k) {
    if (!compact_q3k) {
        return true;
    }
    if (!buft || !t) {
        return false;
    }
    auto dev = ggml_backend_buft_get_device(buft);
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using mark_fn = bool (*)(ggml_backend_buffer_type_t, ggml_tensor *);
    auto mark = reg ? (mark_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_mark_moe_expert_compact") : nullptr;
    return mark && mark(buft, t);
}

static void moe_unmark_compact(ggml_backend_buffer_type_t buft, ggml_tensor * t) {
    if (!buft || !t) {
        return;
    }
    auto dev = ggml_backend_buft_get_device(buft);
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using unmark_fn = void (*)(ggml_backend_buffer_type_t, ggml_tensor *);
    auto unmark = reg ? (unmark_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_unmark_moe_expert_compact") : nullptr;
    if (unmark) {
        unmark(buft, t);
    }
}

static void moe_unmark_compact_all(ggml_backend_buffer_type_t buft, const std::vector<ggml_tensor *> & tensors) {
    for (ggml_tensor * t : tensors) {
        moe_unmark_compact(buft, t);
    }
}

static size_t moe_packed_slot_bytes(ggml_backend_buffer_type_t buft, const ggml_tensor * src, bool compact_q3k) {
    if (!buft || !src) {
        return 0;
    }
    auto dev = ggml_backend_buft_get_device(buft);
    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return 0;
    }
    if (src->buffer) {
        using slot_size_fn = size_t (*)(const ggml_tensor *);
        if (auto slot_size = (slot_size_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_expert_slot_size")) {
            return slot_size(src);
        }
    }
    using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
    auto pack = (pack_fn) ggml_backend_reg_get_proc_address(reg, compact_q3k ?
        "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert");
    return pack ? pack(nullptr, nullptr, src->type, src->ne[0], src->ne[1]) : 0;
}
} // namespace

#if defined(__linux__)
namespace {

struct k8_io_rec {
    int32_t layer, expert, slot, slot_use, fam, group, local, per;
    uint64_t iov_base, iov_len, tensor_data, buf_base, buf_size;
};
k8_io_rec g_k8_io_ring[32];
std::atomic<uint32_t> g_k8_io_n{0};
std::atomic_flag g_k8_io_lock = ATOMIC_FLAG_INIT;
bool k8_backtrace_enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("LLAMA_MOE_SIGSEGV_BT");
        return value && *value && *value != '0';
    }();
    return enabled;
}

void k8_io_note(int layer, int expert, int slot, int slot_use, int fam, int group, int local, int per,
                const void * iov, size_t len, const ggml_tensor * t) {
    if (!k8_backtrace_enabled()) return;
    while (g_k8_io_lock.test_and_set(std::memory_order_acquire)) {}
    uint32_t i = g_k8_io_n.fetch_add(1, std::memory_order_relaxed) % 32;
    g_k8_io_ring[i] = { layer, expert, slot, slot_use, fam, group, local, per,
        (uint64_t)(uintptr_t) iov, (uint64_t) len, (uint64_t)(uintptr_t)(t ? t->data : nullptr),
        t && t->buffer ? (uint64_t)(uintptr_t) ggml_backend_buffer_get_base(t->buffer) : 0,
        t && t->buffer ? (uint64_t) ggml_backend_buffer_get_size(t->buffer) : 0 };
    g_k8_io_lock.clear(std::memory_order_release);
}
void moe_segv_backtrace(int sig, siginfo_t * si, void *) {
    char buf[2048];
    int n = snprintf(buf, sizeof(buf), "\n[moe-segv] sig=%d addr=%p\n", sig, si ? si->si_addr : nullptr);
    (void) !write(2, buf, (size_t) n);
    ggml_print_backtrace();
    uint32_t cnt = g_k8_io_n.load();
    for (uint32_t k = 0; k < 8 && k < cnt; ++k) {
        const auto & r = g_k8_io_ring[(cnt - 1 - k) % 32];
        n = snprintf(buf, sizeof(buf),
            "[moe-segv-k8] L=%d E=%d slot=%d use=%d fam=%d g=%d loc=%d per=%d iov=0x%llx len=%llu data=0x%llx base=0x%llx size=%llu\n",
            r.layer, r.expert, r.slot, r.slot_use, r.fam, r.group, r.local, r.per,
            (unsigned long long) r.iov_base, (unsigned long long) r.iov_len,
            (unsigned long long) r.tensor_data, (unsigned long long) r.buf_base,
            (unsigned long long) r.buf_size);
        (void) !write(2, buf, (size_t) n);
    }
    _exit(128 + sig);
}
void moe_install_segv_backtrace() {
    static bool installed = false;
    if (installed) return;
    installed = true;
    if (k8_backtrace_enabled()) {
        struct sigaction sa{};
        sa.sa_sigaction = moe_segv_backtrace;
        sa.sa_flags = SA_SIGINFO;
        sigaction(SIGSEGV, &sa, nullptr);
        sigaction(SIGABRT, &sa, nullptr);
    }
}
}

#endif // __linux__

static void reject_inert_slot_manager_env() {
    const auto reject = [](const char * name, const char * value, const char * hint = "") {
        throw std::runtime_error(format(
            "%s=%s is not supported with LLAMA_MOE_SHARED_DECODE=1: shared decode has its own ClassLRU "
            "and does not use the decode window or slot_manager%s", name, value, hint));
    };
    if (const char * v = std::getenv("LLAMA_MOE_EXPERT_READY"); v && *v && std::strcmp(v, "0") != 0) {
        reject("LLAMA_MOE_EXPERT_READY", v);
    }
    if (const char * v = std::getenv("LLAMA_MOE_EVICT"); v && *v && std::strcmp(v, "lru") != 0) {
        bool valid = true;
        try {
            llama_moe::parse_evict_spec(v, "LLAMA_MOE_EVICT");
        } catch (const std::exception &) {
            valid = false;
        }
        reject("LLAMA_MOE_EVICT", v, valid ? "" : " (value must be lru | lfu | lfu<N>)");
    }
    if (const char * v = std::getenv("LLAMA_MOE_EVICT_LAYERS"); v && *v) {
        reject("LLAMA_MOE_EVICT_LAYERS", v, " (per-layer eviction override)");
    }
    if (const char * v = std::getenv("LLAMA_MOE_EXPERT_IO_BUDGET"); v && *v) {
        if (std::strtoul(v, nullptr, 10) > 0) {
            reject("LLAMA_MOE_EXPERT_IO_BUDGET", v);
        }
    }
    if (const char * v = std::getenv("LLAMA_MOE_PF_PROBATION"); v && std::strcmp(v, "1") == 0) {
        reject("LLAMA_MOE_PF_PROBATION", v);
    }
    if (const char * v = std::getenv("LLAMA_MOE_PREFETCH_H1_FRONT"); v && std::strcmp(v, "1") == 0) {
        reject("LLAMA_MOE_PREFETCH_H1_FRONT", v);
    }
}

namespace {
// Parallel pread threads per layer wave.
//
// This path is bandwidth-bound (measured: on-device decode time tracks total bytes
// read, not critical-path bytes), so whether the storage can serve more concurrent
// reads decides whether raising this helps at all. It is a tunable rather than a
// constant so it can be swept on device without a rebuild -- set
// LLAMA_MOE_IO_THREADS. Defaults to 4, the value all earlier measurements used.
constexpr int kMoeSsdIoThreadsDefault = 4;

static int moe_ssd_io_threads() {
    static const int n = []() {
        const char * s = std::getenv("LLAMA_MOE_IO_THREADS");
        const int v = s ? std::atoi(s) : 0;
        return (v > 0 && v <= 64) ? v : kMoeSsdIoThreadsDefault;
    }();
    return n;
}

static bool slot_manager_enabled() {
    const char * value = std::getenv("LLAMA_MOE_EXPERT_READY");
    return value && std::strcmp(value, "1") == 0;
}

static void moe_log(const char * fmt, ...);

using evict_override = std::pair<llama_moe::slot_manager::evict_policy, uint32_t>;

/// 窗口淘汰策略：LLAMA_MOE_EVICT = lru（默认）| lfu | lfu<N>
///   lfu    : 按 (专家访问次数, age) 淘汰，计数不衰减
///   lfu<N> : 每 N 次访问把所有计数减半（老化），N 取 0 等价于不衰减
/// 只影响 slot_manager 的常驻堆排序键；默认 lru 与旧行为逐位一致。
/// 解析本身在 llama-moe-config.h（纯函数，host 单测覆盖非法输入）。
static evict_override parse_evict_spec(const char * v, const char * what) {
    const auto parsed = llama_moe::config::parse_evict_spec(v, what);
    if (!parsed.error.empty()) throw std::runtime_error(parsed.error);
    if (!parsed.warning.empty()) moe_log("%s: %s", what, parsed.warning.c_str());
    const auto policy = parsed.policy == llama_moe::config::evict_policy::lfu
        ? llama_moe::slot_manager::evict_policy::lfu
        : llama_moe::slot_manager::evict_policy::lru;
    return {policy, parsed.decay};
}

static evict_override evict_policy_from_env() {
    return parse_evict_spec(std::getenv("LLAMA_MOE_EVICT"), "LLAMA_MOE_EVICT");
}

/// LLAMA_MOE_EVICT_LAYERS="0:lfu512,1:lfu512,39:lfu"：按 MoE 层序号覆盖全局策略；
/// 未列出的层仍用 LLAMA_MOE_EVICT（默认 lru）。手册：首/末几层偏频率、中间层偏最近性。
/// 非法项仍按旧行为抛错；旧实现静默接受的写法（如非数字层号）现在会打一条告警。
static std::unordered_map<int32_t, evict_override> evict_layers_from_env() {
    std::unordered_map<int32_t, evict_override> out;
    const auto parsed = llama_moe::config::parse_evict_layers(std::getenv("LLAMA_MOE_EVICT_LAYERS"));
    if (!parsed.error.empty()) throw std::runtime_error(parsed.error);
    for (const auto & warning : parsed.warnings) {
        moe_log("LLAMA_MOE_EVICT_LAYERS: %s", warning.c_str());
    }
    for (const auto & kv : parsed.layers) {
        const auto policy = kv.second.policy == llama_moe::config::evict_policy::lfu
            ? llama_moe::slot_manager::evict_policy::lfu
            : llama_moe::slot_manager::evict_policy::lru;
        out[kv.first] = {policy, kv.second.decay};
    }
    return out;
}

static bool pf_probation_enabled() {
    const char * value = std::getenv("LLAMA_MOE_PF_PROBATION");
    if (!value || !*value || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") != 0) throw std::runtime_error("LLAMA_MOE_PF_PROBATION must be 0 or 1");
    return true;
}

// 准入容量必须按**物理宽度**（decode 窗口 + 预取预留）计算，而不是只按 decode 窗口。
//
// 背景：4 行 verify 的最坏专家并集是 rows×top_k（4×8=32），而统一 LRU 的物理宽度是
// `decode_window + prefetch_slots`（W24 时 24+8=32，W80 时 88）。旧代码用
// `layer_width - prefetch_slots` 与 32 比较，W24/W28 被判"装不下"→ 整批落到 bank 路径
// → decode 从 ~15 t/s 掉到 7.8 t/s（同会话 A/B 见 exps/admission-capacity-20261111）。
//
// 本实现：
//   init：按物理宽度夹批宽（resolve_live_union_rows），保证「最坏并集 + pins <= 物理宽度」；
//   运行期：每层按本批**实际并集**复核（live_union_admit）；不够时先建议淘汰 LRU 常驻，
//         仍不够则让投机预读让位（drain）后重判，不会静默读错权重。
//
// `LLAMA_MOE_LIVE_UNION=0` 可退回旧行为（仅用于对照/回退）。
static bool moe_live_union_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_MOE_LIVE_UNION");
        return !(value && *value && std::strcmp(value, "0") == 0);
    }();
    return enabled;
}

static bool h1_front_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_MOE_PREFETCH_H1_FRONT");
        if (!value || !*value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") != 0) throw std::runtime_error("LLAMA_MOE_PREFETCH_H1_FRONT must be 0 or 1");
        return true;
    }();
    return enabled;
}

static bool prefetch_refresh_enabled() {
    const char * value = std::getenv("LLAMA_MOE_PREFETCH_REFRESH");
    if (!value || !*value || std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "1") != 0) throw std::runtime_error("LLAMA_MOE_PREFETCH_REFRESH must be 0 or 1");
    return true;
}

/// LLAMA_MOE_K8_PREMAP —— K8 reclaim 的**显式预映射**探针（默认关闭，严格 opt-in）。
///
/// 只允许 "0"/"1"；未设或空 = 关闭。非法值直接抛错而不是静默当 0，
/// 避免"以为开了 premap 其实没开"的假阴性。
/// 语义：在 init 阶段对每个 K8 独立 backing 调用 restore 路径已验证的
/// `ggml_backend_extended_prepare_buffer`（host 注册 + DSP HAP map），
/// 使首个 K8 批不再包含任何映射动作，并把映射失败变成 in-band 返回码。
/// 只在 `LLAMA_MOE_K8_RECLAIM` 生效时可达（调用点在 init_k8_reclaim 末尾）。
static bool k8_premap_enabled() {
    static const bool enabled = []() {
        const char * value = std::getenv("LLAMA_MOE_K8_PREMAP");
        if (!value || !*value || std::strcmp(value, "0") == 0) return false;
        if (std::strcmp(value, "1") != 0) throw std::runtime_error("LLAMA_MOE_K8_PREMAP must be 0 or 1");
        return true;
    }();
    return enabled;
}

// Parse once, before any candidate IO is submitted. Disabled creates no gate.
static uint32_t expert_io_budget() {
    static const uint32_t value = []() -> uint32_t {
        const char * text = std::getenv("LLAMA_MOE_EXPERT_IO_BUDGET");
        if (!text || !*text) return 0;
        if (*text < '0' || *text > '9') throw std::runtime_error("LLAMA_MOE_EXPERT_IO_BUDGET must be an integer in 0..64");
        char * end = nullptr; errno = 0;
        const unsigned long parsed = std::strtoul(text, &end, 10);
        if (errno || *end || parsed > 64) throw std::runtime_error("LLAMA_MOE_EXPERT_IO_BUDGET must be an integer in 0..64");
        return (uint32_t) parsed;
    }();
    return value;
}

// O_DIRECT：同一个文件、同样 1.5 MiB 随机专家，缓冲读 1.9 GiB/s、O_DIRECT 3.6 GiB/s
// （tools/moe/bench/expert_read_bench.c，见 exps/roofline-saturate-20261105 §4.45）。
// 差 1.87× 的原因是缓冲路径的 readahead 把物理字节放大了 1.88×（phys_read 72192 vs 38400 KiB）。
// 生产路径的 iovec 指向 slot 张量里 gate|up|down 三段，base 不保证 4 KiB 对齐，
// 所以走「对齐 scratch + memcpy」：多一次 1.5 MiB 拷贝，换设备少读 40% 的字节。
// CPU 占用只有 26%（6 核里 1.6 个），这次拷贝是免费的。
static std::atomic<bool> g_o_direct_ok{false};

/// LLAMA_MOE_O_DIRECT 的两种取值：
///   未设 / "0"  → 全程缓冲读（旧行为）
///   "1"         → 全程 O_DIRECT（实测最好，见 exps/roofline §4.48）
///
/// 历史上有过第三档 `:auto`（按阶段切读法：prefill 走 O_DIRECT、decode 走缓冲），
/// 它需要两套 fd 表 + 一个"当前阶段"的全局量，而那个全局量只在 process() 里更新，
/// 预读 worker 从第一个图就开始读 → 行为取决于启动顺序，不可复现。
/// **§3.10 实测 `:auto` 两个阶段都输给全开 O_DIRECT**，所以这一档删掉了：
/// 不是为了修 bug（它语义本身是对的），而是维护成本不值。
/// 老脚本里传 "auto" 会被当成 "1" 并打一次警告。
static int o_direct_mode() {
    static const int m = [] {
        const char * v = std::getenv("LLAMA_MOE_O_DIRECT");
        // 默认**开**：这一步只换读法，不多占一字节内存，且开机先跑一次真实对齐读
        // 探测（probe_o_direct），探不过就整程退回缓冲读。回退用 LLAMA_MOE_O_DIRECT=0。
        if (!v || !*v) {
            return 1;
        }
        if (std::strcmp(v, "0") == 0) {
            return 0;
        }
        if (std::strcmp(v, "auto") == 0) {
            fprintf(stderr, "[moe-ssd] O_DIRECT: \"auto\" 已删除（实测输给全开），按 1 处理\n");
        }
        return 1;
    }();
    return m;
}

static bool moe_o_direct_want() {
    return o_direct_mode() != 0;
}

static bool moe_o_direct() {
    return g_o_direct_ok.load(std::memory_order_relaxed) && o_direct_mode() == 1;
}

static double moe_prefill_pf_budget_mult() {
    static const double mult = []() {
        const char * v = std::getenv("LLAMA_MOE_PREFILL_PF_BUDGET");
        if (!v || !*v) return 1.15;
        if (std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
            std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0) {
            return 0.0;
        }
        char * end = nullptr;
        const double parsed = std::strtod(v, &end);
        if (end == v) return 1.15;
        if (parsed == 0.0) return 0.0;
        return (parsed > 0.0 && parsed <= 8.0) ? parsed : 1.15;
    }();
    return mult;
}


// 跨层流水的 horizon：一次提交几层的 gate 预测。
// 1 = 旧行为（只预测下一层）；默认 2；上限 8 —— 再远用 h_il 近似 h_{il+k} 精度会崩，
// 而且预测本身要读 `layers[il+k].ffn_gate_inp` 的全部权重（d_model × 256，很小）。
static int moe_lookahead_horizon() {
    static const int h = []() {
        const char * v = std::getenv("LLAMA_MOE_LOOKAHEAD_HORIZON");
        // **默认 2**：同一份二进制、只改本 env 的对照里 h2 优于 h1 与 h4
        // （数值与命令见 exps/pipe-in-layer-20261105/README.md §3.33；
        //  这里不复制具体 t/s，避免与文档里的口径漂移）。
        // 注意尾部若干层凑不满 horizon 块（il+k 越界），运行期会按实际块数夹紧并计数。
        const int n = v ? std::atoi(v) : 2;
        return std::max(1, std::min(n, 8));
    }();
    return h;
}


// Keep MoE UFS I/O & prefetch worker threads off heterogeneous prime cores so
// foreground UI / render threads never get preempted by background flash reads.
// Detects prime cores dynamically from sysfs cpuinfo_max_freq and only activates
// when all configured CPUs are readable and >= 4 non-prime cores exist in the
// caller's allowed cpuset (e.g. 6+2 Snapdragon SoCs).
static void moe_configure_io_worker_thread(const char * thread_name) {
#if defined(__linux__)
    if (thread_name && *thread_name) {
        pthread_setname_np(pthread_self(), thread_name);
    }
    const char * pin_env = std::getenv("LLAMA_MOE_PIN_NON_PRIME");
    const bool env_explicitly_off = pin_env && *pin_env &&
        (std::strcmp(pin_env, "0") == 0 || std::strcmp(pin_env, "false") == 0 || std::strcmp(pin_env, "off") == 0);
#if defined(__ANDROID__)
    const bool pin_non_prime = !env_explicitly_off;
#else
    const bool pin_non_prime = pin_env && *pin_env && !env_explicitly_off;
#endif
    if (pin_non_prime) {
        static const struct non_prime_topology {
            cpu_set_t mask;
            int       non_prime_count = 0;
            non_prime_topology() {
                CPU_ZERO(&mask);
                const long conf_cpus = sysconf(_SC_NPROCESSORS_CONF);
                if (conf_cpus < 6 || conf_cpus > 64 || conf_cpus > CPU_SETSIZE) {
                    return;
                }
                long freqs[64] = {0};
                long max_freq = 0;
                int n_cpus = 0;
                for (int c = 0; c < (int) conf_cpus; ++c) {
                    char path[128];
                    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
                    FILE * fp = std::fopen(path, "rb");
                    if (!fp) continue;
                    long f = 0;
                    if (std::fscanf(fp, "%ld", &f) == 1 && f > 0) {
                        freqs[c] = f;
                        if (f > max_freq) max_freq = f;
                        ++n_cpus;
                    }
                    std::fclose(fp);
                }
                if (n_cpus == (int) conf_cpus && max_freq > 0) {
                    for (int c = 0; c < (int) conf_cpus; ++c) {
                        if (freqs[c] > 0 && freqs[c] < max_freq) {
                            CPU_SET(c, &mask);
                            ++non_prime_count;
                        }
                    }
                }
            }
        } topo;
        if (topo.non_prime_count >= 4) {
            cpu_set_t allowed;
            CPU_ZERO(&allowed);
            if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
                cpu_set_t effective;
                CPU_ZERO(&effective);
                CPU_AND(&effective, &topo.mask, &allowed);
                if (CPU_COUNT(&effective) >= 4) {
                    (void) sched_setaffinity(0, sizeof(effective), &effective);
                }
            }
        }
    }
    const char * nice_env = std::getenv("LLAMA_MOE_IO_NICE");
#if defined(__ANDROID__)
    int nice_val = (nice_env && *nice_env) ? std::atoi(nice_env) : 4;
#else
    int nice_val = (nice_env && *nice_env) ? std::atoi(nice_env) : 0;
#endif
    if (nice_val > 0) {
        nice_val = std::min(nice_val, 19);
        (void) setpriority(PRIO_PROCESS, 0, nice_val);
    }
#else
    (void) thread_name;
#endif
}

// Optional persistent helpers avoid pthread creation for every MoE layer.
// Each caller owns a pool; prefetch never competes with main-path jobs here.
class moe_io_pool {
    std::mutex call_mutex, mutex;
    std::condition_variable go, done;
    std::vector<std::thread> threads;
    std::function<void()> job;
    uint64_t generation = 0;
    int active = 0, remaining = 0;
    int max_threads_cap = 0;
    bool quit = false;
    bool unavailable = false;
    bool async_inflight = false;

    void stop() {
        { std::lock_guard<std::mutex> lock(mutex); quit = true; }
        go.notify_all();
        for (auto & thread : threads) if (thread.joinable()) thread.join();
    }
    bool ensure_threads() {
        if (!threads.empty()) return true;
        const int cap = max_threads_cap > 0 ? std::min(max_threads_cap, moe_ssd_io_threads()) : moe_ssd_io_threads();
        try {
            for (int id = 0; id < cap; ++id) {
                threads.emplace_back([this, id]() {
                    moe_configure_io_worker_thread("moe-io");
                    uint64_t seen = 0;
                    std::unique_lock<std::mutex> lock(mutex);
                    for (;;) {
                        go.wait(lock, [&]() { return quit || seen != generation; });
                        if (quit) return;
                        seen = generation;
                        if (id >= active) continue;
                        auto fn = job;
                        lock.unlock();
                        fn();
                        lock.lock();
                        if (--remaining == 0) done.notify_one();
                    }
                });
            }
        } catch (...) { stop(); threads.clear(); unavailable = true; return false; }
        return true;
    }
public:
    explicit moe_io_pool(int cap = 0) : max_threads_cap(cap) {}
    ~moe_io_pool() { stop(); }
    static bool pool_enabled() {
        static const bool on = []() {
            const char * enabled = std::getenv("LLAMA_MOE_IO_POOL");
            if (!enabled || !*enabled) return true;
            if (std::strcmp(enabled, "0") == 0 ||
                std::strcmp(enabled, "off") == 0 || std::strcmp(enabled, "OFF") == 0 ||
                std::strcmp(enabled, "false") == 0 || std::strcmp(enabled, "FALSE") == 0) {
                return false;
            }
            return true;
        }();
        return on;
    }
    bool run(int count, const std::function<void()> & fn) {
        if (!pool_enabled()) return false;
        std::lock_guard<std::mutex> caller(call_mutex);
        if (unavailable || !ensure_threads()) return false;
        const int n = std::min(count, (int) threads.size());
        if (n <= 0) return false;
        std::unique_lock<std::mutex> lock(mutex);
        active = remaining = n;
        job = fn;
        ++generation;
        go.notify_all();
        done.wait(lock, [&]() { return remaining == 0; });
        job = nullptr;
        return true;
    }
    // Non-blocking launch paired with wait() — single caller only (holds call_mutex until wait()).
    bool start(int count, const std::function<void()> & fn) {
        if (!pool_enabled()) return false;
        call_mutex.lock();
        if (unavailable || !ensure_threads()) {
            call_mutex.unlock();
            return false;
        }
        const int n = std::min(count, (int) threads.size());
        if (n <= 0) {
            call_mutex.unlock();
            return false;
        }
        {
            std::unique_lock<std::mutex> lock(mutex);
            active = remaining = n;
            job = fn;
            ++generation;
            async_inflight = true;
        }
        go.notify_all();
        return true;
    }
    void wait() {
        {
            std::unique_lock<std::mutex> lock(mutex);
            done.wait(lock, [&]() { return remaining == 0; });
            job = nullptr;
            async_inflight = false;
        }
        call_mutex.unlock();
    }
};

// slot_to_expert 的哨兵值。
//   kSlotFree    -1：空位，可分配
//   kSlotPending -2：已被预读 worker **认领**、内容尚未写完。主路径必须跳过它
//                    （既不能覆盖，也不能当成有效缓存条目）。
constexpr int32_t kSlotFree    = -1;
constexpr int32_t kSlotPending = -2;

// One I/O wave per layer. A layer's unique set never exceeds n_slots (<= 256), so this is
// always a single wave: the wave loop only adds a join + thread respawn per boundary, and
// the disk idles across it. Measured 2026-09-12 (paired A/B, 8/8 reps positive): 13 waves ->
// 1 wave is worth +3.65% prefill (261.9 -> 271.2 t/s), at zero memory cost.
// Kept as a named constant (rather than deleting the loop) so the cap stays explicit.
constexpr int kMoeSsdIoChunk = 256;

static bool moe_timing_enabled() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_MOE_TIMING");
        return v && *v && *v != '0';
    }();
    return on;
}

static int64_t now_ns() {
#ifndef _WIN32
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t) ts.tv_sec * 1000000000LL + ts.tv_nsec;
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}


// Xcode 能抓住 stderr（和 [MBMtmd] 一样）。llama-cli 的 callback 会吞掉纯 LLAMA_LOG_INFO。
static void moe_log(const char * fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[moe-ssd] %s\n", buf);
    fflush(stderr);
    LLAMA_LOG_INFO("[moe-ssd] %s\n", buf);
}

// ── Q4 I/O 计时诊断（默认关闭）──────────────────────────────────────────────
// 打开方式：
//   Android: adb shell setprop debug.mobiinfer.q4_io_timing 1（在启动 App 前）
//   host:    LLAMA_Q4_IO_TIMING=1
// 关闭时不打新日志、不做全局 atomic 累加；两条原始读循环的行为不变。
static bool q4_io_timing_enabled() {
    static const bool enabled = [] {
#if defined(__ANDROID__)
        char value[PROP_VALUE_MAX] = {0};
        __system_property_get("debug.mobiinfer.q4_io_timing", value);
        if (value[0]) {
            return value[0] != '0';
        }
#endif
        const char * v = std::getenv("LLAMA_Q4_IO_TIMING");
        return v && *v && *v != '0';
    }();
    return enabled;
}

// 日志行里的 APK 指纹。设备脚本在安装后把实际 APK 的 SHA-256 写进
// debug.mobiinfer.apk_sha；host 上可用 Q4_IO_APK_SHA。未设置时如实打 unset，
// 不把“源码 commit”冒充成 APK SHA。
static const char * q4_io_apk_sha() {
#if defined(__ANDROID__)
    static char value[PROP_VALUE_MAX] = {0};
    static std::once_flag once;
    std::call_once(once, [] {
        __system_property_get("debug.mobiinfer.apk_sha", value);
        if (!value[0]) {
            std::snprintf(value, sizeof(value), "unset");
        }
    });
    return value;
#else
    const char * v = std::getenv("Q4_IO_APK_SHA");
    return (v && *v) ? v : "unset";
#endif
}

struct q4_self_io {
    bool ok = false;
    uint64_t rchar = 0;
    uint64_t read_bytes = 0;
    uint64_t syscr = 0;
};

static q4_self_io q4_read_self_io() {
    q4_self_io out;
#if defined(__linux__)
    FILE * f = std::fopen("/proc/self/io", "r");
    if (!f) {
        return out;
    }
    char key[32];
    unsigned long long value = 0;
    while (std::fscanf(f, "%31s %llu", key, &value) == 2) {
        if (std::strcmp(key, "rchar:") == 0) out.rchar = (uint64_t) value;
        else if (std::strcmp(key, "read_bytes:") == 0) out.read_bytes = (uint64_t) value;
        else if (std::strcmp(key, "syscr:") == 0) out.syscr = (uint64_t) value;
    }
    std::fclose(f);
    out.ok = true;
#endif
    return out;
}

// K8-PREMAP 专用日志：**单写 stderr**（只 fprintf + fflush，不调 LLAMA_LOG_INFO）。
// moe_log 在默认 log callback 下同一行会在 stderr 出现两次（E1 artifacts 里
// `K8-RECLAIM init` 40 层 = 80 行）；设备 runner（dsh-w80-premap-run.sh）按
// "K8-PREMAP begin 恰好 1 次 / 每个 backing 恰好 1 条 result=1" 解析，双写会被
// 判成 begin=2、dups=320。与 moe_profile_log 同样的单写策略。
LLAMA_ATTRIBUTE_FORMAT(1, 2)
static void k8_premap_log(const char * fmt, ...) {
    char buf[768];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[moe-ssd] %s\n", buf);
    fflush(stderr);
}

// ── P0 观测：resize 分阶段计时与内存账本（默认关闭）──────────────────────
//
// 只读诊断，opt-in（LLAMA_MOE_RESIZE_PROFILE=1）。关闭时不取时间戳、不打印新日志，
// 保证对照臂与 5de3352a5 的 stderr 逐行一致；打开后每次 resize/初始化打一行 JSONL。
// 单独用 moe_profile_log 而不是 moe_log：后者会同时走 LLAMA_LOG_INFO，导致每行在
// stderr 出现两次，机器解析容易重复计数。
static bool moe_resize_profile() {
    const char * v = std::getenv("LLAMA_MOE_RESIZE_PROFILE");
    return v && *v && *v != '0';
}

static void moe_profile_log(const char * fmt, ...) {
    char buf[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    fprintf(stderr, "[moe-p0] %s\n", buf);
    fflush(stderr);
}

// 进程打开的 fd 数（P1a：逐 resize 泄漏观测）。失败返回 -1。
static int moe_count_fds() {
#ifndef _WIN32
    DIR * d = opendir("/proc/self/fd");
    if (!d) {
        return -1;
    }
    int n = 0;
    while (readdir(d)) {
        ++n;
    }
    closedir(d);
    // opendir("/proc/self/fd") 的目录 fd 自身 + "."/".." 共 3 项，不属于进程资源。
    return n >= 3 ? n - 3 : n;
#else
    return -1;
#endif
}

// 读 /proc 里的单个数值；失败返回 -1。只在 profile 打开的冷路径调用。
static long moe_read_proc_value(const char * path, const char * key) {
    FILE * f = fopen(path, "r");
    if (!f) {
        return -1;
    }
    char line[256];
    long v = -1;
    const size_t klen = strlen(key);
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, key, klen) != 0) {
            continue;
        }
        char * p = strchr(line, ':');
        if (!p) {
            continue;
        }
        v = strtol(p + 1, nullptr, 10);
        break;
    }
    fclose(f);
    return v;
}

// 压力控制器的时钟（微秒）。LLAMA_MOE_TEST_CLOCK_MS=<ms> 覆盖为固定值，只用于
// 主机/设备上的冷却测试（注入"0 和 1 ms 都在冷却内、2 ms 冷却刚过"这类序列）。
static int64_t pressure_now_us() {
    const char * v = std::getenv("LLAMA_MOE_TEST_CLOCK_MS");
    if (v && *v) {
        char * end = nullptr;
        const long long ms = std::strtoll(v, &end, 10);
        if (end && !*end) return ms * 1000;
    }
    return now_ns() / 1000;
}

// MemAvailable（KB）。LLAMA_MOE_TEST_MEMAVAIL_KB 覆盖 /proc 读数（压力测试）。
static long pressure_read_avail_kb() {
    const char * v = std::getenv("LLAMA_MOE_TEST_MEMAVAIL_KB");
    if (v && *v) {
        char * end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end && !*end) return n;
    }
    return moe_read_proc_value("/proc/meminfo", "MemAvailable");
}

struct moe_handoff_context {
    uint64_t job_id;
    uint64_t epoch;
    int32_t layer;
    int32_t rows;
    const char * source;
    uint64_t generation = 0;
    const char * domain = "unknown";
    uint64_t binding = 0;
    uint64_t io_id = 0; // diagnostic identity; independent of request generations
};

struct moe_handoff_detail {
    const char * reason = "none";
    int32_t related_expert = -1, related_slot = -1;
    uint64_t related_generation = 0;
    int32_t scanned = 0, capacity_slots = 0, free_slots = 0, loading_slots = 0;
    int32_t protected_slots = 0, pinned_slots = 0, eligible_slots = 0;
    uint64_t file_offset = 0, requested_pages = 0;
    int64_t resident_pages = -1, probe_begin_ns = 0, probe_end_ns = 0;
    int32_t probe_errno = 0;
    uint64_t admit_seq = 0;
    const char * admit_class = "none";
    uint32_t admit_active = 0, admit_waiters = 0, admit_capacity = 0;
};

static moe_handoff_context handoff_request(moe_handoff_context context, llama_moe::slot_manager::ticket ticket) {
    context.generation = ticket.generation;
    context.binding = ticket.binding;
    return context;
}

// Diagnostic only: each caller owns its buffer. Producers reserve distinct POD
// entries; the caller flushes only after its prefetch worker has been joined.
class moe_handoff_trace {
    struct event {
        int64_t ns;
        uint64_t tid;
        const char * name;
        moe_handoff_context context;
        moe_handoff_context active;
        int32_t expert;
        int32_t slot;
        int32_t result;
        uint64_t bytes;
        moe_handoff_detail detail;
    };
    static constexpr uint64_t default_capacity = 262144;
    uint64_t capacity = default_capacity;
    std::unique_ptr<event[]> events;
    std::atomic<uint64_t> next{0}, next_io{0};
    std::atomic<uint64_t> lost{0};
    FILE * file = nullptr;
    std::string path;

public:
    moe_handoff_trace() {
        const char * value = std::getenv("LLAMA_MOE_HANDOFF_TRACE");
        if (!value || !*value) return;
        if (const char * count = std::getenv("LLAMA_MOE_HANDOFF_TRACE_CAPACITY")) {
            char * end = nullptr;
            const unsigned long long requested = std::strtoull(count, &end, 10);
            if (*count && end && !*end && requested >= 1024 && requested <= 1048576) capacity = requested;
            else moe_log("handoff-trace: invalid capacity %s; using %llu", count, (unsigned long long) capacity);
        }
        path = value;
        file = std::fopen(path.c_str(), "wx");
        if (!file && errno == EEXIST) {
            // Multiple MoE callers must never share a live buffer or overwrite
            // each other's trace. Keep the requested path for the first caller.
            path += "." + std::to_string((uintptr_t) this) + ".jsonl";
            file = std::fopen(path.c_str(), "wx");
        }
        if (!file) {
            moe_log("handoff-trace: cannot create %s: %s", path.c_str(), std::strerror(errno));
            return;
        }
        events.reset(new (std::nothrow) event[capacity]);
        if (!events) {
            moe_log("handoff-trace: allocation failed for %s", path.c_str());
            std::fclose(file);
            file = nullptr;
            return;
        }
        moe_log("handoff-trace: path=%s capacity=%llu", path.c_str(), (unsigned long long) capacity);
    }

    ~moe_handoff_trace() {
        if (file) std::fclose(file);
    }

    bool enabled() const { return events != nullptr; }
    uint64_t new_io_id() { return events ? next_io.fetch_add(1, std::memory_order_relaxed) + 1 : 0; }

    void emit(const char * name, moe_handoff_context context, int32_t expert = -1,
              int32_t slot = -1, int32_t result = 0, uint64_t bytes = 0,
              moe_handoff_context active = {0, 0, -1, 0, "none"}, moe_handoff_detail detail = {}) {
        if (!events) return;
        const uint64_t index = next.fetch_add(1, std::memory_order_relaxed);
        if (index >= capacity) {
            lost.fetch_add(1, std::memory_order_relaxed);
            return;
        }
#if defined(__linux__)
        static thread_local const uint64_t tid = (uint64_t) syscall(SYS_gettid);
#else
        static thread_local const uint64_t tid = (uint64_t) std::hash<std::thread::id>{}(std::this_thread::get_id());
#endif
        events[index] = {now_ns(), tid, name, context, active, expert, slot, result, bytes, detail};
    }

    // No producer may still be running when this is called.
    void flush() {
        if (!file) return;
        const uint64_t attempted = next.load(std::memory_order_relaxed);
        const uint64_t written = std::min(attempted, capacity);
        std::fprintf(file, "{\"schema\":\"llama.moe.handoff.v2\",\"clock\":\"CLOCK_MONOTONIC\","
                          "\"unit\":\"ns\",\"capacity\":%llu,\"entry_bytes\":%llu,\"buffer_bytes\":%llu,"
                          "\"attempted\":%llu,\"written\":%llu,\"lost\":%llu}\n",
                     (unsigned long long) capacity, (unsigned long long) sizeof(event),
                     (unsigned long long) (capacity * sizeof(event)), (unsigned long long) attempted,
                     (unsigned long long) written, (unsigned long long) lost.load(std::memory_order_relaxed));
        for (uint64_t i = 0; i < written; ++i) {
            const auto & e = events[i];
            std::fprintf(file, "{\"index\":%llu,\"ns\":%lld,\"tid\":%llu,\"event\":\"%s\","
                              "\"source\":\"%s\",\"job_id\":%llu,\"epoch\":%llu,\"layer\":%d,\"rows\":%d,"
                              "\"expert\":%d,\"slot\":%d,\"result\":%d,\"bytes\":%llu,"
                              "\"active_job_id\":%llu,\"active_epoch\":%llu,\"active_layer\":%d,\"active_rows\":%d,"
                              "\"generation\":%llu,\"domain\":\"%s\",\"binding_generation\":%llu,\"io_id\":%llu,\"reason\":\"%s\","
                              "\"related_expert\":%d,\"related_slot\":%d,\"related_generation\":%llu,"
                              "\"scanned\":%d,\"capacity_slots\":%d,\"free_slots\":%d,\"loading_slots\":%d,"
                              "\"protected_slots\":%d,\"pinned_slots\":%d,\"eligible_slots\":%d,"
                              "\"file_offset\":%llu,\"requested_pages\":%llu,\"resident_pages\":%lld,"
                              "\"probe_begin_ns\":%lld,\"probe_end_ns\":%lld,\"probe_errno\":%d,"
                              "\"admit_seq\":%llu,\"admit_class\":\"%s\",\"admit_active\":%u,"
                              "\"admit_waiters\":%u,\"admit_capacity\":%u",
                         (unsigned long long) i, (long long) e.ns, (unsigned long long) e.tid, e.name,
                         e.context.source, (unsigned long long) e.context.job_id,
                         (unsigned long long) e.context.epoch, e.context.layer, e.context.rows, e.expert, e.slot, e.result,
                         (unsigned long long) e.bytes, (unsigned long long) e.active.job_id,
                         (unsigned long long) e.active.epoch, e.active.layer, e.active.rows,
                         (unsigned long long) e.context.generation, e.context.domain, (unsigned long long) e.context.binding, (unsigned long long) e.context.io_id, e.detail.reason,
                         e.detail.related_expert, e.detail.related_slot, (unsigned long long) e.detail.related_generation,
                         e.detail.scanned, e.detail.capacity_slots, e.detail.free_slots, e.detail.loading_slots,
                         e.detail.protected_slots, e.detail.pinned_slots, e.detail.eligible_slots,
                         (unsigned long long) e.detail.file_offset, (unsigned long long) e.detail.requested_pages,
                         (long long) e.detail.resident_pages, (long long) e.detail.probe_begin_ns,
                         (long long) e.detail.probe_end_ns, e.detail.probe_errno,
                         (unsigned long long) e.detail.admit_seq, e.detail.admit_class, e.detail.admit_active,
                         e.detail.admit_waiters, e.detail.admit_capacity);
            // New v1 bubble events add named timing fields. Existing event names
            // keep their exact JSON shape; only new events get the suffix below.
            if (std::strcmp(e.name, "MAP_END") == 0) {
                std::fprintf(file, ",\"map_ns\":%llu}\n", (unsigned long long) e.bytes);
            } else if (std::strcmp(e.name, "ARM_BEGIN") == 0) {
                std::fprintf(file, ",\"layer_next\":%d}\n", e.context.layer);
            } else if (std::strcmp(e.name, "ARM_END") == 0) {
                std::fprintf(file, ",\"arm_ns\":%llu,\"decision\":\"%s\"}\n",
                             (unsigned long long) e.bytes, e.detail.reason);
            } else if (std::strcmp(e.name, "QUEUE_ENQUEUE") == 0) {
                std::fprintf(file, ",\"queue_depth\":%d}\n", e.result);
            } else if (std::strcmp(e.name, "WORKER_WAKE") == 0) {
                std::fprintf(file, ",\"wait_ns\":%llu,\"queue_depth\":%d}\n",
                             (unsigned long long) e.bytes, e.result);
            } else {
                std::fprintf(file, "}\n");
            }
        }
        const bool failed = std::ferror(file) != 0;
        const int close_result = std::fclose(file);
        file = nullptr;
        moe_log("handoff-trace: complete path=%s events=%llu lost=%llu write_error=%d",
                path.c_str(), (unsigned long long) written,
                (unsigned long long) lost.load(std::memory_order_relaxed), (int) (failed || close_result != 0));
    }
};

struct moe_handoff_thread_context {
    moe_handoff_trace * trace;
    moe_handoff_context context;
    int32_t expert;
    int32_t slot;
};
static thread_local moe_handoff_thread_context handoff_thread = {nullptr, {0, 0, -1, 0, "other"}, -1, -1};

struct moe_handoff_scope {
    moe_handoff_thread_context previous;
    moe_handoff_scope(moe_handoff_trace * trace, moe_handoff_context context, int32_t expert = -1, int32_t slot = -1) :
        previous(handoff_thread) {
        handoff_thread = {trace, context, expert, slot};
    }
    ~moe_handoff_scope() { handoff_thread = previous; }
};

struct moe_handoff_span {
    moe_handoff_trace & trace;
    const char * end;
    moe_handoff_context context;
    int32_t expert;
    int32_t slot;
    uint64_t bytes;
    int32_t result = -1;
    moe_handoff_span(moe_handoff_trace & trace, const char * begin, const char * end,
                     moe_handoff_context context, int32_t expert = -1, int32_t slot = -1, uint64_t bytes = 0) :
        trace(trace), end(end), context(context), expert(expert), slot(slot), bytes(bytes) {
        trace.emit(begin, context, expert, slot, 0, bytes);
    }
    ~moe_handoff_span() { trace.emit(end, context, expert, slot, result, bytes); }
    void complete() { result = 0; }
};

// Arm/map spans are diagnostic-only. The constructor checks enabled() before
// touching the clock, so a run without LLAMA_MOE_HANDOFF_TRACE pays one pointer
// check and one predictable branch per arm / MAP_CUSTOM callback.
struct moe_handoff_arm_span {
    moe_handoff_trace * trace = nullptr;
    moe_handoff_context context;
    int64_t begin_ns = 0;
    const char * decision = "skip";
    moe_handoff_arm_span(moe_handoff_trace * candidate, moe_handoff_context context) :
        trace(candidate && candidate->enabled() ? candidate : nullptr), context(context) {
        if (trace) {
            begin_ns = now_ns();
            trace->emit("ARM_BEGIN", context);
        }
    }
    ~moe_handoff_arm_span() {
        if (!trace) return;
        moe_handoff_detail detail;
        detail.reason = decision;
        trace->emit("ARM_END", context, -1, -1, 0, (uint64_t) (now_ns() - begin_ns), {}, detail);
    }
    void accept() { decision = "accept"; }
};

struct moe_handoff_map_span {
    moe_handoff_trace * trace = nullptr;
    moe_handoff_context context;
    int64_t begin_ns = 0;
    moe_handoff_map_span(moe_handoff_trace * candidate, moe_handoff_context context, int64_t begin) :
        trace(candidate && candidate->enabled() ? candidate : nullptr), context(context), begin_ns(begin) {
        if (trace) trace->emit("MAP_BEGIN", context);
    }
    ~moe_handoff_map_span() { if (trace) finish(now_ns()); }
    void finish(int64_t end_ns) {
        if (!trace) return;
        trace->emit("MAP_END", context, -1, -1, 0, (uint64_t) (end_ns - begin_ns));
        trace = nullptr;
    }
};

// Track each held segment separately. IO and condition-variable waits happen
// after release(), so they are never reported as time holding the layer mutex.
struct moe_handoff_lock_scope {
    moe_handoff_trace & trace;
    std::unique_lock<std::mutex> & guard;
    moe_handoff_context context;
    bool success = false;
    moe_handoff_lock_scope(moe_handoff_trace & trace, std::unique_lock<std::mutex> & guard,
                           moe_handoff_context context) : trace(trace), guard(guard), context(context) {
        trace.emit("PROCESS_LOCKED", context);
    }
    ~moe_handoff_lock_scope() {
        if (guard.owns_lock()) trace.emit("PROCESS_LOCK_RELEASING", context, -1, -1, success ? 0 : -1);
    }
    void release() {
        trace.emit("PROCESS_LOCK_RELEASING", context);
        guard.unlock();
    }
    void acquire() {
        if (guard.owns_lock()) return;
        trace.emit("PROCESS_LOCK_WAIT", context);
        guard.lock();
        trace.emit("PROCESS_LOCKED", context);
    }
    void complete() { success = true; }
};


/// O_DIRECT 能不能用，用一次真实的对齐读来判定（不是靠猜）。
/// 判不过就整程退回缓冲读 —— 半路 EINVAL 会让 worker 抛异常，宁可保守。
static bool probe_o_direct(const std::string & path) {
#ifdef O_DIRECT
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
    if (fd < 0) {
        moe_log("O_DIRECT: off（open %s 失败: %s）", path.c_str(), std::strerror(errno));
        return false;
    }
    void * buf = nullptr;
    if (posix_memalign(&buf, 4096, 4096) != 0) {
        close(fd);
        return false;
    }
    const ssize_t n = pread(fd, buf, 4096, 0);
    const int saved = errno;
    free(buf);
    close(fd);
    if (n != 4096) {
        moe_log("O_DIRECT: off（4 KiB 对齐探测 rc=%zd errno=%s）",
                n, n < 0 ? std::strerror(saved) : "short");
        return false;
    }
    moe_log("O_DIRECT: on（对齐探测通过；读进 4 KiB 对齐 scratch 再 memcpy 到 slot）");
    return true;
#else
    GGML_UNUSED(path);
    moe_log("O_DIRECT: off（平台没有 O_DIRECT）");
    return false;
#endif
}

static bool park_window_enabled() {
    const char * e = std::getenv("LLAMA_MOE_PARK_WINDOW");
    if (!e || !*e) {
        return true;
    }
    return e[0] != '0';
}

using metal_buf_fn = bool (*)(ggml_backend_buffer_t);

static metal_buf_fn lookup_metal_buf_fn(ggml_backend_buffer_t buf, const char * name) {
    if (!buf) {
        return nullptr;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    if (!buft) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return nullptr;
    }
    return (metal_buf_fn) ggml_backend_reg_get_proc_address(reg, name);
}

// ── B fixed-VA（task-23）runtime 侧 helper ──────────────────────────────────
// runtime 只通过 backend test-only proc 操作固定 VA（env-gated，默认不调用）。
using fixedva_reserve_fn   = bool (*)(ggml_backend_buffer_t, uint64_t, uint64_t *);
using fixedva_unreserve_fn = bool (*)(ggml_backend_buffer_t, uint64_t, uint64_t);
using fixedva_set_fn       = bool (*)(ggml_backend_buffer_t, uint64_t);
using fixedva_premap_fn    = bool (*)(ggml_backend_buffer_t);
using fixedva_hapmap_fn    = bool (*)(ggml_backend_buffer_t);
using fixedva_mapsize_fn   = uint64_t (*)(ggml_backend_buffer_t);
/// task-44: 撤销 fixed VA 的 DSP HAP 映射 + host fastrpc_munmap，**保留 reservation**。
/// 必须在释放 fixed arena（buffer free / window_arenas[g].reset()）之前调用，
/// 否则 reserved VA 上残留旧 HAP 映射，restore 用新 fd remap 同一 VA 会
/// fastrpc_mmap err 0x1a（task-32 B8+3GiB / B24 复现）。
using fixedva_unmap_fn     = bool (*)(ggml_backend_buffer_t, uint64_t, uint64_t);
/// task-44/task-48: 普通（unfixed）extended buffer 的 DSP HAP unmap + host best-effort。
/// 空指针 = 旧 backend，保持原行为（仅 sbuf->unmap()）。
using extended_unmap_fn    = bool (*)(ggml_backend_buffer_t);

struct fixedva_procs {
    fixedva_reserve_fn   reserve   = nullptr;
    fixedva_unreserve_fn unreserve = nullptr;
    fixedva_set_fn       set       = nullptr;
    fixedva_premap_fn    premap    = nullptr;
    fixedva_hapmap_fn    hapmap    = nullptr;
    fixedva_mapsize_fn   map_size  = nullptr;
    fixedva_unmap_fn     unmap     = nullptr;
    extended_unmap_fn    ext_unmap = nullptr;
    fixedva_premap_fn    ext_prepare = nullptr;
};

static fixedva_procs lookup_fixedva_procs(ggml_backend_buffer_t buf) {
    fixedva_procs p;
    if (!buf) return p;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) return p;
    p.reserve   = (fixedva_reserve_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_reserve_buffer");
    p.unreserve = (fixedva_unreserve_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_unreserve_buffer");
    p.set       = (fixedva_set_fn)       ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_set_buffer");
    p.premap    = (fixedva_premap_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_premap_buffer");
    p.hapmap    = (fixedva_hapmap_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_hap_map_buffer");
    p.map_size  = (fixedva_mapsize_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_map_size");
    p.unmap     = (fixedva_unmap_fn)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_fixedva_unmap_buffer");
    p.ext_unmap = (extended_unmap_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_unmap_buffer");
    p.ext_prepare = (fixedva_premap_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_extended_prepare_buffer");
    return p;
}

/// LLAMA_MOE_FIXEDVA_LAYERS：unset/空/`0` = 关闭；整数 N = 前 N 层（0..N-1）；
/// 也支持 "a,b" 或 "a-b" 列表。默认 0，环境不设置时完全无行为变化。
static std::set<int32_t> read_fixedva_layers_env() {
    std::set<int32_t> out;
    const char * e = std::getenv("LLAMA_MOE_FIXEDVA_LAYERS");
    if (!e || !*e) return out;
    std::string s(e);
    if (s == "0") return out;
    const bool list = s.find(',') != std::string::npos || s.find('-') != std::string::npos;
    if (!list) {
        const int n = std::atoi(s.c_str());
        for (int i = 0; i < n; ++i) out.insert(i);
        return out;
    }
    size_t pos = 0;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string tok = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (!tok.empty()) {
            const size_t dash = tok.find('-');
            if (dash != std::string::npos && dash > 0 && dash + 1 < tok.size()) {
                const int a = std::atoi(tok.substr(0, dash).c_str());
                const int b = std::atoi(tok.substr(dash + 1).c_str());
                for (int i = std::min(a, b); i <= std::max(a, b); ++i) out.insert(i);
            } else {
                out.insert(std::atoi(tok.c_str()));
            }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}
} // namespace

// Next-layer router × current hidden (attn_post_norm). Decode only. LLAMA_MOE_LOOKAHEAD_PREFETCH=1.
// Predicted ids are preadv'd into a ping-pong tail of the shared bank after install, overlapping
// the current layer's GPU work. Hits remap for free; misses still install on the critical path.
struct lookahead_expert_prefetch {
    static constexpr int32_t kMaxDepth = llama_moe_slot_runtime::max_prefetch_depth;
    enum class read_result { skipped, published, discarded };
    struct layer_timing {
        uint64_t epoch = 0;
        int64_t arm_ns = 0;
        int64_t overlap_ns = 0;
        uint64_t overlap_n = 0;
        uint64_t late_n = 0;
        int64_t read_wall_ns = 0;
        uint64_t reads = 0;
        uint64_t jobs = 0;
    };
    bool timing_enabled = false;
    bool trace_enabled = false;
    std::vector<layer_timing> timings; // protected by mtx until worker is joined

    struct hit {
        int32_t expert;
        int32_t slot;
    };

    bool enabled = false;
    int32_t depth = 8;
    /// 真正**读盘**的专家数；0 = 只算预测、不读盘（把预测用来指导淘汰）。
    /// 由 LLAMA_MOE_PREFETCH_READ 控制，默认 = depth（旧行为）。
    int32_t read_n = 0;
    int32_t n_slots = 0;
    int32_t n_expert = 0;
    int32_t last_moe_layer = -1;

    int32_t slot_floor() const { return n_slots - 2 * depth; }
    int32_t bank_base(int k) const { return slot_floor() + depth * (k & 1); }

    /// 一个待读的专家。**跨层流水的最小调度单位**。
    /// 老实现是「一层一个 job，job 之间互斥」：上一个 job 没跑完时 arm() 直接丢掉
    /// （`n_arm_skipped++`），端到端实测丢掉了 83% 的 arm 机会 —— 被丢掉的那一层只能让
    /// 主路径同步读，IO 全暴露在关键路径上（§4.46 的 75% late_jobs 就是这么来的）。
    /// 现在拆成「每专家一个 task」进 FIFO，由一组常驻线程并行消费：
    ///   - 顺序天然是层号升序（先要的层先读），所以提前 K 层提交的预测会真的排在前面；
    ///   - 并发度 = io_threads 个常驻线程，不再每个 job 现开线程（省 30–50 µs × 任务数）；
    ///   - 只有队列满（默认 4 个 job 的等价深度）才丢，丢了也计数。
    struct task {
        int32_t  layer  = -1;
        int32_t  slot   = -1;    // 乒乓区里的格号（to_window=false 时用）
        /// **读进去要写到哪**：true = 目标层自己的窗口（由窗口 LRU 认领），false = 乒乓区 slot。
        /// 这个语义在 arm() 时**一次性固化**，worker 不再读 lookahead 的全局标志 ——
        /// 全局量在 arm 与真正读盘之间有可能被改（set_depth / resolve_decode_window），
        /// 一旦翻转，乒乓格号就会被当成窗口内偏移写进别的专家的位置（静默读错专家）。
        bool     to_window = true;
        int32_t  expert = -1;
        uint64_t job    = 0;
        int64_t  arm_ns = 0;
        uint64_t epoch = 0;
        int32_t rows = 0;
        llama_moe::slot_manager::ticket request;
    };
    struct job_meta {
        uint64_t id        = 0;
        int32_t  layer     = -1;
        int32_t  n         = 0;
        int32_t  remaining = 0;
        bool     to_window = true;   // 与 task 同语义，只用于 trace/日志
        int64_t  arm_ns    = 0;
        int32_t  expert[kMaxDepth] = {};
        uint64_t epoch = 0;
        int32_t rows = 0;
    };

    std::mutex              mtx;
    std::condition_variable cv_go;     // 兼容旧名字（worker 唤醒）
    std::condition_variable cv_done;   // job/队列全部完成
    bool                    quit = false;
    std::deque<task>        queue;
    std::map<uint64_t, job_meta> jobs;
    uint64_t                next_job    = 1;
    int32_t                 pending_jobs = 0;   // 已入队、未完成的 job 数（队列深度按它算）
    int32_t                 queue_cap    = 4;   // 队列里最多同时存在几个 job
    int32_t                 n_worker     = 8;   // 常驻读线程数（默认 = io_threads）
    std::vector<std::thread> workers;

    int32_t arm_layer = -1;
    int32_t arm_bank = -1;
    int32_t arm_n = 0;
    int32_t arm_expert[kMaxDepth] = {};

    /// 读一个专家。(layer, expert, slot, to_window)：to_window=true 表示写进目标层窗口，
    /// 此时 slot 无意义；false 表示写进乒乓区里的 slot 格。
    std::function<read_result(int, int, int, bool, llama_moe::slot_manager::ticket)> read_fn;
    /// R4a：一次读**同一层同一 epoch** 的一整批专家。只有 merge_prefetch_mode()!=0
    /// 时 worker 才会把 queue 里同层同 epoch 的 task 收成一批交给它；mode=0 时
    /// 永远走上面的 read_fn（逐专家，读顺序也不变）。
    std::function<std::vector<read_result>(const std::vector<task> &)> read_batch_fn;
    std::function<llama_moe::slot_manager::result(int, int, uint64_t, uint64_t, int)> enqueue_fn;
    std::function<std::mutex *(int)> layer_mutex_fn;
    std::function<llama_moe::slot_manager::result(int, int, uint64_t, uint64_t, int)> enqueue_unlocked_fn;
    std::function<bool(int, llama_moe::slot_manager::ticket)> cancel_fn;
    std::vector<uint8_t> arm_seen;
    moe_handoff_trace * handoff = nullptr;
    /// 是否让预读写进窗口。**只在 init 的 resolve_decode_window() 里确定**；
    /// 传给 worker 的是 arm 时固化的 task::to_window，而不是这个字段。
    bool window_mode = false;
    bool refresh = false;
    llama_moe::prefetch_schedule refresh_schedule;
    uint64_t refresh_plans = 0, refresh_near_updates = 0;
    uint64_t refresh_far_created = 0, refresh_near_created = 0;
    uint64_t refresh_cancelled = 0, refresh_expired = 0, refresh_reprioritized = 0;
    std::atomic<uint64_t> n_hits{0};
    std::atomic<uint64_t> n_armed{0};
    // 诊断：预读到底有没有在工作。见 arm()/take()。
    std::atomic<uint64_t> n_arm_skipped{0};   // 因上一个 job 未完成而放弃的次数
    std::atomic<uint64_t> n_waits{0};         // take() 里真的阻塞等待的次数
    std::atomic<int64_t>  n_wait_ns{0};       // 阻塞等待的总时长
    std::atomic<uint64_t> n_pred_read{0};     // worker 实际读进去的专家数
    std::atomic<uint64_t> n_pred_published{0};// 预读发布进窗口（真正变成缓存条目）的次数
    std::atomic<uint64_t> n_pred_discarded{0};
    std::atomic<uint64_t> n_pred_skipped{0};
    std::atomic<uint64_t> n_pred_errors{0};
    std::atomic<uint64_t> n_predict_only{0};  // 只预测不读盘的次数（轻量组合模式）
    std::atomic<uint64_t> n_evict_saved{0};   // 因「预测会用」而被跳过的淘汰次数
    std::atomic<uint64_t> n_evict_forced{0};  // pass0 找不到非预测候选、被迫进入 pass1 的次数
    std::atomic<uint64_t> n_pred_cached{0};   // arm 时因「目标层已有」而被过滤掉的预测数
    std::atomic<uint64_t> n_used_from_pf{0};  // 主路径用到的专家里，落在**预读区**的次数
                                              // （用完不保留，本层结束就被重填冲掉）
    std::atomic<uint64_t> n_evict_total{0};   // 淘汰总次数
    std::atomic<uint64_t> n_pred_bytes{0};    // worker 实际读进去的字节
    bool ready = false;
    moe_io_pool io_pool;

    ~lookahead_expert_prefetch() { stop(); }

    void init(int32_t slots, int32_t experts, int32_t last_moe,
              std::function<read_result(int, int, int, bool, llama_moe::slot_manager::ticket)> fn, moe_handoff_trace * trace_sink) {
#if defined(__linux__)
        moe_install_segv_backtrace();
#endif
        handoff = trace_sink;
        n_slots = slots;
        n_expert = experts;
        last_moe_layer = last_moe;
        refresh = prefetch_refresh_enabled();
        refresh_schedule.resize((size_t) last_moe + 1);
        static_assert(kMaxDepth == llama_moe::prefetch_schedule::max_reads, "prefetch budget width changed");
        read_fn = std::move(fn);
        const char * profile = std::getenv("LLAMA_MOE_PREFETCH_TIMING");
        timing_enabled = profile && *profile && *profile != '0';
        const char * trace = std::getenv("LLAMA_MOE_PREFETCH_TRACE");
        trace_enabled = timing_enabled && trace && *trace && *trace != '0';
        timings.resize((size_t) last_moe + 1);
        ready = true;

        int want = 0;
        const char * on = std::getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH");
        if (on && on[0] != '\0' && on[0] != '0') {
            want = 8;
            if (const char * d = std::getenv("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH")) {
                want = atoi(d);
            }
        } else {
            // the mechanism was called FATE before this rename; keep the old spellings loud
            if (std::getenv("LLAMA_MOE_FATE") || std::getenv("LLAMA_MOE_FATE_DEPTH")) {
                moe_log("lookahead-prefetch: off, and LLAMA_MOE_FATE* is no longer read; "
                        "use LLAMA_MOE_LOOKAHEAD_PREFETCH[=_DEPTH]");
            } else {
                moe_log("lookahead-prefetch: off (LLAMA_MOE_LOOKAHEAD_PREFETCH=%s)", on ? on : "unset");
            }
        }
        {
            const char * rs = std::getenv("LLAMA_MOE_PREFETCH_READ");
            read_n = rs ? std::atoi(rs) : -1;   // -1 = 跟随 depth
        }
        // 跨层流水：队列里允许多少个 job 同时在飞、多少个常驻读线程。
        {
            const char * q = std::getenv("LLAMA_MOE_PREFETCH_QUEUE");
            const int v = q ? std::atoi(q) : 0;
            queue_cap = (v > 0 && v <= 64) ? v : 4;
            // 预读线程数可以**独立于**主路径的 io_threads 调。
            // 动机：设备是单一串行资源，预读线程越多，主路径的同步读排得越靠后
            // （§4.46 的 75% late_jobs 就是这么来的）。调小它能把时间还给主路径。
            const char * w = std::getenv("LLAMA_MOE_PREFETCH_WORKERS");
            const int vw = w ? std::atoi(w) : 0;
            n_worker = (vw > 0 && vw <= 64) ? vw : moe_ssd_io_threads();
        }
        set_depth(want);
        if (read_n < 0 || read_n > depth) {
            read_n = depth;                     // 默认与 depth 一致（旧行为）
        }
    }

    void set_depth(int32_t want) {
        if (!ready) {
            return;
        }
        const int32_t configured = want;
        want = llama_moe_slot_runtime::normalize_prefetch_depth(n_slots, want);
        if (configured > 0 && want == 0) {
            moe_log("lookahead-prefetch: off, bank %d too small for depth %d", (int) n_slots, (int) configured);
        }
        const int32_t cur = enabled ? depth : 0;
        if (want == cur && (want == 0 || !workers.empty())) {
            return;
        }

        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_done.wait(lk, [this]() { return !queue.empty() ? false : jobs.empty(); });
            arm_layer = -1;
            arm_n = 0;
            if (want > 0) {
                depth = want;
                enabled = true;
            } else {
                enabled = false;
            }
        }

        if (enabled && workers.empty()) {
            quit = false;
            const int32_t n = std::max(1, n_worker);
            try {
                for (int32_t i = 0; i < n; ++i) workers.emplace_back([this]() {
                    moe_configure_io_worker_thread("moe-prefetch");
                    worker_loop();
                });
            } catch (...) { stop(); throw; }
        }

        if (enabled) {
            moe_log("lookahead-prefetch: on depth=%d reserved=[%d,%d) workers=%d queue_cap=%d",
                    (int) depth, (int) slot_floor(), (int) n_slots,
                    (int) workers.size(), (int) queue_cap);
        } else {
            moe_log("lookahead-prefetch: off (depth=0)");
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            quit = true;
        }
        cv_go.notify_all();
        for (auto & t : workers) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers.clear();
        enabled = false;
    }

    void drain() {
        if (!enabled) {
            return;
        }
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [this]() { return queue.empty() && jobs.empty(); });
        arm_layer = -1;
        arm_n = 0;
    }

    void report() const {
        if (n_armed.load(std::memory_order_relaxed) == 0) {
            return;
        }
        const uint64_t armed = n_armed.load(std::memory_order_relaxed);
        const uint64_t hits = n_hits.load(std::memory_order_relaxed);
        const uint64_t preds = armed * (uint64_t) depth;
        if (window_mode) {
            // 窗口模式下命中由窗口 LRU 负责统计（cache-summary 的 window_hit），
            // `n_hits` 在这里**结构性恒为 0**（老实现也如此）。打「0.0%」会误导，
            // 所以明确写 n/a 并指向真正的计数器。
            moe_log("lookahead-prefetch: armed=%llu hits=n/a（窗口模式，命中看 cache-summary 的 window_hit）"
                    " read=%llu published=%llu",
                (unsigned long long) armed,
                (unsigned long long) n_pred_read.load(),
                (unsigned long long) n_pred_published.load());
            return;
        }
        moe_log("lookahead-prefetch: armed=%llu hits=%llu (%.1f%% of predictions)",
            (unsigned long long) armed,
            (unsigned long long) hits,
            preds ? 100.0 * (double) hits / (double) preds : 0.0);
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mtx);
        arm_layer = -1;
        arm_n = 0;
    }

    void observe_demand(int layer, uint64_t epoch, int rows) {
        if (refresh) cancel_refresh_tasks([&](const task & t) {
            return llama_moe::prefetch_schedule::due(t.epoch, t.layer, epoch, layer);
        }, true);
        if (!timing_enabled || layer < 0 || layer >= (int) timings.size()) return;
        const int64_t demand_ns = now_ns();
        std::lock_guard<std::mutex> lk(mtx);
        auto & t = timings[(size_t) layer];
        if (t.arm_ns > 0 && t.epoch == epoch) {
            // 本层还有 task 没读完 = 迟到（老的判定是「唯一的那个 job 还在跑」，
            // 现在队列里可能有多个 job，所以按**本层**是否还有剩余任务判）。
            bool still_pending = false;
            for (const auto & kv : jobs) {
                if (kv.second.layer == layer) { still_pending = true; break; }
            }
            if (trace_enabled) {
                moe_log("prefetch-demand: layer=%d epoch=%llu rows=%d window_us=%.3f late=%d",
                        layer, (unsigned long long) epoch, rows, (demand_ns - t.arm_ns) / 1000.0,
                        (int) still_pending);
            }
            t.overlap_ns += std::max<int64_t>(0, demand_ns - t.arm_ns);
            t.overlap_n++;
            if (still_pending) t.late_n++;
            t.arm_ns = 0;
        }
    }

    // Call only after stop(): the final in-flight job must be included.
    void report_completed() const {
        moe_log("prefetch-refresh-summary: enabled=%d plans=%llu near_updates=%llu far_created=%llu near_created=%llu cancelled=%llu expired=%llu queued_reprioritized=%llu",
                (int) refresh, (unsigned long long) refresh_plans, (unsigned long long) refresh_near_updates,
                (unsigned long long) refresh_far_created, (unsigned long long) refresh_near_created,
                (unsigned long long) refresh_cancelled, (unsigned long long) refresh_expired,
                (unsigned long long) refresh_reprioritized);
        moe_log("prefetch-summary: read=%llu published=%llu discarded=%llu skipped=%llu errors=%llu",
                (unsigned long long) n_pred_read.load(),
                (unsigned long long) n_pred_published.load(),
                (unsigned long long) n_pred_discarded.load(),
                (unsigned long long) n_pred_skipped.load(),
                (unsigned long long) n_pred_errors.load());
        if (!timing_enabled) return;
        for (size_t layer = 0; layer < timings.size(); ++layer) {
            const auto & t = timings[layer];
            if (!t.jobs && !t.overlap_n) continue;
            // 口径（老版本没写清，容易被误读）：
            //   overlap_samples = 需求观测次数（**per-hop**，一层一次）
            //   late_demands    = 其中「需求到达时本层还有 task 没读完」的次数（per-hop，
            //                     老实现叫 late_jobs，是 per-job，口径已变）
            //   jobs            = 完成的任务组数（per-job）  read_experts = 实际读的专家数（per-task）
            moe_log("prefetch-timing: layer=%zu overlap_samples=%llu overlap_mean_us=%.3f "
                    "late_demands=%llu read_jobs=%llu read_experts=%llu read_us_per_expert=%.3f",
                    layer, (unsigned long long) t.overlap_n,
                    t.overlap_n ? t.overlap_ns / (1000.0 * t.overlap_n) : 0.0,
                    (unsigned long long) t.late_n, (unsigned long long) t.jobs,
                    (unsigned long long) t.reads,
                    t.reads ? t.read_wall_ns / (1000.0 * t.reads) : 0.0);
        }
    }

    void take(int32_t layer, std::vector<hit> & out) {
        if (!enabled || window_mode) {
            // In window_mode, workers publish directly into target layer windows and
            // arm_layer/arm_n are never read, so skip locking lookahead.mtx completely.
            return;
        }
        std::unique_lock<std::mutex> lk(mtx);

        // 乒乓模式：worker 写尾部专用区 [slot_floor, n_slots)，主路径只用
        // [0, slot_floor)（见 process() 里 alloc_hi = slot_floor），两者**不重叠**，
        // 所以不需要等 worker。
        //
        // 以前这里无条件 cv_done.wait()，等的是**整批 K 个专家**（含主路径根本
        // 不需要的那些）。实测代价很大：K=8 时每 token 白等 54.6ms、K=16 时 259ms
        // —— 比整步还长，直接把预读的收益吃光。
        // 现在改成：**只接受已经完成、且正是本层**的预读结果；没好的就跳过，
        // 主路径按未命中正常读（本来也要读）。
        if (!jobs.empty()) {
            // 结果还没好。arm_layer 仍是上一次的值，下面的一致性检查会拦住它。
            return;
        }
        if (arm_layer != layer || arm_n <= 0) {
            arm_layer = -1;
            arm_n = 0;
            return;
        }
        const int32_t base = bank_base(arm_bank);
        for (int k = 0; k < arm_n; ++k) {
            out.push_back({ arm_expert[k], base + k });
        }
        arm_layer = -1;
        arm_n = 0;
    }

    // Queue bookkeeping never calls the layer authority while mtx is held.
    // A removed task remains in remaining until its exact queued ticket has
    // been cancelled, just as a popped worker remains counted until return.
    void finish_refresh_task_locked(const task & t) {
        auto it = jobs.find(t.job);
        if (it == jobs.end() || it->second.remaining <= 0) throw std::logic_error("unbalanced refreshed prefetch job");
        if (--it->second.remaining) return;
        const auto done = it->second;
        jobs.erase(it); --pending_jobs;
        if (timing_enabled) ++timings[(size_t) done.layer].jobs;
        if (handoff) handoff->emit("JOB_DONE", {t.job, done.epoch, done.layer, done.rows, "prefetch", 0, "window"});
        cv_done.notify_all();
    }

    template<class Predicate> void cancel_refresh_tasks(Predicate obsolete, bool expired) {
        std::vector<task> removed;
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (std::none_of(queue.begin(), queue.end(), [&](const task & t) { return t.request && obsolete(t); })) return;
            // Reserve before the first erase: allocation failure must not leave
            // an unowned removed task contributing to job.remaining forever.
            removed.reserve(queue.size());
            for (auto it = queue.begin(); it != queue.end();) {
                if (!it->request || !obsolete(*it)) { ++it; continue; }
                removed.push_back(*it); it = queue.erase(it);
            }
        }
        std::exception_ptr error;
        for (const auto & t : removed) {
            bool cancelled = false;
            try { cancelled = cancel_fn(t.layer, t.request); }
            catch (...) { if (!error) error = std::current_exception(); }
            std::lock_guard<std::mutex> lock(mtx);
            if (cancelled) {
                refresh_schedule.refund(t.layer, t.epoch, t.expert);
                ++refresh_cancelled; if (expired) ++refresh_expired;
            }
            auto & job = jobs.at(t.job);
            for (int k = 0; k < job.n; ++k) if (job.expert[k] == t.expert) {
                std::move(job.expert + k + 1, job.expert + job.n, job.expert + k);
                --job.n; break;
            }
            if (handoff) handoff->emit(expired ? "REFRESH_EXPIRE" : "REFRESH_CANCEL",
                handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, "window"}, t.request),
                t.expert, t.request.slot, cancelled ? 0 : -1);
            finish_refresh_task_locked(t);
        }
        if (error) std::rethrow_exception(error);
    }

    std::vector<int32_t> refreshed_predictions(int32_t layer, uint64_t epoch) {
        std::vector<int32_t> out;
        refreshed_predictions_into(layer, epoch, out);
        return out;
    }

    void refreshed_predictions_into(int32_t layer, uint64_t epoch, std::vector<int32_t> & out) {
        std::lock_guard<std::mutex> lock(mtx);
        const auto * p = refresh_schedule.find(layer, epoch);
        if (p) {
            out.assign(p->experts.begin(), p->experts.begin() + p->spent);
        } else {
            out.clear();
        }
    }

    bool arm_refreshed(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int rows, bool near) {
        auto context = moe_handoff_context{0, epoch, layer, rows, "prefetch", 0, "window"};
        moe_handoff_arm_span arm_span(handoff, context);
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (near) {
                if (!refresh_schedule.refine(layer, epoch)) return false;
                ++refresh_near_updates;
            } else {
                if (!refresh_schedule.begin(layer, epoch, read_n)) return false;
                ++refresh_plans;
            }
            if (handoff) handoff->emit(near ? "REFRESH_NEAR" : "REFRESH_PLAN", context, -1, -1,
                refresh_schedule.allowance(layer, epoch, near));
        }
        if (near) cancel_refresh_tasks([&](const task & t) {
            return t.epoch == epoch && t.layer == layer && std::find(pred.begin(), pred.end(), t.expert) == pred.end();
        }, false);

        std::unique_lock<std::mutex> lock(mtx);
        const int32_t limit = refresh_schedule.allowance(layer, epoch, near);
        if (!enabled || quit || !limit || pred.empty()) return true;
        if (handoff) handoff->emit("ARM_ATTEMPT", context);
        auto existing = std::find_if(jobs.begin(), jobs.end(), [&](const auto & entry) {
            return entry.second.to_window && entry.second.layer == layer && entry.second.epoch == epoch;
        });
        const bool new_job = existing == jobs.end();
        if (new_job && pending_jobs >= std::max(1, queue_cap)) {
            ++n_arm_skipped;
            if (handoff) handoff->emit("ARM_SKIP", context, -1, -1, pending_jobs);
            return true;
        }
        const uint64_t id = new_job ? next_job++ : existing->first;
        context.job_id = id;
        arm_span.accept();
        const int64_t submitted_ns = timing_enabled || (handoff && handoff->enabled()) ? now_ns() : 0;
        if (new_job) {
            job_meta job; job.layer = layer; job.epoch = epoch; job.rows = rows;
            job.arm_ns = submitted_ns; job.to_window = true;
            job.id = id;
            jobs.emplace(id, job); ++pending_jobs;
            // In refresh mode these two markers carry the admission upper
            // bound, not a byte/task count. REFRESH_ENQUEUE is the actual ledger.
            if (handoff) {
                handoff->emit("ARM_ACCEPT", context, -1, -1, limit);
                handoff->emit("JOB_BEGIN", context, -1, -1, limit);
            }
        }
        // This submission guard prevents a far worker from erasing a job while
        // near registration temporarily releases mtx to enter the layer mutex.
        ++jobs.at(id).remaining;
        const auto * plan = refresh_schedule.find(layer, epoch);
        const auto prior = *plan;
        lock.unlock();

        std::array<task, kMaxDepth> tasks;
        int32_t count = 0;
        try {
            std::array<int32_t, kMaxDepth> seen{};
            int32_t seen_count = 0;
            std::mutex * tgt_mtx = (layer_mutex_fn && enqueue_unlocked_fn) ? layer_mutex_fn(layer) : nullptr;
            std::unique_lock<std::mutex> layer_lk;
            if (tgt_mtx) {
                layer_lk = std::unique_lock<std::mutex>(*tgt_mtx);
            }
            for (int32_t expert : pred) {
                if (count >= limit) break;
                if (expert < 0 || expert >= n_expert ||
                    std::find(prior.experts.begin(), prior.experts.begin() + prior.spent, expert) != prior.experts.begin() + prior.spent) continue;
                // The prediction is already deduplicated by the caller; retain
                // this bounded check for direct callers without heap allocation.
                if (std::find(seen.begin(), seen.begin() + seen_count, expert) != seen.begin() + seen_count) continue;
                const auto registered = tgt_mtx
                    ? enqueue_unlocked_fn(layer, expert, epoch, id, rows)
                    : enqueue_fn(layer, expert, epoch, id, rows);
                if (registered.action != llama_moe::slot_manager::outcome::created) continue;
                seen[(size_t) seen_count++] = expert;
                tasks[(size_t) count++] = task{layer, -1, true, expert, id, submitted_ns, epoch, rows, registered.request};
            }
            if (layer_lk.owns_lock()) {
                layer_lk.unlock();
            }
            lock.lock();
            if (quit) throw std::runtime_error("MoE prefetch stopped during refresh");
            auto & job = jobs.at(id);
            if (job.n + count > kMaxDepth) throw std::logic_error("refreshed prefetch job exceeds its read budget");
            size_t pushed = 0;
            try {
                for (int i = 0; i < count; ++i) {
                    queue.push_back(tasks[(size_t) i]); ++pushed;
                    if (handoff && handoff->enabled()) {
                        const auto & t = tasks[(size_t) i];
                        handoff->emit("QUEUE_ENQUEUE", handoff_request(context, t.request),
                            t.expert, t.request.slot, (int32_t) queue.size());
                    }
                }
            } catch (...) {
                while (pushed) { queue.pop_back(); --pushed; }
                throw;
            }
            for (int i = 0; i < count; ++i) {
                const auto & t = tasks[(size_t) i];
                refresh_schedule.created(layer, epoch, t.expert);
                job.expert[job.n++] = t.expert;
                if (handoff) handoff->emit("REFRESH_ENQUEUE", handoff_request(context, t.request),
                    t.expert, t.request.slot, near ? 1 : 0);
            }
            job.remaining += count;
            if (near) refresh_near_created += count; else refresh_far_created += count;
            if (timing_enabled) { timings[(size_t) layer].epoch = epoch; timings[(size_t) layer].arm_ns = submitted_ns; }
            ++n_armed;
            finish_refresh_task_locked(task{layer, -1, true, -1, id, submitted_ns, epoch, rows, {}});
            lock.unlock(); cv_go.notify_all();
        } catch (...) {
            const auto error = std::current_exception();
            if (lock.owns_lock()) lock.unlock();
            for (int i = 0; i < count; ++i) {
                try { cancel_fn(layer, tasks[(size_t) i].request); } catch (...) {}
            }
            lock.lock();
            if (handoff) handoff->emit("REFRESH_SUBMIT_FAILED", context, -1, -1, -1);
            finish_refresh_task_locked(task{layer, -1, true, -1, id, submitted_ns, epoch, rows, {}});
            lock.unlock(); cv_done.notify_all();
            std::rethrow_exception(error);
        }
        return true;
    }

    bool arm_managed(int32_t layer, const std::vector<int32_t> & pred, uint64_t epoch, int rows) {
        moe_handoff_context context = {0, epoch, layer, rows, "prefetch", 0, "window"};
        if (!enabled || layer < 1 || layer > last_moe_layer || pred.empty()) {
            if (handoff) handoff->emit("ARM_SKIP_INVALID", context);
            return false;
        }
        if (read_n <= 0) {
            ++n_predict_only;
            if (handoff) handoff->emit("ARM_SKIP_PREDICT_ONLY", context);
            return false;
        }
        job_meta job;
        std::unique_lock<std::mutex> lock(mtx);
        if (pending_jobs >= std::max(1, queue_cap)) {
            ++n_arm_skipped;
            if (handoff) handoff->emit("ARM_SKIP", context, -1, -1, pending_jobs);
            return false;
        }
        if (arm_seen.size() != (size_t) n_expert) {
            arm_seen.resize((size_t) n_expert);
        }
        if (!arm_seen.empty()) {
            std::memset(arm_seen.data(), 0, arm_seen.size());
        }
        for (int32_t expert : pred) {
            if (job.n >= read_n) break;
            if (expert < 0 || expert >= n_expert || arm_seen[(size_t) expert]) continue;
            arm_seen[(size_t) expert] = 1; job.expert[job.n++] = expert;
        }
        if (!job.n) return false;
        for (int k = job.n; k < kMaxDepth; ++k) job.expert[k] = -1;
        job.layer = layer; job.epoch = epoch; job.rows = rows; job.to_window = true;
        job.arm_ns = timing_enabled || (handoff && handoff->enabled()) ? now_ns() : 0;
        const uint64_t id = next_job++;
        job.id = id;
        context.job_id = id;
        jobs.emplace(id, job); ++pending_jobs;
        if (handoff) { handoff->emit("ARM_ACCEPT", context, -1, -1, job.n); handoff->emit("JOB_BEGIN", context, -1, -1, job.n); }
        lock.unlock();

        std::array<task, kMaxDepth> tasks;
        int count = 0;
        try {
            // No queue mutex is held while the layer authority registers or
            // coalesces requests. Queued entries reserve no physical memory.
            std::mutex * tgt_mtx = (layer_mutex_fn && enqueue_unlocked_fn) ? layer_mutex_fn(layer) : nullptr;
            std::unique_lock<std::mutex> layer_lk;
            if (tgt_mtx) {
                layer_lk = std::unique_lock<std::mutex>(*tgt_mtx);
            }
            for (int k = 0; k < job.n; ++k) {
                const auto registered = tgt_mtx
                    ? enqueue_unlocked_fn(layer, job.expert[k], epoch, id, rows)
                    : enqueue_fn(layer, job.expert[k], epoch, id, rows);
                if (registered.action != llama_moe::slot_manager::outcome::created) continue;
                tasks[(size_t) count++] = task{layer, -1, true, job.expert[k], id, job.arm_ns, epoch, rows, registered.request};
            }
            if (layer_lk.owns_lock()) {
                layer_lk.unlock();
            }
            lock.lock();
            if (quit) throw std::runtime_error("MoE prefetch stopped during submission");
            size_t pushed = 0;
            try {
                for (int i = 0; i < count; ++i) {
                    queue.push_back(tasks[(size_t) i]); ++pushed;
                    if (handoff && handoff->enabled()) {
                        const auto & t = tasks[(size_t) i];
                        handoff->emit("QUEUE_ENQUEUE", handoff_request(context, t.request),
                            t.expert, t.request.slot, (int32_t) queue.size());
                    }
                }
            } catch (...) {
                while (pushed) { queue.pop_back(); --pushed; }
                throw;
            }
            jobs.at(id).remaining = count;
            if (!count) {
                jobs.erase(id); --pending_jobs;
                if (handoff) handoff->emit("JOB_DONE", context);
                cv_done.notify_all();
            }
            if (timing_enabled) { timings[(size_t) layer].epoch = epoch; timings[(size_t) layer].arm_ns = job.arm_ns; }
            ++n_armed;
            lock.unlock(); cv_go.notify_all();
        } catch (...) {
            if (lock.owns_lock()) lock.unlock();
            for (int i = 0; i < count; ++i) cancel_fn(layer, tasks[(size_t) i].request);
            lock.lock();
            if (jobs.erase(id)) --pending_jobs;
            if (handoff) handoff->emit("JOB_CANCEL", context, -1, -1, -1);
            lock.unlock(); cv_done.notify_all();
            throw;
        }
        return true;
    }

    void arm(int32_t layer_next, const std::vector<int32_t> & pred, uint64_t epoch, int rows) {
        const moe_handoff_context context = {0, epoch, layer_next, rows, "prefetch", 0, window_mode ? "window" : "bank"};
        moe_handoff_arm_span arm_span(handoff, context);
        if (handoff) handoff->emit("ARM_ATTEMPT", context);
        if (enqueue_fn && window_mode) {
            if (arm_managed(layer_next, pred, epoch, rows)) arm_span.accept();
            return;
        }
        // rows 只用于日志；队列化之后 job 里不再记它（完成时按层聚合）。
        GGML_UNUSED(rows);
        if (!enabled || layer_next < 1 || layer_next > last_moe_layer || pred.empty()) {
            if (handoff) handoff->emit("ARM_SKIP_INVALID", context);
            return;
        }

        // read_n == 0：只要预测、不读盘。这是「缓存 + 预测」的轻量组合形态。
        // 预测本身由调用方（impl::process）存下来供淘汰参考。
        if (read_n <= 0) {
            n_predict_only.fetch_add(1, std::memory_order_relaxed);
            if (handoff) handoff->emit("ARM_SKIP_PREDICT_ONLY", context);
            return;
        }

        job_meta job;
        std::unique_lock<std::mutex> lk(mtx);
        // 队列深度按**job 数**算：窗口模式下允许多层同时在飞（跨层流水的前提），
        // 乒乓模式下只能有 1 个（slot 是 [base, base+depth) 的固定区，两层同奇偶会撞）。
        const int32_t cap = window_mode ? std::max(1, queue_cap) : 1;
        if (pending_jobs >= cap) {
            // 队列满 = 读真的跟不上算。这个计数就是「流水不够深」的直接度量。
            n_arm_skipped.fetch_add(1, std::memory_order_relaxed);
            if (handoff) handoff->emit("ARM_SKIP", context, -1, -1, pending_jobs);
            return;
        }
        std::vector<uint8_t> seen((size_t) n_expert, 0);
        for (int32_t e : pred) {
            if (job.n >= read_n) {   // 只读 read_n 个（<= depth）；read_n==0 已在上面返回
                break;
            }
            if (e < 0 || e >= n_expert || seen[(size_t) e]) {
                continue;
            }
            seen[(size_t) e] = 1;
            job.expert[job.n++] = e;
        }
        if (job.n <= 0) {
            return;
        }
        for (int k = job.n; k < kMaxDepth; ++k) {
            job.expert[k] = -1;
        }
        job.layer     = layer_next;
        job.remaining = job.n;
        job.to_window = window_mode;
        job.arm_ns    = timing_enabled || (handoff && handoff->enabled()) ? now_ns() : 0;
        job.epoch = epoch; job.rows = rows;
        const uint64_t id = next_job++;
        job.id = id;
        jobs.emplace(id, job);
        pending_jobs++;
        arm_span.accept();
        if (handoff) { auto c = context; c.job_id = id; handoff->emit("ARM_ACCEPT", c, -1, -1, job.n); handoff->emit("JOB_BEGIN", c, -1, -1, job.n); }

        // 语义在这里固化：worker 只认 task::to_window，不再回头看全局的 window_mode。
        const int32_t base = bank_base(layer_next & 1);
        auto qctx = context; qctx.job_id = id;
        for (int k = 0; k < job.n; ++k) {
            queue.push_back(task{ layer_next, base + k, window_mode, job.expert[k], id, job.arm_ns, epoch, rows, {} });
            if (handoff && handoff->enabled()) {
                handoff->emit("QUEUE_ENQUEUE", qctx, job.expert[k], -1, (int32_t) queue.size());
            }
        }
        if (timing_enabled) {
            auto & t = timings[(size_t) layer_next];
            t.epoch = epoch;
            t.arm_ns = job.arm_ns;
        }
        n_armed.fetch_add(1, std::memory_order_relaxed);
        lk.unlock();
        cv_go.notify_all();
    }

    /// MERGE_PREFETCH=0 的单专家旧路径。原样保留读顺序 / 计数 / trace，
    /// 不引入任何 batch 分配，保证默认行为（含热路径开销）不变。
    void run_single(const task & t) {
        const moe_handoff_context task_context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, t.to_window ? "window" : "bank"}, t.request);
        moe_handoff_scope task_scope(handoff, task_context, t.expert, t.slot);
        if (handoff) handoff->emit("TASK_BEGIN", task_context, t.expert, t.slot);
        const int64_t start_ns = timing_enabled ? now_ns() : 0;
        try {
            const auto result = read_fn(t.layer, t.expert, t.slot, t.to_window, t.request);
            if (handoff) handoff->emit("PF_RESULT", task_context, t.expert, t.slot, (int32_t) result);
            if (result == read_result::skipped) {
                n_pred_skipped.fetch_add(1, std::memory_order_relaxed);
            } else {
                n_pred_read.fetch_add(1, std::memory_order_relaxed);
                if (result == read_result::published) {
                    n_pred_published.fetch_add(1, std::memory_order_relaxed);
                } else {
                    n_pred_discarded.fetch_add(1, std::memory_order_relaxed);
                }
            }
        } catch (...) {
            if (handoff) handoff->emit("PF_ERROR", task_context, t.expert, t.slot, -1);
            n_pred_errors.fetch_add(1, std::memory_order_relaxed);
        }
        if (handoff) handoff->emit("TASK_DONE", task_context, t.expert, t.slot);

        job_meta done_job;
        bool finished = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (timing_enabled) {
                auto & tm = timings[(size_t) t.layer];
                tm.read_wall_ns += now_ns() - start_ns;
                tm.reads++;
                tm.overlap_ns += std::max<int64_t>(0, start_ns - t.arm_ns);
                tm.overlap_n++;
            }
            auto it = jobs.find(t.job);
            if (it != jobs.end() && --it->second.remaining == 0) {
                done_job = it->second;
                jobs.erase(it);
                pending_jobs--;
                finished = true;
            }
        }
        if (finished) {
            std::lock_guard<std::mutex> lk(mtx);
            if (trace_enabled) {
                moe_log("prefetch-job: layer=%d n=%d", done_job.layer, done_job.n);
            }
            if (timing_enabled) {
                timings[(size_t) done_job.layer].jobs++;
            }
            arm_layer = done_job.layer;
            arm_bank = done_job.layer & 1;
            arm_n = done_job.n;
            memcpy(arm_expert, done_job.expert, sizeof(arm_expert));
            if (handoff) handoff->emit("JOB_DONE", {done_job.id, done_job.epoch, done_job.layer, done_job.rows, "prefetch", 0, done_job.to_window ? "window" : "bank"});
            cv_done.notify_all();
        }
    }

    /// 常驻读线程：从 FIFO 取一个 (层, 专家)，读进目标层窗口并发布。
    /// 并发度由线程数决定（默认 = LLAMA_MOE_IO_THREADS），不再是「每 job 现开 n 个线程」。
    ///
    /// R4a：`LLAMA_MOE_MERGE_PREFETCH=1|2` 时，在锁内把 queue 里**同层、同 epoch、
    /// 同落点**的 task 一起取走，交给 read_batch_fn。这样同一预测批次（同一
    /// lookahead step）的请求能一次规划；不会跨层、不会跨 phase（queue 里只有
    /// prefetch task）。mode=0 时仍只取一个，逐专家读、读顺序逐字节不变。
    void worker_loop() {
        for (;;) {
            // 默认开关（MERGE_PREFETCH=0）：完全走旧单专家路径，不建 batch。
            if (llama_moe::prefetch_merge::env_mode() == 0 || !read_batch_fn) {
                task t;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    const bool wake_trace = handoff && handoff->enabled();
                    const int64_t wake_begin_ns = wake_trace ? now_ns() : 0;
                    cv_go.wait(lk, [this]() { return quit || !queue.empty(); });
                    if (wake_trace) {
                        const int32_t depth = (int32_t) queue.size();
                        moe_handoff_context wake_context = {0, 0, -1, 0, "worker", 0, "prefetch"};
                        if (!queue.empty()) {
                            const task & head = queue.front();
                            wake_context = {head.job, head.epoch, head.layer, head.rows, "worker", 0,
                                            head.to_window ? "window" : "bank"};
                        }
                        handoff->emit("WORKER_WAKE", wake_context,
                            -1, -1, depth, (uint64_t) (now_ns() - wake_begin_ns));
                    }
                    if (quit && queue.empty()) {
                        return;
                    }
                    if (refresh) {
                        const auto next = std::min_element(queue.begin(), queue.end(), [](const task & a, const task & b) {
                            return llama_moe::prefetch_schedule::earlier(a.epoch, a.layer, b.epoch, b.layer);
                        });
                        if (next != queue.begin()) ++refresh_reprioritized;
                        t = *next; queue.erase(next);
                    } else {
                        t = queue.front(); queue.pop_front();
                    }
                }
                run_single(t);
                continue;
            }
            std::vector<task> batch;
            {
                std::unique_lock<std::mutex> lk(mtx);
                const bool wake_trace = handoff && handoff->enabled();
                const int64_t wake_begin_ns = wake_trace ? now_ns() : 0;
                cv_go.wait(lk, [this]() { return quit || !queue.empty(); });
                if (wake_trace) {
                    const int32_t depth = (int32_t) queue.size();
                    moe_handoff_context wake_context = {0, 0, -1, 0, "worker", 0, "prefetch"};
                    if (!queue.empty()) {
                        const task & head = queue.front();
                        wake_context = {head.job, head.epoch, head.layer, head.rows, "worker", 0,
                                        head.to_window ? "window" : "bank"};
                    }
                    handoff->emit("WORKER_WAKE", wake_context,
                        -1, -1, depth, (uint64_t) (now_ns() - wake_begin_ns));
                }
                if (quit && queue.empty()) {
                    return;
                }
                auto first = queue.begin();
                if (refresh) {
                    first = std::min_element(queue.begin(), queue.end(), [](const task & a, const task & b) {
                        return llama_moe::prefetch_schedule::earlier(a.epoch, a.layer, b.epoch, b.layer);
                    });
                    if (first != queue.begin()) ++refresh_reprioritized;
                }
                const task head = *first;
                batch.push_back(head);
                queue.erase(first);
                // 只收同层同 epoch 的 task：mode=1 只多用它算投影，实际仍逐专家读；
                // mode=0 不进入这个分支（read_batch_fn 为空/模式为 0）。
                {
                    for (auto it = queue.begin(); it != queue.end();) {
                        if (it->layer == head.layer && it->epoch == head.epoch &&
                            it->to_window == head.to_window) {
                            batch.push_back(*it);
                            it = queue.erase(it);
                        } else {
                            ++it;
                        }
                    }
                }
            }

            const int64_t start_ns = timing_enabled ? now_ns() : 0;
            std::vector<read_result> results(batch.size(), read_result::skipped);
            bool failed = false;
            if (batch.size() > 1 && read_batch_fn) {
                try {
                    results = read_batch_fn(batch);
                    if (results.size() != batch.size()) {
                        failed = true;
                    }
                } catch (...) {
                    failed = true;
                }
            } else {
                const task & t = batch.front();
                const moe_handoff_context task_context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, t.to_window ? "window" : "bank"}, t.request);
                moe_handoff_scope task_scope(handoff, task_context, t.expert, t.slot);
                if (handoff) handoff->emit("TASK_BEGIN", task_context, t.expert, t.slot);
                try {
                    results[0] = read_fn(t.layer, t.expert, t.slot, t.to_window, t.request);
                    if (handoff) handoff->emit("PF_RESULT", task_context, t.expert, t.slot, (int32_t) results[0]);
                } catch (...) {
                    if (handoff) handoff->emit("PF_ERROR", task_context, t.expert, t.slot, -1);
                    failed = true;
                }
                if (handoff) handoff->emit("TASK_DONE", task_context, t.expert, t.slot);
            }

            // 记账 / 结果计数。批量读失败时整批算 error（read_batch_fn 已负责
            // 把 managed request fail 掉；这里只记诊断）。
            for (size_t i = 0; i < batch.size(); ++i) {
                const task & t = batch[i];
                if (batch.size() > 1) {
                    const moe_handoff_context task_context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, t.to_window ? "window" : "bank"}, t.request);
                    if (handoff) handoff->emit("TASK_BEGIN", task_context, t.expert, t.slot);
                    if (handoff) handoff->emit(failed ? "PF_ERROR" : "PF_RESULT", task_context, t.expert, t.slot,
                        failed ? -1 : (int32_t) results[i]);
                    if (handoff) handoff->emit("TASK_DONE", task_context, t.expert, t.slot);
                }
                if (failed) {
                    n_pred_errors.fetch_add(1, std::memory_order_relaxed);
                } else if (results[i] == read_result::skipped) {
                    n_pred_skipped.fetch_add(1, std::memory_order_relaxed);
                } else {
                    n_pred_read.fetch_add(1, std::memory_order_relaxed);
                    if (results[i] == read_result::published) {
                        n_pred_published.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        n_pred_discarded.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }

            std::vector<job_meta> done_jobs;
            {
                std::lock_guard<std::mutex> lk(mtx);
                const int64_t elapsed = timing_enabled ? now_ns() - start_ns : 0;
                for (const task & t : batch) {
                    if (timing_enabled) {
                        auto & tm = timings[(size_t) t.layer];
                        tm.read_wall_ns += elapsed;
                        tm.reads++;
                        tm.overlap_ns += std::max<int64_t>(0, start_ns - t.arm_ns);
                        tm.overlap_n++;
                    }
                    auto it = jobs.find(t.job);
                    if (it != jobs.end() && --it->second.remaining == 0) {
                        done_jobs.push_back(it->second);
                        jobs.erase(it);
                        pending_jobs--;
                    }
                }
            }
            for (const auto & done_job : done_jobs) {
                std::lock_guard<std::mutex> lk(mtx);
                if (trace_enabled) {
                    moe_log("prefetch-job: layer=%d n=%d", done_job.layer, done_job.n);
                }
                if (timing_enabled) {
                    timings[(size_t) done_job.layer].jobs++;
                }
                arm_layer = done_job.layer;
                arm_bank = done_job.layer & 1;
                arm_n = done_job.n;
                memcpy(arm_expert, done_job.expert, sizeof(arm_expert));
                // notify 在锁内，与老实现一致：drain()/set_depth() 的等待方醒来时
                // 已经能看到 arm_* 全部落定。
                if (handoff) handoff->emit("JOB_DONE", {done_job.id, done_job.epoch, done_job.layer, done_job.rows, "prefetch", 0, done_job.to_window ? "window" : "bank"});
                cv_done.notify_all();
            }
        }
    }
};

static std::vector<char> k8_split_layers_from_env(size_t count) {
    std::vector<char> selected(count, 0);
    const char * spec = std::getenv("LLAMA_MOE_K8_SPLIT_LAYERS");
    const bool ranges = spec && *spec;
    if (!ranges) spec = std::getenv("LLAMA_MOE_K8_LAYER");
    if (!spec || !*spec) return selected;
    if (ranges && std::strcmp(spec, "all") == 0) {
        std::fill(selected.begin(), selected.end(), 1);
        return selected;
    }
    auto index = [&]() {
        if (*spec < '0' || *spec > '9') throw std::runtime_error("invalid K8 split layer list");
        char * end = nullptr;
        const long v = std::strtol(spec, &end, 10);
        if (v < 0 || (size_t) v >= count) throw std::runtime_error("K8 split layer out of range");
        spec = end;
        return v;
    };
    for (;;) {
        const long lo = index();
        long hi = lo;
        if (ranges && *spec == '-') { ++spec; hi = index(); }
        if (hi < lo) throw std::runtime_error("descending K8 split layer range");
        for (long l = lo; l <= hi; ++l) selected[(size_t) l] = 1;
        if (!*spec) break;
        if (!ranges || *spec++ != ',') throw std::runtime_error("invalid K8 split layer list");
    }
    return selected;
}

/// Separately owned decode-window arena.
///
/// The prefill bank stays in the model's own buffers.  This arena contains one
/// plain tensor per (layer, family) with ne[2] = width + prefetch, allocated
/// through its own ggml context + backend buffer.  It can therefore be freed
/// and replaced without touching the model weights, KV cache or the prefill
/// bank.  A tensor allocated here must never be freed by the model's
/// ctxs_bufs / multi-buffer owner.
struct moe_window_arena {
    struct part {
        ggml_backend_buffer_type_t buft = nullptr;
        ggml_context *             ctx  = nullptr;
        ggml_backend_buffer_t      buf  = nullptr;
        std::vector<ggml_tensor *> tensors;
        size_t                     bytes = 0;
        /// LLAMA_MOE_K8_PREMAP：该 backing 由 opt-in premap 在 init 做过
        /// host 注册 + DSP HAP map，且 unmap 尚未被确认。
        /// 身份必须挂在 **part 实例** 上，不能用"buffer 指针的全局集合"：
        /// k8_release_one() free 后 `*p = {}`，k8_restore_layer() 可能在
        /// 同一地址分配新 backing（指针复用），指针集合会把从未 premap 的
        /// backing 误判成 premap 成员（地址复用导致的假阳性泄漏/错误归属）。
        bool premap_backing = false;
        bool evictable_mapping = false;
        /// 同一 part 的 DSP 映射只撤一次；重复 unmap 会在 backend 侧
        /// 触摸已释放的 shared_buffer（G=40 teardown UAF，2026-11-26）。
        bool unmap_done = false;
        /// multi part 的 leaf 级记账：成功的 leaf 不重复 unmap，失败的 leaf
        /// 保留身份以便下一次安全点重试（partial failure，2026-11-26 review）。
        llama_moe::unmap_leaf_state unmap_leaves;
    };

    std::vector<part> parts;
    size_t bytes = 0;
    int    width = 0;
    int    prefetch = 0;

    /// P1b: 两阶段发布用。create(publish=false) 只建张量/分配 buffer，不改
    /// model->.dec；全部成功后调用 publish_dec_pointers() 才切换，保证局部
    /// resize 分配失败时旧窗口的指针/缓存原样保留。
    struct dec_entry {
        size_t        il = 0;
        int           fam = 0;
        ggml_tensor * t = nullptr;
    };
    struct k8_entry {
        size_t il;
        int fam;
        bool compact_q3k = false;
        ggml_tensor * base = nullptr;
        ggml_tensor * view = nullptr;
        std::vector<ggml_tensor *> peers;
        size_t raw_nb1 = 0, raw_nb2 = 0, raw_nb3 = 0;
    };
    std::vector<dec_entry> entries;
    std::vector<k8_entry> k8_entries;
    bool k8_view = false;

    void publish_dec_pointers(const llama_model & model) const {
        struct fam_t {
            ggml_tensor * llama_layer::* dec;
        };
        static const fam_t fams[4] = {
            { &llama_layer::ffn_gate_up_exps_dec },
            { &llama_layer::ffn_gate_exps_dec    },
            { &llama_layer::ffn_up_exps_dec      },
            { &llama_layer::ffn_down_exps_dec    },
        };
        for (const auto & e : entries) {
            auto & L = const_cast<llama_layer &>(model.layers[e.il]);
            L.*fams[e.fam].dec = e.t;
        }
    }

    moe_window_arena() = default;
    moe_window_arena(const moe_window_arena &) = delete;
    moe_window_arena & operator=(const moe_window_arena &) = delete;

    ~moe_window_arena() { destroy(); }

    void destroy() {
        for (auto & p : parts) {
            if (p.buf) {
                ggml_backend_buffer_free(p.buf);
            } else if (p.ctx && p.buft && !p.tensors.empty()) {
                moe_unmark_compact_all(p.buft, p.tensors);
            }
            if (p.ctx) {
                ggml_free(p.ctx);
            }
        }
        parts.clear();
        bytes = 0;
    }

    static std::unique_ptr<moe_window_arena> create(
            const llama_model & model, const std::vector<int32_t> & widths, int prefetch,
            size_t il_begin = 0, size_t il_end = (size_t) -1, bool publish = true,
            bool is_resize = false, const std::vector<char> * split_layers = nullptr,
            bool chunk_paging = false, int32_t chunk_slots = 0,
            int32_t paging_base_chunks = 1) {
        // Fault injection for the experiment branch（init 与 resize 分开）：
        //   LLAMA_MOE_TEST_FAIL_ARENA         → 初始化分配失败（bank-only 回退路径）
        //   LLAMA_MOE_TEST_FAIL_ARENA_RESIZE  → 局部 resize 分配失败（P1b：旧窗口应保留）
        const char * fail = std::getenv(is_resize ? "LLAMA_MOE_TEST_FAIL_ARENA_RESIZE"
                                                  : "LLAMA_MOE_TEST_FAIL_ARENA");
        if (fail && *fail && *fail != '0') {
            throw std::runtime_error(is_resize ? "LLAMA_MOE_TEST_FAIL_ARENA_RESIZE injected failure"
                                               : "LLAMA_MOE_TEST_FAIL_ARENA injected failure");
        }
        int width_max = 0;
        for (size_t il = il_begin; il < widths.size() && il < il_end; ++il) {
            width_max = std::max(width_max, widths[il]);
        }
        if (width_max <= 0) {
            return nullptr;
        }
        auto arena = std::make_unique<moe_window_arena>();
        arena->width = width_max;
        arena->prefetch = prefetch;

        // One context + one backend buffer per buffer type (one HTP device on
        // vivo; two on the dual-NSP phones).
        std::map<ggml_backend_buffer_type_t, size_t> part_of;
        auto get_part = [&](ggml_backend_buffer_type_t buft) -> part & {
            auto it = part_of.find(buft);
            if (it != part_of.end()) {
                return arena->parts[it->second];
            }
            arena->parts.push_back({});
            auto & p = arena->parts.back();
            p.buft = buft;
            ggml_init_params ip = {
                /*.mem_size   =*/ (size_t) 8 * 1024 * 1024,
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            p.ctx = ggml_init(ip);
            if (!p.ctx) {
                throw std::runtime_error("failed to create decode-window ggml context");
            }
            part_of.emplace(buft, arena->parts.size() - 1);
            return p;
        };

        struct fam_t {
            ggml_tensor * llama_layer::* pf;
            ggml_tensor * llama_layer::* dec;
        };
        // P1：paging 模式下每层常驻的 base chunk 数（rows==1 → 1，rows=4 → 4）。
        // 由调用方传入（create() 是静态成员函数，拿不到 runtime impl 的成员）；
        // 调用方用 chunk_paging_base_chunks，与 pager 的 base_chunks 同一个值。
        const int n_base = chunk_paging && chunk_slots > 0 ? std::max(1, paging_base_chunks) : 1;
        const fam_t fams[4] = {
            { &llama_layer::ffn_gate_up_exps, &llama_layer::ffn_gate_up_exps_dec },
            { &llama_layer::ffn_gate_exps,    &llama_layer::ffn_gate_exps_dec    },
            { &llama_layer::ffn_up_exps,      &llama_layer::ffn_up_exps_dec      },
            { &llama_layer::ffn_down_exps,    &llama_layer::ffn_down_exps_dec    },
        };

        const char * k8v = std::getenv("LLAMA_MOE_K8_VIEW");
        const bool k8_view = k8v && *k8v && *k8v != '0';
        std::vector<char> k8_view_layers(model.layers.size(), 0);
        if (k8_view) {
            const char * k8ls = std::getenv("LLAMA_MOE_K8_LAYERS");
            std::string spec = k8ls && *k8ls ? k8ls : "all";
            if (spec == "all") {
                std::fill(k8_view_layers.begin(), k8_view_layers.end(), 1);
            } else {
                size_t pos = 0;
                while (pos < spec.size()) {
                    size_t comma = spec.find(',', pos);
                    std::string tok = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
                    if (!tok.empty()) {
                        size_t dash = tok.find('-');
                        if (dash != std::string::npos) {
                            int a = std::atoi(tok.substr(0, dash).c_str());
                            int b = std::atoi(tok.substr(dash + 1).c_str());
                            for (int i = a; i <= b && i >= 0 && i < (int) model.layers.size(); ++i) k8_view_layers[(size_t) i] = 1;
                        } else {
                            int a = std::atoi(tok.c_str());
                            if (a >= 0 && a < (int) model.layers.size()) k8_view_layers[(size_t) a] = 1;
                        }
                    }
                    if (comma == std::string::npos) break;
                    pos = comma + 1;
                }
            }
        }
        arena->k8_view = k8_view;
        const char * reclaim = std::getenv("LLAMA_MOE_K8_RECLAIM");
        const bool reclaim_enabled = reclaim && *reclaim && *reclaim != '0';

        const int k8_k = moe_k8_backings();
        for (size_t il = il_begin; il < model.layers.size() && il < il_end; ++il) {
            const int32_t w_il = il < widths.size() ? widths[il] : 0;
            if (w_il <= 0) {
                continue;
            }
            auto & L = const_cast<llama_layer &>(model.layers[il]);
            // task-47 split：目标层每 group 一个独立 part（1 backing = 3 family 张量），
            // 8 group -> 8 mappings/layer。其它层仍是共享 part。
            const bool k8_view_this = k8_view && k8_view_layers[(size_t) il] && (w_il % k8_k) == 0;
            // LLAMA_MOE_CHUNK_PAGING：每层只建 chunk 0（base）。每个 family 一个
            // per-slot 的 backing（= split 布局的单组），peers[0] 指向它，其余 peer
            // 为 nullptr → sparse bind 后 DSP 用 inactive 位图跳过 absent chunk。
            const bool paging_this = chunk_paging && !k8_view_this && chunk_slots > 0 &&
                    (w_il % chunk_slots) == 0 && (w_il / chunk_slots) >= 2 && (w_il / chunk_slots) <= 8;
            std::vector<size_t> k8_pidx;
            if (!k8_view_this && !paging_this && split_layers && (*split_layers)[il] && (w_il % k8_k) == 0) {
                ggml_backend_buffer_type_t kbuft = nullptr;
                for (int fk = 0; fk < 4 && !kbuft; ++fk) {
                    ggml_tensor * pf = (fk==0?L.ffn_gate_up_exps:(fk==1?L.ffn_gate_exps:(fk==2?L.ffn_up_exps:L.ffn_down_exps)));
                    if (pf && pf->buffer) kbuft = ggml_backend_buffer_get_type(pf->buffer);
                }
                if (kbuft) {
                    const int extended_groups = k8_k == 8 && !reclaim_enabled ?
                            moe_k8_extended_backings() : 0;
                    for (int g = 0; g < k8_k; ++g) {
                        arena->parts.push_back({});
                        auto & p = arena->parts.back();
                        p.buft = kbuft;
                        p.evictable_mapping = k8_k == 8 && !reclaim_enabled && g >= extended_groups;
                        ggml_init_params ip = { 4 * ggml_tensor_overhead(), nullptr, true };
                        p.ctx = ggml_init(ip);
                        if (!p.ctx) throw std::runtime_error("K8 part ctx");
                        k8_pidx.push_back(arena->parts.size() - 1);
                    }
                }
            }
            for (int fi = 0; fi < 4; ++fi) {
                const auto & fam = fams[fi];
                ggml_tensor * prefill = L.*fam.pf;
                if (!prefill || !prefill->buffer) {
                    continue;
                }
                ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(prefill->buffer);
                const auto * entry = model.moe_experts_entry(ggml_get_name(prefill));
                const bool compact_q3k = entry && entry->compact_q3k;
                const std::string name = std::string(ggml_get_name(prefill)) + ".dec";
                ggml_tensor * dec_t = nullptr;
                if (paging_this) {
                    // base chunk：每 family **每个 base chunk** 一个 per-slot 张量，peer 组
                    // 填前 n_base 段。peers 长度 = 该层 chunk 数（= W / chunk_slots，≤8）；
                    // 其余 nullptr = absent，DSP 侧走 inactive 位图跳过。
                    //
                    // P1：rows > 1 时 n_base > 1（每层常驻多个 base chunk），这样窗口模式
                    // 才装得下"本批最坏并集"；rows == 1 时 n_base == 1，与旧实现完全一致。
                    part & p = get_part(buft);
                    const int n_chunks = w_il / chunk_slots;
                    const int per = w_il / n_chunks;
                    k8_entry ke;
                    ke.il = il; ke.fam = fi; ke.compact_q3k = compact_q3k;
                    ke.peers.assign((size_t) n_chunks, nullptr);
                    for (int b = 0; b < n_base; ++b) {
                        const std::string bname = b == 0 ? name : format("%s.%d", name.c_str(), b);
                        ggml_tensor * gt = ggml_new_tensor_3d(p.ctx, prefill->type,
                                prefill->ne[0], prefill->ne[1], per);
                        ggml_set_name(gt, bname.c_str());
                        if (!moe_mark_compact_if_needed(p.buft, gt, compact_q3k)) {
                            throw std::runtime_error(format("backend cannot allocate compact Q3_K expert tensor '%s'", bname.c_str()));
                        }
                        p.tensors.push_back(gt);
                        p.bytes += ggml_nbytes(gt);
                        ke.peers[(size_t) b] = gt;
                    }
                    // view 仍是 chunk 0（第 0 段即 slot [0, per)），页表 / 寻址不变。
                    dec_t = ke.peers[0];
                    ke.view = dec_t;
                    arena->k8_entries.push_back(std::move(ke));
                } else if (k8_view_this) {
                    part & p = get_part(buft);
                    const int per = w_il / k8_k;
                    ggml_tensor * base_t = ggml_new_tensor_3d(p.ctx, prefill->type,
                            prefill->ne[0], prefill->ne[1], w_il);
                    ggml_set_name(base_t, name.c_str());
                    if (!moe_mark_compact_if_needed(p.buft, base_t, compact_q3k)) {
                        throw std::runtime_error(format("backend cannot allocate compact Q3_K expert tensor '%s'", name.c_str()));
                    }
                    const size_t raw_nb1 = base_t->nb[1], raw_nb2 = base_t->nb[2], raw_nb3 = base_t->nb[3];
                    // 关键：allocator 按 tensor nb 布局，必须在 alloc 前把 Q3_K base
                    // 改成 tiled nb，否则 3 个 family 各按 raw 39.6MB 排布而实际需 46.1MB。
                    {
                        auto dev = ggml_backend_buft_get_device(p.buft);
                        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                        auto layout = reg ? (bool (*)(ggml_tensor *, uint64_t *, uint64_t *))
                            ggml_backend_reg_get_proc_address(reg, "ggml_backend_tiled_layout") : nullptr;
                        uint64_t tr = 0, ts = 0;
                        if (layout && layout(base_t, &tr, &ts) && tr && ts) {
                            base_t->nb[1] = (size_t) tr;
                            base_t->nb[2] = (size_t) ts;
                            base_t->nb[3] = (size_t) ts * (size_t) base_t->ne[2];
                        }
                    }
                    p.tensors.push_back(base_t);
                    p.bytes += ggml_nbytes(base_t);
                    (void) per;
                    k8_entry ke;
                    ke.il = il; ke.fam = fi; ke.compact_q3k = compact_q3k; ke.base = base_t;
                    ke.raw_nb1 = raw_nb1; ke.raw_nb2 = raw_nb2; ke.raw_nb3 = raw_nb3;
                    dec_t = base_t;   // 分配后（repack 后）再建 view
                    arena->k8_entries.push_back(std::move(ke));
                } else if (!k8_pidx.empty()) {
                    const int per = w_il / k8_k;
                    k8_entry ke;
                    ke.il = il; ke.fam = fi; ke.compact_q3k = compact_q3k;
                    for (int g = 0; g < k8_k; ++g) {
                        auto & gp = arena->parts[k8_pidx[(size_t) g]];
                        ggml_tensor * gt = ggml_new_tensor_3d(gp.ctx, prefill->type,
                                prefill->ne[0], prefill->ne[1], per);
                        ggml_set_name(gt, name.c_str());
                        if (!moe_mark_compact_if_needed(gp.buft, gt, compact_q3k)) {
                            throw std::runtime_error(format("backend cannot allocate compact Q3_K expert tensor '%s'", name.c_str()));
                        }
                        gp.tensors.push_back(gt);
                        gp.bytes += ggml_nbytes(gt);
                        ke.peers.push_back(gt);
                    }
                    ke.view = ke.peers[0];
                    arena->k8_entries.push_back(std::move(ke));
                    dec_t = arena->k8_entries.back().view;
                } else {
                    part & p = get_part(buft);
                    ggml_tensor * t = ggml_new_tensor_3d(p.ctx, prefill->type,
                            prefill->ne[0], prefill->ne[1], w_il);
                    ggml_set_name(t, name.c_str());
                    if (!moe_mark_compact_if_needed(p.buft, t, compact_q3k)) {
                        throw std::runtime_error(format("backend cannot allocate compact Q3_K expert tensor '%s'", name.c_str()));
                    }
                    p.tensors.push_back(t);
                    p.bytes += ggml_nbytes(t);
                    dec_t = t;
                }
                arena->entries.push_back({ il, fi, dec_t });
                if (publish) {
                    L.*fam.dec = dec_t;
                }
            }
            if (paging_this) {
                // 预建 chunk 槽位：只有 chunk 0 有 buffer，1..n-1 是空 part 占位，
                // alloc 时直接填，指针/布局不随 chunk 增删变化。
                const size_t n_chunks = (size_t) (w_il / chunk_slots);
                while (arena->parts.size() < n_chunks) {
                    arena->parts.push_back({});
                }
            }
        }

        size_t part_idx = 0;
        for (auto & p : arena->parts) {
            const size_t cur_idx = part_idx++;
            if (p.tensors.empty()) {
                continue;
            }
            p.buf = ggml_backend_alloc_ctx_tensors_from_buft(p.ctx, p.buft);
            if (!p.buf) {
                arena->destroy();
                throw std::runtime_error("failed to allocate decode-window backend buffer");
            }
            for (auto * tt : p.tensors) {
                if (!tt->buffer) moe_log("K8-DEBUG tensor=%s buffer=null partbuf=%p", ggml_get_name(tt), (void*)p.buf);
            }
            moe_log("K8-DEBUG part#%zu tensors=%zu buf=%p pbytes=%zu get_size=%zu", cur_idx, p.tensors.size(), (void*)p.buf, p.bytes, ggml_backend_buffer_get_size(p.buf));
            ggml_backend_buffer_set_usage(p.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (p.evictable_mapping) {
                // Wide eight-way arenas can exhaust CDSP extended mappings.
                // Ordinary mappings can be evicted by the DSP between batches.
                auto dev = ggml_backend_buft_get_device(p.buft);
                auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto use_32bit = reg ? (bool (*)(ggml_backend_buffer_t))
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_use_32bit_mapping") : nullptr;
                if (use_32bit && !use_32bit(p.buf)) {
                    arena->destroy();
                    throw std::runtime_error("failed to select evictable K8 backing mapping");
                }
            }

            // Count the real backend allocation (MBUF alignment/guard pages
            // included), not just the sum of tensor nbytes.  This is the
            // number that should track the DMA-BUF ledger.
            arena->bytes += ggml_backend_buffer_get_size(p.buf);
        }
        if (arena->parts.empty() || arena->bytes == 0) {
            arena->destroy();
            throw std::runtime_error("decode-window arena contains no tensors");
        }
        moe_log("K8-DEBUG create done il=%zu..%zu parts=%zu k8=%zu entries=%zu bytes=%zu",
                il_begin, il_end, arena->parts.size(), arena->k8_entries.size(),
                arena->entries.size(), arena->bytes);
        if (part_trace_enabled()) {
            for (size_t pi = 0; pi < arena->parts.size(); ++pi) {
                const auto & p = arena->parts[pi];
                std::vector<ggml_backend_buffer_t> distinct;
                for (const auto * t : p.tensors) {
                    if (std::find(distinct.begin(), distinct.end(), t->buffer) == distinct.end()) {
                        distinct.push_back(t->buffer);
                    }
                }
                std::string bufs;
                for (size_t i = 0; i < distinct.size() && i < 6; ++i) {
                    bufs += format(" %p(%s,%zu)", (void *) distinct[i],
                            distinct[i] ? ggml_backend_buft_name(ggml_backend_buffer_get_type(distinct[i])) : "null",
                            distinct[i] ? ggml_backend_buffer_get_size(distinct[i]) : 0);
                }
                moe_log("PART-TRACE create il=%zu..%zu pi=%zu buf=%p(%s,%zu) tensors=%zu distinct=%zu%s",
                        il_begin, il_end, pi, (void *) p.buf,
                        p.buft ? ggml_backend_buft_name(p.buft) : "null",
                        p.buf ? ggml_backend_buffer_get_size(p.buf) : 0,
                        p.tensors.size(), distinct.size(), bufs.c_str());
            }
        }
        // task-47：Q3_K base 在 alloc/repack 后 nb[2] 才变成 tiled slot stride，
        // 必须在分配后创建 view，否则 offset 仍按旧 nb2，view0 与 base 错位。
        if (arena->k8_view) {
            for (auto & ke : arena->k8_entries) {
                if (!ke.base || !ke.base->buffer) continue;
                if (!ke.peers.empty()) continue;
                auto & L2 = const_cast<llama_layer &>(model.layers[ke.il]);
                ggml_tensor ** fam_dec = ke.fam == 0 ? &L2.ffn_gate_up_exps_dec :
                    ke.fam == 1 ? &L2.ffn_gate_exps_dec :
                    ke.fam == 2 ? &L2.ffn_up_exps_dec : &L2.ffn_down_exps_dec;
                ggml_context * cctx = nullptr;
                for (auto & p : arena->parts) if (!p.tensors.empty() && p.buf == ke.base->buffer) cctx = p.ctx;
                if (!cctx) throw std::runtime_error("K8 view: base part ctx missing");
                const int per = (int) ke.base->ne[2] / k8_k;
                uint64_t trow = 0, tslot = 0;
                {
                    auto buft = ggml_backend_buffer_get_type(ke.base->buffer);
                    auto dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
                    auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                    auto layout = reg ? (bool (*)(ggml_tensor *, uint64_t *, uint64_t *))
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_tiled_layout") : nullptr;
                    if (layout) layout(ke.base, &trow, &tslot);
                }
                moe_log("K8-STRIDE il=%zu fam=%d nb1=%zu nb2=%zu buf_size=%zu tiled_row=%llu tiled_slot=%llu per=%d",
                        ke.il, ke.fam, (size_t) ke.base->nb[1], (size_t) ke.base->nb[2],
                        ggml_backend_buffer_get_size(ke.base->buffer),
                        (unsigned long long) trow, (unsigned long long) tslot, per);
                const size_t vslot = tslot ? (size_t) tslot : (size_t) ke.base->nb[2];
                if (ke.raw_nb1) {
                    // upload_moe_expert 以 tensor->nb[2] 校验 raw size，内部按 tiled
                    // stride 重排；因此分配后 base 描述符恢复 raw，buffer 仍按 tiled 预留。
                    ke.base->nb[1] = ke.raw_nb1;
                    ke.base->nb[2] = ke.raw_nb2;
                    ke.base->nb[3] = ke.raw_nb3;
                }
                for (int g = 0; g < k8_k; ++g) {
                    // Keep the logical strides contiguous for backend selection.
                    // Hexagon view_init translates the address to tiled storage;
                    // the HTP op serializer derives its own physical strides.
                    ggml_tensor * v = ggml_new_tensor_3d(cctx, ke.base->type,
                            ke.base->ne[0], ke.base->ne[1], per);
                    ggml_set_name(v, ke.base->name);
                    const size_t raw_slot = ke.raw_nb2 ? ke.raw_nb2 : (size_t) ke.base->nb[2];
                    v->view_src  = ke.base;
                    // init_tensor 要求 view_offs 是 raw_stride 的整数倍，然后内部换算到
                    // tiled 地址；所以这里用 raw slot stride，而不是 tiled_slot。
                    v->view_offs = (size_t) g * per * raw_slot;
                    if (ggml_backend_view_init(v) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("K8 view: ggml_backend_view_init failed");
                    }
                    if (!ggml_is_contiguous(v) || v->buffer != ke.base->buffer ||
                        v->data != (uint8_t *) ke.base->data + (size_t) g * per * vslot) {
                        throw std::runtime_error("K8 view: logical layout or tiled alias mismatch");
                    }
                    if (g == 0) {
                        moe_log("K8-PEER il=%zu fam=%d data=%p nb1=%zu nb2=%zu raw=%zu tiled=%zu",
                                ke.il, ke.fam, (void*)v->data, (size_t)v->nb[1], (size_t)v->nb[2],
                                (size_t) (ke.raw_nb2 ? ke.raw_nb2 : ke.base->nb[2]), vslot);
                    }
                    ke.peers.push_back(v);
                }
                ke.view = ke.peers[0];
                for (auto & e : arena->entries) if (e.il == ke.il && e.fam == ke.fam) e.t = ke.view;
                if (publish) *fam_dec = ke.view;
                moe_log("K8-VIEW il=%zu fam=%d type=%d ne0=%lld ne1=%lld base_ne2=%lld nb2=%zu per=%d view0=%p data=%p",
                        ke.il, ke.fam, (int) ke.base->type, (long long) ke.base->ne[0], (long long) ke.base->ne[1],
                        (long long) ke.base->ne[2], (size_t) ke.base->nb[2], per,
                        (void*)ke.view, (void*)ke.view->data);
            }
        }
        // task-47：把 8 个 group 张量绑成 SLAB_N 的 peers（test-only backend proc）。
        for (auto & ke : arena->k8_entries) {
            for (size_t gi = 0; gi < ke.peers.size(); ++gi) {
                if (!chunk_paging && (!ke.peers[gi] || !ke.peers[gi]->buffer)) {
                    // split/view 模式 null peer 是异常；paging 模式的 peers[1..] 本来就是
                    // nullptr（absent chunk），不要刷 K8-DEBUG。
                    moe_log("K8-DEBUG group=%zu fam=%d tensor=%zu buffer=null", gi, ke.fam, gi);
                }
            }
            if (!ke.view || !ke.view->buffer) {
                moe_log("K8-DEBUG view buffer=null fam=%d", ke.fam);
            }
            if (chunk_paging) {
                // chunk 分页：peer 数组长度 = K，只有 chunk 0 非空；必须用 sparse bind
                auto bind_sparse = moe_slab_bind_sparse_proc(ke.view);
                if (!bind_sparse) {
                    arena->destroy();
                    throw std::runtime_error("LLAMA_MOE_CHUNK_PAGING requires ggml_backend_slab_bind_sparse");
                }
                if (!bind_sparse(ke.view, ke.peers.data(), (int32_t) ke.peers.size())) {
                    arena->destroy();
                    throw std::runtime_error("LLAMA_MOE_CHUNK_PAGING slab_bind_sparse failed");
                }
                continue;
            }
            auto buft = ggml_backend_buffer_get_type(ke.view->buffer);
            auto dev  = buft ? ggml_backend_buft_get_device(buft) : nullptr;
            auto reg  = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto bind_n = reg ? (bool (*)(ggml_tensor *, ggml_tensor **, int32_t))
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_n") : nullptr;
            if (!bind_n) {
                arena->destroy();
                throw std::runtime_error("LLAMA_MOE_K8_LAYER requires ggml_backend_slab_bind_n");
            }
            if (!bind_n(ke.view, ke.peers.data(), (int32_t) ke.peers.size())) {
                arena->destroy();
                throw std::runtime_error("LLAMA_MOE_K8_LAYER slab_bind_n failed");
            }
        }
        return arena;
    }
};


struct llama_moe_slot_runtime::impl {
    // task-47：view0(dec) -> base(width=w) 映射；写入/绑定用 base，graph 用 view0。
    std::map<ggml_tensor *, ggml_tensor *> k8_base;
    bool k8_bind_active = false;
    std::vector<char> k8_split_layers;
    std::vector<size_t> k8_reclaim_layers;
    size_t k8_restore_cursor = 0;
    bool k8_restore_quarantined = false;
    /// B4：opt-in premap 生效时，**restore 自己 prepared 的 backing** 也按同一
    /// per-instance fail-closed 规则记账。只在 `init_k8_reclaim()` 里解析一次
    /// （premap=0 → false → restore/teardown 行为与 V2 之前完全一致）。
    bool premap_watch_enabled = false;
    /// B3：`LLAMA_MOE_TEST_FAIL_K8_MAP` 的注入标记只打一次（每个 runtime 实例）。
    bool k8_premap_fault_marker_logged = false;

    // ── LLAMA_MOE_CHUNK_PAGING chunk 分页状态 ─────────────────────
    /// env 解析结果（init 权力的唯一来源）。false 时下面所有字段都不参与任何路径。
    bool chunk_paging = false;
    /// 一个 chunk 的 slot 数（LLAMA_MOE_CHUNK_SLOTS，默认 10）。窗口宽度必须整除它。
    int32_t chunk_slots = 10;
    /// pager layer index -> model layer index（只含 enabled 的窗口层）。
    std::vector<int32_t> chunk_paging_layers;
    /// model layer index -> pager layer index（-1 = 不参与分页）。
    std::vector<int32_t> chunk_paging_layer_slot;
    /// 纯逻辑页表/分类/预算账本（backend 无关）。只在 decode 边界串行调用。
    std::unique_ptr<llama_moe::chunk_pager> pager;
    /// 单调递增的边界 age（每个 tick/压力步 +1）。pager 的 hot_age 判据用它。
    int64_t chunk_paging_age = 0;
    /// 全窗（所有 chunk 都常驻）的字节数，用于压力路径的"恢复到多少"账本。
    size_t chunk_paging_full_bytes = 0;
    /// LLAMA_MOE_CHUNK_BUDGET_MB 换算出的常驻 chunk 上限（0 = 不限）。
    int32_t chunk_paging_budget_chunks = 0;
    int32_t chunk_paging_full_budget_chunks = 0;
    int32_t chunk_paging_budget_mb = 0;
    int32_t chunk_paging_budget_chunks_cfg = 0;
    int64_t chunk_paging_hot_age = 0;
    bool chunk_paging_trace = false;
    bool chunk_paging_prealloc = false;
    bool chunk_paging_watermarks_explicit = false;
    /// 连续 alloc 失败次数；达到阈值后暂停增长（frees 仍可做），避免每 token 重试。
    int32_t chunk_paging_alloc_failures = 0;
    bool chunk_paging_alloc_blocked = false;
    /// 压力恢复的轮转游标（pager layer index）。
    size_t chunk_paging_restore_cursor = 0;
    /// 每个边界最多做几个 chunk 事务 / 最多花多少毫秒（env，见 moe_chunk_paging_*）。
    int32_t chunk_paging_ops_max = 4;
    bool default_global = false;
    int32_t chunk_paging_grow_burst = 2;
    int32_t chunk_paging_max_maps = 224;
    int32_t chunk_paging_tick_ms = 8;
    // ── P1/P2：批宽（投机解码）与内存富余度 ──────────────────────────────
    /// 每层 base chunk 数（P1）：= ceil(min(rows × top_k, n_expert) / chunk_slots)。
    /// rows == 1 时恒为 1（与旧实现一致）。base chunk 常驻、永不回收。
    int32_t chunk_paging_base_chunks = 1;
    /// P2 内存富余门限（KB；0 = 关闭）。alloc 后 MemAvailable 不得低于它。
    int64_t chunk_paging_grow_floor_kb = 0;
    /// P2 headroom 增长开关：没有 shortage 时也按内存富余主动长。
    bool    chunk_paging_grow_headroom = false;
    /// 本 tick 读到的 MemAvailable（KB；-1 = 未知/未读到）。
    /// 门限关闭时恒为 -1，即完全不读 /proc（默认路径零开销、零行为变化）。
    int64_t chunk_paging_memavail_kb = -1;
    /// P2 统一水位判定：参数与滞回方向（-1 释放 / +1 增长 / 0 无历史）。
    llama_moe::chunk_pager::watermarks chunk_paging_watermarks;
    int8_t  chunk_paging_last_dir = 0;
    /// 释放下限被 SHRINK_LOW_MB 抬高时的解释日志只打一次（避免每个边界刷屏）。
    bool    chunk_paging_low_override_logged = false;
    // ── 半全局池 ────────────────────────────────────────────────────────────
    int32_t chunk_paging_pool_chunks = 0;      // env 原值（0 = 关闭）
    int32_t chunk_paging_pool_chunks_eff = 0;  // clamp 后实际池大小
    bool    chunk_paging_pool_churn = false;   // 池满后是否允许 free→alloc 重平衡
    bool    chunk_paging_global_pool = false;  // v1 全局池：可跨层 re-own
    int32_t chunk_paging_global_floor = 2;     // 每层最少常驻 chunk（含 base）
    uint64_t chunk_paging_global_steals = 0;   // 成功跨层 re-own 次数
    std::recursive_mutex chunk_pool_mutex;      // free/owner/pager 事务串行化
    bool    chunk_paging_pool_debug = false;   // 池调试日志
    bool    chunk_paging_release_compact_plan = false;
    int     chunk_paging_release_compact_budget = 4;
    int64_t chunk_paging_release_compact_hot_age = 64;
    bool chunk_pool_share_slots = false;
    int32_t global_spare_target = 0;
    bool advance_spare = false;
    std::string reclaim_experiment;
    bool reclaim_finished = false;
    bool global_pressure = false;
    // Both modes share the directory. Direct chunks are mapped for DSP consumption.
    std::unique_ptr<llama_moe::global_slot_pool> global_slots;
    ggml_backend_buffer_type_t direct_buft = nullptr;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> route_ctx{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> route_buf{nullptr, ggml_backend_buffer_free};
    int (*chunk_fd)(ggml_backend_buffer_t) = nullptr;
    std::unordered_map<ggml_tensor *, ggml_tensor *> route_tables;
    std::vector<llama_moe::global_slot_pool::location> graph_pins;
    bool direct_small = false;
    bool direct_prefetch = false;
    size_t packed_prefetched = 0;
    bool direct_growth_failed = false;
    size_t direct_hits = 0;
    struct packed_chunk {
        std::unique_ptr<uint8_t[]> data;
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
        int fd = -1;
        bool quarantined = false;
        uint64_t last_use = 0;
    };
    std::unordered_map<uint32_t, packed_chunk> packed_chunks;
    std::mutex packed_mutex;
    size_t packed_stride = 0;
    size_t packed_chunk_bytes = 0;
    size_t packed_reserve_slots = 0;
    size_t packed_limit = 0;
    size_t packed_target = 0;
    size_t packed_auto_target = 0;
    int32_t packed_high_mb = 0;
    int32_t packed_low_mb = 0;
    int64_t packed_next_sample_ns = 0;
    uint32_t packed_next_id = 0;
    uint64_t packed_clock = 0;
    int64_t packed_growth_retry_ns = 0;
    unsigned packed_allocation_backoff = 0;
    unsigned packed_growth_low_memory = 0;
    unsigned packed_growth_alloc_failures = 0;
    unsigned packed_backing_failures = 0;
    unsigned packed_mapping_failures = 0;
    unsigned packed_fd_failures = 0;
    int64_t packed_growth_alloc_us = 0;
    uint64_t packed_hits = 0, packed_misses = 0;
    int64_t packed_restore_ns = 0;
    int64_t packed_store_ns = 0;
    int64_t packed_wait_ns = 0;

    std::vector<int32_t> suspended_layer_width;
    int32_t suspended_decode_window = 0;
    int32_t suspended_prefetch = 0;
    int32_t suspended_rows = 0;
    size_t suspended_base_bytes = 0;
    size_t paging_quarantined_bytes = 0;
    int pressure_restore_chunks = 0;
    std::vector<uint8_t> reclaim_classes;
    bool audit_spare = false;
    bool in_shared_tick = false;
    std::atomic<uint64_t> global_access_age{0};
    struct chunk_pool_group {
        std::array<ggml_tensor *, 3>     src{};
        std::array<bool, 3>              compact{};
        std::array<size_t, 3>            slot_bytes{};
        ggml_backend_buffer_type_t       buft = nullptr;
        size_t                           chunk_bytes = 0; // per-chunk bytes for this layout group
        int32_t                          n_layers = 0;    // paging layers belonging to this group
        int32_t                          init_target = 0; // full partitioned pool target
        int32_t                          target = 0;      // current target (shrinks/restores under pressure)
        int32_t                          alive = 0;       // alive growth entries in this group
        int32_t                          floor = 0;       // pressure trim floor for this group
    };
    struct chunk_pool_entry {
        ggml_context *             ctx = nullptr;
        ggml_backend_buffer_t      buf = nullptr;
        std::array<ggml_tensor *, 3> tensors{};
        size_t                     bytes = 0;   // 该 chunk 的 3 family buffer 字节
        std::unique_ptr<llama_moe::shared_chunk_slots> slots;
        int32_t                    group = 0;   // layout partition id in chunk_pool_groups
        bool                       unmap_failed = false;  // DSP unmap 未确认：quarantine
        bool                       unmapped_only = false; // unmap-only 诊断：buffer 仍在
    };
    std::vector<chunk_pool_entry>    chunk_pool;
    std::vector<chunk_pool_group>    chunk_pool_groups;
    std::vector<int32_t>             chunk_pool_layer_group;       // [il] -> group id (-1 if not paging)
    llama_moe::pool_ledger           chunk_pool_ledger;           // free / vacant / [layer][chunk] owner
    size_t                           chunk_pool_bytes = 0;         // 池总映射字节（DSP mapped）
    size_t                           chunk_pool_host_retained_bytes = 0; // unmap-only：DSP 已 unmap、host buffer 仍保留
    int32_t                          chunk_pool_target = 0;        // init 目标池大小
    int32_t                          chunk_pool_alive = 0;         // 尚未释放的池 entry 数（含 free、bound、unmapped 和 quarantined）
    bool                             chunk_paging_pool_unmap_only = false;
    bool                             chunk_paging_pool_dormant = false;  // 只 trim 空闲 free-list，不 unassign
    int32_t                          chunk_pool_budget_cap = 0;    // churn 时 pager 的原始预算上限
    int32_t                          chunk_pool_floor = 0;         // 压力 trim 的保留下限
    bool                             chunk_paging_pool_trim = true;
    int32_t                          chunk_paging_map_reserve = 8;   // MAX_MAPS 之外的 scoped 余量
    /// 当前实际映射的 chunk 字节和（账本口径：window_bytes 保持"配置全窗"不变，
    /// 这里是 paging 的独立统计；llama_moe_decode_window_bytes 仍是配置全窗）。
    size_t chunk_paging_mapped_bytes = 0;
    /// 一个 chunk 的 backend buffer 字节（= base_bytes / 层数；payload 口径，
    /// 不含 HAP size-class 放大/guard 对齐部分）。用于固定预算下的 pressure 口径。
    size_t chunk_paging_chunk_bytes = 0;
    /// decode 边界序号（每个 chunk_paging_tick() +1；trace 的 `tick` 字段）。
    int64_t chunk_paging_tick_seq = 0;
    /// LLAMA_MOE_TEST_FAIL_CHUNK_MAP 的注入标记只打一次。
    bool chunk_paging_fail_map_marker_logged = false;
    bool chunk_paging_test_no_tick_grow = false;
    bool chunk_paging_test_force_shortage = false;
    int32_t chunk_paging_test_fail_pool_publish = 0;

    // ── Shared Zero-Evict Prefill/Decode Pool (Design A+) ────────────────────
    // Routes Decode-resident experts in-place during Prefill via wide
    // HTP_OP_MUL_MAT_ID_CHUNKS(_NX) tables (0 RAM->RAM memcpy, 0 eviction),
    // fills empty Decode cache slots directly from SSD (0 warm_from_prefill
    // memcpy), and streams only missing experts through reclaimable delta
    // chunks that are released/returned on Prefill -> Decode transition.
    bool pf_shared_routes_active = false;
    bool pf_delta_pool_active    = false;
    std::atomic<bool>     pf_delta_in_use{false};
    std::atomic<uint64_t> pf_chunk_gen{0};
    int  (*pf_chunk_fd)(ggml_backend_buffer_t)    = nullptr;
    bool (*pf_routes_unbind)(ggml_tensor *)       = nullptr;
    bool (*pf_buffer_sync)(ggml_backend_buffer_t) = nullptr;
    ggml_context_ptr pf_route_ctx;
    ggml_backend_buffer_ptr pf_route_buf;
    std::unordered_map<ggml_tensor *, ggml_tensor *> pf_route_tables;

    struct pf_delta_group {
        int32_t                    pool_gid      = -1; // matching chunk_pool_groups index (-1 if no pool)
        ggml_backend_buffer_type_t buft          = nullptr;
        size_t                     expert_stride = 0;
        std::array<ggml_type, 4>   fam_types{};
        std::array<size_t, 4>      fam_bytes{};
        size_t                     n_fam         = 0;
        std::array<llama_moe::pf_delta_bank_ledger, 2> ledgers;
    };
    struct pf_delta_chunk {
        ggml_backend_buffer_t buf = nullptr;
        int                   fd  = -1;
        size_t                bytes = 0;
        int32_t               group_id = 0;
        bool                  quarantined = false;
    };
    std::mutex pf_delta_mutex;
    std::vector<pf_delta_group> pf_delta_groups;
    std::vector<int32_t>        pf_delta_layer_group; // [il] -> index in pf_delta_groups (-1 if none)
    std::vector<pf_delta_chunk> pf_delta_owned;
    int32_t pf_delta_chunk_slots   = 0;
    std::atomic<uint64_t> pf_zero_copy_hits{0};
    std::atomic<uint64_t> pf_zero_copy_bytes{0};
    std::atomic<uint64_t> pf_direct_cold_fills{0};
    std::atomic<uint64_t> pf_delta_streamed{0};

    struct binding {
        ggml_tensor * tensor = nullptr;
        const llama_moe_experts_entry * entry = nullptr;
        size_t tiled_bytes = 0;
        ggml_tensor * chunk_routes = nullptr;
    };

    // 一次读取要用的「打包视图」：prefill 和 decode 各有自己的一套张量与文件布局。
    // 抽出来是为了让 read_expert_directv 能按阶段选，不用复制读取逻辑。
    struct pack_view {
        const std::vector<binding> * bindings = nullptr;
        const std::vector<size_t>  * order    = nullptr;
        size_t base = 0;
        size_t stride = 0;
        std::string path;
        bool ok = false;

        bool valid() const { return ok && bindings && order; }
    };

    struct pending_install {
        int32_t expert = -1;
        int32_t slot = -1;
        llama_moe::slot_manager::ticket request;
        uint64_t io_id = 0;
        bool retry = false;
    };

    /// P0 resize 分阶段计时累加器（LLAMA_MOE_RESIZE_PROFILE=1）。
    /// 字段为 -1 表示本次没发生该阶段（例如 shrink 没有 alloc/bind）。
    struct resize_phase_acc {
        int64_t begin_ns = 0;
        int64_t drain_ns = -1, drop_state_ns = -1, free_ns = -1, state_ns = -1;
        int64_t alloc_ns = -1, bind_ns = -1, manager_ns = -1, publish_ns = -1;
        /// 失败后回滚（再次 drop）的耗时；成功路径为 -1。
        int64_t rollback_ns = -1;
        int64_t total_ns = -1;
        /// 账本快照 + /proc 读取耗时（不含 fprintf/fflush）。它发生在 total 之后、
        /// API 返回之前，属于观测开销；API 墙钟与 total 的差值 = synchronize +
        /// observer + API 入口。
        int64_t observer_ns = -1;
        size_t freed_bytes = 0, alloc_bytes = 0;
        size_t rollback_freed_bytes = 0;
        int32_t from_w = 0, to_w = 0;
        // P1b：ownership 信息（init/resize 都填）
        int32_t ownership_group = 0, groups_total = 0, groups_rebuilt = 0, layers_rebuilt = 0;
        /// 1 = 先分配新组再释放旧组（局部、原子）；0 = 先释放后分配（全窗/内存不足）。
        int32_t atomic = -1;
    };
    /// MoE prefill bank 的模型 buffer 字节（4 个 family 的 prefill tensor 之和）。
    /// 这部分在 model 自己的 buffer 里，P0 阶段不可回收，账本单列。
    size_t prefill_bank_bytes = 0;

    struct tiled_span {
        size_t stride = 0;
        std::string path;
        const llama_moe_packed_shard * index = nullptr;
    };

    struct layer_state {
        bool enabled = false;
        bool pack_ok = false;
        /// P2 实验：该层被整组释放（无窗口、走 bank 回退）。仅 slab 实验使用。
        bool slab_released = false;
        int32_t window_start = 0;   // 本层 decode 窗口的起始 slot（0 表示未启用窗口）
        /// 本层窗口的**总宽度**（缓存区 c_il + 预读暂存区 K）。各层可不同 ——
        /// 见 llama_model::moe_layer_windows()：热层给大、冷层给小。
        /// window_start 恒为 0（每层有自己的 decode 张量，slot 空间就是 [0, width)）。
        int32_t window_width = 0;
        uint8_t k8_missing = 0;
        int32_t k8_group_width = 0;
        int32_t k8_backings = 8;

        std::array<llama_moe::shared_chunk_slots *, 8> shared_chunks{};
        // One offset is guaranteed to each attached borrower until detach.
        // Store offset+1 so a zero-initialized layer means no reservation.
        std::array<int32_t, 8> shared_reservation{};
        struct cold_offer {
            int group, offset, owner, expert;
            uint64_t age;
        };
        std::vector<cold_offer> cold_offers;
        bool needs_spare = false;
        uint8_t shared_shortages = 0;
        int32_t shared_binding_base = 0;
        // Post-verify speculative miss tracking: experts newly missed solely by rows > 0.
        static constexpr size_t kMaxSpecMiss = 64;
        std::array<int32_t, kMaxSpecMiss> spec_miss_exp{};
        std::array<uint8_t, kMaxSpecMiss> spec_miss_min_row{};
        uint8_t spec_miss_count = 0;
        std::array<size_t, 3> shared_pack_order{};
        const uint8_t * placement_classes = nullptr;
        bool preferred_slot(int slot, int expert) const {
            if (!placement_classes) return false;
            auto * shared = shared_chunks[(size_t)(slot / k8_group_width)];
            if (!shared) return false;
            // The physical primary identifies a base backing even when borrowed.
            // Growth backings prefer cold rows; base groups span all three classes.
            int g = shared->primary ? (shared->primary - 1) % 8 : 7;
            return placement_classes[expert] == (g < 3 ? 2 : g < 6 ? 1 : 0);
        }
        std::atomic<int32_t> spare_base_slots{0};

        bool claim_physical_slot(int32_t slot) const {
            if (!shared_binding_base) return true;
            const int32_t group = slot / k8_group_width;
            auto * shared = shared_chunks[(size_t) group];
            if (!shared) return true;
            return shared->claim((size_t) (slot % k8_group_width), shared_binding_base + group);
        }

        bool window_slot_backed(int32_t slot) const {
            if (!k8_missing) return true;
            const int32_t group = slot < 0 ? -1 : slot / k8_group_width;
            return group >= 0 && group < k8_backings && !(k8_missing & (1u << group));
        }
        // Called with the layer lock by both demand and prefetch. Bank-mode
        // slots do not use decode-window backing metadata.
        int32_t first_free_slot(int32_t from, int32_t end, bool window_mode, int expert) const {
            if (window_mode && placement_classes) {
                for (int s = from; s < end; ++s)
                    if (slot_to_expert[(size_t)s] == kSlotFree && window_slot_backed(s) &&
                        preferred_slot(s, expert) && claim_physical_slot(s)) return s;
            }
            for (int32_t slot = from; slot < end; ++slot) {
                if (slot_to_expert[(size_t) slot] == kSlotFree &&
                    (!window_mode || (window_slot_backed(slot) && claim_physical_slot(slot)))) {
                    return slot;
                }
            }
            return -1;
        }

        size_t pack_base = 0;
        size_t pack_bytes = 0;
        size_t pack_stride = 0;
        std::string pack_path;
        std::vector<binding> bindings;
        std::vector<size_t> pack_order; // bindings sorted by file offset, i.e. experts packed order
        tiled_span tiled;
        mutable std::atomic<int> tiled_fd{-1};

        // decode 专用的一套（每层独立窗口，ne[2] = c）。prefill 用上面那套。
        bool dec_pack_ok = false;
        size_t dec_pack_base = 0;
        size_t dec_pack_stride = 0;
        std::string dec_pack_path;
        std::vector<binding> dec_bindings;
        std::vector<size_t> dec_pack_order;
        std::vector<int> dec_bind_fams; // binding index -> family
        tiled_span dec_tiled;
        mutable std::atomic<int> dec_tiled_fd{-1};

        /// 预读成功发布进本窗口的次数（诊断用；与 n_hits 的区别是后者统计的是
        /// 主路径命中，这里统计 worker 的产出）。
        uint64_t n_prefetch_published = 0;
        std::vector<int32_t> slot_to_expert;
        std::vector<int32_t> expert_to_slot;
        /// 逻辑 expert id -> 打包文件里的 position（identity 时是 0..n-1）。
        /// **只有文件 offset 用它**；slot/LRU/router 仍然全部用逻辑 id。
        std::vector<int32_t> expert_to_pos;
        std::vector<uint64_t> slot_age;
        std::vector<uint8_t> protected_experts;
        /// Persistently pinned hot experts (`LLAMA_MOE_PREWARM`, unless
        /// `LLAMA_MOE_PREWARM_PIN=0`). Unlike `protected_experts` (cleared every
        /// step), these are never evicted, so the resident hot set stays put.
        std::vector<uint8_t> pinned_experts;
        bool dec_warmed_once = false;
        /// True when this layer's decode window physically overlaps the shared
        /// prefill bank(s) in the same base buffer (only early layers under
        /// phase_reuse=1). Non-overlapping layers retain prefill-warm and
        /// prefill RAM-hit acceleration even when phase_reuse=1.
        bool dec_overlaps_prefill = false;
        uint64_t age = 0;
        std::atomic<uint64_t> * global_clock = nullptr;
        uint64_t touch_age() {
            return global_clock ? age = 1 + global_clock->fetch_add(1, std::memory_order_relaxed) : ++age;
        }
        std::mutex mutex;
        std::unique_ptr<llama_moe::slot_manager> manager;
        std::vector<llama_moe::slot_manager::result> requests;

        // Reusable per-layer scratch buffers for process() (main graph thread only)
        // to eliminate per-layer heap alloc/free churn across 40 layers every decode step.
        std::vector<int32_t> scratch_experts;
        std::vector<int32_t> scratch_slots;
        std::vector<uint8_t> scratch_requested;
        std::vector<uint8_t> scratch_keep;
        std::vector<int32_t> scratch_pred_in;
        std::vector<pending_install> scratch_pending;
        std::vector<int32_t> scratch_all_ids;
        std::vector<int32_t> scratch_pred_out;
        std::vector<uint8_t> scratch_pred_seen;
        std::vector<int32_t> scratch_need_read;
        std::vector<int32_t> scratch_armed;
        std::vector<int32_t> scratch_used;
    };
    struct map_userdata {
        llama_moe_slot_runtime * runtime = nullptr;
        int layer = -1;
        bool deferred = false;
    };

    moe_io_pool io_pool;
    moe_io_pool warm_pool{4};
    moe_io_pool ram_hit_pool{4};

    struct install_timing {
        int n = 0;
        int n_th = 0;
        bool pack = false;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        int64_t pread_max_ns = 0;
        size_t bytes = 0;
        // Q4 I/O 计时（见 llama-moe-io-timing.h）。旧字段语义不变：
        // pread_sum_ns/pread_max_ns 仍是“每个读单元 elapsed”的和/最大值。
        int64_t unit_total_sum_ns = 0;
        int64_t unit_total_max_ns = 0;
        int64_t pread_seg_sum_ns = 0;
        int64_t pread_seg_max_ns = 0;
        int64_t copy_seg_sum_ns = 0;
        int64_t copy_seg_max_ns = 0;
        int64_t upload_seg_sum_ns = 0;
        uint64_t pread_calls = 0;
        uint64_t pread_bytes = 0;
        uint64_t copy_bytes = 0;
        uint64_t direct_ok = 0;
        uint64_t direct_fallback = 0;
        uint64_t units = 0;
    };

    // 「合并相邻专家读」可行性统计。见 accumulate_runs() 的注释。
    struct run_stats {
        int n          = 0;   // 物理连续段总数（按 expert_to_pos 排序后数）
        int syscalls   = 0;   // 按 MERGE_MAX_EXPERTS 切段后的 preadv 次数（MERGE=2 的投影）
        int experts    = 0;   // 落在段里的专家数（应等于 miss 总数）
        int max        = 0;   // 最长段
        int ok_n       = 0;   // 段内 slot 也连号的段数（统计口径的零拷贝合并）
        int ok_ex      = 0;   // 这些段覆盖的专家数
        int scatter_n  = 0;   // slot 不连号、需 scratch 中转的段数
        int scatter_ex = 0;
    };

    struct ubatch_acc {
        int n_tokens = 0;
        int n_used = 0;
        int n_layers = 0;
        int unique_sum = 0;
        int miss_sum = 0;
        int n_th = 0;
        int pack_layers = 0;
        int64_t wall_ns = 0;
        int64_t pread_sum_ns = 0;
        size_t bytes = 0;
        run_stats runs;
        // Q4 I/O 计时：本图所有 MoE 层的累计/逐层 max 之和。
        int64_t unit_total_sum_ns = 0;
        int64_t sum_layer_max_read_ns = 0;
        int64_t sum_layer_max_pread_ns = 0;
        int64_t sum_layer_max_copy_ns = 0;
        uint64_t pread_calls = 0;
        uint64_t pread_bytes = 0;
        uint64_t copy_bytes = 0;
        uint64_t units = 0;
    };

    struct io_stats {
        std::atomic<uint64_t> n_miss{0};
        std::atomic<uint64_t> n_bytes{0};
        std::atomic<int64_t>  pread_ns{0};
        std::atomic<int64_t>  crc_ns{0};
        std::atomic<uint64_t> crc_reads{0};
    };

    /// Q4 I/O 计时全局累计：只在 q4_io_timing_enabled() 时更新，每读单元一次。
    struct io_direct_stats {
        std::atomic<uint64_t> pread_calls{0};
        std::atomic<uint64_t> pread_bytes{0};
        std::atomic<uint64_t> copy_bytes{0};
        std::atomic<uint64_t> direct_ok{0};
        std::atomic<uint64_t> direct_fallback{0};
        std::atomic<uint64_t> buffered_ok{0};
        std::atomic<int64_t>  pread_ns{0};
        std::atomic<int64_t>  copy_ns{0};
        std::atomic<int64_t>  upload_ns{0};
    };

    // R3 合并读的实际执行计数（不是可行性估计）：MERGE=2 时每次合并读记一条。
    std::atomic<uint64_t> n_merge_runs{0};
    std::atomic<uint64_t> n_merge_experts{0};
    std::atomic<uint64_t> n_merge_zerocopy{0};
    std::atomic<uint64_t> n_merge_scatter{0};
    std::atomic<uint64_t> n_merge_fallback_runs{0};   // 非 managed 合并失败后逐专家重读的 unit 数

    // R4a 预读合并：投影计数（MERGE_PREFETCH>=1）与真实执行计数（=2）。
    std::atomic<uint64_t> pf_proj_runs{0};
    std::atomic<uint64_t> pf_proj_syscalls{0};
    std::atomic<uint64_t> pf_proj_experts{0};
    std::atomic<uint64_t> pf_proj_zerocopy{0};
    std::atomic<uint64_t> pf_proj_scatter{0};
    std::atomic<uint64_t> pf_exec_runs{0};
    std::atomic<uint64_t> pf_exec_experts{0};
    std::atomic<uint64_t> pf_exec_zerocopy{0};
    std::atomic<uint64_t> pf_exec_scatter{0};
    std::atomic<uint64_t> pf_exec_fallback{0};
    std::atomic<uint64_t> pf_exec_saved{0};

    /// 每层「下一步预测会用到的专家」列表，由上一层 arm() 写入、本层 process() 消费。
    /// 用途是**零 I/O 成本**地改进淘汰：预测会用的条目不该被换出去。
    /// 每层**被 arm 的那份预测**（保护集，见 process() 的写入处注释）
    std::vector<std::vector<int32_t>> predicted;
    /// 每层紧邻上一层给出的预测（recall 更高，只作额外淘汰提示）
    std::vector<std::vector<int32_t>> pred_hint;
    /// pred_hist[L] = 给层 L 的所有预测，元素是 (提交它的层号, 专家列表)。
    /// 因为 horizon>1 时同一层会被 K 个不同来源各预测一次（层 L-1 猜它、L-2 也猜它…），
    /// 只留最新那份就没法算 recall(k) —— 所以这里保留全部，到层 L 执行时逐条结算。
    std::vector<std::vector<std::pair<int32_t, std::vector<int32_t>>>> pred_hist;
    std::vector<size_t> pred_hist_len;
    uint64_t recall_hit[9]  = {};
    uint64_t recall_pred[9] = {};
    std::mutex pred_mtx;

    // 整个进程的完整 I/O 计量（主路径 + 预读），见 readv_span。
    std::atomic<uint64_t> io_bytes_all{0};
    /// 预读 publish 时 slot 已不属于本专家的次数（应为 0；非 0 = slot 空间混用）
    std::atomic<uint64_t> n_slot_collision{0};
    /// horizon 被按实际块数夹紧的**本 runtime 实例累计次数**（不是全进程；全进程共享的
    /// 只有下面日志限流用的 static clamp_logs 那 16 条额度）。收尾打 horizon-clamp-summary。
    std::atomic<uint64_t> g_n_horizon_clamped{0};
    /// LLAMA_MOE_VERIFY_SLOT 的自检计数
    std::atomic<int> decode_active{0};
    std::atomic<uint64_t> n_verify_ok{0};
    std::atomic<uint64_t> n_verify_bad{0};
    std::atomic<uint64_t> io_calls_all{0};
    io_direct_stats io_direct;
    // 每张图（round）的起止快照，见 process()。
    bool     io_round_active = false;
    int64_t  io_round_begin_ns = 0;
    q4_self_io io_round_self_start;
    uint64_t io_round_start_pread_calls = 0;
    uint64_t io_round_start_pread_bytes = 0;
    uint64_t io_round_start_copy_bytes = 0;
    uint64_t io_round_start_direct_ok = 0;
    uint64_t io_round_start_direct_fallback = 0;
    uint64_t io_round_start_io_bytes = 0;
    uint64_t io_round_start_io_calls = 0;
    uint64_t last_io_bytes = 0;
    uint64_t last_io_calls = 0;
    int64_t last_io_flush_ns = now_ns();
    // 「图执行期间的专家管理耗时」累计，见 add_process_ns。
    std::atomic<int64_t> process_ns{0};
    // 诊断：把 process() 内部再拆三层，用来定位「记账 3.5 → 19.5 ms」那笔异常。
    // 三者的和是 process_ns 的子集，差值就是其余部分（分配、淘汰、统计等）。
    std::atomic<int64_t> readids_ns{0};
    std::atomic<int64_t> install_ns{0};
    std::atomic<int64_t> writeids_ns{0};
    // 诊断：各层「用到的专家并集」大小之和（= 图里真正要做的 (行,专家) matvec 次数）。
    // 用来区分 ε 是「按并集大小（kernel 次数）」还是「按字节」增长。
    std::atomic<int64_t> unique_sum{0};
    // 诊断：逐层 miss 累计（只统计 decode 步）。用来判断「每层均匀 1.x 个」还是
    // 「少数层很多」—— 前者意味着 40 次串行等待，后者只需解决几层。
    std::vector<uint64_t> miss_per_layer;
    /// miss 在 selected_experts（按分数降序）里的**位置**直方图。
    /// 用来判断能否用「固定尾部预留」代替排序：
    /// 若 miss 集中在末尾几位，就把末尾几位划成第二组，求和顺序不变（可保逐字节一致）。
    /// A2：每层 MoE 的 n_expert_used 里，**末尾**这么多位置允许延后读取。
    ///
    /// 动机：miss 高度集中在分数顺序的末尾（实测 0:0.03 ... 7:0.22）。把这些位置
    /// 的缺失专家延后到「前面那些已驻留专家算完之后」再读，读就与 GPU 计算重叠了。
    /// 固定按位置切（而不是按是否驻留排序切）能保持求和顺序不变 → 输出逐字节一致。
    int32_t matmul_split = 0;

    /// 每层被延后读取的 (expert, slot)，由 phase A 写入、phase B 消费。
    std::vector<std::vector<pending_install>> deferred;

    uint64_t miss_pos[16] = {};
    uint64_t miss_pos_steps = 0;
    uint64_t miss_per_layer_steps = 0;
    int64_t last_process_ns = 0;
    // pmgmt 子项增量基线：只在 flush_ubatch() 里读/更新，与 last_process_ns 同一位置。
    int64_t last_install_ns = 0;
    int64_t last_readids_ns = 0;
    int64_t last_writeids_ns = 0;
    uint64_t last_flush_idx = 0;
    // 预读诊断字段的增量基线，见 flush_ubatch。
    uint64_t last_arm_skipped = 0;
    uint64_t last_wait_count = 0;
    int64_t  last_wait_ns = 0;
    uint64_t last_pred_read = 0;
    uint64_t last_pf_hits = 0;
    uint64_t last_pf_pub = 0;
    uint64_t last_pf_proj_runs = 0;
    uint64_t last_pf_proj_syscalls = 0;
    int32_t  k8_backings = 8;
    int32_t  shrunk_pf_cap = 8;
    bool     spec_demote_enabled = false;

    explicit impl(const llama_model & model) :
        model(model),
        n_expert((int32_t) model.hparams.n_expert),
        n_slots(model.moe_slot_bank_size()),
        layers(model.layers.size()),
        predicted(model.layers.size()),
        pred_hint(model.layers.size()),
        deferred(model.layers.size()),
        miss_per_layer(model.layers.size(), 0),
        userdata(model.layers.size()) {
        k8_backings = moe_k8_backings();
        {
            const char * s = std::getenv("LLAMA_MOE_SHRUNK_PF_CAP");
            shrunk_pf_cap = (s && *s) ? std::max(0, std::atoi(s)) : 8;
            const char * demote = std::getenv("LLAMA_MOE_SPEC_DEMOTE");
            spec_demote_enabled = demote && demote[0] != '\0' && std::strcmp(demote, "0") != 0 &&
                                  std::strcmp(demote, "false") != 0 && std::strcmp(demote, "off") != 0;
        }
        dynamic_window = model.moe_dynamic_window();
        if (dynamic_window && !model.moe_claim_dynamic_context()) {
            throw std::runtime_error("dynamic MoE window supports only one live context per model");
        }
        // If the constructor throws after the arena has published model->.dec
        // pointers, ~impl() does not run (the object was never constructed) and
        // member destruction would free the arena first, leaving dangling
        // pointers in the model.  This guard clears them during unwinding.
        struct construction_guard {
            impl * self;
            bool active = true;
            ~construction_guard() {
                if (active && self->dynamic_window) {
                    self->lookahead.stop();
                    self->clear_model_dec_pointers();
                    self->free_arenas();
                    self->model.moe_release_dynamic_context();
                }
            }
            void dismiss() { active = false; }
        } guard{this};
        // llama_moe_slot_runtime is only instantiated for non-MTP contexts (see llama-context.cpp).
        // Skip trailing nextn_predict_layers (MTP blocks) so we do not allocate unused decode windows
        // or DSP mappings for layers never executed by the main decoder graph.
        const size_t n_active_moe_layers =
            (model.hparams.nextn_predict_layers > 0 && model.hparams.nextn_predict_layers < model.layers.size())
                ? model.layers.size() - model.hparams.nextn_predict_layers
                : model.layers.size();
        for (size_t il = 0; il < n_active_moe_layers; ++il) {
            auto & state = layers[il];
            const auto & layer = model.layers[il];

            const int32_t pf_bind_slots = model.moe_prefill_bank_slots();
            bind(state, layer.ffn_gate_up_exps, pf_bind_slots);
            bind(state, layer.ffn_gate_exps,    pf_bind_slots);
            bind(state, layer.ffn_up_exps,      pf_bind_slots);
            bind(state, layer.ffn_down_exps,    pf_bind_slots);

            if (state.bindings.empty()) {
                continue;
            }
            if (!layer.ffn_down_exps ||
                (!layer.ffn_gate_up_exps && (!layer.ffn_gate_exps || !layer.ffn_up_exps))) {
                throw std::runtime_error(format("incomplete MoE slot bindings for layer %zu", il));
            }

            state.enabled = true;
            if (first_moe_layer < 0) first_moe_layer = (int) il;
            moe_log("MOE-LAYER il=%zu enabled=%d width=%d first=%d", il, (int) layers[(size_t) il].enabled,
                    (int) (il < layer_width.size() ? layer_width[(size_t) il] : 0), first_moe_layer);
            finalize_pack(state);
            state.tiled = get_tiled_span(state.bindings, state.pack_order, state.pack_path);
            if (state.tiled.stride) {
                state.pack_bytes = state.tiled.stride;
            }
            state.slot_to_expert.assign(n_slots, kSlotFree);
            state.expert_to_slot.assign(n_expert, kSlotFree);
            state.expert_to_pos.resize((size_t) n_expert);
            for (int32_t expert = 0; expert < n_expert; ++expert) {
                state.expert_to_pos[(size_t) expert] = expert;
            }
            if (const std::vector<int32_t> * order = model.moe_experts_order(state.bindings[0].entry->layer)) {
                if (order->size() != (size_t) n_expert) {
                    throw std::runtime_error(format(
                        "MoE expert order for layer %d has %zu entries, expected %d",
                        state.bindings[0].entry->layer, order->size(), n_expert));
                }
                state.expert_to_pos = *order;
            }
            state.protected_experts.assign(n_expert, 0);
            state.pinned_experts.assign(n_expert, 0);
            state.slot_age.assign(n_slots, 0);
            // window_start 不在这里算 —— decode_window 要到 resolve_decode_window()
            // 才确定，此处还是 0。在那边统一赋值，否则所有层会共用窗口起点 [0, W)，
            // 层间互相覆盖（曾经的实际 bug）。
            userdata[il] = { nullptr, (int) il };
            n_enabled++;
            last_moe_layer = (int) il;
            if (state.pack_ok) {
                n_pack_ok++;
            }
            for (const auto & b : state.bindings) {
                if (b.tensor && b.tensor->view_src) {
                    shared_bank = true;
                    break;
                }
            }
        }
        size_t stride0 = 0;
        if (last_moe_layer >= 0) {
            stride0 = layers[(size_t) last_moe_layer].pack_bytes;
            for (const auto & layer : layers) {
                if (layer.enabled && layer.pack_bytes > 0) {
                    stride0 = layer.pack_bytes;
                    break;
                }
            }
        }
        // Experts loading preadv's the packed expert span straight into its slot, which requires both a
        // packed layout and CPU-addressable slot tensors. Do not guess either, and do not silently fall
        // back to an upload path: private Metal buffers (non-unified memory) expose tensor->data as a
        // virtual address that is not writable from the CPU.
        for (const auto & layer : layers) {
            if (layer.enabled && !layer.pack_ok) {
                throw std::runtime_error(
                    "MoE experts layer is not packed; preadv loading requires gate/up/down contiguous per expert");
            }
            for (const auto & b : layer.bindings) {
                if (!b.tensor->buffer || !ggml_backend_buffer_is_host_addressable(b.tensor->buffer)) {
                    throw std::runtime_error(format(
                        "MoE slot tensor '%s' is not CPU-addressable; preadv loading requires host-visible slots",
                        ggml_get_name(b.tensor)));
                }
            }
        }

        moe_log("init pack=%s pack_layers=%d/%d bank=%d shared=%s experts=%d io_threads=%d stride0=%zu preadv=on park_window=%s",
            n_pack_ok == n_enabled && n_enabled > 0 ? "on" : (n_pack_ok > 0 ? "partial" : "off"),
            n_pack_ok, n_enabled, (int) n_slots, shared_bank ? "on" : "off",
            (int) n_expert, moe_ssd_io_threads(), stride0,
            park_window_enabled() ? "on" : "off");

        // recall(k) 的预测历史：按层存「谁在哪层提交的预测」，到该层执行时逐条结算。
        // 在 init() 里定容，避免塞进 ctor 的初始化列表（那边字段顺序很挤，加一项会触发 -Wreorder-ctor）。
        pred_hist.assign(layers.size(), {});
        pred_hist_len.assign(layers.size(), 0);

        if (moe_o_direct_want()) {
            std::string probe_path;
            for (const auto & st : layers) {
                if (!st.enabled) continue;
                probe_path = !st.dec_pack_path.empty() ? st.dec_pack_path : st.pack_path;
                if (!probe_path.empty()) break;
            }
            if (!probe_path.empty() && probe_o_direct(probe_path)) {
                g_o_direct_ok.store(true, std::memory_order_relaxed);
            }
        }

        // 预读必须先 init：resolve_decode_window() 要用 lookahead.enabled/depth 算
        // prefetch_slots（缓存+预读的分区宽度）。这里曾经把 init 放在 resolve 之后，
        // 导致 lookahead 还没就绪时读到 depth=0 -> prefetch_slots=0 -> 窗口
        // 只分配缓存区、预读永远写不进去（usedpf=0，decode 慢约 18%）。
        lookahead.init((int32_t) n_slots, n_expert, last_moe_layer,
            [this](int layer, int expert, int slot, bool to_window, llama_moe::slot_manager::ticket request) {
                if (direct_prefetch) return prefetch_direct_expert(layer, expert);
                if (to_window && layers[(size_t) layer].manager) return install_managed_prefetch(layer, expert, request);
                if (to_window) {
                    return install_prefetch_into_window(layer, expert);
                }
                read_expert_directv(layers[(size_t) layer], expert, slot);
                return lookahead_expert_prefetch::read_result::published;
            }, handoff_trace.enabled() ? &handoff_trace : nullptr);
        lookahead.read_batch_fn = [this](const std::vector<lookahead_expert_prefetch::task> & batch) {
            return install_prefetch_batch(batch);
        };
        resolve_decode_window();
        k8_split_layers = k8_split_layers_from_env(layers.size());
        fixedva_layers = read_fixedva_layers_env();
        if (!fixedva_layers.empty()) {
            moe_log("fixedva: B fixed-VA enabled for %zu layer(s); ownership_group forced to 1",
                    fixedva_layers.size());
        }
        ownership_group = resolve_ownership_group();
        n_arena_groups = (int32_t) ((model.layers.size() + (size_t) ownership_group - 1) / (size_t) ownership_group);
        layer_arena.assign(model.layers.size(), -1);
        layer_generation.assign(model.layers.size(), 0);
        fallback_active.clear(); fallback_active.resize(model.layers.size());
        fallback_pool.clear();
        window_arenas.clear();
        window_arenas.resize((size_t) n_arena_groups);
        {
            const char * e = std::getenv("LLAMA_MOE_MATMUL_SPLIT");
            matmul_split = e ? std::atoi(e) : 0;
            if (matmul_split > 0) {
                moe_log("matmul-split: 末尾 %d 个位置的缺失专家延后读取（读与算重叠）",
                        (int) matmul_split);
            }
        }

        const char * baseless = std::getenv("LLAMA_MOE_BASELESS_POOL");
        if (baseless && !strcmp(baseless, "1")) {
            init_global_slot_pool();
        }
        init_shared_decode();

        chunk_paging_init_config();
        // Keep the shared bank as the startup path on memory-constrained devices.
        // Decide before creating any per-layer arena or binding decode tensors.
        if (chunk_paging && default_global && shared_bank && !(model.moe_prefill_bank_slots() < n_slots)) {
            const int64_t available_kib = pressure_read_avail_kb();
            size_t base_bytes = 0;
            for (const int32_t il : chunk_paging_layers) {
                const int32_t slots = layer_width[il] / k8_backings * chunk_paging_base_chunks;
                base_bytes += layer_window_bytes_per_slot(il) * slots;
            }
            const int64_t reserve_kib = std::max<int64_t>(chunk_paging_grow_floor_kb,
                    (int64_t) moe_chunk_paging_grow_high_mb() * 1024);
            if (available_kib < reserve_kib + (int64_t) ((base_bytes + 1023) / 1024)) {
                suspended_base_bytes = base_bytes;
                suspended_layer_width = layer_width;
                suspended_decode_window = decode_window;
                suspended_prefetch = prefetch_slots;
                suspended_rows = window_max_rows;
                configured_prefetch = prefetch_slots;
                chunk_paging = false;
                decode_window = 0;
                prefetch_slots = 0;
                window_max_rows = 1;
                lookahead.drain();
                lookahead.enabled = false;
                lookahead.window_mode = false;
                moe_log("decode-cache: shared bank selected at startup, MemAvailable=%lld KiB",
                        (long long) available_kib);
            }
        }
        // decode 窗口那一套绑定要等 resolve_decode_window() —— 它依赖 shared_bank
        // 和 last_moe_layer，两者都在上面的层循环里才确定。
        if (decode_window > 0) {
            if (dynamic_window) {
                try {
                    build_arenas();
                    if (!chunk_paging_auto_byte_gate()) {
                        // The probe above built the base-only paging layout. Its
                        // real get_size values leave no growth chunk under the
                        // byte/map budget, so keep the ordinary full per-layer
                        // window instead of letting init_chunk_paging() throw.
                        // free_arenas() is the same teardown path used when an
                        // arena build fails; rebuild before binding dec tensors.
                        chunk_paging = false;
                        default_global = false;
                        chunk_paging_global_pool = false;
                        chunk_pool_share_slots = false;
                        global_spare_target = 0;
                        advance_spare = false;
                        audit_spare = false;
                        clear_chunk_paging_state();
                        clear_model_dec_pointers();
                        free_arenas();
                        build_arenas();
                        moe_log("chunk-paging: auto byte gate failed; rebuilt the per-layer window");
                    }
                    configured_prefetch = prefetch_slots;
                    moe_log("decode-cache: dynamic arenas %.2f MiB (width=%d K=%d, ownership_group=%d, groups=%d)",
                            window_bytes / 1024.0 / 1024.0, (int) decode_window, (int) prefetch_slots,
                            (int) ownership_group, (int) n_arena_groups);
                } catch (const std::exception & e) {
                    moe_log("decode-cache: dynamic arena allocation failed: %s", e.what());
                    // 分页依赖 per-layer arena + dec 绑定；arena 没了就不能继续
                    // 静默退回共享 bank —— 那样 chunk_paging 仍为真、
                    // chunk_paging_layers 非空，而 window_arenas 已被 free_arenas()
                    // 清空，init_chunk_paging() 会先下标访问空 vector 再越界。
                    // 显式 paging 是用户要求：明确报错；自动选择的 paging 是默认
                    // 便利路径：同步关掉 paging，让 pager/pool/压力控制器都不初始化，
                    // 继续走共享 bank。
                    clear_model_dec_pointers();
                    free_arenas();
                    decode_window = 0;
                    prefetch_slots = 0;
                    lookahead.window_mode = false;
                    disable_chunk_paging_after_window_loss(
                        std::string("dynamic arena construction failed: ") + e.what(), "arena failure");
                }
            }
            std::string fail;
            if (decode_window > 0 && !bind_decode_tensors(fail)) {
                // 绑不上就退回共享 bank（那是正确路径），但必须**大声**报出来 ——
                // 静默回退会让人以为窗口生效了，测出来的数是假的。
                moe_log("decode-cache: 绑定失败，回退到共享 bank（窗口关闭）。原因: %s",
                        fail.c_str());
                for (auto & st : layers) {
                    st.dec_bindings.clear();
                    st.dec_pack_order.clear();
                    st.dec_pack_ok = false;
                }
                clear_model_dec_pointers();
                free_arenas();
                decode_window = 0;
                prefetch_slots = 0;
                lookahead.window_mode = false;
                // 与上面的 arena 构建失败同一处理：分页依赖每层 arena + dec 绑定，
                // 绑定失败后 window_arenas 已被释放、窗口已关。显式 paging 明确报错，
                // 自动选择的 paging 同步关闭（否则 init_chunk_paging() 会在空
                // window_arenas 上取下标）。
                disable_chunk_paging_after_window_loss(
                    "decode tensor binding failed: " + fail, "binding failure");
            } else if (decode_window > 0) {
                moe_log("decode-cache: %d 层绑定 decode 张量（每层 %d = cache %d + prefetch %d slot，pack %s）",
                        (int) std::count_if(layers.begin(), layers.end(),
                            [](const layer_state & st) { return !st.dec_bindings.empty(); }),
                        (int) (decode_window + prefetch_slots), (int) decode_window,
                        (int) prefetch_slots, layers[0].dec_pack_ok ? "ok" : "off");
            }
        }
        // chunk 分页：arena 与 dec binding 都已就绪，只保留 base chunk 的显式映射，
        // 然后建 pager。失败直接抛（init 明确拒绝，不静默降级）。
        init_chunk_paging();
        init_chunk_pool();
        init_k8_reclaim();
        sweep_init();
        prewarm_init();
        // 必须在 prewarm_init() 之后：pins 会影响「最坏并集还装不装得下」。
        resolve_live_union_rows();
        try { init_slot_managers(); init_io_admission(); init_h1_front(); init_prefetch_refresh(); }
        catch (...) { lookahead.stop(); if (io_budget) io_budget->close(); throw; }
        init_shared_pf_routes();
        if (const char * prof = std::getenv("LLAMA_MOE_SLAB_PROFILE")) {
            if (!strcmp(prof, "memory")) fallback_width_profile = 16;
            else if (!strcmp(prof, "balanced")) fallback_width_profile = 24;
            else if (!strcmp(prof, "throughput")) fallback_width_profile = 32;
        }
        prefill_bank_bytes = model.moe_prefill_bank_bytes();
        {
            if (const char * pv = std::getenv("LLAMA_MOE_SLAB_POOL_PRELOW_MB")) {
                if (*pv) pool_prelow_mb = std::max(0, std::atoi(pv));
            }
            if (const char * rv = std::getenv("LLAMA_MOE_SLAB_RESTORE_STEP_MB")) {
                if (*rv) restore_step_mb = std::max(0, std::atoi(rv));
            }
            if (const char * gv = std::getenv("LLAMA_MOE_SLAB_RESTORE_GAP_MS")) {
                if (*gv) restore_gap_ms = std::max(0, std::atoi(gv));
            }
            if (const char * dv = std::getenv("LLAMA_MOE_SLAB_RESTORE_DELAY_MS")) {
                if (*dv) restore_delay_ms = std::max(0, std::atoi(dv));
            }
            if (const char * tv = std::getenv("LLAMA_MOE_SLAB_POOL_TRIM_MB")) {
                if (*tv) pool_trim_mb = std::max(0, std::atoi(tv));
            }
            const char * pp = std::getenv("LLAMA_MOE_SLAB_POOL_PREALLOC");
            const char * bb = std::getenv("LLAMA_MOE_SLAB_POOL_BUDGET_MB");
            const int want = (pp && *pp) ? std::atoi(pp) : 0;
            int budget_mb = 0;
            if ((!bb || !*bb) && fallback_width_profile > 0) {
                // profile 预设：目标 8 层深度（小窗口 ≈ 完整窗口/40 * W/full）。
                const int64_t full = decode_window + prefetch_slots;
                const int64_t est = (int64_t) (window_bytes >> 20) * fallback_width_profile /
                        std::max<int64_t>(1, (int64_t) layers.size() * full) * 8;
                budget_mb = (int) std::min<int64_t>(512, std::max<int64_t>(96, est));
            } else if (bb && *bb) {
                if (!strcmp(bb, "auto")) {
                    // 默认预算：完整窗口的 4%，clamp 到 [96, 512] MiB。
                    budget_mb = (int) std::min<int64_t>(512, std::max<int64_t>(96,
                            (int64_t) (window_bytes >> 20) * 4 / 100));
                } else {
                    budget_mb = std::atoi(bb);
                }
            }
            if (want > 0) {
                prealloc_pool_generic(want);
            } else if (budget_mb > 0) {
                prealloc_pool_budget(budget_mb);
            }
            pool_target_depth = (int32_t) fallback_pool.size();
            if (budget_mb > 0 && want > 0 && !fallback_pool.empty()) {
                // PREALLOC 只决定初始深度；BUDGET 决定预扩目标。
                const size_t one = fallback_pool.front()->bytes;
                const size_t budget = (size_t) budget_mb << 20;
                pool_target_depth = (int32_t) std::min<size_t>(64, std::max<size_t>(1, budget / std::max<size_t>(1, one)));
            }
            pool_base_depth = (int32_t) fallback_pool.size();
        }
        if (moe_resize_profile()) {
            resize_phase_acc prof;
            prof.begin_ns = now_ns();
            prof.from_w = decode_window;
            prof.to_w   = decode_window;
            prof.alloc_bytes = window_bytes;
            prof.ownership_group = ownership_group;
            prof.groups_total = n_arena_groups;
            prof.groups_rebuilt = n_arena_groups;
            prof.layers_rebuilt = (int32_t) std::count_if(layers.begin(), layers.end(),
                    [](const layer_state & st) { return st.enabled; });
            // 初始化不是一次 resize：阶段计时字段保持 -1，只有字节账本有意义。
            prof.total_ns = -1;
            log_resize_profile("init", dynamic_window ? "init-dynamic" : "init-static", prof);
        }
        {
            const char * busy = std::getenv("LLAMA_MOE_TEST_BUSY");
            if (busy && *busy && *busy != '0') {
                decode_active.fetch_add(1, std::memory_order_relaxed);
                moe_log("decode-cache: LLAMA_MOE_TEST_BUSY forced decode_active=1 (release/restore will be rejected)");
            }
        }
        guard.dismiss();
    }

    bool managers_active() const {
        return first_moe_layer >= 0 && layers[(size_t) first_moe_layer].manager != nullptr;
    }

    /// Bind the runtime's decode tensors (model-owned in the old layout,
    /// arena-owned in dynamic mode).  Must run after resolve_decode_window()
    /// sets layer_width, and after a dynamic arena has published its pointers.
    /// P1b：对给定 4 个 family 张量做绑定（不读 model->.dec），用于两阶段发布
    /// 在释放旧 arena 之前预校验。
    void map_k8_bases(moe_window_arena & arena) {
        for (auto & ke : arena.k8_entries) {
            if (ke.base) k8_base[ke.view] = ke.base;
        }
    }

    bool k8_view_live(size_t il) {
        if (chunk_paging && pager && chunk_paging_pl(il) >= 0) {
            return false; // init_chunk_paging requires split peers for every paged layer.
        }
        for (auto & a : window_arenas) {
            if (a && a->k8_view) {
                for (auto & ke : a->k8_entries) if (ke.il == il) return true;
            }
        }
        return false;
    }

    std::vector<ggml_tensor *> * k8_peers_live(size_t il, int fam) {
        // Paging requires one arena per layer. Read its current peers on every
        // lookup so growth and reclamation need no separate cache invalidation.
        if (chunk_paging && pager && chunk_paging_pl(il) >= 0) {
            const auto & arena = window_arenas[il];
            if (arena) {
                for (auto & entry : arena->k8_entries) {
                    if (entry.fam == fam) return &entry.peers;
                }
            }
            return nullptr;
        }
        for (auto & a : window_arenas) {
            if (!a) continue;
            for (auto & ke : a->k8_entries) {
                if (ke.il == il && ke.fam == fam) return &ke.peers;
            }
        }
        return nullptr;
    }

    bool bind_decode_layer_from(size_t il, ggml_tensor * const ts[4], int32_t expect_width,
                                std::string & fail) {
        auto & state = layers[il];
        k8_bind_active = false;
        for (auto & a : window_arenas) if (a) for (auto & ke : a->k8_entries) if (ke.il == il) k8_bind_active = true;
        struct k8_guard { bool & f; ~k8_guard() { f = false; } } k8g{k8_bind_active};
        state.dec_bindings.clear();
        state.dec_pack_order.clear();
        state.dec_bind_fams.clear();
        state.dec_pack_ok = false;
        state.dec_pack_base = 0;
        state.dec_pack_stride = 0;
        state.dec_pack_path.clear();
        static const char * fam_names[4] = { "gate_up", "gate", "up", "down" };
        for (int k = 0; k < 4 && fail.empty(); ++k) {
            if (!ts[k]) {
                continue;
            }
            if (k8_bind_active) {
                if (k == 0 && !k8_view_live(il)) continue;   // split 时 gate_up 无 8 backing；view 可绑定
                auto * vp = k8_peers_live(il, k);
                if (!vp || vp->size() != (size_t) k8_backings) continue;
            }
            try {
                bind(state, ts[k], expect_width, &state.dec_bindings);
                state.dec_bind_fams.push_back(k);
            } catch (const std::exception & e) {
                fail = format("layer %zu family %s: name=%s ne2=%lld nbytes=%zu win=%d :: %s",
                              il, fam_names[k], ggml_get_name(ts[k]),
                              (long long) ts[k]->ne[2], ggml_nbytes(ts[k]),
                              (int) expect_width, e.what());
            }
        }
        if (fail.empty() && state.dec_bindings.empty()) {
            fail = format("layer %zu has no decode tensors", il);
        }
        if (fail.empty()) {
            finalize_pack(state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                          state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path);
        }
        return fail.empty();
    }

    bool bind_decode_tensors(std::string & fail, const std::vector<char> * only = nullptr) {
        fail.clear();
        k8_base.clear();
        for (auto & a : window_arenas) {
            if (a) map_k8_bases(*a);
        }
        const char * fail_bind = std::getenv("LLAMA_MOE_TEST_FAIL_BIND");
        if (fail_bind && *fail_bind && *fail_bind != '0') {
            fail = "LLAMA_MOE_TEST_FAIL_BIND injected failure";
            return false;
        }
        int n_dec = 0;
        for (size_t il = 0; il < model.layers.size() && fail.empty(); ++il) {
            auto & state = layers[il];
            if (!state.enabled) {
                continue;
            }
            if (only && !(*only)[il]) {
                continue;
            }
            state.dec_bindings.clear();
            state.dec_pack_order.clear();
            state.dec_bind_fams.clear();
            state.dec_pack_ok = false;
            state.dec_tiled_fd.store(-1, std::memory_order_release);
            k8_bind_active = false;
            for (auto & a : window_arenas) if (a) for (auto & ke : a->k8_entries) if (ke.il == il) k8_bind_active = true;
            const auto & layer = model.layers[il];
            const std::pair<ggml_tensor *, const char *> fam[4] = {
                { layer.ffn_gate_up_exps_dec, "gate_up" },
                { layer.ffn_gate_exps_dec,    "gate"    },
                { layer.ffn_up_exps_dec,      "up"      },
                { layer.ffn_down_exps_dec,    "down"    },
            };
            for (int k = 0; k < 4 && fail.empty(); ++k) {
                if (!fam[k].first) {
                    continue;
                }
                if (k8_bind_active) {
                    if (k == 0 && !k8_view_live(il)) continue;   // split 时跳过；view 可绑定
                    auto * vp = k8_peers_live(il, k);
                    if (!vp || vp->size() != (size_t) k8_backings) continue;
                }
                try {
                    const int32_t expect = layer_width[il] > 0 ? layer_width[il]
                                                               : decode_window + prefetch_slots;
                    bind(state, fam[k].first, expect, &state.dec_bindings);
                    state.dec_bind_fams.push_back(k);
                } catch (const std::exception & e) {
                    ggml_tensor * t = fam[k].first;
                    fail = format("layer %zu family %s: name=%s ne2=%lld nbytes=%zu "
                                  "win=%d :: %s",
                                  il, fam[k].second, ggml_get_name(t),
                                  (long long) t->ne[2], ggml_nbytes(t),
                                  (int) decode_window, e.what());
                }
            }
            if (k8_bind_active) {
                std::string fs;
                for (int f : state.dec_bind_fams) fs += std::to_string(f) + ",";
                moe_log("K8-BINDFAMS il=%zu fams=[%s] nbind=%zu", il, fs.c_str(), state.dec_bindings.size());
            }
            if (fail.empty() && state.dec_bindings.empty()) {
                fail = format("layer %zu has no decode tensors", il);
            }
            if (fail.empty()) {
                finalize_pack(state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                              state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path);
                // main 的合并 readv 快路径需要 decode 阶段的 tiled 句柄。
                state.dec_tiled = get_tiled_span(state.dec_bindings, state.dec_pack_order, state.dec_pack_path);
                n_dec++;
            }
            if (k8_bind_active && fail.empty()) {
                std::string fs, ns, os;
                for (size_t fi = 0; fi < state.dec_bind_fams.size(); ++fi) {
                    if (!fs.empty()) fs += ",";
                    fs += std::to_string(state.dec_bind_fams[fi]);
                }
                for (const auto & b : state.dec_bindings) {
                    if (!ns.empty()) ns += ",";
                    ns += ggml_get_name(b.tensor);
                }
                for (size_t oi : state.dec_pack_order) {
                    if (!os.empty()) os += ",";
                    os += std::to_string(oi);
                }
                moe_log("K8-BIND il=%zu fams=[%s] names=[%s] order=[%s]", il, fs.c_str(), ns.c_str(), os.c_str());
            }
        }
        if (fail.empty()) {
            recompute_dec_overlaps_prefill();
        }
        return fail.empty();
    }

    /// Compute exact per-layer physical overlap between decode windows and
    /// prefill bank(s) in the same base buffer. Store per-tensor intervals
    /// (never merge across gaps between distinct families or quant groups
    /// sharing one ggml_backend_buffer_t).
    void recompute_dec_overlaps_prefill() {
        std::unordered_map<ggml_backend_buffer_t, std::vector<std::pair<uintptr_t, uintptr_t>>> pf_ranges;
        for (const auto & st : layers) {
            if (!st.enabled) continue;
            for (const auto & b : st.bindings) {
                if (!b.tensor || !b.tensor->buffer || !b.tensor->data) continue;
                const uintptr_t lo = (uintptr_t) b.tensor->data;
                const uintptr_t hi = lo + ggml_nbytes(b.tensor);
                auto & vec = pf_ranges[b.tensor->buffer];
                if (std::find(vec.begin(), vec.end(), std::make_pair(lo, hi)) == vec.end()) {
                    vec.emplace_back(lo, hi);
                }
            }
        }
        int n_dec = 0;
        int n_overlap = 0;
        for (auto & st : layers) {
            if (!st.enabled) continue;
            if (!st.dec_bindings.empty()) n_dec++;
            st.dec_overlaps_prefill = false;
            for (const auto & db : st.dec_bindings) {
                if (!db.tensor || !db.tensor->buffer || !db.tensor->data) continue;
                auto it = pf_ranges.find(db.tensor->buffer);
                if (it == pf_ranges.end()) continue;
                const uintptr_t lo = (uintptr_t) db.tensor->data;
                const uintptr_t hi = lo + ggml_nbytes(db.tensor);
                for (const auto & iv : it->second) {
                    if (lo < iv.second && hi > iv.first) {
                        st.dec_overlaps_prefill = true;
                        break;
                    }
                }
                if (st.dec_overlaps_prefill) break;
            }
            if (st.dec_overlaps_prefill) n_overlap++;
        }
        if (n_overlap > 0) {
            moe_log("decode-cache: phase-reuse overlap=%d/%d layers (%d disjoint layers keep prefill-warm & RAM-hit)",
                    n_overlap, n_dec, n_dec - n_overlap);
        }
    }

    void clear_model_dec_pointers() {
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto & L = const_cast<llama_layer &>(model.layers[il]);
            L.ffn_gate_up_exps_dec = nullptr;
            L.ffn_gate_exps_dec    = nullptr;
            L.ffn_up_exps_dec      = nullptr;
            L.ffn_down_exps_dec    = nullptr;
        }
    }

    int32_t compute_window_max_rows_for(const std::vector<int32_t> & widths, int32_t prefetch) const {
        int32_t cache_min = 0;
        bool have_capacity = false;
        for (size_t il = 0; il < widths.size() && il < layers.size(); ++il) {
            if (!layers[il].enabled || widths[il] <= 0) {
                continue;
            }
            // Unified live-union budgets rows on the whole window minus permanent
            // pins; split/legacy budgets on the cache region only. Preflight,
            // staging and the resolver must use the same rule. A usable==0 layer
            // (e.g. all experts pinned) still limits the batch to one row.
            const int32_t usable = (live_union_active && prefetch_unified)
                    ? std::max<int32_t>(0, widths[il] - (int32_t) std::count(
                            layers[il].pinned_experts.begin(), layers[il].pinned_experts.end(), (uint8_t) 1))
                    : std::max<int32_t>(0, widths[il] - prefetch);
            if (!have_capacity || usable < cache_min) {
                cache_min = usable;
                have_capacity = true;
            }
        }
        if (!have_capacity) {
            cache_min = decode_window;
        }
        const char * rows_env = std::getenv("LLAMA_MOE_WINDOW_MAX_ROWS");
        const int32_t rows_want = std::min(std::max(1, rows_env && *rows_env ? atoi(rows_env) : 1),
                                           llama_moe::kWindowMaxRowsGraphLimit);
        const int32_t n_used = (int32_t) model.hparams.n_expert_used;
        int32_t rows = rows_want;
        while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
            rows--;
        }
        return rows;
    }

    void compute_window_max_rows() {
        window_max_rows = compute_window_max_rows_for(layer_width, prefetch_slots);
    }

    /// 每层窗口当前仍驻留的专家数（expert_to_slot 有效）与窗口宽度。
    /// 用来验证“resize 是否保留热缓存”：旧机制是全量重建，期望驻留数归零。
    void cache_snapshot(std::string & occupied, std::string & widths) const {
        occupied.clear();
        widths.clear();
        for (const auto & st : layers) {
            if (!st.enabled) {
                continue;
            }
            int n_occ = 0;
            for (int32_t slot : st.expert_to_slot) {
                if (slot != kSlotFree) {
                    ++n_occ;
                }
            }
            if (!occupied.empty()) {
                occupied += ',';
                widths += ',';
            }
            occupied += std::to_string(n_occ);
            widths += std::to_string(st.window_width);
        }
    }

    /// 一行 JSONL：阶段耗时 + 字节账本 + 缓存驻留 + 系统侧计数。冷路径才调用。
    void log_resize_profile(const char * ev, const char * tag, resize_phase_acc & p) const {
        const int64_t t_prep = now_ns();
        std::string occ, wns;
        cache_snapshot(occ, wns);
        const long rss = moe_read_proc_value("/proc/self/status", "VmRSS");
        const long avail = moe_read_proc_value("/proc/meminfo", "MemAvailable");
        const long read_bytes = moe_read_proc_value("/proc/self/io", "read_bytes");
        const long rchar = moe_read_proc_value("/proc/self/io", "rchar");
        p.observer_ns = now_ns() - t_prep;
        moe_profile_log(
            "{\"ev\":\"%s\",\"tag\":\"%s\",\"gen\":%llu,\"from_w\":%d,\"to_w\":%d,"
            "\"phases_ns\":{\"drain\":%lld,\"drop_state\":%lld,\"free\":%lld,\"state\":%lld,"
            "\"alloc\":%lld,\"bind\":%lld,\"manager\":%lld,\"publish\":%lld,"
            "\"rollback\":%lld,\"observer\":%lld,\"total\":%lld},"
            "\"bytes\":{\"freed\":%zu,\"alloc\":%zu,\"rollback_freed\":%zu,"
            "\"arena\":%zu,\"prefill_bank\":%zu},\"arena_buft\":\"%s\","
            "\"ownership\":{\"group\":%d,\"groups_total\":%d,\"groups_rebuilt\":%d,"
            "\"layers_rebuilt\":%d,\"atomic\":%d},"
            "\"cache\":{\"occupied\":[%s],\"window_width\":[%s]},"
            "\"sys\":{\"rss_kb\":%ld,\"memavail_kb\":%ld,\"read_bytes\":%ld,\"rchar\":%ld,"
            "\"fds\":%d}}",
            ev, tag,
            (unsigned long long) window_generation, (int) p.from_w, (int) p.to_w,
            (long long) p.drain_ns, (long long) p.drop_state_ns, (long long) p.free_ns,
            (long long) p.state_ns, (long long) p.alloc_ns, (long long) p.bind_ns,
            (long long) p.manager_ns, (long long) p.publish_ns,
            (long long) p.rollback_ns, (long long) p.observer_ns, (long long) p.total_ns,
            p.freed_bytes, p.alloc_bytes, p.rollback_freed_bytes,
            window_bytes,
            prefill_bank_bytes,
            first_arena_buft_name(),
            (int) p.ownership_group, (int) p.groups_total,
            (int) p.groups_rebuilt, (int) p.layers_rebuilt, (int) p.atomic,
            occ.c_str(), wns.c_str(), rss, avail, read_bytes, rchar, moe_count_fds());
    }

    // ── P1b：按层组 ownership 的 arena 管理 ──────────────────────────────
    /// LLAMA_MOE_OWNERSHIP_GROUP = 每多少层共用一个 arena（1=逐层，40=整窗）。
    /// 默认取层数，保持与 P0/P1a 的「整窗一个 arena」行为兼容。
    bool has_k8_split() const {
        return std::find(k8_split_layers.begin(), k8_split_layers.end(), 1) != k8_split_layers.end();
    }

    int32_t resolve_ownership_group() const {
        if (has_k8_split()) return 1;
        // B fixed-VA MVP 按层固定 VA：一个 group 必须正好是一层。
        if (!fixedva_layers.empty()) return 1;
        const char * k8v = std::getenv("LLAMA_MOE_K8_VIEW");
        if (k8v && *k8v && *k8v != '0') return 1;   // K8 view: one backing per layer
        const size_t n = model.layers.size();
        const char * e = std::getenv("LLAMA_MOE_OWNERSHIP_GROUP");
        int32_t g = (e && *e) ? std::atoi(e) : (int32_t) n;
        if (g <= 0) g = (int32_t) n;
        if (g > (int32_t) n) g = (int32_t) n;
        return g;
    }

    size_t group_begin(int32_t g) const { return (size_t) g * (size_t) ownership_group; }
    size_t group_end(int32_t g) const {
        return std::min(model.layers.size(), group_begin(g) + (size_t) ownership_group);
    }
    bool group_has_width(int32_t g) const {
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (layers[il].enabled && il < layer_width.size() && layer_width[il] > 0) {
                return true;
            }
        }
        return false;
    }

    /// B fixed-VA：给一个 group 的 window arena buffer 设置固定 extended VA。
    /// 必须在 buffer 第一次 mmap 之前调用（arena 刚 create、尚未执行 compute）。
    /// 失败时返回 false 并按普通（随机 VA）路径继续；reservation 复用见 fixedva_res。
    bool fixedva_apply_group(moe_window_arena & arena, int32_t g, const char * phase) {
        if (fixedva_layers.empty() || arena.parts.empty()) return true;
        bool any = false;
        for (size_t il = group_begin(g); il < group_end(g); ++il) {
            if (layers[il].enabled && fixedva_layers.count((int32_t) il)) {
                any = true;
                break;
            }
        }
        if (!any) return true;
        if (arena.parts.size() != 1) {
            throw std::runtime_error(format("fixedva: group=%d has %zu parts; single-part arena required (fail closed)",
                    (int) g, arena.parts.size()));
        }
        moe_window_arena::part & p = arena.parts[0];
        if (part_is_multi(p)) {
            // MBUF 上限把大 part 拆成 multi buffer 时，fixed VA 需要覆盖多个 leaf，
            // 当前实现不支持；fail closed（调用方回退到 bank-only）。
            throw std::runtime_error(format("fixedva: group=%d part is split into multi-buffer leaves; unsupported (fail closed)",
                    (int) g));
        }
        const fixedva_procs procs = lookup_fixedva_procs(p.buf);
        if (!procs.reserve || !procs.set) {
            throw std::runtime_error(format("fixedva: group=%d backend has no fixedva procs (fail closed)", (int) g));
        }
        // 必须按 backend 实际 rpcmem 映射大小 reserve：buffer 逻辑大小 132 MiB 会
        // 被对齐成 134 MiB（guard/对齐），reserve 132 而 DSP map 134 会
        // 0x80000583（task-31 根因），随后 op batch map 失败并 reset 0x2e。
        const uint64_t bytes = procs.map_size ? procs.map_size(p.buf)
                                              : (uint64_t) ggml_backend_buffer_get_size(p.buf);
        auto it = fixedva_res.find(g);
        if (it == fixedva_res.end() || it->second.bytes != bytes) {
            if (it != fixedva_res.end()) {
                // 窗口宽度变化：旧 reservation 不再匹配，先释放再重新 reserve。
                procs.unreserve(p.buf, it->second.va, it->second.bytes);
                fixedva_res.erase(it);
            }
            uint64_t va = 0;
            if (!procs.reserve(p.buf, bytes, &va)) {
                throw std::runtime_error(format("fixedva: group=%d reserve failed (%.2f MiB) (fail closed)",
                        (int) g, (double) bytes / 1048576.0));
            }
            it = fixedva_res.emplace(g, fixedva_reservation{va, bytes}).first;
        }
        if (!procs.set(p.buf, it->second.va)) {
            throw std::runtime_error(format("fixedva: group=%d set fixed_va failed (va=0x%llx) (fail closed)",
                    (int) g, (unsigned long long) it->second.va));
        }
        // 预先映射：把 fixed buffer 的 fastrpc/DSP mapping 提前到 init，避免第一个
        // op batch 里同时做第二个 fixed map（task-31：2 个 fixed 时 DSP reset 0x2e）。
        if (procs.premap && !procs.premap(p.buf)) {
            moe_log("fixedva[%s]: group=%d premap failed; falling back to lazy map", phase, (int) g);
        }
        // task-44 根因（2026-11-17）：不要在这里直接 HAP map（旧 PREHAP 路径）。
        // `hapmap` 会在 init/restore 时先做一次 direct HAP_MEM_MAP，而首个 op batch 的
        // fixed_va 路径还会再 map 一次；release 时一次 HAP_MEM_UNMAP 只撤掉一份引用，
        // 导致 restore 用新 fd 在同一 VA premap 失败（fastrpc_mmap err 0x1a）。
        // 正确做法：这里只做 host fastrpc 注册（上面的 premap），fixed HAP map 交给
        // 首个使用该 buffer 的 op batch（lazy fixed path）。B8/B24/B8+3GiB n=64 已验证
        // 无 PREHAP 时 release/restore 全 PASS（hash cc9d542bab25b441、KV equal=1）。
        (void) procs.hapmap;   // proc 保留但不再调用（backend 仍可导出给测试/诊断）
        moe_log("fixedva[%s]: group=%d layer(s) %zu..%zu buffer=%.2f MiB va=0x%llx fixed (same VA reused)",
                phase,
                (int) g, group_begin(g), group_end(g) - 1,
                (double) bytes / 1048576.0, (unsigned long long) it->second.va);
        return true;
    }

    /// task-44：释放 fixed 组前撤销固定 VA 的 DSP 映射（保留 reservation）。
    /// 返回 false 表示“现在不能安全释放”（proc 缺失/映射失败），调用方必须保留
    /// arena —— 不能 free 出 stale HAP 映射，否则 restore 会在同一 VA 上失败。
    bool fixedva_unmap_group(int32_t g) {
        if (fixedva_layers.empty()) return true;
        if (g < 0 || (size_t) g >= window_arenas.size() || !window_arenas[(size_t) g]) return true;
        auto it = fixedva_res.find(g);
        if (it == fixedva_res.end()) return true;   // 该组不是 fixed 组
        moe_window_arena & arena = *window_arenas[(size_t) g];
        if (arena.parts.size() != 1) {
            moe_log("fixedva[release]: group=%d has %zu parts; cannot unmap fixed VA", (int) g, arena.parts.size());
            return false;
        }
        moe_window_arena::part & p = arena.parts[0];
        if (part_is_multi(p)) {
            moe_log("fixedva[release]: group=%d part is split into multi-buffer leaves; keeping arena mapped",
                    (int) g);
            return false;
        }
        const fixedva_procs procs = lookup_fixedva_procs(p.buf);
        if (!procs.unmap) {
            moe_log("fixedva[release]: group=%d backend has no fixedva_unmap proc; keeping arena mapped", (int) g);
            return false;
        }
        if (!procs.unmap(p.buf, it->second.va, it->second.bytes)) {
            moe_log("fixedva[release]: group=%d unmap FAILED va=0x%llx bytes=%.2f MiB; keeping arena mapped",
                    (int) g, (unsigned long long) it->second.va, (double) it->second.bytes / 1048576.0);
            return false;
        }
        moe_log("fixedva[release]: group=%d layer(s) %zu..%zu va=0x%llx unmap ok (reservation kept)",
                (int) g, group_begin(g), group_end(g) - 1, (unsigned long long) it->second.va);
        return true;
    }

    /// 大 part 会被 `ggml_backend_buft_alloc_buffer_n()` 拆成 multi buffer：
    /// `part.buf` 是 wrapper（context 是 multi context，不是 shared_buffer），
    /// 真正持有 DSP 映射的是张量上的 leaf buffer。这里收集这部分 leaf。
    /// 未拆分时返回 {p.buf}。
    static std::vector<ggml_backend_buffer_t> part_leaf_buffers(const moe_window_arena::part & p) {
        std::vector<ggml_backend_buffer_t> out;
        for (const auto * t : p.tensors) {
            if (!t || !t->buffer) continue;
            if (std::find(out.begin(), out.end(), t->buffer) == out.end()) out.push_back(t->buffer);
        }
        if (out.empty() && p.buf) out.push_back(p.buf);
        return out;
    }

    static bool part_is_multi(const moe_window_arena::part & p) {
        if (p.tensors.empty()) return false;
        // 只要任一 tensor 指向 wrapper 之外的 buffer，就是 multi part。
        // 不只看第一个 tensor：空指针/异常布局不能把它误判成单 backing。
        for (const auto * t : p.tensors) {
            if (t && t->buffer && t->buffer != p.buf) return true;
        }
        return false;
    }

    /// task-44/task-48：释放 **非 fixed** extended 组前显式撤销 DSP HAP 映射
    /// （host best-effort，proc 内部会打 heap stats）。旧 backend 无此 proc 时
    /// 保持原行为（只靠 sbuf->unmap()）。fixed 组已由 fixedva_unmap_group 处理。
    /// @param quarantine_premap  teardown 语义（只有 free_arenas 传 true）：
    ///        `part::premap_backing` 的 backing 若 DSP unmap 结果不确定，**不 free**，
    ///        从 part 摘除（intentional process-lifetime leak）。否则随后的 arena
    ///        析构会 `ggml_backend_buffer_free()`，其 `~shared_buffer → unmap()` 只
    ///        重试一次并忽略结果就释放 rpcmem —— DSP 会留下指向已释放内存的
    ///        stale mapping（UAF/ABA）。
    /// @param quarantined  可选输出：本次被摘除（未 free）的 premap backing 数量。
    bool extended_unmap_group(int32_t g, bool quarantine_premap = false, size_t * quarantined = nullptr) {
        if (g < 0 || (size_t) g >= window_arenas.size() || !window_arenas[(size_t) g]) return true;
        if (fixedva_res.count(g)) return true;   // fixed 组走 fixedva_unmap_group
        moe_window_arena & arena = *window_arenas[(size_t) g];
        bool ok = true;
        for (size_t pi = 0; pi < arena.parts.size(); ++pi) {
            auto & p = arena.parts[pi];
            if (!p.buf) continue;                // 空 part（create() 跳过 tensors.empty()）
            if (p.unmap_done) continue;          // 幂等：同一 part 只撤一次 DSP 映射
            if (part_trace_enabled()) {
                const ggml_backend_buffer_type_t bt = ggml_backend_buffer_get_type(p.buf);
                moe_log("PART-TRACE unmap g=%d pi=%zu buf=%p tensors=%zu bytes=%zu buft=%s"
                        " first_tensor_buf=%p first_data=%p multi=%d",
                        (int) g, pi, (void *) p.buf, p.tensors.size(), p.bytes,
                        bt ? ggml_backend_buft_name(bt) : "null",
                        p.tensors.empty() ? nullptr : (void *) p.tensors[0]->buffer,
                        p.tensors.empty() ? nullptr : p.tensors[0]->data,
                        (int) part_is_multi(p));
            }
            bool part_ok = true;
            const std::vector<ggml_backend_buffer_t> leaves = part_leaf_buffers(p);
            for (size_t li = 0; li < leaves.size(); ++li) {
                ggml_backend_buffer_t leaf = leaves[li];
                if (p.unmap_leaves.done(leaf)) {
                    continue;  // 已在更早的安全点成功撤销
                }
                const bool was_failed = p.unmap_leaves.failed(leaf);
                const int fail_group = test_unmap_fail_group();
                const bool inject = test_unmap_fail_enabled() &&
                        (fail_group < 0 || g == fail_group) &&
                        pi == test_unmap_fail_part() && li == test_unmap_fail_leaf() &&
                        (test_unmap_fail_persist() || !was_failed);
                if (inject) {
                    moe_log("extended_unmap: TEST-INJECT group=%d pi=%zu leaf=%zu buf=%p persistent=%d; "
                            "pretending ext_unmap failed",
                            (int) g, pi, li, (void *) leaf, (int) test_unmap_fail_persist());
                    p.unmap_leaves.mark_failed(leaf);
                    part_ok = false;
                    continue;
                }
                const fixedva_procs procs = lookup_fixedva_procs(leaf);
                if (!procs.ext_unmap) {
                    // 旧 backend：保持 sbuf->unmap() 行为，不需要显式动作。
                    p.unmap_leaves.mark_done(leaf);
                    continue;
                }
                if (procs.ext_unmap(leaf)) {
                    p.unmap_leaves.mark_done(leaf);
                    if (was_failed) {
                        moe_log("extended_unmap: group=%d pi=%zu leaf=%zu retry ok", (int) g, pi, li);
                    }
                    continue;
                }
                p.unmap_leaves.mark_failed(leaf);
                moe_log("extended_unmap: group=%d pi=%zu leaf=%zu buf=%p ext_unmap failed (will retry)",
                        (int) g, pi, li, (void *) leaf);
                part_ok = false;
            }
            // 只有全部 leaf 成功才标记 part 完成；失败时保留 failed leaf 身份，
            // 让 drop/free_arenas 的下一次安全点只重试失败的 leaf。
            p.unmap_done = part_ok;
            if (part_ok) continue;
            if (quarantine_premap && p.premap_backing) {
                // Fail closed：DSP 侧是否还映射着这个 backing 无法确认。
                // 单 backing：只摘除这一条（同组其它 part 仍按既有规则释放）。
                // 带 part 索引是给设备 runner 的：它把连续完全相同的 K8-PREMAP 行判成
                // 重复写（bad_runs），同一 group 多条同尺寸 backing 失败时不能撞行。
                if (part_is_multi(p)) {
                    // 正常不可达：premap 建立处已拒绝 split backing。若仍发生，
                    // 不能只摘一个 leaf（multi wrapper 是唯一 owner），只能整体保留。
                    k8_premap_log("K8-PREMAP teardown: group=%d part=%zu size=%zu split part has failed leaf(s); "
                            "keeping whole part mapped (intentional leak, no UAF)", (int) g, pi, p.bytes);
                } else {
                    k8_premap_log("K8-PREMAP teardown: group=%d part=%zu size=%zu premapped backing unmap uncertain; "
                            "detaching (intentional leak, no UAF)", (int) g, pi, p.bytes);
                }
                if (chunk_paging) paging_quarantined_bytes += p.bytes;
                p.buf = nullptr;
                p.premap_backing = false;
                if (quarantined) ++*quarantined;
            } else {
                moe_log("extended_unmap: group=%d part=%zu has failed leaf(s); will retry at next safe point, "
                        "otherwise destruction falls back to sbuf->unmap",
                        (int) g, pi);
            }
            ok = false;
        }
        return ok;
    }

    /// 按当前 layer_width 建全部组 arena；失败时清空并抛出（init 的 bank-only 回退
    /// 由调用方处理）。调用前 ownership_group 已确定。
    void build_arenas() {
        window_arenas.clear();
        layer_arena.assign(model.layers.size(), -1);
        window_bytes = 0;
        n_arena_groups = (int32_t) ((model.layers.size() + (size_t) ownership_group - 1) / (size_t) ownership_group);
        window_arenas.clear();
        window_arenas.resize((size_t) n_arena_groups);
        try {
            for (int32_t g = 0; g < n_arena_groups; ++g) {
                if (!group_has_width(g)) {
                    continue;
                }
                window_arenas[(size_t) g] = moe_window_arena::create(
                        model, layer_width, prefetch_slots, group_begin(g), group_end(g), true, false,
                        &k8_split_layers, chunk_paging, chunk_slots,
                        chunk_paging_base_chunks);
                if (!window_arenas[(size_t) g]) {
                    continue;
                }
                fixedva_apply_group(*window_arenas[(size_t) g], g, "init");
                window_bytes += window_arenas[(size_t) g]->bytes;
                for (size_t il = group_begin(g); il < group_end(g); ++il) {
                    if (layers[il].enabled && layer_width[il] > 0) {
                        layer_arena[il] = g;
                    }
                }
            }
        } catch (...) {
            window_arenas.clear();
            window_bytes = 0;
            layer_arena.assign(model.layers.size(), -1);
            throw;
        }
        // Strict B preflight: a requested fixed layer must have a live arena and a
        // reservation. This turns silent bank fallback into a hard failure for
        // acceptance runs; default remains off.
        const char * strict = std::getenv("LLAMA_MOE_FIXEDVA_STRICT");
        if (strict && *strict && *strict != '0' && !fixedva_layers.empty()) {
            for (int32_t il : fixedva_layers) {
                if (il < 0 || (size_t) il >= layers.size()) {
                    throw std::runtime_error(format("fixedva-strict: invalid layer %d", (int) il));
                }
                const int32_t g = layer_arena[(size_t) il];
                if (g < 0 || (size_t) g >= window_arenas.size() || !window_arenas[(size_t) g]) {
                    throw std::runtime_error(format("fixedva-strict: layer %d has no arena", (int) il));
                }
                if (fixedva_res.find(g) == fixedva_res.end()) {
                    throw std::runtime_error(format("fixedva-strict: group %d has no reservation", (int) g));
                }
            }
        }
    }

    void free_arenas() {
        // task-44：fixed 组必须先撤销 DSP HAP 映射（保留 reservation），再 free arena；
        // 否则 reserved VA 上残留旧映射，后续 restore/remap 会失败。teardown 路径
        // （bank-only drop / resize / ctx 销毁）即使 unmap 失败也继续释放，避免泄漏。
        bool quarantined = false;
        if (!fixedva_layers.empty()) {
            for (int32_t g = 0; g < (int32_t) window_arenas.size(); ++g) {
                if (!window_arenas[(size_t) g]) continue;
                if (!fixedva_unmap_group(g)) {
                    // Fail closed: do NOT free a buffer whose DSP fixed-VA mapping
                    // could not be removed. Destroying it would leave the DSP with a
                    // stale mapping and allow UAF/ABA on the next same-VA restore.
                    // Quarantine the arena (intentional process-lifetime leak) and
                    // preserve the reservation; teardown safety > reclaim here.
                    moe_log("fixedva: free_arenas group=%d unmap failed; quarantining arena (leak, no UAF)", (int) g);
                    window_arenas[(size_t) g].release();
                    quarantined = true;
                }
            }
        }
        if (quarantined) {
            moe_log("fixedva: teardown quarantined arena(s); DSP-backed memory intentionally not freed");
        }
        free_chunk_pool();
        // task-48：teardown 时也显式 unmap 非 fixed extended 组（旧 backend no-op）。
        // K8-PREMAP：opt-in 预映射的 backing 若 unmap 结果不确定，摘除而不 free
        // （fail closed）。构造失败（ctor guard）与正常析构（~impl / drop）都走这里；
        // premap 关闭时没有任何 part 带该标记，行为与 v1 之前完全一致。
        size_t premap_quarantined = 0;
        int unmap_passes = 1;
        if (const char * v = std::getenv("LLAMA_MOE_TEST_UNMAP_PASSES")) {
            const int n = std::atoi(v);
            if (n > 1) unmap_passes = n;
        }
        if (unmap_passes > 1) {
            moe_log("extended_unmap: TEST unmap_passes=%d (partial-failure retry check)", unmap_passes);
        }
        for (int pass = 0; pass < unmap_passes; ++pass) {
            for (int32_t g = 0; g < (int32_t) window_arenas.size(); ++g) {
                if (!window_arenas[(size_t) g]) continue;
                extended_unmap_group(g, true, &premap_quarantined);
            }
        }
        if (premap_quarantined) {
            k8_premap_log("K8-PREMAP teardown quarantined=%zu backing(s); DSP-backed memory intentionally not freed",
                    premap_quarantined);
        }
        // B fixed-VA：释放 arena 前先归还 VA reservation（有 buffer 才能调 DSP unreserve）。
        if (!fixedva_res.empty()) {
            size_t skipped_unreserve = 0;
            for (auto & kv : fixedva_res) {
                const int32_t g = kv.first;
                if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g] &&
                    !window_arenas[(size_t) g]->parts.empty()) {
                    auto & p = window_arenas[(size_t) g]->parts[0];
                    if (!part_is_multi(p)) {
                        const fixedva_procs procs = lookup_fixedva_procs(p.buf);
                        if (procs.unreserve) {
                            procs.unreserve(p.buf, kv.second.va, kv.second.bytes);
                            continue;
                        }
                    }
                }
                // 没有可用的单 backing buffer 可调 unreserve：账本仍必须清掉
                // （arena 即将销毁），但这是进程级 VA reservation 泄漏，明确记录。
                ++skipped_unreserve;
            }
            if (skipped_unreserve) {
                moe_log("fixedva: teardown dropped %zu reservation(s) without unreserve "
                        "(part absent/multi or proc missing); process-level VA reservation may leak",
                        skipped_unreserve);
            }
            fixedva_res.clear();
        }
        window_arenas.clear();
        fallback_active.clear(); fallback_active.resize(layers.size());
        fallback_pool.clear();
        window_bytes = 0;
        if (!layer_arena.empty()) {
            layer_arena.assign(layer_arena.size(), -1);
        }
    }

    const char * first_arena_buft_name() const {
        for (const auto & a : window_arenas) {
            if (a && !a->parts.empty() && a->parts[0].buft) {
                return ggml_backend_buft_name(a->parts[0].buft);
            }
        }
        return "none";
    }

    /// 每层每 slot 的窗口字节（用 prefill tensor 的 nbytes/ne[2] 估算），
    /// 只用于「先分配还是先释放」的内存决策，不参与精确账本。
    size_t layer_window_bytes_per_slot(size_t il) const {
        size_t total = 0;
        const auto & L = model.layers[il];
        const ggml_tensor * ts[4] = { L.ffn_gate_up_exps, L.ffn_gate_exps, L.ffn_up_exps, L.ffn_down_exps };
        for (const ggml_tensor * t : ts) {
            if (!t || t->ne[2] <= 0) {
                continue;
            }
            total += ggml_nbytes(t) / (size_t) t->ne[2];
        }
        return total;
    }

    /// P1b：resize 前预检 slot-manager 预算（persistent pins + 最坏选中 ≤ 新 cache）。
    /// 避免「发布新窗口后才在 init_slot_managers 抛异常 → 整窗退 bank-only」的事务漏洞。
    bool manager_budget_ok(const std::vector<char> & affected,
                           const std::vector<int32_t> & target, int32_t staged_prefetch,
                           std::string & why) const {
        why.clear();
        if (!slot_manager_enabled() || matmul_split > 0) {
            return true;
        }
        // W0 -> positive grow: OLD decode_window can be 0 while target widths are
        // valid, so the preflight must validate the target, not the old window.
        // Same capacity rule as the staging/init gates: unified live-union may use
        // the whole staged window (c+K), split/legacy only the cache region.
        auto usable_of = [&](int32_t w) {
            return (live_union_active && prefetch_unified) ? w : std::max<int32_t>(0, w - staged_prefetch);
        };
        int32_t cache_min = 0;
        bool have_capacity = false;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            const int32_t w = affected[il] ? target[il] : (il < layer_width.size() ? layer_width[il] : 0);
            // Pins are permanent only in the unified live-union capacity model;
            // in the legacy split model the per-layer check below rejects the
            // pin+worst budget against the cache region instead.
            const int32_t pins = (live_union_active && prefetch_unified)
                    ? (int32_t) std::count(layers[il].pinned_experts.begin(),
                                           layers[il].pinned_experts.end(), (uint8_t) 1)
                    : 0;
            const int32_t usable = std::max<int32_t>(0, usable_of(w) - pins);
            if (!have_capacity || usable < cache_min) {
                cache_min = usable;
                have_capacity = true;
            }
        }
        if (!have_capacity) {
            cache_min = decode_window;
        }
        const char * rows_env = std::getenv("LLAMA_MOE_WINDOW_MAX_ROWS");
        const int32_t rows_want = std::min(std::max(1, rows_env && *rows_env ? atoi(rows_env) : 1),
                                           llama_moe::kWindowMaxRowsGraphLimit);
        const int32_t n_used = (int32_t) model.hparams.n_expert_used;
        int32_t rows = rows_want;
        while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
            rows--;
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            // The new row limit is global: validate unchanged layers too, using
            // their current width (an unchanged pinned layer can become illegal
            // when another layer's grow lifts the global row limit).
            const int32_t w = affected[il] ? target[il] : (il < layer_width.size() ? layer_width[il] : 0);
            const int32_t persistent = (int32_t) std::count(
                    layers[il].pinned_experts.begin(), layers[il].pinned_experts.end(), (uint8_t) 1);
            const int32_t worst_selected = std::min(n_expert - persistent, rows * n_used);
            const int32_t cache = usable_of(w);
            if (persistent + worst_selected > cache) {
                why = format("layer %zu: persistent %d + worst selected %d > cache %d",
                             il, persistent, worst_selected, cache);
                return false;
            }
        }
        return true;
    }

    /// Free the current decode arena and all runtime state that points into it.
    /// The caller must guarantee that no decode is in flight.  This publishes a
    /// valid bank-only configuration before returning; it never leaves dangling
    /// model->.dec pointers.
    /// Drop one layer's runtime state (manager/cache/bindings/dec pointers) without
    /// touching other layers or other groups' arenas.  Caller must hold the safety
    /// guarantee (drained lookahead, no decode in flight).
    void drop_layer_state_locked(size_t il) {
        auto & st = layers[il];
        if (!st.enabled) {
            return;
        }
        std::lock_guard<std::mutex> lk(st.mutex);
        if (st.manager) {
            st.manager->release_selected();
            st.manager->reset_binding();
            st.manager.reset();
        }
        clear_layer_cache(st);
        st.dec_bindings.clear();
        st.dec_pack_order.clear();
        st.dec_pack_ok = false;
        st.dec_tiled_fd.store(-1, std::memory_order_release);
        st.dec_pack_base = 0;
        st.dec_pack_stride = 0;
        st.dec_pack_path.clear();
        st.window_start = 0;
        st.window_width = 0;
        st.slot_to_expert.assign(n_slots, kSlotFree);
        st.slot_age.assign(n_slots, 0);
        st.expert_to_slot.assign(n_expert, kSlotFree);
        st.protected_experts.assign(n_expert, 0);
        st.requests.clear();
        st.slab_released = false;
        // P1b：arena 换掉后，旧组里被重建层的 prewarm 落位记录必须移除；
        // 否则首次进入窗口时 publish_prewarm_placed() 只重挂整数映射、不重读字节，
        // 会把新 arena 的空槽当成预热点（静默读错权重）。
        if (!prewarm_placed.empty()) {
            prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
                [&](const prewarm_place & p) { return p.layer == (int) il; }), prewarm_placed.end());
            // prewarm_ready=false 可能表示「本轮的 placement 已被消费/清缓存」，
            // 删掉一层后不能把它重新置 true（否则下一次窗口会重挂被淘汰的旧 slot）。
            prewarm_ready = prewarm_ready && !prewarm_placed.empty();
        }
    }

    void clear_layer_dec_pointers(size_t il) {
        auto & L = const_cast<llama_layer &>(model.layers[il]);
        L.ffn_gate_up_exps_dec = nullptr;
        L.ffn_gate_exps_dec    = nullptr;
        L.ffn_up_exps_dec      = nullptr;
        L.ffn_down_exps_dec    = nullptr;
    }

    void drop_decode_window_locked(resize_phase_acc * prof = nullptr) {
        int64_t t_phase = prof ? now_ns() : 0;
        // Always drain: lookahead and prefill workers may be touching dec_bindings
        // or the arena even when the managed slot-manager path is disabled.
        // Releasing the backing buffer before they stop is a use-after-free.
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        if (prof) {
            prof->drain_ns = now_ns() - t_phase;
            t_phase = now_ns();
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            drop_layer_state_locked(il);
            // The pool owns shared_chunks. Bank-only execution must not use
            // slot owners or reservations from the window being destroyed.
            auto & st = layers[il];
            st.shared_chunks.fill(nullptr);
            st.shared_reservation.fill(0);
            st.shared_binding_base = 0;
            st.placement_classes = nullptr;
            st.k8_missing = 0;
            st.k8_group_width = 0;
            st.cold_offers.clear();
            st.shared_shortages = 0;
            st.needs_spare = false;
            if (il < layer_generation.size()) {
                ++layer_generation[il];
            }
        }
        clear_model_dec_pointers();
        if (prof) {
            prof->drop_state_ns = now_ns() - t_phase;
            t_phase = now_ns();
        }
        const size_t freed_bytes = window_bytes;
        for (auto & a : fallback_active) a.reset();
        fallback_pool.clear();
        free_arenas();
        if (prof) {
            prof->free_ns = now_ns() - t_phase;
            prof->freed_bytes = freed_bytes;
            prof->ownership_group = ownership_group;
            prof->groups_total = n_arena_groups;
            prof->groups_rebuilt = n_arena_groups;
            prof->layers_rebuilt = (int32_t) layers.size();
        }
        if (freed_bytes) {
            moe_log("decode-cache: released decode arenas %.2f MiB", freed_bytes / 1024.0 / 1024.0);
        }
        decode_window = 0;
        prefetch_slots = 0;
        window_max_rows = 1;
        layer_width.assign(layers.size(), 0);
        // refresh_far/near in process() does not re-check window_mode and calls
        // arm_refreshed()->enqueue_fn; after the managers are gone that would
        // dereference a null st.manager.  Static W0 is rejected at init for the
        // same reason, so a dynamic shrink must disable refresh permanently
        // (a later grow keeps the simpler non-refresh prefetch path).
        if (lookahead.refresh) {
            lookahead.refresh = false;
            moe_log("decode-cache: prefetch-refresh disabled after window drop");
        }
        lookahead.window_mode = false;
        prewarm_ready = false;
        prewarm_placed.clear();
        // Predictions and deferred installs refer to the old arena/slots.
        // Workers are drained above and no decode is active, so it is safe to
        // drop them before the next resize publishes a new generation.
        {
            std::lock_guard<std::mutex> lk(pred_mtx);
            for (auto & v : predicted) v.clear();
            for (auto & v : pred_hint) v.clear();
            for (auto & v : pred_hist) v.clear();
        }
        for (auto & v : deferred) v.clear();
        ++window_generation;
    }

    /// Per-layer runtime resize.  `widths` is indexed by model layer and must
    /// contain exactly model.layers.size() entries; disabled entries are
    /// ignored.  All enabled entries must be positive, or all zero (bank-only).
    bool resize_decode_window_layers(const std::vector<int32_t> & widths) {
        if (pool_enabled() && std::any_of(fallback_active.begin(), fallback_active.end(),
                                          [](const std::unique_ptr<moe_window_arena> & a) { return a != nullptr; })) {
            moe_log("decode-cache: resize rejected while slab fallback pool is active; restore first");
            return false;
        }
        if (!dynamic_window) {
            moe_log("decode-cache: resize rejected (LLAMA_MOE_DYNAMIC_WINDOW is off)");
            return false;
        }
        std::lock_guard<std::mutex> lk(resize_mutex);
        if (cur.n_layers > 0) {
            moe_log("decode-cache: resize rejected (decode state is active)");
            return false;
        }
        std::vector<uint8_t> enabled_layers(layers.size(), 0);
        for (size_t il = 0; il < layers.size(); ++il) {
            enabled_layers[il] = layers[il].enabled ? 1 : 0;
        }
        const int32_t n_used = (int32_t) model.hparams.n_expert_used;
        const auto plan = llama_moe::config::validate_layer_resize_widths(widths, enabled_layers, n_used, 1024);
        switch (plan.status) {
            case llama_moe::config::layer_resize_status::err_size_mismatch:
                moe_log("decode-cache: resize rejected (got %zu widths, expected %zu)",
                        widths.size(), layers.size());
                return false;
            case llama_moe::config::layer_resize_status::err_negative:
                moe_log("decode-cache: resize rejected (negative width %d at layer %zu)",
                        (int) plan.bad_width, plan.bad_layer);
                return false;
            case llama_moe::config::layer_resize_status::err_mixed_zero:
                moe_log("decode-cache: resize rejected (mixed zero/non-zero layer widths)");
                return false;
            case llama_moe::config::layer_resize_status::ok_bank_only: {
                if (decode_window == 0) {
                    return true;
                }
                resize_phase_acc prof;
                const bool prof_on = moe_resize_profile();
                if (prof_on) {
                    prof.begin_ns = now_ns();
                    prof.from_w = decode_window;
                }
                moe_log("decode-cache: resize %d -> 0 (bank-only)", (int) decode_window);
                drop_decode_window_locked(prof_on ? &prof : nullptr);
                const int64_t t_pub = prof_on ? now_ns() : 0;
                moe_log("decode-cache: bank-only published (generation %llu)",
                        (unsigned long long) window_generation);
                if (prof_on) {
                    prof.publish_ns = now_ns() - t_pub;
                    prof.to_w = 0;
                    prof.total_ns = now_ns() - prof.begin_ns;
                    log_resize_profile("resize", "shrink-bank-only", prof);
                }
                return true;
            }
            case llama_moe::config::layer_resize_status::ok_positive:
                break;
        }

        const std::vector<int32_t> & want = plan.clamped;
        const int32_t max_w = plan.max_w;
        if (configured_prefetch <= 0) {
            configured_prefetch = model.moe_prefetch_slots();
        }
        const int32_t K = std::max(0, configured_prefetch);
        bool changed = (int32_t) decode_window != max_w || prefetch_slots != K;
        for (size_t il = 0; il < layers.size() && !changed; ++il) {
            if (layers[il].enabled && il < layer_width.size() && layer_width[il] != want[il] + K) {
                changed = true;
            }
        }
        if (!changed) {
            return true;
        }

        // ── P1b：按层组增量 resize ────────────────────────────────────────
        // 旧实现靠 drop_decode_window_locked() 里的 lookahead.drain() 保证没有
        // 预读 worker 还在写 arena；P1b 不再整窗 drop，必须在改动任何 arena 前
        // 自己 drain，否则可能在释放/重绑定时与在飞 I/O 竞争（UAF）。
        const int64_t t_drain = now_ns();
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        const int64_t drain_ns = now_ns() - t_drain;

        // target[il] = cache 宽度 + K；只重建受影响层所在的组，未受影响的组
        // 保留自己的 buffer/映射/slot 缓存。
        std::vector<int32_t> target(layers.size(), 0);
        std::vector<char> affected(layers.size(), 0);
        int32_t n_layers_rebuilt = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            const int32_t t = want[il] + K;
            target[il] = t;
            const int32_t cur = (il < layer_width.size()) ? layer_width[il] : 0;
            if (cur != t || (il < layer_arena.size() && layer_arena[il] < 0)) {
                affected[il] = 1;
                ++n_layers_rebuilt;
            }
        }
        std::set<int32_t> rebuild_groups;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!affected[il]) {
                continue;
            }
            int32_t g = (il < layer_arena.size() && layer_arena[il] >= 0)
                        ? layer_arena[il]
                        : (int32_t) (il / (size_t) std::max(1, (int) ownership_group));
            rebuild_groups.insert(g);
        }
        // arena 是组级替换：组内**所有** enabled 层都必须 drop/rebind，否则未改
        // 宽度的层的 dec_bindings 会指向已释放的旧 arena（UAF）。
        n_layers_rebuilt = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            if (affected[il]) {
                // already
            } else if (il < layer_arena.size() && layer_arena[il] >= 0 &&
                       rebuild_groups.count(layer_arena[il])) {
                affected[il] = 1;
            }
            if (affected[il]) {
                ++n_layers_rebuilt;
            }
        }
        if (n_layers_rebuilt == 0 && (int32_t) decode_window == max_w && prefetch_slots == K) {
            return true;
        }

        resize_phase_acc prof;
        const bool prof_on = moe_resize_profile();
        if (prof_on) {
            prof.begin_ns = now_ns() - drain_ns;
            prof.drain_ns = drain_ns;
            prof.from_w = decode_window;
            prof.ownership_group = ownership_group;
            prof.groups_total = n_arena_groups;
            prof.groups_rebuilt = (int32_t) rebuild_groups.size();
            prof.layers_rebuilt = n_layers_rebuilt;
        }
        moe_log("decode-cache: resize layers max %d -> %d (K=%d), ownership_group=%d, "
                "rebuild %d group(s)/%d layer(s), generation %llu",
                (int) decode_window, (int) max_w, (int) K, (int) ownership_group,
                (int) rebuild_groups.size(), (int) n_layers_rebuilt,
                (unsigned long long) (window_generation + 1));

        // 1) 先分配新组 arena：失败时旧窗口原样保留（P1b 的原子性要求）。
        std::vector<int32_t> new_widths(layers.size(), 0);
        for (size_t il = 0; il < layers.size(); ++il) {
            new_widths[il] = affected[il] ? target[il] : layer_width[il];
        }
        if (prof_on) {
            std::string mgr_why;
            if (!manager_budget_ok(affected, target, K, mgr_why)) {
                moe_log("decode-cache: resize rejected before allocation: %s; keeping old window",
                        mgr_why.c_str());
                prof.to_w = decode_window;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "manager-rejected-keep-old", prof);
                return false;
            }
        } else {
            std::string mgr_why;
            if (!manager_budget_ok(affected, target, K, mgr_why)) {
                moe_log("decode-cache: resize rejected before allocation: %s; keeping old window",
                        mgr_why.c_str());
                return false;
            }
        }

        // 1) 决定「先分配后释放（局部、原子）」还是「先释放后分配（全窗/内存不足）」：
        //    - 全窗重建（ownership_group=层数，或重建覆盖所有组）沿用旧机制路径，
        //      否则会同时持有 2× 窗口（vivo 15GB 装不下，实测会被 LMKD 杀掉）；
        //    - 局部重建时，若估计新增字节 + 2 GiB 余量超过 MemAvailable，也先释放，
        //      并在 JSONL 里记 atomic=0，避免把非原子路径当原子证据。
        const bool full_rebuild = rebuild_groups.size() == (size_t) n_arena_groups;
        size_t old_rebuild_bytes = 0;
        for (int32_t g : rebuild_groups) {
            if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g]) {
                old_rebuild_bytes += window_arenas[(size_t) g]->bytes;
            }
        }
        size_t new_est_bytes = 0;
        for (int32_t g : rebuild_groups) {
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (layers[il].enabled && new_widths[il] > 0) {
                    new_est_bytes += layer_window_bytes_per_slot(il) * (size_t) new_widths[il];
                }
            }
        }
        new_est_bytes += new_est_bytes / 64; // ~2% 对齐/guard 余量
        const long avail_kb = moe_read_proc_value("/proc/meminfo", "MemAvailable");
        // 原子路径要**同时持有旧组 + 新组**，所需额外内存是整份 new_est（不是差值）。
        const double new_est_mb = (double) new_est_bytes / (1024.0 * 1024.0);
        const bool allow_atomic = !full_rebuild &&
                (avail_kb < 0 || new_est_mb + 2048.0 <= (double) (avail_kb / 1024));
        prof.atomic = allow_atomic ? 1 : 0;

        std::map<int32_t, std::unique_ptr<moe_window_arena>> new_arenas;
        size_t freed_bytes = 0;
        int64_t t_phase = prof_on ? now_ns() : 0;

        if (!allow_atomic) {
            // 先释放受影响组/层（旧窗口这一步就没了；失败则退回 bank-only）。
            for (int32_t g : rebuild_groups) {
                for (size_t il = group_begin(g); il < group_end(g); ++il) {
                    if (!affected[il]) {
                        continue;
                    }
                    drop_layer_state_locked(il);
                    clear_layer_dec_pointers(il);
                }
                if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g]) {
                    freed_bytes += window_arenas[(size_t) g]->bytes;
                    window_arenas[(size_t) g].reset();
                }
            }
            window_bytes = 0;
            for (const auto & a : window_arenas) {
                if (a) {
                    window_bytes += a->bytes;
                }
            }
            if (prof_on) {
                prof.free_ns = now_ns() - t_phase;
                prof.freed_bytes = freed_bytes;
                t_phase = now_ns();
            }
        }

        const int64_t t_alloc = prof_on ? now_ns() : 0;
        try {
            for (int32_t g : rebuild_groups) {
                bool any = false;
                for (size_t il = group_begin(g); il < group_end(g); ++il) {
                    if (layers[il].enabled && new_widths[il] > 0) {
                        any = true;
                        break;
                    }
                }
                if (!any) {
                    new_arenas[g] = nullptr;
                    continue;
                }
                new_arenas[g] = moe_window_arena::create(
                        model, new_widths, K, group_begin(g), group_end(g),
                        allow_atomic ? false : true, /*is_resize=*/true);
                if (!new_arenas[g]) {
                    throw std::runtime_error("empty group arena");
                }
                fixedva_apply_group(*new_arenas[g], g, "resize");
            }
        } catch (const std::exception & e) {
            const auto recovery = llama_moe::config::classify_resize_failure_recovery(allow_atomic);
            moe_log("decode-cache: resize allocation failed: %s (%s)", e.what(),
                    recovery == llama_moe::config::resize_failure_recovery::keep_old_window
                        ? "keeping old window" : "old window already released");
            if (prof_on) {
                prof.alloc_ns = now_ns() - t_alloc;
            }
            if (recovery == llama_moe::config::resize_failure_recovery::keep_old_window) {
                // 两阶段发布：create(publish=false) 没有改 model->.dec / runtime 状态，
                // 旧窗口的指针、映射、缓存全部原样保留。
                if (prof_on) {
                    prof.to_w = decode_window;
                    prof.total_ns = now_ns() - prof.begin_ns;
                    log_resize_profile("resize", "alloc-failed-keep-old", prof);
                }
                return false;
            }
            const int64_t t_rb = prof_on ? now_ns() : 0;
            drop_decode_window_locked();
            if (prof_on) {
                prof.rollback_ns = now_ns() - t_rb;
                prof.to_w = 0;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "alloc-failed-bank-only", prof);
            }
            return false;
        }
        if (prof_on) {
            prof.alloc_ns = now_ns() - t_alloc;
            for (const auto & kv : new_arenas) {
                if (kv.second) {
                    prof.alloc_bytes += kv.second->bytes;
                }
            }
        }

        // 1.5) 局部事务：在释放旧组之前完成「新张量绑定」和「slot_manager 构造」，
        //      任何一步失败都恢复旧绑定字段/指针并保留旧窗口（bind/manager 也不
        //      再是发布后的不可回滚点）。
        struct staged_layer {
            std::vector<binding> bindings;
            std::vector<size_t> pack_order;
            bool pack_ok = false;
            size_t pack_base = 0, pack_stride = 0;
            std::string pack_path;
            std::unique_ptr<llama_moe::slot_manager> manager;
            int32_t width = 0;
            std::vector<int32_t> slot_to_expert;
            std::vector<uint64_t> slot_age;
            std::vector<llama_moe::slot_manager::result> requests;
        };
        struct saved_layer {
            std::vector<binding> bindings;
            std::vector<size_t> pack_order;
            bool pack_ok = false;
            size_t pack_base = 0, pack_stride = 0;
            std::string pack_path;
            std::vector<int> dec_bind_fams;
        };
        std::map<size_t, staged_layer> staged;
        std::map<size_t, saved_layer> saved_old;
        int64_t stage_bind_ns = -1, stage_mgr_ns = -1;
        bool staged_ok = false;
        if (allow_atomic) {
            // 无分配回滚：catch 里必须先恢复旧 binding 字段，再做任何可能抛异常的诊断
            // 字符串/日志（bad_alloc 时恢复本身不能再分配）。
            bool restored = false;
            auto restore_saved = [&]() noexcept {
                if (restored) {
                    return;
                }
                restored = true;
                for (auto & kv : saved_old) {
                    try {
                        auto & st = layers[kv.first];
                        st.dec_bindings = std::move(kv.second.bindings);
                        st.dec_bind_fams = std::move(kv.second.dec_bind_fams);
                        st.dec_pack_order = std::move(kv.second.pack_order);
                        st.dec_pack_ok = kv.second.pack_ok;
                        st.dec_pack_base = kv.second.pack_base;
                        st.dec_pack_stride = kv.second.pack_stride;
                        st.dec_pack_path = std::move(kv.second.pack_path);
                    } catch (...) {
                        // move 到已有对象不应分配；真抛也只能放弃该层恢复。
                    }
                }
            };
            std::string why;
            bool ok = true;
            const int64_t t_bind = prof_on ? now_ns() : 0;
            try {
            std::map<size_t, std::array<ggml_tensor *, 4>> new_ts;
            for (const auto & kv : new_arenas) {
                if (!kv.second) {
                    continue;
                }
                for (const auto & e : kv.second->entries) {
                    new_ts[e.il][(size_t) e.fam] = e.t;
                }
            }
            const int32_t rows_new = compute_window_max_rows_for(new_widths, K);
            for (size_t il = 0; il < layers.size() && ok; ++il) {
                if (!layers[il].enabled || !affected[il]) {
                    continue;
                }
                auto & st = layers[il];
                saved_old[il] = saved_layer{ st.dec_bindings, st.dec_pack_order, st.dec_pack_ok,
                                             st.dec_pack_base, st.dec_pack_stride, st.dec_pack_path , st.dec_bind_fams};
                if (!bind_decode_layer_from(il, new_ts[il].data(), target[il], why)) {
                    ok = false;
                    break;
                }
                auto & sc = staged[il];
                sc.bindings = st.dec_bindings;
                sc.pack_order = st.dec_pack_order;
                sc.pack_ok = st.dec_pack_ok;
                sc.pack_base = st.dec_pack_base;
                sc.pack_stride = st.dec_pack_stride;
                sc.pack_path = st.dec_pack_path;
                sc.width = target[il];
                const size_t capacity = (size_t) std::max(n_slots, target[il]);
                sc.slot_to_expert.assign(capacity, kSlotFree);
                sc.slot_age.assign(capacity, 0);
                st.requests.resize((size_t) n_expert);
                sc.requests = st.requests;
            }
            stage_bind_ns = prof_on ? now_ns() - t_bind : -1;
            const int64_t t_mgr = prof_on ? now_ns() : 0;
            if (ok && slot_manager_enabled() && decode_window > 0 && matmul_split == 0) {
                for (size_t il = 0; il < layers.size() && ok; ++il) {
                    if (!layers[il].enabled || !affected[il]) {
                        continue;
                    }
                    auto m = make_slot_manager(il, target[il], K, rows_new, why);
                    if (!m) {
                        ok = false;
                        break;
                    }
                    staged[il].manager = std::move(m);
                }
            }
            stage_mgr_ns = prof_on ? now_ns() - t_mgr : -1;
            } catch (const std::bad_alloc &) {
                ok = false;
                restore_saved();
                why = "staging bad_alloc";
            } catch (const std::exception & e) {
                ok = false;
                restore_saved();
                try { why = format("staging exception: %s", e.what()); } catch (...) { why = "staging exception"; }
            } catch (...) {
                ok = false;
                restore_saved();
                why = "staging exception (unknown)";
            }
            if (!ok) {
                restore_saved();
                moe_log("decode-cache: staged resize failed: %s; keeping old window", why.c_str());
                if (prof_on) {
                    prof.bind_ns = stage_bind_ns;
                    prof.manager_ns = stage_mgr_ns;
                    prof.to_w = decode_window;
                    prof.total_ns = now_ns() - prof.begin_ns;
                    log_resize_profile("resize", "staged-failed-keep-old", prof);
                }
                return false;
            }
            staged_ok = true;
        }

        // 2) 发布：局部路径先切换 model->.dec 到新张量（两阶段），再释放旧组；
        //    未受影响的层/组完全不动。
        if (allow_atomic) {
            for (const auto & kv : new_arenas) {
                if (kv.second) {
                    kv.second->publish_dec_pointers(model);
                }
            }
        }
        decode_window = max_w;
        prefetch_slots = K;
        int64_t t_pub = prof_on ? now_ns() : 0;
        if ((int32_t) window_arenas.size() < n_arena_groups) {
            window_arenas.resize((size_t) n_arena_groups);
        }
        for (int32_t g : rebuild_groups) {
            if (allow_atomic) {
                for (size_t il = group_begin(g); il < group_end(g); ++il) {
                    if (!affected[il]) {
                        continue;
                    }
                    // 只清 runtime 状态；model->.dec 已由新 arena 的 create() 指向新张量。
                    drop_layer_state_locked(il);
                    auto it = staged.find(il);
                    if (it != staged.end()) {
                        auto & sc = it->second;
                        auto & st2 = layers[il];
                        st2.dec_bindings = std::move(sc.bindings);
                        st2.dec_pack_order = std::move(sc.pack_order);
                        st2.dec_pack_ok = sc.pack_ok;
                        st2.dec_pack_base = sc.pack_base;
                        st2.dec_pack_stride = sc.pack_stride;
                        st2.dec_pack_path = std::move(sc.pack_path);
                        // commit 只做 noexcept move：requests/slot 数组已在 staging 预分配。
                        st2.slot_to_expert = std::move(sc.slot_to_expert);
                        st2.slot_age = std::move(sc.slot_age);
                        st2.requests = std::move(sc.requests);
                        if (sc.manager) {
                            st2.manager = std::move(sc.manager);
                        }
                    }
                }
                if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g]) {
                    freed_bytes += window_arenas[(size_t) g]->bytes;
                    window_arenas[(size_t) g].reset();
                }
            }
            window_arenas[(size_t) g] = std::move(new_arenas[g]);
        }
        if (allow_atomic && prof_on) {
            prof.free_ns = now_ns() - t_pub;
            prof.freed_bytes = freed_bytes;
        }
        if (prof_on) {
            t_phase = now_ns();
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled || !affected[il]) {
                continue;
            }
            layer_width[il] = target[il];
            layers[il].window_start = 0;
            layers[il].window_width = target[il];
            layers[il].slab_released = false;
            if (!staged_ok) {
                const size_t capacity = (size_t) std::max(n_slots, target[il]);
                layers[il].slot_to_expert.assign(capacity, kSlotFree);
                layers[il].slot_age.assign(capacity, 0);
            }
        }
        for (int32_t g = 0; g < n_arena_groups; ++g) {
            const bool have = (size_t) g < window_arenas.size() && window_arenas[(size_t) g] != nullptr;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!layers[il].enabled) {
                    continue;
                }
                layer_arena[il] = (have && new_widths[il] > 0) ? g : -1;
            }
        }
        window_bytes = 0;
        for (const auto & a : window_arenas) {
            if (a) {
                window_bytes += a->bytes;
            }
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].enabled && affected[il] && il < layer_generation.size()) {
                ++layer_generation[il];
            }
        }
        compute_window_max_rows();
        resolve_live_union_rows();   // resize/fallback 收缩+恢复后按当前物理容量重算
        ++window_generation;
        if (prof_on) {
            if (prof.free_ns < 0) {
                // 非原子路径没有单独的 free 窗口时（理论上不会到这里）才兜底。
                prof.free_ns = now_ns() - t_phase;
                prof.freed_bytes = freed_bytes;
            }
            t_phase = now_ns();
        }

        // 3) 只 bind/初始化受影响的层；未受影响的层保留原 binding/manager/cache。
        //    原子路径已在发布前完成绑定/manager（staged_ok），这里只处理非原子路径。
        if (staged_ok) {
            if (prof_on) {
                prof.bind_ns = stage_bind_ns;
                prof.manager_ns = stage_mgr_ns;
                t_phase = now_ns();
            }
            lookahead.window_mode = prefetch_slots > 0;
        } else {
        std::string fail;
        if (!bind_decode_tensors(fail, &affected)) {
            moe_log("decode-cache: partial resize bind failed: %s; dropping to bank-only", fail.c_str());
            if (prof_on) {
                prof.bind_ns = now_ns() - t_phase;
            }
            const int64_t t_rb = prof_on ? now_ns() : 0;
            drop_decode_window_locked();
            if (prof_on) {
                prof.rollback_ns = now_ns() - t_rb;
                prof.to_w = 0;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "bind-failed", prof);
            }
            return false;
        }
        if (prof_on) {
            prof.bind_ns = now_ns() - t_phase;
            t_phase = now_ns();
        }
        lookahead.window_mode = prefetch_slots > 0;
        try {
            init_slot_managers(&affected);
        } catch (const std::exception & e) {
            moe_log("decode-cache: partial resize manager init failed: %s; dropping to bank-only", e.what());
            if (prof_on) {
                prof.manager_ns = now_ns() - t_phase;
            }
            const int64_t t_rb = prof_on ? now_ns() : 0;
            drop_decode_window_locked();
            if (prof_on) {
                prof.rollback_ns = now_ns() - t_rb;
                prof.to_w = 0;
                prof.total_ns = now_ns() - prof.begin_ns;
                log_resize_profile("resize", "manager-failed", prof);
            }
            return false;
        }
        if (prof_on) {
            prof.manager_ns = now_ns() - t_phase;
            t_phase = now_ns();
        }
        }
        moe_log("decode-cache: window %d (K=%d, rows<=%d) published, %.2f MiB in %d arenas, "
                "rebuilt %d layer(s), generation %llu",
                (int) decode_window, (int) prefetch_slots, (int) window_max_rows,
                window_bytes / 1024.0 / 1024.0, (int) n_arena_groups, (int) n_layers_rebuilt,
                (unsigned long long) window_generation);
        if (prof_on) {
            prof.publish_ns = now_ns() - t_phase;
            prof.to_w = decode_window;
            prof.total_ns = now_ns() - prof.begin_ns;
            log_resize_profile("resize", "published", prof);
        }
        return true;
    }

    void recompute_window_bytes() {
        size_t mapped = 0;
        for (const auto & a : window_arenas) {
            if (a) {
                mapped += a->bytes;
            }
        }
        for (const auto & a : fallback_active) {
            if (a) {
                mapped += a->bytes;
            }
        }
        for (const auto & a : fallback_pool) {
            if (a) {
                mapped += a->bytes;
            }
        }
        if (chunk_paging) {
            // ROADMAP §4.3：window_bytes 是"配置全窗字节"（llama_moe_decode_window_bytes /
            // moe-window-resize / check-w80-pressure 依赖它）；paging 的当前映射量单列。
            // 半全局池的 chunk 在 init 就常驻映射，所以恒计入 mapped
            // （v1：free 只 unassign，不 unmap/free；trim 未实现）。
            chunk_paging_mapped_bytes = mapped + chunk_pool_bytes;
            window_bytes = chunk_paging_full_bytes;
            return;
        }
        window_bytes = mapped;
    }

    using k8_sparse_bind_fn = bool (*)(ggml_tensor *, ggml_tensor **, int32_t);

    static k8_sparse_bind_fn k8_sparse_bind(ggml_tensor * t) {
        auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        return reg ? (k8_sparse_bind_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_slab_bind_sparse") : nullptr;
    }

    void init_k8_reclaim() {
        const char * cfg = std::getenv("LLAMA_MOE_K8_RECLAIM");
        if (!cfg || !*cfg || *cfg == '0') return;
        if (!dynamic_window ||
            decode_window <= 0 || ownership_group != 1 || !fixedva_layers.empty() ||
            matmul_split > 0 || slot_manager_enabled() || !prefetch_unified) {
            throw std::runtime_error("K8 reclaim requires dynamic per-layer ownership and legacy unified slots");
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!k8_split_layers[il]) continue;
            auto & arena = window_arenas[il];
            auto & st = layers[il];
            if (arena) {
                for (const auto & part : arena->parts) {
                    if (part_is_multi(part)) {
                        throw std::runtime_error(format("K8 reclaim layer %zu: part is split into multi-buffer leaves; "
                                "single-backing parts required", il));
                    }
                }
            }
            if (k8_view_live(il) || !arena || arena->k8_entries.size() != 3 || st.dec_bindings.size() != 3) {
                throw std::runtime_error(format("K8 reclaim layer %zu requires three live split families", il));
            }
            const int32_t per = (int32_t) arena->k8_entries[0].view->ne[2];
            for (const auto & ke : arena->k8_entries) {
                if (ke.peers.size() != (size_t) k8_backings || !k8_sparse_bind(ke.view)) {
                    throw std::runtime_error("K8 reclaim requires sparse Hexagon bindings on every family");
                }
            }
            std::vector<ggml_backend_buffer_t> backings((size_t) k8_backings);
            for (size_t g = 0; g < backings.size(); ++g) {
                auto * buf = arena->k8_entries[0].peers[g]->buffer;
                const auto procs = lookup_fixedva_procs(buf);
                if (!buf || !procs.ext_unmap || !procs.ext_prepare ||
                    std::find(backings.begin(), backings.begin() + g, buf) != backings.begin() + g) {
                    throw std::runtime_error("K8 reclaim requires eight independent DSP backings and explicit unmap");
                }
                backings[g] = buf;
                for (const auto & ke : arena->k8_entries) {
                    if (ke.peers[g]->buffer != buf || ke.peers[g]->ne[2] != per) {
                        throw std::runtime_error("K8 reclaim requires one packed backing per group");
                    }
                }
            }
            st.k8_group_width = per;
            st.k8_backings = k8_backings;
            k8_reclaim_layers.push_back(il);
            moe_log("K8-RECLAIM init layer=%zu logical=%d group_width=%d", il, st.window_width, per);
        }
        if (k8_reclaim_layers.empty()) {
            throw std::runtime_error("K8 reclaim requires a nonempty split layer selection");
        }
        // 预映射必须排在**全部校验之后**：校验失败时一个 buffer 都还没碰过，
        // 不会留下半映射。默认关闭时这里什么都不做。
        // 解析一次并缓存：restore 路径（B4）读这个成员，避免在压力路径里重复解析
        // env、也避免非法 env 在 restore 中途抛异常。
        premap_watch_enabled = k8_premap_enabled();
        if (premap_watch_enabled) {
            premap_k8_backings();
        }
    }

    /// 一次 premap 尝试的记账项（layer/group 只用于日志与回滚定位）。
    struct k8_premap_entry {
        size_t layer = 0;
        size_t group = 0;
        ggml_backend_buffer_t buf = nullptr;
    };

    /// 找到 backing 所属的 part（premap 记账用）。
    /// 只按 **part 实例** 记账，不用 buffer 指针的全局集合（见 part::premap_backing）；
    /// 这里按指针查找只在"该 backing 仍然存活、尚未被 release/restore 替换"时使用。
    moe_window_arena::part * find_arena_part(ggml_backend_buffer_t buf) {
        if (!buf) return nullptr;
        for (auto & arena : window_arenas) {
            if (!arena) continue;
            for (auto & part : arena->parts) {
                if (part.buf == buf) return &part;
                // multi part 的 k8 peer 指向 leaf，不是 wrapper。
                if (part_is_multi(part)) {
                    for (ggml_backend_buffer_t leaf : part_leaf_buffers(part)) {
                        if (leaf == buf) return &part;
                    }
                }
            }
        }
        return nullptr;
    }

    /// 回滚 premap 已尝试的 backing（逆序）。
    /// - `ext_unmap` 成功（或 host 本来就未映射）→ state=unmapped：清掉 premap 标记，
    ///   随后随 arena 正常 free 是安全的；
    /// - `ext_unmap` 失败 → DSP unmap 结果不确定 → **保留** premap 标记，让构造 guard
    ///   的 `free_arenas()` 在 teardown 再尝试一次；仍失败则由
    ///   `extended_unmap_group(…, quarantine_premap=true)` 摘除（fail closed）。
    /// 只回滚**尝试过**的 buffer；未尝试的 backing 仍是干净的未映射状态。
    void k8_premap_rollback(const std::vector<k8_premap_entry> & tried) {
        k8_premap_log("K8-PREMAP rollback begin tried=%zu", tried.size());
        size_t unmapped = 0;
        size_t uncertain = 0;
        for (size_t i = tried.size(); i-- > 0;) {
            const auto & e = tried[i];
            const auto procs = lookup_fixedva_procs(e.buf);
            const bool ok = procs.ext_unmap && procs.ext_unmap(e.buf);
            if (ok) {
                ++unmapped;
                if (auto * p = find_arena_part(e.buf)) p->premap_backing = false;
                k8_premap_log("K8-PREMAP rollback layer=%zu group=%zu state=unmapped", e.layer, e.group);
                continue;
            }
            ++uncertain;
            // 不在这里摘除：teardown 会再试一次 unmap（成功即可安全回收），
            // 仍失败才摘除。避免"一次瞬时失败就把 16 MiB 终生 leak"。
            k8_premap_log("K8-PREMAP rollback layer=%zu group=%zu state=uncertain deferred=teardown",
                    e.layer, e.group);
        }
        k8_premap_log("K8-PREMAP rollback done unmapped=%zu uncertain=%zu", unmapped, uncertain);
    }

    /// LLAMA_MOE_K8_PREMAP=1 的第二遍：host 注册 + DSP HAP map 全部提前到 init。
    ///
    /// 复用 restore 路径验证过的 `procs.ext_prepare(buf)`（与 lazy 路径最终同一个
    /// htp_mmap），不改 backend/IDL/skel，也不改 ext_prepare 本身。
    /// 失败语义：先回滚已尝试的 backing，再抛异常让 `llama_init_from_model` 在
    /// decode 之前干净失败；不静默降级、不做猜测重试。
    /// 生命周期：成功的 backing 在各自 part 上留 `premap_backing` 标记，
    /// 构造失败与正常析构都由 free_arenas() 的 fail-closed teardown 覆盖
    /// （unmap 不确定 → 摘除不 free），见 extended_unmap_group()。
    void premap_k8_backings() {
        // ext_prepare 在 backend session 上做同步 map RPC（in-band 返回 err），不进
        // dspqueue；它要求"此刻没有别人在同一 session 上提交/映射"。
        // 唯一调用点是构造函数里的 init_k8_reclaim()（首次 graph build/submit 之前）：
        // 此时 lookahead/IO worker 尚未启动、graph_epoch==0、dynamic claim 保证同一
        // model 只有一个 live context。
        // **N1 审查边界**：下面这行 if 只是 runtime 自己的计数器，**不是** backend/
        // dspqueue 的同步查询，也不构成"队列已证明空闲"的证据。真正的保证是
        //   (a) ctor 内、首次 submit 前；(b) `moe_claim_dynamic_context()`（per-model
        //   单 live context）；(c) 调用方是**单 CLI session**（一个 model、一个
        //   llama_context、无并发提交者）。
        // 多 context / 多 model / 多线程共享同一 HTP session 时 (a)(c) 不成立；那种
        // 场景必须先加 backend 级同步原语，不能靠这里的断言。
        // 断言保留为防御：未来把调用点挪出 ctor 会立刻失败，而不是在队列非空时映射。
        if (graph_epoch != 0 || n_decode_step != 0 || n_prefill_ubatch != 0 || cur.n_layers != 0) {
            throw std::runtime_error("K8 premap requires ctor-time single-session ownership (init only)");
        }
        const size_t per_layer = (size_t) k8_backings;
        size_t expected_maps = 0;
        uint64_t expected_bytes = 0;
        for (size_t il : k8_reclaim_layers) {
            auto & arena = *window_arenas[il];
            for (size_t g = 0; g < per_layer; ++g) {
                ggml_backend_buffer_t buf = arena.k8_entries[0].peers[g]->buffer;
                if (!buf) {
                    throw std::runtime_error(format("K8 premap layer %zu group %zu has no backing", il, g));
                }
                expected_bytes += (uint64_t) ggml_backend_buffer_get_size(buf);
            }
            expected_maps += per_layer;
        }
        // 口径提醒：expected_bytes 是 runtime 的 buffer 账本（ggml_backend_buffer_get_size）；
        // 真正 host/DSP 映射的是 rpcmem 尺寸（含 2 MiB 对齐/guard），逐条见
        // `ggml-hex: extended_prepare fd=… bytes=…`。两者不必逐字节相等。
        // 不再打 `queue=quiescent`：那会把 runtime 计数器说成 backend 队列证据。
        // 这里只声明"计数器口径 + 已验证的 ownership 范围"，不声明 backend 同步。
        k8_premap_log("K8-PREMAP begin layers=%zu per_layer=%zu expected_maps=%zu expected_bytes=%llu "
                "sync=ctor_runtime_counters_only scope=single_cli_session",
                k8_reclaim_layers.size(), per_layer, expected_maps, (unsigned long long) expected_bytes);

        std::vector<k8_premap_entry> tried;
        tried.reserve(expected_maps);
        size_t maps = 0;
        uint64_t bytes = 0;
        bool first_prepare = true;
        for (size_t il : k8_reclaim_layers) {
            auto & arena = *window_arenas[il];
            for (size_t g = 0; g < per_layer; ++g) {
                ggml_backend_buffer_t buf = arena.k8_entries[0].peers[g]->buffer;
                const auto procs = lookup_fixedva_procs(buf);
                if (!procs.ext_prepare) {
                    // 第一遍校验已要求该 proc 存在；走到这里说明 backend 代次错配。
                    // 本 buffer 没有调用 ext_prepare，所以不需要回滚（仍是干净未映射），
                    // 只回滚此前真正尝试过的那些。
                    k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=no_ext_prepare",
                            il, g, maps, (unsigned long long) bytes);
                    k8_premap_rollback(tried);
                    throw std::runtime_error("K8 premap requires ggml_backend_extended_prepare_buffer");
                }
                const size_t size = ggml_backend_buffer_get_size(buf);
                // 标记在 ext_prepare 之前置位：一旦开始 prepare，该 backing 的
                // host 注册/DSP 映射状态就"不再确定"，teardown 必须按 premap 规则
                // fail closed；只有 rollback 确认 unmap 成功才清标记。
                auto * part = find_arena_part(buf);
                if (!part) {
                    k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=no_arena_part",
                            il, g, maps, (unsigned long long) bytes);
                    k8_premap_rollback(tried);
                    throw std::runtime_error(format(
                            "K8 premap layer %zu group %zu backing has no owning arena part", il, g));
                }
                // premap 的 fail-closed 只支持单 backing：multi part 的 wrapper 是
                // 唯一 owner，teardown 无法只摘除失败的那一个 leaf。
                if (part_is_multi(*part)) {
                    k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=multi_buffer_backing",
                            il, g, maps, (unsigned long long) bytes);
                    k8_premap_rollback(tried);
                    throw std::runtime_error(format(
                            "K8 premap layer %zu group %zu backing is split into multi-buffer leaves; "
                            "single backing required", il, g));
                }
                part->premap_backing = true;
                // B3 注入标记：在**第一个 startup ext_prepare 之前**打一次，且只在
                // LLAMA_MOE_TEST_FAIL_K8_MAP 与 backend 同 truthiness 置位时打。
                // 它声明的是"注入环境已武装"，**不**证明这次失败一定来自注入：
                //   - backend 可能在注入分支之前返回 false（!opt_dma64 / host 注册失败），
                //     此时机器上看不到 `extended_prepare` 行，runner 不得据此判 PASS；
                //   - env 未置位时永远不会打这行 → 真实 DSP 失败不会被标成注入。
                // 真正的判据仍是 backend 自己打印的 `extended_prepare … err=0x…`。
                if (first_prepare) {
                    first_prepare = false;
                    const char * inject = std::getenv("LLAMA_MOE_TEST_FAIL_K8_MAP");
                    if (inject && *inject && *inject != '0' && !k8_premap_fault_marker_logged) {
                        k8_premap_fault_marker_logged = true;
                        k8_premap_log("K8-PREMAP fault_injection=first_map layer=0 group=0");
                    }
                }
                const bool ok = procs.ext_prepare(buf);
                tried.push_back({il, g, buf});
                if (ok) {
                    ++maps;
                    bytes += (uint64_t) size;
                }
                k8_premap_log("K8-PREMAP layer=%zu group=%zu size=%zu result=%d maps=%zu bytes=%llu",
                        il, g, size, (int) ok, maps, (unsigned long long) bytes);
                if (!ok) {
                    // ext_prepare 自己已在紧邻行打印 fd/size/DSP 返回码 err=0x…。
                    k8_premap_log("K8-PREMAP FAIL layer=%zu group=%zu maps=%zu bytes=%llu reason=ext_prepare",
                            il, g, maps, (unsigned long long) bytes);
                    k8_premap_rollback(tried);
                    throw std::runtime_error(format(
                            "K8 premap failed at layer=%zu group=%zu after maps=%zu bytes=%llu",
                            il, g, maps, (unsigned long long) bytes));
                }
            }
        }
        k8_premap_log("K8-PREMAP done maps=%zu bytes=%llu", maps, (unsigned long long) bytes);
    }

    // The owner has synchronized HTP and drained the writers before calling
    // this. All fallible binding changes precede publication to the slot table.
    static bool k8_change_peers(moe_window_arena & arena, size_t g,
                                const std::array<ggml_tensor *, 3> & replacement) {
        // Fixed-capacity storage: this runs under memory pressure, so the bind
        // and rollback paths must not allocate (a throw after an earlier family
        // was rebound would leave the arena pointing at a staging backing that
        // the caller then frees).
        static constexpr size_t kMaxBackings = 8;   // moe_k8_backings() range is [2,8]
        auto bind = [&](size_t n, ggml_tensor * t) {
            auto & ke = arena.k8_entries[n];
            const size_t k = ke.peers.size();
            GGML_ASSERT(k <= kMaxBackings);
            std::array<ggml_tensor *, kMaxBackings> peers{};
            std::copy_n(ke.peers.begin(), k, peers.begin());
            peers[g] = t;
            return k8_sparse_bind(ke.view)(ke.view, peers.data(), (int32_t) k);
        };
        for (size_t n = 0; n < replacement.size(); ++n) {
            if (!bind(n, replacement[n])) {
                while (n > 0) {
                    --n;
                    GGML_ASSERT(bind(n, arena.k8_entries[n].peers[g]));
                }
                return false;
            }
        }
        for (size_t n = 0; n < replacement.size(); ++n) arena.k8_entries[n].peers[g] = replacement[n];
        return true;
    }

    struct k8_retained_snapshot {
        uint64_t digest = 1469598103934665603ull;
        size_t bytes = 0;
    };

    static k8_retained_snapshot k8_snapshot(const layer_state & st, const moe_window_arena & arena, size_t skip) {
        k8_retained_snapshot out;
        const char * verify = std::getenv("LLAMA_MOE_VERIFY_SLAB_RELEASE");
        if (!verify || !*verify || *verify == '0') return out;
        for (const auto & ke : arena.k8_entries) {
            auto buft = ggml_backend_buffer_get_type(ke.view->buffer);
            const size_t stride = moe_packed_slot_bytes(buft, ke.view, ke.compact_q3k);
            GGML_ASSERT(stride);
            for (size_t g = 0; g < ke.peers.size(); ++g) {
                if (g == skip || !ke.peers[g]) continue;
                const int per = st.k8_group_width;
                for (int s = 0; s < per; ++s) {
                    if (st.slot_to_expert[g * per + s] < 0) continue;
                    const auto * data = (const uint8_t *) ke.peers[g]->data + (size_t) s * stride;
                    for (size_t b = 0; b < stride; ++b) {
                        out.digest ^= data[b];
                        out.digest *= 1099511628211ull;
                    }
                    out.bytes += stride;
                }
            }
        }
        return out;
    }

    static void k8_check_retained(const layer_state & st, const moe_window_arena & arena, size_t skip,
                                  k8_retained_snapshot before, const char * action) {
        if (!before.bytes) return;
        const auto after = k8_snapshot(st, arena, skip);
        const bool equal = before.bytes == after.bytes && before.digest == after.digest;
        moe_log("K8-RETAIN action=%s group=%zu bytes=%zu equal=%d", action, skip, before.bytes, (int) equal);
        GGML_ASSERT(equal);
    }

    struct k8_victim {
        int group = -1;
        int live = 0;
        uint64_t stale = 0;
    };

    k8_victim k8_pick_victim(const layer_state & st) const {
        const int per = st.k8_group_width;
        int live = 0;
        for (int g = 0; g < k8_backings; ++g) live += st.window_slot_backed(g * per);
        const int pins = (int) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
        const int floor = prefetch_slots + pins + std::min(n_expert - pins,
                window_max_rows * (int) model.hparams.n_expert_used);
        if ((live - 1) * per < floor) return {};
        int victim = -1;
        uint64_t coldest = UINT64_MAX;
        // P1：跳过**所有** base chunk（rows>1 时不止 chunk 0），它们永不回收。
        const int g_lo = pager ? pager->base_chunks() : 1;
        for (int g = k8_backings - 1; g >= g_lo; --g) {
            if (!st.window_slot_backed(g * per)) continue;
            bool busy = false;
            uint64_t newest = 0;
            for (int s = g * per; s < (g + 1) * per; ++s) {
                const int e = st.slot_to_expert[(size_t) s];
                busy |= e == kSlotPending || (e >= 0 && st.pinned_experts[(size_t) e]);
                if (e >= 0) newest = std::max(newest, st.slot_age[(size_t) s]);
            }
            if (!busy && newest < coldest) { victim = g; coldest = newest; }
        }
        return { victim, live, coldest == 0 ? UINT64_MAX : st.age - std::min(st.age, coldest) };
    }

    size_t k8_release_one() {
        const bool timing = moe_timing_enabled();
        const int64_t t_begin = timing ? now_ns() / 1000 : 0;
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        const int64_t t_drain = timing ? now_ns() / 1000 : 0;
        size_t il = 0;
        k8_victim best;
        for (size_t layer : k8_reclaim_layers) {
            auto & st = layers[layer];
            std::lock_guard<std::mutex> lock(st.mutex);
            const auto candidate = k8_pick_victim(st);
            if (candidate.group >= 0 && (best.group < 0 || candidate.stale > best.stale ||
                    (candidate.stale == best.stale && candidate.live > best.live))) {
                best = candidate;
                il = layer;
            }
        }
        if (best.group < 0) return 0;
        const int64_t t_pick = timing ? now_ns() / 1000 : 0;
        auto & st = layers[il];
        auto & arena = *window_arenas[il];
        std::lock_guard<std::mutex> lock(st.mutex);
        const int per = st.k8_group_width;
        const int victim = best.group;
        const size_t g = (size_t) victim;
        std::array<ggml_tensor *, 3> old;
        for (size_t i = 0; i < old.size(); ++i) old[i] = arena.k8_entries[i].peers[g];
        auto p = std::find_if(arena.parts.begin(), arena.parts.end(), [&](const moe_window_arena::part & part) {
            return part.buf == old[0]->buffer;
        });
        GGML_ASSERT(p != arena.parts.end());
        const auto retained = k8_snapshot(st, arena, g);
        const int64_t t_snap = timing ? now_ns() / 1000 : 0;
        if (!k8_change_peers(arena, g, {})) return 0;
        const int64_t t_peers = timing ? now_ns() / 1000 : 0;
        if (!lookup_fixedva_procs(p->buf).ext_unmap(p->buf)) {
            GGML_ASSERT(k8_change_peers(arena, g, old));
            return 0;
        }
        const int64_t t_unmap = timing ? now_ns() / 1000 : 0;
        st.k8_missing |= (uint8_t) (1u << g);
        int evicted = 0;
        for (int s = victim * per; s < (victim + 1) * per; ++s) {
            const int e = st.slot_to_expert[(size_t) s];
            if (e >= 0) {
                st.expert_to_slot[(size_t) e] = kSlotFree;
                st.protected_experts[(size_t) e] = 0;
                ++evicted;
            }
            st.slot_to_expert[(size_t) s] = kSlotFree;
            st.slot_age[(size_t) s] = 0;
        }
        prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(), [&](const prewarm_place & v) {
            return v.layer == (int32_t) il && v.slot / per == victim;
        }), prewarm_placed.end());
        const size_t bytes = ggml_backend_buffer_get_size(p->buf);
        ggml_backend_buffer_free(p->buf);
        ggml_free(p->ctx);
        *p = {};   // 值初始化同时清掉 part::premap_backing（新 backing 不是 premap 实例）
        const int64_t t_free = timing ? now_ns() / 1000 : 0;
        arena.bytes -= bytes;
        recompute_window_bytes();
        k8_check_retained(st, arena, g, retained, "release");
        const int64_t t_retain = timing ? now_ns() / 1000 : 0;
        if (timing) {
            moe_log("K8-TIME release layer=%zu group=%d bytes=%zu total_ms=%lld drain_ms=%lld "
                    "pick_ms=%lld snap_ms=%lld peers_ms=%lld unmap_ms=%lld free_ms=%lld retain_ms=%lld",
                    il, victim, bytes, (long long) ((t_retain - t_begin) / 1000),
                    (long long) ((t_drain - t_begin) / 1000), (long long) ((t_pick - t_drain) / 1000),
                    (long long) ((t_snap - t_pick) / 1000), (long long) ((t_peers - t_snap) / 1000),
                    (long long) ((t_unmap - t_peers) / 1000), (long long) ((t_free - t_unmap) / 1000),
                    (long long) ((t_retain - t_free) / 1000));
        }
        moe_log("K8-RECLAIM release layer=%zu group=%d bytes=%zu evicted=%d live=%d epoch=%llu",
                il, victim, bytes, evicted, best.live - 1, (unsigned long long) window_generation);
        return bytes;
    }

    size_t k8_restore_one() {
        if (k8_restore_quarantined) return 0;
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        for (size_t i = 0; i < k8_reclaim_layers.size(); ++i) {
            const size_t index = (k8_restore_cursor + i) % k8_reclaim_layers.size();
            const size_t il = k8_reclaim_layers[index];
            if (!layers[il].k8_missing) continue;
            const size_t bytes = k8_restore_layer(il);
            k8_restore_cursor = (index + 1) % k8_reclaim_layers.size();
            return bytes;
        }
        return 0;
    }

    size_t k8_restore_layer(size_t il) {
        const bool timing = moe_timing_enabled();
        const int64_t t_begin = timing ? now_ns() : 0;
        auto & st = layers[il];
        auto & arena = *window_arenas[il];
        std::lock_guard<std::mutex> lock(st.mutex);
        if (!st.k8_missing) return 0;
        size_t g = 1;
        while (!(st.k8_missing & (1u << g))) ++g;
        auto p = std::find_if(arena.parts.begin(), arena.parts.end(), [](const moe_window_arena::part & part) {
            return !part.ctx && !part.buf;
        });
        GGML_ASSERT(p != arena.parts.end());
        try {
            const char * fail = std::getenv("LLAMA_MOE_TEST_FAIL_ARENA_RESIZE");
            if (fail && *fail && *fail != '0') return 0;
            moe_window_arena staging;
            staging.parts.resize(1);
            auto & part = staging.parts[0];
            part.buft = ggml_backend_buffer_get_type(arena.k8_entries[0].view->buffer);
            ggml_init_params params = { 3 * ggml_tensor_overhead(), nullptr, true };
            part.ctx = ggml_init(params);
            if (!part.ctx) return 0;
            std::array<ggml_tensor *, 3> peers;
            for (size_t i = 0; i < peers.size(); ++i) {
                const ggml_tensor * src = arena.k8_entries[i].view;
                peers[i] = ggml_new_tensor_3d(part.ctx, src->type, src->ne[0], src->ne[1], src->ne[2]);
                ggml_set_name(peers[i], src->name);
                if (!moe_mark_compact_if_needed(part.buft, peers[i], arena.k8_entries[i].compact_q3k)) {
                    moe_unmark_compact_all(part.buft, part.tensors);
                    return 0;
                }
                part.tensors.push_back(peers[i]);
                part.bytes += ggml_nbytes(peers[i]);
            }
            part.buf = ggml_backend_alloc_ctx_tensors_from_buft(part.ctx, part.buft);
            if (!part.buf) {
                moe_unmark_compact_all(part.buft, part.tensors);
                return 0;
            }
            // K8 的 fail-closed 只支持单 backing；restore 若被 MBUF 拆成
            // multi buffer，直接放弃这次 restore 并 free 掉 staging wrapper，
            // 不把它发布进 arena（保持单 backing 不变量）。
            if (part_is_multi(part)) {
                moe_log("K8-RECLAIM restore layer=%zu group=%zu refused: split into multi-buffer leaves", il, g);
                ggml_backend_buffer_free(part.buf);
                part.buf = nullptr;
                return 0;
            }
            ggml_backend_buffer_set_usage(part.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            const size_t bytes = ggml_backend_buffer_get_size(part.buf);
            const int64_t t_alloc = timing ? now_ns() : 0;
            const auto retained = k8_snapshot(st, arena, g);
            if (!k8_change_peers(arena, g, peers)) return 0;
            const int64_t t_peers = timing ? now_ns() : 0;
            const auto procs = lookup_fixedva_procs(part.buf);
            const bool prep_ok = procs.ext_prepare(part.buf);
            const int64_t t_prep = timing ? now_ns() : 0;
            if (!prep_ok) {
                GGML_ASSERT(k8_change_peers(arena, g, {}));
                if (!procs.ext_unmap(part.buf)) {
                    // The RPC result is ambiguous: do not free a potentially
                    // mapped buffer or keep allocating more failed candidates.
                    // 本 part 是 staging 局部对象（不在 window_arenas 里），置空即
                    // 进程级泄漏；teardown 不会碰它，所以这里不需要 premap 标记。
                    k8_restore_quarantined = true;
                    part.buf = nullptr;
                    moe_log("K8-RECLAIM quarantine layer=%zu group=%zu after failed map cleanup", il, g);
                }
                k8_check_retained(st, arena, g, retained, "restore-rollback");
                moe_log("K8-RECLAIM restore rollback layer=%zu group=%zu bytes=%zu", il, g, bytes);
                return 0;
            }
            // B4：ext_prepare 成功的 restore backing 与 premap backing **同一条**
            // per-instance fail-closed 规则：标记随 move 进入 arena part，teardown
            // unmap 不确定时摘除而不 free。只在 premap=1 时置位；premap=0 时保持
            // V2 之前的行为（默认路径零变化）。
            // 失败分支仍走上面的既有逻辑（确认 unmap 后由 staging 析构 free；不确定则
            // part.buf=nullptr 泄漏），本标记不改变那里的语义。
            part.premap_backing = premap_watch_enabled;
            *p = std::move(part);
            part.buf = nullptr;
            part.ctx = nullptr;
            arena.bytes += bytes;
            st.k8_missing &= (uint8_t) ~(1u << g);
            recompute_window_bytes();
            k8_check_retained(st, arena, g, retained, "restore");
            if (timing) {
                moe_log("K8-TIME restore layer=%zu group=%zu bytes=%zu total_us=%lld alloc_us=%lld peers_us=%lld prep_us=%lld retain_us=%lld",
                        il, g, bytes, (long long) ((now_ns() - t_begin) / 1000),
                        (long long) ((t_alloc - t_begin) / 1000),
                        (long long) ((t_peers - t_alloc) / 1000),
                        (long long) ((t_prep - t_peers) / 1000),
                        (long long) ((now_ns() - t_prep) / 1000));
            }
            moe_log("K8-RECLAIM restore layer=%zu group=%zu bytes=%zu epoch=%llu",
                    il, g, bytes, (unsigned long long) window_generation);
            return bytes;
        } catch (const std::exception & e) {
            moe_log("K8-RECLAIM restore failed: %s", e.what());
            return 0;
        }
    }

    // ── LLAMA_MOE_CHUNK_PAGING：init / 状态刷新 / 边界事务 ────────────────────
    //
    // 设计：exps/chunk-paging-20261119/DESIGN.md §3；pager 契约见
    // src/llama-moe-chunk-pager.h 顶部。要点：
    //   - init 只建/映射每层 chunk 0（base），chunk 1..K-1 peer=nullptr（inactive）；
    //   - alloc/free 只能在 decode 边界（队列静默）做，一次一个 chunk；
    //   - 批内（process）绝不映射：只用 window_slot_backed 的 slot，容量不足记
    //     shortage，留给下一个边界 tick；
    //   - 事务失败回滚且不 apply_*（pager next() 幂等，下次边界重试同一动作）。

    /// 解析 env + 在 build_arenas() 之前拒绝不兼容配置。
    void chunk_paging_init_config() {
        const char * paging_env = std::getenv("LLAMA_MOE_CHUNK_PAGING");
        const char * packed = std::getenv("LLAMA_MOE_HTP_PACKED_DIR");
        // Select the qualified W80 + eight lookahead slots layout. Explicit
        // paging and legacy experiments keep their own configuration semantics.
        default_global = (!paging_env || !*paging_env) && dynamic_window &&
                (model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP) && packed && *packed &&
                decode_window == 80 && prefetch_slots == 8 && window_max_rows <= 8 &&
                model.hparams.n_expert_used <= 8 && ownership_group == 1 &&
                !has_k8_split() && fixedva_layers.empty() && !slot_manager_enabled() &&
                matmul_split == 0;
        if (default_global) {
            // Auto-selection must use the same geometry check as the hard
            // validation below. In particular, a legacy LLAMA_MOE_K8_BACKINGS=4
            // setup keeps the W80/D8 window but cannot page with 88 / 11 = 8
            // peers; fall back to the per-layer window instead of throwing when
            // the context is created. Explicit LLAMA_MOE_CHUNK_PAGING=1 still
            // reaches the reject() path and reports the mismatch.
            const int32_t auto_slots = moe_chunk_paging_slots(true);
            const int32_t auto_k8 = k8_backings;
            const int32_t auto_rows = std::max<int32_t>(1, window_max_rows);
            const int32_t auto_top = (int32_t) model.hparams.n_expert_used;
            for (size_t il = 0; il < layers.size(); ++il) {
                if (!layers[il].enabled) continue;
                if (il >= layer_width.size() || layer_width[il] != 88 ||
                    layers[il].tiled.path.empty() ||
                    !llama_moe::chunk_geometry_has_growth_page(layer_width[il], auto_slots,
                            auto_k8, auto_rows, auto_top, n_expert, prefetch_slots)) {
                    default_global = false;
                    break;
                }
            }
            for (const char * name : {"LLAMA_MOE_K8_RECLAIM", "LLAMA_MOE_K8_VIEW",
                    "LLAMA_MOE_SLAB_LAYERS", "LLAMA_MOE_SLAB_LAYER", "LLAMA_MOE_SLAB_POOL",
                    "LLAMA_MOE_SLAB_POOL_PREALLOC", "LLAMA_MOE_SLAB_POOL_BUDGET_MB",
                    "LLAMA_MOE_SLAB_PROFILE", "LLAMA_MOE_SLAB_EXPERIMENT"}) {
                if (std::getenv(name)) default_global = false;
            }
            if (default_global && !moe_chunk_paging_global_pool()) {
                // P1: auto-selection must also fit the mapping envelope. This
                // part is exact before the arenas: MAX_MAPS/reserve is
                // independent of the physical layout. The byte budget is
                // deliberately NOT checked here: the raw prefill nbytes are
                // smaller than the HTP get_size (14,868,480 vs 17,301,504
                // B/chunk on the 40-layer W80/D8 model), so it is checked
                // against the actual arena bytes after build_arenas() in
                // chunk_paging_auto_byte_gate(). An explicit
                // LLAMA_MOE_GLOBAL_POOL=1 bypasses both gates and keeps the
                // hard error in init_chunk_paging().
                int32_t auto_layers = 0;
                for (const auto & st : layers) {
                    if (st.enabled) ++auto_layers;
                }
                const int32_t auto_max_maps = moe_chunk_paging_max_maps();
                const int32_t auto_map_reserve = moe_chunk_paging_map_reserve();
                const int32_t auto_pool_chunks = moe_chunk_paging_pool_chunks(true);
                const int32_t auto_base_chunks = llama_moe::chunk_base_chunks_for(
                        auto_slots, auto_rows, auto_top, n_expert, prefetch_slots);
                if (auto_layers > 0 &&
                        llama_moe::auto_paging_byte_gate_applies(
                                default_global, moe_chunk_paging_global_pool()) &&
                        !llama_moe::pool_auto_growth_capacity(auto_pool_chunks, auto_layers,
                                auto_slots > 0 ? 88 / auto_slots : 0, /*budget_mb=*/0,
                                /*chunk_bytes=*/1, auto_max_maps, auto_map_reserve,
                                auto_base_chunks)) {
                    default_global = false;
                    moe_log("chunk-paging: auto selection disabled: MAX_MAPS=%d reserve=%d "
                            "leave no growth map; keeping the per-layer window",
                            (int) auto_max_maps, (int) auto_map_reserve);
                }
            }
        }
        chunk_paging = default_global || moe_chunk_paging_enabled();
        if (!chunk_paging) {
            return;
        }
        moe_chunk_paging_check_inline_map();
        chunk_slots = moe_chunk_paging_slots(default_global);
        chunk_paging_budget_mb = moe_chunk_paging_budget_mb();
        chunk_paging_budget_chunks_cfg = moe_chunk_paging_budget_chunks_env();
        chunk_paging_hot_age = moe_chunk_paging_hot_age();
        chunk_paging_trace = moe_chunk_paging_trace();
        moe_log("chunk-paging: init check window_mode=%d enabled=%d chunk_paging=%d",
                (int) lookahead.window_mode, (int) lookahead.enabled, (int) chunk_paging);

        auto reject = [](const std::string & why) {
            throw std::runtime_error("LLAMA_MOE_CHUNK_PAGING=1 rejected: " + why);
        };
        if (!dynamic_window) {
            reject("requires a dynamic per-layer decode window (LLAMA_MOE_DECODE_WINDOW + dynamic arena)");
        }
        if (decode_window <= 0) {
            reject("requires an active decode window");
        }
        if (ownership_group != 1) {
            reject("requires LLAMA_MOE_OWNERSHIP_GROUP=1 (one arena per layer)");
        }
        if (!fixedva_layers.empty()) {
            reject("incompatible with LLAMA_MOE_FIXEDVA_LAYERS");
        }
        if (matmul_split > 0) {
            reject("incompatible with LLAMA_MOE_MATMUL_SPLIT");
        }
        if (has_k8_split()) {
            reject("incompatible with LLAMA_MOE_K8_SPLIT_LAYERS / LLAMA_MOE_K8_LAYER");
        }
        {
            const char * kr = std::getenv("LLAMA_MOE_K8_RECLAIM");
            if (kr && *kr && *kr != '0') {
                reject("incompatible with LLAMA_MOE_K8_RECLAIM (legacy per-chunk reclaim)");
            }
            const char * kv = std::getenv("LLAMA_MOE_K8_VIEW");
            if (kv && *kv && *kv != '0') {
                reject("incompatible with LLAMA_MOE_K8_VIEW");
            }
            for (const char * name : { "LLAMA_MOE_SLAB_LAYERS", "LLAMA_MOE_SLAB_LAYER",
                                       "LLAMA_MOE_SLAB_POOL", "LLAMA_MOE_SLAB_POOL_PREALLOC",
                                       "LLAMA_MOE_SLAB_POOL_BUDGET_MB", "LLAMA_MOE_SLAB_PROFILE",
                                       "LLAMA_MOE_SLAB_EXPERIMENT" }) {
                const char * v = std::getenv(name);
                if (v && *v && std::strcmp(v, "0") != 0) {
                    reject(std::string("incompatible with ") + name);
                }
            }
        }
        if (model.arch != LLM_ARCH_QWEN35MOE && model.arch != LLM_ARCH_QWEN4EXP) {
            reject("requires the qwen35moe/qwen4exp decode layout (3 split families)");
        }
        // 批宽（P1）：paging v1 只服务单 token decode —— 因为每层**只有 chunk 0 常驻**，
        // 而 base 只有 chunk_slots 个 slot，装不下 rows>1 时最坏 rows × top_k 的专家并集。
        //
        // P1 把"单 base chunk"推广为"base 容量 ≥ rows × n_expert_used"：
        //   每层 base chunk 数 = ceil(min(rows × top_k, n_expert) / chunk_slots)，
        //   于是 rows=1 → 1 个（与旧行为完全一致），rows=4 / top_k=8 / slots=10 → 4 个
        //   （= 40 slot/层，见下面 chunk_paging_base_chunks 的赋值与日志）。
        //
        // 为什么选"多 base chunk"而不是把 chunk_slots 提到 32：
        //   (a) chunk_slots 同时是 K = W / chunk_slots（每层 peer 数，须 ==
        //       LLAMA_MOE_K8_BACKINGS，上限 8）；32 会让 W80 变成 K=2，几何被绑死；
        //   (b) 粒度变粗 → 全窗 chunk 数从 320 掉到 100，LRU 分辨率下降；
        //   (c) rows=1 时还得把 chunk_slots 降回去，等于两套几何。
        //   多 base chunk 只动"哪些 chunk 常驻"，不动页表几何，rows=1 零变化。
        const int32_t n_used = (int32_t) model.hparams.n_expert_used;
        if (chunk_slots < n_used) {
            reject(format("LLAMA_MOE_CHUNK_SLOTS=%d must be >= n_expert_used=%d "
                          "(one decode row must fit in one chunk)", (int) chunk_slots, (int) n_used));
        }
        // 每个 chunk 一个 peer 段（slab_bind_sparse 的 n_weights）= W / chunk_slots，
        // 必须与 LLAMA_MOE_K8_BACKINGS 一致（read/upload 路径按 moe_k8_backings()
        // 校验 peer 表长度）。env 未设时默认 8 → W80/10 正好 8。
        const int K = k8_backings;
        int32_t width_ref = 0;
        chunk_paging_layers.clear();
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            const int32_t w = il < layer_width.size() ? layer_width[il] : 0;
            if (w <= 0) {
                reject(format("enabled MoE layer %zu has no decode window", il));
            }
            if (width_ref == 0) {
                width_ref = w;
            } else if (w != width_ref) {
                reject("per-layer window widths (LLAMA_MOE_LAYER_WINDOWS) are not supported");
            }
            if (w % chunk_slots != 0) {
                reject(format("window width %d must be a multiple of LLAMA_MOE_CHUNK_SLOTS=%d",
                              (int) w, (int) chunk_slots));
            }
            const int chunks = w / chunk_slots;
            if (chunks < 2) {
                reject(format("window width %d / chunk slots %d = %d chunk(s): chunk paging needs >= 2",
                              (int) w, (int) chunk_slots, chunks));
            }
            if (chunks > 8) {
                reject(format("window width %d / chunk slots %d = %d chunks exceeds the "
                              "HTP_OP_MAX_INPUTS-2 limit (8)", (int) w, (int) chunk_slots, chunks));
            }
            if (chunks != K) {
                reject(format("window width %d / chunk slots %d = %d chunks, but "
                              "LLAMA_MOE_K8_BACKINGS=%d; chunk paging requires them equal "
                              "(set LLAMA_MOE_K8_BACKINGS=%d to match)",
                              (int) w, (int) chunk_slots, chunks, K, chunks));
            }
            chunk_paging_layers.push_back((int32_t) il);
        }
        if (chunk_paging_layers.empty()) {
            reject("no enabled MoE layer with a decode window");
        }
        // P1：每层 base 容量必须装得下"本批最坏并集" min(rows × top_k, n_expert)。
        // rows == 1 也按同一公式（单行 = top_k 个 slot，不是 0），与
        // chunk_pager::required_base_slots() 逐项一致 —— 两边曾经分叉：这里把
        // rows==1 的 need 置 0，pager 也把 rows<=1 当"不需要容量"，于是 W80/11、
        // top-8、rows=1 只保留 1 个 base chunk（11 slot）：同窗 8 个 pending 预读 +
        // 本行 8 个互异专家 = 16 slot，首次增长前 demand 就抛容量不足。
        //
        // ★ 还必须为运行期保留位留余量（2026-12-02 真机崩溃后补）：
        //   paging 下分配/淘汰只在 `window_slot_backed()` 为真的 slot 内挑，
        //   而 paging 只把 **base chunk** 的 slot 标成 backed。所以"真正可用的 slot
        //   数" == base_slots，不是整窗宽度。此时若 base 只按最坏并集算，
        //   一旦有 slot 被 `kSlotPending`（预读 worker 认领中）占住 —— 主路径分配和
        //   淘汰都会跳过它 —— 可用 slot 立刻不够，运行期抛
        //   "layer N requires more than M unique experts in one graph"。
        //   DEPTH>0 时预读在写，pending 必然出现；DEPTH=0 时不会，所以旧配置侥幸能跑。
        //
        //   这与 decode-cache 路径的既有 floor 公式一致（k8_pick_victim）：
        //     floor = prefetch_slots + pins + min(rows*top_k, n_expert)
        //   paging 下 pins 恒为 0（managed 被 reject），故保留位 = prefetch_slots。
        {
            const int32_t chunks_per_layer = width_ref / chunk_slots;
            const int32_t rows = std::max<int32_t>(1, window_max_rows);
            // 需求 = 最坏并集 + 预读暂存区（见上）。prefetch_unified 时预读也复用同一段
            // 窗口，但它仍会把 slot 标成 kSlotPending 占住，所以两种模式都要留。
            // 与自动选择共用同一组 helper，避免两边公式再次分叉。
            const int64_t need_slots = llama_moe::chunk_required_base_slots(
                    rows, n_used, n_expert, prefetch_slots);
            const int64_t need = need_slots - (int64_t) prefetch_slots;
            chunk_paging_base_chunks = llama_moe::chunk_base_chunks_for(
                    chunk_slots, rows, n_used, n_expert, prefetch_slots);
            if (chunk_paging_base_chunks > chunks_per_layer - 1) {
                reject(format("rows=%d × n_expert_used=%d needs %lld slots/layer "
                              "(worst-case union %lld + prefetch reserve %d), but the window only has "
                              "%d chunks × %d slots = %d slots; a base of %d chunk(s) would leave "
                              "nothing to page. Increase LLAMA_MOE_DECODE_WINDOW or lower "
                              "LLAMA_MOE_WINDOW_MAX_ROWS / LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH",
                              (int) rows, (int) n_used, (long long) need_slots, (long long) need,
                              (int) prefetch_slots, (int) chunks_per_layer, (int) chunk_slots,
                              (int) (chunks_per_layer * chunk_slots),
                              (int) chunk_paging_base_chunks));
            }
            // base 容量的硬校验：必须同时装下最坏并集**和**预读保留位。
            const int64_t base_slots = (int64_t) chunk_paging_base_chunks * chunk_slots;
            if (need_slots > base_slots) {
                reject(format("rows=%d × n_expert_used=%d needs %lld slots/layer "
                              "(worst-case union %lld + prefetch reserve %d), base chunks give only "
                              "%lld; chunk paging cannot cover this batch width",
                              (int) rows, (int) n_used, (long long) need_slots, (long long) need,
                              (int) prefetch_slots, (long long) base_slots));
            }
        }
        chunk_paging_ops_max = moe_chunk_paging_ops_max(default_global);
        chunk_paging_grow_burst = moe_chunk_paging_grow_burst(default_global);
        chunk_paging_max_maps = moe_chunk_paging_max_maps();
        chunk_paging_test_no_tick_grow = moe_chunk_paging_test_no_tick_grow();
        chunk_paging_test_force_shortage = moe_chunk_paging_test_force_shortage();
        chunk_paging_test_fail_pool_publish = moe_chunk_paging_test_fail_pool_publish();
        chunk_paging_pool_chunks = moe_chunk_paging_pool_chunks(default_global);
        chunk_paging_pool_churn = moe_chunk_paging_pool_churn();
        chunk_paging_global_pool = default_global && !std::getenv("LLAMA_MOE_GLOBAL_POOL") ? chunk_paging_pool_chunks > 0 : moe_chunk_paging_global_pool();
        const char * share = std::getenv("LLAMA_MOE_CHUNK_POOL_SHARE_SLOTS");
        chunk_pool_share_slots = share ? std::strcmp(share, "1") == 0 : default_global && chunk_paging_global_pool;
        if (default_global && chunk_pool_share_slots) global_spare_target = chunk_slots;
        if (const char * value = std::getenv("LLAMA_MOE_GLOBAL_SPARE_SLOTS")) {
            char * end = nullptr;
            long slots = std::strtol(value, &end, 10);
            if (end == value || *end || slots < 0 || slots > INT32_MAX || (slots && !chunk_pool_share_slots))
                throw std::runtime_error("invalid LLAMA_MOE_GLOBAL_SPARE_SLOTS (requires shared slots)");
            global_spare_target = (int32_t) slots;
        }
        const char * advance = std::getenv("LLAMA_MOE_ADVANCE_SPARE");
        advance_spare = global_spare_target && advance && std::strcmp(advance, "1") == 0;
        const char * audit = std::getenv("LLAMA_MOE_AUDIT_SPARE");
        audit_spare = global_spare_target && audit && std::strcmp(audit, "1") == 0;
        if (chunk_pool_share_slots && (!chunk_paging_global_pool || chunk_paging_pool_chunks <= 0))
            throw std::runtime_error("chunk-pool: shared slots require a global pool with positive capacity");
        if (slot_manager_enabled() && (chunk_paging_pool_chunks > 0 || chunk_pool_share_slots)) {
            reject("managed slots (LLAMA_MOE_EXPERT_READY=1) are incompatible with chunk pool / shared slots");
        }
        chunk_paging_global_floor = moe_chunk_paging_global_floor();
        if (chunk_paging_global_pool && chunk_paging_pool_chunks <= 0) {
            reject("LLAMA_MOE_GLOBAL_POOL=1 requires LLAMA_MOE_CHUNK_POOL_CHUNKS>0");
        }
        // NOLOCK 只用于显式实验；churn 本身不再自动绕过 layer mutex（之前会把
        // “自锁”误判成 worker 竞争，见 REVIEW-NOTES）。
        chunk_paging_pool_debug = moe_chunk_paging_pool_debug();
        chunk_paging_release_compact_plan = moe_chunk_paging_release_compact_plan();
        chunk_paging_release_compact_budget = moe_chunk_paging_release_compact_budget();
        chunk_paging_release_compact_hot_age = moe_chunk_paging_release_compact_hot_age();
        chunk_paging_pool_trim = moe_chunk_paging_pool_trim() ||
                (default_global && chunk_pool_share_slots && !std::getenv("LLAMA_MOE_CHUNK_POOL_TRIM"));
        chunk_paging_pool_unmap_only = moe_chunk_paging_pool_unmap_only();
        chunk_paging_pool_dormant = moe_chunk_paging_pool_dormant_trim();
        chunk_paging_map_reserve = moe_chunk_paging_map_reserve();
        chunk_pool_floor = moe_chunk_paging_pool_floor();
        chunk_paging_tick_ms = moe_chunk_paging_tick_ms(default_global);
        chunk_paging_grow_floor_kb = (int64_t) moe_chunk_paging_grow_floor_mb() * 1024;
        chunk_paging_grow_headroom = moe_chunk_paging_grow_headroom();
        if (chunk_paging_grow_headroom && chunk_paging_grow_floor_kb <= 0) {
            reject("LLAMA_MOE_CHUNK_GROW_HEADROOM=1 requires LLAMA_MOE_CHUNK_GROW_FLOOR_MB>0 "
                   "(headroom growth must know how much memory it may use)");
        }
        // P2 统一水位（增长/释放共用）：两个阈值必须组成非空滞回带。
        {
            const char * env_hi = std::getenv("LLAMA_MOE_CHUNK_GROW_HIGH_MB");
            const char * env_lo = std::getenv("LLAMA_MOE_CHUNK_SHRINK_LOW_MB");
            chunk_paging_watermarks_explicit = (env_hi && *env_hi) || (env_lo && *env_lo);
            chunk_paging_prealloc = moe_chunk_paging_prealloc();
            const int32_t hi = moe_chunk_paging_grow_high_mb();
            const int32_t lo = moe_chunk_paging_shrink_low_mb();
            if (lo >= hi) {
                reject(format("LLAMA_MOE_CHUNK_SHRINK_LOW_MB=%d must be < "
                              "LLAMA_MOE_CHUNK_GROW_HIGH_MB=%d (hysteresis band would be empty)",
                              (int) lo, (int) hi));
            }
            chunk_paging_watermarks.grow_high_kb  = (int64_t) hi * 1024;
            chunk_paging_watermarks.shrink_low_kb = (int64_t) lo * 1024;
            chunk_paging_watermarks.grow_needs_shortage = !chunk_paging_grow_headroom;
        }
    }

    int32_t pool_group_of(size_t il) const {
        return il < chunk_pool_layer_group.size() ? chunk_pool_layer_group[il] : -1;
    }

    int32_t find_free_pos_for_group(int32_t gid) const {
        if (gid < 0) return -1;
        for (int32_t pos = (int32_t) chunk_pool_ledger.free.size() - 1; pos >= 0; --pos) {
            const int32_t idx = chunk_pool_ledger.free[(size_t) pos];
            if (idx >= 0 && (size_t) idx < chunk_pool.size() && chunk_pool[(size_t) idx].group == gid) {
                return pos;
            }
        }
        return -1;
    }

    bool has_free_for_group(int32_t gid) const {
        return find_free_pos_for_group(gid) >= 0;
    }

    int32_t select_group_for_restore(int32_t preferred_gid) const {
        if (chunk_pool_groups.empty()) return -1;
        if (preferred_gid >= 0) {
            if ((size_t) preferred_gid >= chunk_pool_groups.size()) return -1;
            const auto & grp = chunk_pool_groups[(size_t) preferred_gid];
            return grp.alive < grp.target ? preferred_gid : -1;
        }
        std::vector<int32_t> alive(chunk_pool_groups.size());
        std::vector<int32_t> target(chunk_pool_groups.size());
        for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
            alive[g]  = chunk_pool_groups[g].alive;
            target[g] = chunk_pool_groups[g].target;
        }
        return llama_moe::select_pool_group_for_restore(alive, target);
    }

    int32_t select_group_for_target_grow() const {
        if (chunk_pool_groups.empty()) return -1;
        std::vector<int32_t> cur(chunk_pool_groups.size());
        std::vector<int32_t> cap(chunk_pool_groups.size());
        for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
            cur[g] = chunk_pool_groups[g].target;
            cap[g] = chunk_pool_groups[g].init_target;
        }
        return llama_moe::select_pool_group_for_restore(cur, cap);
    }

    void sync_pool_group_targets_to_alive() {
        for (auto & grp : chunk_pool_groups) {
            grp.target = grp.alive;
        }
    }

    void restore_pool_group_targets_full() {
        for (auto & grp : chunk_pool_groups) {
            grp.target = grp.init_target;
        }
    }

    /// 半全局池：init 时创建 N 个 chunk（3 family），每个 buffer 只 map 一次；
    /// 之后 alloc/free 只做 slab bind/unbind，不再做 HAP map/free。
    bool make_pool_entry(chunk_pool_entry & pc, int32_t gid) {
        if (gid < 0 || (size_t) gid >= chunk_pool_groups.size()) return false;
        const auto & grp = chunk_pool_groups[(size_t) gid];
        pc.group = gid;
        ggml_init_params ip = { 3 * ggml_tensor_overhead(), nullptr, true };
        pc.ctx = ggml_init(ip);
        if (!pc.ctx) return false;
        for (size_t fi = 0; fi < pc.tensors.size(); ++fi) {
            const ggml_tensor * src = grp.src[fi];
            ggml_tensor * t = ggml_new_tensor_3d(pc.ctx, src->type,
                    src->ne[0], src->ne[1], chunk_slots);
            if (!t || !moe_mark_compact_if_needed(grp.buft, t, grp.compact[fi])) {
                for (size_t fj = 0; fj < fi; ++fj) {
                    moe_unmark_compact(grp.buft, pc.tensors[fj]);
                }
                ggml_free(pc.ctx);
                pc.ctx = nullptr;
                return false;
            }
            ggml_set_name(t, (std::string(ggml_get_name(src)) + ".pool").c_str());
            pc.tensors[fi] = t;
        }
        pc.buf = ggml_backend_alloc_ctx_tensors_from_buft(pc.ctx, grp.buft);
        if (!pc.buf || std::any_of(pc.tensors.begin(), pc.tensors.end(),
                [&](const ggml_tensor * t) { return !t || t->buffer != pc.buf; })) {
            for (ggml_tensor * pt : pc.tensors) {
                moe_unmark_compact(grp.buft, pt);
            }
            if (pc.buf) ggml_backend_buffer_free(pc.buf);
            pc.buf = nullptr;
            ggml_free(pc.ctx);
            pc.ctx = nullptr;
            return false;
        }
        ggml_backend_buffer_set_usage(pc.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        pc.bytes = ggml_backend_buffer_get_size(pc.buf);
        const auto procs = lookup_fixedva_procs(pc.buf);
        if (!procs.ext_prepare || !procs.ext_prepare(pc.buf)) {
            // 与 k8_alloc_chunk 的 fail-closed 回滚一致：只有确认 DSP unmap 成功才释放；
            // 否则 quarantine（进程级泄漏，无 UAF）。
            const bool unmapped = procs.ext_unmap && procs.ext_unmap(pc.buf);
            const auto act = llama_moe::classify_prepare(false, unmapped);
            if (act == llama_moe::prepare_action::free_buffer) {
                ggml_backend_buffer_free(pc.buf);
                ggml_free(pc.ctx);
                pc.buf = nullptr;
                pc.ctx = nullptr;
            } else {
                moe_log("chunk-pool: ext_prepare failed and unmap unconfirmed; quarantine buffer (intentional leak)");
                chunk_paging_alloc_blocked = true;
                pc.unmap_failed = true;
                // The backing stays mapped on the DSP; record it exactly once before
                // dropping the staging pointers so mapped-bytes / bank-fallback
                // guards see the quarantined bytes.
                paging_quarantined_bytes += pc.bytes;
                pc.buf = nullptr;   // 不释放，交给 quarantine
                pc.ctx = nullptr;
            }
            return false;
        }
        return true;
    }

    /// 压力 release：把一个**空闲**池 chunk unmap+free，真正把内存还回 OS。
    /// 只处理 owner==-1（已在 free 栈里）的 chunk；floor 以下不动。
    size_t trim_chunk_pool_one(int32_t preferred_idx = -1) {
        if (!chunk_paging_pool_trim || chunk_pool_ledger.free.empty()) return 0;
        if (decode_active.load(std::memory_order_relaxed) != 0) return 0;
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        if (chunk_pool_alive <= chunk_pool_floor) return 0;
        int32_t free_pos = -1;
        if (preferred_idx >= 0) {
            for (int32_t pos = (int32_t) chunk_pool_ledger.free.size() - 1; pos >= 0; --pos) {
                if (chunk_pool_ledger.free[(size_t) pos] == preferred_idx) {
                    free_pos = pos;
                    break;
                }
            }
            if (free_pos < 0) return 0;
        } else if (chunk_pool_groups.size() <= 1) {
            free_pos = (int32_t) chunk_pool_ledger.free.size() - 1;
        } else {
            int32_t best_surplus = 0;
            for (int32_t pos = (int32_t) chunk_pool_ledger.free.size() - 1; pos >= 0; --pos) {
                const int32_t cand_idx = chunk_pool_ledger.free[(size_t) pos];
                if (cand_idx < 0 || (size_t) cand_idx >= chunk_pool.size()) continue;
                const int32_t gid = chunk_pool[(size_t) cand_idx].group;
                if (gid < 0 || (size_t) gid >= chunk_pool_groups.size()) continue;
                const int32_t surplus = chunk_pool_groups[(size_t) gid].alive - chunk_pool_groups[(size_t) gid].floor;
                if (surplus > best_surplus) {
                    best_surplus = surplus;
                    free_pos = pos;
                }
            }
            if (free_pos < 0) {
                free_pos = (int32_t) chunk_pool_ledger.free.size() - 1;
            }
        }
        const int32_t idx = chunk_pool_ledger.free[(size_t) free_pos];
        auto & pc = chunk_pool[(size_t) idx];
        if (!pc.buf || !pc.ctx) return 0;
        if (pc.unmap_failed) return 0;
        // The destination stack is only known after ext_unmap(). Reserve all
        // three before taking the free index: a bad_alloc here leaves the free
        // stack and the DSP mapping untouched, and the post-unmap commit below
        // cannot allocate. Otherwise an unmapped/freed chunk could escape the
        // ledger (and mapped-bytes recompute) under low memory.
        if (!llama_moe::reserve_pool_trim_slots(chunk_pool_ledger.vacant,
                    chunk_pool_ledger.quarantined, chunk_pool_ledger.unmapped)) {
            moe_log("chunk-pool: trim ledger reserve failed pool=%d; keep free entry (no unmap)",
                    (int) idx);
            return 0;
        }
        chunk_pool_ledger.free.erase(chunk_pool_ledger.free.begin() + free_pos);
        const size_t bytes = pc.bytes;
        const int32_t pc_gid = pc.group;
        const auto procs = lookup_fixedva_procs(pc.buf);
        const bool inject_fail = moe_chunk_paging_fail_pool_unmap();
        const bool unmapped = !inject_fail && procs.ext_unmap && procs.ext_unmap(pc.buf);
        if (inject_fail) {
            moe_log("chunk-pool: TEST fault_injection pool unmap fail pool=%d", (int) idx);
        }
        const auto action = llama_moe::classify_trim(true, true, false, unmapped,
                chunk_paging_pool_unmap_only);
        if (action == llama_moe::trim_action::quarantine) {
            // DSP unmap 未确认：不能 free（否则 UAF/设备 reboot 风险）。
            // 从 free 栈摘掉并标 quarantine；mapped 账本保持不变。
            pc.unmap_failed = true;
            chunk_pool_ledger.push_quarantined(idx);
            sync_pool_pager_budget();
            moe_log("chunk-pool: trim unmap NOT confirmed pool=%d; quarantine (intentional leak, no UAF)", (int) idx);
            return 0;
        }
        if (action == llama_moe::trim_action::unmap_only) {
            // 诊断臂：只确认 DSP unmap，不 free host buffer/ctx；不可复用、不报 reclaim 字节。
            pc.unmapped_only = true;
            chunk_pool_ledger.push_unmapped(idx);
            const bool accounted = llama_moe::release_pool_mapped_bytes(
                    chunk_pool_bytes, chunk_pool_host_retained_bytes, bytes, true);
            if (!accounted) {
                moe_log("chunk-pool: unmap-only mapped ledger underflow pool=%d bytes=%zu "
                        "mapped=%zu; clamped", (int) idx, bytes, chunk_pool_bytes);
            }
            sync_pool_pager_budget();
            recompute_window_bytes();
            pool_check_invariants("unmap-only");
            moe_log("chunk-pool: unmap-only pool=%d mapped=%.2f MiB host_retained=%.2f MiB "
                    "(DSP unmapped, host buffer retained; diagnostic)",
                    (int) idx, chunk_pool_bytes / 1024.0 / 1024.0,
                    chunk_pool_host_retained_bytes / 1024.0 / 1024.0);
            if (chunk_paging_trace) {
                moe_profile_log("{\"ev\":\"chunk-pool-unmap-only\",\"pool\":%d,"
                        "\"bytes\":%zu,\"alive\":%d,\"mapped_bytes\":%zu,"
                        "\"host_retained_bytes\":%zu}",
                        (int) idx, bytes, (int) chunk_pool_alive, chunk_paging_mapped_bytes,
                        chunk_pool_host_retained_bytes);
            }
            return 0;
        }
        ggml_backend_buffer_free(pc.buf);
        ggml_free(pc.ctx);
        pc.buf = nullptr;
        pc.ctx = nullptr;
        pc.tensors = {};
        pc.bytes = 0;
        if (!llama_moe::release_pool_mapped_bytes(
                chunk_pool_bytes, chunk_pool_host_retained_bytes, bytes, false)) {
            moe_log("chunk-pool: trim mapped ledger underflow pool=%d bytes=%zu mapped=%zu; "
                    "clamped", (int) idx, bytes, chunk_pool_bytes);
        }
        --chunk_pool_alive;
        if (pc_gid >= 0 && (size_t) pc_gid < chunk_pool_groups.size() &&
            chunk_pool_groups[(size_t) pc_gid].alive > 0) {
            --chunk_pool_groups[(size_t) pc_gid].alive;
        }
        chunk_pool_ledger.vacant.push_back(idx);
        pool_check_invariants("trim");
        sync_pool_pager_budget();
        recompute_window_bytes();
        if (chunk_paging_trace) {
            moe_profile_log("{\"ev\":\"chunk-pool-trim\",\"pool\":%d,\"group\":%d,\"alive\":%d,"
                    "\"bytes_freed\":%zu,\"mapped_bytes\":%zu,\"generation\":%llu}",
                    (int) idx, (int) pc_gid, (int) chunk_pool_alive, bytes, chunk_paging_mapped_bytes,
                    (unsigned long long) window_generation);
        }
        return bytes;
    }

    /// 压力 restore：把 trim 掉的池 chunk 重新创建并 map 一次（只补到 target）。
    size_t restore_chunk_pool_one(int64_t pressure_reserve_kib = 0, int32_t preferred_gid = -1) {
        if (chunk_paging_alloc_blocked || chunk_pool_alive >= chunk_pool_target) return 0;
        const int32_t gid = select_group_for_restore(preferred_gid);
        if (gid < 0) return 0;
        auto & grp = chunk_pool_groups[(size_t) gid];
        const size_t need_bytes = grp.chunk_bytes > 0 ? grp.chunk_bytes : chunk_paging_chunk_bytes;
        if (default_global && chunk_pool_share_slots) {
            const int64_t reserve_kib = std::max({pressure_reserve_kib, chunk_paging_grow_floor_kb,
                    (int64_t) moe_chunk_paging_grow_high_mb() * 1024});
            if (pressure_read_avail_kb() < reserve_kib + (int64_t) ((need_bytes + 1023) / 1024))
                return 0;
        }
        int32_t idx = -1;
        const bool reuse = !chunk_pool_ledger.vacant.empty();
        if (reuse) idx = chunk_pool_ledger.vacant.back();
        else idx = (int32_t) chunk_pool.size();
        // Reserve the directory entry and the free-stack slot *before* creating
        // the DSP mapping. Publishing must not allocate: otherwise a bad_alloc
        // after make_pool_entry() would leave a mapped buffer outside the
        // directory (no teardown, no quarantine accounting) under low memory.
        // A failure here changes nothing: the vacant index is still on the stack
        // and no mapping exists.
        bool reserved = true;
        if (chunk_paging_test_fail_pool_publish > 0) {
            --chunk_paging_test_fail_pool_publish;
            moe_log("chunk-pool: TEST fault_injection pool publish reserve fail (remaining %d) "
                    "alive=%d entries=%zu free=%zu vacant=%zu mapped=%zu",
                    (int) chunk_paging_test_fail_pool_publish, (int) chunk_pool_alive,
                    chunk_pool.size(), chunk_pool_ledger.free.size(),
                    chunk_pool_ledger.vacant.size(), chunk_paging_mapped_bytes);
            reserved = false;
        } else {
            reserved = llama_moe::reserve_pool_publish_slot(
                    chunk_pool, chunk_pool_ledger.free, !reuse);
        }
        if (!reserved) {
            pool_check_invariants("pool-publish-fail");
            return 0;
        }
        if (reuse) chunk_pool_ledger.vacant.pop_back();
        chunk_pool_entry pc;
        if (!make_pool_entry(pc, gid)) {
            if (reuse) chunk_pool_ledger.vacant.push_back(idx);
            return 0;
        }
        // From here on the entry vector and free stack have capacity, and both
        // chunk_pool_entry and int32_t are nothrow-movable/copyable. No
        // allocation can escape between the mapping and its directory publish.
        static_assert(std::is_nothrow_move_constructible<chunk_pool_entry>::value &&
                      std::is_nothrow_move_assignable<chunk_pool_entry>::value,
                      "chunk_pool_entry must stay nothrow-movable for atomic publish");
        if (reuse) {
            chunk_pool[(size_t) idx] = std::move(pc);
        } else {
            chunk_pool.push_back(std::move(pc));
        }
        chunk_pool_ledger.free.push_back(idx);
        chunk_pool_bytes += chunk_pool[(size_t) idx].bytes;
        ++chunk_pool_alive;
        ++grp.alive;
        pool_check_invariants("restore");
        sync_pool_pager_budget();
        recompute_window_bytes();
        if (chunk_paging_trace) {
            moe_profile_log("{\"ev\":\"chunk-pool-restore\",\"pool\":%d,\"group\":%d,\"alive\":%d,"
                    "\"bytes\":%zu,\"mapped_bytes\":%zu,\"generation\":%llu}",
                    (int) idx, (int) gid, (int) chunk_pool_alive, chunk_pool[(size_t) idx].bytes,
                    chunk_paging_mapped_bytes, (unsigned long long) window_generation);
        }
        return chunk_pool[(size_t) idx].bytes;
    }

    /// debug-only：检查 owner / free-list / vacant 的唯一性与索引范围。
    void pool_check_invariants(const char * where) {
        if (!chunk_paging_pool_debug) return;
        if (!chunk_pool_ledger.check(nullptr, chunk_pool_share_slots)) {
            moe_log("POOLDBG %s: ledger check failed", where);
        }
        std::vector<int32_t> mark(chunk_pool.size(), 0);
        for (int32_t idx : chunk_pool_ledger.free) {
            if (idx < 0 || (size_t) idx >= chunk_pool.size()) {
                moe_log("POOLDBG %s: free idx out of range %d", where, (int) idx);
                continue;
            }
            if (mark[(size_t) idx]++ != 0) {
                moe_log("POOLDBG %s: duplicate free idx %d", where, (int) idx);
            }
        }
        for (size_t il = 0; il < chunk_pool_ledger.owner.size(); ++il) {
            const int32_t expect_gid = pool_group_of(il);
            for (size_t g = 0; g < chunk_pool_ledger.owner[il].size(); ++g) {
                const int32_t idx = chunk_pool_ledger.owner[il][(size_t) g];
                if (idx < 0) continue;
                if ((size_t) idx >= chunk_pool.size()) {
                    moe_log("POOLDBG %s: owner out of range layer=%zu g=%zu idx=%d", where, il, g, (int) idx);
                    continue;
                }
                if (expect_gid >= 0 && chunk_pool[(size_t) idx].group != expect_gid) {
                    moe_log("POOLDBG %s: owner group mismatch layer=%zu g=%zu idx=%d expect=%d got=%d",
                            where, il, g, (int) idx, (int) expect_gid, (int) chunk_pool[(size_t) idx].group);
                }
                if (mark[(size_t) idx]++ != 0 && !chunk_pool_share_slots) {
                    moe_log("POOLDBG %s: owner duplicates free/vacant/owner idx=%d layer=%zu g=%zu",
                            where, (int) idx, il, g);
                }
                if (!chunk_pool[(size_t) idx].buf && !chunk_pool[(size_t) idx].slots) {
                    moe_log("POOLDBG %s: owner points to empty entry idx=%d layer=%zu g=%zu",
                            where, (int) idx, il, g);
                }
            }
        }
        for (int32_t idx : chunk_pool_ledger.vacant) {
            if (idx < 0 || (size_t) idx >= chunk_pool.size()) {
                moe_log("POOLDBG %s: vacant idx out of range %d", where, (int) idx);
            } else if (mark[(size_t) idx]++ != 0) {
                moe_log("POOLDBG %s: vacant duplicates free/owner idx=%d", where, (int) idx);
            }
        }
        for (int32_t idx : chunk_pool_ledger.pf_borrowed) {
            if (idx < 0 || (size_t) idx >= chunk_pool.size()) {
                moe_log("POOLDBG %s: pf_borrowed idx out of range %d", where, (int) idx);
            } else if (mark[(size_t) idx]++ != 0) {
                moe_log("POOLDBG %s: pf_borrowed duplicates free/owner/vacant idx=%d", where, (int) idx);
            }
        }
        int32_t sum_alive = 0, sum_target = 0;
        for (const auto & grp : chunk_pool_groups) {
            sum_alive  += grp.alive;
            sum_target += grp.target;
        }
        if (sum_alive != chunk_pool_alive) {
            moe_log("POOLDBG %s: group alive sum %d != chunk_pool_alive %d", where, (int) sum_alive, (int) chunk_pool_alive);
        }
        if (sum_target != chunk_pool_target) {
            moe_log("POOLDBG %s: group target sum %d != chunk_pool_target %d", where, (int) sum_target, (int) chunk_pool_target);
        }
    }

    /// trim/restore 后让 pager 的逻辑 cap 跟随“可用池条目”，避免继续 offer 不可能的 alloc。
    /// 不可用 = 已 trim 掉（vacant）或 unmap 未确认 quarantine 的条目。
    void sync_pool_pager_budget() {
        if (!pager || chunk_paging_pool_chunks_eff <= 0 || !chunk_paging_pool_churn) return;
        // Shared backings grow on demand; physical entries and logical bindings
        // have different budgets. Allocation enforces the physical pool limit.
        if (chunk_pool_share_slots) return;
        const int32_t base = pager->n_layers() * pager->base_chunks();
        const int32_t cap = chunk_pool_budget_cap > 0 ? chunk_pool_budget_cap
                                                      : base + chunk_pool_target;
        const int32_t usable = std::max(0, chunk_pool_alive
                - (int32_t) chunk_pool_ledger.quarantined.size()
                - (int32_t) chunk_pool_ledger.unmapped.size());
        int32_t want = std::min(cap, base + usable);
        want = std::max(want, base);
        pager->set_budget(want);
        chunk_paging_budget_chunks = want;
    }

    void init_chunk_pool(int64_t pressure_reserve_kib = 0) {
        if (!chunk_paging || chunk_paging_pool_chunks_eff <= 0) {
            return;
        }
        if (chunk_paging_layers.empty()) {
            return;
        }
        const size_t il0 = (size_t) chunk_paging_layers[0];
        if (il0 >= window_arenas.size() || !window_arenas[il0]) {
            throw std::runtime_error("chunk-pool: first paging layer has no arena");
        }
        auto & arena0 = *window_arenas[il0];
        if (arena0.k8_entries.size() != 3) {
            throw std::runtime_error("chunk-pool: requires the 3-family split layout");
        }
        // Partition participating layers into layout-compatible pool groups by
        // (fam, compact_q3k, type, shape, stride, buffer_type). Homogeneous
        // models produce a single group; mixed-precision MoE bundles (e.g.
        // Q3_K compact + Q2_K) get one partition per layout signature so layers
        // never share incompatible physical backings.
        chunk_pool_groups.clear();
        chunk_pool_layer_group.assign(layers.size(), -1);
        std::vector<int32_t> group_rep_layer;
        const size_t base_n = (size_t) std::max(1, pager->base_chunks());
        for (int32_t il : chunk_paging_layers) {
            const auto & arena = window_arenas.at((size_t) il);
            if (!arena || arena->k8_entries.size() != arena0.k8_entries.size()) {
                throw std::runtime_error(format("chunk-pool: incompatible family count at layer %d", il));
            }
            for (size_t i = 0; i < arena->k8_entries.size(); ++i) {
                const auto & e = arena->k8_entries[i];
                if (!e.view || !e.view->buffer) {
                    throw std::runtime_error(format("chunk-pool: missing weight tensor at layer %d family %zu", il, i));
                }
            }
            int32_t matched_gid = -1;
            for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
                const auto & rep = *window_arenas.at((size_t) group_rep_layer[g]);
                bool same = true;
                for (size_t i = 0; i < rep.k8_entries.size(); ++i) {
                    const auto & a = rep.k8_entries[i];
                    const auto & b = arena->k8_entries[i];
                    if (a.fam != b.fam || a.compact_q3k != b.compact_q3k ||
                        a.view->type != b.view->type ||
                        !ggml_are_same_shape(a.view, b.view) || !ggml_are_same_stride(a.view, b.view) ||
                        ggml_backend_buffer_get_type(a.view->buffer) != ggml_backend_buffer_get_type(b.view->buffer)) {
                        same = false;
                        break;
                    }
                }
                if (same) {
                    matched_gid = (int32_t) g;
                    break;
                }
            }
            if (matched_gid < 0) {
                matched_gid = (int32_t) chunk_pool_groups.size();
                chunk_pool_group grp;
                grp.buft = ggml_backend_buffer_get_type(arena->k8_entries[0].view->buffer);
                grp.chunk_bytes = arena->bytes / base_n;
                for (size_t fi = 0; fi < grp.src.size(); ++fi) {
                    grp.src[fi]     = arena->k8_entries[fi].view;
                    grp.compact[fi] = arena->k8_entries[fi].compact_q3k;
                    if (chunk_pool_share_slots) {
                        const char * dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR");
                        if (!dir || !*dir)
                            throw std::runtime_error("chunk-pool: shared slots require offline tiled weights");
                        grp.slot_bytes[fi] = moe_packed_slot_bytes(grp.buft, grp.src[fi], grp.compact[fi]);
                        if (!grp.slot_bytes[fi]) throw std::runtime_error("chunk-pool: unsupported shared weight layout");
                    }
                }
                chunk_pool_groups.push_back(grp);
                group_rep_layer.push_back(il);
            }
            chunk_pool_groups[(size_t) matched_gid].n_layers++;
            chunk_pool_layer_group[(size_t) il] = matched_gid;
        }
        const int32_t n = chunk_paging_pool_chunks_eff;
        const int32_t extra_per_layer = std::max<int32_t>(0, pager->chunks_per_layer() - pager->base_chunks());
        std::vector<int32_t> group_layers(chunk_pool_groups.size(), 0);
        std::vector<int32_t> group_caps(chunk_pool_groups.size(), 0);
        for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
            group_layers[g] = chunk_pool_groups[g].n_layers;
            group_caps[g]   = chunk_pool_groups[g].n_layers * extra_per_layer;
        }
        const auto part_targets = llama_moe::partition_chunk_pool_targets(n, group_layers, group_caps);
        const auto part_floors  = llama_moe::partition_chunk_pool_targets(
                std::min(chunk_pool_floor, n), group_layers, part_targets);
        int32_t total_target = 0;
        for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
            chunk_pool_groups[g].init_target = part_targets[g];
            chunk_pool_groups[g].target      = part_targets[g];
            chunk_pool_groups[g].alive       = 0;
            chunk_pool_groups[g].floor       = part_floors[g];
            total_target += part_targets[g];
        }
        // owner 的列数必须是 pager 的 chunks_per_layer()，不能假设等于 chunk_slots：
        // W/chunk_slots 可以大于 chunk_slots（小 top-k 时 K 也可能大于它）。
        chunk_pool_ledger.init(layers.size(), (size_t) pager->chunks_per_layer());
        chunk_pool.clear();
        chunk_pool_ledger.free.clear();
        chunk_pool_ledger.vacant.clear();
        // Shared mode first appends one descriptor per layer/base chunk, then
        // growth chunks on demand. Reserve both groups up front: a later
        // reallocation inside restore_chunk_pool_one() would otherwise be the
        // only allocation between a DSP mapping and its directory entry.
        const size_t base_entries = chunk_pool_share_slots
                ? chunk_paging_layers.size() * (size_t) pager->base_chunks()
                : 0;
        chunk_pool.reserve(base_entries + (size_t) total_target);
        chunk_pool_ledger.free.reserve((size_t) total_target);
        const char * pressure_mode = std::getenv("LLAMA_MOE_GLOBAL_PRESSURE");
        global_pressure = chunk_pool_share_slots && chunk_paging_pool_trim &&
                          (pressure_mode ? std::strcmp(pressure_mode, "1") == 0 : default_global);
        if (const char * mode = getenv("LLAMA_MOE_TEST_RECLAIM_MODE")) {
            reclaim_experiment = mode;
            if (!chunk_pool_share_slots || (reclaim_experiment != "mixed-drop" &&
                reclaim_experiment != "mixed-keep" && reclaim_experiment != "temperature-drop"))
                throw std::runtime_error("invalid reclaim experiment configuration");
            const char * path = getenv("LLAMA_MOE_TEST_CLASSES");
            FILE * f = path ? fopen(path, "rb") : nullptr;
            reclaim_classes.resize(layers.size() * (size_t)n_expert);
            if (!f) throw std::runtime_error("missing expert temperature classes");
            const bool ok = fread(reclaim_classes.data(), 1, reclaim_classes.size(), f) == reclaim_classes.size() && fgetc(f) == EOF;
            fclose(f);
            if (!ok) throw std::runtime_error("incorrect expert class file size");
        }
        if (chunk_pool_share_slots) {
            for (int32_t il : chunk_paging_layers) {
                auto & st = layers[(size_t) il];
                auto & arena = *window_arenas[(size_t) il];
                const int32_t gid = chunk_pool_layer_group[(size_t) il];
                if (st.dec_pack_order.size() != st.shared_pack_order.size())
                    throw std::runtime_error("chunk-pool: missing packed family order");
                for (size_t i = 0; i < st.shared_pack_order.size(); ++i) {
                    const int fam = st.dec_bind_fams.at(st.dec_pack_order[i]);
                    const auto & entries = arena.k8_entries;
                    const auto entry = std::find_if(entries.begin(), entries.end(),
                            [&](const auto & e) { return e.fam == fam; });
                    if (entry == entries.end()) throw std::runtime_error("chunk-pool: missing packed family");
                    st.shared_pack_order[i] = (size_t) (entry - entries.begin());
                }
                if (reclaim_experiment == "temperature-drop") st.placement_classes = &reclaim_classes[(size_t)il*n_expert];
                // Preserve the worst simultaneous decode union and pending
                // prefetch capacity while lending holes from any base group.
                const int64_t floor = std::min<int64_t>(n_expert,
                        (int64_t) window_max_rows * model.hparams.n_expert_used) + prefetch_slots;
                st.spare_base_slots.store((int32_t) std::max<int64_t>(0, pager->base_slots() - floor));
                for (int32_t g = 0; g < pager->base_chunks(); ++g) {
                    chunk_pool_entry pc;
                    pc.group = gid;
                    for (size_t f = 0; f < pc.tensors.size(); ++f)
                        pc.tensors[f] = arena.k8_entries[f].peers[(size_t) g];
                    pc.slots.reset(new llama_moe::shared_chunk_slots(st.k8_group_width));
                    pc.slots->primary = st.shared_binding_base + g;
                    pc.slots->loan_budget = &st.spare_base_slots;
                    pc.slots->bindings = 1;
                    st.shared_chunks[(size_t) g] = pc.slots.get();
                    chunk_pool_ledger.owner[(size_t) il][(size_t) g] = (int32_t) chunk_pool.size();
                    // Arena owns the tensors and backing. Pool descriptor owns only slot metadata.
                    chunk_pool.push_back(std::move(pc));
                }
            }
        }
        chunk_pool_target = total_target;
        chunk_pool_alive = 0;
        size_t total_bytes = 0;
        if (!chunk_pool_share_slots) {
            for (size_t gid = 0; gid < chunk_pool_groups.size(); ++gid) {
                auto & grp = chunk_pool_groups[gid];
                for (int32_t i = 0; i < grp.init_target; ++i) {
                    chunk_pool_entry pc;
                    if (!make_pool_entry(pc, (int32_t) gid)) {
                        throw std::runtime_error("chunk-pool: entry creation failed");
                    }
                    total_bytes += pc.bytes;
                    const int32_t idx = (int32_t) chunk_pool.size();
                    chunk_pool_ledger.free.push_back(idx);
                    chunk_pool.push_back(std::move(pc));
                    ++grp.alive;
                    ++chunk_pool_alive;
                }
            }
        }
        chunk_pool_bytes = total_bytes;
        if (default_global && chunk_pool_share_slots) {
            while (chunk_pool_alive < chunk_pool_target && restore_chunk_pool_one(pressure_reserve_kib) > 0) {
                // Each allocation rechecks available memory before mapping the next chunk.
            }
        }
        recompute_window_bytes();
        if (chunk_pool_groups.size() > 1) {
            for (size_t g = 0; g < chunk_pool_groups.size(); ++g) {
                const auto & grp = chunk_pool_groups[g];
                moe_log("chunk-paging: pool group[%zu] layers=%d target=%d alive=%d floor=%d "
                        "type=%s compact_q3k=%d chunk_bytes=%.2f MiB",
                        g, (int) grp.n_layers, (int) grp.target, (int) grp.alive, (int) grp.floor,
                        ggml_type_name(grp.src[0]->type), (int) grp.compact[0],
                        (double) grp.chunk_bytes / 1024.0 / 1024.0);
            }
        }
        moe_log("chunk-paging: pool chunks=%d groups=%zu bytes=%.2f MiB mapped=%.2f MiB host_retained=%.2f MiB "
                "(base %d + pool %d maps)",
                total_target, chunk_pool_groups.size(), (double) chunk_pool_bytes / 1024.0 / 1024.0,
                (double) chunk_paging_mapped_bytes / 1024.0 / 1024.0,
                (double) chunk_pool_host_retained_bytes / 1024.0 / 1024.0,
                (int) chunk_paging_layers.size(), chunk_pool_alive);
        if (chunk_paging_trace) {
            moe_profile_log("{\"ev\":\"chunk-paging-pool\",\"chunks\":%d,\"groups\":%zu,\"bytes\":%zu,"
                    "\"mapped_bytes\":%zu,\"host_retained_bytes\":%zu,\"free\":%d,"
                    "\"generation\":%llu}",
                    total_target, chunk_pool_groups.size(), chunk_pool_bytes, chunk_paging_mapped_bytes,
                    chunk_pool_host_retained_bytes,
                    (int) chunk_pool_ledger.free.size(),
                    (unsigned long long) window_generation);
        }
    }

    void free_chunk_pool() {
        release_pf_delta_pool();
        for (auto & pc : chunk_pool) {
            if (pc.unmap_failed) {
                paging_quarantined_bytes += pc.bytes;
                continue;   // quarantine：不释放（进程退出时泄漏，但无 UAF）
            }
            if (pc.buf) {
                if (!pc.unmapped_only) {
                    const auto procs = lookup_fixedva_procs(pc.buf);
                    const bool unmapped = procs.ext_unmap && procs.ext_unmap(pc.buf);
                    if (!unmapped) {
                        paging_quarantined_bytes += pc.bytes;
                        continue;   // fail-closed
                    }
                }
                ggml_backend_buffer_free(pc.buf);
            }
            if (pc.ctx) ggml_free(pc.ctx);
        }
        chunk_pool.clear();
        chunk_pool_groups.clear();
        chunk_pool_layer_group.clear();
        chunk_pool_ledger.clear();
        chunk_pool_bytes = 0;
        chunk_pool_host_retained_bytes = 0;
        chunk_pool_target = 0;
        chunk_pool_alive = 0;
        chunk_pool_budget_cap = 0;
    }

    /// 清掉所有与「哪些层参与分页」相关的运行期状态（不碰 pager / 池本身）。
    /// 只用于 init 早期：pager 还没建出来的时候。
    void clear_chunk_paging_state() {
        chunk_paging_layers.clear();
        chunk_paging_layer_slot.clear();
        chunk_paging_base_chunks = 0;
    }

    /// decode 窗口丢了（arena 构建失败 / dec 绑定失败）之后的 paging 决策：
    /// 分页依赖「每层一个活 arena + dec 绑定」，窗口一关就不能继续分页。
    ///   - 显式 `LLAMA_MOE_CHUNK_PAGING=1`：用户要求的路径不可用 → 明确报错；
    ///   - auto（default_global）：同步关掉 paging 并清空参与层列表，让
    ///     init_chunk_paging()/init_chunk_pool() 直接返回，继续跑共享 bank。
    /// 曾经的 bug：只 free_arenas() + decode_window=0，chunk_paging 仍为真、
    /// chunk_paging_layers 非空，init_chunk_paging() 在空 window_arenas 上越界。
    void disable_chunk_paging_after_window_loss(const std::string & why, const char * stage) {
        if (!chunk_paging) {
            return;
        }
        if (!default_global) {
            throw std::runtime_error("LLAMA_MOE_CHUNK_PAGING=1: " + why +
                    " (the chunk pager needs one live arena per layer)");
        }
        chunk_paging = false;
        clear_chunk_paging_state();
        moe_log("chunk-paging: auto-selected paging disabled after %s; "
                "continuing on the shared bank (window closed)", stage);
    }

    /// Sum of the real base arenas used by both init_chunk_paging() and the
    /// auto byte gate. Returns 0 if any paging layer has no arena; callers let
    /// the normal init path report the missing arena instead of silently
    /// switching layouts.
    size_t chunk_paging_base_bytes_from_arenas() const {
        size_t base_bytes = 0;
        for (const int32_t il : chunk_paging_layers) {
            if (il < 0 || (size_t) il >= window_arenas.size() ||
                    !window_arenas[(size_t) il]) {
                return 0;
            }
            base_bytes += window_arenas[(size_t) il]->bytes;
        }
        return base_bytes;
    }

    /// P1: after build_arenas() the paging layout is physically known. Auto
    /// selection must use the same per-chunk bytes as init_chunk_paging()
    /// (base_bytes / n_pl / base_n over the real arena get_size values) before
    /// it commits to the global pool. If MAX_MAPS/reserve and the byte budget
    /// leave no growth chunk, the caller must rebuild the ordinary per-layer
    /// window (construction) or stay on the shared bank (recovery) instead of
    /// letting init_chunk_paging() throw on a zero-sized pool. Explicit
    /// LLAMA_MOE_GLOBAL_POOL=1 is left alone so its original hard error stays.
    /// Returns false when auto paging has no growth chunk.
    bool chunk_paging_auto_byte_gate() {
        if (!chunk_paging ||
                !llama_moe::auto_paging_byte_gate_applies(
                        default_global, moe_chunk_paging_global_pool())) {
            return true;
        }
        if (ownership_group != 1) {
            return true;
        }
        const int32_t n_pl = (int32_t) chunk_paging_layers.size();
        if (n_pl <= 0 || chunk_slots <= 0 || window_arenas.empty()) {
            return true;
        }
        const size_t il0 = (size_t) chunk_paging_layers[0];
        if (il0 >= layer_width.size() || layer_width[il0] <= 0) {
            return true;
        }
        // All auto layers have the same 88-slot width and the same chunk_slots;
        // init_chunk_paging() likewise derives chunks from the first layer.
        const int32_t chunks = layer_width[il0] / chunk_slots;
        const int32_t base_n = std::max(1, chunk_paging_base_chunks);
        const size_t base_bytes = chunk_paging_base_bytes_from_arenas();
        if (base_bytes == 0) {
            // Let init_chunk_paging() report the missing arena; do not silently
            // rebuild a different layout here.
            return true;
        }
        if (llama_moe::pool_auto_growth_capacity_from_base(
                chunk_paging_pool_chunks, n_pl, chunks, chunk_paging_budget_mb,
                base_bytes, chunk_paging_max_maps, chunk_paging_map_reserve, base_n)) {
            return true;
        }
        moe_log("chunk-paging: auto selection disabled after arena build: "
                "base_bytes=%zu chunk_bytes=%zu budget_mb=%d max_maps=%d reserve=%d "
                "leave no growth chunk",
                base_bytes,
                llama_moe::pool_chunk_bytes_from_base(base_bytes, n_pl, base_n),
                (int) chunk_paging_budget_mb, (int) chunk_paging_max_maps,
                (int) chunk_paging_map_reserve);
        return false;
    }

    /// arena / dec binding 就绪后：校验 chunk 拓扑、建 pager、只映射 base chunk。
    void init_chunk_paging(bool restoring_at_boundary = false) {
        if (!chunk_paging) {
            return;
        }
        const int32_t K = (int32_t) k8_backings;
        const int32_t n_pl = (int32_t) chunk_paging_layers.size();
        // 先校验再索引：配置阶段只覆盖「有 decode 窗口的启用层」，而 arena 只在
        // decode_window>0 且绑定成功时才存在。任何一个分页层没有 arena（例如
        // build_arenas() 失败后走了 free_arenas()）都在这里明确拒绝，不能先读
        // chunk_paging_layers[0] / window_arenas[il]。
        if (n_pl <= 0) {
            throw std::runtime_error("chunk-paging: no layer is eligible for paging");
        }
        if (window_arenas.empty() || (size_t) chunk_paging_layers[0] >= layer_width.size()) {
            throw std::runtime_error(
                "chunk-paging: no decode-window arena (build_arenas() failed or the window was "
                "closed); refusing to start the pager without per-layer arenas");
        }
        const int32_t width = layer_width[(size_t) chunk_paging_layers[0]];
        // per = 每个 chunk 的 slot 数（= chunk_slots），不是 chunk 数。
        // 2026-11-19 真机 D2 首次运行暴露：写成 width/chunk_slots 会把 8（chunk 数）
        // 当成 slot 数去比对 base tensor 的 ne[2]（=10），init 直接拒绝。
        const int32_t per = chunk_slots;
        const int32_t chunks = width / chunk_slots;

        chunk_paging_layer_slot.assign(layers.size(), -1);
        for (int32_t pl = 0; pl < n_pl; ++pl) {
            chunk_paging_layer_slot[(size_t) chunk_paging_layers[(size_t) pl]] = pl;
        }

        ggml_backend_buffer_type_t family_buft = nullptr;
        for (int32_t pl = 0; pl < n_pl; ++pl) {
            const size_t il = (size_t) chunk_paging_layers[(size_t) pl];
            auto & st = layers[il];
            if (il >= window_arenas.size()) {
                throw std::runtime_error(format("chunk-paging: layer %zu has no arena slot "
                        "(arenas=%zu)", il, window_arenas.size()));
            }
            auto & arena = window_arenas[il];   // ownership_group==1 → arena index == layer
            if (!arena) {
                throw std::runtime_error(format("chunk-paging: layer %zu has no arena", il));
            }
            if (arena->k8_view) {
                throw std::runtime_error("chunk-paging: K8 view layout is not supported");
            }
            if (arena->k8_entries.size() != 3 || arena->parts.size() != (size_t) chunks) {
                throw std::runtime_error(format(
                    "chunk-paging: layer %zu requires the 3-family split layout with one part "
                    "per chunk (entries=%zu parts=%zu chunks=%d)",
                    il, arena->k8_entries.size(), arena->parts.size(), (int) chunks));
            }
            bool fam_seen[4] = { false, false, false, false };
            for (const auto & ke : arena->k8_entries) {
                if (ke.fam <= 0 || ke.fam >= 4 || fam_seen[ke.fam]) {
                    throw std::runtime_error(format(
                        "chunk-paging: layer %zu requires exactly families gate/up/down (fam=%d)",
                        il, ke.fam));
                }
                fam_seen[ke.fam] = true;
                if (!ke.view || !ke.view->buffer || ke.view->ne[2] != per) {
                    throw std::runtime_error(format(
                        "chunk-paging: layer %zu family %d base chunk is not a %d-slot backing",
                        il, ke.fam, (int) per));
                }
                if (ke.peers.size() != (size_t) K || ke.peers[0] != ke.view) {
                    throw std::runtime_error(format(
                        "chunk-paging: layer %zu family %d peer table must have K=%d entries",
                        il, ke.fam, (int) K));
                }
                // P1：base chunk 0..base-1 都必须已绑定（rows>1 时不止 chunk 0）。
                const int32_t n_base_this = std::max(1, chunk_paging_base_chunks);
                for (int32_t b = 0; b < n_base_this; ++b) {
                    if (b >= (int32_t) ke.peers.size() || !ke.peers[(size_t) b] ||
                        !ke.peers[(size_t) b]->buffer) {
                        throw std::runtime_error(format(
                            "chunk-paging: layer %zu family %d base chunk %d is not backed "
                            "(base chunks=%d, K=%d)",
                            il, ke.fam, (int) b, (int) n_base_this, (int) K));
                    }
                }
                if (!moe_slab_bind_sparse_proc(ke.view)) {
                    throw std::runtime_error(
                        "chunk-paging: backend has no ggml_backend_slab_bind_sparse");
                }
                auto buft = ggml_backend_buffer_get_type(ke.view->buffer);
                if (!family_buft) {
                    family_buft = buft;
                } else if (family_buft != buft) {
                    throw std::runtime_error(
                        "chunk-paging: the 3 families must share one buffer type "
                        "(a chunk is a single backing)");
                }
            }
            // P1：base part 张量数 = 3 family × base_chunks（rows==1 时仍是 3）。
            if (arena->parts[0].tensors.size() != (size_t) (3 * std::max(1, chunk_paging_base_chunks))) {
                throw std::runtime_error(format(
                    "chunk-paging: layer %zu base part must hold exactly 3×%d tensors (got %zu)",
                    il, (int) std::max(1, chunk_paging_base_chunks),
                    arena->parts[0].tensors.size()));
            }
            const auto procs = lookup_fixedva_procs(arena->parts[0].buf);
            if (!procs.ext_prepare || !procs.ext_unmap) {
                throw std::runtime_error(
                    "chunk-paging: requires ggml_backend_extended_prepare_buffer and "
                    "ggml_backend_extended_unmap_buffer");
            }
            st.k8_group_width = per;
            st.k8_backings = K;
            if (global_spare_target) st.global_clock = &global_access_age;
            if (chunk_pool_share_slots) st.shared_binding_base = 1 + (int32_t) il * 8;
            // 只常驻 base chunk（chunk 0..base-1）；其余 chunk 的 slot 在页表里标记为
            // absent（inactive）。base 数见上面 P1 的公式（rows==1 时也要
            // 覆盖 top_k + 预读保留位，不再恒为 1）。
            const uint32_t base_mask = (1u << std::max(1, std::min(chunk_paging_base_chunks, K))) - 1u;
            st.k8_missing = (uint8_t) (((1u << K) - 1u) & ~base_mask);
        }

        // 预算：默认 0 = 全窗（容量与今天一致，只是延迟分配 + 可逐 chunk 回收）。
        llama_moe::chunk_pager::config cfg;
        cfg.n_layers = n_pl;
        cfg.slots_per_layer = width;
        cfg.slots_per_chunk = chunk_slots;
        cfg.max_resident_chunks = 0;
        cfg.hot_age = chunk_paging_hot_age;
        // P1：base chunk 数由批宽推导（rows × top_k + 预读保留位，rows==1 也计入）。
        // 0 = 让 pager 按 required_base_slots() 自己推导（与这里的公式同源）。
        // base_chunks_for() 推导装不下时会截到 chunks/layer-1，随后构造器的 base
        // 容量校验会拒绝 —— 不允许"静默少 base、运行期再抛容量不足"。
        cfg.base_chunks = 0;
        cfg.rows = std::max<int32_t>(1, window_max_rows);
        cfg.n_expert_used = (int32_t) model.hparams.n_expert_used;
        cfg.n_expert = (int32_t) n_expert;
        // 让 pager 的自动推导与上面的显式 base_chunks 用同一套规则（见 P1 的 base 容量）。
        cfg.prefetch_slots = (int32_t) prefetch_slots;
        cfg.grow_burst = chunk_paging_grow_burst;
        // P2：内存富余门限（0 = 关闭，默认路径不读 /proc、行为不变）。
        cfg.grow_floor_kb = chunk_paging_grow_floor_kb;

        size_t base_bytes = 0;
        for (int32_t pl = 0; pl < n_pl; ++pl) {
            base_bytes += window_arenas[(size_t) chunk_paging_layers[(size_t) pl]]->bytes;
        }
        // P1：base_bytes 现在含 **base_chunks 个** chunk（rows>1 时 >1）。单 chunk 字节
        // 必须按 base_chunks 均分，否则 rows=4 时全窗字节会被放大 4 倍（账本/预算/
        // 压力目标全部失真）。
        const size_t base_n = (size_t) std::max(1, chunk_paging_base_chunks);
        // Keep this exact formula shared with chunk_paging_auto_byte_gate():
        // both use the physical arena get_size bytes divided by n_pl/base_n.
        // The auto gate must not use layer_window_bytes_per_slot()'s raw
        // prefill estimate, which is ~16% smaller on the W80/D8 model.
        const size_t chunk_bytes_one = llama_moe::pool_chunk_bytes_from_base(
                base_bytes, n_pl, (int32_t) base_n);
        // 账本口径（ROADMAP §4.3 / moe-window-resize / check-w80-pressure 依赖）：
        // window_bytes 保持"配置全窗字节"不变；paging 自己的"当前映射字节"另记。
        chunk_paging_full_bytes = base_bytes * (size_t) chunks / base_n;
        chunk_paging_mapped_bytes = base_bytes;
        chunk_paging_chunk_bytes = chunk_bytes_one;
        window_bytes = chunk_paging_full_bytes;
        if (chunk_paging_budget_mb > 0) {
            const int64_t chunk_bytes = (int64_t) std::max<size_t>(1, chunk_bytes_one);
            int64_t want = ((int64_t) chunk_paging_budget_mb * 1024 * 1024) / chunk_bytes;
            want = std::max<int64_t>((int64_t) n_pl * (int64_t) base_n, want);   // 不低于 base 下限
            want = std::min<int64_t>((int64_t) n_pl * chunks, want);             // 不超过全窗
            cfg.max_resident_chunks = (int32_t) want;
        }
        if (chunk_paging_budget_chunks_cfg > 0) {
            int64_t want = (int64_t) chunk_paging_budget_chunks_cfg;
            want = std::max<int64_t>((int64_t) n_pl * (int64_t) base_n, want);
            want = std::min<int64_t>((int64_t) n_pl * chunks, want);
            if (cfg.max_resident_chunks == 0 || want < cfg.max_resident_chunks) {
                cfg.max_resident_chunks = (int32_t) want;
            }
            if (cfg.max_resident_chunks > 0) {
                chunk_paging_full_bytes = chunk_bytes_one * (size_t) cfg.max_resident_chunks;
                window_bytes = chunk_paging_full_bytes;
            }
        }
        // 映射数上限（防 HAP/DSP 侧大量小映射卡死；见 DEVICE-RESULTS §11.2/§12）。
        // 与显式预算取较小者；默认 224。
        // Each layer's permanent chunks share parts[0]. Only a growth chunk
        // consumes another mapping. The pager budget is in logical chunks.
        if (chunk_paging_max_maps > 0) {
            const int64_t base_total = (int64_t) n_pl * base_n;
            const int64_t map_budget = (int64_t) chunk_paging_max_maps - chunk_paging_map_reserve;
            const int64_t growth_maps = std::max<int64_t>(0, map_budget - n_pl);
            const int64_t total = (int64_t) n_pl * chunks;
            const int64_t eff = std::min(total, base_total + growth_maps);
            if (n_pl > map_budget) {
                moe_log("chunk-paging: %d permanent mappings exceed MAX_MAPS(%d)-reserve(%d); growth disabled",
                        (int) n_pl, (int) chunk_paging_max_maps, (int) chunk_paging_map_reserve);
            }
            if (eff < total && (cfg.max_resident_chunks == 0 || eff < cfg.max_resident_chunks)) {
                cfg.max_resident_chunks = (int32_t) eff;
                moe_log("chunk-paging: resident maps capped at %d chunks (full window %d); "
                        "set LLAMA_MOE_CHUNK_MAX_MAPS=0 to disable", (int) eff, (int) total);
            }
        }
        // 半全局池：池 chunk 在 init 一次性映射；pager 的常驻上限 = base + 池大小，
        // 池耗尽时 next() 会先 free（返回池 chunk）再 alloc（全局 churn）。
        if (chunk_paging_pool_chunks > 0) {
            const int64_t max_extra = (int64_t) n_pl * (int64_t) (chunks - base_n);
            // P1：单 chunk 字节要除以 base_chunks（base_bytes 含 base_chunks 个 chunk）。
            const int64_t chunk_bytes = (int64_t) std::max<size_t>(1, chunk_bytes_one);
            const auto plan = llama_moe::plan_chunk_pool(
                    chunk_paging_pool_chunks, n_pl, chunks, chunk_paging_budget_mb,
                    (size_t) chunk_bytes, chunk_paging_max_maps, chunk_paging_map_reserve,
                    chunk_paging_pool_churn, base_n);
            const int64_t eff = plan.pool_chunks;
            chunk_paging_pool_chunks_eff = (int32_t) eff;
            if (eff < chunk_paging_pool_chunks) {
                moe_log("chunk-paging: pool chunks clamped %d -> %d (window extra=%d, "
                        "max_maps=%d reserve=%d budget_mb=%d)",
                        (int) chunk_paging_pool_chunks, (int) eff, (int) max_extra,
                        (int) chunk_paging_max_maps, (int) chunk_paging_map_reserve,
                        (int) chunk_paging_budget_mb);
            }
            if (eff <= 0) {
                if (chunk_paging_global_pool) {
                    throw std::runtime_error("LLAMA_MOE_GLOBAL_POOL=1 but pool chunks clamp to 0; "
                                             "increase LLAMA_MOE_CHUNK_POOL_CHUNKS / MAX_MAPS");
                }
                moe_log("chunk-paging: pool disabled by clamps (request=%d)",
                        (int) chunk_paging_pool_chunks);
            } else if (chunk_pool_share_slots) {
                chunk_pool_budget_cap = cfg.max_resident_chunks;
                moe_log("chunk-paging: shared pool physical limit=%d base chunks=%d",
                        (int) eff, n_pl * base_n);
            } else if (chunk_paging_pool_churn) {
                // 池满后允许 pager free→alloc（跨层重平衡）。pager 的 free 候选**优先空 chunk**，
                // 但允许回收 occupied warm chunk；只有在 mutex 获取失败时才强制 empty-only。
                cfg.max_resident_chunks = plan.resident_budget;
                chunk_pool_budget_cap = cfg.max_resident_chunks;
                moe_log("chunk-paging: pool enabled chunks=%d budget_chunks=%d (churn ON; pager prefers empty, lock-fail empty-only)",
                        (int) eff, (int) cfg.max_resident_chunks);
            } else {
                // 固定池、贪心分配，池耗尽后停止增长（不做预算 churn）。
                cfg.max_resident_chunks = 0;
                moe_log("chunk-paging: pool enabled chunks=%d budget_chunks=unlimited "
                        "(pool-exhausted => growth stops, no churn)", (int) eff);
            }
        }
        pager.reset(new llama_moe::chunk_pager(cfg));
        if (pager->base_chunks() != chunk_paging_base_chunks) {
            throw std::runtime_error(format("chunk-paging: pager base_chunks=%d disagrees with "
                    "runtime base_chunks=%d", (int) pager->base_chunks(),
                    (int) chunk_paging_base_chunks));
        }
        chunk_paging_budget_chunks = cfg.max_resident_chunks;

        // Optional entropy-aware layer eviction weights ("layer:target_width,..."):
        // layers with smaller target width (more concentrated expert routing) receive
        // higher eviction priority so memory-pressure shrink sheds them before dispersed
        // early/mid layers, and prealloc fills dispersed layers first.
        std::vector<int32_t> prealloc_order((size_t) n_pl);
        std::vector<int32_t> evict_prio((size_t) n_pl, 0);
        std::vector<int32_t> target_wt((size_t) n_pl, 0);
        bool any_evict_weight = false;
        for (int32_t pl = 0; pl < n_pl; ++pl) prealloc_order[(size_t) pl] = pl;
        if (const char * w_env = std::getenv("LLAMA_MOE_CHUNK_EVICT_WEIGHTS"); w_env && *w_env) {
            const char * p_str = w_env;
            while (*p_str) {
                while (*p_str == ',' || *p_str == ' ' || *p_str == '\t') ++p_str;
                if (!*p_str) break;
                char * end1 = nullptr;
                const long il = std::strtol(p_str, &end1, 10);
                if (end1 == p_str || *end1 != ':') break;
                char * end2 = nullptr;
                const long wt = std::strtol(end1 + 1, &end2, 10);
                if (end2 == end1 + 1) break;
                const int32_t pl = (il >= 0 && (size_t) il < layers.size()) ? chunk_paging_pl((size_t) il) : -1;
                if (pl >= 0 && pl < n_pl && wt > 0) {
                    evict_prio[(size_t) pl] = 1000 - (int32_t) wt;
                    target_wt[(size_t) pl] = (int32_t) wt;
                    any_evict_weight = true;
                }
                p_str = end2;
            }
            if (any_evict_weight) {
                double sum_wt_init = 0.0;
                int32_t n_wt_init = 0;
                for (int32_t pl = 0; pl < n_pl; ++pl) {
                    if (target_wt[(size_t) pl] > 0) {
                        sum_wt_init += (double) target_wt[(size_t) pl];
                        ++n_wt_init;
                    }
                }
                const int32_t default_prio = 1000 - (int32_t) std::lround(n_wt_init > 0 ? sum_wt_init / (double) n_wt_init : 100.0);
                for (int32_t pl = 0; pl < n_pl; ++pl) {
                    if (target_wt[(size_t) pl] == 0) {
                        evict_prio[(size_t) pl] = default_prio;
                    }
                }
                pager->set_evict_priority(evict_prio);
                std::stable_sort(prealloc_order.begin(), prealloc_order.end(), [&](int32_t a, int32_t b) {
                    return evict_prio[(size_t) a] < evict_prio[(size_t) b];
                });
                moe_log("chunk-paging: entropy-aware eviction priority enabled (first_evict=L%d, last_evict=L%d)",
                        (int) chunk_paging_layers[(size_t) prealloc_order.back()],
                        (int) chunk_paging_layers[(size_t) prealloc_order.front()]);
            }
        }

        // 只映射 base chunk（显式 host+DSP map），绝不在 init 映射其余 chunk。
        premap_chunk_paging_base(restoring_at_boundary);

        // 物理内存安全上限（仅限制本次 init prealloc 的初始分配量，不永久砍低 full_budget，
        // 这样与原神等大内存应用同时冷启动时，加载途中见 1.5 GiB 安全线即停手防 OOM/卡顿，
        // 事后原神退出、内存充裕时仍可自动 regrow 回满窗满速）。
        const int32_t max_total_chunks = n_pl * chunks;
        chunk_paging_full_budget_chunks = pager->budget() > 0 ? pager->budget() : max_total_chunks;
        int32_t prealloc_cap_chunks = chunk_paging_full_budget_chunks;
        if (chunk_paging_budget_mb == 0 && chunk_paging_pool_chunks_eff == 0 && !restoring_at_boundary) {
            const long avail_kb = pressure_read_avail_kb();
            if (avail_kb >= 0) {
                static constexpr int64_t kRamSafetyReserveKiB = 1200ll * 1024;
                const int64_t base_total = (int64_t) n_pl * (int64_t) base_n;
                const int64_t total = (int64_t) max_total_chunks;
                const int64_t usable_bytes = std::max<int64_t>(0, (avail_kb - kRamSafetyReserveKiB) * 1024);
                const int64_t chunk_bytes = (int64_t) std::max<size_t>(1, chunk_bytes_one);
                int64_t ram_cap = base_total + usable_bytes / chunk_bytes;
                ram_cap = std::max<int64_t>(base_total, std::min<int64_t>(total, ram_cap));
                if (ram_cap < prealloc_cap_chunks) {
                    prealloc_cap_chunks = (int32_t) ram_cap;
                    pager->set_budget(prealloc_cap_chunks);
                    chunk_paging_budget_chunks = prealloc_cap_chunks;
                    moe_log("chunk-paging: physical RAM init cap %d chunks (full %d, avail=%.1f MiB, reserve=1200 MiB)",
                            (int) prealloc_cap_chunks, (int) chunk_paging_full_budget_chunks, avail_kb / 1024.0);
                }
            }
        }

        // 可选 init 预分配（LLAMA_MOE_CHUNK_PREALLOC=1）：把预算内的 growth chunk 在 load 阶段
        // 跨层 round-robin 均匀分配映射，消除 Turn 1 冷启动 miss 与逐 token alloc 抖动；
        // 每分 2 块（~92 MiB）实时复查 MemAvailable，若加载途中内存逼近 1.2 GiB 立刻刹车停手。
        if (chunk_paging_prealloc && !restoring_at_boundary &&
            chunk_paging_pool_chunks_eff == 0 && !chunk_paging_alloc_blocked) {
            const int64_t t_pre_start = now_ns();
            int32_t pre_count = 0;
            size_t pre_bytes = 0;
            const int64_t chunk_kb = (int64_t) ((chunk_bytes_one + 1023) / 1024);
            static constexpr int64_t kPreallocSafetyReserveKiB = 1200ll * 1024;
            bool ram_stopped = false;
            auto try_prealloc_one = [&](int32_t pl, int32_t g) -> bool {
                if (pager->resident_chunks() >= prealloc_cap_chunks) {
                    ram_stopped = true;
                    return false;
                }
                if ((pre_count & 1) == 0) {
                    const long avail_kb = pressure_read_avail_kb();
                    if (avail_kb >= 0 && avail_kb - chunk_kb < kPreallocSafetyReserveKiB) {
                        ram_stopped = true;
                        return false;
                    }
                }
                const size_t b = k8_alloc_chunk((size_t) chunk_paging_layers[(size_t) pl], g, "prealloc");
                if (b == 0) {
                    ram_stopped = true;
                    return false;
                }
                ++pre_count;
                pre_bytes += b;
                return true;
            };
            if (any_evict_weight && prealloc_cap_chunks < max_total_chunks) {
                // Non-uniform entropy-weighted prealloc: first lift every layer to the highest
                // uniform safety floor supported by budget (3 chunks when budget >= 3*n_pl, else
                // 2 chunks), then distribute remaining chunks greedily by largest scaled target
                // deficit so hot early/tail layers reach 4 chunks within the exact same RAM.
                std::vector<int32_t> res_c((size_t) n_pl, (int32_t) base_n);
                int32_t floor_c = (int32_t) base_n;
                if (chunks >= 3 && prealloc_cap_chunks >= n_pl * 3) {
                    floor_c = std::max<int32_t>(floor_c, 3);
                } else if (chunks >= 2 && prealloc_cap_chunks >= n_pl * 2) {
                    floor_c = std::max<int32_t>(floor_c, 2);
                }
                if (floor_c > (int32_t) base_n) {
                    for (int32_t g = (int32_t) base_n; g < floor_c && !chunk_paging_alloc_blocked && !ram_stopped; ++g) {
                        for (int32_t oi = 0; oi < n_pl && !chunk_paging_alloc_blocked; ++oi) {
                            const int32_t pl = prealloc_order[(size_t) oi];
                            if (!try_prealloc_one(pl, g)) break;
                            res_c[(size_t) pl] = g + 1;
                        }
                    }
                }
                double sum_wt = 0.0;
                int32_t n_wt = 0;
                for (int32_t pl = 0; pl < n_pl; ++pl) {
                    if (target_wt[(size_t) pl] > 0) {
                        sum_wt += (double) target_wt[(size_t) pl];
                        ++n_wt;
                    }
                }
                const double mean_wt = n_wt > 0 ? sum_wt / (double) n_wt : 100.0;
                const double avg_slots = (double) prealloc_cap_chunks * (double) chunk_slots / (double) std::max(1, n_pl);
                std::vector<double> desired_slots((size_t) n_pl, avg_slots);
                for (int32_t pl = 0; pl < n_pl; ++pl) {
                    const double w = target_wt[(size_t) pl] > 0 ? (double) target_wt[(size_t) pl] : mean_wt;
                    desired_slots[(size_t) pl] = w * (avg_slots / mean_wt);
                }
                while (!chunk_paging_alloc_blocked && !ram_stopped && pager->resident_chunks() < prealloc_cap_chunks) {
                    int32_t best_pl = -1;
                    double best_def = -1e18;
                    for (int32_t pl = 0; pl < n_pl; ++pl) {
                        if (res_c[(size_t) pl] >= chunks) continue;
                        const double def = desired_slots[(size_t) pl] - (double) res_c[(size_t) pl] * (double) chunk_slots;
                        if (best_pl < 0 || def > best_def + 1e-6 ||
                            (std::abs(def - best_def) <= 1e-6 && evict_prio[(size_t) pl] < evict_prio[(size_t) best_pl])) {
                            best_pl = pl;
                            best_def = def;
                        }
                    }
                    if (best_pl < 0) break;
                    if (!try_prealloc_one(best_pl, res_c[(size_t) best_pl])) break;
                    ++res_c[(size_t) best_pl];
                }
                int32_t min_c = chunks, max_c = 0;
                for (int32_t c : res_c) {
                    min_c = std::min(min_c, c);
                    max_c = std::max(max_c, c);
                }
                moe_log("chunk-paging: non-uniform prealloc chunks/layer range=[%d..%d] (slots=[%d..%d], cap=%d)",
                        (int) min_c, (int) max_c, (int) (min_c * chunk_slots), (int) (max_c * chunk_slots),
                        (int) prealloc_cap_chunks);
            } else {
                for (int32_t g = (int32_t) base_n; g < chunks && !chunk_paging_alloc_blocked && !ram_stopped; ++g) {
                    for (int32_t oi = 0; oi < n_pl && !chunk_paging_alloc_blocked; ++oi) {
                        const int32_t pl = prealloc_order[(size_t) oi];
                        if (!try_prealloc_one(pl, g)) break;
                    }
                }
            }
            if (ram_stopped && pager->resident_chunks() < chunk_paging_full_budget_chunks) {
                chunk_paging_budget_chunks = pager->resident_chunks();
                pager->set_budget(chunk_paging_budget_chunks);
            }
            moe_log("chunk-paging: prealloc %d growth chunk(s) (%.2f MiB) in %.1f ms -> resident=%d/%d (mapped=%.2f MiB, ram_stopped=%d)",
                    (int) pre_count, pre_bytes / 1024.0 / 1024.0,
                    (now_ns() - t_pre_start) / 1e6,
                    (int) pager->resident_chunks(), (int) chunk_paging_full_budget_chunks,
                    chunk_paging_mapped_bytes / 1024.0 / 1024.0,
                    ram_stopped ? 1 : 0);
        }

        moe_log("chunk-paging: on layers=%d width=%d slots/chunk=%d chunks/layer=%d "
                "base_chunks/layer=%d (total %.2f MiB = %.2f MiB/layer) full=%.2f MiB budget_chunks=%d max_maps=%d "
                "hot_age=%lld grow_burst=%d no_tick_grow=%d grow_floor_kb=%lld headroom=%d "
                "rows=%d trace=%s",
                n_pl, (int) width, (int) chunk_slots, (int) chunks,
                (int) pager->base_chunks(), base_bytes / 1024.0 / 1024.0,
                base_bytes / 1024.0 / 1024.0 / (double) std::max(1, n_pl),
                chunk_paging_full_bytes / 1024.0 / 1024.0,
                (int) chunk_paging_budget_chunks, (int) chunk_paging_max_maps,
                (long long) chunk_paging_hot_age, (int) chunk_paging_grow_burst,
                chunk_paging_test_no_tick_grow ? 1 : 0,
                (long long) chunk_paging_grow_floor_kb,
                chunk_paging_grow_headroom ? 1 : 0,
                (int) cfg.rows,
                chunk_paging_trace ? "on" : "off");
        if (chunk_paging_trace) {
            moe_profile_log("{\"ev\":\"chunk-paging-init\",\"layers\":%d,\"width\":%d,"
                    "\"slots_per_chunk\":%d,\"grow_burst\":%d,\"max_maps\":%d,\"chunks_per_layer\":%d,\"base_bytes\":%zu,"
                    "\"full_bytes\":%zu,\"budget_chunks\":%d,\"hot_age\":%lld,"
                    "\"config_window_bytes\":%zu,\"mapped_bytes\":%zu,\"generation\":%llu,"
                    "\"base_chunks\":%d,\"base_slots\":%d,\"rows\":%d,"
                    "\"grow_floor_kb\":%lld,\"headroom\":%d}",
                    (int) n_pl, (int) width, (int) chunk_slots, (int) chunk_paging_grow_burst,
                    (int) chunk_paging_max_maps, (int) chunks, base_bytes, chunk_paging_full_bytes,
                    (int) chunk_paging_budget_chunks,
                    (long long) chunk_paging_hot_age, window_bytes, chunk_paging_mapped_bytes,
                    (unsigned long long) window_generation,
                    (int) pager->base_chunks(), (int) pager->base_slots(), (int) cfg.rows,
                    (long long) chunk_paging_grow_floor_kb, chunk_paging_grow_headroom ? 1 : 0);
        }
    }

    /// 显式映射每层的 base chunk（chunk 0）。与 K8-PREMAP 同一条 fail-closed 规则：
    /// 失败抛异常（init 失败），成功后在 part 上留 premap_backing 标记。
    void premap_chunk_paging_base(bool restoring_at_boundary) {
        // Restore is called from a synchronized pressure boundary with lookahead drained.
        if (restoring_at_boundary && (decode_active.load() || suspended_layer_width.empty())) {
            throw std::runtime_error("chunk-paging restore requires a quiescent bank-only context");
        }
        if (!restoring_at_boundary &&
                (graph_epoch != 0 || n_decode_step != 0 || n_prefill_ubatch != 0 || cur.n_layers != 0)) {
            throw std::runtime_error("chunk-paging base premap requires ctor-time ownership (init only)");
        }
        size_t maps = 0;
        uint64_t bytes = 0;
        // P1：base 可能是多个 chunk（rows>1）——它们各自是一个独立 backing，但都在
        // **同一批 parts 的 buffer 里**（同一个 buft 共享一个 part）。所以按 part 做
        // 一次 ext_prepare 就覆盖了该层所有 base chunk；这里只校验"该 part 确实是
        // base backing"，不重复映射。
        const size_t n_base = (size_t) std::max(1, chunk_paging_base_chunks);
        for (int32_t pl = 0; pl < (int32_t) chunk_paging_layers.size(); ++pl) {
            const size_t il = (size_t) chunk_paging_layers[(size_t) pl];
            auto & arena = *window_arenas[il];
            for (auto & part : arena.parts) {
                if (!part.buf) {
                    continue;
                }
                bool is_base = false;
                int32_t base_chunk = -1;
                for (const auto & ke : arena.k8_entries) {
                    for (size_t b = 0; b < n_base && b < ke.peers.size(); ++b) {
                        if (ke.peers[b] && ke.peers[b]->buffer == part.buf) {
                            is_base = true;
                            base_chunk = (int32_t) b;
                        }
                    }
                }
                if (!is_base) {
                    continue;   // 只映射 base chunk 的 backing
                }
                const auto procs = lookup_fixedva_procs(part.buf);
                if (!procs.ext_prepare) {
                    throw std::runtime_error("chunk-paging: backend has no extended_prepare proc");
                }
                part.premap_backing = true;   // prepare 开始后 unmap 状态不再确定
                const size_t size = ggml_backend_buffer_get_size(part.buf);
                const bool ok = procs.ext_prepare(part.buf);
                if (!ok) {
                    throw std::runtime_error(format(
                        "chunk-paging: base chunk premap failed at layer=%zu (size=%zu); "
                        "no other chunk was mapped", il, size));
                }
                ++maps;
                bytes += (uint64_t) size;
                if (chunk_paging_trace) {
                    moe_profile_log("{\"ev\":\"chunk-paging\",\"tick\":0,\"op\":\"premap-base\","
                            "\"layer\":%zu,\"chunk\":%d,\"bytes\":%zu,\"class\":\"warm\",\"age\":0,"
                            "\"mapped_bytes\":%zu,\"full_bytes\":%zu,\"window_bytes\":%zu,"
                            "\"generation\":%llu,\"base_chunks\":%d}",
                            il, base_chunk, size, chunk_paging_mapped_bytes, chunk_paging_full_bytes,
                            window_bytes, (unsigned long long) window_generation,
                            (int) n_base);
                }
            }
        }
        if (maps != chunk_paging_layers.size()) {
            throw std::runtime_error(format(
                "chunk-paging: expected %zu base chunk mappings, got %zu",
                chunk_paging_layers.size(), maps));
        }
        k8_premap_log("CHUNK-PAGING premap maps=%zu bytes=%llu (base chunks only)",
                maps, (unsigned long long) bytes);
    }

    /// pager layer 下标（-1 = 该层不参与分页）。
    int32_t chunk_paging_pl(size_t il) const {
        return il < chunk_paging_layer_slot.size() ? chunk_paging_layer_slot[il] : -1;
    }

    /// 一行 chunk 事件（LLAMA_MOE_CHUNK_TRACE=1；runner 按 JSONL 解析）。
    // 冻结的 chunk 事件契约（P0-RUN / 设备验收解析；改动需同步 VERIFY/P0-RUN）：
    //   {"ev":"chunk-paging","tick":N,"op":"alloc|free|alloc-rollback|premap-base",...}
    //   alloc-rollback 额外带 uncertain/unmapped（成功回滚 = uncertain 0 / unmapped 1）。
    // 字节口径一律是 **payload**（backend buffer 字节，不含 HAP size-class 放大/guard）；
    // HAP 映射量由设备侧 `ggml-hex: extended_prepare ... bytes=` 行单独统计。
    void chunk_paging_trace_line(const char * op, size_t il, int32_t chunk, size_t bytes,
                                 const char * cls, int uncertain = -1, int unmapped = -1,
                                 const char * reason = "-", int64_t elapsed_us = -1) {
        if (!chunk_paging_trace || !pager) {
            return;
        }
        const int32_t pl = chunk_paging_pl(il);
        if (pl < 0 || chunk < 0 || chunk >= pager->chunks_per_layer()) {
            return;
        }
        const auto inf = pager->info(pl, chunk, chunk_paging_age);
        if (uncertain >= 0 || unmapped >= 0) {
            moe_profile_log("{\"ev\":\"chunk-paging\",\"tick\":%lld,\"op\":\"%s\","
                    "\"layer\":%zu,\"chunk\":%d,\"bytes\":%zu,\"class\":\"%s\","
                    "\"age\":%lld,\"last_age\":%lld,\"live\":%d,\"resident\":%d,"
                    "\"absent\":%d,\"pending\":%d,\"uncertain\":%d,\"unmapped\":%d,"
                    "\"mapped_bytes\":%zu,\"full_bytes\":%zu,\"window_bytes\":%zu,"
                    "\"generation\":%llu}",
                    (long long) chunk_paging_tick_seq, op, il, chunk, bytes, cls,
                    (long long) chunk_paging_age, (long long) inf.last_age, (int) inf.live_slots,
                    (int) pager->resident_chunks_in_layer(pl),
                    (int) pager->absent_chunks_in_layer(pl),
                    (int) pager->pending_shortage(pl), uncertain, unmapped,
                    chunk_paging_mapped_bytes, chunk_paging_full_bytes, window_bytes,
                    (unsigned long long) window_generation);
            return;
        }
        moe_profile_log("{\"ev\":\"chunk-paging\",\"tick\":%lld,\"op\":\"%s\","
                "\"layer\":%zu,\"chunk\":%d,\"bytes\":%zu,\"class\":\"%s\","
                "\"age\":%lld,\"last_age\":%lld,\"live\":%d,\"resident\":%d,"
                "\"absent\":%d,\"pending\":%d,\"mapped_bytes\":%zu,\"full_bytes\":%zu,"
                "\"window_bytes\":%zu,\"generation\":%llu,\"reason\":\"%s\","
                "\"memavail_kb\":%lld,\"elapsed_us\":%lld}",
                (long long) chunk_paging_tick_seq, op, il, chunk, bytes, cls,
                (long long) chunk_paging_age, (long long) inf.last_age, (int) inf.live_slots,
                (int) pager->resident_chunks_in_layer(pl),
                (int) pager->absent_chunks_in_layer(pl),
                (int) pager->pending_shortage(pl),
                chunk_paging_mapped_bytes, chunk_paging_full_bytes, window_bytes,
                (unsigned long long) window_generation, reason,
                (long long) chunk_paging_memavail_kb, (long long) elapsed_us);
    }

    /// 回放 slot 状态到 pager：live_slots / protected。decode 边界调用（可加锁）。
    void chunk_paging_refresh() {
        if (!chunk_paging || !pager) {
            return;
        }
        const int32_t per = pager->slots_per_chunk();
        for (size_t pl = 0; pl < chunk_paging_layers.size(); ++pl) {
            const size_t il = (size_t) chunk_paging_layers[pl];
            auto & st = layers[il];
            std::lock_guard<std::mutex> lock(st.mutex);
            const int32_t win = st.window_width > 0 ? st.window_width : pager->slots_per_layer();
            const int32_t hi = std::min<int32_t>(win, pager->slots_per_layer());
            for (int32_t g = 0; g < pager->chunks_per_layer(); ++g) {
                if (!pager->resident((int32_t) pl, g)) {
                    continue;
                }
                int32_t live = 0;
                bool prot = false;
                const int32_t s_hi = std::min<int32_t>(hi, (g + 1) * per);
                if (st.manager) {
                    for (int32_t s = g * per; s < s_hi; ++s) {
                        const auto o = st.manager->slot_owner(s);
                        if (o.state == llama_moe::slot_manager::phase::resident) {
                            ++live;
                            if (st.manager->is_pinned(o.request.expert)) {
                                prot = true;
                            }
                        } else if (o.state == llama_moe::slot_manager::phase::loading) {
                            prot = true;
                        }
                    }
                } else {
                    for (int32_t s = g * per; s < s_hi; ++s) {
                        const int32_t e = st.slot_to_expert[(size_t) s];
                        if (e >= 0) {
                            ++live;
                            if (st.pinned_experts[(size_t) e]) {
                                prot = true;
                            }
                        } else if (e == kSlotPending) {
                            prot = true;
                        } else if (e == kSlotFree && st.shared_chunks[(size_t) g] &&
                                   st.shared_reservation[(size_t) g] != s % per + 1) {
                            // An aborted load or a cache reset can leave a claimed
                            // offset empty. Return just this layer's claim.
                            st.shared_chunks[(size_t) g]->release((size_t) (s % per), st.shared_binding_base + g);
                        }
                    }
                }
                pager->set_live_slots((int32_t) pl, g, live);
                pager->set_protected((int32_t) pl, g, prot);
            }
        }
    }

    void chunk_paging_touch(int32_t layer, int32_t slot) {
        if (!chunk_paging || !pager || layer < 0) {
            return;
        }
        const int32_t pl = chunk_paging_pl((size_t) layer);
        if (pl < 0) {
            return;
        }
        pager->touch(pl, slot, chunk_paging_age);
    }

    /// 批内容量不足信号（发生了 slot 级淘汰）。只有该层确实还有 absent chunk 时
    /// 才记账 —— 否则 shortage 永远消费不掉，next() 会在预算内反复 free/alloc 抖动。
    uint64_t chunk_paging_shortage_notes = 0;
    uint64_t chunk_paging_install_seen = 0;
    uint64_t chunk_paging_install_no_evict = 0;
    void chunk_paging_note_shortage(int32_t layer) {
        if (!chunk_paging || !pager || chunk_paging_alloc_blocked || layer < 0) {
            return;
        }
        const int32_t pl = chunk_paging_pl((size_t) layer);
        if (pl < 0) return;
        if (pager->absent_chunks_in_layer(pl) <= 0) {
            if (chunk_pool_share_slots && layers[(size_t) layer].shared_shortages < 4)
                ++layers[(size_t) layer].shared_shortages;
            return;
        }
        pager->note_shortage(pl);
        ++chunk_paging_shortage_notes;
        if (chunk_paging_shortage_notes <= 8) {
            moe_log("chunk-paging: shortage note layer=%d pl=%d count=%llu",
                    (int) layer, pl, (unsigned long long) chunk_paging_shortage_notes);
        }
    }

    /// 是否存在"有 shortage 且还有 absent chunk"的层：只有这种情况才值得先 free
    /// 腾一个位置再 alloc（否则 next() 的 free-腾位置分支只会白降常驻量）。
    bool chunk_paging_shortage_allocatable() const {
        if (!pager) {
            return false;
        }
        for (int32_t pl = 0; pl < pager->n_layers(); ++pl) {
            if (pager->pending_shortage(pl) > 0 && pager->absent_chunks_in_layer(pl) > 0) {
                return true;
            }
        }
        return false;
    }

    /// 分配一个 absent chunk（**一个操作只处理一个 chunk**）：
    /// staging part（3 family）→ buffer → sparse bind 加 peer（其它段保持）
    /// → ext_prepare（显式 host+DSP map）→ 发布。失败逆序回滚，pager 不 apply。
    // ── 半全局池的 alloc/free：只做 slab bind/unbind，不做 HAP map/free ──────
    void pool_clear_chunk_slots(layer_state & st, size_t il, int32_t chunk) {
        const int32_t per = st.k8_group_width;
        const int32_t win = st.window_width > 0 ? st.window_width : (pager ? pager->slots_per_layer() : 0);
        const int32_t hi = std::min<int32_t>(win, (chunk + 1) * per);
        for (int32_t s = chunk * per; s < hi; ++s) {
            const int32_t e = st.slot_to_expert[(size_t) s];
            if (e >= 0 && e < (int32_t) st.expert_to_slot.size()) {
                st.expert_to_slot[(size_t) e] = kSlotFree;
            }
            if (e >= 0 && e < (int32_t) st.protected_experts.size()) {
                st.protected_experts[(size_t) e] = 0;
            }
            st.slot_to_expert[(size_t) s] = kSlotFree;
            st.slot_age[(size_t) s] = 0;
        }
        prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
                [&](const prewarm_place & v) {
                    return v.layer == (int32_t) il && v.slot / per == chunk;
                }), prewarm_placed.end());
    }

    /// v1 全局池：free list 空时，从其它层挑一个可回收 chunk re-own。
    /// 只做 slab unbind/bind + pager apply_free，不做 HAP remap（B 形态优点）。
    /// 返回 true 表示 victim 已释放并进入 free list；false 表示没有安全 victim。
    bool k8_steal_global_pool_chunk(size_t target_il) {
        if (!chunk_paging_global_pool) return false;
        const int32_t target_gid = pool_group_of(target_il);
        int32_t best_il = -1, best_chunk = -1;
        bool best_empty = false;
        int64_t best_age = 0;
        for (size_t il2 = 0; il2 < layers.size(); ++il2) {
            if (il2 == target_il || il2 >= window_arenas.size() || !window_arenas[il2]) continue;
            if (target_gid >= 0 && pool_group_of(il2) != target_gid) continue;
            const int32_t vpl = chunk_paging_pl(il2);
            if (vpl < 0) continue;
            auto & st2 = layers[il2];
            int32_t owned = 0;
            for (int32_t c = 1; c < pager->chunks_per_layer(); ++c) {
                if (chunk_pool_ledger.owner[il2][(size_t) c] >= 0) ++owned;
            }
            if (owned <= chunk_paging_global_floor) continue;
            for (int32_t c = 1; c < pager->chunks_per_layer(); ++c) {
                if (chunk_pool_ledger.owner[il2][(size_t) c] < 0) continue;
                if (!pager->can_free(vpl, c, chunk_paging_age)) continue;
                const auto info = pager->info(vpl, c, chunk_paging_age);
                if (info.protected_) continue;
                // empty 优先；non-empty warm 也可被 re-own（旧的")
                // 内容会失效，但这是全局池的定义，不是只 steal 空页。
                const bool empty = info.live_slots == 0;
                if (best_il < 0 || (empty && !best_empty) ||
                    (empty == best_empty && info.last_age < best_age) ||
                    (empty == best_empty && info.last_age == best_age &&
                     (il2 < (size_t) best_il || (il2 == (size_t) best_il && c < best_chunk)))) {
                    best_il = (int32_t) il2;
                    best_chunk = c;
                    best_empty = empty;
                    best_age = info.last_age;
                }
            }
        }
        if (best_il < 0) return false;
        auto & vst = layers[(size_t) best_il];
        std::unique_lock<std::mutex> vlock(vst.mutex, std::defer_lock);
        if (!vlock.try_lock()) return false;
        const size_t freed = k8_release_pool_chunk((size_t) best_il, best_chunk);
        if (freed == 0) {
            if (chunk_paging_trace) {
                moe_profile_log("{\"ev\":\"global-pool-steal-fail\",\"from_layer\":%d,"
                        "\"from_chunk\":%d,\"to_layer\":%zu,\"age\":%lld}",
                        best_il, best_chunk, target_il, (long long) chunk_paging_age);
            }
            return false;
        }
        ++chunk_paging_global_steals;
        if (chunk_paging_trace) {
            moe_profile_log("{\"ev\":\"global-pool-steal\",\"from_layer\":%d,"
                    "\"from_chunk\":%d,\"to_layer\":%zu,\"age\":%lld}",
                    best_il, best_chunk, target_il, (long long) chunk_paging_age);
        }
        return true;
    }

    size_t k8_alloc_pool_chunk(size_t il, int32_t pl, int32_t chunk) {
        std::lock_guard<std::recursive_mutex> pool_lock(chunk_pool_mutex);
        auto & st = layers[il];
        auto & arena = *window_arenas[il];
        std::unique_lock<std::mutex> lock(st.mutex, std::defer_lock);
        if (!lock.try_lock()) return 0;   // 竞争时不做任何 mutation；下个边界重试
        if (!pager->can_alloc(pl, chunk)) return 0;
        if (chunk_pool_ledger.owner[il][(size_t) chunk] >= 0) return 0;
        const int32_t gid = pool_group_of(il);
        if (gid < 0 || (size_t) gid >= chunk_pool_groups.size()) return 0;
        const auto & grp = chunk_pool_groups[(size_t) gid];
        int32_t idx = -1, reservation = 0;
        int32_t free_pos = -1;
        const int32_t binding_id = st.shared_binding_base + chunk;
        if (chunk_pool_share_slots) {
            for (size_t i = 0; i < chunk_pool.size(); ++i) {
                if (chunk_pool[i].group != gid) continue;
                const auto & slots = chunk_pool[i].slots;
                if (!slots || slots->bindings == 0 || slots->bindings >= st.k8_group_width) continue;
                if (slots->loan_budget && (slots->loan_budget == &st.spare_base_slots ||
                    slots->loan_budget->load() <= 0)) continue;
                if (std::none_of(slots->owners.begin(), slots->owners.end(),
                                 [](const std::atomic<int32_t> & owner) { return owner.load() != 0; })) continue;
                for (size_t offset = 0; offset < slots->owners.size(); ++offset) {
                    if (slots->claim(offset, binding_id)) {
                        reservation = (int32_t) offset + 1;
                        idx = (int32_t) i;
                        break;
                    }
                }
                if (idx >= 0) break;
            }
        }
        if (global_spare_target && idx < 0 && !has_free_for_group(gid) &&
                grp.alive >= grp.target && in_shared_tick) {
            int off = 0;
            if (borrow_cold_slot(il, chunk, idx, off)) reservation = off + 1;
            else idx = -1;
        }
        const bool reuse = idx >= 0;
        if (!reuse) {
            free_pos = find_free_pos_for_group(gid);
            if (chunk_pool_share_slots && free_pos < 0 && grp.alive < grp.target) {
                if (!restore_chunk_pool_one(0, gid)) return 0;
                free_pos = find_free_pos_for_group(gid);
            }
            if (free_pos < 0 && !k8_steal_global_pool_chunk(il)) return 0;
            if (free_pos < 0) free_pos = find_free_pos_for_group(gid);
            if (free_pos < 0) return 0;
            idx = chunk_pool_ledger.free[(size_t) free_pos];
        }
        auto & pc = chunk_pool[(size_t) idx];
        if (chunk_pool_share_slots && !pc.slots)
            pc.slots.reset(new llama_moe::shared_chunk_slots(st.k8_group_width));
        if (!k8_change_peers(arena, (size_t) chunk, pc.tensors)) {
            if (reservation) pc.slots->release((size_t) reservation - 1, binding_id);
            return 0;
        }
        st.shared_reservation[(size_t) chunk] = reservation;
        if (!reuse) chunk_pool_ledger.free.erase(chunk_pool_ledger.free.begin() + free_pos);
        if (pc.slots) {
            if (chunk_paging_trace) moe_log("chunk-slot-bind layer=%zu chunk=%d physical=%d bindings=%d",
                                            il, chunk, idx, pc.slots->bindings + 1);
            ++pc.slots->bindings;
            st.shared_chunks[(size_t) chunk] = pc.slots.get();
        }
        pool_clear_chunk_slots(st, il, chunk);
        st.k8_missing &= (uint8_t) ~(1u << chunk);
        chunk_pool_ledger.owner[il][(size_t) chunk] = idx;
        pager->apply_alloc(pl, chunk, chunk_paging_age);
        chunk_paging_alloc_failures = 0;
        recompute_window_bytes();
        pool_check_invariants("alloc");
        return pc.bytes > 0 ? pc.bytes : (grp.chunk_bytes > 0 ? grp.chunk_bytes : chunk_paging_chunk_bytes);
    }

    // Called only after DSP synchronization and prefetch drain. Per-base-layer
    // lending limits apply across all of its chunks, not once per descriptor.
    size_t global_spare_slots() const {
        size_t spare = chunk_pool_ledger.free.size() * (size_t) chunk_slots;
        size_t base_holes = 0;
        const std::atomic<int32_t> * budget = nullptr;
        for (const auto & pc : chunk_pool) {
            if (!pc.slots || !pc.slots->bindings) continue;
            const auto & slots = *pc.slots;
            const size_t holes = std::count_if(slots.owners.begin(), slots.owners.end(),
                    [](const auto & owner) { return owner.load() == 0; });
            if (slots.loan_budget != budget) {
                if (budget) spare += std::min(base_holes, (size_t) budget->load());
                base_holes = 0;
                budget = slots.loan_budget;
            }
            if (budget) base_holes += holes;
            else spare += holes;
        }
        if (budget) spare += std::min(base_holes, (size_t) budget->load());
        return spare;
    }

    // Transfer a single cold expert's physical offset at a quiescent boundary.
    // An existing DSP peer can address only offsets in its own backing.
    // The recipient claims the offset before the old cache entry is invalidated.
    bool borrow_cold_slot(size_t il, int group, int & index, int & offset) {
        auto & target = layers[il];
        const int32_t target_gid = pool_group_of(il);
        const int bound = chunk_pool_ledger.owner_at(il, group);
        const int width = target.k8_group_width;
        uint64_t oldest = UINT64_MAX;
        int donor = -1, victim = -1;
        for (int other : chunk_paging_layers) {
            if ((size_t) other == il) continue;
            if (target_gid >= 0 && pool_group_of((size_t) other) != target_gid) continue;
            auto & st = layers[(size_t) other];
            for (int g = 0; g < pager->chunks_per_layer(); ++g) {
                const int idx = chunk_pool_ledger.owner_at(other, g);
                if (idx < 0 || (bound >= 0 && idx != bound)) continue;
                if (target_gid >= 0 && chunk_pool[(size_t) idx].group != target_gid) continue;
                auto * shared = st.shared_chunks[(size_t) g];
                if (!shared || (shared->loan_budget && shared->loan_budget == &target.spare_base_slots)) continue;
                for (int off = 0; off < width; ++off) {
                    const int slot = g * width + off;
                    const int e = st.slot_to_expert[(size_t) slot];
                    if (e < 0 || st.expert_to_slot[(size_t) e] != slot ||
                        st.pinned_experts[(size_t) e] || st.protected_experts[(size_t) e] ||
                        st.shared_reservation[(size_t) g] == off + 1 ||
                        shared->owners[(size_t) off].load() != st.shared_binding_base + g ||
                        (shared->primary == st.shared_binding_base + g && shared->loan_budget->load() <= 0) ||
                        st.slot_age[(size_t) slot] >= oldest) continue;
                    oldest = st.slot_age[(size_t) slot];
                    donor = other;
                    victim = slot;
                    index = idx;
                    offset = off;
                }
            }
        }
        if (donor < 0) return false;
        auto & st = layers[(size_t) donor];
        const int g = victim / width;
        auto & shared = *st.shared_chunks[(size_t) g];
        const int owner = st.shared_binding_base + g;
        if (!shared.transfer(offset, owner, target.shared_binding_base + group)) return false;
        const int expert = st.slot_to_expert[(size_t) victim];
        st.expert_to_slot[(size_t) expert] = kSlotFree;
        st.slot_to_expert[(size_t) victim] = kSlotFree;
        st.slot_age[(size_t) victim] = 0;
        prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
                [&](const prewarm_place & v) { return v.layer == donor && v.slot == victim; }), prewarm_placed.end());
        if (chunk_paging_trace) moe_log("chunk-slot-steal from=%d to=%zu expert=%d physical=%d offset=%d",
                                        donor, il, expert, index, offset);
        return true;
    }

    // Publish offers only after all work using these bytes has completed.
    // Age and both slot maps are checked again under the donor lock at use.
    void publish_cold_offers() {
        for (int il : chunk_paging_layers) {
            auto & target = layers[(size_t) il];
            auto & offers = target.cold_offers;
            offers.clear();
            for (int g = 0; g < pager->chunks_per_layer(); ++g) {
                auto * shared = target.shared_chunks[(size_t) g];
                if (!shared || shared->bindings < 2) continue;
                for (int off = 0; off < target.k8_group_width; ++off) {
                    const int id = shared->owners[(size_t) off].load();
                    if (!id || (id - 1) / 8 == il) continue;
                    const auto & donor = layers[(size_t) ((id - 1) / 8)];
                    const int group = (id - 1) % 8;
                    const int slot = group * donor.k8_group_width + off;
                    const int e = donor.slot_to_expert[(size_t) slot];
                    if (e < 0 || donor.shared_reservation[(size_t) group] == off + 1 ||
                        donor.protected_experts[(size_t) e] || donor.pinned_experts[(size_t) e]) continue;
                    offers.push_back({g, off, id, e, donor.slot_age[(size_t) slot]});
                }
            }
            std::sort(offers.begin(), offers.end(), [](const auto & a, const auto & b) { return a.age > b.age; });
        }
    }

    int take_cold_offer(int il, int lo, int hi, uint64_t local_age) {
        auto & target = layers[(size_t) il];
        auto & offers = target.cold_offers;
        while (!offers.empty()) {
            const auto offer = offers.back();
            if (offer.age >= local_age) break;
            offers.pop_back();
            const int slot = offer.group * target.k8_group_width + offer.offset;
            if (slot < lo || slot >= hi || target.slot_to_expert[(size_t) slot] != kSlotFree) continue;
            auto * shared = target.shared_chunks[(size_t) offer.group];
            const int from = (offer.owner - 1) / 8;
            const int g = (offer.owner - 1) % 8;
            auto & donor = layers[(size_t) from];
            std::unique_lock<std::mutex> guard(donor.mutex, std::try_to_lock);
            if (!guard || !shared || donor.shared_chunks[(size_t) g] != shared ||
                donor.shared_reservation[(size_t) g] == offer.offset + 1) continue;
            const int ds = g * donor.k8_group_width + offer.offset;
            const int e = offer.expert;
            if (donor.slot_to_expert[(size_t) ds] != e || donor.expert_to_slot[(size_t) e] != ds ||
                donor.slot_age[(size_t) ds] != offer.age || donor.protected_experts[(size_t) e] ||
                donor.pinned_experts[(size_t) e] ||
                !shared->transfer(offer.offset, offer.owner, target.shared_binding_base + offer.group)) continue;
            donor.expert_to_slot[(size_t) e] = kSlotFree;
            donor.slot_to_expert[(size_t) ds] = kSlotFree;
            donor.slot_age[(size_t) ds] = 0;
            prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
                    [&](const prewarm_place & v) { return v.layer == from && v.slot == ds; }), prewarm_placed.end());
            if (chunk_paging_trace) moe_log("chunk-slot-demand-steal from=%d to=%d expert=%d slot=%d", from, il, e, slot);
            return slot;
        }
        return -1;
    }

    // Reserve one directly addressable offset for a recently pressured layer.
    // The borrower can consume it on the next callback without locking the donor.
    bool prepare_spare(int il) {
        auto & target = layers[(size_t) il];
        if (!target.needs_spare || target.cold_offers.empty()) return false;
        target.needs_spare = false;
        uint64_t oldest = UINT64_MAX;
        for (int slot = 0; slot < target.window_width; ++slot) {
            if (!target.window_slot_backed(slot)) continue;
            const int g = slot / target.k8_group_width;
            const int off = slot % target.k8_group_width;
            auto * shared = target.shared_chunks[(size_t) g];
            if (!shared) continue;
            const int e = target.slot_to_expert[(size_t) slot];
            if (e >= 0 && !target.protected_experts[(size_t)e] && !target.pinned_experts[(size_t)e])
                oldest = std::min(oldest, target.slot_age[(size_t) slot]);
            if (e != kSlotFree) continue;
            const int owner = shared->owners[(size_t) off].load();
            const int id = target.shared_binding_base + g;
            if (owner == id || (!owner && (id == shared->primary || !shared->loan_budget ||
                                            shared->loan_budget->load() > 0))) return false;
        }
        const int slot = take_cold_offer(il, 0, target.window_width, oldest);
        if (slot < 0) return false;
        target.shared_reservation[(size_t)(slot / target.k8_group_width)] = slot % target.k8_group_width + 1;
        if (audit_spare) moe_log("advance-reserved layer=%d slot=%d", il, slot);
        return true;
    }

    // At a synchronized decode boundary, a layer with all peer entries
    // bound can still be short of physical slots. Move its live rows together
    // to a free backing. Keep the old binding until all copies are ready.
    bool expand_shared_binding(size_t il) {
        auto & st = layers[il];
        if (st.shared_shortages < 4) return false;
        std::lock_guard<std::recursive_mutex> pool_lock(chunk_pool_mutex);
        std::unique_lock<std::mutex> lock(st.mutex, std::try_to_lock);
        if (!lock.owns_lock()) return false;
        st.shared_shortages = 0;
        for (int g = pager->base_chunks(); g < pager->chunks_per_layer(); ++g) {
            auto * old = st.shared_chunks[(size_t) g];
            if (!old || old->bindings < 2) continue;
            const int32_t id = st.shared_binding_base + g;
            int mine = 0, vacant = 0;
            for (const auto & offset : old->owners) {
                const int32_t owner = offset.load();
                mine += owner == id;
                vacant += owner == 0;
            }
            if (old->loan_budget) vacant = std::min(vacant, old->loan_budget->load());
            if (mine + vacant >= st.k8_group_width / 2) continue;
            const int32_t gid = pool_group_of(il);
            if (gid < 0 || (size_t) gid >= chunk_pool_groups.size()) return false;
            const auto & grp = chunk_pool_groups[(size_t) gid];
            if (global_spare_target && !vacant && grp.alive >= grp.target &&
                    !has_free_for_group(gid)) {
                int idx = -1, off = -1;
                if (!borrow_cold_slot(il, g, idx, off)) continue;
                st.shared_reservation[(size_t) g] = off + 1;
                return true;
            }
            int32_t free_pos = find_free_pos_for_group(gid);
            if (free_pos < 0) {
                if (grp.alive >= grp.target || !restore_chunk_pool_one(0, gid)) return false;
                free_pos = find_free_pos_for_group(gid);
                if (free_pos < 0) return false;
            }
            const int32_t next = chunk_pool_ledger.free[(size_t) free_pos];
            auto & pc = chunk_pool[(size_t) next];
            if (!pc.slots) pc.slots.reset(new llama_moe::shared_chunk_slots(st.k8_group_width));
            auto & arena = *window_arenas[il];
            int moved = 0;
            const int64_t copy_start = chunk_paging_trace ? now_ns() : 0;
            for (int offset = 0; offset < st.k8_group_width; ++offset) {
                const int expert = st.slot_to_expert[(size_t) (g * st.k8_group_width + offset)];
                if (expert == kSlotPending) return false;
                if (expert < 0) continue;
                ++moved;
                GGML_ASSERT(old->owners[(size_t) offset].load() == id);
                for (size_t f = 0; f < pc.tensors.size(); ++f) {
                    auto * dst = pc.tensors[f];
                    auto * src = arena.k8_entries[f].peers[(size_t) g];
                    const size_t stride = grp.slot_bytes[f];
                    std::memcpy((char *) dst->data + offset * stride, (char *) src->data + offset * stride, stride);
                }
                if (verify_slot_enabled()) {
                    struct iovec weights[3];
                    size_t packed_stride = 0;
                    GGML_ASSERT(st.dec_pack_order.size() == 3);
                    for (size_t i = 0; i < 3; ++i) {
                        const size_t f = st.shared_pack_order[i];
                        const size_t bytes = grp.slot_bytes[f];
                        weights[i] = {(char *) pc.tensors[f]->data + offset * bytes, bytes};
                        packed_stride += bytes;
                    }
                    const std::string path = std::string(std::getenv("LLAMA_MOE_HTP_PACKED_DIR")) + "/" +
                            st.dec_pack_path.substr(st.dec_pack_path.find_last_of('/') + 1);
                    if (!verify_slot_bytes(path, (size_t) expert * packed_stride, weights, 3))
                        throw std::runtime_error("chunk-pool: migrated expert weight verification failed");
                }
            }
            const int64_t copied = chunk_paging_trace ? now_ns() : 0;
            if (!k8_change_peers(arena, (size_t) g, pc.tensors)) return false;
            for (int offset = 0; offset < st.k8_group_width; ++offset) {
                if (st.slot_to_expert[(size_t) (g * st.k8_group_width + offset)] >= 0)
                    pc.slots->owners[(size_t) offset].store(id);
                old->release((size_t) offset, id);
            }
            --old->bindings;
            pc.slots->bindings = 1;
            chunk_pool_ledger.free.erase(chunk_pool_ledger.free.begin() + free_pos);
            chunk_pool_ledger.owner[il][(size_t) g] = next;
            st.shared_chunks[(size_t) g] = pc.slots.get();
            st.shared_reservation[(size_t) g] = 0;
            if (chunk_paging_trace) moe_log("chunk-slot-expand layer=%zu chunk=%d physical=%d moved=%d copy_us=%.2f publish_us=%.2f",
                    il, g, next, moved, (copied - copy_start) / 1000.0, (now_ns() - copied) / 1000.0);
            return true;
        }
        return false;
    }

    /// 调用方必须已持有 layers[il].mutex（k8_release_chunk 的外层 lock_guard）。
    /// 之前这里再 try_lock 同一把非递归 mutex，会“自锁”失败并被误判成 worker 竞争。
    size_t k8_release_pool_chunk(size_t il, int32_t chunk) {
        std::lock_guard<std::recursive_mutex> pool_lock(chunk_pool_mutex);
        auto & st = layers[il];
        auto & arena = *window_arenas[il];
        const int32_t pl = chunk_paging_pl(il);
        if (pl < 0) return 0;
        if (chunk_paging_pool_debug) {
            moe_log("POOLDBG release locked layer=%zu chunk=%d can_free=%d owner=%d age=%lld",
                    il, (int) chunk, (int) pager->can_free(pl, chunk, chunk_paging_age),
                    (int) chunk_pool_ledger.owner[il][(size_t) chunk], (long long) chunk_paging_age);
        }
        if (!pager->can_free(pl, chunk, chunk_paging_age)) return 0;
        const int32_t idx = chunk_pool_ledger.owner[il][(size_t) chunk];
        if (idx < 0) return 0;
        // 防御：chunk 里还有 pending/pinned 就绝不回收（与文件路径一致）。
        const int32_t per = st.k8_group_width;
        const int32_t win = st.window_width > 0 ? st.window_width : pager->slots_per_layer();
        const int32_t hi = std::min<int32_t>(win, (chunk + 1) * per);
        for (int32_t s = chunk * per; s < hi; ++s) {
            const int32_t e = st.slot_to_expert[(size_t) s];
            if (e == kSlotPending || (e >= 0 && st.pinned_experts[(size_t) e])) {
                return 0;
            }
        }
        if (chunk_paging_release_compact_plan) {
            std::vector<uint8_t> hot((size_t) n_expert, 0);
            for (int32_t s = chunk * per; s < hi; ++s) {
                const int32_t e = st.slot_to_expert[(size_t) s];
                if (e >= 0 && e < n_expert) {
                    hot[(size_t) e] = (chunk_paging_age - st.slot_age[(size_t) s]
                                       <= chunk_paging_release_compact_hot_age) ? 1 : 0;
                }
            }
            const auto moves = llama_moe::plan_release_moves(
                    st.slot_to_expert.data(), hot.data(), st.slot_age.data(),
                    (int32_t) st.slot_to_expert.size(), chunk * per, per,
                    chunk_paging_release_compact_budget);
            int hot_n = 0;
            for (int32_t s = chunk * per; s < hi; ++s) {
                const int32_t e = st.slot_to_expert[(size_t) s];
                if (e >= 0 && e < n_expert && hot[(size_t) e]) ++hot_n;
            }
            moe_log("chunk-pool: RELEASE-COMPACT-PLAN layer=%zu chunk=%d hot=%d moves=%d budget=%d",
                    il, (int) chunk, hot_n, (int) moves.size(),
                    chunk_paging_release_compact_budget);
        }
        if (!k8_change_peers(arena, (size_t) chunk, {})) {
            return 0;
        }
        st.k8_missing |= (uint8_t) (1u << chunk);
        pool_clear_chunk_slots(st, il, chunk);
        chunk_pool_ledger.owner[il][(size_t) chunk] = -1;
        auto * shared = st.shared_chunks[(size_t) chunk];
        if (shared) {
            const int32_t id = st.shared_binding_base + chunk;
            for (size_t offset = 0; offset < shared->owners.size(); ++offset) shared->release(offset, id);
            --shared->bindings;
            st.shared_reservation[(size_t) chunk] = 0;
            st.shared_chunks[(size_t) chunk] = nullptr;
        }
        if (!shared || !shared->bindings) chunk_pool_ledger.free.push_back(idx);
        if (chunk_paging_global_pool) {
            moe_log("GLOBALDBG free victim_layer=%zu chunk=%d pool=%d free=%zu resident=%d",
                    il, (int) chunk, idx, chunk_pool_ledger.free.size(), pager->resident_chunks());
        }
        const int32_t rel_gid = pool_group_of(il);
        const size_t rel_bytes = (rel_gid >= 0 && (size_t) rel_gid < chunk_pool_groups.size() &&
                                  chunk_pool_groups[(size_t) rel_gid].chunk_bytes > 0)
                ? chunk_pool_groups[(size_t) rel_gid].chunk_bytes : chunk_paging_chunk_bytes;
        pager->apply_free(pl, chunk, chunk_paging_age);
        recompute_window_bytes();
        chunk_paging_trace_line("free", il, chunk, rel_bytes, "warm");
        pool_check_invariants("free");
        return rel_bytes;
    }

    size_t k8_alloc_chunk(size_t il, int32_t chunk, const char * reason) {
        if (!chunk_paging_trace) return k8_alloc_chunk_impl(il, chunk);
        const int64_t start = now_ns();
        const size_t bytes = k8_alloc_chunk_impl(il, chunk);
        if (bytes) {
            chunk_paging_trace_line("alloc", il, chunk, bytes, "warm", -1, -1,
                                    reason, (now_ns() - start) / 1000);
        }
        return bytes;
    }

    size_t k8_alloc_chunk_impl(size_t il, int32_t chunk) {
        if (!chunk_paging || !pager || chunk_paging_alloc_blocked) {
            return 0;
        }
        const int32_t pl = chunk_paging_pl(il);
        if (pl < 0 || chunk <= 0) {
            return 0;
        }
        auto & st = layers[il];
        if (il >= window_arenas.size() || !window_arenas[il]) {
            return 0;
        }
        auto & arena = *window_arenas[il];
        if (chunk >= pager->chunks_per_layer()) {
            return 0;
        }
        // 事务前置断言（pager 决策与 runtime 页表必须一致）。
        if (!pager->can_alloc(pl, chunk)) {
            return 0;
        }
        if (arena.k8_entries.size() != 3) {
            return 0;
        }
        if (chunk_paging_pool_chunks_eff > 0) {
            return k8_alloc_pool_chunk(il, pl, chunk);
        }
        std::lock_guard<std::mutex> lock(st.mutex);
        auto p = std::find_if(arena.parts.begin(), arena.parts.end(),
                [](const moe_window_arena::part & part) { return !part.ctx && !part.buf; });
        if (p == arena.parts.end()) {
            arena.parts.push_back({});   // 防御：占位缺失时补一个空 part
            p = arena.parts.end() - 1;
        }
        moe_window_arena staging;
        staging.parts.resize(1);
        auto & part = staging.parts[0];
        part.buft = ggml_backend_buffer_get_type(arena.k8_entries[0].view->buffer);
        ggml_init_params params = { 3 * ggml_tensor_overhead(), nullptr, true };
        part.ctx = ggml_init(params);
        if (!part.ctx) {
            ++chunk_paging_alloc_failures;
            return 0;
        }
        std::array<ggml_tensor *, 3> peers{};
        for (size_t i = 0; i < peers.size(); ++i) {
            const ggml_tensor * src = arena.k8_entries[i].view;
            peers[i] = ggml_new_tensor_3d(part.ctx, src->type, src->ne[0], src->ne[1], src->ne[2]);
            ggml_set_name(peers[i], src->name);
            if (!moe_mark_compact_if_needed(part.buft, peers[i], arena.k8_entries[i].compact_q3k)) {
                moe_unmark_compact_all(part.buft, part.tensors);
                ++chunk_paging_alloc_failures;
                return 0;
            }
            part.tensors.push_back(peers[i]);
            part.bytes += ggml_nbytes(peers[i]);
        }
        part.buf = ggml_backend_alloc_ctx_tensors_from_buft(part.ctx, part.buft);
        if (!part.buf || part_is_multi(part)) {
            if (!part.buf) {
                moe_unmark_compact_all(part.buft, part.tensors);
            }
            ++chunk_paging_alloc_failures;
            return 0;
        }
        ggml_backend_buffer_set_usage(part.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const size_t bytes = ggml_backend_buffer_get_size(part.buf);
        const auto procs = lookup_fixedva_procs(part.buf);
        if (!procs.ext_prepare || !procs.ext_unmap) {
            ++chunk_paging_alloc_failures;
            return 0;   // staging 析构释放 buffer/ctx（尚未映射，安全）
        }
        // 先发布 peer（bump slab binding gen，cached op node 自动失效），再显式映射。
        // 顺序与 k8_restore_layer 一致；失败时逆序回滚。
        if (!k8_change_peers(arena, (size_t) chunk, peers)) {
            ++chunk_paging_alloc_failures;
            return 0;
        }
        bool inject = false;
        if (moe_chunk_paging_fail_map() && !chunk_paging_fail_map_marker_logged) {
            chunk_paging_fail_map_marker_logged = true;
            inject = true;
            k8_premap_log("CHUNK-PAGING fault_injection=chunk_map layer=%zu chunk=%d", il, chunk);
        }
        const bool prep_ok = !inject && procs.ext_prepare(part.buf);
        if (!prep_ok) {
            // 逆序回滚：先恢复 peer 表，再尝试确认 unmap。pager 状态不变（不 apply）。
            // peer 回滚失败说明页表已不可恢复（arena 的 peer 仍指向 staging 张量，
            // 释放 ctx/buffer 会 UAF）—— 与 k8_restore_layer 一样 fail-stop 中止。
            const bool unbound = k8_change_peers(arena, (size_t) chunk, {});
            GGML_ASSERT(unbound && "chunk-paging: peer rollback after failed map");
            const bool unmapped = procs.ext_unmap(part.buf);
            if (!unmapped) {
                // fail-stop：DSP unmap 结果不确定 → 不释放这个 buffer（quarantine /
                // 进程级泄漏，无 UAF）。staging 的 part 置空后与 arena 无关。
                // 先把实际 backend buffer 字节计入隔离账本，再丢掉指针；否则公开
                // mapped-bytes 会少报这块仍可能映射着的内存。
                paging_quarantined_bytes += bytes;
                part.buf = nullptr;
                chunk_paging_alloc_blocked = true;
                k8_premap_log("CHUNK-PAGING alloc rollback uncertain layer=%zu chunk=%d "
                        "unmapped=%d; quarantine (intentional leak, no UAF)",
                        il, chunk, (int) unmapped);
            }
            ++chunk_paging_alloc_failures;
            if (chunk_paging_alloc_failures >= 3 && !chunk_paging_alloc_blocked) {
                chunk_paging_alloc_blocked = true;
                moe_log("chunk-paging: %d consecutive chunk map failures; pausing growth",
                        (int) chunk_paging_alloc_failures);
            }
            // 冻结契约：成功回滚 = uncertain 0 / unmapped 1；unmap 结果不确定 =
            // uncertain 1 / unmapped 0（此时 buffer quarantine，进程级泄漏，无 UAF）。
            chunk_paging_trace_line("alloc-rollback", il, chunk, bytes, "cold",
                    unmapped ? 0 : 1, unmapped ? 1 : 0);
            return 0;
        }
        part.premap_backing = true;   // 与 K8-PREMAP 同一条 fail-closed teardown 规则
        *p = std::move(part);
        part.buf = nullptr;
        part.ctx = nullptr;
        arena.bytes += bytes;
        st.k8_missing &= (uint8_t) ~(1u << chunk);
        if (st.manager && st.k8_group_width > 0) {
            const int32_t per = st.k8_group_width;
            const int32_t win = st.window_width > 0 ? st.window_width : pager->slots_per_layer();
            st.manager->set_slot_backed_range(chunk * per, std::min<int32_t>(win, (chunk + 1) * per), true);
        }
        pager->apply_alloc(pl, chunk, chunk_paging_age);
        chunk_paging_alloc_failures = 0;
        recompute_window_bytes();
        return bytes;
    }

    /// 回收一个 chunk（**一个操作只处理一个 chunk**）：
    /// sparse bind 置 nullptr → ext_unmap → buffer free → 发布。
    /// 失败按现有 fail-stop 语义回滚（重新 bind 回旧 peer，不 free），不 apply。
    size_t k8_release_chunk(size_t il, int32_t chunk) {
        if (!chunk_paging || !pager || chunk <= 0) {
            return 0;
        }
        const int32_t pl = chunk_paging_pl(il);
        if (pl < 0 || il >= window_arenas.size() || !window_arenas[il]) {
            return 0;
        }
        auto & st = layers[il];
        auto & arena = *window_arenas[il];
        if (chunk >= pager->chunks_per_layer()) {
            return 0;
        }
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        std::lock_guard<std::mutex> lock(st.mutex);
        // floor/protected/hot 检查都在 pager；这里再做一次防御，避免页表与账本漂移。
        if (!pager->can_free(pl, chunk, chunk_paging_age)) {
            return 0;
        }
        if (arena.k8_entries.size() != 3) {
            return 0;
        }
        if (chunk_paging_pool_chunks_eff > 0) {
            return k8_release_pool_chunk(il, chunk);
        }
        const int32_t per = st.k8_group_width;
        std::array<ggml_tensor *, 3> old{};
        for (size_t i = 0; i < old.size(); ++i) {
            old[i] = arena.k8_entries[i].peers[(size_t) chunk];
        }
        if (!old[0] || !old[1] || !old[2]) {
            return 0;
        }
        // 防御：chunk 里还有 pinned/pending 就绝不回收（pager 的 protected 本应挡住）。
        const int32_t win = st.window_width > 0 ? st.window_width : pager->slots_per_layer();
        const int32_t hi = std::min<int32_t>(win, (chunk + 1) * per);
        if (st.manager) {
            if (!st.manager->range_releasable(chunk * per, hi)) {
                return 0;
            }
        } else {
            for (int32_t s = chunk * per; s < hi; ++s) {
                const int32_t e = st.slot_to_expert[(size_t) s];
                if (e == kSlotPending || (e >= 0 && st.pinned_experts[(size_t) e])) {
                    return 0;
                }
            }
        }
        auto p = std::find_if(arena.parts.begin(), arena.parts.end(),
                [&](const moe_window_arena::part & part) { return part.buf == old[0]->buffer; });
        if (p == arena.parts.end()) {
            return 0;
        }
        const auto retained = k8_snapshot(st, arena, (size_t) chunk);
        if (!k8_change_peers(arena, (size_t) chunk, {})) {
            return 0;
        }
        const size_t bytes = ggml_backend_buffer_get_size(p->buf);
        const auto procs = lookup_fixedva_procs(p->buf);
        const bool unmap_confirmed = procs.ext_unmap && procs.ext_unmap(p->buf);
        if (!unmap_confirmed) {
            // The RPC result is ambiguous: the DSP may already have dropped the
            // mapping. Re-publishing the old peers would make the next decode
            // touch a mapping the host can no longer prove valid. Keep the peers
            // absent (they were cleared above), quarantine the backing and make
            // the pager forget this resident chunk.
            paging_quarantined_bytes += bytes;
            p->buf = nullptr;             // intentionally leaked; no UAF
            p->premap_backing = false;    // teardown must not touch it again
            arena.bytes -= bytes;
            chunk_paging_alloc_blocked = true;
            moe_log("chunk-paging: free layer=%zu chunk=%d unmap unconfirmed; keeping peers "
                    "absent and quarantining %zu bytes", il, chunk, bytes);
        } else {
            ggml_backend_buffer_free(p->buf);
            ggml_free(p->ctx);
            *p = {};   // 值初始化同时清掉 part::premap_backing
            arena.bytes -= bytes;
        }
        st.k8_missing |= (uint8_t) (1u << chunk);
        if (st.manager) {
            st.manager->set_slot_backed_range(chunk * per, hi, false);
        }
        for (int32_t s = chunk * per; s < hi; ++s) {
            const int32_t e = st.slot_to_expert[(size_t) s];
            if (e >= 0) {
                st.expert_to_slot[(size_t) e] = kSlotFree;
                st.protected_experts[(size_t) e] = 0;
            }
            st.slot_to_expert[(size_t) s] = kSlotFree;
            st.slot_age[(size_t) s] = 0;
        }
        prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
                [&](const prewarm_place & v) { return v.layer == (int32_t) il && v.slot / per == chunk; }),
                prewarm_placed.end());
        const auto cls_before = pager->class_of(pl, chunk, chunk_paging_age);
        pager->apply_free(pl, chunk, chunk_paging_age);
        recompute_window_bytes();
        k8_check_retained(st, arena, (size_t) chunk, retained,
                unmap_confirmed ? "chunk-paging-free" : "chunk-paging-free-quarantine");
        chunk_paging_trace_line(unmap_confirmed ? "free" : "free-quarantine", il, chunk, bytes,
                cls_before == llama_moe::chunk_pager::cls::hot ? "hot" :
                cls_before == llama_moe::chunk_pager::cls::warm ? "warm" : "cold");
        return unmap_confirmed ? bytes : 0;
    }

    /// 选一个可回收 chunk 并 free（压力/释放路径）。一次一个。
    size_t chunk_paging_free_next() {
        if (!chunk_paging || !pager) {
            return 0;
        }
        if (pager->resident_chunks() <= pager->n_layers() * pager->base_chunks()) {
            return 0;   // 只剩 base chunk（rows>1 时每层多个）：不可回收
        }
        ++chunk_paging_age;
        chunk_paging_refresh();
        // 压力路径用"临时收紧预算一格"让 pager 按 cold/warm 选一个可回收 chunk；
        // 决策仍只由 pager 做，runtime 只执行一个事务。
        const int32_t orig_budget = pager->budget();
        pager->set_budget(pager->resident_chunks() - 1);
        const auto a = pager->next(chunk_paging_age);
        pager->set_budget(orig_budget);
        if (a.k != llama_moe::chunk_pager::kind::free) {
            return 0;
        }
        return k8_release_chunk((size_t) chunk_paging_layers[(size_t) a.layer], a.chunk);
    }

    /// 轮转分配一个 absent chunk（压力回落/restore_window_slabs 用）。一次一个。
    size_t chunk_paging_alloc_next() {
        if (!chunk_paging || !pager || chunk_paging_alloc_blocked) {
            return 0;
        }
        // 与 tick/free 一致：映射前先收工预读 worker（幂等；压力 restore 也在
        // 队列静默时调用，这里只是不再依赖调用方）。
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        const int32_t n = pager->n_layers();
        const int32_t chunks = pager->chunks_per_layer();
        if (n <= 0) {
            return 0;
        }
        if (pager->budget() != 0 && pager->resident_chunks() >= pager->budget()) {
            return 0;   // 预算已满：增长只由 shortage/tick 决定
        }
        for (int32_t k = 0; k < n; ++k) {
            const int32_t pl = (int32_t) ((chunk_paging_restore_cursor + (size_t) k) % (size_t) n);
            for (int32_t g = 1; g < chunks; ++g) {
                if (pager->resident(pl, g)) {
                    continue;
                }
                const size_t bytes = k8_alloc_chunk((size_t) chunk_paging_layers[(size_t) pl], g, "restore");
                chunk_paging_restore_cursor = (size_t) (pl + 1) % (size_t) n;
                if (bytes) {
                    return bytes;
                }
            }
        }
        return 0;
    }

    bool chunk_paging_needs_tick() const {
        if (!chunk_paging || !pager) {
            return false;
        }
        if (chunk_paging_trace || chunk_pool_share_slots || global_spare_target > 0 ||
            chunk_paging_test_force_shortage) {
            return true;
        }
        if (pager->budget() != 0 && pager->resident_chunks() > pager->budget()) {
            return true;
        }
        if (!chunk_paging_alloc_blocked && !chunk_paging_test_no_tick_grow) {
            const bool budget_full_locked = pager->budget() != 0 &&
                pager->resident_chunks() >= pager->budget() &&
                pager->has_evict_priority();
            if (!budget_full_locked && pager->has_alloc_target()) {
                return true;
            }
            if (chunk_paging_grow_headroom && pager->has_absent_any() &&
                (pager->budget() == 0 || pager->resident_chunks() < pager->budget())) {
                return true;
            }
        }
        return false;
    }

    /// decode 边界 tick：队列已静默（调用方 synchronize()）、lookahead 已 drain。
    /// 每个 op 只处理一个 chunk，但一个边界允许串行多个 op（ops/time env 有上限）。
    /// 返回净字节 (>0 分配 / <0 释放 / 0 无动作)。
    int64_t chunk_paging_tick(int64_t sync_us) {
        if (!chunk_paging || !pager) {
            return 0;
        }
        // 单调 decode 边界序号（trace 契约字段 `tick`）。即使本次无动作也递增。
        ++chunk_paging_tick_seq;
        // In bank mode slot_to_expert describes the prefill bank. Shared-pool
        // decisions and ownership checks require decode-window mappings.
        if (decode_active.load(std::memory_order_relaxed) != 0 || (chunk_pool_share_slots && !was_window)) {
            return 0;
        }
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        struct tick_scope {
            bool & active;
            ~tick_scope() { active = false; }
        } scope{in_shared_tick};
        in_shared_tick = true;
        const int64_t t_begin = now_ns();
        const int64_t deadline = chunk_paging_tick_ms > 0
                ? t_begin + (int64_t) chunk_paging_tick_ms * 1000000
                : 0;
        int64_t total = 0;
        int32_t ops = 0;
        if (chunk_paging_pool_debug) {
            for (size_t pl = 0; pl < chunk_paging_layers.size(); ++pl) {
                const size_t il = (size_t) chunk_paging_layers[pl];
                auto & st = layers[il];
                if (!st.mutex.try_lock()) {
                    moe_log("POOLDBG tick=%lld layer=%zu mutex held after refresh (same thread)",
                            (long long) chunk_paging_tick_seq, il);
                } else {
                    st.mutex.unlock();
                }
            }
        }
        size_t alloc_bytes = 0;
        size_t free_bytes = 0;
        // P2：本边界开始时的可用内存。只在门限开启时才读 /proc（默认路径零开销），
        // 每 tick 读一次，每个 op 用同一份快照做门限判断（不额外增加 /proc 抖动）。
        chunk_paging_memavail_kb = chunk_paging_grow_floor_kb > 0
                ? moe_read_proc_value("/proc/meminfo", "MemAvailable")
                : -1;
        pager->set_memavail_kb(chunk_paging_memavail_kb);
        pager->set_grow_floor_kb(chunk_paging_grow_floor_kb);
        // headroom 增长：pager 只在"无 shortage + 内存富余"时走 headroom 分支。
        // 关闭时把门限留在 pager 里（供 shortage 分支做内存门限），但没有 shortage
        // 就不会有任何动作 —— 与旧实现一致。
        int32_t alloc_shortage = 0;
        int32_t alloc_headroom = 0;
        // 同一个边界内所有 op 共享一个 age：pager 会拒绝回收"同 age 刚 alloc"的
        // chunk，这正是防抖语义（pager 契约）。
        ++chunk_paging_age;
        std::vector<int32_t> skip_free_layers;
        skip_free_layers.reserve(8);
        int32_t skip_attempts = 0;
        while (ops < chunk_paging_ops_max) {
            if (deadline != 0 && now_ns() >= deadline) {
                break;
            }
            // No readers or prefetch workers run between operations in this
            // boundary. apply_alloc/apply_free update the only changed groups.
            if (!chunk_pool_share_slots || (ops == 0 && skip_attempts == 0)) chunk_paging_refresh();
            if (chunk_paging_test_force_shortage) {
                for (int32_t pl2 = 0; pl2 < pager->n_layers(); ++pl2) pager->note_shortage(pl2);
            }
            if (chunk_paging_pool_debug) {
                for (size_t pl = 0; pl < chunk_paging_layers.size(); ++pl) {
                    const size_t il = (size_t) chunk_paging_layers[pl];
                    auto & st = layers[il];
                    if (!st.mutex.try_lock()) {
                        moe_log("POOLDBG tick=%lld layer=%zu held after refresh-in-loop mutex=%p",
                                (long long) chunk_paging_tick_seq, il, (void *) &st.mutex);
                    } else {
                        st.mutex.unlock();
                        if (il == 0 || il == 26) {
                            moe_log("POOLDBG tick=%lld layer=%zu probe free mutex=%p tid=%lu",
                                    (long long) chunk_paging_tick_seq, il, (void *) &st.mutex,
                                    (unsigned long) std::hash<std::thread::id>{}(std::this_thread::get_id()));
                        }
                    }
                }
            }
            const auto a = pager->next(chunk_paging_age, skip_free_layers);
            if (a.none()) {
                break;
            }
            if (a.k == llama_moe::chunk_pager::kind::alloc) {
                if (chunk_paging_alloc_blocked) {
                    break;
                }
                if (chunk_paging_test_no_tick_grow) {
                    break;   // test-only：冻结 tick 增长（pressure restore 仍可 alloc）
                }
                // headroom 增长总开关（P2）：关闭时只接受 shortage 驱动的 alloc。
                if (a.why == llama_moe::chunk_pager::reason::headroom &&
                    !chunk_paging_grow_headroom) {
                    break;
                }
                // 内存门限的**精确**复核：pager 用的是 tick 开始时的快照，这里扣掉
                // 本 tick 已经分配掉的字节和这一个 chunk 的字节。快照之后别的进程
                // 也可能吃掉内存 —— 那个延迟由"下个 tick 重新读"兜住。
                if (chunk_paging_grow_floor_kb > 0 && chunk_paging_memavail_kb >= 0) {
                    const int64_t need_kb = (int64_t) (chunk_paging_chunk_bytes / 1024);
                    if (!pager->memavail_allows(need_kb + (int64_t) (alloc_bytes / 1024))) {
                        if (chunk_paging_trace) {
                            moe_profile_log("{\"ev\":\"chunk-paging-gate\",\"tick\":%lld,"
                                    "\"reason\":\"memavail\",\"memavail_kb\":%lld,\"need_kb\":%lld,"
                                    "\"floor_kb\":%lld,\"ops\":%d}",
                                    (long long) chunk_paging_tick_seq,
                                    (long long) chunk_paging_memavail_kb, (long long) need_kb,
                                    (long long) chunk_paging_grow_floor_kb, (int) ops);
                        }
                        break;
                    }
                }
                const bool headroom = a.why == llama_moe::chunk_pager::reason::headroom;
                const size_t previous_pool_bytes = chunk_pool_bytes;
                const size_t bytes = k8_alloc_chunk(
                        (size_t) chunk_paging_layers[(size_t) a.layer], a.chunk, headroom ? "headroom" : "shortage");
                if (bytes == 0) {
                    break;   // 事务失败：不 apply，下个边界重试同一动作
                }
                if (headroom) {
                    ++alloc_headroom;
                } else {
                    ++alloc_shortage;
                }
                const size_t allocated = chunk_pool_share_slots ? chunk_pool_bytes - previous_pool_bytes : bytes;
                alloc_bytes += allocated;
                total += (int64_t) allocated;
            } else {
                // free：超预算时无条件执行；"腾位置"分支只在确实有层需要增长
                // （shortage + absent）时执行，避免陈旧 shortage 造成 free/alloc 抖动。
                // 内存紧张时也不腾位置：腾出来紧接着要 alloc，而 alloc 已被内存门限
                // 挡住 → 白丢一个 chunk 的专家（pager 侧同样不会再给这种动作）。
                const bool over = pager->budget() != 0 &&
                        pager->resident_chunks() > pager->budget();
                if (!over && (!chunk_paging_shortage_allocatable() || !pager->memavail_allows(0))) {
                    break;
                }
                const size_t bytes = k8_release_chunk(
                        (size_t) chunk_paging_layers[(size_t) a.layer], a.chunk);
                if (bytes == 0) {
                    // 池 churn：该层 mutex 被占时换一个可回收层再试（有界次数）。
                    if (chunk_paging_pool_chunks_eff > 0 && skip_attempts < 8) {
                        skip_free_layers.push_back(a.layer);
                        ++skip_attempts;
                        continue;
                    }
                    break;
                }
                // Detaching a layer keeps a pool backing mapped for reuse.
                if (!chunk_pool_share_slots) {
                    free_bytes += bytes;
                    total -= (int64_t) bytes;
                }
            }
            ++ops;
        }
        if (chunk_pool_share_slots) {
            for (int32_t il : chunk_paging_layers) {
                if (ops >= chunk_paging_ops_max || (deadline && now_ns() >= deadline) ||
                    !pager->memavail_allows((chunk_paging_chunk_bytes + alloc_bytes) / 1024)) break;
                const size_t before = chunk_pool_bytes;
                if (expand_shared_binding((size_t) il)) ++ops;
                alloc_bytes += chunk_pool_bytes - before;
                total += (int64_t) (chunk_pool_bytes - before);
            }
        }
        if (global_spare_target && !chunk_paging_alloc_blocked && !chunk_paging_test_no_tick_grow) {
            publish_cold_offers();
            if (advance_spare && chunk_pool_alive >= chunk_pool_target) {
                for (int il : chunk_paging_layers) {
                    if (ops >= chunk_paging_ops_max || (deadline && now_ns() >= deadline)) break;
                    if (prepare_spare(il)) ++ops;
                }
            }
            // Count physical holes only when the pool can actually grow.
            size_t spare = chunk_pool_alive < chunk_pool_target ? global_spare_slots() : global_spare_target;
            while (spare < (size_t) global_spare_target && ops < chunk_paging_ops_max &&
                   (!deadline || now_ns() < deadline) && chunk_pool_alive < chunk_pool_target &&
                   pager->memavail_allows((alloc_bytes + chunk_paging_chunk_bytes) / 1024)) {
                const size_t bytes = restore_chunk_pool_one();
                if (!bytes) break;
                alloc_bytes += bytes;
                total += bytes;
                ++ops;
                spare += chunk_slots;
                if (chunk_paging_trace) moe_log("chunk-slot-refill tick=%lld spare=%zu target=%d",
                        (long long) chunk_paging_tick_seq, spare, global_spare_target);
            }
        }
        const int64_t elapsed_us = (now_ns() - t_begin) / 1000;
        // 慢 tick 看门狗：单个边界远超时间预算时明确报出来（设备卡死排查用）。
        if (ops > 0 && chunk_paging_tick_ms > 0 &&
            elapsed_us > (int64_t) chunk_paging_tick_ms * 4000) {
            static int64_t last_warn_tick = -1000;
            if (chunk_paging_tick_seq - last_warn_tick >= 32) {
                last_warn_tick = chunk_paging_tick_seq;
                moe_log("chunk-paging: slow tick=%lld elapsed_us=%lld ops=%d resident=%d mapped=%zu",
                        (long long) chunk_paging_tick_seq, (long long) elapsed_us, (int) ops,
                        (int) pager->resident_chunks(), chunk_paging_mapped_bytes);
            }
        }
        if (chunk_paging_trace) {
            moe_profile_log("{\"ev\":\"chunk-paging-tick\",\"tick\":%lld,\"sync_ms\":%.3f,"
                    "\"ops\":%d,\"alloc_bytes\":%zu,\"free_bytes\":%zu,\"mapped_bytes\":%zu,"
                    "\"full_bytes\":%zu,\"resident\":%d,\"budget\":%d,\"age\":%lld,"
                    "\"elapsed_us\":%lld,\"window_bytes\":%zu,\"generation\":%llu,"
                    "\"alloc_shortage\":%d,\"alloc_headroom\":%d,\"memavail_kb\":%lld,"
                    "\"grow_floor_kb\":%lld}",
                    (long long) chunk_paging_tick_seq, sync_us / 1000.0, (int) ops,
                    alloc_bytes, free_bytes, chunk_paging_mapped_bytes, chunk_paging_full_bytes,
                    (int) pager->resident_chunks(), (int) pager->budget(),
                    (long long) chunk_paging_age, (long long) elapsed_us,
                    window_bytes, (unsigned long long) window_generation,
                    (int) alloc_shortage, (int) alloc_headroom,
                    (long long) chunk_paging_memavail_kb, (long long) chunk_paging_grow_floor_kb);
            if (chunk_pool_share_slots) {
                int live = 0, mixed = 0, mixed_base = 0;
                std::vector<int32_t> first(chunk_pool.size(), -1);
                for (size_t il = 0; il < chunk_pool_ledger.owner.size(); ++il) {
                    auto & st = layers[il];
                    std::unique_lock<std::mutex> lock(st.mutex, std::try_to_lock);
                    if (!lock.owns_lock()) continue;
                    for (size_t g = 0; g < st.shared_chunks.size(); ++g) {
                        const auto * shared = st.shared_chunks[g];
                        if (!shared) continue;
                        const int32_t idx = chunk_pool_ledger.owner[il][g];
                        GGML_ASSERT(idx >= 0 && (size_t) idx < first.size());
                        for (size_t offset = 0; offset < shared->owners.size(); ++offset) {
                            const size_t slot = g * st.k8_group_width + offset;
                            if (st.slot_to_expert[slot] < 0) continue;
                            GGML_ASSERT(shared->owners[offset].load() == st.shared_binding_base + (int32_t) g);
                            ++live;
                            if (first[idx] == -1) first[idx] = (int32_t) il;
                            else if (first[idx] >= 0 && first[idx] != (int32_t) il) {
                                first[idx] = -2;
                                ++mixed;
                                if (shared->primary) ++mixed_base;
                            }
                        }
                    }
                }
                moe_log("chunk-slot-live tick=%lld slots=%d mixed_backings=%d mixed_base=%d",
                        (long long) chunk_paging_tick_seq, live, mixed, mixed_base);
            }
            // 冻结算账行：P0-RUN checker / 设备 runner 用它做账本闭合（累计值）。
            const auto & cs = pager->counters();
            moe_profile_log("{\"ev\":\"chunk-paging-done\",\"tick\":%lld,\"allocs\":%llu,"
                    "\"frees\":%llu,\"resident\":%d,\"resident_chunks\":%d,"
                    "\"mapped_bytes\":%zu,\"full_bytes\":%zu,\"window_bytes\":%zu,"
                    "\"pool_free\":%d,\"pool_bytes\":%zu,\"pool_maps\":%d,"
                    "\"pool_payload_bytes\":%zu,\"pool_host_retained_bytes\":%zu,"
                    "\"generation\":%llu}",
                    (long long) chunk_paging_tick_seq,
                    (unsigned long long) cs.allocs, (unsigned long long) cs.frees,
                    (int) pager->resident_chunks(), (int) pager->resident_chunks(),
                    chunk_paging_mapped_bytes, chunk_paging_full_bytes, window_bytes,
                    (int) chunk_pool_ledger.free.size(), chunk_pool_bytes,
                    (int) (chunk_pool_alive - (int32_t) chunk_pool_ledger.unmapped.size()),
                    chunk_pool_bytes, chunk_pool_host_retained_bytes,
                    (unsigned long long) window_generation);
        }
        return total;
    }

    static bool slab_experiment_enabled() {
        const char * v = std::getenv("LLAMA_MOE_SLAB_EXPERIMENT");
        return v && *v && *v != '0';
    }

    /// P2 fallback 池（`LLAMA_MOE_SLAB_POOL=1`，仅 G=1）：
    /// 每层最多一个 active 小窗口 + 一个 restore 后缓存的小窗口；后续 release 复用，
    /// 避免缩容时再次分配。
    std::vector<std::unique_ptr<moe_window_arena>> fallback_active;
    std::vector<std::unique_ptr<moe_window_arena>> fallback_pool;

    /// P2 fallback-window 模式：把整组缩到小窗口（复用 P1b 局部 resize），
    /// 净释放 = 旧组字节 − 新组字节；未选中组缓存保留。`LLAMA_MOE_SLAB_FALLBACK_W`
    /// 是每层总 slot 数（cache+K）；0/未设 = 旧的 bank 释放路径。
    int32_t fallback_width_profile = 0;

    int32_t fallback_width_env() const {
        if (fallback_width_profile > 0) {
            return fallback_width_profile;
        }
        const char * e = std::getenv("LLAMA_MOE_SLAB_FALLBACK_W");
        const int32_t w = (e && *e) ? std::atoi(e) : 0;
        if (w <= prefetch_slots + 1) {
            return 0;
        }
        return w;
    }

    bool pool_enabled() const {
        if (ownership_group != 1) {
            return false;
        }
        const char * e = std::getenv("LLAMA_MOE_SLAB_POOL");
        return e && *e && *e != '0' && fallback_width_env() > 0;
    }

    static void arena_family_tensors(const moe_window_arena & a, ggml_tensor * ts[4]) {
        for (int k = 0; k < 4; ++k) {
            ts[k] = nullptr;
        }
        for (const auto & e : a.entries) {
            if (e.fam >= 0 && e.fam < 4) {
                ts[e.fam] = e.t;
            }
        }
    }

    void set_layer_dec_pointers(size_t il, const moe_window_arena & a) {
        ggml_tensor * ts[4];
        arena_family_tensors(a, ts);
        auto & L = const_cast<llama_layer &>(model.layers[il]);
        L.ffn_gate_up_exps_dec = ts[0];
        L.ffn_gate_exps_dec    = ts[1];
        L.ffn_up_exps_dec      = ts[2];
        L.ffn_down_exps_dec    = ts[3];
    }

    /// 通用池 arena 复用到另一层时，张量名必须改成目标层的 prefill 名 ——
    /// bind() 用 `moe_experts_entry(ggml_get_name(tensor))` 查每层专家文件，
    /// 名字不对会读错的专家（这也是之前跨层池 hash 不一致的根因）。
    void rename_arena_for_layer(moe_window_arena & a, size_t il) {
        const auto & L = model.layers[il];
        const ggml_tensor * pf[4] = { L.ffn_gate_up_exps, L.ffn_gate_exps,
                                      L.ffn_up_exps, L.ffn_down_exps };
        for (auto & e : a.entries) {
            if (e.fam < 0 || e.fam >= 4 || !pf[e.fam] || !e.t) continue;
            const std::string name = std::string(ggml_get_name(pf[e.fam])) + ".dec";
            ggml_set_name(e.t, name.c_str());
        }
    }

    size_t release_pool(size_t target_bytes) {
        const int32_t fbw = fallback_width_env();
        if (fbw <= 0 || !dynamic_window || decode_window <= 0) {
            return 0;
        }
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        const int32_t full = decode_window + prefetch_slots;
        std::vector<int32_t> cand;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled || !window_arenas[il] || fallback_active[il] ||
                layer_width[il] < full) {
                continue;
            }
            cand.push_back((int32_t) il);
        }
        if (cand.empty()) {
            return 0;
        }
        auto occ_of = [&](int32_t il) {
            int32_t n = 0;
            for (int32_t slot : layers[(size_t) il].expert_to_slot) {
                if (slot != kSlotFree) {
                    ++n;
                }
            }
            return n;
        };
        // 池是通用 free list（张量名在绑定前按目标层重命名），按冷度选层。
        std::stable_sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
            const int32_t oa = occ_of(a), ob = occ_of(b);
            return oa != ob ? oa < ob : a > b;
        });
        struct staged {
            std::unique_ptr<moe_window_arena> active;
            std::vector<binding> bindings;
            std::vector<size_t> pack_order;
            bool pack_ok = false;
            size_t pack_base = 0, pack_stride = 0;
            std::string pack_path;
            std::unique_ptr<llama_moe::slot_manager> manager;
            std::vector<int32_t> slot_to_expert;
            std::vector<uint64_t> slot_age;
            std::vector<llama_moe::slot_manager::result> requests;
        };
        struct saved {
            std::vector<binding> bindings;
            std::vector<size_t> pack_order;
            bool pack_ok = false;
            size_t pack_base = 0, pack_stride = 0;
            std::string pack_path;
            std::vector<int> dec_bind_fams;
        };
        std::map<size_t, staged> st;
        std::map<size_t, saved> old;
        size_t net_est = 0;
        int warm_reused = 0;
        try {
            const int32_t rows_new = compute_window_max_rows_for(
                    std::vector<int32_t>(layers.size(), fbw), prefetch_slots);
            for (int32_t il : cand) {
                if (net_est >= target_bytes && target_bytes > 0) break;
                if (target_bytes == 0 && !st.empty()) break;
                std::unique_ptr<moe_window_arena> a;
                if (!fallback_pool.empty()) {
                    ++warm_reused;
                    a = std::move(fallback_pool.back());
                    fallback_pool.pop_back();
                } else {
                    std::vector<int32_t> w(layers.size(), 0);
                    w[(size_t) il] = fbw;
                    a = moe_window_arena::create(model, w, prefetch_slots,
                                                 (size_t) il, (size_t) il + 1, false, true);
                }
                if (!a) throw std::runtime_error("empty fallback arena");
                rename_arena_for_layer(*a, (size_t) il);
                ggml_tensor * ts[4];
                arena_family_tensors(*a, ts);
                auto & state = layers[(size_t) il];
                old[(size_t) il] = saved{ state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                                          state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path , state.dec_bind_fams};
                std::string why;
                if (!bind_decode_layer_from((size_t) il, ts, fbw, why)) {
                    throw std::runtime_error(why);
                }
                auto & sc = st[(size_t) il];
                sc.active = std::move(a);
                sc.bindings = state.dec_bindings;
                sc.pack_order = state.dec_pack_order;
                sc.pack_ok = state.dec_pack_ok;
                sc.pack_base = state.dec_pack_base;
                sc.pack_stride = state.dec_pack_stride;
                sc.pack_path = state.dec_pack_path;
                const size_t capacity = (size_t) std::max(n_slots, fbw);
                sc.slot_to_expert.assign(capacity, kSlotFree);
                sc.slot_age.assign(capacity, 0);
                state.requests.resize((size_t) n_expert);
                sc.requests = state.requests;
                if (slot_manager_enabled() && decode_window > 0 && matmul_split == 0) {
                    auto m = make_slot_manager((size_t) il, fbw, prefetch_slots, rows_new, why);
                    if (!m) throw std::runtime_error(why);
                    sc.manager = std::move(m);
                }
                net_est += window_arenas[(size_t) il]->bytes;
            }
        } catch (const std::exception & e) {
            moe_log("decode-cache: slab pool release failed: %s; keeping old window", e.what());
            for (auto & kv : old) {
                auto & state = layers[kv.first];
                state.dec_bindings = std::move(kv.second.bindings);
                state.dec_bind_fams = std::move(kv.second.dec_bind_fams);
                state.dec_pack_order = std::move(kv.second.pack_order);
                state.dec_pack_ok = kv.second.pack_ok;
                state.dec_pack_base = kv.second.pack_base;
                state.dec_pack_stride = kv.second.pack_stride;
                state.dec_pack_path = std::move(kv.second.pack_path);
            }
            for (auto & kv : st) {
                if (kv.second.active) {
                    fallback_pool.push_back(std::move(kv.second.active));
                }
            }
            return 0;
        }
        if (st.empty()) {
            return 0;
        }
        const size_t before = window_bytes;
        size_t freed = 0;
        for (auto & kv : st) {
            const size_t il = kv.first;
            auto & sc = kv.second;
            set_layer_dec_pointers(il, *sc.active);
            drop_layer_state_locked(il);
            auto & state = layers[il];
            state.dec_bindings = std::move(sc.bindings);
            state.dec_pack_order = std::move(sc.pack_order);
            state.dec_pack_ok = sc.pack_ok;
            state.dec_pack_base = sc.pack_base;
            state.dec_pack_stride = sc.pack_stride;
            state.dec_pack_path = std::move(sc.pack_path);
            state.slot_to_expert = std::move(sc.slot_to_expert);
            state.slot_age = std::move(sc.slot_age);
            state.requests = std::move(sc.requests);
            if (sc.manager) state.manager = std::move(sc.manager);
            layer_width[il] = fbw;
            state.window_width = fbw;
            state.window_start = 0;
            layer_arena[il] = -2;
            freed += window_arenas[il] ? window_arenas[il]->bytes : 0;
            window_arenas[il].reset();
            fallback_active[il] = std::move(sc.active);
            if (il < layer_generation.size()) ++layer_generation[il];
        }
        recompute_window_bytes();
        ++window_generation;
        compute_window_max_rows();
        resolve_live_union_rows();   // 释放/恢复不改物理宽度：live-union 行数需按当前容量重算
        lookahead.window_mode = prefetch_slots > 0;
        moe_log("decode-cache: slab-pool release %d layer(s) (warm_reused=%d) to %d slots, %.2f MiB freed",
                (int) st.size(), warm_reused, (int) fbw,
                (before > window_bytes ? before - window_bytes : 0) / 1024.0 / 1024.0);
        return before > window_bytes ? before - window_bytes : 0;
    }

    size_t restore_pool(size_t target_bytes = 0) {
        const int32_t full = decode_window + prefetch_slots;
        // 单层完整窗口字节数（用于 target_bytes 的“逐步恢复”切片）。
        size_t unit = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (window_arenas[il]) { unit = window_arenas[il]->bytes; break; }
        }
        std::vector<size_t> todo;
        size_t acc = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!fallback_active[il]) continue;
            if (target_bytes > 0 && !todo.empty() && acc >= target_bytes) break;
            todo.push_back(il);
            acc += unit;
        }
        if (todo.empty()) {
            return 0;
        }
        struct staged {
            std::unique_ptr<moe_window_arena> full;
            std::vector<binding> bindings;
            std::vector<size_t> pack_order;
            bool pack_ok = false;
            size_t pack_base = 0, pack_stride = 0;
            std::string pack_path;
            std::unique_ptr<llama_moe::slot_manager> manager;
            std::vector<int32_t> slot_to_expert;
            std::vector<uint64_t> slot_age;
            std::vector<llama_moe::slot_manager::result> requests;
        };
        struct saved_l {
            std::vector<binding> bindings;
            std::vector<size_t> pack_order;
            bool pack_ok = false;
            size_t pack_base = 0, pack_stride = 0;
            std::string pack_path;
            std::vector<int> dec_bind_fams;
        };
        std::map<size_t, staged> st;
        std::map<size_t, saved_l> old;
        try {
            const int32_t rows_new = compute_window_max_rows_for(
                    std::vector<int32_t>(layers.size(), decode_window), prefetch_slots);
            for (size_t il : todo) {
                std::vector<int32_t> w(layers.size(), 0);
                w[il] = full;
                auto a = moe_window_arena::create(model, w, prefetch_slots, il, il + 1, false, true);
                if (!a) throw std::runtime_error("empty restore arena");
                ggml_tensor * ts[4];
                arena_family_tensors(*a, ts);
                auto & state = layers[il];
                old[il] = saved_l{ state.dec_bindings, state.dec_pack_order, state.dec_pack_ok,
                                   state.dec_pack_base, state.dec_pack_stride, state.dec_pack_path , state.dec_bind_fams};
                std::string why;
                if (!bind_decode_layer_from(il, ts, full, why)) throw std::runtime_error(why);
                auto & sc = st[il];
                sc.full = std::move(a);
                sc.bindings = state.dec_bindings;
                sc.pack_order = state.dec_pack_order;
                sc.pack_ok = state.dec_pack_ok;
                sc.pack_base = state.dec_pack_base;
                sc.pack_stride = state.dec_pack_stride;
                sc.pack_path = state.dec_pack_path;
                const size_t capacity = (size_t) std::max(n_slots, full);
                sc.slot_to_expert.assign(capacity, kSlotFree);
                sc.slot_age.assign(capacity, 0);
                state.requests.resize((size_t) n_expert);
                sc.requests = state.requests;
                if (slot_manager_enabled() && decode_window > 0 && matmul_split == 0) {
                    auto m = make_slot_manager(il, full, prefetch_slots, rows_new, why);
                    if (!m) throw std::runtime_error(why);
                    sc.manager = std::move(m);
                }
            }
        } catch (const std::exception & e) {
            moe_log("decode-cache: slab pool restore failed: %s; keeping fallback windows", e.what());
            for (auto & kv : old) {
                auto & state = layers[kv.first];
                state.dec_bindings = std::move(kv.second.bindings);
                state.dec_bind_fams = std::move(kv.second.dec_bind_fams);
                state.dec_pack_order = std::move(kv.second.pack_order);
                state.dec_pack_ok = kv.second.pack_ok;
                state.dec_pack_base = kv.second.pack_base;
                state.dec_pack_stride = kv.second.pack_stride;
                state.dec_pack_path = std::move(kv.second.pack_path);
            }
            return 0;
        }
        const size_t before = window_bytes;
        for (auto & kv : st) {
            const size_t il = kv.first;
            auto & sc = kv.second;
            set_layer_dec_pointers(il, *sc.full);
            drop_layer_state_locked(il);
            auto & state = layers[il];
            state.dec_bindings = std::move(sc.bindings);
            state.dec_pack_order = std::move(sc.pack_order);
            state.dec_pack_ok = sc.pack_ok;
            state.dec_pack_base = sc.pack_base;
            state.dec_pack_stride = sc.pack_stride;
            state.dec_pack_path = std::move(sc.pack_path);
            state.slot_to_expert = std::move(sc.slot_to_expert);
            state.slot_age = std::move(sc.slot_age);
            state.requests = std::move(sc.requests);
            if (sc.manager) state.manager = std::move(sc.manager);
            layer_width[il] = full;
            state.window_width = full;
            state.window_start = 0;
            layer_arena[il] = (int32_t) il;
            window_arenas[il] = std::move(sc.full);
            fallback_pool.push_back(std::move(fallback_active[il]));
            if (il < layer_generation.size()) ++layer_generation[il];
        }
        // 安全阀：pool 缓存总大小上限（默认 512 MiB），超了就把最久未用的缓存放掉。
        size_t pool_bytes_total = 0;
        for (auto & a : fallback_pool) if (a) pool_bytes_total += a->bytes;
        const size_t pool_cap = (size_t) 512 << 20;
        while (pool_bytes_total > pool_cap && !fallback_pool.empty()) {
            pool_bytes_total -= fallback_pool.back()->bytes;
            fallback_pool.pop_back();
        }
        // 池深度上限：避免多轮释放不同层时池无限增长（fds/mmaps）。
        if (pool_target_depth > 0) {
            while ((int32_t) fallback_pool.size() > pool_target_depth) {
                fallback_pool.pop_back();
            }
        }
        recompute_window_bytes();
        ++window_generation;
        compute_window_max_rows();
        resolve_live_union_rows();   // 释放/恢复不改物理宽度：live-union 行数需按当前容量重算
        lookahead.window_mode = prefetch_slots > 0;
        moe_log("decode-cache: slab-pool restore %d layer(s), %.2f MiB active",
                (int) st.size(), window_bytes / 1024.0 / 1024.0);
        return before < window_bytes ? window_bytes - before : 0;
    }

    /// 运行期把池扩到 target 深度（用于压力接近前的预扩，避免首次 release 新分配）。
    size_t grow_pool_to(int32_t target) {
        if (!pool_enabled() || target <= (int32_t) fallback_pool.size()) return 0;
        const int32_t fbw = fallback_width_env();
        if (fbw <= 0) return 0;
        int ref = -1;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].enabled) { ref = (int) il; break; }
        }
        if (ref < 0) return 0;
        std::vector<int32_t> w(layers.size(), 0);
        w[(size_t) ref] = fbw;
        size_t added = 0;
        while ((int32_t) fallback_pool.size() < target) {
            try {
                auto a = moe_window_arena::create(model, w, prefetch_slots,
                                                  (size_t) ref, (size_t) ref + 1, false, true);
                if (!a) break;
                added += a->bytes;
                fallback_pool.push_back(std::move(a));
            } catch (...) { break; }
        }
        if (added) recompute_window_bytes();
        return added;
    }

    /// 按预算（MB）自动计算池深度：先建 1 个测大小，再按 budget 建满。
    void prealloc_pool_budget(int32_t budget_mb) {
        if (budget_mb <= 0 || !pool_enabled()) return;
        const int32_t fbw = fallback_width_env();
        if (fbw <= 0) return;
        int ref = -1;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].enabled) { ref = (int) il; break; }
        }
        if (ref < 0) return;
        std::vector<int32_t> w(layers.size(), 0);
        w[(size_t) ref] = fbw;
        size_t one = 0;
        try {
            auto a = moe_window_arena::create(model, w, prefetch_slots,
                                              (size_t) ref, (size_t) ref + 1, false, true);
            if (!a) return;
            one = a->bytes;
            fallback_pool.push_back(std::move(a));
        } catch (const std::exception & e) {
            moe_log("decode-cache: pool budget prealloc failed: %s", e.what());
            return;
        }
        const size_t budget = (size_t) budget_mb << 20;
        int32_t count = (int32_t) std::min<size_t>(64, std::max<size_t>(1, budget / std::max<size_t>(1, one)));
        for (int32_t i = 1; i < count; ++i) {
            try {
                auto a = moe_window_arena::create(model, w, prefetch_slots,
                                                  (size_t) ref, (size_t) ref + 1, false, true);
                if (!a) break;
                fallback_pool.push_back(std::move(a));
            } catch (...) { break; }
        }
        recompute_window_bytes();
        size_t pool_bytes = 0;
        for (auto & a : fallback_pool) if (a) pool_bytes += a->bytes;
        moe_log("decode-cache: slab pool budget %d MB -> %zu x %d slots, %.2f MiB",
                (int) budget_mb, fallback_pool.size(), (int) fbw, pool_bytes / 1024.0 / 1024.0);
    }

    /// P2 pool 预分配（通用 free list）：初始化建 N 个 24-slot 通用 window；
    /// 使用时按目标层重命名张量，bind() 就能查到正确的每层专家文件。
    void prealloc_pool_generic(int32_t count) {
        if (count <= 0 || !pool_enabled()) return;
        const int32_t fbw = fallback_width_env();
        if (fbw <= 0) return;
        int ref = -1;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].enabled) { ref = (int) il; break; }
        }
        if (ref < 0) return;
        auto fam_ptr = [&](size_t il, int k) -> const ggml_tensor * {
            const auto & L = model.layers[il];
            switch (k) {
                case 0: return L.ffn_gate_up_exps;
                case 1: return L.ffn_gate_exps;
                case 2: return L.ffn_up_exps;
                default: return L.ffn_down_exps;
            }
        };
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled) continue;
            for (int k = 0; k < 4; ++k) {
                const ggml_tensor * a = fam_ptr((size_t) ref, k);
                const ggml_tensor * b = fam_ptr(il, k);
                if ((a == nullptr) != (b == nullptr)) {
                    moe_log("decode-cache: pool disabled: layer %zu family %d presence differs", il, k);
                    return;
                }
                if (!a) continue;
                if (a->type != b->type || a->ne[0] != b->ne[0] || a->ne[1] != b->ne[1]) {
                    moe_log("decode-cache: pool disabled: layer %zu family %d shape differs", il, k);
                    return;
                }
            }
        }
        std::vector<int32_t> w(layers.size(), 0);
        w[(size_t) ref] = fbw;
        try {
            for (int32_t i = 0; i < count; ++i) {
                auto a = moe_window_arena::create(model, w, prefetch_slots,
                                                  (size_t) ref, (size_t) ref + 1, false, true);
                if (!a) break;
                fallback_pool.push_back(std::move(a));
            }
        } catch (const std::exception & e) {
            moe_log("decode-cache: pool prealloc failed: %s", e.what());
        }
        recompute_window_bytes();
        size_t pool_bytes = 0;
        for (auto & a : fallback_pool) if (a) pool_bytes += a->bytes;
        moe_log("decode-cache: slab pool prealloc %zu x %d slots, %.2f MiB",
                fallback_pool.size(), (int) fbw, pool_bytes / 1024.0 / 1024.0);
    }

    size_t release_with_fallback(size_t target_bytes) {
        if (pool_enabled()) {
            return release_pool(target_bytes);
        }
        const int32_t fbw = fallback_width_env();
        if (fbw <= 0 || !dynamic_window || decode_window <= 0) {
            return 0;
        }
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        const int32_t full = decode_window + prefetch_slots;
        std::vector<int32_t> cand;
        for (int32_t g = 0; g < (int32_t) window_arenas.size(); ++g) {
            if (!window_arenas[(size_t) g]) {
                continue;
            }
            bool any_fb = false;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (layers[il].enabled && layer_width[il] >= full) {
                    any_fb = true;
                    break;
                }
            }
            if (any_fb) {
                cand.push_back(g);
            }
        }
        if (cand.empty()) {
            return 0;
        }
        auto occ_of = [&](int32_t g) {
            int32_t n = 0;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!layers[il].enabled) {
                    continue;
                }
                for (int32_t slot : layers[il].expert_to_slot) {
                    if (slot != kSlotFree) {
                        ++n;
                    }
                }
            }
            return n;
        };
        std::stable_sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
            const int32_t oa = occ_of(a), ob = occ_of(b);
            if (oa != ob) {
                return oa < ob;
            }
            return a > b;
        });
        std::vector<char> chosen(layers.size(), 0);
        size_t net_est = 0;
        int32_t n_groups = 0;
        for (int32_t g : cand) {
            if ((size_t) n_groups + 1 >= cand.size()) {
                break;                       // 至少留一组满窗
            }
            if (target_bytes > 0 && net_est >= target_bytes) {
                break;
            }
            if (target_bytes == 0 && n_groups >= 1) {
                break;
            }
            const size_t ob = window_arenas[(size_t) g]->bytes;
            size_t nb = 0;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!layers[il].enabled) {
                    continue;
                }
                const double cur = std::max(1, layer_width[il]);
                nb += (size_t) (ob * (double) std::min<int32_t>(fbw, (int32_t) cur) / cur);
            }
            net_est += ob > nb ? ob - nb : 0;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (layers[il].enabled) {
                    chosen[il] = 1;
                }
            }
            ++n_groups;
        }
        if (n_groups == 0) {
            return 0;
        }
        std::vector<int32_t> widths(layers.size(), 0);
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            widths[il] = chosen[il] ? std::max(1, fbw - prefetch_slots)
                                    : std::max(1, layer_width[il] - prefetch_slots);
        }
        const size_t before = window_bytes;
        const bool ok = resize_decode_window_layers(widths);
        if (!ok) {
            moe_log("decode-cache: slab fallback shrink failed; keeping old window");
            return 0;
        }
        const size_t after = window_bytes;
        const size_t freed = before > after ? before - after : 0;
        moe_log("decode-cache: slab-fallback release %d group(s) to %d slots, %.2f MiB freed",
                (int) n_groups, (int) fbw, freed / 1024.0 / 1024.0);
        if (moe_resize_profile()) {
            moe_profile_log("{\"ev\":\"slab-fallback-release\",\"groups\":%d,\"fallback_width\":%d,"
                            "\"bytes_freed\":%zu,\"window_bytes\":%zu,\"generation\":%llu}",
                            (int) n_groups, (int) fbw, freed, window_bytes,
                            (unsigned long long) window_generation);
        }
        return freed;
    }

    size_t restore_from_fallback(size_t target_bytes = 0) {
        if (pool_enabled()) {
            return restore_pool(target_bytes);
        }
        if (!dynamic_window || decode_window <= 0) {
            return 0;
        }
        const int32_t full = decode_window + prefetch_slots;
        std::vector<int32_t> widths(layers.size(), 0);
        bool any = false;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled) {
                continue;
            }
            widths[il] = decode_window;
            if (layer_width[il] < full) {
                any = true;
            }
        }
        if (!any) {
            return 0;
        }
        const size_t before = window_bytes;
        const bool ok = resize_decode_window_layers(widths);
        if (!ok) {
            return 0;
        }
        const size_t after = window_bytes;
        const size_t alloc = after > before ? after - before : 0;
        moe_log("decode-cache: slab-fallback restore %.2f MiB allocated", alloc / 1024.0 / 1024.0);
        if (moe_resize_profile()) {
            moe_profile_log("{\"ev\":\"slab-fallback-restore\",\"bytes_alloc\":%zu,"
                            "\"window_bytes\":%zu,\"generation\":%llu}",
                            alloc, window_bytes, (unsigned long long) window_generation);
        }
        return alloc;
    }

    /// P3 控制器：应用层（Android onTrimMemory）每次回调调用一次。
    /// low/high/need 单位 MB；返回 >0 = 释放字节，<0 = 新分配字节（取负），0 = 无动作。
    /// 内部有 cooldown 与 hysteresis；失败/无需动作返回 0。
    // Test-only: identical physical reduction at a synchronized pressure callback.
    int64_t reclaim_growth_pages(int count, bool experimental) {
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        chunk_paging_refresh();
        const int before = chunk_pool_alive;
        if (experimental && before != 24) throw std::runtime_error("expected 24 growth backings before pressure");
        struct page {
            int idx, hot = 0, warm = 0, live = 0;
            uint64_t age = 0;
            bool eligible = true;
            std::vector<std::pair<int,int>> bindings;
        };
        std::vector<page> pages;
        for (size_t i = 0; i < chunk_pool.size(); ++i) {
            auto & pc = chunk_pool[i];
            if (!pc.buf || !pc.slots || !pc.slots->bindings) continue;
            page v{(int)i, 0, 0, 0, 0, true, {}};
            for (int il : chunk_paging_layers) {
                auto & st = layers[(size_t)il];
                for (int g = pager->base_chunks(); g < pager->chunks_per_layer(); ++g) {
                    if (chunk_pool_ledger.owner_at(il,g) != (int)i) continue;
                    v.bindings.emplace_back(il,g);
                    v.eligible &= pager->can_free(chunk_paging_pl(il), g, chunk_paging_age);
                    for (int off = 0; off < st.k8_group_width; ++off) {
                        const int slot = g*st.k8_group_width+off, e = st.slot_to_expert[(size_t)slot];
                        if (e < 0) { if (e == kSlotPending) v.eligible = false; continue; }
                        if (st.pinned_experts[(size_t)e]) v.eligible = false;
                        const int c = reclaim_classes.empty() ? 0 : reclaim_classes[(size_t)il*n_expert+e];
                        ++v.live; v.hot += c == 2; v.warm += c == 1; v.age += st.slot_age[(size_t)slot];
                    }
                }
            }
            if (v.eligible && !v.bindings.empty()) pages.push_back(std::move(v));
        }
        std::sort(pages.begin(),pages.end(),[](const page & a,const page & b) {
            return std::tie(a.hot,a.warm,a.live,a.age,a.idx)<std::tie(b.hot,b.warm,b.live,b.age,b.idx);
        });
        if (experimental && pages.size() < (size_t)count) throw std::runtime_error("too few eligible physical growth backings");
        int moved=0, dropped=0, hot=0, warm=0;
        size_t freed=0;
        for (int i=0;i<count && (size_t)i<pages.size();++i) {
            auto & v=pages[(size_t)i];
            hot+=v.hot; warm+=v.warm;
            for (auto binding : v.bindings) {
                int il=binding.first, g=binding.second;
                auto & st=layers[(size_t)il];
                std::lock_guard<std::mutex> lock(st.mutex);
                for (int off=0;off<st.k8_group_width;++off) {
                    int src=g*st.k8_group_width+off, e=st.slot_to_expert[(size_t)src];
                    if (e<0) continue;
                    if (reclaim_experiment!="mixed-keep" || !reclaim_classes[(size_t)il*n_expert+e]) {++dropped; continue;}
                    // Use only base peers, so subsequent victim releases cannot undo the move.
                    int dst=-1;
                    for (int s=0;s<pager->base_slots();++s) {
                        const int r=st.slot_to_expert[(size_t)s];
                        if (r==kSlotFree && st.claim_physical_slot(s)) {dst=s; break;}
                        if (r>=0 && !st.pinned_experts[(size_t)r] && !st.protected_experts[(size_t)r] &&
                            !reclaim_classes[(size_t)il*n_expert+r] &&
                            (dst<0 || st.slot_age[(size_t)s]<st.slot_age[(size_t)dst])) dst=s;
                    }
                    if (dst<0) {++dropped; continue;}
                    int old=st.slot_to_expert[(size_t)dst];
                    if (old>=0) {st.expert_to_slot[(size_t)old]=kSlotFree; ++dropped;}
                    auto & ents=window_arenas[(size_t)il]->k8_entries;
                    const auto & rgrp = chunk_pool_groups[(size_t) pool_group_of((size_t) il)];
                    for (size_t f=0;f<ents.size();++f) {
                        const auto stride=rgrp.slot_bytes[f];
                        memcpy((char*)ents[f].peers[(size_t)(dst/st.k8_group_width)]->data+(dst%st.k8_group_width)*stride,
                               (char*)ents[f].peers[(size_t)g]->data+off*stride,stride);
                    }
                    prewarm_placed.erase(std::remove_if(prewarm_placed.begin(),prewarm_placed.end(),
                        [&](const prewarm_place & p){return p.layer==il && p.slot==dst;}),prewarm_placed.end());
                    st.slot_to_expert[(size_t)dst]=e; st.expert_to_slot[(size_t)e]=dst;
                    st.slot_age[(size_t)dst]=st.slot_age[(size_t)src]; st.slot_to_expert[(size_t)src]=kSlotFree;
                    ++moved;
                }
                if (!k8_release_pool_chunk(il,g)) {
                    if (experimental) throw std::runtime_error("experimental unbind failed");
                    return freed;
                }
            }
            if (chunk_pool_ledger.free.empty() || chunk_pool_ledger.free.back()!=v.idx)
                throw std::runtime_error("wrong free backing");
            const size_t n=trim_chunk_pool_one(v.idx);
            if (!n) {
                if (experimental) throw std::runtime_error("experimental physical trim failed");
                return freed;
            }
            freed+=n;
        }
        chunk_pool_target=chunk_pool_alive;
        sync_pool_group_targets_to_alive();
        sync_pool_pager_budget();
        reclaim_finished=experimental;
        moe_log("reclaim-experiment mode=%s before=%d after=%d bytes=%zu moved=%d dropped=%d hot=%d warm=%d",
                reclaim_experiment.c_str(),before,chunk_pool_alive,freed,moved,dropped,hot,warm);
        return (int64_t)freed;
    }

    size_t current_pressure_target() const {
        if (!chunk_paging) return window_bytes;
        const int32_t target_budget = chunk_paging_full_budget_chunks > 0
                ? chunk_paging_full_budget_chunks : chunk_paging_budget_chunks;
        return llama_moe::pool_pressure_full_bytes(chunk_paging_pool_chunks_eff,
                pager->n_layers() * pager->base_chunks(), chunk_pool_target,
                chunk_paging_chunk_bytes, chunk_paging_full_bytes, target_budget);
    }

    /// Restore the per-layer window metadata that drop_decode_window_locked()
    /// zeroed while the shared bank was active.  The pager addresses slots by the
    /// restored layer width, so both slot arrays must cover the whole window; a
    /// zero window_width also makes prefill_warm_rows() compute a negative cache
    /// capacity and silently disables prompt-tail warming.
    void restore_layer_window_layout() {
        for (size_t il = 0; il < layers.size(); ++il) {
            auto & st = layers[il];
            if (!st.enabled || il >= layer_width.size()) {
                continue;
            }
            const int32_t w = layer_width[il];
            if (w <= 0) {
                continue;
            }
            std::lock_guard<std::mutex> lk(st.mutex);
            st.window_start = 0;
            st.window_width = w;
            const size_t capacity = (size_t) std::max(n_slots, w);
            st.slot_to_expert.assign(capacity, kSlotFree);
            st.slot_age.assign(capacity, 0);
        }
    }

    void init_global_slot_pool() {
        if (!shared_bank || first_moe_layer < 0 || matmul_split || has_k8_split() ||
                moe_chunk_paging_enabled() || model.moe_shared_decode()) {
            throw std::runtime_error("baseless pool requires the shared bank and exclusive ownership of decode caching");
        }
        packed_stride = layers[first_moe_layer].tiled.stride;
        for (const auto & layer : layers) {
            if (layer.enabled && (!packed_stride || layer.tiled.stride != packed_stride))
                throw std::runtime_error("baseless pool requires equal packed expert strides");
        }
        const uint32_t width = moe_chunk_paging_slots(true);
        if (packed_stride > SIZE_MAX / width) throw std::runtime_error("expert chunk size overflow");
        packed_chunk_bytes = packed_stride * width;
        const char * reserve = std::getenv("LLAMA_MOE_BASELESS_RESERVE");
        if (reserve && !strcmp(reserve, "1")) packed_reserve_slots = width;
        packed_limit = moe_chunk_paging_pool_chunks(true);
        const int budget_mb = moe_chunk_paging_budget_mb();
        if (budget_mb) packed_limit = std::min(packed_limit, (size_t(budget_mb) << 20) / packed_chunk_bytes);
        packed_target = packed_auto_target = packed_limit;
        packed_high_mb = moe_chunk_paging_grow_high_mb();
        packed_low_mb = moe_chunk_paging_shrink_low_mb();
        if (packed_low_mb >= packed_high_mb) throw std::runtime_error("baseless pool needs distinct low and high memory watermarks");
        global_slots = std::make_unique<llama_moe::global_slot_pool>(width);
        const char * direct = std::getenv("LLAMA_MOE_BASELESS_DIRECT");
        if (direct && !strcmp(direct, "1")) init_direct_chunks();
        const char * pf = std::getenv("LLAMA_MOE_BASELESS_PREFETCH");
        direct_prefetch = direct_buft && lookahead.enabled && pf && !strcmp(pf, "1");
        if (!direct_prefetch) lookahead.stop();
        lookahead.window_mode = direct_prefetch;
        prefetch_slots = decode_window = 0;
        window_max_rows = 1;
        moe_log("baseless-pool: bank=%d slots/chunk=%u bytes/chunk=%zu limit=%zu", n_slots, width, packed_chunk_bytes, packed_limit);
    }

    void init_direct_chunks() {
        if (!model.acquire_moe_shared_bank()) throw std::runtime_error("expert bank already in use");
        shared_decode_owner.reset(&model);
        for (auto & layer : layers) {
            if (layer.enabled) for (auto & b : layer.bindings) route_tables.emplace(b.tensor, nullptr);
        }
        direct_buft = ggml_backend_buffer_get_type(layers[first_moe_layer].bindings.front().tensor->buffer);
        auto reg = ggml_backend_dev_backend_reg(ggml_backend_buft_get_device(direct_buft));
        auto bind = (bool (*)(ggml_tensor *, ggml_tensor *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_bind");
        chunk_fd = (int (*)(ggml_backend_buffer_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_fd");
        if (!bind || !chunk_fd) throw std::runtime_error("Hexagon chunk route backend required");
        route_ctx.reset(ggml_init({ggml_tensor_overhead() * (1 + route_tables.size()), nullptr, true}));
        if (!route_ctx) throw std::bad_alloc();
        for (auto & kv : route_tables) {
            kv.second = ggml_new_tensor_2d(route_ctx.get(), GGML_TYPE_I32, 2, std::min<int64_t>(kv.first->ne[2], 256));
        }
        route_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(route_ctx.get(), direct_buft));
        if (!route_buf) throw std::bad_alloc();
        for (auto & kv : route_tables) {
            memset(kv.second->data, 0xff, ggml_nbytes(kv.second));
            if (!bind(kv.first, kv.second)) throw std::runtime_error("expert bank route binding failed");
        }
        for (auto & layer : layers) {
            if (!layer.enabled) continue;
            for (auto & b : layer.bindings) b.chunk_routes = route_tables.at(b.tensor);
        }
    }

    void release_graph_pins_locked() {
        for (auto loc : graph_pins) global_slots->unpin(loc);
        graph_pins.clear();
    }

    void begin_direct_layer(const layer_state & state, int rows, int experts_per_row) {
        std::lock_guard<std::mutex> lock(packed_mutex);
        release_graph_pins_locked();
        const int route_slots = std::min<int>(256, n_slots);
        direct_small = rows > 0 && rows <= 8 && (n_slots <= route_slots || experts_per_row <= route_slots / rows);
        if (direct_small) {
            // Top up one chunk at a layer boundary, before I/O workers reserve slots.
            if (global_slots->available() < packed_reserve_slots) grow_packed_chunk(now_ns());
            for (auto & b : state.bindings) {
                auto * table = b.chunk_routes;
                memset(table->data, 0xff, ggml_nbytes(table));
            }
        }
    }

    // Fill a directory node that the caller reserved *before* creating any DSP
    // mapping. A failed map rollback only marks the node in place; the caller
    // erases it when ext_unmap confirms the mapping is gone, and keeps it
    // quarantined otherwise so packed_pressure() can retry.
    bool allocate_packed_chunk(packed_chunk & chunk) {
        if (!direct_buft) {
            chunk.data.reset(new (std::nothrow) uint8_t[packed_chunk_bytes]);
            return bool(chunk.data);
        }
        if (direct_growth_failed) return false;
        chunk.buffer.reset(ggml_backend_buft_alloc_buffer(direct_buft, packed_chunk_bytes));
        if (!chunk.buffer) {
            ++packed_backing_failures;
            return false;
        }
        ggml_backend_buffer_set_usage(chunk.buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const auto procs = lookup_fixedva_procs(chunk.buffer.get());
        if (procs.ext_prepare && procs.ext_prepare(chunk.buffer.get())) {
            chunk.fd = chunk_fd(chunk.buffer.get());
            if (chunk.fd >= 0) return true;
            ++packed_fd_failures;
        } else {
            ++packed_mapping_failures;
        }
        if (!procs.ext_unmap || !procs.ext_unmap(chunk.buffer.get())) {
            chunk.quarantined = true;
            direct_growth_failed = true;
            moe_log("baseless-direct: quarantined backing after unconfirmed map rollback");
        }
        return false;
    }

    // attach() publishes the slot directory only after all of its allocations
    // succeeded, so a failure leaves an unattached backing here. Confirm that
    // the DSP mapping is gone before freeing it; otherwise retain the allocation
    // as quarantined so packed_pressure() can retry the unmap.
    void discard_unattached_packed_chunk(std::unordered_map<uint32_t, packed_chunk>::iterator it) {
        packed_chunk & chunk = it->second;
        if (chunk.buffer) {
            const auto procs = lookup_fixedva_procs(chunk.buffer.get());
            if (!procs.ext_unmap || !procs.ext_unmap(chunk.buffer.get())) {
                chunk.quarantined = true;
                direct_growth_failed = true;
                moe_log("baseless-direct: quarantined unattached chunk %u after pool attach failure", it->first);
                return;
            }
        }
        packed_chunks.erase(it);
    }

    void grow_packed_chunk(int64_t locked) {
        if (packed_chunks.size() < std::min(packed_target, packed_auto_target) && locked >= packed_growth_retry_ns) {
            const int64_t required_kib = int64_t(packed_high_mb) * 1024 +
                                         int64_t((packed_chunk_bytes + 1023) / 1024);
            const bool enough_memory = pressure_read_avail_kb() >= required_kib;
            if (!enough_memory) {
                ++packed_growth_low_memory;
                // A persistent mapping limit can outlast many expert misses.
                // Keep polling low-memory rejection at the normal 100 ms cadence.
                packed_growth_retry_ns = now_ns() + 100000000LL;
                return;
            }
            const int64_t start_us = ggml_time_us();
            // Reserve the hash node before any DSP mapping. If this allocation
            // fails there is no mapped backing to unwind: fall back to the bank
            // and retry later, exactly like a normal allocation failure.
            auto inserted = packed_chunks.end();
            if (!llama_moe::reserve_packed_directory_node(packed_chunks, packed_next_id, inserted)) {
                packed_growth_alloc_us += ggml_time_us() - start_us;
                ++packed_growth_alloc_failures;
                const unsigned shift = packed_allocation_backoff;
                packed_growth_retry_ns = now_ns() + (100000000LL << shift);
                packed_allocation_backoff = std::min(shift + 1, 3u);
                return;
            }
            const uint32_t id = inserted->first;
            bool allocated = false;
            try {
                allocated = allocate_packed_chunk(inserted->second);
            } catch (...) {
                // allocate_packed_chunk only throws on unexpected backend
                // failures; quarantine any mapping it may have already created.
                packed_growth_alloc_us += ggml_time_us() - start_us;
                discard_unattached_packed_chunk(inserted);
                throw;
            }
            packed_growth_alloc_us += ggml_time_us() - start_us;
            if (allocated) {
                packed_allocation_backoff = 0;
                ++packed_next_id;
                try {
                    global_slots->attach(id);
                } catch (const std::bad_alloc &) {
                    // The backing is valid but the pool could not publish it.
                    // Roll the directory entry back; a failed DSP unmap keeps it
                    // quarantined instead of freeing mapped memory.
                    ++packed_growth_alloc_failures;
                    discard_unattached_packed_chunk(inserted);
                    packed_growth_retry_ns = now_ns() + 100000000LL;
                    packed_allocation_backoff = 1;
                } catch (...) {
                    discard_unattached_packed_chunk(inserted);
                    throw;
                }
            } else {
                ++packed_growth_alloc_failures;
                if (inserted->second.quarantined) {
                    // Keep the published node and its mapped bytes so
                    // packed_pressure() can retry the unmap. Consume the id like
                    // the old in-place quarantine path did.
                    ++packed_next_id;
                } else {
                    packed_chunks.erase(inserted);
                }
                const unsigned shift = packed_allocation_backoff;
                packed_growth_retry_ns = now_ns() + (100000000LL << shift);
                packed_allocation_backoff = std::min(shift + 1, 3u);
            }
        }
    }

    bool acquire_packed_slot(llama_moe::global_slot_pool::location & loc, int64_t locked) {
        if (!global_slots->available()) grow_packed_chunk(locked);
        return global_slots->acquire(loc);
    }

    struct direct_read {
        impl & owner;
        llama_moe::global_slot_pool::location loc{};
        bool pending = false;
        ~direct_read() {
            if (pending) {
                std::lock_guard<std::mutex> lock(owner.packed_mutex);
                owner.global_slots->cancel(loc);
            }
        }
    };

    bool reserve_direct_read(direct_read & read, struct iovec * iov, size_t count, bool allow_growth = true) {
        size_t bytes = 0;
        for (size_t i = 0; i < count; ++i) {
            if (iov[i].iov_len > packed_stride - bytes) return false;
            bytes += iov[i].iov_len;
        }
        std::lock_guard<std::mutex> lock(packed_mutex);
        // Only demand callbacks may prepare a new DSP mapping. Prefetch can
        // run concurrently with DSP execution and uses existing chunks.
        if (allow_growth) {
            if (!acquire_packed_slot(read.loc, now_ns())) return false;
        } else if (!global_slots->acquire(read.loc)) {
            return false;
        }
        read.pending = true;
        auto & chunk = packed_chunks.at(read.loc.chunk);
        auto * ptr = (uint8_t *) ggml_backend_buffer_get_base(chunk.buffer.get()) + packed_stride * read.loc.offset;
        for (size_t i = 0; i < count; ++i) {
            iov[i].iov_base = ptr;
            ptr += iov[i].iov_len;
        }
        return true;
    }

    lookahead_expert_prefetch::read_result prefetch_direct_expert(int layer, int expert) {
        using result = lookahead_expert_prefetch::read_result;
        auto & state = layers.at(layer);
        const auto & tiled = state.tiled;
        if (expert < 0 || expert >= n_expert || !tiled.stride ||
                (tiled.index && !tiled.index->materialized.empty() && !tiled.index->materialized.at(expert))) {
            return result::skipped;
        }
        {
            std::lock_guard<std::mutex> lock(packed_mutex);
            if (global_slots->contains(layer, expert)) return result::skipped;
        }
        struct iovec spans[8];
        const size_t count = state.pack_order.size();
        if (!count || count > 8) return result::skipped;
        for (size_t i = 0; i < count; ++i) spans[i] = {nullptr, state.bindings[state.pack_order[i]].tiled_bytes};
        direct_read incoming{*this};
        if (!reserve_direct_read(incoming, spans, count, false)) return result::skipped;
        const size_t offset = size_t(expert) * tiled.stride;
        readv_span(tiled.path, offset, spans, (int) count);
        if (tiled.index && verify_crc_enabled()) {
            uint32_t crc = 0;
            for (size_t i = 0; i < count; ++i) crc = llama_moe_expert_crc32(crc, spans[i].iov_base, spans[i].iov_len);
            if (crc != tiled.index->checksums.at(expert)) return result::discarded;
        }
        if (verify_slot_enabled() && !verify_slot_bytes(tiled.path, offset, spans, (int) count)) return result::discarded;
        std::lock_guard<std::mutex> lock(packed_mutex);
        if (global_slots->contains(layer, expert)) return result::discarded;
        global_slots->publish(incoming.loc, layer, expert);
        packed_chunks.at(incoming.loc.chunk).last_use = ++packed_clock;
        incoming.pending = false;
        ++packed_prefetched;
        return result::published;
    }

    void publish_direct_route(int layer, int slot, uint32_t offset, const packed_chunk & chunk) {
        auto & state = layers[layer];
        for (size_t family : state.pack_order) {
            const auto & binding = state.bindings[family];
            auto * table = binding.chunk_routes;
            if (slot < 0 || slot >= table->ne[1]) throw std::runtime_error("direct expert route out of bounds");
            auto * pair = (int32_t *) table->data + 2 * slot;
            pair[0] = chunk.fd;
            pair[1] = (int32_t) offset;
            offset += binding.tiled_bytes;
        }
    }

    void route_resident_experts(int layer, std::vector<pending_install> & pending) {
        const auto & state = layers[layer];
        if (verify_slot_enabled() || (state.tiled.index && verify_crc_enabled())) return;
        std::lock_guard<std::mutex> lock(packed_mutex);
        graph_pins.reserve(graph_pins.size() + pending.size());
        pending.erase(std::remove_if(pending.begin(), pending.end(), [&](const pending_install & request) {
            llama_moe::global_slot_pool::location loc;
            if (!global_slots->find(layer, request.expert, loc)) return false;
            auto & chunk = packed_chunks.at(loc.chunk);
            global_slots->pin(loc);
            graph_pins.push_back(loc);
            chunk.last_use = ++packed_clock;
            publish_direct_route(layer, request.slot, packed_stride * loc.offset, chunk);
            ++direct_hits;
            ++packed_hits;
            return true;
        }), pending.end());
    }

    void finish_direct_read(direct_read & read, int layer, int expert, int slot) {
        std::lock_guard<std::mutex> lock(packed_mutex);
        llama_moe::global_slot_pool::location resident;
        if (direct_prefetch && global_slots->find(layer, expert, resident)) {
            global_slots->cancel(read.loc);
            read.loc = resident;
        } else {
            global_slots->publish(read.loc, layer, expert);
        }
        read.pending = false;
        graph_pins.push_back(read.loc);
        global_slots->pin(read.loc);
        auto & chunk = packed_chunks.at(read.loc.chunk);
        chunk.last_use = ++packed_clock;
        publish_direct_route(layer, slot, packed_stride * read.loc.offset, chunk);
    }

    // Each slot stores all families in the tiled-file order. Miss I/O takes place
    // outside the directory lock, and publication follows CRC verification.
    bool packed_slot_copy(int layer, int expert, int bank_slot, struct iovec * iov, size_t count, bool store) {
        const int64_t entered = now_ns();
        std::unique_lock<std::mutex> lock(packed_mutex);
        const int64_t locked = now_ns();
        packed_wait_ns += locked - entered;
        llama_moe::global_slot_pool::location loc;
        bool hit = global_slots->find(layer, expert, loc);
        if (!store) {
            if (!hit) { ++packed_misses; return false; }
            ++packed_hits;
        } else {
            if (hit) return true;
            if (!acquire_packed_slot(loc, locked)) return false;
        }
        auto & chunk = packed_chunks.at(loc.chunk);
        auto * base = chunk.buffer ? (uint8_t *) ggml_backend_buffer_get_base(chunk.buffer.get()) : chunk.data.get();
        auto * dest = base + packed_stride * loc.offset;
        size_t total = 0;
        for (size_t i = 0; i < count; ++i) {
            if (iov[i].iov_len > packed_stride - total) {
                if (store) global_slots->cancel(loc);
                throw std::runtime_error("packed expert exceeds physical slot stride");
            }
            total += iov[i].iov_len;
        }
        if (!store) global_slots->pin(loc);
        chunk.last_use = ++packed_clock;
        if (!store && direct_buft && direct_small) {
            graph_pins.push_back(loc);
            publish_direct_route(layer, bank_slot, packed_stride * loc.offset, chunk);
            for (size_t i = 0; i < count; ++i) {
                iov[i].iov_base = dest;
                dest += iov[i].iov_len;
            }
            ++direct_hits;
            return true;
        }
        lock.unlock();
        const int64_t copy_start = now_ns();
        for (size_t i = 0; i < count; ++i) {
            if (store) memcpy(dest, iov[i].iov_base, iov[i].iov_len);
            else memcpy(iov[i].iov_base, dest, iov[i].iov_len);
            dest += iov[i].iov_len;
        }
        const int64_t copy_end = now_ns();
        lock.lock();
        packed_wait_ns += now_ns() - copy_end;
        (store ? packed_store_ns : packed_restore_ns) += copy_end - copy_start;
        if (store) {
            llama_moe::global_slot_pool::location other;
            if (global_slots->find(layer, expert, other)) global_slots->cancel(loc);
            else global_slots->publish(loc, layer, expert);
        } else {
            global_slots->unpin(loc);
        }
        return true;
    }

    int64_t packed_pressure(long avail_kb, int32_t low_mb, int64_t high_mb, size_t & target, bool synchronized = false) {
        std::lock_guard<std::mutex> lock(packed_mutex);
        if (synchronized) release_graph_pins_locked();
        size_t released = 0;
        if (direct_growth_failed && synchronized) {
            direct_growth_failed = false;
            for (auto it = packed_chunks.begin(); it != packed_chunks.end();) {
                if (!it->second.quarantined) { ++it; continue; }
                const auto buf = it->second.buffer.get();
                const auto procs = lookup_fixedva_procs(buf);
                if (procs.ext_unmap && procs.ext_unmap(buf)) {
                    it = packed_chunks.erase(it);
                    released += packed_chunk_bytes;
                } else {
                    direct_growth_failed = true;
                    ++it;
                }
            }
        }
        if (avail_kb >= high_mb * 1024) target = packed_limit;
        if (avail_kb >= int64_t(low_mb) * 1024) return released;
        const size_t deficit = size_t(int64_t(low_mb) * 1024 - avail_kb) * 1024;
        while (!packed_chunks.empty() && released < deficit) {
            auto it = packed_chunks.end();
            for (auto candidate = packed_chunks.begin(); candidate != packed_chunks.end(); ++candidate) {
                if ((it == packed_chunks.end() || candidate->second.last_use < it->second.last_use) &&
                        global_slots->can_detach(candidate->first)) it = candidate;
            }
            if (it == packed_chunks.end()) break;
            if (it->second.buffer) {
                auto buf = it->second.buffer.get();
                const auto procs = lookup_fixedva_procs(buf);
                if (!procs.ext_unmap || !procs.ext_unmap(buf)) {
                    // Keep the allocation alive and invalidate every cache key
                    // before returning. A partial unmap cannot serve any hits.
                    direct_growth_failed = true;
                    it->second.quarantined = true;
                    global_slots->detach(it->first);
                    moe_log("baseless-direct: quarantined chunk %u after unconfirmed unmap", it->first);
                    continue;
                }
            }
            global_slots->detach(it->first);
            packed_chunks.erase(it);
            released += packed_chunk_bytes;
        }
        if (released) {
            packed_allocation_backoff = 0;
            packed_growth_retry_ns = 0;
        }
        if (released) moe_log("baseless-pool: reclaimed_bytes=%zu remaining_chunks=%zu available_kib=%ld",
                              released, packed_chunks.size(), avail_kb);
        target = packed_chunks.size();
        return released;
    }

    void sample_packed_pressure() {
        const int64_t now = now_ns();
        if (now < packed_next_sample_ns) return;
        packed_next_sample_ns = now + 100000000;
        const long avail = pressure_read_avail_kb();
        if (avail >= 0) packed_pressure(avail, packed_low_mb, packed_high_mb, packed_auto_target);
    }

    int64_t pressure_step(int32_t low_mb, int32_t high_mb, int32_t need_mb, int32_t cooldown_ms) {
        if (low_mb <= 0 || high_mb <= low_mb) {
            return 0;
        }
        const long avail_kb = pressure_read_avail_kb();
        if (avail_kb < 0) {
            return 0;
        }
        if (global_slots) {
            return packed_pressure(avail_kb, low_mb, int64_t(high_mb) + std::max(need_mb, 0), packed_target, true);
        }
        const int64_t now = pressure_now_us();
        if (!suspended_layer_width.empty()) {
            if (paging_quarantined_bytes) return 0;
            const int64_t reserve_kb = std::max<int64_t>((int64_t) high_mb + std::max(0, need_mb),
                    moe_chunk_paging_grow_high_mb()) * 1024;
            if (avail_kb < std::max(reserve_kb, chunk_paging_grow_floor_kb) +
                    (int64_t) ((suspended_base_bytes + 1023) / 1024)) {
                pressure_high_since_us = 0;
                return 0;
            }
            if (!pressure_high_since_us) pressure_high_since_us = now;
            if (now - pressure_high_since_us < (int64_t) std::max(0, cooldown_ms) * 1000) return 0;
            lookahead.drain();
            drain_prefill_workers(true);
            layer_width = suspended_layer_width;
            decode_window = suspended_decode_window;
            prefetch_slots = suspended_prefetch;
            window_max_rows = suspended_rows;
            chunk_paging = true;
            try {
                restore_layer_window_layout();
                build_arenas();
                std::string why;
                if (!bind_decode_tensors(why)) throw std::runtime_error(why);
                init_chunk_paging(true);
                init_chunk_pool(reserve_kb);
            } catch (const std::exception & e) {
                drop_decode_window_locked();
                pager.reset();
                chunk_paging = false;
                pressure_high_since_us = 0;
                moe_log("chunk-paging: bank retained after restore failure: %s", e.what());
                return 0;
            }
            lookahead.enabled = suspended_prefetch > 0;
            lookahead.window_mode = true;
            suspended_layer_width.clear();
            pressure_full_bytes = current_pressure_target();
            pressure_restore_chunks = 0;
            pressure_high_since_us = 0;
            ++window_generation;
            moe_log("chunk-paging: restored from shared bank, mapped=%zu", chunk_paging_mapped_bytes);
            return -(int64_t) chunk_paging_mapped_bytes;
        }
        if (chunk_pool_share_slots && !was_window) return 0;
        if (pressure_full_bytes == 0) pressure_full_bytes = current_pressure_target();
        const long avail_mb = avail_kb / 1024;
        if (!reclaim_experiment.empty()) {
            if (reclaim_finished || avail_mb >= low_mb) return 0;
            if (was_window) release_pf_delta_pool();
            return was_window ? reclaim_growth_pages(4, true) : 0;
        }
        const int64_t cooldown_us = (int64_t) std::max(0, cooldown_ms) * 1000;
        if (global_pressure) {
            // A quarantined backing remains mapped. Do not discard further
            // residents in this context after the backend has refused an unmap.
            if (!was_window || !chunk_pool_ledger.quarantined.empty() ||
                    decode_active.load(std::memory_order_relaxed)) return 0;
            if (avail_mb < low_mb) {
                release_pf_delta_pool();
                pressure_high_since_us = 0;
                const int64_t deficit_kb = (int64_t) low_mb * 1024 - avail_kb;
                size_t reclaimable = 0;
                if (!chunk_pool_groups.empty()) {
                    for (const auto & grp : chunk_pool_groups) {
                        const size_t cb = grp.chunk_bytes > 0 ? grp.chunk_bytes : chunk_paging_chunk_bytes;
                        reclaimable += (size_t) std::max(0, grp.alive - grp.floor) * cb;
                    }
                } else {
                    reclaimable = (size_t) std::max(0, chunk_pool_alive - chunk_pool_floor) * chunk_paging_chunk_bytes;
                }
                if (default_global && shared_bank && !pf_delta_pool_active && deficit_kb > (int64_t) (reclaimable / 1024)) {
                    const size_t mapped = chunk_paging_mapped_bytes;
                    suspended_base_bytes = mapped - chunk_pool_bytes;
                    suspended_layer_width = layer_width;
                    suspended_decode_window = decode_window;
                    suspended_prefetch = prefetch_slots;
                    suspended_rows = window_max_rows;
                    drop_decode_window_locked();
                    lookahead.enabled = false;
                    pager.reset();
                    chunk_paging = false;
                    was_window = false;
                    chunk_paging_mapped_bytes = 0;
                    moe_log("chunk-paging: switched to shared bank, prior mapped=%zu", mapped);
                    return (int64_t) (mapped - std::min(mapped, paging_quarantined_bytes));
                }
                chunk_pool_target = chunk_pool_alive;
                sync_pool_group_targets_to_alive();
                sync_pool_pager_budget();
                if (now < pressure_next_release_us || chunk_pool_alive <= chunk_pool_floor) return 0;
                pressure_next_release_us = now + cooldown_us;
                const auto freed = chunk_pool_ledger.free.empty() ? reclaim_growth_pages(1, false) : trim_chunk_pool_one();
                chunk_pool_target = chunk_pool_alive;
                sync_pool_group_targets_to_alive();
                sync_pool_pager_budget();
                if (freed) ++pressure_restore_chunks;
                return freed;
            }
            if (avail_mb < (int64_t)high_mb + std::max(0, need_mb)) {
                pressure_high_since_us = 0;
                return 0;
            }
            if (chunk_pool_target >= chunk_paging_pool_chunks_eff) return 0;
            if (!pressure_high_since_us) pressure_high_since_us = now;
            if (now - pressure_high_since_us < cooldown_us || now < pressure_next_restore_us) return 0;
            if (!pressure_restore_chunks) {
                // Restore the ordinary demand-growth allowance without mapping
                // spare pages that were never resident before pressure.
                chunk_pool_target = chunk_paging_pool_chunks_eff;
                restore_pool_group_targets_full();
                sync_pool_pager_budget();
                return 0;
            }
            const int32_t grow_gid = select_group_for_target_grow();
            if (grow_gid < 0) return 0;
            ++chunk_pool_target;
            ++chunk_pool_groups[(size_t) grow_gid].target;
            const auto added = restore_chunk_pool_one(((int64_t) high_mb + std::max(0, need_mb)) * 1024, grow_gid);
            if (!added) {
                --chunk_pool_target;
                --chunk_pool_groups[(size_t) grow_gid].target;
            } else {
                --pressure_restore_chunks;
            }
            sync_pool_pager_budget();
            pressure_next_restore_us = now + cooldown_us;
            return -(int64_t)added;
        }
        // paging：window_bytes 是配置全窗口径（不随 chunk 增删变），恢复判据要用电
        // 当前实际映射字节，否则释放后永远看不到"低于满额"。
        const size_t current_bytes = chunk_paging ? chunk_paging_mapped_bytes : window_bytes;
        // 压力接近但还没到 low：若池深度不足，先在余量还在时预扩，保证真正
        // release 时零新分配（否则第一次会退化成分配 small window）。
        const long prelow = low_mb + pool_prelow_mb;
        if (avail_mb >= low_mb && avail_mb < prelow && pool_target_depth > (int32_t) fallback_pool.size() &&
            now >= pressure_next_pregrow_us) {
            const size_t added = grow_pool_to(pool_target_depth);
            if (added > 0) {
                pressure_next_pregrow_us = now + cooldown_us;
                if (moe_resize_profile()) {
                    moe_profile_log("{\"ev\":\"slab-pool-pregrow\",\"bytes_alloc\":%zu,"
                                    "\"pool\":%zu,\"window_bytes\":%zu,\"generation\":%llu}",
                                    added, fallback_pool.size(), window_bytes,
                                    (unsigned long long) window_generation);
                }
                return 0;
            }
        }
        // ── P2 统一水位判定 ────────────────────────────────────────────────
        // chunk paging 开时，**释放与增长共用 chunk_pager::decide()**（纯函数），
        // 而不是这里各写一套阈值。这样：
        //   - 不会"一边释放一边增长"（decide 里释放判定先于增长判定）；
        //   - 外部 low_mb 保留为**覆盖口子**：它只抬高释放下限，不影响增长阈值；
        //   - 内存紧张时即使有 shortage 也不增长（增长同样受 decide 管）。
        // 非 paging 路径完全不变（还是走下面的 low_mb/high_mb）。
        if (chunk_paging && pager) {
            const bool pool_mode = chunk_paging_pool_chunks_eff > 0;
            const int32_t full_budget = chunk_paging_full_budget_chunks > 0
                    ? chunk_paging_full_budget_chunks : pager->budget();
            int32_t shortage_sum = 0;
            for (int32_t pl = 0; pl < pager->n_layers(); ++pl) {
                shortage_sum += pager->pending_shortage(pl);
            }
            llama_moe::chunk_pager::decide_input di;
            di.memavail_kb  = avail_kb;
            di.shortage_sum = shortage_sum;
            di.resident     = pager->resident_chunks();
            di.budget       = pool_mode ? pager->budget() : full_budget;
            di.base_total   = pager->n_layers() * pager->base_chunks();
            di.can_grow     = pager->has_absent_any() && !chunk_paging_alloc_blocked;
            di.override_low_kb = (int64_t) low_mb * 1024;   // 外部覆盖
            di.last_dir     = chunk_paging_last_dir;
            llama_moe::chunk_pager::watermarks wm = chunk_paging_watermarks;
            if (!chunk_paging_watermarks_explicit && !pool_mode) {
                // 未显式配置 SHRINK_LOW_MB / GROW_HIGH_MB 时直接遵从调用方水位，
                // 避免 16 GB 大模型默认 1536/3072 MiB 把正常低余量误判为持续受压。
                wm.shrink_low_kb = (int64_t) low_mb * 1024;
                wm.grow_high_kb  = (int64_t) high_mb * 1024;
                if (chunk_paging_prealloc) {
                    wm.grow_needs_shortage = false;
                }
            }
            if (!wm.valid()) {
                wm = llama_moe::chunk_pager::watermarks{};
            }
            const auto d = llama_moe::chunk_pager::decide(di, wm);
            const int64_t low_eff_kb = std::max(wm.shrink_low_kb, di.override_low_kb);
            // P1：恢复必须同时满足内部增长水位和调用方保留量（high_mb + need_mb），
            // 并给下一个 chunk 留出映射空间；全部用 64 位 KiB 计算。
            const bool restore_watermark_ok = llama_moe::pressure_restore_watermark_ok(
                    avail_kb, wm.grow_high_kb, high_mb, need_mb,
                    (int64_t) ((chunk_paging_chunk_bytes + 1023) / 1024));
            // P1：显式池的物理映射量与 pager 的逻辑常驻量不是一回事。初始池所有
            // growth backing 都在 free 栈上时 resident == base_total，不能因此拒绝
            // trim；反过来 trim 后逻辑预算缩到 base，也不能阻止物理池恢复。
            llama_moe::pool_pressure_action pool_action = llama_moe::pool_pressure_action::hold;
            if (pool_mode) {
                llama_moe::pool_pressure_state ps;
                ps.alive          = chunk_pool_alive;
                ps.target         = chunk_pool_target;
                ps.floor          = chunk_pool_floor;
                ps.free_entries   = chunk_pool_ledger.free.size();
                ps.trim_enabled   = chunk_paging_pool_trim;
                ps.decode_active  = decode_active.load(std::memory_order_relaxed) != 0;
                ps.alloc_blocked  = chunk_paging_alloc_blocked;
                pool_action = llama_moe::decide_pool_pressure(avail_kb < low_eff_kb,
                        restore_watermark_ok, ps);
            }
            // 可观测性：统一判据生效后，实际释放下限 = max(shrink_low, 调用方 low_mb)。
            // 若两者不一致，说明**实际行为与调用方期望不同**（例如调用方传 800 MB
            // 但 SHRINK_LOW_MB 是 1536 → 会在 1536 就释放，比调用方想的更早）。
            // 这行只做解释，不改逻辑；每次 pressure_step 最多打一次，避免刷屏。
            {
                if (!chunk_paging_low_override_logged && low_eff_kb != di.override_low_kb) {
                    chunk_paging_low_override_logged = true;
                    moe_log("chunk-paging: release threshold uses max(SHRINK_LOW_MB=%lld, "
                            "caller low_mb=%lld) = %lld MB; caller asked for %d MB but the "
                            "unified watermark is stricter (set LLAMA_MOE_CHUNK_SHRINK_LOW_MB=%d "
                            "to match the caller)",
                            (long long) (wm.shrink_low_kb / 1024),
                            (long long) (di.override_low_kb / 1024), (long long) (low_eff_kb / 1024),
                            (int) low_mb, (int) low_mb);
                }
            }
            if (chunk_paging_trace && d.v != llama_moe::chunk_pager::verdict::hold) {
                moe_profile_log("{\"ev\":\"chunk-paging-watermark\",\"decision\":\"%s\","
                        "\"memavail_kb\":%lld,\"shortage\":%d,\"resident\":%d,\"budget\":%d,"
                        "\"base_total\":%d,\"grow_high_kb\":%lld,\"shrink_low_kb\":%lld,"
                        "\"override_low_kb\":%lld}",
                        d.name(), (long long) avail_kb, (int) shortage_sum, (int) di.resident,
                        (int) di.budget, (int) di.base_total, (long long) wm.grow_high_kb,
                        (long long) wm.shrink_low_kb, (long long) di.override_low_kb);
            }
            chunk_paging_last_dir = d.dir;
            // 释放与恢复各自按自己的截止时间放行（llama_moe::pressure_time_gate）：
            // 旧代码用 release 时钟放行释放、成功后却只推 restore 时钟 → 连续
            // 低水位回调会在同一 cooldown 内反复释放；增长分支读的又是 release
            // 时钟 → 刚收缩完就能绕过刚设置的恢复等待期。hold / 冷却中直接返回。
            bool want_release = d.v == llama_moe::chunk_pager::verdict::free_one;
            bool want_restore = d.v == llama_moe::chunk_pager::verdict::grow_one &&
                    current_bytes < pressure_full_bytes && restore_watermark_ok;
            if (pool_mode) {
                // 物理池动作优先：free 栈还有空闲 backing 时只 trim，不需要解除
                // 逻辑绑定；只有 free 栈耗尽才让 pager 选一个可回收的常驻 chunk。
                if (pool_action == llama_moe::pool_pressure_action::trim_one) {
                    want_release = true;
                    want_restore = false;
                } else if (pool_action == llama_moe::pool_pressure_action::restore_one) {
                    want_release = false;
                    want_restore = true;
                } else if (pool_action == llama_moe::pool_pressure_action::unbind_logical) {
                    want_release = d.v == llama_moe::chunk_pager::verdict::free_one;
                    want_restore = false;
                } else {
                    want_release = false;
                    want_restore = false;
                }
            }
            llama_moe::pressure_gate_state gate_state;
            gate_state.next_release_us = pressure_next_release_us;
            gate_state.next_restore_us = pressure_next_restore_us;
            const auto gate = llama_moe::pressure_time_gate(now, gate_state,
                    want_release, want_restore);
            if (gate == llama_moe::pressure_gate::release) {
                pressure_high_since_us = 0;
                size_t freed = 0;
                if (pool_mode) {
                    if (pool_action == llama_moe::pool_pressure_action::trim_one) {
                        // target 保持不变：压力回落后 restore 分支要把这些 backing
                        // 重新映射回来。trim_chunk_pool_one 自己会 sync 逻辑预算。
                        freed = trim_chunk_pool_one();
                    } else {
                        if (!chunk_paging_pool_dormant) {
                            (void) chunk_paging_free_next();
                        }
                        freed = trim_chunk_pool_one();
                    }
                } else {
                    const int64_t t_rel = now_ns();
                    const size_t deficit_bytes = low_eff_kb > avail_kb
                            ? (size_t) (low_eff_kb - avail_kb) * 1024 : 0;
                    int32_t n_freed = 0;
                    for (;;) {
                        const size_t one = chunk_paging_free_next();
                        if (one == 0) break;
                        freed += one;
                        ++n_freed;
                        if (deficit_bytes == 0 || freed >= deficit_bytes) break;
                    }
                    if (n_freed > 0) {
                        // 收紧 pager 预算到当前常驻数，避免随后解码 tick 立刻抢回已释放内存。
                        pager->set_budget(pager->resident_chunks());
                        const double rel_ms = (now_ns() - t_rel) / 1e6;
                        moe_log("chunk-paging: pressure-shrink %d chunk(s), %.2f MiB freed in %.1f ms (%.2f ms/chunk), resident=%d/%d",
                                (int) n_freed, freed / 1024.0 / 1024.0, rel_ms, rel_ms / n_freed,
                                (int) pager->resident_chunks(), (int) full_budget);
                    }
                }
                if (freed > 0) {
                    // 成功收缩：下一次释放要等 cooldown；恢复从"现在"起算等待期，
                    // 不允许紧接着的增长绕过去。
                    llama_moe::pressure_note_release(gate_state, now, cooldown_us);
                    llama_moe::pressure_note_restore(gate_state, now, cooldown_us);
                    pressure_next_release_us = gate_state.next_release_us;
                    pressure_next_restore_us = gate_state.next_restore_us;
                    if (moe_resize_profile()) {
                        moe_profile_log("{\"ev\":\"chunk-paging-shrink\",\"reason\":\"shrink_lowmem\","
                                "\"memavail_kb\":%lld,\"freed\":%zu,\"resident\":%d}",
                                (long long) avail_kb, freed, (int) pager->resident_chunks());
                    }
                    return (int64_t) freed;
                }
                // 没有可释放的 chunk：释放尝试也算一次映射决策，按 cooldown 节流，
                // 避免每个回调都去扫一遍页表；不动 restore 时钟。
                llama_moe::pressure_note_release(gate_state, now, cooldown_us);
                pressure_next_release_us = gate_state.next_release_us;
                return 0;
            }
            if (gate == llama_moe::pressure_gate::hold) {
                // 判据要求变更但仍在冷却：本轮**不做任何映射变更**（既不释放也不
                // 增长）。只保留函数尾部的空闲池 trim（不动 chunk 常驻数）。
                pressure_high_since_us = 0;
            }
            if (gate == llama_moe::pressure_gate::restore) {
                // 恢复一个 chunk：只认 restore 时钟（上面的 gate 已校验）。
                const size_t target = restore_step_mb > 0 ? ((size_t) restore_step_mb << 20) : 0;
                size_t alloc = 0;
                if (pool_mode) {
                    // restore_watermark_ok 已同时核对内部水位和调用方 high+need；
                    // 池恢复不再经过 pager 预算（trim 后预算可能已缩到 base）。
                    alloc = restore_chunk_pool_one(
                            ((int64_t) high_mb + std::max(0, need_mb)) * 1024);
                } else {
                    const int64_t t_grow = now_ns();
                    const int64_t floor_kb = std::max(wm.grow_high_kb,
                            ((int64_t) high_mb + std::max(0, need_mb)) * 1024);
                    const int64_t chunk_kb = (int64_t) ((chunk_paging_chunk_bytes + 1023) / 1024);
                    const int32_t prev_budget = pager->budget();
                    pager->set_budget(full_budget);
                    int32_t n_alloc = 0;
                    for (;;) {
                        if (n_alloc > 0) {
                            if (target > 0 && alloc >= target) break;
                            const long cur_avail = pressure_read_avail_kb();
                            if (cur_avail < 0 || cur_avail - chunk_kb < floor_kb) break;
                        }
                        const size_t one = chunk_paging_alloc_next();
                        if (one == 0) break;
                        alloc += one;
                        ++n_alloc;
                    }
                    if (n_alloc > 0) {
                        if (pager->resident_chunks() < full_budget) {
                            pager->set_budget(pager->resident_chunks());
                        }
                        const double grow_ms = (now_ns() - t_grow) / 1e6;
                        moe_log("chunk-paging: pressure-grow %d chunk(s), %.2f MiB allocated in %.1f ms (%.2f ms/chunk), resident=%d/%d",
                                (int) n_alloc, alloc / 1024.0 / 1024.0, grow_ms, grow_ms / n_alloc,
                                (int) pager->resident_chunks(), (int) full_budget);
                    } else {
                        pager->set_budget(prev_budget);
                    }
                }
                if (alloc > 0) {
                    pressure_high_since_us = 0;
                    const int64_t gap_us = (target > 0 ? (int64_t) restore_gap_ms : (int64_t) cooldown_ms) * 1000;
                    // 刚恢复完：既不允许立刻再恢复，也不允许下一次低水位回调在
                    // restore_gap 内把刚恢复的 chunk 又释放掉（旧实现会丢掉
                    // next_release_us 的保护，导致反复 alloc/free）。
                    llama_moe::pressure_note_restore(gate_state, now, gap_us);
                    llama_moe::pressure_note_release(gate_state, now, gap_us);
                    pressure_next_restore_us = gate_state.next_restore_us;
                    pressure_next_release_us = gate_state.next_release_us;
                    if (moe_resize_profile()) {
                        moe_profile_log("{\"ev\":\"chunk-paging-grow\",\"reason\":\"%s\","
                                "\"memavail_kb\":%lld,\"alloc\":%zu,\"resident\":%d}",
                                d.name(), (long long) avail_kb, alloc,
                                (int) pager->resident_chunks());
                    }
                    return -(int64_t) alloc;
                }
                return 0;
            }
            // d.v == hold：不改变 chunk 常驻数，继续走到池预扩/trim（只动空闲池）。
            if (current_bytes >= pressure_full_bytes) {
                return 0;
            }
        } else {
            // 非 paging 路径：统一走 llama_moe::decide_non_paging_pressure +
            // note_non_paging_{release,restore}_result，保持与 paging 同源的双向冷却语义。
            llama_moe::non_paging_pressure_input in;
            in.now_us           = now;
            in.avail_mb         = avail_mb;
            in.low_mb           = low_mb;
            in.high_mb          = high_mb;
            in.need_mb          = need_mb;
            in.restore_delay_ms = restore_delay_ms;
            in.restore_step_mb  = restore_step_mb;
            in.current_bytes    = current_bytes;
            in.full_bytes       = pressure_full_bytes;

            llama_moe::non_paging_pressure_state pst;
            pst.gate.next_release_us = pressure_next_release_us;
            pst.gate.next_restore_us = pressure_next_restore_us;
            pst.high_since_us        = pressure_high_since_us;

            const auto dec = llama_moe::decide_non_paging_pressure(in, pst);
            pressure_high_since_us = pst.high_since_us;
            if (dec.action == llama_moe::non_paging_action::release) {
                const size_t freed = !k8_reclaim_layers.empty()
                        ? k8_release_one() : release_window_slabs(dec.target_bytes);
                llama_moe::note_non_paging_release_result(pst, now, cooldown_us, freed);
                pressure_next_release_us = pst.gate.next_release_us;
                pressure_next_restore_us = pst.gate.next_restore_us;
                if (freed > 0) {
                    return (int64_t) freed;
                }
            } else if (dec.action == llama_moe::non_paging_action::restore) {
                const size_t alloc = !k8_reclaim_layers.empty()
                        ? k8_restore_one() : restore_window_slabs(dec.target_bytes);
                if (alloc > 0) {
                    llama_moe::note_non_paging_restore_result(
                            pst, now, dec.target_bytes, restore_gap_ms, cooldown_ms, alloc);
                    pressure_high_since_us   = pst.high_since_us;
                    pressure_next_restore_us = pst.gate.next_restore_us;
                    pressure_next_release_us = pst.gate.next_release_us;
                    return -(int64_t) alloc;
                }
            }
            // hold（冷却中/迟滞等待）：不动映射，继续走到下面的池 trim（只动空闲池）。
        }  // !(chunk_paging && pager)：分页 hold 不再落入旧的非分页压力控制器
        // 压力回落且无 active fallback：把预扩出来的多余池缓存缩回基线深度，
        // 降低下次无压时的常驻内存；下次接近压力仍可再 pre-grow。
        // 池缓存是未被任何层引用的空闲窗口，压力回落后即使窗口还没全部恢复也可以 trim。
        if (llama_moe::should_trim_idle_fallback_pool(
                pool_base_depth, fallback_pool.size(), avail_mb, low_mb,
                pool_trim_mb, now, pressure_next_trim_us)) {
            size_t trimmed = 0;
            while ((int32_t) fallback_pool.size() > pool_base_depth) {
                trimmed += fallback_pool.back()->bytes;
                fallback_pool.pop_back();
            }
            if (trimmed > 0) {
                recompute_window_bytes();
                pressure_next_trim_us = now + cooldown_us;
                if (moe_resize_profile()) {
                    moe_profile_log("{\"ev\":\"slab-pool-trim\",\"bytes_freed\":%zu,"
                                    "\"pool\":%zu,\"window_bytes\":%zu,\"generation\":%llu}",
                                    trimmed, fallback_pool.size(), window_bytes,
                                    (unsigned long long) window_generation);
                }
                return 0;
            }
        }
        return 0;
    }

    /// P2（粗粒度 slab）：整组释放，只 free 不分配；至少保留一组以维持 window_mode。
    /// **实验性、默认关闭**：释放后的层没有有效 decode 路径（bank 张量不是按 expert id
    /// 直接索引的），见 exps/.../p2-feasibility.md；正确实现需要层内 slab（P2 正式版）。
    size_t release_window_slabs(size_t target_bytes) {
        if (chunk_pool_share_slots && !was_window) return 0;
        if (chunk_paging) {
            if (decode_active.load(std::memory_order_relaxed) != 0) {
                return 0;
            }
            release_pf_delta_pool();
            size_t released = 0;
            for (;;) {
                size_t one = 0;
                if (chunk_paging_pool_chunks_eff > 0) {
                    // 池模式：unassign 不还内存；公共 release 也只报物理 trim 字节。
                    // dormant 模式不 unassign，只回收 free-list 空闲项。
                    if (!chunk_paging_pool_dormant) {
                        (void) chunk_paging_free_next();
                    }
                    one = trim_chunk_pool_one();
                } else {
                    one = chunk_paging_free_next();
                }
                if (one == 0) break;
                released += one;
                if (target_bytes == 0 || released >= target_bytes) break;
            }
            return released;
        }
        if (!k8_reclaim_layers.empty()) return k8_release_one();
        if (has_k8_split()) return 0;
        if (!slab_experiment_enabled()) {
            return 0;
        }
        if (fallback_width_env() > 0) {
            return release_with_fallback(target_bytes);
        }
        if (!dynamic_window || decode_window <= 0) {
            return 0;
        }
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        std::vector<int32_t> cand;
        for (int32_t g = 0; g < (int32_t) window_arenas.size(); ++g) {
            if (window_arenas[(size_t) g]) {
                cand.push_back(g);
            }
        }
        if (cand.size() <= 1) {
            return 0;
        }
        auto occ_of = [&](int32_t g) {
            int32_t n = 0;
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!layers[il].enabled) {
                    continue;
                }
                for (int32_t slot : layers[il].expert_to_slot) {
                    if (slot != kSlotFree) {
                        ++n;
                    }
                }
            }
            return n;
        };
        std::stable_sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
            const int32_t oa = occ_of(a), ob = occ_of(b);
            if (oa != ob) {
                return oa < ob;      // 先释放最冷的组
            }
            return a > b;            // 同冷度优先释放后面的组
        });
        size_t released = 0;
        int32_t n_groups = 0;
        for (int32_t g : cand) {
            if (target_bytes == 0) {
                if (n_groups >= 1) {
                    break;           // target=0 = 只释放一个回收单位（组）
                }
            } else if (released >= target_bytes) {
                break;
            }
            if ((size_t) n_groups + 1 >= cand.size()) {
                break;               // 至少留一组
            }
            // task-44：fixed 组必须在 free arena 之前撤销 DSP 固定 VA 映射
            // （保留 reservation），否则 restore 用新 fd remap 同一 VA 会
            // fastrpc_mmap err 0x1a。unmap 失败时保留该组（不释放），避免
            // stale mapping；下一个安全点重试。
            if (!fixedva_unmap_group(g)) {
                moe_log("fixedva/release: group=%d unmap failed; keeping arena (no release)", (int) g);
                continue;
            }
            // task-48：非 fixed extended 组也显式 unmap（旧 backend 时 no-op）。
            extended_unmap_group(g);
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!layers[il].enabled) {
                    continue;
                }
                drop_layer_state_locked(il);
                clear_layer_dec_pointers(il);
                layer_width[il] = 0;
                layers[il].window_width = 0;
                layers[il].window_start = 0;
                layer_arena[il] = -1;
                layers[il].slab_released = true;
                if (il < layer_generation.size()) {
                    ++layer_generation[il];
                }
            }
            // R1 严格顺序：lookahead.drain() 已在上方完成 → 不再有 load/prefetch；
            // 这些层已标 slab_released + dec 指针清空 + width=0（loads 跳过）后才做
            // 物理 unmap/free；free 失败不可回滚，必须保持 slab_released 并走 bank/
            // 错误路径，绝不把任何 slot 重新绑到已释放的 backing。
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (layers[il].enabled && !layers[il].slab_released) {
                    moe_log("fixedva/R1: group=%d layer=%zu released without slab_released marker",
                            (int) g, il);
                }
            }
            if (fixedva_res.count(g)) {
                moe_log("fixedva[release]: group=%d va=0x%llx reservation kept (arena freed; restore remaps same VA)",
                        (int) g, (unsigned long long) fixedva_res[g].va);
            }
            released += window_arenas[(size_t) g]->bytes;
            window_arenas[(size_t) g].reset();
            ++n_groups;
        }
        if (n_groups == 0) {
            return 0;
        }
        recompute_window_bytes();
        ++window_generation;
        compute_window_max_rows();
        resolve_live_union_rows();   // 释放/恢复不改物理宽度：live-union 行数需按当前容量重算
        lookahead.window_mode = prefetch_slots > 0;
        moe_log("decode-cache: slab-release %d group(s), %.2f MiB freed, window %.2f MiB left, generation %llu",
                (int) n_groups, released / 1024.0 / 1024.0, window_bytes / 1024.0 / 1024.0,
                (unsigned long long) window_generation);
        if (moe_resize_profile()) {
            moe_profile_log("{\"ev\":\"slab-release\",\"groups\":%d,\"bytes_freed\":%zu,"
                            "\"window_bytes\":%zu,\"arena_buft\":\"%s\",\"generation\":%llu}",
                            (int) n_groups, released, window_bytes, first_arena_buft_name(),
                            (unsigned long long) window_generation);
        }
        return released;
    }

    /// P2（粗粒度 slab）：只创建缺失组；已有组原样保留（缓存/映射不动）。
    size_t restore_window_slabs(size_t target_bytes) {
        if (chunk_pool_share_slots && !was_window) return 0;
        if (chunk_paging) {
            if (decode_active.load(std::memory_order_relaxed) != 0) {
                return 0;
            }
            size_t allocated = 0;
            for (;;) {
                size_t one = 0;
                if (chunk_paging_pool_chunks_eff > 0) {
                    // 池模式：恢复的物理内存 = 重新 map 的池 chunk 字节。
                    one = restore_chunk_pool_one();
                } else {
                    one = chunk_paging_alloc_next();
                }
                if (one == 0) break;
                allocated += one;
                if (target_bytes == 0 || allocated >= target_bytes) break;
            }
            return allocated;
        }
        if (!k8_reclaim_layers.empty()) return k8_restore_one();
        if (has_k8_split()) return 0;
        if (!slab_experiment_enabled()) {
            return 0;
        }
        if (fallback_width_env() > 0) {
            return restore_from_fallback(target_bytes);
        }
        if (!dynamic_window || decode_window <= 0) {
            return 0;
        }
        lookahead.drain();
        drain_prefill_workers(true);
        release_pf_delta_pool();
        std::vector<char> missing(layers.size(), 0);
        bool any = false;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].enabled && layer_width[il] <= 0) {
                missing[il] = 1;
                any = true;
            }
        }
        if (!any) {
            return 0;
        }
        const int32_t target = decode_window + prefetch_slots;
        std::vector<int32_t> neww = layer_width;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (missing[il]) {
                neww[il] = target;
            }
        }
        std::set<int32_t> groups;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (missing[il]) {
                groups.insert((int32_t) (il / (size_t) std::max(1, (int) ownership_group)));
            }
        }
        std::map<int32_t, std::unique_ptr<moe_window_arena>> created;
        size_t allocated = 0;
        try {
            for (int32_t g : groups) {
                if (target_bytes > 0 && allocated >= target_bytes) {
                    break;
                }
                if ((size_t) g < window_arenas.size() && window_arenas[(size_t) g]) {
                    continue;
                }
                bool any_w = false;
                for (size_t il = group_begin(g); il < group_end(g); ++il) {
                    if (layers[il].enabled && neww[il] > 0) { any_w = true; break; }
                }
                if (!any_w) {
                    continue;
                }
                created[g] = moe_window_arena::create(model, neww, prefetch_slots,
                        group_begin(g), group_end(g), false, /*is_resize=*/true);
                if (!created[g]) {
                    throw std::runtime_error("empty restore arena");
                }
                // R2：restore 前该组所有层必须已经处于 slab_released（backing 已释放、
                // 没有 slot 仍绑定旧 backing）；否则不允许静默覆盖绑定，直接失败。
                for (size_t il = group_begin(g); il < group_end(g); ++il) {
                    if (layers[il].enabled && missing[il] && !layers[il].slab_released) {
                        moe_log("fixedva/R2: restore group=%d layer=%zu while slab not released", (int) g, il);
                        throw std::runtime_error("restore requires released backing");
                    }
                }
                // B fixed-VA：先固定 VA，再在下面 publish_dec_pointers() 之前完成；
                // 任何失败都留在 bank-only（created 释放），绝不把 slot 绑到未发布的arena。
                fixedva_apply_group(*created[g], g, "restore");
                allocated += created[g]->bytes;
            }
        } catch (const std::exception & e) {
            moe_log("decode-cache: slab-restore allocation failed: %s; staying bank-only for missing groups",
                    e.what());
            return 0;
        }
        if (created.empty()) {
            return 0;
        }
        std::vector<char> restored(layers.size(), 0);
        for (auto & kv : created) {
            kv.second->publish_dec_pointers(model);
            const int32_t g = kv.first;
            if ((size_t) g >= window_arenas.size()) {
                window_arenas.resize((size_t) n_arena_groups);
            }
            window_arenas[(size_t) g] = std::move(kv.second);
            for (size_t il = group_begin(g); il < group_end(g); ++il) {
                if (!layers[il].enabled || !missing[il]) {
                    continue;
                }
                layer_width[il] = target;
                layers[il].window_width = target;
                layers[il].window_start = 0;
                layer_arena[il] = g;
                layers[il].slab_released = false;
                restored[il] = 1;
                if (il < layer_generation.size()) {
                    ++layer_generation[il];
                }
            }
        }
        // 恢复前把这些层的 slot/映射/pending 清干净（释放期间预读可能遗留 pending，
        // 旧实现不清理会把 88 个槽占满，导致 restore 后第一次 window claim 失败）。
        for (size_t il = 0; il < layers.size(); ++il) {
            if (!layers[il].enabled || !restored[il]) {
                continue;
            }
            std::lock_guard<std::mutex> lk(layers[il].mutex);
            layers[il].slot_to_expert.assign((size_t) std::max(n_slots, target), kSlotFree);
            layers[il].slot_age.assign((size_t) std::max(n_slots, target), 0);
            layers[il].expert_to_slot.assign(n_expert, kSlotFree);
            layers[il].protected_experts.assign(n_expert, 0);
            layers[il].requests.clear();
        }
        std::string fail;
        if (!bind_decode_tensors(fail, &restored)) {
            moe_log("decode-cache: slab-restore bind failed: %s; dropping window to bank-only", fail.c_str());
            drop_decode_window_locked();
            return 0;
        }
        try {
            init_slot_managers(&restored);
        } catch (const std::exception & e) {
            moe_log("decode-cache: slab-restore manager failed: %s; dropping window to bank-only", e.what());
            drop_decode_window_locked();
            return 0;
        }
        recompute_window_bytes();
        ++window_generation;
        compute_window_max_rows();
        resolve_live_union_rows();   // 释放/恢复不改物理宽度：live-union 行数需按当前容量重算
        lookahead.window_mode = prefetch_slots > 0;
        moe_log("decode-cache: slab-restore %d group(s), %.2f MiB allocated, window %.2f MiB, generation %llu",
                (int) created.size(), allocated / 1024.0 / 1024.0, window_bytes / 1024.0 / 1024.0,
                (unsigned long long) window_generation);
        if (moe_resize_profile()) {
            moe_profile_log("{\"ev\":\"slab-restore\",\"groups\":%d,\"bytes_alloc\":%zu,"
                            "\"window_bytes\":%zu,\"arena_buft\":\"%s\",\"generation\":%llu}",
                            (int) created.size(), allocated, window_bytes, first_arena_buft_name(),
                            (unsigned long long) window_generation);
        }
        return allocated;
    }

    /// Uniform convenience wrapper.
    bool resize_decode_window(int32_t new_width) {
        std::vector<int32_t> widths(layers.size(), new_width);
        return resize_decode_window_layers(widths);
    }

    /// P1b：构造 slot_manager（含 pin/最坏选中预算校验），供 resize 预创建。
    std::unique_ptr<llama_moe::slot_manager> make_slot_manager(size_t il, int32_t window_width,
            int32_t prefetch, int32_t rows, std::string & why) const {
        const auto & st = layers[il];
        const int32_t persistent = (int32_t) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
        const int32_t cache = window_width - prefetch;
        const int32_t worst_selected = std::min(n_expert - persistent,
                rows * (int32_t) model.hparams.n_expert_used);
        // live-union 例外（与 init_slot_managers 的闸门一致）：批宽已按「最坏并集 +
        // pins <= 物理宽度」夹过，且运行期会先淘汰 LRU、再让预读让位，所以 demand
        // 合法地可以使用预读暂存区那 K 格 —— 闸门用 demand_capacity 而不是 cache。
        // During staging st.window_width is still the OLD width; evaluate the
        // staged width. Unified LRU uses the whole window (c+K), split uses c.
        const int32_t cap = live_union_active && prefetch_unified ? window_width : cache;
        if (persistent + worst_selected > cap) {
            why = format("slot-manager: permanent pin budget %d plus worst selected %d exceeds %s %d",
                         persistent, worst_selected,
                         live_union_active && prefetch_unified ? "live-union capacity" : "cache", cap);
            return nullptr;
        }
        std::unique_ptr<llama_moe::slot_manager> m(new llama_moe::slot_manager(
                const_cast<std::mutex &>(st.mutex), n_expert, window_width, cache,
                prefetch_unified, prefetch, pf_probation));
        for (int32_t e = 0; e < n_expert; ++e) {
            m->set_persistent(e, st.pinned_experts[(size_t) e] != 0);
        }
        return m;
    }

    void init_slot_managers(const std::vector<char> * only = nullptr) {
        pf_probation = pf_probation_enabled();
        if (pf_probation && (!slot_manager_enabled() || decode_window <= 0 || matmul_split > 0 || first_moe_layer < 0)) {
            throw std::runtime_error("LLAMA_MOE_PF_PROBATION requires LLAMA_MOE_EXPERT_READY=1, decode window and matmul_split=0");
        }
        if (!slot_manager_enabled() || decode_window <= 0 || matmul_split > 0) return;
        for (size_t il = 0; il < layers.size(); ++il) {
            auto & st = layers[il];
            if (!st.enabled) continue;
            if (only && !(*only)[il]) continue;
            if (st.window_start != 0) throw std::runtime_error("managed MoE requires layer-local window indices");
            const int32_t persistent = (int32_t) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
            const int32_t cache = st.window_width - prefetch_slots;
            const int32_t worst_selected = std::min(n_expert - persistent,
                window_max_rows * (int32_t) model.hparams.n_expert_used);
            // Keep the existing K writer reserve even for a unified window.
            // Strict permanent pins cannot consume the demand safety margin.
            //
            // **live-union 例外**：它已经把批宽夹到「最坏并集 + pins <= 物理宽度」，
            // 并且在运行期会先淘汰 LRU、再让预读让位；此时 demand 合法地可以使用
            // 预读暂存区那 K 格（统一 LRU），所以闸门要用 demand_capacity 而不是 c。
            // 闸门本身保留 —— 它防的是 pin 预算把 demand 挤死（那是真会抛的）。
            const int32_t cap = live_union_active && prefetch_unified ? demand_capacity(st) : cache;
            if (persistent + worst_selected > cap) {
                throw std::runtime_error(format("slot-manager: permanent pin budget %d plus worst selected %d exceeds %s %d; reduce prewarm pins",
                    persistent, worst_selected, live_union_active && prefetch_unified ? "live-union capacity" : "cache", cap));
            }
            static const auto evict = evict_policy_from_env();
            static const auto evict_layers = evict_layers_from_env();
            static bool evict_logged = false;
            if (!evict_logged) {
                evict_logged = true;
                auto name = [](std::pair<llama_moe::slot_manager::evict_policy, uint32_t> p) {
                    return p.first == llama_moe::slot_manager::evict_policy::lfu
                        ? (p.second ? format("lfu<%u>", p.second) : std::string("lfu")) : std::string("lru");
                };
                std::string layers_dist;
                if (!evict_layers.empty()) {
                    size_t n_lfu = 0;
                    for (const auto & kv : evict_layers) if (kv.second.first == llama_moe::slot_manager::evict_policy::lfu) ++n_lfu;
                    layers_dist = format("，按层覆盖 %zu 层（其中 %zu 层 lfu）", evict_layers.size(), n_lfu);
                }
                moe_log("evict-policy: 全局 %s%s", name(evict).c_str(), layers_dist.c_str());
            }
            const size_t layer_ix = (size_t) (&st - layers.data());
            const auto override_it = evict_layers.find((int32_t) layer_ix);
            const auto evict_here = override_it != evict_layers.end() ? override_it->second : evict;
            st.manager.reset(new llama_moe::slot_manager(st.mutex, n_expert, st.window_width,
                st.window_width - prefetch_slots, prefetch_unified, prefetch_slots, pf_probation,
                evict_here.first, evict_here.second));
            st.requests.resize((size_t) n_expert);
            for (int32_t e = 0; e < n_expert; ++e) st.manager->set_persistent(e, st.pinned_experts[(size_t) e] != 0);
            if (chunk_paging && pager && chunk_paging_pl(il) >= 0 && st.k8_group_width > 0) {
                const int32_t per = st.k8_group_width;
                const int32_t win = st.window_width > 0 ? st.window_width : pager->slots_per_layer();
                for (int32_t g = 0; g < pager->chunks_per_layer(); ++g) {
                    if (st.k8_missing & (1u << g)) {
                        st.manager->set_slot_backed_range(g * per, std::min<int32_t>(win, (g + 1) * per), false);
                    }
                }
            }
        }
        lookahead.layer_mutex_fn = [this](int layer) -> std::mutex * {
            return &layers[(size_t) layer].mutex;
        };
        lookahead.enqueue_unlocked_fn = [this](int layer, int expert, uint64_t epoch, uint64_t job, int rows) {
            auto & st = layers[(size_t) layer];
            // P2 slab：被释放层没有 manager（bank 回退），预读不能入队。
            // 调用方已持有 st.mutex（见 lookahead.enqueue_fn 与 lookahead worker）。
            if (!st.manager) {
                return llama_moe::slot_manager::result{};
            }
            const auto r = st.manager->enqueue(expert, {epoch, job});
            const auto context = handoff_request({job, epoch, layer, rows, "prefetch", 0, "window"}, r.request);
            handoff_trace.emit(r.action == llama_moe::slot_manager::outcome::created ? "REQUEST_ENQUEUED" :
                               r.action == llama_moe::slot_manager::outcome::coalesced ? "ENQUEUE_COALESCE" : "ENQUEUE_SELECTED_SKIP",
                               context, expert, r.request.slot, (int32_t) r.action);
            if (r.action == llama_moe::slot_manager::outcome::coalesced) ++manager_coalesced;
            return r;
        };
        lookahead.enqueue_fn = [this](int layer, int expert, uint64_t epoch, uint64_t job, int rows) {
            auto & st = layers[(size_t) layer];
            std::lock_guard<std::mutex> lock(st.mutex);
            return lookahead.enqueue_unlocked_fn(layer, expert, epoch, job, rows);
        };
        lookahead.cancel_fn = [this](int layer, llama_moe::slot_manager::ticket request) {
            auto & st = layers[(size_t) layer];
            std::lock_guard<std::mutex> lock(st.mutex);
            if (!st.manager) {
                return false;
            }
            const bool cancelled = st.manager->cancel_queued(request);
            if (cancelled) handoff_trace.emit("REQUEST_CANCELLED",
                handoff_request({0, 0, layer, 0, "control", 0, "window"}, request), request.expert, request.slot);
            return cancelled;
        };
    }

    struct io_trace_payload {
        moe_handoff_context context;
        int32_t slot = -1, needed_count = 0;
    };

    static void observe_io_admission(void * data, const llama_moe::io_admission::observation & event) noexcept {
        auto & owner = *static_cast<impl *>(data);
        const auto & payload = *static_cast<const io_trace_payload *>(event.payload);
        auto context = payload.context;
        if (event.request.expert >= 0) {
            context.layer = event.request.layer; context.binding = event.request.binding; context.generation = event.request.generation;
        }
        using action = llama_moe::io_admission::action;
        const char * name = event.event == action::wait ? "IO_ADMIT_WAIT" : event.event == action::grant ? "IO_ADMIT_GRANT" :
            event.event == action::release ? "IO_ADMIT_RELEASE" : event.event == action::cancel ? "IO_ADMIT_CANCEL" :
            event.event == action::boost ? "IO_ADMIT_BOOST" : event.event == action::needed_begin ? "IO_NEEDED_SCOPE_BEGIN" : "IO_NEEDED_SCOPE_END";
        moe_handoff_detail detail;
        detail.admit_seq = event.sequence;
        detail.admit_class = event.category == llama_moe::io_admission::priority::background ? "background" :
            event.category == llama_moe::io_admission::priority::needed_prefetch ? "needed_prefetch" : "demand";
        detail.admit_active = event.active; detail.admit_waiters = event.waiting; detail.admit_capacity = event.capacity;
        owner.handoff_trace.emit(name, context, event.request.expert, payload.slot, payload.needed_count, 0, {}, detail);
    }

    void init_io_admission() {
        const uint32_t limit = expert_io_budget();
        if (!limit) return;
        if (!managers_active() || matmul_split > 0) {
            throw std::runtime_error("LLAMA_MOE_EXPERT_IO_BUDGET requires LLAMA_MOE_EXPERT_READY=1, decode window and matmul_split=0");
        }
        io_needed_snapshot.resize((size_t) n_expert);
        io_budget.reset(new llama_moe::io_admission(limit, (size_t) n_expert,
            handoff_trace.enabled() ? observe_io_admission : nullptr, this));
        moe_log("io-budget: enabled=1 limit=%u scope=ready-window", limit);
    }

    void init_h1_front() {
        h1_front = h1_front_enabled();
        if (!h1_front) return;
        if (!managers_active() || matmul_split > 0 || !lookahead.enabled || !lookahead.window_mode || lookahead.read_n <= 0 || io_budget) {
            throw std::runtime_error("LLAMA_MOE_PREFETCH_H1_FRONT requires Ready window, split=0, active prefetch/read>0 and IO budget=0");
        }
        moe_log("h1-front: enabled=1 first_moe_layer=%d (adds H1 only when actual horizon>1)", first_moe_layer);
    }

    void init_prefetch_refresh() {
        if (!lookahead.refresh) return;
        // 判据在 llama-moe-config.h（纯函数）：每个前置条件一位，逐条 host 单测。
        const unsigned missing = llama_moe::config::prefetch_refresh_missing({
            managers_active(), lookahead.window_mode, matmul_split > 0, lookahead.enabled,
            lookahead.read_n, moe_lookahead_horizon(), io_budget != nullptr, h1_front });
        if (missing) {
            throw std::runtime_error(format(
                "LLAMA_MOE_PREFETCH_REFRESH requires Ready window, split=0, horizon>1, prefetch/read>0 and IO budget/H1 front=0 (missing: %s)",
                llama_moe::config::refresh_missing_text(missing).c_str()));
        }
        moe_log("prefetch-refresh: enabled=1 reserve=%d read=%d deadline=epoch-layer", std::min(2, lookahead.read_n), lookahead.read_n);
    }

    /// `data_ready` 只给合并读用：数据已经由一次 preadv 写进 request.slot，这里只补
    /// slot_manager 的读计数/预算记账，不再读盘。
    int64_t read_managed_expert(layer_state & state, llama_moe::slot_manager::ticket request,
                               llama_moe::io_admission::origin origin, bool retry = false,
                               bool data_ready = false,
                               llama_moe_io_span_timing * io_out = nullptr) {
        // Policy uses explicit immutable owner/key values even when tracing is
        // disabled. The trace payload is diagnostic only and outlives the lease.
        auto read = [&]() {
            ++manager_reads;
            if (origin == llama_moe::io_admission::origin::demand) ++manager_demand_reads; else ++manager_prefetch_reads;
            if (retry) ++manager_retry_reads;
            if (data_ready) return (int64_t) 0;
            return read_expert_directv(state, request.expert, request.slot, true, io_out);
        };
        if (!io_budget) return read();
        const io_trace_payload payload{handoff_thread.context, request.slot, 0};
        auto permit = io_budget->acquire({(int32_t) (&state - layers.data()), request.expert,
            request.binding, request.generation}, origin, &payload);
        // permit unwinds before callers take the layer mutex to publish/fail.
        return read();
    }

    int32_t cached_slot(layer_state & st, int32_t expert, bool window) {
        return window && st.manager ? st.manager->resident_slot(expert) : st.expert_to_slot[(size_t) expert];
    }

    // ── live-union 准入（`LLAMA_MOE_LIVE_UNION`，见 docs/live-union.md）────────────
    //
    // 准入是**纯判定**：只读计数、不动物理槽位。真正的淘汰仍由既有分配器按 LRU
    // 完成（managed: slot_manager 的 choose()；legacy: process() 的两轮挑选），
    // 所以这里没有"淘汰到一半"的中间态，也就不可能半发布。
    //
    // 语义（与 src/llama-moe-live-union.h 的 decide_admission 一一对应）：
    //   capacity  = 本批可用的槽数（= process() 的 alloc_hi - alloc_lo）
    //   inflight  = 在途写者占住的槽（预读认领 / 等待中的 demand）—— 不可淘汰
    //   hold      = 常驻、受保护、且不属于本批的槽（pin/lease/persistent）—— 不可淘汰
    //   evictable = 常驻、不属于本批、可被 LRU 淘汰的槽
    //   avail     = capacity - inflight - hold - evictable
    //             = 空槽 + 「已经驻留着本批成员」的槽
    //   于是 avail + evictable = 本层最多能同时容纳多少个不同专家。
    struct admission_view {
        int32_t capacity = 0, inflight = 0, hold = 0, evictable = 0;
        int32_t avail() const { return std::max<int32_t>(0, capacity - inflight - hold - evictable); }
    };

    /// 必须在持有该层 mutex 时调用（manager 的计数只能锁内读）。
    admission_view live_union_view(const layer_state & st, const std::vector<uint8_t> & requested) const {
        admission_view v;
        v.capacity = demand_capacity(st);
        if (st.manager) {
            const auto o = st.manager->occupancy_of(requested.data());
            v.inflight  = o.loading;
            v.hold      = o.pinned;
            // 常驻但既不受保护、也不属于本批的，就是可淘汰池。manager 里 loading 的
            // 槽 owner 仍存在但状态不是 resident，已被 occupancy_of 排除。
            v.evictable = o.evictable;
            return v;
        }
        const int32_t hi = std::min<int32_t>(st.window_start + v.capacity, (int32_t) st.slot_to_expert.size());
        for (int32_t k = st.window_start; k < hi; ++k) {
            const int32_t e = st.slot_to_expert[(size_t) k];
            if (e == kSlotPending) { ++v.inflight; continue; }   // 预读 worker 已认领、内容未写完
            if (e == kSlotFree)   { continue; }
            if (e < 0 || e >= n_expert) { continue; }
            if (requested[(size_t) e]) { continue; }             // 本批要用：计入 avail
            if (st.pinned_experts[(size_t) e] || st.protected_experts[(size_t) e]) ++v.hold;
            else ++v.evictable;
        }
        return v;
    }

    /// 让**投机**的预读先让位：它可丢，demand 不可丢。
    /// 必须在层锁**外**等 —— worker 发布时会取目标层 mutex，持锁等待就是锁序反转。
    void yield_prefetch(moe_handoff_lock_scope & scope) {
        scope.release();
        lookahead.reset();
        lookahead.drain();
        scope.acquire();
    }

    /// 返回最终判定，并按需打一行 `live-union: ...`。不改任何槽状态。
    llama_moe::admission_decision live_union_admit(const layer_state & st, int layer, int32_t n_rows,
                                                   int32_t union_size, const std::vector<uint8_t> & requested,
                                                   moe_handoff_lock_scope & scope) {
        using decision = llama_moe::admission_decision;
        admission_view v = live_union_view(st, requested);
        decision d = llama_moe::decide_admission(union_size, v.avail(), v.evictable);
        int32_t yielded = -1;
        if (d.v == decision::verdict::bank) {
            // 装不下：先让在途预读收工（in_flight -> 0），再判一次。
            // 这条路径只在「并集贴边 + 预读还在飞」时才会走到，属于合理的让位。
            yielded = v.inflight;
            yield_prefetch(scope);
            v = live_union_view(st, requested);
            d = llama_moe::decide_admission(union_size, v.avail(), v.evictable);
        }
        lu_decisions.fetch_add(1, std::memory_order_relaxed);
        if (yielded >= 0) lu_yield.fetch_add(1, std::memory_order_relaxed);
        if (d.v == decision::verdict::window) lu_window.fetch_add(1, std::memory_order_relaxed);
        else if (d.v == decision::verdict::evict) lu_evict.fetch_add(1, std::memory_order_relaxed);
        else lu_bank.fetch_add(1, std::memory_order_relaxed);
        // 日志：默认（未开 env）一行都不打。开了以后前 8 条全打，之后只打非常规
        // 判定（evict/bank）且最多到 64 条，避免 4 行 verify 每步 40 层刷屏。
        static std::atomic<int> logged{0};
        const int idx = logged.fetch_add(1, std::memory_order_relaxed);
        const bool unusual = d.v != decision::verdict::window || yielded >= 0;
        if (idx < 8 || (unusual && idx < 64)) {
            const std::string verdict = d.v == decision::verdict::window ? "window" :
                d.v == decision::verdict::evict ? format("evict=%d", (int) d.evict) : "bank";
            moe_log("live-union: layer=%d rows=%d union=%d avail=%d -> %s%s",
                    layer, (int) n_rows, (int) union_size, (int) v.avail(), verdict.c_str(),
                    idx == 63 ? "（后续同类日志已节流）" : "");
            if (yielded > 0) {
                moe_log("live-union: layer=%d 预读让位 in_flight=%d -> %d", layer, (int) yielded, (int) v.inflight);
            }
        }
        return d;
    }

    void trace_managed_claim(layer_state & st, const llama_moe::slot_manager::result & r, moe_handoff_context context) {
        if (r.victim) {
            ++manager_evicted;
            handoff_trace.emit("SLOT_EVICT", handoff_request(context, r.victim), r.victim.expert, r.victim.slot);
            if (r.probation_victim) {
                moe_handoff_detail detail; detail.reason = "unused_prefetch";
                handoff_trace.emit("PF_PROBATION_VICTIM", handoff_request(context, r.victim), r.victim.expert, r.victim.slot, 0, 0, {}, detail);
            }
        }
        if (r.action == llama_moe::slot_manager::outcome::promoted) {
            ++manager_promoted;
            moe_handoff_detail detail; detail.related_generation = r.previous.generation;
            handoff_trace.emit("QUEUED_PROMOTION", handoff_request(context, r.request), r.request.expert, r.request.slot, 0, 0, {}, detail);
        }
        if (r.owner) {
            handoff_trace.emit("SLOT_CLAIM", handoff_request(context, r.request), r.request.expert, r.request.slot);
        }
        GGML_UNUSED(st);
    }

    bool finish_managed(layer_state & st, llama_moe::slot_manager::ticket request,
                        moe_handoff_context context, bool success, std::exception_ptr error = {}) {
        const bool accepted = success ? st.manager->complete(request) : st.manager->fail(request, error);
        handoff_trace.emit(success ? "SLOT_READY" : "SLOT_FAILED", handoff_request(context, request),
                           request.expert, request.slot, accepted ? 0 : -1);
        if (!success && accepted) ++manager_failed;
        if (success && !accepted) ++n_slot_collision;
        return accepted;
    }

    lookahead_expert_prefetch::read_result install_managed_prefetch(int layer, int32_t expert, llama_moe::slot_manager::ticket request) {
        auto & st = layers[(size_t) layer];
        auto context = handoff_request(handoff_thread.context, request);
        handoff_trace.emit("PF_CLAIM_WAIT", context, expert);
        llama_moe::slot_manager::result r;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            handoff_trace.emit("PF_CLAIM_LOCKED", context, expert);
            r = st.manager->start_queued(request);
            context = handoff_request(context, r.request ? r.request : request);
            handoff_trace.emit("PF_CLAIM_RESULT", context, expert, r.request.slot, (int32_t) r.action);
            if (r.owner) trace_managed_claim(st, r, context);
        }
        if (!r.owner) {
            if (r.action == llama_moe::slot_manager::outcome::stale) {
                ++manager_stale; handoff_trace.emit("CANCELLED_STALE_TASK", context, expert);
            } else {
                moe_handoff_detail detail;
                const bool quota = r.action == llama_moe::slot_manager::outcome::writer_limit;
                detail.reason = quota ? "writer_limit" : "capacity";
                if (quota) ++manager_quota_skipped; else ++manager_capacity_skipped;
                handoff_trace.emit("REQUEST_CANCELLED", context, expert, -1, (int32_t) r.action, 0, {}, detail);
            }
            return lookahead_expert_prefetch::read_result::skipped;
        }
        context.io_id = handoff_trace.new_io_id();
        moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context, expert, r.request.slot);
        handoff_trace.emit("IO_OWNER", context, expert, r.request.slot, (int32_t) llama_moe::slot_manager::origin::prefetch);
        handoff_trace.emit("PF_READ_SUBMIT", context, expert, r.request.slot);
        try {
            read_managed_expert(st, r.request, llama_moe::io_admission::origin::prefetch);
        } catch (...) {
            std::lock_guard<std::mutex> lock(st.mutex);
            finish_managed(st, r.request, context, false, std::current_exception());
            throw;
        }
        handoff_trace.emit("PF_PUBLISH_WAIT", context, expert, r.request.slot);
        std::lock_guard<std::mutex> lock(st.mutex);
        handoff_trace.emit("PF_PUBLISH_LOCKED", context, expert, r.request.slot);
        const bool accepted = finish_managed(st, r.request, context, true);
        if (accepted) ++st.n_prefetch_published;
        handoff_trace.emit("PF_PUBLISH_RESULT", context, expert, r.request.slot, accepted ? 1 : 0);
        return accepted ? lookahead_expert_prefetch::read_result::published : lookahead_expert_prefetch::read_result::discarded;
    }

    /// 预读专用：把一个 expert 读进**目标层自己的窗口**（按窗口 LRU 挑 slot）。
    ///
    /// 与 process() 的安装路径共用同一套 slot 选择规则，所以预读的成果对那层来说
    /// 就是一次普通的缓存命中 —— 不需要乒乓区、也不需要事后搬运。
    ///
    /// 调用时机保证安全：预读在层 L-1 的 process() 里 arm、在层 L 的 process()
    /// 开头 take() 处等它结束，所以 worker 动层 L 的窗口时，层 L 没有在跑。
    /// 清空一层缓存的映射表。
    ///
    /// 保留 `kSlotPending`：那是预读 worker 已认领、正在写的 slot。正常路径上
    /// 清空只发生在 prefill→decode 边界（那时没有 worker 在飞），但保留判断更安全
    /// —— 否则会把 worker 的位置标成空闲，主路径分配过去就撞车了。
    static void clear_layer_cache(layer_state & st) {
        for (auto & e : st.slot_to_expert) {
            if (e != kSlotPending) {
                e = kSlotFree;
            }
        }
        // expert_to_slot 不能整体清：pending 的专家此时还没登记，所以直接全清是安全的。
        std::fill(st.expert_to_slot.begin(), st.expert_to_slot.end(), kSlotFree);
    }

    /// 预读：把一个预测专家读进**目标层自己的窗口**，与缓存共用同一片 slot 池。
    ///
    /// 关键设计：**锁内只做「认领 slot」，读盘在锁外，读完再锁内「发布」**。
    ///
    /// 为什么必须这样：以前这个函数从头到尾持着 `st.mutex` 读盘（每次读 ~1ms），
    /// 而主线程的 `process()` 要拿同一把锁 —— 于是主线程被 worker 的读盘挡住，
    /// 实测每 token 白等 43ms。**这才是「缓存与预读互斥」的真正原因**，
    /// 不是两者本质上冲突。
    ///
    /// 认领期间该 slot 标成 `kSlotPending`：主路径分配/淘汰都会跳过它，
    /// 所以主线程既不会覆盖它、也不会误用未写完的内容。
    /// 认领一个槽位并标 `kSlotPending`（内容尚未写入）。**调用方必须已持 st.mutex**。
    ///
    /// `cache_only` 决定从哪一段挑：
    ///   true  → 只在**缓存区** [window_start, window_start + c_il) 里挑（预热用；
    ///           预热的是「会跨 token 复用」的专家，本就该进缓存区）
    ///   false → 在**预读区**里挑（预读用；统一模式下就是整层窗口）
    ///
    /// 返回 -1 = 该专家已在窗口里，或无处可放。
    int32_t claim_slot_in_window(layer_state & st, int32_t expert, bool cache_only,
                                 const moe_handoff_context * trace_context = nullptr) {
        // P2 slab：被释放层没有窗口，任何 claim 都是错误的（调用方应先检查）。
        if (st.slab_released) {
            return -1;
        }
        if (decode_window <= 0 || expert < 0 || expert >= n_expert) {
            return -1;
        }
        if (st.expert_to_slot[(size_t) expert] >= 0) {
            return -1;   // 已经在（缓存区或预读区）—— 白读，跳过
        }
        const int32_t w_il = st.window_width > 0 ? st.window_width : (decode_window + prefetch_slots);
        const int32_t c_il = std::max<int32_t>(1, w_il - prefetch_slots);
        const int32_t lo = st.window_start;
        const int32_t hi = cache_only ? st.window_start + c_il
                                      : st.window_start + w_il;
        const int32_t from = cache_only ? lo
                                        : (prefetch_unified ? lo : st.window_start + c_il);

        int32_t slot = st.first_free_slot(from, hi, true, expert);
        if (slot < 0) {
            uint64_t oldest = UINT64_MAX;
            for (int32_t cand = from; cand < hi; ++cand) {
                if (!st.window_slot_backed(cand) || st.slot_to_expert[(size_t) cand] < 0) {
                    continue;
                }
                const int32_t resident = st.slot_to_expert[(size_t) cand];
                if (resident >= 0 && (st.protected_experts[(size_t) resident] ||
                                      st.pinned_experts[(size_t) resident])) continue;
                if (slot < 0 || (st.preferred_slot(cand, expert) != st.preferred_slot(slot, expert)
                        ? st.preferred_slot(cand, expert) : st.slot_age[(size_t) cand] < oldest)) {
                    oldest = st.slot_age[(size_t) cand];
                    slot = cand;
                }
            }
        }
        if (slot < 0) {
            return -1;
        }
        const int32_t evicted = st.slot_to_expert[(size_t) slot];
        if (trace_context && evicted >= 0) handoff_trace.emit("LEGACY_SLOT_EVICT", *trace_context, evicted, slot);
        if (evicted >= 0) {
            st.expert_to_slot[(size_t) evicted] = kSlotFree;
        }
        st.slot_to_expert[(size_t) slot] = kSlotPending;   // 认领，内容尚未写入
        return slot;
    }

    /// 读完后登记为有效缓存条目。**调用方必须已持 st.mutex**。
    /// 返回是否真的登记（专家在读盘期间被主路径抢先装好时不登记，丢弃这份）。
    bool publish_slot_in_window(layer_state & st, int32_t expert, int32_t slot) {
        // 读盘期间主路径可能已经把同一个专家装好了（它自己读的），那就丢弃这份。
        if (st.expert_to_slot[(size_t) expert] >= 0) {
            st.slot_to_expert[(size_t) slot] = kSlotFree;
            return false;
        }
        // 不变量：publish 的这个 slot 必须仍是**本专家**认领的 kSlotPending。
        // 如果它变成了别的专家的有效条目（slot 空间混用 / 认领被抢），
        // 这里强行写就会覆盖别人的数据 —— 计一次碰撞并放弃，宁可不缓存。
        // 这条检查是评审指出的「乒乓格号被当成窗口偏移」那一类错误的运行时探针。
        if (st.slot_to_expert[(size_t) slot] != kSlotPending) {
            n_slot_collision++;
            return false;
        }
        st.slot_to_expert[(size_t) slot] = expert;
        st.expert_to_slot[(size_t) expert] = slot;
        st.slot_age[(size_t) slot] = st.touch_age();
        if (audit_spare && st.shared_binding_base) moe_log("spare-load layer=%d expert=%d", (st.shared_binding_base-1)/8, expert);
        st.n_prefetch_published++;
        return true;
    }

    int prefill_warm_rows() const {
        const char * value = std::getenv("LLAMA_MOE_PREFILL_WARM_ROWS");
        return value ? std::max(0, std::min(1024, std::atoi(value))) : (default_global ? 8 : 0);
    }

    void sync_pf_dsp() {
        if (!pf_buffer_sync) return;
        std::vector<ggml_backend_buffer_t> synced;
        auto do_sync = [&](ggml_backend_buffer_t buf) {
            if (!buf) return;
            if (std::find(synced.begin(), synced.end(), buf) != synced.end()) return;
            pf_buffer_sync(buf);
            synced.push_back(buf);
        };
        if (pf_route_buf) {
            do_sync(pf_route_buf.get());
        }
        if (first_moe_layer >= 0 && (size_t) first_moe_layer < layers.size()) {
            const auto & st = layers[(size_t) first_moe_layer];
            if (!st.bindings.empty() && st.bindings.front().tensor) {
                do_sync(st.bindings.front().tensor->buffer);
            }
        }
    }

    void reset_pf_delta_cursors() {
        if (!pf_shared_routes_active) return;
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        for (auto & dg : pf_delta_groups) {
            for (auto & ledger : dg.ledgers) {
                ledger.reset_cursor();
            }
        }
    }

    void init_shared_pf_routes() {
        const bool stub_bank = shared_bank && model.moe_prefill_bank_slots() < n_slots;
        const char * env_zc = std::getenv("LLAMA_MOE_PREFILL_ZERO_COPY");
        const bool want_zc = stub_bank || model.moe_shared_pf_dec_pool() ||
                             (env_zc && *env_zc && *env_zc != '0');
        if (!want_zc || !shared_bank || direct_buft || first_moe_layer < 0) {
            return;
        }
        if (!chunk_paging || decode_window <= 0) {
            if (stub_bank) {
                throw std::runtime_error(
                    "LLAMA_MOE_SHARED_PF_DEC_POOL=1 stub prefill bank requires active chunk_paging decode arenas");
            }
            return;
        }
        auto & first_st = layers[(size_t) first_moe_layer];
        if (first_st.bindings.empty() || !first_st.bindings.front().tensor ||
            !first_st.bindings.front().tensor->buffer) {
            if (stub_bank) {
                throw std::runtime_error("shared-pf-pool: first MoE layer has no prefill buffer");
            }
            return;
        }
        ggml_backend_buffer_type_t buft =
            ggml_backend_buffer_get_type(first_st.bindings.front().tensor->buffer);
        auto dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        using wide_ok_fn     = bool (*)(ggml_backend_buffer_type_t);
        using bind_wide_fn   = bool (*)(ggml_tensor *, ggml_tensor *);
        using unbind_fn      = bool (*)(ggml_tensor *);
        using chunk_fd_fn    = int  (*)(ggml_backend_buffer_t);
        using buffer_sync_fn = bool (*)(ggml_backend_buffer_t);
        auto wide_ok   = reg ? (wide_ok_fn)     ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_wide_supported") : nullptr;
        auto bind_wide = reg ? (bind_wide_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_bind_wide") : nullptr;
        auto unbind    = reg ? (unbind_fn)      ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_routes_unbind") : nullptr;
        auto cfd       = reg ? (chunk_fd_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_chunk_fd") : nullptr;
        auto bsync     = reg ? (buffer_sync_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_buffer_sync") : nullptr;
        if (!wide_ok || !wide_ok(buft) || !bind_wide || !unbind || !cfd || !bsync) {
            if (stub_bank) {
                throw std::runtime_error(
                    "shared-pf-pool: stub prefill bank requires Hexagon wide chunk-route and buffer-sync backend procs");
            }
            return;
        }
        if (n_slots <= 0 || n_slots > 256 || n_slots < n_expert) {
            if (stub_bank) {
                throw std::runtime_error("shared-pf-pool: logical slot bank must cover all experts in 1..256");
            }
            return;
        }

        // Partition delta groups by (chunk_pool_group, buft, expert_stride, family types/sizes)
        // so mixed-quant models (PR #63 chunk_pool_groups) stay strictly isolated per quant group.
        pf_delta_groups.clear();
        pf_delta_layer_group.assign(layers.size(), -1);
        for (size_t il = 0; il < layers.size(); ++il) {
            const auto & st = layers[il];
            if (!st.enabled) continue;
            if (st.bindings.size() != st.dec_bindings.size() || st.dec_overlaps_prefill ||
                st.bindings.empty() || !st.bindings.front().tensor || !st.bindings.front().tensor->buffer) {
                if (stub_bank) {
                    throw std::runtime_error("shared-pf-pool: requires disjoint decode bindings for all MoE layers");
                }
                pf_delta_groups.clear();
                pf_delta_layer_group.clear();
                return;
            }
            ggml_backend_buffer_type_t lbuft = ggml_backend_buffer_get_type(st.bindings.front().tensor->buffer);
            if (!lbuft || !wide_ok(lbuft)) {
                if (stub_bank) {
                    throw std::runtime_error("shared-pf-pool: layer buffer type does not support wide chunk routes");
                }
                pf_delta_groups.clear();
                pf_delta_layer_group.clear();
                return;
            }
            if (stub_bank && (!st.tiled.stride || st.pack_order.empty() || st.pack_order.size() > 4)) {
                throw std::runtime_error("shared-pf-pool: stub delta pool requires offline tiled weights for all MoE layers");
            }
            const int32_t pgid = pool_group_of(il);
            std::array<ggml_type, 4> ftypes{};
            std::array<size_t, 4>    fbytes{};
            const size_t n_fam = std::min<size_t>(st.pack_order.size(), 4);
            for (size_t i = 0; i < n_fam; ++i) {
                const auto & b = st.bindings[st.pack_order[i]];
                ftypes[i] = b.tensor ? b.tensor->type : GGML_TYPE_COUNT;
                fbytes[i] = b.tiled_bytes;
            }
            int32_t dgid = -1;
            for (size_t g = 0; g < pf_delta_groups.size(); ++g) {
                const auto & dg = pf_delta_groups[g];
                if (dg.pool_gid == pgid && dg.buft == lbuft &&
                    dg.expert_stride == st.tiled.stride && dg.n_fam == n_fam &&
                    dg.fam_types == ftypes && dg.fam_bytes == fbytes) {
                    dgid = (int32_t) g;
                    break;
                }
            }
            if (dgid < 0) {
                dgid = (int32_t) pf_delta_groups.size();
                pf_delta_group dg;
                dg.pool_gid      = pgid;
                dg.buft          = lbuft;
                dg.expert_stride = st.tiled.stride;
                dg.fam_types     = ftypes;
                dg.fam_bytes     = fbytes;
                dg.n_fam         = n_fam;
                pf_delta_groups.push_back(std::move(dg));
            }
            pf_delta_layer_group[il] = dgid;
        }

        pf_route_tables.clear();
        for (auto & st : layers) {
            if (!st.enabled) continue;
            for (auto & b : st.bindings) {
                if (b.tensor) {
                    pf_route_tables.emplace(b.tensor, nullptr);
                }
            }
        }
        pf_route_ctx.reset(ggml_init({ ggml_tensor_overhead() * (1 + pf_route_tables.size()), nullptr, true }));
        if (!pf_route_ctx) throw std::bad_alloc();
        for (auto & kv : pf_route_tables) {
            kv.second = ggml_new_tensor_2d(pf_route_ctx.get(), GGML_TYPE_I32, 2, n_slots);
        }
        pf_route_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(pf_route_ctx.get(), buft));
        if (!pf_route_buf) throw std::bad_alloc();
        // Explicitly pin non-extended usage contract so routes remain regular 32-bit DSP buffers.
        ggml_backend_buffer_set_usage(pf_route_buf.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
        for (auto & kv : pf_route_tables) {
            llama_moe::reset_pf_route_pairs((int32_t *) kv.second->data, (size_t) n_slots, stub_bank);
            if (!bind_wide(kv.first, kv.second)) {
                for (auto & done : pf_route_tables) {
                    unbind(done.first);
                }
                pf_route_buf.reset();
                pf_route_ctx.reset();
                pf_route_tables.clear();
                pf_delta_groups.clear();
                pf_delta_layer_group.clear();
                if (stub_bank) {
                    throw std::runtime_error("shared-pf-pool: failed to bind wide chunk routes");
                }
                return;
            }
        }
        for (auto & st : layers) {
            if (!st.enabled) continue;
            for (auto & b : st.bindings) {
                auto it = pf_route_tables.find(b.tensor);
                if (it != pf_route_tables.end()) {
                    b.chunk_routes = it->second;
                }
            }
        }

        pf_chunk_fd             = cfd;
        pf_routes_unbind        = unbind;
        pf_buffer_sync          = bsync;
        pf_shared_routes_active = true;
        pf_delta_pool_active    = stub_bank;
        pf_delta_in_use.store(false, std::memory_order_release);
        pf_delta_chunk_slots    = std::max<int32_t>(1, chunk_slots > 0 ? chunk_slots : 32);
        moe_log("shared-pf-pool: active routes=%zu (%.1f KiB) delta_pool=%d groups=%zu chunk_slots=%d banks=%d bank_slots=%d",
                pf_route_tables.size(), (double) ggml_backend_buffer_get_size(pf_route_buf.get()) / 1024.0,
                (int) pf_delta_pool_active, pf_delta_groups.size(), (int) pf_delta_chunk_slots,
                (int) model.moe_prefill_banks(), (int) model.moe_prefill_bank_slots());
    }

    void release_pf_delta_pool() {
        if (!pf_delta_pool_active) {
            return;
        }
        if (!pf_delta_in_use.load(std::memory_order_acquire)) {
            return;
        }
        // Synchronize DSP BEFORE returning borrowed chunks or unmapping/freeing owned
        // delta buffers so no in-flight HTP op can read an unmapped/reused buffer.
        sync_pf_dsp();

        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        size_t borrowed_returned = 0;
        {
            std::lock_guard<std::recursive_mutex> plock(chunk_pool_mutex);
            for (auto & dg : pf_delta_groups) {
                for (auto & ledger : dg.ledgers) {
                    for (const auto & ref : ledger.chunks) {
                        if (ref.borrowed && ref.pool_idx >= 0 && (size_t) ref.pool_idx < chunk_pool.size()) {
                            (void) chunk_pool_ledger.remove_pf_borrowed(ref.pool_idx);
                            chunk_pool_ledger.free.push_back(ref.pool_idx);
                            ++borrowed_returned;
                        }
                    }
                    ledger.reset_all();
                }
            }
            if (borrowed_returned > 0) {
                pool_check_invariants("pf-delta-release");
            }
        }
        size_t freed_chunks = 0;
        size_t freed_bytes  = 0;
        size_t quarantined  = 0;
        std::vector<pf_delta_chunk> keep_quarantined;
        for (auto & dc : pf_delta_owned) {
            if (!dc.buf) continue;
            if (dc.quarantined) {
                keep_quarantined.push_back(dc);
                ++quarantined;
                continue;
            }
            const auto procs = lookup_fixedva_procs(dc.buf);
            if (procs.ext_unmap && procs.ext_unmap(dc.buf)) {
                freed_bytes += dc.bytes;
                ++freed_chunks;
                ggml_backend_buffer_free(dc.buf);
                dc.buf = nullptr;
            } else {
                dc.quarantined = true;
                keep_quarantined.push_back(dc);
                ++quarantined;
            }
        }
        pf_delta_owned = std::move(keep_quarantined);
        pf_delta_in_use.store(false, std::memory_order_release);
        if (freed_chunks > 0 || borrowed_returned > 0 || quarantined > 0) {
            moe_log("shared-pf-pool: released delta_chunks=%zu (%.1f MiB) borrowed_returned=%zu quarantined=%zu "
                    "zero_copy_hits=%llu (%.1f MiB) cold_fills=%llu delta_streamed=%llu",
                    freed_chunks, (double) freed_bytes / (1024.0 * 1024.0),
                    borrowed_returned, quarantined,
                    (unsigned long long) pf_zero_copy_hits.load(std::memory_order_relaxed),
                    (double) pf_zero_copy_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) pf_direct_cold_fills.load(std::memory_order_relaxed),
                    (unsigned long long) pf_delta_streamed.load(std::memory_order_relaxed));
        }
    }

    void teardown_shared_pf_routes() {
        if (pf_shared_routes_active) {
            sync_pf_dsp();
        }
        release_pf_delta_pool();
        if (pf_routes_unbind) {
            for (const auto & kv : pf_route_tables) {
                pf_routes_unbind(kv.first);
            }
        }
        for (auto & st : layers) {
            for (auto & b : st.bindings) {
                b.chunk_routes = nullptr;
            }
        }
        pf_route_tables.clear();
        pf_delta_groups.clear();
        pf_delta_layer_group.clear();
        pf_route_buf.reset();
        pf_route_ctx.reset();
        pf_shared_routes_active = false;
        pf_delta_pool_active    = false;
        pf_delta_in_use.store(false, std::memory_order_release);
    }

    // Resolve a Decode chunk slot into per-family (fd, byte_offset) route entries
    // for zero-copy in-place prefill execution. Returns false if any family peer
    // is unbacked or unmapped (caller falls back cleanly).
    bool publish_pf_route_to_decode(layer_state & st, size_t il, int32_t logical_slot, int32_t dec_slot) {
        if (!pf_shared_routes_active || !pf_chunk_fd || il >= window_arenas.size() || !window_arenas[il]) {
            return false;
        }
        auto & arena = *window_arenas[il];
        struct route_pair {
            ggml_tensor * table;
            int32_t fd;
            int32_t off;
        };
        route_pair out[4];
        size_t n_out = 0;
        for (const auto & dst : st.bindings) {
            if (!dst.chunk_routes || !dst.entry || !dst.tiled_bytes ||
                logical_slot < 0 || logical_slot >= dst.chunk_routes->ne[1]) {
                return false;
            }
            auto src = std::find_if(st.dec_bindings.begin(), st.dec_bindings.end(),
                [&](const binding & b) { return b.entry == dst.entry; });
            if (src == st.dec_bindings.end() || src->tiled_bytes != dst.tiled_bytes) {
                return false;
            }
            const int fam_idx = (int) std::distance(st.dec_bindings.begin(), src);
            if (fam_idx < 0 || (size_t) fam_idx >= st.dec_bind_fams.size()) {
                return false;
            }
            const int fam_id = st.dec_bind_fams[(size_t) fam_idx];
            const std::vector<ggml_tensor *> * peers = nullptr;
            for (const auto & ke : arena.k8_entries) {
                if (ke.il == il && ke.fam == fam_id && ke.peers.size() == (size_t) k8_backings && ke.peers[0]) {
                    peers = &ke.peers;
                    break;
                }
            }
            if (!peers) return false;
            const int32_t per = (int32_t) (*peers)[0]->ne[2];
            if (per <= 0 || dec_slot < 0) return false;
            const int32_t g = dec_slot / per;
            const int32_t local = dec_slot % per;
            if (g < 0 || (size_t) g >= peers->size()) return false;
            ggml_tensor * peer = (*peers)[(size_t) g];
            if (!peer || !peer->buffer || !peer->data) return false;
            const int fd = pf_chunk_fd(peer->buffer);
            if (fd < 0) return false;
            const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(peer->buffer);
            const size_t buf_size = ggml_backend_buffer_get_size(peer->buffer);
            const size_t byte_off = (size_t) ((uintptr_t) peer->data - buf_base) +
                                    (size_t) local * dst.tiled_bytes;
            if (byte_off + dst.tiled_bytes > buf_size || byte_off > (size_t) INT32_MAX) {
                return false;
            }
            if (n_out >= 4) return false;
            out[n_out++] = { dst.chunk_routes, fd, (int32_t) byte_off };
        }
        for (size_t i = 0; i < n_out; ++i) {
            auto * pair = (int32_t *) out[i].table->data + 2 * logical_slot;
            pair[0] = out[i].fd;
            pair[1] = out[i].off;
        }
        return true;
    }

    // Ensure `(dgid, bank_id)` has enough delta chunks for slots [0, need_slots),
    // borrowing idle group-matched chunks from chunk_pool_ledger.free before allocating temp chunks.
    bool ensure_pf_delta_chunks(int32_t dgid, int bank_id, int32_t need_slots) {
        if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size() ||
            bank_id < 0 || bank_id >= 2 || pf_delta_chunk_slots <= 0) {
            return false;
        }
        const int32_t need_chunks = (need_slots <= 0)
            ? 0
            : llama_moe::pf_delta_bank_ledger::required_chunks_for_slot(need_slots - 1, pf_delta_chunk_slots);
        std::lock_guard<std::mutex> dlock(pf_delta_mutex);
        auto & dg = pf_delta_groups[(size_t) dgid];
        auto & ledger = dg.ledgers[(size_t) bank_id];
        if (!dg.buft || dg.expert_stride == 0) {
            return false;
        }
        while ((int32_t) ledger.chunks.size() < need_chunks) {
            // 1. Prefer borrowing an idle, unbound, group-matched Decode chunk_pool entry (0 alloc, 0 mmap).
            int32_t borrowed_idx = -1;
            if (dg.pool_gid >= 0 && !chunk_pool.empty()) {
                std::lock_guard<std::recursive_mutex> plock(chunk_pool_mutex);
                for (size_t fi = chunk_pool_ledger.free.size(); fi > 0; --fi) {
                    const int32_t idx = chunk_pool_ledger.free[fi - 1];
                    if (idx < 0 || (size_t) idx >= chunk_pool.size()) continue;
                    const auto & pc = chunk_pool[(size_t) idx];
                    if (pc.group == dg.pool_gid &&
                        pc.buf && !pc.unmapped_only && !pc.unmap_failed &&
                        (!pc.slots || pc.slots->bindings == 0) &&
                        pc.tensors[0] && pc.tensors[0]->ne[2] >= pf_delta_chunk_slots &&
                        pf_chunk_fd && pf_chunk_fd(pc.buf) >= 0) {
                        borrowed_idx = idx;
                        chunk_pool_ledger.free.erase(chunk_pool_ledger.free.begin() + (ptrdiff_t) (fi - 1));
                        chunk_pool_ledger.push_pf_borrowed(idx);
                        pool_check_invariants("pf-delta-borrow");
                        break;
                    }
                }
            }
            if (borrowed_idx >= 0) {
                ledger.chunks.push_back({ /*borrowed=*/true, borrowed_idx, dg.pool_gid });
                pf_delta_in_use.store(true, std::memory_order_release);
                continue;
            }
            // 2. Otherwise allocate + ext_prepare one temporary delta chunk (freed on Decode).
            const size_t bytes = (size_t) pf_delta_chunk_slots * dg.expert_stride;
            if (bytes == 0) return false;
            pf_delta_chunk dc;
            dc.group_id = dgid;
            dc.buf = ggml_backend_buft_alloc_buffer(dg.buft, bytes);
            if (!dc.buf) return false;
            ggml_backend_buffer_set_usage(dc.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            const auto procs = lookup_fixedva_procs(dc.buf);
            if (!procs.ext_prepare || !procs.ext_prepare(dc.buf)) {
                if (!procs.ext_unmap || !procs.ext_unmap(dc.buf)) {
                    dc.quarantined = true;
                    pf_delta_owned.push_back(dc);
                } else {
                    ggml_backend_buffer_free(dc.buf);
                }
                return false;
            }
            dc.fd = pf_chunk_fd ? pf_chunk_fd(dc.buf) : -1;
            if (dc.fd < 0) {
                if (!procs.ext_unmap || !procs.ext_unmap(dc.buf)) {
                    dc.quarantined = true;
                    pf_delta_owned.push_back(dc);
                } else {
                    ggml_backend_buffer_free(dc.buf);
                }
                return false;
            }
            dc.bytes = ggml_backend_buffer_get_size(dc.buf);
            const int32_t owned_idx = (int32_t) pf_delta_owned.size();
            pf_delta_owned.push_back(dc);
            ledger.chunks.push_back({ /*borrowed=*/false, owned_idx, dgid });
            pf_delta_in_use.store(true, std::memory_order_release);
        }
        return true;
    }

    // Build scatter-gather iovecs and per-family route offsets for a delta slot.
    // MUST be called while holding pf_delta_mutex (and chunk_pool_mutex when borrowing),
    // snapshotting all pointers/fds/offsets BEFORE launching io_pool worker threads.
    bool resolve_pf_delta_slot_locked(
            const layer_state & st, size_t il, int32_t dgid, int bank_id, int32_t delta_slot,
            struct iovec * iov_out, int32_t * fd_out, int32_t * off_out, ggml_tensor ** routes_out) {
        if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size() ||
            bank_id < 0 || bank_id >= 2 || delta_slot < 0 || pf_delta_chunk_slots <= 0) {
            return false;
        }
        const auto & dg = pf_delta_groups[(size_t) dgid];
        const auto & ledger = dg.ledgers[(size_t) bank_id];
        const int32_t cidx  = delta_slot / pf_delta_chunk_slots;
        const int32_t local = delta_slot % pf_delta_chunk_slots;
        if (cidx < 0 || (size_t) cidx >= ledger.chunks.size()) return false;
        const auto & ref = ledger.chunks[(size_t) cidx];
        const size_t n_fam = st.pack_order.size();
        if (n_fam == 0 || n_fam > 4) return false;

        if (ref.borrowed) {
            if (ref.pool_idx < 0 || (size_t) ref.pool_idx >= chunk_pool.size()) return false;
            const auto & pc = chunk_pool[(size_t) ref.pool_idx];
            if (pc.group != dg.pool_gid || !pc.buf || !pf_chunk_fd) return false;
            const int fd = pf_chunk_fd(pc.buf);
            if (fd < 0) return false;
            const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(pc.buf);
            const size_t    buf_size = ggml_backend_buffer_get_size(pc.buf);
            if (il >= window_arenas.size() || !window_arenas[il]) return false;
            const auto & arena = *window_arenas[il];
            for (size_t i = 0; i < n_fam; ++i) {
                const size_t bind_idx = st.pack_order[i];
                const auto & b = st.bindings[bind_idx];
                if (!b.tensor || !b.chunk_routes || !b.tiled_bytes) return false;
                auto dec_it = std::find_if(st.dec_bindings.begin(), st.dec_bindings.end(),
                    [&](const binding & db) { return db.entry == b.entry; });
                if (dec_it == st.dec_bindings.end()) return false;
                const int fam_idx = (int) std::distance(st.dec_bindings.begin(), dec_it);
                if (fam_idx < 0 || (size_t) fam_idx >= st.dec_bind_fams.size()) return false;
                const int fam_id = st.dec_bind_fams[(size_t) fam_idx];
                ggml_tensor * t = nullptr;
                for (size_t k = 0; k < pc.tensors.size() && k < arena.k8_entries.size(); ++k) {
                    if (pc.tensors[k] && arena.k8_entries[k].fam == fam_id) {
                        t = pc.tensors[k];
                        break;
                    }
                }
                if (!t || !t->data || t->type != b.tensor->type || local >= t->ne[2]) return false;
                uint8_t * ptr = (uint8_t *) t->data + (size_t) local * b.tiled_bytes;
                const size_t off = (size_t) ((uintptr_t) ptr - buf_base);
                if ((uintptr_t) ptr < buf_base || off + b.tiled_bytes > buf_size || off > (size_t) INT32_MAX) {
                    return false;
                }
                iov_out[i]    = { ptr, b.tiled_bytes };
                fd_out[i]     = fd;
                off_out[i]    = (int32_t) off;
                routes_out[i] = b.chunk_routes;
            }
            return true;
        }

        if (ref.pool_idx < 0 || (size_t) ref.pool_idx >= pf_delta_owned.size()) return false;
        const auto & dc = pf_delta_owned[(size_t) ref.pool_idx];
        if (!dc.buf || dc.fd < 0 || dc.group_id != dgid) return false;
        uint8_t * buf_base = (uint8_t *) ggml_backend_buffer_get_base(dc.buf);
        size_t off = (size_t) local * dg.expert_stride;
        for (size_t i = 0; i < n_fam; ++i) {
            const auto & b = st.bindings[st.pack_order[i]];
            if (!b.chunk_routes || !b.tiled_bytes || off + b.tiled_bytes > dc.bytes || off > (size_t) INT32_MAX) {
                return false;
            }
            iov_out[i]    = { buf_base + off, b.tiled_bytes };
            fd_out[i]     = dc.fd;
            off_out[i]    = (int32_t) off;
            routes_out[i] = b.chunk_routes;
            off += b.tiled_bytes;
        }
        return true;
    }

    // Preserve recently used prefill experts in the physically separate decode
    // window. The existing prewarm placement path republishes their mappings
    // when decode begins; no extra file reads or expert allocations are needed.
    // Called with the layer mutex held, after all shared-bank reads completed.
    void warm_from_prefill(layer_state & st, int layer, const std::vector<int32_t> & experts,
                           const std::vector<int32_t> & slots, int n_rows) {
        // Under shared zero-copy prefill routes, Decode hits are read in-place (not copied
        // into the prefill bank) and cold Decode slots are already filled directly from SSD.
        if (pf_shared_routes_active) return;
        const bool paging_layer = chunk_paging && pager && layer >= 0 && chunk_paging_pl((size_t) layer) >= 0;
        if (st.k8_missing && !paging_layer) return;
        // Copying into overlapping decode views would corrupt live prefill weights.
        if (st.dec_overlaps_prefill) return;
        const int rows = std::min(prefill_warm_rows(), n_rows);
        if (rows <= 0 || !shared_bank || decode_window <= 0 || st.dec_bindings.empty()) return;
        // Warm up to all currently backed cache slots on this layer (full window
        // when pre-allocated, or all resident chunks after a shrink).
        const int cache_capacity = st.window_width - prefetch_slots;
        int capacity = cache_capacity;
        if (paging_layer) {
            int backed_cache = 0;
            for (int s = 0; s < cache_capacity; ++s) {
                if (st.window_slot_backed(s)) ++backed_cache;
            }
            capacity = backed_cache;
        }
        const size_t ranks = experts.size() / n_rows;
        if (capacity <= 0 || ranks == 0 || experts.size() != slots.size()) return;
        if (st.manager && (st.manager->writers() || st.manager->pins())) return;

        using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
        struct family_copy { const binding * src; const binding * dst; size_t bytes; const std::vector<ggml_tensor *> * groups; };
        std::vector<family_copy> families;
        for (const auto & src : st.bindings) {
            auto dst = std::find_if(st.dec_bindings.begin(), st.dec_bindings.end(),
                [&](const binding & b) { return b.entry == src.entry; });
            if (dst == st.dec_bindings.end()) throw std::runtime_error("prefill warm family missing");
            auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(src.tensor->buffer));
            auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto pack = reg ? (pack_fn) ggml_backend_reg_get_proc_address(reg, src.entry->compact_q3k ?
                "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert") : nullptr;
            // This path is specific to the verified Hexagon tiled layout.
            if (!pack) return;
            if (src.tensor->type != dst->tensor->type || src.tensor->ne[0] != dst->tensor->ne[0] ||
                src.tensor->ne[1] != dst->tensor->ne[1] ||
                !ggml_backend_buffer_is_host_addressable(src.tensor->buffer) ||
                !ggml_backend_buffer_is_host_addressable(dst->tensor->buffer)) {
                throw std::runtime_error("prefill warm incompatible family");
            }
            const size_t bytes = pack(nullptr, nullptr, src.tensor->type, src.tensor->ne[0], src.tensor->ne[1]);
            if (!bytes) throw std::runtime_error("prefill warm unsupported type");
            const uintptr_t src_begin = (uintptr_t) src.tensor->data;
            const uintptr_t dst_begin = (uintptr_t) dst->tensor->data;
            if (src_begin < dst_begin + bytes * dst->tensor->ne[2] &&
                dst_begin < src_begin + bytes * src.tensor->ne[2]) {
                throw std::runtime_error("prefill and decode warm buffers overlap");
            }
            const int fam = std::min<int>((int) std::distance(st.dec_bindings.begin(), dst),
                                          (int) st.dec_bind_fams.size() - 1);
            const int fam_id = fam >= 0 ? st.dec_bind_fams[(size_t) fam] : -1;
            const std::vector<ggml_tensor *> * groups = nullptr;
            for (auto & a : window_arenas) {
                if (!a) continue;
                for (auto & ke : a->k8_entries) if (ke.il == (size_t) layer && ke.fam == fam_id) groups = &ke.peers;
            }
            families.push_back({ &src, &*dst, bytes, groups });
        }

        const int64_t start = now_ns();
        std::vector<prewarm_place> placed;
        size_t copied = 0, verified = 0;
        const bool verify = verify_slot_enabled();
        const char * rank_order = std::getenv("LLAMA_MOE_PREFILL_WARM_RANK_FIRST");
        const bool rank_first = rank_order && *rank_order && *rank_order != '0';
        struct warm_cand {
            int32_t expert;
            int32_t src_slot;
            uint32_t freq;
            uint32_t rank_score;
            int32_t last_row;
        };
        std::vector<warm_cand> cands;
        cands.reserve((size_t) std::min(n_expert, std::max(capacity, 1)));
        if (n_rows >= 512) {
            // Wide prefill chunk: rank experts by frequency across all `rows`
            // (breaking ties by higher-rank weight, then recency) so subsequent
            // chunks maximize RAM hits and steady-state decode starts hot.
            std::vector<warm_cand> stats_by_exp((size_t) n_expert, { -1, -1, 0, 0, -1 });
            const int row_begin = n_rows - rows;
            for (int row = row_begin; row < n_rows; ++row) {
                const size_t row_base = (size_t) row * ranks;
                for (size_t rank = 0; rank < ranks; ++rank) {
                    const size_t index = row_base + rank;
                    const int32_t expert = experts[index];
                    if (expert < 0 || expert >= n_expert) continue;
                    auto & st_e = stats_by_exp[(size_t) expert];
                    st_e.expert = expert;
                    st_e.src_slot = slots[index];
                    st_e.freq += 1;
                    st_e.rank_score += (uint32_t) (ranks - rank);
                    st_e.last_row = row;
                }
            }
            for (const auto & st_e : stats_by_exp) {
                if (st_e.freq > 0) {
                    cands.push_back(st_e);
                }
            }
            std::sort(cands.begin(), cands.end(), [](const warm_cand & a, const warm_cand & b) {
                if (a.freq != b.freq) return a.freq > b.freq;
                if (a.rank_score != b.rank_score) return a.rank_score > b.rank_score;
                if (a.last_row != b.last_row) return a.last_row > b.last_row;
                return a.expert < b.expert;
            });
        } else {
            // Slot selection only: required experts and routing weights are unchanged.
            // Default traversal preserves the previous reverse-row order exactly.
            std::vector<uint8_t> seen((size_t) n_expert, 0);
            for (size_t candidate = 0; candidate < (size_t) rows * ranks; ++candidate) {
                const int row = n_rows - 1 - (int) (rank_first ? candidate % rows : candidate / ranks);
                const size_t rank = rank_first ? candidate / rows : candidate % ranks;
                const size_t index = (size_t) row * ranks + rank;
                const int32_t expert = experts[index];
                if (expert < 0 || expert >= n_expert || seen[(size_t) expert]) continue;
                seen[(size_t) expert] = 1;
                cands.push_back({ expert, slots[index], 1, 0, row });
            }
        }
        struct warm_job {
            int expert;
            int src_slot;
            int dst_slot;
            llama_moe::slot_manager::result managed;
            moe_handoff_context ctx;
        };
        std::vector<warm_job> jobs;
        jobs.reserve((size_t) capacity);
        int32_t next_warm_slot = 0;
        for (const auto & cand : cands) {
                if ((int) placed.size() >= capacity) break;
                const int expert = cand.expert;
                const int src_slot = cand.src_slot;
                int dst_slot = (int) placed.size();
                if (st.shared_binding_base) {
                    while (next_warm_slot < capacity && !st.claim_physical_slot(next_warm_slot)) ++next_warm_slot;
                    if (next_warm_slot >= capacity) break;
                    dst_slot = next_warm_slot++;
                } else if (paging_layer && !st.manager) {
                    while (next_warm_slot < cache_capacity && !st.window_slot_backed(next_warm_slot)) ++next_warm_slot;
                    if (next_warm_slot >= cache_capacity) break;
                    dst_slot = next_warm_slot++;
                }
                llama_moe::slot_manager::result managed;
                auto warm_context = handoff_thread.context; warm_context.source = "prewarm"; warm_context.domain = "window";
                if (st.manager) {
                    managed = st.manager->acquire(expert, {graph_epoch, 0}, llama_moe::slot_manager::origin::prewarm, true);
                    if (!managed.request) continue;
                    dst_slot = managed.request.slot;
                    if (!managed.owner) { placed.push_back({layer, expert, dst_slot}); continue; }
                    trace_managed_claim(st, managed, warm_context);
                }
                for (const auto & family : families) {
                    if (src_slot < 0 || src_slot >= family.src->tensor->ne[2]) {
                        if (st.manager && managed.owner) finish_managed(st, managed.request, warm_context, false);
                        throw std::runtime_error("prefill warm slot out of range");
                    }
                    if (family.groups && family.groups->size() == (size_t) k8_backings) {
                        const int per = (int) (*family.groups)[0]->ne[2];
                        if (per <= 0 || dst_slot < 0 || (size_t) (dst_slot / per) >= family.groups->size()) {
                            if (st.manager && managed.owner) finish_managed(st, managed.request, warm_context, false);
                            throw std::runtime_error("prefill warm slot out of range");
                        }
                    } else if (dst_slot < 0 || dst_slot >= family.dst->tensor->ne[2]) {
                        if (st.manager && managed.owner) finish_managed(st, managed.request, warm_context, false);
                        throw std::runtime_error("prefill warm slot out of range");
                    }
                }
                jobs.push_back({ expert, src_slot, dst_slot, managed, warm_context });
                placed.push_back({ layer, expert, dst_slot });
        }

        auto dst_ptr_for = [&](const family_copy & family, int slot_idx) -> uint8_t * {
            if (family.groups && family.groups->size() == (size_t) k8_backings) {
                const int per = (int) (*family.groups)[0]->ne[2];
                return (uint8_t *) (*family.groups)[(size_t) (slot_idx / per)]->data +
                       (size_t) (slot_idx % per) * family.bytes;
            }
            return (uint8_t *) family.dst->tensor->data + (size_t) slot_idx * family.bytes;
        };

        const size_t n_jobs = jobs.size();
        const char * env_warm_th = std::getenv("LLAMA_MOE_PREFILL_WARM_THREADS");
        const int req_warm_th = (env_warm_th && *env_warm_th) ? std::atoi(env_warm_th) : 0;
        const int n_th = llama_moe::config::resolve_prefill_warm_threads(req_warm_th, moe_ssd_io_threads(), n_jobs);
        const char * env_warm_pace = std::getenv("LLAMA_MOE_PREFILL_WARM_PACE_US");
        const int warm_pace_us = (env_warm_pace && *env_warm_pace) ? std::max(0, std::atoi(env_warm_pace)) : 0;
        if (n_th > 1 && !verify) {
            std::atomic<size_t> next_job{0};
            auto work = [&]() {
                for (;;) {
                    const size_t ji = next_job.fetch_add(1, std::memory_order_relaxed);
                    if (ji >= n_jobs) break;
                    const auto & job = jobs[ji];
                    for (const auto & family : families) {
                        std::memcpy(dst_ptr_for(family, job.dst_slot),
                                    (uint8_t *) family.src->tensor->data + (size_t) job.src_slot * family.bytes,
                                    family.bytes);
                    }
                    if (warm_pace_us > 0 && n_rows >= 256 && ((ji + 1) & 3u) == 0) {
                        std::this_thread::sleep_for(std::chrono::microseconds(warm_pace_us));
                    }
                }
            };
            if (!warm_pool.run(n_th, work)) {
                std::vector<std::thread> workers;
                workers.reserve((size_t) n_th);
                for (int ti = 0; ti < n_th; ++ti) {
                    workers.emplace_back(work);
                }
                for (auto & w : workers) w.join();
            }
            for (const auto & family : families) copied += n_jobs * family.bytes;
            if (st.manager) {
                for (auto & job : jobs) {
                    finish_managed(st, job.managed.request, job.ctx, true);
                }
            }
        } else {
            size_t job_idx = 0;
            for (auto & job : jobs) {
                try {
                for (const auto & family : families) {
                    std::memcpy(dst_ptr_for(family, job.dst_slot),
                                (uint8_t *) family.src->tensor->data + (size_t) job.src_slot * family.bytes,
                                family.bytes);
                    copied += family.bytes;
                }
                if (verify) {
                    const char * packed_dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR");
                    if (!packed_dir || !*packed_dir || !st.dec_pack_ok || st.dec_pack_path.empty() ||
                        st.dec_pack_order.empty() || st.dec_pack_order.size() > 8 ||
                        st.dec_pack_order.size() != families.size()) {
                        throw std::runtime_error("prefill warm verification requires offline tiled experts");
                    }
                    struct iovec iov[8];
                    size_t stride = 0;
                    for (size_t i = 0; i < st.dec_pack_order.size(); ++i) {
                        const auto & dst = st.dec_bindings.at(st.dec_pack_order[i]);
                        const auto family = std::find_if(families.begin(), families.end(),
                            [&](const family_copy & f) { return f.dst == &dst; });
                        if (family == families.end()) throw std::runtime_error("prefill warm verification family missing");
                        iov[i] = { dst_ptr_for(*family, job.dst_slot), family->bytes };
                        stride += family->bytes;
                    }
                    const size_t slash = st.dec_pack_path.find_last_of("/");
                    const std::string path = std::string(packed_dir) + "/" +
                        st.dec_pack_path.substr(slash == std::string::npos ? 0 : slash + 1);
                    if (!verify_slot_bytes(path, (size_t) st.expert_to_pos.at((size_t) job.expert) * stride,
                                           iov, (int) st.dec_pack_order.size())) {
                        throw std::runtime_error("prefill warm destination verification failed");
                    }
                    verified += stride;
                }
                if (st.manager) finish_managed(st, job.managed.request, job.ctx, true);
                ++job_idx;
                if (warm_pace_us > 0 && !verify && n_rows >= 256 && (job_idx & 3u) == 0 && job_idx < n_jobs) {
                    std::this_thread::sleep_for(std::chrono::microseconds(warm_pace_us));
                }
                } catch (...) {
                    if (verify) moe_log("prefill-warm-verify: layer=%d copied=%zu verified=%zu bad=%zu",
                            layer, copied, verified, copied - verified);
                    if (st.manager && job.managed.owner) finish_managed(st, job.managed.request, job.ctx, false, std::current_exception());
                    throw;
                }
            }
        }
        prewarm_placed.erase(std::remove_if(prewarm_placed.begin(), prewarm_placed.end(),
            [&](const prewarm_place & p) { return p.layer == layer; }), prewarm_placed.end());
        prewarm_placed.insert(prewarm_placed.end(), placed.begin(), placed.end());
        prewarm_ready = !prewarm_placed.empty();
        moe_log("prefill-warm: layer=%d rows=%d rank_first=%d nth=%d experts=%zu copied=%.1fMiB wall=%.3fms",
                layer, rows, (int) rank_first, n_th, placed.size(), mib_of(copied), ms_of(now_ns() - start));
        if (verify) moe_log("prefill-warm-verify: layer=%d copied=%zu verified=%zu bad=%zu",
                layer, copied, verified, copied - verified);
    }

    lookahead_expert_prefetch::read_result install_prefetch_into_window(int layer, int32_t expert) {
        if (layer < 0 || layer >= (int) layers.size() || decode_window <= 0 || prefetch_slots <= 0) {
            return lookahead_expert_prefetch::read_result::skipped;
        }
        auto & st = layers[(size_t) layer];
        if (!st.enabled || expert < 0 || expert >= n_expert) {
            return lookahead_expert_prefetch::read_result::skipped;
        }
        // P2 实验：被整组释放的层没有窗口，预读必须跳过；否则会 claim 一个
        // slot 再走 window 读路径 → 空 order 抛异常，worker 吞掉后遗留 pending。
        if (st.slab_released) {
            return lookahead_expert_prefetch::read_result::skipped;
        }

        // 只在**预读暂存区** [window_start + c, window_start + c + K) 里分配。
        // 这一块每步重填，不参与跨 token 的 LRU 淘汰 —— 所以预读**不会**把缓存的
        // 条目换出去。这是「缓存 + 预读」并集覆盖的前提：
        //   预测到的专家已在缓存区 -> 白读（跳过，见下面的检查）
        //   不在缓存区 -> 读进暂存区，本层用时不落关键路径
        // 统一模式下预读可写在整层窗口里（见 prefetch_unified 的说明）。
        auto context = handoff_thread.context; context.io_id = handoff_trace.new_io_id();
        handoff_trace.emit("PF_CLAIM_WAIT", context, expert);
        int32_t slot = -1;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            handoff_trace.emit("PF_CLAIM_LOCKED", context, expert);
            slot = claim_slot_in_window(st, expert, /*cache_only=*/false, handoff_trace.enabled() ? &context : nullptr);
            handoff_trace.emit("PF_CLAIM_RESULT", context, expert, slot, slot >= 0 ? 1 : 0);
            if (slot >= 0) handoff_trace.emit("LEGACY_SLOT_CLAIM", context, expert, slot);
        }
        if (slot < 0) {
            return lookahead_expert_prefetch::read_result::skipped;
        }

        // 锁外读盘：这一步不再阻塞主线程。
        moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context, expert, slot);
        handoff_trace.emit("IO_OWNER", context, expert, slot, (int32_t) llama_moe::slot_manager::origin::prefetch);
        try { read_expert_directv(st, expert, slot, true); }
        catch (...) { handoff_trace.emit("LEGACY_SLOT_FAILED", context, expert, slot, -1); throw; }

        handoff_trace.emit("PF_PUBLISH_WAIT", context, expert, slot);
        std::lock_guard<std::mutex> lock(st.mutex);
        handoff_trace.emit("PF_PUBLISH_LOCKED", context, expert, slot);
        const bool published = publish_slot_in_window(st, expert, slot);
        handoff_trace.emit("PF_PUBLISH_RESULT", context, expert, slot, published ? 1 : 0);
        handoff_trace.emit(published ? "LEGACY_SLOT_READY" : "LEGACY_SLOT_DISCARDED", context, expert, slot);
        return published ? lookahead_expert_prefetch::read_result::published : lookahead_expert_prefetch::read_result::discarded;
    }

    /// ── 缓存预热（LLAMA_MOE_PREWARM）───────────────────────────────────
    ///
    /// 每轮生成开始时各层窗口都是空的（进窗口模式时整表清空 / park 后又清）。
    /// 预热把一张**静态表**（每层若干专家 id）读进各层 decode 窗口，让第一步不再是
    /// 「全 miss」。
    ///
    /// 关键：decode 窗口与 prefill 段**物理分离**（见 qwen35moe.cpp 的 base 布局），
    /// 所以只要在 prefill 之前把数据读进去，prefill 不会覆盖它，阶段切换时只需
    /// **重新发布映射**（`publish_prewarm_placed`，纯整数操作），不必重读盘。
    /// 这就是 App 侧「mmproj 卸载后、prefill 之前」调用 `prewarm_experts()` 的意义：
    /// 那笔读完全离开首 token 的关键路径。
    ///
    /// 三段式（与 install_prefetch_into_window 同构，但批量做）：
    ///   1. 认领：逐层持锁，给每个专家在**缓存区**找空位 / 淘汰最老的；
    ///   2. 读盘：不持任何层锁，用 io_threads 个线程并行读；
    ///   3. 发布：逐层持锁，并记下落位（层,专家,slot）供阶段切换重挂。
    ///
    /// `cur_layer` 的锁**已被调用方（process）持有**时传该层号；从公开 API 调用
    /// （此时不持任何层锁）传 -1。`std::mutex` 不可重入，再锁会自死锁。
    void prewarm_managed(int cur_layer) {
        if (!prewarm_enabled) return;
        struct item { int32_t layer; llama_moe::slot_manager::ticket request; std::exception_ptr error; };
        size_t count = 0;
        for (const auto & ids : prewarm_table) count += ids.size();
        std::vector<item> pending; pending.reserve(count);
        const uint64_t epoch = graph_epoch;
        for (size_t layer = 0; layer < layers.size() && layer < prewarm_table.size(); ++layer) {
            auto & st = layers[layer]; if (!st.manager) continue;
            auto claim = [&]() {
                for (int32_t expert : prewarm_table[layer]) {
                    const auto r = st.manager->acquire(expert, {epoch, 0}, llama_moe::slot_manager::origin::prewarm, true);
                    if (!r.owner) continue;
                    trace_managed_claim(st, r, {0, epoch, (int32_t) layer, 0, "prewarm", 0, "window"});
                    pending.push_back({(int32_t) layer, r.request, {}});
                }
            };
            if ((int) layer == cur_layer) claim();
            else { std::lock_guard<std::mutex> lock(st.mutex); claim(); }
        }
        std::atomic<size_t> next{0};
        auto read = [&]() {
            for (;;) {
                const size_t i = next.fetch_add(1, std::memory_order_relaxed); if (i >= pending.size()) return;
                auto & item = pending[i]; auto & st = layers[(size_t) item.layer];
                const auto context = handoff_request({0, epoch, item.layer, 0, "prewarm", 0, "window"}, item.request);
                moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context, item.request.expert, item.request.slot);
                handoff_trace.emit("IO_OWNER", context, item.request.expert, item.request.slot, (int32_t) llama_moe::slot_manager::origin::prewarm);
                try { ++manager_reads; ++manager_prewarm_reads; read_expert_directv(st, item.request.expert, item.request.slot, true); }
                catch (...) { item.error = std::current_exception(); }
            }
        };
        const int threads = std::max(1, std::min(moe_ssd_io_threads(), (int) pending.size()));
        if (threads == 1) read();
        else {
            bool pooled = false;
            try { pooled = io_pool.run(threads, read); }
            catch (...) { /* Submission did not start; retain synchronous fallback. */ }
            if (!pooled) {
            std::vector<std::thread> helpers;
            try { helpers.reserve((size_t) threads); for (int i = 0; i < threads; ++i) helpers.emplace_back(read); }
            catch (...) { read(); }
            for (auto & helper : helpers) helper.join();
            }
        }
        size_t completed = 0;
        for (auto & item : pending) {
            auto & st = layers[(size_t) item.layer];
            auto finish = [&]() {
                const auto context = handoff_request({0, epoch, item.layer, 0, "prewarm", 0, "window"}, item.request);
                if (finish_managed(st, item.request, context, !item.error, item.error) && !item.error) ++completed;
            };
            if (item.layer == cur_layer) finish(); else { std::lock_guard<std::mutex> lock(st.mutex); finish(); }
        }
        prewarm_ready = true;
        moe_log("managed-prewarm: requested=%zu own=%zu completed=%zu", count, pending.size(), completed);
    }

    void prewarm_windows(int cur_layer) {
        if (managers_active()) { prewarm_managed(cur_layer); return; }
        if (!prewarm_enabled || decode_window <= 0) {
            return;
        }
        const int64_t t0 = now_ns();
        struct flat { int layer; int32_t expert; int32_t slot; };

        std::vector<std::vector<std::pair<int32_t, int32_t>>> tasks(layers.size());
        size_t n_req = 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            if (il >= prewarm_table.size() || prewarm_table[il].empty()) {
                continue;
            }
            auto & st = layers[il];
            // PR: 已被整组释放的层（slab 实验）不再预热，否则会往已回收的窗口里写。
            if (!st.enabled || st.slab_released) {
                continue;
            }
            n_req += prewarm_table[il].size();
            auto claim_all = [&]() {
                for (int32_t e : prewarm_table[il]) {
                    const int32_t s = claim_slot_in_window(st, e, /*cache_only=*/true);
                    if (s >= 0) {
                        tasks[il].push_back({ e, s });
                    }
                }
            };
            if ((int) il == cur_layer) {
                claim_all();
            } else {
                std::lock_guard<std::mutex> lk(st.mutex);
                claim_all();
            }
        }

        std::vector<flat> q;
        for (size_t il = 0; il < tasks.size(); ++il) {
            for (const auto & t : tasks[il]) {
                q.push_back({ (int) il, t.first, t.second });
            }
        }
        const int n = (int) q.size();
        const int n_th = std::max(1, std::min(moe_ssd_io_threads(), n));
        std::atomic<int> next{0};
        std::atomic<int> n_read{0};
        std::atomic<int64_t> n_bytes{0};
        auto read_one = [&]() {
            for (;;) {
                const int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) {
                    break;
                }
                auto & st = layers[(size_t) q[i].layer];
                try {
                    read_expert_directv(st, q[i].expert, q[i].slot, true);
                    n_read.fetch_add(1, std::memory_order_relaxed);
                    n_bytes.fetch_add((int64_t) st.pack_bytes, std::memory_order_relaxed);
                } catch (...) {
                    q[i].slot = -1;
                }
            }
        };
        if (n > 0) {
            if (n_th == 1) {
                read_one();
            } else {
                std::vector<std::thread> th;
                th.reserve((size_t) n_th);
                for (int t = 0; t < n_th; ++t) {
                    th.emplace_back(read_one);
                }
                for (auto & h : th) {
                    h.join();
                }
            }
        }

        size_t n_pub = 0;
        std::vector<prewarm_place> placed;
        placed.reserve((size_t) n);
        for (size_t il = 0; il < tasks.size(); ++il) {
            if (tasks[il].empty()) {
                continue;
            }
            auto & st = layers[il];
            auto pub_all = [&]() {
                for (const auto & t : tasks[il]) {
                    if (t.second >= 0 && publish_slot_in_window(st, t.first, t.second)) {
                        placed.push_back({ (int32_t) il, t.first, t.second });
                        n_pub++;
                    }
                }
            };
            if ((int) il == cur_layer) {
                pub_all();
            } else {
                std::lock_guard<std::mutex> lk(st.mutex);
                pub_all();
            }
        }
        // 记下落位：阶段切换（prefill → decode）时用它们「重新发布」映射，不必重读盘。
        prewarm_placed = std::move(placed);
        prewarm_ready = !prewarm_placed.empty();

        moe_log("prewarm: 表 %zu 专家 -> 认领 %d / 读入 %d / 发布 %zu，%.1f MiB，wall=%.1f ms "
                "(%d 线程，缓存区)",
                n_req, n, (int) n_read.load(), n_pub,
                (double) n_bytes.load() / (1024.0 * 1024.0), ms_of(now_ns() - t0), n_th);
    }

    /// 阶段切换（prefill → decode）时用预热落位记录**重新发布**映射。
    ///
    /// 数据本身还在（decode 段与 prefill 段物理分离），只是切换时映射表被清了 ——
    /// 所以这里纯整数操作、不读盘。`cur_layer` 的锁已由调用方持有（同 prewarm_windows）。
    void publish_prewarm_placed(int cur_layer) {
        if (managers_active()) return; // trusted physical Residents already belong to the authority
        for (const auto & p : prewarm_placed) {
            if (p.layer < 0 || p.layer >= (int) layers.size()) {
                continue;
            }
            auto & st = layers[(size_t) p.layer];
            if (!st.enabled) {
                continue;
            }
            if (p.expert < 0 || p.expert >= n_expert ||
                p.slot < 0 || p.slot >= (int32_t) st.slot_to_expert.size()) {
                continue;
            }
            auto do_pub = [&]() {
                if (st.shared_binding_base) {
                    const int32_t group = p.slot / st.k8_group_width;
                    const auto * physical = st.shared_chunks.at((size_t) group);
                    if (!physical || physical->owners[(size_t) (p.slot % st.k8_group_width)].load() !=
                                     st.shared_binding_base + group) return;
                }
                // 刚清过映射（全部 kSlotFree），这里直接登记。
                // 若该 slot/专家已被占用（理论上不会），跳过以免制造冲突。
                if (st.slot_to_expert[(size_t) p.slot] == kSlotFree &&
                    st.expert_to_slot[(size_t) p.expert] < 0) {
                    st.slot_to_expert[(size_t) p.slot] = p.expert;
                    st.expert_to_slot[(size_t) p.expert] = p.slot;
                    st.slot_age[(size_t) p.slot] = st.touch_age();
                }
            };
            if ((int) p.layer == cur_layer) {
                do_pub();
            } else {
                std::lock_guard<std::mutex> lk(st.mutex);
                do_pub();
            }
        }
    }

    /// 公开入口（`llama_moe_prewarm_experts`）：把静态表读进各层 decode 窗口并登记映射。
    /// 在 prefill 之前、空闲期调用（App：mmproj 卸载后）。调用期间不得有 decode 在飞。
    void prewarm_experts() {
        // Prefill will overwrite the overlapped storage. Static warming, if
        // requested, is deferred until window entry after prefill has completed.
        if (model.moe_phase_reuse()) return;
        if (!prewarm_enabled) {
            return;
        }
        if (managers_active()) lookahead.drain();
        drain_prefill_workers(true);
        prewarm_windows(-1);   // -1 = 不持任何层锁，全部自取
    }

    /// 决定 decode 缓存的窗口宽度，并把结果打出来。
    ///
    /// 为什么 prefill 用不了窗口：实测 prefill 一层要用 105~215 个专家（`unique/l`），
    /// 而窗口只有 bank/40 个 slot，根本装不下。所以 prefill 必须保持「整块 bank + 逐层清空」，
    /// decode 才切窗口 —— 两者是天然分离的阶段，在 `process()` 里按 `n_tokens == 1` 切换。
    void resolve_decode_window() {
        const char * s = std::getenv("LLAMA_MOE_DECODE_WINDOW");
        if (!s || !*s) {
            moe_log("decode-cache: off（设 LLAMA_MOE_DECODE_WINDOW 开启，留空=按 bank 自动取最大）");
            return;
        }
        if (!shared_bank) {
            moe_log("decode-cache: off（仅共享 bank 模式支持按层窗口）");
            return;
        }
        // 窗口宽度以**模型侧**为唯一来源（`moe_decode_window()`）。
        // 模型加载时按它建了张量布局，运行时若自己另算一遍就会对不上 ——
        // 而且旧的上限（bank / 层数）属于共享张量方案，现在不再成立：
        // 每层有自己的张量，c 只受 RAM 和 ne[2] <= 1024 约束。
        const int32_t want = model.moe_decode_window();
        if (want < 1) {
            moe_log("decode-cache: off（模型侧未开启窗口）");
            return;
        }
        decode_window = want;
        // 预读暂存区大小 = 预读深度（K）。没开预读就是 0，等于退回「只有缓存区」。
        prefetch_slots = lookahead.enabled ? std::max(0, (int32_t) lookahead.depth) : 0;
        if (dynamic_window) {
            configured_prefetch = prefetch_slots;
        }
        {
            // 默认统一 LRU：预读与主路径共用整个窗口 (c+K)。
            // `LLAMA_MOE_PREFETCH_UNIFIED=0` 退回分区模式（只作 A/B 用）。
            const char * u = std::getenv("LLAMA_MOE_PREFETCH_UNIFIED");
            prefetch_unified = !(u && *u && *u == '0');
            moe_log("decode-cache: %s（窗口 %d slot，K=%d）",
                    prefetch_unified ? "预读与缓存共用一个 LRU 窗口" : "预读/缓存分区",
                    (int) (decode_window + prefetch_slots), (int) prefetch_slots);
        }

        // 各层窗口起点**不再是 il*c** —— 现在每层有自己的 decode 张量
        // （base 上的 view），它的 slot 空间就是 [0, 宽度)，所以起点恒为 0。
        // 这一点让运行时更简单：层间天然不冲突。
        //
        // **宽度按层**：模型侧已按 LLAMA_MOE_LAYER_WINDOWS 建好布局（base 容量是
        // 各层宽度之和），这里必须用**同一份**数据，否则张量对不上。
        {
            const std::vector<int32_t> per_layer_c = model.moe_layer_windows();
            layer_width.assign(layers.size(), 0);
            int32_t max_c = 0;
            for (size_t il = 0; il < layers.size(); ++il) {
                if (!layers[il].enabled) {
                    layers[il].window_start = 0;
                    layers[il].window_width = 0;
                    layer_width[il] = 0;
                    continue;
                }
                const int32_t c_il = il < per_layer_c.size() ? per_layer_c[il] : decode_window;
                max_c = std::max(max_c, c_il);
                const int32_t w = c_il + prefetch_slots;
                layers[il].window_start = 0;
                layers[il].window_width = w;
                // Runtime metadata must cover both the prefill bank and the
                // complete per-layer cache/prefetch window.
                const size_t capacity = (size_t) std::max(n_slots, w);
                layers[il].slot_to_expert.resize(capacity, kSlotFree);
                layers[il].slot_age.resize(capacity, 0);
                layer_width[il] = w;
            }
            // 打印一下分布，确认按层生效
            std::string dist;
            for (size_t il = 0; il < layer_width.size() && il < 6; ++il) {
                dist += format("%zu:%d ", il, (int) layer_width[il]);
            }
            moe_log("decode-cache: 按层宽度 %s（前几层 %s）",
                    (getenv("LLAMA_MOE_LAYER_WINDOWS") ? "on" : "off（均匀）"), dist.c_str());
            // Keep the public/runtime "window width" equal to the maximum cache
            // width, not the env default, when LLAMA_MOE_LAYER_WINDOWS is used.
            if (max_c > 0) {
                decode_window = max_c;
            }
            moe_log("decode-cache: effective max window %d slot（c=%d K=%d）",
                    (int) (decode_window + prefetch_slots), (int) decode_window,
                    (int) prefetch_slots);
        }

        // ── 窗口覆盖多大的批宽 ──────────────────────────────────────────────
        //
        // 单 token decode 之外，投机验证（DSpark）也会送进批宽 = n_max+1 的小批次。
        // 让它们走窗口，吃的是**跨轮**的专家复用（连续解码同一段文本，路由高度重合）。
        // 上限由**容量**决定：必须保证「该批宽在最坏情况下的专家并集」装得进缓存区。
        //   最坏并集 = min(行数 × top-k, n_expert)——每行最多 top-k 个，全库只有 n_expert 个。
        //
        // 取**各层里最窄的那个**来夹：窗口可逐层不同（LLAMA_MOE_LAYER_WINDOWS），
        // 夹紧必须对最窄的层也成立，否则那一层会在 process() 里抛异常。
        {
            const char * rows_env = std::getenv("LLAMA_MOE_WINDOW_MAX_ROWS");
            const int32_t rows_want = std::max(1, rows_env && *rows_env ? atoi(rows_env) : 1);

            int32_t cache_min = 0;
            for (size_t il = 0; il < layer_width.size() && il < layers.size(); ++il) {
                if (!layers[il].enabled || layer_width[il] <= 0) {
                    continue;
                }
                // A unified LRU still contains slots claimed by in-flight
                // prefetch reads. Demand allocation cannot evict kSlotPending,
                // so reserve that capacity when bounding a graph's worst-case
                // expert union, just as in the partitioned layout.
                const int32_t usable = layer_width[il] - prefetch_slots;
                if (usable > 0 && (cache_min == 0 || usable < cache_min)) {
                    cache_min = usable;
                }
            }
            if (cache_min <= 0) {
                cache_min = decode_window;
            }

            const int32_t n_used = (int32_t) model.hparams.n_expert_used;
            int32_t rows = rows_want;
            while (rows > 1 && cache_min < std::min(rows * n_used, n_expert)) {
                rows--;
            }
            // 图侧硬约束：批宽必须 < 32，否则 mul_mat_id 寻址不到每层 `.dec` 视图。
            rows = std::min(rows, llama_moe::kWindowMaxRowsGraphLimit);
            window_max_rows = rows;

            if (rows != rows_want) {
                moe_log("decode-cache: 缓存区只有 %d 格，装不下 %d 行的最坏并集（%d），"
                        "窗口适用的批宽从 %d 夹到 %d",
                        (int) cache_min, (int) rows_want,
                        (int) std::min(rows_want * n_used, n_expert), (int) rows_want, (int) rows);
            }
            moe_log("decode-cache: 窗口覆盖批宽 1..%d%s", (int) window_max_rows,
                    window_max_rows > 1 ? "（投机验证也走窗口）" : "（只服务单 token decode）");
        }

        // 预读**保留**，并改成写进目标层自己的窗口（见 install_prefetch_into_window）。
        //
        // 为什么不关掉它：预读的字节是在上一层计算期间并发读的，只要
        // `预读字节 / 带宽 <= 单层计算时间` 就完全被隐藏 —— 那部分是白赚的。
        // 真正加在耗时上的是**关键路径**字节（卡住下一层开始的那些）。
        // 缓存的另一个作用正是把预读从「超出预算、部分暴露」压回「完全隐藏」：
        //   无缓存 depth 8: 预读 14.2 MiB/层 → 8.2ms > 6ms 预算  ❌
        //   缓存 24 + K=8 : 预读 6.6 MiB/层 → 3.8ms < 6ms 预算  ✅
        // 所以两者是互补的，不该二选一。
        if (lookahead.enabled && !lookahead.window_mode) {
            lookahead.window_mode = true;
            moe_log("decode-cache: 预读保留，改为写进目标层窗口（depth=%d）",
                    (int) lookahead.depth);
        }

        const int32_t n_moe_layers = model.moe_experts_layer_count();
        const size_t total = (size_t) decode_window * (size_t) n_moe_layers;
        moe_log("decode-cache: on cache=%d + prefetch=%d slots/layer × %d 层 = %zu slots "
                "(%.0f MiB，%s)",
                (int) decode_window, (int) prefetch_slots, (int) n_moe_layers, total,
                (double) total * (double) layers[0].pack_bytes / 1024.0 / 1024.0,
                dynamic_window ? "独立 decode arena（prefill bank 常驻）"
                               : format("与 %d-slot 的 prefill 共享 bank 同处一块 base", (int) n_slots).c_str());
    }

    /// 本批 demand 能用的槽数 —— 与 process() 里 `alloc_hi - alloc_lo` **同一条公式**：
    /// 统一 LRU 用整层窗口 (c+K)，分区模式只有缓存区 c。
    /// （在 process() 里它就是 capacity；这里只是给 init 的静态夹紧复用同一份定义。）
    int32_t demand_capacity(const layer_state & st) const {
        const int32_t w = st.window_width > 0 ? st.window_width : decode_window + prefetch_slots;
        return prefetch_unified ? w : std::max<int32_t>(0, w - prefetch_slots);
    }

    /// `LLAMA_MOE_LIVE_UNION=1` 的 init 段：把窗口批宽放宽到「最坏并集仍装得进
    /// **物理**窗口」的最大值。
    ///
    /// 旧夹紧（resolve_decode_window 里那个 while）用的是缓存区 `c = 窗口 - K`，
    /// 等于把预读暂存 K 当成**静态预留**扣掉。但 K 只是**在途上限**：实际在途的
    /// 预读写者通常 0~2 个，而且运行期可以让它们让位（见 live_union_admit）。
    /// W24/K8 下旧夹紧把 4 行判成 3 行（4×8=32 > 24），4 行 verify 整批掉到 bank
    /// （实测 8.0 t/s vs 16.1@W32）；按物理 32 算则 4 行成立，且最坏并集 32 ≤ 32。
    ///
    /// 必须满足的不变量（docs/live-union.md 里也写了）：
    ///   min(rows_want, R) × top_k（再与 n_expert 取小）+ pins_max
    ///       <= min over enabled layers of (demand_capacity(il) - pins(il))
    /// 于是每层 |U| + pins <= capacity 恒成立（|U| 只会比最坏并集小），
    /// 所以窗口批次上「装不下」不可达 —— 这也正是**不允许**在运行期临时改槽空间的
    /// 原因：图已经按每层 `.dec` 张量建好了，改槽段就会读错专家权重。
    void resolve_live_union_rows() {
        // 只在 **managed 路径**（slot manager + 无 MATMUL_SPLIT）下放宽。
        // legacy 路径的 deferred 分配不按专家去重（同一专家跨行会各占一个槽，见 process()
        // 的 kSlotPending 分支），准入若用去重并集 |U| 会低估真实物理占用 —— 例如
        // W24/K8=32、4 行 top8、split4：|U|=20 但实际分配 16+4*4=32 槽。
        // 因此 legacy 保持旧的保守夹紧（rows × top_k 原始位置数）。
        if (!moe_live_union_enabled() || !slot_manager_enabled() ||
            decode_window <= 0 || matmul_split > 0) {
            live_union_active = false;
            return;
        }
        const char * rows_env = std::getenv("LLAMA_MOE_WINDOW_MAX_ROWS");
        const int32_t rows_want = std::max(1, rows_env && *rows_env ? std::atoi(rows_env) : 1);
        const int32_t n_used = (int32_t) model.hparams.n_expert_used;

        int32_t cap_min = INT32_MAX, pins_max = 0;
        bool any_layer = false;
        for (size_t il = 0; il < layers.size() && il < layer_width.size(); ++il) {
            const auto & st = layers[il];
            if (!st.enabled || layer_width[il] <= 0) {
                continue;
            }
            any_layer = true;
            // 常驻 pin（PREWARM）永远不淘汰，必须先扣掉它们才谈得上最坏并集。
            // 只有 unified 模型把 pins 从整窗容量里扣；split 模型仍用 cache 区，
            // pin+worst 由 slot_manager 的 per-layer 闸门负责。
            const int32_t pins = (int32_t) std::count(st.pinned_experts.begin(), st.pinned_experts.end(), (uint8_t) 1);
            const int32_t capacity = prefetch_unified ? demand_capacity(st) - pins : demand_capacity(st);
            cap_min  = std::min(cap_min, capacity);
            pins_max = std::max(pins_max, pins);
        }
        if (!any_layer) {
            live_union_active = false;
            return;
        }
        if (cap_min <= 0) {
            if (prefetch_unified) {
                // 例如被缩小的层全部是 pins：最坏并集只剩 0 个非 pin 槽，但 1 行
                // 仍可安全跑（|U| 只由 pins 构成）；不能关掉 live-union，否则
                // init 会按 cache 闸门拒绝并整窗掉到 bank-only。
                window_max_rows = 1;
                live_union_active = true;
                moe_log("live-union: 1 row（min capacity=%d, pins=%d）", (int) cap_min, (int) pins_max);
                return;
            }
            moe_log("live-union: off（没有可用的窗口容量：min=%d, pins=%d）",
                    any_layer ? (int) cap_min : 0, (int) pins_max);
            live_union_active = false;
            return;
        }

        // 纯函数（src/llama-moe-live-union.h）：最坏并集仍装得进 cap_min 的最大批宽。
        const int32_t rows = llama_moe::live_union_max_rows(rows_want, n_used, n_expert, cap_min);
        const int32_t prev = window_max_rows;
        if (rows <= prev) {
            if (live_union_active && rows < prev) {
                // Capacity shrank after a release/pool resize and the pin-aware
                // bound is now tighter than the freshly recomputed legacy cap:
                // lower the published width instead of keeping stale rows.
                window_max_rows = rows;
                moe_log("live-union: lower 窗口批宽 %d -> %d（物理容量 min=%d − pins=%d）",
                        (int) prev, (int) rows, (int) cap_min + (int) pins_max, (int) pins_max);
            } else {
                moe_log("live-union: off（物理容量 min=%d − pins=%d 只够 %d 行（最坏并集 %d），"
                        "不比旧夹紧 %d 宽；保持原样）",
                        (int) cap_min + (int) pins_max, (int) pins_max, (int) rows,
                        (int) std::min(rows * n_used, n_expert), (int) prev);
            }
            return;
        }
        window_max_rows = rows;
        live_union_active = true;
        // 注意日志顺序：`decode-cache: 窗口覆盖批宽 1..N` 是**夹紧后、放宽前**打的
        // （那时 pins 还不知道），所以这里必须明确说"覆盖上面那行"，否则读者会
        // 以为 4 行仍然走 bank。
        moe_log("live-union: on 窗口批宽 1..%d（覆盖上面 decode-cache 的 1..%d；"
                "物理宽度 min=%d，pins=%d，最坏并集 %d；运行期按本批实际并集复核）",
                (int) window_max_rows, (int) prev, (int) cap_min + (int) pins_max, (int) pins_max,
                (int) std::min(rows * n_used, n_expert));
    }

    ~impl() {
        prefill_warm_stop();
        prefill_pf_stop();
        if (direct_prefetch) lookahead.stop();
        if (cur.n_layers > 0) {
            flush_ubatch(cur.n_tokens <= 1 ? "decode" : "prefill",
                cur.n_tokens <= 1 ? n_decode_step : n_prefill_ubatch);
        }
        if (prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
            prefill_pf_submitted.load(std::memory_order_relaxed) > 0 ||
            pf_zero_copy_hits.load(std::memory_order_relaxed) > 0) {
            moe_log("prefill-accel-summary: dec_ram_hits=%llu (%.1f MiB) zero_copy_hits=%llu (%.1f MiB) "
                    "cold_fills=%llu delta_streamed=%llu pf_submitted=%llu pf_hits=%llu",
                    (unsigned long long) prefill_ram_hits.load(std::memory_order_relaxed),
                    (double) prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) pf_zero_copy_hits.load(std::memory_order_relaxed),
                    (double) pf_zero_copy_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) pf_direct_cold_fills.load(std::memory_order_relaxed),
                    (unsigned long long) pf_delta_streamed.load(std::memory_order_relaxed),
                    (unsigned long long) prefill_pf_submitted.load(std::memory_order_relaxed),
                    (unsigned long long) prefill_pf_hits.load(std::memory_order_relaxed));
        }
        teardown_shared_pf_routes();
        if (dynamic_window) {
            clear_model_dec_pointers();
        }
        lookahead.report();
        if (direct_buft) {
            moe_log("baseless-direct: direct_hits=%zu prefetched=%zu", direct_hits, packed_prefetched);
            for (auto & kv : packed_chunks) {
                auto buf = kv.second.buffer.get();
                if (!buf) continue;
                auto procs = lookup_fixedva_procs(buf);
                if (!procs.ext_unmap || !procs.ext_unmap(buf)) kv.second.buffer.release();
            }
        }
        if (direct_buft) moe_log("baseless-backing: allocation_failures=%u mapping_failures=%u fd_failures=%u",
                packed_backing_failures, packed_mapping_failures, packed_fd_failures);
        if (global_slots) moe_log("baseless-growth: low_memory=%u allocation_failures=%u allocation_ms=%.1f target=%zu auto_target=%zu",
                packed_growth_low_memory, packed_growth_alloc_failures, packed_growth_alloc_us / 1e3,
                size_t(packed_target), size_t(packed_auto_target));
        if (global_slots) moe_log("baseless-pool: chunks=%zu bytes=%zu hits=%llu misses=%llu restore_ms=%.1f store_ms=%.1f lock_wait_ms=%.1f", packed_chunks.size(),
                packed_chunks.size() * packed_chunk_bytes, (unsigned long long) packed_hits, (unsigned long long) packed_misses,
                packed_restore_ns / 1e6, packed_store_ns / 1e6, packed_wait_ns / 1e6);
        moe_log("cache-summary: scope=all_graphs_including_initialization "
                "window_unique=%llu window_hit=%llu window_miss=%llu "
                "bank_unique=%llu bank_miss=%llu",
                (unsigned long long) window_unique,
                (unsigned long long) (window_unique - window_miss),
                (unsigned long long) window_miss,
                (unsigned long long) bank_unique,
                (unsigned long long) bank_miss);
        if (miss_pos_steps > 0) {
            std::string s;
            for (int i = 0; i < 16; ++i) {
                if (miss_pos[i] == 0 && i >= 8) break;
                s += format("%d:%.2f ", i, (double) miss_pos[i] / (double) miss_pos_steps);
            }
            moe_log("miss position (score order, avg over %llu steps): %s",
                    (unsigned long long) miss_pos_steps, s.c_str());
        }
        if (miss_per_layer_steps > 0 && decode_window > 0) {
            // 逐层 miss 分布：判断「每层都有几个」还是「少数层很多」。
            std::string s;
            for (size_t il = 0; il < miss_per_layer.size(); ++il) {
                if (miss_per_layer[il] == 0) continue;
                s += format("%zu:%.2f ", il, (double) miss_per_layer[il] / (double) miss_per_layer_steps);
            }
            moe_log("miss/layer (avg over %llu steps): %s",
                    (unsigned long long) miss_per_layer_steps, s.c_str());
        }
        {
            std::string s;
            for (int k = 1; k <= 8; ++k) {
                if (recall_pred[k] == 0) continue;
                s += format("k=%d:%.1f%%(%llu/%llu) ", k,
                            100.0 * (double) recall_hit[k] / (double) recall_pred[k],
                            (unsigned long long) recall_hit[k],
                            (unsigned long long) recall_pred[k]);
            }
            if (!s.empty()) {
                moe_log("horizon-recall: %s", s.c_str());
            }
        }
        lookahead.stop();
        if (dynamic_window) {
            // The claim must cover the whole lifetime: workers are joined and
            // the arena is released before another context may claim the model.
            free_arenas();
            model.moe_release_dynamic_context();
        }
        if (io_budget) io_budget->close();
        const auto admission = io_budget ? io_budget->snapshot() : llama_moe::io_admission::statistics{};
        moe_log("io-budget-summary: enabled=%d limit=%u scope=ready-window peak=%u grants=%llu releases=%llu cancelled=%llu "
                "boosted=%llu demand_grants=%llu needed_grants=%llu background_grants=%llu active_final=%u waiters_final=%u",
                (int) (io_budget != nullptr), io_budget ? expert_io_budget() : 0, admission.peak,
                (unsigned long long) admission.grants, (unsigned long long) admission.releases,
                (unsigned long long) admission.cancelled, (unsigned long long) admission.boosted,
                (unsigned long long) admission.demand_grants, (unsigned long long) admission.needed_grants,
                (unsigned long long) admission.background_grants, admission.active, admission.waiting);
        lookahead.report_completed();
        llama_moe::slot_manager::probation_counters probation;
        for (const auto & st : layers) if (st.manager) {
            const auto counts = st.manager->probation_stats();
            probation.promotions += counts.promotions; probation.demand_victims += counts.demand_victims;
        }
        moe_log("pf-probation-summary: enabled=%d promotions=%llu demand_victims=%llu",
                (int) pf_probation, (unsigned long long) probation.promotions, (unsigned long long) probation.demand_victims);
        moe_log("h1-front-summary: enabled=%d eligible=%llu attempted=%llu candidate_ids=%llu",
                (int) h1_front, (unsigned long long) h1_front_eligible,
                (unsigned long long) h1_front_attempted, (unsigned long long) h1_front_candidate_ids);
        moe_log("slot-manager-summary: enabled=%d requested=%d coalesced=%llu promoted=%llu joined=%llu reused=%llu "
                "reads=%llu evicted=%llu stale_tasks=%llu failed=%llu own_reads=%llu retry_reads=%llu pf_reads=%llu prewarm_reads=%llu quota_skipped=%llu capacity_skipped=%llu",
                (int) managers_active(), (int) slot_manager_enabled(),
                (unsigned long long) manager_coalesced.load(), (unsigned long long) manager_promoted.load(),
                (unsigned long long) manager_joined.load(), (unsigned long long) manager_reused.load(),
                (unsigned long long) manager_reads.load(), (unsigned long long) manager_evicted.load(),
                (unsigned long long) manager_stale.load(), (unsigned long long) manager_failed.load(),
                (unsigned long long) manager_demand_reads.load(), (unsigned long long) manager_retry_reads.load(),
                (unsigned long long) manager_prefetch_reads.load(), (unsigned long long) manager_prewarm_reads.load(),
                (unsigned long long) manager_quota_skipped.load(), (unsigned long long) manager_capacity_skipped.load());
        if (live_union_active) {
            moe_log("live-union-summary: decisions=%llu window=%llu evict=%llu yield=%llu bank=%llu",
                    (unsigned long long) lu_decisions.load(), (unsigned long long) lu_window.load(),
                    (unsigned long long) lu_evict.load(), (unsigned long long) lu_yield.load(),
                    (unsigned long long) lu_bank.load());
        }
        handoff_trace.flush();
        if (g_n_horizon_clamped.load()) {
            moe_log("horizon-clamp-summary: 本 runtime 累计夹紧 %llu 次（可见日志条数≠实际次数）",
                    (unsigned long long) g_n_horizon_clamped.load());
        }
        if (n_verify_ok.load() || n_verify_bad.load() || n_slot_collision.load()) {
            moe_log("verify-slot: ok=%llu bad=%llu slot_collision=%llu",
                    (unsigned long long) n_verify_ok.load(),
                    (unsigned long long) n_verify_bad.load(),
                    (unsigned long long) n_slot_collision.load());
        }
        moe_log("io-summary: scope=all_graphs_including_initialization_and_prefetch "
                "requested_bytes=%llu span_requests=%llu",
                (unsigned long long) io_bytes_all.load(std::memory_order_relaxed),
                (unsigned long long) io_calls_all.load(std::memory_order_relaxed));
        log_io("final");
        report_merge();
        if (sweep_fp) {
            fclose(sweep_fp);
            sweep_fp = nullptr;
        }
        for (const auto & item : fds) {
#ifdef _WIN32
            _close(item.second);
#else
            close(item.second);
#endif
        }
        for (const auto & item : buffered_fds) {
#ifdef _WIN32
            _close(item.second);
#else
            close(item.second);
#endif
        }
    }

    void bind(layer_state & state, ggml_tensor * tensor, int32_t expect_slots,
              std::vector<binding> * out = nullptr) {
        if (!tensor) {
            return;
        }
        auto k8it = k8_base.find(tensor);
        if (k8it != k8_base.end()) {
            tensor = k8it->second;
        }
        const auto * entry = model.moe_experts_entry(ggml_get_name(tensor));
        if (!entry) {
            throw std::runtime_error(format("missing experts entry for tensor '%s'", ggml_get_name(tensor)));
        }
        // prefill/bank bind（out == nullptr）要求**精确相等**：bank 张量宽度必须等于
        // n_slots。不能只判 ">=" —— 若 env 在 model load 与 context 之间被改过，
        // 宽张量会被静默当成窄窗用（TOCTOU 静默窄窗）。
        // decode bind（out != nullptr）才允许张量比 expect 宽（模型按 c+K 建、运行时
        // 窗口只覆盖前 expect 个 slot），并打一次性 WINDOW-K-MISMATCH 诊断。
        if (!k8_bind_active) {
            const bool decode_bind = out != nullptr;
            const int64_t ne2 = tensor->ne[2];
            const size_t nbytes = ggml_nbytes(tensor);
            const size_t want_bytes = entry->bytes_per_expert * (size_t) expect_slots;
            const bool exact = ne2 == (int64_t) expect_slots && nbytes == want_bytes;
            const bool wide_ok = decode_bind && ne2 > (int64_t) expect_slots && nbytes >= want_bytes;
            if (!exact && !wide_ok) {
                throw std::runtime_error(format("invalid virtual slot tensor '%s'", ggml_get_name(tensor)));
            }
            if (!exact) {
                static std::atomic<bool> mismatch_logged{false};
                if (!mismatch_logged.exchange(true, std::memory_order_relaxed)) {
                    moe_log("WINDOW-K-MISMATCH tensor=%s ne2=%lld expect=%d nbytes=%zu want=%zu: "
                            "decode window covers first %d slots only (model K vs runtime K mismatch?)",
                            ggml_get_name(tensor), (long long) ne2, (int) expect_slots,
                            nbytes, want_bytes, (int) expect_slots);
                }
            }
        }
        size_t tiled_bytes = 0;
        if (tensor->buffer) {
            auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            using slot_size_fn = size_t (*)(const ggml_tensor *);
            auto slot_size = reg ? (slot_size_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_expert_slot_size") : nullptr;
            if (slot_size) {
                tiled_bytes = slot_size(tensor);
            } else if (reg) {
                using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
                auto pack = (pack_fn) ggml_backend_reg_get_proc_address(reg, entry->compact_q3k ?
                    "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert");
                if (pack) {
                    tiled_bytes = pack(nullptr, nullptr, tensor->type, tensor->ne[0], tensor->ne[1]);
                }
            }
        }
        if (const char * dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR"); dir && *dir && !tiled_bytes) {
            throw std::runtime_error(format("backend cannot bind offline tiled expert tensor '%s'", ggml_get_name(tensor)));
        }
        (out ? *out : state.bindings).push_back({ tensor, entry, tiled_bytes });
    }

    static tiled_span get_tiled_span(const std::vector<binding> & bindings, const std::vector<size_t> & order,
                                     const std::string & raw_path) {
        const char * dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR");
        if (!dir || !*dir || bindings.empty()) {
            return {};
        }
        if (raw_path.empty() || bindings.size() > 8) {
            throw std::runtime_error("invalid offline tiled expert families");
        }
        tiled_span result;
        result.index = bindings.front().entry->packed.get();
        for (const auto & b : bindings) {
            if (b.entry->packed.get() != result.index) {
                throw std::runtime_error("offline tiled expert families use different checksum indexes");
            }
            if (b.tiled_bytes > SIZE_MAX - result.stride) {
                throw std::runtime_error("offline tiled expert stride overflows");
            }
            result.stride += b.tiled_bytes;
        }
        if (result.index) {
            size_t offset = 0;
            for (const size_t i : order) {
                const auto & entry = *bindings[i].entry;
                if (entry.offset != offset) {
                    throw std::runtime_error("offline tiled expert families are not contiguous in the manifest");
                }
                offset += entry.bytes_per_expert;
            }
            if (offset != bindings.front().entry->expert_stride) {
                throw std::runtime_error("offline tiled expert families do not cover the manifest record");
            }
            if (result.stride != result.index->stride) {
                throw std::runtime_error("offline tiled expert stride disagrees with its checksum index");
            }
            result.path = raw_path;
        } else {
            const size_t slash = raw_path.find_last_of("/\\");
            result.path = std::string(dir) + "/" + raw_path.substr(slash == std::string::npos ? 0 : slash + 1);
        }
        return result;
    }

    using pack_out = layer_state;

    static void finalize_pack(std::vector<binding> & bindings, std::vector<size_t> & order,
                              bool & ok, size_t & base, size_t & stride, std::string & path) {
        ok = false;
        if (bindings.empty()) {
            return;
        }
        const std::string & p = bindings[0].entry->path;
        const size_t st = bindings[0].entry->expert_stride;
        if (st == 0) {
            return;
        }
        size_t min_off = (size_t) -1;
        size_t max_end = 0;
        for (const auto & b : bindings) {
            if (b.entry->path != p || b.entry->expert_stride != st) {
                return;
            }
            min_off = std::min(min_off, b.entry->offset);
            max_end = std::max(max_end, b.entry->offset + b.entry->bytes_per_expert);
        }
        if (min_off == (size_t) -1 || max_end <= min_off || (max_end - min_off) > st) {
            return;
        }
        for (const auto & b : bindings) {
            if (b.entry->offset < min_off) {
                return;
            }
            if ((b.entry->offset - min_off) + b.entry->bytes_per_expert > st) {
                return;
            }
        }
        ok = true;
        base = min_off;
        stride = st;
        path = p;

        order.resize(bindings.size());
        for (size_t i = 0; i < bindings.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return bindings[a].entry->offset < bindings[b].entry->offset;
        });
    }

    static void finalize_pack(layer_state & state) {
        finalize_pack(state.bindings, state.pack_order, state.pack_ok,
                      state.pack_base, state.pack_stride, state.pack_path);
        state.pack_bytes = state.pack_stride;
    }

    /// 取 fd（按路径缓存）。O_DIRECT 只能在 open() 时指定、不能用 fcntl 改已打开的 fd，
    /// 但读法在进程生命周期里是固定的（只有 0/1 两档，没有阶段切换），所以一张表就够。
    int fd_for(const std::string & path) {
        std::lock_guard<std::mutex> lock(fd_mutex);
        const bool direct = moe_o_direct();
        auto & table = fds;
        const auto found = table.find(path);
        if (found != table.end()) {
            return found->second;
        }
#ifdef _WIN32
        const int fd = _open(path.c_str(), _O_RDONLY | _O_BINARY);
#else
        int open_flags = O_RDONLY | O_CLOEXEC;
#ifdef O_DIRECT
        if (direct) {
            open_flags |= O_DIRECT;
        }
#endif
        const int fd = open(path.c_str(), open_flags);
#endif
        if (fd < 0) {
            throw std::runtime_error(format("failed to open MoE experts file '%s': %s", path.c_str(), std::strerror(errno)));
        }
#if defined(__linux__)
        const char * random_reads = std::getenv("LLAMA_MOE_FADVISE_RANDOM");
        if (random_reads && *random_reads != '0') {
            const int advice_error = posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
            if (advice_error) moe_log("random-read advice failed: %s", std::strerror(advice_error));
        }
#endif
        table.emplace(path, fd);
        fd_paths.emplace(fd, path);
        return fd;
    }

    /// O_DIRECT 版读：先读进 4096 对齐的 thread-local scratch，再 memcpy 给各 iovec。
    /// 目的地址和长度都不保证对齐（gate|up|down 三段），所以不能直接 preadv 进去。
    /// LLAMA_MOE_VERIFY_SLOT=1：每个专家读完就把 slot 里的字节和文件里的字节比一遍。
    /// 这条检查证明「算出来的文件偏移 → 落到的内存」没错位（评审第 2 条那一类错误的
    /// 可执行判据；md5 对比反而证明不了这个，因为这套运行时本来就不是 bit-exact）。
    static bool verify_slot_enabled() {
        static const bool on = [] {
            const char * v = std::getenv("LLAMA_MOE_VERIFY_SLOT");
            return v && *v && *v != '0';
        }();
        return on;
    }

    static bool verify_crc_enabled() {
        static const bool on = [] {
            const char * v = std::getenv("LLAMA_MOE_VERIFY_CRC");
            if (!v || !*v) {
                return true;
            }
            if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "off") == 0) {
                return false;
            }
            if (std::strcmp(v, "1") != 0 && std::strcmp(v, "true") != 0 && std::strcmp(v, "on") != 0) {
                moe_log("LLAMA_MOE_VERIFY_CRC=%s: 只认 0/1/true/false/on/off，按开处理", v);
            }
            return true;
        }();
        return on;
    }

    bool verify_slot_bytes(const std::string & path, size_t offset,
                           const struct iovec * iov, int niov) {
        size_t total = 0;
        for (int i = 0; i < niov; ++i) total += iov[i].iov_len;
        if (!total) return false;
        void * buf = nullptr;
        if (posix_memalign(&buf, 4096, total) != 0) {
            n_verify_bad.fetch_add(1, std::memory_order_relaxed);
            moe_log("VERIFY-SLOT: allocation failed %s offset=%zu bytes=%zu", path.c_str(), offset, total);
            return false;
        }
        size_t done = 0;
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            while (done < total) {
                const ssize_t r = pread(fd, (uint8_t *) buf + done, total - done, (off_t) (offset + done));
                if (r <= 0) break;
                done += (size_t) r;
            }
            close(fd);
        }
        int bad = 0;
        size_t at = 0;
        for (int i = 0; i < niov && done == total; ++i) {
            if (memcmp((const uint8_t *) buf + at, iov[i].iov_base, iov[i].iov_len) != 0) bad++;
            at += iov[i].iov_len;
        }
        if (done != total) bad = -1;
        if (bad) {
            n_verify_bad.fetch_add(1, std::memory_order_relaxed);
            moe_log("VERIFY-SLOT: **不一致** %s offset=%zu bytes=%zu 坏段=%d read=%zu",
                    path.c_str(), offset, total, bad, done);
        } else {
            n_verify_ok.fetch_add(1, std::memory_order_relaxed);
        }
        free(buf);
        return bad == 0;
    }

    /// 同一文件的普通（无 O_DIRECT）fd，供非对齐回退使用。
    /// O_DIRECT 是 open() 的属性，不能用 fcntl 对已打开的 fd 关掉；所以回退必须
    /// 另开一个。只有真正走到非对齐回退时才 open，默认关闭时没有额外开销。
    int buffered_fd_for(int fd) {
        if (!moe_o_direct()) {
            return fd;
        }
        std::lock_guard<std::mutex> lock(fd_mutex);
        const auto path_it = fd_paths.find(fd);
        if (path_it == fd_paths.end()) {
            return fd;   // 不是本对象 fd_for() 打开的（host 测试/外部 fd）：按原样读
        }
        const std::string path = path_it->second;   // 拷贝：下面插入 fd_paths 可能 rehash
        const auto found = buffered_fds.find(path);
        if (found != buffered_fds.end()) {
            return found->second;
        }
        const int bfd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (bfd < 0) {
            throw std::runtime_error(format("failed to open buffered MoE experts file '%s': %s",
                                            path.c_str(), std::strerror(errno)));
        }
        buffered_fds.emplace(path, bfd);
        fd_paths.emplace(bfd, path);
        return bfd;
    }

    /// 缓冲读（无 O_DIRECT）：O_DIRECT 关闭时的主路径，也是非对齐 O_DIRECT 的
    /// 安全回退。这里**只**做 preadv，不再回调 readv_span()（RK-3 的互递归点）。
    void readv_span_buffered(int fd, size_t offset, struct iovec * iov, int niov,
                             llama_moe_io_span_timing * out = nullptr) {
        size_t total = 0;
        for (int i = 0; i < niov; ++i) {
            total += iov[i].iov_len;
        }
        io_bytes_all.fetch_add(total, std::memory_order_relaxed);
        io_calls_all.fetch_add(1, std::memory_order_relaxed);
        const int buffered_fd = buffered_fd_for(fd);
        moe_handoff_span pread(handoff_trace, "PREAD_BEGIN", "PREAD_DONE", handoff_thread.context,
                               handoff_thread.expert, handoff_thread.slot, total);
        static thread_local std::vector<struct iovec> cur_buf;
#ifdef _WIN32
        std::lock_guard<std::mutex> lock(io_mutex);
#endif
        llama_moe::merge_read_hardening::readv_span_buffered_fd(
            buffered_fd, offset, iov, niov, cur_buf);
        pread.complete();
        if (out) {
            ++out->buffered_ok;
            if (q4_io_timing_enabled()) {
                io_direct.buffered_ok.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }

    void readv_span_direct(int fd, size_t offset, struct iovec * iov, int niov,
                           llama_moe_io_span_timing * out = nullptr) {
        size_t total = 0;
        for (int i = 0; i < niov; ++i) {
            total += iov[i].iov_len;
        }
        if (total == 0) {
            io_calls_all.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // offset/总长度不是 512B 倍数时不能进 O_DIRECT。只调用缓冲实现，
        // **不得**回到 readv_span()（那里会再次派发到本函数 -> 互递归）。
        if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(true, offset, total)) {
            if (out) ++out->direct_fallback;
            if (q4_io_timing_enabled()) {
                io_direct.direct_fallback.fetch_add(1, std::memory_order_relaxed);
            }
            readv_span_buffered(fd, offset, iov, niov, out);
            return;
        }
        io_bytes_all.fetch_add(total, std::memory_order_relaxed);
        io_calls_all.fetch_add(1, std::memory_order_relaxed);
        static thread_local uint8_t * scratch = nullptr;
        static thread_local size_t scratch_cap = 0;
        const size_t need = (total + 4095) & ~(size_t) 4095;
        if (scratch_cap < need) {
            // aligned_alloc() is API 28+ on Android (minSdk 24); posix_memalign() is available
            // on every supported API level and gives the 4096-byte alignment O_DIRECT needs.
            // 先分配成功再释放旧 buffer：失败时 scratch/scratch_cap 仍指向原 buffer，
            // 不会留下悬空指针（否则同线程下一次调用会 double-free）。
            void * aligned = nullptr;
            if (posix_memalign(&aligned, 4096, need) != 0 || aligned == nullptr) {
                throw std::runtime_error("failed to allocate aligned MoE read buffer");
            }
            if (scratch) {
                free(scratch);
            }
            scratch = (uint8_t *) aligned;
            scratch_cap = need;
        }
        llama_moe_io_span_timing io;
        {
            moe_handoff_span read_span(handoff_trace, "PREAD_BEGIN", "PREAD_DONE", handoff_thread.context,
                                   handoff_thread.expert, handoff_thread.slot, total);
            const auto on_error = [&](size_t at, ssize_t result, int err) {
                throw std::runtime_error(format(
                    "failed to read MoE experts (O_DIRECT) at offset %zu: %s",
                    at, result < 0 ? std::strerror(err) : "short read"));
            };
            const auto on_pread_done = [&]() { read_span.complete(); };
            llama_moe_pread_copy_timed(fd, offset, iov, niov, scratch, io,
                                       on_error, on_pread_done);
        }
        if (q4_io_timing_enabled()) {
            io_direct.pread_calls.fetch_add(io.pread_calls, std::memory_order_relaxed);
            io_direct.pread_bytes.fetch_add(io.pread_bytes, std::memory_order_relaxed);
            io_direct.copy_bytes.fetch_add(io.copy_bytes, std::memory_order_relaxed);
            io_direct.direct_ok.fetch_add(io.direct_ok, std::memory_order_relaxed);
            io_direct.pread_ns.fetch_add(io.pread_ns, std::memory_order_relaxed);
            io_direct.copy_ns.fetch_add(io.copy_ns, std::memory_order_relaxed);
        }
        if (out) {
            *out = io;
        }
    }

    // read one contiguous file span into several disjoint buffers, adjusting the iovecs on partial reads
    void readv_span(int fd, size_t offset, struct iovec * iov, int niov,
                    llama_moe_io_span_timing * out = nullptr) {
        if (moe_o_direct()) {
            readv_span_direct(fd, offset, iov, niov, out);
            return;
        }
        readv_span_buffered(fd, offset, iov, niov, out);
    }

    int readv_span(const std::string & path, size_t offset, struct iovec * iov, int niov,
                   llama_moe_io_span_timing * out = nullptr) {
        const int fd = fd_for(path);
        readv_span(fd, offset, iov, niov, out);
        return fd;
    }

    // Reads the packed gate|up|down span (one contiguous run in the experts) with a single preadv,
    // writing each family straight into its own slot. One syscall, one write per byte: no staging
    // buffer and no second copy into the device buffer.
    // 诊断模式（只用于观察耗时，不能互相相减做归因）：
    //   0（默认）正常：preadv 直接写进 slot 张量（GPU 可见）
    //   1 dummy   ：**诊断模式，不是 IO-only 下界**。它跳过 packed/tiled 正常路径
    //               （`packed_dir && mode == 0` 不再成立），改走 raw 路径读进**同一个**
    //               scratch，所有 family 共用一个缓冲区；MoE 图仍然照常计算，
    //               用的是 slot 里的旧数据 ⇒ **输出无效**。
    //               所以它的耗时不能当成"只读不算"的地板（曾被这样误用，见
    //               exps/pipe-in-layer-20261105/README.md §3.34 的更正）。
    //   2 skip    ：完全不读（图仍然照算、slot 里是旧数据）⇒ **同样输出无效**。
    //               **不能**当成"有效推理的算力地板"，只能当"不读盘时的诊断耗时"
    //               （见 exps/pipe-in-layer-20261105/README.md §3.34）。
    // 三种模式**只用于观察耗时**，不能互相相减来归因"成本在写 GPU 缓冲还是 I/O"：
    // 它们走的读取路径不同（dummy/skip 跳过 packed/tiled 分支）、落点不同、
    // 且后两者输出无效、路由与投机接受率都会变 —— 差值没有可比性（§3.34）。
    //
    // 合并读（R3）复用它：只有 mode==0 才走合并路径，否则逐专家回退，保证诊断模式语义不变。
    static int read_mode() {
        static const int mode = [] {
            const char * d = std::getenv("LLAMA_MOE_DUMMY_READ");
            if (d && *d && *d != '0') return 1;
            const char * s = std::getenv("LLAMA_MOE_SKIP_READ");
            if (s && *s && *s != '0') return 2;
            return 0;
        }();
        return mode;
    }

    // LLAMA_MOE_READ_DELAY_US：给每次读加固定延迟。
    // 用来判断「读时间是否 1:1 落在关键路径上」—— 若总时间按 delay × 读次数
    // 等量增长，说明读在关键路径上是线性的；若增长更多，说明有放大效应。
    // 合并读按「每次 syscall」加一次延迟，与单专家路径的每次读一一对应。
    static int read_delay_us() {
        static const int delay_us = [] {
            const char * d = std::getenv("LLAMA_MOE_READ_DELAY_US");
            return d ? std::atoi(d) : 0;
        }();
        return delay_us;
    }

    int64_t read_expert_directv(const layer_state & state, int32_t expert, int32_t slot,
                                bool window_mode = false,
                                llama_moe_io_span_timing * io_out = nullptr) {
        llama_moe_io_span_timing io;
        const int32_t trace_layer = (int32_t) (&state - layers.data());
        auto context = handoff_thread.trace == &handoff_trace ? handoff_thread.context
            : moe_handoff_context{0, 0, trace_layer, 0, "other", 0, window_mode ? "window" : "bank"};
        if (!context.io_id) context.io_id = handoff_trace.new_io_id();
        moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context, expert, slot);
        const bool pf = handoff_trace.enabled() && std::strcmp(context.source, "prefetch") == 0;
        const bool demand = handoff_trace.enabled() && std::strcmp(context.source, "demand") == 0;
        moe_handoff_span reader(handoff_trace, pf ? "PF_READ_BEGIN" : demand ? "DEMAND_READ_BEGIN" : "OTHER_READ_BEGIN",
            pf ? "PF_READ_DONE" : demand ? "DEMAND_READ_DONE" : "OTHER_READ_DONE", context, expert, slot);
        // 诊断三态（dummy/skip）的语义见 read_mode() 上面的长注释；合并读也复用它。
        const int mode = read_mode();

        // decode 阶段读进**本层自己的窗口张量**（base 上的 view），prefill 读进共享那段。
        // 两套的张量、文件偏移、步长都不同，所以整组一起切。
        const std::vector<binding> & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const std::vector<size_t>  & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const std::string          & path     = window_mode ? state.dec_pack_path : state.pack_path;
        const size_t base   = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride = window_mode ? state.dec_pack_stride : state.pack_stride;
        const tiled_span & tiled = window_mode ? state.dec_tiled  : state.tiled;
        if (expert < 0 || (size_t) expert >= state.expert_to_pos.size()) {
            throw std::runtime_error(format("MoE expert id %d is outside the order map", expert));
        }
        // 逻辑 id -> 物理 position。identity 时 position == expert，与改动前完全一致。
        const int32_t expert_pos = state.expert_to_pos[(size_t) expert];
        if (expert_pos < 0) {
            throw std::runtime_error(format("MoE expert %d has a negative packed position", expert));
        }
        const int32_t state_idx = (int32_t) (&state - layers.data());
        const int32_t slot_use = slot;
        auto tensor_for = [&](size_t i) -> ggml_tensor * {
            {
                const int fam0 = (order[i] < state.dec_bind_fams.size()) ? state.dec_bind_fams[order[i]] : (int) order[i];
                if (window_mode && fam0 >= 0 && fam0 < 4 && !k8_view_live((size_t) state_idx)) {
                    auto * vp = k8_peers_live((size_t) state_idx, fam0);
                    if (vp && vp->size() == (size_t) this->k8_backings) {
                        auto & v = *vp;
                        const int per = (int) v[0]->ne[2];
                        const int g = per > 0 ? slot_use / per : 0;
                        if (g >= 0 && g < this->k8_backings && v[(size_t) g] && v[(size_t) g]->buffer) return v[(size_t) g];
                        throw std::runtime_error("K8 read targeted an absent backing");
                    }
                }
            }
            if (window_mode && k8_view_live((size_t) state_idx)) {
                // VIEW 模式：graph 用 view0，但写/upload 必须落到 base（全宽，
                // global slot 0..87）。view0 只有 11 slot，upload_moe_expert 会拒绝。
                const ggml_tensor * bt = bindings[order[i]].tensor;
                auto bit = k8_base.find(const_cast<ggml_tensor *>(bt));
                if (bit != k8_base.end()) return bit->second;
            }
            ggml_tensor * tsel = bindings[order[i]].tensor;
            auto kit = k8_base.find(tsel);
            return kit != k8_base.end() ? kit->second : tsel;
        };

        auto k8_note = [&](size_t i, const void * ptr, size_t len, ggml_tensor * tf) {
            if (!window_mode) return;
            const int fam0 = (order[i] < state.dec_bind_fams.size()) ? state.dec_bind_fams[order[i]] : (int) order[i];
            auto * vp = (fam0 >= 0 && fam0 < 4) ? k8_peers_live((size_t) state_idx, fam0) : nullptr;
            int per = 0, g = 0, local = 0;
            if (!vp || vp->size() != (size_t) this->k8_backings) return;   // 只记录真正的 K8 层目标
            if (!k8_view_live((size_t) state_idx)) {
                per = (int) (*vp)[0]->ne[2];
                g = per > 0 ? slot_use / per : 0;
                local = per > 0 ? slot_use % per : slot_use;
                if (g < 0 || g >= 8 || local < 0 || local >= per) {
                    throw std::runtime_error(format("K8 target group/local out of range L=%d g=%d loc=%d per=%d slot=%d",
                            (int) state_idx, g, local, per, slot_use));
                }
                if (tf && tf->buffer && ggml_backend_buffer_is_host_addressable(tf->buffer)) {
                    const uintptr_t buf_base = (uintptr_t) ggml_backend_buffer_get_base(tf->buffer);
                    const size_t sz = ggml_backend_buffer_get_size(tf->buffer);
                    const uintptr_t a = (uintptr_t) ptr;
                    if (a < buf_base || a + len > buf_base + sz) {
                        throw std::runtime_error(format("K8 iov out of buffer L=%d addr=0x%llx len=%zu base=0x%llx size=%zu",
                                (int) state_idx, (unsigned long long) a, len,
                                (unsigned long long) buf_base, sz));
                    }
                }
            }
#if defined(__linux__)
            k8_io_note((int) state_idx, expert, slot, slot_use, fam0, g, local, per, ptr, len, tf);
#endif
        };

        auto slot_for = [&](size_t i) -> int32_t {
            const int fam0 = (order[i] < state.dec_bind_fams.size()) ? state.dec_bind_fams[order[i]] : (int) order[i];
            if (window_mode && fam0 >= 0 && fam0 < 4 && !k8_view_live((size_t) state_idx)) {
                auto * vp = k8_peers_live((size_t) state_idx, fam0);
                if (vp && vp->size() == (size_t) this->k8_backings && (*vp)[0]->ne[2] > 0) {
                    const int per = (int) (*vp)[0]->ne[2];
                    return (int32_t) (slot_use % per);
                }
            }
            return slot_use;
        };

        // Optional offline tiled files: retain the raw manifest and compute the
        // backend strides independently. Never feed tiled bytes to raw upload.
        if (tiled.stride && mode == 0) {
            struct iovec packed_iov[8];
            if (order.empty() || order.size() > 8) throw std::runtime_error("invalid packed expert families");
            for (size_t i = 0; i < order.size(); ++i) {
                // K8 split 时每个 backing 只有 per = width/K 个 slot，必须用局部下标，
                // 否则 (slot=87) 会越过 per=11 的 backing 边界。
                const bool shared = window_mode && state.shared_binding_base;
                const int32_t local_slot = shared ? slot_use % state.k8_group_width : slot_for(i);
                const binding & b = bindings[order[i]];
                ggml_tensor * target = shared
                    ? window_arenas[(size_t) state_idx]->k8_entries.at(state.shared_pack_order.at(i))
                          .peers.at(slot_use / state.k8_group_width)
                    : tensor_for(i);
                if (!target) throw std::runtime_error("shared expert destination is unbound");
                if (local_slot < 0 || local_slot >= target->ne[2]) {
                    throw std::runtime_error("offline tiled expert destination slot out of range");
                }
                packed_iov[i] = { (uint8_t *) target->data + (size_t) local_slot * b.tiled_bytes, b.tiled_bytes };
                // PR K8: 校验写入地址确实落在目标层该 family 的 backing 内。
                if (!shared && window_mode && !state.dec_bind_fams.empty()) {
                    k8_note(i, packed_iov[i].iov_base, packed_iov[i].iov_len, target);
                }
            }
            const size_t packed_offset = (size_t) expert_pos * tiled.stride;
            const int64_t read_start = now_ns();
            const bool cached = global_slots && packed_slot_copy(state_idx, expert, slot_use, packed_iov, order.size(), false);
            direct_read incoming{*this};
            const bool read_to_chunk = !cached && direct_buft && direct_small &&
                    reserve_direct_read(incoming, packed_iov, order.size());
            int packed_fd = -1;
            if (!cached) {
                auto & cached_fd = window_mode ? state.dec_tiled_fd : state.tiled_fd;
                packed_fd = cached_fd.load(std::memory_order_acquire);
                if (packed_fd < 0) {
                    packed_fd = fd_for(tiled.path);
                    cached_fd.store(packed_fd, std::memory_order_release);
                }
                readv_span(packed_fd, packed_offset, packed_iov, (int) order.size(), &io);
            }
            const int64_t read_ns = now_ns() - read_start;
            stats.pread_ns.fetch_add(read_ns, std::memory_order_relaxed);
            if (!cached && tiled.index && verify_crc_enabled()) {
                const int64_t crc_start = now_ns();
                uint32_t checksum = 0;
                for (size_t i = 0; i < order.size(); ++i) {
                    checksum = llama_moe_expert_crc32(checksum, packed_iov[i].iov_base, packed_iov[i].iov_len);
                }
                stats.crc_ns.fetch_add(now_ns() - crc_start, std::memory_order_relaxed);
                stats.crc_reads.fetch_add(1, std::memory_order_relaxed);
                if (checksum != tiled.index->checksums.at((size_t) expert_pos)) {
                    throw std::runtime_error(format("MoE expert CRC mismatch: %s, expert %d", tiled.path.c_str(), expert));
                }
            }
            if (verify_slot_enabled() &&
                !verify_slot_bytes(tiled.path, packed_offset, packed_iov, (int) order.size())) {
                throw std::runtime_error("offline tiled expert slot verification failed");
            }
#if defined(__linux__)
            // Once retained in a DSP cache slot, the same expert pages need not
            // occupy Linux page cache too. This advice changes no file bytes.
            const char * drop_pages = std::getenv("LLAMA_MOE_DROP_CACHED_EXPERT_PAGES");
            if (!cached && packed_fd >= 0 && window_mode && drop_pages && *drop_pages != '0') {
                const int advice_error = posix_fadvise(packed_fd, packed_offset, tiled.stride, POSIX_FADV_DONTNEED);
                if (advice_error) moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
            }
#endif
            GGML_UNUSED(packed_fd);
            const int64_t elapsed = now_ns() - read_start;
            io.unit_total_ns = elapsed;
            if (io_out) *io_out = io;
            if (!cached) {
                if (read_to_chunk) finish_direct_read(incoming, state_idx, expert, slot_use);
                else if (global_slots) packed_slot_copy(state_idx, expert, slot_use, packed_iov, order.size(), true);
                stats.n_bytes.fetch_add(tiled.stride, std::memory_order_relaxed);
                stats.n_miss.fetch_add(1, std::memory_order_relaxed);
            }
            reader.complete();
            return elapsed;
        }

        struct iovec iov[8];
        const int n = (int) order.size();
        if (n <= 0 || n > 8) {
            throw std::runtime_error("invalid MoE packed family count for preadv");
        }
        using upload_fn = bool (*)(ggml_tensor *, int32_t, const void *, size_t);
        std::vector<upload_fn> uploads((size_t) n, nullptr);
        bool staging = (window_mode && k8_view_live((size_t) state_idx));
        for (int i = 0; i < n; ++i) {
            ggml_tensor * tf = tensor_for((size_t) i);
            if (!tf || !tf->buffer) throw std::runtime_error("K8 target tensor/buffer null");
            auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tf->buffer));
            if (dev) {
                auto reg = ggml_backend_dev_backend_reg(dev);
                uploads[(size_t) i] = (upload_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_moe_expert");
                staging = staging || uploads[(size_t) i] != nullptr;
            }
            const int fami = (order[(size_t) i] < state.dec_bind_fams.size()) ? state.dec_bind_fams[order[(size_t) i]] : (int) order[(size_t) i];
            if (window_mode && k8_view_live((size_t) state_idx)) {
                staging = true;
                if (!uploads[(size_t) i]) {
                    moe_log("K8-VIEW-UPLOAD-MISSING tensor=%s fam=%d", ggml_get_name(tf), fami);
                    throw std::runtime_error("K8 view target has no upload proc");
                }
            }
            auto * vpi = (fami >= 0 && fami < 4) ? k8_peers_live((size_t) state_idx, fami) : nullptr;
            if (window_mode && vpi && vpi->size() == (size_t) this->k8_backings) {
                staging = true;
                if (!uploads[(size_t) i]) {
                    moe_log("K8-UPLOAD-MISSING tensor=%s fam=%d", ggml_get_name(tf), fami);
                    throw std::runtime_error("K8 group target has no upload proc");
                }
            } else if (!ggml_backend_buffer_is_host_addressable(tf->buffer)) {
                staging = true;
                if (!uploads[(size_t) i]) {
                    throw std::runtime_error(format("target buffer not host-addressable and no upload proc: %s", ggml_get_name(tf)));
                }
            }
        }
        size_t nbytes = 0;
        size_t max_exp = 0;
        for (int i = 0; i < n; ++i) {
            max_exp = std::max(max_exp, bindings[order[(size_t) i]].entry->bytes_per_expert);
        }
        if (mode == 1) {
            // dummy：读进一块常驻 scratch（不碰 GPU 缓冲区）。同样是真读盘，
            // 所以 I/O 量与正常模式一致，差别只有「数据落到哪里」。
            static std::vector<uint8_t> scratch;
            if (scratch.size() < max_exp) {
                scratch.resize(max_exp);
            }
            for (int i = 0; i < n; ++i) {
                const binding & b = bindings[order[(size_t) i]];
                iov[i].iov_base = scratch.data();
                iov[i].iov_len  = b.entry->bytes_per_expert;
                nbytes += b.entry->bytes_per_expert;
            }
        } else if (staging && mode == 0) {
            // HTP consumes tiled weights, so raw disk bytes require backend upload.
            static thread_local std::vector<uint8_t> raw;
            size_t total = 0;
            for (int i = 0; i < n; ++i) total += bindings[order[(size_t) i]].entry->bytes_per_expert;
            raw.resize(total);
            size_t pos = 0;
            for (int i = 0; i < n; ++i) {
                const binding & b = bindings[order[(size_t) i]];
                iov[i].iov_base = raw.data() + pos;
                iov[i].iov_len = b.entry->bytes_per_expert;
                pos += iov[i].iov_len;
            }
            nbytes = total;
        } else {
            for (int i = 0; i < n; ++i) {
                const binding & b = bindings[order[(size_t) i]];
                iov[i].iov_base = (uint8_t *) tensor_for(i)->data + (size_t) slot_for(i) * b.entry->bytes_per_expert;
                iov[i].iov_len  = b.entry->bytes_per_expert;
                k8_note(i, iov[i].iov_base, iov[i].iov_len, tensor_for(i));
                nbytes += b.entry->bytes_per_expert;
            }
        }
        const int fd = fd_for(path);
        const size_t offset = base + (size_t) expert_pos * stride;

        if (mode == 2) {
            // 记账照做（让上层以为读成功了），但不落盘 —— 用于隔离 I/O 与结构开销。
            stats.n_miss.fetch_add(1, std::memory_order_relaxed);
            return 0;
        }

        const int delay_us = read_delay_us();
        if (delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
        }

        const int64_t t0 = now_ns();
        readv_span(fd, offset, iov, n, &io);
        if (staging && mode == 0) {
            const int64_t upload0 = now_ns();
            for (int i = 0; i < n; ++i) {
                const binding & b = bindings[order[(size_t) i]];
                if (uploads[(size_t) i]) {
                    if (window_mode) {
                        ggml_tensor * ut = tensor_for((size_t) i);
                        moe_log("K8-UPLOAD tf=%s ne2=%lld type=%d nb2=%zu slot=%d view=%d",
                                ggml_get_name(ut), (long long) ut->ne[2], (int) ut->type,
                                (size_t) ut->nb[2], slot_for((size_t) i), (int) (ut->view_src != nullptr));
                    }
                    if (!uploads[(size_t) i](tensor_for((size_t) i), slot_for((size_t) i), iov[i].iov_base, iov[i].iov_len)) {
                        throw std::runtime_error(format("backend cannot upload MoE expert slot: %s", ggml_get_name(tensor_for((size_t) i))));
                    }
                } else {
                    memcpy((uint8_t *) tensor_for((size_t) i)->data + (size_t) slot_for((size_t) i) * b.entry->bytes_per_expert, iov[i].iov_base, iov[i].iov_len);
                }
            }
            io.upload_ns += now_ns() - upload0;
            io.upload_bytes += nbytes;
        }
        const int64_t dt = now_ns() - t0;
        io.unit_total_ns = dt;
        if (io_out) *io_out = io;
        stats.pread_ns.fetch_add(dt, std::memory_order_relaxed);
        stats.n_bytes.fetch_add(nbytes, std::memory_order_relaxed);
        stats.n_miss.fetch_add(1, std::memory_order_relaxed);
        reader.complete();
        return dt;
    }

    // ── R3：合并 preadv ────────────────────────────────────────────────────
    //
    // 专家布局是 expert-major：一个专家的 gate|up|down（tiled 或 raw）在文件里连续。
    // 因此 **物理 position 连续的 k 个专家** 在文件里也是一段连续区间；一次 preadv
    // 就能把整段读完，按「专家外层、family 内层」的 iovec 顺序落到各自的 slot。
    //
    // 两条实现路径（对应任务单 §1 R3 的 a/b）：
    //   a) zero-copy iovec：目标 slot 可直接写（tiled 离线包 / raw 非 staging）时，
    //      每个 (专家, family) 一个 iovec，一次 syscall 写进 slot，不经过中间缓冲。
    //      这里**不要求** slot 连号：iovec 各自带地址，文件顺序才是硬约束。
    //   b) scratch + scatter：后端要求 upload hook（raw 字节 → tiled）时，先 preadv 到
    //      可复用的 k*stride scratch（k ≤ LLAMA_MOE_MERGE_MAX_EXPERTS，scratch 上限
    //      LLAMA_MOE_MERGE_SCRATCH_MB），再逐 (专家, family) upload/memcpy 到 slot。
    //      拷贝的是**原始字节**，不做任何重排，tiled 语义不变。
    //
    // 只在同一次 install（同一 wave / 同一 deferred phase）内合并，绝不像素跨 phase：
    // pending 由 phase A 与 phase B 各自构建，两边的读不会拼在一起。
    struct run_io_outcome {
        int64_t ns = 0;
        size_t bytes = 0;
        bool scatter = false;
        llama_moe_io_span_timing io;
    };

    /// LLAMA_MOE_MERGE_READS: 0=关（默认，行为与改动前逐字节一致）、1=只统计不合并、
    /// 2=合并。非法值夹到 0..2。
    static int merge_reads_mode() {
        static const int mode = [] {
            const char * v = std::getenv("LLAMA_MOE_MERGE_READS");
            const int m = v ? std::atoi(v) : 0;
            return m < 0 ? 0 : (m > 2 ? 2 : m);
        }();
        return mode;
    }

    /// LLAMA_MOE_MERGE_PREFETCH: 0=关（默认，逐专家读、顺序也不变）、1=只统计投影、
    /// 2=真正排序 + 合并。与 LLAMA_MOE_MERGE_READS 正交。
    static int merge_prefetch_mode() {
        static const int mode = llama_moe::prefetch_merge::env_mode();
        return mode;
    }

    /// 单个 run 最多合并几个专家（默认 4）。它同时限制 iovec 数（4*3=12 ≪ IOV_MAX）。
    static int merge_max_experts() {
        static const int n = [] {
            const char * v = std::getenv("LLAMA_MOE_MERGE_MAX_EXPERTS");
            const int n = v ? std::atoi(v) : 4;
            return std::max(1, std::min(n, 64));
        }();
        return n;
    }

    /// scratch + scatter 路径的单次读缓冲上限（默认 16 MiB）。
    static size_t merge_scratch_bytes() {
        static const size_t n = [] {
            const char * v = std::getenv("LLAMA_MOE_MERGE_SCRATCH_MB");
            const long mb = v ? std::atol(v) : 16;
            return (size_t) std::max(1L, std::min(mb, 256L)) * 1024u * 1024u;
        }();
        return n;
    }

    /// 一次 preadv 读 k 个物理相邻的专家。返回 false = 布局不支持合并，调用方必须
    /// 逐专家回退（`read_expert_directv`）；返回 true 时 out 里是本段的耗时/字节/路径。
    ///
    /// `allow_merge` 由调用方的 `merge_gate::decide()` 给出；本函数不再自己读 env /
    /// read_mode，避免同一个门控在两处各写一份布尔式。
    bool read_run_directv(const layer_state & state, const pending_install * items, int k,
                          bool window_mode, bool allow_merge, run_io_outcome & out) {
        if (k <= 1 || !allow_merge) {
            return false;
        }
        const std::vector<binding> & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const std::vector<size_t>  & order    = window_mode ? state.dec_pack_order : state.pack_order;
        const std::string          & path     = window_mode ? state.dec_pack_path : state.pack_path;
        const size_t base   = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride = window_mode ? state.dec_pack_stride : state.pack_stride;
        const int n_fam = (int) order.size();
        if (n_fam <= 0 || n_fam > 8 || stride == 0 || path.empty()) {
            return false;
        }
        int32_t pos0 = -1;
        for (int i = 0; i < k; ++i) {
            const int32_t e = items[i].expert;
            if (e < 0 || (size_t) e >= state.expert_to_pos.size() || items[i].slot < 0) {
                return false;
            }
            const int32_t p = state.expert_to_pos[(size_t) e];
            if (i == 0) {
                pos0 = p;
            } else if (p != pos0 + i) {
                return false;   // 不是物理连续段
            }
        }
        if (pos0 < 0 || (size_t) k * (size_t) n_fam > 1024) {   // IOV_MAX
            return false;
        }

        const int32_t trace_layer = (int32_t) (&state - layers.data());
        auto context = handoff_thread.trace == &handoff_trace ? handoff_thread.context
            : moe_handoff_context{0, 0, trace_layer, 0, "other", 0, window_mode ? "window" : "bank"};
        if (!context.io_id) context.io_id = handoff_trace.new_io_id();
        moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context,
                                items[0].expert, items[0].slot);
        const bool demand = handoff_trace.enabled() && std::strcmp(context.source, "demand") == 0;
        moe_handoff_span reader(handoff_trace, demand ? "DEMAND_READ_BEGIN" : "OTHER_READ_BEGIN",
            demand ? "DEMAND_READ_DONE" : "OTHER_READ_DONE", context, items[0].expert, items[0].slot);
        const int delay_us = read_delay_us();
        if (delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
        }

        std::vector<struct iovec> iov;
        iov.reserve((size_t) k * (size_t) n_fam);
        size_t total = 0;
        const int64_t t0 = now_ns();
        llama_moe_io_span_timing io;

        const tiled_span & tiled = window_mode ? state.dec_tiled : state.tiled;

        // a) Offline tiled bundle: match read_expert_directv() by keying off
        //    tiled.stride (covers both manifest-discovered App bundles and
        //    LLAMA_MOE_HTP_PACKED_DIR).
        if (tiled.stride) {
            if (global_slots || (direct_buft && direct_small) ||
                (tiled.index && verify_crc_enabled()) ||
                (window_mode && (state.shared_binding_base || k8_view_live((size_t) trace_layer)))) {
                return false;
            }
            size_t packed_stride = 0;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[order[(size_t) f]];
                if (!b.tiled_bytes) {
                    return false;
                }
                packed_stride += b.tiled_bytes;
            }
            if (packed_stride != tiled.stride) {
                return false;
            }
            for (int e = 0; e < k; ++e) {
                const int32_t slot_use = items[e].slot;
                for (int f = 0; f < n_fam; ++f) {
                    const binding & b = bindings[order[(size_t) f]];
                    ggml_tensor * target = b.tensor;
                    int32_t local_slot = slot_use;
                    if (window_mode) {
                        const int fam0 = (order[(size_t) f] < state.dec_bind_fams.size())
                            ? state.dec_bind_fams[order[(size_t) f]] : (int) order[(size_t) f];
                        auto * vp = (fam0 >= 0 && fam0 < 4) ? k8_peers_live((size_t) trace_layer, fam0) : nullptr;
                        if (vp && vp->size() == (size_t) this->k8_backings && (*vp)[0] && (*vp)[0]->ne[2] > 0) {
                            const int per = (int) (*vp)[0]->ne[2];
                            const int g = slot_use / per;
                            if (g < 0 || g >= this->k8_backings || !(*vp)[(size_t) g] || !(*vp)[(size_t) g]->buffer) {
                                return false;
                            }
                            target = (*vp)[(size_t) g];
                            local_slot = slot_use % per;
                        } else {
                            auto kit = k8_base.find(target);
                            if (kit != k8_base.end()) {
                                target = kit->second;
                            }
                        }
                    } else {
                        auto kit = k8_base.find(target);
                        if (kit != k8_base.end()) {
                            target = kit->second;
                        }
                    }
                    if (!target || !target->data || local_slot < 0 || local_slot >= target->ne[2]) {
                        return false;
                    }
                    iov.push_back({ (uint8_t *) target->data + (size_t) local_slot * b.tiled_bytes, b.tiled_bytes });
                    total += b.tiled_bytes;
                }
            }
            const size_t offset = (size_t) pos0 * tiled.stride;
            if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                    moe_o_direct(), offset, total)) {
                return false;   // O_DIRECT 非对齐 -> 调用方逐专家回退（RK-3）
            }
            auto & cached_fd = window_mode ? state.dec_tiled_fd : state.tiled_fd;
            int packed_fd = cached_fd.load(std::memory_order_acquire);
            if (packed_fd < 0) {
                packed_fd = fd_for(tiled.path);
                cached_fd.store(packed_fd, std::memory_order_release);
            }
            readv_span(packed_fd, offset, iov.data(), (int) iov.size(), &io);
#if defined(__linux__)
            const char * drop_pages = std::getenv("LLAMA_MOE_DROP_CACHED_EXPERT_PAGES");
            if (window_mode && drop_pages && *drop_pages != '0') {
                const int advice_error = posix_fadvise(packed_fd, offset, (off_t) total, POSIX_FADV_DONTNEED);
                if (advice_error) {
                    moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
                }
            }
#endif
            if (verify_slot_enabled() &&
                !verify_slot_bytes(tiled.path, offset, iov.data(), (int) iov.size())) {
                throw std::runtime_error("offline tiled merged expert slot verification failed");
            }
            out.scatter = false;
        } else {
            using upload_fn = bool (*)(ggml_tensor *, int32_t, const void *, size_t);
            std::vector<upload_fn> uploads((size_t) n_fam, nullptr);
            bool staging = false;
            size_t sum_bytes = 0;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[order[(size_t) f]];
                auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b.tensor->buffer));
                if (dev) {
                    auto reg = ggml_backend_dev_backend_reg(dev);
                    uploads[(size_t) f] = (upload_fn) ggml_backend_reg_get_proc_address(reg,
                        "ggml_backend_upload_moe_expert");
                    staging = staging || uploads[(size_t) f] != nullptr;
                }
                sum_bytes += b.entry->bytes_per_expert;
            }
            // 文件里每专家 stride 必须等于各 family 字节之和，才能把连续段拼成一组 iovec。
            if (sum_bytes != stride) {
                return false;
            }
            const size_t run_bytes = (size_t) k * stride;
            if (staging) {
                // b) scratch + scatter：先读进复用缓冲，再逐 (专家, family) 落到 slot。
                if (run_bytes > merge_scratch_bytes()) {
                    return false;
                }
                static thread_local std::vector<uint8_t> scratch;
                if (scratch.size() < run_bytes) {
                    scratch.resize(run_bytes);
                }
                size_t at = 0;
                for (int e = 0; e < k; ++e) {
                    for (int f = 0; f < n_fam; ++f) {
                        const size_t bytes = bindings[order[(size_t) f]].entry->bytes_per_expert;
                        iov.push_back({ scratch.data() + at, bytes });
                        at += bytes;
                    }
                }
                const size_t run_offset = base + (size_t) pos0 * stride;
                if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                        moe_o_direct(), run_offset, run_bytes)) {
                    return false;   // O_DIRECT 非对齐 -> 调用方逐专家回退（RK-3）
                }
                const int fd = fd_for(path);
                readv_span(fd, run_offset, iov.data(), (int) iov.size(), &io);
                const int64_t upload0 = now_ns();
                size_t src = 0;
                for (int e = 0; e < k; ++e) {
                    for (int f = 0; f < n_fam; ++f) {
                        const binding & b = bindings[order[(size_t) f]];
                        const size_t bytes = b.entry->bytes_per_expert;
                        if (uploads[(size_t) f]) {
                            if (!uploads[(size_t) f](b.tensor, items[e].slot, scratch.data() + src, bytes)) {
                                throw std::runtime_error(format(
                                    "backend cannot upload merged MoE expert slot: %s", ggml_get_name(b.tensor)));
                            }
                        } else {
                            memcpy((uint8_t *) b.tensor->data + (size_t) items[e].slot * bytes,
                                   scratch.data() + src, bytes);
                        }
                        src += bytes;
                    }
                }
                io.upload_ns += now_ns() - upload0;
                io.upload_bytes += run_bytes;
                total = run_bytes;
                out.scatter = true;
            } else {
                // a) zero-copy：每 (专家, family) 直接指向目标 slot。
                for (int e = 0; e < k; ++e) {
                    for (int f = 0; f < n_fam; ++f) {
                        const binding & b = bindings[order[(size_t) f]];
                        const size_t bytes = b.entry->bytes_per_expert;
                        iov.push_back({ (uint8_t *) b.tensor->data + (size_t) items[e].slot * bytes, bytes });
                        total += bytes;
                    }
                }
                const size_t run_offset = base + (size_t) pos0 * stride;
                if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                        moe_o_direct(), run_offset, total)) {
                    return false;   // O_DIRECT 非对齐 -> 调用方逐专家回退（RK-3）
                }
                const int fd = fd_for(path);
                readv_span(fd, run_offset, iov.data(), (int) iov.size(), &io);
                out.scatter = false;
            }
            if (verify_slot_enabled() &&
                !verify_slot_bytes(path, base + (size_t) pos0 * stride, iov.data(), (int) iov.size())) {
                throw std::runtime_error("merged expert slot verification failed");
            }
        }

        out.ns = now_ns() - t0;
        io.unit_total_ns = out.ns;
        out.io = io;
        out.bytes = total;
        stats.pread_ns.fetch_add(out.ns, std::memory_order_relaxed);
        stats.n_bytes.fetch_add(total, std::memory_order_relaxed);
        stats.n_miss.fetch_add((uint64_t) k, std::memory_order_relaxed);
        reader.complete();
        return true;
    }

    /// ── R4a：预读的批量 preadv ─────────────────────────────────────────────
    ///
    /// 与 read_run_directv（demand/R3）分开：预读有自己的开关 MERGE_PREFETCH，
    /// 且只处理**零拷贝可行**的布局（离线 tiled 包 / raw 非 staging）。以下情况
    /// 返回 false，调用方必须逐专家回退（并重读整段）：
    ///   * family stride 与文件布局不一致；
    ///   * raw staging（需要 upload hook，tiled 字节不能直接落 slot）；
    ///   * O_DIRECT 下 offset/总长度不是 512 的倍数；
    ///   * IOV_MAX 超限。
    /// slot 不连续**不是**回退条件：iovec 各自带地址，文件顺序才是硬约束。
    /// 调用方已经按 `merge_gate::decide().merge_prefetch` 门控；这里只做布局判据，
    /// 不再重复读 MERGE_PREFETCH / read_mode。
    bool read_prefetch_run_directv(const layer_state & state,
                                   const std::vector<llama_moe::prefetch_merge::item> & items,
                                   const std::vector<int> & order,
                                   const llama_moe::prefetch_merge::unit & u,
                                   bool window_mode, run_io_outcome & out) {
        if (u.count <= 1) {
            return false;
        }
        const std::vector<binding> & bindings = window_mode ? state.dec_bindings   : state.bindings;
        const std::vector<size_t>  & fam_order = window_mode ? state.dec_pack_order : state.pack_order;
        const std::string          & path     = window_mode ? state.dec_pack_path : state.pack_path;
        const size_t base   = window_mode ? state.dec_pack_base   : state.pack_base;
        const size_t stride = window_mode ? state.dec_pack_stride : state.pack_stride;
        const int n_fam = (int) fam_order.size();
        if (n_fam <= 0 || n_fam > 8 || stride == 0 || path.empty()) {
            return false;
        }
        if ((size_t) u.count * (size_t) n_fam > 1024) {   // IOV_MAX
            return false;
        }
        int32_t pos0 = -1;
        for (int j = 0; j < u.count; ++j) {
            const auto & it = items[(size_t) order[(size_t) (u.first + j)]];
            if (it.slot < 0 || it.pos < 0) {
                return false;
            }
            if (j == 0) {
                pos0 = it.pos;
            } else if (it.pos != pos0 + j) {
                return false;   // 调用方传进来的不是连续段
            }
        }

        std::vector<struct iovec> iov;
        iov.reserve((size_t) u.count * (size_t) n_fam);
        size_t total = 0;
        const int32_t trace_layer = (int32_t) (&state - layers.data());
        auto context = handoff_thread.trace == &handoff_trace ? handoff_thread.context
            : moe_handoff_context{0, 0, trace_layer, 0, "other", 0, window_mode ? "window" : "bank"};
        if (!context.io_id) context.io_id = handoff_trace.new_io_id();
        moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context,
                                items[(size_t) order[(size_t) u.first]].expert,
                                items[(size_t) order[(size_t) u.first]].slot);
        const bool prefetch = handoff_trace.enabled() && std::strcmp(context.source, "prefetch") == 0;
        moe_handoff_span reader(handoff_trace, prefetch ? "PF_READ_BEGIN" : "OTHER_READ_BEGIN",
            prefetch ? "PF_READ_DONE" : "OTHER_READ_DONE", context,
            items[(size_t) order[(size_t) u.first]].expert,
            items[(size_t) order[(size_t) u.first]].slot);
        const int delay_us = read_delay_us();
        if (delay_us > 0) {
            std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
        }

        const int64_t t0 = now_ns();
        llama_moe_io_span_timing io;
        const char * packed_dir = std::getenv("LLAMA_MOE_HTP_PACKED_DIR");
        if (packed_dir && *packed_dir) {
            using pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
            std::vector<size_t> fam_bytes((size_t) n_fam, 0);
            size_t packed_stride = 0;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[fam_order[(size_t) f]];
                auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b.tensor->buffer));
                auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto pack = reg ? (pack_fn) ggml_backend_reg_get_proc_address(reg, b.entry->compact_q3k ?
                    "ggml_backend_pack_moe_expert_compact" : "ggml_backend_pack_moe_expert") : nullptr;
                if (!pack) {
                    return false;
                }
                const size_t bytes = pack(nullptr, nullptr, b.tensor->type, b.tensor->ne[0], b.tensor->ne[1]);
                if (!bytes) {
                    return false;
                }
                fam_bytes[(size_t) f] = bytes;
                packed_stride += bytes;
            }
            if (packed_stride == 0) {
                return false;
            }
            const size_t offset = (size_t) pos0 * packed_stride;
            for (int j = 0; j < u.count; ++j) {
                const auto & it = items[(size_t) order[(size_t) (u.first + j)]];
                for (int f = 0; f < n_fam; ++f) {
                    const binding & b = bindings[fam_order[(size_t) f]];
                    iov.push_back({ (uint8_t *) b.tensor->data + (size_t) it.slot * fam_bytes[(size_t) f],
                                    fam_bytes[(size_t) f] });
                    total += fam_bytes[(size_t) f];
                }
            }
            if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                    moe_o_direct(), offset, total)) {
                return false;   // O_DIRECT 对齐不满足 -> 逐专家回退
            }
            const size_t slash = path.find_last_of("/");
            const std::string packed_path = std::string(packed_dir) + "/" +
                path.substr(slash == std::string::npos ? 0 : slash + 1);
            const int fd = fd_for(packed_path);
            readv_span(fd, offset, iov.data(), (int) iov.size(), &io);
#if defined(__linux__)
            const char * drop_pages = std::getenv("LLAMA_MOE_DROP_CACHED_EXPERT_PAGES");
            if (window_mode && drop_pages && *drop_pages != '0') {
                const int advice_error = posix_fadvise(fd, offset, packed_stride * (off_t) u.count, POSIX_FADV_DONTNEED);
                if (advice_error) {
                    moe_log("expert page-cache advice failed: %s", std::strerror(advice_error));
                }
            }
#endif
            if (verify_slot_enabled() &&
                !verify_slot_bytes(packed_path, offset, iov.data(), (int) iov.size())) {
                throw std::runtime_error("offline tiled merged prefetch slot verification failed");
            }
            out.scatter = false;
        } else {
            using upload_fn = bool (*)(ggml_tensor *, int32_t, const void *, size_t);
            size_t sum_bytes = 0;
            for (int f = 0; f < n_fam; ++f) {
                const binding & b = bindings[fam_order[(size_t) f]];
                auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b.tensor->buffer));
                auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                auto upload = reg ? (upload_fn) ggml_backend_reg_get_proc_address(reg,
                    "ggml_backend_upload_moe_expert") : nullptr;
                if (upload) {
                    return false;   // raw staging/upload-hook：逐专家回退
                }
                sum_bytes += b.entry->bytes_per_expert;
            }
            if (sum_bytes != stride) {
                return false;
            }
            const size_t offset = base + (size_t) pos0 * stride;
            for (int j = 0; j < u.count; ++j) {
                const auto & it = items[(size_t) order[(size_t) (u.first + j)]];
                for (int f = 0; f < n_fam; ++f) {
                    const binding & b = bindings[fam_order[(size_t) f]];
                    const size_t bytes = b.entry->bytes_per_expert;
                    iov.push_back({ (uint8_t *) b.tensor->data + (size_t) it.slot * bytes, bytes });
                    total += bytes;
                }
            }
            if (llama_moe::merge_read_hardening::span_needs_buffered_fallback(
                    moe_o_direct(), offset, total)) {
                return false;
            }
            const int fd = fd_for(path);
            readv_span(fd, offset, iov.data(), (int) iov.size(), &io);
            if (verify_slot_enabled() &&
                !verify_slot_bytes(path, offset, iov.data(), (int) iov.size())) {
                throw std::runtime_error("merged prefetch slot verification failed");
            }
            out.scatter = false;
        }

        out.ns = now_ns() - t0;
        io.unit_total_ns = out.ns;
        out.io = io;
        out.bytes = total;
        stats.pread_ns.fetch_add(out.ns, std::memory_order_relaxed);
        stats.n_bytes.fetch_add(total, std::memory_order_relaxed);
        stats.n_miss.fetch_add((uint64_t) u.count, std::memory_order_relaxed);
        reader.complete();
        return true;
    }

    // ── R4a：预读 batch 的认领 / 排序 / 合并 / 发布 ─────────────────────────
    void record_prefetch_projection(const llama_moe::prefetch_merge::stats & p) {
        if (p.experts <= 0) return;
        pf_proj_runs.fetch_add((uint64_t) p.runs, std::memory_order_relaxed);
        pf_proj_syscalls.fetch_add((uint64_t) p.syscalls, std::memory_order_relaxed);
        pf_proj_experts.fetch_add((uint64_t) p.experts, std::memory_order_relaxed);
        pf_proj_zerocopy.fetch_add((uint64_t) p.zerocopy_runs, std::memory_order_relaxed);
        pf_proj_scatter.fetch_add((uint64_t) p.scatter_runs, std::memory_order_relaxed);
    }

    void project_prefetch_tasks(const std::vector<lookahead_expert_prefetch::task> & tasks) {
        // 是否投影已由调用方的 decide().project_prefetch 决定；这里只防空批/单专家。
        if (tasks.size() < 2) return;
        const auto & st = layers[(size_t) tasks.front().layer];
        std::vector<llama_moe::prefetch_merge::item> items;
        items.reserve(tasks.size());
        for (const auto & t : tasks) {
            llama_moe::prefetch_merge::item it;
            it.layer  = t.layer;
            it.expert = t.expert;
            it.slot   = t.to_window ? t.request.slot : t.slot;
            it.pos    = (t.expert >= 0 && (size_t) t.expert < st.expert_to_pos.size())
                ? st.expert_to_pos[(size_t) t.expert] : -1;
            items.push_back(it);
        }
        const auto plan = llama_moe::prefetch_merge::plan_batch(
            items, 1, merge_max_experts(), false);
        record_prefetch_projection(plan.projection);
    }

    /// 单专家读：与 lookahead.init 里的 read_fn 完全同构（mode=0 / 回退 / mode=1
    /// 都走它）。
    lookahead_expert_prefetch::read_result read_prefetch_one(const lookahead_expert_prefetch::task & t) {
        if (direct_prefetch) {
            return prefetch_direct_expert(t.layer, t.expert);
        }
        auto & st = layers[(size_t) t.layer];
        if (t.to_window && st.manager) {
            return install_managed_prefetch(t.layer, t.expert, t.request);
        }
        if (t.to_window) {
            return install_prefetch_into_window(t.layer, t.expert);
        }
        read_expert_directv(st, t.expert, t.slot);
        return lookahead_expert_prefetch::read_result::published;
    }

    /// 同一层同一 epoch 的一批预读 task。
    ///
    /// mode=0 / 单专家 / io_budget / dummy-skip：逐专家走旧路径（mode=1 先算投影）。
    /// mode=2：先按 expert_to_pos 排序再认领 slot（让相邻专家更容易落到相邻 slot），
    /// 连续 position 切 run，一次 preadv 落各 slot；成功后逐个 finish/publish。
    /// 任何 run 失败都重读**整个 run**（见 execute_plan）。
    std::vector<lookahead_expert_prefetch::read_result> install_prefetch_batch(
        const std::vector<lookahead_expert_prefetch::task> & tasks) {
        using pf_result = lookahead_expert_prefetch::read_result;
        std::vector<pf_result> results(tasks.size(), pf_result::skipped);
        const int n = (int) tasks.size();
        if (n <= 0) return results;
        if (direct_prefetch) {
            for (int i = 0; i < n; ++i) results[(size_t) i] = prefetch_direct_expert(tasks[(size_t) i].layer, tasks[(size_t) i].expert);
            return results;
        }

        // 预读合并的门控统一由纯函数给出：mode=0 / 单专家 / io_budget /
        // dummy-skip 都只走逐专家路径；mode=1 与「运行期被禁用」仍保留投影。
        const llama_moe::merge_gate::decision gate = llama_moe::merge_gate::decide({
            merge_reads_mode(), merge_prefetch_mode(), io_budget ? 1 : 0, read_mode(),
            n, false, true});
        record_merge_gate_prefetch(gate, n);
        if (!gate.project_prefetch) {
            // mode=0，或 n==1（改动前的单专家早退：连投影都不算）。
            for (int i = 0; i < n; ++i) results[(size_t) i] = read_prefetch_one(tasks[(size_t) i]);
            return results;
        }
        // 只统计 / 运行期禁用合并：投影先算，实际仍逐专家。
        if (!gate.merge_prefetch) {
            project_prefetch_tasks(tasks);
            for (int i = 0; i < n; ++i) results[(size_t) i] = read_prefetch_one(tasks[(size_t) i]);
            return results;
        }

        const int32_t layer = tasks.front().layer;
        if (layer < 0 || (size_t) layer >= layers.size()) {
            for (int i = 0; i < n; ++i) results[(size_t) i] = read_prefetch_one(tasks[(size_t) i]);
            return results;
        }
        auto & st = layers[(size_t) layer];
        const bool window_mode = tasks.front().to_window;

        struct claim_state {
            bool active = false;
            bool finished = false;
            llama_moe::slot_manager::ticket request;
            int32_t slot = -1;
        };
        std::vector<claim_state> claims((size_t) n);

        // 先按物理 position 排序再认领：不改数据落点语义，只让 slot 分配更连续。
        std::vector<int> sorted((size_t) n);
        std::iota(sorted.begin(), sorted.end(), 0);
        std::stable_sort(sorted.begin(), sorted.end(), [&](int a, int b) {
            const int32_t ea = tasks[(size_t) a].expert;
            const int32_t eb = tasks[(size_t) b].expert;
            const int32_t pa = (ea >= 0 && (size_t) ea < st.expert_to_pos.size()) ? st.expert_to_pos[(size_t) ea] : INT32_MAX;
            const int32_t pb = (eb >= 0 && (size_t) eb < st.expert_to_pos.size()) ? st.expert_to_pos[(size_t) eb] : INT32_MAX;
            if (pa != pb) return pa < pb;
            return a < b;
        });

        for (int i : sorted) {
            const auto & t = tasks[(size_t) i];
            if (t.expert < 0 || (size_t) t.expert >= st.expert_to_pos.size() ||
                st.expert_to_pos[(size_t) t.expert] < 0) {
                continue;
            }
            if (t.to_window && st.manager) {
                auto context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0, "window"}, t.request);
                handoff_trace.emit("PF_CLAIM_WAIT", context, t.expert);
                llama_moe::slot_manager::result r;
                {
                    std::lock_guard<std::mutex> lock(st.mutex);
                    handoff_trace.emit("PF_CLAIM_LOCKED", context, t.expert);
                    r = st.manager->start_queued(t.request);
                    context = handoff_request(context, r.request ? r.request : t.request);
                    handoff_trace.emit("PF_CLAIM_RESULT", context, t.expert, r.request.slot, (int32_t) r.action);
                    if (r.owner) trace_managed_claim(st, r, context);
                }
                if (!r.owner) {
                    if (r.action == llama_moe::slot_manager::outcome::stale) {
                        ++manager_stale; handoff_trace.emit("CANCELLED_STALE_TASK", context, t.expert);
                    } else {
                        moe_handoff_detail detail;
                        const bool quota = r.action == llama_moe::slot_manager::outcome::writer_limit;
                        detail.reason = quota ? "writer_limit" : "capacity";
                        if (quota) ++manager_quota_skipped; else ++manager_capacity_skipped;
                        handoff_trace.emit("REQUEST_CANCELLED", context, t.expert, -1, (int32_t) r.action, 0, {}, detail);
                    }
                    continue;
                }
                claims[(size_t) i].active = true;
                claims[(size_t) i].request = r.request;
                claims[(size_t) i].slot = r.request.slot;
            } else if (t.to_window) {
                auto context = handoff_thread.context; context.io_id = handoff_trace.new_io_id();
                handoff_trace.emit("PF_CLAIM_WAIT", context, t.expert);
                int32_t slot = -1;
                {
                    std::lock_guard<std::mutex> lock(st.mutex);
                    handoff_trace.emit("PF_CLAIM_LOCKED", context, t.expert);
                    slot = claim_slot_in_window(st, t.expert, false, handoff_trace.enabled() ? &context : nullptr);
                    handoff_trace.emit("PF_CLAIM_RESULT", context, t.expert, slot, slot >= 0 ? 1 : 0);
                    if (slot >= 0) handoff_trace.emit("LEGACY_SLOT_CLAIM", context, t.expert, slot);
                }
                if (slot < 0) {
                    continue;
                }
                claims[(size_t) i].active = true;
                claims[(size_t) i].slot = slot;
            } else {
                // 乒乓区：slot 在 arm() 时已固化，且 cap=1，不存在并发重复。
                if (t.slot < 0) continue;
                claims[(size_t) i].active = true;
                claims[(size_t) i].slot = t.slot;
            }
        }

        std::vector<pfmerge::item> items;
        std::vector<int> src;
        items.reserve((size_t) n);
        src.reserve((size_t) n);
        for (int i = 0; i < n; ++i) {
            if (!claims[(size_t) i].active) continue;
            pfmerge::item it;
            it.layer  = layer;
            it.expert = tasks[(size_t) i].expert;
            it.slot   = claims[(size_t) i].slot;
            it.pos    = st.expert_to_pos[(size_t) it.expert];
            items.push_back(it);
            src.push_back(i);
        }
        if (items.empty()) {
            return results;
        }

        const auto plan = pfmerge::plan_batch(items, 2, merge_max_experts(), true);
        record_prefetch_projection(plan.projection);

        auto finish_item = [&](int idx, bool data_ready) {
            const int ti = src[(size_t) idx];
            const auto & t = tasks[(size_t) ti];
            auto & c = claims[(size_t) ti];
            auto context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0,
                t.to_window ? "window" : "bank"}, c.request);
            if (t.to_window && st.manager) {
                moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context,
                                        t.expert, c.slot);
                handoff_trace.emit("PF_READ_SUBMIT", context, t.expert, c.slot);
                (void) read_managed_expert(st, c.request, llama_moe::io_admission::origin::prefetch,
                                           false, data_ready);
                handoff_trace.emit("PF_PUBLISH_WAIT", context, t.expert, c.slot);
                std::lock_guard<std::mutex> lock(st.mutex);
                handoff_trace.emit("PF_PUBLISH_LOCKED", context, t.expert, c.slot);
                const bool accepted = finish_managed(st, c.request, context, true);
                if (accepted) ++st.n_prefetch_published;
                results[(size_t) ti] = accepted ? pf_result::published : pf_result::discarded;
            } else {
                if (!data_ready) {
                    moe_handoff_scope scope(handoff_trace.enabled() ? &handoff_trace : nullptr, context,
                                            t.expert, c.slot);
                    handoff_trace.emit("IO_OWNER", context, t.expert, c.slot,
                        (int32_t) llama_moe::slot_manager::origin::prefetch);
                    read_expert_directv(st, t.expert, c.slot, window_mode);
                }
                if (t.to_window) {
                    std::lock_guard<std::mutex> lock(st.mutex);
                    const bool published = publish_slot_in_window(st, t.expert, c.slot);
                    results[(size_t) ti] = published ? pf_result::published : pf_result::discarded;
                } else {
                    results[(size_t) ti] = pf_result::published;
                }
            }
            c.finished = true;
        };

        pfmerge::exec_stats exec;
        try {
            exec = pfmerge::execute_plan(plan,
                [&](const std::vector<int> & order, const pfmerge::unit & u) {
                    run_io_outcome out;
                    return read_prefetch_run_directv(st, items, order, u, window_mode, out);
                },
                [&](int idx) { finish_item(idx, false); },
                [&](const std::vector<int> & order, const pfmerge::unit & u) {
                    for (int j = 0; j < u.count; ++j) {
                        finish_item(order[(size_t) (u.first + j)], true);
                    }
                });
        } catch (...) {
            const auto error = std::current_exception();
            for (int i = 0; i < n; ++i) {
                auto & c = claims[(size_t) i];
                if (!c.active || c.finished) continue;
                const auto & t = tasks[(size_t) i];
                auto context = handoff_request({t.job, t.epoch, t.layer, t.rows, "prefetch", 0,
                    t.to_window ? "window" : "bank"}, c.request);
                if (t.to_window && st.manager) {
                    std::lock_guard<std::mutex> lock(st.mutex);
                    finish_managed(st, c.request, context, false, error);
                } else if (t.to_window) {
                    std::lock_guard<std::mutex> lock(st.mutex);
                    if ((size_t) c.slot < st.slot_to_expert.size() &&
                        st.slot_to_expert[(size_t) c.slot] == kSlotPending) {
                        st.slot_to_expert[(size_t) c.slot] = kSlotFree;
                    }
                }
                c.finished = true;
            }
            throw;
        }

        pf_exec_runs.fetch_add((uint64_t) exec.merged_runs, std::memory_order_relaxed);
        pf_exec_experts.fetch_add((uint64_t) exec.experts, std::memory_order_relaxed);
        pf_exec_zerocopy.fetch_add((uint64_t) exec.zerocopy_runs, std::memory_order_relaxed);
        pf_exec_scatter.fetch_add((uint64_t) exec.scatter_runs, std::memory_order_relaxed);
        pf_exec_fallback.fetch_add((uint64_t) exec.fallback_runs, std::memory_order_relaxed);
        pf_exec_saved.fetch_add((uint64_t) exec.syscalls_saved(), std::memory_order_relaxed);
        return results;
    }

    static const uint8_t * host_data(const ggml_tensor * tensor) {
        if (!tensor || !tensor->data || (tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer))) {
            return nullptr;
        }
        return (const uint8_t *) tensor->data;
    }

    static uint8_t * host_data(ggml_tensor * tensor) {
        return const_cast<uint8_t *>(host_data((const ggml_tensor *) tensor));
    }

    void read_i32_ids(const ggml_tensor * tensor, std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        ids.resize((size_t) (n_ids * n_tokens));
        if (const uint8_t * src = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                memcpy(ids.data() + token * n_ids, src + (size_t) token * tensor->nb[1], row_bytes);
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            ggml_backend_tensor_get(
                tensor,
                ids.data() + token * n_ids,
                (size_t) token * tensor->nb[1],
                row_bytes);
        }
    }

    void write_slab_ids(ggml_tensor * tensor, const std::vector<int32_t> & slots, int32_t half) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        if (tensor->ne[2] != 2) throw std::runtime_error("slab ids tensor must have 2 planes");
        if (slots.size() != (size_t) (n_ids * n_tokens)) throw std::runtime_error("slab id count mismatch");
        std::vector<int32_t> ids0((size_t) (n_ids * n_tokens)), ids1((size_t) (n_ids * n_tokens));
        for (size_t i = 0; i < slots.size(); ++i) {
            const int32_t s = slots[i];
            ids0[i] = s < half ? s : half;
            ids1[i] = s >= half ? s - half : half;
        }
        if (uint8_t * dst = host_data(tensor)) {
            const size_t row = (size_t) n_ids * sizeof(int32_t);
            for (int64_t t = 0; t < n_tokens; ++t) {
                memcpy(dst + (size_t) t * tensor->nb[1], ids0.data() + t * n_ids, row);
                memcpy(dst + (size_t) t * tensor->nb[1] + tensor->nb[2], ids1.data() + t * n_ids, row);
            }
            return;
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            const size_t row = (size_t) n_ids * sizeof(int32_t);
            ggml_backend_tensor_set(tensor, ids0.data() + t * n_ids, (size_t) t * tensor->nb[1], row);
            ggml_backend_tensor_set(tensor, ids1.data() + t * n_ids, (size_t) t * tensor->nb[1] + tensor->nb[2], row);
        }
    }

    void write_i32_ids(ggml_tensor * tensor, const std::vector<int32_t> & ids) const {
        const int64_t n_ids = tensor->ne[0];
        const int64_t n_tokens = tensor->ne[1];
        const size_t row_bytes = (size_t) n_ids * sizeof(int32_t);
        if (ids.size() != (size_t) (n_ids * n_tokens)) {
            throw std::runtime_error("MoE slot id count does not match tensor shape");
        }
        if (uint8_t * dst = host_data(tensor)) {
            for (int64_t token = 0; token < n_tokens; ++token) {
                memcpy(dst + (size_t) token * tensor->nb[1], ids.data() + token * n_ids, row_bytes);
            }
            return;
        }
        for (int64_t token = 0; token < n_tokens; ++token) {
            ggml_backend_tensor_set(
                tensor,
                ids.data() + token * n_ids,
                (size_t) token * tensor->nb[1],
                row_bytes);
        }
    }

    std::vector<int32_t> safe_slot_ids;

    void write_safe_slot_ids(ggml_tensor * tensor) {
        const size_t n = (size_t) tensor->ne[0] * (size_t) tensor->ne[1];
        if (safe_slot_ids.size() != n) {
            safe_slot_ids.resize(n);
        }
        std::fill(safe_slot_ids.begin(), safe_slot_ids.end(), 0);
        write_i32_ids(tensor, safe_slot_ids);
    }

    // 统计 pending 的「物理连续段」结构，回答「合并相邻专家的读能省多少 syscall」。
    //
    // 判据必须是**文件里的物理位置**：manifest 带 `expert_order` 时文件位置 =
    // `expert_to_pos[逻辑 id]`，逻辑 id 连号不再等于文件地址连号；而 decode 的 pending
    // 是 router rank 顺序。所以先按 expert_to_pos 升序排，再数 `pos[j] == pos[j-1]+1`
    // 的连续段 —— 修正前按 rank 顺序数出来的段数不能当判据（见任务单 §0）。
    //
    // 两类：
    //   1. 段内目标 slot 也连号 → 一组 iovec 可直接覆盖（统计口径的 zero-copy）
    //   2. slot 不连号 → 需要 scratch 中转再散写（scatter）
    // `syscalls` 是「按 MERGE_MAX_EXPERTS 切段后一次 preadv 覆盖一段」的投影，
    // 即 MERGE=2 下每步的读 syscall 数；MERGE=0/1 的实际 syscall 数仍等于专家数。
    static run_stats accumulate_runs(const std::vector<pending_install> & pending,
                                     const std::vector<int32_t> & expert_to_pos,
                                     int max_experts) {
        run_stats st;
        const size_t n = pending.size();
        if (n == 0) {
            return st;
        }
        struct item_pos {
            int32_t pos  = -1;
            int32_t slot = -1;
        };
        std::vector<item_pos> items(n);
        for (size_t i = 0; i < n; ++i) {
            const int32_t e = pending[i].expert;
            items[i].pos  = (e >= 0 && (size_t) e < expert_to_pos.size()) ? expert_to_pos[(size_t) e] : -1;
            items[i].slot = pending[i].slot;
        }
        std::sort(items.begin(), items.end(), [](const item_pos & a, const item_pos & b) {
            return a.pos < b.pos;
        });
        const int chunk = std::max(1, max_experts);
        size_t i = 0;
        while (i < n) {
            size_t j = i + 1;
            while (j < n && items[j].pos == items[j - 1].pos + 1) {
                ++j;
            }
            const int run_len = (int) (j - i);
            bool slots_consecutive = items[i].slot >= 0;
            for (size_t k = i + 1; k < j && slots_consecutive; ++k) {
                slots_consecutive = items[k].slot == items[k - 1].slot + 1;
            }
            st.n++;
            st.experts += run_len;
            st.max = std::max(st.max, run_len);
            st.syscalls += (run_len + chunk - 1) / chunk;
            if (slots_consecutive) {
                st.ok_n++;
                st.ok_ex += run_len;
            } else {
                st.scatter_n++;
                st.scatter_ex += run_len;
            }
            i = j;
        }
        return st;
    }

    static void add_runs(run_stats & dst, const run_stats & src) {
        dst.n          += src.n;
        dst.syscalls   += src.syscalls;
        dst.experts    += src.experts;
        dst.max         = std::max(dst.max, src.max);
        dst.ok_n       += src.ok_n;
        dst.ok_ex      += src.ok_ex;
        dst.scatter_n  += src.scatter_n;
        dst.scatter_ex += src.scatter_ex;
    }

    static bool prefill_dec_ram_hit_enabled() {
        const char * v = std::getenv("LLAMA_MOE_PREFILL_DEC_RAM_HIT");
        if (!v || !*v) {
            return true;
        }
        return std::atoi(v) != 0;
    }

    llama_moe::prefill_dec_ram_hit_context make_prefill_dec_ram_hit_ctx(
            const layer_state & st, bool window_mode) const {
        llama_moe::prefill_dec_ram_hit_context ctx;
        ctx.enabled              = st.enabled;
        ctx.window_mode          = window_mode;
        ctx.dec_overlaps_prefill = st.dec_overlaps_prefill;
        ctx.slab_released        = st.slab_released;
        ctx.has_dec_bindings     = !st.dec_bindings.empty();
        ctx.bindings_match       = st.bindings.size() == st.dec_bindings.size();
        ctx.shared_binding_base  = st.shared_binding_base != 0;
        ctx.has_k8_split         = has_k8_split();
        ctx.feature_enabled      = prefill_dec_ram_hit_enabled();
        ctx.manager              = st.manager.get();
        return ctx;
    }

    bool prefill_dec_ram_hit_eligible(const layer_state & st, bool window_mode = false) const {
        return llama_moe::prefill_dec_ram_hit_eligible(make_prefill_dec_ram_hit_ctx(st, window_mode));
    }

    bool prefill_pf_active() const {
        if (!shared_bank || model.moe_prefill_banks() < 2 || n_slots != n_expert) {
            return false;
        }
        const char * v = std::getenv("LLAMA_MOE_PREFILL_PREFETCH");
        return v && *v && std::atoi(v) != 0;
    }

    bool prefill_split_active() const {
        if (!prefill_pf_active() || n_expert > 512) {
            return false;
        }
        const char * v = std::getenv("LLAMA_MOE_PREFILL_SPLIT");
        if (!v || !*v) {
            return false;
        }
        return std::atoi(v) != 0;
    }

    struct bank_pf_state {
        int layer = -1;
        bool complete = false;
        std::array<std::atomic<uint8_t>, 512> ready{};
        std::atomic<int> ready_cnt{0};
        std::vector<uint8_t> planned;

        void reset_for_layer(int l, int n_exp) {
            layer = l;
            complete = false;
            ready_cnt.store(0, std::memory_order_relaxed);
            const int lim = std::min(n_exp, 512);
            for (int i = 0; i < lim; ++i) {
                ready[(size_t) i].store(0, std::memory_order_relaxed);
            }
            planned.assign((size_t) n_exp, 0);
        }
    };

    struct prefill_phase_b_state {
        bool active = false;
        bool has_b = false;
        bool need_warm = false;
        int n_rows = 0;
        std::vector<int32_t> ids_b;
        std::vector<int32_t> experts;
        std::vector<int32_t> full_slots;
    };

    // Zero-copy shared Prefill/Decode install path (Design A+):
    //   1. Decode-resident experts -> routed in-place via chunk_routes (0 SSD, 0 memcpy, 0 eviction)
    //   2. Missing experts fitting empty Decode cache slots -> read SSD directly into Decode (0 warm memcpy)
    //   3. Remaining missing experts -> streamed into reclaimable delta chunks (or static bank if non-stub)
    install_timing install_pending_shared_pf(
            layer_state & state, const std::vector<pending_install> & pending,
            bank_pf_state * pf_ready_dst) {
        install_timing total;
        const size_t il = (size_t) (&state - layers.data());
        const int n_banks = std::max<int>(1, model.moe_prefill_banks());
        const int bank_id = (n_banks > 1) ? ((int) il % n_banks) : 0;
        const int32_t dgid = (il < pf_delta_layer_group.size()) ? pf_delta_layer_group[il] : -1;
        const uint64_t cur_gen = pf_chunk_gen.load(std::memory_order_acquire);

        int32_t delta_cursor_start = 0;
        {
            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
            if (dgid < 0 || (size_t) dgid >= pf_delta_groups.size()) {
                throw std::runtime_error(format("shared-pf-pool: missing delta group for layer %zu", il));
            }
            auto & ledger = pf_delta_groups[(size_t) dgid].ledgers[(size_t) bank_id];
            if (ledger.begin_layer((int32_t) il, cur_gen)) {
                for (auto & b : state.bindings) {
                    if (b.chunk_routes && b.chunk_routes->data) {
                        llama_moe::reset_pf_route_pairs(
                            (int32_t *) b.chunk_routes->data,
                            (size_t) b.chunk_routes->ne[1],
                            pf_delta_pool_active);
                    }
                }
            }
            delta_cursor_start = ledger.cursor;
        }

        // Snapshot Decode-resident experts and genuinely empty backed cache slots.
        // Caller holds state.mutex when pf_ready_dst == nullptr (sync process path),
        // and does NOT hold state.mutex when pf_ready_dst != nullptr (async prefill_pf worker).
        std::vector<int32_t> dec_resident((size_t) n_expert, -1);
        std::vector<int32_t> free_dec_slots;
        const bool allow_cold_fill = !state.dec_overlaps_prefill &&
                                     !state.dec_bindings.empty() && state.tiled.stride > 0 &&
                                     !verify_slot_enabled();
        const int32_t cache_cap = std::max<int32_t>(0, state.window_width - prefetch_slots);
        {
            std::unique_lock<std::mutex> lk(state.mutex, std::defer_lock);
            if (pf_ready_dst != nullptr) {
                lk.lock();
            }
            if (state.manager) {
                for (int32_t e = 0; e < n_expert; ++e) {
                    const auto o = state.manager->lookup(e);
                    if (o.state == llama_moe::slot_manager::phase::resident && o.request.slot >= 0) {
                        dec_resident[(size_t) e] = o.request.slot;
                    }
                }
                if (allow_cold_fill && state.manager->writers() == 0 && state.manager->pins() == 0) {
                    for (int32_t s = 0; s < cache_cap; ++s) {
                        if (state.manager->is_backed(s) && !state.manager->slot_owner(s).request) {
                            free_dec_slots.push_back(s);
                        }
                    }
                }
            } else {
                for (int32_t e = 0; e < n_expert; ++e) {
                    const int32_t s = cached_slot(state, e, true);
                    if (s >= 0 && s < state.window_width && state.window_slot_backed(s)) {
                        if (state.shared_binding_base && state.k8_group_width > 0) {
                            const int32_t g = s / state.k8_group_width;
                            const auto * sh = (g >= 0 && (size_t) g < state.shared_chunks.size())
                                ? state.shared_chunks[(size_t) g] : nullptr;
                            if (!sh || sh->owners[(size_t) (s % state.k8_group_width)].load() !=
                                       state.shared_binding_base + g) {
                                continue;
                            }
                        }
                        dec_resident[(size_t) e] = s;
                    }
                }
                if (allow_cold_fill) {
                    for (int32_t s = 0; s < cache_cap; ++s) {
                        if (!state.window_slot_backed(s) || state.slot_to_expert[(size_t) s] != kSlotFree) {
                            continue;
                        }
                        if (state.shared_binding_base && state.k8_group_width > 0) {
                            const int32_t g = s / state.k8_group_width;
                            const auto * sh = (g >= 0 && (size_t) g < state.shared_chunks.size())
                                ? state.shared_chunks[(size_t) g] : nullptr;
                            if (!sh) continue;
                            const int32_t own = sh->owners[(size_t) (s % state.k8_group_width)].load();
                            if (own != 0 && own != state.shared_binding_base + g) continue;
                        }
                        free_dec_slots.push_back(s);
                    }
                }
            }
        }

        std::vector<std::pair<int32_t, int32_t>> pending_pairs;
        pending_pairs.reserve(pending.size());
        for (const auto & item : pending) {
            pending_pairs.emplace_back(item.expert, item.slot);
        }

        auto plan = llama_moe::plan_shared_prefill_layer(
            pending_pairs, dec_resident, free_dec_slots, delta_cursor_start, allow_cold_fill);

        size_t expert_bytes = 0;
        for (const auto & b : state.bindings) {
            expert_bytes += b.tiled_bytes ? b.tiled_bytes : (b.entry ? b.entry->bytes_per_expert : 0);
        }

        auto notify_ready = [&](int32_t slot) {
            if (pf_ready_dst && slot >= 0 && slot < 512) {
                pf_ready_dst->ready[(size_t) slot].store(1, std::memory_order_release);
                const int c = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                if ((c & 15) == 0) {
                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                    prefill_pf_cv.notify_all();
                }
            }
        };

        // ── Bucket 1: In-place Decode hits (0 SSD I/O, 0 memcpy, 0 eviction) ──
        std::vector<llama_moe::shared_pf_placement> fallback_to_delta;
        const int64_t t_hit0 = now_ns();
        size_t zc_ok = 0;
        for (const auto & h : plan.in_place_hits) {
            if (publish_pf_route_to_decode(state, il, h.logical_slot, h.target_slot)) {
                ++zc_ok;
                notify_ready(h.logical_slot);
            } else {
                fallback_to_delta.push_back({ h.expert, h.logical_slot, plan.next_delta_cursor++ });
            }
        }
        if (zc_ok > 0) {
            const size_t zc_bytes = zc_ok * expert_bytes;
            total.n += (int) zc_ok;
            total.bytes += zc_bytes;
            total.wall_ns += now_ns() - t_hit0;
            pf_zero_copy_hits.fetch_add((uint64_t) zc_ok, std::memory_order_relaxed);
            pf_zero_copy_bytes.fetch_add((uint64_t) zc_bytes, std::memory_order_relaxed);
            prefill_ram_hits.fetch_add((uint64_t) zc_ok, std::memory_order_relaxed);
            prefill_ram_bytes.fetch_add((uint64_t) zc_bytes, std::memory_order_relaxed);
        }

        // ── Bucket 2: Direct-to-Decode cold fills (0 warm_from_prefill memcpy) ──
        struct cold_job {
            int32_t expert;
            int32_t logical_slot;
            int32_t dec_slot;
            bool    claimed_physical;
            llama_moe::slot_manager::result managed;
            moe_handoff_context ctx;
        };
        std::vector<cold_job> cold_jobs;
        auto rollback_cold_job_locked = [&](const cold_job & job) {
            if (state.manager) {
                finish_managed(state, job.managed.request, job.ctx, false);
            } else {
                if (job.dec_slot >= 0 && (size_t) job.dec_slot < state.slot_to_expert.size() &&
                    state.slot_to_expert[(size_t) job.dec_slot] == kSlotPending) {
                    state.slot_to_expert[(size_t) job.dec_slot] = kSlotFree;
                }
                if (job.claimed_physical && state.shared_binding_base && state.k8_group_width > 0) {
                    const int32_t g = job.dec_slot / state.k8_group_width;
                    auto * sh = (g >= 0 && (size_t) g < state.shared_chunks.size())
                        ? state.shared_chunks[(size_t) g] : nullptr;
                    if (sh) {
                        sh->release((size_t) (job.dec_slot % state.k8_group_width),
                                    state.shared_binding_base + g);
                    }
                }
            }
        };
        struct cold_jobs_rollback_guard {
            layer_state & st;
            std::vector<cold_job> & jobs;
            bool lock_needed;
            bool committed = false;
            decltype(rollback_cold_job_locked) & rollback_fn;
            ~cold_jobs_rollback_guard() {
                if (committed || jobs.empty()) return;
                std::unique_lock<std::mutex> lk(st.mutex, std::defer_lock);
                if (lock_needed) lk.lock();
                for (const auto & job : jobs) {
                    rollback_fn(job);
                }
            }
        } cf_guard{ state, cold_jobs, pf_ready_dst != nullptr, false, rollback_cold_job_locked };

        if (!plan.cold_dec_fills.empty()) {
            cold_jobs.reserve(plan.cold_dec_fills.size());
            std::unique_lock<std::mutex> lk(state.mutex, std::defer_lock);
            if (pf_ready_dst != nullptr) {
                lk.lock();
            }
            for (const auto & cf : plan.cold_dec_fills) {
                if (state.manager) {
                    auto ctx = handoff_thread.context;
                    ctx.source = "prewarm";
                    ctx.domain = "window";
                    auto res = state.manager->acquire_free_no_evict(
                        cf.expert, { graph_epoch, 0 }, llama_moe::slot_manager::origin::prewarm, true);
                    if (res.owner && res.request.slot >= 0) {
                        cold_jobs.push_back({ cf.expert, cf.logical_slot, res.request.slot, false, res, ctx });
                    } else if (res.request.slot >= 0 &&
                               res.action == llama_moe::slot_manager::outcome::reused &&
                               publish_pf_route_to_decode(state, il, cf.logical_slot, res.request.slot)) {
                        notify_ready(cf.logical_slot);
                    } else {
                        fallback_to_delta.push_back({ cf.expert, cf.logical_slot, plan.next_delta_cursor++ });
                    }
                } else {
                    if (cf.target_slot >= 0 && cf.target_slot < cache_cap &&
                        state.window_slot_backed(cf.target_slot) &&
                        state.slot_to_expert[(size_t) cf.target_slot] == kSlotFree &&
                        state.expert_to_slot[(size_t) cf.expert] < 0 &&
                        state.claim_physical_slot(cf.target_slot)) {
                        state.slot_to_expert[(size_t) cf.target_slot] = kSlotPending;
                        cold_jobs.push_back({ cf.expert, cf.logical_slot, cf.target_slot,
                                              state.shared_binding_base != 0, {}, {} });
                    } else {
                        fallback_to_delta.push_back({ cf.expert, cf.logical_slot, plan.next_delta_cursor++ });
                    }
                }
            }
        }

        if (!cold_jobs.empty()) {
            // Read directly from SSD into Decode's chunk_paging peers (parallel across io_pool).
            const int64_t t_cf0 = now_ns();
            int packed_fd = state.dec_tiled_fd.load(std::memory_order_acquire);
            if (packed_fd < 0) {
                packed_fd = fd_for(state.tiled.path);
                state.dec_tiled_fd.store(packed_fd, std::memory_order_release);
            }
            auto & arena = *window_arenas[il];
            const size_t n_fam = state.dec_pack_order.size();
            std::atomic<size_t> next_cf{0};
            std::vector<uint8_t> cf_ok(cold_jobs.size(), 0);
            std::mutex cf_err_mtx;
            std::exception_ptr cf_err;
            auto cf_work = [&]() {
                for (;;) {
                    const size_t idx = next_cf.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= cold_jobs.size()) break;
                    try {
                        const auto & job = cold_jobs[idx];
                        struct iovec iov[8];
                        bool ok = (n_fam > 0 && n_fam <= 8 && job.expert >= 0 &&
                                   (size_t) job.expert < state.expert_to_pos.size());
                        for (size_t i = 0; ok && i < n_fam; ++i) {
                            const size_t bi = state.dec_pack_order[i];
                            const auto & b = state.dec_bindings[bi];
                            const int fam_id = state.dec_bind_fams[bi];
                            ggml_tensor * peer = nullptr;
                            int32_t per = 0;
                            for (const auto & ke : arena.k8_entries) {
                                if (ke.il == il && ke.fam == fam_id &&
                                    ke.peers.size() == (size_t) k8_backings && ke.peers[0]) {
                                    per = (int32_t) ke.peers[0]->ne[2];
                                    const int32_t g = per > 0 ? job.dec_slot / per : -1;
                                    if (g >= 0 && (size_t) g < ke.peers.size()) {
                                        peer = ke.peers[(size_t) g];
                                    }
                                    break;
                                }
                            }
                            if (!peer || !peer->data || per <= 0 || !b.tiled_bytes) {
                                ok = false;
                                break;
                            }
                            const int32_t local = job.dec_slot % per;
                            iov[i] = { (uint8_t *) peer->data + (size_t) local * b.tiled_bytes, b.tiled_bytes };
                        }
                        if (!ok) continue;
                        const size_t off = (size_t) state.expert_to_pos[(size_t) job.expert] * state.tiled.stride;
                        readv_span(packed_fd, off, iov, (int) n_fam);
                        cf_ok[idx] = 1;
                    } catch (...) {
                        std::lock_guard<std::mutex> elk(cf_err_mtx);
                        if (!cf_err) cf_err = std::current_exception();
                    }
                }
            };
            const int nth = (int) std::min<size_t>((size_t) std::max(1, moe_ssd_io_threads()), cold_jobs.size());
            if (nth > 1 && io_pool.run(nth, cf_work)) {
                // ran on io_pool
            } else {
                cf_work();
            }

            {
                std::unique_lock<std::mutex> lk(state.mutex, std::defer_lock);
                if (pf_ready_dst != nullptr) {
                    lk.lock();
                }
                size_t filled = 0;
                for (size_t idx = 0; idx < cold_jobs.size(); ++idx) {
                    auto & job = cold_jobs[idx];
                    if (cf_ok[idx]) {
                        if (state.manager) {
                            finish_managed(state, job.managed.request, job.ctx, true);
                        } else {
                            // Publish directly into Decode's live slot map (preserved across Prefill -> Decode).
                            state.slot_to_expert[(size_t) job.dec_slot] = job.expert;
                            state.expert_to_slot[(size_t) job.expert] = job.dec_slot;
                            state.slot_age[(size_t) job.dec_slot] = state.touch_age();
                        }
                        if (publish_pf_route_to_decode(state, il, job.logical_slot, job.dec_slot)) {
                            notify_ready(job.logical_slot);
                            ++filled;
                        } else {
                            fallback_to_delta.push_back({ job.expert, job.logical_slot, plan.next_delta_cursor++ });
                        }
                    } else {
                        rollback_cold_job_locked(job);
                        fallback_to_delta.push_back({ job.expert, job.logical_slot, plan.next_delta_cursor++ });
                    }
                }
                cf_guard.committed = true;
                if (filled > 0) {
                    state.dec_warmed_once = true;
                    pf_direct_cold_fills.fetch_add((uint64_t) filled, std::memory_order_relaxed);
                    total.n += (int) filled;
                    total.bytes += filled * expert_bytes;
                    total.pread_bytes += filled * expert_bytes;
                }
            }
            total.wall_ns += now_ns() - t_cf0;
            if (cf_err) {
                std::rethrow_exception(cf_err);
            }
        } else {
            cf_guard.committed = true;
        }

        // ── Bucket 3: Remaining misses -> reclaimable delta chunks (or static bank) ──
        if (!fallback_to_delta.empty()) {
            plan.delta_misses.insert(plan.delta_misses.end(),
                                     fallback_to_delta.begin(), fallback_to_delta.end());
        }
        if (plan.delta_misses.empty()) {
            return total;
        }

        if (!pf_delta_pool_active) {
            // Non-stubbed full 256-slot bank with zero-copy Decode routes:
            // read only delta misses into static prefill bank (routes stay (-1, -1)).
            std::vector<pending_install> bank_misses;
            bank_misses.reserve(plan.delta_misses.size());
            for (const auto & dm : plan.delta_misses) {
                bank_misses.push_back({ dm.expert, dm.logical_slot, {}, 0 });
            }
            const int n_ssd = (int) bank_misses.size();
            for (int offset = 0; offset < n_ssd; offset += kMoeSsdIoChunk) {
                const int n_wave = std::min(kMoeSsdIoChunk, n_ssd - offset);
                std::vector<pending_install> wave(
                    bank_misses.begin() + offset, bank_misses.begin() + offset + n_wave);
                const install_timing t = install_packed_wave(state, wave, /*window_mode=*/false, pf_ready_dst);
                total.n += t.n;
                total.wall_ns += t.wall_ns;
                total.bytes += t.bytes;
                total.pread_bytes += t.pread_bytes;
                total.copy_bytes += t.copy_bytes;
            }
            return total;
        }

        // Reclaimable delta-chunk pool (stubbed 1-slot prefill bank -> 0 idle RAM on Decode):
        if (!ensure_pf_delta_chunks(dgid, bank_id, plan.next_delta_cursor)) {
            throw std::runtime_error(format(
                "shared-pf-pool: failed to allocate delta chunks for layer %zu group %d (need %d slots)",
                il, (int) dgid, (int) plan.next_delta_cursor));
        }

        struct delta_job {
            int32_t expert;
            int32_t logical_slot;
            size_t  file_off;
            size_t  n_fam;
            struct iovec  iov[4];
            int32_t       fds[4];
            int32_t       offs[4];
            ggml_tensor * routes[4];
        };
        const size_t n_fam = state.pack_order.size();
        if (n_fam == 0 || n_fam > 4) {
            throw std::runtime_error("shared-pf-pool: invalid pack_order family count");
        }
        std::vector<delta_job> dm_jobs;
        dm_jobs.reserve(plan.delta_misses.size());
        {
            // Snapshot ALL pointers/fds/offsets under locks BEFORE launching io_pool workers
            // so workers never touch pf_delta_groups, pf_delta_owned, or chunk_pool vectors.
            std::lock_guard<std::mutex> dlock(pf_delta_mutex);
            std::lock_guard<std::recursive_mutex> plock(chunk_pool_mutex);
            pf_delta_groups[(size_t) dgid].ledgers[(size_t) bank_id].cursor = plan.next_delta_cursor;
            for (const auto & dm : plan.delta_misses) {
                if (dm.expert < 0 || (size_t) dm.expert >= state.expert_to_pos.size()) {
                    throw std::runtime_error("shared-pf-pool: delta miss expert out of range");
                }
                delta_job dj{};
                dj.expert       = dm.expert;
                dj.logical_slot = dm.logical_slot;
                dj.file_off     = (size_t) state.expert_to_pos[(size_t) dm.expert] * state.tiled.stride;
                dj.n_fam        = n_fam;
                if (!resolve_pf_delta_slot_locked(state, il, dgid, bank_id, dm.target_slot,
                                                  dj.iov, dj.fds, dj.offs, dj.routes)) {
                    throw std::runtime_error("shared-pf-pool: failed to resolve delta slot");
                }
                dm_jobs.push_back(dj);
            }
        }

        const int64_t t_dm0 = now_ns();
        int packed_fd = state.tiled_fd.load(std::memory_order_acquire);
        if (packed_fd < 0) {
            packed_fd = fd_for(state.tiled.path);
            state.tiled_fd.store(packed_fd, std::memory_order_release);
        }
        std::atomic<size_t> next_dm{0};
        std::mutex dm_err_mtx;
        std::exception_ptr dm_err;
        auto dm_work = [&]() {
            for (;;) {
                const size_t idx = next_dm.fetch_add(1, std::memory_order_relaxed);
                if (idx >= dm_jobs.size()) break;
                try {
                    auto dj = dm_jobs[idx];
                    readv_span(packed_fd, dj.file_off, dj.iov, (int) dj.n_fam);
                    for (size_t i = 0; i < dj.n_fam; ++i) {
                        auto * pair = (int32_t *) dj.routes[i]->data + 2 * dj.logical_slot;
                        pair[0] = dj.fds[i];
                        pair[1] = dj.offs[i];
                    }
                    notify_ready(dj.logical_slot);
                } catch (...) {
                    std::lock_guard<std::mutex> elk(dm_err_mtx);
                    if (!dm_err) dm_err = std::current_exception();
                }
            }
        };
        const int nth = (int) std::min<size_t>((size_t) std::max(1, moe_ssd_io_threads()), dm_jobs.size());
        if (nth > 1 && io_pool.run(nth, dm_work)) {
            // ran on io_pool
        } else {
            dm_work();
        }
        if (dm_err) {
            std::rethrow_exception(dm_err);
        }
        const int64_t dm_wall = now_ns() - t_dm0;
        const size_t n_dm = dm_jobs.size();
        total.n += (int) n_dm;
        total.wall_ns += dm_wall;
        total.bytes += n_dm * expert_bytes;
        total.pread_bytes += n_dm * expert_bytes;
        pf_delta_streamed.fetch_add((uint64_t) n_dm, std::memory_order_relaxed);
        if (pf_ready_dst != nullptr && n_dm >= 8 && dm_wall > 0) {
            const int64_t cur_npe = dm_wall / (int64_t) n_dm;
            const int64_t prev = pf_ema_ns_per_exp.load(std::memory_order_relaxed);
            const int64_t next = (prev <= 0) ? cur_npe : (int64_t) (0.65 * (double) prev + 0.35 * (double) cur_npe);
            pf_ema_ns_per_exp.store(next, std::memory_order_relaxed);
        }
        return total;
    }

    install_timing install_pending(layer_state & state, const std::vector<pending_install> & pending,
                                   bool window_mode, bank_pf_state * pf_ready_dst = nullptr) {
        install_timing total;
        const int n = (int) pending.size();
        if (n <= 0) {
            return total;
        }

        if (!window_mode && pf_shared_routes_active) {
            return install_pending_shared_pf(state, pending, pf_ready_dst);
        }

        // Prefill RAM-hit path: when decode windows are physically separate (!phase_reuse),
        // any expert already resident in state.dec_bindings can be copied RAM->Bank at ~25-30 GB/s
        // across io_threads instead of hitting SSD!
        const std::vector<pending_install> * ssd_list = &pending;
        std::vector<pending_install> ssd_misses;
        struct ram_hit {
            int32_t src_slot;
            int32_t dst_slot;
        };
        struct fam_pair {
            const uint8_t * src_base;
            uint8_t * dst_base;
            size_t bytes;
            const std::vector<ggml_tensor *> * groups = nullptr;
            int32_t per = 0;
        };
        std::vector<ram_hit> hits;
        std::vector<fam_pair> fams;
        std::atomic<size_t> ram_hit_next{0};
        bool ram_hit_overlapped = false;
        int64_t ram_hit_t0 = 0;
        size_t ram_hit_bytes_local = 0;
        struct ram_hit_join_guard {
            moe_io_pool & pool;
            bool & active;
            ~ram_hit_join_guard() {
                if (active) {
                    pool.wait();
                    active = false;
                }
            }
        } ram_hit_guard{ ram_hit_pool, ram_hit_overlapped };

        const auto ram_hit_ctx = make_prefill_dec_ram_hit_ctx(state, window_mode);
        if (llama_moe::prefill_dec_ram_hit_eligible(ram_hit_ctx)) {
            hits.reserve((size_t) n);
            ssd_misses.reserve((size_t) n);
            for (const auto & item : pending) {
                const int32_t src_slot = llama_moe::resolve_prefill_dec_ram_hit_slot(
                    ram_hit_ctx, item.expert, [&](int32_t slot) { return state.window_slot_backed(slot); });
                if (src_slot >= 0) {
                    hits.push_back({ src_slot, item.slot });
                } else {
                    ssd_misses.push_back(item);
                }
            }
            if (!hits.empty()) {
                fams.reserve(state.bindings.size());
                bool ok = true;
                const size_t il_idx = (size_t) (&state - layers.data());
                const bool paging_layer = chunk_paging && pager && chunk_paging_pl(il_idx) >= 0;
                for (const auto & dst : state.bindings) {
                    auto src = std::find_if(state.dec_bindings.begin(), state.dec_bindings.end(),
                        [&](const binding & b) { return b.entry == dst.entry; });
                    if (src == state.dec_bindings.end() || !dst.entry || !src->tensor || !dst.tensor ||
                        !src->tensor->data || !dst.tensor->data || !src->tensor->buffer || !dst.tensor->buffer ||
                        !ggml_backend_buffer_is_host_addressable(src->tensor->buffer) ||
                        !ggml_backend_buffer_is_host_addressable(dst.tensor->buffer) ||
                        src->tiled_bytes != dst.tiled_bytes) {
                        ok = false;
                        break;
                    }
                    // Use tiled_bytes for HTP tiled expert buffers; using raw bytes_per_expert
                    // misaligns slot offsets and truncates the tail of every tiled expert!
                    const size_t copy_bytes = dst.tiled_bytes ? dst.tiled_bytes : dst.entry->bytes_per_expert;
                    const std::vector<ggml_tensor *> * groups = nullptr;
                    int32_t per = 0;
                    if (chunk_paging && !state.dec_bind_fams.empty()) {
                        const int fam_idx = std::min<int>((int) std::distance(state.dec_bindings.begin(), src),
                                                          (int) state.dec_bind_fams.size() - 1);
                        const int fam_id = fam_idx >= 0 ? state.dec_bind_fams[(size_t) fam_idx] : -1;
                        if (il_idx < window_arenas.size() && window_arenas[il_idx]) {
                            for (auto & ke : window_arenas[il_idx]->k8_entries) {
                                if (ke.il == il_idx && ke.fam == fam_id &&
                                    ke.peers.size() == (size_t) k8_backings && ke.peers[0]) {
                                    groups = &ke.peers;
                                    per = (int32_t) ke.peers[0]->ne[2];
                                    break;
                                }
                            }
                        }
                    }
                    if (paging_layer && (!groups || per <= 0)) {
                        ok = false;
                        break;
                    }
                    for (const auto & h : hits) {
                        if (h.dst_slot < 0 || h.dst_slot >= dst.tensor->ne[2]) {
                            ok = false;
                            break;
                        }
                        if (groups && per > 0) {
                            const int32_t g = h.src_slot / per;
                            if (h.src_slot < 0 || g < 0 || (size_t) g >= groups->size() ||
                                !state.window_slot_backed(h.src_slot) ||
                                !(*groups)[(size_t) g] || !(*groups)[(size_t) g]->data ||
                                !(*groups)[(size_t) g]->buffer ||
                                !ggml_backend_buffer_is_host_addressable((*groups)[(size_t) g]->buffer)) {
                                ok = false;
                                break;
                            }
                        } else if (h.src_slot < 0 || h.src_slot >= src->tensor->ne[2]) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        break;
                    }
                    fams.push_back({ (const uint8_t *) src->tensor->data,
                                     (uint8_t *) dst.tensor->data,
                                     copy_bytes,
                                     groups,
                                     per });
                }
                if (ok) {
                    ram_hit_t0 = now_ns();
                    const size_t nh = hits.size();
                    for (const auto & fp : fams) ram_hit_bytes_local += nh * fp.bytes;
                    auto work = [&]() {
                        for (;;) {
                            const size_t idx = ram_hit_next.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= nh) break;
                            const auto h = hits[idx];
                            for (const auto & fp : fams) {
                                const uint8_t * src_ptr = fp.groups && fp.per > 0
                                        ? (const uint8_t *) (*fp.groups)[(size_t) (h.src_slot / fp.per)]->data +
                                          (size_t) (h.src_slot % fp.per) * fp.bytes
                                        : fp.src_base + (size_t) h.src_slot * fp.bytes;
                                std::memcpy(fp.dst_base + (size_t) h.dst_slot * fp.bytes,
                                            src_ptr,
                                            fp.bytes);
                            }
                            if (pf_ready_dst && h.dst_slot >= 0 && h.dst_slot < 512) {
                                pf_ready_dst->ready[(size_t) h.dst_slot].store(1, std::memory_order_release);
                                const int c = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                                if ((c & 15) == 0) {
                                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                    prefill_pf_cv.notify_all();
                                }
                            }
                        }
                    };
                    // Overlap RAM->Bank memcpy with UFS O_DIRECT SSD reads whenever both are non-empty!
                    if (!ssd_misses.empty() && ram_hit_pool.start((int) std::min<size_t>(4u, nh), work)) {
                        ram_hit_overlapped = true;
                    } else {
                        const int nth = (int) std::min<size_t>((size_t) std::max(1, moe_ssd_io_threads()), nh);
                        if (nth > 1) {
                            if (!io_pool.run(nth, work)) {
                                std::vector<std::thread> workers;
                                workers.reserve((size_t) nth);
                                for (int ti = 0; ti < nth; ++ti) {
                                    workers.emplace_back(work);
                                }
                                for (auto & w : workers) w.join();
                            }
                        } else {
                            work();
                        }
                        const int64_t dt = now_ns() - ram_hit_t0;
                        total.wall_ns += dt;
                        total.n += (int) nh;
                        total.bytes += ram_hit_bytes_local;
                        total.copy_bytes += ram_hit_bytes_local;
                        prefill_ram_hits.fetch_add((uint64_t) nh, std::memory_order_relaxed);
                        prefill_ram_bytes.fetch_add((uint64_t) ram_hit_bytes_local, std::memory_order_relaxed);
                    }
                    ssd_list = &ssd_misses;
                }
            }
        }

        const int n_ssd = (int) ssd_list->size();
        int64_t ssd_wall_ns = 0;
        for (int offset = 0; offset < n_ssd; offset += kMoeSsdIoChunk) {
            const int n_wave = std::min(kMoeSsdIoChunk, n_ssd - offset);
            std::vector<pending_install> wave(
                ssd_list->begin() + offset, ssd_list->begin() + offset + n_wave);
            const install_timing t = install_packed_wave(state, wave, window_mode, pf_ready_dst);
            ssd_wall_ns += t.wall_ns;
            total.n += t.n;
            total.n_th = std::max(total.n_th, t.n_th);
            total.pack = true;
            total.wall_ns += t.wall_ns;
            total.pread_sum_ns += t.pread_sum_ns;
            total.pread_max_ns = std::max(total.pread_max_ns, t.pread_max_ns);
            total.bytes += t.bytes;
            total.unit_total_sum_ns += t.unit_total_sum_ns;
            total.unit_total_max_ns = std::max(total.unit_total_max_ns, t.unit_total_max_ns);
            total.pread_seg_sum_ns += t.pread_seg_sum_ns;
            total.pread_seg_max_ns = std::max(total.pread_seg_max_ns, t.pread_seg_max_ns);
            total.copy_seg_sum_ns += t.copy_seg_sum_ns;
            total.copy_seg_max_ns = std::max(total.copy_seg_max_ns, t.copy_seg_max_ns);
            total.upload_seg_sum_ns += t.upload_seg_sum_ns;
            total.pread_calls += t.pread_calls;
            total.pread_bytes += t.pread_bytes;
            total.copy_bytes += t.copy_bytes;
            total.direct_ok += t.direct_ok;
            total.direct_fallback += t.direct_fallback;
            total.units += t.units;
        }
        if (!window_mode && pf_ready_dst != nullptr && n_ssd >= 8 && ssd_wall_ns > 0) {
            const int64_t cur_npe = ssd_wall_ns / n_ssd;
            const int64_t prev = pf_ema_ns_per_exp.load(std::memory_order_relaxed);
            const int64_t next = (prev <= 0) ? cur_npe : (int64_t) (0.65 * (double) prev + 0.35 * (double) cur_npe);
            pf_ema_ns_per_exp.store(next, std::memory_order_relaxed);
        }
        if (ram_hit_overlapped) {
            ram_hit_pool.wait();
            ram_hit_overlapped = false;
            const int64_t dt_all = now_ns() - ram_hit_t0;
            if (dt_all > total.wall_ns) total.wall_ns = dt_all;
            total.n += (int) hits.size();
            total.bytes += ram_hit_bytes_local;
            total.copy_bytes += ram_hit_bytes_local;
            prefill_ram_hits.fetch_add((uint64_t) hits.size(), std::memory_order_relaxed);
            prefill_ram_bytes.fetch_add((uint64_t) ram_hit_bytes_local, std::memory_order_relaxed);
        }
        return total;
    }

    install_timing install_packed_wave(layer_state & state, std::vector<pending_install> & pending,
                                       bool window_mode, bank_pf_state * pf_ready_dst = nullptr) {
        install_timing t;
        const int n = (int) pending.size();
        if (n <= 0) {
            return t;
        }

        t.n = n;
        t.pack = true;
        t.bytes = (size_t) n * state.pack_bytes;

        // ── R3：按物理位置排序 + 合并相邻读 ─────────────────────────────────
        // 文件里专家的顺序由 pack 决定（manifest expert_order → expert_to_pos）。
        // 每个 wave 内按 position 升序排 pending，连续 position 切成 run；run 长 1 走
        // 原单专家路径，run 长 k>1 走一次 preadv（见 read_run_directv）。
        //
        // MERGE=1 只统计、MERGE=0 完全不变：两者都不改读取顺序，A/B 的变量只有合并。
        // managed（slot_manager）路径的 request 要逐个 finish，故不参与合并。
        const int merge_max  = merge_max_experts();
        bool any_managed = false;
        bool all_managed = true;
        for (const auto & item : pending) {
            any_managed = any_managed || (bool) item.request;
            all_managed = all_managed && (bool) item.request;
        }
        // 门控只在这里算一次：sort_demand 决定是否排序/切 run，merge_demand 决定
        // read_run_directv 是否真的发 preadv。两者都来自纯函数，日志与测试共用同一套语义。
        const llama_moe::merge_gate::decision gate = llama_moe::merge_gate::decide({
            merge_reads_mode(), merge_prefetch_mode(), io_budget ? 1 : 0, read_mode(),
            n, any_managed, all_managed});
        record_merge_gate_demand(gate, n, any_managed, all_managed);
        // managed（slot_manager / READY=1）路径也合并：读完后逐个补 finish_managed。
        // 但 io_budget 打开时不合并 —— 它按 per-expert permit 限流，一次拿 k 个 permit
        // 会改变等待/优先级语义（limit 小于 k 时还会死锁）。
        const bool merge_active = gate.sort_demand;
        if (merge_active && n > 1) {
            std::stable_sort(pending.begin(), pending.end(),
                [&](const pending_install & a, const pending_install & b) {
                    return state.expert_to_pos[(size_t) a.expert] <
                           state.expert_to_pos[(size_t) b.expert];
                });
        }

        std::vector<int> unit_first;
        std::vector<int> unit_count;
        unit_first.reserve((size_t) n);
        unit_count.reserve((size_t) n);
        for (int i = 0; i < n; ) {
            int len = 1;
            if (merge_active) {
                const int32_t p0 = state.expert_to_pos[(size_t) pending[(size_t) i].expert];
                while (i + len < n && len < merge_max &&
                       state.expert_to_pos[(size_t) pending[(size_t) (i + len)].expert] == p0 + len) {
                    ++len;
                }
            }
            unit_first.push_back(i);
            unit_count.push_back(len);
            i += len;
        }
        const size_t n_units = unit_first.size();

        std::vector<std::exception_ptr> errs(n_units);
        std::vector<int64_t> dts(n_units, 0);
        std::vector<uint8_t> merged(n_units, 0);
        std::vector<uint8_t> scattered(n_units, 0);
        std::vector<llama_moe_io_span_timing> unit_io(n_units);
        // Snapshot on the submitting thread, before the pool starts. Readers
        // must never load the caller's mutable graph_epoch themselves.
        const moe_handoff_context trace_context = {0, graph_epoch, (int32_t) (&state - layers.data()),
            handoff_thread.trace == &handoff_trace ? handoff_thread.context.rows : 0, "demand", 0, window_mode ? "window" : "bank"};
        auto read_unit = [&](size_t u) {
            const int first = unit_first[u];
            const int count = unit_count[u];
            const auto & head = pending[(size_t) first];
            auto request_context = handoff_request(trace_context, head.request);
            request_context.io_id = head.io_id;
            moe_handoff_scope trace_scope(handoff_trace.enabled() ? &handoff_trace : nullptr, request_context);
            for (int j = 0; j < count; ++j) {
                const auto & item = pending[(size_t) (first + j)];
                auto c = handoff_request(trace_context, item.request);
                c.io_id = item.io_id;
                handoff_trace.emit("IO_OWNER", c, item.expert, item.slot,
                    (int32_t) llama_moe::slot_manager::origin::demand);
            }
            // 本 unit 是否含 managed（READY=1 / slot_manager）request。合并失败时
            // managed 保持 fail-all（ownership 语义）；非 managed 才逐专家重读。
            bool unit_managed = false;
            for (int j = 0; j < count; ++j) {
                unit_managed = unit_managed || (bool) pending[(size_t) (first + j)].request;
            }

            // 逐专家读 + 发布。read_demand_unit() 在合并失败时会对本 unit 的每个
            // 专家调用且只调用一次（RK-2：不能只读第一个，也不能跳过）。
            auto read_one = [&](int j) {
                const auto & item = pending[(size_t) (first + j)];
                auto c = handoff_request(trace_context, item.request);
                c.io_id = item.io_id;
                llama_moe_io_span_timing io;
                dts[u] += item.request ? read_managed_expert(state, item.request,
                    llama_moe::io_admission::origin::demand, item.retry, false, &io) :
                    read_expert_directv(state, item.expert, item.slot, window_mode, &io);
                unit_io[u].add(io);
                if (item.request) {
                    std::lock_guard<std::mutex> lock(state.mutex);
                    if (!finish_managed(state, item.request, c, true)) {
                        throw std::runtime_error("demand expert request lost its slot ownership");
                    }
                }
                handoff_trace.emit("DEMAND_READY", c, item.expert, item.slot);
                if (pf_ready_dst && item.slot >= 0 && item.slot < 512) {
                    pf_ready_dst->ready[(size_t) item.slot].store(1, std::memory_order_release);
                    const int rc = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                    if ((rc & 15) == 0) {
                        std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                        prefill_pf_cv.notify_all();
                    }
                }
            };

            auto on_merged = [&]() {
                for (int j = 0; j < count; ++j) {
                    const auto & item = pending[(size_t) (first + j)];
                    auto c = handoff_request(trace_context, item.request);
                    c.io_id = item.io_id;
                    if (item.request) {
                        // 数据已在 read_run_directv 里落进 slot：只补记账，
                        // 然后按原语义发布（失败要回滚这次 lease）。
                        (void) read_managed_expert(state, item.request,
                            llama_moe::io_admission::origin::demand, item.retry, true);
                        std::lock_guard<std::mutex> lock(state.mutex);
                        if (!finish_managed(state, item.request, c, true)) {
                            throw std::runtime_error("demand expert request lost its slot ownership");
                        }
                    }
                    handoff_trace.emit("DEMAND_READY", c, item.expert, item.slot);
                    if (pf_ready_dst && item.slot >= 0 && item.slot < 512) {
                        pf_ready_dst->ready[(size_t) item.slot].store(1, std::memory_order_release);
                        const int rc = pf_ready_dst->ready_cnt.fetch_add(1, std::memory_order_release) + 1;
                        if ((rc & 15) == 0) {
                            std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                            prefill_pf_cv.notify_all();
                        }
                    }
                }
            };

            try {
                (void) llama_moe::merge_read_hardening::read_demand_unit(
                    count, unit_managed,
                    [&]() -> bool {
                        if (count <= 1) {
                            return false;
                        }
                        run_io_outcome out;
                        if (!read_run_directv(state, pending.data() + first, count, window_mode,
                                              gate.merge_demand, out)) {
                            return false;
                        }
                        dts[u] = out.ns;
                        unit_io[u].add(out.io);
                        merged[u] = 1;
                        scattered[u] = out.scatter ? 1 : 0;
                        return true;
                    },
                    read_one,
                    on_merged,
                    [&](const char * reason) {
                        // 非 managed：整 run 回退、逐专家重读（与 prefetch 的
                        // pfmerge::execute_plan 同语义）。每个专家只在 read_one 里读一次。
                        n_merge_fallback_runs.fetch_add(1, std::memory_order_relaxed);
                        moe_log("merge-demand-fallback: unmanaged run read failed (%s); "
                                "re-reading %d experts one by one", reason, count);
                    },
                    [&](const char *) {
                        // 原因由下面的 catch 统一打印（此时 unit 范围已知）。
                    });
            } catch (...) {
                errs[u] = std::current_exception();
                if (unit_managed) {
                    std::string reason = "unknown";
                    try {
                        std::rethrow_exception(errs[u]);
                    } catch (const std::exception & e) {
                        reason = e.what();
                    } catch (...) {
                    }
                    // managed ownership：不允许逐专家重读；明确说明 fail-all 的范围与原因，
                    // 并把本 unit 的每个 managed request 标失败（下面循环），不留 loading。
                    moe_log("merge-demand-fallback: managed fail-all unit_first=%d experts=%d: %s",
                            first, count, reason.c_str());
                }
                for (int j = 0; j < count; ++j) {
                    const auto & item = pending[(size_t) (first + j)];
                    if (item.request) {
                        std::lock_guard<std::mutex> lock(state.mutex);
                        finish_managed(state, item.request,
                            handoff_request(trace_context, item.request), false, errs[u]);
                    }
                }
            }
        };

        t.n_th = std::max(1, std::min(moe_ssd_io_threads(), (int) n_units));
        const int64_t wall0 = now_ns();
        handoff_trace.emit("DEMAND_WAVE_SUBMIT", trace_context, -1, -1, n, t.bytes);
        // 注意：单线程不能只调 read_unit(0) —— 那只会装第一个单元，
        // 其余单元被静默跳过，slot 里留着上一层/上一个 token 的旧权重，
        // 模型输出会错但不报错。这条路径只在 io_threads==1 时进入，
        // 默认 4 所以长期潜伏；把它做成可调后才会踩到。
        // 单线程还有个副作用：pending 是按物理 position 升序构建/排序的，而 experts 是
        // expert-major（offset = base + pos * stride），所以单线程等于**严格顺序读文件**，
        // 可能接近顺序读速率（实测比 4 线程的随机交织快）。
        if (t.n_th == 1) {
            for (size_t u = 0; u < n_units; ++u) {
                read_unit(u);
            }
        } else {
            std::atomic<size_t> next{0};
            auto work = [&]() {
                for (;;) {
                    const size_t u = next.fetch_add(1, std::memory_order_relaxed);
                    if (u >= n_units) break;
                    read_unit(u);
                }
            };
            if (!io_pool.run(t.n_th, work)) {
                std::vector<std::thread> threads;
                threads.reserve((size_t) t.n_th);
                try {
                    for (int th = 0; th < t.n_th; ++th) threads.emplace_back(work);
                } catch (...) {
                    for (auto & th : threads) th.join();
                    throw;
                }
                for (auto & th : threads) th.join();
            }
        }
        t.wall_ns = now_ns() - wall0;
        t.units = (uint64_t) n_units;
        for (size_t u = 0; u < n_units; ++u) {
            if (errs[u]) std::rethrow_exception(errs[u]);
            t.pread_sum_ns += dts[u];
            t.pread_max_ns = std::max(t.pread_max_ns, dts[u]);
            const llama_moe_io_span_timing & io = unit_io[u];
            t.unit_total_sum_ns += io.unit_total_ns;
            t.unit_total_max_ns  = std::max(t.unit_total_max_ns, io.unit_total_ns);
            t.pread_seg_sum_ns  += io.pread_ns;
            t.pread_seg_max_ns   = std::max(t.pread_seg_max_ns, io.pread_ns);
            t.copy_seg_sum_ns   += io.copy_ns;
            t.copy_seg_max_ns    = std::max(t.copy_seg_max_ns, io.copy_ns);
            t.upload_seg_sum_ns += io.upload_ns;
            t.pread_calls       += io.pread_calls;
            t.pread_bytes       += io.pread_bytes;
            t.copy_bytes        += io.copy_bytes;
            t.direct_ok         += io.direct_ok;
            t.direct_fallback   += io.direct_fallback;
            if (merged[u]) {
                n_merge_runs.fetch_add(1, std::memory_order_relaxed);
                n_merge_experts.fetch_add((uint64_t) unit_count[u], std::memory_order_relaxed);
                if (scattered[u]) {
                    n_merge_scatter.fetch_add(1, std::memory_order_relaxed);
                } else {
                    n_merge_zerocopy.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }

        // 每层一行，字段固定且带 schema/apk_sha。只统计本层 demand 读；
        // pread/copy/bytes 都是“实读”口径，requested_bytes 才是 n*pack_bytes。
        if (q4_io_timing_enabled()) {
            char experts[384];
            size_t used = 0;
            const int id_limit = std::min(n, 40);
            for (int i = 0; i < id_limit && used + 16 < sizeof(experts); ++i) {
                const int w = std::snprintf(experts + used, sizeof(experts) - used,
                                            i ? ",%d" : "%d", pending[(size_t) i].expert);
                if (w < 0) break;
                used += (size_t) w;
            }
            if (n > id_limit && used + 8 < sizeof(experts)) {
                std::snprintf(experts + used, sizeof(experts) - used, ",...");
            }
            const int layer = (int) (&state - layers.data());
            const uint64_t ubatch = cur.n_tokens > 0
                ? (cur.n_tokens <= 1 ? n_decode_step : n_prefill_ubatch)
                : n_decode_step;
            const char * flags = t.direct_fallback > 0 ? "pack,fallback"
                : (t.direct_ok > 0 ? "pack,direct" : "pack,buffered");
            moe_log("q4io-layer schema=1 apk_sha=%s layer=%d ubatch=%llu wall_ns=%lld "
                    "unit_total_sum_ns=%lld unit_total_max_ns=%lld pread_sum_ns=%lld pread_max_ns=%lld "
                    "copy_sum_ns=%lld copy_max_ns=%lld upload_sum_ns=%lld pread_calls=%llu "
                    "pread_bytes=%llu copy_bytes=%llu bytes=%llu requested_bytes=%llu units=%llu "
                    "direct_ok=%llu direct_fallback=%llu flags=%s experts=%s",
                q4_io_apk_sha(), layer, (unsigned long long) ubatch,
                (long long) t.wall_ns,
                (long long) t.unit_total_sum_ns, (long long) t.unit_total_max_ns,
                (long long) t.pread_seg_sum_ns, (long long) t.pread_seg_max_ns,
                (long long) t.copy_seg_sum_ns, (long long) t.copy_seg_max_ns,
                (long long) t.upload_seg_sum_ns,
                (unsigned long long) t.pread_calls,
                (unsigned long long) t.pread_bytes, (unsigned long long) t.copy_bytes,
                (unsigned long long) t.pread_bytes, (unsigned long long) t.bytes,
                (unsigned long long) t.units,
                (unsigned long long) t.direct_ok, (unsigned long long) t.direct_fallback,
                flags, experts);
        }
        return t;
    }

    llama_moe::slot_manager::ticket wait_managed(layer_state & st, llama_moe::slot_manager::ticket request,
                                                moe_handoff_context context, install_timing & total) {
        {
            moe_handoff_span waiting(handoff_trace, "JOIN_BEGIN", "JOIN_DONE", handoff_request(context, request), request.expert, request.slot);
            try {
                std::unique_lock<std::mutex> lock(st.mutex);
                st.manager->wait(request, lock);
                waiting.complete(); return request;
            } catch (const llama_moe::io_admission_cancelled &) { throw; }
            catch (...) { /* A speculative failure gets one demand retry. */ }
        }
        std::vector<pending_install> retry(1); // allocate before acquiring ownership
        llama_moe::slot_manager::result r;
        {
            std::lock_guard<std::mutex> lock(st.mutex);
            r = st.manager->acquire(request.expert, {context.epoch, 0});
            if (!r.request) throw std::runtime_error("no MoE slot for failed speculative read retry");
            trace_managed_claim(st, r, context);
        }
        if (!r.owner) {
            std::unique_lock<std::mutex> lock(st.mutex); st.manager->wait(r.request, lock); return r.request;
        }
        context = handoff_request(context, r.request);
        context.io_id = handoff_trace.new_io_id();
        handoff_trace.emit("DEMAND_READ_SUBMIT", context, r.request.expert, r.request.slot);
        retry[0] = {r.request.expert, r.request.slot, r.request, context.io_id, true};
        try {
            const auto timing = install_pending(st, retry, true);
            total.n += timing.n; total.n_th = std::max(total.n_th, timing.n_th);
            total.pread_sum_ns += timing.pread_sum_ns; total.pread_max_ns = std::max(total.pread_max_ns, timing.pread_max_ns);
            total.bytes += timing.bytes;
        } catch (...) {
            std::lock_guard<std::mutex> lock(st.mutex); finish_managed(st, r.request, context, false, std::current_exception()); throw;
        }
        return r.request;
    }

    static double ms_of(int64_t ns) {
        return ns / 1e6;
    }

    static double mib_of(size_t bytes) {
        return bytes / (1024.0 * 1024.0);
    }

    static double par_of(int64_t sum_ns, int64_t wall_ns) {
        if (wall_ns <= 0) {
            return 0.0;
        }
        return (double) sum_ns / (double) wall_ns;
    }

    bool should_log_ubatch(int n_tokens, uint64_t idx) const {
        // LLAMA_MOE_LOG_EVERY_STEP=1：每步都打，供性能归因用。
        // 稀疏打印时 counter 的累计窗口和 span 容易搞错（实测踩过），
        // 逐步打印后 span 恒为 1，消费方不用做任何归一。
        static const bool every = [] {
            const char * s = std::getenv("LLAMA_MOE_LOG_EVERY_STEP");
            return s && *s && *s != '0';
        }();
        if (every) {
            return true;
        }
        if (idx <= 8) {
            return true;
        }
        if (n_tokens <= 1) {
            return idx <= 4 || (idx % 32) == 0;
        }
        return (idx % 8) == 0;
    }

    /// 只有一个 env 显式存在时才输出 merge-gate 诊断；默认路径一行都不加，
    /// 旧日志因此仍逐字节可比。
    static bool merge_gate_log_enabled() {
        static const bool enabled = [] {
            // 「显式存在」按 getenv 非空指针判断：即使值是空串/0 也算用户设置了，
            // 此时打一行 env_off，方便确认日志开关本身生效。
            return std::getenv("LLAMA_MOE_MERGE_READS") != nullptr ||
                   std::getenv("LLAMA_MOE_MERGE_PREFETCH") != nullptr;
        }();
        return enabled;
    }

    static const char * merge_gate_managed_name(const llama_moe::merge_gate::inputs & in) {
        if (!in.any_managed && in.all_managed) return "none";
        if (in.any_managed && in.all_managed) return "all";
        return "mixed";
    }

    void record_merge_gate_demand(const llama_moe::merge_gate::decision & d, int n,
                                  bool any_managed, bool all_managed) {
        if (!merge_gate_log_enabled()) return;
        std::lock_guard<std::mutex> lock(merge_gate_mutex);
        merge_gate_state.demand_seen = true;
        merge_gate_state.demand_inputs.n = n;
        merge_gate_state.demand_inputs.any_managed = any_managed;
        merge_gate_state.demand_inputs.all_managed = all_managed;
        merge_gate_state.demand_decision = d;
    }

    void record_merge_gate_prefetch(const llama_moe::merge_gate::decision & d, int n) {
        if (!merge_gate_log_enabled()) return;
        std::lock_guard<std::mutex> lock(merge_gate_mutex);
        merge_gate_state.prefetch_seen = true;
        merge_gate_state.prefetch_inputs.n = n;
        merge_gate_state.prefetch_decision = d;
    }

    /// 每步（每个 ubatch）一行。字段固定，方便和手机日志/脚本对照：
    ///   merge-gate: reads=%d prefetch=%d io_budget=%d read_mode=%d managed=%s n=%d
    ///               -> demand=%d prefetch=%d reason=%s
    /// `demand`/`prefetch` 是门控是否允许合并（不表示本步真的发生了合并）；
    /// reason 选 demand 侧最常见的原因，demand 允许时再看 prefetch 侧。
    void log_merge_gate_step() {
        if (!merge_gate_log_enabled()) return;

        merge_gate_step snap;
        {
            std::lock_guard<std::mutex> lock(merge_gate_mutex);
            snap = merge_gate_state;
            merge_gate_state = merge_gate_step{};
        }

        const int reads    = merge_reads_mode();
        const int prefetch = merge_prefetch_mode();
        const int budget   = io_budget ? 1 : 0;
        const int rm       = read_mode();

        const char * managed = "none";
        int n = 0;
        if (snap.demand_seen) {
            n = snap.demand_inputs.n;
            managed = merge_gate_managed_name(snap.demand_inputs);
        } else if (snap.prefetch_seen) {
            n = snap.prefetch_inputs.n;
        }

        const bool demand_merge = snap.demand_seen && snap.demand_decision.merge_demand;
        const bool prefetch_merge = snap.prefetch_seen && snap.prefetch_decision.merge_prefetch;

        llama_moe::merge_gate::reason why = llama_moe::merge_gate::reason::ok;
        if (snap.demand_seen && !snap.demand_decision.merge_demand &&
            snap.demand_decision.why != llama_moe::merge_gate::reason::ok) {
            why = snap.demand_decision.why;
        } else if (snap.prefetch_seen && !snap.prefetch_decision.merge_prefetch &&
                   snap.prefetch_decision.why != llama_moe::merge_gate::reason::ok) {
            why = snap.prefetch_decision.why;
        } else if (!snap.demand_seen && !snap.prefetch_seen) {
            // 本步没有任何 demand/prefetch 批（全部命中）时也要给一个原因。
            why = llama_moe::merge_gate::decide({
                reads, prefetch, budget, rm, 0, false, true}).why;
        }

        moe_log("merge-gate: reads=%d prefetch=%d io_budget=%d read_mode=%d managed=%s "
                "n=%d -> demand=%d prefetch=%d reason=%s",
            reads, prefetch, budget, rm, managed, n,
            demand_merge ? 1 : 0, prefetch_merge ? 1 : 0,
            llama_moe::merge_gate::reason_name(why));
    }

    void flush_ubatch(const char * kind, uint64_t idx) {
        if (cur.n_layers <= 0) {
            return;
        }
        // 本步的**完整** I/O：主路径 + 预读。用全局计数器的增量，避免口径混淆。
        const uint64_t all_now = io_bytes_all.load(std::memory_order_relaxed);
        const uint64_t calls_now = io_calls_all.load(std::memory_order_relaxed);
        const int64_t proc_now = process_ns.load(std::memory_order_relaxed);
        const int64_t install_now = install_ns.load(std::memory_order_relaxed);
        const int64_t readids_now = readids_ns.load(std::memory_order_relaxed);
        const int64_t writeids_now = writeids_ns.load(std::memory_order_relaxed);
        const uint64_t arm_skip_now = lookahead.n_arm_skipped.load(std::memory_order_relaxed);
        const uint64_t wait_now     = lookahead.n_waits.load(std::memory_order_relaxed);
        const int64_t  wait_ns_now  = lookahead.n_wait_ns.load(std::memory_order_relaxed);
        const uint64_t pred_read_now = lookahead.n_pred_read.load(std::memory_order_relaxed);
        const uint64_t pf_hits_now = lookahead.n_hits.load(std::memory_order_relaxed);
        const uint64_t pf_pub_now  = lookahead.n_pred_published.load(std::memory_order_relaxed);
        const uint64_t pf_proj_runs_now = pf_proj_runs.load(std::memory_order_relaxed);
        const uint64_t pf_proj_syscalls_now = pf_proj_syscalls.load(std::memory_order_relaxed);
        const uint64_t all_delta = all_now - last_io_bytes;
        const uint64_t calls_delta = calls_now - last_io_calls;
        const int64_t proc_delta = proc_now - last_process_ns;
        // 子项与 pmgmt 用**同一段**增量（同一 span）。三者是 process_ns 的子集，
        // 差值 pmgmt_other 包含分配/淘汰/LRU/锁等待/统计等其余部分；若子项存在
        // 嵌套/重叠导致差值为负，如实打印负数，不 clamp。
        const int64_t install_delta = install_now - last_install_ns;
        const int64_t readids_delta = readids_now - last_readids_ns;
        const int64_t writeids_delta = writeids_now - last_writeids_ns;
        const int64_t pmgmt_other_delta =
            proc_delta - install_delta - readids_delta - writeids_delta;
        const uint64_t arm_skip_delta = arm_skip_now - last_arm_skipped;
        const uint64_t wait_delta = wait_now - last_wait_count;
        const int64_t wait_ns_delta = wait_ns_now - last_wait_ns;
        const uint64_t pred_read_delta = pred_read_now - last_pred_read;
        const uint64_t pf_hits_delta = pf_hits_now - last_pf_hits;
        const uint64_t pf_pub_delta  = pf_pub_now - last_pf_pub;
        const uint64_t pf_proj_runs_delta = pf_proj_runs_now - last_pf_proj_runs;
        const uint64_t pf_proj_syscalls_delta = pf_proj_syscalls_now - last_pf_proj_syscalls;
        last_io_bytes = all_now;
        last_io_calls = calls_now;
        last_process_ns = proc_now;
        last_install_ns = install_now;
        last_readids_ns = readids_now;
        last_writeids_ns = writeids_now;
        last_arm_skipped = arm_skip_now;
        last_wait_count = wait_now;
        last_wait_ns = wait_ns_now;
        last_pred_read = pred_read_now;
        last_pf_hits = pf_hits_now;
        last_pf_pub  = pf_pub_now;
        last_pf_proj_runs = pf_proj_runs_now;
        last_pf_proj_syscalls = pf_proj_syscalls_now;

        // 这些计数器只在 flush 时前进，而 flush 受 should_log_ubatch 节流。
        // 所以必须把「本次 flush 覆盖了多少步」一起打出来，否则消费方会把
        // 多步累计当成单步值（实测虚报过 24 倍）。`span=` 就是干这个的。
        const uint64_t span = idx > last_flush_idx ? idx - last_flush_idx : 1;
        last_flush_idx = idx;
        const int64_t flush_ns = now_ns();
        const double interval_s = (flush_ns - last_io_flush_ns) / 1e9;
        last_io_flush_ns = flush_ns;
        const double wall_s = cur.wall_ns / 1e9;
        const double mibs = wall_s > 0.0 ? (cur.bytes / (1024.0 * 1024.0)) / wall_s : 0.0;
        const double uniq = cur.n_layers > 0 ? (double) cur.unique_sum / (double) cur.n_layers : 0.0;
        const double avg_run = cur.runs.n > 0 ? (double) cur.runs.experts / (double) cur.runs.n : 0.0;
        // runs/step = cur.runs.n（本 ubatch 一条日志的窗口就是 step 的 span），
        // merge_syscalls/step = 按 MERGE_MAX_EXPERTS 切段后的 preadv 次数投影；
        // MERGE=0/1 的实际 syscall 数仍等于专家数（看同一行的 calls=）。
        const double scatter_pct = cur.runs.experts > 0
            ? 100.0 * (double) cur.runs.scatter_ex / (double) cur.runs.experts : 0.0;
        moe_log("%s #%llu tok=%d used=%d layers=%d unique/l=%.0f miss=%d hit=%d pack=%d/%d nth=%d "
                "pread_wall=%.0fms pread_sum=%.0fms bytes=%.0fMiB par=%.2f io=%.0fMiB/s "
                "readall=%.0fMiB calls=%llu realio=%.0fMiB/s interval_ms=%.1f span=%llu pmgmt=%.1fms "
                "pfskip=%llu pfwait=%llu/%.1fms pfread=%llu pfpub=%llu pfhit=%llu pfpredict=%llu pevsave=%llu pevforced=%llu pfcached=%llu usedpf=%llu "
                "runs=%d merge_syscalls=%d avg_run=%.1f max_run=%d zerocopy=%.0f%% scatter=%.0f%% "
                "prefetch_runs=%llu prefetch_syscalls=%llu prefetch_mode=%d "
                "install=%.1fms readids=%.1fms writeids=%.1fms pmgmt_other=%.1fms",
            kind,
            (unsigned long long) idx,
            cur.n_tokens,
            cur.n_used,
            cur.n_layers,
            uniq,
            cur.miss_sum,
            cur.unique_sum - cur.miss_sum,
            cur.pack_layers,
            cur.n_layers,
            cur.n_th,
            ms_of(cur.wall_ns),
            ms_of(cur.pread_sum_ns),
            mib_of(cur.bytes),
            par_of(cur.pread_sum_ns, cur.wall_ns),
            mibs,
            mib_of(all_delta),
            (unsigned long long) calls_delta,
            // Complete bytes and elapsed time cover the same logging interval.
            // This is process throughput, including compute between callbacks.
            interval_s > 0.0 ? (double) all_delta / (1024.0 * 1024.0) / interval_s : 0.0,
            interval_s * 1000.0,
            (unsigned long long) span,
            ms_of(proc_delta),
            (unsigned long long) arm_skip_delta,
            (unsigned long long) wait_delta,
            ms_of(wait_ns_delta),
            (unsigned long long) pred_read_delta,
            (unsigned long long) pf_pub_delta,
            (unsigned long long) pf_hits_delta,
            (unsigned long long) lookahead.n_predict_only.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_evict_saved.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_evict_forced.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_pred_cached.load(std::memory_order_relaxed),
            (unsigned long long) lookahead.n_used_from_pf.load(std::memory_order_relaxed),
            cur.runs.n,
            cur.runs.syscalls,
            avg_run,
            cur.runs.max,
            cur.runs.experts > 0 ? 100.0 * (double) cur.runs.ok_ex / (double) cur.runs.experts : 0.0,
            scatter_pct,
            (unsigned long long) pf_proj_runs_delta,
            (unsigned long long) pf_proj_syscalls_delta,
            merge_prefetch_mode(),
            ms_of(install_delta),
            ms_of(readids_delta),
            ms_of(writeids_delta),
            ms_of(pmgmt_other_delta));
        cur = ubatch_acc{};
    }

    /// 整个进程的「合并读」汇总：先答「形状」（物理连续段多少、平均多长、多少要
    /// scratch 散写），再答「实际执行」（MERGE=2 下合并了多少次、省了多少 syscall）。
    /// 形状统计与 MERGE 开关无关（MERGE=0/1/2 都会算），所以可以直接对照 identity /
    /// ordered 两种 pack；执行计数只在 MERGE=2 时非零。
    void report_merge() {
        // R4a：预读合并的投影/执行计数。MERGE_PREFETCH=0 时明确标 disabled，
        // 不产生任何非零计数，旧日志解析不受影响。
        const int pmode = merge_prefetch_mode();
        if (pmode == 0) {
            moe_log("merge-prefetch-exec: disabled merge_prefetch=0");
        } else {
            const uint64_t pe = pf_proj_experts.load(std::memory_order_relaxed);
            if (pe > 0) {
                moe_log("merge-prefetch-scan: experts=%llu runs=%llu syscalls=%llu zerocopy_runs=%llu scatter_runs=%llu merge_prefetch=%d",
                    (unsigned long long) pe,
                    (unsigned long long) pf_proj_runs.load(std::memory_order_relaxed),
                    (unsigned long long) pf_proj_syscalls.load(std::memory_order_relaxed),
                    (unsigned long long) pf_proj_zerocopy.load(std::memory_order_relaxed),
                    (unsigned long long) pf_proj_scatter.load(std::memory_order_relaxed), pmode);
            }
            moe_log("merge-prefetch-exec: runs=%llu syscalls_saved=%llu zerocopy_runs=%llu scatter_runs=%llu "
                    "experts=%llu fallback_runs=%llu merge_prefetch=%d",
                (unsigned long long) pf_exec_runs.load(std::memory_order_relaxed),
                (unsigned long long) pf_exec_saved.load(std::memory_order_relaxed),
                (unsigned long long) pf_exec_zerocopy.load(std::memory_order_relaxed),
                (unsigned long long) pf_exec_scatter.load(std::memory_order_relaxed),
                (unsigned long long) pf_exec_experts.load(std::memory_order_relaxed),
                (unsigned long long) pf_exec_fallback.load(std::memory_order_relaxed), pmode);
        }
        if (g_runs.experts <= 0) {
            return;
        }
        const double avg_run = (double) g_runs.experts / (double) g_runs.n;
        const double zc_pct  = 100.0 * (double) g_runs.ok_ex / (double) g_runs.experts;
        const double sc_pct  = 100.0 * (double) g_runs.scatter_ex / (double) g_runs.experts;
        // 全合并（按 MERGE_MAX_EXPERTS 切段）后 syscall 数占「每专家一次」的比例。
        const double syscall_ratio = (double) g_runs.syscalls / (double) g_runs.experts;
        const uint64_t mr = n_merge_runs.load(std::memory_order_relaxed);
        const uint64_t me = n_merge_experts.load(std::memory_order_relaxed);
        const uint64_t mz = n_merge_zerocopy.load(std::memory_order_relaxed);
        const uint64_t ms = n_merge_scatter.load(std::memory_order_relaxed);
        const uint64_t mf = n_merge_fallback_runs.load(std::memory_order_relaxed);
        moe_log("merge-scan: experts=%d runs=%d avg_run=%.2f max_run=%d "
                "zerocopy=%.1f%% scatter_experts=%d (%.1f%%) "
                "syscalls=%d (%.1f%% of current, avg read = %.2f experts) merge=%d",
            g_runs.experts, g_runs.n, avg_run, g_runs.max,
            zc_pct, g_runs.scatter_ex, sc_pct,
            g_runs.syscalls, 100.0 * syscall_ratio, avg_run, merge_reads_mode());
        if (mr > 0 || mf > 0) {
            moe_log("merge-exec: runs=%llu experts=%llu zerocopy_runs=%llu scatter_runs=%llu "
                    "fallback_runs=%llu syscalls_saved=%llu",
                (unsigned long long) mr, (unsigned long long) me,
                (unsigned long long) mz, (unsigned long long) ms,
                (unsigned long long) mf,
                (unsigned long long) (me > mr ? me - mr : 0));
        }
    }

    void log_io(const char * tag) {        const uint64_t miss = stats.n_miss.load(std::memory_order_relaxed);
        if (miss == 0) {
            return;
        }
        const int64_t pread_ns = stats.pread_ns.load(std::memory_order_relaxed);
        const uint64_t bytes = stats.n_bytes.load(std::memory_order_relaxed);
        moe_log("total[%s]: miss=%llu bytes=%.1f MiB pread=%.0fms",
            tag,
            (unsigned long long) miss,
            mib_of((size_t) bytes),
            pread_ns / 1e6);
    }

    const llama_model & model;
    int32_t n_expert;
    int32_t n_slots;
    int n_enabled = 0;
    int n_pack_ok = 0;
    bool shared_bank = false;
    // 按层 decode 缓存：每层分到 [layer*W, (layer+1)*W) 一段私有 slot 窗口，
    // 窗口内 LRU 跨 token 保留。prefill 不用窗口（一层要用 100+ 专家，装不下 W），
    // 仍然是「整块 bank + 每层清空」。
    //
    // W = 0 表示关闭（退回原行为：所有层共享全部 slot、每层清空）。
    int32_t decode_window = 0;
    /// 窗口适用的最大批宽（行数）。1 = 只服务单 token decode（旧行为）；更大的值让
    /// 投机验证（DSpark，批宽 = n_max+1）这类**小批次**也走窗口，靠跨轮专家复用省读盘。
    ///
    /// 由 LLAMA_MOE_WINDOW_MAX_ROWS 给出想要值，再由 resolve_decode_window() 按
    /// 缓存区容量夹紧 —— 夹紧是必须的：装不下时 process() 是抛异常（运行期崩），
    /// 不是降级。上限另外受「批宽 < 32」约束：再大就走 mul_mat_id 路径，寻址不到
    /// 每层的 `.dec` 视图。
    int32_t window_max_rows = 1;
    /// `LLAMA_MOE_LIVE_UNION` 是否**真的**放宽了批宽（= 静态不变量成立，
    /// 见 resolve_live_union_rows）。false 时运行期复核一律跳过，
    /// 行为与未开该 env 时完全一致（包括没有任何 live-union 日志）。
    bool live_union_active = false;
    /// live-union 诊断计数（只在开关**生效**时累加；默认全 0，不打日志）。
    /// 为什么要它：日志会节流，跑 bench 时光看开头几行判断不出"到底淘汰了多少次"。
    std::atomic<uint64_t> lu_decisions{0}, lu_window{0}, lu_evict{0}, lu_yield{0}, lu_bank{0};
    /// 每层**预读暂存区**的 slot 数（= 预读深度 K）。
    ///
    /// 为什么单列一块：预读的条目是「下一步可能用到」，与「跨 token 复用」是两种
    /// 不同的价值。共用一个 LRU 时，预读会在窗口满时**把跨 token 的缓存条目淘汰掉**
    /// —— 等于预读破坏缓存。分区之后两者互不干扰，覆盖变成**并集**：
    ///   缓存区 [window_start, window_start + c)          跨 token LRU
    ///   预读区 [window_start + c, window_start + c + K)  每步重填，不参与 LRU 淘汰
    int32_t prefetch_slots = 0;
    /// Dynamic-window mode: the decode tensors live in `window_arenas` (one per
    /// ownership group), not in
    /// the model's prefill-bank buffers.  `configured_prefetch` is the K to use
    /// when the window is re-created after a shrink.
    bool dynamic_window = false;
    int32_t configured_prefetch = 0;
    /// P1b：decode arena 按层组切分（LLAMA_MOE_OWNERSHIP_GROUP 层/组）。
    /// 默认 ownership_group = 层数 → 整窗一个 arena（与 P0/P1a 行为一致）。
    std::vector<std::unique_ptr<moe_window_arena>> window_arenas;
    /// 层→组 index（-1 = 该层没有 arena/未启用）
    std::vector<int32_t> layer_arena;
    /// P1b：每层 generation。局部 resize 只递增被重建组内层的 generation，
    /// harness 用它区分「合法重建」与「缓存丢失」。
    std::vector<uint64_t> layer_generation;
    /// 所有组 arena 的 backend 请求字节之和（llama_moe_window_bytes 的口径）
    size_t window_bytes = 0;
    int32_t ownership_group = 1;
    int32_t n_arena_groups = 0;

    // B fixed-VA（task-23，env-gated；默认空 = off）：
    //   fixedva_layers：启用的层（layer id）；group=layer 时 group 的 arena 固定 VA。
    //   fixedva_res：group -> 保留的 extended VA（bytes 必须与 arena buffer 一致）。
    // release 只 free arena，reservation 保留；restore 的新 arena 复用同一 VA。
    std::set<int32_t> fixedva_layers;
    struct fixedva_reservation { uint64_t va = 0; uint64_t bytes = 0; };
    std::map<int32_t, fixedva_reservation> fixedva_res;
    uint64_t window_generation = 0;
    // P3 控制器状态（llama_moe_pressure_step）
    size_t   pressure_full_bytes = 0;
    int32_t  pool_target_depth = 0;
    int32_t  pool_base_depth = 0;
    int64_t  pressure_next_pregrow_us = 0;
    int32_t  pool_prelow_mb = 1024;
    int32_t  pool_trim_mb = 768;
    int32_t  restore_step_mb = 0;
    int32_t  restore_gap_ms = 100;
    int32_t  restore_delay_ms = 0;
    int64_t  pressure_high_since_us = 0;
    int64_t  pressure_next_trim_us = 0;
    int64_t  pressure_next_release_us = 0;
    int64_t  pressure_next_restore_us = 0;
    std::mutex resize_mutex;
    /// 每层窗口的总宽度（c_il + K），下标 = layer index。见 layer_state::window_width。
    std::vector<int32_t> layer_width;
    /// 统一 LRU：预读与主路径共用**整个窗口**（不分区）。**默认开启**。
    ///
    /// 为什么分区反而慢（实测，每 24 步）：
    ///   分区   miss 53 | 预读写入 3022 | 用到的专家来自预读区 4568 | pmgmt 174ms
    ///   统一   miss 29 | 预读写入 1932 | 用到的专家来自预读区  888 | pmgmt 101ms
    /// 分区下预读区只保留 ~3 步（每步被重填），而 78% 被用到的专家都落在那里 ——
    /// 于是「热专家」用完就被冲掉、下次重读。统一 LRU 让它们自然进入跨 token LRU。
    ///
    /// 分区当初是为了防「预读把缓存成批挤出去」，但那个前提已被 arm 时的过滤消掉：
    /// 预读每层每步只新增约 2.4 个（而不是 8 个），不会造成成批淘汰。
    bool prefetch_unified = true;
    bool pf_probation = false;
    bool was_window = false;
    int protected_layer = -1;
    int last_moe_layer = -1;
    int first_moe_layer = -1;
    uint64_t graph_epoch = 0;
    const bool near_fill = [] {
        const char * value = std::getenv("LLAMA_MOE_CHUNK_NEAR_PREFETCH");
        return value && std::strcmp(value, "1") == 0;
    }();
    bool h1_front = false;
    uint64_t h1_front_eligible = 0, h1_front_attempted = 0, h1_front_candidate_ids = 0;
    uint64_t n_prefill_ubatch = 0;
    uint64_t n_decode_step = 0;
    uint64_t window_unique = 0;
    uint64_t window_miss = 0;
    uint64_t bank_unique = 0;
    uint64_t bank_miss = 0;
    ubatch_acc cur;
    // 本 ubatch（一步）内最后一次 demand / prefetch 门控判定的快照。只在
    // LLAMA_MOE_MERGE_READS / MERGE_PREFETCH 显式设置时更新；prefetch worker 与
    // 主线程都会写，用独立 mutex 保护（不碰 state.mutex，避免热路径争用）。
    struct merge_gate_step {
        bool demand_seen = false;
        llama_moe::merge_gate::inputs demand_inputs;
        llama_moe::merge_gate::decision demand_decision;
        bool prefetch_seen = false;
        llama_moe::merge_gate::inputs prefetch_inputs;
        llama_moe::merge_gate::decision prefetch_decision;
    };
    merge_gate_step merge_gate_state;
    std::mutex merge_gate_mutex;
    run_stats g_runs;   // 整进程累计；process() 只在 ith==0 上跑，单线程，无需原子
    std::vector<layer_state> layers;
    std::vector<map_userdata> userdata;
    std::unordered_map<std::string, int> fds;         // 按路径缓存的 fd（缓冲或 O_DIRECT，全进程一致）
    std::unordered_map<std::string, int> buffered_fds; // 非对齐 O_DIRECT 回退用的普通 fd（懒打开）
    std::unordered_map<int, std::string> fd_paths;    // fd -> 路径，回退时据此换普通 fd
    std::mutex fd_mutex;
    std::mutex io_mutex;
    io_stats stats;
    moe_handoff_trace handoff_trace;
    std::atomic<uint64_t> manager_coalesced{0}, manager_promoted{0}, manager_joined{0}, manager_reused{0};
    std::atomic<uint64_t> manager_reads{0}, manager_evicted{0}, manager_stale{0}, manager_failed{0};
    std::atomic<uint64_t> manager_demand_reads{0}, manager_prefetch_reads{0}, manager_prewarm_reads{0}, manager_retry_reads{0};
    std::atomic<uint64_t> manager_quota_skipped{0}, manager_capacity_skipped{0};
    // Must outlive lookahead workers, including constructor unwinding.
    std::unique_ptr<llama_moe::io_admission> io_budget;
    std::vector<llama_moe::io_admission::key> io_needed_snapshot;
    lookahead_expert_prefetch lookahead;
    ggml_tensor * lookahead_pending = nullptr;

    std::unique_ptr<const llama_model, void (*)(const llama_model *)> shared_decode_owner{
        nullptr, [](const llama_model * model) { model->release_moe_shared_bank(); }
    };
    std::unique_ptr<llama_moe::shared_slot_cache> shared_decode_cache;
    bool shared_decode_active = false;
    bool warned_multi_row_shared = false;

    void init_shared_decode() {
        if (!model.moe_shared_decode()) {
            return;
        }
        if (lookahead.enabled || matmul_split > 0 || decode_window > 0) {
            throw std::runtime_error("shared MoE decode requires window, lookahead and matmul split disabled");
        }
        if (first_moe_layer < 0 || !shared_bank) {
            throw std::runtime_error("shared MoE decode requires an aliased expert bank");
        }
        const auto & reference = layers[first_moe_layer].bindings;
        for (const auto & state : layers) {
            if (!state.enabled) {
                continue;
            }
            const auto same_storage = [](const binding & a, const binding & b) {
                return a.tensor->buffer == b.tensor->buffer && a.tensor->data == b.tensor->data &&
                       a.tensor->type == b.tensor->type && ggml_are_same_shape(a.tensor, b.tensor) &&
                       a.tiled_bytes == b.tiled_bytes;
            };
            if (!state.tiled.index ||
                    !std::equal(reference.begin(), reference.end(), state.bindings.begin(), state.bindings.end(), same_storage)) {
                throw std::runtime_error("shared MoE decode requires one compatible indexed, packed expert bank");
            }
        }
        reject_inert_slot_manager_env();
        if (!model.acquire_moe_shared_bank()) {
            throw std::runtime_error("the shared MoE expert bank is already used by another context");
        }
        shared_decode_owner.reset(&model);
        shared_decode_cache = std::make_unique<llama_moe::shared_slot_cache>(
            (int32_t) layers.size(), n_expert, n_slots);
        moe_log("shared-decode: %d slots, %d routed layers, ClassLRU", n_slots, n_enabled);
    }

    void clear_shared_decode() noexcept {
        if (shared_decode_active) {
            shared_decode_cache->clear();
            shared_decode_active = false;
        }
    }

    std::atomic<bool> parked{false};
    std::mutex park_mutex;

    // ── 命中率扫描（诊断，默认关闭）──────────────────────────────────────
    // LLAMA_MOE_SWEEP=<path> 打开，把每个 decode 步、每一层的原始记录写成一行：
    //
    //   L<layer> E:<本层真实用的专家> P:<上一层给本层预测的专家（按分数降序）>
    //
    // 为什么 dump 原始数据而不是在 C++ 里算表：命中率只取决于路由本身，与硬件无关，
    // 所以可以在 Mac 上跑一次、把文件拿来随便分析。dump 之后 cap / K 想怎么扫都行，
    // 不用为每个组合重编译。分析脚本见项目文档里的 analyze_hits.py。
    FILE * sweep_fp = nullptr;
    std::vector<std::vector<int32_t>> sweep_pred;   // sweep_pred[L] = 给层 L 的预测（来自层 L-1）

    // ── 缓存预热表（LLAMA_MOE_PREWARM=<path>）────────────────────────────
    // 文件：每行一层，行号 = 模型层号（与 sweep dump 的 `L<layer>` 同一编号），
    // 行内是逗号/空白分隔的专家 id（`#` 起注释，空行/注释行不占层号）。
    // 第一行 = 层 0，第二行 = 层 1……
    std::vector<std::vector<int32_t>> prewarm_table;
    bool prewarm_enabled = false;
    bool prefill_warm_enabled = false;

    // ── 2-Bank Ping-Pong Prefill Lookahead Prefetcher ─────────────────────
    std::mutex prefill_pf_mtx;
    std::condition_variable prefill_pf_cv;
    std::thread prefill_pf_worker;
    bool prefill_pf_stop_flag = false;
    bool prefill_pf_busy = false;
    std::atomic<bool> prefill_pf_has_state{false};
    int prefill_pf_target = -1;
    std::vector<int32_t> prefill_pf_req;
    int prefill_pf_extra_layer = -1;
    std::vector<int32_t> prefill_pf_extra;
    int prefill_pf_next_target = -1;
    std::vector<int32_t> prefill_pf_next_req;
    int prefill_pf_done_layer = -1;
    std::vector<uint8_t> prefill_pf_done_mask;
    bank_pf_state bank_pf[2];
    std::vector<prefill_phase_b_state> phase_b_states;
    std::atomic<uint64_t> prefill_ram_hits{0};
    std::atomic<uint64_t> prefill_ram_bytes{0};
    std::atomic<uint64_t> prefill_pf_submitted{0};
    std::atomic<uint64_t> prefill_pf_hits{0};
    std::atomic<uint64_t> prefill_split_phase_a_slots{0};
    std::atomic<uint64_t> prefill_split_phase_b_slots{0};
    std::atomic<int64_t>  prefill_split_wait_a_ns{0};
    std::atomic<int64_t>  prefill_split_wait_b_ns{0};
    std::atomic<int64_t>  prefill_pf_wait_ns{0};
    int64_t               pf_prev_exit_ns = 0;
    int                   pf_prev_layer = -1;
    int                   pf_prev_nrows = 0;
    double                pf_ema_htp_ns = 0.0;
    std::atomic<int64_t>  pf_ema_ns_per_exp{0};
    bool                  prefill_pf_first_layer_primed = false;

    void drain_prefill_workers(bool invalidate_pf = true) {
        prefill_warm_drain();
        prefill_pf_drain(invalidate_pf);
    }

    std::vector<int32_t> build_prefill_pf_request(
            int target,
            const ggml_tensor * lookahead_pred,
            int n_used_row,
            int n_rows,
            size_t pack_bytes,
            bool sort_by_hotness) {
        std::vector<int32_t> req;
        if (lookahead_pred) {
            std::vector<int32_t> pf_ids;
            read_i32_ids(lookahead_pred, pf_ids);
            const int pf_k = std::max(1, (int) lookahead_pred->ne[0]);
            const int pf_rows = std::max(1, (int) lookahead_pred->ne[1]);
            std::vector<uint32_t> pf_score((size_t) n_expert, 0);
            for (int r = 0; r < pf_rows; ++r) {
                const size_t base = (size_t) r * (size_t) pf_k;
                for (int k = 0; k < pf_k && base + (size_t) k < pf_ids.size(); ++k) {
                    const int32_t e = pf_ids[base + (size_t) k];
                    if (e >= 0 && e < n_expert) {
                        const uint32_t w = (k < n_used_row) ? (uint32_t) (n_used_row - k) : 1u;
                        pf_score[(size_t) e] += w;
                    }
                }
            }

            // Separate predicted experts already resident in target's decode window
            // (RAM hits copied at ~25 GB/s in parallel with UFS via ram_hit_pool, costing
            // zero UFS bandwidth) from true UFS-miss candidates. Exempting RAM hits from
            // the UFS shadow budget keeps UFS 100% utilized on warm multi-chunk prefills!
            std::vector<int32_t> ram_hits;
            std::vector<int32_t> ufs_cands;
            ufs_cands.reserve((size_t) n_expert);
            bool check_ram_hit = false;
            if (target >= 0 && target < (int) layers.size()) {
                const auto & tgt = layers[(size_t) target];
                check_ram_hit = prefill_dec_ram_hit_eligible(tgt) && tgt.dec_warmed_once;
            }
            if (check_ram_hit) {
                auto & tgt = layers[(size_t) target];
                std::lock_guard<std::mutex> lk(tgt.mutex);
                const auto ram_hit_ctx = make_prefill_dec_ram_hit_ctx(tgt, /*window_mode=*/false);
                ram_hits.reserve((size_t) n_expert);
                for (int32_t e = 0; e < n_expert; ++e) {
                    if (pf_score[(size_t) e] == 0) continue;
                    const bool is_hit = llama_moe::resolve_prefill_dec_ram_hit_slot(
                        ram_hit_ctx, e, [&](int32_t slot) { return tgt.window_slot_backed(slot); }) >= 0;
                    if (is_hit) {
                        ram_hits.push_back(e);
                    } else {
                        ufs_cands.push_back(e);
                    }
                }
            } else {
                for (int32_t e = 0; e < n_expert; ++e) {
                    if (pf_score[(size_t) e] > 0) {
                        ufs_cands.push_back(e);
                    }
                }
            }

            const double mult = moe_prefill_pf_budget_mult();
            int pf_cap = (int) ufs_cands.size();
            if (mult > 0.0) {
                // Estimate how many UFS experts can load in the shadow of Layer L's HTP
                // compute. Capping UFS candidates to the highest-confidence experts covering
                // that shadow keeps HTP 100% overlapped while slashing false-positive UFS reads.
                const double htp_ns = (pf_ema_htp_ns > 0.0)
                    ? pf_ema_htp_ns
                    : ((double) n_rows * 40000.0);
                const int64_t npe_raw = pf_ema_ns_per_exp.load(std::memory_order_relaxed);
                const double npe_ns = (npe_raw > 0)
                    ? (double) npe_raw
                    : std::max(50000.0, (double) (pack_bytes ? pack_bytes : 1048576u) / 3.5);
                const double max_cap = (double) std::max<size_t>(16, ufs_cands.size());
                const double raw_cap = (htp_ns / std::max(npe_ns, 10000.0)) * mult;
                const double clamped_cap = std::clamp(raw_cap, 16.0, max_cap);
                pf_cap = (int) std::ceil(clamped_cap);
                if (n_rows < 128) {
                    pf_cap = std::min(pf_cap, 32);
                }
            } else if (n_rows < 128) {
                pf_cap = std::min(pf_cap, 32);
            }
            if ((int) ufs_cands.size() > pf_cap) {
                std::partial_sort(ufs_cands.begin(), ufs_cands.begin() + pf_cap, ufs_cands.end(),
                    [&](int32_t a, int32_t b) {
                        if (pf_score[(size_t) a] != pf_score[(size_t) b]) {
                            return pf_score[(size_t) a] > pf_score[(size_t) b];
                        }
                        return a < b;
                    });
                ufs_cands.resize((size_t) pf_cap);
            }
            req.reserve(ram_hits.size() + ufs_cands.size());
            req.insert(req.end(), ram_hits.begin(), ram_hits.end());
            req.insert(req.end(), ufs_cands.begin(), ufs_cands.end());
            if (sort_by_hotness) {
                std::sort(req.begin(), req.end(), [&](int32_t a, int32_t b) {
                    if (pf_score[(size_t) a] != pf_score[(size_t) b]) {
                        return pf_score[(size_t) a] > pf_score[(size_t) b];
                    }
                    return a < b;
                });
            }
        } else {
            const int pf_all_rows = llama_moe_slot_runtime::prefill_prefetch_all_rows_threshold();
            if (llama_moe_slot_runtime::should_prefill_prefetch_all(n_rows, pf_all_rows)) {
                req.resize((size_t) n_expert);
                for (int32_t e = 0; e < n_expert; ++e) {
                    req[(size_t) e] = e;
                }
            }
        }
        return req;
    }

    void prefill_pf_ensure_started() {
        if (prefill_pf_worker.joinable()) {
            return;
        }
        prefill_pf_stop_flag = false;
        prefill_pf_worker = std::thread([this]() {
            for (;;) {
                int target = -1;
                std::vector<int32_t> req;
                bool is_extra = false;
                {
                    std::unique_lock<std::mutex> lk(prefill_pf_mtx);
                    prefill_pf_cv.wait(lk, [&]() {
                        return prefill_pf_stop_flag ||
                               prefill_pf_target >= 0 ||
                               (prefill_pf_extra_layer >= 0 && !prefill_pf_extra.empty()) ||
                               (prefill_pf_next_target >= 0 && !prefill_pf_next_req.empty());
                    });
                    if (prefill_pf_stop_flag) {
                        return;
                    }
                    prefill_pf_busy = true;
                    if (prefill_pf_target >= 0) {
                        target = prefill_pf_target;
                        req = std::move(prefill_pf_req);
                        prefill_pf_req.clear();
                        prefill_pf_target = -1;
                    } else if (prefill_pf_extra_layer >= 0 && !prefill_pf_extra.empty()) {
                        target = prefill_pf_extra_layer;
                        req = std::move(prefill_pf_extra);
                        prefill_pf_extra.clear();
                        prefill_pf_extra_layer = -1;
                        is_extra = true;
                    } else if (prefill_pf_next_target >= 0 && !prefill_pf_next_req.empty()) {
                        target = prefill_pf_next_target;
                        req = std::move(prefill_pf_next_req);
                        prefill_pf_next_req.clear();
                        prefill_pf_next_target = -1;
                        auto & bp = bank_pf[target & 1];
                        bp.reset_for_layer(target, n_expert);
                        for (int32_t e : req) {
                            if (e >= 0 && e < n_expert) {
                                bp.planned[(size_t) e] = 1;
                            }
                        }
                        prefill_pf_cv.notify_all();
                    }
                }
                if (target >= 0 && target < (int) layers.size() && layers[(size_t) target].enabled && !req.empty()) {
                    auto & bp = bank_pf[target & 1];
                    try {
                        std::vector<pending_install> pf_pending;
                        pf_pending.reserve(req.size());
                        for (int32_t e : req) {
                            if (e >= 0 && e < n_expert &&
                                !bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
                                pf_pending.push_back({ e, e, {}, 0 });
                            }
                        }
                        if (!pf_pending.empty()) {
                            auto & tgt_state = layers[(size_t) target];
                            if (!is_extra && prefill_split_active() && pf_pending.size() > 64) {
                                const size_t mid = pf_pending.size() / 2;
                                std::vector<pending_install> w1(pf_pending.begin(), pf_pending.begin() + (ptrdiff_t) mid);
                                std::vector<pending_install> w2(pf_pending.begin() + (ptrdiff_t) mid, pf_pending.end());
                                install_pending(tgt_state, w1, /*window_mode=*/false, &bp);
                                {
                                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                                    prefill_pf_cv.notify_all();
                                }
                                install_pending(tgt_state, w2, /*window_mode=*/false, &bp);
                            } else {
                                if (pf_pending.size() > 1) {
                                    std::sort(pf_pending.begin(), pf_pending.end(),
                                        [&](const pending_install & a, const pending_install & b) {
                                            return tgt_state.expert_to_pos[(size_t) a.expert] <
                                                   tgt_state.expert_to_pos[(size_t) b.expert];
                                        });
                                }
                                install_pending(tgt_state, pf_pending, /*window_mode=*/false, &bp);
                            }
                        }
                    } catch (const std::exception & ex) {
                        moe_log("prefill-pf-error: target=%d what=%s", target, ex.what());
                    } catch (...) {
                        moe_log("prefill-pf-error: target=%d unknown exception", target);
                    }
                    // Drain any extra misses appended for `target` while Wave 1/2 ran before marking complete.
                    for (;;) {
                        std::vector<int32_t> more;
                        {
                            std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                            if (prefill_pf_extra_layer == target && !prefill_pf_extra.empty()) {
                                more = std::move(prefill_pf_extra);
                                prefill_pf_extra.clear();
                                prefill_pf_extra_layer = -1;
                            } else {
                                bp.complete = true;
                                prefill_pf_done_layer = target;
                                prefill_pf_done_mask.assign((size_t) n_expert, 0);
                                const int lim = std::min(n_expert, 512);
                                for (int e = 0; e < lim; ++e) {
                                    if (bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
                                        prefill_pf_done_mask[(size_t) e] = 1;
                                    }
                                }
                                if (prefill_pf_target < 0 &&
                                    (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                                    (prefill_pf_next_target < 0 || prefill_pf_next_req.empty())) {
                                    prefill_pf_busy = false;
                                }
                                break;
                            }
                        }
                        if (!more.empty()) {
                            try {
                                std::vector<pending_install> ep;
                                ep.reserve(more.size());
                                for (int32_t e : more) {
                                    if (e >= 0 && e < n_expert &&
                                        !bp.ready[(size_t) e].load(std::memory_order_relaxed)) {
                                        ep.push_back({ e, e, {}, 0 });
                                    }
                                }
                                if (!ep.empty()) {
                                    auto & tgt_state = layers[(size_t) target];
                                    if (ep.size() > 1) {
                                        std::sort(ep.begin(), ep.end(),
                                            [&](const pending_install & a, const pending_install & b) {
                                                return tgt_state.expert_to_pos[(size_t) a.expert] <
                                                       tgt_state.expert_to_pos[(size_t) b.expert];
                                            });
                                    }
                                    install_pending(tgt_state, ep, /*window_mode=*/false, &bp);
                                }
                            } catch (const std::exception & ex) {
                                moe_log("prefill-pf-extra-error: target=%d what=%s", target, ex.what());
                            } catch (...) {
                                moe_log("prefill-pf-extra-error: target=%d unknown exception", target);
                            }
                        }
                    }
                    prefill_pf_cv.notify_all();
                } else {
                    std::lock_guard<std::mutex> lk(prefill_pf_mtx);
                    if (prefill_pf_target < 0 &&
                        (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                        (prefill_pf_next_target < 0 || prefill_pf_next_req.empty())) {
                        prefill_pf_busy = false;
                    }
                    prefill_pf_cv.notify_all();
                }
            }
        });
    }

    void prefill_pf_drain(bool invalidate_done) {
        if (!prefill_pf_has_state.load(std::memory_order_acquire)) {
            if (invalidate_done) {
                prefill_pf_first_layer_primed = false;
                reset_pf_delta_cursors();
            }
            return;
        }
        std::unique_lock<std::mutex> lk(prefill_pf_mtx);
        prefill_pf_cv.wait(lk, [&]() {
            return prefill_pf_stop_flag ||
                   (!prefill_pf_busy &&
                    prefill_pf_target < 0 &&
                    (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                    (prefill_pf_next_target < 0 || prefill_pf_next_req.empty()));
        });
        if (invalidate_done) {
            prefill_pf_next_target = -1;
            prefill_pf_next_req.clear();
            prefill_pf_done_layer = -1;
            bank_pf[0].layer = -1;
            bank_pf[0].complete = false;
            bank_pf[1].layer = -1;
            bank_pf[1].complete = false;
            prefill_pf_first_layer_primed = false;
            prefill_pf_has_state.store(false, std::memory_order_release);
            reset_pf_delta_cursors();
        }
    }

    void prefill_pf_submit(int target, std::vector<int32_t> && experts) {
        if (experts.empty() || target < 0 || target >= (int) layers.size() || !layers[(size_t) target].enabled) {
            return;
        }
        prefill_pf_ensure_started();
        const size_t n_sub = experts.size();
        {
            std::unique_lock<std::mutex> lk(prefill_pf_mtx);
            prefill_pf_cv.wait(lk, [&]() {
                return prefill_pf_stop_flag ||
                       (!prefill_pf_busy &&
                        prefill_pf_target < 0 &&
                        (prefill_pf_extra_layer < 0 || prefill_pf_extra.empty()) &&
                        (prefill_pf_next_target < 0 || prefill_pf_next_req.empty()));
            });
            if (prefill_pf_stop_flag) {
                return;
            }
            auto & bp = bank_pf[target & 1];
            bp.reset_for_layer(target, n_expert);
            for (int32_t e : experts) {
                if (e >= 0 && e < n_expert) {
                    bp.planned[(size_t) e] = 1;
                }
            }
            prefill_pf_target = target;
            prefill_pf_req = std::move(experts);
            prefill_pf_done_layer = -1;
            prefill_pf_busy = true;
            prefill_pf_has_state.store(true, std::memory_order_release);
        }
        prefill_pf_submitted.fetch_add((uint64_t) n_sub, std::memory_order_relaxed);
        prefill_pf_cv.notify_one();
    }

    void prefill_pf_stop() {
        {
            std::lock_guard<std::mutex> lk(prefill_pf_mtx);
            prefill_pf_stop_flag = true;
        }
        prefill_pf_cv.notify_all();
        if (prefill_pf_worker.joinable()) {
            prefill_pf_worker.join();
        }
    }

    // Async prefill->decode RAM warm worker: overlaps ~5.5 ms/layer RAM->RAM warm_from_prefill
    // with the ~55 ms DSP execution of the current layer on bank[layer % 2].
    // Always drained at the start of the next process() call (and park/destructor), so bank[layer % 2]
    // is never overwritten and dec_bindings is never raced.
    std::mutex prefill_warm_mtx;
    std::condition_variable prefill_warm_cv;
    std::thread prefill_warm_worker;
    bool prefill_warm_stop_flag = false;
    bool prefill_warm_busy = false;
    std::atomic<bool> prefill_warm_active{false};
    int prefill_warm_layer = -1;
    std::vector<int32_t> prefill_warm_experts;
    std::vector<int32_t> prefill_warm_slots;
    int prefill_warm_n_rows = 0;

    void prefill_warm_ensure_started() {
        if (prefill_warm_worker.joinable()) {
            return;
        }
        prefill_warm_stop_flag = false;
        prefill_warm_worker = std::thread([this]() {
            for (;;) {
                int target = -1;
                std::vector<int32_t> exps;
                std::vector<int32_t> slts;
                int nrows = 0;
                {
                    std::unique_lock<std::mutex> lk(prefill_warm_mtx);
                    prefill_warm_cv.wait(lk, [&]() { return prefill_warm_stop_flag || prefill_warm_busy; });
                    if (prefill_warm_stop_flag) {
                        return;
                    }
                    target = prefill_warm_layer;
                    exps = std::move(prefill_warm_experts);
                    slts = std::move(prefill_warm_slots);
                    nrows = prefill_warm_n_rows;
                    prefill_warm_experts.clear();
                    prefill_warm_slots.clear();
                }
                if (target >= 0 && target < (int) layers.size()) {
                    try {
                        warm_from_prefill(layers[(size_t) target], target, exps, slts, nrows);
                        layers[(size_t) target].dec_warmed_once = true;
                    } catch (...) {
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(prefill_warm_mtx);
                    prefill_warm_busy = false;
                    prefill_warm_active.store(false, std::memory_order_release);
                }
                prefill_warm_cv.notify_all();
            }
        });
    }

    void prefill_warm_drain() {
        if (!prefill_warm_active.load(std::memory_order_acquire)) {
            return;
        }
        std::unique_lock<std::mutex> lk(prefill_warm_mtx);
        prefill_warm_cv.wait(lk, [&]() { return !prefill_warm_busy; });
    }

    void prefill_warm_submit(int target, std::vector<int32_t> && exps, std::vector<int32_t> && slts, int nrows) {
        prefill_warm_ensure_started();
        {
            std::unique_lock<std::mutex> lk(prefill_warm_mtx);
            prefill_warm_cv.wait(lk, [&]() { return !prefill_warm_busy; });
            prefill_warm_layer = target;
            prefill_warm_experts = std::move(exps);
            prefill_warm_slots = std::move(slts);
            prefill_warm_n_rows = nrows;
            prefill_warm_busy = true;
            prefill_warm_active.store(true, std::memory_order_release);
        }
        prefill_warm_cv.notify_one();
    }

    void prefill_warm_stop() {
        {
            std::lock_guard<std::mutex> lk(prefill_warm_mtx);
            prefill_warm_stop_flag = true;
        }
        prefill_warm_cv.notify_all();
        if (prefill_warm_worker.joinable()) {
            prefill_warm_worker.join();
        }
    }

    /// 预热读入后的落位记录（层、专家、窗口内 slot 下标）。
    /// 阶段切换时用它「重新发布」映射 —— 数据没被 prefill 碰（物理分离），只有映射被清。
    struct prewarm_place { int32_t layer; int32_t expert; int32_t slot; };
    std::vector<prewarm_place> prewarm_placed;
    /// 是否已读入且尚未被阶段切换消费。consumed 时置回 false（一次性），
    /// park（每轮结束）也会清掉 —— 下一轮必须重新 prewarm_experts()。
    bool prewarm_ready = false;

    void prewarm_init() {
        const char * path = std::getenv("LLAMA_MOE_PREWARM");
        if (!path || !*path) {
            return;
        }
        FILE * fp = std::fopen(path, "r");
        if (!fp) {
            moe_log("prewarm: 打不开表文件 %s", path);
            return;
        }
        prewarm_table.assign(layers.size(), {});
        char buf[16384];
        int li = 0;
        int total = 0;
        while (li < (int) layers.size() && std::fgets(buf, sizeof(buf), fp)) {
            const char * p = buf;
            while (*p == ' ' || *p == '\t') {
                ++p;
            }
            if (*p == '#' || *p == '\n' || *p == '\r' || *p == '\0') {
                continue;   // 注释 / 空行不占层号
            }
            std::vector<int32_t> ids;
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == ',') {
                    ++p;
                }
                if (!*p || *p == '\n' || *p == '\r' || *p == '#') {
                    break;
                }
                char * end = nullptr;
                const long v = std::strtol(p, &end, 10);
                if (end == p) {
                    ++p;
                    continue;
                }
                if (v >= 0 && v < n_expert) {
                    ids.push_back((int32_t) v);
                }
                p = end;
            }
            prewarm_table[(size_t) li] = std::move(ids);
            total += (int) prewarm_table[(size_t) li].size();
            li++;
        }
        std::fclose(fp);
        prewarm_enabled = total > 0 && decode_window > 0;
        moe_log("prewarm: 表 %s -> %d 层 / %d 个专家, decode_window=%d, enabled=%s",
                path, li, total, (int) decode_window, prewarm_enabled ? "on" : "off");
        if (decode_window <= 0) {
            moe_log("prewarm: 窗口未开（LLAMA_MOE_DECODE_WINDOW=0），预热不会生效");
        }
        // 持久 pin：把热表钉进窗口，LRU 永不淘汰（`LLAMA_MOE_PREWARM_PIN=0` 可关）。
        // 与每步清的 protected_experts 不同，这份是常驻的。
        if (prewarm_enabled) {
            const char * pv = std::getenv("LLAMA_MOE_PREWARM_PIN");
            const bool pin = !(pv && *pv && *pv == '0');
            int n_pin_layers = 0, n_pin_total = 0;
            for (size_t il = 0; il < prewarm_table.size() && il < layers.size(); ++il) {
                auto & st = layers[il];
                std::fill(st.pinned_experts.begin(), st.pinned_experts.end(), 0);
                if (!pin) {
                    continue;
                }
                int n_pin = 0;
                for (int32_t e : prewarm_table[il]) {
                    if (e >= 0 && e < (int32_t) st.pinned_experts.size() && !st.pinned_experts[(size_t) e]) {
                        st.pinned_experts[(size_t) e] = 1;
                        ++n_pin;
                    }
                }
                const int32_t cap = st.window_width > 0 ? st.window_width - prefetch_slots : 0;
                if (cap > 0 && n_pin > cap) {
                    moe_log("prewarm: layer %zu 的 pin %d 超过容量 %d，本层不 pin", il, n_pin, (int) cap);
                    std::fill(st.pinned_experts.begin(), st.pinned_experts.end(), 0);
                    n_pin = 0;
                }
                if (n_pin > 0) {
                    ++n_pin_layers;
                    n_pin_total += n_pin;
                }
            }
            moe_log("prewarm: pin %s（%d 层 / %d 个专家常驻，LRU 不淘汰）",
                    pin ? "on" : "off", n_pin_layers, n_pin_total);
        }
    }

    void sweep_init() {
        const char * path = std::getenv("LLAMA_MOE_SWEEP");
        if (!path || !*path) {
            return;
        }
        sweep_fp = fopen(path, "w");
        if (!sweep_fp) {
            moe_log("sweep: 无法打开 %s", path);
            return;
        }
        sweep_pred.assign(layers.size(), {});
        fprintf(sweep_fp, "# layer real_experts | predicted_experts(desc)\n");
        moe_log("sweep: 记录到 %s（每 decode 步每层一行）", path);
    }

    void sweep_write(int layer, const std::vector<int32_t> & used, const std::vector<int32_t> & pred) {
        if (!sweep_fp) {
            return;
        }
        fprintf(sweep_fp, "L%d E:", layer);
        for (size_t i = 0; i < used.size(); ++i) {
            fprintf(sweep_fp, "%s%d", i ? "," : "", used[i]);
        }
        fprintf(sweep_fp, " P:");
        for (size_t i = 0; i < pred.size(); ++i) {
            fprintf(sweep_fp, "%s%d", i ? "," : "", pred[i]);
        }
        fprintf(sweep_fp, "\n");
    }

    /// prefill 时记录**最后一个 token** 用的专家（`P<layer> E:...`）。
    ///
    /// 用途：验证「prefill 能否给 decode 留一份初始缓存」。
    /// prefill 每层要用 100+ 个专家，装不进按层窗口（c=24），所以 prefill 必须用
    /// 整块 bank、逐层清空 —— 结束时 bank 里只剩最后一层的数据。但**最后一个 token
    /// 用的 8 个专家是 decode 第一步最可能的邻居**，可以单独留下来当种子。
    void sweep_write_prefill(int layer, const int32_t * ids, int n_ids, int n_tokens) {
        if (!sweep_fp || n_tokens <= 0) {
            return;
        }
        const int32_t * last = ids + (size_t) (n_tokens - 1) * n_ids;
        fprintf(sweep_fp, "P%d E:", layer);
        for (int i = 0; i < n_ids; ++i) {
            fprintf(sweep_fp, "%s%d", i ? "," : "", last[i]);
        }
        fprintf(sweep_fp, "\n");
    }

    std::vector<ggml_backend_buffer_t> expert_buffers() const {
        std::set<ggml_backend_buffer_t> uniq;
        auto add = [&](const std::vector<binding> & bs) {
            for (const auto & b : bs) {
                ggml_tensor * t = b.tensor;
                if (!t) {
                    continue;
                }
                ggml_backend_buffer_t buf = t->buffer;
                if (!buf && t->view_src) {
                    buf = t->view_src->buffer;
                }
                if (buf) {
                    uniq.insert(buf);
                }
            }
        };
        for (const auto & st : layers) {
            add(st.bindings);
            add(st.dec_bindings);
        }
        return { uniq.begin(), uniq.end() };
    }

    void park_expert_memory() {
        if (!park_window_enabled()) {
            return;
        }
        prefill_warm_drain();
        prefill_pf_drain(true);
        lookahead.drain();
        release_pf_delta_pool();
        std::lock_guard<std::mutex> lk(park_mutex);
        if (parked.load(std::memory_order_relaxed)) {
            return;
        }
        // 一轮结束：窗口数据随本轮 decode churn 过，落位记录作废。
        prewarm_ready = false;
        prewarm_placed.clear();
        int n_ok = 0;
        for (ggml_backend_buffer_t buf : expert_buffers()) {
            metal_buf_fn fn = lookup_metal_buf_fn(buf, "ggml_backend_metal_buffer_park");
            if (fn && fn(buf)) {
                n_ok++;
            }
        }
        for (auto & st : layers) {
            if (st.enabled) {
                std::lock_guard<std::mutex> state_lock(st.mutex);
                st.dec_warmed_once = false;
                if (st.manager) {
                    st.manager->release_selected(); st.manager->reset_binding();
                    handoff_trace.emit("BINDING_RESET", {0, graph_epoch, (int32_t) (&st - layers.data()), 0, "control", 0,
                        "window", st.manager->binding_generation()});
                }
                clear_layer_cache(st);
            }
        }
        protected_layer = -1;
        was_window = false;
        parked.store(true, std::memory_order_release);
        moe_log("park expert memory: %d metal buffer(s)", n_ok);
    }

    void ensure_unparked() {
        if (!parked.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard<std::mutex> lk(park_mutex);
        if (!parked.load(std::memory_order_relaxed)) {
            return;
        }
        for (ggml_backend_buffer_t buf : expert_buffers()) {
            metal_buf_fn fn = lookup_metal_buf_fn(buf, "ggml_backend_metal_buffer_unpark");
            if (fn && !fn(buf)) {
                throw std::runtime_error("failed to unpark MoE expert Metal buffer");
            }
        }
        parked.store(false, std::memory_order_release);
        moe_log("unparked expert memory");
    }
};

void llama_moe_slot_runtime::map_custom_slab(
        ggml_tensor * dst,
        const ggml_tensor * ids_unused,
        const ggml_tensor * expert_ids,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(ids_unused);
    if (ith != 0) return;
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, expert_ids, dst, data->deferred);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    // 这里在**图执行期间**被调用（CPU 自定义 op），所以这段耗时直接落在关键路径上。
    // 每层一次、每 token 40 次，量出来才能知道它是不是瓶颈。
    const int64_t t0 = now_ns();
    // process() 在 first_moe_layer 上会递增 graph_epoch；MAP_BEGIN/END 必须带同一个
    // epoch，否则每 verify 的第一层会被记到上一轮。
    auto * pimpl = data->runtime->pimpl.get();
    const uint64_t epoch = pimpl->graph_epoch + (data->layer == pimpl->first_moe_layer ? 1 : 0);
    const moe_handoff_context map_context = {0, epoch, data->layer, (int32_t) src->ne[1], "graph", 0, "graph"};
    moe_handoff_map_span map_span(&pimpl->handoff_trace, map_context, t0);
    data->runtime->process(data->layer, src, dst);
    const int64_t t1 = now_ns();
    data->runtime->add_process_ns(t1 - t0);
    map_span.finish(t1);
}

void llama_moe_slot_runtime::map_custom_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    auto * pimpl = data->runtime->pimpl.get();
    const uint64_t epoch = pimpl->graph_epoch + (data->layer == pimpl->first_moe_layer ? 1 : 0);
    const moe_handoff_context map_context = {0, epoch, data->layer, (int32_t) a->ne[1], "graph", 0, "graph"};
    moe_handoff_map_span map_span(&pimpl->handoff_trace, map_context, t0);
    data->runtime->process(data->layer, a, dst, b);
    const int64_t t1 = now_ns();
    data->runtime->add_process_ns(t1 - t0);
    map_span.finish(t1);
}

void llama_moe_slot_runtime::map_custom_prefill_a(
        ggml_tensor * dst,
        const ggml_tensor * src,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, src, dst, /*deferred=*/true, nullptr);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_prefill_a_lookahead(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process(data->layer, a, dst, /*deferred=*/true, b);
    data->runtime->add_process_ns(now_ns() - t0);
}

void llama_moe_slot_runtime::map_custom_prefill_b(
        ggml_tensor * dst,
        const ggml_tensor * a,
        const ggml_tensor * b,
        int ith,
        int nth,
        void * userdata) {
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    const int64_t t0 = now_ns();
    data->runtime->process_prefill_phase_b(data->layer, dst);
    data->runtime->add_process_ns(now_ns() - t0);
}

llama_moe_slot_runtime::llama_moe_slot_runtime(const llama_model & model) :
    pimpl(std::make_unique<impl>(model)) {
    for (auto & item : pimpl->userdata) {
        item.runtime = this;
    }
}

llama_moe_slot_runtime::~llama_moe_slot_runtime() = default;

void llama_moe_slot_runtime::discard_deferred() {
    for (auto & pending : pimpl->deferred) {
        pending.clear();
    }
}

bool llama_moe_slot_runtime::uses_layer(int layer) const {
    return layer >= 0 && layer < (int) pimpl->layers.size() && pimpl->layers[layer].enabled;
}




int llama_moe_slot_runtime::matmul_split() const {
    return pimpl->matmul_split;
}

/// A2 的 phase B 节点：把 slot_ids 拷一份作为输出（这样本节点自然依赖 phase A），
/// 同时依赖前段专家的 matmul 输出 `b` —— 于是调度器会把它排在前段算完之后、
/// 后段 matmul 之前执行。
void llama_moe_slot_runtime::map_custom_deferred(
        ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b,
        int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    GGML_UNUSED(b);
    if (ith != 0) {
        return;
    }
    auto * data = static_cast<llama_moe_slot_runtime::impl::map_userdata *>(userdata);
    memcpy(dst->data, a->data, ggml_nbytes(a));
    data->runtime->process_deferred(data->layer);
}

ggml_tensor * llama_moe_slot_runtime::build_deferred_trigger(
        ggml_context * ctx, ggml_tensor * slot_ids, ggml_tensor * dep, int layer) {
    return ggml_map_custom2(ctx, slot_ids, dep, map_custom_deferred, 1, &pimpl->userdata[(size_t) layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_prefill_phase_a(
        ggml_context * ctx, ggml_tensor * expert_ids, int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    ggml_tensor * pred = pimpl->lookahead_pending;
    pimpl->lookahead_pending = nullptr;
    if ((pimpl->lookahead.enabled || prefill_prefetch_enabled()) && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_prefill_a_lookahead, 1, &pimpl->userdata[(size_t) layer]);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom_prefill_a, 1, &pimpl->userdata[(size_t) layer]);
}

ggml_tensor * llama_moe_slot_runtime::build_prefill_phase_b(
        ggml_context * ctx, ggml_tensor * ids_a, ggml_tensor * dep, int layer) {
    return ggml_map_custom2(ctx, ids_a, dep, map_custom_prefill_b, 1, &pimpl->userdata[(size_t) layer]);
}

void llama_moe_slot_runtime::process_prefill_phase_b(int layer, ggml_tensor * ids_b) {
    if (layer < 0 || layer >= (int) pimpl->layers.size()) {
        return;
    }
    if ((size_t) layer >= pimpl->phase_b_states.size() || !pimpl->phase_b_states[(size_t) layer].active) {
        const size_t n = (size_t) ids_b->ne[0] * (size_t) ids_b->ne[1];
        std::vector<int32_t> empty_ids(n, -1);
        pimpl->write_i32_ids(ids_b, empty_ids);
        return;
    }
    auto & pbs = pimpl->phase_b_states[(size_t) layer];
    auto & state = pimpl->layers[(size_t) layer];
    if (pbs.has_b) {
        const int64_t tw0 = now_ns();
        auto & bp = pimpl->bank_pf[layer & 1];
        std::unique_lock<std::mutex> lk(pimpl->prefill_pf_mtx);
        pimpl->prefill_pf_cv.wait(lk, [&]() {
            return bp.layer != layer || bp.complete || pimpl->prefill_pf_stop_flag;
        });
        const int64_t dw = now_ns() - tw0;
        pimpl->prefill_split_wait_b_ns.fetch_add(dw, std::memory_order_relaxed);
        int not_ready = 0;
        for (int32_t e : pbs.experts) {
            if (e >= 0 && e < 512 && !bp.ready[(size_t) e].load(std::memory_order_acquire)) {
                not_ready++;
            }
        }
        if (not_ready > 0 || bp.layer != layer) {
            moe_log("prefill-phase-b-ERROR: layer=%d bp.layer=%d bp.complete=%d not_ready=%d",
                    layer, bp.layer, bp.complete ? 1 : 0, not_ready);
        }
    }
    {
        const int64_t t0 = now_ns();
        pimpl->write_i32_ids(ids_b, pbs.ids_b);
        pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    if (pbs.need_warm && pimpl->prefill_warm_rows() > 0 && !state.dec_overlaps_prefill) {
        if (!pimpl->verify_slot_enabled()) {
            pimpl->prefill_warm_submit(layer, std::move(pbs.experts), std::move(pbs.full_slots), pbs.n_rows);
        } else {
            pimpl->warm_from_prefill(state, layer, pbs.experts, pbs.full_slots, pbs.n_rows);
            state.dec_warmed_once = true;
        }
    }
    pbs.active = false;
    pbs.ids_b.clear();
    pbs.experts.clear();
    pbs.full_slots.clear();
}

void llama_moe_slot_runtime::add_process_ns(int64_t ns) {
    pimpl->process_ns.fetch_add(ns, std::memory_order_relaxed);
}

bool llama_moe_slot_runtime::lookahead_prefetch_enabled() const {
    return pimpl->lookahead.enabled;
}

bool llama_moe_slot_runtime::prefill_prefetch_enabled() const {
    return pimpl->prefill_pf_active();
}

bool llama_moe_slot_runtime::prefill_split_overlap_enabled() const {
    return pimpl->prefill_split_active();
}

bool llama_moe_slot_runtime::prefill_cache_warmed() const {
    for (const auto & st : pimpl->layers) {
        if (pimpl->prefill_dec_ram_hit_eligible(st)) {
            return st.dec_warmed_once;
        }
    }
    return false;
}

void llama_moe_slot_runtime::prefetch_first_layer(int n_rows) {
    if (n_rows <= lookahead_prefetch_max_rows() || !pimpl->prefill_pf_active()) {
        return;
    }
    const int l0 = pimpl->first_moe_layer;
    if (l0 < 0 || (size_t) l0 >= pimpl->layers.size() || !pimpl->layers[(size_t) l0].enabled) {
        return;
    }
    ensure_unparked();
    if (pimpl->lookahead.enabled) {
        pimpl->lookahead.reset();
        pimpl->lookahead.drain();
    }
    pimpl->prefill_warm_drain();
    pimpl->prefill_pf_drain(true);
    if (pimpl->pf_shared_routes_active) {
        // Ensure prior chunk's async DSP execution on Bank 0 has completed before
        // overwriting Bank 0's delta chunks / route tables for Layer 0.
        pimpl->sync_pf_dsp();
        pimpl->pf_chunk_gen.fetch_add(1, std::memory_order_acq_rel);
        pimpl->reset_pf_delta_cursors();
    }
    if (pimpl->protected_layer >= 0) {
        auto & previous = pimpl->layers[(size_t) pimpl->protected_layer];
        std::lock_guard<std::mutex> release(previous.mutex);
        if (previous.manager) {
            previous.manager->release_selected();
        } else {
            std::fill(previous.protected_experts.begin(), previous.protected_experts.end(), 0);
        }
        pimpl->protected_layer = -1;
    }
    if (pimpl->model.moe_phase_reuse()) {
        for (auto & st : pimpl->layers) {
            if (!st.enabled || !st.dec_overlaps_prefill) continue;
            std::lock_guard<std::mutex> lk(st.mutex);
            if (st.manager) st.manager->reset_binding();
            llama_moe_slot_runtime::impl::clear_layer_cache(st);
        }
    }
    std::vector<int32_t> pf_all((size_t) pimpl->n_expert);
    for (int32_t e = 0; e < pimpl->n_expert; ++e) {
        pf_all[(size_t) e] = e;
    }
    pimpl->prefill_pf_submit(l0, std::move(pf_all));
    pimpl->prefill_pf_first_layer_primed = true;
}

int llama_moe_slot_runtime::lookahead_prefetch_depth() const {
    return pimpl->lookahead.enabled ? (int) pimpl->lookahead.depth : 0;
}

/// 跨层流水 horizon：一次性把接下来 horizon 层的 gate 都算出来（都用当前层的
/// attn_post_norm 当 hidden 的近似），于是读盘可以提前 horizon 层发起。
/// **默认 2**；1 = 旧行为；上限 8（再多预测精度会崩，见 exps/pipe-in-layer 的 recall(k)）。
int llama_moe_slot_runtime::lookahead_horizon() const {
    // 这里**直接给值**，不再看 pimpl->lookahead.enabled。
    //
    // 原因（2026-11-05 由独立评审纠正过一次）：**在启用预取且 depth 有效时**，
    // `enabled` 在构造期就由 init() → set_depth() 置 true（见 `:424` → `:451`），
    // 建图时早已是 true；env 关掉预取、或 bank 太小导致 depth 归一化为 0 时才是 false。
    // 而唯一调用方 qwen35moe 外层已经用 `lookahead_prefetch_enabled()`（= 同一个 enabled）
    // 闸过一遍：它为 false 时**一块预测都不建**。所以原来的 `if (!enabled) return 1;`
    // 在可达路径上不可达，删掉它是去冗余检查，**不是** bug 修复 —— 曾一度误当成
    // 「horizon 从未生效」的证据，已更正（exps/pipe-in-layer-20261105/README.md §3.33）。
    // 保留这条约束的语义：建不建块由调用方判，这里只负责给值。
    return moe_lookahead_horizon();
}

// Opt-in: speculative verification can overlap next-layer expert I/O too.
// Clamp to the established window capacity so prefill stays on its shared bank.
int llama_moe_slot_runtime::lookahead_prefetch_max_rows() const {
    const char * value = std::getenv("LLAMA_MOE_PREFETCH_MAX_ROWS");
    const int requested = value ? std::atoi(value) : 1;
    const int capacity = pimpl->direct_prefetch ? 8 : (int) pimpl->window_max_rows;
    return std::max(1, std::min(requested, capacity));
}

int llama_moe_slot_runtime::decode_window() const {
    return (int) pimpl->decode_window;
}

int llama_moe_slot_runtime::window_max_rows() const {
    return (int) pimpl->window_max_rows;
}

uint64_t llama_moe_slot_runtime::window_generation() const {
    return pimpl->window_generation;
}

int64_t llama_moe_slot_runtime::total_unique() const {
    return pimpl->unique_sum.load(std::memory_order_relaxed);
}

int64_t llama_moe_slot_runtime::total_miss() const {
    return (int64_t) pimpl->stats.n_miss.load(std::memory_order_relaxed);
}

size_t llama_moe_slot_runtime::pool_bytes() const {
    if (pimpl->global_slots) {
        std::lock_guard<std::mutex> lock(pimpl->packed_mutex);
        return pimpl->packed_chunks.size() * pimpl->packed_chunk_bytes;
    }
    size_t n = 0;
    for (const auto & a : pimpl->fallback_pool) if (a) n += a->bytes;
    for (const auto & a : pimpl->fallback_active) if (a) n += a->bytes;
    return n;
}

size_t llama_moe_slot_runtime::pressure_full_bytes() const {
    if (pimpl->global_slots) return pimpl->packed_limit * pimpl->packed_chunk_bytes;
    return pimpl->pressure_full_bytes;
}

bool llama_moe_slot_runtime::decode_in_flight() const {
    return pimpl->decode_active.load(std::memory_order_relaxed) != 0;
}

int64_t llama_moe_slot_runtime::pressure_step(int32_t low_mb, int32_t high_mb,
                                               int32_t need_mb, int32_t cooldown_ms) {
    return pimpl->pressure_step(low_mb, high_mb, need_mb, cooldown_ms);
}

static bool moe_k8_view_active() {
    const char * e = std::getenv("LLAMA_MOE_K8_VIEW");
    return e && *e && *e != '0';
}

size_t llama_moe_slot_runtime::release_window_slabs(size_t target_bytes) {
    if (moe_k8_view_active()) {
        moe_log("K8-view MVP: release_window_slabs rejected（K8 层不支持 release）");
        return 0;
    }
    return pimpl->release_window_slabs(target_bytes);
}

size_t llama_moe_slot_runtime::restore_window_slabs(size_t target_bytes) {
    if (moe_k8_view_active()) {
        moe_log("K8-view MVP: restore_window_slabs rejected（K8 层不支持 restore）");
        return 0;
    }
    return pimpl->restore_window_slabs(target_bytes);
}

size_t llama_moe_slot_runtime::decode_window_bytes() const {
    return pimpl->window_bytes;
}

bool llama_moe_slot_runtime::chunk_paging_enabled() const {
    return pimpl->chunk_paging;
}

bool llama_moe_slot_runtime::chunk_paging_needs_tick() const {
    return pimpl->chunk_paging_needs_tick();
}

int64_t llama_moe_slot_runtime::chunk_paging_tick(int64_t sync_us) {
    return pimpl->chunk_paging_tick(sync_us);
}

size_t llama_moe_slot_runtime::chunk_paging_mapped_bytes() const {
    if (pimpl->direct_buft) {
        std::lock_guard<std::mutex> lock(pimpl->packed_mutex);
        return pimpl->packed_chunks.size() * pimpl->packed_chunk_bytes;
    }
    // Quarantined payload remains mapped even after the window switches to the bank,
    // so it must stay visible after chunk_paging is cleared and the mapped ledger
    // is reset. The non-quarantined mapped ledger is only valid while paging is on;
    // when paging was never enabled both terms are zero.
    return (pimpl->chunk_paging ? pimpl->chunk_paging_mapped_bytes : 0) +
           pimpl->paging_quarantined_bytes;
}

int32_t llama_moe_slot_runtime::chunk_paging_resident_chunks() const {
    if (pimpl->global_slots) {
        std::lock_guard<std::mutex> lock(pimpl->packed_mutex);
        return (int32_t) pimpl->global_slots->size();
    }
    // 契约（include/llama.h）：未启用 paging 返回 -1（0 是"paging 开但 0 常驻"）。
    return pimpl->pager ? pimpl->pager->resident_chunks() : -1;
}

uint64_t llama_moe_slot_runtime::layer_generation(int32_t layer) const {
    if (layer < 0 || (size_t) layer >= pimpl->layer_generation.size()) {
        return 0;
    }
    return pimpl->layer_generation[(size_t) layer];
}

int32_t llama_moe_slot_runtime::layer_cached_experts(int32_t layer) const {
    if (layer < 0 || (size_t) layer >= pimpl->layers.size()) {
        return -1;
    }
    const auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled) {
        return -1;
    }
    int32_t n = 0;
    for (int32_t slot : st.expert_to_slot) {
        if (slot != kSlotFree) {
            ++n;
        }
    }
    return n;
}

uint64_t llama_moe_slot_runtime::layer_cache_digest(int32_t layer) const {
    if (layer < 0 || (size_t) layer >= pimpl->layers.size()) return 0;
    const auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled || st.dec_bindings.empty()) return 0;
    uint64_t h = 1469598103934665603ull;
    for (size_t si = 0; si < st.expert_to_slot.size(); ++si) {
        const int32_t slot = st.expert_to_slot[si];
        if (slot == kSlotFree) continue;
        for (const auto & b : st.dec_bindings) {
            const ggml_tensor * t = b.tensor;
            if (!t || !t->data || !t->buffer || !b.entry ||
                !ggml_backend_buffer_is_host_addressable(t->buffer)) return 0;
            if (slot < 0 || slot >= t->ne[2]) return 0;
            const size_t bytes = b.entry->bytes_per_expert;
            const size_t off = (size_t) slot * bytes;
            if (off + bytes > ggml_nbytes(t)) return 0;
            const uint8_t * p = (const uint8_t *) t->data + off;
            for (size_t i = 0; i < bytes; ++i) {
                h ^= p[i];
                h *= 1099511628211ull;
            }
        }
    }
    return h == 0 ? 1 : h;
}

bool llama_moe_slot_runtime::resize_decode_window(int width) {
    if (pimpl->chunk_paging || !pimpl->suspended_layer_width.empty()) {
        moe_log("chunk-paging: geometry resize rejected (paging owns the chunk table)");
        return false;
    }
    if (moe_k8_view_active() || pimpl->has_k8_split()) {
        moe_log("K8 experiment: geometry resize rejected");
        return false;
    }
    return pimpl->resize_decode_window(width);
}

bool llama_moe_slot_runtime::resize_decode_window_layers(const std::vector<int32_t> & widths) {
    if (pimpl->chunk_paging || !pimpl->suspended_layer_width.empty()) {
        moe_log("chunk-paging: geometry resize rejected (paging owns the chunk table)");
        return false;
    }
    if (moe_k8_view_active() || pimpl->has_k8_split()) {
        moe_log("K8 experiment: geometry resize rejected");
        return false;
    }
    return pimpl->resize_decode_window_layers(widths);
}

void llama_moe_slot_runtime::park_expert_memory() {
    pimpl->park_expert_memory();
}

void llama_moe_slot_runtime::ensure_unparked() {
    pimpl->ensure_unparked();
}

int32_t llama_moe_slot_runtime::prefill_warm_rows() const {
    return pimpl->prefill_warm_rows();
}

void llama_moe_slot_runtime::set_prefill_warm_enabled(bool enabled) {
    pimpl->prefill_warm_enabled = enabled;
}

void llama_moe_slot_runtime::spec_feedback(int32_t n_accepted) {
    if (!pimpl->spec_demote_enabled) {
        for (auto & st : pimpl->layers) {
            if (!st.enabled) {
                continue;
            }
            std::lock_guard<std::mutex> lk(st.mutex);
            st.spec_miss_count = 0;
        }
        return;
    }
    if (n_accepted < 0) {
        return;
    }
    for (auto & st : pimpl->layers) {
        if (!st.enabled) {
            continue;
        }
        std::lock_guard<std::mutex> lk(st.mutex);
        const size_t n = st.spec_miss_count;
        st.spec_miss_count = 0;
        if (n == 0) {
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            if ((int32_t) st.spec_miss_min_row[i] <= n_accepted) {
                continue;
            }
            const int32_t expert = st.spec_miss_exp[i];
            if (expert < 0 || expert >= pimpl->n_expert) {
                continue;
            }
            if (st.manager) {
                st.manager->demote(expert);
            } else if ((size_t) expert < st.expert_to_slot.size()) {
                const int32_t slot = st.expert_to_slot[(size_t) expert];
                if (slot >= 0 && (size_t) slot < st.slot_age.size()) {
                    st.slot_age[(size_t) slot] = 0;
                }
            }
        }
    }
}

void llama_moe_slot_runtime::prewarm_experts() {
    pimpl->prewarm_experts();
}

llama_moe_slot_runtime::counters llama_moe_slot_runtime::counters_snapshot() const {
    counters c;
    c.process  = pimpl->process_ns.load(std::memory_order_relaxed);
    c.readids  = pimpl->readids_ns.load(std::memory_order_relaxed);
    c.install  = pimpl->install_ns.load(std::memory_order_relaxed);
    c.writeids = pimpl->writeids_ns.load(std::memory_order_relaxed);
    c.miss     = (int64_t) pimpl->stats.n_miss.load(std::memory_order_relaxed);
    c.bytes    = (int64_t) pimpl->stats.n_bytes.load(std::memory_order_relaxed);
    c.unique   = pimpl->unique_sum.load(std::memory_order_relaxed);
    return c;
}

void llama_moe_slot_runtime::set_lookahead_prefetch_depth(int depth) {
    if (depth > 0 && pimpl->shared_decode_cache) {
        moe_log("shared-decode: reject lookahead depth=%d", depth);
        return;
    }
    if (pimpl->managers_active()) {
        if (depth > 0 && (!pimpl->lookahead.window_mode || depth > pimpl->prefetch_slots)) {
            moe_log("slot-manager: reject depth=%d (reserved=%d window=%d); tensor layout rebuild required",
                    depth, pimpl->prefetch_slots, (int) pimpl->lookahead.window_mode);
            return;
        }
        // A phase/depth mutation never races an old task writing its binding.
        pimpl->lookahead.drain();
        if (depth <= 0) for (auto & state : pimpl->layers) {
            if (!state.manager) continue;
            std::lock_guard<std::mutex> lock(state.mutex); state.manager->set_hints({});
        }
    }
    pimpl->lookahead.set_depth(depth);
    if (pimpl->managers_active()) for (auto & state : pimpl->layers) {
        if (!state.manager) continue;
        std::lock_guard<std::mutex> lock(state.mutex);
        state.manager->set_prefetch_limit(pimpl->lookahead.enabled ? pimpl->lookahead.depth : 0);
    }
}

void llama_moe_slot_runtime::set_lookahead_pred(ggml_tensor * pred_ids) {
    pimpl->lookahead_pending = pred_ids;
}

ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer) {
    if (!uses_layer(layer)) {
        return expert_ids;
    }
    // slab 层也只写一个逻辑 ids 数组（global slot 0..87）；后端间接表负责
    // slab/local 解析，不再生成 3D 两 plane。
    ggml_tensor * pred = pimpl->lookahead_pending;
    pimpl->lookahead_pending = nullptr;
    if ((pimpl->lookahead.enabled || prefill_prefetch_enabled()) && pred) {
        return ggml_map_custom2(ctx, expert_ids, pred, map_custom_lookahead, 1, &pimpl->userdata[(size_t) layer]);
    }
    return ggml_map_custom1(ctx, expert_ids, map_custom, 1, &pimpl->userdata[layer]);
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_ids,
        const ggml_tensor * lookahead_pred) {
    process(layer, expert_ids, slot_ids, /*deferred=*/false, lookahead_pred);
}

void llama_moe_slot_runtime::process(
        int layer,
        const ggml_tensor * expert_ids,
        ggml_tensor * slot_ids,
        bool deferred,
        const ggml_tensor * lookahead_pred) {
    // PR: 解码进行中禁止窗口释放/恢复；ensure_unparked 已在下方的安全写之后调用。
    struct active_guard {
        std::atomic<int> & a;
        explicit active_guard(std::atomic<int> & v) : a(v) { a.fetch_add(1, std::memory_order_relaxed); }
        ~active_guard() { a.fetch_sub(1, std::memory_order_relaxed); }
    } guard_(pimpl->decode_active);
    if (const char * bump = std::getenv("LLAMA_MOE_K8_BUMP_GEN")) {
        if (*bump && *bump != '0') {
            ++pimpl->window_generation;
            moe_log("K8-GEN bump layer=%d gen=%llu", layer, (unsigned long long) pimpl->window_generation);
        }
    }
    if (!uses_layer(layer) ||
        expert_ids->type != GGML_TYPE_I32 ||
        slot_ids->type != GGML_TYPE_I32 ||
        expert_ids->ne[0] != slot_ids->ne[0] ||
        expert_ids->ne[1] != slot_ids->ne[1]) {
        throw std::runtime_error(format(
            "invalid MoE slot map tensors at layer %d type=%s/%s shape=%lldx%lld vs %lldx%lld",
            layer,
            ggml_type_name(expert_ids ? expert_ids->type : GGML_TYPE_COUNT),
            ggml_type_name(slot_ids ? slot_ids->type : GGML_TYPE_COUNT),
            expert_ids ? (long long) expert_ids->ne[0] : -1,
            expert_ids ? (long long) expert_ids->ne[1] : -1,
            slot_ids ? (long long) slot_ids->ne[0] : -1,
            slot_ids ? (long long) slot_ids->ne[1] : -1));
    }

    // 先把 slot_ids 写成全 0：下面任何一步 throw（run_graph_op 会吞掉异常、图继续跑）
    // 都不能让 DSP 拿着上一个 token 的旧槽号去读 bank。形状已在上面校验过。
    // ensure_unparked() 自己也会 throw（Metal unpark 失败），所以排在安全写之后。
    pimpl->write_safe_slot_ids(slot_ids);
    pimpl->ensure_unparked();

    if (layer == pimpl->first_moe_layer) {
        ++pimpl->graph_epoch;
        if (pimpl->global_slots) pimpl->sample_packed_pressure();
    }
    // 每张图的 I/O 计时窗口：从第一个 MoE 层进入 process() 到最后一个 MoE 层结束。
    // 只用于诊断，不改变任何读路径/调度。
    if (q4_io_timing_enabled() && layer == pimpl->first_moe_layer) {
        pimpl->io_round_active = true;
        pimpl->io_round_begin_ns = now_ns();
        pimpl->io_round_self_start = q4_read_self_io();
        pimpl->io_round_start_pread_calls = pimpl->io_direct.pread_calls.load(std::memory_order_relaxed);
        pimpl->io_round_start_pread_bytes = pimpl->io_direct.pread_bytes.load(std::memory_order_relaxed);
        pimpl->io_round_start_copy_bytes  = pimpl->io_direct.copy_bytes.load(std::memory_order_relaxed);
        pimpl->io_round_start_direct_ok   = pimpl->io_direct.direct_ok.load(std::memory_order_relaxed);
        pimpl->io_round_start_direct_fallback = pimpl->io_direct.direct_fallback.load(std::memory_order_relaxed);
        pimpl->io_round_start_io_bytes = pimpl->io_bytes_all.load(std::memory_order_relaxed);
        pimpl->io_round_start_io_calls = pimpl->io_calls_all.load(std::memory_order_relaxed);
    }
    const moe_handoff_context trace_context = {0, pimpl->graph_epoch, layer, (int32_t) expert_ids->ne[1], "demand", 0,
        pimpl->decode_window > 0 && expert_ids->ne[1] <= pimpl->window_max_rows ? "window" : "bank"};
    moe_handoff_scope process_scope(pimpl->handoff_trace.enabled() ? &pimpl->handoff_trace : nullptr, trace_context);
    moe_handoff_span callback(pimpl->handoff_trace, "CALLBACK_BEGIN", "CALLBACK_DONE", trace_context);
    pimpl->lookahead.observe_demand(layer, pimpl->graph_epoch, (int) expert_ids->ne[1]);

    // This callback depends on the preceding layer output, so the previous
    // layer weights are no longer in use. Keep current weights protected from
    // late prefetch eviction until the next dependent callback is reached.
    if (pimpl->protected_layer >= 0) {
        auto & previous = pimpl->layers[(size_t) pimpl->protected_layer];
        std::lock_guard<std::mutex> release(previous.mutex);
        if (previous.manager) {
            if (pimpl->handoff_trace.enabled()) {
                auto c = trace_context; c.layer = pimpl->protected_layer; c.domain = "window";
                for (size_t i = 0; i < previous.manager->selected_size(); ++i) {
                    const int32_t e = previous.manager->selected_ids()[i]; const auto resident = previous.manager->lookup(e);
                    pimpl->handoff_trace.emit("LEASE_RELEASE", handoff_request(c, resident.request), e, resident.request.slot);
                }
            }
            previous.manager->release_selected();
        } else std::fill(previous.protected_experts.begin(), previous.protected_experts.end(), 0);
        pimpl->protected_layer = -1;
    }
    auto & state = pimpl->layers[layer];

    const int32_t n_rows = (int32_t) expert_ids->ne[1];

    if (pimpl->direct_buft) pimpl->begin_direct_layer(state, n_rows, (int) expert_ids->ne[0]);
    const bool decode = n_rows == 1;
    // 窗口也覆盖投机验证这类**小批次**（批宽 = n_max+1）：它们与单 token decode 走
    // 同一条 mul_mv_id 路径、同一套每层 `.dec` 张量，跨轮复用同一批专家。
    // 大批次（prefill）不走 —— 它拿的是 prefill 共享视图，只能用 [0, prefill_cap) 那段。
    //
    // 上限由 window_max_rows 按缓存区容量夹紧（见 resolve_decode_window），
    // 「并集装不下」的风险在那里就被消掉，不会落到这里的运行期。
    const bool phase_window = pimpl->decode_window > 0 && n_rows <= pimpl->window_max_rows;
    // **静默降级告警**：批宽超过 window_max_rows 时，这批会整个走 bank 路径 ——
    // chunk paging 的 install / touch / note_shortage 全部不执行，等于该批完全不使用
    // 分页。用户若开了投机（批宽 = spec_n_max + 1）却忘了调 LLAMA_MOE_WINDOW_MAX_ROWS，
    // 就会拿到"paging 开着却完全没生效"的静默降级（实测可差 ~49%），且日志里没有任何提示。
    // 这里每个进程只打一次（避免每层每 token 刷屏），并给出可直接照做的修法。
    if (pimpl->chunk_paging && pimpl->decode_window > 0 && n_rows > pimpl->window_max_rows) {
        static std::atomic<bool> warned{false};   // 进程级，只报一次
        bool expected = false;
        if (warned.compare_exchange_strong(expected, true)) {
            moe_log("chunk-paging: WARNING batch width %d > window_max_rows %d; "
                    "chunk paging does NOT cover this batch (it falls back to the bank path, "
                    "so paging gives no capacity/benefit for it). If this is speculative "
                    "decoding, set LLAMA_MOE_WINDOW_MAX_ROWS=%d to enable paging for it.",
                    (int) n_rows, (int) pimpl->window_max_rows, (int) n_rows);
        }
    }
    bool window_mode = phase_window;
    // P2 实验：被整组释放的层没有自己的窗口，强制走 bank 路径（把专家读进该层
    // bank 张量并重映射 id），而不是跳过 process；bank 路径本来就是 W0 decode 的
    // 合法路径，只是没有跨 token 缓存。
    if (window_mode && state.slab_released && pimpl->slab_experiment_enabled()) {
        window_mode = false;
    }
    const bool managed = window_mode && state.manager != nullptr;
    const bool phase_reuse = pimpl->model.moe_phase_reuse();
    const bool lookahead_step = pimpl->lookahead.enabled && n_rows <= lookahead_prefetch_max_rows() &&
                                (!phase_reuse || window_mode || pimpl->direct_prefetch);

    // **只在窗口模式下**需要在加锁之前等预读收工。
    //
    // 窗口模式里预读 worker 会锁**目标层**的 mutex 去写它的窗口；若本函数已持
    // state.mutex 再等 worker，就成了锁序反转 → 死锁（实际踩到过）。
    // 非窗口模式 worker 只写尾部乒乓区、不碰任何层锁，所以照旧在锁后 take 取结果。
    if (lookahead_step && (window_mode || pimpl->direct_prefetch)) {
        std::vector<lookahead_expert_prefetch::hit> ignored;   // 窗口模式不返回 hit
        pimpl->lookahead.take(layer, ignored);
    }

    const int64_t t_enter_ns = now_ns();
    pimpl->prefill_warm_drain();
    const bool is_shared_decode = decode && pimpl->shared_decode_cache != nullptr;
    const bool prefill_pf_mode = !window_mode && !is_shared_decode &&
        n_rows > lookahead_prefetch_max_rows() && pimpl->prefill_pf_active();
    const bool prefill_split_mode = deferred && prefill_pf_mode &&
        !pimpl->pf_shared_routes_active && pimpl->prefill_split_active();
    const bool prefill_pf_chained = prefill_pf_mode && !prefill_split_mode && pimpl->n_expert <= 512;
    if (prefill_pf_mode) {
        if (layer == pimpl->first_moe_layer) {
            if (!pimpl->prefill_pf_first_layer_primed) {
                // Chunk started without prefetch_first_layer() (e.g. ubatch < 512): drain and
                // invalidate any stale bank_pf / prefill_pf_next_target from a prior/aborted chunk.
                pimpl->prefill_pf_drain(true);
                if (pimpl->pf_shared_routes_active) {
                    pimpl->pf_chunk_gen.fetch_add(1, std::memory_order_acq_rel);
                    pimpl->reset_pf_delta_cursors();
                }
            }
            pimpl->prefill_pf_first_layer_primed = false;
        }
        if (pimpl->pf_prev_layer == layer - 1 && pimpl->pf_prev_nrows == n_rows && pimpl->pf_prev_exit_ns > 0) {
            // Cap single-sample HTP delta at 2s so OS suspend/preemption spikes cannot poison the EMA.
            const double htp_dt = std::min(
                (double) std::max<int64_t>(0, t_enter_ns - pimpl->pf_prev_exit_ns), 2.0e9);
            pimpl->pf_ema_htp_ns = (pimpl->pf_ema_htp_ns <= 0.0)
                ? htp_dt
                : (0.6 * pimpl->pf_ema_htp_ns + 0.4 * htp_dt);
        } else if (layer == pimpl->first_moe_layer || pimpl->pf_prev_nrows != n_rows) {
            pimpl->pf_ema_htp_ns = 0.0;
        }
    } else if (!window_mode && pimpl->pf_shared_routes_active && layer == pimpl->first_moe_layer) {
        pimpl->pf_chunk_gen.fetch_add(1, std::memory_order_acq_rel);
        pimpl->reset_pf_delta_cursors();
    }
    if (window_mode || !prefill_pf_mode) {
        pimpl->prefill_pf_drain(true);
    } else if (!prefill_split_mode && !prefill_pf_chained) {
        pimpl->prefill_pf_drain(false);
    }
    if (pimpl->pf_delta_pool_active &&
        llama_moe::should_release_pf_delta_on_layer(
            layer, pimpl->first_moe_layer, phase_window,
            pimpl->pf_delta_in_use.load(std::memory_order_acquire))) {
        pimpl->release_pf_delta_pool();
    }

    if (pimpl->managers_active() && phase_window != pimpl->was_window) {
        pimpl->lookahead.reset(); pimpl->lookahead.drain();
        if (phase_reuse) {
            for (size_t il = 0; il < pimpl->layers.size(); ++il) {
                auto & old = pimpl->layers[il];
                if (!old.manager || !old.dec_overlaps_prefill) continue;
                std::lock_guard<std::mutex> reset(old.mutex); old.manager->reset_binding();
                auto c = trace_context; c.layer = (int32_t) il; c.binding = old.manager->binding_generation(); c.domain = "window";
                pimpl->handoff_trace.emit("BINDING_RESET", c);
            }
        }
    }

    const bool need_ram_cache_warm = pimpl->prefill_dec_ram_hit_eligible(state, window_mode) &&
        n_rows > 8 && pimpl->prefill_warm_rows() > 0 && !state.dec_warmed_once;
    if (!window_mode && !(pimpl->direct_prefetch && lookahead_step) && (((pimpl->prefill_warm_enabled || need_ram_cache_warm) && pimpl->prefill_warm_rows() > 0) || phase_reuse) && pimpl->lookahead.enabled) {
        // Drain before taking a layer lock: the worker also locks its target.
        pimpl->lookahead.reset();
        pimpl->lookahead.drain();
    }

    if (phase_reuse && !window_mode) {
        // Bank writes only invalidate placement snapshots for layers whose
        // decode window physically overlaps the prefill bank(s). Never resurrect
        // prewarm_ready once it has already been consumed by an earlier decode.
        pimpl->prewarm_placed.erase(
            std::remove_if(pimpl->prewarm_placed.begin(), pimpl->prewarm_placed.end(),
                [&](const llama_moe_slot_runtime::impl::prewarm_place & p) {
                    return p.layer < 0 || p.layer >= (int) pimpl->layers.size() ||
                           pimpl->layers[(size_t) p.layer].dec_overlaps_prefill;
                }),
            pimpl->prewarm_placed.end());
        pimpl->prewarm_ready = pimpl->prewarm_ready && !pimpl->prewarm_placed.empty();
    }

    // Read expert_ids into layer-local reusable scratch buffer BEFORE locking state.mutex
    // so in-flight prefetch workers can finish publishing into this layer while HTP readback runs.
    auto & experts = state.scratch_experts;
    {
        const int64_t t0 = now_ns();
        pimpl->read_i32_ids(expert_ids, experts);
        pimpl->readids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    const size_t count = experts.size();
    auto & slots = state.scratch_slots;
    slots.resize(count);
    auto & requested = state.scratch_requested;
    if (requested.size() != (size_t) pimpl->n_expert) {
        requested.resize((size_t) pimpl->n_expert);
    }
    if (!requested.empty()) {
        std::memset(requested.data(), 0, requested.size());
    }

    pimpl->handoff_trace.emit("PROCESS_LOCK_WAIT", trace_context);
    if (pimpl->chunk_paging_pool_debug) {
        moe_log("POOLDBG process lock layer=%d thread=%zu", (int) layer,
                (unsigned long) std::hash<std::thread::id>{}(std::this_thread::get_id()));
    }
    std::unique_lock<std::mutex> lock(state.mutex);
    if (pimpl->chunk_paging_pool_debug) {
        moe_log("POOLDBG process locked layer=%d thread=%zu", (int) layer,
                (unsigned long) std::hash<std::thread::id>{}(std::this_thread::get_id()));
    }
    moe_handoff_lock_scope process_lock(pimpl->handoff_trace, lock, trace_context);

    // 阶段切换：prefill 用的是整块 bank / prefill 共享视图，与每层窗口在物理上可能
    // 落在同一块内存，所以**进入窗口阶段时**必须把每层的映射整表清空。
    //
    // 只清窗口内那 W 个 slot 是不够的：prefill 留下的 `expert_to_slot` 里还有大量
    // 指向**窗口之外**的陈旧映射，那些专家会被 process() 误判成「已在内存」而跳过安装，
    // 于是 matmul 读到的是别的专家权重 —— 输出错但不报错。（这是实际踩到的 bug。）
    if (phase_window && !pimpl->was_window) {
        for (auto & st : pimpl->layers) {
            if (!st.enabled) {
                continue;
            }
            // Under shared zero-evict prefill routes with disjoint decode arenas,
            // prefill never writes to Decode's slot_to_expert / expert_to_slot map,
            // so preserve Decode residents & cold-fills directly without clearing.
            if (pimpl->pf_shared_routes_active && !st.dec_overlaps_prefill) {
                continue;
            }
            // 当前层（layer 0）的 mutex 已经被上面那个 lock_guard 持有了，
            // 再锁一次会**自死锁**（std::mutex 不可重入）。它由下面那段直接清。
            if (&st == &state) {
                continue;
            }
            std::lock_guard<std::mutex> lk(st.mutex);
            llama_moe_slot_runtime::impl::clear_layer_cache(st);
        }
        // 当前层自己在锁内清（不用再锁）
        if (!(pimpl->pf_shared_routes_active && !state.dec_overlaps_prefill)) {
            llama_moe_slot_runtime::impl::clear_layer_cache(state);
        }

        // 缓存预热：窗口刚开、缓存刚清空（每轮生成都会走到这里一次）。
        //
        // 若这轮已经在 prefill 之前调过 `prewarm_experts()`（App 的正常路径），
        // 那批专家**已经读进窗口**且 prefill 碰不到它（decode 段与 prefill 段物理分离），
        // 这里只需**重新发布映射**（纯整数操作、零 I/O）；否则退回「现在读」的老路径。
        // 此刻 layer 0 的锁已被本函数持有，两个函数对当前层都不再加锁。
        if (pimpl->prewarm_ready) {
            const size_t n_before = pimpl->prewarm_placed.size();
            pimpl->publish_prewarm_placed(layer);
            moe_log("prewarm: 重挂 %zu 个已预热专家（无 I/O，数据活过 prefill）", n_before);
        } else {
            pimpl->prewarm_windows(layer);
        }
        // Both paths have installed live mappings. Window computation can now
        // evict these slots, so their placement snapshot must not be republished
        // after a later prefill (including the initialization seq-rm probe).
        pimpl->prewarm_ready = false;
        pimpl->prewarm_placed.clear();
    }
    // 阶段判据必须是 `window_mode` 而不是 `decode`：投机验证（批宽 = n_max+1）与
    // 单 token decode 属于**同一个阶段**，它们之间不能清缓存 —— 否则窗口每步都被
    // 清空，跨轮复用无从谈起（实测那样会让窗口命中率归零）。
    pimpl->was_window = phase_window;

    auto * shared_decode = decode ? pimpl->shared_decode_cache.get() : nullptr;
    if (shared_decode) {
        pimpl->shared_decode_active = true;
    } else if (pimpl->shared_bank && !window_mode) {
        pimpl->clear_shared_decode();
        if (!(pimpl->pf_shared_routes_active && !state.dec_overlaps_prefill)) {
            llama_moe_slot_runtime::impl::clear_layer_cache(state);
        }
        if (pimpl->shared_decode_cache && n_rows > 1 && !pimpl->warned_multi_row_shared) {
            pimpl->warned_multi_row_shared = true;
            moe_log("shared-decode: a %d-row batch clears the shared ClassLRU map; shared decode "
                    "only caches single-row decode (prefill clears it once, --spec-type makes "
                    "speculative verification clear it every decode step)", n_rows);
        }
    }

    // 诊断：这个 token 里哪些**位置**会 miss（该位置还不在缓存里）。
    // 注意此时槽位分配还没做，所以只用 expert_to_slot 判断「已驻留」。
    if (window_mode && expert_ids->ne[1] == 1) {
        pimpl->miss_pos_steps++;
        for (size_t i = 0; i < count && i < 16; ++i) {
            if (experts[i] >= 0 && experts[i] < pimpl->n_expert &&
                pimpl->cached_slot(state, experts[i], window_mode) < 0) {
                pimpl->miss_pos[i]++;
            }
        }
    }

    const int32_t n_used_spec = (int32_t) expert_ids->ne[0];
    const bool track_spec_rows = window_mode && n_rows > 1 && n_rows <= 8 && n_used_spec > 0;
    // Unconditionally clear prior speculative miss records under state.mutex so a non-speculative
    // step never leaves stale entries for a subsequent spec_feedback() call.
    state.spec_miss_count = 0;
    std::array<uint8_t, 512> exp_min_row{};
    if (track_spec_rows) {
        const size_t lim = std::min<size_t>((size_t) pimpl->n_expert, exp_min_row.size());
        std::memset(exp_min_row.data(), 0xFF, lim);
    }

    int32_t resident_at_lookup = 0;
    for (size_t i = 0; i < count; ++i) {
        if (experts[i] < 0 || experts[i] >= pimpl->n_expert) {
            throw std::runtime_error("MoE expert id is out of range");
        }
        if (track_spec_rows && (size_t) experts[i] < exp_min_row.size()) {
            const uint8_t row_idx = (uint8_t) (i / (size_t) n_used_spec);
            if (row_idx < exp_min_row[(size_t) experts[i]]) {
                exp_min_row[(size_t) experts[i]] = row_idx;
            }
        }
        if (pimpl->handoff_trace.enabled()) pimpl->handoff_trace.emit("DEMAND_ROUTE", trace_context, experts[i], -1, (int32_t) i);
        if (!requested[(size_t) experts[i]]) {
            if (managed) {
                state.requests[(size_t) experts[i]] = {};
                resident_at_lookup += state.manager->resident_slot(experts[i]) >= 0 ? 1 : 0;
            }
            if (pimpl->handoff_trace.enabled()) {
                const auto o = managed ? state.manager->lookup(experts[i]) : llama_moe::slot_manager::observation{};
                const int32_t slot = shared_decode ? shared_decode->slot(layer, experts[i]) :
                    pimpl->cached_slot(state, experts[i], window_mode);
                const auto name = slot >= 0 ? "LOOKUP_READY" : managed && o.state == llama_moe::slot_manager::phase::queued ? "LOOKUP_QUEUED" :
                    managed && o.state == llama_moe::slot_manager::phase::loading ? "LOOKUP_LOADING" : "LOOKUP_MISS";
                pimpl->handoff_trace.emit(name, handoff_request(trace_context, o.request), experts[i], slot >= 0 ? slot : o.request.slot);
            }
            if (shared_decode) {
                shared_decode->touch(layer, experts[i]);
            }
        }
        requested[experts[i]] = 1;
    }

    if (prefill_split_mode) {
        // Release layer mutex before touching prefill_pf_mtx / waiting on I/O worker.
        process_lock.release();

        int n_unique = 0;
        std::vector<uint32_t> req_freq((size_t) pimpl->n_expert, 0);
        for (size_t i = 0; i < count; ++i) {
            req_freq[(size_t) experts[i]]++;
        }
        for (int32_t e = 0; e < pimpl->n_expert; ++e) {
            if (requested[(size_t) e]) {
                n_unique++;
            }
        }
        pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);
        pimpl->bank_unique += (uint64_t) n_unique;

        // Prepare next-layer lookahead request (ordered by descending hotness so Wave 1 = top 50% hot experts)
        // BEFORE taking prefill_pf_mtx so read_i32_ids never holds the mutex.
        // Stop prefill lookahead prefetch at `last_moe_layer - 1` (Layer 38 on Qwen4-35B):
        // the final transformer layer slices to `inp_out_ids` (0 or 1 token) before FFN, so
        // prefetching 256 experts for Layer 39 wastes ~250 MiB UFS I/O and stalls the next
        // chunk's `prefetch_first_layer()` drain by ~55-65 ms!
        const int last_prefill_layer = pimpl->last_moe_layer > pimpl->first_moe_layer
            ? (pimpl->last_moe_layer - 1) : pimpl->last_moe_layer;
        int next_target = -1;
        std::vector<int32_t> next_req;
        if (layer + 1 <= last_prefill_layer &&
            layer + 1 < (int) pimpl->layers.size() &&
            pimpl->layers[(size_t) (layer + 1)].enabled) {
            next_req = pimpl->build_prefill_pf_request(
                layer + 1, lookahead_pred, (int) expert_ids->ne[0], n_rows,
                pimpl->layers[(size_t) (layer + 1)].pack_bytes, /*sort_by_hotness=*/true);
            if (!next_req.empty()) {
                next_target = layer + 1;
            }
        }

        pimpl->prefill_pf_ensure_started();
        const int bank = layer & 1;
        auto & bp = pimpl->bank_pf[bank];
        int n_miss = 0;
        {
            const int64_t tw0 = now_ns();
            std::unique_lock<std::mutex> lk(pimpl->prefill_pf_mtx);
            if (pimpl->prefill_pf_next_target == layer) {
                pimpl->prefill_pf_cv.wait(lk, [&]() {
                    return pimpl->prefill_pf_next_target != layer || pimpl->prefill_pf_stop_flag;
                });
            }
            if (bp.layer != layer) {
                // No prefetch was started for this layer yet: wait for any stale work, then submit
                // requested experts sorted by descending hotness so Wave 1 feeds Phase A immediately.
                pimpl->prefill_pf_cv.wait(lk, [&]() {
                    return pimpl->prefill_pf_stop_flag ||
                           (!pimpl->prefill_pf_busy &&
                            pimpl->prefill_pf_target < 0 &&
                            (pimpl->prefill_pf_extra_layer < 0 || pimpl->prefill_pf_extra.empty()) &&
                            (pimpl->prefill_pf_next_target < 0 || pimpl->prefill_pf_next_req.empty()));
                });
                bp.reset_for_layer(layer, pimpl->n_expert);
                std::vector<int32_t> req_now;
                req_now.reserve((size_t) n_unique);
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    if (requested[(size_t) e]) {
                        req_now.push_back(e);
                        bp.planned[(size_t) e] = 1;
                    }
                }
                std::sort(req_now.begin(), req_now.end(), [&](int32_t a, int32_t b) {
                    if (req_freq[(size_t) a] != req_freq[(size_t) b]) {
                        return req_freq[(size_t) a] > req_freq[(size_t) b];
                    }
                    return a < b;
                });
                n_miss = (int) req_now.size();
                if (req_now.empty() || pimpl->prefill_pf_stop_flag) {
                    bp.complete = true;
                } else {
                    pimpl->prefill_pf_target = layer;
                    pimpl->prefill_pf_req = std::move(req_now);
                    pimpl->prefill_pf_busy = true;
                    pimpl->prefill_pf_has_state.store(true, std::memory_order_release);
                }
            } else {
                // Prefetch already running or done for `layer`: enqueue any unpredicted misses into extra queue.
                std::vector<int32_t> extra;
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    if (!requested[(size_t) e]) continue;
                    if ((size_t) e < bp.planned.size() && bp.planned[(size_t) e]) {
                        pimpl->prefill_pf_hits.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        if ((size_t) e < bp.planned.size()) bp.planned[(size_t) e] = 1;
                        extra.push_back(e);
                    }
                }
                n_miss = (int) extra.size();
                if (!extra.empty()) {
                    bp.complete = false;
                    if (pimpl->prefill_pf_extra_layer != layer) {
                        pimpl->prefill_pf_extra.clear();
                        pimpl->prefill_pf_extra_layer = layer;
                    }
                    pimpl->prefill_pf_extra.insert(pimpl->prefill_pf_extra.end(), extra.begin(), extra.end());
                    pimpl->prefill_pf_busy = true;
                    pimpl->prefill_pf_has_state.store(true, std::memory_order_release);
                }
            }

            // Chain next layer's prefetch directly into the worker so Bank[(L+1)%2] begins streaming
            // the instant Layer L finishes — zero idle UFS bubbles between layers!
            if (next_target >= 0 && !next_req.empty()) {
                pimpl->prefill_pf_submitted.fetch_add((uint64_t) next_req.size(), std::memory_order_relaxed);
                pimpl->prefill_pf_next_target = next_target;
                pimpl->prefill_pf_next_req = std::move(next_req);
                pimpl->prefill_pf_busy = true;
                pimpl->prefill_pf_has_state.store(true, std::memory_order_release);
            } else {
                pimpl->prefill_pf_next_target = -1;
                pimpl->prefill_pf_next_req.clear();
            }
            pimpl->prefill_pf_cv.notify_one();

            // Wait only until enough requested experts are ready to launch Phase A (or layer complete).
            const int min_ready = std::max(1, (n_unique * 45) / 100);
            auto count_ready = [&]() -> int {
                int r = 0;
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    if (requested[(size_t) e] && bp.ready[(size_t) e].load(std::memory_order_acquire)) {
                        ++r;
                    }
                }
                return r;
            };
            if (!bp.complete && count_ready() < min_ready) {
                pimpl->prefill_pf_cv.wait(lk, [&]() {
                    return bp.complete || pimpl->prefill_pf_stop_flag || count_ready() >= min_ready;
                });
            }
            pimpl->prefill_split_wait_a_ns.fetch_add(now_ns() - tw0, std::memory_order_relaxed);
        }

        // Snapshot ready experts and split `(r, t)` into Phase A (`ids_A`) and Phase B (`ids_B`).
        uint8_t ready_now[512] = {0};
        for (int32_t e = 0; e < pimpl->n_expert; ++e) {
            if (requested[(size_t) e]) {
                ready_now[(size_t) e] = bp.ready[(size_t) e].load(std::memory_order_acquire);
            }
        }
        std::vector<int32_t> ids_a(count, -1);
        std::vector<int32_t> ids_b(count, -1);
        uint64_t cnt_a = 0, cnt_b = 0;
        for (size_t i = 0; i < count; ++i) {
            const int32_t e = experts[i];
            slots[i] = e;
            if (ready_now[(size_t) e]) {
                ids_a[i] = e;
                cnt_a++;
            } else {
                ids_b[i] = e;
                cnt_b++;
            }
        }
        pimpl->prefill_split_phase_a_slots.fetch_add(cnt_a, std::memory_order_relaxed);
        pimpl->prefill_split_phase_b_slots.fetch_add(cnt_b, std::memory_order_relaxed);
        pimpl->bank_miss += (uint64_t) n_miss;

        if (pimpl->phase_b_states.size() < pimpl->layers.size()) {
            pimpl->phase_b_states.resize(pimpl->layers.size());
        }
        auto & pbs = pimpl->phase_b_states[(size_t) layer];
        pbs.active     = true;
        pbs.has_b      = (cnt_b > 0);
        pbs.need_warm  = (pimpl->prefill_warm_enabled || need_ram_cache_warm);
        pbs.n_rows     = n_rows;
        pbs.ids_b      = std::move(ids_b);
        pbs.experts    = std::move(experts);
        pbs.full_slots = std::move(slots);

        {
            const int64_t t0 = now_ns();
            pimpl->write_i32_ids(slot_ids, ids_a);
            pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        }

        if (layer == last_prefill_layer && n_rows > 8) {
            const uint64_t sa = pimpl->prefill_split_phase_a_slots.exchange(0, std::memory_order_relaxed);
            const uint64_t sb = pimpl->prefill_split_phase_b_slots.exchange(0, std::memory_order_relaxed);
            const int64_t  wa = pimpl->prefill_split_wait_a_ns.exchange(0, std::memory_order_relaxed);
            const int64_t  wb = pimpl->prefill_split_wait_b_ns.exchange(0, std::memory_order_relaxed);
            moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu "
                    "split_a=%llu split_b=%llu wait_a=%.1fms wait_b=%.1fms",
                    n_rows,
                    (unsigned long long) pimpl->prefill_ram_hits.load(std::memory_order_relaxed),
                    (double) pimpl->prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) pimpl->prefill_pf_submitted.load(std::memory_order_relaxed),
                    (unsigned long long) pimpl->prefill_pf_hits.load(std::memory_order_relaxed),
                    (unsigned long long) sa, (unsigned long long) sb,
                    (double) wa / 1e6, (double) wb / 1e6);
        }
        pimpl->pf_prev_exit_ns = now_ns();
        pimpl->pf_prev_layer = layer;
        pimpl->pf_prev_nrows = n_rows;
        callback.complete();
        return;
    }

    if (prefill_pf_chained) {
        // Zero-bubble chained 2-bank prefill prefetch (non-split):
        // 1. Read lookahead_pred BEFORE locking prefill_pf_mtx so HTP readback overlaps
        //    with the tail of Layer L's in-flight UFS prefetch.
        // 2. Append any unpredicted misses for Layer L into prefill_pf_extra AND chain
        //    Layer L+1 into prefill_pf_next_target (Bank[(L+1)%2] == Bank[(L-1)%2] is
        //    already free because Layer L-1 finished on HTP and prefill_warm_drain ran).
        // 3. The microsecond Layer L completes, the worker wakes us AND immediately starts
        //    Layer L+1 with zero inter-layer UFS idle bubble.
        process_lock.release();

        int n_unique = 0;
        for (int32_t e = 0; e < pimpl->n_expert; ++e) {
            if (requested[(size_t) e]) {
                n_unique++;
            }
        }
        pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);
        pimpl->bank_unique += (uint64_t) n_unique;

        const int last_prefill_layer = pimpl->last_moe_layer > pimpl->first_moe_layer
            ? (pimpl->last_moe_layer - 1) : pimpl->last_moe_layer;
        int next_target = -1;
        std::vector<int32_t> next_req;
        if (layer + 1 <= last_prefill_layer &&
            layer + 1 < (int) pimpl->layers.size() &&
            pimpl->layers[(size_t) (layer + 1)].enabled) {
            next_req = pimpl->build_prefill_pf_request(
                layer + 1, lookahead_pred, (int) expert_ids->ne[0], n_rows,
                pimpl->layers[(size_t) (layer + 1)].pack_bytes, /*sort_by_hotness=*/false);
            if (!next_req.empty()) {
                next_target = layer + 1;
            }
        }

        pimpl->prefill_pf_ensure_started();
        const int bank = layer & 1;
        auto & bp = pimpl->bank_pf[bank];
        int n_miss = 0;
        int64_t wait_ns = 0;
        {
            const int64_t tw0 = now_ns();
            std::unique_lock<std::mutex> lk(pimpl->prefill_pf_mtx);
            if (pimpl->prefill_pf_next_target == layer) {
                pimpl->prefill_pf_cv.wait(lk, [&]() {
                    return pimpl->prefill_pf_next_target != layer || pimpl->prefill_pf_stop_flag;
                });
            }
            if (bp.layer != layer) {
                pimpl->prefill_pf_cv.wait(lk, [&]() {
                    return pimpl->prefill_pf_stop_flag ||
                           (!pimpl->prefill_pf_busy &&
                            pimpl->prefill_pf_target < 0 &&
                            (pimpl->prefill_pf_extra_layer < 0 || pimpl->prefill_pf_extra.empty()) &&
                            (pimpl->prefill_pf_next_target < 0 || pimpl->prefill_pf_next_req.empty()));
                });
                bp.reset_for_layer(layer, pimpl->n_expert);
                std::vector<int32_t> req_now;
                req_now.reserve((size_t) n_unique);
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    if (requested[(size_t) e]) {
                        req_now.push_back(e);
                        bp.planned[(size_t) e] = 1;
                    }
                }
                n_miss = (int) req_now.size();
                if (req_now.empty() || pimpl->prefill_pf_stop_flag) {
                    bp.complete = true;
                } else {
                    pimpl->prefill_pf_target = layer;
                    pimpl->prefill_pf_req = std::move(req_now);
                    pimpl->prefill_pf_busy = true;
                    pimpl->prefill_pf_has_state.store(true, std::memory_order_release);
                }
            } else {
                std::vector<int32_t> extra;
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    if (!requested[(size_t) e]) continue;
                    if ((size_t) e < bp.planned.size() && bp.planned[(size_t) e]) {
                        pimpl->prefill_pf_hits.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        if ((size_t) e < bp.planned.size()) bp.planned[(size_t) e] = 1;
                        extra.push_back(e);
                    }
                }
                n_miss = (int) extra.size();
                if (!extra.empty()) {
                    bp.complete = false;
                    if (pimpl->prefill_pf_extra_layer != layer) {
                        pimpl->prefill_pf_extra.clear();
                        pimpl->prefill_pf_extra_layer = layer;
                    }
                    pimpl->prefill_pf_extra.insert(pimpl->prefill_pf_extra.end(), extra.begin(), extra.end());
                    pimpl->prefill_pf_busy = true;
                    pimpl->prefill_pf_has_state.store(true, std::memory_order_release);
                }
            }

            pimpl->prefill_pf_cv.notify_one();

            if (!bp.complete) {
                pimpl->prefill_pf_cv.wait(lk, [&]() {
                    return bp.complete || pimpl->prefill_pf_stop_flag;
                });
            }
            wait_ns = now_ns() - tw0;
            pimpl->prefill_pf_wait_ns.fetch_add(wait_ns, std::memory_order_relaxed);
        }

        // Defensive fallback if any requested expert failed on the worker thread.
        // Run BEFORE chaining next_target so the worker never races with fallback_missing.
        std::vector<llama_moe_slot_runtime::impl::pending_install> fallback_missing;
        for (int32_t e = 0; e < pimpl->n_expert; ++e) {
            if (requested[(size_t) e] && !bp.ready[(size_t) e].load(std::memory_order_acquire)) {
                fallback_missing.push_back({ e, e, {}, 0 });
            }
        }
        if (!fallback_missing.empty()) {
            pimpl->install_pending(state, fallback_missing, /*window_mode=*/false, &bp);
        }

        if (next_target >= 0 && !next_req.empty()) {
            std::lock_guard<std::mutex> lk(pimpl->prefill_pf_mtx);
            pimpl->prefill_pf_submitted.fetch_add((uint64_t) next_req.size(), std::memory_order_relaxed);
            pimpl->prefill_pf_next_target = next_target;
            pimpl->prefill_pf_next_req = std::move(next_req);
            pimpl->prefill_pf_busy = true;
            pimpl->prefill_pf_has_state.store(true, std::memory_order_release);
            pimpl->prefill_pf_cv.notify_one();
        } else {
            std::lock_guard<std::mutex> lk(pimpl->prefill_pf_mtx);
            pimpl->prefill_pf_next_target = -1;
            pimpl->prefill_pf_next_req.clear();
        }

        for (size_t i = 0; i < count; ++i) {
            slots[i] = experts[i];
        }
        pimpl->bank_miss += (uint64_t) n_miss;
        pimpl->install_ns.fetch_add(wait_ns, std::memory_order_relaxed);

        {
            const int64_t t0 = now_ns();
            pimpl->write_i32_ids(slot_ids, slots);
            pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        }

        if (layer == last_prefill_layer && n_rows > 8) {
            const int64_t wp = pimpl->prefill_pf_wait_ns.exchange(0, std::memory_order_relaxed);
            moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu wait_pf=%.1fms htp_ema=%.2fms npe_ema=%.3fms",
                    n_rows,
                    (unsigned long long) pimpl->prefill_ram_hits.load(std::memory_order_relaxed),
                    (double) pimpl->prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) pimpl->prefill_pf_submitted.load(std::memory_order_relaxed),
                    (unsigned long long) pimpl->prefill_pf_hits.load(std::memory_order_relaxed),
                    (double) wp / 1e6,
                    pimpl->pf_ema_htp_ns / 1e6,
                    (double) pimpl->pf_ema_ns_per_exp.load(std::memory_order_relaxed) / 1e6);
        }

        if (!state.dec_overlaps_prefill && (pimpl->prefill_warm_enabled || need_ram_cache_warm) && pimpl->prefill_warm_rows() > 0) {
            if (!pimpl->verify_slot_enabled()) {
                pimpl->prefill_warm_submit(layer, std::move(experts), std::move(slots), n_rows);
            } else {
                pimpl->warm_from_prefill(state, layer, experts, slots, n_rows);
                state.dec_warmed_once = true;
            }
        }
        pimpl->pf_prev_exit_ns = now_ns();
        pimpl->pf_prev_layer = layer;
        pimpl->pf_prev_nrows = n_rows;
        callback.complete();
        return;
    }

    // ── live-union 准入（默认开启；`LLAMA_MOE_LIVE_UNION=0` 可回退旧行为）──
    //
    // 放在这里的原因：位置在「并集已知」之后、`pin_selected`/任何槽位变更之前 ——
    // 所以判定失败时**还没有发布任何槽**，不存在半发布。
    //
    // 单 token decode 也要判：init 放宽后 persistent pins 可以占用原本给预读预留的容量
    // （见 init_slot_managers 的 demand_capacity 闸门），"top_k <= 物理宽度" 不再单独
    // 构成保证 —— 在途预读写者 + pins 可能把可用格压到 top_k 以下。判一次只是扫
    // <= top_k 个 bit，相对一层 FFN 的开销可以忽略；判完需要时照常让位/淘汰。
    if (pimpl->live_union_active && window_mode) {
        const int32_t union_size = (int32_t) std::count(requested.begin(), requested.end(), (uint8_t) 1);
        const auto decision = pimpl->live_union_admit(state, layer, n_rows, union_size, requested, process_lock);
        if (decision.v == llama_moe::admission_decision::verdict::bank) {
            // **按静态不变量不可达**：resolve_live_union_rows() 保证
            //   min(window_max_rows × top_k, n_expert) + pins <= 每层物理容量，
            // 而 |U| <= min(rows × top_k, n_expert)、在途预读也已经在上面让位了。
            // 真到了这里说明不变量被破坏（例如运行期改了窗口宽度/预读深度）。
            // 此时**不能**退到 bank：图已经按每层 `.dec` 张量建好，改槽段会静默
            // 读错专家权重。宁可在这里干净地停下 —— 位置在发布之前，没有半发布。
            throw std::runtime_error(format(
                "live-union: layer %d rows %d union %d cannot fit the window (%d slots); "
                "the graph was built with per-layer decode tensors, so falling back to the bank "
                "would read the wrong expert weights. Reduce LLAMA_MOE_WINDOW_MAX_ROWS or pins.",
                layer, (int) n_rows, (int) union_size, (int) pimpl->demand_capacity(state)));
        }
    }

    if (managed) {
        state.manager->pin_selected(experts.data(), experts.size());
        pimpl->protected_layer = layer;
    }
    struct selected_cleanup {
        llama_moe_slot_runtime::impl & owner;
        llama_moe_slot_runtime::impl::layer_state & state;
        moe_handoff_lock_scope & lock;
        const std::vector<int32_t> & experts;
        moe_handoff_context context;
        bool active, success = false;
        ~selected_cleanup() {
            if (!active || success) return;
            lock.acquire();
            for (int32_t e : experts) {
                const auto & r = state.requests[(size_t) e];
                if (r.owner) owner.finish_managed(state, r.request, context, false, {});
            }
            state.manager->release_selected(); owner.protected_layer = -1;
        }
    } selected_guard{*pimpl, state, process_lock, experts, trace_context, managed};

    // ── recall(k)：这份预测是提前 k 层提交的，命中了多少 ────────────────
    // 只有实测才知道 horizon 能推到几层：k 越大，用 h_il 近似 h_{il+k} 越失真。
    if (pimpl->lookahead.enabled && layer < (int) pimpl->pred_hist.size()) {
        std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
        const auto & hist = pimpl->pred_hist[(size_t) layer];
        const size_t hlen = pimpl->pred_hist_len[(size_t) layer];
        for (size_t hi = 0; hi < hlen; ++hi) {
            const auto & entry = hist[hi];
            const int32_t k = layer - entry.first;
            if (k < 1 || k > 8) {
                continue;
            }
            uint64_t hit = 0;
            for (int32_t e : entry.second) {
                if (e >= 0 && e < pimpl->n_expert && requested[(size_t) e]) {
                    hit++;
                }
            }
            pimpl->recall_hit[k]  += hit;
            pimpl->recall_pred[k] += entry.second.size();
        }
        pimpl->pred_hist_len[(size_t) layer] = 0;
    }

    if (pimpl->lookahead.enabled && !lookahead_step) {
        pimpl->lookahead.reset();
    }
    // 非窗口模式：在这里取预读结果（命中已在乒乓区，需搬到目标 slot）。
    // 窗口模式的结果由 worker 直接写进目标窗口了，这里无事可做。
    if (lookahead_step && !window_mode && !pimpl->direct_prefetch) {
        std::vector<lookahead_expert_prefetch::hit> hits;
        pimpl->lookahead.take(layer, hits);
        for (const auto & h : hits) {
            if (h.expert < 0 || h.expert >= pimpl->n_expert) {
                continue;
            }
            if (!requested[(size_t) h.expert] || state.expert_to_slot[h.expert] >= 0) {
                continue;
            }
            state.slot_to_expert[h.slot] = h.expert;
            state.expert_to_slot[h.expert] = h.slot;
            state.slot_age[h.slot] = state.touch_age();
            pimpl->lookahead.n_hits.fetch_add(1, std::memory_order_relaxed);
        }
    }

    // 分配范围。窗口模式下只在**本层窗口**内找空位 / 淘汰 —— 这是整个机制的要点：
    // 每层有独立的 slot 段，所以层间的 LRU 互不干扰，缓存能跨 token 存活。
    // 非窗口模式仍是整块 bank（预读开启时让出尾部乒乓区）。
    int32_t alloc_lo = 0;
    int32_t alloc_hi = pimpl->n_slots;
    if (window_mode) {
        alloc_lo = state.window_start;
        // 分区模式：主路径只从缓存区分配，暂存区留给预读（互不挤占）。
        // 统一模式：主路径也可用整个窗口 —— 用到的专家因此天然进入跨 token LRU，
        // 不会被「预读区每步重填」冲掉。
        // 边界用**本层宽度**（各层不同，见 layer_state::window_width）。
        const int32_t w_il = state.window_width > 0
            ? state.window_width : (pimpl->decode_window + pimpl->prefetch_slots);
        alloc_hi = state.window_start + w_il -
                   (pimpl->prefetch_unified ? 0 : pimpl->prefetch_slots);
    } else if (lookahead_step && !pimpl->lookahead.window_mode) {
        alloc_hi = pimpl->lookahead.slot_floor();
    }

    // 「缓存 + 预测」的结合点（零 I/O 成本）：
    // 上一层给出的预测里，有些专家本层这次没用到、但**下一步**会用。淘汰时必须
    // 避开它们 —— 否则「刚被预测会用」的条目恰好是最老的，正好被换出去。
    //
    // 这不是预读（不读任何字节），只是把已有的预测信号用来改进淘汰决策。
    auto & keep = state.scratch_keep;
    bool has_keep = false;
    if (window_mode && pimpl->lookahead.enabled) {
        auto & pred = state.scratch_pred_in;
        pred.clear();
        {
            std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
            auto & armed = pimpl->predicted[(size_t) layer];
            auto & hint  = pimpl->pred_hint[(size_t) layer];
            if (!armed.empty()) {
                pred.insert(pred.end(), armed.begin(), armed.end());
                armed.clear();             // 用完即清且保留容量
            }
            if (!hint.empty()) {
                pred.insert(pred.end(), hint.begin(), hint.end());
                hint.clear();              // 用完即清且保留容量
            }
        }
        if (managed) state.manager->set_hints(pred);
        if (!managed && !pred.empty()) {
            if (keep.size() != (size_t) pimpl->n_expert) {
                keep.resize((size_t) pimpl->n_expert);
            }
            if (!keep.empty()) {
                std::memset(keep.data(), 0, keep.size());
            }
            for (int32_t e : pred) {
                if (e >= 0 && e < pimpl->n_expert) {
                    keep[(size_t) e] = 1;
                }
            }
            has_keep = true;
        }
    }

    auto & pending = state.scratch_pending;
    pending.clear();
    const size_t pending_cap = (size_t) std::min(managed ? alloc_hi - alloc_lo : (int32_t) pimpl->n_slots, pimpl->n_expert);
    if (pending.capacity() < pending_cap) {
        pending.reserve(pending_cap);
    }
    // chunk 分页：本次本层是否发生过 slot 级淘汰（= 已常驻 slot 不够用）。
    // 批内绝不映射新 chunk；只把它记成 shortage，留给下一个 decode 边界 tick。
    bool paging_evicted = false;

    // A2：按**名次**决定「现在读」还是「延后读」。末尾 matmul_split 个**名次**的
    // 缺失专家延后到 phase B —— 实测 miss 高度集中在尾部（名次 7 的 miss 是名次 0
    // 的 7 倍），那里最可能真的有东西要读。
    //
    // 按**固定名次**切而不是按「是否驻留」排序切，是为了保持求和顺序不变 ——
    // 输出因此可以逐字节校验。
    //
    // 判据必须用**名次**（`pos % n_used`）而不是线性下标：展平顺序是
    // `pos = 名次 + n_used * 行号`（ne[0] 变化最快，见 read_i32_ids），所以
    // 「末尾 K 个线性下标」多行时只覆盖最后 K/n_used 行的**全部**名次；而图侧的切分
    // （build_moe_ffn 的 slice_ids）切的是**所有行**的名次 [split_at, n_used)。
    // 两边对不上，phase A 就会读到 phase B 还没写入的槽位（静默读错专家权重）。
    // 单 token 时 pos == 名次，两种写法等价。
    auto & defer_list = pimpl->deferred[(size_t) layer];
    defer_list.clear();
    const int32_t n_used_row = (int32_t) expert_ids->ne[0];
    const int32_t split_at   = n_used_row - pimpl->matmul_split;
    const bool defer_by_rank = window_mode && pimpl->matmul_split > 0 && split_at > 0;

    if (shared_decode) {
        for (int32_t expert = 0; expert < pimpl->n_expert; ++expert) {
            if (requested[expert] && shared_decode->slot(layer, expert) < 0) {
                const int32_t slot = shared_decode->claim(layer, expert, requested);
                auto submitted = trace_context;
                submitted.io_id = pimpl->handoff_trace.new_io_id();
                pending.push_back({expert, slot, {}, submitted.io_id});
                pimpl->handoff_trace.emit("DEMAND_READ_SUBMIT", submitted, expert, slot);
            }
        }
    }

    if (!window_mode && pimpl->pf_shared_routes_active && !state.dec_overlaps_prefill) {
        // Shared zero-evict prefill (synchronous path): route via identity logical slot
        // (slot == expert) and NEVER mutate Decode's state.slot_to_expert / expert_to_slot!
        std::vector<uint8_t> pf_queued((size_t) pimpl->n_expert, 0);
        for (size_t pos = 0; pos < count; ++pos) {
            const int32_t expert = experts[pos];
            slots[pos] = expert;
            if (!pf_queued[(size_t) expert]) {
                pf_queued[(size_t) expert] = 1;
                if (prefill_pf_mode &&
                    pimpl->prefill_pf_done_layer == layer &&
                    (size_t) expert < pimpl->prefill_pf_done_mask.size() &&
                    pimpl->prefill_pf_done_mask[(size_t) expert]) {
                    pimpl->prefill_pf_hits.fetch_add(1, std::memory_order_relaxed);
                } else {
                    pending.push_back({ expert, expert, {}, 0 });
                }
            }
        }
    } else for (size_t pos = 0; pos < count; ++pos) {
        const int32_t expert = experts[pos];
        if (shared_decode) {
            slots[pos] = shared_decode->slot(layer, expert);
            continue;
        }
        if (prefill_pf_mode) {
            // Identity slot mapping in Bank (layer % 2) when n_slots == n_expert.
            if (state.expert_to_slot[expert] >= 0) {
                slots[pos] = state.expert_to_slot[expert];
                continue;
            }
            const int32_t slot = expert;
            state.slot_to_expert[slot] = expert;
            state.expert_to_slot[expert] = slot;
            state.slot_age[slot] = ++state.age;
            slots[pos] = slot;
            if (pimpl->prefill_pf_done_layer == layer &&
                (size_t) expert < pimpl->prefill_pf_done_mask.size() &&
                pimpl->prefill_pf_done_mask[(size_t) expert]) {
                pimpl->prefill_pf_hits.fetch_add(1, std::memory_order_relaxed);
            } else {
                pending.push_back({ expert, slot, {}, 0 });
            }
            continue;
        }
        if (managed) {
            auto & r = state.requests[(size_t) expert];
            if (!r.request) {
                r = state.manager->acquire(expert, {pimpl->graph_epoch, 0});
                if (!r.request) {
                    pimpl->handoff_trace.emit("SLOT_CAPACITY_FAIL", trace_context, expert);
                    throw std::runtime_error("selected MoE experts exceed unpinned managed window capacity");
                }
                pimpl->trace_managed_claim(state, r, trace_context);
                if (pimpl->chunk_paging && r.victim) {
                    paging_evicted = true;
                }
                const auto c = handoff_request(trace_context, r.request);
                if (r.owner) {
                    auto submitted = c; submitted.io_id = pimpl->handoff_trace.new_io_id();
                    pending.push_back({expert, r.request.slot, r.request, submitted.io_id});
                    pimpl->handoff_trace.emit("DEMAND_READ_SUBMIT", submitted, expert, r.request.slot);
                } else if (r.action == llama_moe::slot_manager::outcome::joined) {
                    ++pimpl->manager_joined; pimpl->handoff_trace.emit("JOIN_LOADING", c, expert, r.request.slot);
                } else { ++pimpl->manager_reused; pimpl->handoff_trace.emit("RESIDENT_REUSE", c, expert, r.request.slot); }
            }
            slots[pos] = r.request.slot; continue;
        }
        if (state.expert_to_slot[expert] >= 0) {
            slots[pos] = state.expert_to_slot[expert];   // 已驻留，无需读取
            continue;
        }

        int32_t slot = state.first_free_slot(alloc_lo, alloc_hi, window_mode, expert);
        if (slot < 0) {
            // 淘汰时跳过 kSlotPending：那是预读 worker 正在写的 slot，
            // 动它会让 worker 把内容写到一个已经属于别人的位置。
            //
            // 两轮挑选：第一轮只考虑「预测下一步不会用」的条目（keep[]==0），
            // 第二轮才放宽。这样预测会用的条目能多留一步 —— 零 I/O 成本的收益。
            for (int pass = 0; pass < 2 && slot < 0; ++pass) {
                uint64_t oldest = UINT64_MAX;
                for (int32_t candidate = alloc_lo; candidate < alloc_hi; ++candidate) {
                    if (window_mode && !state.window_slot_backed(candidate)) continue;
                    const int32_t resident = state.slot_to_expert[candidate];
                    if (resident == kSlotPending) {
                        continue;
                    }
                    if (resident == kSlotFree) {
                        if (window_mode && !state.claim_physical_slot(candidate)) continue;
                        slot = candidate;
                        break;
                    }
                    if (resident < 0 || resident >= pimpl->n_expert) {
                        throw std::runtime_error("invalid resident expert in MoE eviction");
                    }
                    if (pass == 0 && has_keep && keep[(size_t) resident]) {
                        continue;   // 预测下一步要用，先不动它
                    }
                    if (!requested[resident] && (slot < 0 || (window_mode && state.preferred_slot(candidate, expert) != state.preferred_slot(slot, expert)
                            ? state.preferred_slot(candidate, expert) : state.slot_age[candidate] < oldest))) {
                        oldest = state.slot_age[candidate];
                        slot = candidate;
                    }
                }
                if (pass == 0) {
                    if (slot >= 0) {
                        pimpl->lookahead.n_evict_saved.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        // pass0 一个都没找到 —— 说明候选**全在预测集里**，
                        // 也就是「保护预测条目」这个策略真的起了约束作用。
                        pimpl->lookahead.n_evict_forced.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
        if (pimpl->global_spare_target && window_mode && (slot < 0 || state.slot_to_expert[(size_t) slot] >= 0) &&
                !state.cold_offers.empty()) {
            const int borrowed = pimpl->take_cold_offer(layer, alloc_lo, alloc_hi, slot < 0 ? UINT64_MAX : state.slot_age[(size_t) slot]);
            if (borrowed >= 0) {
                slot = borrowed;
                paging_evicted = true;
            }
        }
        if (slot < 0) {
            throw std::runtime_error(format(
                "layer %d requires more than %d unique experts in one graph; reduce ubatch or increase --moe-slot-bank",
                layer, alloc_hi - alloc_lo));
        }

        auto submitted = trace_context; submitted.io_id = pimpl->handoff_trace.new_io_id();
        const int32_t evicted = state.slot_to_expert[slot];
        if (evicted >= 0) {
            pimpl->handoff_trace.emit("LEGACY_SLOT_EVICT", submitted, evicted, slot);
            state.expert_to_slot[evicted] = kSlotFree;
            if (pimpl->chunk_paging) {
                paging_evicted = true;
            }
        }
        state.slot_age[slot] = state.touch_age();
        slots[pos] = slot;
        const bool defer_this = defer_by_rank &&
            (int32_t) (pos % (size_t) n_used_row) >= split_at;
        if (defer_this) {
            // 延后：槽位标 kSlotPending 占住（别处不会动它），phase B 读完再发布。
            state.slot_to_expert[slot] = kSlotPending;
            defer_list.push_back({ expert, slot, {} });
        } else {
            state.slot_to_expert[slot] = expert;
            state.expert_to_slot[expert] = slot;
            pending.push_back({ expert, slot, {}, submitted.io_id });
            pimpl->handoff_trace.emit("DEMAND_READ_SUBMIT", submitted, expert, slot);
            pimpl->handoff_trace.emit("LEGACY_MAPPING_VISIBLE", submitted, expert, slot);
        }
    }

    if (managed && pimpl->handoff_trace.enabled()) {
        for (size_t i = 0; i < state.manager->selected_size(); ++i) {
            const int32_t expert = state.manager->selected_ids()[i];
            const auto request = state.requests[(size_t) expert].request;
            pimpl->handoff_trace.emit("LEASE_ACQUIRE", handoff_request(trace_context, request), expert, request.slot);
        }
    }
    size_t io_needed_count = 0;
    llama_moe_slot_runtime::impl::io_trace_payload needed_trace{trace_context, -1, 0};
    if (managed && pimpl->io_budget) {
        needed_trace.context.binding = state.manager->binding_generation();
        for (size_t i = 0; i < state.manager->selected_size(); ++i) {
            const int32_t expert = state.manager->selected_ids()[i]; const auto & r = state.requests[(size_t) expert];
            if (r.action != llama_moe::slot_manager::outcome::joined) continue;
            pimpl->io_needed_snapshot[io_needed_count++] = {layer, expert, r.request.binding, r.request.generation};
        }
        needed_trace.needed_count = (int32_t) io_needed_count;
    }
    int n_unique = 0;
    for (int32_t expert = 0; expert < pimpl->n_expert; ++expert) {
        if (requested[expert]) {
            n_unique++;
        }
    }
    pimpl->unique_sum.fetch_add(n_unique, std::memory_order_relaxed);

    if (pimpl->direct_buft && pimpl->direct_small) pimpl->route_resident_experts(layer, pending);

    // Reading in expert-file order changes only the I/O schedule. Slot assignments
    // and router rank order remain untouched, so the matmul reduction is identical.
    static const bool sort_prefill_reads = [] {
        const char * value = std::getenv("LLAMA_MOE_PREFILL_SORT_READS");
        return value && *value && *value != '0';
    }();
    if (!window_mode && sort_prefill_reads) {
        std::sort(pending.begin(), pending.end(), [](const auto & a, const auto & b) {
            return a.expert < b.expert;
        });
    }

    llama_moe_slot_runtime::impl::install_timing timing;
    {
        moe_handoff_span loading(pimpl->handoff_trace, "LOAD_WAIT_BEGIN", "LOAD_WAIT_END", trace_context);
        const int64_t begin = now_ns();
        if (managed) {
            process_lock.release();
            try {
                {
                    auto needed = pimpl->io_budget ? pimpl->io_budget->begin_needed(pimpl->io_needed_snapshot.data(), io_needed_count, &needed_trace) :
                        llama_moe::io_admission::needed_scope{};
                    timing = pimpl->install_pending(state, pending, true);
                    // All own misses are in flight/completed before joining only the
                    // selected Loading generations; queued PF was stolen above.
                    for (size_t i = 0; i < state.manager->selected_size(); ++i) {
                        const int32_t expert = state.manager->selected_ids()[i];
                        auto & r = state.requests[(size_t) expert];
                        if (r.action == llama_moe::slot_manager::outcome::joined) r.request = pimpl->wait_managed(state, r.request, trace_context, timing);
                    }
                } // Needed scope is cleared before taking L, including exceptions.
                process_lock.acquire();
                for (size_t pos = 0; pos < count; ++pos) {
                    const int32_t expert = experts[pos]; const auto o = state.manager->lookup(expert);
                    if (o.state != llama_moe::slot_manager::phase::resident) throw std::runtime_error("selected MoE request did not become Resident");
                    slots[pos] = o.request.slot;
                }
            } catch (...) { process_lock.acquire(); throw; }
            timing.wall_ns = now_ns() - begin;
        } else timing = pimpl->install_pending(state, pending, window_mode);
        loading.complete();
    }
    if (pimpl->audit_spare && window_mode) {
        moe_log("spare-install tick=%lld ns=%lld", (long long)pimpl->chunk_paging_tick_seq, (long long)timing.wall_ns);
        for (const auto & entry : pending) moe_log("spare-load layer=%d expert=%d", (int)layer, entry.expert);
    }
    pimpl->install_ns.fetch_add(timing.wall_ns, std::memory_order_relaxed);

    // chunk 分页：把本层这次的 slot 访问回放到 pager（touch / note_shortage）。
    // 只用已常驻 chunk 的 slot；批内不映射。默认 off 时这里什么都不做。
    if (pimpl->chunk_paging && window_mode) {
        ++pimpl->chunk_paging_install_seen;
        if (!paging_evicted) {
            ++pimpl->chunk_paging_install_no_evict;
        }
        if (pimpl->chunk_paging_install_seen <= 8) {
            int32_t mn = 1 << 30, mx = -1;
            for (size_t pos = 0; pos < count; ++pos) if (slots[pos] >= 0) { mn = std::min(mn, slots[pos]); mx = std::max(mx, slots[pos]); }
            moe_log("chunk-paging: install seen=%llu layer=%zu count=%zu evicted=%d slots=[%d,%d] no_evict=%llu",
                    (unsigned long long) pimpl->chunk_paging_install_seen, layer, count,
                    (int) paging_evicted, mn, mx,
                    (unsigned long long) pimpl->chunk_paging_install_no_evict);
        }
        for (size_t pos = 0; pos < count; ++pos) {
            if (slots[pos] >= 0) {
                pimpl->chunk_paging_touch((int32_t) layer, slots[pos]);
            }
        }
        // Ask for an addressable peer while this layer still has slack.
        // The safe boundary coalesces requests before publishing DSP peers.
        bool low = false;
        if (!paging_evicted && pimpl->global_spare_target && state.k8_missing) {
            const int needed = std::min(pimpl->global_spare_target, state.k8_group_width);
            int free = 0;
            for (int slot = alloc_lo; slot < alloc_hi && free < needed; ++slot) {
                if (!state.window_slot_backed(slot) || state.slot_to_expert[(size_t) slot] != kSlotFree) continue;
                const int g = slot / state.k8_group_width;
                auto * shared = state.shared_chunks[(size_t) g];
                if (!shared) continue;
                const int id = state.shared_binding_base + g;
                const int owner = shared->owners[(size_t) (slot % state.k8_group_width)].load();
                if (owner == id || (!owner && (id == shared->primary || !shared->loan_budget ||
                                                shared->loan_budget->load() > 0))) ++free;
            }
            low = free < needed;
        }
        if (pimpl->advance_spare) state.needs_spare |= paging_evicted || low;
        if (paging_evicted || low) {
            pimpl->chunk_paging_note_shortage((int32_t) layer);
        }
        if (pimpl->chunk_paging_trace) {
            moe_profile_log("{\"ev\":\"chunk-paging-path\",\"tick\":%lld,\"layer\":%zu,"
                    "\"rows\":%zu,\"count\":%zu,\"evicted\":%d,\"window_mode\":1,"
                    "\"managed\":%d,\"generation\":%llu}",
                    (long long) pimpl->chunk_paging_tick_seq, layer, (size_t) n_rows, count,
                    (int) paging_evicted, managed ? 1 : 0, (unsigned long long) pimpl->window_generation);
        }
    }

    // slots[] 已在分配循环里按位置填好（被延后的也有有效槽位地址）。这里趁仍持 state.mutex
    // 完成 LRU/slot_age 更新与非托管保护，随后在 window_mode 下立即释放 state.mutex，
    // 避免在 lookahead 预测、日志和 write_i32_ids 期间继续占锁或同时持两层锁。
    // During multi-row speculative verify, touch from tail row down to row 0 so the
    // guaranteed-accepted anchor token (row 0) and early draft rows receive the newest
    // LRU timestamps while speculative tail rows receive the oldest.
    if (track_spec_rows) {
        for (const auto & entry : pending) {
            const int32_t e = entry.expert;
            if (e >= 0 && (size_t) e < exp_min_row.size()) {
                const uint8_t mr = exp_min_row[(size_t) e];
                if (mr > 0 && mr < 0xFF &&
                    (size_t) state.spec_miss_count < llama_moe_slot_runtime::impl::layer_state::kMaxSpecMiss) {
                    const size_t idx = state.spec_miss_count++;
                    state.spec_miss_exp[idx] = e;
                    state.spec_miss_min_row[idx] = mr;
                }
            }
        }
    }
    for (size_t step = 0; step < count; ++step) {
        const size_t i = track_spec_rows ? (count - 1 - step) : step;
        if (slots[i] < 0) {
            throw std::runtime_error("MoE expert was not installed");
        }
        if (managed) {
            const bool promoted = state.manager->touch(experts[i]);
            if (promoted && pimpl->handoff_trace.enabled()) {
                const auto request = state.manager->lookup(experts[i]).request;
                pimpl->handoff_trace.emit("PF_PROBATION_PROMOTE", handoff_request(trace_context, request), experts[i], request.slot);
            }
        } else if (!shared_decode &&
                   (window_mode || !pimpl->pf_shared_routes_active || state.dec_overlaps_prefill)) {
            state.slot_age[(size_t) slots[i]] = state.touch_age();
        }
        // 诊断：这个专家来自预读区吗？预读区每步重填，所以它**用完就没了** ——
        // 下次再需要就得重读。理想情况应该把它升格到缓存区。
        if (window_mode && pimpl->prefetch_slots > 0 &&
            slots[i] >= state.window_start + (state.window_width > 0
                        ? state.window_width - pimpl->prefetch_slots : pimpl->decode_window)) {
            pimpl->lookahead.n_used_from_pf.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (window_mode && !managed) {
        state.protected_experts = requested;
        pimpl->protected_layer = layer;
    }
    if (window_mode) {
        process_lock.release();
    }

    if (!pending.empty()) {
        // 仅统计，不影响读取路径。按层取增量，避免 cur 累计后重复计数。
        const auto st = llama_moe_slot_runtime::impl::accumulate_runs(
            pending, state.expert_to_pos, llama_moe_slot_runtime::impl::merge_max_experts());
        llama_moe_slot_runtime::impl::add_runs(pimpl->cur.runs, st);
        llama_moe_slot_runtime::impl::add_runs(pimpl->g_runs, st);
    }

    if (lookahead_step && lookahead_pred) {
        // pred 的形状是 [horizon*depth, rows]：ne0 上连着 horizon 个目标层，
        // 第 kb 块（0 基）= 目标层 `layer + kb + 1`。horizon==1 时与旧行为完全一致。
        const int32_t ranks_total = (int32_t) lookahead_pred->ne[0];
        const int32_t rows        = (int32_t) lookahead_pred->ne[1];
        const int32_t depth       = std::max(1, pimpl->lookahead.depth);
        const int32_t horizon_env = moe_lookahead_horizon();
        // 建图侧按 depth 插了 H 块、运行侧按 horizon 切块；两边不一致会**沿 ne0 切错**，
        // 把第 A 层的分数当成第 B 层的。所以这里以**张量实际宽度**为准夹紧：
        // ranks_total 必须是 depth 的整数倍，horizon 不能超过实际块数。
        int32_t horizon = std::max(1, std::min(horizon_env, ranks_total / depth));
        if (ranks_total % depth != 0) {
            // 预测张量宽度不是 depth 的整数倍 —— 只能按 1 块处理（防御）。
            horizon = 1;
        }
        if (horizon != horizon_env) {
            // 出现这种夹紧有**两种正常来源**，不能笼统解释成"尾部层现象"：
            //   1. qwen35moe 的建图循环 `k <= horizon && il + k < n_layer` —— 靠后的层
            //      能建出的块数依次是 H-1、H-2……（H=8 时尾部 7…1 块）；
            //   2. qwen3moe 等只建 1 块预测的路径 —— **每一层**都会退到 1 块。
            // 日志带 layer，且只打前 16 条；**限流后可见条数不等于实际次数**，
            // 所以另有 per-runtime 的累计计数 g_n_horizon_clamped，收尾打一行 summary。
            static std::atomic<int> clamp_logs{0};
            pimpl->g_n_horizon_clamped.fetch_add(1, std::memory_order_relaxed);
            const int n_logged = clamp_logs.fetch_add(1, std::memory_order_relaxed);
            if (n_logged < 16) {   // 量化前 16 条，避免每层每步刷屏
                moe_log("lookahead-horizon: layer=%d 只建出 %d 块（请求 %d，depth=%d），夹到 %d%s",
                        (int) layer, (int) (ranks_total / depth), (int) horizon_env, (int) depth,
                        (int) horizon, n_logged == 15 ? "（后续同类日志已节流）" : "");
            }
        }

        auto & all_ids = state.scratch_all_ids;
        {
            auto c = trace_context; c.source = "prediction";
            moe_handoff_span get(pimpl->handoff_trace, "PRED_GET_BEGIN", "PRED_GET_DONE", c);
            pimpl->read_i32_ids(lookahead_pred, all_ids); get.complete();
        }

        for (int32_t kb = 0; kb < horizon; ++kb) {
            const int32_t target = layer + kb + 1;
            if (target > pimpl->last_moe_layer) {
                break;
            }
            const bool extra_h1_front = pimpl->h1_front && layer == pimpl->first_moe_layer && kb == 0 && horizon > 1;
            if (extra_h1_front) ++pimpl->h1_front_eligible;
            const int32_t width = ranks_total / horizon;   // 本块的 rank 数（= depth）
            if (pimpl->handoff_trace.enabled()) {
                auto c = trace_context; c.layer = target; c.source = "prediction";
                for (int32_t row = 0; row < rows; ++row) for (int32_t rank = 0; rank < width; ++rank) {
                    pimpl->handoff_trace.emit("PRED_CANDIDATE", c, all_ids[(size_t) row * ranks_total + kb * width + rank], row, rank);
                }
            }
            auto & pred = state.scratch_pred_out;
            llama_moe::config::expand_predicted_experts(
                    all_ids.data(), rows, ranks_total, kb, width, pimpl->n_expert,
                    pred, state.scratch_pred_seen);
            if (pred.empty()) {
                continue;
            }

            // 「缓存 + 预测」的结合点（零 I/O）：把预测留给**目标层**，
            // 它下一步淘汰时可以避开这些条目。不是预读 —— 不读任何字节。
            //
            // **两份预测，语义不同，必须分开存**（评审指出过这里曾经混在一起）：
            //   - `predicted[L]`  = **真正被 arm 的那一份**（来自 L-horizon，recall ≈71.6%）
            //     → 这是"已经读进缓存、绝不能又被淘汰出去"的集合，保护集必须与它一致；
            //   - `pred_hint[L]`  = 紧邻上一层给的预测（来自 L-1，recall ≈83%）
            //     → 精度更高，但不是我们读的那一份，只作为额外的淘汰提示。
            // 只用一个槽位时，后写覆盖先写（L-1 那份），保护集就和 arm 集分家了
            // —— 被读进来的专家反而没有保护，这正是白读的来源。
            {
                std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
                if (kb + 1 == horizon) {
                    pimpl->predicted[(size_t) target].assign(pred.begin(), pred.end());
                }
                if (kb == 0) {
                    pimpl->pred_hint[(size_t) target].assign(pred.begin(), pred.end());
                }
                auto & hist = pimpl->pred_hist[(size_t) target];
                size_t & hlen = pimpl->pred_hist_len[(size_t) target];
                if (hlen < hist.size()) {
                    hist[hlen].first = layer;
                    hist[hlen].second.assign(pred.begin(), pred.end());
                } else {
                    hist.emplace_back(layer, pred);
                }
                ++hlen;
            }
            // **只给最远那一层 arm**。这一条是量出来的关键：
            //   每个目标层会被 K 个来源各预测一次（层 T-1 猜它=1 层提前、T-2 猜它=2 层…），
            //   如果每块都 arm，目标层实际读到的是 K 份预测的**并集**，密度远高于单份 →
            //   总字节上涨（实测 h4q4 比 h1q1 多读 28%），而带宽是瓶颈，于是更慢。
            //   只 arm 最远那份（k=horizon），每个目标层就只读一份预测，字节数与
            //   horizon=1 相同，但**发起时刻提前了 horizon 层** —— 这正是流水要的。
            // Optional first-layer coverage only: the original farthest job
            // keeps its read budget and still follows H1 in the existing loop.
            const bool refresh_far = pimpl->lookahead.refresh && horizon > 1 && kb + 1 == horizon && target < pimpl->last_moe_layer;
            const bool refresh_near = pimpl->lookahead.refresh && horizon > 1 && kb == 0 && target < pimpl->last_moe_layer;
            const bool near_fill_arm = pimpl->near_fill && pimpl->chunk_pool_share_slots &&
                !extra_h1_front && kb == 0 && horizon > 1;
            const bool regular_arm = (kb + 1 == horizon || extra_h1_front);
            // Under chunk_paging, adapt speculative lookahead to each target layer's live capacity:
            //   - Full layer (k8_missing == 0): unchanged full lookahead.
            //   - Base-only layer (e.g. 2/4 chunks = 94 slots): skip lookahead I/O completely
            //     (keep zero-I/O pred_hint) so speculative reads cannot evict hot demand experts
            //     or saturate UFS under tight co-resident RAM pressure.
            //   - Partially shrunk layer (e.g. 3/4 chunks = 141 slots): keep lookahead active
            //     with a bounded top-K prediction cap (default 8; LLAMA_MOE_SHRUNK_PF_CAP=0
            //     disables prefetch on all shrunk layers) so the ~55% prefetch hit rate still
            //     hides per-layer demand misses without flooding UFS.
            bool skip_shrunk_prefetch = false;
            if (pimpl->chunk_paging && target >= 0 && (size_t) target < pimpl->layers.size() &&
                pimpl->layers[(size_t) target].k8_missing != 0) {
                const int32_t shrunk_pf_cap = pimpl->shrunk_pf_cap;
                const auto & tgt_st = pimpl->layers[(size_t) target];
                const int32_t base_slots = pimpl->pager
                    ? pimpl->pager->base_chunks() * pimpl->pager->slots_per_chunk()
                    : 0;
                int32_t backed_slots = 0;
                if (tgt_st.manager) {
                    backed_slots = tgt_st.manager->backed_slots();
                } else if (pimpl->pager) {
                    const int32_t pl = pimpl->chunk_paging_pl((size_t) target);
                    if (pl >= 0) {
                        backed_slots = pimpl->pager->resident_chunks_in_layer(pl) *
                                       pimpl->pager->slots_per_chunk();
                    }
                }
                // Only throttle lookahead when the layer is at base_slots or the pager is
                // genuinely memory-pressure shrunk below its full budget (not when a full-budget
                // non-uniform virtual-ceiling layer intentionally holds 3/4 chunks = 120-156 slots).
                const bool pressure_shrunk = pimpl->pager &&
                    pimpl->chunk_paging_full_budget_chunks > 0 &&
                    pimpl->pager->resident_chunks() < pimpl->chunk_paging_full_budget_chunks;
                if (backed_slots <= base_slots) {
                    skip_shrunk_prefetch = true;
                } else if (pressure_shrunk) {
                    if (shrunk_pf_cap <= 0) {
                        skip_shrunk_prefetch = true;
                    } else if ((int32_t) pred.size() > shrunk_pf_cap) {
                        pred.resize((size_t) shrunk_pf_cap);
                    }
                }
            }
            if (skip_shrunk_prefetch) {
                // Keep pred_hint updated above; skip speculative UFS prefetch I/O while shrunk.
            } else if (refresh_far || refresh_near) {
                // An empty need_read still closes/refines the near stage. The
                // manager is authoritative for coalesced/Loading/Resident IDs.
                if (pimpl->lookahead.arm_refreshed(target, pred, pimpl->graph_epoch, n_rows, refresh_near)) {
                    auto & armed = state.scratch_armed;
                    pimpl->lookahead.refreshed_predictions_into(target, pimpl->graph_epoch, armed);
                    std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
                    pimpl->predicted[(size_t) target].assign(armed.begin(), armed.end());
                }
            } else if (near_fill_arm || regular_arm) {
                // arm 前先去掉**目标层缓存里已有**的预测专家。
                // 它们本来就不需要读（worker 也会查表跳过），但会让批次看起来更大、
                // worker 跑得更久 —— 而队列满时 arm 是直接丢的。
                auto & need_read = state.scratch_need_read;
                need_read.clear();
                if (need_read.capacity() < pred.size()) {
                    need_read.reserve(pred.size());
                }
                if (pimpl->direct_prefetch) {
                    std::lock_guard<std::mutex> lock(pimpl->packed_mutex);
                    for (int32_t e : pred) {
                        if (!pimpl->global_slots->contains(target, e)) {
                            need_read.push_back(e);
                        }
                    }
                } else {
                    auto & tgt = pimpl->layers[(size_t) target];
                    std::lock_guard<std::mutex> lk(tgt.mutex);
                    for (int32_t e : pred) {
                        if (e >= 0 && e < pimpl->n_expert && pimpl->cached_slot(tgt, e, true) < 0) {
                            need_read.push_back(e);
                        }
                    }
                }
                pimpl->lookahead.n_pred_cached.fetch_add(pred.size() - need_read.size(),
                                                         std::memory_order_relaxed);
                if (near_fill_arm && !need_read.empty()) {
                    // The far job may still be installing its experts. Admit only
                    // candidates absent from that prediction, in near-gate order.
                    {
                        std::lock_guard<std::mutex> lock(pimpl->pred_mtx);
                        const auto & far = pimpl->predicted[(size_t) target];
                        need_read.erase(std::remove_if(need_read.begin(), need_read.end(), [&](int32_t e) {
                            return std::find(far.begin(), far.end(), e) != far.end();
                        }), need_read.end());
                    }
                    if (!need_read.empty()) {
                        if (need_read.size() > 2) need_read.resize(2);
                        pimpl->lookahead.arm(target, need_read, pimpl->graph_epoch, n_rows);
                    }
                } else if (regular_arm && !need_read.empty()) {
                    if (extra_h1_front) {
                        ++pimpl->h1_front_attempted;
                        pimpl->h1_front_candidate_ids += need_read.size();
                        {
                            std::lock_guard<std::mutex> lk(pimpl->pred_mtx);
                            pimpl->predicted[(size_t) target].assign(pred.begin(), pred.end());
                        }
                        auto c = trace_context; c.layer = target; c.source = "prefetch";
                        pimpl->handoff_trace.emit("H1_FRONT_ARM", c, -1, -1, (int32_t) need_read.size());
                    }
                    pimpl->lookahead.arm(target, need_read, pimpl->graph_epoch, n_rows);
                }
            }
            // 记下 horizon 内各目标层的预测，供该层做 recall(k) 统计与扫描记录。
            if (pimpl->sweep_fp && target < (int) pimpl->sweep_pred.size()) {
                pimpl->sweep_pred[target] = pred;
            }
        }
    }

    // 命中率扫描：decode 记录整批的 E（真实用到）；prefill 只记**最后一个 token** 的 E
    // （用于判断 prefill 能否给 decode 留初始缓存）。
    if (pimpl->sweep_fp) {
        if (decode) {
            auto & used = state.scratch_used;
            used.clear();
            if (used.capacity() < 32) {
                used.reserve(32);
            }
            for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                if (requested[e]) {
                    used.push_back(e);
                }
            }
            pimpl->sweep_write(layer, used, pimpl->sweep_pred[layer]);
        } else {
            pimpl->sweep_write_prefill(layer, experts.data(),
                                       (int) expert_ids->ne[0], (int) expert_ids->ne[1]);
        }
    }

    const int n_tokens = (int) expert_ids->ne[1];
    const int n_used = (int) expert_ids->ne[0];
    const int n_miss = (int) pending.size();
    const int n_hit = n_unique - n_miss;
    // Count every layer and batch, including multi-token draft verification.
    // Periodic ubatch diagnostics sample batches and cannot establish this rate.
    if (window_mode) {
        pimpl->window_unique += (uint64_t) n_unique;
        pimpl->window_miss += (uint64_t) (managed ? n_unique - resident_at_lookup : n_miss);
    } else {
        pimpl->bank_unique += (uint64_t) n_unique;
        pimpl->bank_miss += (uint64_t) n_miss;
    }

    if (layer == 0) {
        if (pimpl->cur.n_layers > 0) {
            pimpl->flush_ubatch(pimpl->cur.n_tokens <= 1 ? "decode" : "prefill",
                pimpl->cur.n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch);
        }
        if (n_tokens <= 1) {
            pimpl->n_decode_step++;
            pimpl->miss_per_layer_steps++;   // 每 decode 步一次（不是每层）
        } else {
            pimpl->n_prefill_ubatch++;
        }
        pimpl->cur.n_tokens = n_tokens;
        pimpl->cur.n_used = n_used;
    }

    pimpl->cur.n_layers++;
    pimpl->cur.unique_sum += n_unique;
    pimpl->cur.miss_sum += n_miss;
    pimpl->cur.n_th = std::max(pimpl->cur.n_th, timing.n_th);
    pimpl->cur.pack_layers += state.pack_ok ? 1 : 0;
    pimpl->cur.wall_ns += timing.wall_ns;
    pimpl->cur.pread_sum_ns += timing.pread_sum_ns;
    pimpl->cur.bytes += timing.bytes;
    pimpl->cur.unit_total_sum_ns += timing.unit_total_sum_ns;
    pimpl->cur.sum_layer_max_read_ns += timing.unit_total_max_ns;
    pimpl->cur.sum_layer_max_pread_ns += timing.pread_seg_max_ns;
    pimpl->cur.sum_layer_max_copy_ns += timing.copy_seg_max_ns;
    pimpl->cur.pread_calls += timing.pread_calls;
    pimpl->cur.pread_bytes += timing.pread_bytes;
    pimpl->cur.copy_bytes += timing.copy_bytes;
    pimpl->cur.units += timing.units;
    if (window_mode && n_tokens <= 1 && layer < (int) pimpl->miss_per_layer.size()) {
        pimpl->miss_per_layer[(size_t) layer] += (uint64_t) n_miss;
    }

    const uint64_t ubatch_idx = n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch;
    const bool sample_layer = (layer == 0 || layer == 1 ||
        layer == pimpl->last_moe_layer / 2 || layer == pimpl->last_moe_layer);
    if (ubatch_idx <= 2 && sample_layer && (n_miss > 0 || layer == 0)) {
        moe_log("layer l=%d tok=%d used=%d unique=%d miss=%d hit=%d pack=%d nth=%d "
                "pread_wall=%.1fms pread_sum=%.1fms pread_max=%.1fms bytes=%.1fMiB par=%.2f",
            layer, n_tokens, n_used, n_unique, n_miss, n_hit,
            timing.pack ? 1 : 0, timing.n_th,
            llama_moe_slot_runtime::impl::ms_of(timing.wall_ns),
            llama_moe_slot_runtime::impl::ms_of(timing.pread_sum_ns),
            llama_moe_slot_runtime::impl::ms_of(timing.pread_max_ns),
            llama_moe_slot_runtime::impl::mib_of(timing.bytes),
            llama_moe_slot_runtime::impl::par_of(timing.pread_sum_ns, timing.wall_ns));
    }

    if (q4_io_timing_enabled() && pimpl->io_round_active && layer == pimpl->last_moe_layer) {
        const int64_t round_wall = now_ns() - pimpl->io_round_begin_ns;
        const q4_self_io self_end = q4_read_self_io();
        const uint64_t pread_calls = pimpl->io_direct.pread_calls.load(std::memory_order_relaxed)
            - pimpl->io_round_start_pread_calls;
        const uint64_t pread_bytes = pimpl->io_direct.pread_bytes.load(std::memory_order_relaxed)
            - pimpl->io_round_start_pread_bytes;
        const uint64_t copy_bytes = pimpl->io_direct.copy_bytes.load(std::memory_order_relaxed)
            - pimpl->io_round_start_copy_bytes;
        const uint64_t direct_ok = pimpl->io_direct.direct_ok.load(std::memory_order_relaxed)
            - pimpl->io_round_start_direct_ok;
        const uint64_t direct_fallback = pimpl->io_direct.direct_fallback.load(std::memory_order_relaxed)
            - pimpl->io_round_start_direct_fallback;
        const uint64_t all_bytes = pimpl->io_bytes_all.load(std::memory_order_relaxed)
            - pimpl->io_round_start_io_bytes;
        const uint64_t all_calls = pimpl->io_calls_all.load(std::memory_order_relaxed)
            - pimpl->io_round_start_io_calls;
        const bool self_ok = pimpl->io_round_self_start.ok && self_end.ok;
        const uint64_t self_rchar = self_ok ? self_end.rchar - pimpl->io_round_self_start.rchar : 0;
        const uint64_t self_read = self_ok ? self_end.read_bytes - pimpl->io_round_self_start.read_bytes : 0;
        const uint64_t self_syscr = self_ok ? self_end.syscr - pimpl->io_round_self_start.syscr : 0;
        moe_log("q4io-round schema=1 apk_sha=%s round=%llu kind=%s layers=%d wall_ns=%lld "
                "unit_total_sum_ns=%lld sum_max_read_ns=%lld sum_max_pread_ns=%lld sum_max_copy_ns=%lld "
                "syscalls=%llu bytes=%llu copy_bytes=%llu direct_ok=%llu direct_fallback=%llu "
                "self_io_ok=%d self_io_rchar=%llu self_io_read_bytes=%llu self_io_syscr=%llu "
                "io_bytes_all=%llu io_calls=%llu",
            q4_io_apk_sha(),
            (unsigned long long) (n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch),
            n_tokens <= 1 ? "decode" : "prefill", pimpl->cur.n_layers,
            (long long) round_wall,
            (long long) pimpl->cur.unit_total_sum_ns,
            (long long) pimpl->cur.sum_layer_max_read_ns,
            (long long) pimpl->cur.sum_layer_max_pread_ns,
            (long long) pimpl->cur.sum_layer_max_copy_ns,
            (unsigned long long) pread_calls,
            (unsigned long long) pread_bytes,
            (unsigned long long) copy_bytes,
            (unsigned long long) direct_ok,
            (unsigned long long) direct_fallback,
            self_ok ? 1 : 0,
            (unsigned long long) self_rchar,
            (unsigned long long) self_read,
            (unsigned long long) self_syscr,
            (unsigned long long) all_bytes,
            (unsigned long long) all_calls);
        pimpl->io_round_active = false;
    }

    if (layer == pimpl->last_moe_layer - 1 && n_tokens > 8 &&
        (pimpl->prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
         pimpl->prefill_pf_submitted.load(std::memory_order_relaxed) > 0)) {
        moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu",
                n_tokens,
                (unsigned long long) pimpl->prefill_ram_hits.load(std::memory_order_relaxed),
                (double) pimpl->prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                (unsigned long long) pimpl->prefill_pf_submitted.load(std::memory_order_relaxed),
                (unsigned long long) pimpl->prefill_pf_hits.load(std::memory_order_relaxed));
    }
    if (layer == pimpl->last_moe_layer) {
        const char * kind = n_tokens <= 1 ? "decode" : "prefill";
        const uint64_t idx = n_tokens <= 1 ? pimpl->n_decode_step : pimpl->n_prefill_ubatch;
        if (pimpl->should_log_ubatch(n_tokens, idx)) {
            pimpl->flush_ubatch(kind, idx);
        } else {
            pimpl->cur = llama_moe_slot_runtime::impl::ubatch_acc{};
        }
        if (n_tokens > 8 && (pimpl->prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
                             pimpl->prefill_pf_submitted.load(std::memory_order_relaxed) > 0)) {
            moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu",
                    n_tokens,
                    (unsigned long long) pimpl->prefill_ram_hits.load(std::memory_order_relaxed),
                    (double) pimpl->prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) pimpl->prefill_pf_submitted.load(std::memory_order_relaxed),
                    (unsigned long long) pimpl->prefill_pf_hits.load(std::memory_order_relaxed));
        }
        // 显式设置 MERGE_READS / MERGE_PREFETCH 时每步一行；默认关闭时零开销、零新行。
        pimpl->log_merge_gate_step();
        if (idx == 8 || (idx > 8 && (idx % 8) == 0)) {
            pimpl->log_io(kind);
        }
    }

    {
        const int64_t t0 = now_ns();
        pimpl->write_i32_ids(slot_ids, slots);
        pimpl->writeids_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
    if (shared_decode) {
        shared_decode->advance(layer);
    }
    const int last_prefill_layer = pimpl->last_moe_layer > pimpl->first_moe_layer
        ? (pimpl->last_moe_layer - 1) : pimpl->last_moe_layer;
    if (prefill_pf_mode && layer + 1 <= last_prefill_layer) {
        if (lookahead_pred) {
            std::vector<int32_t> pf_ids;
            pimpl->read_i32_ids(lookahead_pred, pf_ids);
            std::vector<uint32_t> pf_freq((size_t) pimpl->n_expert, 0);
            std::vector<int32_t> pf_unique;
            pf_unique.reserve((size_t) pimpl->n_expert);
            for (int32_t e : pf_ids) {
                if (e >= 0 && e < pimpl->n_expert) {
                    if (pf_freq[(size_t) e] == 0) {
                        pf_unique.push_back(e);
                    }
                    pf_freq[(size_t) e]++;
                }
            }
            // For short prefill chunks (<128 tokens), Layer L DSP compute takes only ~5-8 ms
            // while speculative prefetch of 120+ experts stalls Layer L+1 on prefill_pf_drain
            // with ~28% false-positive UFS reads. Prefetch only the 32 hottest predicted
            // experts (overlapping DSP with >95% precision) and let Layer L+1 demand-load
            // exact remaining misses with zero wasted UFS bandwidth.
            if (n_rows < 128 && pf_unique.size() > 32) {
                std::partial_sort(pf_unique.begin(), pf_unique.begin() + 32, pf_unique.end(),
                    [&](int32_t a, int32_t b) {
                        if (pf_freq[(size_t) a] != pf_freq[(size_t) b]) {
                            return pf_freq[(size_t) a] > pf_freq[(size_t) b];
                        }
                        return a < b;
                    });
                pf_unique.resize(32);
            }
            if (!pf_unique.empty()) {
                pimpl->prefill_pf_submit(layer + 1, std::move(pf_unique));
            }
        } else {
            const int pf_all_rows = llama_moe_slot_runtime::prefill_prefetch_all_rows_threshold();
            if (llama_moe_slot_runtime::should_prefill_prefetch_all(n_rows, pf_all_rows)) {
                std::vector<int32_t> pf_unique((size_t) pimpl->n_expert);
                for (int32_t e = 0; e < pimpl->n_expert; ++e) {
                    pf_unique[(size_t) e] = e;
                }
                pimpl->prefill_pf_submit(layer + 1, std::move(pf_unique));
            }
        }
    }
    if (!window_mode && !state.dec_overlaps_prefill && (pimpl->prefill_warm_enabled || need_ram_cache_warm) && pimpl->prefill_warm_rows() > 0) {
        if (!pimpl->verify_slot_enabled()) {
            pimpl->prefill_warm_submit(layer, std::move(experts), std::move(slots), n_rows);
        } else {
            pimpl->warm_from_prefill(state, layer, experts, slots, n_rows);
            state.dec_warmed_once = true;
        }
    }
    selected_guard.success = true;
    process_lock.complete(); callback.complete();
}

/// A2 的 phase B：把 phase A 里被延后的缺失专家读进来，并发布到窗口。
///
/// 调用时机：**在「前段专家（位置 < n - matmul_split）已经算完」之后**。
/// 那时 GPU 正在算那些已驻留的专家，这里的读就与它重叠了 —— 这是整个 A2 的收益来源。
///
/// 锁：读盘不持锁（槽位在 phase A 已标 kSlotPending，别处不会动它）；只有发布
/// （写 expert_to_slot / slot_to_expert）才持层锁，和预读 worker 的写法一致。
// Compatibility overloads for the A2 call sites merged from main. The branch
// implementation keeps its own deferred list; ignore the phase flag.
ggml_tensor * llama_moe_slot_runtime::build_slot_ids_tensor(
        ggml_context * ctx,
        ggml_tensor * expert_ids,
        int layer, bool deferred) {
    (void) deferred;
    return build_slot_ids_tensor(ctx, expert_ids, layer);
}

void llama_moe_slot_runtime::process_deferred(int layer) {
    if (layer < 0 || layer >= (int) pimpl->deferred.size()) {
        return;
    }
    auto & list = pimpl->deferred[(size_t) layer];
    if (list.empty()) {
        return;
    }
    auto & st = pimpl->layers[(size_t) layer];
    if (!st.enabled) {
        list.clear();
        return;
    }

    // R3：deferred phase 内也按物理 position 排序后合并相邻读。
    // 这条路径**只**含本层 phase B 的条目（phase A 的 pending 已经读完），所以不存在
    // 跨 phase 合并；matmul_split 的求和顺序因此不受影响。
    std::vector<llama_moe_slot_runtime::impl::pending_install> items(list.begin(), list.end());
    const int merge_max  = llama_moe_slot_runtime::impl::merge_max_experts();
    // deferred 只含 unmanaged 条目（managed 在 phase A 直接走 request 路径），
    // 所以这里 io_budget 传 0 —— 与改动前 `merge_mode==2 && n>1` 的实际行为一致。
    const llama_moe::merge_gate::decision gate = llama_moe::merge_gate::decide({
        llama_moe_slot_runtime::impl::merge_reads_mode(), 0, 0,
        llama_moe_slot_runtime::impl::read_mode(), (int) items.size(), false, true});
    if (gate.sort_demand) {
        std::stable_sort(items.begin(), items.end(), [&st](const auto & a, const auto & b) {
            return st.expert_to_pos[(size_t) a.expert] < st.expert_to_pos[(size_t) b.expert];
        });
        for (size_t i = 0; i < items.size(); ) {
            size_t len = 1;
            const int32_t p0 = st.expert_to_pos[(size_t) items[i].expert];
            while (i + len < items.size() && (int) len < merge_max &&
                   st.expert_to_pos[(size_t) items[i + len].expert] == p0 + (int32_t) len) {
                ++len;
            }
            llama_moe_slot_runtime::impl::run_io_outcome out;
            if (len > 1 && pimpl->read_run_directv(st, items.data() + i, (int) len, true,
                                                   gate.merge_demand, out)) {
                pimpl->n_merge_runs.fetch_add(1, std::memory_order_relaxed);
                pimpl->n_merge_experts.fetch_add((uint64_t) len, std::memory_order_relaxed);
                if (out.scatter) {
                    pimpl->n_merge_scatter.fetch_add(1, std::memory_order_relaxed);
                } else {
                    pimpl->n_merge_zerocopy.fetch_add(1, std::memory_order_relaxed);
                }
                i += len;
                continue;
            }
            pimpl->read_expert_directv(st, items[i].expert, items[i].slot, true);
            ++i;
        }
    } else {
        for (const auto & d : list) {
            pimpl->read_expert_directv(st, d.expert, d.slot, true);
        }
    }
    {
        std::lock_guard<std::mutex> lk(st.mutex);
        for (const auto & d : list) {
            st.slot_to_expert[(size_t) d.slot] = d.expert;
            st.expert_to_slot[(size_t) d.expert] = d.slot;
        }
        st.n_prefetch_published += list.size();
    }
    list.clear();
}
