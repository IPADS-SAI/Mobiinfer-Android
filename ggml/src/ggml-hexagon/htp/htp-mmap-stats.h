// DSP 侧 mmap 表占用遥测（P2 S0 剩余项）。
//
// 背景：host 侧 `[moe-p0-htp]` 的 live_mapped/peak_mapped 是 FastRPC mmap 计数，
// 不是 DSP `struct htp_context.mmap[HTP_MAX_MMAPS]` 的实际槽占用；S0 明确要求
// 「Host 上界不能冒充 DSP 实际计数」。这里把 ctx->mmap[] 的真实占用和生命周期
// 事件（map/unmap/reuse/defrag/drop）记在 DSP 侧，由 main.c 在以下通道输出：
//   - FARF(ALWAYS) 行，前缀 "dsp-mmap:"，key 见 htp_mmap_stats_log()；
//   - 可选编译期 HTP_MMAP_TRACE 时的高等级 RUNTIME 行（见 main.c）；
//   - htp_iface.idl 的 mmap_stats() 查询（host 侧按需调用，不改变 op 热路径协议）。
//
// 本文件不依赖任何 Hexagon/DSP 头，host 编译器可直接编译做逻辑单测，
// 与 htp-mmap-mask.h 同一套路（tests/ 里没有新增 CMake target 时也能自检）。
#ifndef HTP_MMAP_STATS_H
#define HTP_MMAP_STATS_H

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>   // NULL（assert 在非 NDEBUG 构建里会引用 s）
#include <stdint.h>

// 字段顺序与 htp_iface.idl::htp_iface_mmap_counters（mmap_stats() 查询）的语义
// 一一对应；修改时同步 main.c 的 htp_mmap_stats_log() key 和 idl 结构。
struct htp_mmap_stats {
    uint32_t live;        // 当前占用的 ctx->mmap[] 槽数
    uint32_t peak;        // 运行期间 live 的最大值（峰值槽数）
    uint32_t table_size;  // 表容量（HTP_MAX_MMAPS，默认 512），便于判断是否被打满
    uint32_t reserved;    // 显式填充，保持 8 字节对齐
    uint64_t live_bytes;  // 当前占用槽的 size 之和
    uint64_t peak_bytes;  // 运行期间 live_bytes 的最大值
    uint64_t n_mmap;      // 累计成功新建映射次数（含 htp_iface_mmap）
    uint64_t n_munmap;    // 累计成功解除的映射数（所有路径）
    uint64_t n_reuse;     // 累计复用命中次数（reuse_buf 命中，不新建映射）
    uint64_t n_defrag;    // 累计 defrag 次数（drop 32-bit 映射后重映射）
    uint64_t n_drop;      // 累计被 drop 掉的槽数（drop_mmap 真正释放的项）
    uint64_t n_full;      // 累计因表满（HTP_MAX_MMAPS）导致的 mmap 失败次数
    uint64_t n_fail;      // 累计 htp_mmap() 地址空间失败次数
    uint64_t n_batches;   // 累计处理的 opbatch 数（用于和周期性日志对账）
    uint64_t map_us;      // 累计 htp_mmap() 的 DSP 映射耗时（qtimer→us）
    uint64_t unmap_us;    // 累计 htp_munmap() 的 DSP 解映射耗时（qtimer→us）
};

static inline void htp_mmap_stats_init(struct htp_mmap_stats * s, uint32_t table_size) {
    assert(s != NULL);
    *s = (struct htp_mmap_stats) { 0 };
    s->table_size = table_size;
}

// 新映射成功：占用 +1、字节数累加，并刷新峰值。
static inline void htp_mmap_stats_on_map(struct htp_mmap_stats * s, uint64_t size) {
    assert(s != NULL);
    s->live++;
    s->live_bytes += size;
    s->n_mmap++;
    if (s->live > s->peak) {
        s->peak = s->live;
    }
    if (s->live_bytes > s->peak_bytes) {
        s->peak_bytes = s->live_bytes;
    }
}

// 映射解除：占用 -1、字节数扣减。release 构建里做下溢保护（计数错也不能崩 DSP）。
static inline void htp_mmap_stats_on_unmap(struct htp_mmap_stats * s, uint64_t size) {
    assert(s != NULL);
    if (s->live > 0) {
        s->live--;
    } else {
        s->live = 0;
    }
    s->live_bytes = size <= s->live_bytes ? s->live_bytes - size : 0;
    s->n_munmap++;
}

static inline void htp_mmap_stats_on_reuse(struct htp_mmap_stats * s) {
    assert(s != NULL);
    s->n_reuse++;
}

static inline void htp_mmap_stats_on_defrag(struct htp_mmap_stats * s) {
    assert(s != NULL);
    s->n_defrag++;
}

static inline void htp_mmap_stats_on_drop(struct htp_mmap_stats * s) {
    assert(s != NULL);
    s->n_drop++;
}

static inline void htp_mmap_stats_on_full(struct htp_mmap_stats * s) {
    assert(s != NULL);
    s->n_full++;
}

static inline void htp_mmap_stats_on_fail(struct htp_mmap_stats * s) {
    assert(s != NULL);
    s->n_fail++;
}

static inline void htp_mmap_stats_on_batch(struct htp_mmap_stats * s) {
    assert(s != NULL);
    s->n_batches++;
}

// DSP 侧 map/unmap 耗时累计（调用方用 HAP qtimer 差值，单位 us）。
static inline void htp_mmap_stats_on_map_us(struct htp_mmap_stats * s, uint64_t us) {
    assert(s != NULL);
    s->map_us += us;
}

static inline void htp_mmap_stats_on_unmap_us(struct htp_mmap_stats * s, uint64_t us) {
    assert(s != NULL);
    s->unmap_us += us;
}

// 基本一致性：live/peak 不能超过表容量，peak 不能小于 live。
// 返回 false 表示计数器/更新点有 bug（不用于恢复，仅用于日志/自检）。
static inline bool htp_mmap_stats_valid(const struct htp_mmap_stats * s) {
    assert(s != NULL);
    return s->live <= s->table_size &&
           s->peak <= s->table_size &&
           s->peak >= s->live &&
           s->n_munmap <= s->n_mmap; // 不能解除比建立更多的映射
}

#endif // HTP_MMAP_STATS_H
