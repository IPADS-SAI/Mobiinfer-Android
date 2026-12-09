// M3：HAP 稳定 VA（reserve + fixed-address map）探针的 DSP 侧实现。
//
// 目标：验证“在同一 DSP VA 上 unmap → host 释放物理 buffer → 重新分配 → 再 map
// 回同一 VA”是否可行，且不碰洞（unmap 期间绝不访问该 VA）。
//
// 全部使用 HAP_mem.h 的显式 API（不是 HAP_mmap2 的随机 VA）：
//   HAP_RESERVE_VA / HAP_MEM_MAP(addr=reserved VA) / HAP_MEM_UNMAP /
//   HAP_UNRESERVE_VA / HAP_GET_FD_INFO / HAP_CONFIG_HEAP_RETENTION，
//   并附带 HAP_mmap2(fixed addr) 与对齐/越界等限制探测。
//
// 该模块只被 htp_iface.hap_cmd() 调用（test-only），不参与 op 热路径，
// 也不改 htp_context.mmap 表；探针结束后调用方必须 unmap/unreserve 清理。
#ifndef HTP_HAP_VA_PROBE_H
#define HTP_HAP_VA_PROBE_H

#include <stdint.h>

#include "dma-queue.h"
#include "htp-ctx.h"

// 与 tests/test-htp-hap-va.cpp / ggml-hexagon.cpp 中 host 侧 op 编号保持一致。
enum htp_hap_op {
    HTP_HAP_OP_RESERVE      = 1,  // reserve(len, flags) -> out_va
    HTP_HAP_OP_MAP          = 2,  // map(fd, len, addr) -> out_va
    HTP_HAP_OP_UNMAP        = 3,  // unmap(addr=dsp_va, len)
    HTP_HAP_OP_UNRESERVE    = 4,  // unreserve(addr=dsp_va, len)
    HTP_HAP_OP_FD_INFO      = 5,  // fd_info(fd) -> out_pa/out_va/out_len/flags
    HTP_HAP_OP_RETENTION    = 6,  // retention(min=len, max=addr)
    HTP_HAP_OP_HEAP_STATS   = 7,  // -> heap[4]
    HTP_HAP_OP_PATTERN      = 8,  // pattern(addr=dsp_va, len, seed, write) -> out_bad
    HTP_HAP_OP_LEGACY_MMAP  = 9,  // HAP_mmap2(addr=fixed, len, fd) -> out_va / status
    HTP_HAP_OP_MAP_PA       = 10, // HAP_MEM_MAP，addr=fixed 且 dsp_pa=out_pa（输入）
    HTP_HAP_OP_APPS_ALLOC   = 11, // HAP_apps_mem_request(len, flags) -> fd/out_va
    HTP_HAP_OP_APPS_RELEASE = 12, // HAP_apps_mem_release(fd)
    HTP_HAP_OP_DMA_COPY     = 20, // 64-bit DMA queue: addr(src VA) -> out_va(dst VA)，len 字节
    HTP_HAP_OP_DMA_ASM      = 21, // 只执行 dmpoll，探测 dispatch 线程能否用 DMA asm
    HTP_HAP_OP_DMA_DIRECT   = 22, // 直接 descriptor + dmstart（不经 dma_queue）
    HTP_HAP_OP_MMAP_EXT     = 30, // 查询 ctx->mmap[] 中 EXTENDED 映射数/VA（内容路径证据）
    // 31..33：test-only 的 DSP 映射表遥测查询（512/1024 表容量实验；与生产
    // htp_iface.mmap_stats() 读同一份 ctx->mmap_stats，不参与 op 热路径）。
    //
    // 31 OCCUPANCY: aux0=live, aux1=peak, out_va=table_size, out_pa=live_bytes,
    //               out_len=peak_bytes, out_bad=max_vmem
    HTP_HAP_OP_MMAP_TABLE   = 31,
    // 32 LIFECYCLE: out_va=calls, out_pa=munmap, out_len=reuse, out_bad=defrag,
    //               heap_bytes_free=drop, heap_bytes_used=full,
    //               heap_seg_free=fail, heap_seg_used=batches
    HTP_HAP_OP_MMAP_LIFECYCLE = 32,
    // 33 LATENCY(us): out_va=map_us(累计), out_pa=unmap_us(累计),
    //                 out_len=map_calls(对账), out_bad=unmap_calls(对账)
    HTP_HAP_OP_MMAP_LATENCY = 33,
};

struct htp_hap_cmd {
    uint32_t op;
    uint32_t flags;
    int32_t  fd;
    uint32_t seed;
    uint32_t write;
    int32_t  status;   // out: HAP/HAP_mem_request 返回码（0 = 成功）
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

// 在 DSP 上执行一条探针命令。返回 0 表示命令本身执行完成（具体 HAP 结果在
// cmd->status / out_* 里），非 0 表示参数/内部错误。
// dma_q 仅在 HTP_HAP_OP_DMA_COPY 时使用（v81 dma_addr_t 为 64-bit，可承载
// >4GiB 的 extended VA；探针绝不 scalar-deref extended VA）。
int htp_hap_probe_exec(struct htp_hap_cmd * cmd, struct htp_context * ctx);

#endif // HTP_HAP_VA_PROBE_H
