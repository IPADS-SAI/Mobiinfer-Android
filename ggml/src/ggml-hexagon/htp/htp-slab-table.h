#include <stddef.h>
#include <stdint.h>
// HTP 间接寻址地址表的纯 C 契约原型（host 可单测；暂未接入 kernel）。
//
// 目标：kernel 在“专家边界”只做一次
//     expert_base = entry[id].base + entry[id].local * stride
// 而不是继续用 src0->data + id*nb02。表本身是固定地址对象，内容由 DSP 在
// op 准备阶段从已 mmap 的 buffer 生成；host 不能写入 CPU 地址。
#ifndef HTP_SLAB_TABLE_H
#define HTP_SLAB_TABLE_H

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>

// 表项必须能表达：有效位、DSP VA、slab 内 local slot。
// base 必须是 DSP VA（由 DSP 侧 mmap 表解析得到），不是 host 指针。
struct htp_slab_addr_entry {
    uint64_t base;   // DSP VA of slab base
    uint32_t local;  // local slot within slab
    uint32_t flags;  // bit0: valid
};

// 逻辑 slot 容量上限（16B/项）。预留到 256 以支持 Qwen4 W172/P16 及更高专家槽数。
#define HTP_SLAB_TABLE_MAX 256

#define HTP_SLAB_ENTRY_VALID 1u

static inline bool htp_slab_entry_valid(const struct htp_slab_addr_entry * e) {
    assert(e != NULL);
    return (e->flags & HTP_SLAB_ENTRY_VALID) != 0;
}

static inline uint64_t htp_slab_entry_addr(const struct htp_slab_addr_entry * e, uint64_t stride) {
    assert(e != NULL);
    assert(htp_slab_entry_valid(e));
    return e->base + (uint64_t) e->local * stride;
}

static inline void htp_slab_entry_set(struct htp_slab_addr_entry * e, uint64_t base,
                                      uint32_t local, bool valid) {
    assert(e != NULL);
    e->base  = base;
    e->local = local;
    e->flags = valid ? HTP_SLAB_ENTRY_VALID : 0;
}

static inline void htp_slab_entry_clear(struct htp_slab_addr_entry * e) {
    assert(e != NULL);
    htp_slab_entry_set(e, 0, 0, false);
}

#endif // HTP_SLAB_TABLE_H
