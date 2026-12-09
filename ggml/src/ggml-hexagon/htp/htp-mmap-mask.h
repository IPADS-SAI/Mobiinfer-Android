// DSP 侧 mmap 复用位图的小工具（host 测试与 htp/main.c 共用）。
//
// 位宽随 HTP_MAX_MMAPS 扩容：512 项 => 8 个 64 位字；1024 项 => 16 个字；
// 4096 项 => 64 个字（40 层 K=1 实验；mask/表都只是软件上限）。
// 默认与 htp-ctx.h 的 HTP_MAX_MMAPS 默认值（512）一致；做 1024/4096 实验构建时
// 只需 -DHTP_MAX_MMAPS=1024（见 htp/CMakeLists.txt 的 GGML_HTP_MAX_MMAPS
// 环境变量），本头会按 HTP_MAX_MMAPS 自动推导字数；也可显式
// -DHTP_MMAP_MASK_WORDS=16 覆盖。所有 set/test/clear 都带边界断言。
// host 侧 tests/test-htp-mmap-mask.cpp 覆盖首字/首字尾/第二字/末位与全 1。
#ifndef HTP_MMAP_MASK_H
#define HTP_MMAP_MASK_H

#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if !defined(HTP_MMAP_MASK_WORDS)
#if defined(HTP_MAX_MMAPS)
#define HTP_MMAP_MASK_WORDS (((HTP_MAX_MMAPS) + 63) / 64)
#else
#define HTP_MMAP_MASK_WORDS 8
#endif
#endif

#define HTP_MMAP_MASK_BITS  (HTP_MMAP_MASK_WORDS * 64)

#if defined(__cplusplus)
static_assert(HTP_MMAP_MASK_WORDS > 0, "mask must have at least one word");
#else
_Static_assert(HTP_MMAP_MASK_WORDS > 0, "mask must have at least one word");
#endif

static inline void htp_mmap_mask_clear(uint64_t mask[HTP_MMAP_MASK_WORDS]) {
    assert(mask != NULL);
    for (uint32_t w = 0; w < HTP_MMAP_MASK_WORDS; ++w) mask[w] = 0;
}

static inline void htp_mmap_mask_set(uint64_t mask[HTP_MMAP_MASK_WORDS], uint32_t i) {
    assert(mask != NULL);
    assert(i < HTP_MMAP_MASK_BITS);
    mask[i >> 6] |= ((uint64_t) 1 << (i & 63));
}

static inline bool htp_mmap_mask_test(const uint64_t mask[HTP_MMAP_MASK_WORDS], uint32_t i) {
    assert(i < HTP_MMAP_MASK_BITS);
    return ((mask[i >> 6] >> (i & 63)) & (uint64_t) 1) != 0;
}

#endif // HTP_MMAP_MASK_H
