// Host-only unit test for the multi-word DSP mmap reuse bitmap helpers.
//
// 位图随 HTP_MAX_MMAPS 扩容：默认 512 项 => HTP_MMAP_MASK_WORDS=8；1024 实验
// 构建在编译期加 -DHTP_MMAP_MASK_WORDS=16（或 -DHTP_MAX_MMAPS=1024）后同一测试
// 仍然成立。这里不写死 512，而是按 HTP_MMAP_MASK_BITS 遍历首字/字边界/末位，
// 并断言默认构建至少覆盖 512（防止从 8 字意外回退到 2 字）。
#include "../ggml/src/ggml-hexagon/htp/htp-mmap-mask.h"
#include <cstdio>
#include <cstdint>

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++failures; } } while (0)

int main() {
    fprintf(stderr, "test-htp-mmap-mask: words=%u bits=%u\n",
            (unsigned) HTP_MMAP_MASK_WORDS, (unsigned) HTP_MMAP_MASK_BITS);
    CHECK(HTP_MMAP_MASK_WORDS >= 8);            // 默认构建必须覆盖 512 项
    CHECK(HTP_MMAP_MASK_BITS >= 512);
    CHECK(HTP_MMAP_MASK_BITS >= HTP_MMAP_MASK_WORDS * 64);

    uint64_t mask[HTP_MMAP_MASK_WORDS];
    htp_mmap_mask_clear(mask);
    for (uint32_t w = 0; w < HTP_MMAP_MASK_WORDS; ++w) CHECK(mask[w] == 0);

    // 关键边界：首字首位、首字末位、第二字首位、末字末位、中间某个字边界。
    const uint32_t edges[] = { 0, 63, 64, 127, HTP_MMAP_MASK_BITS / 2, HTP_MMAP_MASK_BITS - 1 };
    const uint32_t n_edges = (uint32_t) (sizeof(edges) / sizeof(edges[0]));
    for (uint32_t k = 0; k < n_edges; ++k) htp_mmap_mask_set(mask, edges[k]);
    for (uint32_t i = 0; i < HTP_MMAP_MASK_BITS; ++i) {
        bool want = false;
        for (uint32_t k = 0; k < n_edges; ++k) want = want || (i == edges[k]);
        CHECK(htp_mmap_mask_test(mask, i) == want);
    }

    // 每个字单独置位后，该字全 1、其余为 0；clear 必须全部归零。
    for (uint32_t w = 0; w < HTP_MMAP_MASK_WORDS; ++w) {
        htp_mmap_mask_clear(mask);
        for (uint32_t b = 0; b < 64; ++b) htp_mmap_mask_set(mask, w * 64 + b);
        for (uint32_t x = 0; x < HTP_MMAP_MASK_WORDS; ++x) {
            CHECK(mask[x] == (x == w ? ~(uint64_t) 0 : 0));
        }
    }

    // 全位图置位：每个字都必须为 ~0（覆盖到最后一个字的高位）。
    uint64_t all[HTP_MMAP_MASK_WORDS];
    htp_mmap_mask_clear(all);
    for (uint32_t i = 0; i < HTP_MMAP_MASK_BITS; ++i) htp_mmap_mask_set(all, i);
    for (uint32_t w = 0; w < HTP_MMAP_MASK_WORDS; ++w) CHECK(all[w] == ~(uint64_t) 0);

    if (failures) { fprintf(stderr, "test-htp-mmap-mask: %d failure(s)\n", failures); return 1; }
    fprintf(stderr, "test-htp-mmap-mask: OK (%u-bit)\n", (unsigned) HTP_MMAP_MASK_BITS);
    return 0;
}
