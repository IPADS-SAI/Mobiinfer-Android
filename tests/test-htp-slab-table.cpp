// Host contract test for the DSP indirect slab address table.
// 不是 HTP 运行测试；只锁住 entry/addr 语义，避免 kernel 接入时把 base/local
// 与全局 slot 混用。
#include "../ggml/src/ggml-hexagon/htp/htp-slab-table.h"
#include <cstdio>
#include <vector>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

int main() {
    CHECK(HTP_SLAB_TABLE_MAX >= 256);
    const uint64_t stride = 64;
    const uint64_t b0 = 0x100000, b1 = 0x200000;
    std::vector<htp_slab_addr_entry> t(8);
    for (uint32_t i = 0; i < 4; ++i) htp_slab_entry_set(&t[i], b0, i, true);
    for (uint32_t i = 0; i < 4; ++i) htp_slab_entry_set(&t[4 + i], b1, i, true);

    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(htp_slab_entry_addr(&t[i], stride) == b0 + i * stride);
        CHECK(htp_slab_entry_addr(&t[4 + i], stride) == b1 + i * stride);
    }

    // release slab1：只清 [4,8)，slab0 地址/内容不变。
    for (uint32_t i = 4; i < 8; ++i) htp_slab_entry_clear(&t[i]);
    for (uint32_t i = 0; i < 4; ++i) CHECK(htp_slab_entry_addr(&t[i], stride) == b0 + i * stride);
    for (uint32_t i = 4; i < 8; ++i) CHECK(!htp_slab_entry_valid(&t[i]));

    // grow：新 base 只替换 slab1，slab0 仍不变。
    for (uint32_t i = 0; i < 4; ++i) htp_slab_entry_set(&t[4 + i], 0x300000, i, true);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(htp_slab_entry_addr(&t[i], stride) == b0 + i * stride);
        CHECK(htp_slab_entry_addr(&t[4 + i], stride) == 0x300000 + i * stride);
    }

    // 300 轮 release/grow，slab0 稳定。
    for (int r = 0; r < 300; ++r) {
        for (uint32_t i = 4; i < 8; ++i) htp_slab_entry_clear(&t[i]);
        for (uint32_t i = 0; i < 4; ++i) htp_slab_entry_set(&t[4 + i], 0x300000 + (uint64_t) r, i, true);
        for (uint32_t i = 0; i < 4; ++i) CHECK(htp_slab_entry_addr(&t[i], stride) == b0 + i * stride);
    }
    std::fprintf(stderr, "HTP-SLAB-TABLE %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
