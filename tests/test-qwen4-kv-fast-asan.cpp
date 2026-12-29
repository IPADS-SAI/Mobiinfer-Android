#include "../src/llama-qwen4-kv-streamer.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t kTokens = 256;
constexpr uint32_t kBlock  = 64;
constexpr uint32_t kKRow   = 16;
constexpr uint32_t kVRow   = 24;
constexpr uint32_t kIRow   = 8;

int g_failures = 0;

void check(bool condition, const char * expression, int line) {
    if (!condition) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expression);
        ++g_failures;
    }
}

#define CHECK(condition) check((condition), #condition, __LINE__)

std::vector<uint8_t> make_rows(uint32_t tokens, size_t row_bytes, uint8_t salt) {
    std::vector<uint8_t> rows(static_cast<size_t>(tokens) * row_bytes);
    for (uint32_t token = 0; token < tokens; ++token) {
        for (size_t byte = 0; byte < row_bytes; ++byte) {
            rows[static_cast<size_t>(token) * row_bytes + byte] =
                static_cast<uint8_t>(salt + token * 13u + byte * 7u);
        }
    }
    return rows;
}

void check_rows(
        const uint8_t * actual,
        const std::vector<uint8_t> & expected,
        uint32_t expected_start,
        uint32_t count,
        size_t row_bytes) {
    CHECK(actual != nullptr);
    if (actual == nullptr) {
        return;
    }
    for (uint32_t row = 0; row < count; ++row) {
        const size_t offset = static_cast<size_t>(expected_start + row) * row_bytes;
        CHECK(std::memcmp(actual + static_cast<size_t>(row) * row_bytes,
                          expected.data() + offset, row_bytes) == 0);
    }
}

} // namespace

int main() {
    const std::string backing = "/tmp/mobi-qwen4-fast-" + std::to_string(static_cast<long long>(getpid())) + ".bin";

    llama_qwen4_kv_streamer::config cfg;
    cfg.n_fa_layers        = 2;
    cfg.n_ctx_max          = kTokens;
    cfg.k_row_bytes        = kKRow;
    cfg.v_row_bytes        = kVRow;
    cfg.idx_row_bytes      = kIRow;
    cfg.n_slots            = 2;
    cfg.staging_cap_tokens = kBlock;
    cfg.backing_path       = backing;
    cfg.n_io_threads       = 1;
    cfg.o_direct           = 0;
    cfg.interleave_kv      = 0;
    cfg.block_tokens       = kBlock;
    cfg.qsa_block_cache_bytes = 2u * kBlock * (kKRow + kVRow + kIRow);
    cfg.unlink_on_close    = true;

    const std::vector<uint8_t> k_rows = make_rows(kTokens, kKRow, 3);
    const std::vector<uint8_t> v_rows = make_rows(kTokens, kVRow, 91);
    const std::vector<uint8_t> i_rows = make_rows(kTokens, kIRow, 173);

    {
        llama_qwen4_kv_streamer streamer(cfg);
        const size_t initial_staging = streamer.staging_ram_bytes();
        CHECK(streamer.staging_capacity_tokens() == kBlock);
        CHECK(streamer.full_resident_ram_bytes() > initial_staging);
        CHECK(streamer.saved_ram_bytes() > 0);

        streamer.write_tokens(0, 0, kTokens, k_rows.data(), v_rows.data(), i_rows.data());
        for (uint32_t boundary : { 64u, 128u, 256u }) {
            streamer.ensure_staging_capacity(boundary);
            CHECK(streamer.staging_capacity_tokens() >= boundary);
            streamer.prefetch_layer_async(0, boundary);
            const auto view = streamer.acquire_layer(0, boundary);
            CHECK(view.n_tokens == boundary);
            check_rows(view.k_data, k_rows, 0, boundary, kKRow);
            check_rows(view.v_data, v_rows, 0, boundary, kVRow);
            check_rows(view.idx_data, i_rows, 0, boundary, kIRow);
        }

        streamer.set_qsa_cache_bytes(2u * kBlock * (kKRow + kVRow + kIRow));
        const uint32_t selected_blocks[] = { 3u, 0u, 1u, 1u };
        const auto first = streamer.gather_qsa_blocks(0, selected_blocks, 4, kBlock, 250, 6);
        CHECK(first.n_tokens == 198);
        check_rows(first.k_data, k_rows, 0, 128, kKRow);
        check_rows(first.k_data + static_cast<size_t>(128) * kKRow, k_rows, 192, 64, kKRow);
        check_rows(first.k_data + static_cast<size_t>(192) * kKRow, k_rows, 250, 6, kKRow);
        const auto stats_after_first = streamer.get_stats();

        const auto second = streamer.gather_qsa_blocks(0, selected_blocks, 4, kBlock, 250, 6);
        CHECK(second.n_tokens == first.n_tokens);
        const auto stats_after_second = streamer.get_stats();
        CHECK(stats_after_second.qsa_cache_hits > stats_after_first.qsa_cache_hits);

        const size_t one_block_bytes = static_cast<size_t>(kBlock) * (kKRow + kVRow + kIRow);
        streamer.set_qsa_cache_bytes(one_block_bytes);
        streamer.gather_qsa_blocks(0, selected_blocks, 3, kBlock, 0, 0);
        const auto stats_after_eviction = streamer.get_stats();
        CHECK(streamer.qsa_cache_bytes() <= one_block_bytes);
        CHECK(stats_after_eviction.qsa_cache_evictions > 0);

        const std::vector<uint8_t> k_replacement = make_rows(kBlock, kKRow, 211);
        const std::vector<uint8_t> v_replacement = make_rows(kBlock, kVRow, 19);
        const std::vector<uint8_t> i_replacement = make_rows(kBlock, kIRow, 137);
        streamer.write_tokens(0, kBlock, kBlock,
                              k_replacement.data(), v_replacement.data(), i_replacement.data());
        streamer.invalidate_tokens(0, kBlock, kBlock);
        const uint32_t block_one[] = { 1u };
        const auto replaced = streamer.gather_qsa_blocks(0, block_one, 1, kBlock, 0, 0);
        CHECK(replaced.n_tokens == kBlock);
        check_rows(replaced.k_data, k_replacement, 0, kBlock, kKRow);
        check_rows(replaced.v_data, v_replacement, 0, kBlock, kVRow);

        streamer.reset_backing_storage();
        CHECK(streamer.qsa_cache_bytes() == 0);
    }

    CHECK(access(backing.c_str(), F_OK) != 0);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
