#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

class llama_kv_cache_context;
struct llama_hparams;
struct llama_ubatch;

// Compute once after KV apply so admission and the PLE gather see identical
// rows, including history across microbatches, media and tree verification.
std::vector<int32_t> llama_qwen4_ple_indices(const llama_hparams & hp, const llama_ubatch * ubatch,
        const llama_kv_cache_context * mctx, std::vector<int32_t> & prev);

// Charge a page once per turn. This estimates requested working set,
// not RSS. File-backed rows remain reclaimable by the OS.
struct llama_engram_resource {
    size_t charge = 0, steps = 0;
    bool in_prefill = false;
    size_t page = 0, stride = 0, width = 0, rows = 0, prefix = 0;
    std::vector<uint64_t> touched;
    // Only pages first seen by this ubatch. Repricing before a second graph
    // allocation must not double-charge them or forget the original additions.
    std::vector<size_t> pending_pages;
    std::vector<int32_t> prev, indices;

    void init(const ggml_tensor * table) {
#if defined(__linux__)
        const long ps = sysconf(_SC_PAGESIZE);
        if (!table || !table->data || !table->buffer || !ggml_backend_buffer_is_host(table->buffer) ||
            ps <= 0 || table->ne[1] <= 0 ||
            (table->type != GGML_TYPE_F32 && !ggml_get_type_traits(table->type)->to_float)) {
            throw std::runtime_error("unified window requires a readable Engram table");
        }
        page = size_t(ps);
        stride = table->nb[1];
        width = ggml_row_size(table->type, table->ne[0]);
        rows = table->ne[1];
        prefix = uintptr_t(table->data) % page;
        const size_t pages = (prefix + ggml_nbytes(table) + page - 1) / page;
        touched.resize((pages + 63) / 64);
#else
        (void) table;
        throw std::runtime_error("unified window requires Linux or Android");
#endif
    }

    void begin_turn() {
        in_prefill = false;
        start();
    }

    void start() {
        std::fill(touched.begin(), touched.end(), 0);
        pending_pages.clear();
        charge = steps = 0;
    }

    void finish_admission(bool accepted) {
        if (!accepted) {
            for (const size_t p : pending_pages) {
                touched[p / 64] &= ~(uint64_t(1) << (p % 64));
                charge -= page;
            }
            indices.clear();
        }
        pending_pages.clear();
    }

    void record(const std::vector<int32_t> & idx) {
        for (int32_t row : idx) {
            if (row < 0 || size_t(row) >= rows) continue;
            const size_t start = prefix + size_t(row) * stride;
            for (size_t p = start / page; p <= (start + width - 1) / page; ++p) {
                auto & word = touched[p / 64];
                const uint64_t mask = uint64_t(1) << (p % 64);
                if (!(word & mask)) {
                    pending_pages.push_back(p);
                    charge += page;
                    word |= mask;
                }
            }
        }
    }
};
