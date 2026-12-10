#pragma once

// Page planning for the Qwen4 PLE MADV_WILLNEED prefetch.
//
// This helper is deliberately syscall-free so the host unit test can exercise
// the exact page/span math used by qwen4exp.cpp.  It never reads or writes the
// table; the caller turns the returned spans into madvise(MADV_WILLNEED).

#include <algorithm>
#include <cstddef>
#include <cstdint>

struct q4_ple_prefetch_span {
    uintptr_t begin;
    size_t    bytes;
};

struct q4_ple_prefetch_plan {
    size_t n_pages;
    size_t n_spans;
};

// Map the selected rows onto page-aligned spans.
//   base        start address of the table mapping
//   table_bytes size of the table mapping
//   row_bytes   bytes actually gathered per row
//   row_stride  ggml nb[1] (may include padding)
//   rows        selected row indices
//   page        sysconf(_SC_PAGESIZE)
// Out-of-range/negative rows are ignored.  pages/spans are truncated at the
// supplied capacities.  Adjacent pages are merged into one span.
inline q4_ple_prefetch_plan q4_ple_prefetch_compute(
        uintptr_t base, size_t table_bytes, size_t row_bytes, size_t row_stride,
        const int32_t * rows, size_t n_rows, size_t page,
        uintptr_t * pages, size_t max_pages,
        q4_ple_prefetch_span * spans, size_t max_spans) {
    q4_ple_prefetch_plan plan{0, 0};
    if (page == 0 || row_bytes == 0 || row_stride == 0 || table_bytes == 0 ||
        rows == nullptr || pages == nullptr || spans == nullptr) {
        return plan;
    }

    const uintptr_t end = base + table_bytes;
    size_t n_pages = 0;

    for (size_t i = 0; i < n_rows; ++i) {
        const int32_t row = rows[i];
        if (row < 0) {
            continue;
        }
        const uintptr_t off = base + (uintptr_t) row * row_stride;
        if (off < base || off > end || row_bytes > end - off) {
            continue;
        }
        for (uintptr_t p = off - off % (uintptr_t) page;
             p < off + row_bytes && n_pages < max_pages;
             p += (uintptr_t) page) {
            pages[n_pages++] = p;
        }
    }
    if (n_pages == 0) {
        return plan;
    }

    std::sort(pages, pages + n_pages);
    n_pages = (size_t) (std::unique(pages, pages + n_pages) - pages);

    size_t n_spans = 0;
    for (size_t i = 0; i < n_pages; ) {
        size_t j = i + 1;
        while (j < n_pages && pages[j] == pages[j - 1] + (uintptr_t) page) {
            ++j;
        }
        if (n_spans < max_spans) {
            spans[n_spans].begin = pages[i];
            spans[n_spans].bytes = (j - i) * page;
            ++n_spans;
        }
        i = j;
    }

    plan.n_pages = n_pages;
    plan.n_spans = n_spans;
    return plan;
}
