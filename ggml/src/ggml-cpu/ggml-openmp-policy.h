#pragma once

#include <ctype.h>
#include <stdbool.h>
#include <stdint.h>

// These helpers are also used by the Android embedded server, which runs
// ggml graphs without attaching a threadpool to the llama context.
static inline bool ggml_openmp_wait_is_passive(const char * value) {
    if (!value) {
        return false;
    }
    while (isspace((unsigned char) *value)) {
        ++value;
    }
    for (const char * p = "passive"; *p; ++p) {
        if (tolower((unsigned char) *value++) != *p) {
            return false;
        }
    }
    while (isspace((unsigned char) *value)) {
        ++value;
    }
    return *value == 0;
}

static inline int ggml_openmp_poll_to_blocktime_ms(uint32_t poll) {
    if (poll == 0) {
        return 0;
    }
    if (poll >= 100) {
        return 40;
    }
    const int ms = (int) ((poll * 2u + 2u) / 5u);
    return ms > 0 ? ms : 1;
}
