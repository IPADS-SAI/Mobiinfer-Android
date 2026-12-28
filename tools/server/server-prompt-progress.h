#pragma once

#include <cstdint>

// Translate cumulative rows for one decode call into the prompt's coordinates.
// The normal slot update owns the end of the batch.
struct server_prompt_progress {
    int32_t before;
    int32_t batch_size;
    int64_t last_update_us;

    int32_t intermediate(int32_t processed, int64_t now_us) {
        if (processed <= 0 || processed >= batch_size || now_us - last_update_us < 250000) {
            return -1;
        }
        last_update_us = now_us;
        return before + processed;
    }
};
