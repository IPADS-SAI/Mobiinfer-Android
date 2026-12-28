#ifndef HTP_MOE_DOWN_H
#define HTP_MOE_DOWN_H

#include <stdbool.h>
#include <stdint.h>

// Shared by the host planner, the HMX scatter and the HVX weighted sum.
// This specialization keeps a full 8-way routed tensor in its existing
// allocation, using only the first half of each F32 row.
#define HTP_MOE_DOWN_K      512
#define HTP_MOE_DOWN_WIDTH  2048
#define HTP_MOE_DOWN_ROUTES 8

static inline bool htp_moe_down_shape(int64_t width, int64_t routes, int64_t tokens) {
    return width == HTP_MOE_DOWN_WIDTH && routes == HTP_MOE_DOWN_ROUTES && tokens >= 512 && tokens <= 4096;
}

#endif
