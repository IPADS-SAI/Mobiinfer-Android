#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_hexagon_init(void);

GGML_BACKEND_API bool ggml_backend_is_hexagon(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_hexagon_reg(void);

// Adaptive DMA transfer pacing mode (0=off, 1=host vddrbw, 2=DSP-auto, 3=hybrid).
// Thread-safe runtime toggle for foreground/background lifecycle management.
GGML_BACKEND_API void ggml_hexagon_set_dma_pace_mode(int mode);
GGML_BACKEND_API int  ggml_hexagon_get_dma_pace_mode(void);

// Process-wide read-only ledger of Hexagon rpcmem blocks permanently
// quarantined (leaked rather than freed) because DSP unmap/close could not be
// confirmed. Lock-free atomic queries; remain 0 / false on normal teardown.
GGML_BACKEND_API uint64_t ggml_hexagon_get_quarantined_rpcmem_bytes(void);
GGML_BACKEND_API uint64_t ggml_hexagon_get_quarantined_rpcmem_count(void);
GGML_BACKEND_API bool     ggml_hexagon_has_unrecoverable_quarantine(void);

// Closes globally quiescent fatal Hexagon sessions (zero active backends,
// buffers, events, or borrows) without spawning replacement sessions so
// pending quarantined rpcmem blocks either free cleanly on confirmed DSP close
// or commit to the permanent quarantine ledger before the next model load.
GGML_BACKEND_API void     ggml_hexagon_retire_quiescent_fatal_sessions(void);

// Stage-2 DSP MoE slot-map op contract (GGML_OP_CUSTOM tagged via op_params[15]).
// When the Hexagon backend supports HTP_OP_MOE_MAP_SLOTS (single-HTP), it maps
// the custom op directly onto DSP; on HTP_STATUS_MOE_MISS it invokes on_miss()
// on CPU to populate slot_ids / update table_i16 and resumes at the next op.
#define GGML_HEXAGON_MOE_SLOT_MAP_MAGIC 0x4D534D32u /* "MSM2" */

typedef bool (*ggml_hexagon_moe_slot_map_miss_fn)(
        void *                     runtime_ctx,
        int32_t                    layer,
        const struct ggml_tensor * expert_ids,
        struct ggml_tensor *       slot_ids);

struct ggml_hexagon_moe_slot_map_desc {
    uint32_t                          magic;       // GGML_HEXAGON_MOE_SLOT_MAP_MAGIC
    int32_t                           layer;       // model layer index
    uint32_t                          n_slots;     // valid slot upper bound for table entries
    uint32_t                          reserved;    // 0
    void *                            runtime_ctx; // opaque llama_moe_slot_runtime *
    ggml_hexagon_moe_slot_map_miss_fn on_miss;     // CPU miss-handler callback
};

#ifdef  __cplusplus
}
#endif
