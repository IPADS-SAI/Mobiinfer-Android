#ifndef HTP_MOE_SLOT_MAP_H
#define HTP_MOE_SLOT_MAP_H

// Pure-C DSP-side MoE expert-id -> resident-slot-id translation contract.
//
// Stage-1 (active now, zero main.c / wire-ABI change):
//   All-resident layers use HTP_OP_GET_ROWS (I32 -> I32 scalar fast-path in
//   get-rows-ops.c) over a per-layer [1, n_expert] I32 slot table on HTP0,
//   eliminating the CPU map_custom split completely.
//
// Stage-2 (HTP_OP_MOE_MAP_SLOTS + HTP_STATUS_MOE_MISS bailout/resume):
//   Partial-resident layers (e.g. W=168 < 256) keep a compact int16_t
//   expert_to_slot[n_expert] table (512 B/layer, 20 KiB across 40 layers) in
//   HTP shared memory. On the DSP, htp_moe_map_slots_i16() translates
//   expert_ids -> slot_ids in a single scalar pass:
//     - All hits  -> HTP_MOE_MAP_OK   (stay on HTP0, 0 CPU splits / FastRPC)
//     - Any miss  -> HTP_MOE_MAP_MISS (bail out before MUL_MAT_ID so host loads
//                                      the missed expert(s) and resumes)
//     - Bad index -> HTP_MOE_MAP_OOB  (hard error -> HTP_STATUS_INVAL_PARAMS)

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define HTP_MOE_SLOT_MISS ((int16_t) -1)

enum htp_moe_map_status {
    HTP_MOE_MAP_OK   = 0,
    HTP_MOE_MAP_MISS = 1,
    HTP_MOE_MAP_OOB  = 2,
};

struct htp_moe_slot_map_result {
    uint32_t status;            // enum htp_moe_map_status
    uint32_t n_misses;          // total entries that resolved to HTP_MOE_SLOT_MISS
    uint32_t first_miss_pos;    // linear index of first miss (or bad expert id on OOB)
    int32_t  first_miss_expert; // expert id at first_miss_pos
};

// Translate `n_ids` expert IDs into physical decode-window slot IDs using a
// compact int16_t resident table (`table[e] == -1` denotes not resident).
// Writes every hit entry to `slot_ids[i]` and writes `-1` for missed entries.
static inline enum htp_moe_map_status htp_moe_map_slots_i16(
        const int16_t * table,
        uint32_t        n_expert,
        const int32_t * expert_ids,
        int32_t       * slot_ids,
        uint32_t        n_ids,
        uint32_t        n_slots,
        struct htp_moe_slot_map_result * out) {
    struct htp_moe_slot_map_result res;
    res.status            = HTP_MOE_MAP_OK;
    res.n_misses          = 0;
    res.first_miss_pos    = 0;
    res.first_miss_expert = -1;

    if (!table || !expert_ids || !slot_ids || n_expert == 0 || n_slots == 0) {
        res.status = HTP_MOE_MAP_OOB;
        if (out) *out = res;
        return HTP_MOE_MAP_OOB;
    }

    for (uint32_t i = 0; i < n_ids; ++i) {
        const int32_t e = expert_ids[i];
        if ((uint32_t) e >= n_expert) {
            res.status            = HTP_MOE_MAP_OOB;
            res.first_miss_pos    = i;
            res.first_miss_expert = e;
            if (out) *out = res;
            return HTP_MOE_MAP_OOB;
        }
        const int32_t s = (int32_t) table[(uint32_t) e];
        if (s < 0) {
            if (res.n_misses == 0) {
                res.status            = HTP_MOE_MAP_MISS;
                res.first_miss_pos    = i;
                res.first_miss_expert = e;
            }
            res.n_misses++;
            slot_ids[i] = -1;
        } else if ((uint32_t) s >= n_slots) {
            res.status            = HTP_MOE_MAP_OOB;
            res.first_miss_pos    = i;
            res.first_miss_expert = e;
            if (out) *out = res;
            return HTP_MOE_MAP_OOB;
        } else {
            slot_ids[i] = s;
        }
    }

    if (out) *out = res;
    return (enum htp_moe_map_status) res.status;
}

// Scalar I32 table lookup matching HTP_OP_GET_ROWS (ne00==1, I32->I32) for
// all-resident MoE layers where every expert 0..n_expert-1 has a valid slot.
static inline enum htp_moe_map_status htp_moe_map_slots_i32_all_resident(
        const int32_t * table,
        uint32_t        n_expert,
        const int32_t * expert_ids,
        int32_t       * slot_ids,
        uint32_t        n_ids) {
    if (!table || !expert_ids || !slot_ids || n_expert == 0) {
        return HTP_MOE_MAP_OOB;
    }
    for (uint32_t i = 0; i < n_ids; ++i) {
        const uint32_t e = (uint32_t) expert_ids[i];
        if (e >= n_expert) {
            return HTP_MOE_MAP_OOB;
        }
        slot_ids[i] = table[e];
    }
    return HTP_MOE_MAP_OK;
}

#endif // HTP_MOE_SLOT_MAP_H
