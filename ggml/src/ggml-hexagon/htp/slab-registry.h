// K=1 per-slot persistent slab registry (test-only, task-34/29).
#ifndef HTP_SLAB_REGISTRY_H
#define HTP_SLAB_REGISTRY_H

#include <stdint.h>
#include "htp-ctx.h"
#include "htp-slab-table.h"

int htp_registry_create(struct htp_context * ctx, uint32_t max_entries, uint64_t epoch, uint32_t * out_id);
int htp_registry_register(struct htp_context * ctx, uint32_t id, int32_t family, int32_t slot,
                          int32_t fd, uint64_t size, uint32_t flags, uint64_t * out_base);
int htp_registry_unregister(struct htp_context * ctx, uint32_t id, int32_t family, int32_t slot);
int htp_registry_destroy(struct htp_context * ctx, uint32_t id);
// B2: in-flight guard around registry-backed op execution.
int htp_registry_begin_op(struct htp_context * ctx, uint32_t id, uint32_t * out_epoch);
int htp_registry_end_op(struct htp_context * ctx, uint32_t id);
int htp_registry_lookup(struct htp_context * ctx, uint32_t id, int32_t family, int32_t slot, uint64_t * out_base);
// Fill an op-local slab table (slot 0..n_slots-1, local=0) from registry entries.
int htp_registry_fill_table(struct htp_context * ctx, uint32_t id, int32_t family, uint32_t n_slots,
                            struct htp_slab_addr_entry * table);

#endif
