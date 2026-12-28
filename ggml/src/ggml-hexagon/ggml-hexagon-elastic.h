#ifndef GGML_HEXAGON_ELASTIC_H
#define GGML_HEXAGON_ELASTIC_H

// Elastic-window experiment (exp/elastic-window-20261116) host-side hooks that
// have to be visible outside ggml-hexagon.cpp.
//
// Background: main removed `ggml_hexagon_tensor_extra`; `tensor->extra` is now
// an integer bitmask of HTP_TENSOR_* flags (see htp-common.h). The experiment
// stored its M1/M2 slab binding (peer tensor + logical slot layout, or an
// N-slab group, or a K=1 registry slot) in that struct. We keep the same
// semantics in a mutex-protected side table keyed by tensor pointer instead of
// re-adding a per-tensor allocation.
//
// Only test-only backend procs and the graph-compute slab promotion touch this
// table; the default (non-slab) path never looks at it.

#include <cstdint>
#include <vector>

struct ggml_tensor;
struct ggml_backend_buffer;

// One tensor's slab binding. `group` is the M1-N (A arm) form: N slabs in
// logical-slot order, `group[0]` being the anchor tensor itself. `peer` is the
// simpler single-peer M1 form. `registry_*` is the task-34 K=1 form.
struct ggml_hexagon_slab_meta {
    ggml_tensor * peer = nullptr;

    uint32_t n_local0 = 0;  // logical slots [0, n_local0) come from the anchor tensor
    uint32_t n_slots  = 0;  // total logical slot capacity (anchor + peers)

    std::vector<ggml_tensor *> group;

    ggml_tensor * chunk_routes = nullptr;
    uint32_t registry_id     = 0;
    uint32_t registry_family = 0;
    uint32_t registry_slots  = 0;

    // 绑定时的 buffer 指针（side table 的防呆：张量地址被复用后，buffer 变过就
    // 不再把旧绑定当作有效 slab）。
    const void * bind_buffer = nullptr;

    // 绑定涉及的全部 buffer（anchor + 每个 peer/group）。缓冲释放时按这些指针
    // 清理 side table，避免悬空的 peer/group 张量地址。
    std::vector<const void *> member_buffers;
};

// Copy `t`'s slab binding into `out`. Returns false when `t` has no binding, or
// when the entry is stale (the anchor tensor's buffer no longer matches the
// buffer recorded at bind time); a stale entry is erased.
bool ggml_hexagon_slab_meta_get(const ggml_tensor * t, ggml_hexagon_slab_meta * out);

// Drop every slab binding that references `buffer` (anchor, or any peer/group
// buffer recorded at bind time). Called from the backend buffer free path before
// the buffer context is destroyed, so a later tensor allocated at a recycled
// address cannot inherit a dead binding. Allocation-free.
void ggml_hexagon_slab_meta_purge_buffer(ggml_backend_buffer * buffer);

// M2 slab-NX fusion switch (test-only proc `ggml_backend_nx_fuse_enable`).
// Scope: every MUL_MAT_ID_NX fusion (dense MUL_MAT_ID NX and slab SLAB_NX); the
// function name is kept for the original slab-side call sites.
bool ggml_hexagon_slab_nx_fuse_enabled();
void ggml_hexagon_slab_note_nx_fusion(bool slab);

// Fail-closed gate shared by extended_prepare / extended_unmap / fixedva_unmap:
// refuses DSP mapping mutations when the session is already fatal or its
// command queue has unacknowledged batches (rsp_seq < req_seq), preventing
// CDSP hangs and SMMU use-after-free while graph ops are in flight.
enum class ggml_hexagon_map_op_gate {
    allow,
    refuse_dsp_fatal,
    refuse_not_quiesced,
};

inline ggml_hexagon_map_op_gate ggml_hexagon_check_map_op_gate(
        bool dsp_fatal, uint64_t req_seq, uint64_t rsp_seq) {
    if (dsp_fatal) {
        return ggml_hexagon_map_op_gate::refuse_dsp_fatal;
    }
    if (rsp_seq < req_seq) {
        return ggml_hexagon_map_op_gate::refuse_not_quiesced;
    }
    return ggml_hexagon_map_op_gate::allow;
}

#endif // GGML_HEXAGON_ELASTIC_H
