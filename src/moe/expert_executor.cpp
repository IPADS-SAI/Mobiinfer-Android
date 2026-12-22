#include "expert_executor.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "llama-moe-slot-manager.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace mobi_moe {
namespace {

bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t * out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

bool ranges_overlap(const void * a, uint64_t a_bytes, const void * b, uint64_t b_bytes) {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) {
        return false;
    }
    const auto pa = reinterpret_cast<uintptr_t>(a);
    const auto pb = reinterpret_cast<uintptr_t>(b);
    if (pa <= pb) {
        return pb - pa < a_bytes;
    }
    return pa - pb < b_bytes;
}

std::string sv_to_string(const char * data, uint32_t len) {
    if (!data || len == 0) return {};
    return std::string(data, len);
}

struct slot_pin_guard {
    llama_moe::slot_manager & mgr;
    std::mutex & mtx;
    std::vector<int32_t> pinned;

    slot_pin_guard(llama_moe::slot_manager & m, std::mutex & mu) : mgr(m), mtx(mu) {}
    ~slot_pin_guard() { release_all(); }

    void pin(int32_t logical_id) {
        mgr.pin(logical_id);
        pinned.push_back(logical_id);
    }

    void release_all() {
        while (!pinned.empty()) {
            const int32_t id = pinned.back();
            pinned.pop_back();
            mgr.unpin(id);
        }
    }
};

struct ggml_ctx_guard {
    ggml_context * ctx = nullptr;
    ~ggml_ctx_guard() {
        if (ctx) ggml_free(ctx);
    }
};

struct ggml_backend_buf_guard {
    ggml_backend_buffer_t buf = nullptr;
    ~ggml_backend_buf_guard() {
        if (buf) ggml_backend_buffer_free(buf);
    }
};

using htp_alloc_only_fn   = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
using htp_pack_fn         = size_t (*)(void *, const void *, int, int64_t, int64_t);
using htp_mark_compact_fn = bool (*)(ggml_backend_buffer_type_t, ggml_tensor *);
using htp_unmark_compact_fn = void (*)(ggml_backend_buffer_type_t, ggml_tensor *);
using htp_slot_size_fn    = size_t (*)(const ggml_tensor *);
using htp_upload_fn       = bool (*)(ggml_tensor *, int32_t, const void *, size_t);

struct htp_moe_procs {
    ggml_backend_dev_t dev = nullptr;
    ggml_backend_buffer_type_t alloc_only_buft = nullptr;
    htp_pack_fn pack = nullptr;
    htp_pack_fn pack_compact = nullptr;
    htp_mark_compact_fn mark_compact = nullptr;
    htp_unmark_compact_fn unmark_compact = nullptr;
    htp_slot_size_fn slot_size = nullptr;
    htp_upload_fn upload = nullptr;

    bool complete(bool compact_q3k) const {
        if (!dev || !alloc_only_buft || !slot_size || !upload) {
            return false;
        }
        if (compact_q3k) {
            return pack_compact && mark_compact && unmark_compact;
        }
        return pack != nullptr;
    }
};

htp_moe_procs resolve_htp_moe_procs(const std::string & requested_name) {
    htp_moe_procs p;
    const std::string dev_name = requested_name.empty() ? "HTP0" : requested_name;
    p.dev = ggml_backend_dev_by_name(dev_name.c_str());
    if (!p.dev) {
        return p;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(p.dev);
    if (!reg) {
        p.dev = nullptr;
        return p;
    }
    auto alloc_only = reinterpret_cast<htp_alloc_only_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_buffer_type_alloc_only"));
    if (alloc_only) {
        p.alloc_only_buft = alloc_only(p.dev);
    }
    p.pack = reinterpret_cast<htp_pack_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_pack_moe_expert"));
    p.pack_compact = reinterpret_cast<htp_pack_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_pack_moe_expert_compact"));
    p.mark_compact = reinterpret_cast<htp_mark_compact_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_mark_moe_expert_compact"));
    p.unmark_compact = reinterpret_cast<htp_unmark_compact_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_unmark_moe_expert_compact"));
    p.slot_size = reinterpret_cast<htp_slot_size_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_moe_expert_slot_size"));
    p.upload = reinterpret_cast<htp_upload_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_upload_moe_expert"));
    return p;
}

} // namespace

struct expert_executor::layer_state {
    uint64_t handle = 0;
    uint64_t generation = 0;
    const expert_layer_desc * desc = nullptr;
    uint32_t capacity = 0; // C: resident slots
    bool full_resident_identity = false;
    executor_backend_kind active_backend = executor_backend_kind::CPU;
    bool use_htp = false;
    bool use_q3k_compact = false;
    htp_moe_procs htp;

    std::mutex slot_mutex;
    std::unique_ptr<llama_moe::slot_manager> slots;

    // Persistent main-repo ggml backend (CPU or Hexagon HTP) + weight arena.
    ggml_backend_t backend = nullptr;
    ggml_context * weight_ctx = nullptr;
    ggml_backend_buffer_t weight_buf = nullptr;
    ggml_tensor * slot_gate = nullptr; // [H, F, C]
    ggml_tensor * slot_up   = nullptr; // [H, F, C]
    ggml_tensor * slot_down = nullptr; // [F, H, C]
    size_t gate_slot_stride = 0;
    size_t up_slot_stride   = 0;
    size_t down_slot_stride = 0;
    uint64_t arena_bytes    = 0;

    // Reusable host staging buffers for raw -> HTP upload (serialized by exec_mutex).
    std::vector<uint8_t> stage_gate;
    std::vector<uint8_t> stage_up;
    std::vector<uint8_t> stage_down;

    // Serializes execution per layer handle (no re-entrant arena mutation).
    std::mutex exec_mutex;

    ~layer_state() {
        if (use_htp && use_q3k_compact && htp.alloc_only_buft && htp.unmark_compact) {
            if (slot_gate) htp.unmark_compact(htp.alloc_only_buft, slot_gate);
            if (slot_up)   htp.unmark_compact(htp.alloc_only_buft, slot_up);
            if (slot_down) htp.unmark_compact(htp.alloc_only_buft, slot_down);
        }
        if (weight_buf) ggml_backend_buffer_free(weight_buf);
        if (weight_ctx) ggml_free(weight_ctx);
        if (backend) ggml_backend_free(backend);
    }
};

expert_executor::expert_executor(std::shared_ptr<expert_store> store, executor_options opts)
    : store_(std::move(store)), opts_(std::move(opts)) {
    if (opts_.max_tile_rows == 0) {
        opts_.max_tile_rows = 64;
    }
    if (opts_.n_threads <= 0) {
        opts_.n_threads = 1;
    }
}

expert_executor::~expert_executor() {
    std::lock_guard<std::mutex> lock(mutex_);
    layers_.clear();
}

sd_moe_status_t expert_executor::fail_locked(sd_moe_status_t st, const std::string & msg) {
    std::lock_guard<std::mutex> sl(stats_mutex_);
    stats_.last_status = st;
    stats_.last_error = msg;
    return st;
}

bool expert_executor::is_cancelled(uint64_t request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = cancelled_requests_.find(request_id);
    return it != cancelled_requests_.end() && it->second.load(std::memory_order_acquire);
}

void expert_executor::set_fault_hook(fault_hook_t hook) {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    fault_hook_ = std::move(hook);
}

executor_stats expert_executor::stats() const {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    return stats_;
}

void expert_executor::reset_stats() {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    stats_ = executor_stats{};
}

uint32_t expert_executor::effective_slots(uint64_t handle) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = layers_.find(handle);
    return it == layers_.end() ? 0u : it->second->capacity;
}

uint64_t expert_executor::reported_arena_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t total = 0;
    for (const auto & [_, st] : layers_) {
        total += st->arena_bytes;
    }
    return total;
}

executor_backend_kind expert_executor::active_backend_kind(uint64_t handle) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = layers_.find(handle);
    return it == layers_.end() ? executor_backend_kind::CPU : it->second->active_backend;
}

sd_moe_status_t expert_executor::prepare(const sd_moe_layer_v1 * spec, uint64_t * handle_out) {
    if (!spec || !handle_out) {
        return fail_locked(SD_MOE_BAD_ARG, "null spec or handle_out");
    }
    *handle_out = 0;

    if (spec->abi_version != SD_MOE_ABI_VERSION || spec->struct_bytes < sizeof(sd_moe_layer_v1)) {
        return fail_locked(SD_MOE_UNSUPPORTED, "incompatible sd_moe_layer_v1 ABI version or struct size");
    }
    if (spec->flags != 0) {
        return fail_locked(SD_MOE_UNSUPPORTED, "unsupported sd_moe_layer_v1 flags");
    }
    if (spec->layout != SD_MOE_LAYOUT_SEPARATE_GATE_UP_DOWN) {
        return fail_locked(SD_MOE_UNSUPPORTED, "v1 only supports separate gate/up/down layout");
    }
    if (spec->activation != SD_MOE_ACT_SWIGLU) {
        return fail_locked(SD_MOE_UNSUPPORTED, "v1 only supports SwiGLU activation");
    }
    if (spec->weight_apply != SD_MOE_WEIGHT_APPLY_AFTER_DOWN) {
        return fail_locked(SD_MOE_UNSUPPORTED, "v1 only supports weight application after down projection");
    }
    if (!store_) {
        return fail_locked(SD_MOE_BAD_PACK, "no expert_store configured");
    }
    if (spec->hidden == 0 || spec->intermediate == 0 || spec->num_experts == 0 ||
        spec->top_k == 0 || spec->top_k > spec->num_experts) {
        return fail_locked(SD_MOE_BAD_ARG, "invalid layer dimensions H/F/E/K");
    }

    const std::string layer_path = sv_to_string(spec->layer_path, spec->layer_path_len);
    const std::string down_name = sv_to_string(spec->down_tensor_name, spec->down_tensor_name_len);
    const std::string req_pack_id = sv_to_string(spec->pack_id, spec->pack_id_len);
    if (!req_pack_id.empty() && !store_->pack_id().empty() && req_pack_id != store_->pack_id()) {
        return fail_locked(SD_MOE_BAD_PACK, "pack_id mismatch: requested " + req_pack_id + " vs store " + store_->pack_id());
    }

    const expert_layer_desc * desc = store_->find_by_path(layer_path);
    if (!desc && !down_name.empty()) {
        desc = store_->find_by_down_tensor(down_name);
    }
    if (!desc) {
        return fail_locked(SD_MOE_BAD_PACK, "expert layer missing from store: " + layer_path);
    }

    if (desc->hidden != static_cast<int32_t>(spec->hidden) ||
        desc->intermediate != static_cast<int32_t>(spec->intermediate) ||
        desc->num_experts != static_cast<int32_t>(spec->num_experts) ||
        desc->top_k != static_cast<int32_t>(spec->top_k)) {
        return fail_locked(SD_MOE_BAD_PACK, "layer shape mismatch for " + layer_path);
    }

    const ggml_type req_gate = expert_store::abi_dtype_to_ggml(spec->gate_dtype);
    const ggml_type req_up   = expert_store::abi_dtype_to_ggml(spec->up_dtype);
    const ggml_type req_down = expert_store::abi_dtype_to_ggml(spec->down_dtype);
    if (req_gate == GGML_TYPE_COUNT || req_up == GGML_TYPE_COUNT || req_down == GGML_TYPE_COUNT) {
        return fail_locked(SD_MOE_UNSUPPORTED, "unsupported expert weight dtype");
    }
    if (desc->gate.type != req_gate || desc->up.type != req_up || desc->down.type != req_down) {
        return fail_locked(SD_MOE_BAD_PACK, "expert dtype mismatch for " + layer_path);
    }

    const bool is_tiled = store_->is_tiled_pack();
    const bool want_compact = (store_->pack_layout() == expert_pack_layout::HEXAGON_TILED_Q3K_COMPACT);

    // Resolve backend (never silently fall back when HTP is explicitly required).
    bool use_htp = false;
    htp_moe_procs htp;
    if (opts_.backend_kind == executor_backend_kind::HTP ||
        opts_.backend_kind == executor_backend_kind::AUTO) {
        htp = resolve_htp_moe_procs(opts_.backend_name);
        if (htp.complete(want_compact)) {
            use_htp = true;
        } else if (opts_.backend_kind == executor_backend_kind::HTP) {
            return fail_locked(SD_MOE_DEVICE_ERROR,
                "requested Hexagon HTP backend unavailable or missing MoE procs for " +
                (opts_.backend_name.empty() ? std::string("HTP0") : opts_.backend_name));
        }
    }
    if (is_tiled && !use_htp) {
        return fail_locked(SD_MOE_UNSUPPORTED,
            "tiled Hexagon expert pack requires active HTP backend, not CPU");
    }

    size_t est_gate_slot = desc->gate.bytes_per_expert;
    size_t est_up_slot   = desc->up.bytes_per_expert;
    size_t est_down_slot = desc->down.bytes_per_expert;
    if (use_htp && !is_tiled) {
        est_gate_slot = htp.pack(nullptr, nullptr, desc->gate.type, desc->hidden, desc->intermediate);
        est_up_slot   = htp.pack(nullptr, nullptr, desc->up.type,   desc->hidden, desc->intermediate);
        est_down_slot = htp.pack(nullptr, nullptr, desc->down.type, desc->intermediate, desc->hidden);
        if (est_gate_slot == 0 || est_up_slot == 0 || est_down_slot == 0) {
            if (opts_.backend_kind == executor_backend_kind::HTP) {
                return fail_locked(SD_MOE_UNSUPPORTED,
                    "layer dtypes/shapes unsupported by Hexagon HTP tiled MoE path for " + layer_path);
            }
            // AUTO mode may fall back to CPU before claiming the HTP arena.
            use_htp = false;
            est_gate_slot = desc->gate.bytes_per_expert;
            est_up_slot   = desc->up.bytes_per_expert;
            est_down_slot = desc->down.bytes_per_expert;
        }
    }

    const size_t bytes_per_slot = est_gate_slot + est_up_slot + est_down_slot;
    if (bytes_per_slot == 0) {
        return fail_locked(SD_MOE_BAD_PACK, "zero bytes_per_slot for " + layer_path);
    }

    uint32_t capacity = opts_.max_slots == 0 ? spec->num_experts : std::min(opts_.max_slots, spec->num_experts);
    if (opts_.memory_budget_bytes > 0) {
        const size_t max_by_budget = opts_.memory_budget_bytes / bytes_per_slot;
        if (max_by_budget == 0) {
            return fail_locked(SD_MOE_NO_MEMORY, "memory budget too small for a single expert slot");
        }
        capacity = std::min<uint32_t>(capacity, static_cast<uint32_t>(max_by_budget));
    }
    if (capacity == 0) {
        return fail_locked(SD_MOE_NO_MEMORY, "zero available expert slots");
    }
    if (opts_.strategy == batch_strategy::BATCH_CONTIGUOUS && capacity < spec->top_k) {
        return fail_locked(SD_MOE_NO_MEMORY, "BATCH_CONTIGUOUS requires capacity >= top_k");
    }

    auto st = std::make_unique<layer_state>();
    st->generation = spec->generation;
    st->desc = desc;
    st->capacity = capacity;
    st->full_resident_identity = (capacity == spec->num_experts) && desc->logical_to_file_pos.empty();
    st->use_htp = use_htp;
    st->use_q3k_compact = want_compact;
    st->active_backend = use_htp ? executor_backend_kind::HTP : executor_backend_kind::CPU;
    if (use_htp) {
        st->htp = htp;
        st->backend = ggml_backend_dev_init(htp.dev, nullptr);
        if (!st->backend) {
            return fail_locked(SD_MOE_DEVICE_ERROR, "failed to initialize Hexagon HTP backend");
        }
    } else {
        st->backend = ggml_backend_cpu_init();
        if (!st->backend) {
            return fail_locked(SD_MOE_DEVICE_ERROR, "failed to initialize main-repo ggml CPU backend");
        }
        ggml_backend_cpu_set_n_threads(st->backend, opts_.n_threads);
    }

    ggml_init_params params{};
    params.mem_size = ggml_tensor_overhead() * 4;
    params.mem_buffer = nullptr;
    params.no_alloc = true;
    st->weight_ctx = ggml_init(params);
    if (!st->weight_ctx) {
        return fail_locked(SD_MOE_NO_MEMORY, "failed to allocate layer weight ggml_context");
    }

    st->slot_gate = ggml_new_tensor_3d(st->weight_ctx, desc->gate.type, desc->hidden, desc->intermediate, capacity);
    st->slot_up   = ggml_new_tensor_3d(st->weight_ctx, desc->up.type,   desc->hidden, desc->intermediate, capacity);
    st->slot_down = ggml_new_tensor_3d(st->weight_ctx, desc->down.type, desc->intermediate, desc->hidden, capacity);

    if (use_htp) {
        if (want_compact) {
            if (!htp.mark_compact(htp.alloc_only_buft, st->slot_gate) ||
                !htp.mark_compact(htp.alloc_only_buft, st->slot_up) ||
                !htp.mark_compact(htp.alloc_only_buft, st->slot_down)) {
                return fail_locked(SD_MOE_BAD_PACK, "failed to mark Q3_K compact HTP expert tensors");
            }
        }
        st->weight_buf = ggml_backend_alloc_ctx_tensors_from_buft(st->weight_ctx, htp.alloc_only_buft);
        if (!st->weight_buf) {
            return fail_locked(SD_MOE_NO_MEMORY, "failed to allocate HTP alloc-only expert slot buffer");
        }
        st->gate_slot_stride = htp.slot_size(st->slot_gate);
        st->up_slot_stride   = htp.slot_size(st->slot_up);
        st->down_slot_stride = htp.slot_size(st->slot_down);
        if (st->gate_slot_stride == 0 || st->up_slot_stride == 0 || st->down_slot_stride == 0) {
            return fail_locked(SD_MOE_DEVICE_ERROR, "HTP returned zero expert slot size");
        }
        if (is_tiled && (st->gate_slot_stride != desc->gate.bytes_per_expert ||
                         st->up_slot_stride   != desc->up.bytes_per_expert ||
                         st->down_slot_stride != desc->down.bytes_per_expert)) {
            return fail_locked(SD_MOE_BAD_PACK, "prepacked tiled shard bytes disagree with HTP slot size");
        }
        if (!is_tiled) {
            st->stage_gate.resize(desc->gate.bytes_per_expert);
            st->stage_up.resize(desc->up.bytes_per_expert);
            st->stage_down.resize(desc->down.bytes_per_expert);
        }
    } else {
        st->weight_buf = ggml_backend_alloc_ctx_tensors(st->weight_ctx, st->backend);
        if (!st->weight_buf) {
            return fail_locked(SD_MOE_NO_MEMORY, "failed to allocate layer expert slot buffer");
        }
        st->gate_slot_stride = st->slot_gate->nb[2];
        st->up_slot_stride   = st->slot_up->nb[2];
        st->down_slot_stride = st->slot_down->nb[2];
        if (st->gate_slot_stride < desc->gate.bytes_per_expert ||
            st->up_slot_stride   < desc->up.bytes_per_expert ||
            st->down_slot_stride < desc->down.bytes_per_expert) {
            return fail_locked(SD_MOE_BAD_PACK, "slot tensor stride smaller than expert record");
        }
    }
    st->arena_bytes = static_cast<uint64_t>(capacity) *
        (static_cast<uint64_t>(st->gate_slot_stride) +
         static_cast<uint64_t>(st->up_slot_stride) +
         static_cast<uint64_t>(st->down_slot_stride));

    st->slots = std::make_unique<llama_moe::slot_manager>(
        st->slot_mutex,
        desc->num_experts,
        static_cast<int32_t>(capacity),
        static_cast<int32_t>(capacity),
        /*unified=*/true,
        /*pf_limit=*/-1,
        /*pf_probation=*/false,
        llama_moe::slot_manager::evict_policy::lru);

    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t handle = next_handle_++;
    st->handle = handle;
    layers_.emplace(handle, std::move(st));
    *handle_out = handle;
    return SD_MOE_OK;
}

void expert_executor::cancel(uint64_t request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_requests_[request_id].store(true, std::memory_order_release);
}

sd_moe_status_t expert_executor::drain(uint64_t /*generation*/) {
    // Synchronous v1: wait for any in-flight run calls to release layer exec_mutex.
    std::vector<std::mutex *> layer_locks;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        layer_locks.reserve(layers_.size());
        for (auto & [_, st] : layers_) {
            layer_locks.push_back(&st->exec_mutex);
        }
    }
    for (std::mutex * m : layer_locks) {
        std::lock_guard<std::mutex> g(*m);
    }
    return SD_MOE_OK;
}

void expert_executor::release(uint64_t handle) {
    std::unique_ptr<layer_state> dead;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = layers_.find(handle);
        if (it == layers_.end()) {
            return;
        }
        dead = std::move(it->second);
        layers_.erase(it);
    }
    if (dead) {
        // Ensure no in-flight run holds references to this layer before freeing.
        std::lock_guard<std::mutex> eg(dead->exec_mutex);
        std::lock_guard<std::mutex> sl(dead->slot_mutex);
        dead->slots.reset();
    }
}

sd_moe_status_t expert_executor::run_batch_ggml(
        layer_state & st,
        const int32_t * slot_ids,
        const float   * x_rows,
        float         * y_rows,
        int64_t rows) {
    if (rows <= 0) {
        return SD_MOE_OK;
    }
    const int64_t H = st.desc->hidden;
    const size_t n_nodes = 16;
    const size_t mem_size = ggml_tensor_overhead() * n_nodes + ggml_graph_overhead();
    std::vector<uint8_t> ctx_buf(mem_size);
    ggml_init_params gp{};
    gp.mem_size = ctx_buf.size();
    gp.mem_buffer = ctx_buf.data();
    gp.no_alloc = true;

    ggml_ctx_guard gctx;
    gctx.ctx = ggml_init(gp);
    if (!gctx.ctx) {
        return SD_MOE_NO_MEMORY;
    }

    // K=1 grouped execution per (token, rank) pair.
    ggml_tensor * x_t   = ggml_new_tensor_3d(gctx.ctx, GGML_TYPE_F32, H, 1, rows);
    ggml_tensor * ids_t = ggml_new_tensor_2d(gctx.ctx, GGML_TYPE_I32, 1, rows);
    ggml_set_input(x_t);
    ggml_set_input(ids_t);

    ggml_tensor * gate = ggml_mul_mat_id(gctx.ctx, st.slot_gate, x_t, ids_t);
    ggml_tensor * up   = ggml_mul_mat_id(gctx.ctx, st.slot_up,   x_t, ids_t);
    ggml_tensor * act  = ggml_swiglu_split(gctx.ctx, gate, up);
    ggml_tensor * down = ggml_mul_mat_id(gctx.ctx, st.slot_down, act, ids_t);
    ggml_set_output(down);

    ggml_cgraph * gf = ggml_new_graph(gctx.ctx);
    ggml_build_forward_expand(gf, down);

    ggml_backend_buf_guard cbuf;
    cbuf.buf = ggml_backend_alloc_ctx_tensors(gctx.ctx, st.backend);
    if (!cbuf.buf) {
        return SD_MOE_NO_MEMORY;
    }

    ggml_backend_tensor_set(x_t,   x_rows,   0, static_cast<size_t>(H * rows) * sizeof(float));
    ggml_backend_tensor_set(ids_t, slot_ids, 0, static_cast<size_t>(rows) * sizeof(int32_t));

    const ggml_status rc = ggml_backend_graph_compute(st.backend, gf);
    if (rc != GGML_STATUS_SUCCESS) {
        return SD_MOE_DEVICE_ERROR;
    }

    ggml_backend_tensor_get(down, y_rows, 0, static_cast<size_t>(H * rows) * sizeof(float));
    return SD_MOE_OK;
}

sd_moe_status_t expert_executor::run_layer_impl(
        layer_state & st,
        const sd_moe_call_v1 & call,
        const std::vector<int32_t> & unique_u) {
    const int64_t H = static_cast<int64_t>(call.hidden);
    const int64_t K = static_cast<int64_t>(call.top_k);
    const int64_t T = static_cast<int64_t>(call.rows);
    const int64_t C = static_cast<int64_t>(st.capacity);

    fault_hook_t hook;
    {
        std::lock_guard<std::mutex> sl(stats_mutex_);
        hook = fault_hook_;
    }

    auto load_expert_to_slot = [&](int32_t logical_id, int32_t & slot_out) -> sd_moe_status_t {
        llama_moe::slot_manager::ticket ticket{};
        bool need_load = false;
        {
            std::lock_guard<std::mutex> sl(st.slot_mutex);
            const llama_moe::slot_manager::provenance prov{call.request_id, 0};
            const auto res = st.slots->acquire(logical_id, prov, llama_moe::slot_manager::origin::demand, /*cache_only=*/true);
            if (res.action == llama_moe::slot_manager::outcome::reused) {
                st.slots->touch(logical_id);
                slot_out = res.request.slot;
                std::lock_guard<std::mutex> ss(stats_mutex_);
                stats_.slot_hits += 1;
                return SD_MOE_OK;
            }
            if (res.action == llama_moe::slot_manager::outcome::joined) {
                auto ulock = std::unique_lock<std::mutex>(st.slot_mutex, std::adopt_lock);
                try {
                    st.slots->wait(res.request, ulock);
                    ulock.release();
                    slot_out = st.slots->resident_slot(logical_id);
                    return slot_out >= 0 ? SD_MOE_OK : SD_MOE_DEVICE_ERROR;
                } catch (...) {
                    ulock.release();
                    return SD_MOE_IO_ERROR;
                }
            }
            if (!res.owner || res.request.slot < 0) {
                return SD_MOE_NO_MEMORY;
            }
            ticket = res.request;
            slot_out = ticket.slot;
            need_load = true;
        }

        if (!need_load) {
            return SD_MOE_OK;
        }

        uint64_t load_index = 0;
        {
            std::lock_guard<std::mutex> ss(stats_mutex_);
            load_index = ++stats_.slot_loads;
        }

        if (is_cancelled(call.request_id)) {
            std::lock_guard<std::mutex> sl(st.slot_mutex);
            st.slots->fail(ticket, std::make_exception_ptr(std::runtime_error("cancelled")));
            return SD_MOE_CANCELLED;
        }

        if (hook) {
            const sd_moe_status_t inj = hook(st.desc->layer_path, logical_id, load_index);
            if (inj != SD_MOE_OK) {
                std::lock_guard<std::mutex> sl(st.slot_mutex);
                st.slots->fail(ticket, std::make_exception_ptr(std::runtime_error("fault injected")));
                return inj;
            }
        }

        // Perform storage read & optional HTP upload outside slot_mutex.
        const bool raw_to_htp = st.use_htp && !st.desc->gate.prepacked_tiled;
        uint8_t * gate_dst = raw_to_htp ? st.stage_gate.data()
            : static_cast<uint8_t *>(st.slot_gate->data) + static_cast<size_t>(slot_out) * st.gate_slot_stride;
        uint8_t * up_dst   = raw_to_htp ? st.stage_up.data()
            : static_cast<uint8_t *>(st.slot_up->data)   + static_cast<size_t>(slot_out) * st.up_slot_stride;
        uint8_t * down_dst = raw_to_htp ? st.stage_down.data()
            : static_cast<uint8_t *>(st.slot_down->data) + static_cast<size_t>(slot_out) * st.down_slot_stride;

        store_io_stats io{};
        std::string err;
        sd_moe_status_t rc = store_->read_expert_family(*st.desc, expert_role::GATE, logical_id, gate_dst, st.desc->gate.bytes_per_expert, &io, &err);
        if (rc == SD_MOE_OK) {
            rc = store_->read_expert_family(*st.desc, expert_role::UP, logical_id, up_dst, st.desc->up.bytes_per_expert, &io, &err);
        }
        if (rc == SD_MOE_OK) {
            rc = store_->read_expert_family(*st.desc, expert_role::DOWN, logical_id, down_dst, st.desc->down.bytes_per_expert, &io, &err);
        }
        if (rc == SD_MOE_OK && raw_to_htp) {
            if (!st.htp.upload(st.slot_gate, slot_out, gate_dst, st.desc->gate.bytes_per_expert) ||
                !st.htp.upload(st.slot_up,   slot_out, up_dst,   st.desc->up.bytes_per_expert) ||
                !st.htp.upload(st.slot_down, slot_out, down_dst, st.desc->down.bytes_per_expert)) {
                rc = SD_MOE_DEVICE_ERROR;
                err = "ggml_backend_upload_moe_expert failed for " + st.desc->layer_path;
            }
        }
        {
            std::lock_guard<std::mutex> ss(stats_mutex_);
            stats_.expert_reads += io.expert_reads;
            stats_.bytes_read += io.bytes_read;
            if (rc != SD_MOE_OK) {
                stats_.last_status = rc;
                stats_.last_error = err;
            }
        }

        if (rc != SD_MOE_OK) {
            std::lock_guard<std::mutex> sl(st.slot_mutex);
            st.slots->fail(ticket, std::make_exception_ptr(std::runtime_error(err)));
            return rc;
        }

        if (is_cancelled(call.request_id)) {
            std::lock_guard<std::mutex> sl(st.slot_mutex);
            st.slots->fail(ticket, std::make_exception_ptr(std::runtime_error("cancelled")));
            return SD_MOE_CANCELLED;
        }

        {
            std::lock_guard<std::mutex> sl(st.slot_mutex);
            if (!st.slots->complete(ticket)) {
                return SD_MOE_STALE_GEN;
            }
        }
        return SD_MOE_OK;
    };

    auto pin_batch = [&](const std::vector<int32_t> & experts,
                         slot_pin_guard & guard,
                         std::unordered_map<int32_t, int32_t> & logical_to_slot) -> sd_moe_status_t {
        logical_to_slot.clear();
        for (int32_t eid : experts) {
            if (is_cancelled(call.request_id)) {
                return SD_MOE_CANCELLED;
            }
            int32_t slot = -1;
            const sd_moe_status_t rc = load_expert_to_slot(eid, slot);
            if (rc != SD_MOE_OK) {
                return rc;
            }
            {
                std::lock_guard<std::mutex> sl(st.slot_mutex);
                const int32_t cur = st.slots->resident_slot(eid);
                if (cur < 0) {
                    return SD_MOE_DEVICE_ERROR;
                }
                guard.pin(eid);
                slot = cur;
            }
            logical_to_slot[eid] = slot;
        }
        return SD_MOE_OK;
    };

    // Fast path: when |U| <= C, load every unique expert once and compute all
    // tokens in bounded activation tiles.
    // Contiguous strategy: process consecutive token spans whose union fits C.
    const bool use_contiguous =
        (opts_.strategy == batch_strategy::BATCH_CONTIGUOUS) &&
        (static_cast<int64_t>(unique_u.size()) > C);

    const int64_t tile_cap = std::max<int64_t>(1, opts_.max_tile_rows);
    std::vector<float> x_gather;
    std::vector<int32_t> s_gather;
    std::vector<float> y_batch;

    if (use_contiguous) {
        std::vector<float> rank_out(static_cast<size_t>(H * K));
        int64_t t_start = 0;
        while (t_start < T) {
            if (is_cancelled(call.request_id)) {
                return SD_MOE_CANCELLED;
            }
            // Greedily include consecutive tokens while unique expert count <= C.
            std::vector<int32_t> batch_experts;
            std::unordered_map<int32_t, int32_t> seen;
            int64_t t_end = t_start;
            while (t_end < T && (t_end - t_start) < tile_cap) {
                std::vector<int32_t> added;
                bool fits = true;
                for (int64_t r = 0; r < K; ++r) {
                    const int32_t eid = call.logical_ids[t_end * K + r];
                    if (seen.find(eid) == seen.end() &&
                        std::find(added.begin(), added.end(), eid) == added.end()) {
                        added.push_back(eid);
                    }
                }
                if (static_cast<int64_t>(batch_experts.size() + added.size()) > C) {
                    fits = false;
                }
                if (!fits) {
                    if (t_end == t_start) {
                        return SD_MOE_NO_MEMORY;
                    }
                    break;
                }
                for (int32_t eid : added) {
                    seen[eid] = 1;
                    batch_experts.push_back(eid);
                }
                ++t_end;
            }

            const int64_t t_len = t_end - t_start;
            const int64_t n_pairs = t_len * K;
            x_gather.resize(static_cast<size_t>(H * n_pairs));
            s_gather.resize(static_cast<size_t>(n_pairs));
            y_batch.resize(static_cast<size_t>(H * n_pairs));

            slot_pin_guard guard(*st.slots, st.slot_mutex);
            std::unordered_map<int32_t, int32_t> l2s;
            sd_moe_status_t rc = pin_batch(batch_experts, guard, l2s);
            if (rc != SD_MOE_OK) {
                std::lock_guard<std::mutex> sl(st.slot_mutex);
                guard.release_all();
                return rc;
            }

            int64_t idx = 0;
            for (int64_t t = t_start; t < t_end; ++t) {
                for (int64_t r = 0; r < K; ++r, ++idx) {
                    const int32_t eid = call.logical_ids[t * K + r];
                    s_gather[static_cast<size_t>(idx)] = l2s.at(eid);
                    std::memcpy(x_gather.data() + idx * H,
                                call.x + t * H,
                                static_cast<size_t>(H) * sizeof(float));
                }
            }

            rc = run_batch_ggml(st, s_gather.data(), x_gather.data(), y_batch.data(), n_pairs);
            {
                std::lock_guard<std::mutex> sl(st.slot_mutex);
                guard.release_all();
            }
            {
                std::lock_guard<std::mutex> ss(stats_mutex_);
                stats_.batches += 1;
            }
            if (rc != SD_MOE_OK) {
                return rc;
            }

            // Accumulate strictly in original rank order.
            for (int64_t local_t = 0; local_t < t_len; ++local_t) {
                const int64_t t = t_start + local_t;
                float * dst = call.y + t * H;
                std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
                for (int64_t r = 0; r < K; ++r) {
                    const int64_t pair_idx = local_t * K + r;
                    const float w = call.weights[t * K + r];
                    const float * src = y_batch.data() + pair_idx * H;
                    for (int64_t h = 0; h < H; ++h) {
                        dst[h] += w * src[h];
                    }
                }
            }
            (void) rank_out;
            t_start = t_end;
        }
        return SD_MOE_OK;
    }

    // Tile over tokens (bounding intermediate activation memory to H * K * tile_cap),
    // and inside each tile group (local_token, rank) by logical expert ID so each
    // unique expert in a tile is loaded at most once even when C < K.
    std::vector<float> tile_rank_out;
    for (int64_t t_start = 0; t_start < T; t_start += tile_cap) {
        if (is_cancelled(call.request_id)) {
            return SD_MOE_CANCELLED;
        }
        const int64_t t_end = std::min(T, t_start + tile_cap);
        const int64_t t_len = t_end - t_start;
        tile_rank_out.assign(static_cast<size_t>(H * K * t_len), 0.0f);

        struct pair_ref {
            int64_t local_t;
            int64_t rank;
            int32_t logical_id;
        };
        std::vector<pair_ref> pairs;
        pairs.reserve(static_cast<size_t>(t_len * K));
        std::unordered_map<int32_t, std::vector<pair_ref>> groups;
        std::vector<int32_t> ordered_experts;
        for (int64_t local_t = 0; local_t < t_len; ++local_t) {
            const int64_t t = t_start + local_t;
            for (int64_t r = 0; r < K; ++r) {
                const int32_t eid = call.logical_ids[t * K + r];
                auto it = groups.find(eid);
                if (it == groups.end()) {
                    ordered_experts.push_back(eid);
                    it = groups.emplace(eid, std::vector<pair_ref>{}).first;
                }
                it->second.push_back({local_t, r, eid});
            }
        }
        std::sort(ordered_experts.begin(), ordered_experts.end());

        // Process experts in batches of at most C distinct experts.
        for (size_t e_off = 0; e_off < ordered_experts.size(); e_off += static_cast<size_t>(C)) {
            const size_t e_end = std::min(ordered_experts.size(), e_off + static_cast<size_t>(C));
            std::vector<int32_t> batch_experts(ordered_experts.begin() + static_cast<ptrdiff_t>(e_off),
                                               ordered_experts.begin() + static_cast<ptrdiff_t>(e_end));
            pairs.clear();
            for (int32_t eid : batch_experts) {
                const auto & vec = groups.at(eid);
                pairs.insert(pairs.end(), vec.begin(), vec.end());
            }

            slot_pin_guard guard(*st.slots, st.slot_mutex);
            std::unordered_map<int32_t, int32_t> l2s;
            sd_moe_status_t rc = pin_batch(batch_experts, guard, l2s);
            if (rc != SD_MOE_OK) {
                std::lock_guard<std::mutex> sl(st.slot_mutex);
                guard.release_all();
                return rc;
            }

            const int64_t n_pairs = static_cast<int64_t>(pairs.size());
            x_gather.resize(static_cast<size_t>(H * n_pairs));
            s_gather.resize(static_cast<size_t>(n_pairs));
            y_batch.resize(static_cast<size_t>(H * n_pairs));

            for (int64_t i = 0; i < n_pairs; ++i) {
                const auto & p = pairs[static_cast<size_t>(i)];
                s_gather[static_cast<size_t>(i)] = l2s.at(p.logical_id);
                std::memcpy(x_gather.data() + i * H,
                            call.x + (t_start + p.local_t) * H,
                            static_cast<size_t>(H) * sizeof(float));
            }

            rc = run_batch_ggml(st, s_gather.data(), x_gather.data(), y_batch.data(), n_pairs);
            {
                std::lock_guard<std::mutex> sl(st.slot_mutex);
                guard.release_all();
            }
            {
                std::lock_guard<std::mutex> ss(stats_mutex_);
                stats_.batches += 1;
            }
            if (rc != SD_MOE_OK) {
                return rc;
            }

            // Scatter into [local_t, rank, h] so final reduction preserves original rank order.
            for (int64_t i = 0; i < n_pairs; ++i) {
                const auto & p = pairs[static_cast<size_t>(i)];
                float * dst = tile_rank_out.data() + (p.local_t * K + p.rank) * H;
                std::memcpy(dst, y_batch.data() + i * H, static_cast<size_t>(H) * sizeof(float));
            }
        }

        for (int64_t local_t = 0; local_t < t_len; ++local_t) {
            const int64_t t = t_start + local_t;
            float * dst = call.y + t * H;
            std::memset(dst, 0, static_cast<size_t>(H) * sizeof(float));
            for (int64_t r = 0; r < K; ++r) {
                const float w = call.weights[t * K + r];
                const float * src = tile_rank_out.data() + (local_t * K + r) * H;
                for (int64_t h = 0; h < H; ++h) {
                    dst[h] += w * src[h];
                }
            }
        }
    }

    return SD_MOE_OK;
}

sd_moe_status_t expert_executor::run(const sd_moe_call_v1 * call) {
    if (!call) {
        return fail_locked(SD_MOE_BAD_ARG, "null call");
    }
    auto zero_y = [&]() {
        if (call->y && call->y_bytes > 0) {
            std::memset(call->y, 0, static_cast<size_t>(call->y_bytes));
        }
    };

    if (call->abi_version != SD_MOE_ABI_VERSION || call->struct_bytes < sizeof(sd_moe_call_v1)) {
        zero_y();
        return fail_locked(SD_MOE_UNSUPPORTED, "incompatible sd_moe_call_v1 ABI version or struct size");
    }
    if (call->reserved != 0 || call->rows == 0 || call->hidden == 0 || call->top_k == 0) {
        zero_y();
        return fail_locked(SD_MOE_BAD_ARG, "invalid call dimensions or reserved field");
    }
    if (!call->x || !call->logical_ids || !call->weights || !call->y) {
        zero_y();
        return fail_locked(SD_MOE_BAD_ARG, "null call buffer pointer");
    }

    uint64_t ht = 0, kt = 0, exp_x = 0, exp_ids = 0, exp_w = 0;
    if (!mul_u64_checked(call->hidden, call->rows, &ht) ||
        !mul_u64_checked(call->top_k, call->rows, &kt) ||
        !mul_u64_checked(ht, sizeof(float), &exp_x) ||
        !mul_u64_checked(kt, sizeof(int32_t), &exp_ids) ||
        !mul_u64_checked(kt, sizeof(float), &exp_w)) {
        zero_y();
        return fail_locked(SD_MOE_BAD_ARG, "byte-count overflow in call");
    }
    if (call->x_bytes != exp_x || call->y_bytes != exp_x ||
        call->ids_bytes != exp_ids || call->weights_bytes != exp_w) {
        zero_y();
        return fail_locked(SD_MOE_BAD_ARG, "buffer byte-count mismatch in call");
    }
    if (ranges_overlap(call->y, call->y_bytes, call->x, call->x_bytes) ||
        ranges_overlap(call->y, call->y_bytes, call->logical_ids, call->ids_bytes) ||
        ranges_overlap(call->y, call->y_bytes, call->weights, call->weights_bytes)) {
        return fail_locked(SD_MOE_BAD_ARG, "output buffer overlaps an input buffer");
    }

    layer_state * st = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = layers_.find(call->layer_handle);
        if (it == layers_.end()) {
            zero_y();
            return fail_locked(SD_MOE_STALE_GEN, "unknown or released layer_handle");
        }
        st = it->second.get();
        if (st->generation != call->generation) {
            zero_y();
            return fail_locked(SD_MOE_STALE_GEN, "generation mismatch on call");
        }
    }

    std::lock_guard<std::mutex> eg(st->exec_mutex);
    if (static_cast<int32_t>(call->hidden) != st->desc->hidden ||
        static_cast<int32_t>(call->top_k) != st->desc->top_k) {
        zero_y();
        return fail_locked(SD_MOE_BAD_ARG, "call H/K does not match prepared layer");
    }

    if (is_cancelled(call->request_id)) {
        zero_y();
        return fail_locked(SD_MOE_CANCELLED, "request already cancelled");
    }

    // Validate logical IDs, finite weights, and finite inputs; collect unique experts.
    const int32_t E = st->desc->num_experts;
    std::vector<uint8_t> seen(static_cast<size_t>(E), 0);
    std::vector<int32_t> unique_u;
    unique_u.reserve(std::min<size_t>(static_cast<size_t>(E), static_cast<size_t>(kt)));
    for (uint64_t i = 0; i < kt; ++i) {
        const int32_t eid = call->logical_ids[i];
        if (eid < 0 || eid >= E) {
            zero_y();
            return fail_locked(SD_MOE_BAD_ARG, "logical expert id out of range");
        }
        if (!std::isfinite(call->weights[i])) {
            zero_y();
            return fail_locked(SD_MOE_BAD_ARG, "non-finite router weight");
        }
        if (!seen[static_cast<size_t>(eid)]) {
            seen[static_cast<size_t>(eid)] = 1;
            unique_u.push_back(eid);
        }
    }
    for (uint64_t i = 0; i < ht; ++i) {
        if (!std::isfinite(call->x[i])) {
            zero_y();
            return fail_locked(SD_MOE_BAD_ARG, "non-finite input activation");
        }
    }

    {
        std::lock_guard<std::mutex> ss(stats_mutex_);
        stats_.calls += 1;
        stats_.unique_experts_sum += unique_u.size();
    }

    sd_moe_status_t rc = SD_MOE_OK;
    try {
        rc = run_layer_impl(*st, *call, unique_u);
    } catch (const std::bad_alloc &) {
        rc = SD_MOE_NO_MEMORY;
    } catch (const std::exception & exc) {
        rc = fail_locked(SD_MOE_DEVICE_ERROR, exc.what());
    } catch (...) {
        rc = fail_locked(SD_MOE_DEVICE_ERROR, "unknown exception in expert_executor::run");
    }

    {
        std::lock_guard<std::mutex> sl(st->slot_mutex);
        std::lock_guard<std::mutex> ss(stats_mutex_);
        stats_.active_pins = st->slots->pins();
        if (rc != SD_MOE_OK) {
            stats_.last_status = rc;
        }
    }

    if (rc != SD_MOE_OK) {
        zero_y();
    }
    return rc;
}

sd_moe_provider_v1 expert_executor::make_provider_table() {
    sd_moe_provider_v1 tbl{};
    tbl.abi_version = SD_MOE_ABI_VERSION;
    tbl.struct_bytes = sizeof(sd_moe_provider_v1);
    tbl.prepare = [](void * session, const sd_moe_layer_v1 * spec, uint64_t * handle_out) -> int32_t {
        if (!session) return SD_MOE_BAD_ARG;
        return static_cast<int32_t>(static_cast<expert_executor *>(session)->prepare(spec, handle_out));
    };
    tbl.run = [](void * session, const sd_moe_call_v1 * call) -> int32_t {
        if (!session) return SD_MOE_BAD_ARG;
        return static_cast<int32_t>(static_cast<expert_executor *>(session)->run(call));
    };
    tbl.cancel = [](void * session, uint64_t request_id) {
        if (!session) return;
        static_cast<expert_executor *>(session)->cancel(request_id);
    };
    tbl.drain = [](void * session, uint64_t generation) -> int32_t {
        if (!session) return SD_MOE_BAD_ARG;
        return static_cast<int32_t>(static_cast<expert_executor *>(session)->drain(generation));
    };
    tbl.release = [](void * session, uint64_t handle) {
        if (!session) return;
        static_cast<expert_executor *>(session)->release(handle);
    };
    return tbl;
}

} // namespace mobi_moe
