#pragma once

#include "llama.h"
#include "llama-graph.h"

#include <map>
#include <memory>
#include <functional>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

struct llama_kv_paged_params {
    bool     enabled      = false;
    bool     explicit_cfg = false; // true when caller explicitly set paged KV config (overrides LLAMA_KV_PAGED* env)
    uint32_t page_size    = 0;     // 0 = auto/env (default 256)
    uint32_t init_pages   = 0;     // 0 = auto/env (default 1)
};

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_kv_paged_params kv_paged;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // Up to input upload, an applied ubatch has only reserved logical slots.
    // Caches that can undo those changes may preserve a prefix on admission
    // failure. Once committed, failures must use the normal compute rollback.
    virtual void commit_apply() {}
    virtual bool revert_apply() { return false; }

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;

    // generation counter for underlying physical memory buffers; increments on reallocation
    // so cached compute graphs are invalidated whenever KV tensor pointers change
    virtual uint64_t get_storage_gen() const { return 0; }

    // invoked after graph_compute succeeds for the current ubatch so caches that track
    // derived tensor validity (e.g., QSA pooled block keys) only commit after execution
    virtual void on_compute_success() {}
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;
    virtual bool get_can_seq_rm_part() const { return true; }
    // true if the memory allows strictly-forward position gaps (e.g. SWA attention-sink prefix skip)
    virtual bool get_allow_pos_gap() const { return false; }
    virtual uint32_t get_used_cells_max_p1() const { return 0; }
    virtual uint32_t get_n_kv_alloc() const { return 0; }

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    // compact and reclaim unused physical KV pages; returns bytes freed
    virtual size_t trim() { return 0; }

    // best-effort upfront reservation of physical paged-KV capacity for at least min_cells
    // (clamped to max capacity / SWA window); returns true if capacity is ready or non-paged
    virtual bool reserve(uint32_t min_cells) { (void) min_cells; return true; }

    // register a backend synchronization callback invoked before physical KV buffers are
    // moved, cleared, or freed (prevents async GPU/Hexagon DSP use-after-free)
    using sync_cb_t = std::function<void()>;
    virtual void set_sync_cb(sync_cb_t cb) { (void) cb; }

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual bool seq_commit_tree(llama_seq_id seq_id, llama_pos anchor_pos, const int32_t * path_nodes, int32_t path_len) {
        (void) seq_id;
        (void) anchor_pos;
        (void) path_nodes;
        (void) path_len;
        return false;
    }
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    // buffer lifecycle (offload/evict & restore)

    // release backing backend buffers while keeping tensor descriptors; returns bytes freed
    virtual size_t   release_buffers()          { return 0; }
    // reallocate released backend buffers (zero-initialized); returns true if resident
    virtual bool     ensure_buffers()           { return true; }
    virtual bool     is_evicted()         const { return false; }
    // monotonically incremented whenever backing buffers are released or reallocated
    virtual uint64_t buffer_generation()  const { return 0; }
    // monotonically incremented whenever clear() or full seq_rm(-1, -1, -1) invalidates state
    virtual uint64_t clear_generation()   const { return 0; }

    //
    // state write/read
    //

    // Lower bound on live cells serialized per attention cache for a full sequence
    // snapshot. Called on the context owner thread. Unknown layouts return zero.
    virtual uint32_t state_seq_min_kv_cells(llama_seq_id /*seq_id*/) const { return 0; }

    // True when a state writer would serialize post-shift positions with unshifted keys.
    virtual bool state_needs_shift(llama_seq_id /*seq_id*/, llama_state_seq_flags /*flags*/) const { return false; }

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;
