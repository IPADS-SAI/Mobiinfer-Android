#pragma once

#include "../../src/llama-kv-snapshot-store.h"
#include <future>
#include <memory>

struct omni_context;

// Text-only slot prefixes start at position zero. Audio/vision prefix state is
// deliberately ineligible. Destruction joins the writer; it never owns a ctx.
struct OmniPrefixSnapshot {
    std::shared_ptr<llama_kv_snapshot_store> store;
    llama_kv_snapshot_context_spec spec, draft_spec;
    std::vector<llama_token> tokens;
    std::future<void> writer;
    bool has_draft = false;
    bool has_experts = false;
    bool restored_capture = false;
    int lock_fd = -1;
    ~OmniPrefixSnapshot();

    static std::shared_ptr<OmniPrefixSnapshot> prepare(
        omni_context & ctx, const std::string & prefix, const std::string & suffix, const std::string & ref);
    bool restore(omni_context & ctx, bool reuse_capture = false);
    void save(const omni_context & ctx);
};
