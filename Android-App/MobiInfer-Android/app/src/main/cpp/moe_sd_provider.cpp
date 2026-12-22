// Pure-C versioned bridge exporting Mobiinfer's standalone src/moe runtime
// (expert_store + expert_executor) from libmobiinfer.so.
//
// libimagegen.so resolves these symbols lazily via dlopen/dlsym only when
// moe_mode != off, so neither library gains a hard link dependency on the
// other and the two ggml builds remain completely isolated.

#include "expert_executor.h"
#include "expert_store.h"
#include "sd_moe_abi.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

#define MOBI_SD_MOE_EXPORT __attribute__((visibility("default")))

namespace {

struct mobi_sd_moe_session {
    std::shared_ptr<mobi_moe::expert_store> store;
    std::unique_ptr<mobi_moe::expert_executor> executor;
};

void copy_err(char * buf, size_t buf_len, const std::string & msg) {
    if (!buf || buf_len == 0) {
        return;
    }
    const size_t n = msg.size() < buf_len - 1 ? msg.size() : buf_len - 1;
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

const sd_moe_provider_v1 kProviderV1 = mobi_moe::expert_executor::make_provider_table();

int32_t session_prepare(void * session, const sd_moe_layer_v1 * spec, uint64_t * handle_out) {
    auto * s = static_cast<mobi_sd_moe_session *>(session);
    return (s && s->executor) ? kProviderV1.prepare(s->executor.get(), spec, handle_out) : SD_MOE_BAD_ARG;
}

int32_t session_run(void * session, const sd_moe_call_v1 * call) {
    auto * s = static_cast<mobi_sd_moe_session *>(session);
    return (s && s->executor) ? kProviderV1.run(s->executor.get(), call) : SD_MOE_BAD_ARG;
}

void session_cancel(void * session, uint64_t request_id) {
    auto * s = static_cast<mobi_sd_moe_session *>(session);
    if (s && s->executor) {
        kProviderV1.cancel(s->executor.get(), request_id);
    }
}

int32_t session_drain(void * session, uint64_t generation) {
    auto * s = static_cast<mobi_sd_moe_session *>(session);
    return (s && s->executor) ? kProviderV1.drain(s->executor.get(), generation) : SD_MOE_BAD_ARG;
}

void session_release(void * session, uint64_t handle) {
    auto * s = static_cast<mobi_sd_moe_session *>(session);
    if (s && s->executor) {
        kProviderV1.release(s->executor.get(), handle);
    }
}

const sd_moe_provider_v1 kSessionProviderV1 = {
    SD_MOE_ABI_VERSION,
    sizeof(sd_moe_provider_v1),
    session_prepare,
    session_run,
    session_cancel,
    session_drain,
    session_release,
};

} // namespace

extern "C" {

// backend_kind: 0 = CPU, 1 = AUTO (prefer HTP0), 2 = HTP (require HTP0)
MOBI_SD_MOE_EXPORT int32_t mobi_sd_moe_create_session_v1(
        const char * manifest_path,
        uint32_t backend_kind,
        uint32_t max_slots,
        uint64_t budget_bytes,
        uint32_t n_threads,
        void ** out_session,
        char * err_buf,
        size_t err_buf_len) {
    if (!manifest_path || manifest_path[0] == '\0' || !out_session) {
        copy_err(err_buf, err_buf_len, "manifest_path or out_session is null");
        return SD_MOE_BAD_ARG;
    }
    *out_session = nullptr;
    if (backend_kind > static_cast<uint32_t>(mobi_moe::executor_backend_kind::HTP)) {
        copy_err(err_buf, err_buf_len, "invalid backend_kind");
        return SD_MOE_BAD_ARG;
    }

    std::string err;
    auto store = mobi_moe::expert_store::from_manifest(manifest_path, &err);
    if (!store) {
        copy_err(err_buf, err_buf_len, err.empty() ? "failed to load MoE manifest" : err);
        return SD_MOE_BAD_PACK;
    }

    mobi_moe::executor_options opts;
    opts.backend_kind = static_cast<mobi_moe::executor_backend_kind>(backend_kind);
    opts.max_slots = max_slots;
    opts.memory_budget_bytes = static_cast<size_t>(budget_bytes);
    opts.n_threads = n_threads > 0 ? static_cast<int32_t>(n_threads) : 1;

    auto * sess = new (std::nothrow) mobi_sd_moe_session();
    if (!sess) {
        copy_err(err_buf, err_buf_len, "out of memory creating MoE session");
        return SD_MOE_NO_MEMORY;
    }
    sess->store = std::move(store);
    sess->executor = std::make_unique<mobi_moe::expert_executor>(sess->store, std::move(opts));
    *out_session = sess;
    return SD_MOE_OK;
}

MOBI_SD_MOE_EXPORT const sd_moe_provider_v1 * mobi_sd_moe_get_provider_v1(void) {
    return &kSessionProviderV1;
}

MOBI_SD_MOE_EXPORT uint64_t mobi_sd_moe_reported_bytes_v1(void * session) {
    auto * s = static_cast<mobi_sd_moe_session *>(session);
    return (s && s->executor) ? s->executor->reported_arena_bytes() : 0;
}

MOBI_SD_MOE_EXPORT void mobi_sd_moe_destroy_session_v1(void * session) {
    auto * s = static_cast<mobi_sd_moe_session *>(session);
    delete s;
}

} // extern "C"
