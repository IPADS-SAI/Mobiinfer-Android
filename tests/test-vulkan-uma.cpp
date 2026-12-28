#include "../ggml/src/ggml-vulkan/ggml-vulkan-uma.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

constexpr uint32_t FLAG_DEVICE_LOCAL  = 1u << 0;
constexpr uint32_t FLAG_HOST_VISIBLE  = 1u << 1;
constexpr uint32_t FLAG_HOST_COHERENT = 1u << 2;
constexpr uint32_t FLAG_HOST_CACHED   = 1u << 3;

int select_memory_type(const std::vector<uint32_t> & device_types, const std::vector<uint32_t> & priorities) {
    for (uint32_t req : priorities) {
        for (size_t i = 0; i < device_types.size(); ++i) {
            if ((device_types[i] & req) == req) {
                return static_cast<int>(i);
            }
        }
    }
    return -1;
}

struct mock_uma_stream {
    ggml_vk_uma_queue_state state {};
    std::vector<std::string> trace;

    void submit_compute() {
        state.submit_pending = true;
        trace.push_back("GPU_SUBMIT");
    }

    void submit_transfer_semaphore() {
        state.has_unwaited_transfer = true;
        trace.push_back("TRANSFER_SUBMIT");
    }

    void synchronize() {
        state = ggml_vk_uma_queue_state{};
        trace.push_back("SYNC");
    }

    void async_transfer(const char * op, bool can_direct, bool is_host_pinned) {
        const auto action = ggml_vk_uma_plan_async_transfer(can_direct, state, is_host_pinned);
        switch (action) {
            case ggml_vk_uma_async_transfer_action::FALLBACK_QUEUE:
                state.has_pending_compute = true;
                trace.push_back(std::string("QUEUE_") + op);
                break;
            case ggml_vk_uma_async_transfer_action::DIRECT_IMMEDIATE:
                trace.push_back(std::string("DIRECT_") + op);
                break;
            case ggml_vk_uma_async_transfer_action::SYNC_THEN_DIRECT:
                synchronize();
                trace.push_back(std::string("DIRECT_") + op);
                break;
        }
    }
};

} // namespace

int main() {
    // 1. Mobile UMA layout (e.g. Adreno 830/850): type 0 is DEVICE_LOCAL only,
    //    type 1 is DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED.
    const std::vector<uint32_t> adreno_types = {
        FLAG_DEVICE_LOCAL,
        FLAG_DEVICE_LOCAL | FLAG_HOST_VISIBLE | FLAG_HOST_COHERENT | FLAG_HOST_CACHED,
    };

    const auto uma_prios = ggml_vk_uma_device_buffer_flag_priority(
        false, FLAG_DEVICE_LOCAL, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED);
    const int uma_idx = select_memory_type(adreno_types, uma_prios);
    if (uma_idx != 1) {
        std::fprintf(stderr, "expected cached UMA memory type index 1, got %d\n", uma_idx);
        return 1;
    }

    // Disabling host-visible vidmem restores the DEVICE_LOCAL-only fallback.
    const auto staging_prios = ggml_vk_uma_device_buffer_flag_priority(
        true, FLAG_DEVICE_LOCAL, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED);
    const int staging_idx = select_memory_type(adreno_types, staging_prios);
    if (staging_idx != 0) {
        std::fprintf(stderr, "expected fallback DEVICE_LOCAL memory type index 0, got %d\n", staging_idx);
        return 2;
    }

    // 2. Actual property flag preservation.
    const uint32_t resolved_cached = ggml_vk_resolve_memory_property_flags(
        FLAG_DEVICE_LOCAL | FLAG_HOST_VISIBLE | FLAG_HOST_COHERENT,
        adreno_types[1],
        FLAG_HOST_VISIBLE,
        FLAG_HOST_COHERENT);
    if ((resolved_cached & FLAG_HOST_CACHED) == 0 || (resolved_cached & FLAG_HOST_VISIBLE) == 0) {
        std::fprintf(stderr, "expected actual eHostCached flag to be preserved\n");
        return 3;
    }

    // Explicit non-host-visible request must NOT expose host-visible flags even if actual type has them.
    const uint32_t resolved_device_only = ggml_vk_resolve_memory_property_flags(
        FLAG_DEVICE_LOCAL,
        adreno_types[1],
        FLAG_HOST_VISIBLE,
        FLAG_HOST_COHERENT);
    if (resolved_device_only != FLAG_DEVICE_LOCAL) {
        std::fprintf(stderr, "expected req_flags to be preserved for non-host-visible request\n");
        return 4;
    }

    // 3. Direct UMA read/write gating.
    const uint32_t cached_uma = FLAG_DEVICE_LOCAL | FLAG_HOST_VISIBLE | FLAG_HOST_COHERENT | FLAG_HOST_CACHED;
    const uint32_t uncached_uma = FLAG_DEVICE_LOCAL | FLAG_HOST_VISIBLE | FLAG_HOST_COHERENT;
    const uint32_t noncoherent_uma = FLAG_DEVICE_LOCAL | FLAG_HOST_VISIBLE | FLAG_HOST_CACHED;
    const size_t mb38 = 38u * 1024u * 1024u;

    if (!ggml_vk_uma_can_direct_write(true, true, cached_uma, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT)) {
        return 5;
    }
    if (!ggml_vk_uma_can_direct_read(true, true, cached_uma, mb38, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED)) {
        return 6;
    }

    // Uncached UMA allows direct write and small (<= 4 KiB) read, but blocks large (38 MiB) direct read.
    if (!ggml_vk_uma_can_direct_write(true, true, uncached_uma, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT)) {
        return 7;
    }
    if (!ggml_vk_uma_can_direct_read(true, true, uncached_uma, 4096, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED)) {
        return 8;
    }
    if (ggml_vk_uma_can_direct_read(true, true, uncached_uma, mb38, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED)) {
        return 9;
    }

    // Non-UMA (discrete GPU ReBAR), unmapped pointer, or non-coherent memory must stay off UMA direct path.
    if (ggml_vk_uma_can_direct_write(false, true, cached_uma, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT) ||
        ggml_vk_uma_can_direct_read(false, true, cached_uma, 256, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED) ||
        ggml_vk_uma_can_direct_write(true, false, cached_uma, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT) ||
        ggml_vk_uma_can_direct_read(true, false, cached_uma, 256, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED) ||
        ggml_vk_uma_can_direct_write(true, true, noncoherent_uma, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT) ||
        ggml_vk_uma_can_direct_read(true, true, noncoherent_uma, 256, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED)) {
        return 10;
    }

    // 4. UMA async transfer ordering invariants.
    const ggml_vk_uma_queue_state idle {};
    if (ggml_vk_uma_is_context_busy(idle)) {
        return 11;
    }
    // Idle eligible UMA buffer performs direct memcpy immediately (no unnecessary synchronize).
    if (ggml_vk_uma_plan_async_transfer(true, idle, false) != ggml_vk_uma_async_transfer_action::DIRECT_IMMEDIATE ||
        ggml_vk_uma_plan_async_transfer(true, idle, true)  != ggml_vk_uma_async_transfer_action::DIRECT_IMMEDIATE) {
        return 12;
    }
    // Non-eligible transfers must always fall back to queue/staging even when idle.
    if (ggml_vk_uma_plan_async_transfer(false, idle, false) != ggml_vk_uma_async_transfer_action::FALLBACK_QUEUE ||
        ggml_vk_uma_plan_async_transfer(false, idle, true)  != ggml_vk_uma_async_transfer_action::FALLBACK_QUEUE) {
        return 13;
    }

    // Every individual in-flight queue condition must force SYNC_THEN_DIRECT for unpinned
    // transfers and FALLBACK_QUEUE for host-pinned transfers.
    const ggml_vk_uma_queue_state busy_states[] = {
        { /*has_pending_compute=*/true,  false, false, false, false },
        { false, /*has_pending_transfer=*/true, false, false, false },
        { false, false, /*submit_pending=*/true, false, false },
        { false, false, false, /*has_unwaited_transfer=*/true, false },
        { false, false, false, false, /*almost_ready_fence_pending=*/true },
    };
    for (size_t i = 0; i < sizeof(busy_states) / sizeof(busy_states[0]); ++i) {
        if (!ggml_vk_uma_is_context_busy(busy_states[i])) {
            std::fprintf(stderr, "busy_states[%zu] should report context busy\n", i);
            return 14;
        }
        if (ggml_vk_uma_plan_async_transfer(true, busy_states[i], false) !=
            ggml_vk_uma_async_transfer_action::SYNC_THEN_DIRECT) {
            std::fprintf(stderr, "busy_states[%zu] unpinned must sync before direct memcpy\n", i);
            return 15;
        }
        if (ggml_vk_uma_plan_async_transfer(true, busy_states[i], true) !=
            ggml_vk_uma_async_transfer_action::FALLBACK_QUEUE) {
            std::fprintf(stderr, "busy_states[%zu] host-pinned must stay on async queue\n", i);
            return 16;
        }
    }

    // 5. End-to-end ordering trace checks (RAW / WAR / WAW preservation).
    {
        // GPU compute followed by unpinned UMA read must synchronize before CPU read.
        mock_uma_stream s;
        s.submit_compute();
        s.async_transfer("READ", true, false);
        const std::vector<std::string> expected = { "GPU_SUBMIT", "SYNC", "DIRECT_READ" };
        if (s.trace != expected) {
            std::fprintf(stderr, "unexpected RAW ordering trace\n");
            return 17;
        }
    }
    {
        // Submitted transfer-queue semaphore followed by unpinned UMA write must sync first.
        mock_uma_stream s;
        s.submit_transfer_semaphore();
        s.async_transfer("WRITE", true, false);
        const std::vector<std::string> expected = { "TRANSFER_SUBMIT", "SYNC", "DIRECT_WRITE" };
        if (s.trace != expected) {
            std::fprintf(stderr, "unexpected unwaited transfer-semaphore ordering trace\n");
            return 18;
        }
    }
    {
        // Idle UMA write followed by GPU compute needs zero synchronize calls.
        mock_uma_stream s;
        s.async_transfer("WRITE", true, false);
        s.submit_compute();
        const std::vector<std::string> expected = { "DIRECT_WRITE", "GPU_SUBMIT" };
        if (s.trace != expected) {
            std::fprintf(stderr, "unexpected idle write->compute trace\n");
            return 19;
        }
    }
    {
        // Busy GPU compute followed by host-pinned async write stays on GPU queue without sync.
        mock_uma_stream s;
        s.submit_compute();
        s.async_transfer("WRITE", true, true);
        const std::vector<std::string> expected = { "GPU_SUBMIT", "QUEUE_WRITE" };
        if (s.trace != expected) {
            std::fprintf(stderr, "unexpected busy host-pinned overlap trace\n");
            return 20;
        }
    }
    {
        // Busy GPU compute followed by large uncached read falls back to queue/staging.
        mock_uma_stream s;
        s.submit_compute();
        const bool can_read_38m_uncached = ggml_vk_uma_can_direct_read(
            true, true, uncached_uma, mb38, FLAG_HOST_VISIBLE, FLAG_HOST_COHERENT, FLAG_HOST_CACHED);
        s.async_transfer("READ", can_read_38m_uncached, false);
        const std::vector<std::string> expected = { "GPU_SUBMIT", "QUEUE_READ" };
        if (s.trace != expected) {
            std::fprintf(stderr, "unexpected uncached large-read fallback trace\n");
            return 21;
        }
    }

    return 0;
}
