#include "moe-provider.h"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <unordered_map>

// The scheduler can copy a tensor header while retaining its mapped bytes.
// Bind the stable data address, never a tensor name or a process-wide model.
struct ggml_cpu_moe_lease {
    ggml_cpu_moe_provider provider;
    bool active = false;  // protected by the registry mutex
    std::atomic<int> remaining{0};
};

namespace {
struct binding {
    std::shared_ptr<ggml_cpu_moe_lease> lease;
    bool retiring = false;
};

struct registry {
    std::mutex mutex;
    std::condition_variable idle;
    std::unordered_map<const void *, binding> weights;
};

std::atomic<bool> enabled{false};
std::atomic<size_t> fusion_weights{0};

registry & providers() {
    static registry instance;
    return instance;
}

void release(ggml_cpu_moe_lease * lease) {
    registry & r = providers();
    std::lock_guard<std::mutex> lock(r.mutex);
    lease->active = false;
    r.idle.notify_all();
}
} // namespace

bool ggml_cpu_moe_register(const ggml_tensor * weight, ggml_cpu_moe_provider provider) {
    if (!weight || !weight->data || !provider.opaque || !provider.prepare || !provider.read) {
        return false;
    }
    try {
        registry & r = providers();
        std::lock_guard<std::mutex> lock(r.mutex);
        if (r.weights.count(weight->data)) {
            return false;
        }
        // Group a model's projections at registration, outside the hot path.
        std::shared_ptr<ggml_cpu_moe_lease> lease;
        for (const auto & entry : r.weights) {
            const auto & existing = entry.second.lease->provider;
            if (existing.opaque == provider.opaque) {
                if (existing.prepare != provider.prepare || existing.read != provider.read ||
                        existing.fuse != provider.fuse) {
                    return false;
                }
                lease = entry.second.lease;
                break;
            }
        }
        if (!lease) {
            lease = std::make_shared<ggml_cpu_moe_lease>();
            lease->provider = provider;
        }
        r.weights.emplace(weight->data, binding{lease, false});
        if (provider.fuse) {
            fusion_weights.fetch_add(1, std::memory_order_release);
        }
        enabled.store(true, std::memory_order_release);
        return true;
    } catch (...) {
        return false;
    }
}

void ggml_cpu_moe_unregister(const ggml_tensor * weight) {
    if (!weight || !weight->data) {
        return;
    }
    registry & r = providers();
    std::unique_lock<std::mutex> lock(r.mutex);
    const void * key = weight->data;
    auto it = r.weights.find(key);
    if (it == r.weights.end()) {
        return;
    }
    it->second.retiring = true;
    auto lease = it->second.lease;
    // A fused call borrows multiple weights in one model-level lease.
    r.idle.wait(lock, [&] { return !lease->active; });
    // Another registration may have rehashed the map while we waited.
    if (r.weights.erase(key) && lease->provider.fuse) {
        fusion_weights.fetch_sub(1, std::memory_order_release);
    }
    enabled.store(!r.weights.empty(), std::memory_order_release);
}

bool ggml_cpu_moe_run_exclusive(void * opaque, void (*fn)(void *), void * user_data) {
    if (!opaque || !fn) {
        return false;
    }
    std::shared_ptr<ggml_cpu_moe_lease> lease;
    {
        registry & r = providers();
        std::unique_lock<std::mutex> lock(r.mutex);
        while (true) {
            std::shared_ptr<ggml_cpu_moe_lease> active_lease;
            std::shared_ptr<ggml_cpu_moe_lease> live_lease;
            for (const auto & entry : r.weights) {
                const auto & b = entry.second;
                if (b.lease->provider.opaque != opaque) {
                    continue;
                }
                if (b.lease->active) {
                    active_lease = b.lease;
                    break;
                }
                if (!b.retiring && !live_lease) {
                    live_lease = b.lease;
                }
            }
            if (active_lease) {
                r.idle.wait(lock, [&] { return !active_lease->active; });
                // Always re-scan after waking up: weights may have been
                // unregistered and re-registered with a new lease.
                continue;
            }
            if (!live_lease) {
                return false;
            }
            live_lease->active = true;
            lease = std::move(live_lease);
            break;
        }
    }
    struct LeaseGuard {
        std::shared_ptr<ggml_cpu_moe_lease> active_lease;
        ~LeaseGuard() { release(active_lease.get()); }
    } guard{std::move(lease)};
    try {
        fn(user_data);
    } catch (...) {
        // Contain exceptions at the C boundary; LeaseGuard still releases the lease.
    }
    return true;
}

ggml_cpu_moe_lease * ggml_cpu_moe_begin(const ggml_tensor * weight, const ggml_tensor * x,
        const ggml_tensor * ids, const int64_t * usage, int nth) {
    if (!enabled.load(std::memory_order_acquire)) {
        return nullptr;
    }
    ggml_cpu_moe_lease * lease;
    {
        registry & r = providers();
        std::lock_guard<std::mutex> lock(r.mutex);
        auto it = r.weights.find(weight->data);
        if (it == r.weights.end() || it->second.retiring || it->second.lease->active) {
            return nullptr;
        }
        lease = it->second.lease.get();
        lease->active = true;
    }
    // Never hold the registry lock over a callback or an I/O wait. The active
    // weight remains registered until the last worker has finished consuming it.
    try {
        auto & p = lease->provider;
        if (p.prepare(p.opaque, weight, x, ids, usage)) {
            lease->remaining.store(nth, std::memory_order_relaxed);
            return lease;
        }
    } catch (...) {
        // Contain exceptions at the C boundary. CPU weights remain valid.
    }
    release(lease);
    return nullptr;
}

const void * ggml_cpu_moe_read(ggml_cpu_moe_lease * lease, const ggml_tensor * weight, int expert) {
    try {
        auto & p = lease->provider;
        return p.read(p.opaque, weight, expert);
    } catch (...) {
        return nullptr;
    }
}

void ggml_cpu_moe_end(ggml_cpu_moe_lease * lease) {
    if (lease->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        release(lease);
    }
}

bool ggml_cpu_moe_fuse(const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * down) {
    if (!fusion_weights.load(std::memory_order_acquire)) {
        return false;
    }
    ggml_cpu_moe_lease * lease = nullptr;
    {
        registry & r = providers();
        std::lock_guard<std::mutex> lock(r.mutex);
        for (const auto * w : {up->src[0], gate->src[0], down->src[0]}) {
            auto it = r.weights.find(w->data);
            if (it == r.weights.end() || it->second.retiring || (lease && lease != it->second.lease.get())) {
                return false;
            }
            lease = it->second.lease.get();
        }
        if (lease->active || !lease->provider.fuse) {
            return false;
        }
        lease->active = true;
    }
    bool fused = false;
    try {
        const auto & p = lease->provider;
        fused = p.fuse(p.opaque, up, gate, down);
    } catch (...) {
        // Same exception boundary and CPU fallback as prepare().
    }
    release(lease);
    return fused;
}
