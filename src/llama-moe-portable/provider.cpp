#include "provider.hpp"
#include "cache.hpp"
#ifdef LLAMA_MOE_PORTABLE_VULKAN
#include "vulkan_experts.hpp"
#endif

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-model.h"
#include "llama-moe-lookahead-momentum.h"

#include <cmath>
#include <cstring>
#include <mutex>

namespace portable_moe {

struct Provider::Data {
    ExpertIndex index;
#ifdef LLAMA_MOE_PORTABLE_VULKAN
    VulkanExperts gpu;
#endif
    Cache cache;
    mutable std::mutex ctrl_mu;
    std::vector<const ggml_tensor *> bound;
    std::vector<std::vector<float>> routers;
    std::vector<float> input, scores;
    std::vector<int32_t> ranked;
    std::vector<uint32_t> routed, selected;
    std::atomic<uint64_t> fallbacks{0};

    // prepare() is exclusive for this provider. read() only observes these
    // pointers and cache selections until the backend releases the operator.
    const ggml_tensor * current = nullptr;
    const Projection * projection = nullptr;
    size_t layer = SIZE_MAX;
    unsigned seen = 0;

    Data(const char * path, const ProviderOptions & opt)
        : index(path),
#ifdef LLAMA_MOE_PORTABLE_VULKAN
          cache(index, gpu.configure(index, opt), gpu.allocator_proxy()),
#else
          cache(index, opt),
#endif
          routers(index.layers.size()) {
        routed.reserve(index.max_experts);
        selected.reserve(index.max_experts);
    }

    void init_routers(const std::vector<bool> & active) {
        if (!cache.depth()) return;
        // A prediction is a read hint only. Skip unavailable/unsupported
        // routers and keep their CPU mirror separate from the expert budget.
        size_t room = 96u * 1024 * 1024;
        for (const auto & next : index.layers) {
            if (!next.index || !next.router || !active[next.index] || !active[next.index - 1] ||
                next.block - index.layers[next.index - 1].block != 1) continue;
            const auto & p = *next.router;
            if (p.type != GGML_TYPE_F32 || p.bytes > room) continue;
            auto & buf = routers[next.index];
            buf.resize(p.elements);
            if (index.read_router(next.index, buf.data(), p.bytes)) room -= p.bytes;
            else std::vector<float>().swap(buf);
        }
    }

    ~Data() {
        std::lock_guard<std::mutex> lock(ctrl_mu);
        for (const auto * weight : bound) ggml_cpu_moe_unregister(weight);
        bound.clear();
    }

    size_t bind(const llama_model * model) {
        std::lock_guard<std::mutex> lock(ctrl_mu);
        if (!model || !bound.empty()) return 0;
        std::vector<const ggml_tensor *> weights;
        std::vector<bool> active(index.layers.size(), false);
        size_t last = 0;
        for (const auto & l : index.layers) {
            const size_t start = weights.size();
            for (const auto & p : l.projections) {
                const auto * w = model->get_tensor(p.name.c_str());
                if (!w) continue;
                // CPU_Mapped and CPU use distinct buffer types. Both expose
                // ordinary host bytes and both currently have a null device.
                if (!p.matches(w) || !w->data || w->view_src || !w->buffer ||
                    !ggml_backend_buffer_is_host(w->buffer)) {
                    return 0; // unrecognized placement or a transformed projection
                }
                auto * dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
                if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) return 0;
                weights.push_back(w);
            }
            // A standard GGUF can also contain an inactive prediction head.
            // Skip complete absent layers, never a partially loaded projection set.
            if (weights.size() == start) continue;
            if (weights.size() - start != l.projections.size()) return 0;
            active[l.index] = true;
            last = l.index;
        }
        if (weights.empty()) return 0;
        cache.set_last_layer(last);
        init_routers(active);
        bound.reserve(weights.size());
        ggml_cpu_moe_provider hooks{this, prepare_cb, read_cb, nullptr};
#ifdef LLAMA_MOE_PORTABLE_VULKAN
        bool initialized_gpu = false;
        if (gpu.enabled()) {
            const uint32_t hparams_routed = model->hparams.n_expert_used;
            if (hparams_routed <= VulkanExperts::max_routed) {
                // Eagerly initialize VulkanDot and bind the UMA BDA allocator
                // before prefill can warm Cache::slots_ on CPU heap.
                initialized_gpu = gpu.ensure_device(hparams_routed);
                if (initialized_gpu) hooks.fuse = fuse_cb;
            }
        }
#endif
        for (const auto * w : weights) {
            if (!ggml_cpu_moe_register(w, hooks)) {
                for (const auto * previous : bound) ggml_cpu_moe_unregister(previous);
                bound.clear();
#ifdef LLAMA_MOE_PORTABLE_VULKAN
                if (initialized_gpu) (void) gpu.reclaim();
#endif
                return 0;
            }
            bound.push_back(w);
        }
        return bound.size();
    }

    // The previous layer's input approximates the next router input. The
    // original graph always computes the true route.
    void predict(size_t next, const ggml_tensor * x, int64_t top_k) {
        if (next >= routers.size() || routers[next].empty() || !cache.depth() ||
            !x || !x->data || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
            x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || top_k <= 0) return;
        const auto & l = index.layers[next];
        if (x->ne[0] != l.router->ne[0]) return;

        const size_t d = size_t(x->ne[0]);
        input.resize(d);
        std::memcpy(input.data(), x->data, d * sizeof(float));
        scores.resize(l.experts);
        for (size_t e = 0; e < l.experts; ++e) {
            const float * row = routers[next].data() + e * d;
            float accum[8]{};
            size_t i = 0;
            for (; i + 8 <= d; i += 8) {
                for (size_t j = 0; j < 8; ++j) accum[j] += row[i+j] * input[i+j];
            }
            for (size_t j = 0; i < d; ++i, ++j) accum[j] += row[i] * input[i];
            float score = 0;
            for (float value : accum) score += value;
            if (!std::isfinite(score)) return;
            scores[e] = score;
        }
        ranked.resize(std::min(size_t(top_k), l.experts));
        llama_moe::extract_topk_indices_f32(scores.data(), int32_t(l.experts),
                                            int32_t(ranked.size()), ranked.data());
        cache.prefetch(next, ranked);
    }

    bool prepare(const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids,
                 const int64_t * usage) {
        current = nullptr;
        size_t l, part;
        if (!w || !ids || !usage || ids->type != GGML_TYPE_I32 ||
            !index.find(w->name, l, part)) return false;
        const auto & block = index.layers[l];
        const auto & p = block.projections[part];
        if (!p.matches(w) || w->view_src) return false;
        routed.clear();
        for (size_t e = 0; e < block.experts; ++e) if (usage[e] > 0) routed.push_back(uint32_t(e));
        if (routed.empty()) return false;

        // Share one set of loaded experts across gate/up/down for this route.
        if (layer != l || (seen & (1u << part)) || selected != routed) {
            const bool decode = ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1;
#ifdef LLAMA_MOE_PORTABLE_VULKAN
            // Re-ensure VulkanDot & UMA BDA allocator before Cache allocates
            // any slots (e.g., on the first prefill following pressure reclaim()).
            if (gpu.enabled() && !gpu.has_device() &&
                ids->ne[0] > 0 && size_t(ids->ne[0]) <= VulkanExperts::max_routed) {
                (void) gpu.ensure_device(uint32_t(ids->ne[0]));
            }
#endif
            cache.prepare(l, routed, usage, decode);
            layer = l;
            seen = 0;
            selected = routed;
            if (decode && p.part != "down") predict(l + 1, x, ids->ne[0]);
        }
        seen |= 1u << part;
        current = w;
        projection = &p;
        return true;
    }

#ifdef LLAMA_MOE_PORTABLE_VULKAN
    static bool fuse_cb(void * opaque, const ggml_tensor * up, const ggml_tensor * gate,
                        ggml_tensor * down) noexcept {
        auto & d = *static_cast<Data *>(opaque);
        if (!d.gpu.enabled()) return false;
        try {
            const auto * w = up->src[0];
            size_t l, part;
            if (!d.index.find(w->name, l, part) || part != 0) return false;
            const auto & block = d.index.layers[l];
            const auto * usage = d.gpu.plan(block, up, gate, down);
            if (!usage || !d.prepare(w, up->src[1], up->src[2], usage)) {
                if (d.gpu.enabled()) d.gpu.decline();
                return false;
            }
            // On a declined dispatch the original CPU projections can reuse
            // the already pinned inputs. Never publish partially computed rows.
            d.seen = 0;
            if (!d.gpu.execute(block, d.cache, up->src[1], down)) return false;
            d.seen = 7;
            return true;
        } catch (...) {
            d.gpu.disable();
            d.layer = SIZE_MAX;
            return false;
        }
    }
#endif

    void reset_operator_state() noexcept {
        current = nullptr;
        projection = nullptr;
        layer = SIZE_MAX;
        seen = 0;
        selected.clear();
    }

    void shrink_transient_buffers() noexcept {
        std::vector<float>().swap(input);
        std::vector<float>().swap(scores);
        std::vector<int32_t>().swap(ranked);
        std::vector<uint32_t>().swap(routed);
        std::vector<uint32_t>().swap(selected);
    }

    size_t gpu_allocated_bytes() const noexcept {
#ifdef LLAMA_MOE_PORTABLE_VULKAN
        return gpu.allocated_bytes();
#else
        return 0;
#endif
    }

    size_t allocated_bytes() const noexcept {
        return cache.allocated_bytes() + gpu_allocated_bytes();
    }

    template <typename Fn>
    bool run_exclusive(Fn && fn) noexcept {
        try {
            std::lock_guard<std::mutex> lock(ctrl_mu);
            if (bound.empty()) {
                fn();
                return true;
            }
            auto trampoline = [](void * ctx) {
                (*static_cast<Fn *>(ctx))();
            };
            // Never bypass ggml-cpu lease mutual exclusion when weights are bound.
            return ggml_cpu_moe_run_exclusive(this, trampoline, &fn);
        } catch (...) {
            // Never propagate exceptions out of pressure-reclaim paths.
            return false;
        }
    }

    TrimStats trim_to_bytes_exclusive(size_t target_bytes) noexcept {
        TrimStats out{};
        run_exclusive([&]() noexcept {
            const size_t vk_before = gpu_allocated_bytes();
            reset_operator_state();
            size_t vk_reclaimed = 0;
            size_t vk_after = vk_before;
            if (target_bytes == 0) {
                // Reclaim CPU/UMA cache blocks before tearing down VkDevice so
                // zero-copy Vulkan blocks release cleanly ahead of DeviceCore.
                out = cache.reclaim();
                shrink_transient_buffers();
#ifdef LLAMA_MOE_PORTABLE_VULKAN
                vk_reclaimed = gpu.reclaim();
                vk_after = gpu.allocated_bytes();
#endif
            } else {
#ifdef LLAMA_MOE_PORTABLE_VULKAN
                const size_t total_before = cache.allocated_bytes() + vk_before;
                if (vk_before > 0 && (total_before > target_bytes || vk_before > target_bytes)) {
                    vk_reclaimed += gpu.trim_overlap();
                    vk_after = gpu.allocated_bytes();
                    if (vk_after > target_bytes && !gpu.zero_copy_enabled()) {
                        vk_reclaimed += gpu.reclaim();
                        vk_after = gpu.allocated_bytes();
                    }
                }
#endif
                const size_t cpu_target = (target_bytes > vk_after) ? (target_bytes - vk_after) : 0;
                out = cache.trim_to_bytes(cpu_target);
#ifdef LLAMA_MOE_PORTABLE_VULKAN
                if (out.bytes_after + vk_after > target_bytes && vk_after > 0) {
                    vk_reclaimed += gpu.reclaim();
                    vk_after = gpu.allocated_bytes();
                }
#endif
            }
            out.vulkan_reclaimed = vk_reclaimed;
            out.bytes_before = out.bytes_before + vk_before;
            out.bytes_after = out.bytes_after + vk_after;
            out.reclaimed_bytes = out.cpu_reclaimed + out.vulkan_reclaimed;
        });
        return out;
    }

    TrimStats trim_level_exclusive(TrimLevel level) noexcept {
        if (level == TrimLevel::critical) {
            return trim_to_bytes_exclusive(0);
        }
        TrimStats out{};
        run_exclusive([&]() noexcept {
            const size_t vk_before = gpu_allocated_bytes();
            reset_operator_state();
            size_t vk_reclaimed = 0;
            size_t vk_after = vk_before;
#ifdef LLAMA_MOE_PORTABLE_VULKAN
            // In zero-copy UMA mode, Cache blocks own the VkDeviceMemory directly
            // (trimmed below); keep the primary VkDevice alive on low trim so
            // surviving resident slots stay zero-copy without staging fallback.
            if (level == TrimLevel::low && !gpu.zero_copy_enabled()) {
                vk_reclaimed = gpu.reclaim();
            } else {
                vk_reclaimed = gpu.trim_overlap();
            }
            vk_after = gpu.allocated_bytes();
#endif
            out = cache.trim(level);
            out.vulkan_reclaimed = vk_reclaimed;
            out.bytes_before = out.bytes_before + vk_before;
            out.bytes_after = out.bytes_after + vk_after;
            out.reclaimed_bytes = out.cpu_reclaimed + out.vulkan_reclaimed;
        });
        return out;
    }

    TrimStats trim_ratio_exclusive(double keep_ratio) noexcept {
        if (!(keep_ratio > 0.0)) {
            return trim_to_bytes_exclusive(0);
        }
        TrimStats out{};
        run_exclusive([&]() noexcept {
            const size_t cpu_before = cache.allocated_bytes();
            const size_t vk_before = gpu_allocated_bytes();
            const size_t total_before = cpu_before + vk_before;
            if (keep_ratio >= 1.0) {
                out.bytes_before = total_before;
                out.bytes_after = total_before;
                out.slots_remaining = cache.allocated_slots();
                return;
            }
            if (total_before == 0) {
                // Cancel any unstarted quiescent jobs even if nothing is allocated yet.
                out = cache.trim_to_bytes(0);
                return;
            }
            const size_t target = static_cast<size_t>(std::floor(static_cast<double>(total_before) * keep_ratio));
            reset_operator_state();
            size_t vk_reclaimed = 0;
            size_t vk_after = vk_before;
            if (target == 0) {
                out = cache.reclaim();
                shrink_transient_buffers();
#ifdef LLAMA_MOE_PORTABLE_VULKAN
                vk_reclaimed = gpu.reclaim();
                vk_after = gpu.allocated_bytes();
#endif
            } else {
#ifdef LLAMA_MOE_PORTABLE_VULKAN
                if (vk_before > 0) {
                    vk_reclaimed += gpu.trim_overlap();
                    vk_after = gpu.allocated_bytes();
                    if (vk_after > target && !gpu.zero_copy_enabled()) {
                        vk_reclaimed += gpu.reclaim();
                        vk_after = gpu.allocated_bytes();
                    }
                }
#endif
                const size_t cpu_target = (target > vk_after) ? (target - vk_after) : 0;
                out = cache.trim_to_bytes(cpu_target);
#ifdef LLAMA_MOE_PORTABLE_VULKAN
                if (out.bytes_after + vk_after > target && vk_after > 0) {
                    vk_reclaimed += gpu.reclaim();
                    vk_after = gpu.allocated_bytes();
                }
#endif
            }
            out.vulkan_reclaimed = vk_reclaimed;
            out.bytes_before = out.bytes_before + vk_before;
            out.bytes_after = out.bytes_after + vk_after;
            out.reclaimed_bytes = out.cpu_reclaimed + out.vulkan_reclaimed;
        });
        return out;
    }

    static bool prepare_cb(void * opaque, const ggml_tensor * w, const ggml_tensor * x,
                           const ggml_tensor * ids, const int64_t * usage) noexcept {
        auto & data = *static_cast<Data *>(opaque);
        try {
            if (data.prepare(w, x, ids, usage)) return true;
        } catch (...) {
            data.layer = SIZE_MAX;
        }
        ++data.fallbacks;
        return false;
    }

    static const void * read_cb(void * opaque, const ggml_tensor * w, int expert) noexcept {
        auto & data = *static_cast<Data *>(opaque);
        try {
            if (data.current == w && expert >= 0) {
                const auto * base = data.cache.get(size_t(expert));
                if (base) return base + data.projection->packed_offset;
            }
        } catch (...) { /* use the original tensor on any cache failure */ }
        ++data.fallbacks;
        return nullptr;
    }
};

Provider::Provider(const char * path, const ProviderOptions & options) : data_(new Data(path, options)) {}
Provider::~Provider() = default;

size_t Provider::bind(const llama_model * model) {
    return data_->bind(model);
}

Counters Provider::counters() const {
    auto result = data_->cache.counters();
    result.fallbacks = data_->fallbacks.load();
#ifdef LLAMA_MOE_PORTABLE_VULKAN
    result.gpu = data_->gpu.counters();
#endif
    return result;
}

bool Provider::vulkan_zero_copy_enabled() const noexcept {
#ifdef LLAMA_MOE_PORTABLE_VULKAN
    return data_ && data_->gpu.zero_copy_enabled();
#else
    return false;
#endif
}

size_t Provider::allocated_bytes() const noexcept {
    return data_ ? data_->allocated_bytes() : 0;
}

TrimStats Provider::trim_to_bytes(size_t target_bytes) noexcept {
    return data_ ? data_->trim_to_bytes_exclusive(target_bytes) : TrimStats{};
}

TrimStats Provider::trim_ratio(double keep_ratio) noexcept {
    return data_ ? data_->trim_ratio_exclusive(keep_ratio) : TrimStats{};
}

TrimStats Provider::trim(TrimLevel level) noexcept {
    return data_ ? data_->trim_level_exclusive(level) : TrimStats{};
}

TrimStats Provider::reclaim() noexcept {
    return data_ ? data_->trim_to_bytes_exclusive(0) : TrimStats{};
}

} // namespace portable_moe
