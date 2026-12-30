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

namespace portable_moe {

struct Provider::Data {
    ExpertIndex index;
#ifdef LLAMA_MOE_PORTABLE_VULKAN
    VulkanExperts gpu;
#endif
    Cache cache;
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
          cache(index, gpu.configure(index, opt)),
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
        for (const auto * weight : bound) ggml_cpu_moe_unregister(weight);
    }

    size_t bind(const llama_model * model) {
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
        if (gpu.enabled()) hooks.fuse = fuse_cb;
#endif
        for (const auto * w : weights) {
            if (!ggml_cpu_moe_register(w, hooks)) {
                for (const auto * previous : bound) ggml_cpu_moe_unregister(previous);
                bound.clear();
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
                d.gpu.decline();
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

} // namespace portable_moe
