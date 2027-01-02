#pragma once

#include "cache.hpp"
#include "ggml-cpu.h"
#include "vulkan/device.hpp"
#include "vulkan/overlap.hpp"

#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

namespace portable_moe {

// Per-model, single-operator lease. No graph storage is written until both
// waves have completed and any first-use comparison has passed.
class VulkanExperts {
    static constexpr size_t staging_mib = 32;
    static constexpr size_t staging_bytes = staging_mib << 20;
    static constexpr size_t max_routed = 256;

    std::unique_ptr<VulkanDot> device_;
    OverlapPolicy partition_;
    std::vector<Matrix> matrices_;
    std::vector<uint32_t> input_;
    std::vector<float> output_;
    std::array<int32_t, max_routed> ids_{};
    std::vector<int64_t> usage_;
    Shape shape_{};
    bool checked_[2]{};
    std::atomic<VulkanMode> mode_{VulkanMode::disabled};
    std::atomic<size_t> allocated_bytes_{0};
    mutable std::mutex stats_mu_;
    Counters::Vulkan stats_;
    uint64_t retired_submissions_ = 0, retired_waits_ = 0, retired_bytes_ = 0;

    static bool supports(const ExpertLayer & l) {
        const auto & p = l.projections;
        if (p.size() != 3 || p[0].type != GGML_TYPE_Q2_K || p[1].type != GGML_TYPE_Q2_K ||
            (p[2].type != GGML_TYPE_Q2_K && p[2].type != GGML_TYPE_Q3_K) ||
            p[0].ne[0] != p[2].ne[1]) return false;
        const auto cols = p[0].ne[0], rows = p[0].ne[1];
        return cols > 0 && rows > 0 && cols <= 65536 && rows <= 65536 &&
               cols % 256 == 0 && rows % 256 == 0 && l.expert_bytes <= staging_bytes / 2;
    }

    // Check real inputs and all routed rows on the first use of each path.
    // The CPU dot kernel is the reference. Slightly different SiLU rounding
    // can move a hidden value across a Q8_K threshold.
    void check(const ExpertLayer & l, Cache & cache, uint32_t early) {
        const auto & p = l.projections;
        const auto dot_up = ggml_get_type_traits_cpu(p[0].type)->vec_dot;
        const auto dot_down = ggml_get_type_traits_cpu(p[2].type)->vec_dot;
        const auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        std::vector<float> hidden(shape_.rows);
        std::vector<uint32_t> q8(ggml_row_size(GGML_TYPE_Q8_K, shape_.rows) / 4);
        double worst = 0;
        for (uint32_t i = 0; i < shape_.n; ++i) {
            const auto * block = cache.get(ids_[early ? partition_.rank(i) : i]);
            if (!block) throw std::runtime_error("missing expert for verification");
            auto project = [&](size_t part, uint32_t row, const void * src) {
                float sum = 0;
                const auto & proj = p[part];
                const auto dot = part == 2 ? dot_down : dot_up;
                dot(int(proj.ne[0]), &sum, 0, block + proj.packed_offset + row * proj.row_bytes,
                    0, src, 0, 1);
                return sum;
            };
            for (uint32_t r = 0; r < shape_.rows; ++r) {
                const float gate = project(1, r, input_.data());
                hidden[r] = project(0, r, input_.data()) * (gate / (1.0f + std::exp(-gate)));
                if (!std::isfinite(hidden[r])) throw std::runtime_error("invalid reference activation");
            }
            quantize(hidden.data(), q8.data(), shape_.rows);
            double err = 0, ref = 0;
            for (uint32_t r = 0; r < shape_.columns; ++r) {
                const double expected = project(2, r, q8.data());
                const double diff = output_[size_t(i) * shape_.columns + r] - expected;
                err += diff * diff;
                ref += expected * expected;
            }
            if (!std::isfinite(err + ref)) throw std::runtime_error("invalid reference projection");
            worst = std::max(worst, std::sqrt(err / std::max(ref, 1e-12)));
        }
        {
            std::lock_guard<std::mutex> lock(stats_mu_);
            ++stats_.checks;
            stats_.max_relative_l2 = std::max(stats_.max_relative_l2, worst);
        }
        if (worst > 0.02) throw std::runtime_error("Vulkan expert verification failed");
        checked_[early != 0] = true;
    }

public:
    // Keep both staging buffers inside the original expert memory budget.
    ProviderOptions configure(const ExpertIndex & index, ProviderOptions options) {
        if (options.vulkan == VulkanMode::disabled || options.cache_mib <= staging_mib ||
            ((options.cache_mib - staging_mib) << 20) / index.max_expert_bytes <=
                index.max_experts + options.prefetch_limit ||
            !std::any_of(index.layers.begin(), index.layers.end(), supports)) return options;
        mode_.store(options.vulkan, std::memory_order_release);
        options.cache_mib -= staging_mib;
        return options;
    }

    bool enabled() const noexcept { return mode_.load(std::memory_order_acquire) != VulkanMode::disabled; }
    void decline() noexcept {
        std::lock_guard<std::mutex> lock(stats_mu_);
        ++stats_.declined;
    }
    Counters::Vulkan counters() const {
        std::lock_guard<std::mutex> lock(stats_mu_);
        return stats_;
    }
    size_t allocated_bytes() const noexcept {
        return allocated_bytes_.load(std::memory_order_acquire);
    }

    // Release optional overlap wave staging while keeping the primary wave warm.
    size_t trim_overlap() noexcept {
        if (!device_) return 0;
        const size_t freed = device_->release_overlap();
        allocated_bytes_.store(device_->allocated_bytes(), std::memory_order_release);
        return freed;
    }

    // Release all Vulkan staging memory and VkDevice under memory pressure while
    // preserving mode_ so later inference may lazily re-initialize if memory recovers.
    size_t reclaim() noexcept {
        size_t before = 0;
        if (device_) {
            before = device_->allocated_bytes();
            const auto u = device_->stats();
            std::lock_guard<std::mutex> lock(stats_mu_);
            retired_submissions_ += u.submissions;
            retired_waits_ += u.waits;
            retired_bytes_ += u.bytes;
        }
        device_.reset();
        allocated_bytes_.store(0, std::memory_order_release);
        shape_ = {};
        checked_[0] = false;
        checked_[1] = false;
        std::vector<Matrix>().swap(matrices_);
        std::vector<uint32_t>().swap(input_);
        std::vector<float>().swap(output_);
        std::vector<int64_t>().swap(usage_);
        return before;
    }

    void disable() noexcept {
        mode_.store(VulkanMode::disabled, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(stats_mu_);
            if (device_) {
                const auto u = device_->stats();
                retired_submissions_ += u.submissions;
                retired_waits_ += u.waits;
                retired_bytes_ += u.bytes;
            }
            ++stats_.errors;
        }
        device_.reset();
        allocated_bytes_.store(0, std::memory_order_release);
        shape_ = {};
        checked_[0] = false;
        checked_[1] = false;
        std::vector<Matrix>().swap(matrices_);
        std::vector<uint32_t>().swap(input_);
        std::vector<float>().swap(output_);
        std::vector<int64_t>().swap(usage_);
    }

    // The ggml matcher already enforces a single contiguous float vector,
    // shared int32 routes, a sole consumer for each intermediate and SwiGLU.
    const int64_t * plan(const ExpertLayer & l, const ggml_tensor * up,
                         const ggml_tensor * gate, const ggml_tensor * down) {
        if (!enabled()) return nullptr;
        const auto & p = l.projections;
        const auto * ids = up->src[2];
        if (!supports(l) || !p[0].matches(up->src[0]) || !p[1].matches(gate->src[0]) ||
            !p[2].matches(down->src[0]) || ids->ne[0] <= 0 || size_t(ids->ne[0]) > max_routed ||
            size_t(ids->ne[0]) > staging_bytes / 2 / l.expert_bytes) return nullptr;
        const Shape s{uint32_t(p[0].ne[0]), uint32_t(p[0].ne[1]), uint32_t(ids->ne[0]),
                      true, p[2].type == GGML_TYPE_Q3_K};
        if (!device_) {
            if (!ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float ||
                !ggml_get_type_traits_cpu(GGML_TYPE_Q2_K)->vec_dot ||
                !ggml_get_type_traits_cpu(p[2].type)->vec_dot ||
                (s.down_q3 && ggml_type_size(GGML_TYPE_Q3_K) != 110) ||
                ggml_type_size(GGML_TYPE_Q8_K) != 292 || ggml_type_size(GGML_TYPE_Q2_K) != 84) return nullptr;
            const uint32_t width = std::max(s.rows, s.columns);
            try {
                device_ = std::make_unique<VulkanDot>(
                    Limits{width, width, s.n, staging_bytes}, kAutoSelectGpu);
                shape_ = s;
                allocated_bytes_.store(device_->allocated_bytes(), std::memory_order_release);
            } catch (...) {
                disable();
                return nullptr;
            }
        }
        if (s.rows != shape_.rows || s.columns != shape_.columns || s.n != shape_.n ||
            s.down_q3 != shape_.down_q3) return nullptr;
        usage_.assign(l.experts, 0);
        std::memcpy(ids_.data(), ids->data, s.n * sizeof(int32_t));
        for (uint32_t i = 0; i < s.n; ++i) {
            if (ids_[i] < 0 || size_t(ids_[i]) >= l.experts) return nullptr;
            ++usage_[size_t(ids_[i])];
        }
        return usage_.data();
    }

    bool execute(const ExpertLayer & l, Cache & cache, const ggml_tensor * x, ggml_tensor * down) {
        if (!device_) return false;
        const auto s = shape_;
        const auto input_bytes = ggml_row_size(GGML_TYPE_Q8_K, s.columns);
        input_.resize(input_bytes / sizeof(uint32_t));
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(
            static_cast<const float *>(x->data), input_.data(), s.columns);
        const uint32_t early = mode_.load(std::memory_order_acquire) == VulkanMode::overlap
            ? partition_.choose(ids_.data(), s.n, l.experts,
                                [&](uint32_t e) { return cache.ready(e); },
                                [&](uint32_t n) {
                                    const bool ok = device_->prepare_overlap(n);
                                    allocated_bytes_.store(device_->allocated_bytes(), std::memory_order_release);
                                    return ok;
                                })
            : 0;
        auto fill = [&](uint32_t start, uint32_t count) {
            matrices_.resize(3 * count);
            for (uint32_t i = 0; i < count; ++i) {
                const size_t id = ids_[early ? partition_.rank(start + i) : i];
                const auto * block = cache.get(id);
                if (!block) throw std::runtime_error("missing routed expert");
                for (uint32_t k = 0; k < 3; ++k) {
                    const auto & p = l.projections[k];
                    matrices_[k * count + i] = {p.file_offset + id * p.bytes, block + p.packed_offset, p.bytes};
                }
            }
        };
        fill(0, early ? early : s.n);
        const Overlap waves{early, [&] { fill(early, s.n - early); }};
        output_.resize(size_t(s.columns) * s.n);
        if (!device_->fused(s, matrices_, input_.data(), input_bytes, output_.data(), output_.size(),
                            early ? &waves : nullptr)) {
            decline();
            return false;
        }
        for (float value : output_) {
            if (!std::isfinite(value)) throw std::runtime_error("non-finite Vulkan expert output");
        }
        if (!checked_[early != 0]) check(l, cache, early);
        const auto u = device_->stats();
        {
            std::lock_guard<std::mutex> lock(stats_mu_);
            stats_.submissions = retired_submissions_ + u.submissions;
            stats_.waits = retired_waits_ + u.waits;
            stats_.bytes = retired_bytes_ + u.bytes;
            ++stats_.fused;
            if (early) {
                ++stats_.split;
                stats_.early_experts += early;
            }
        }
        // Preserve original router ranks for the graph's weighted reduction.
        for (uint32_t i = 0; i < s.n; ++i) {
            const auto rank = early ? partition_.rank(i) : i;
            std::memcpy(static_cast<float *>(down->data) + size_t(rank) * s.columns,
                        output_.data() + size_t(i) * s.columns, s.columns * sizeof(float));
        }
        return true;
    }
};

} // namespace portable_moe
