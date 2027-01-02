#pragma once

#include "block_pool.hpp"
#include "cache.hpp"
#include "ggml-cpu.h"
#include "vulkan/device.hpp"
#include "vulkan/overlap.hpp"

#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <set>
#include <tuple>

namespace portable_moe {

// Per-model, single-operator lease. No graph storage is written until both
// waves have completed and any first-use comparison has passed.
class VulkanExperts {
    static constexpr size_t default_staging_mib = 32;
    static constexpr size_t large_staging_mib = 64;
    static constexpr size_t max_routed_cap = 256;
    static constexpr size_t q8k_block_bytes = 292;
    static constexpr size_t q80_aligned_block_bytes = 320; // 8 * (float d + 32 int8 + int32 bsum)

    // Thread-safe proxy given to Cache so background workers allocate zero-copy
    // UMA blocks whenever VulkanDot is live with BDA enabled, and fall back
    // cleanly to CPU heap before init or after reclaim/disable.
    struct AllocProxy final : public BlockAllocator {
        mutable std::mutex mu;
        std::shared_ptr<BlockAllocator> inner;

        void set(std::shared_ptr<BlockAllocator> next) noexcept {
            std::lock_guard<std::mutex> lock(mu);
            inner = std::move(next);
        }

        BlockAllocation allocate(size_t bytes) noexcept override {
            std::shared_ptr<BlockAllocator> ref;
            {
                std::lock_guard<std::mutex> lock(mu);
                ref = inner;
            }
            return ref ? ref->allocate(bytes) : BlockAllocation{};
        }
    };

    std::unique_ptr<VulkanDot> device_;
    std::shared_ptr<AllocProxy> alloc_proxy_ = std::make_shared<AllocProxy>();
    OverlapPolicy partition_;
    std::vector<Matrix> matrices_;
    std::vector<uint32_t> input_;
    std::vector<uint8_t> raw_q8_0_;
    std::vector<float> output_;
    std::array<int32_t, max_routed_cap> ids_{};
    std::vector<int64_t> usage_;
    Shape shape_{};
    uint32_t max_dim_ = 0;
    uint32_t max_n_ = 0;
    uint32_t default_routed_ = 0;
    size_t staging_bytes_ = default_staging_mib << 20;
    std::set<std::tuple<QuantType, QuantType, bool>> checked_;
    std::atomic<VulkanMode> mode_{VulkanMode::disabled};
    std::atomic<bool> zero_copy_{false};
    std::atomic<size_t> allocated_bytes_{0};
    mutable std::mutex stats_mu_;
    Counters::Vulkan stats_;
    uint64_t retired_submissions_ = 0, retired_waits_ = 0, retired_bytes_ = 0;
    uint64_t retired_zero_copy_dispatches_ = 0;

    static bool map_quant(ggml_type t, QuantType & out) noexcept {
        switch (t) {
            case GGML_TYPE_Q2_K: out = QuantType::q2_k; return true;
            case GGML_TYPE_Q3_K: out = QuantType::q3_k; return true;
            case GGML_TYPE_Q4_K: out = QuantType::q4_k; return true;
            case GGML_TYPE_Q5_K: out = QuantType::q5_k; return true;
            case GGML_TYPE_Q6_K: out = QuantType::q6_k; return true;
            case GGML_TYPE_Q4_0: out = QuantType::q4_0; return true;
            default: return false;
        }
    }

    static bool verify_type_size(ggml_type t) noexcept {
        switch (t) {
            case GGML_TYPE_Q2_K: return ggml_type_size(t) == 84;
            case GGML_TYPE_Q3_K: return ggml_type_size(t) == 110;
            case GGML_TYPE_Q4_K: return ggml_type_size(t) == 144;
            case GGML_TYPE_Q5_K: return ggml_type_size(t) == 176;
            case GGML_TYPE_Q6_K: return ggml_type_size(t) == 210;
            case GGML_TYPE_Q4_0: return ggml_type_size(t) == 18;
            default: return false;
        }
    }

    static bool supports(const ExpertLayer & l) {
        const auto & p = l.projections;
        QuantType up_q{}, dn_q{};
        if (p.size() != 3 || p[0].type != p[1].type ||
            !map_quant(p[0].type, up_q) || !map_quant(p[2].type, dn_q) ||
            p[0].ne[0] != p[2].ne[1]) return false;
        const auto cols = p[0].ne[0], rows = p[0].ne[1];
        return cols > 0 && rows > 0 && cols <= 65536 && rows <= 65536 &&
               cols % 256 == 0 && rows % 256 == 0;
    }

    void quantize_input(const float * src, uint32_t cols, QuantType qt) {
        if (qt == QuantType::q4_0) {
            const size_t nb = cols / 32;
            raw_q8_0_.resize(ggml_row_size(GGML_TYPE_Q8_0, cols));
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(src, raw_q8_0_.data(), cols);
            input_.resize(nb * 10);
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t * blk = raw_q8_0_.data() + i * 34;
                uint16_t dh = 0;
                std::memcpy(&dh, blk, 2);
                const float d = ggml_fp16_to_fp32(dh);
                uint32_t * dst = input_.data() + i * 10;
                std::memcpy(dst, &d, 4);
                std::memcpy(dst + 1, blk + 2, 32);
                int32_t bs = 0;
                const auto * qs = reinterpret_cast<const int8_t *>(blk + 2);
                for (int j = 0; j < 32; ++j) bs += qs[j];
                dst[9] = uint32_t(bs);
            }
        } else {
            const size_t input_bytes = ggml_row_size(GGML_TYPE_Q8_K, cols);
            input_.resize(input_bytes / sizeof(uint32_t));
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(src, input_.data(), cols);
        }
    }

    // Check real inputs and all routed rows on the first use of each (up, down, split) path.
    // The CPU dot kernel is the reference. Slightly different SiLU rounding
    // can move a hidden value across a quantization threshold.
    void check(const ExpertLayer & l, Cache & cache, uint32_t early) {
        const auto & p = l.projections;
        const auto * traits_up = ggml_get_type_traits_cpu(p[0].type);
        const auto * traits_dn = ggml_get_type_traits_cpu(p[2].type);
        const auto dot_up = traits_up->vec_dot;
        const auto dot_down = traits_dn->vec_dot;
        const ggml_type up_act_type = traits_up->vec_dot_type;
        const ggml_type dn_act_type = traits_dn->vec_dot_type;
        const auto quant_dn = ggml_get_type_traits_cpu(dn_act_type)->from_float;
        const void * up_src = (up_act_type == GGML_TYPE_Q8_0)
            ? static_cast<const void *>(raw_q8_0_.data())
            : static_cast<const void *>(input_.data());

        std::vector<float> hidden(shape_.rows);
        std::vector<uint8_t> q_hid(ggml_row_size(dn_act_type, shape_.rows));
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
                const float gate = project(1, r, up_src);
                hidden[r] = project(0, r, up_src) * (gate / (1.0f + std::exp(-gate)));
                if (!std::isfinite(hidden[r])) throw std::runtime_error("invalid reference activation");
            }
            quant_dn(hidden.data(), q_hid.data(), shape_.rows);
            double err = 0, ref = 0;
            for (uint32_t r = 0; r < shape_.columns; ++r) {
                const double expected = project(2, r, q_hid.data());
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
        checked_.emplace(shape_.up_type, shape_.down_type, early != 0);
    }

public:
    static constexpr size_t max_routed = max_routed_cap;

    VulkanExperts() = default;
    VulkanExperts(const VulkanExperts &) = delete;
    VulkanExperts & operator=(const VulkanExperts &) = delete;
    ~VulkanExperts() {
        if (alloc_proxy_) alloc_proxy_->set(nullptr);
    }

    // Keep staging buffers inside the original expert memory budget when needed.
    ProviderOptions configure(const ExpertIndex & index, ProviderOptions options) {
        if (options.vulkan == VulkanMode::disabled) return options;
        uint32_t max_d = 0;
        bool any_supported = false;
        for (const auto & l : index.layers) {
            if (!supports(l)) continue;
            any_supported = true;
            max_d = std::max<uint32_t>(max_d, uint32_t(std::max(l.projections[0].ne[0], l.projections[0].ne[1])));
        }
        if (!any_supported) return options;

        size_t smib = default_staging_mib;
        if (options.cache_mib >= 128 && index.max_expert_bytes > (2u << 20)) {
            smib = large_staging_mib;
        }
        if (options.cache_mib <= smib ||
            ((options.cache_mib - smib) << 20) / index.max_expert_bytes <=
                index.max_experts + options.prefetch_limit) {
            return options;
        }
        staging_bytes_ = smib << 20;
        max_dim_ = max_d;
        default_routed_ = uint32_t(std::min<size_t>(std::max<size_t>(index.max_experts, 1), 32));
        mode_.store(options.vulkan, std::memory_order_release);
        options.cache_mib -= smib;
        return options;
    }

    std::shared_ptr<BlockAllocator> allocator_proxy() const noexcept { return alloc_proxy_; }

    bool enabled() const noexcept { return mode_.load(std::memory_order_acquire) != VulkanMode::disabled; }
    bool has_device() const noexcept { return device_ != nullptr; }
    bool zero_copy_enabled() const noexcept { return zero_copy_.load(std::memory_order_acquire); }

    // Eagerly initialize VulkanDot and publish the UMA BDA BlockAllocator to
    // alloc_proxy_ before Cache allocates any slots (e.g., during multi-token
    // prefill prior to the first decode fuse_cb, or on re-warm after reclaim()).
    bool ensure_device(uint32_t routed_hint = 0, uint32_t min_dim = 0) noexcept {
        if (!enabled()) return false;
        if (routed_hint > 0 && routed_hint <= max_routed) {
            default_routed_ = routed_hint;
        }
        if (device_) return true;
        const uint32_t width = std::max(max_dim_, min_dim);
        const uint32_t routed = (routed_hint > 0 && routed_hint <= max_routed)
            ? routed_hint
            : default_routed_;
        if (width == 0 || routed == 0 || routed > max_routed) return false;
        try {
            device_ = std::make_unique<VulkanDot>(
                Limits{width, width, routed, staging_bytes_}, kAutoSelectGpu);
            max_dim_ = width;
            max_n_ = routed;
            alloc_proxy_->set(device_->block_allocator());
            zero_copy_.store(device_->zero_copy_enabled(), std::memory_order_release);
            allocated_bytes_.store(device_->allocated_bytes(), std::memory_order_release);
            return true;
        } catch (...) {
            disable();
            return false;
        }
    }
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
    // preserving mode_ so later inference may re-initialize if memory recovers.
    size_t reclaim() noexcept {
        alloc_proxy_->set(nullptr);
        zero_copy_.store(false, std::memory_order_release);
        size_t before = 0;
        if (device_) {
            before = device_->allocated_bytes();
            const auto u = device_->stats();
            std::lock_guard<std::mutex> lock(stats_mu_);
            retired_submissions_ += u.submissions;
            retired_waits_ += u.waits;
            retired_bytes_ += u.bytes;
            retired_zero_copy_dispatches_ += u.zero_copy_dispatches;
        }
        device_.reset();
        allocated_bytes_.store(0, std::memory_order_release);
        shape_ = {};
        max_n_ = 0;
        checked_.clear();
        std::vector<Matrix>().swap(matrices_);
        std::vector<uint32_t>().swap(input_);
        std::vector<uint8_t>().swap(raw_q8_0_);
        std::vector<float>().swap(output_);
        std::vector<int64_t>().swap(usage_);
        return before;
    }

    void disable() noexcept {
        mode_.store(VulkanMode::disabled, std::memory_order_release);
        alloc_proxy_->set(nullptr);
        zero_copy_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lock(stats_mu_);
            if (device_) {
                const auto u = device_->stats();
                retired_submissions_ += u.submissions;
                retired_waits_ += u.waits;
                retired_bytes_ += u.bytes;
                retired_zero_copy_dispatches_ += u.zero_copy_dispatches;
            }
            ++stats_.errors;
        }
        device_.reset();
        allocated_bytes_.store(0, std::memory_order_release);
        shape_ = {};
        max_n_ = 0;
        default_routed_ = 0;
        checked_.clear();
        std::vector<Matrix>().swap(matrices_);
        std::vector<uint32_t>().swap(input_);
        std::vector<uint8_t>().swap(raw_q8_0_);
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
        QuantType up_q{}, dn_q{};
        if (!supports(l) || !map_quant(p[0].type, up_q) || !map_quant(p[2].type, dn_q) ||
            !p[0].matches(up->src[0]) || !p[1].matches(gate->src[0]) ||
            !p[2].matches(down->src[0]) || ids->ne[0] <= 0 || size_t(ids->ne[0]) > max_routed) {
            return nullptr;
        }
        const Shape s{uint32_t(p[0].ne[0]), uint32_t(p[0].ne[1]), uint32_t(ids->ne[0]), true, up_q, dn_q};
        const auto * t_up = ggml_get_type_traits_cpu(p[0].type);
        const auto * t_dn = ggml_get_type_traits_cpu(p[2].type);
        if (!t_up || !t_dn || !t_up->vec_dot || !t_dn->vec_dot ||
            !ggml_get_type_traits_cpu(t_up->vec_dot_type)->from_float ||
            !ggml_get_type_traits_cpu(t_dn->vec_dot_type)->from_float ||
            !verify_type_size(p[0].type) || !verify_type_size(p[2].type) ||
            ggml_type_size(GGML_TYPE_Q8_K) != q8k_block_bytes ||
            ggml_type_size(GGML_TYPE_Q8_0) != 34) {
            return nullptr;
        }
        if (!device_ && !ensure_device(s.n, std::max(s.rows, s.columns))) {
            return nullptr;
        }
        if (s.rows > max_dim_ || s.columns > max_dim_ || s.n > max_n_) return nullptr;
        // Without UMA zero-copy BDA, the wave staging buffer must fit all routed experts.
        if (!device_->zero_copy_enabled() &&
            size_t(ids->ne[0]) > staging_bytes_ / 2 / l.expert_bytes) {
            return nullptr;
        }
        shape_ = s;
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
        quantize_input(static_cast<const float *>(x->data), s.columns, s.up_type);
        const size_t act_bytes = input_.size() * sizeof(uint32_t);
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
                const auto view = cache.get_view(id);
                if (!view.bytes) throw std::runtime_error("missing routed expert");
                for (uint32_t k = 0; k < 3; ++k) {
                    const auto & p = l.projections[k];
                    const uint64_t addr = view.gpu_addr ? (view.gpu_addr + p.packed_offset) : 0;
                    matrices_[k * count + i] = {
                        p.file_offset + id * p.bytes,
                        view.bytes + p.packed_offset,
                        p.bytes,
                        addr,
                        view.device_gen,
                    };
                }
            }
        };
        fill(0, early ? early : s.n);
        const Overlap waves{early, [&] { fill(early, s.n - early); }};
        output_.resize(size_t(s.columns) * s.n);
        const bool ok = device_->fused(s, matrices_, input_.data(), act_bytes,
                                       output_.data(), output_.size(),
                                       early ? &waves : nullptr);
        allocated_bytes_.store(device_->allocated_bytes(), std::memory_order_release);
        if (!ok) {
            decline();
            return false;
        }
        for (float value : output_) {
            if (!std::isfinite(value)) throw std::runtime_error("non-finite Vulkan expert output");
        }
        if (!checked_.count({s.up_type, s.down_type, early != 0})) check(l, cache, early);
        const auto u = device_->stats();
        {
            std::lock_guard<std::mutex> lock(stats_mu_);
            stats_.submissions = retired_submissions_ + u.submissions;
            stats_.waits = retired_waits_ + u.waits;
            stats_.bytes = retired_bytes_ + u.bytes;
            stats_.zero_copy_dispatches = retired_zero_copy_dispatches_ + u.zero_copy_dispatches;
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
