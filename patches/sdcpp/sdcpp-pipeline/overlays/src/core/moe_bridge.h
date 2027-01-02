#ifndef __SD_CORE_MOE_BRIDGE_H__
#define __SD_CORE_MOE_BRIDGE_H__

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "ggml.h"
#include "sd_moe_provider.h"

namespace sd::moe {

inline bool mul_size_t(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    *out = a * b;
    return true;
}

inline std::string canonicalize_layer_path(const std::string& raw_prefix) {
    static constexpr const char* kLlmPrefix         = "text_encoders.llm.";
    static constexpr size_t kLlmPrefixLen           = 18;
    static constexpr const char* kModelLayersPrefix = "model.layers.";
    static constexpr size_t kModelLayersPrefixLen   = 13;
    if (raw_prefix.size() > kLlmPrefixLen &&
        raw_prefix.compare(0, kLlmPrefixLen, kLlmPrefix) == 0) {
        return raw_prefix;
    }
    if (raw_prefix.size() > kModelLayersPrefixLen &&
        raw_prefix.compare(0, kModelLayersPrefixLen, kModelLayersPrefix) == 0) {
        return std::string(kLlmPrefix) + raw_prefix;
    }
    return raw_prefix;
}

struct LayerBinding {
    std::string component;
    std::string layer_path;
    std::string gate_name;
    std::string up_name;
    std::string down_name;
    const ggml_tensor* gate_param = nullptr;
    const ggml_tensor* up_param   = nullptr;
    const ggml_tensor* down_param = nullptr;
    uint64_t handle               = 0;
    uint64_t generation           = 0;
    uint32_t hidden               = 0;
    uint32_t intermediate         = 0;
    uint32_t num_experts          = 0;
    uint32_t top_k                = 0;
};

struct CallRecord {
    std::shared_ptr<struct BindingTable> table;
    LayerBinding binding;
    uint64_t request_id = 0;
};

struct BindingTable : std::enable_shared_from_this<BindingTable> {
    sd_moe_config_t config{};
    bool provider_validated = false;
    mutable std::mutex mutex;
    uint64_t generation    = 1;
    uint64_t request_depth = 0;
    std::atomic<uint64_t> next_request_id{1};
    std::atomic<uint64_t> active_request_id{0};
    std::atomic<int32_t>  first_error{SD_MOE_OK};
    std::atomic<uint64_t> provider_calls{0};

    std::unordered_map<const ggml_tensor*, LayerBinding> by_down_param;
    std::unordered_set<const ggml_tensor*> claimed_params;
    std::vector<std::shared_ptr<CallRecord>> active_call_records;

    static bool validate_config(const sd_moe_config_t* cfg) {
        if (cfg == nullptr) {
            return false;
        }
        if (cfg->mode != SD_MOE_MODE_AUTO && cfg->mode != SD_MOE_MODE_REQUIRED) {
            return false;
        }
        if (cfg->reserved != 0) {
            return false;
        }
        if (cfg->provider == nullptr) {
            return false;
        }
        // Check abi_version and struct_bytes before reading any callback fields.
        if (cfg->provider->abi_version != SD_MOE_ABI_VERSION ||
            cfg->provider->struct_bytes < sizeof(sd_moe_provider_v1)) {
            return false;
        }
        return cfg->provider->prepare != nullptr &&
               cfg->provider->run != nullptr &&
               cfg->provider->release != nullptr;
    }

    bool init(const sd_moe_config_t& cfg) {
        if (!validate_config(&cfg)) {
            config             = {};
            provider_validated = false;
            return false;
        }
        config             = cfg;
        provider_validated = true;
        return true;
    }

    bool enabled() const {
        return provider_validated &&
               config.mode != SD_MOE_MODE_OFF &&
               config.provider != nullptr;
    }

    bool required() const {
        return config.mode == SD_MOE_MODE_REQUIRED;
    }

    uint64_t begin_request() {
        std::lock_guard<std::mutex> lock(mutex);
        const uint64_t rid = next_request_id.fetch_add(1, std::memory_order_relaxed);
        request_depth++;
        active_request_id.store(rid, std::memory_order_release);
        if (request_depth == 1) {
            first_error.store(SD_MOE_OK, std::memory_order_release);
            active_call_records.clear();
        }
        return rid;
    }

    void end_request(uint64_t rid) {
        std::lock_guard<std::mutex> lock(mutex);
        if (rid != 0) {
            active_call_records.erase(
                std::remove_if(active_call_records.begin(),
                               active_call_records.end(),
                               [rid](const std::shared_ptr<CallRecord>& rec) {
                                   return rec == nullptr || rec->request_id == rid;
                               }),
                active_call_records.end());
        }
        if (request_depth > 0) {
            request_depth--;
        }
        uint64_t expected = rid;
        active_request_id.compare_exchange_strong(expected, 0, std::memory_order_acq_rel);
        if (request_depth == 0) {
            active_call_records.clear();
            active_request_id.store(0, std::memory_order_release);
        }
    }

    void cancel_active_request() {
        const uint64_t rid = active_request_id.load(std::memory_order_acquire);
        if (rid == 0) {
            return;
        }
        record_error(SD_MOE_CANCELLED);
        if (provider_validated && config.provider != nullptr && config.provider->cancel != nullptr) {
            config.provider->cancel(config.session, rid);
        }
    }

    void record_error(int32_t status) {
        if (status == SD_MOE_OK) return;
        int32_t expected = SD_MOE_OK;
        first_error.compare_exchange_strong(expected, status, std::memory_order_acq_rel);
    }

    int32_t last_error() const {
        return first_error.load(std::memory_order_acquire);
    }

    bool lookup(const ggml_tensor* down_param, LayerBinding* out) const {
        if (!down_param) return false;
        std::lock_guard<std::mutex> lock(mutex);
        auto it = by_down_param.find(down_param);
        if (it == by_down_param.end()) return false;
        if (out) *out = it->second;
        return true;
    }

    bool is_claimed_param(const ggml_tensor* tensor) const {
        if (!tensor) return false;
        std::lock_guard<std::mutex> lock(mutex);
        return claimed_params.find(tensor) != claimed_params.end();
    }

    std::shared_ptr<CallRecord> make_call_record(const LayerBinding& binding) {
        auto rec = std::make_shared<CallRecord>();
        rec->table      = shared_from_this();
        rec->binding    = binding;
        rec->request_id = active_request_id.load(std::memory_order_acquire);
        std::lock_guard<std::mutex> lock(mutex);
        active_call_records.push_back(rec);
        return rec;
    }

    void release_handles_locked(std::vector<uint64_t>& handles) {
        if (!provider_validated || config.provider == nullptr || config.provider->release == nullptr) {
            handles.clear();
            return;
        }
        for (auto it = handles.rbegin(); it != handles.rend(); ++it) {
            if (*it != 0) {
                config.provider->release(config.session, *it);
            }
        }
        handles.clear();
    }

    bool drain_component(const std::string& component) {
        uint64_t drain_gen = 0;
        bool has_any       = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            drain_gen = generation;
            for (const auto& kv : by_down_param) {
                if (kv.second.component == component) {
                    has_any = true;
                    break;
                }
            }
        }
        if (!has_any) {
            return true;
        }
        if (provider_validated && config.provider != nullptr && config.provider->drain != nullptr && drain_gen != 0) {
            const int32_t st = config.provider->drain(config.session, drain_gen);
            if (st != SD_MOE_OK) {
                record_error(st);
                return false;
            }
        }
        return true;
    }

    bool release_component(const std::string& component, bool already_drained = false) {
        uint64_t drain_gen = 0;
        bool has_any       = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            drain_gen = generation;
            for (const auto& kv : by_down_param) {
                if (kv.second.component == component) {
                    has_any = true;
                    break;
                }
            }
        }
        if (!has_any) {
            return true;
        }
        if (!already_drained && provider_validated && config.provider != nullptr && config.provider->drain != nullptr && drain_gen != 0) {
            const int32_t st = config.provider->drain(config.session, drain_gen);
            if (st != SD_MOE_OK) {
                record_error(st);
                return false;
            }
        }
        std::vector<uint64_t> to_release;
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (auto it = by_down_param.begin(); it != by_down_param.end();) {
                if (it->second.component == component && it->second.generation <= drain_gen) {
                    to_release.push_back(it->second.handle);
                    claimed_params.erase(it->second.gate_param);
                    claimed_params.erase(it->second.up_param);
                    claimed_params.erase(it->second.down_param);
                    it = by_down_param.erase(it);
                } else {
                    ++it;
                }
            }
            generation++;
        }
        release_handles_locked(to_release);
        return true;
    }

    bool release_all() {
        uint64_t drain_gen = 0;
        bool has_any       = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            drain_gen = generation;
            has_any   = !by_down_param.empty();
            if (!has_any) {
                active_call_records.clear();
                generation++;
                return true;
            }
        }
        if (provider_validated && config.provider != nullptr && config.provider->drain != nullptr && drain_gen != 0) {
            const int32_t st = config.provider->drain(config.session, drain_gen);
            if (st != SD_MOE_OK) {
                record_error(st);
                return false;
            }
        }
        std::unordered_map<const ggml_tensor*, LayerBinding> to_release;
        {
            std::lock_guard<std::mutex> lock(mutex);
            to_release.swap(by_down_param);
            claimed_params.clear();
            active_call_records.clear();
            generation++;
        }
        if (provider_validated && config.provider != nullptr && config.provider->release != nullptr) {
            for (const auto& kv : to_release) {
                if (kv.second.handle != 0) {
                    config.provider->release(config.session, kv.second.handle);
                }
            }
        }
        return true;
    }

    static bool sd_ggml_to_abi_dtype(ggml_type t, uint32_t* out) {
        if (!out) return false;
        switch (t) {
            case GGML_TYPE_F32:  *out = SD_MOE_DTYPE_F32;  return true;
            case GGML_TYPE_F16:  *out = SD_MOE_DTYPE_F16;  return true;
            case GGML_TYPE_Q4_0: *out = SD_MOE_DTYPE_Q4_0; return true;
            case GGML_TYPE_Q4_1: *out = SD_MOE_DTYPE_Q4_1; return true;
            case GGML_TYPE_Q8_0: *out = SD_MOE_DTYPE_Q8_0; return true;
            case GGML_TYPE_Q4_K: *out = SD_MOE_DTYPE_Q4_K; return true;
            case GGML_TYPE_Q5_K: *out = SD_MOE_DTYPE_Q5_K; return true;
            case GGML_TYPE_Q6_K: *out = SD_MOE_DTYPE_Q6_K; return true;
            default:             return false;
        }
    }

    static void custom_op_callback(struct ggml_tensor* dst,
                                   const struct ggml_tensor* src0, // x [H, T] F32
                                   const struct ggml_tensor* src1, // logical_ids [K, T] I32 (may be strided view)
                                   const struct ggml_tensor* src2, // weights [1, K, T] or [K, T] F32
                                   int ith,
                                   int /*nth*/,
                                   void* userdata) {
        if (ith != 0) {
            return;
        }
        auto* rec = static_cast<CallRecord*>(userdata);
        if (!rec || !rec->table) {
            return;
        }
        auto& tbl = *rec->table;

        auto zero_dst = [&]() {
            if (!dst || !dst->data || dst->type != GGML_TYPE_F32 ||
                dst->ne[0] <= 0 || dst->ne[1] <= 0 || dst->ne[2] <= 0) {
                return;
            }
            const int64_t width = dst->ne[0];
            for (int64_t b = 0; b < dst->ne[2]; ++b) {
                for (int64_t s = 0; s < dst->ne[1]; ++s) {
                    auto* row = reinterpret_cast<float*>(
                        static_cast<char*>(dst->data) + s * dst->nb[1] + b * dst->nb[2]);
                    std::memset(row, 0, static_cast<size_t>(width) * sizeof(float));
                }
            }
        };

        if (!dst || !src0 || !src1 || !src2) {
            tbl.record_error(SD_MOE_BAD_ARG);
            zero_dst();
            return;
        }
        if (tbl.last_error() != SD_MOE_OK) {
            zero_dst();
            return;
        }
        if (!tbl.enabled()) {
            tbl.record_error(SD_MOE_UNSUPPORTED);
            zero_dst();
            return;
        }

        const int64_t H = rec->binding.hidden;
        const int64_t K = rec->binding.top_k;
        size_t T_sz = 0, src0_T_sz = 0, x_elems = 0, ids_elems = 0;
        size_t x_bytes = 0, ids_bytes = 0, weights_bytes = 0, y_total_bytes = 0;
        if (H <= 0 || K <= 0 ||
            dst->ne[1] <= 0 || dst->ne[2] <= 0 || dst->ne[3] != 1 ||
            !mul_size_t(static_cast<size_t>(dst->ne[1]), static_cast<size_t>(dst->ne[2]), &T_sz) ||
            T_sz == 0 || T_sz > std::numeric_limits<uint32_t>::max() ||
            dst->type != GGML_TYPE_F32 || src0->type != GGML_TYPE_F32 ||
            src1->type != GGML_TYPE_I32 || src2->type != GGML_TYPE_F32 ||
            !dst->data || !src0->data || !src1->data || !src2->data ||
            dst->ne[0] != H ||
            src0->ne[0] != H || src0->ne[1] <= 0 || src0->ne[2] <= 0 || src0->ne[3] != 1 ||
            !mul_size_t(static_cast<size_t>(src0->ne[1]), static_cast<size_t>(src0->ne[2]), &src0_T_sz) ||
            src0_T_sz != T_sz ||
            src1->ne[0] != K || static_cast<size_t>(src1->ne[1]) != T_sz || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src2->ne[3] != 1) {
            tbl.record_error(SD_MOE_BAD_ARG);
            zero_dst();
            return;
        }
        const int64_t T = static_cast<int64_t>(T_sz);
        const bool w_3d = (src2->ne[0] == 1 && src2->ne[1] == K && src2->ne[2] == T);
        const bool w_2d = (src2->ne[0] == K && src2->ne[1] == T && src2->ne[2] == 1);
        if ((!w_3d && !w_2d) ||
            !mul_size_t(static_cast<size_t>(H), T_sz, &x_elems) ||
            !mul_size_t(static_cast<size_t>(K), T_sz, &ids_elems) ||
            !mul_size_t(x_elems, sizeof(float), &x_bytes) ||
            !mul_size_t(ids_elems, sizeof(int32_t), &ids_bytes) ||
            !mul_size_t(ids_elems, sizeof(float), &weights_bytes) ||
            !mul_size_t(x_elems, sizeof(float), &y_total_bytes)) {
            tbl.record_error(SD_MOE_BAD_ARG);
            zero_dst();
            return;
        }

        try {
            std::vector<float> x_buf(x_elems);
            for (int64_t t = 0; t < T; ++t) {
                const int64_t s = t % src0->ne[1];
                const int64_t b = t / src0->ne[1];
                const char* row_base = static_cast<const char*>(src0->data) + s * src0->nb[1] + b * src0->nb[2];
                for (int64_t h = 0; h < H; ++h) {
                    x_buf[static_cast<size_t>(t * H + h)] = *reinterpret_cast<const float*>(row_base + h * src0->nb[0]);
                }
            }

            std::vector<int32_t> ids_buf(ids_elems);
            for (int64_t t = 0; t < T; ++t) {
                const char* row_base = static_cast<const char*>(src1->data) + t * src1->nb[1];
                for (int64_t r = 0; r < K; ++r) {
                    ids_buf[static_cast<size_t>(t * K + r)] = *reinterpret_cast<const int32_t*>(row_base + r * src1->nb[0]);
                }
            }

            std::vector<float> w_buf(ids_elems);
            for (int64_t t = 0; t < T; ++t) {
                for (int64_t r = 0; r < K; ++r) {
                    const char* p = w_3d
                        ? static_cast<const char*>(src2->data) + r * src2->nb[1] + t * src2->nb[2]
                        : static_cast<const char*>(src2->data) + r * src2->nb[0] + t * src2->nb[1];
                    w_buf[static_cast<size_t>(t * K + r)] = *reinterpret_cast<const float*>(p);
                }
            }

            std::vector<float> y_buf(x_elems, 0.0f);

            sd_moe_call_v1 call{};
            call.abi_version   = SD_MOE_ABI_VERSION;
            call.struct_bytes  = sizeof(sd_moe_call_v1);
            call.request_id    = rec->request_id;
            call.generation    = rec->binding.generation;
            call.layer_handle  = rec->binding.handle;
            call.rows          = static_cast<uint32_t>(T);
            call.hidden        = static_cast<uint32_t>(H);
            call.top_k         = static_cast<uint32_t>(K);
            call.reserved      = 0;
            call.x             = x_buf.data();
            call.logical_ids   = ids_buf.data();
            call.weights       = w_buf.data();
            call.y             = y_buf.data();
            call.x_bytes       = static_cast<uint64_t>(x_bytes);
            call.ids_bytes     = static_cast<uint64_t>(ids_bytes);
            call.weights_bytes = static_cast<uint64_t>(weights_bytes);
            call.y_bytes       = static_cast<uint64_t>(y_total_bytes);

            tbl.provider_calls.fetch_add(1, std::memory_order_relaxed);
            const int32_t st = tbl.config.provider->run(tbl.config.session, &call);
            if (st != SD_MOE_OK) {
                tbl.record_error(st);
                zero_dst();
                return;
            }

            for (int64_t t = 0; t < T; ++t) {
                const int64_t s = t % dst->ne[1];
                const int64_t b = t / dst->ne[1];
                auto* row = reinterpret_cast<float*>(
                    static_cast<char*>(dst->data) + s * dst->nb[1] + b * dst->nb[2]);
                std::memcpy(row, y_buf.data() + static_cast<size_t>(t * H), static_cast<size_t>(H) * sizeof(float));
            }
        } catch (...) {
            tbl.record_error(SD_MOE_DEVICE_ERROR);
            zero_dst();
        }
    }
};

struct PreparedHandlesGuard {
    BindingTable* table = nullptr;
    std::vector<uint64_t> handles;
    bool committed = false;

    explicit PreparedHandlesGuard(BindingTable* t) : table(t) {}
    PreparedHandlesGuard(const PreparedHandlesGuard&)            = delete;
    PreparedHandlesGuard& operator=(const PreparedHandlesGuard&) = delete;

    void reserve(size_t n) {
        handles.reserve(n);
    }

    void add(uint64_t h) {
        handles.push_back(h);
    }

    void adopt(PreparedHandlesGuard& other) noexcept {
        handles = std::move(other.handles);
        other.handles.clear();
        other.committed = true;
    }

    void commit() noexcept {
        committed = true;
    }

    ~PreparedHandlesGuard() {
        if (!committed && table != nullptr && !handles.empty()) {
            table->release_handles_locked(handles);
        }
    }
};

} // namespace sd::moe

#endif  // __SD_CORE_MOE_BRIDGE_H__
