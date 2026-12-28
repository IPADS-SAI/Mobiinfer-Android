#pragma once

#include "moe_config.h"
#include "moe_memory.h"
#include "moe_profile.h"
#include "src/llama-moe-config.h"

namespace mobiinfer {

inline constexpr size_t kMaxMoeProfileBytes = 64 * 1024;

// Kotlin provides the verified package and hardware identity. Only the native
// loader knows the selected draft, actual HTP topology and clamped context.
inline MoeProfileResult match_moe_load(const nlohmann::json & request, const nlohmann::json & config,
                                       const MoeMemoryProbe & probe, int sessions, bool vision,
                                       const std::string & directory, const std::string & draft_path) {
    const auto skip = [](const char * reason) { return MoeProfileResult{false, {}, reason, {}}; };
    if (!request.is_object()) return skip("invalid profile request");
    const bool has_doc = request.contains("document");
    const bool has_doc_text = request.contains("document_text");
    if (has_doc && has_doc_text) return skip("ambiguous profile document");
    if (!has_doc && !has_doc_text && (!config.is_object() || !config.contains("moe_profile"))) return {};
    if (!request.contains("target") || !request.at("target").is_object() ||
        !request.contains("draft_file") || !request.at("draft_file").is_string()) {
        return skip("missing verified package identity");
    }
    const auto & draft = request.at("draft_file").get_ref<const std::string &>();
    if (draft.find('/') != std::string::npos || draft.find('\\') != std::string::npos ||
        (draft.empty() ? !draft_path.empty() : draft_path != directory + "/" + draft || probe.draft_bytes <= 0)) {
        return skip("selected draft does not match verified package");
    }
    auto target = request.at("target");
    target.update({{"backend", "hexagon"}, {"htp_sessions", sessions}, {"runtime_compat", "moe-v1"},
                   {"mode", vision ? "vision" : "text"}, {"context_size", probe.context_size},
                   {"budget_mb", probe.budget_mb}});
    if (has_doc) {
        return parse_moe_profile(request.at("document"), target);
    }
    if (has_doc_text) {
        const auto & raw_node = request.at("document_text");
        if (!raw_node.is_string()) return skip("invalid moe_profile document");
        const auto & raw = raw_node.get_ref<const std::string &>();
        if (raw.empty() || raw.size() > kMaxMoeProfileBytes) return skip("invalid moe_profile document");
        const auto parsed = nlohmann::json::parse(raw, nullptr, /*allow_exceptions=*/false);
        if (parsed.is_discarded()) return skip("invalid moe_profile document");
        return parse_moe_profile(parsed, target);
    }
    return parse_moe_profile(config, target);
}

// Both explicit settings and optional profiles go through the same final
// allocation check. Only the caller decides whether a rejection is recoverable.
struct MoeWindowRequest {
    int cache = -1;
    int prefetch = -1;
    int horizon = 1;
    bool refresh = false;
    bool nonuniform = false;
    int chunk_slots = 0;
    int backings = 0;
    int budget_chunks = 0;
    std::string layer_windows = {};
};

inline const char * resolve_moe_window(const MoeMemoryProbe & probe, MoeMemoryPlan & plan,
                                       const MoeWindowRequest & request) {
    const int cache = request.cache, pf = request.prefetch;
    if (plan.n_expert <= 0 || plan.n_expert_used <= 0 ||
            cache < std::max(8, plan.n_expert_used) || pf < 0 || cache > plan.n_expert - pf ||
            plan.bank < plan.n_expert_used || (pf && (plan.bank < 2LL * pf + plan.n_expert_used ||
            pf != llama_moe::config::normalize_prefetch_depth(plan.bank, pf)))) {
        return "window exceeds bank or expert count";
    }
    if (plan.bank < plan.n_expert && plan.ubatch > plan.bank / plan.n_expert_used) {
        return "ubatch exceeds the expert bank capacity";
    }
    if (request.refresh && pf > 0 && request.horizon <= 1) return "refresh requires horizon > 1";
    int width = cache + pf;
    int chunks = 0;
    MoeChunkGeometry geom{};
    const auto & layout = probe.layout;
    const bool has_layout = !layout.groups.empty() && !layout.layer_bytes.empty();
    int64_t bank_bytes = plan.bank_bytes, delta = plan.prefill_delta_bytes;
    int delta_slots = plan.prefill_delta_slots;
    int64_t pool_bytes = moe_byte_product(width, plan.slot_bytes);
    if (probe.chunk_paging) {
        if (request.chunk_slots || request.backings) {
            const int k = request.backings ? request.backings :
                    (request.chunk_slots > 0 ? std::min(8, width / request.chunk_slots) : 0);
            if (k < 2 || k > 8) return "invalid paging backing count";
            const int cs = request.chunk_slots ? request.chunk_slots : width / k;
            if (cs < std::max(8, plan.n_expert_used) || cs > 64) return "invalid paging chunk size";
            const int64_t floor = std::min<int64_t>(int64_t(plan.verify_rows) * plan.n_expert_used, plan.n_expert) + pf;
            geom = {k, cs, int((floor + cs - 1) / cs), k * cs};
        } else {
            geom = plan_moe_chunks(probe, width, pf, plan.verify_rows, request.nonuniform, chunks);
        }
        if (request.budget_chunks) chunks = request.budget_chunks;
        if (!geom.k || geom.total_slots > plan.n_expert || geom.total_slots - pf < plan.n_expert_used ||
                geom.base_chunks >= geom.k || (!chunks && geom.total_slots > width)) {
            return "no legal paging layout for verification rows";
        }
        if (chunks) {
            if (chunks < int64_t(geom.base_chunks) * plan.n_active_layers ||
                    chunks > int64_t(geom.k) * plan.n_active_layers) return "invalid physical chunk count";
            pool_bytes = has_layout
                ? moe_nonuniform_pool_bytes(probe, geom, chunks)
                : moe_byte_product(int64_t(chunks) * geom.chunk_slots,
                                   std::max<int64_t>(1, plan.slot_bytes / std::max(1, plan.n_active_layers)));
        } else {
            width = geom.total_slots;
            pool_bytes = moe_byte_product(width, plan.slot_bytes);
        }
        if (plan.shared_pf_dec_pool) {
            const int delta_s = std::max(1, plan.n_expert - std::max(0, width - pf));
            const int cs = geom.chunk_slots > 0 ? geom.chunk_slots : delta_s;
            const int64_t layer0_bytes = probe.layer0_bytes > 0
                ? probe.layer0_bytes
                : (probe.total_expert_bytes > 0
                    ? probe.total_expert_bytes / std::max(1, plan.n_active_layers)
                    : 384LL * 1024LL * 1024LL);
            const int64_t expert_bytes = has_layout
                ? layout.delta_stride
                : std::max<int64_t>(1, layer0_bytes / plan.n_expert);
            const int64_t stub_bytes = has_layout
                ? layout.bank_bytes(plan.prefill_banks)
                : moe_byte_product(plan.prefill_banks, expert_bytes);
            delta_slots = delta_s;
            delta = moe_prefill_delta_bytes(delta_s, cs, expert_bytes, plan.prefill_banks);
            bank_bytes = moe_byte_sum(stub_bytes, delta);
        }
    } else if (has_layout) {
        std::vector<int32_t> widths;
        if (!request.layer_windows.empty()) {
            std::vector<int32_t> routed;
            routed.reserve(layout.layer_bytes.size());
            for (const auto & layer : layout.layer_bytes) routed.push_back(layer.first);
            widths = llama_moe::config::resolve_layer_windows(request.layer_windows.c_str(),
                    routed, size_t(routed.back()) + 1, cache, plan.n_expert_used).widths;
            pool_bytes = 0;
            for (int il : routed) {
                widths[il] += pf;
                if (widths[il] > plan.n_expert) return "layer window exceeds expert count";
                pool_bytes = moe_byte_sum(pool_bytes, moe_byte_product(widths[il], layout.layer_bytes.at(il)));
            }
        }
        const int64_t slots = int64_t(plan.bank) * plan.prefill_banks;
        bank_bytes = plan.phase_reuse ? layout.bank_bytes(slots, width, widths) : layout.bank_bytes(slots);
    }
    const int64_t fixed = moe_byte_sum(plan.fixed_bytes - plan.bank_bytes, bank_bytes);
    const int64_t peak = moe_byte_sum(fixed, pool_bytes);
    if (peak > int64_t(probe.budget_mb) * 1000000) return "peak allocation exceeds budget";
    plan.total_slots = width;
    plan.cache_slots = width - pf;
    plan.prefetch = pf;
    plan.chunk = geom;
    plan.budget_chunks = chunks;
    plan.bank_bytes = bank_bytes;
    plan.prefill_delta_slots = delta_slots;
    plan.prefill_delta_bytes = delta;
    plan.pool_bytes = pool_bytes;
    plan.fixed_bytes = fixed;
    plan.estimated_bytes = peak;
    plan.decode_estimated_bytes = peak - delta;
    return nullptr;
}

// Automatic selection may fall back; a forced incompatible layout is an input
// error. Keep this decision separate from publishing legacy environment values.
inline bool resolve_moe_paging(bool enabled, bool forced, const char * rejection) {
    if (enabled && rejection && forced) {
        throw std::invalid_argument(std::string("MoE runtime: ") + rejection);
    }
    return enabled && !rejection;
}

struct MoeProfilePlanInput {
    MoeProfileSettings explicit_settings;
    MoeWindowRequest window{-1, -1, 2};
    LayerWindows layer_windows;
    int io_threads = 8;
    int sessions = 1;
    int explicit_prefill_banks = -1;
    bool qwen4_q2k_16g = false;
    bool sm8850_16g = false;
    bool allow_builtin_windows = false;
    bool draft_supported = false;
    bool custom_geometry = false;
    bool paging_forced = false;
};

struct MoeProfilePlan {
    MoeMemoryProbe probe;
    MoeMemoryPlan plan;
    MoeProfileResult profile;
    int lookahead_horizon = 2;
    int io_threads = 8;
    std::string layer_windows;
    std::string paging_fallback;
};

// Resolve from a load's immutable inputs. No JSON reads, environment changes or
// runtime mutations occur here; rejected optional values cannot survive a retry.
inline MoeProfilePlan resolve_moe_profile(MoeMemoryProbe probe, MoeProfileResult profile,
                                          const MoeProfilePlanInput & input) {
    const auto & explicit_values = input.explicit_settings;
    auto & values = profile.settings;
    if (explicit_values.prefetch) values.prefetch.reset();
    if (explicit_values.lookahead_horizon) values.lookahead_horizon.reset();
    if (explicit_values.cache_slots) values.cache_slots.reset();
    if (explicit_values.io_threads) values.io_threads.reset();
    if (explicit_values.draft_n_max) values.draft_n_max.reset();
    if (explicit_values.spec_io_adaptive) values.spec_io_adaptive.reset();
    if (!profile.matched) values = {};
    probe.draft_n_max = explicit_values.draft_n_max.value_or(probe.draft_n_max);
    MoeProfilePlan out;
    const auto resolve_window = [&](const MoeMemoryProbe & candidate, MoeMemoryPlan & plan) {
        auto request = input.window;
        // Re-evaluate the device default on retry: ordinary windows do not use the paged policy.
        const bool paged_q2k = input.sm8850_16g && input.qwen4_q2k_16g && candidate.chunk_paging &&
                candidate.budget_mb == 11200 && candidate.context_size == 4096;
        const int default_prefetch = paged_q2k ? 8 : plan.prefetch;
        request.prefetch = explicit_values.prefetch.value_or(values.prefetch.value_or(default_prefetch));
        const int cache = explicit_values.cache_slots.value_or(values.cache_slots.value_or(-1));
        request.cache = cache == -1 ? plan.total_slots - request.prefetch : cache;
        request.horizon = explicit_values.lookahead_horizon.value_or(values.lookahead_horizon.value_or(request.horizon));
        out.lookahead_horizon = request.horizon;
        if (!candidate.chunk_paging) {
            request.layer_windows = input.layer_windows.resolve(input.qwen4_q2k_16g,
                    cache, explicit_values.prefetch.has_value() || values.prefetch.has_value(),
                    request.cache, request.prefetch, input.sessions, input.allow_builtin_windows);
        }
        auto reason = resolve_moe_window(candidate, plan, request);
        if (reason && request.nonuniform && candidate.chunk_paging) {
            // Retry ordinary geometry when rounding the delta exceeds budget.
            request.nonuniform = false;
            reason = resolve_moe_window(candidate, plan, request);
        }
        if (!reason) out.layer_windows = std::move(request.layer_windows);
        return reason;
    };
    if (profile.matched) {
        auto candidate = probe;
        candidate.draft_n_max = values.draft_n_max.value_or(probe.draft_n_max);
        out.plan = moe_plan_memory(candidate);
        const char * reason = resolve_window(candidate, out.plan);
        if (candidate.n_attention_layers < 0 || (!probe.dense_bytes && !probe.resident_dense_bytes)) {
            reason = "incomplete model metadata";
        } else if ((values.draft_n_max || values.spec_io_adaptive) && !input.draft_supported) {
            reason = "requires an active DSpark or DFlash draft";
        } else if ((values.cache_slots || values.prefetch || values.draft_n_max) &&
                (input.custom_geometry || input.layer_windows.custom() ||
                 input.explicit_prefill_banks > out.plan.prefill_banks)) {
            reason = "explicit layout prevents capacity validation";
        } else if (probe.low_vmem && candidate.draft_n_max >= out.plan.ubatch) {
            reason = "draft exceeds low-VMEM microbatch";
        }
        if (reason) {
            profile.matched = false;
            profile.reason = reason;
            values = {};
        } else {
            probe = std::move(candidate);
        }
    }
    if (!profile.matched) {
        out.plan = moe_plan_memory(probe);
        auto reason = resolve_window(probe, out.plan);
        if (reason && probe.chunk_paging && !input.custom_geometry && !input.paging_forced) {
            out.paging_fallback = reason;
            probe.chunk_paging = probe.shared_pf_dec_pool = false;
            out.plan = moe_plan_memory(probe);
            reason = resolve_window(probe, out.plan);
        }
        if (reason) throw std::invalid_argument(std::string("MoE runtime: ") + reason);
    }
    out.io_threads = explicit_values.io_threads.value_or(values.io_threads.value_or(input.io_threads));
    out.probe = std::move(probe);
    out.profile = std::move(profile);
    return out;
}

} // namespace mobiinfer
