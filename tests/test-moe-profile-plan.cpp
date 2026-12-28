#include "moe_profile_plan.h"
#include "src/llama-moe-lookahead-config.h"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); return 1; } } while (0)

namespace {

void set_test_layout(MoeMemoryProbe & probe, const std::vector<std::pair<int, int64_t>> & groups) {
    probe.layout = {};
    int il = 0;
    const int n_expert = probe.n_expert > 0 ? probe.n_expert : 256;
    for (const auto & g : groups) {
        const size_t per_expert = (size_t) std::max<int64_t>(1, g.second / n_expert);
        llama_moe::expert_bank_key key;
        key.family = 0;
        key.type = GGML_TYPE_Q2_K;
        key.ne0 = (int64_t) per_expert;
        key.ne1 = 1;
        key.raw = per_expert;
        key.packed = per_expert;
        key.alignment = 1;
        for (int i = 0; i < g.first; ++i) {
            probe.layout.add(il++, key);
        }
    }
    probe.layout.finish();
    probe.n_active_layers = il;
    if (!groups.empty()) {
        probe.layer0_bytes = groups.front().second;
    }
    int64_t total = 0;
    for (const auto & g : groups) {
        total += int64_t(g.first) * g.second;
    }
    probe.total_expert_bytes = total;
}

template <typename Fn>
bool fails_with(Fn fn, const char * reason) {
    try {
        fn();
    } catch (const std::invalid_argument & error) {
        return std::string(error.what()).find(reason) != std::string::npos;
    }
    return false;
}

int test_profile_resolution(MoeMemoryProbe probe) {
    using namespace mobiinfer;
    probe.n_attention_layers = 10;
    const auto legacy = moe_plan_memory(probe);
    MoeProfileSettings tuned;
    tuned.cache_slots = 156;
    tuned.prefetch = 4;
    tuned.lookahead_horizon = 2;
    tuned.io_threads = 4;
    tuned.draft_n_max = 3;
    tuned.spec_io_adaptive = true;
    const MoeProfileResult profile{true, "reviewed", {}, tuned};
    MoeProfilePlanInput input;
    input.draft_supported = true;
    input.window.horizon = 2;
    input.window.refresh = true;
    struct Case {
        const char * name;
        MoeProfileResult profile;
        MoeProfileSettings explicit_settings;
        int cache, prefetch, draft, threads;
        bool matched;
    };
    auto zero = tuned;
    zero.cache_slots = 160;
    zero.prefetch = 0;
    zero.spec_io_adaptive = false;
    auto over_budget = tuned;
    over_budget.cache_slots = 252;
    over_budget.lookahead_horizon = 4;
    const Case cases[] = {
        {"missing", {}, {}, legacy.cache_slots, legacy.prefetch, 5, 8, false},
        {"matched", profile, {}, 156, 4, 3, 4, true},
        {"equivalent explicit", {}, tuned, 156, 4, 3, 4, false},
        {"explicit zero/false", profile, zero, 160, 0, 3, 4, true},
        {"whole block rejected", {true, "over-budget", {}, over_budget}, {},
            legacy.cache_slots, legacy.prefetch, 5, 8, false},
        {"removed on reload", {}, {}, legacy.cache_slots, legacy.prefetch, 5, 8, false},
    };
    for (const auto & test : cases) {
        input.explicit_settings = test.explicit_settings;
        const auto resolved = resolve_moe_profile(probe, test.profile, input);
        if (resolved.plan.cache_slots != test.cache || resolved.plan.prefetch != test.prefetch ||
            resolved.probe.draft_n_max != test.draft || resolved.io_threads != test.threads ||
            resolved.profile.matched != test.matched) {
            std::fprintf(stderr, "profile resolution case failed: %s\n", test.name);
            return 1;
        }
        if (test.explicit_settings.spec_io_adaptive.has_value()) {
            CHECK(!resolved.profile.settings.spec_io_adaptive.has_value());
        }
        if (std::string(test.name) == "whole block rejected") {
            CHECK(resolved.profile.reason == "peak allocation exceeds budget");
            CHECK(!resolved.profile.settings.io_threads && !resolved.profile.settings.spec_io_adaptive);
            CHECK(resolved.plan.estimated_bytes == legacy.estimated_bytes);
            CHECK(resolved.plan.verify_rows == legacy.verify_rows && resolved.plan.ubatch == legacy.ubatch);
            CHECK(resolved.lookahead_horizon == 2);
        }
    }
    input.explicit_settings = {};
    const auto tuned_plan = resolve_moe_profile(probe, profile, input);
    CHECK(tuned_plan.profile.settings.spec_io_adaptive == true);
    input.explicit_settings = tuned;
    const auto explicit_plan = resolve_moe_profile(probe, {}, input);
    CHECK(tuned_plan.plan.estimated_bytes == explicit_plan.plan.estimated_bytes);
    CHECK(tuned_plan.plan.verify_rows == explicit_plan.plan.verify_rows);

    // Explicit overrides shadow the profile independently for each field, including false.
    input.explicit_settings = {};
    input.explicit_settings.cache_slots = 144;
    input.explicit_settings.draft_n_max = 2;
    input.explicit_settings.spec_io_adaptive = false;
    const auto debug = resolve_moe_profile(probe, profile, input);
    CHECK(debug.plan.cache_slots == 144 && debug.probe.draft_n_max == 2);
    CHECK(debug.profile.settings.prefetch == 4 && !debug.profile.settings.cache_slots);
    CHECK(!debug.profile.settings.spec_io_adaptive);

    input.explicit_settings = {};
    input.draft_supported = false;
    const auto inactive = resolve_moe_profile(probe, profile, input);
    CHECK(!inactive.profile.matched && inactive.probe.draft_n_max == probe.draft_n_max);
    CHECK(inactive.profile.reason == "requires an active DSpark or DFlash draft");

    // Fully shadowed draft fields do not reject otherwise useful profile fields.
    input.explicit_settings.draft_n_max = probe.draft_n_max;
    input.explicit_settings.spec_io_adaptive = false;
    CHECK(resolve_moe_profile(probe, profile, input).profile.matched);

    input = {};
    input.draft_supported = true;
    input.layer_windows = {true, ""};
    CHECK(resolve_moe_profile(probe, profile, input).profile.matched);
    input.layer_windows = {true, "0:100"};
    const auto custom = resolve_moe_profile(probe, profile, input);
    CHECK(!custom.profile.matched && custom.profile.reason == "explicit layout prevents capacity validation");
    CHECK(custom.io_threads == 8 && custom.layer_windows == "0:100");

    // Empty layer_windows remains distinct from absent even with builtin enabled.
    input = {};
    input.qwen4_q2k_16g = input.allow_builtin_windows = true;
    auto wider = probe;
    wider.budget_mb = 11300;
    const auto builtin = resolve_moe_profile(wider, {}, input);
    CHECK(!builtin.layer_windows.empty());
    input.layer_windows = {true, ""};
    const auto uniform = resolve_moe_profile(wider, {}, input);
    CHECK(uniform.layer_windows.empty());
    CHECK(uniform.plan.pool_bytes == builtin.plan.pool_bytes);

    input = {};
    input.explicit_settings.cache_slots = -1; // existing explicit auto sentinel
    CHECK(resolve_moe_profile(probe, profile, input).plan.total_slots == legacy.total_slots);

    // Automatic paging geometry falls back to a valid dynamic window. Forced
    // paging keeps the same illegal verification geometry visible to callers.
    input.explicit_settings.cache_slots = 8;
    input.explicit_settings.prefetch = 0;
    auto paging = probe;
    paging.chunk_paging = true;
    const auto fallback = resolve_moe_profile(paging, {}, input);
    CHECK(!fallback.probe.chunk_paging && !fallback.probe.shared_pf_dec_pool);
    CHECK(fallback.plan.cache_slots == 8 && !fallback.paging_fallback.empty());
    input.paging_forced = true;
    CHECK(fails_with([&] { resolve_moe_profile(paging, {}, input); }, "no legal paging layout"));

    // Invalid explicit values remain visible; an optional profile cannot mask them.
    input.explicit_settings.cache_slots = 257;
    CHECK(fails_with([&] { resolve_moe_profile(probe, profile, input); }, "window exceeds bank or expert count"));
    return 0;
}

int test_paged_device_default(MoeMemoryProbe probe) {
    using namespace mobiinfer;
    probe.n_attention_layers = 10;
    probe.chunk_paging = true;
    probe.budget_mb = 11200;
    probe.context_size = 4096;
    MoeProfilePlanInput input;
    input.qwen4_q2k_16g = input.sm8850_16g = true;
    const auto baseline = resolve_moe_profile(probe, {}, {});
    const auto device = resolve_moe_profile(probe, {}, input);
    CHECK(device.probe.chunk_paging && device.plan.prefetch == 8);
    CHECK(device.plan.total_slots == baseline.plan.total_slots);
    CHECK(device.plan.cache_slots + 8 == baseline.plan.total_slots);
    CHECK(device.plan.estimated_bytes <= int64_t(probe.budget_mb) * 1000000);
    MoeProfileResult tuned{true, "reviewed", {}, {}};
    tuned.settings.prefetch = 4;
    CHECK(resolve_moe_profile(probe, tuned, input).plan.prefetch == 4);
    input.explicit_settings.prefetch = 0;
    CHECK(resolve_moe_profile(probe, tuned, input).plan.prefetch == 0);
    input.explicit_settings = {};
    tuned.settings.cache_slots = 256;
    const auto rejected = resolve_moe_profile(probe, tuned, input);
    CHECK(!rejected.profile.matched && rejected.plan.prefetch == 8);

    // An automatic retry without paging must also drop the device default.
    input.explicit_settings.cache_slots = 8;
    const auto fallback = resolve_moe_profile(probe, {}, input);
    CHECK(!fallback.probe.chunk_paging && !fallback.paging_fallback.empty());
    CHECK(fallback.plan.prefetch == moe_plan_memory(fallback.probe).prefetch);

    input.explicit_settings = {};
    auto inherits_default = [&] {
        return resolve_moe_profile(probe, {}, input).plan.prefetch ==
               resolve_moe_profile(probe, {}, {}).plan.prefetch;
    };
    input.sm8850_16g = false;
    CHECK(inherits_default());
    input.sm8850_16g = true;
    input.qwen4_q2k_16g = false;
    CHECK(inherits_default());
    input.qwen4_q2k_16g = true;
    probe.context_size = 8192;
    CHECK(inherits_default());
    probe.context_size = 4096;
    probe.budget_mb = 11300;
    CHECK(inherits_default());
    return 0;
}

int test_config_and_lookahead_helpers() {
    using namespace mobiinfer;
    CHECK(!resolve_moe_paging(true, false, "requires separate gate/up/down families"));
    CHECK(fails_with([&] { resolve_moe_paging(true, true, "requires separate gate/up/down families"); },
                     "requires separate gate/up/down families"));
    CHECK(resolve_moe_paging(true, true, nullptr));
    CHECK(!resolve_moe_paging(false, false, "any reason"));
    CHECK(supports_chunk_paging(true, 1));
    CHECK(!supports_chunk_paging(true, 2));
    CHECK(supports_shared_pf_dec_pool(true, false, false, true, 1));
    CHECK(!supports_shared_pf_dec_pool(true, true, false, true, 1));
    CHECK(select_preferred_draft({"dflash-q8_0.gguf", "dspark-q4_0.gguf"}) == "dspark-q4_0.gguf");

    // Verify llama-moe-lookahead-config.h standalone parsing & clamping.
    CHECK(llama_moe::detail::parse_bool_str("true", false));
    CHECK(llama_moe::detail::parse_bool_str("YES", false));
    CHECK(!llama_moe::detail::parse_bool_str("0", true));
    CHECK(!llama_moe::detail::parse_bool_str("off", true));
    CHECK(llama_moe::detail::parse_bool_str("garbage", true));
    CHECK(!llama_moe::detail::parse_bool_str(nullptr, false));
    const auto cfg = llama_moe::lookahead_momentum_config::from_env(9, 32);
    CHECK(cfg.max_horizons == 4);
    CHECK(cfg.max_rows == 16);
    return 0;
}

int verify_envelope_cli(const char * request_path, const char * runtime_path) {
    using namespace mobiinfer;
    using nlohmann::json;

    std::ifstream rf(request_path, std::ios::binary);
    if (!rf) {
        std::fprintf(stderr, "verify-envelope: cannot open %s\n", request_path);
        return 2;
    }
    const json request = json::parse(rf, nullptr, /*allow_exceptions=*/false);
    if (request.is_discarded()) {
        std::fprintf(stderr, "verify-envelope: invalid request JSON\n");
        return 2;
    }
    json config = json::object();
    if (runtime_path && *runtime_path) {
        std::ifstream cf(runtime_path, std::ios::binary);
        if (!cf) {
            std::fprintf(stderr, "verify-envelope: cannot open %s\n", runtime_path);
            return 2;
        }
        config = json::parse(cf, nullptr, /*allow_exceptions=*/false);
        if (config.is_discarded()) {
            std::fprintf(stderr, "verify-envelope: invalid runtime.json\n");
            return 2;
        }
    }

    MoeMemoryProbe probe;
    probe.phys_ram_bytes = 16LL << 30;
    set_test_layout(probe, {{40, 264241152}});
    probe.dense_bytes = 13089000096;
    probe.draft_bytes = 233599104;
    probe.draft_n_max = 5;
    probe.n_attention_layers = 10;
    probe.is_qwen4 = true;
    probe.budget_mb = 10200;
    probe.context_size = 4096;

    const std::string draft_name =
        (request.is_object() && request.contains("draft_file") && request.at("draft_file").is_string())
            ? request.at("draft_file").get<std::string>()
            : std::string();
    const std::string draft_path = draft_name.empty() ? std::string() : ("/models/" + draft_name);

    const auto matched = match_moe_load(request, config, probe, 1, false, "/models", draft_path);
    if (!matched.matched) {
        std::fprintf(stderr, "verify-envelope: REJECT reason=%s\n", matched.reason.c_str());
        return 1;
    }
    MoeProfilePlanInput input;
    input.draft_supported = !draft_path.empty();
    const auto resolved = resolve_moe_profile(probe, matched, input);
    if (!resolved.profile.matched) {
        std::fprintf(stderr, "verify-envelope: RESOLVE_REJECT reason=%s\n", resolved.profile.reason.c_str());
        return 1;
    }
    std::printf("verify-envelope: OK profile_id=%s cache=%d prefetch=%d io_threads=%d draft_n_max=%d\n",
                resolved.profile.profile_id.c_str(),
                resolved.plan.cache_slots,
                resolved.plan.prefetch,
                resolved.io_threads,
                resolved.probe.draft_n_max);
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--verify-envelope") == 0) {
        return verify_envelope_cli(argv[2], argc >= 4 ? argv[3] : nullptr);
    }

    using namespace mobiinfer;
    using nlohmann::json;

    const json identity = {{"device", "test"}, {"soc", "test-soc"}, {"ram_tier_gib", 16},
                           {"model_id", "model"}, {"quant", "Q2_K"}, {"package_revision", "r1"}};
    json target = identity;
    target.update({{"backend", "hexagon"}, {"htp_sessions", 1}, {"runtime_compat", "moe-v1"},
                   {"mode", "text"}, {"context_size", 4096}, {"budget_mb", 10200}});
    const json settings = {{"prefetch", 0}, {"spec_io_adaptive", false}, {"io_threads", 4}};
    const json block = {{"version", 1}, {"profile_id", "example"}, {"match", target}, {"settings", settings}};
    const json doc = {{"moe_profile", block}};
    const json request = {{"target", identity}, {"draft_file", "draft.gguf"}, {"document", doc}};

    MoeMemoryProbe probe;
    probe.draft_bytes = 233599104;
    auto load = [&](const json & r, int sessions, bool vision, const std::string & draft) {
        return match_moe_load(r, json::object(), probe, sessions, vision, "/models", draft);
    };
    const auto result = load(request, 1, false, "/models/draft.gguf");
    CHECK(result.matched && result.settings.prefetch == 0 && result.settings.spec_io_adaptive == false);
    // Backward-compatible "document_text" envelope parsing + strict rejection tests.
    {
        const json text_req = {
            {"target", identity},
            {"draft_file", "draft.gguf"},
            {"document_text", doc.dump()},
        };
        const auto text_res = load(text_req, 1, false, "/models/draft.gguf");
        CHECK(text_res.matched && text_res.profile_id == "example" && text_res.settings.prefetch == 0);

        // Both "document" and "document_text" is rejected as ambiguous.
        const json ambig_req = {
            {"target", identity},
            {"draft_file", "draft.gguf"},
            {"document", doc},
            {"document_text", doc.dump()},
        };
        const auto ambig_res = load(ambig_req, 1, false, "/models/draft.gguf");
        CHECK(!ambig_res.matched && ambig_res.reason == "ambiguous profile document");

        // Malformed, oversized (> 64 KiB), or float-for-int in document_text are rejected.
        const json bad_json_req = {
            {"target", identity},
            {"draft_file", "draft.gguf"},
            {"document_text", "{not json"},
        };
        CHECK(!load(bad_json_req, 1, false, "/models/draft.gguf").matched);

        const json huge_req = {
            {"target", identity},
            {"draft_file", "draft.gguf"},
            {"document_text", std::string(kMaxMoeProfileBytes + 1, ' ')},
        };
        CHECK(!load(huge_req, 1, false, "/models/draft.gguf").matched);

        const json float_int_req = {
            {"target", identity},
            {"draft_file", "draft.gguf"},
            {"document_text",
             std::string("{\"moe_profile\":{\"version\":1.0,\"profile_id\":\"p\",\"match\":") +
             target.dump() + ",\"settings\":{\"prefetch\":0}}}"},
        };
        CHECK(!load(float_int_req, 1, false, "/models/draft.gguf").matched);
    }
    CHECK(!load(request, 2, false, "/models/draft.gguf").matched);
    CHECK(!load(request, 1, true, "/models/draft.gguf").matched);
    CHECK(!load(request, 1, false, "").matched);
    CHECK(!load(request, 1, false, "/other/draft.gguf").matched);
    CHECK(!match_moe_load({}, doc, probe, 1, false, "/models", "").matched);
    CHECK(!match_moe_load(json::array(), doc, probe, 1, false, "/models", "").matched);
    for (const auto & field : target.items()) {
        auto other = target;
        other.erase(field.key());
        CHECK(!parse_moe_profile(doc, other).matched);
    }
    for (const json & bad : {json(-1), json(17), json(0.0), json(false), json(std::numeric_limits<uint64_t>::max())}) {
        auto invalid = doc;
        invalid["moe_profile"]["settings"]["prefetch"] = bad;
        const auto rejected = parse_moe_profile(invalid, target);
        CHECK(!rejected.matched && !rejected.settings.io_threads && !rejected.reason.empty());
    }
    auto unknown = doc;
    unknown["moe_profile"]["settings"]["top_k"] = 1;
    CHECK(!parse_moe_profile(unknown, target).matched);

    probe.phys_ram_bytes = 16LL << 30;
    set_test_layout(probe, {{40, 264241152}});
    probe.dense_bytes = 13089000096;
    probe.draft_n_max = 5;
    probe.is_qwen4 = true;
    const auto plan = moe_plan_memory(probe);
    CHECK(plan.total_slots == 160);
    CHECK(test_profile_resolution(probe) == 0);
    CHECK(test_paged_device_default(probe) == 0);
    CHECK(test_config_and_lookahead_helpers() == 0);

    auto check = [&](int cache, int pf, int horizon) {
        auto candidate = moe_plan_memory(probe);
        return resolve_moe_window(probe, candidate, {cache, pf, horizon, true});
    };
    CHECK(!check(156, 4, 2));
    CHECK(check(160, 4, 2));
    CHECK(check(156, 4, 1));
    CHECK(!check(160, 0, 1));
    probe.chunk_paging = true;
    CHECK(check(8, 0, 2));

    // Two routed layers with a dense gap, different strides and phase reuse.
    MoeMemoryProbe layers;
    layers.n_active_layers = 2;
    layers.budget_mb = 7500;
    layers.phase_reuse = true;
    layers.layout.add(2, {1, nullptr, GGML_TYPE_Q3_K, 1, 1, false, 1 << 20, 1 << 20, 128});
    layers.layout.add(5, {1, nullptr, GGML_TYPE_Q5_K, 1, 1, false, 2 << 20, 2 << 20, 128});
    layers.layout.finish();
    layers.requested_bank = 64;
    MoeWindowRequest window{48, 4};
    auto resolved = moe_plan_memory(layers);
    CHECK(resolve_moe_window(layers, resolved, window)); // microbatch too wide for 64 slots
    layers.requested_ubatch = 8;
    resolved = moe_plan_memory(layers);
    window.layer_windows = "0:60,1:36";
    CHECK(!resolve_moe_window(layers, resolved, window));
    CHECK(resolved.pool_bytes == (64 + 2 * 40) * (1LL << 20));
    CHECK(resolved.bank_bytes == (64 - 40) * 2 * (1LL << 20));
    window.layer_windows = "0:1024";
    CHECK(resolve_moe_window(layers, resolved, window));
    layers.chunk_paging = true;
    window = MoeWindowRequest{48, 4};
    window.chunk_slots = 8;
    window.backings = 2;
    CHECK(resolve_moe_window(layers, resolved, window)); // no room beyond the base

    // Nonuniform chunk budget must charge the hottest possible assignment.
    MoeMemoryProbe mixed;
    for (int il = 0; il < 40; ++il) {
        const size_t bytes = (size_t) (il < 2 ? 4 : 1) * 1024 * 1024;
        mixed.layout.add(il, {1, nullptr, GGML_TYPE_F32, 1, 1, false, bytes, bytes, 1});
    }
    mixed.layout.finish();
    int chunks = 0;
    const auto geom = plan_moe_chunks(mixed, 160, 12, 4, true, chunks);
    CHECK(chunks >= 3 * 40 + 6 && chunks < 133);
    CHECK(moe_nonuniform_pool_bytes(mixed, geom, chunks) <= 160 * mixed.layout.slot_bytes);
    CHECK(moe_nonuniform_pool_bytes(mixed, geom, chunks + 1) > 160 * mixed.layout.slot_bytes);

    // Strongly heterogeneous groups have no safe nonuniform count under minimum policy.
    for (auto & il : mixed.layout.layer_bytes) {
        il.second = il.first < 20 ? 1024 * 1024 : 4 * 1024 * 1024;
    }
    mixed.layout.slot_bytes = 100LL * 1024 * 1024;
    CHECK(plan_moe_chunks(mixed, 160, 12, 4, true, chunks).k > 0 && chunks == 0);

    mixed.layout.layer_bytes.clear();
    mixed.layout.slot_bytes = 40LL * 1024 * 1024;
    for (int il = 0; il < 40; ++il) {
        mixed.layout.layer_bytes[il] = 1024 * 1024;
    }
    CHECK(plan_moe_chunks(mixed, 160, 12, 4, true, chunks).k == 4 && chunks == 133);

    // Regression (P1 #1): shared_pf_dec_pool must charge only missing experts (n_expert - cache_slots),
    // never the full n_expert bank, preserving chunk_paging && shared_pf_dec_pool on 16 GB Qwen4 Q2_K.
    {
        auto shared_probe = probe;
        shared_probe.budget_mb = 10200;
        shared_probe.chunk_paging = true;
        shared_probe.shared_pf_dec_pool = true;
        const auto resolved_shared = resolve_moe_profile(shared_probe, {}, {});
        CHECK(resolved_shared.probe.chunk_paging && resolved_shared.probe.shared_pf_dec_pool);
        CHECK(resolved_shared.plan.shared_pf_dec_pool && resolved_shared.paging_fallback.empty());
        CHECK(resolved_shared.plan.prefill_delta_slots ==
              std::max(1, resolved_shared.plan.n_expert - resolved_shared.plan.cache_slots));
        CHECK(resolved_shared.plan.decode_estimated_bytes < resolved_shared.plan.estimated_bytes);
        CHECK(resolved_shared.plan.estimated_bytes <= int64_t(shared_probe.budget_mb) * 1000000);

        // Also verify !has_layout scalar fallback path preserves shared_pf_dec_pool & recomputes delta_slots.
        auto scalar_shared = shared_probe;
        scalar_shared.layout = {};
        const auto resolved_scalar = resolve_moe_profile(scalar_shared, {}, {});
        CHECK(resolved_scalar.probe.chunk_paging && resolved_scalar.probe.shared_pf_dec_pool);
        CHECK(resolved_scalar.plan.shared_pf_dec_pool && resolved_scalar.paging_fallback.empty());
        CHECK(resolved_scalar.plan.prefill_delta_slots ==
              std::max(1, resolved_scalar.plan.n_expert - resolved_scalar.plan.cache_slots));
        CHECK(resolved_scalar.plan.prefill_delta_bytes > 0);
        CHECK(resolved_scalar.plan.estimated_bytes <= int64_t(scalar_shared.budget_mb) * 1000000);
    }

    // Regression (P1 #2): plan_moe_chunks uses layout.layer_bytes.size() (32 & 48 layers) even when
    // probe.n_active_layers remains at its default 40.
    for (int n_layers : {32, 48}) {
        MoeMemoryProbe non40;
        // Intentionally leave non40.n_active_layers at default 40!
        CHECK(non40.n_active_layers == 40);
        for (int il = 0; il < n_layers; ++il) {
            const size_t bytes = (size_t) (il == 0 ? 2 : 1) * 1024 * 1024;
            non40.layout.add(il, {1, nullptr, GGML_TYPE_F32, 1, 1, false, bytes, bytes, 1});
        }
        non40.layout.finish();
        int non40_chunks = 0;
        const auto non40_geom = plan_moe_chunks(non40, 160, 12, 4, true, non40_chunks);
        CHECK(non40_geom.k == 4);
        CHECK(non40_chunks >= 3 * n_layers + 6 && non40_chunks < 4 * n_layers);
        CHECK(moe_nonuniform_pool_bytes(non40, non40_geom, non40_chunks) <= 160 * non40.layout.slot_bytes);
    }

    // Regression (P2 #1): 128-expert models default bank to n_expert (128), not hardcoded 256.
    {
        MoeMemoryProbe e128;
        e128.n_expert = 128;
        e128.n_expert_used = 8;
        e128.budget_mb = 10200;
        e128.phase_reuse = false;
        set_test_layout(e128, {{48, 128LL * (1 << 20)}});
        const auto p128 = moe_plan_memory(e128);
        CHECK(p128.bank == 128);
        CHECK(p128.bank_bytes == e128.layout.bank_bytes(128LL * p128.prefill_banks));
    }

    // Regression (P2 #2): resolve_moe_window rejects non-positive n_expert / n_expert_used cleanly.
    {
        MoeMemoryPlan bad_plan = moe_plan_memory(probe);
        bad_plan.n_expert_used = 0;
        CHECK(resolve_moe_window(probe, bad_plan, {16, 0, 2, false}) != nullptr);
        bad_plan = moe_plan_memory(probe);
        bad_plan.n_expert = 0;
        CHECK(resolve_moe_window(probe, bad_plan, {16, 0, 2, false}) != nullptr);
    }

    // Regression (P0): MiniCPM5-15B-A2.5B (n_expert=160, n_expert_used=16, bank=160, ubatch=256)
    // must NOT falsely trip partial-bank ubatch capacity check against hardcoded 256, while a true
    // partial bank (bank=80 < 160) still enforces ubatch <= bank / n_expert_used (80/16 = 5).
    {
        MoeMemoryProbe mc5;
        mc5.budget_mb = 12400;
        mc5.phys_ram_bytes = 16LL * (1LL << 30);
        mc5.n_active_layers = 27;
        mc5.n_attention_layers = 28;
        mc5.n_expert = 160;
        mc5.n_expert_used = 16;
        mc5.dense_bytes = 986587680LL;
        mc5.draft_bytes = 246325152LL;
        mc5.draft_n_max = 3;
        mc5.is_minicpm5 = true;
        mc5.is_hybrid_gdn = false;
        mc5.chunk_paging = true;
        mc5.shared_pf_dec_pool = true;
        set_test_layout(mc5, {{27, 216268800LL}});
        const auto resolved_mc5 = resolve_moe_profile(mc5, {}, {});
        CHECK(resolved_mc5.plan.bank == 160 && resolved_mc5.plan.ubatch == 256);
        CHECK(resolved_mc5.plan.cache_slots == 160 && resolved_mc5.plan.prefetch == 0);
        CHECK(resolved_mc5.probe.chunk_paging && resolved_mc5.paging_fallback.empty());

        // Partial bank (80 < 160): ubatch=5 (<= 80/16) passes; ubatch=6 (> 80/16) rejects.
        auto partial = mc5;
        partial.requested_bank = 80;
        partial.requested_ubatch = 5;
        const auto ok_partial = resolve_moe_profile(partial, {}, {});
        CHECK(ok_partial.plan.bank == 80 && ok_partial.plan.ubatch == 5);

        partial.requested_ubatch = 6;
        CHECK(fails_with([&] { resolve_moe_profile(partial, {}, {}); },
                         "ubatch exceeds the expert bank capacity"));
    }

    std::printf("test-moe-profile-plan: all checks passed\n");
    return 0;
}
