// Host-only checks for the internal MoE model declaration, manifest layout
// preflight and capability descriptor.

#include "../src/llama-moe-plan.h"

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

static int failures = 0;

static void expect_true(const char * text, bool ok, int line) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s:%d: %s\n", __FILE__, line, text);
    }
}

#define EXPECT_TRUE(expr) expect_true(#expr, (bool) (expr), __LINE__)

static bool contains(const std::string & text, const char * part) {
    return text.find(part) != std::string::npos;
}

template <typename Fn>
static bool fails_with(Fn && fn, const char * part) {
    try {
        fn();
    } catch (const std::exception & error) {
        if (!contains(error.what(), part)) {
            std::printf("FAIL unexpected error: %s (wanted '%s')\n", error.what(), part);
            return false;
        }
        return true;
    }
    return false;
}

static void test_execution_plan() {
    using namespace llama_moe;
    auto reg = qwen_hybrid_registration(LLM_ARCH_QWEN4EXP);
    const auto split = compile_moe_layer_execution(reg.spec, reg.trunk, moe_expert_family_split, true);
    EXPECT_TRUE(split.slots && split.standard_split && split.paging && split.paging_limit == moe_path_limit::MOE_PATH_LIMIT_NONE);
    const auto fused = compile_moe_layer_execution(reg.spec, reg.trunk, moe_expert_family_fused, true);
    EXPECT_TRUE(fused.slots && !fused.standard_split && !fused.paging);
    EXPECT_TRUE(fused.paging_limit == moe_path_limit::MOE_PATH_LIMIT_SPLIT_LAYOUT_REQUIRED);
    EXPECT_TRUE(contains(fused.paging_reason(), "gate/up/down"));
    const auto native = compile_moe_layer_execution(reg.spec, reg.trunk, 0, false);
    EXPECT_TRUE(!native.slots && !native.paging && native.paging_limit == moe_path_limit::MOE_PATH_LIMIT_NATIVE_GGUF);
    const auto mtp = compile_moe_layer_execution(reg.spec, reg.mtp, moe_expert_family_split, true);
    EXPECT_TRUE(!mtp.slots && !mtp.paging && mtp.paging_limit == moe_path_limit::MOE_PATH_LIMIT_MTP_LAYER);
    auto dense = reg.trunk;
    dense.ffn = moe_layer_ffn::MOE_LAYER_FFN_DENSE;
    const auto d = compile_moe_layer_execution(reg.spec, dense, 0, true);
    EXPECT_TRUE(!d.slots && !d.paging && d.paging_limit == moe_path_limit::MOE_PATH_LIMIT_DENSE_LAYER);
    reg.spec.chunk_paging = false;
    const auto static_only = compile_moe_layer_execution(reg.spec, reg.trunk, moe_expert_family_split, true);
    EXPECT_TRUE(static_only.slots && static_only.standard_split && !static_only.paging);
    EXPECT_TRUE(static_only.paging_limit == moe_path_limit::MOE_PATH_LIMIT_UNSUPPORTED_MODEL);
}

static void test_capabilities() {
    using namespace llama_moe;
    const auto q3 = moe_model_spec_for(LLM_ARCH_QWEN3MOE);
    EXPECT_TRUE(q3.external_experts && !q3.hybrid_gdn && !q3.prefill_acceleration);
    EXPECT_TRUE(!q3.mtp);
    EXPECT_TRUE(moe_model_supports_layout(q3, moe_expert_family_split));
    EXPECT_TRUE(!moe_model_supports_layout(q3, moe_expert_family_fused));
    EXPECT_TRUE(!moe_model_supports_layout(q3, moe_expert_family_no_gate));
    EXPECT_TRUE(!q3.dynamic_window && !q3.phase_reuse && !q3.shared_pf_dec_pool && !q3.chunk_paging);

    for (const llm_arch arch : { LLM_ARCH_QWEN35MOE, LLM_ARCH_QWEN4EXP }) {
        const auto spec = moe_model_spec_for(arch);
        EXPECT_TRUE(spec.external_experts && spec.hybrid_gdn && spec.prefill_acceleration);
        EXPECT_TRUE(spec.dynamic_window && spec.phase_reuse && spec.shared_pf_dec_pool && spec.chunk_paging);
        EXPECT_TRUE(spec.mtp);
        EXPECT_TRUE(moe_model_supports_layout(spec, moe_expert_family_split));
        EXPECT_TRUE(moe_model_supports_layout(spec, moe_expert_family_fused));
        EXPECT_TRUE(!moe_model_supports_layout(spec, moe_expert_family_no_gate));
    }

    for (const llm_arch arch : { LLM_ARCH_QWEN3, LLM_ARCH_QWEN35, LLM_ARCH_STEP35, LLM_ARCH_UNKNOWN }) {
        const auto spec = moe_model_spec_for(arch);
        EXPECT_TRUE(!spec.external_experts && !spec.dynamic_window && !spec.phase_reuse &&
                    !spec.shared_pf_dec_pool && !spec.chunk_paging && spec.expert_layouts == 0);
        EXPECT_TRUE(!spec.mtp);
        EXPECT_TRUE(!moe_model_supports_layout(spec, moe_expert_family_split));
        EXPECT_TRUE(!moe_model_supports_layout(spec, moe_expert_family_fused));
    }
}

static void test_expert_family_layouts() {
    using namespace llama_moe;
    EXPECT_TRUE(moe_expert_layout_valid(moe_expert_family_split));
    EXPECT_TRUE(moe_expert_layout_valid(moe_expert_family_fused));
    const uint8_t invalid[] = {
        0,
        MOE_EXPERT_FAMILY_BIT_GATE,
        MOE_EXPERT_FAMILY_BIT_GATE | MOE_EXPERT_FAMILY_BIT_UP,
        MOE_EXPERT_FAMILY_BIT_GATE | MOE_EXPERT_FAMILY_BIT_DOWN,
        MOE_EXPERT_FAMILY_BIT_UP | MOE_EXPERT_FAMILY_BIT_DOWN,
        MOE_EXPERT_FAMILY_BIT_GATE_UP,
        moe_expert_family_split | MOE_EXPERT_FAMILY_BIT_GATE_UP,
    };
    for (uint8_t mask : invalid) {
        EXPECT_TRUE(!moe_expert_layout_valid(mask));
    }
    EXPECT_TRUE(moe_model_spec_for(LLM_ARCH_QWEN35MOE).expert_layouts ==
                (MOE_MODEL_LAYOUT_BIT_SPLIT | MOE_MODEL_LAYOUT_BIT_FUSED));
    EXPECT_TRUE(!moe_model_supports_layout(moe_model_spec_for(LLM_ARCH_QWEN35MOE), 0));
}

static void test_layer_declarations() {
    using namespace llama_moe;
    moe_model_meta q3_meta;
    q3_meta.n_layer = 48;
    q3_meta.n_expert = 128;
    q3_meta.n_expert_used = 8;
    const auto q3 = moe_model_declare(LLM_ARCH_QWEN3MOE, q3_meta);
    EXPECT_TRUE(q3.layers.size() == 48);
    EXPECT_TRUE(q3.at(0) && q3.at(0)->ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED);
    EXPECT_TRUE(q3.at(47) && q3.at(47)->stage == moe_layer_stage::MOE_LAYER_STAGE_TRUNK);
    EXPECT_TRUE(q3.at(0)->has_gate && !q3.at(0)->has_shared && q3.at(0)->has_router);
    EXPECT_TRUE(q3.at(0)->allowed_layouts == MOE_MODEL_LAYOUT_BIT_SPLIT);

    moe_model_meta q35_meta;
    q35_meta.n_layer = 41;
    q35_meta.nextn_predict_layers = 1;
    q35_meta.n_expert = 256;
    q35_meta.n_expert_used = 8;
    for (const llm_arch arch : { LLM_ARCH_QWEN35MOE, LLM_ARCH_QWEN4EXP }) {
        const auto decl = moe_model_declare(arch, q35_meta);
        EXPECT_TRUE(decl.layers.size() == 41);
        EXPECT_TRUE(decl.at(0) && decl.at(0)->stage == moe_layer_stage::MOE_LAYER_STAGE_TRUNK);
        EXPECT_TRUE(decl.at(39) && decl.at(39)->stage == moe_layer_stage::MOE_LAYER_STAGE_TRUNK);
        EXPECT_TRUE(decl.at(40) && decl.at(40)->stage == moe_layer_stage::MOE_LAYER_STAGE_MTP);
        EXPECT_TRUE(decl.at(40)->ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED && decl.at(40)->has_shared);
        EXPECT_TRUE(decl.at(40)->allowed_layouts ==
                    (MOE_MODEL_LAYOUT_BIT_SPLIT | MOE_MODEL_LAYOUT_BIT_FUSED));
    }

    // A fourth model can be described through the registration template
    // (dense 0,1,3,5, routed 2,4,6, MTP 7) without a new switch in common code.
    moe_model_registration fourth;
    fourth.arch = LLM_ARCH_UNKNOWN;
    fourth.spec.external_experts = true;
    fourth.spec.mtp = true;
    fourth.spec.expert_layouts = MOE_MODEL_LAYOUT_BIT_SPLIT | MOE_MODEL_LAYOUT_BIT_FUSED;
    fourth.trunk.ffn = moe_layer_ffn::MOE_LAYER_FFN_ROUTED;
    fourth.trunk.has_router = true;
    fourth.trunk.has_gate = true;
    fourth.trunk.has_shared = true;
    fourth.trunk.allowed_layouts = MOE_MODEL_LAYOUT_BIT_SPLIT | MOE_MODEL_LAYOUT_BIT_FUSED;
    fourth.mtp = fourth.trunk;
    for (uint32_t dense : { 0u, 1u, 3u, 5u }) {
        moe_layer_decl layer;
        layer.stage = moe_layer_stage::MOE_LAYER_STAGE_TRUNK;
        layer.ffn = moe_layer_ffn::MOE_LAYER_FFN_DENSE;
        layer.has_router = false;
        layer.has_gate = false;
        layer.has_shared = false;
        layer.allowed_layouts = 0;
        fourth.overrides.emplace_back(dense, layer);
    }
    moe_model_meta fourth_meta;
    fourth_meta.n_layer = 8;
    fourth_meta.nextn_predict_layers = 1;
    fourth_meta.n_expert = 256;
    fourth_meta.n_expert_used = 8;
    const auto fourth_decl = moe_model_build_declaration(fourth, fourth_meta);
    EXPECT_TRUE(fourth_decl.layers.size() == 8);
    for (uint32_t dense : { 0u, 1u, 3u, 5u }) {
        EXPECT_TRUE(fourth_decl.at(dense)->ffn == moe_layer_ffn::MOE_LAYER_FFN_DENSE &&
                    !fourth_decl.at(dense)->has_router && !fourth_decl.at(dense)->has_gate);
    }
    for (uint32_t routed : { 2u, 4u, 6u }) {
        EXPECT_TRUE(fourth_decl.at(routed)->ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED &&
                    fourth_decl.at(routed)->has_shared);
    }
    EXPECT_TRUE(fourth_decl.at(7)->stage == moe_layer_stage::MOE_LAYER_STAGE_MTP);

    EXPECT_TRUE(fails_with([&] {
        moe_model_meta bad = q35_meta;
        bad.nextn_predict_layers = 41;
        (void) moe_model_declare(LLM_ARCH_QWEN35MOE, bad);
    }, "nextn_predict_layers"));
    EXPECT_TRUE(fails_with([&] {
        moe_model_meta bad = q3_meta;
        bad.nextn_predict_layers = 1;
        (void) moe_model_declare(LLM_ARCH_QWEN3MOE, bad);
    }, "does not declare MTP"));
}

int main() {
    test_capabilities();
    test_execution_plan();
    test_expert_family_layouts();
    test_layer_declarations();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok   moe-model-spec\n");
    return 0;
}
