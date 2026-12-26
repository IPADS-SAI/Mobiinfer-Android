// Host unit tests for the unified MoE model specification, architecture
// registry, pack/quant descriptors, static execution plan, and physical
// bank layout grouping (src/llama-moe-model-spec.h, llama-moe-plan.h,
// llama-moe-layout.h).

#include "../src/llama-moe-layout.h"
#include "../src/llama-moe-plan.h"

#include <cstdio>
#include <exception>
#include <limits>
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

static void test_capabilities() {
    using namespace llama_moe;

    const auto q3 = moe_model_spec_for(LLM_ARCH_QWEN3MOE);
    EXPECT_TRUE(q3.external_experts && !q3.hybrid_gdn && !q3.prefill_acceleration);
    EXPECT_TRUE(!q3.mtp);
    EXPECT_TRUE(moe_model_supports_layout(q3, moe_expert_family_split));
    EXPECT_TRUE(!moe_model_supports_layout(q3, moe_expert_family_fused));
    EXPECT_TRUE(!moe_model_supports_layout(q3, moe_expert_family_no_gate));
    EXPECT_TRUE(!q3.dynamic_window && !q3.phase_reuse && !q3.shared_pf_dec_pool && !q3.chunk_paging);
    EXPECT_TRUE(moe_chunk_paging_arch_rejection(LLM_ARCH_QWEN3MOE) != nullptr);

    for (const llm_arch arch : { LLM_ARCH_QWEN35MOE, LLM_ARCH_QWEN4EXP }) {
        const auto spec = moe_model_spec_for(arch);
        EXPECT_TRUE(spec.external_experts && spec.hybrid_gdn && spec.prefill_acceleration);
        EXPECT_TRUE(spec.dynamic_window && spec.phase_reuse && spec.shared_pf_dec_pool && spec.chunk_paging);
        EXPECT_TRUE(moe_chunk_paging_arch_rejection(arch) == nullptr);
        EXPECT_TRUE(spec.mtp);
        EXPECT_TRUE(moe_model_supports_layout(spec, moe_expert_family_split));
        EXPECT_TRUE(moe_model_supports_layout(spec, moe_expert_family_fused));
        EXPECT_TRUE(!moe_model_supports_layout(spec, moe_expert_family_no_gate));
    }

    {
        const auto m5 = moe_model_spec_for(LLM_ARCH_MINICPM5_MOE);
        EXPECT_TRUE(m5.external_experts && !m5.hybrid_gdn && m5.prefill_acceleration);
        EXPECT_TRUE(m5.dynamic_window && m5.phase_reuse && m5.shared_pf_dec_pool && m5.chunk_paging);
        EXPECT_TRUE(moe_chunk_paging_arch_rejection(LLM_ARCH_MINICPM5_MOE) == nullptr);
        EXPECT_TRUE(!m5.mtp);
        EXPECT_TRUE(moe_model_supports_layout(m5, moe_expert_family_split));
        EXPECT_TRUE(moe_model_supports_layout(m5, moe_expert_family_fused));
        EXPECT_TRUE(!moe_model_supports_layout(m5, moe_expert_family_no_gate));

        moe_model_meta m5_meta;
        m5_meta.n_layer            = 28;
        m5_meta.n_layer_dense_lead = 1;
        m5_meta.n_expert           = 160;
        m5_meta.n_expert_used      = 16;
        m5_meta.n_embd             = 2560;
        m5_meta.n_ff_exp           = 512;
        const auto decl = moe_model_declare(LLM_ARCH_MINICPM5_MOE, m5_meta);
        EXPECT_TRUE(decl.layers.size() == 28);
        EXPECT_TRUE(decl.routed_layer_count() == 27);
        EXPECT_TRUE(decl.trunk_routed_layer_count() == 27);
        EXPECT_TRUE(decl.at(0) != nullptr && decl.at(0)->ffn == moe_layer_ffn::MOE_LAYER_FFN_DENSE);
        EXPECT_TRUE(decl.at(0) != nullptr && !decl.at(0)->has_shared);
        EXPECT_TRUE(decl.at(1) != nullptr && decl.at(1)->ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED);
        EXPECT_TRUE(decl.at(1) != nullptr && decl.at(1)->has_shared);
    }

    for (const llm_arch arch : { LLM_ARCH_QWEN3, LLM_ARCH_QWEN35, LLM_ARCH_STEP35, LLM_ARCH_UNKNOWN }) {
        const auto spec = moe_model_spec_for(arch);
        EXPECT_TRUE(!spec.external_experts && !spec.dynamic_window && !spec.phase_reuse &&
                    !spec.shared_pf_dec_pool && !spec.chunk_paging && spec.expert_layouts == 0);
        EXPECT_TRUE(moe_chunk_paging_arch_rejection(arch) != nullptr);
        EXPECT_TRUE(!spec.mtp);
        EXPECT_TRUE(!moe_model_supports_layout(spec, moe_expert_family_split));
        EXPECT_TRUE(!moe_model_supports_layout(spec, moe_expert_family_fused));
    }
}

static void test_expert_family_layouts_and_packs() {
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

    EXPECT_TRUE(parse_moe_pack_layout("") == moe_pack_layout::MOE_PACK_LAYOUT_RAW);
    EXPECT_TRUE(parse_moe_pack_layout("hexagon-tiled-v1") == moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_V1);
    EXPECT_TRUE(parse_moe_pack_layout("hexagon-tiled-q3k-compact-v1") == moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1);
    EXPECT_TRUE(parse_moe_pack_layout("hexagon-tiled-v99") == moe_pack_layout::MOE_PACK_LAYOUT_UNKNOWN);

    EXPECT_TRUE(!moe_pack_is_tiled(moe_pack_layout::MOE_PACK_LAYOUT_RAW));
    EXPECT_TRUE(moe_pack_is_tiled(moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_V1));
    EXPECT_TRUE(moe_pack_is_tiled(moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1));
    EXPECT_TRUE(!moe_pack_is_tiled(moe_pack_layout::MOE_PACK_LAYOUT_UNKNOWN));

    EXPECT_TRUE(!moe_pack_requires_checksums(moe_pack_layout::MOE_PACK_LAYOUT_RAW));
    EXPECT_TRUE(!moe_pack_requires_checksums(moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_V1));
    EXPECT_TRUE(moe_pack_requires_checksums(moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1));

    EXPECT_TRUE(moe_pack_is_compact_q3k(moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1, GGML_TYPE_Q3_K));
    EXPECT_TRUE(!moe_pack_is_compact_q3k(moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1, GGML_TYPE_Q2_K));
    EXPECT_TRUE(!moe_pack_is_compact_q3k(moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_Q3K_COMPACT_V1, GGML_TYPE_Q4_0));
    EXPECT_TRUE(!moe_pack_is_compact_q3k(moe_pack_layout::MOE_PACK_LAYOUT_HEXAGON_TILED_V1, GGML_TYPE_Q3_K));

    // Shard path hygiene guards against traversal, backslashes, NULs, and malformed segments.
    EXPECT_TRUE(valid_shard_path("layer_000.bin"));
    EXPECT_TRUE(valid_shard_path("shards/layer_000.bin"));
    EXPECT_TRUE(!valid_shard_path(""));
    EXPECT_TRUE(!valid_shard_path("."));
    EXPECT_TRUE(!valid_shard_path(".."));
    EXPECT_TRUE(!valid_shard_path("../layer_000.bin"));
    EXPECT_TRUE(!valid_shard_path("a/../layer_000.bin"));
    EXPECT_TRUE(!valid_shard_path("./layer_000.bin"));
    EXPECT_TRUE(!valid_shard_path("a/./b.bin"));
    EXPECT_TRUE(!valid_shard_path("a//b.bin"));
    EXPECT_TRUE(!valid_shard_path("shards/"));
    EXPECT_TRUE(!valid_shard_path("/etc/passwd"));
    EXPECT_TRUE(!valid_shard_path("..\\..\\etc\\passwd"));
    EXPECT_TRUE(!valid_shard_path("shards\\layer_000.bin"));
    EXPECT_TRUE(!valid_shard_path(std::filesystem::path(std::string("a\0b.bin", 7))));

    // Out-of-range ggml_type must return 0 safely without indexing ggml tables.
    EXPECT_TRUE(moe_expert_bytes_expected(GGML_TYPE_COUNT, 2048, 512) == 0);
    EXPECT_TRUE(moe_expert_bytes_expected((ggml_type) -1, 2048, 512) == 0);
}

static void test_execution_plan() {
    using namespace llama_moe;

    auto reg = qwen_hybrid_registration(LLM_ARCH_QWEN4EXP);
    const auto split = compile_moe_layer_execution(reg.spec, reg.trunk, moe_expert_family_split, true);
    EXPECT_TRUE(split.slots && split.standard_split && split.paging &&
                split.paging_limit == moe_path_limit::MOE_PATH_LIMIT_NONE);

    const auto fused = compile_moe_layer_execution(reg.spec, reg.trunk, moe_expert_family_fused, true);
    EXPECT_TRUE(fused.slots && !fused.standard_split && !fused.paging);
    EXPECT_TRUE(fused.paging_limit == moe_path_limit::MOE_PATH_LIMIT_SPLIT_LAYOUT_REQUIRED);
    EXPECT_TRUE(contains(fused.paging_reason(), "gate/up/down"));

    const auto native = compile_moe_layer_execution(reg.spec, reg.trunk, 0, false);
    EXPECT_TRUE(!native.slots && !native.paging &&
                native.paging_limit == moe_path_limit::MOE_PATH_LIMIT_NATIVE_GGUF);

    const auto mtp = compile_moe_layer_execution(reg.spec, reg.mtp, moe_expert_family_split, true);
    EXPECT_TRUE(!mtp.slots && !mtp.paging &&
                mtp.paging_limit == moe_path_limit::MOE_PATH_LIMIT_MTP_LAYER);

    auto dense = reg.trunk;
    dense.ffn = moe_layer_ffn::MOE_LAYER_FFN_DENSE;
    const auto d = compile_moe_layer_execution(reg.spec, dense, 0, true);
    EXPECT_TRUE(!d.slots && !d.paging && d.paging_limit == moe_path_limit::MOE_PATH_LIMIT_DENSE_LAYER);

    reg.spec.chunk_paging = false;
    const auto static_only = compile_moe_layer_execution(reg.spec, reg.trunk, moe_expert_family_split, true);
    EXPECT_TRUE(static_only.slots && static_only.standard_split && !static_only.paging);
    EXPECT_TRUE(static_only.paging_limit == moe_path_limit::MOE_PATH_LIMIT_UNSUPPORTED_MODEL);

    EXPECT_TRUE(paging_rejection({ split, mtp }) == nullptr);
    EXPECT_TRUE(paging_rejection({ split, fused }) != nullptr);
    EXPECT_TRUE(contains(paging_rejection({}), "no external routed layers"));
}

// Verify exact layer / expert / pack / quant invariants across every supported
// production MoE model family in MobiInfer-Android:
//   - Qwen4-35B-A3B (Q2_K, Q3_K Compact, Q4_0)
//   - MiniCPM-V-4.7 (Q2_K 40L, Q3 40+1 MTP)
//   - Qwen3.5-35B-A3B (Q4_K_M, Q2_K, Q3_K_M)
//   - Sage-A1.5 (Q4_K_M)
//   - Qwen3-30B-A3B (Q4_K_M)
static void test_supported_model_families() {
    using namespace llama_moe;

    struct family_case {
        const char * name;
        llm_arch arch;
        uint32_t n_layer;
        uint32_t nextn_predict_layers;
        uint32_t n_expert;
        uint32_t n_expert_used;
        int64_t n_embd;
        int64_t n_ff_exp;
        ggml_type quant;
        const char * backend_layout;
        bool expect_compact_q3k;
        bool expect_chunk_paging;
        bool expect_hybrid_gdn;
        bool expect_fused_supported;
        size_t expected_single_matrix_bytes;
    };

    const family_case cases[] = {
        // Qwen4-35B-A3B Q2_K / Q3_K Compact / Q4_0
        { "Qwen4-35B-A3B-Q2_K", LLM_ARCH_QWEN4EXP, 40, 0, 256, 8, 2048, 512,
          GGML_TYPE_Q2_K, "hexagon-tiled-v1", false, true, true, true, 344064 },
        { "Qwen4-35B-A3B-Q3_K-Compact", LLM_ARCH_QWEN4EXP, 40, 0, 256, 8, 2048, 512,
          GGML_TYPE_Q3_K, "hexagon-tiled-q3k-compact-v1", true, true, true, true, 450560 },
        { "Qwen4-35B-A3B-Q4_0", LLM_ARCH_QWEN4EXP, 40, 0, 256, 8, 2048, 512,
          GGML_TYPE_Q4_0, "hexagon-tiled-v1", false, true, true, true, 589824 },

        // MiniCPM-V-4.7 (Q2_K raw/tiled 40L, Q3 tiled 40 trunk + 1 MTP)
        { "MiniCPM-V-4.7-Q2_K", LLM_ARCH_QWEN35MOE, 40, 0, 256, 8, 2048, 512,
          GGML_TYPE_Q2_K, "", false, true, true, true, 344064 },
        { "MiniCPM-V-4.7-Q3", LLM_ARCH_QWEN35MOE, 41, 1, 256, 8, 2048, 512,
          GGML_TYPE_Q3_K, "hexagon-tiled-v1", false, true, true, true, 450560 },

        // Qwen3.5-35B-A3B (Q4_K_M, Q2_K, Q3_K_M — 40 trunk + 1 MTP = 41L)
        { "Qwen3.5-35B-A3B-Q4_K_M", LLM_ARCH_QWEN35MOE, 41, 1, 256, 8, 2048, 512,
          GGML_TYPE_Q4_K, "hexagon-tiled-v1", false, true, true, true, 589824 },
        { "Qwen3.5-35B-A3B-Q2_K", LLM_ARCH_QWEN35MOE, 41, 1, 256, 8, 2048, 512,
          GGML_TYPE_Q2_K, "hexagon-tiled-v1", false, true, true, true, 344064 },
        { "Qwen3.5-35B-A3B-Q3_K_M", LLM_ARCH_QWEN35MOE, 41, 1, 256, 8, 2048, 512,
          GGML_TYPE_Q3_K, "hexagon-tiled-v1", false, true, true, true, 450560 },

        // Sage-A1.5 (qwen35moe, 40 trunk + 1 MTP = 41L)
        { "Sage-A1.5-Q4_K_M", LLM_ARCH_QWEN35MOE, 41, 1, 256, 8, 2048, 512,
          GGML_TYPE_Q4_K, "hexagon-tiled-v1", false, true, true, true, 589824 },

        // Qwen3-30B-A3B (qwen3moe, 48 trunk layers, 0 MTP, 128 experts, n_ff_exp=768)
        { "Qwen3-30B-A3B-Q4_K_M", LLM_ARCH_QWEN3MOE, 48, 0, 128, 8, 2048, 768,
          GGML_TYPE_Q4_K, "hexagon-tiled-v1", false, false, false, false, 884736 },
    };

    for (const auto & tc : cases) {
        const auto * reg = moe_model_registration_for(tc.arch);
        EXPECT_TRUE(reg != nullptr);
        if (!reg) {
            continue;
        }

        moe_model_meta meta;
        meta.n_layer = tc.n_layer;
        meta.nextn_predict_layers = tc.nextn_predict_layers;
        meta.n_expert = tc.n_expert;
        meta.n_expert_used = tc.n_expert_used;
        meta.n_embd = tc.n_embd;
        meta.n_ff_exp = tc.n_ff_exp;

        const auto decl = moe_model_declare(tc.arch, meta);
        EXPECT_TRUE(decl.arch == tc.arch);
        EXPECT_TRUE(decl.spec.external_experts);
        EXPECT_TRUE(decl.spec.hybrid_gdn == tc.expect_hybrid_gdn);
        EXPECT_TRUE(decl.spec.chunk_paging == tc.expect_chunk_paging);
        EXPECT_TRUE(moe_model_supports_layout(decl.spec, moe_expert_family_split));
        EXPECT_TRUE(moe_model_supports_layout(decl.spec, moe_expert_family_fused) == tc.expect_fused_supported);
        EXPECT_TRUE(decl.layers.size() == tc.n_layer);
        EXPECT_TRUE(decl.routed_layer_count() == tc.n_layer);
        EXPECT_TRUE(decl.trunk_routed_layer_count() == tc.n_layer - tc.nextn_predict_layers);

        const uint32_t first_mtp = tc.n_layer - tc.nextn_predict_layers;
        std::vector<moe_layer_execution> plan;
        plan.reserve(tc.n_layer);
        for (uint32_t il = 0; il < tc.n_layer; ++il) {
            const auto * layer = decl.at(il);
            EXPECT_TRUE(layer != nullptr);
            const auto expected_stage = il < first_mtp
                ? moe_layer_stage::MOE_LAYER_STAGE_TRUNK
                : moe_layer_stage::MOE_LAYER_STAGE_MTP;
            EXPECT_TRUE(layer->stage == expected_stage);
            EXPECT_TRUE(layer->ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED);
            EXPECT_TRUE(layer->has_shared == tc.expect_hybrid_gdn);

            const auto exec = compile_moe_layer_execution(decl.spec, *layer, moe_expert_family_split, true);
            if (il < first_mtp) {
                EXPECT_TRUE(exec.slots && exec.standard_split);
                EXPECT_TRUE(exec.paging == tc.expect_chunk_paging);
            } else {
                EXPECT_TRUE(!exec.slots && !exec.paging);
                EXPECT_TRUE(exec.paging_limit == moe_path_limit::MOE_PATH_LIMIT_MTP_LAYER);
            }
            plan.push_back(exec);
        }
        EXPECT_TRUE((paging_rejection(plan) == nullptr) == tc.expect_chunk_paging);

        // Verify pack layout & compact Q3_K invariants.
        const auto pack = parse_moe_pack_layout(tc.backend_layout);
        EXPECT_TRUE(pack != moe_pack_layout::MOE_PACK_LAYOUT_UNKNOWN);
        EXPECT_TRUE(moe_pack_is_compact_q3k(pack, tc.quant) == tc.expect_compact_q3k);
        EXPECT_TRUE(moe_pack_requires_checksums(pack) == tc.expect_compact_q3k);

        // Verify exact tensor shapes & per-expert quant byte sizes across gate/up/down/gate_up.
        const auto [g_cols, g_rows] = moe_expert_shape(MOE_EXPERT_FAMILY_BIT_GATE, meta);
        const auto [u_cols, u_rows] = moe_expert_shape(MOE_EXPERT_FAMILY_BIT_UP, meta);
        const auto [d_cols, d_rows] = moe_expert_shape(MOE_EXPERT_FAMILY_BIT_DOWN, meta);
        const auto [gu_cols, gu_rows] = moe_expert_shape(MOE_EXPERT_FAMILY_BIT_GATE_UP, meta);

        EXPECT_TRUE(g_cols == tc.n_embd && g_rows == tc.n_ff_exp);
        EXPECT_TRUE(u_cols == tc.n_embd && u_rows == tc.n_ff_exp);
        EXPECT_TRUE(d_cols == tc.n_ff_exp && d_rows == tc.n_embd);
        EXPECT_TRUE(gu_cols == tc.n_embd && gu_rows == tc.n_ff_exp * 2);

        EXPECT_TRUE(moe_expert_bytes_valid(tc.quant, g_cols, g_rows, tc.expected_single_matrix_bytes));
        EXPECT_TRUE(moe_expert_bytes_valid(tc.quant, u_cols, u_rows, tc.expected_single_matrix_bytes));
        EXPECT_TRUE(moe_expert_bytes_valid(tc.quant, d_cols, d_rows, tc.expected_single_matrix_bytes));
        EXPECT_TRUE(moe_expert_bytes_valid(tc.quant, gu_cols, gu_rows, tc.expected_single_matrix_bytes * 2));
        EXPECT_TRUE(!moe_expert_bytes_valid(tc.quant, g_cols, g_rows, tc.expected_single_matrix_bytes - 1));
    }
}

static void test_layer_declarations_and_overrides() {
    using namespace llama_moe;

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
    EXPECT_TRUE(fourth_decl.routed_layer_count() == 4);
    EXPECT_TRUE(fourth_decl.trunk_routed_layer_count() == 3);
    for (uint32_t dense : { 0u, 1u, 3u, 5u }) {
        EXPECT_TRUE(fourth_decl.at(dense)->ffn == moe_layer_ffn::MOE_LAYER_FFN_DENSE &&
                    !fourth_decl.at(dense)->has_router && !fourth_decl.at(dense)->has_gate);
    }
    for (uint32_t routed : { 2u, 4u, 6u }) {
        EXPECT_TRUE(fourth_decl.at(routed)->ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED &&
                    fourth_decl.at(routed)->has_shared);
    }
    EXPECT_TRUE(fourth_decl.at(7)->stage == moe_layer_stage::MOE_LAYER_STAGE_MTP);

    moe_model_meta bad_q35;
    bad_q35.n_layer = 41;
    bad_q35.nextn_predict_layers = 41;
    EXPECT_TRUE(fails_with([&] {
        (void) moe_model_declare(LLM_ARCH_QWEN35MOE, bad_q35);
    }, "nextn_predict_layers"));

    moe_model_meta bad_q3;
    bad_q3.n_layer = 48;
    bad_q3.nextn_predict_layers = 1;
    EXPECT_TRUE(fails_with([&] {
        (void) moe_model_declare(LLM_ARCH_QWEN3MOE, bad_q3);
    }, "does not declare MTP"));

    moe_model_meta zero_layers;
    zero_layers.n_layer = 0;
    EXPECT_TRUE(fails_with([&] {
        (void) moe_model_declare(LLM_ARCH_QWEN4EXP, zero_layers);
    }, "n_layer > 0"));
}

static void test_expert_layout_grouping() {
    using namespace llama_moe;

    // Layer split mapping matches normalized GGUF split boundaries.
    const std::vector<float> splits = { 0.5f, 1.0f };
    EXPECT_TRUE(layer_device_index(0, 4, splits) == 0);
    EXPECT_TRUE(layer_device_index(1, 4, splits) == 0);
    EXPECT_TRUE(layer_device_index(2, 4, splits) == 1);
    EXPECT_TRUE(layer_device_index(3, 4, splits) == 1);

    EXPECT_TRUE(bank_slots(256, 80, false) == 336);
    EXPECT_TRUE(bank_slots(256, 80, true) == 256);
    EXPECT_TRUE(bank_slots(256, 320, true) == 320);

    // Heterogeneous per-layer quant grouping: layers 0 and 1 share Q2_K gate/up/down,
    // while layer 2 upgrades down to Q4_0 -> must produce 2 distinct delta packs!
    expert_layout layout;
    const expert_bank_key gate_q2 { 1, nullptr, GGML_TYPE_Q2_K, 2048, 512, false, 344064, 344064, 4096 };
    const expert_bank_key up_q2   { 2, nullptr, GGML_TYPE_Q2_K, 2048, 512, false, 344064, 344064, 4096 };
    const expert_bank_key down_q2 { 3, nullptr, GGML_TYPE_Q2_K, 512, 2048, false, 344064, 344064, 4096 };
    const expert_bank_key down_q4 { 3, nullptr, GGML_TYPE_Q4_0, 512, 2048, false, 589824, 589824, 4096 };

    for (int32_t il : { 0, 1 }) {
        layout.add(il, gate_q2);
        layout.add(il, up_q2);
        layout.add(il, down_q2);
    }
    layout.add(2, gate_q2);
    layout.add(2, up_q2);
    layout.add(2, down_q4);
    layout.finish();

    EXPECT_TRUE(layout.groups.size() == 4);
    EXPECT_TRUE(layout.layer_bytes.at(0) == 3 * 344064);
    EXPECT_TRUE(layout.layer_bytes.at(1) == 3 * 344064);
    EXPECT_TRUE(layout.layer_bytes.at(2) == 2 * 344064 + 589824);
    EXPECT_TRUE(layout.slot_bytes == 2 * (3 * 344064) + (2 * 344064 + 589824));
    // Two distinct pack signatures: (gate_q2, up_q2, down_q2) and (gate_q2, up_q2, down_q4).
    EXPECT_TRUE(layout.delta_stride == (3 * 344064) + (2 * 344064 + 589824));

    // When reused decode width covers the bank (3 layers * 100 >= 256), extra bank bytes for gate/up = 0.
    // down_q2 has 2 layers * 100 = 200 -> needs 56 extra slots; down_q4 has 1 layer * 100 = 100 -> needs 156 extra slots.
    const int64_t expected_extra = down_q2.bytes(256) - down_q2.bytes(200) +
                                   down_q4.bytes(256) - down_q4.bytes(100);
    EXPECT_TRUE(layout.bank_bytes(256, 100) == expected_extra);

    // Overflow & invalid size protection.
    EXPECT_TRUE(fails_with([&] {
        (void) expert_bank_key::storage_bytes(0, 0, 4096, 1);
    }, "invalid MoE bank allocation size"));
    EXPECT_TRUE(fails_with([&] {
        (void) expert_bank_key::storage_bytes(4096, 4096, 4096, -1);
    }, "invalid MoE bank allocation size"));
    EXPECT_TRUE(fails_with([&] {
        (void) expert_bank_key::storage_bytes(1024 * 1024, 1024 * 1024, 4096, std::numeric_limits<int64_t>::max());
    }, "invalid MoE bank allocation size"));
}

static void test_deepseek2_registration() {
    using namespace llama_moe;

    const auto spec = moe_model_spec_for(LLM_ARCH_DEEPSEEK2);
    EXPECT_TRUE(spec.external_experts && !spec.hybrid_gdn && !spec.mtp);
    EXPECT_TRUE(!spec.dynamic_window && !spec.phase_reuse && !spec.shared_pf_dec_pool && !spec.chunk_paging);
    EXPECT_TRUE(moe_chunk_paging_arch_rejection(LLM_ARCH_DEEPSEEK2) != nullptr);
    EXPECT_TRUE(moe_model_supports_layout(spec, moe_expert_family_split));
    EXPECT_TRUE(!moe_model_supports_layout(spec, moe_expert_family_fused));
    EXPECT_TRUE(!moe_model_supports_layout(spec, moe_expert_family_no_gate));

    moe_model_meta meta;
    meta.n_layer            = 27;
    meta.n_layer_dense_lead = 1;
    meta.n_expert           = 64;
    meta.n_expert_used      = 6;
    meta.n_embd             = 2048;
    meta.n_ff_exp           = 1408;

    const auto decl = moe_model_declare(LLM_ARCH_DEEPSEEK2, meta);
    EXPECT_TRUE(decl.layers.size() == 27);
    EXPECT_TRUE(decl.routed_layer_count() == 26);
    EXPECT_TRUE(decl.trunk_routed_layer_count() == 26);
    EXPECT_TRUE(decl.at(0) != nullptr && decl.at(0)->ffn == moe_layer_ffn::MOE_LAYER_FFN_DENSE);
    EXPECT_TRUE(decl.at(0) != nullptr && !decl.at(0)->has_shared);
    EXPECT_TRUE(decl.at(1) != nullptr && decl.at(1)->ffn == moe_layer_ffn::MOE_LAYER_FFN_ROUTED);
    EXPECT_TRUE(decl.at(1) != nullptr && decl.at(1)->has_shared);

    const auto exec = compile_moe_layer_execution(decl.spec, *decl.at(1), moe_expert_family_split, true);
    EXPECT_TRUE(exec.slots && exec.standard_split && !exec.paging);

    const auto [d_cols, d_rows] = moe_expert_shape(MOE_EXPERT_FAMILY_BIT_DOWN, meta);
    EXPECT_TRUE(d_cols == 1408 && d_rows == 2048);

    // Real DeepSeek-V2-Lite expert shapes: Q2_K gate/up (2048x1408), IQ4_NL down (1408x2048).
    // 1408 is not a multiple of QK_K (256), so Q2_K cannot be used for the down projection.
    EXPECT_TRUE(moe_expert_bytes_valid(GGML_TYPE_Q2_K,   2048, 1408, 946176));
    EXPECT_TRUE(moe_expert_bytes_valid(GGML_TYPE_IQ4_NL, 1408, 2048, 1622016));
    EXPECT_TRUE(moe_expert_bytes_expected(GGML_TYPE_Q2_K, 1408, 2048) == 0);
    EXPECT_TRUE(!moe_expert_bytes_valid(GGML_TYPE_Q2_K, 1408, 2048, 946176));
}

int main() {
    test_capabilities();
    test_deepseek2_registration();
    test_expert_family_layouts_and_packs();
    test_execution_plan();
    test_supported_model_families();
    test_layer_declarations_and_overrides();
    test_expert_layout_grouping();
    if (failures) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok   moe-model-spec\n");
    return 0;
}
