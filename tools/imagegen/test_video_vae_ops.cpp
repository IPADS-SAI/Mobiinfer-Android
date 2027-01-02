// Host unit tests for Video VAE HMX fusion matchers (act-norm prologue,
// linear gate-residual + aliasing), temporal tile assembly, tiling 2D merge
// bounds safety, and SegmentWeightPipeline cross-call commit vs rollback.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-hexagon-vae-act-norm.h"
#include "ggml-vae-gate-match.h"
#include "core/segment_weight_pipeline.h"
#include "core/ggml_graph_cut.h"
#include "device_residency_manager.h"
#include "model/vae/vae_tiling.hpp"
#include "runtime/tiling.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <unordered_set>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

static uint32_t f32_bits(float v) {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// 1. Test ggml-hexagon-vae-act-norm.h positive & negative cases.
static void test_vae_act_norm_matcher() {
    auto run_case = [](int64_t k, int64_t m, bool inplace_mul, bool mark_rms_out,
                       bool mark_act_out, bool extra_rms_user, bool extra_act_user,
                       bool expect_match) {
        ggml_init_params ip{ 4 * 1024 * 1024, nullptr, true };
        ggml_context* ctx = ggml_init(ip);
        CHECK(ctx != nullptr);

        ggml_tensor* x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
        ggml_tensor* scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, k);
        ggml_tensor* w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, 64);

        ggml_tensor* rms = ggml_rms_norm(ctx, x, 1e-6f);
        if (mark_rms_out) ggml_set_output(rms);
        ggml_tensor* act = inplace_mul ? ggml_mul_inplace(ctx, rms, scale) : ggml_mul(ctx, rms, scale);
        if (mark_act_out) ggml_set_output(act);
        ggml_tensor* mm  = ggml_mul_mat(ctx, w, act);

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, mm);
        if (extra_rms_user) {
            ggml_build_forward_expand(gf, ggml_scale(ctx, rms, 2.0f));
        }
        if (extra_act_user) {
            ggml_build_forward_expand(gf, ggml_scale(ctx, act, 3.0f));
        }

        int i_mm = ggml_vae_act_norm_find_producer(gf, mm);
        CHECK(i_mm > 0);
        htp_vae_act_norm_plan plan;
        const bool ok = ggml_hexagon_match_vae_act_norm_prologue(gf, i_mm, act, (int) k, (int) m, plan);
        CHECK(ok == expect_match);
        if (expect_match) {
            CHECK(plan.present);
            CHECK(plan.x == x && plan.scale == scale && plan.rms == rms && plan.mul == act);
            CHECK(plan.i_rms >= 0 && plan.i_mul > plan.i_rms && plan.i_mul < i_mm);
        }
        ggml_free(ctx);
    };

    run_case(64, 8, true,  false, false, false, false, true);   // valid
    run_case(48, 8, true,  false, false, false, false, false);  // k % 32 != 0
    run_case(64, 8, false, false, false, false, false, false);  // non-inplace MUL
    run_case(64, 8, true,  true,  false, false, false, false);  // rms is OUTPUT
    run_case(64, 8, true,  false, true,  false, false, false);  // act is OUTPUT
    run_case(64, 8, true,  false, false, true,  false, false);  // extra consumer of rms
    run_case(64, 8, true,  false, false, false, true,  false);  // extra consumer of act
}

// 2. Test ggml-vae-gate-match.h positive, negative, and aliasing rules.
static void test_vae_linear_gate_matcher() {
    auto run_case = [](bool mark_mm_out, bool mark_res_out, bool extra_add_user,
                       bool later_res_user, bool expect_match, bool expect_alias_ok) {
        ggml_init_params ip{ 4 * 1024 * 1024, nullptr, true };
        ggml_context* ctx = ggml_init(ip);
        CHECK(ctx != nullptr);

        ggml_tensor* x0    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 8);
        ggml_tensor* res   = ggml_scale(ctx, x0, 1.0f);  // computed residual tensor
        if (mark_res_out) ggml_set_output(res);
        ggml_tensor* w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 64, 64);
        ggml_tensor* bias  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_tensor* scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);

        ggml_tensor* mm  = ggml_mul_mat(ctx, w, x0);
        if (mark_mm_out) ggml_set_output(mm);
        ggml_tensor* add = ggml_add_inplace(ctx, mm, bias);
        ggml_tensor* mul = ggml_mul(ctx, add, scale);
        ggml_tensor* out = ggml_add(ctx, res, mul);
        ggml_set_output(out);
        float residual_data[64 * 8], gate_data[64 * 8], output_data[64 * 8];
        res->data = residual_data;
        mul->data = gate_data;
        out->data = output_data;

        ggml_cgraph* gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        if (extra_add_user) {
            ggml_build_forward_expand(gf, ggml_scale(ctx, add, 2.0f));
        }
        if (later_res_user) {
            ggml_build_forward_expand(gf, ggml_scale(ctx, res, 3.0f));
        }

        int i_mm = -1;
        for (int i = 0; i < gf->n_nodes; ++i) {
            if (gf->nodes[i] == mm) { i_mm = i; break; }
        }
        CHECK(i_mm >= 0);

        htp_vae_linear_gate_chain chain;
        const bool ok = ggml_hexagon_match_vae_linear_gate_chain(gf, i_mm, chain);
        CHECK(ok == expect_match);
        if (expect_match) {
            CHECK(chain.mm == mm && chain.add == add && chain.mul == mul && chain.out == out);
            CHECK(chain.bias == bias && chain.scale == scale && chain.residual == res);
            // Simulate exact alias (out->data == res->data) vs disjoint buffers.
            CHECK(ggml_hexagon_vae_gate_alias_ok(gf, chain));  // disjoint always OK
            out->data = residual_data;
            CHECK(ggml_hexagon_vae_gate_alias_ok(gf, chain) == expect_alias_ok);
        }
        ggml_free(ctx);
    };

    run_case(false, false, false, false, true,  true);   // clean chain + aliasable residual
    run_case(false, true,  false, false, true,  false);  // OUTPUT residual: chain OK, alias rejected
    run_case(false, false, false, true,  true,  false);  // later residual consumer: alias rejected
    run_case(true,  false, false, false, false, false);  // OUTPUT mm rejected
    run_case(false, false, true,  false, false, false);  // extra add consumer rejected
}

// 3. Test temporal tile assembly in vae_tiling.hpp (single-pass concat parity).
static void test_vae_temporal_tiles_concat() {
    // Tensor shape [W=4, H=3, T=5, C=2]
    sd::Tensor<float> in({ 4, 3, 5, 2 });
    for (int64_t i = 0; i < in.numel(); ++i) {
        in[i] = static_cast<float>(i + 1) * 0.25f;
    }
    VAETemporalTilingConfig config;
    config.tile_frames = 2;
    const auto plan = make_vae_temporal_tile_plan(in.shape()[2], config);
    CHECK(plan.tiles.size() == 3);
    auto out = process_vae_temporal_tiles(in, plan, [](const sd::Tensor<float>& tile, const VAETemporalTile&) {
        return tile;
    });
    CHECK(out.shape() == in.shape());
    for (int64_t i = 0; i < in.numel(); ++i) {
        CHECK(f32_bits(out[i]) == f32_bits(in[i]));
    }
}

// 4. Test SegmentWeightPipeline commit_next_call_prefetch() vs destructor rollback on error.
struct MockResidencyManager final : public DeviceResidencyManager {
    int activate_bg_calls = 0;
    int cancelled_prefetches = 0;
    int prefetch_bg_calls = 0;
    bool bg_active        = false;
    bool bg_resident      = false;

    bool segmented_compute_enabled() const override { return true; }
    bool prefetch_enabled() const override { return true; }
    void set_workspace_reclaimer(uintptr_t, std::function<bool()>) override {}
    void remove_runtime_owner(uintptr_t) override {}
    ggml_tensor* resolve_param_tensor(ggml_tensor* t) const override { return t; }
    bool assign_compute_backend(const std::vector<ggml_tensor*>&, ggml_backend_t) override { return true; }
    bool fits_compute_backend_capacity(const DeviceMemoryRequest&,
                                       const std::vector<ggml_tensor*>&) const override { return true; }
    bool ensure_compute_backend_capacity(const DeviceMemoryRequest&,
                                         const std::vector<ggml_tensor*>&,
                                         const std::vector<std::vector<ggml_tensor*>>&,
                                         const std::vector<ggml_tensor*>&) override { return true; }
    bool prepare_params(const std::vector<ggml_tensor*>&) override { return true; }
    void release_compute_backend_params(const std::vector<ggml_tensor*>&) override {}
    void evict_compute_backend_params(const std::vector<ggml_tensor*>&) override {}
    WeightResidencyInfo inspect_compute_backend_params(const std::vector<ggml_tensor*>&) const override {
        WeightResidencyInfo info;
        info.async_prefetch_supported      = false;
        info.background_prefetch_supported = true;
        info.missing_bytes                 = 4096;
        return info;
    }
    void update_runtime_residency(uintptr_t, ggml_backend_t, size_t) override {}
    WeightPrefetchResult prefetch_params(uintptr_t, const std::vector<ggml_tensor*>&) override {
        return WeightPrefetchResult::Unsupported;
    }
    bool activate_prefetched_params(uintptr_t, const std::vector<ggml_tensor*>&) override { return false; }
    void clear_prefetched_params(uintptr_t) override {
        if (bg_active) {
            cancelled_prefetches++;
            bg_active = false;
        }
    }
    WeightPrefetchResult prefetch_params_in_background(
        uintptr_t, const std::vector<ggml_tensor*>&, WeightPrefetchTimings*, bool) override {
        prefetch_bg_calls++;
        bg_active = true;
        return WeightPrefetchResult::Scheduled;
    }
    void wait_background_prefetch(uintptr_t) override {}
    bool activate_background_prefetch(uintptr_t) override {
        activate_bg_calls++;
        bg_resident = bg_active;
        bg_active = false;
        return bg_resident;
    }
};

static void test_segment_weight_pipeline_commit_vs_rollback() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);

    ggml_init_params ip{ 2 * 1024 * 1024, nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    CHECK(ctx != nullptr);

    ggml_tensor* p0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor* p1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor* x  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor* y0 = ggml_add(ctx, x, p0);
    ggml_tensor* y1 = ggml_add(ctx, y0, p1);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y1);

    std::unordered_set<const ggml_tensor*> param_set{ p0, p1 };
    using namespace sd::ggml_graph_cut;
    Plan plan;
    plan.segments.resize(2);
    for (int i = 0; i < leaf_count(gf); ++i) {
        ggml_tensor* leaf = leaf_tensor(gf, i);
        if (leaf == p0 || leaf == p1) {
            const size_t segment = leaf == p0 ? 0 : 1;
            plan.segments[segment].input_refs.push_back({Segment::INPUT_PARAM, "", i, -1});
        }
    }
    CHECK(plan.segments[0].input_refs.size() == 1);
    CHECK(plan.segments[1].input_refs.size() == 1);
    DeviceMemoryRequest req{};
    req.compute_backend = cpu;

    // Case A: clean success -> explicit commit_next_call_prefetch() activates next-call prefetch!
    {
        auto mgr = std::make_shared<MockResidencyManager>();
        {
            sd::SegmentWeightPipeline pipe(mgr, cpu, 0x1234u, gf, plan, param_set);
            pipe.enqueue_next(1, req);  // last segment triggers next-call prefetch for segment 0
            CHECK(mgr->prefetch_bg_calls == 1);
            CHECK(mgr->activate_bg_calls == 0);
            pipe.commit_next_call_prefetch();
            CHECK(mgr->activate_bg_calls == 1);
        }
        // Destructor must not double-activate or wipe the committed next-call prefetch.
        CHECK(mgr->activate_bg_calls == 1);
        CHECK(mgr->cancelled_prefetches == 0);
        CHECK(mgr->bg_resident);
    }

    // Case B: error / cancellation unwind -> destructor MUST NOT activate, MUST roll back via clear()!
    {
        auto mgr = std::make_shared<MockResidencyManager>();
        {
            sd::SegmentWeightPipeline pipe(mgr, cpu, 0x5678u, gf, plan, param_set);
            pipe.enqueue_next(1, req);  // queues next-call prefetch
            CHECK(mgr->prefetch_bg_calls == 1);
            // Simulate DSP timeout / cancellation: exit scope without commit_next_call_prefetch().
        }
        CHECK(mgr->activate_bg_calls == 0);
        CHECK(mgr->cancelled_prefetches == 1);
        CHECK(!mgr->bg_resident);
    }

    ggml_free(ctx);
    ggml_backend_free(cpu);
}

}  // namespace

int main() {
    test_vae_act_norm_matcher();
    test_vae_linear_gate_matcher();
    test_vae_temporal_tiles_concat();
    test_segment_weight_pipeline_commit_vs_rollback();
    std::printf("test-video-vae-ops: ALL PASS\n");
    return 0;
}
