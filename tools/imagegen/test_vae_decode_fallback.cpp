// Deterministic P3 host fault-injection test for VAE::decode() single-shot
// spatial tiling fallback on GGML_STATUS_ALLOC_FAILED and model VAE traits.
//
// Build & run via tools/imagegen CMake host target `test-vae-decode-fallback`.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "image_policy.h"
#include "imagegen.h"
#include "model/vae/vae.hpp"

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

using GraphComputeFn = enum ggml_status (*)(ggml_backend_t, struct ggml_cgraph *);

struct FaultInjector {
    GraphComputeFn orig_graph_compute = nullptr;
    int64_t fail_above_w              = 0;
    int64_t fail_above_area           = 0;
    ggml_status fail_status           = GGML_STATUS_ALLOC_FAILED;
    int calls                         = 0;
    std::vector<int64_t> seen_latent_w;
    std::vector<int64_t> seen_latent_h;
};

FaultInjector g_inj;

enum ggml_status hooked_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    g_inj.calls++;
    int64_t latent_w = -1;
    int64_t latent_h = -1;
    for (int i = 0; i < ggml_graph_n_nodes(cgraph); ++i) {
        ggml_tensor * n = ggml_graph_node(cgraph, i);
        if (n != nullptr && n->src[0] != nullptr && n->src[0]->ne[0] > 0) {
            latent_w = n->src[0]->ne[0];
            latent_h = n->src[0]->ne[1];
            break;
        }
    }
    g_inj.seen_latent_w.push_back(latent_w);
    g_inj.seen_latent_h.push_back(latent_h);
    const bool over_limit = g_inj.fail_above_area > 0
                                ? latent_w > 0 && latent_h > 0 && latent_w * latent_h > g_inj.fail_above_area
                                : latent_w > g_inj.fail_above_w;
    if (g_inj.fail_status != GGML_STATUS_SUCCESS && over_limit) {
        return g_inj.fail_status;
    }
    return g_inj.orig_graph_compute(backend, cgraph);
}

struct MockKrea2WanVAE : public VAE {
    explicit MockKrea2WanVAE(ggml_backend_t backend, bool enable_scale = false)
        : VAE(VERSION_KREA2, backend) {
        scale_input = enable_scale;
    }

    void set_scale_input(bool v) { scale_input = v; }

    // Optional deterministic raw output override (for pre-clamp NaN/Inf testing).
    std::function<void(sd::Tensor<float> &, int)> raw_output_mutator;
    int compute_calls = 0;

    std::string get_desc() override { return "mock_krea2_wan_vae"; }
    int get_encoder_output_channels(int input_channels) override { return input_channels; }
    sd::Tensor<float> vae_output_to_latents(const sd::Tensor<float> & x, std::shared_ptr<RNG>) override { return x; }
    sd::Tensor<float> diffusion_to_vae_latents(const sd::Tensor<float> & x) override { return x; }
    sd::Tensor<float> vae_to_diffusion_latents(const sd::Tensor<float> & x) override { return x; }
    void get_param_tensors(std::map<std::string, ggml_tensor *> &) override {}

    sd::Tensor<float> _compute(const int n_threads,
                               const sd::Tensor<float> & z,
                               bool decode_graph) override {
        SD_UNUSED(decode_graph);
        const int call_idx = compute_calls++;
        const int sf = get_scale_factor();
        auto get_graph = [&]() -> ggml_cgraph * {
            ggml_cgraph * gf  = new_graph_custom(64);
            ggml_tensor * in  = make_input(z);
            ggml_tensor * out = ggml_upscale(compute_ctx, in, sf, GGML_SCALE_MODE_NEAREST);
            ggml_build_forward_expand(gf, out);
            return gf;
        };
        auto res = GGMLRunner::compute(get_graph, n_threads, false);
        if (!res.has_value()) {
            return {};
        }
        if (raw_output_mutator) {
            raw_output_mutator(*res, call_idx);
        }
        return std::move(*res);
    }
};

sd::Tensor<float> make_constant_latent(int64_t lw, int64_t lh, float val) {
    sd::Tensor<float> t({lw, lh, 3, 1});
    for (int64_t i = 0; i < t.numel(); ++i) {
        t.data()[i] = val;
    }
    return t;
}

sd_tiling_params_t make_tiling_shape(bool enabled, int tile_w_px, int tile_h_px, float overlap) {
    sd_tiling_params_t tp{};
    tp.enabled        = enabled;
    tp.tile_size_w    = tile_w_px;
    tp.tile_size_h    = tile_h_px;
    tp.target_overlap = overlap;
    return tp;
}

sd_tiling_params_t make_tiling(bool enabled, int tile_px, float overlap) {
    return make_tiling_shape(enabled, tile_px, tile_px, overlap);
}

void reset_injector(int64_t fail_above_w, ggml_status fail_status) {
    g_inj.fail_above_w = fail_above_w;
    g_inj.fail_status  = fail_status;
    g_inj.fail_above_area = 0;
    g_inj.calls        = 0;
    g_inj.seen_latent_w.clear();
    g_inj.seen_latent_h.clear();
}

void reset_injector_area(int64_t fail_above_area, ggml_status fail_status) {
    reset_injector(/*fail_above_w=*/0, fail_status);
    g_inj.fail_above_area = fail_above_area;
}

}  // namespace

int main() {
    // Verify model registry VAE traits stay aligned with image_policy.h families.
    {
        const auto * krea2 = find_model_traits(VERSION_KREA2);
        const auto * moss  = find_model_traits(VERSION_MOSS_IMAGE);
        CHECK(krea2 != nullptr);
        CHECK(moss != nullptr);
        CHECK(krea2->vae_kind == ModelVAEKind::WAN);
        CHECK(moss->vae_kind == ModelVAEKind::FLUX2);
        CHECK(std::strcmp(sd_get_vae_kind_name(nullptr), "unknown") == 0);
        CHECK(std::strcmp(imagegen_vae_kind(nullptr), "unknown") == 0);
        CHECK(imagegen_policy::parse_vae_family("wan") == imagegen_policy::VaeFamily::Wan3d);
        CHECK(imagegen_policy::parse_vae_family("flux2") == imagegen_policy::VaeFamily::Flux2Or2d);
    }

    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr);
    g_inj.orig_graph_compute = cpu->iface.graph_compute;
    CHECK(g_inj.orig_graph_compute != nullptr);
    cpu->iface.graph_compute = hooked_graph_compute;

    MockKrea2WanVAE vae(cpu);
    CHECK(vae.get_scale_factor() == 8);

    // Case 1: Untiled 1024x1024 (128x128 latent) hits GGML_STATUS_ALLOC_FAILED ->
    // single-shot fallback to 256px (32x32 latent, overlap=0.25) succeeds and preserves output.
    {
        reset_injector(/*fail_above_w=*/32, GGML_STATUS_ALLOC_FAILED);
        auto z   = make_constant_latent(128, 128, 0.75f);
        auto out = vae.decode(/*n_threads=*/2, z, make_tiling(false, 0, 0.25f));
        CHECK(!out.empty());
        CHECK(out.shape()[0] == 1024 && out.shape()[1] == 1024 && out.shape()[2] == 3);
        CHECK(g_inj.calls > 1);
        CHECK(g_inj.seen_latent_w.front() == 128);
        for (size_t i = 1; i < g_inj.seen_latent_w.size(); ++i) {
            CHECK(g_inj.seen_latent_w[i] <= 32);
        }
        CHECK(std::fabs(out.data()[0] - 0.75f) < 1e-4f);
        CHECK(std::fabs(out.data()[out.numel() - 1] - 0.75f) < 1e-4f);
    }

    // Case 2: Large-tile 576px (72x72 latent) hits GGML_STATUS_ALLOC_FAILED ->
    // single-shot fallback shrinks to 256px (32x32 latent) and succeeds.
    {
        reset_injector(/*fail_above_w=*/32, GGML_STATUS_ALLOC_FAILED);
        auto z   = make_constant_latent(128, 128, 0.42f);
        auto out = vae.decode(/*n_threads=*/2, z, make_tiling(true, 576, 0.25f));
        CHECK(!out.empty());
        CHECK(out.shape()[0] == 1024 && out.shape()[1] == 1024);
        CHECK(g_inj.seen_latent_w.front() == 72);
        for (size_t i = 1; i < g_inj.seen_latent_w.size(); ++i) {
            CHECK(g_inj.seen_latent_w[i] <= 32);
        }
        CHECK(std::fabs(out.data()[0] - 0.42f) < 1e-4f);
    }

    // Case 2b: A rectangular 128x384px diagnostic tile (16x48 latent) must
    // retry with 128x256px (16x32 latent). A square 256x256 fallback would
    // increase the failed tile area and must never be selected.
    {
        reset_injector_area(/*fail_above_area=*/600, GGML_STATUS_ALLOC_FAILED);
        auto z   = make_constant_latent(128, 128, 0.37f);
        auto out = vae.decode(/*n_threads=*/2, z, make_tiling_shape(true, 128, 384, 0.25f));
        CHECK(!out.empty());
        CHECK(g_inj.seen_latent_w.front() == 16 && g_inj.seen_latent_h.front() == 48);
        CHECK(g_inj.seen_latent_w.size() > 1);
        CHECK(g_inj.seen_latent_w[1] == 16 && g_inj.seen_latent_h[1] == 32);
        CHECK(g_inj.seen_latent_w[1] * g_inj.seen_latent_h[1] <
              g_inj.seen_latent_w.front() * g_inj.seen_latent_h.front());
        CHECK(std::fabs(out.data()[0] - 0.37f) < 1e-4f);
    }

    // Case 3: Already <= 256px (32x32 latent) hitting GGML_STATUS_ALLOC_FAILED ->
    // strictly-smaller guard prevents retry loop (exact 1 call).
    {
        reset_injector(/*fail_above_w=*/0, GGML_STATUS_ALLOC_FAILED);
        auto z   = make_constant_latent(64, 64, 0.5f);
        auto out = vae.decode(/*n_threads=*/2, z, make_tiling(true, 256, 0.25f));
        CHECK(out.empty());
        CHECK(g_inj.calls == 1);
    }

    // Case 4: Untiled 1024px hitting GGML_STATUS_FAILED (non-alloc error) ->
    // must NOT retry (exact 1 call).
    {
        reset_injector(/*fail_above_w=*/0, GGML_STATUS_FAILED);
        auto z   = make_constant_latent(128, 128, 0.5f);
        auto out = vae.decode(/*n_threads=*/2, z, make_tiling(false, 0, 0.25f));
        CHECK(out.empty());
        CHECK(g_inj.calls == 1);
    }

    // Case 5: Both untiled and 256px fallback fail ALLOC_FAILED ->
    // retries at most once (1 untiled + 1 fallback tile = 2 calls).
    {
        reset_injector(/*fail_above_w=*/0, GGML_STATUS_ALLOC_FAILED);
        auto z   = make_constant_latent(128, 128, 0.5f);
        auto out = vae.decode(/*n_threads=*/2, z, make_tiling(false, 0, 0.25f));
        CHECK(out.empty());
        CHECK(g_inj.calls == 2);
        CHECK(g_inj.seen_latent_w[0] == 128 && g_inj.seen_latent_w[1] == 32);
    }

    // Case 6: Direct raw VAE output with mixed NaN + finite -1.0f (reproducing
    // the 261,633 white + 511 yellow pattern that scale_tensor_to_0_1 would
    // silently turn into valid [0, 1] pixels) MUST fail before normalization.
    {
        reset_injector(/*fail_above_w=*/0, GGML_STATUS_SUCCESS);
        vae.set_scale_input(true);
        vae.compute_calls = 0;
        vae.raw_output_mutator = [](sd::Tensor<float> & raw, int) {
            const int64_t n = raw.numel();
            for (int64_t i = 0; i < n; ++i) {
                raw.data()[i] = std::numeric_limits<float>::quiet_NaN();
            }
            const int64_t tail = std::min<int64_t>(511, n);
            for (int64_t i = n - tail; i < n; ++i) {
                raw.data()[i] = -1.0f;
            }
        };
        auto z   = make_constant_latent(64, 64, 0.0f);
        auto out = vae.decode(/*n_threads=*/2, z, make_tiling(false, 0, 0.25f));
        CHECK(out.empty());
        CHECK(vae.last_compute_status() == GGML_STATUS_FAILED);
        CHECK(g_inj.calls == 1);
    }

    // Case 7: Direct raw VAE output containing +Inf / -Inf MUST fail before normalization.
    {
        reset_injector(/*fail_above_w=*/0, GGML_STATUS_SUCCESS);
        vae.set_scale_input(true);
        vae.compute_calls = 0;
        vae.raw_output_mutator = [](sd::Tensor<float> & raw, int) {
            raw.data()[raw.numel() / 2] = std::numeric_limits<float>::infinity();
            raw.data()[raw.numel() - 1] = -std::numeric_limits<float>::infinity();
        };
        auto z   = make_constant_latent(32, 32, 0.25f);
        auto out = vae.decode(/*n_threads=*/2, z, make_tiling(false, 0, 0.25f));
        CHECK(out.empty());
        CHECK(vae.last_compute_status() == GGML_STATUS_FAILED);
        CHECK(g_inj.calls == 1);
    }

    // Case 8: Tiled raw VAE output where tile 0 produces NaN MUST fail fast
    // on tile 0 (no blending, no wasted remaining tiles, no fallback retry).
    {
        reset_injector(/*fail_above_w=*/0, GGML_STATUS_SUCCESS);
        vae.set_scale_input(true);
        vae.compute_calls = 0;
        vae.raw_output_mutator = [](sd::Tensor<float> & raw, int call_idx) {
            if (call_idx == 0) {
                raw.data()[0] = std::numeric_limits<float>::quiet_NaN();
            }
        };
        auto z   = make_constant_latent(64, 64, 0.0f);
        auto out = vae.decode(/*n_threads=*/2, z, make_tiling(true, 384, 0.25f));
        CHECK(out.empty());
        CHECK(vae.last_compute_status() == GGML_STATUS_FAILED);
        CHECK(g_inj.calls == 1);
    }

    // Case 9: Tiled raw VAE output where tile 1 produces a single +Inf MUST
    // fail fast on tile 1 (exact 2 calls, no fallback retry).
    {
        reset_injector(/*fail_above_w=*/0, GGML_STATUS_SUCCESS);
        vae.set_scale_input(true);
        vae.compute_calls = 0;
        vae.raw_output_mutator = [](sd::Tensor<float> & raw, int call_idx) {
            if (call_idx == 1) {
                raw.data()[raw.numel() - 1] = std::numeric_limits<float>::infinity();
            }
        };
        auto z   = make_constant_latent(64, 64, 0.0f);
        auto out = vae.decode(/*n_threads=*/2, z, make_tiling(true, 384, 0.25f));
        CHECK(out.empty());
        CHECK(vae.last_compute_status() == GGML_STATUS_FAILED);
        CHECK(g_inj.calls == 2);
    }

    // Case 10: Positive tests — legitimate finite near-uniform / saturated
    // images (near-white +0.99f, pure white +1.0f, pure black -1.0f) MUST pass
    // cleanly on both direct and tiled decode with scale_input = true.
    {
        vae.set_scale_input(true);
        vae.raw_output_mutator = nullptr;
        for (float val : { 0.99f, 1.0f, -1.0f }) {
            const float expected = std::max(0.0f, std::min(1.0f, (val + 1.0f) * 0.5f));
            for (bool tiled : { false, true }) {
                reset_injector(/*fail_above_w=*/0, GGML_STATUS_SUCCESS);
                auto z   = make_constant_latent(64, 64, val);
                auto out = vae.decode(/*n_threads=*/2, z, make_tiling(tiled, 384, 0.25f));
                CHECK(!out.empty());
                CHECK(vae.last_compute_status() == GGML_STATUS_SUCCESS);
                CHECK(out.shape()[0] == 512 && out.shape()[1] == 512 && out.shape()[2] == 3);
                CHECK(std::fabs(out.data()[0] - expected) < 1e-4f);
                CHECK(std::fabs(out.data()[out.numel() - 1] - expected) < 1e-4f);
            }
        }
    }

    cpu->iface.graph_compute = g_inj.orig_graph_compute;
    ggml_backend_free(cpu);
    std::printf("test-vae-decode-fallback: ALL PASS\n");
    return 0;
}
