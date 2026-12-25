// Deterministic P3 host fault-injection test for VAE::decode() single-shot
// spatial tiling fallback on GGML_STATUS_ALLOC_FAILED and model VAE traits.
//
// Build & run via tools/imagegen CMake host target `test-vae-decode-fallback`.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    ggml_status fail_status           = GGML_STATUS_ALLOC_FAILED;
    int calls                         = 0;
    std::vector<int64_t> seen_latent_w;
};

FaultInjector g_inj;

enum ggml_status hooked_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    g_inj.calls++;
    int64_t latent_w = -1;
    for (int i = 0; i < ggml_graph_n_nodes(cgraph); ++i) {
        ggml_tensor * n = ggml_graph_node(cgraph, i);
        if (n != nullptr && n->src[0] != nullptr && n->src[0]->ne[0] > 0) {
            latent_w = n->src[0]->ne[0];
            break;
        }
    }
    g_inj.seen_latent_w.push_back(latent_w);
    if (g_inj.fail_status != GGML_STATUS_SUCCESS && latent_w > g_inj.fail_above_w) {
        return g_inj.fail_status;
    }
    return g_inj.orig_graph_compute(backend, cgraph);
}

struct MockKrea2WanVAE : public VAE {
    explicit MockKrea2WanVAE(ggml_backend_t backend)
        : VAE(VERSION_KREA2, backend) {
        scale_input = false;
    }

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

sd_tiling_params_t make_tiling(bool enabled, int tile_px, float overlap) {
    sd_tiling_params_t tp{};
    tp.enabled        = enabled;
    tp.tile_size_w    = tile_px;
    tp.tile_size_h    = tile_px;
    tp.target_overlap = overlap;
    return tp;
}

void reset_injector(int64_t fail_above_w, ggml_status fail_status) {
    g_inj.fail_above_w = fail_above_w;
    g_inj.fail_status  = fail_status;
    g_inj.calls        = 0;
    g_inj.seen_latent_w.clear();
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

    cpu->iface.graph_compute = g_inj.orig_graph_compute;
    ggml_backend_free(cpu);
    std::printf("test-vae-decode-fallback: ALL PASS\n");
    return 0;
}
