#include "voxcpm2_runtime.h"

#include <cstddef>
#include <cstdio>
#include <limits>
#include <string>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)

int main() {
    VoxCPM2GenerateParams params;
    std::string error;

    params.inference_timesteps = 0;
    CHECK(!voxcpm2_validate_generate_params(params, &error));
    CHECK(!error.empty());

    params.inference_timesteps = VOXCPM2_MAX_INFERENCE_TIMESTEPS + 1;
    error.clear();
    CHECK(!voxcpm2_validate_generate_params(params, &error));
    CHECK(!error.empty());

    params.inference_timesteps = 10;
    params.max_steps           = 0;
    error.clear();
    CHECK(!voxcpm2_validate_generate_params(params, &error));
    CHECK(!error.empty());

    params.max_steps = VOXCPM2_MAX_DECODE_STEPS + 1;
    error.clear();
    CHECK(!voxcpm2_validate_generate_params(params, &error));
    CHECK(!error.empty());

    params.max_steps = 200;
    error.clear();
    CHECK(voxcpm2_validate_generate_params(params, &error));
    CHECK(error.empty());

    params.max_steps = 1;
    params.inference_timesteps = 1;
    CHECK(voxcpm2_validate_generate_params(params, &error));
    params.max_steps = VOXCPM2_MAX_DECODE_STEPS;
    params.inference_timesteps = VOXCPM2_MAX_INFERENCE_TIMESTEPS;
    CHECK(voxcpm2_validate_generate_params(params, &error));
    CHECK(UnifiedCFMSolver::build_timesteps(1, 1.0f).size() == 2);
    CHECK(UnifiedCFMSolver::build_timesteps(VOXCPM2_MAX_INFERENCE_TIMESTEPS, 1.0f).size() ==
          VOXCPM2_MAX_INFERENCE_TIMESTEPS + 1);

    size_t output_samples = 0;
    const VoxCPM2Runtime rt;
    CHECK(rt.reference_sample_rate() == 16'000);
    CHECK(rt.sample_rate() == 48'000);
    CHECK(voxcpm2_resampled_sample_count(48'001, rt.sample_rate(), rt.reference_sample_rate(), output_samples));
    CHECK(output_samples == 16'001);
    constexpr size_t limit = VOXCPM2_MAX_REFERENCE_AUDIO_SAMPLES;
    CHECK(voxcpm2_resampled_sample_count(limit, 16'000, 16'000, output_samples));
    CHECK(output_samples == limit);
    CHECK(!voxcpm2_resampled_sample_count(limit + 1, 16'000, 16'000, output_samples));
    CHECK(voxcpm2_resampled_sample_count(limit / 2, 8'000, 16'000, output_samples));
    CHECK(output_samples == limit);
    CHECK(!voxcpm2_resampled_sample_count(limit / 2 + 1, 8'000, 16'000, output_samples));
    CHECK(!voxcpm2_resampled_sample_count(std::numeric_limits<size_t>::max(), 16'000, 48'000, output_samples));
    CHECK(voxcpm2_reference_audio_duration_within_limit(300 * 48'000, 48'000));
    CHECK(!voxcpm2_reference_audio_duration_within_limit(300 * 48'000 + 1, 48'000));
    CHECK(!voxcpm2_reference_audio_duration_within_limit(1, 0));

    CHECK(voxcpm2_resampled_sample_count(160'000, 16'000, 48'000, output_samples));
    CHECK(output_samples == 480'000);

    const size_t nine_hours_at_1khz = 9ull * 60ull * 60ull * 1'000ull;
    CHECK(!voxcpm2_reference_audio_duration_within_limit(nine_hours_at_1khz, 1'000));
    CHECK(!voxcpm2_resampled_sample_count(nine_hours_at_1khz, 1'000, 48'000, output_samples));

    CHECK(UnifiedCFMSolver::build_timesteps(0, 1.0f).empty());
    CHECK(UnifiedCFMSolver::build_timesteps(VOXCPM2_MAX_INFERENCE_TIMESTEPS + 1, 1.0f).empty());
    CHECK(UnifiedCFMSolver::build_timesteps(10, 1.0f).size() == 11);
    return 0;
}
