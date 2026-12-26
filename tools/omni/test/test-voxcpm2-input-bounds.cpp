#include "voxcpm2_runtime.h"

#include <cassert>
#include <cstddef>
#include <string>

int main() {
    VoxCPM2GenerateParams params;
    std::string error;

    params.inference_timesteps = 0;
    assert(!voxcpm2_validate_generate_params(params, &error));
    assert(!error.empty());

    params.inference_timesteps = VOXCPM2_MAX_INFERENCE_TIMESTEPS + 1;
    error.clear();
    assert(!voxcpm2_validate_generate_params(params, &error));
    assert(!error.empty());

    params.inference_timesteps = 10;
    params.max_steps           = 0;
    error.clear();
    assert(!voxcpm2_validate_generate_params(params, &error));
    assert(!error.empty());

    params.max_steps = VOXCPM2_MAX_DECODE_STEPS + 1;
    error.clear();
    assert(!voxcpm2_validate_generate_params(params, &error));
    assert(!error.empty());

    params.max_steps = 200;
    error.clear();
    assert(voxcpm2_validate_generate_params(params, &error));
    assert(error.empty());

    size_t output_samples = 0;
    assert(voxcpm2_resampled_sample_count(160'000, 16'000, 48'000, output_samples));
    assert(output_samples == 480'000);

    const size_t nine_hours_at_1khz = 9ull * 60ull * 60ull * 1'000ull;
    assert(!voxcpm2_reference_audio_duration_within_limit(nine_hours_at_1khz, 1'000));
    assert(!voxcpm2_resampled_sample_count(nine_hours_at_1khz, 1'000, 48'000, output_samples));

    assert(UnifiedCFMSolver::build_timesteps(0, 1.0f).empty());
    assert(UnifiedCFMSolver::build_timesteps(VOXCPM2_MAX_INFERENCE_TIMESTEPS + 1, 1.0f).empty());
    assert(UnifiedCFMSolver::build_timesteps(10, 1.0f).size() == 11);
    return 0;
}
