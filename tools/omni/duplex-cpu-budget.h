#pragma once

#include "ggml.h"

#include <array>
#include <cstdint>
#include <vector>

namespace omni::duplex_cpu {

struct core {
    int id;
    long max_khz;
};

struct options {
    enum class mode { automatic, disabled, force };
    mode policy = mode::automatic;
    int tts_limit = 3;
    int vocoder_limit = 3;
};

struct stage {
    int threads = 0;
    std::array<bool, GGML_MAX_N_THREADS> cpumask{};
};

struct budget {
    stage tts;
    stage vocoder;
};

options parse_options(const char * affinity, const char * tts_threads, const char * vocoder_threads);
budget plan(const std::vector<core> & allowed, bool android, const options & config = {});
budget detect();
budget detect(const options & config);
ggml_threadpool_t make_pool(const stage & allocation, uint32_t poll = 0);

} // namespace omni::duplex_cpu
