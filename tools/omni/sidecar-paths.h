#pragma once

#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>

namespace omni_sidecars {

enum class precision { automatic, q8_0, f16, f32 };

inline precision parse_precision(const char * value) {
    if (value && std::strcmp(value, "q8_0") == 0) return precision::q8_0;
    if (value && std::strcmp(value, "f16") == 0) return precision::f16;
    if (value && std::strcmp(value, "f32") == 0) return precision::f32;
    return precision::automatic;
}

// Keep in-progress transfers out of model loading.
inline bool available(const std::string & path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error) ||
        std::filesystem::exists(path + ".part", error) || error) {
        return false;
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    char magic[4];
    return file.tellg() >= 24 && file.seekg(0) && file.read(magic, sizeof(magic)) &&
           std::memcmp(magic, "GGUF", sizeof(magic)) == 0;
}

inline std::string first_available(const std::string & dir, std::initializer_list<const char *> names) {
    if (dir.empty()) return {};
    for (const char * name : names) {
        std::string path = dir + "/" + name;
        if (available(path)) return path;
    }
    return {};
}

struct token2wav_paths {
    std::string encoder;
    std::string flow_matching;
    std::string flow_extra;
    std::string vocoder;

    explicit operator bool() const {
        return !encoder.empty() && !flow_matching.empty() && !flow_extra.empty() && !vocoder.empty();
    }
};

inline token2wav_paths resolve_token2wav(const std::string & dir, precision requested) {
    const auto find = [&](std::initializer_list<const char *> names) { return first_available(dir, names); };
    const auto half_vocoder = [&]() { return find({"causal_hift-F16.gguf"}); };
    switch (requested) {
        case precision::q8_0:
            return {find({"encoder-Q8_0.gguf"}), find({"flow_matching-Q8_0.gguf"}),
                    find({"flow_extra-Q8_0.gguf"}), half_vocoder()};
        case precision::f16:
            // Existing F16 bundles use the original F32 auxiliary weights.
            return {find({"encoder-F16.gguf"}), find({"flow_matching-F16.gguf"}),
                    find({"flow_extra-F16.gguf", "flow_extra-F32.gguf", "flow_extra.gguf"}), half_vocoder()};
        case precision::f32:
            // The converter's original F32 files have no precision suffix.
            return {find({"encoder-F32.gguf", "encoder.gguf"}),
                    find({"flow_matching-F32.gguf", "flow_matching.gguf"}),
                    find({"flow_extra-F32.gguf", "flow_extra.gguf"}),
                    find({"causal_hift-F32.gguf", "causal_hift.gguf"})};
        case precision::automatic:
            return {find({"encoder-Q8_0.gguf", "encoder.gguf", "encoder-F16.gguf", "encoder-F32.gguf"}),
                    find({"flow_matching-Q8_0.gguf", "flow_matching.gguf", "flow_matching-F16.gguf", "flow_matching-F32.gguf"}),
                    find({"flow_extra-Q8_0.gguf", "flow_extra.gguf", "flow_extra-F16.gguf", "flow_extra-F32.gguf"}),
                    find({"causal_hift-F16.gguf", "causal_hift.gguf", "hifigan2.gguf", "causal_hift-F32.gguf"})};
    }
    return {};
}

inline std::string resolve_duplex_vision(const std::vector<std::string> & roots, precision requested) {
    const char * q8 = "/vision/MiniCPM-o-5-vision-Q8_0-pad4320.gguf";
    const char * f16 = "/vision/MiniCPM-o-5-vision-F16-pad4320.gguf";
    std::vector<const char *> candidates;
    if (requested == precision::q8_0) {
        candidates = {q8};
    } else if (requested == precision::f16) {
        candidates = {f16};
    } else {
        candidates = {q8, f16, "/vision/MiniCPM-o-5-vision-F16.gguf", "/vision/mmproj-model-f16.gguf",
                      "/vision/MiniCPM-o-4_5-vision-F16.gguf"};
    }
    for (const char * relative : candidates) {
        for (const auto & root : roots) {
            std::string path = root + relative;
            if (available(path)) return path;
        }
    }
    return {};
}

} // namespace omni_sidecars
