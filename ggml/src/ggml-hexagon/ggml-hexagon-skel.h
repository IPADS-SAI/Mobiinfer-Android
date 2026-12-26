#ifndef GGML_HEXAGON_SKEL_H
#define GGML_HEXAGON_SKEL_H

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

// Parse a Hexagon llama/MoE skel filename of the form "libggml-htp-v<N>.so".
// Returns <N> on match, or -1 otherwise (including "libggml-htp-img-v*.so").
static inline int ggml_hexagon_parse_skel_filename(const std::string & filename) {
    static constexpr const char * kPrefix = "libggml-htp-v";
    static constexpr size_t       kPrefixLen = 13;
    static constexpr const char * kSuffix = ".so";
    static constexpr size_t       kSuffixLen = 3;

    if (filename.size() <= kPrefixLen + kSuffixLen) {
        return -1;
    }
    if (filename.compare(0, kPrefixLen, kPrefix) != 0) {
        return -1;
    }
    if (filename.compare(filename.size() - kSuffixLen, kSuffixLen, kSuffix) != 0) {
        return -1;
    }

    int arch = 0;
    for (size_t i = kPrefixLen; i < filename.size() - kSuffixLen; ++i) {
        const unsigned char ch = (unsigned char) filename[i];
        if (!std::isdigit(ch)) {
            return -1;
        }
        arch = arch * 10 + (ch - '0');
        if (arch > 999) {
            return -1;
        }
    }
    return arch > 0 ? arch : -1;
}

// A failed probe returns zero. Android overrides may select an older ISA but
// must not bypass the DSP capability check. Desktop tools can force a target
// without a local DSP, e.g. for offline packing.
template <typename Probe>
static inline int ggml_hexagon_resolve_arch(bool is_android, std::optional<int> requested, Probe probe) {
    if (requested && !is_android) {
        return *requested;
    }
    const int raw_arch = probe();
    if (raw_arch < 73) {
        return 0;
    }
    if (requested) {
        return *requested >= 73 && *requested <= raw_arch ? *requested : 0;
    }
    return std::min(raw_arch, 85);
}

// Select the best available skel arch for a detected DSP arch.
// - Exact match always wins.
// - When the detected arch has no shipped skel (e.g. an intermediate DSP
//   revision such as v83, or a build that omitted v85), pick the highest
//   available skel <= target_arch so newer DSPs degrade gracefully instead of
//   failing with AEE_EUNABLETOLOAD (0x80000406).
// - Never upgrade to a skel newer than target_arch (older DSPs cannot execute
//   newer ISAs); if none <= target_arch exist, return target_arch unchanged.
static inline int ggml_hexagon_select_skel_arch(int target_arch, const std::vector<int> & available_arches) {
    int best = -1;
    for (int avail : available_arches) {
        if (avail <= target_arch && avail > best) {
            best = avail;
        }
    }
    return best > 0 ? best : target_arch;
}

// Scan a library directory for shipped "libggml-htp-v<N>.so" skel files and
// return their sorted unique arch numbers.
static inline std::vector<int> ggml_hexagon_discover_skel_arches(const std::string & lib_dir) {
    std::vector<int> arches;
    if (lib_dir.empty()) {
        return arches;
    }
    std::error_code ec;
    for (auto it = std::filesystem::directory_iterator(lib_dir, ec);
         !ec && it != std::filesystem::directory_iterator();
         it.increment(ec)) {
        const int arch = ggml_hexagon_parse_skel_filename(it->path().filename().string());
        if (arch > 0) {
            arches.push_back(arch);
        }
    }
    std::sort(arches.begin(), arches.end());
    arches.erase(std::unique(arches.begin(), arches.end()), arches.end());
    return arches;
}

#endif // GGML_HEXAGON_SKEL_H
