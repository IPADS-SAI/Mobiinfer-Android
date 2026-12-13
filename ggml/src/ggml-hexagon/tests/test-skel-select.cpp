// Host-only unit tests for ggml-hexagon-skel.h (Hexagon skel discovery & fallback).
#include "ggml-hexagon-skel.h"
#include "../../../../vendor/sdcpp-hexagon/ggml/src/ggml-hexagon/ggml-hexagon-image-skel.h"

#include <cassert>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static void test_parse_skel_filename() {
    assert(ggml_hexagon_parse_skel_filename("libggml-htp-v73.so") == 73);
    assert(ggml_hexagon_parse_skel_filename("libggml-htp-v75.so") == 75);
    assert(ggml_hexagon_parse_skel_filename("libggml-htp-v79.so") == 79);
    assert(ggml_hexagon_parse_skel_filename("libggml-htp-v81.so") == 81);
    assert(ggml_hexagon_parse_skel_filename("libggml-htp-v85.so") == 85);

    // Must ignore imagegen skels and non-skel libraries.
    assert(ggml_hexagon_parse_skel_filename("libggml-htp-img-v79.so") == -1);
    assert(ggml_hexagon_parse_skel_filename("libggml-htp-img-v85.so") == -1);
    assert(ggml_hexagon_parse_skel_filename("libggml-hexagon.so") == -1);
    assert(ggml_hexagon_parse_skel_filename("libggml-htp-v.so") == -1);
    assert(ggml_hexagon_parse_skel_filename("libggml-htp-v85.so.bak") == -1);
    assert(ggml_hexagon_parse_skel_filename("libggml-htp-v8x.so") == -1);
}

static void test_select_skel_arch() {
    const std::vector<int> full = { 73, 75, 79, 81, 85 };

    // Exact matches
    assert(ggml_hexagon_select_skel_arch(73, full) == 73);
    assert(ggml_hexagon_select_skel_arch(75, full) == 75);
    assert(ggml_hexagon_select_skel_arch(79, full) == 79);
    assert(ggml_hexagon_select_skel_arch(81, full) == 81);
    assert(ggml_hexagon_select_skel_arch(85, full) == 85);

    // Intermediate / newer DSP arch snaps down to highest shipped <= target.
    assert(ggml_hexagon_select_skel_arch(83, full) == 81);
    assert(ggml_hexagon_select_skel_arch(77, full) == 75);
    assert(ggml_hexagon_select_skel_arch(87, full) == 85);

    // Subset build missing v85 degrades SM8975/v85 to v81 instead of failing.
    const std::vector<int> no_v85 = { 79, 81 };
    assert(ggml_hexagon_select_skel_arch(85, no_v85) == 81);
    assert(ggml_hexagon_select_skel_arch(79, no_v85) == 79);

    // Never upgrade an older DSP to a newer ISA skel.
    assert(ggml_hexagon_select_skel_arch(73, no_v85) == 73);
    assert(ggml_hexagon_select_skel_arch(75, no_v85) == 75);

    // Empty availability keeps target unchanged.
    assert(ggml_hexagon_select_skel_arch(85, {}) == 85);
}

static void test_discover_skel_arches() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "test-ggml-hexagon-skel";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp);

    const char * files[] = {
        "libggml-htp-v85.so",
        "libggml-htp-v79.so",
        "libggml-htp-v81.so",
        "libggml-htp-img-v85.so",
        "libggml-htp-img-v79.so",
        "libggml-hexagon.so",
    };
    for (const char * f : files) {
        std::ofstream ofs(tmp / f);
        ofs << "stub";
    }

    const std::vector<int> found = ggml_hexagon_discover_skel_arches(tmp.string());
    assert((found == std::vector<int>{ 79, 81, 85 }));

    // Only image skels qualify. The packaged llama v81 must not satisfy this fallback.
    assert(ggml_hexagon_select_image_skel(83, tmp) == 79);
    std::ofstream(tmp / "libggml-htp-img-v81.so") << "stub";
    assert(ggml_hexagon_select_image_skel(83, tmp) == 81);
    assert(ggml_hexagon_select_image_skel(85, tmp) == 85);
    assert(ggml_hexagon_select_image_skel(75, tmp) == 75);

    fs::remove_all(tmp, ec);
}

int main() {
    test_parse_skel_filename();
    test_select_skel_arch();
    test_discover_skel_arches();
    std::printf("PASS: test-skel-select\n");
    return 0;
}
