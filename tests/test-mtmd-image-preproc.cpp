#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-pixel-pack.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

#define CHECKF(cond, fmt, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, __VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

static void test_rgba_to_rgb_packed_parity() {
    const int widths[]  = { 1, 2, 7, 15, 16, 17, 31, 32, 33, 67 };
    const int heights[] = { 1, 3, 7 };
    const size_t pad_bytes[] = { 0, 12, 32 };

    for (int w : widths) {
        for (int h : heights) {
            for (size_t pad : pad_bytes) {
                const size_t stride = static_cast<size_t>(w) * 4u + pad;
                std::vector<uint8_t> rgba(stride * static_cast<size_t>(h), 0xCC);
                std::vector<uint8_t> expected(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);

                for (int y = 0; y < h; ++y) {
                    for (int x = 0; x < w; ++x) {
                        const uint8_t r = static_cast<uint8_t>((x * 17 + y * 31) & 0xFF);
                        const uint8_t g = static_cast<uint8_t>((x * 53 + y * 13 + 7) & 0xFF);
                        const uint8_t b = static_cast<uint8_t>((x * 97 + y * 43 + 19) & 0xFF);
                        const uint8_t a = static_cast<uint8_t>((x * 11 + y * 29) & 0xFF);
                        const size_t sidx = static_cast<size_t>(y) * stride + static_cast<size_t>(x) * 4u;
                        rgba[sidx + 0] = r;
                        rgba[sidx + 1] = g;
                        rgba[sidx + 2] = b;
                        rgba[sidx + 3] = a;

                        const size_t didx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
                        expected[didx + 0] = r;
                        expected[didx + 1] = g;
                        expected[didx + 2] = b;
                    }
                }

                // Add sentinel guard bytes before and after destination buffer.
                constexpr size_t kGuard = 16;
                std::vector<uint8_t> guarded(expected.size() + 2 * kGuard, 0xA5);
                mtmd_rgba_to_rgb_packed(rgba.data(), stride, guarded.data() + kGuard, w, h);

                bool guard_ok = true;
                for (size_t i = 0; i < kGuard; ++i) {
                    if (guarded[i] != 0xA5 || guarded[kGuard + expected.size() + i] != 0xA5) {
                        guard_ok = false;
                        break;
                    }
                }
                CHECKF(guard_ok, "guard bytes intact for %dx%d pad=%zu", w, h, pad);
                CHECKF(std::memcmp(guarded.data() + kGuard, expected.data(), expected.size()) == 0,
                       "rgba->rgb exact parity for %dx%d pad=%zu", w, h, pad);
            }
        }
    }
}

// Reference upstream resize_bicubic (including original jj=0..3 inner vertical loop).
static void reference_upstream_resize_bicubic(
        const uint8_t * src, int nx, int ny,
        uint8_t * dst, int target_width, int target_height) {
    auto clip = [](int idx, int lo, int hi) -> int {
        return idx < lo ? lo : (idx > hi ? hi : idx);
    };
    float Cc;
    float C[5] = {};
    float d0, d2, d3, a0, a1, a2, a3;
    const float tx = (float) nx / (float) target_width;
    const float ty = (float) ny / (float) target_height;

    for (int i = 0; i < target_height; ++i) {
        for (int j = 0; j < target_width; ++j) {
            const int x = (int) (tx * j);
            const int y = (int) (ty * i);
            const float dx = tx * j - x;
            const float dy = ty * i - y;
            for (int k = 0; k < 3; ++k) {
                for (int jj = 0; jj <= 3; ++jj) {
                    d0 = src[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x - 1, 0, nx - 1)) * 3 + k] -
                         src[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x,     0, nx - 1)) * 3 + k];
                    d2 = src[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x + 1, 0, nx - 1)) * 3 + k] -
                         src[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x,     0, nx - 1)) * 3 + k];
                    d3 = src[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x + 2, 0, nx - 1)) * 3 + k] -
                         src[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x,     0, nx - 1)) * 3 + k];
                    a0 = src[(clip(y - 1 + jj, 0, ny - 1) * nx + clip(x,     0, nx - 1)) * 3 + k];

                    a1 = -1.0 / 3 * d0 + d2 - 1.0 / 6 * d3;
                    a2 =  1.0 / 2 * d0 +      1.0 / 2 * d2;
                    a3 = -1.0 / 6 * d0 -      1.0 / 2 * d2 + 1.0 / 6 * d3;
                    C[jj] = a0 + a1 * dx + a2 * dx * dx + a3 * dx * dx * dx;

                    d0 = C[0] - C[1];
                    d2 = C[2] - C[1];
                    d3 = C[3] - C[1];
                    a0 = C[1];
                    a1 = -1.0 / 3 * d0 + d2 - 1.0 / 6 * d3;
                    a2 =  1.0 / 2 * d0 +      1.0 / 2 * d2;
                    a3 = -1.0 / 6 * d0 -      1.0 / 2 * d2 + 1.0 / 6 * d3;
                    Cc = a0 + a1 * dy + a2 * dy * dy + a3 * dy * dy * dy;

                    const uint8_t Cc2 = static_cast<uint8_t>(std::min(std::max(std::round(Cc), 0.0f), 255.0f));
                    dst[(i * target_width + j) * 3 + k] = Cc2;
                }
            }
        }
    }
}

static void test_resize_bicubic_bit_exact_parity() {
    struct Case { int sw, sh, dw, dh; };
    const Case cases[] = {
        { 37, 29, 19, 17 },
        { 19, 17, 41, 31 },
        { 64, 48, 48, 64 },
        { 96, 72, 112, 112 },
    };
    for (const auto & c : cases) {
        std::vector<uint8_t> src(static_cast<size_t>(c.sw) * static_cast<size_t>(c.sh) * 3u);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = static_cast<uint8_t>((i * 73u + (i >> 3) * 19u + 11u) & 0xFFu);
        }
        std::vector<uint8_t> ref(static_cast<size_t>(c.dw) * static_cast<size_t>(c.dh) * 3u, 0);
        std::vector<uint8_t> opt(static_cast<size_t>(c.dw) * static_cast<size_t>(c.dh) * 3u, 0);
        reference_upstream_resize_bicubic(src.data(), c.sw, c.sh, ref.data(), c.dw, c.dh);
        mtmd_resize_bicubic_rgb_u8(src.data(), c.sw, c.sh, opt.data(), c.dw, c.dh);

        size_t diffs = 0;
        int max_abs = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const int d = std::abs(static_cast<int>(ref[i]) - static_cast<int>(opt[i]));
            if (d > max_abs) max_abs = d;
            if (d > 0) ++diffs;
        }
        CHECKF(max_abs <= 1, "resize_bicubic parity max_abs<=1 for %dx%d -> %dx%d (max_abs=%d diffs=%zu)",
               c.sw, c.sh, c.dw, c.dh, max_abs, diffs);
        CHECKF(diffs * 1000 <= ref.size(), "resize_bicubic >=99.9%% exact for %dx%d -> %dx%d (diffs=%zu/%zu)",
               c.sw, c.sh, c.dw, c.dh, diffs, ref.size());
    }
}

static void test_choose_decode_sample_size_policy() {
    // 12MP (4000x3000) under Qwen3-VL 256 tokens (262,144 px) -> sample=4 (1000x750)
    CHECK(mtmd_choose_decode_sample_size(4000, 3000, 262144) == 4, "12MP @ 256tok -> sample=4");
    // 12MP (4000x3000) under Qwen3-VL 1024 tokens (1,048,576 px) -> sample=2 (2000x1500)
    CHECK(mtmd_choose_decode_sample_size(4000, 3000, 1048576) == 2, "12MP @ 1024tok -> sample=2");
    // 12MP under MiniCPM-V 9-slice (9 * 448 * 448 = 1,806,336 px) -> sample=1 (full res)
    CHECK(mtmd_choose_decode_sample_size(4000, 3000, 1806336) == 1, "12MP @ 9-slice MiniCPM -> sample=1");
    // Normal 1024x768 under 256 tokens -> sample=1
    CHECK(mtmd_choose_decode_sample_size(1024, 768, 262144) == 1, "1024x768 @ 256tok -> sample=1");
    // Unknown budget (0) or nullptr ctx -> sample=1
    CHECK(mtmd_choose_decode_sample_size(4000, 3000, 0) == 1, "unknown budget -> sample=1");
    CHECK(mtmd_get_image_max_pixels(nullptr) == 0, "null ctx max_pixels -> 0");
}

// Build a valid uncompressed RGB24 PNG in memory (RFC 2083 + RFC 1950/1951).
static uint32_t png_crc32(const uint8_t * data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= data[i];
        for (int b = 0; b < 8; ++b) {
            c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
    }
    return c ^ 0xFFFFFFFFu;
}

static void push_be32(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    out.push_back(static_cast<uint8_t>((v >>  8) & 0xFF));
    out.push_back(static_cast<uint8_t>( v        & 0xFF));
}

static void push_png_chunk(std::vector<uint8_t> & out, const char type[4], const std::vector<uint8_t> & payload) {
    push_be32(out, static_cast<uint32_t>(payload.size()));
    const size_t type_pos = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    const uint32_t crc = png_crc32(out.data() + type_pos, 4u + payload.size());
    push_be32(out, crc);
}

static std::vector<uint8_t> encode_uncompressed_rgb_png(int w, int h, const std::vector<uint8_t> & rgb) {
    std::vector<uint8_t> png = { 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };

    std::vector<uint8_t> ihdr;
    push_be32(ihdr, static_cast<uint32_t>(w));
    push_be32(ihdr, static_cast<uint32_t>(h));
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // color type = RGB
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    push_png_chunk(png, "IHDR", ihdr);

    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 3u));
    for (int y = 0; y < h; ++y) {
        raw.push_back(0); // filter type None
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w) * 3u;
        raw.insert(raw.end(), rgb.begin() + row, rgb.begin() + row + static_cast<size_t>(w) * 3u);
    }

    // Zlib header (CMF=0x78, FLG=0x01) + single stored DEFLATE block + Adler32.
    std::vector<uint8_t> idat;
    idat.push_back(0x78);
    idat.push_back(0x01);
    idat.push_back(0x01); // BFINAL=1, BTYPE=00 (stored)
    const uint16_t len = static_cast<uint16_t>(raw.size());
    const uint16_t nlen = static_cast<uint16_t>(~len);
    idat.push_back(static_cast<uint8_t>(len & 0xFF));
    idat.push_back(static_cast<uint8_t>((len >> 8) & 0xFF));
    idat.push_back(static_cast<uint8_t>(nlen & 0xFF));
    idat.push_back(static_cast<uint8_t>((nlen >> 8) & 0xFF));
    idat.insert(idat.end(), raw.begin(), raw.end());

    uint32_t s1 = 1, s2 = 0;
    for (uint8_t b : raw) {
        s1 = (s1 + b) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    push_be32(idat, (s2 << 16) | s1);
    push_png_chunk(png, "IDAT", idat);
    push_png_chunk(png, "IEND", {});
    return png;
}

static void test_mtmd_bitmap_direct_and_buf_decode_parity() {
    const int w = 23;
    const int h = 19;
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (size_t i = 0; i < rgb.size(); ++i) {
        rgb[i] = static_cast<uint8_t>((i * 41u + 13u) & 0xFFu);
    }

    // Direct RGB path (used by prefillImageRgb)
    mtmd_bitmap * direct = mtmd_bitmap_init(static_cast<uint32_t>(w), static_cast<uint32_t>(h), rgb.data());
    CHECK(direct != nullptr, "mtmd_bitmap_init succeeded");
    if (direct) {
        CHECK(mtmd_bitmap_get_nx(direct) == static_cast<uint32_t>(w), "direct nx matches");
        CHECK(mtmd_bitmap_get_ny(direct) == static_cast<uint32_t>(h), "direct ny matches");
        CHECK(mtmd_bitmap_get_n_bytes(direct) == rgb.size(), "direct byte count matches");
        CHECK(std::memcmp(mtmd_bitmap_get_data(direct), rgb.data(), rgb.size()) == 0,
              "direct RGB data bit-exact");
        mtmd_bitmap_free(direct);
    }

    // Encoded PNG buffer decode path (tests AImageDecoder on Android / stbi on host)
    const auto png = encode_uncompressed_rgb_png(w, h, rgb);
    mtmd_bitmap * decoded = mtmd_helper_bitmap_init_from_buf(nullptr, png.data(), png.size());
    CHECK(decoded != nullptr, "mtmd_helper_bitmap_init_from_buf decoded synthetic PNG");
    if (decoded) {
        CHECK(mtmd_bitmap_get_nx(decoded) == static_cast<uint32_t>(w), "decoded nx matches");
        CHECK(mtmd_bitmap_get_ny(decoded) == static_cast<uint32_t>(h), "decoded ny matches");
        CHECK(mtmd_bitmap_get_n_bytes(decoded) == rgb.size(), "decoded byte count matches");
        CHECK(std::memcmp(mtmd_bitmap_get_data(decoded), rgb.data(), rgb.size()) == 0,
              "decoded PNG RGB pixels bit-exact");
        mtmd_bitmap_free(decoded);
    }
}

int main() {
    test_rgba_to_rgb_packed_parity();
    test_resize_bicubic_bit_exact_parity();
    test_choose_decode_sample_size_policy();
    test_mtmd_bitmap_direct_and_buf_decode_parity();

    std::printf("test-mtmd-image-preproc: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
