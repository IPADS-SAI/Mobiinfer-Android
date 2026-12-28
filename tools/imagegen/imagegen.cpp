#include "imagegen.h"
#include "c_abi_guard.h"
#include "image_policy.h"

#include "stable-diffusion.h"
#include "sd_moe_provider.h"

// Internal sdcpp headers: sd_progress_is_uploading() distinguishes weight
// loading from denoising, and sd_parse_backend_assignment() inspects explicit
// per-module VAE backend placement.
#include "core/ggml_extend_backend.h"
#include "core/util.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

struct imagegen_ctx {
    sd_ctx_t * sd = nullptr;
};

// Kept per-thread with the preview/cancel context: "the sampler stopped
// early" and "the model blew up" both used to surface as kErrGen.
static thread_local std::string tls_last_failure;
static std::atomic<int>         g_preview_calls{0};
static std::atomic<int>         g_step_calls{0};


namespace {

// Context whose generate_image() call owns the thread that runs sdcpp; the
// step callback uses it to request a cancel.
thread_local imagegen_ctx * g_active_ctx = nullptr;

// Thread-local "currently generating" context: the sdcpp preview/progress
// callbacks are process-global function pointers, so they need a way back to
// the call that installed them.
thread_local const imagegen_gen_params * tls_params = nullptr;
// Which phase the current generate_image() call is in. Set by the wrapper
// itself (not guessed from step numbers): the same process-global callback
// reports text encoding, denoising and tiled VAE decoding with unrelated
// step/total pairs (8 denoising steps vs 426 decode tiles).
thread_local imagegen_stage_t tls_stage = IMAGEGEN_STAGE_LOADING;
// Set at the first preview of the sampling pass, so nothing before it can be
// mistaken for denoising.
thread_local bool tls_sampling_seen = false;
// Set only while imagegen_init() builds the context; the step callback uses it
// to forward weight-loading progress through imagegen_params::on_load_step.
thread_local const imagegen_params * tls_load_params = nullptr;

const char * stage_name(imagegen_stage_t stage) {
    switch (stage) {
        case IMAGEGEN_STAGE_LOADING:  return "loading";
        case IMAGEGEN_STAGE_ENCODING: return "encoding";
        case IMAGEGEN_STAGE_SAMPLING: return "sampling";
        case IMAGEGEN_STAGE_DECODING: return "decoding";
        case IMAGEGEN_STAGE_DONE:     return "done";
    }
    return "?";
}

void imagegen_trace(const char * fmt, ...);  // defined below

// Announces a phase change once, so listeners do not have to infer it.
// The trace line is what makes the phase durations measurable: each boundary is
// written once with the stage name, so a profile can subtract them.
void announce_stage(imagegen_stage_t stage) {
    if (tls_stage == stage) {
        return;
    }
    tls_stage = stage;
    imagegen_trace("PHASE %s", stage_name(stage));
    const imagegen_gen_params * p = tls_params;
    if (p != nullptr && p->on_step != nullptr) {
        if (!p->on_step(0, static_cast<int>(stage), 0, 0, 0.0, p->on_step_user_data)) {
            if (g_active_ctx != nullptr && g_active_ctx->sd != nullptr) {
                sd_cancel_generation(g_active_ctx->sd, SD_CANCEL_ALL);
            }
        }
    }
}
thread_local int64_t tls_last_step_us = 0;

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Optional trace hook a host can install (the Android JNI layer appends to
// pipeline.log through it). Snapshot under lock and invoke outside the lock.
static std::mutex        g_trace_mutex;
static imagegen_trace_cb g_trace_cb   = nullptr;
static void *            g_trace_data = nullptr;

bool load_trace_hook(imagegen_trace_cb & cb_out, void *& data_out) {
    std::lock_guard<std::mutex> lock(g_trace_mutex);
    cb_out   = g_trace_cb;
    data_out = g_trace_data;
    return cb_out != nullptr;
}

void imagegen_trace(const char * fmt, ...) {
    imagegen_trace_cb cb   = nullptr;
    void *            data = nullptr;
    if (!load_trace_hook(cb, data)) {
        return;
    }
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    cb(msg, data);
}

// sdcpp drops every LOG_* line unless a log callback is installed
// (sd_log_dispatch returns early on a null callback), so without this the
// phase boundaries and memory accounting only exist in the source. Forwarded
// through the same trace hook the JNI layer writes to pipeline.log.
// `text` arrives with a trailing newline; every newline is folded to a space so
// the log stays one line per event. Messages longer than the buffer are
// truncated by snprintf rather than dropped.
void sdcpp_log_bridge(sd_log_level_t level, const char * text, void * /*data*/) {
    c_abi_guard::c_abi_catch_all_void([&]() {
        if (text == nullptr) {
            return;
        }
        imagegen_trace_cb cb   = nullptr;
        void *            data = nullptr;
        if (!load_trace_hook(cb, data)) {
            return;
        }
        char msg[512];
        std::snprintf(msg, sizeof(msg), "[sdcpp:%s] %s",
                      level == SD_LOG_ERROR   ? "E"
                      : level == SD_LOG_WARN  ? "W"
                                              : "I",
                      text);
        for (char * c = msg; *c != '\0'; ++c) {
            if (*c == '\n' || *c == '\r') {
                *c = ' ';
            }
        }
        cb(msg, data);
    });
}

// Keeps the preview cheap: latent-resolution RGB is blown up by
// preview_latent_video(), a 64 px long side is plenty for a progress thumbnail
// and keeps the JNI copy at ~12 KB.
constexpr int kPreviewMaxSide = 64;

struct DownsampledPreview {
    std::vector<unsigned char> rgb;
    int width  = 0;
    int height = 0;
};

DownsampledPreview downsample_rgb(const sd_image_t & img) {
    DownsampledPreview out;
    if (img.data == nullptr || img.width == 0 || img.height == 0) {
        return out;
    }
    const int src_w    = static_cast<int>(img.width);
    const int src_h    = static_cast<int>(img.height);
    const int channels = img.channel > 0 ? static_cast<int>(img.channel) : 3;
    const int step     = std::max(1, std::max(src_w, src_h) / kPreviewMaxSide);
    out.width          = (src_w + step - 1) / step;
    out.height         = (src_h + step - 1) / step;
    out.rgb.resize(static_cast<size_t>(out.width) * out.height * 3);
    for (int y = 0; y < out.height; ++y) {
        for (int x = 0; x < out.width; ++x) {
            const int sx = std::min(src_w - 1, x * step);
            const int sy = std::min(src_h - 1, y * step);
            const unsigned char * px = img.data + (static_cast<size_t>(sy) * src_w + sx) * channels;
            unsigned char * dst     = out.rgb.data() + (static_cast<size_t>(y) * out.width + x) * 3;
            dst[0] = px[0];
            dst[1] = channels > 1 ? px[1] : px[0];
            dst[2] = channels > 2 ? px[2] : px[0];
        }
    }
    return out;
}

void preview_cb(int step, int frame_count, sd_image_t * frames, bool /*is_noisy*/, void * /*data*/) {
    c_abi_guard::c_abi_catch_all_void(
        [&]() {
            ++g_preview_calls;
            const sd_preview_info_t info = sd_get_preview_info();
            const int pass               = info.sample_pass;
            // A preview only exists once the denoising pass runs, so this is the most
            // reliable end-of-encoding signal even when nobody wants the frames.
            if (pass == 1 && !tls_sampling_seen) {
                tls_sampling_seen = true;
                imagegen_trace("first preview: encoding -> sampling (pass=%d step=%d/%d)",
                               pass, step, info.total_steps);
                announce_stage(IMAGEGEN_STAGE_SAMPLING);
            }
            const imagegen_gen_params * p = tls_params;
            if (p == nullptr) {
                return;
            }
            // sdcpp's progress callback only fires for steps it considers "complete",
            // which for MOSS is about one in eight - useless for a progress bar. The
            // preview fires on every step, so it reports the step count as well; the
            // Android side drives both the bar and the ETA from it.
            // It honours the same contract as step_cb: false means "stop".
            // sdcpp's own progress callback now fires for every denoising step, so this
            // path no longer has to synthesise one: reporting both made every step
            // arrive twice and skewed the per-step timing.
            (void) 0;
            // Pass 1 only: later passes start from noise again and the thumbnail would
            // jump back to an unreadable blur.
            if (pass != 1 || p->on_preview == nullptr || frame_count <= 0 || frames == nullptr) {
                return;
            }
            const DownsampledPreview small = downsample_rgb(frames[0]);
            if (!small.rgb.empty()) {
                p->on_preview(pass, step, small.width, small.height, small.rgb.data(),
                              p->on_preview_user_data);
            }
        },
        [](const char * msg) { imagegen_trace("preview_cb exception: %s", msg); });
}

void step_cb(int step, int steps, float /*secs*/, void * /*data*/) {
    c_abi_guard::c_abi_catch_all_void(
        [&]() {
            ++g_step_calls;
            const imagegen_gen_params * p = tls_params;
            if (p == nullptr || p->on_step == nullptr) {
                return;
            }
            const int64_t t      = now_us();
            const double elapsed = tls_last_step_us > 0 ? (t - tls_last_step_us) / 1000.0 : 0.0;

            // The wrapper owns the phase; this callback only carries step numbers that
            // are meaningful inside it (denoising steps, or decode tiles). Weight
            // loading reports through the same callback with tensor counts (426 of
            // 426!), so it is tagged as its own stage instead of being mistaken for a
            // sampling step.
            const int pass       = std::max(0, sd_get_preview_info().sample_pass);
            const bool uploading = sd_progress_is_uploading();
            // sdcpp knows when denoising ends and the tiled VAE decode begins; the
            // wrapper only sees the two as one call. Trust sdcpp for that split, and
            // keep the byte-progress flag for the lazily (re)loaded text encoder,
            // which also reports through this channel during a draw.
            // Weight loading during imagegen_init(): forward through the load hook.
            if (tls_load_params != nullptr) {
                if (tls_load_params->on_load_step != nullptr) {
                    tls_load_params->on_load_step(std::max(0, sd_get_preview_info().sample_pass),
                                                  static_cast<int>(IMAGEGEN_STAGE_LOADING),
                                                  step, steps, elapsed, tls_load_params->on_load_step_user_data);
                }
                return;
            }
            const bool decoding = sd_progress_get_stage() == SD_PROGRESS_STAGE_DECODING;
            // The decode announces itself here, on its first tile, because the line
            // below the generate_image() call runs only after the whole decode is
            // done - announcing there made the phase look 11 ms long and dumped all of
            // its real cost into denoising.
            if (decoding) {
                announce_stage(IMAGEGEN_STAGE_DECODING);
            }
            // The real weight load happens in imagegen_init() and is forwarded through
            // on_load_step, so it never reaches this point. By the time a draw runs,
            // "uploading" only means the text encoder is lazily (re)loading its own
            // weights, which happens *during* encoding - reporting that as LOADING made
            // the label flicker loading -> encoding -> loading -> ... and hid the real
            // phase. The phase the wrapper declared (ENCODING from the start of the
            // draw, SAMPLING at the first preview, DECODING at the first tile) is the
            // answer, and `uploading` no longer overrides it.
            //
            // A previous version kept `uploading && tls_stage == LOADING` as a safety
            // net "so the first draw of a process still says loading weights". That arm
            // was unreachable: imagegen_generate() sets tls_stage = ENCODING before
            // calling generate_image(), and LOADING is never announced - the initial
            // weight load is reported through on_load_step instead.
            const int stage = decoding
                                  ? static_cast<int>(IMAGEGEN_STAGE_DECODING)
                                  : static_cast<int>(tls_stage);
            imagegen_trace("progress stage=%s pass=%d step=%d/%d upload=%d tls=%d",
                           stage_name(static_cast<imagegen_stage_t>(stage)),
                           pass, step, steps, uploading ? 1 : 0, static_cast<int>(tls_stage));
            // Advance the per-step clock only for events that actually are steps. The
            // wrapper's phase announcements arrive here with step == 0; resetting the
            // clock on those made the first real step report ~1 ms, which was then
            // stored as the per-step time and made every later estimate nonsense.
            if (step > 0) {
                tls_last_step_us = t;
            }
            if (!p->on_step(pass, stage, step, steps, elapsed, p->on_step_user_data)) {
                if (g_active_ctx != nullptr && g_active_ctx->sd != nullptr) {
                    sd_cancel_generation(g_active_ctx->sd, SD_CANCEL_ALL);
                }
            }
        },
        [](const char * msg) { imagegen_trace("step_cb exception: %s", msg); });
}

// The preview callback always fires so the phase transition is still observed,
// but the pixel projection only runs when the current draw has a listener that
// will display pass-1 thumbnails.
bool preview_pixels_needed(void *) {
    return c_abi_guard::c_abi_catch_all(
        []() -> bool {
            const imagegen_gen_params * p = tls_params;
            return p != nullptr && p->on_preview != nullptr &&
                   sd_get_preview_info().sample_pass == 1;
        },
        false);
}

// PNG writing is on the synchronous return path of a generation, while the
// encoded size is only a file-size tradeoff: raw DEFLATE stored blocks with
// filter None skip the per-row filter search and LZ77 pass and keep every
// pixel bit-identical. Streaming the blocks straight to the file avoids the
// full-image filtered/zlib/output buffers and the copies between them.
struct PngCrc32Table {
    unsigned int entries[8][256];
};

constexpr PngCrc32Table make_png_crc32_table() {
    PngCrc32Table table{};
    for (unsigned int i = 0; i < 256; ++i) {
        unsigned int c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1u) != 0 ? (0xedb88320u ^ (c >> 1)) : (c >> 1);
        }
        table.entries[0][i] = c;
    }
    for (int n = 1; n < 8; ++n) {
        for (unsigned int i = 0; i < 256; ++i) {
            const unsigned int c = table.entries[n - 1][i];
            table.entries[n][i] = (c >> 8) ^ table.entries[0][c & 0xffu];
        }
    }
    return table;
}

constexpr PngCrc32Table kPngCrc32Table = make_png_crc32_table();

// Same reflected CRC-32 (IEEE 802.3) as the byte-at-a-time loop; slice-by-8
// consumes eight bytes per step from the standard derived tables.
struct PngCrc32 {
    unsigned int state = 0xffffffffu;

    void update(const unsigned char * data, size_t len) {
        while (len >= 8) {
            const unsigned int one = state ^ (static_cast<unsigned int>(data[0]) |
                                              (static_cast<unsigned int>(data[1]) << 8) |
                                              (static_cast<unsigned int>(data[2]) << 16) |
                                              (static_cast<unsigned int>(data[3]) << 24));
            const unsigned int two = static_cast<unsigned int>(data[4]) |
                                     (static_cast<unsigned int>(data[5]) << 8) |
                                     (static_cast<unsigned int>(data[6]) << 16) |
                                     (static_cast<unsigned int>(data[7]) << 24);
            state = kPngCrc32Table.entries[7][one & 0xffu] ^
                    kPngCrc32Table.entries[6][(one >> 8) & 0xffu] ^
                    kPngCrc32Table.entries[5][(one >> 16) & 0xffu] ^
                    kPngCrc32Table.entries[4][(one >> 24) & 0xffu] ^
                    kPngCrc32Table.entries[3][two & 0xffu] ^
                    kPngCrc32Table.entries[2][(two >> 8) & 0xffu] ^
                    kPngCrc32Table.entries[1][(two >> 16) & 0xffu] ^
                    kPngCrc32Table.entries[0][(two >> 24) & 0xffu];
            data += 8;
            len -= 8;
        }
        for (; len > 0; --len, ++data) {
            state = (state >> 8) ^ kPngCrc32Table.entries[0][(state ^ data[0]) & 0xffu];
        }
    }

    unsigned int value() const { return state ^ 0xffffffffu; }
};

struct PngAdler32 {
    unsigned int s1        = 1;
    unsigned int s2        = 0;
    unsigned int since_mod = 0;

    void update(const unsigned char * data, size_t len) {
        while (len > 0) {
            const size_t room = 5552u - since_mod;
            const size_t n    = len < room ? len : room;
            size_t i          = 0;
            // Four bytes per step: s2 accumulates the same running sum, with
            // the inner dependency shortened to one add per four input bytes.
            while (i + 4 <= n) {
                const unsigned int a0 = data[i + 0];
                const unsigned int a1 = data[i + 1];
                const unsigned int a2 = data[i + 2];
                const unsigned int a3 = data[i + 3];
                s2 += 4u * s1 + 4u * a0 + 3u * a1 + 2u * a2 + a3;
                s1 += a0 + a1 + a2 + a3;
                i += 4;
            }
            for (; i < n; ++i) {
                s1 += data[i];
                s2 += s1;
            }
            data += n;
            len -= n;
            since_mod += static_cast<unsigned int>(n);
            if (since_mod == 5552u) {
                s1 %= 65521u;
                s2 %= 65521u;
                since_mod = 0;
            }
        }
    }

    unsigned int value() const { return ((s2 % 65521u) << 16) | (s1 % 65521u); }
};

void png_put_be32(unsigned char * out, unsigned int value) {
    out[0] = static_cast<unsigned char>((value >> 24) & 0xffu);
    out[1] = static_cast<unsigned char>((value >> 16) & 0xffu);
    out[2] = static_cast<unsigned char>((value >> 8) & 0xffu);
    out[3] = static_cast<unsigned char>(value & 0xffu);
}

unsigned int png_chunk_crc(const unsigned char * tag, const unsigned char * payload, size_t len) {
    PngCrc32 crc;
    crc.update(tag, 4);
    crc.update(payload, len);
    return crc.value();
}

// Writes a valid 8-bit PNG with filter None and stored DEFLATE blocks using one
// 64 KiB staging buffer. Pixels are copied verbatim; only comp 1..4 are valid
// PNG layouts (gray, gray+alpha, RGB, RGBA).
bool imagegen_write_png_stored(const char * path,
                               int width,
                               int height,
                               int comp,
                               const unsigned char * data,
                               int stride) {
    static const unsigned char kColorType[5] = {0, 0, 4, 2, 6};
    constexpr size_t kMaxBlock = 65535;
    if (path == nullptr || data == nullptr || width <= 0 || height <= 0 || comp < 1 || comp > 4) {
        return false;
    }
    const size_t row_bytes = static_cast<size_t>(width) * static_cast<size_t>(comp);
    if (row_bytes > 0x7fffffffu) {
        return false;
    }
    if (stride <= 0) {
        stride = static_cast<int>(row_bytes);
    }
    if (stride < 0 || static_cast<size_t>(stride) < row_bytes) {
        return false;
    }
    const size_t row_total = row_bytes + 1;
    if (static_cast<size_t>(height) > static_cast<size_t>(0x7fffffffu) / row_total) {
        return false;
    }
    const size_t raw_len = row_total * static_cast<size_t>(height);
    const size_t blocks  = raw_len == 0 ? 1 : (raw_len + kMaxBlock - 1) / kMaxBlock;
    const size_t zlen    = 2 + raw_len + blocks * 5 + 4;
    if (zlen > 0x7fffffffu) {
        return false;
    }

    std::vector<unsigned char> block_buf(kMaxBlock + 5);
    const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    unsigned char ihdr[25];
    png_put_be32(ihdr, 13);
    std::memcpy(ihdr + 4, "IHDR", 4);
    png_put_be32(ihdr + 8, static_cast<unsigned int>(width));
    png_put_be32(ihdr + 12, static_cast<unsigned int>(height));
    ihdr[16] = 8;
    ihdr[17] = kColorType[comp];
    ihdr[18] = 0;
    ihdr[19] = 0;
    ihdr[20] = 0;
    png_put_be32(ihdr + 21, png_chunk_crc(ihdr + 4, ihdr + 8, 13));

    unsigned char idat_head[8];
    png_put_be32(idat_head, static_cast<unsigned int>(zlen));
    std::memcpy(idat_head + 4, "IDAT", 4);
    const unsigned char zlib_head[2] = {0x78, 0x01};  // deflate, 32 KiB window, no dictionary

    FILE * f = std::fopen(path, "wb");
    if (f == nullptr) {
        return false;
    }
    bool ok = std::fwrite(sig, 1, sizeof(sig), f) == sizeof(sig) &&
              std::fwrite(ihdr, 1, sizeof(ihdr), f) == sizeof(ihdr) &&
              std::fwrite(idat_head, 1, sizeof(idat_head), f) == sizeof(idat_head) &&
              std::fwrite(zlib_head, 1, sizeof(zlib_head), f) == sizeof(zlib_head);

    PngCrc32 crc;
    crc.update(idat_head + 4, 4);
    crc.update(zlib_head, sizeof(zlib_head));
    PngAdler32 adler;

    // The filtered stream is one 0 filter byte per row followed by the row's
    // pixels; stored blocks split that stream every 65535 bytes, possibly
    // across row boundaries, exactly like feeding a contiguous buffer.
    size_t row              = 0;
    size_t row_offset       = 0;
    bool row_filter_pending = true;
    size_t remaining_raw    = raw_len;
    while (ok && remaining_raw > 0) {
        const size_t chunk = remaining_raw > kMaxBlock ? kMaxBlock : remaining_raw;
        const bool final   = chunk == remaining_raw;
        const unsigned int nlen = static_cast<unsigned int>(~chunk) & 0xffffu;
        block_buf[0] = final ? 1 : 0;  // BFINAL, BTYPE=00 (stored); byte aligned
        block_buf[1] = static_cast<unsigned char>(chunk & 0xffu);
        block_buf[2] = static_cast<unsigned char>((chunk >> 8) & 0xffu);
        block_buf[3] = static_cast<unsigned char>(nlen & 0xffu);
        block_buf[4] = static_cast<unsigned char>((nlen >> 8) & 0xffu);
        size_t filled = 0;
        while (filled < chunk) {
            if (row_filter_pending) {
                block_buf[5 + filled] = 0;
                ++filled;
                row_filter_pending = false;
                row_offset         = 0;
                continue;
            }
            const size_t avail = row_bytes - row_offset;
            const size_t take  = (chunk - filled) < avail ? (chunk - filled) : avail;
            std::memcpy(block_buf.data() + 5 + filled,
                        data + row * static_cast<size_t>(stride) + row_offset,
                        take);
            filled += take;
            row_offset += take;
            if (row_offset == row_bytes) {
                ++row;
                row_filter_pending = true;
            }
        }
        adler.update(block_buf.data() + 5, chunk);
        crc.update(block_buf.data(), 5 + chunk);
        ok = std::fwrite(block_buf.data(), 1, 5 + chunk, f) == 5 + chunk;
        remaining_raw -= chunk;
    }

    if (ok) {
        unsigned char adler_be[4];
        png_put_be32(adler_be, adler.value());
        crc.update(adler_be, sizeof(adler_be));
        unsigned char idat_crc[4];
        png_put_be32(idat_crc, crc.value());
        unsigned char iend[12];
        png_put_be32(iend, 0);
        std::memcpy(iend + 4, "IEND", 4);
        png_put_be32(iend + 8, png_chunk_crc(iend + 4, nullptr, 0));
        ok = std::fwrite(adler_be, 1, sizeof(adler_be), f) == sizeof(adler_be) &&
             std::fwrite(idat_crc, 1, sizeof(idat_crc), f) == sizeof(idat_crc) &&
             std::fwrite(iend, 1, sizeof(iend), f) == sizeof(iend);
    }
    if (std::fclose(f) != 0) {
        ok = false;
    }
    return ok;
}

// sdcpp's preview and progress callbacks are process-global, so they are
// installed once and read the per-call parameters from the thread-locals above.
bool install_callbacks() {
    sd_set_preview_callback(preview_cb, PREVIEW_PROJ, /*interval=*/1,
                            /*denoised=*/true, /*noisy=*/false, nullptr);
    sd_set_preview_pixel_gate(preview_pixels_needed, nullptr);
    sd_set_progress_callback(step_cb, nullptr);
    return true;
}

}  // namespace

extern "C" IMAGEGEN_API void imagegen_set_trace_callback(imagegen_trace_cb cb, void * user_data) {
    c_abi_guard::c_abi_catch_all_void([&]() {
        std::lock_guard<std::mutex> lock(g_trace_mutex);
        g_trace_cb   = cb;
        g_trace_data = user_data;
    });
}

static const char * kErrSave      = "failed to write PNG";
static const char * kErrException = "internal exception during image generation";

static std::string trim_ascii(const char * raw) {
    if (raw == nullptr) {
        return {};
    }
    const char * b = raw;
    while (*b != '\0' && std::isspace(static_cast<unsigned char>(*b))) {
        ++b;
    }
    const char * e = b + std::strlen(b);
    while (e > b && std::isspace(static_cast<unsigned char>(*(e - 1)))) {
        --e;
    }
    return std::string(b, static_cast<size_t>(e - b));
}

#ifndef IMAGEGEN_CPU_ARM_ARCH
#define IMAGEGEN_CPU_ARM_ARCH ""
#endif

IMAGEGEN_API bool imagegen_check_cpu_support(char * err_buf, size_t err_buf_size) {
    return c_abi_guard::c_abi_catch_all(
        [&]() -> bool {
            if (err_buf != nullptr && err_buf_size > 0) {
                err_buf[0] = '\0';
            }
#if defined(__aarch64__) && (defined(__linux__) || defined(__ANDROID__))
            std::string reason;
            const auto actual = imagegen_policy::probe_arm64_cpu_features();
            if (!imagegen_policy::check_arm64_cpu_compatibility(
                    IMAGEGEN_CPU_ARM_ARCH, actual, &reason)) {
                if (err_buf != nullptr && err_buf_size > 0) {
                    std::snprintf(err_buf, err_buf_size, "%s", reason.c_str());
                }
                return false;
            }
#endif
            return true;
        },
        false,
        [&](const char * msg) {
            if (err_buf && err_buf_size) {
                std::snprintf(err_buf, err_buf_size, "CPU probe failed: %s", msg);
            }
        });
}

IMAGEGEN_API struct imagegen_ctx * imagegen_init(const struct imagegen_params * params) {
    return c_abi_guard::c_abi_catch_all(
        [&]() { return imagegen_init_with_moe(params, nullptr); },
        static_cast<struct imagegen_ctx *>(nullptr),
        [](const char * msg) { imagegen_trace("imagegen_init exception: %s", msg); });
}

IMAGEGEN_API struct imagegen_ctx * imagegen_init_with_moe(const struct imagegen_params * params,
                                                          const struct imagegen_moe_params * moe) {
    return c_abi_guard::c_abi_catch_all(
        [&]() { return imagegen_init_with_mbuf(params, moe, nullptr); },
        static_cast<struct imagegen_ctx *>(nullptr),
        [](const char * msg) { imagegen_trace("imagegen_init_with_moe exception: %s", msg); });
}

IMAGEGEN_API struct imagegen_ctx * imagegen_init_with_mbuf(const struct imagegen_params * params,
                                                           const struct imagegen_moe_params * moe,
                                                           const char * hexagon_mbuf) {
    return c_abi_guard::c_abi_catch_all(
        [&]() {
            struct imagegen_runtime_config_v1 cfg;
            imagegen_runtime_config_v1_init(&cfg);
            cfg.hexagon_mbuf = hexagon_mbuf;
            return imagegen_init_v2(params, moe, &cfg);
        },
        static_cast<struct imagegen_ctx *>(nullptr),
        [](const char * msg) { imagegen_trace("imagegen_init_with_mbuf exception: %s", msg); });
}

IMAGEGEN_API struct imagegen_ctx * imagegen_init_v2(const struct imagegen_params * params,
                                                    const struct imagegen_moe_params * moe,
                                                    const struct imagegen_runtime_config_v1 * runtime_cfg) {
    return c_abi_guard::c_abi_catch_all(
        [&]() -> struct imagegen_ctx * {
            if (params == nullptr || params->diffusion_model_path == nullptr) {
                return nullptr;
            }

            char cpu_err[256] = {0};
            if (!imagegen_check_cpu_support(cpu_err, sizeof(cpu_err))) {
                imagegen_trace("imagegen_init_v2: %s",
                               cpu_err[0] != '\0' ? cpu_err : "unsupported ARM64 CPU features");
                return nullptr;
            }

            const char * hexagon_mbuf = nullptr;
            const char * t5xxl_path = nullptr;
            const char * taesd_path = nullptr;
            const char * llm_vision_path = nullptr;
            int32_t flash_attn = -1;
            sd_runtime_options_v1 sd_opts;
            sd_opts.abi_version           = SD_RUNTIME_OPTIONS_ABI_VERSION;
            sd_opts.struct_bytes          = static_cast<uint32_t>(sizeof(sd_runtime_options_v1));
            sd_opts.hexagon_hostbuf       = -1;
            sd_opts.hexagon_conv2d        = -1;
            sd_opts.hexagon_parallel_load = -1;
            sd_opts.capacity_margin_mb    = 0;
            sd_opts.te_cut_stride         = 0;
            sd_opts.profile_segments      = -1;
            sd_opts.hexagon_oppoll        = -1;
            sd_opts.hexagon_profile       = -1;
            sd_opts.hexagon_batch_stats   = -1;
            sd_opts.hexagon_w8a8          = -1;
            sd_opts.hexagon_hmx_i8only    = -1;

            if (runtime_cfg != nullptr) {
                constexpr size_t kMinStructBytes =
                    offsetof(imagegen_runtime_config_v1, struct_bytes) + sizeof(runtime_cfg->struct_bytes);
                if (runtime_cfg->abi_version != IMAGEGEN_RUNTIME_CONFIG_ABI_VERSION) {
                    imagegen_trace("imagegen_init_v2: unsupported runtime_cfg abi_version=%u (expected %u)",
                                   runtime_cfg->abi_version, IMAGEGEN_RUNTIME_CONFIG_ABI_VERSION);
                    return nullptr;
                }
                const size_t sb = runtime_cfg->struct_bytes;
                if (sb < kMinStructBytes) {
                    imagegen_trace("imagegen_init_v2: invalid runtime_cfg struct_bytes=%zu (minimum %zu)",
                                   sb, kMinStructBytes);
                    return nullptr;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_mbuf) + sizeof(runtime_cfg->hexagon_mbuf)) {
                    hexagon_mbuf = runtime_cfg->hexagon_mbuf;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_hostbuf) + sizeof(runtime_cfg->hexagon_hostbuf)) {
                    sd_opts.hexagon_hostbuf = runtime_cfg->hexagon_hostbuf;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_conv2d) + sizeof(runtime_cfg->hexagon_conv2d)) {
                    sd_opts.hexagon_conv2d = runtime_cfg->hexagon_conv2d;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_parallel_load) + sizeof(runtime_cfg->hexagon_parallel_load)) {
                    sd_opts.hexagon_parallel_load = runtime_cfg->hexagon_parallel_load;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, capacity_margin_mb) + sizeof(runtime_cfg->capacity_margin_mb)) {
                    sd_opts.capacity_margin_mb = runtime_cfg->capacity_margin_mb;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, te_cut_stride) + sizeof(runtime_cfg->te_cut_stride)) {
                    sd_opts.te_cut_stride = runtime_cfg->te_cut_stride;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, profile_segments) + sizeof(runtime_cfg->profile_segments)) {
                    sd_opts.profile_segments = runtime_cfg->profile_segments;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_oppoll) + sizeof(runtime_cfg->hexagon_oppoll)) {
                    sd_opts.hexagon_oppoll = runtime_cfg->hexagon_oppoll;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_profile) + sizeof(runtime_cfg->hexagon_profile)) {
                    sd_opts.hexagon_profile = runtime_cfg->hexagon_profile;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_batch_stats) + sizeof(runtime_cfg->hexagon_batch_stats)) {
                    sd_opts.hexagon_batch_stats = runtime_cfg->hexagon_batch_stats;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_w8a8) + sizeof(runtime_cfg->hexagon_w8a8)) {
                    sd_opts.hexagon_w8a8 = runtime_cfg->hexagon_w8a8;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, hexagon_hmx_i8only) + sizeof(runtime_cfg->hexagon_hmx_i8only)) {
                    sd_opts.hexagon_hmx_i8only = runtime_cfg->hexagon_hmx_i8only;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, t5xxl_path) + sizeof(runtime_cfg->t5xxl_path)) {
                    t5xxl_path = runtime_cfg->t5xxl_path;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, taesd_path) + sizeof(runtime_cfg->taesd_path)) {
                    taesd_path = runtime_cfg->taesd_path;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, llm_vision_path) + sizeof(runtime_cfg->llm_vision_path)) {
                    llm_vision_path = runtime_cfg->llm_vision_path;
                }
                if (sb >= offsetof(imagegen_runtime_config_v1, flash_attn) + sizeof(runtime_cfg->flash_attn)) {
                    flash_attn = runtime_cfg->flash_attn;
                }
            }

            // Before new_sd_ctx(): scope Hexagon arch, mbuf, and runtime options to
            // sdcpp's vendored backend instead of mutating process-global env vars.
            sd_set_hexagon_arch(params->hexagon_arch);
            sd_set_hexagon_mbuf(hexagon_mbuf);
            sd_set_runtime_options(&sd_opts);

            // Before new_sd_ctx(): the weight accounting, the backend setup and the
            // tokenizer/version detection all log while the context is being built.
            sd_set_log_callback(sdcpp_log_bridge, nullptr);

            sd_ctx_params_t sp;
            sd_ctx_params_init(&sp);

            sp.diffusion_model_path = params->diffusion_model_path;
            sp.t5xxl_path           = t5xxl_path;
            sp.llm_path             = params->llm_path;
            sp.llm_vision_path      = llm_vision_path;
            sp.vae_path             = params->vae_path;
            sp.taesd_path           = taesd_path;
            sp.tokenizer            = params->tokenizer;
            if (flash_attn >= 0) {
                sp.flash_attn_mode = flash_attn > 0 ? "on" : "off";
            }
            if (moe != nullptr && moe->embeddings_connectors_path != nullptr &&
                moe->embeddings_connectors_path[0] != '\0') {
                sp.embeddings_connectors_path = moe->embeddings_connectors_path;
            }

            if (params->n_threads > 0) {
                sp.n_threads = params->n_threads;
            }
            if (params->wtype != nullptr) {
                sp.wtype = str_to_sd_type(params->wtype);
            }
            if (params->backend != nullptr) {
                sp.backend = params->backend;
            }
            sp.enable_mmap                  = params->enable_mmap;
            // The TE's params must live on the same device it computes on. With
            // te=HTP0 and te's params on the CPU, every segment stages a second copy
            // into the DSP and the first one alone overflows the mapping window
            // (measured: 3842 MB needed vs 3489 MB available). Naming HTP0 for te's
            // params makes stage_tensors_to_compute_backend a no-op for the encoder.
            // Setting params_backend disables sdcpp's auto-fit entirely, so the DiT and
            // VAE choices auto-fit used to make are spelled out as well.
            //
            // The DiT streams from the model file (diffusion=disk) rather than staying
            // resident in RAM. Measured on a 16 GB device with the FP16 DiT (10.16 GB
            // against a 4 GiB DSP): RAM-resident runs re-uploaded a whole segment every
            // step and evicted 472 times, 8374 ms/step; streaming evicts once and takes
            // 4309 ms/step. Holding those weights resident leaves them competing with
            // the page cache, so each re-upload re-faults them from storage. A model
            // that does fit the DSP entirely is not slowed down by this (Q4: 558 ms
            // resident vs 574 ms streaming, within noise).
            //
            // The VAE decode weights live on HTP0 as well when VAE runs on HTP. With
            // vae=cpu they were preloaded into a host buffer and staged into a second
            // device buffer at decode; loading straight into HTP0 avoids the extra
            // host copy/staging step and the step-1 preload join stall.
            //
            // Only derived when the caller actually asked for the encoder on the NPU:
            // naming HTP0 unconditionally would break every CPU/Vulkan caller and any
            // build without the Hexagon backend, since a params spec that names an
            // absent device fails context creation. Callers that say nothing keep
            // sdcpp's auto-fit.
            std::string derived_params_backend;
            if (params->params_backend != nullptr && params->params_backend[0] != '\0') {
                sp.params_backend = params->params_backend;
            } else if (params->backend != nullptr &&
                       std::string(params->backend).find("te=HTP") != std::string::npos) {
                // Keep the caller's VAE device when it explicitly asked for a
                // non-HTP VAE (for example vae=cpu): naming HTP0 for its params would
                // mismatch that compute backend. An explicit HTP device or the default
                // placement can use HTP0 directly.
                SDBackendAssignment assignment;
                std::string error;
                std::string vae_backend;
                if (sd_parse_backend_assignment(params->backend, &assignment, &error)) {
                    vae_backend = assignment.get(SDBackendModule::VAE);
                }
                for (char & c : vae_backend) {
                    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                }
                const bool vae_on_htp = vae_backend.empty() || vae_backend == "default" || vae_backend == "auto" ||
                                        vae_backend.rfind("htp", 0) == 0;
                derived_params_backend = std::string("diffusion=disk,te=HTP0,vae=") + (vae_on_htp ? "HTP0" : "cpu");
                sp.params_backend      = derived_params_backend.c_str();
            }
            // Direct conv is on by default here. sdcpp's probe only accepts it on Vulkan,
            // MUSA and CUDA/ROCm, so on HTP it would never be chosen on its own; the
            // kernel is validated on this device, and the im2col path it replaces is the
            // VAE decode's largest single cost.
            // Precedence: the caller's value, then SD_CONV_DIRECT_MODE (the escape hatch
            // for an already-installed build), then "on". Either override may pass "off"
            // or "auto" to fall back to sdcpp's own decision.
            static const char * const kDefaultConvDirectMode = "on";
            std::string conv_direct_storage;
            if (params->conv_direct_mode != nullptr && params->conv_direct_mode[0] != '\0') {
                sp.conv_direct_mode = params->conv_direct_mode;
            } else if (const char * conv_direct_env = getenv("SD_CONV_DIRECT_MODE")) {
                conv_direct_storage = trim_ascii(conv_direct_env);
                sp.conv_direct_mode = !conv_direct_storage.empty() ? conv_direct_storage.c_str() : kDefaultConvDirectMode;
            } else {
                sp.conv_direct_mode = kDefaultConvDirectMode;
            }
            sp.keep_conditioner_after_encode = params->keep_te_after_encode;
            // Releasing the encoder frees its weights before the diffusion stage, at the
            // cost of re-faulting them on the next encode. Worth setting only where the
            // whole stack would not otherwise fit; callers on this device leave it off.
            sp.release_conditioner_after_encode = params->release_te_after_encode;

            // The weights are the first third of a run on this device, and the SDK
            // reports their progress through the same channel it uses for denoising.
            // Arm the hooks before building the context, otherwise the events happen
            // while nothing is listening and the bar starts at "done".
            struct InitTlsGuard {
                const imagegen_gen_params * prev_params;
                const imagegen_params *     prev_load_params;
                explicit InitTlsGuard(const imagegen_params * load_params)
                    : prev_params(tls_params), prev_load_params(tls_load_params) {
                    tls_params      = nullptr;  // no generate-level callbacks yet
                    tls_load_params = load_params;
                }
                ~InitTlsGuard() {
                    tls_load_params = prev_load_params;
                    tls_params      = prev_params;
                }
            } init_tls_guard(params);
            install_callbacks();

            sd_ctx_t * raw_sd = nullptr;
            if (moe != nullptr && moe->moe_mode != SD_MOE_MODE_OFF) {
                sd_moe_config_t moe_cfg{};
                moe_cfg.mode     = moe->moe_mode;
                moe_cfg.reserved = 0;
                moe_cfg.provider = moe->moe_provider;
                moe_cfg.session  = moe->moe_session;
                raw_sd = new_sd_ctx_with_moe(&sp, &moe_cfg);
            } else {
                raw_sd = new_sd_ctx(&sp);
            }
            if (raw_sd == nullptr) {
                return nullptr;
            }
            std::unique_ptr<sd_ctx_t, decltype(&free_sd_ctx)> sd_guard(raw_sd, &free_sd_ctx);
            auto ctx = std::make_unique<imagegen_ctx>();
            ctx->sd = sd_guard.release();
            return ctx.release();
        },
        static_cast<struct imagegen_ctx *>(nullptr),
        [](const char * msg) { imagegen_trace("imagegen_init_v2 exception: %s", msg); });
}

IMAGEGEN_API void imagegen_free(imagegen_ctx * ctx) {
    c_abi_guard::c_abi_catch_all_void(
        [&]() {
            if (ctx == nullptr) {
                return;
            }
            if (ctx->sd != nullptr) {
                free_sd_ctx(ctx->sd);
            }
            delete ctx;
        },
        [](const char * msg) { imagegen_trace("imagegen_free exception: %s", msg); });
}

IMAGEGEN_API const char * imagegen_model_version(const imagegen_ctx * ctx) {
    return c_abi_guard::c_abi_catch_all(
        [&]() -> const char * {
            if (ctx == nullptr || ctx->sd == nullptr) {
                return "Unknown";
            }
            const char * v = sd_get_model_version_name(ctx->sd);
            return v != nullptr ? v : "Unknown";
        },
        "Unknown",
        [](const char * msg) { imagegen_trace("imagegen_model_version exception: %s", msg); });
}

IMAGEGEN_API bool imagegen_generate(imagegen_ctx * ctx,
                                    const imagegen_gen_params * params,
                                    const char * out_png_path,
                                    imagegen_progress_cb cb,
                                    void * cb_user_data,
                                    const char ** err,
                                    int64_t * seed_out) {
    return c_abi_guard::c_abi_catch_all(
        [&]() -> bool {
            if (err != nullptr) {
                *err = nullptr;
            }
            if (seed_out != nullptr) {
                *seed_out = -1;
            }
            if (ctx == nullptr || ctx->sd == nullptr || params == nullptr || out_png_path == nullptr) {
                if (err != nullptr) { *err = "invalid arguments"; }
                return false;
            }

            if (params->lora_count < 0 || (params->lora_count > 0 && params->loras == nullptr)) {
                if (err != nullptr) { *err = "invalid LoRA list"; }
                return false;
            }
            std::vector<sd_lora_t> loras;
            loras.reserve(static_cast<size_t>(params->lora_count));
            for (int i = 0; i < params->lora_count; i++) {
                const imagegen_lora & src = params->loras[i];
                if (src.path == nullptr || src.path[0] == '\0') {
                    if (err != nullptr) { *err = "LoRA path is empty"; }
                    return false;
                }
                sd_lora_t lora{};
                lora.is_high_noise = src.is_high_noise;
                lora.multiplier    = src.weight;
                lora.path          = src.path;
                loras.push_back(lora);
            }

            sd_img_gen_params_t gp;
            sd_img_gen_params_init(&gp);
            if (!loras.empty()) {
                gp.loras      = loras.data();
                gp.lora_count = static_cast<uint32_t>(loras.size());
            }

            gp.prompt          = params->prompt != nullptr ? params->prompt : "";
            gp.negative_prompt = params->negative_prompt;
            gp.width           = params->width  > 0 ? params->width  : 512;
            gp.height          = params->height > 0 ? params->height : 512;
            // sdcpp's own resolve_seed() re-seeds rand() from time() for negative
            // values, which makes two requests inside the same second identical.
            // Draw the seed here instead and hand sdcpp an explicit one.
            int64_t seed = params->seed;
            if (seed < 0) {
                std::random_device rd;
                seed = static_cast<int64_t>(rd() & 0x7fffffffULL);
            }
            // sdcpp seeds only the low 32 bits of the RNG, so anything wider would be
            // reported back but never reproducible. Keep it inside 32 bits.
            seed &= 0xffffffffLL;
            gp.seed = seed;

            if (params->steps > 0) {
                gp.sample_params.sample_steps = params->steps;
            }
            if (params->cfg_scale > 0.0f) {
                gp.sample_params.guidance.txt_cfg = params->cfg_scale;
            }
            if (params->guidance > 0.0f) {
                gp.sample_params.guidance.distilled_guidance = params->guidance;
            }
            if (params->sample_method != nullptr && params->sample_method[0] != '\0') {
                const enum sample_method_t method = str_to_sample_method(params->sample_method);
                if (method == SAMPLE_METHOD_COUNT) {
                    if (err != nullptr) { *err = "unknown sample_method"; }
                    return false;
                }
                gp.sample_params.sample_method = method;
            }

            const bool has_init = params->init_image_rgb != nullptr;
            if (has_init) {
                if (params->init_width <= 0 || params->init_height <= 0) {
                    if (err != nullptr) { *err = "init image has invalid dimensions"; }
                    return false;
                }
                gp.init_image.width   = static_cast<uint32_t>(params->init_width);
                gp.init_image.height  = static_cast<uint32_t>(params->init_height);
                gp.init_image.channel = 3;
                gp.init_image.data    = const_cast<uint8_t *>(params->init_image_rgb);
                const float strength  = params->denoise_strength;
                gp.strength = (strength > 0.0f && strength < 1.0f) ? strength : 1.0f;
            } else if (params->denoise_strength > 0.0f) {
                gp.strength = std::min(params->denoise_strength, 1.0f);
            }

            const bool has_mask = params->mask_image != nullptr;
            if (has_mask) {
                if (!has_init) {
                    if (err != nullptr) { *err = "mask requires an init image"; }
                    return false;
                }
                if (params->mask_width != params->init_width || params->mask_height != params->init_height) {
                    if (err != nullptr) { *err = "mask size must match init image"; }
                    return false;
                }
                gp.mask_image.width   = static_cast<uint32_t>(params->mask_width);
                gp.mask_image.height  = static_cast<uint32_t>(params->mask_height);
                gp.mask_image.channel = 1;
                gp.mask_image.data    = const_cast<uint8_t *>(params->mask_image);
            }

            std::vector<sd_image_t> ref_images;
            if (params->reference_count > 0) {
                if (params->reference_images_rgb == nullptr || params->reference_widths == nullptr ||
                    params->reference_heights == nullptr) {
                    if (err != nullptr) { *err = "reference images are missing dimensions"; }
                    return false;
                }
                ref_images.reserve(static_cast<size_t>(params->reference_count));
                for (int i = 0; i < params->reference_count; i++) {
                    if (params->reference_images_rgb[i] == nullptr || params->reference_widths[i] <= 0 ||
                        params->reference_heights[i] <= 0) {
                        if (err != nullptr) { *err = "reference image is invalid"; }
                        return false;
                    }
                    sd_image_t ref{};
                    ref.width   = static_cast<uint32_t>(params->reference_widths[i]);
                    ref.height  = static_cast<uint32_t>(params->reference_heights[i]);
                    ref.channel = 3;
                    ref.data    = const_cast<uint8_t *>(params->reference_images_rgb[i]);
                    ref_images.push_back(ref);
                }
                gp.ref_images       = ref_images.data();
                gp.ref_images_count = params->reference_count;
                if (params->reference_args != nullptr && params->reference_args[0] != '\0') {
                    gp.ref_image_args = params->reference_args;
                }
            }
            if (params->vae_tiling) {
                gp.vae_tiling_params.enabled = true;
                if (params->vae_tile_size > 0) {
                    gp.vae_tiling_params.tile_size_w = params->vae_tile_size;
                    gp.vae_tiling_params.tile_size_h = params->vae_tile_size;
                }
                if (params->vae_tile_size > 0) {
                    gp.vae_tiling_params.tile_size_w = static_cast<int>(params->vae_tile_size);
                    gp.vae_tiling_params.tile_size_h = static_cast<int>(params->vae_tile_size);
                }
                if (params->vae_tile_overlap > 0.0f && params->vae_tile_overlap <= 0.5f) {
                    gp.vae_tiling_params.target_overlap = params->vae_tile_overlap;
                }
            }

            // This API version has no per-step callback; the callback is only used to
            // allow the caller to cancel before the (blocking) call.
            if (cb != nullptr && !cb(0, gp.sample_params.sample_steps, cb_user_data)) {
                if (err != nullptr) { *err = "cancelled"; }
                return false;
            }

            // Arm the per-step hooks for this call only.
            tls_last_failure.clear();
            g_preview_calls = 0;
            g_step_calls    = 0;
            // Weight loading happens in imagegen_init(); nothing is uploaded during a
            // draw except the lazily (re)loaded text encoder, which the byte-progress
            // flag already tags. Starting at LOADING made a second draw open on
            // "loading weights" with a stale count.
            // A listener that threw on the previous run could leave the byte-progress
            // flag behind; it would relabel every later denoising step as loading.
            sd_progress_mark_uploading(false);
            struct GenTlsGuard {
                const imagegen_gen_params * prev_params;
                imagegen_ctx *              prev_ctx;
                imagegen_stage_t            prev_stage;
                bool                        prev_sampling_seen;
                int64_t                     prev_last_step_us;
                bool                        completed = false;
                GenTlsGuard(const imagegen_gen_params * p, imagegen_ctx * c)
                    : prev_params(tls_params),
                      prev_ctx(g_active_ctx),
                      prev_stage(tls_stage),
                      prev_sampling_seen(tls_sampling_seen),
                      prev_last_step_us(tls_last_step_us) {
                    tls_stage         = IMAGEGEN_STAGE_ENCODING;
                    tls_sampling_seen = false;
                    tls_params        = p;
                    tls_last_step_us  = now_us();
                    g_active_ctx      = c;
                }
                ~GenTlsGuard() {
                    tls_params        = prev_params;
                    g_active_ctx      = prev_ctx;
                    tls_sampling_seen = prev_sampling_seen;
                    tls_last_step_us  = prev_last_step_us;
                    tls_stage         = completed ? IMAGEGEN_STAGE_DONE : prev_stage;
                }
            } gen_tls_guard(params, ctx);

            // Text encoding happens inside generate_image() before the first preview;
            // the tiled VAE decode happens inside it after the last one. The wrapper
            // announces ENCODING now, SAMPLING on the first preview, DECODING after
            // the call returns, so every step number lands in the right phase.
            announce_stage(IMAGEGEN_STAGE_ENCODING);
            sd_image_generation_result_t * raw_result = nullptr;
            const bool generated = generate_image(ctx->sd, &gp, &raw_result);
            std::unique_ptr<sd_image_generation_result_t, decltype(&free_sd_image_generation_result)>
                result_guard(raw_result, &free_sd_image_generation_result);
            announce_stage(IMAGEGEN_STAGE_DECODING);
            gen_tls_guard.completed = true;
            if (!generated || raw_result == nullptr || raw_result->count <= 0) {
                char detail[256];
                char tail[200] = "";
                if (!tls_last_failure.empty()) {
                    std::snprintf(tail, sizeof(tail), ", %s", tls_last_failure.c_str());
                }
                std::snprintf(detail, sizeof(detail),
                              "generate_image failed (steps seen=%d, previews=%d%s)",
                              g_step_calls.load(), g_preview_calls.load(), tail);
                tls_last_failure.assign(detail);
                if (err != nullptr) { *err = tls_last_failure.c_str(); }
                return false;
            }

            bool ok = false;
            const sd_image_t & img = raw_result->items[0].image;
            std::vector<uint8_t> blended;
            const uint8_t * out_data = img.data;
            // Inpainting: composite the decoded image over the init image through the
            // mask, so untouched pixels stay byte-identical to the input regardless
            // of what the VAE round trip did to them.
            if (has_mask && img.data != nullptr && img.channel >= 3 &&
                static_cast<int>(img.width) == params->init_width &&
                static_cast<int>(img.height) == params->init_height) {
                const int comp = static_cast<int>(img.channel);
                const size_t pixels = static_cast<size_t>(params->init_width) * params->init_height;
                blended.resize(pixels * comp);
                for (size_t i = 0; i < pixels; i++) {
                    const float m = static_cast<float>(params->mask_image[i]) / 255.0f;
                    const float inv = 1.0f - m;
                    const uint8_t * src = img.data + i * comp;
                    const uint8_t * init = params->init_image_rgb + i * 3;
                    uint8_t * dst = blended.data() + i * comp;
                    for (int c = 0; c < 3; c++) {
                        dst[c] = static_cast<uint8_t>(m * src[c] + inv * init[c] + 0.5f);
                    }
                    if (comp == 4) {
                        dst[3] = static_cast<uint8_t>(m * src[3] + inv * 255.0f + 0.5f);
                    }
                }
                out_data = blended.data();
            }
            if (out_data != nullptr && img.width > 0 && img.height > 0) {
                const int comp = img.channel > 0 ? static_cast<int>(img.channel) : 3;
                ok = imagegen_write_png_stored(out_png_path,
                                               static_cast<int>(img.width),
                                               static_cast<int>(img.height),
                                               comp,
                                               out_data,
                                               static_cast<int>(img.width) * comp);
                if (!ok && err != nullptr) {
                    *err = kErrSave;
                }
            }

            if (ok && seed_out != nullptr) {
                *seed_out = seed;
            }
            return ok;
        },
        false,
        [&](const char * msg) {
            imagegen_trace("imagegen_generate exception: %s", msg);
            if (err != nullptr) {
                *err = kErrException;
            }
        });
}

IMAGEGEN_API bool imagegen_supports_video(const imagegen_ctx * ctx) {
    return c_abi_guard::c_abi_catch_all(
        [&]() -> bool {
            if (ctx == nullptr || ctx->sd == nullptr) {
                return false;
            }
            return sd_ctx_supports_video_generation(ctx->sd);
        },
        false,
        [](const char * msg) { imagegen_trace("imagegen_supports_video exception: %s", msg); });
}

IMAGEGEN_API void imagegen_free_video_result(imagegen_video_result * result) {
    if (result == nullptr) {
        return;
    }
    free(result->rgb);
    result->rgb         = nullptr;
    result->rgb_size    = 0;
    result->width       = 0;
    result->height      = 0;
    result->frame_count = 0;
    result->fps         = 0;
}

IMAGEGEN_API bool imagegen_generate_video(imagegen_ctx * ctx,
                                          const imagegen_video_params * params,
                                          imagegen_video_result * out,
                                          const char ** err,
                                          int64_t * seed_out) {
    return c_abi_guard::c_abi_catch_all(
        [&]() -> bool {
            if (err != nullptr) { *err = nullptr; }
            if (seed_out != nullptr) { *seed_out = -1; }
            if (out != nullptr) {
                out->rgb         = nullptr;
                out->rgb_size    = 0;
                out->width       = 0;
                out->height      = 0;
                out->frame_count = 0;
                out->fps         = 0;
            }
            if (ctx == nullptr || ctx->sd == nullptr || params == nullptr || out == nullptr) {
                if (err != nullptr) { *err = "invalid arguments"; }
                return false;
            }
            if (params->lora_count < 0 || (params->lora_count > 0 && params->loras == nullptr)) {
                if (err != nullptr) { *err = "invalid LoRA list"; }
                return false;
            }
            std::vector<sd_lora_t> loras;
            loras.reserve(static_cast<size_t>(params->lora_count));
            for (int i = 0; i < params->lora_count; i++) {
                const imagegen_lora & src = params->loras[i];
                if (src.path == nullptr || src.path[0] == '\0') {
                    if (err != nullptr) { *err = "LoRA path is empty"; }
                    return false;
                }
                sd_lora_t lora{};
                lora.is_high_noise = src.is_high_noise;
                lora.multiplier    = src.weight;
                lora.path          = src.path;
                loras.push_back(lora);
            }

            sd_vid_gen_params_t gp;
            sd_vid_gen_params_init(&gp);
            if (!loras.empty()) {
                gp.loras      = loras.data();
                gp.lora_count = static_cast<uint32_t>(loras.size());
            }
            gp.prompt          = params->prompt != nullptr ? params->prompt : "";
            gp.negative_prompt = params->negative_prompt;
            gp.width           = params->width > 0 ? params->width : 512;
            gp.height          = params->height > 0 ? params->height : 512;
            gp.video_frames    = params->frames > 0 ? params->frames : 33;
            gp.fps             = params->fps > 0 ? params->fps : 16;

            int64_t seed = params->seed;
            if (seed < 0) {
                std::random_device rd;
                seed = static_cast<int64_t>(rd() & 0x7fffffffULL);
            }
            seed &= 0xffffffffLL;
            gp.seed = seed;

            if (params->steps > 0) {
                gp.sample_params.sample_steps = params->steps;
            }
            if (params->cfg_scale > 0.0f) {
                gp.sample_params.guidance.txt_cfg = params->cfg_scale;
            }
            if (params->flow_shift > 0.0f) {
                gp.sample_params.flow_shift = params->flow_shift;
            }
            if (params->sample_method != nullptr && params->sample_method[0] != '\0') {
                const enum sample_method_t method = str_to_sample_method(params->sample_method);
                if (method == SAMPLE_METHOD_COUNT) {
                    if (err != nullptr) { *err = "unknown sample_method"; }
                    return false;
                }
                gp.sample_params.sample_method = method;
            }
            if (params->vae_tiling) {
                gp.vae_tiling_params.enabled = true;
                if (params->vae_tile_size > 0) {
                    gp.vae_tiling_params.tile_size_w = params->vae_tile_size;
                    gp.vae_tiling_params.tile_size_h = params->vae_tile_size;
                }
                if (params->vae_tile_overlap > 0.0f && params->vae_tile_overlap <= 0.5f) {
                    gp.vae_tiling_params.target_overlap = params->vae_tile_overlap;
                }
            }

            imagegen_gen_params proxy{};
            proxy.on_step             = params->on_step;
            proxy.on_step_user_data   = params->on_step_user_data;
            proxy.on_preview          = params->on_preview;
            proxy.on_preview_user_data = params->on_preview_user_data;

            tls_last_failure.clear();
            g_preview_calls = 0;
            g_step_calls    = 0;
            sd_progress_mark_uploading(false);
            struct VideoTlsGuard {
                const imagegen_gen_params * prev_params;
                imagegen_ctx *              prev_ctx;
                imagegen_stage_t            prev_stage;
                bool                        prev_sampling_seen;
                int64_t                     prev_last_step_us;
                bool                        completed = false;
                VideoTlsGuard(const imagegen_gen_params * p, imagegen_ctx * c)
                    : prev_params(tls_params),
                      prev_ctx(g_active_ctx),
                      prev_stage(tls_stage),
                      prev_sampling_seen(tls_sampling_seen),
                      prev_last_step_us(tls_last_step_us) {
                    tls_stage         = IMAGEGEN_STAGE_ENCODING;
                    tls_sampling_seen = false;
                    tls_params        = p;
                    tls_last_step_us  = now_us();
                    g_active_ctx      = c;
                }
                ~VideoTlsGuard() {
                    tls_params        = prev_params;
                    g_active_ctx      = prev_ctx;
                    tls_sampling_seen = prev_sampling_seen;
                    tls_last_step_us  = prev_last_step_us;
                    tls_stage         = completed ? IMAGEGEN_STAGE_DONE : prev_stage;
                }
            } guard(&proxy, ctx);

            announce_stage(IMAGEGEN_STAGE_ENCODING);
            sd_video_generation_result_t * raw_result = nullptr;
            const bool generated = generate_video(ctx->sd, &gp, &raw_result);
            std::unique_ptr<sd_video_generation_result_t, decltype(&free_sd_video_generation_result)>
                result_guard(raw_result, &free_sd_video_generation_result);
            announce_stage(IMAGEGEN_STAGE_DECODING);
            guard.completed = true;
            if (!generated || raw_result == nullptr || raw_result->frame_count <= 0) {
                char detail[256];
                char tail[200] = "";
                if (!tls_last_failure.empty()) {
                    std::snprintf(tail, sizeof(tail), ", %s", tls_last_failure.c_str());
                }
                std::snprintf(detail, sizeof(detail),
                              "generate_video failed (steps seen=%d, previews=%d%s)",
                              g_step_calls.load(), g_preview_calls.load(), tail);
                tls_last_failure.assign(detail);
                if (err != nullptr) { *err = tls_last_failure.c_str(); }
                return false;
            }

            const int frame_count = raw_result->frame_count;
            const int width       = static_cast<int>(raw_result->frames[0].width);
            const int height      = static_cast<int>(raw_result->frames[0].height);
            const size_t frame_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
            if (width <= 0 || height <= 0 || frame_bytes == 0 ||
                frame_bytes > (static_cast<size_t>(1) << 31)) {
                if (err != nullptr) { *err = "generate_video returned invalid dimensions"; }
                return false;
            }
            unsigned char * rgb = static_cast<unsigned char *>(malloc(frame_bytes * frame_count));
            if (rgb == nullptr) {
                if (err != nullptr) { *err = "out of memory for video frames"; }
                return false;
            }
            for (int i = 0; i < frame_count; i++) {
                const sd_image_t & frame = raw_result->frames[i];
                unsigned char * dst = rgb + static_cast<size_t>(i) * frame_bytes;
                if (frame.data == nullptr) {
                    memset(dst, 0, frame_bytes);
                    continue;
                }
                const int ch = frame.channel > 0 ? static_cast<int>(frame.channel) : 3;
                if (ch == 3) {
                    memcpy(dst, frame.data, frame_bytes);
                } else if (ch == 1) {
                    for (size_t p = 0; p < frame_bytes / 3; p++) {
                        dst[p * 3] = dst[p * 3 + 1] = dst[p * 3 + 2] = frame.data[p];
                    }
                } else {
                    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
                    for (size_t p = 0; p < pixels; p++) {
                        dst[p * 3]     = frame.data[p * ch];
                        dst[p * 3 + 1] = frame.data[p * ch + 1];
                        dst[p * 3 + 2] = frame.data[p * ch + 2];
                    }
                }
            }

            out->width       = width;
            out->height      = height;
            out->frame_count = frame_count;
            out->fps         = raw_result->fps > 0 ? raw_result->fps : gp.fps;
            out->rgb         = rgb;
            out->rgb_size    = frame_bytes * frame_count;
            if (seed_out != nullptr) {
                *seed_out = seed;
            }
            return true;
        },
        false,
        [&](const char * msg) {
            imagegen_trace("imagegen_generate_video exception: %s", msg);
            if (err != nullptr) {
                *err = kErrException;
            }
        });
}