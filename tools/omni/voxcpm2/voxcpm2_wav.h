#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace voxcpm2 {

constexpr size_t   kMaxWavBytes      = 64u * 1024u * 1024u; // 64 MiB hard cap
constexpr uint16_t kMaxWavChannels   = 16u;
constexpr uint32_t kMinWavSampleRate = 1000u;
constexpr uint32_t kMaxWavSampleRate = 384000u;

struct WavParseResult {
    std::vector<float> pcm; // mono float32 samples in [-1.0, 1.0)
    int sample_rate = 0;
    std::string error;

    bool ok() const {
        return error.empty() && !pcm.empty() && sample_rate > 0;
    }
};

inline uint16_t read_le16(const uint8_t * p) {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(p[0]) |
        static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t read_le32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void write_le16(uint8_t * p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void write_le32(uint8_t * p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

// Parse a 16-bit PCM RIFF/WAVE payload from memory into interleaved int16 samples.
// Strictly bounds-checked against unsigned chunk lengths, alignment, format,
// channel count, sample rate, and maximum payload size.
inline bool parse_wav_pcm16_samples(
        const uint8_t * data,
        size_t size,
        std::vector<int16_t> & out_samples,
        int & out_sample_rate,
        int & out_channels,
        std::string * err_out = nullptr,
        size_t max_bytes = kMaxWavBytes) {
    auto fail = [&](const char * msg) -> bool {
        out_samples.clear();
        out_sample_rate = 0;
        out_channels = 0;
        if (err_out) {
            *err_out = msg;
        }
        return false;
    };

    if (data == nullptr || size < 44u) {
        return fail("WAV payload is empty or shorter than 44-byte header");
    }
    if (size > max_bytes) {
        return fail("WAV payload exceeds maximum allowed size");
    }
    if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        return fail("WAV payload missing RIFF/WAVE signature");
    }

    bool     has_fmt         = false;
    bool     has_data        = false;
    uint16_t audio_format    = 0;
    uint16_t num_channels    = 0;
    uint32_t sample_rate     = 0;
    uint16_t block_align     = 0;
    uint16_t bits_per_sample = 0;
    size_t   data_offset     = 0;
    size_t   data_size       = 0;

    size_t offset = 12u;
    while (offset <= size && size - offset >= 8u) {
        const uint8_t * hdr = data + offset;
        const uint32_t chunk_size = read_le32(hdr + 4);
        offset += 8u;

        const size_t remaining = size - offset;
        if (static_cast<size_t>(chunk_size) > remaining) {
            return fail("WAV chunk size extends past end of buffer");
        }

        if (std::memcmp(hdr, "fmt ", 4) == 0) {
            if (chunk_size < 16u) {
                return fail("WAV fmt chunk shorter than 16 bytes");
            }
            const uint8_t * fmt = data + offset;
            audio_format    = read_le16(fmt + 0);
            num_channels    = read_le16(fmt + 2);
            sample_rate     = read_le32(fmt + 4);
            block_align     = read_le16(fmt + 12);
            bits_per_sample = read_le16(fmt + 14);
            has_fmt = true;
        } else if (std::memcmp(hdr, "data", 4) == 0 && !has_data) {
            data_offset = offset;
            data_size   = static_cast<size_t>(chunk_size);
            has_data    = true;
        }

        offset += static_cast<size_t>(chunk_size);
        // RIFF chunks are word-aligned; odd-sized chunks carry a 1-byte pad.
        if ((chunk_size & 1u) != 0u && offset < size) {
            offset += 1u;
        }
    }

    if (!has_fmt) {
        return fail("WAV payload missing fmt chunk");
    }
    if (!has_data) {
        return fail("WAV payload missing data chunk");
    }
    if (audio_format != 1u) {
        return fail("WAV audio_format must be PCM (1)");
    }
    if (bits_per_sample != 16u) {
        return fail("WAV bits_per_sample must be 16");
    }
    if (num_channels < 1u || num_channels > kMaxWavChannels) {
        return fail("WAV num_channels out of supported range");
    }
    if (sample_rate < kMinWavSampleRate || sample_rate > kMaxWavSampleRate) {
        return fail("WAV sample_rate out of supported range");
    }

    const size_t frame_bytes = static_cast<size_t>(num_channels) * sizeof(int16_t);
    if (block_align != 0u && static_cast<size_t>(block_align) != frame_bytes) {
        return fail("WAV block_align inconsistent with channel count and bit depth");
    }
    if (data_size < frame_bytes) {
        return fail("WAV data chunk contains zero complete frames");
    }

    const size_t n_frames = data_size / frame_bytes;
    const size_t n_samples = n_frames * static_cast<size_t>(num_channels);
    out_samples.resize(n_samples);

    const uint8_t * pcm_bytes = data + data_offset;
    for (size_t i = 0; i < n_samples; ++i) {
        out_samples[i] = static_cast<int16_t>(read_le16(pcm_bytes + i * 2u));
    }

    out_sample_rate = static_cast<int>(sample_rate);
    out_channels = static_cast<int>(num_channels);
    if (err_out) {
        err_out->clear();
    }
    return true;
}

// Parse 16-bit PCM WAV from memory and downmix to mono float32 PCM.
inline WavParseResult parse_wav_pcm16_memory(
        const uint8_t * data,
        size_t size,
        size_t max_bytes = kMaxWavBytes) {
    WavParseResult res;
    std::vector<int16_t> samples;
    int sr = 0;
    int channels = 0;
    if (!parse_wav_pcm16_samples(data, size, samples, sr, channels, &res.error, max_bytes)) {
        return res;
    }

    const size_t ch = static_cast<size_t>(channels);
    const size_t n_frames = samples.size() / ch;
    res.pcm.resize(n_frames);
    if (ch == 1u) {
        for (size_t i = 0; i < n_frames; ++i) {
            res.pcm[i] = static_cast<float>(samples[i]) / 32768.0f;
        }
    } else {
        const float inv_ch = 1.0f / static_cast<float>(ch);
        for (size_t i = 0; i < n_frames; ++i) {
            float sum = 0.0f;
            for (size_t c = 0; c < ch; ++c) {
                sum += static_cast<float>(samples[i * ch + c]) / 32768.0f;
            }
            res.pcm[i] = sum * inv_ch;
        }
    }
    res.sample_rate = sr;
    return res;
}

inline WavParseResult parse_wav_pcm16_memory(
        const std::vector<uint8_t> & data,
        size_t max_bytes = kMaxWavBytes) {
    return parse_wav_pcm16_memory(data.data(), data.size(), max_bytes);
}

// Internal bounded file loader shared by int16 and float32 WAV file parsers.
inline bool read_wav_file_bytes(
        const std::string & path,
        std::vector<uint8_t> & out_bytes,
        std::string * err_out = nullptr,
        size_t max_bytes = kMaxWavBytes) {
    out_bytes.clear();
    if (path.empty()) {
        if (err_out) *err_out = "WAV file path is empty";
        return false;
    }
    if (max_bytes < 44u) {
        if (err_out) *err_out = "WAV max_bytes smaller than 44-byte header";
        return false;
    }

    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        if (err_out) *err_out = "failed to open WAV file";
        return false;
    }

    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        if (err_out) *err_out = "failed to seek WAV file";
        return false;
    }
    const long file_len = std::ftell(f);
    if (file_len < 44L || static_cast<uint64_t>(file_len) > static_cast<uint64_t>(max_bytes)) {
        std::fclose(f);
        if (err_out) *err_out = "WAV file size invalid or exceeds cap";
        return false;
    }
    if (std::fseek(f, 0, SEEK_SET) != 0) {
        std::fclose(f);
        if (err_out) *err_out = "failed to rewind WAV file";
        return false;
    }

    out_bytes.resize(static_cast<size_t>(file_len));
    const size_t n_read = std::fread(out_bytes.data(), 1u, out_bytes.size(), f);
    std::fclose(f);
    if (n_read != out_bytes.size()) {
        out_bytes.clear();
        if (err_out) *err_out = "short read while loading WAV file";
        return false;
    }
    return true;
}

// Safely read a WAV file from disk with a strict byte-size cap and parse it into
// interleaved int16 PCM samples.
inline bool parse_wav_pcm16_file(
        const std::string & path,
        std::vector<int16_t> & out_samples,
        int * out_sample_rate = nullptr,
        int * out_channels = nullptr,
        std::string * err_out = nullptr,
        size_t max_bytes = kMaxWavBytes) {
    out_samples.clear();
    std::vector<uint8_t> buf;
    if (!read_wav_file_bytes(path, buf, err_out, max_bytes)) {
        return false;
    }

    int sr = 0;
    int ch = 0;
    if (!parse_wav_pcm16_samples(buf.data(), buf.size(), out_samples, sr, ch, err_out, max_bytes)) {
        return false;
    }
    if (out_sample_rate) *out_sample_rate = sr;
    if (out_channels) *out_channels = ch;
    return true;
}

// Safely read a WAV file from disk with a strict byte-size cap and downmix to
// mono float32 PCM in [-1.0, 1.0).
inline WavParseResult parse_wav_pcm16_file_f32(
        const std::string & path,
        size_t max_bytes = kMaxWavBytes) {
    WavParseResult res;
    std::vector<uint8_t> buf;
    if (!read_wav_file_bytes(path, buf, &res.error, max_bytes)) {
        return res;
    }
    return parse_wav_pcm16_memory(buf, max_bytes);
}

// Validate WAV write inputs before clamping, packing, or touching the filesystem.
inline bool validate_wav_pcm16_write_inputs(
        const std::vector<float> & pcm,
        int sample_rate,
        size_t max_bytes,
        uint32_t & out_data_bytes,
        std::string * err_out = nullptr) {
    auto fail = [&](const char * msg) -> bool {
        out_data_bytes = 0u;
        if (err_out) {
            *err_out = msg;
        }
        return false;
    };

    if (pcm.empty()) {
        return fail("WAV PCM buffer is empty");
    }
    if (sample_rate < static_cast<int>(kMinWavSampleRate) ||
        sample_rate > static_cast<int>(kMaxWavSampleRate)) {
        return fail("WAV sample_rate out of supported range");
    }
    if (max_bytes < 44u) {
        return fail("WAV max_bytes smaller than 44-byte header");
    }

    constexpr uint64_t kMaxRiffDataBytes =
        static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) - 36u;
    const uint64_t max_data_bytes = std::min<uint64_t>(
        kMaxRiffDataBytes,
        static_cast<uint64_t>(max_bytes) - 44u);
    const uint64_t max_samples = max_data_bytes / sizeof(int16_t);
    if (static_cast<uint64_t>(pcm.size()) > max_samples) {
        return fail("WAV PCM payload exceeds maximum allowed size");
    }

    // Validate finiteness strictly before clamping/packing so NaN/Inf never get
    // silently masked into clipped full-scale samples or invoke float-to-int UB.
    for (float sample : pcm) {
        if (!std::isfinite(sample)) {
            return fail("WAV PCM contains non-finite sample");
        }
    }

    out_data_bytes = static_cast<uint32_t>(pcm.size() * sizeof(int16_t));
    if (err_out) {
        err_out->clear();
    }
    return true;
}

inline void build_wav_pcm16_mono_header(uint8_t header[44], int sample_rate, uint32_t data_bytes) {
    const uint32_t chunk_size = 36u + data_bytes;
    const uint32_t sr         = static_cast<uint32_t>(sample_rate);
    const uint32_t byte_rate  = sr * 2u;

    std::memcpy(header + 0, "RIFF", 4);
    write_le32(header + 4, chunk_size);
    std::memcpy(header + 8, "WAVE", 4);

    std::memcpy(header + 12, "fmt ", 4);
    write_le32(header + 16, 16u);        // PCM fmt chunk size
    write_le16(header + 20, 1u);         // audio_format = PCM
    write_le16(header + 22, 1u);         // num_channels = mono
    write_le32(header + 24, sr);         // sample_rate
    write_le32(header + 28, byte_rate);  // byte_rate
    write_le16(header + 32, 2u);         // block_align
    write_le16(header + 34, 16u);        // bits_per_sample

    std::memcpy(header + 36, "data", 4);
    write_le32(header + 40, data_bytes);
}

inline int16_t float_to_pcm16_sample(float sample) {
    const float clamped = std::max(-1.0f, std::min(1.0f, sample));
    return static_cast<int16_t>(clamped * 32767.0f);
}

inline bool write_wav_pcm16_stream_validated(
        FILE * f,
        const std::vector<float> & pcm,
        int sample_rate,
        uint32_t data_bytes,
        std::string * err_out = nullptr) {
    if (!f) {
        if (err_out) *err_out = "WAV output stream is null";
        return false;
    }

    uint8_t header[44];
    build_wav_pcm16_mono_header(header, sample_rate, data_bytes);
    if (std::fwrite(header, 1u, sizeof(header), f) != sizeof(header)) {
        if (err_out) *err_out = "failed to write WAV header";
        return false;
    }

    constexpr size_t kChunkSamples = 4096u;
    uint8_t chunk[kChunkSamples * sizeof(int16_t)];
    size_t offset = 0u;
    while (offset < pcm.size()) {
        const size_t n = std::min(kChunkSamples, pcm.size() - offset);
        for (size_t i = 0; i < n; ++i) {
            const int16_t val = float_to_pcm16_sample(pcm[offset + i]);
            write_le16(chunk + i * 2u, static_cast<uint16_t>(val));
        }
        const size_t n_bytes = n * sizeof(int16_t);
        if (std::fwrite(chunk, 1u, n_bytes, f) != n_bytes) {
            if (err_out) *err_out = "short write while writing WAV PCM data";
            return false;
        }
        offset += n;
    }

    if (std::fflush(f) != 0 || std::ferror(f) != 0) {
        if (err_out) *err_out = "failed to flush WAV output stream";
        return false;
    }
    if (err_out) {
        err_out->clear();
    }
    return true;
}

// Encode mono float32 PCM as a 16-bit PCM RIFF/WAVE payload in memory.
inline bool write_wav_pcm16_memory(
        const std::vector<float> & pcm,
        int sample_rate,
        std::vector<uint8_t> & out_bytes,
        std::string * err_out = nullptr,
        size_t max_bytes = kMaxWavBytes) {
    out_bytes.clear();
    uint32_t data_bytes = 0u;
    if (!validate_wav_pcm16_write_inputs(pcm, sample_rate, max_bytes, data_bytes, err_out)) {
        return false;
    }

    out_bytes.resize(44u + static_cast<size_t>(data_bytes));
    build_wav_pcm16_mono_header(out_bytes.data(), sample_rate, data_bytes);
    uint8_t * dst = out_bytes.data() + 44u;
    for (size_t i = 0; i < pcm.size(); ++i) {
        const int16_t val = float_to_pcm16_sample(pcm[i]);
        write_le16(dst + i * 2u, static_cast<uint16_t>(val));
    }
    return true;
}

// Write mono float32 PCM to an already-open binary FILE* with full fwrite/fflush error checks.
inline bool write_wav_pcm16_stream(
        FILE * f,
        const std::vector<float> & pcm,
        int sample_rate,
        std::string * err_out = nullptr,
        size_t max_bytes = kMaxWavBytes) {
    uint32_t data_bytes = 0u;
    if (!validate_wav_pcm16_write_inputs(pcm, sample_rate, max_bytes, data_bytes, err_out)) {
        return false;
    }
    return write_wav_pcm16_stream_validated(f, pcm, sample_rate, data_bytes, err_out);
}

#if !defined(_WIN32)
inline bool write_wav_pcm16_atomic_target(
        const std::string & target_path,
        bool preserve_mode,
        mode_t mode,
        const std::vector<float> & pcm,
        int sample_rate,
        uint32_t data_bytes,
        std::string * err_out = nullptr) {
    const size_t slash = target_path.find_last_of('/');
    const std::string dir =
        (slash == std::string::npos) ? std::string("./") : target_path.substr(0, slash + 1u);
    const std::string tmpl = dir + ".voxcpm2_wav_tmp.XXXXXX";
    std::vector<char> tmpl_buf(tmpl.begin(), tmpl.end());
    tmpl_buf.push_back('\0');

    const int fd = ::mkstemp(tmpl_buf.data());
    if (fd < 0) {
        if (err_out) *err_out = "failed to create temporary WAV output file";
        return false;
    }
    const std::string tmp_path(tmpl_buf.data());
    if (preserve_mode) {
        (void) ::fchmod(fd, mode & 0777);
    }

    FILE * f = ::fdopen(fd, "wb");
    if (!f) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        if (err_out) *err_out = "failed to open temporary WAV stream";
        return false;
    }

    const bool write_ok = write_wav_pcm16_stream_validated(f, pcm, sample_rate, data_bytes, err_out);
    const bool close_ok = (std::fclose(f) == 0);
    if (!write_ok || !close_ok) {
        if (write_ok && !close_ok && err_out) {
            *err_out = "failed to close temporary WAV output file";
        }
        ::unlink(tmp_path.c_str());
        return false;
    }

    if (std::rename(tmp_path.c_str(), target_path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        if (err_out) *err_out = "failed to commit WAV output file";
        return false;
    }
    if (err_out) {
        err_out->clear();
    }
    return true;
}

inline bool write_wav_pcm16_direct_no_unlink(
        const std::string & path,
        const std::vector<float> & pcm,
        int sample_rate,
        uint32_t data_bytes,
        std::string * err_out = nullptr) {
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        if (err_out) *err_out = "failed to open WAV output file";
        return false;
    }
    const bool write_ok = write_wav_pcm16_stream_validated(f, pcm, sample_rate, data_bytes, err_out);
    const bool close_ok = (std::fclose(f) == 0);
    if (!write_ok || !close_ok) {
        if (write_ok && !close_ok && err_out) {
            *err_out = "failed to close WAV output file";
        }
        return false;
    }
    if (err_out) {
        err_out->clear();
    }
    return true;
}
#endif

// Safely write mono float32 PCM as a 16-bit PCM WAV file on disk.
// Pre-validates inputs and sample finiteness before touching the filesystem.
// On POSIX, writes new/existing regular files (and symlinks targeting regular
// files) via a unique same-directory temp file + atomic rename so mid-write
// failures (EFBIG/ENOSPC) never truncate or remove preexisting files or
// symlinks. Non-regular targets (e.g. /dev/full, /dev/null) stream directly
// without ever unlinking the target path on failure.
inline bool write_wav_pcm16_file(
        const std::string & path,
        const std::vector<float> & pcm,
        int sample_rate,
        std::string * err_out = nullptr,
        size_t max_bytes = kMaxWavBytes) {
    if (path.empty()) {
        if (err_out) *err_out = "WAV output path is empty";
        return false;
    }

    uint32_t data_bytes = 0u;
    if (!validate_wav_pcm16_write_inputs(pcm, sample_rate, max_bytes, data_bytes, err_out)) {
        return false;
    }

#if !defined(_WIN32)
    struct stat lst {};
    if (::lstat(path.c_str(), &lst) != 0) {
        if (errno != ENOENT) {
            if (err_out) *err_out = "failed to inspect WAV output path";
            return false;
        }
        return write_wav_pcm16_atomic_target(path, false, 0, pcm, sample_rate, data_bytes, err_out);
    }

    if (S_ISDIR(lst.st_mode)) {
        if (err_out) *err_out = "WAV output path is a directory";
        return false;
    }
    if (S_ISREG(lst.st_mode)) {
        return write_wav_pcm16_atomic_target(path, true, lst.st_mode, pcm, sample_rate, data_bytes, err_out);
    }
    if (S_ISLNK(lst.st_mode)) {
        struct stat tst {};
        if (::stat(path.c_str(), &tst) == 0 && S_ISREG(tst.st_mode)) {
            char * resolved = ::realpath(path.c_str(), nullptr);
            if (resolved) {
                const std::string resolved_path(resolved);
                std::free(resolved);
                return write_wav_pcm16_atomic_target(
                    resolved_path, true, tst.st_mode, pcm, sample_rate, data_bytes, err_out);
            }
        }
        return write_wav_pcm16_direct_no_unlink(path, pcm, sample_rate, data_bytes, err_out);
    }
    return write_wav_pcm16_direct_no_unlink(path, pcm, sample_rate, data_bytes, err_out);
#else
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        if (err_out) *err_out = "failed to open WAV output file";
        return false;
    }

    const bool write_ok = write_wav_pcm16_stream_validated(f, pcm, sample_rate, data_bytes, err_out);
    const bool close_ok = (std::fclose(f) == 0);
    if (!write_ok || !close_ok) {
        if (write_ok && !close_ok && err_out) {
            *err_out = "failed to close WAV output file";
        }
        return false;
    }
    return true;
#endif
}

} // namespace voxcpm2
