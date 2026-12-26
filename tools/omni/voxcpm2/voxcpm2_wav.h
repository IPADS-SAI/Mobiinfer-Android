#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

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
    while (offset + 8u <= size) {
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

    std::vector<uint8_t> buf(static_cast<size_t>(file_len));
    const size_t n_read = std::fread(buf.data(), 1u, buf.size(), f);
    std::fclose(f);
    if (n_read != buf.size()) {
        if (err_out) *err_out = "short read while loading WAV file";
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

} // namespace voxcpm2
