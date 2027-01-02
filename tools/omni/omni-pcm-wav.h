#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

// Serializes 16 kHz mono float PCM as the canonical 44-byte-header PCM16 WAV
// image that the audio encoder decodes (audition_audio_preprocess). The bytes
// are identical to what the Android JNI layer used to write to a temporary
// file: same header, host byte order, clamp to [-1, 1] and truncating
// conversion with a 32767 scale.
inline bool omni_pcm16k_to_wav(const float * samples, int32_t count, std::vector<uint8_t> & out) {
    if (samples == nullptr || count <= 0 ||
            count > (std::numeric_limits<int32_t>::max() - 36) / 2) {
        return false;
    }

    constexpr int32_t kSampleRate    = 16000;
    constexpr int16_t kNumChannels   = 1;
    constexpr int16_t kBitsPerSample = 16;
    constexpr int16_t kAudioFormat   = 1;
    constexpr int32_t kFmtSize       = 16;
    constexpr size_t  kHeaderSize    = 44;
    const int32_t data_size   = count * kNumChannels * (kBitsPerSample / 8);
    const int32_t chunk_size  = 36 + data_size;
    const int32_t byte_rate   = kSampleRate * kNumChannels * (kBitsPerSample / 8);
    const int16_t block_align = kNumChannels * (kBitsPerSample / 8);

    out.resize(kHeaderSize + static_cast<size_t>(data_size));
    uint8_t * p = out.data();
    const auto put = [&p](const void * src, size_t n) {
        std::memcpy(p, src, n);
        p += n;
    };
    put("RIFF", 4);
    put(&chunk_size, 4);
    put("WAVE", 4);
    put("fmt ", 4);
    put(&kFmtSize, 4);
    put(&kAudioFormat, 2);
    put(&kNumChannels, 2);
    put(&kSampleRate, 4);
    put(&byte_rate, 4);
    put(&block_align, 2);
    put(&kBitsPerSample, 2);
    put("data", 4);
    put(&data_size, 4);

    for (int32_t i = 0; i < count; ++i) {
        const float clamped = std::max(-1.0f, std::min(1.0f, samples[i]));
        const int16_t s = static_cast<int16_t>(clamped * 32767.0f);
        put(&s, sizeof(s));
    }
    return true;
}
