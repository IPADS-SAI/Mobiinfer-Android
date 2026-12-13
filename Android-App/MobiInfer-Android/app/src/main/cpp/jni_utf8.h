#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace jni_utf8 {

// Truncates `s` in-place to at most `max_bytes` bytes without splitting any
// valid multi-byte UTF-8 codepoint. Never turns a valid non-empty UTF-8 string
// into an empty string when `max_bytes >= 4`.
inline void truncate_utf8(std::string & s, size_t max_bytes) {
    if (s.size() <= max_bytes) {
        return;
    }

    size_t i = 0;
    while (i < s.size()) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        size_t len = 1;
        if (b0 < 0x80) {
            len = 1;
        } else if (b0 >= 0xC2 && b0 <= 0xDF) {
            len = 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            len = 3;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            len = 4;
        } else {
            len = 1;
        }

        if (len > 1) {
            bool valid_seq = (i + len <= s.size());
            for (size_t k = 1; valid_seq && k < len; ++k) {
                if ((static_cast<uint8_t>(s[i + k]) & 0xC0) != 0x80) {
                    valid_seq = false;
                }
            }
            if (!valid_seq) {
                len = 1;
            }
        }

        if (i + len > max_bytes) {
            break;
        }
        i += len;
    }

    s.resize(i);
}

// Decodes UTF-8 into UTF-16 code units suitable for JNI `env->NewString()`.
// Unlike `env->NewStringUTF()`, `NewString()` never aborts under Android Debug
// CheckJNI on 4-byte UTF-8 (supplementary planes) or malformed byte sequences;
// any invalid/overlong/surrogate byte sequence is replaced with U+FFFD.
inline std::vector<uint16_t> utf8_to_utf16(const std::string & s) {
    std::vector<uint16_t> out;
    out.reserve(s.size());

    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            out.push_back(static_cast<uint16_t>(b0));
            i += 1;
            continue;
        }

        if (b0 >= 0xC2 && b0 <= 0xDF && i + 1 < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            if ((b1 & 0xC0) == 0x80) {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1F) << 6) |
                                    static_cast<uint32_t>(b1 & 0x3F);
                out.push_back(static_cast<uint16_t>(cp));
                i += 2;
                continue;
            }
        } else if (b0 >= 0xE0 && b0 <= 0xEF && i + 2 < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0F) << 12) |
                                    (static_cast<uint32_t>(b1 & 0x3F) << 6) |
                                    static_cast<uint32_t>(b2 & 0x3F);
                if (cp >= 0x0800 && (cp < 0xD800 || cp > 0xDFFF)) {
                    out.push_back(static_cast<uint16_t>(cp));
                    i += 3;
                    continue;
                }
            }
        } else if (b0 >= 0xF0 && b0 <= 0xF4 && i + 3 < n) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07) << 18) |
                                    (static_cast<uint32_t>(b1 & 0x3F) << 12) |
                                    (static_cast<uint32_t>(b2 & 0x3F) << 6) |
                                    static_cast<uint32_t>(b3 & 0x3F);
                if (cp >= 0x10000 && cp <= 0x10FFFF) {
                    const uint32_t u = cp - 0x10000;
                    out.push_back(static_cast<uint16_t>(0xD800 + (u >> 10)));
                    out.push_back(static_cast<uint16_t>(0xDC00 + (u & 0x3FF)));
                    i += 4;
                    continue;
                }
            }
        }

        out.push_back(0xFFFD);
        i += 1;
    }

    return out;
}

} // namespace jni_utf8
