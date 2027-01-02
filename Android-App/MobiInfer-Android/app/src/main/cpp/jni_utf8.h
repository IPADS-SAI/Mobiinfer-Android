#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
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

// Strict RFC 3629 UTF-8 validation: rejects overlong encodings, UTF-16
// surrogate codepoints (U+D800..U+DFFF), codepoints above U+10FFFF, stray
// continuation bytes, and truncated trailing multi-byte sequences.
// Accepts valid 1-, 2-, 3-, and 4-byte UTF-8 sequences (including Emoji /
// supplementary planes). Always pair with `new_jstring()` (UTF-16 `NewString`),
// never `NewStringUTF()`, when crossing JNI.
inline bool is_valid_utf8(const char * data, size_t len) noexcept {
    if (len == 0) {
        return true;
    }
    if (data == nullptr) {
        return false;
    }

    size_t i = 0;
    while (i < len) {
        const uint8_t b0 = static_cast<uint8_t>(data[i]);
        if (b0 < 0x80) {
            i += 1;
        } else if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 >= len) {
                return false;
            }
            const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
            if ((b1 & 0xC0) != 0x80) {
                return false;
            }
            i += 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (i + 2 >= len) {
                return false;
            }
            const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(data[i + 2]);
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) {
                return false;
            }
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0F) << 12) |
                                (static_cast<uint32_t>(b1 & 0x3F) << 6) |
                                static_cast<uint32_t>(b2 & 0x3F);
            if (cp < 0x0800 || (cp >= 0xD800 && cp <= 0xDFFF)) {
                return false;
            }
            i += 3;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            if (i + 3 >= len) {
                return false;
            }
            const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(data[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(data[i + 3]);
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) {
                return false;
            }
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07) << 18) |
                                (static_cast<uint32_t>(b1 & 0x3F) << 12) |
                                (static_cast<uint32_t>(b2 & 0x3F) << 6) |
                                static_cast<uint32_t>(b3 & 0x3F);
            if (cp < 0x10000 || cp > 0x10FFFF) {
                return false;
            }
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

inline bool is_valid_utf8(const std::string & s) noexcept {
    return is_valid_utf8(s.data(), s.size());
}

inline bool is_valid_utf8(const char * cstr) noexcept {
    return cstr == nullptr ? true : is_valid_utf8(cstr, std::strlen(cstr));
}

// Returns true iff `data[0..len)` consists of zero or more valid complete UTF-8
// codepoints followed by a strict RFC 3629 valid incomplete 1..3 byte prefix
// that could still become valid once additional token bytes arrive.
// Permanently malformed bytes (overlong leads, surrogate prefixes, >U+10FFFF,
// stray continuations) return false so streaming decoders can flush them
// immediately as U+FFFD instead of stalling indefinitely.
inline bool has_incomplete_utf8_tail(const char * data, size_t len) noexcept {
    if (data == nullptr || len == 0) {
        return false;
    }

    size_t i = 0;
    while (i < len) {
        const uint8_t b0 = static_cast<uint8_t>(data[i]);
        if (b0 < 0x80) {
            i += 1;
        } else if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 == len) {
                return true;
            }
            const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
            if ((b1 & 0xC0) != 0x80) {
                return false;
            }
            i += 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            const size_t rem = len - i;
            if (rem == 1) {
                return true;
            }
            const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
            if ((b1 & 0xC0) != 0x80) {
                return false;
            }
            if (b0 == 0xE0 && b1 < 0xA0) {
                return false; // Overlong 3-byte encoding
            }
            if (b0 == 0xED && b1 >= 0xA0) {
                return false; // UTF-16 surrogate range U+D800..U+DFFF
            }
            if (rem == 2) {
                return true;
            }
            const uint8_t b2 = static_cast<uint8_t>(data[i + 2]);
            if ((b2 & 0xC0) != 0x80) {
                return false;
            }
            i += 3;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            const size_t rem = len - i;
            if (rem == 1) {
                return true;
            }
            const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
            if ((b1 & 0xC0) != 0x80) {
                return false;
            }
            if (b0 == 0xF0 && b1 < 0x90) {
                return false; // Overlong 4-byte encoding
            }
            if (b0 == 0xF4 && b1 > 0x8F) {
                return false; // > U+10FFFF
            }
            if (rem == 2) {
                return true;
            }
            const uint8_t b2 = static_cast<uint8_t>(data[i + 2]);
            if ((b2 & 0xC0) != 0x80) {
                return false;
            }
            if (rem == 3) {
                return true;
            }
            const uint8_t b3 = static_cast<uint8_t>(data[i + 3]);
            if ((b3 & 0xC0) != 0x80) {
                return false;
            }
            i += 4;
        } else {
            return false;
        }
    }
    return false;
}

inline bool has_incomplete_utf8_tail(const std::string & s) noexcept {
    return has_incomplete_utf8_tail(s.data(), s.size());
}

// Moves a trailing incomplete UTF-8 sequence from `s` into the returned string.
// Streaming callers prepend the result to the next chunk so a codepoint split
// across byte-level BPE tokens is emitted once, whole.
inline std::string take_incomplete_utf8_tail(std::string & s) {
    if (!has_incomplete_utf8_tail(s)) {
        return {};
    }
    size_t start = s.size();
    while (start > 0 && s.size() - start < 3 &&
           (static_cast<uint8_t>(s[start - 1]) & 0xC0) == 0x80) {
        --start;
    }
    if (start > 0) {
        --start;
    }
    std::string tail = s.substr(start);
    s.erase(start);
    return tail;
}

// Joins one streamed text chunk with bytes carried from the previous chunk. When
// `more_expected` is true, an incomplete trailing codepoint stays in `carry`.
inline std::string join_utf8_stream_chunk(std::string & carry, const std::string & chunk, bool more_expected) {
    std::string out = carry + chunk;
    carry = more_expected ? take_incomplete_utf8_tail(out) : std::string();
    return out;
}

namespace detail {

// Decodes UTF-8 `data[0..len)` into `out_buf` which MUST have capacity >= `len`.
// Every UTF-8 byte sequence of length k emits <= k UTF-16 code units
// (1->1, 2->1, 3->1, 4->2, invalid byte->1), so `len` code units always suffice.
inline size_t decode_utf8_to_utf16_raw(const char * data, size_t len, uint16_t * out_buf) noexcept {
    if (data == nullptr || len == 0) {
        return 0;
    }
    size_t out_len = 0;
    size_t i = 0;
    while (i < len) {
        const uint8_t b0 = static_cast<uint8_t>(data[i]);
        if (b0 < 0x80) {
            out_buf[out_len++] = static_cast<uint16_t>(b0);
            i += 1;
            continue;
        }

        if (b0 >= 0xC2 && b0 <= 0xDF && i + 1 < len) {
            const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
            if ((b1 & 0xC0) == 0x80) {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1F) << 6) |
                                    static_cast<uint32_t>(b1 & 0x3F);
                out_buf[out_len++] = static_cast<uint16_t>(cp);
                i += 2;
                continue;
            }
        } else if (b0 >= 0xE0 && b0 <= 0xEF && i + 2 < len) {
            const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(data[i + 2]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80) {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0F) << 12) |
                                    (static_cast<uint32_t>(b1 & 0x3F) << 6) |
                                    static_cast<uint32_t>(b2 & 0x3F);
                if (cp >= 0x0800 && (cp < 0xD800 || cp > 0xDFFF)) {
                    out_buf[out_len++] = static_cast<uint16_t>(cp);
                    i += 3;
                    continue;
                }
            }
        } else if (b0 >= 0xF0 && b0 <= 0xF4 && i + 3 < len) {
            const uint8_t b1 = static_cast<uint8_t>(data[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(data[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(data[i + 3]);
            if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80) {
                const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07) << 18) |
                                    (static_cast<uint32_t>(b1 & 0x3F) << 12) |
                                    (static_cast<uint32_t>(b2 & 0x3F) << 6) |
                                    static_cast<uint32_t>(b3 & 0x3F);
                if (cp >= 0x10000 && cp <= 0x10FFFF) {
                    const uint32_t u = cp - 0x10000;
                    out_buf[out_len++] = static_cast<uint16_t>(0xD800 + (u >> 10));
                    out_buf[out_len++] = static_cast<uint16_t>(0xDC00 + (u & 0x3FF));
                    i += 4;
                    continue;
                }
            }
        }

        out_buf[out_len++] = 0xFFFD;
        i += 1;
    }
    return out_len;
}

template <typename Env>
inline auto invoke_new_string(Env * env, const uint16_t * data, size_t len)
    -> decltype(env->NewString(nullptr, 0)) {
#if defined(JNI_VERSION_1_1) || defined(JNIEXPORT)
    using jchar_t = jchar;
    using jsize_t = jsize;
    static_assert(sizeof(jchar_t) == sizeof(uint16_t), "jchar must be 16-bit");
#else
    using jchar_t = uint16_t;
    using jsize_t = int32_t;
#endif
    static const jchar_t kEmpty = 0;
    if (len == 0) {
        return env->NewString(&kEmpty, static_cast<jsize_t>(0));
    }
    constexpr size_t kMaxJsize = 0x7fffffffu;
    const jsize_t jlen = static_cast<jsize_t>(len > kMaxJsize ? kMaxJsize : len);
    return env->NewString(reinterpret_cast<const jchar_t *>(data), jlen);
}

} // namespace detail

// Decodes UTF-8 into UTF-16 code units suitable for JNI `env->NewString()`.
// Unlike `env->NewStringUTF()`, `NewString()` never aborts under Android Debug
// CheckJNI on 4-byte UTF-8 (supplementary planes) or malformed byte sequences;
// any invalid/overlong/surrogate byte sequence is replaced with U+FFFD.
inline std::vector<uint16_t> utf8_to_utf16(const char * data, size_t len) {
    std::vector<uint16_t> out(len);
    const size_t written = detail::decode_utf8_to_utf16_raw(data, len, out.data());
    out.resize(written);
    return out;
}

inline std::vector<uint16_t> utf8_to_utf16(const std::string & s) {
    return utf8_to_utf16(s.data(), s.size());
}

// Constructs a JNI jstring from arbitrary UTF-8 via UTF-16 `env->NewString()`.
// Uses a stack buffer for short strings (<= 128 bytes) to avoid heap traffic on
// the streaming token hot path. Safe for 4-byte UTF-8 (Emoji) and malformed
// byte sequences (sanitized to U+FFFD without triggering CheckJNI SIGABRT).
template <typename Env>
inline auto new_jstring(Env * env, const char * data, size_t len)
    -> decltype(env->NewString(nullptr, 0)) {
    if (env == nullptr) {
        return nullptr;
    }
    if (data == nullptr || len == 0) {
        return detail::invoke_new_string(env, nullptr, 0);
    }
    constexpr size_t kStackCap = 128;
    if (len <= kStackCap) {
        uint16_t stack_buf[kStackCap];
        const size_t u16_len = detail::decode_utf8_to_utf16_raw(data, len, stack_buf);
        return detail::invoke_new_string(env, stack_buf, u16_len);
    }
    const std::vector<uint16_t> u16 = utf8_to_utf16(data, len);
    return detail::invoke_new_string(env, u16.data(), u16.size());
}

template <typename Env>
inline auto new_jstring(Env * env, const std::string & s)
    -> decltype(env->NewString(nullptr, 0)) {
    return new_jstring(env, s.data(), s.size());
}

template <typename Env>
inline auto new_jstring(Env * env, const char * cstr)
    -> decltype(env->NewString(nullptr, 0)) {
    return new_jstring(env, cstr, cstr != nullptr ? std::strlen(cstr) : 0);
}

} // namespace jni_utf8
