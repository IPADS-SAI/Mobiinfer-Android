#include "jni_utf8.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static bool is_valid_utf8_strict(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            i += 1;
        } else if (b0 >= 0xC2 && b0 <= 0xDF) {
            if (i + 1 >= s.size()) return false;
            if ((static_cast<uint8_t>(s[i + 1]) & 0xC0) != 0x80) return false;
            i += 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            if (i + 2 >= s.size()) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) return false;
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0F) << 12) |
                                (static_cast<uint32_t>(b1 & 0x3F) << 6) |
                                static_cast<uint32_t>(b2 & 0x3F);
            if (cp < 0x0800 || (cp >= 0xD800 && cp <= 0xDFFF)) return false;
            i += 3;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            if (i + 3 >= s.size()) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
            if ((b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80) return false;
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07) << 18) |
                                (static_cast<uint32_t>(b1 & 0x3F) << 12) |
                                (static_cast<uint32_t>(b2 & 0x3F) << 6) |
                                static_cast<uint32_t>(b3 & 0x3F);
            if (cp < 0x10000 || cp > 0x10FFFF) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

static void test_ascii_and_short_strings() {
    std::string empty;
    jni_utf8::truncate_utf8(empty, 256);
    assert(empty.empty());

    std::string short_zh = "\xE6\xA8\xA1\xE5\x9E\x8B"; // "模型" (6 bytes)
    jni_utf8::truncate_utf8(short_zh, 256);
    assert(short_zh == "\xE6\xA8\xA1\xE5\x9E\x8B");

    std::string long_ascii(300, 'a');
    jni_utf8::truncate_utf8(long_ascii, 256);
    assert(long_ascii.size() == 256);
    assert(is_valid_utf8_strict(long_ascii));
}

static void test_multibyte_boundaries_at_256() {
    // 2-byte UTF-8: U+00E9 ('é') = C3 A9
    {
        std::string s = std::string(255, 'a') + "\xC3\xA9" + "tail";
        jni_utf8::truncate_utf8(s, 256);
        assert(s.size() == 255);
        assert(is_valid_utf8_strict(s));
    }
    {
        std::string s = std::string(254, 'a') + "\xC3\xA9" + "tail";
        jni_utf8::truncate_utf8(s, 256);
        assert(s.size() == 256);
        assert(is_valid_utf8_strict(s));
    }

    // 3-byte UTF-8 (Chinese): U+4E2D ('中') = E4 B8 AD
    for (size_t prefix : {253u, 254u, 255u}) {
        std::string s = std::string(prefix, 'x') + "\xE4\xB8\xAD" + "end";
        jni_utf8::truncate_utf8(s, 256);
        assert(s.size() <= 256);
        assert(!s.empty());
        assert(is_valid_utf8_strict(s));
        if (prefix == 253) {
            assert(s.size() == 256);
        } else {
            assert(s.size() == prefix);
        }
    }

    // Pure Chinese string (100 * 3 = 300 bytes) -> 85 chars = 255 bytes
    {
        std::string s;
        for (int i = 0; i < 100; ++i) {
            s += "\xE4\xB8\xAD";
        }
        jni_utf8::truncate_utf8(s, 256);
        assert(s.size() == 255);
        assert(is_valid_utf8_strict(s));
    }

    // 4-byte UTF-8 (Emoji): U+1F600 = F0 9F 98 80
    for (size_t prefix : {252u, 253u, 254u, 255u}) {
        std::string s = std::string(prefix, 'z') + "\xF0\x9F\x98\x80" + "!";
        jni_utf8::truncate_utf8(s, 256);
        assert(s.size() <= 256);
        assert(!s.empty());
        assert(is_valid_utf8_strict(s));
        if (prefix == 252) {
            assert(s.size() == 256);
        } else {
            assert(s.size() == prefix);
        }
    }

    // Single valid 4-byte char with max_bytes == 4 must never become empty
    {
        std::string s = "\xF0\x9F\x98\x80" "extra";
        jni_utf8::truncate_utf8(s, 4);
        assert(s == "\xF0\x9F\x98\x80");
        assert(is_valid_utf8_strict(s));
    }
}

static void test_utf8_to_utf16_sanitization() {
    // ASCII + 2-byte + 3-byte + 4-byte surrogate pair
    const std::string valid = "A\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80";
    const auto u16 = jni_utf8::utf8_to_utf16(valid);
    assert(u16.size() == 5);
    assert(u16[0] == 0x0041);
    assert(u16[1] == 0x00E9);
    assert(u16[2] == 0x4E2D);
    assert(u16[3] == 0xD83D);
    assert(u16[4] == 0xDE00);

    // Malformed / truncated / overlong / surrogate bytes become U+FFFD without dropping valid neighbors
    const std::string bad = "ok" + std::string("\xE4\xB8", 2) + "!" + std::string("\xC0\xAF", 2) +
                            std::string("\xED\xA0\x80", 3) + "Z";
    const auto sanitized = jni_utf8::utf8_to_utf16(bad);
    assert(!sanitized.empty());
    assert(sanitized.front() == 'o');
    assert(sanitized.back() == 'Z');
    bool saw_replacement = false;
    for (uint16_t ch : sanitized) {
        if (ch == 0xFFFD) saw_replacement = true;
    }
    assert(saw_replacement);
}

int main() {
    test_ascii_and_short_strings();
    test_multibyte_boundaries_at_256();
    test_utf8_to_utf16_sanitization();
    std::printf("PASS: test-jni-utf8\n");
    return 0;
}
