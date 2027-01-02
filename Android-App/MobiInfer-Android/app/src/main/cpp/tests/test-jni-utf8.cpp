// Keep the checks active in Release / RelWithDebInfo test builds.
#undef NDEBUG

#include "jni_utf8.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

struct FakeJString {
    std::vector<uint16_t> utf16;
};

struct FakeJniEnv {
    int new_string_calls = 0;
    bool return_null_on_oom = false;
    std::vector<FakeJString> allocated;

    FakeJString * NewString(const uint16_t * chars, int32_t len) {
        ++new_string_calls;
        if (return_null_on_oom) {
            return nullptr;
        }
        assert(chars != nullptr);
        assert(len >= 0);
        FakeJString s;
        s.utf16.assign(chars, chars + len);
        allocated.push_back(std::move(s));
        return &allocated.back();
    }
};

} // namespace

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
    assert(jni_utf8::is_valid_utf8(long_ascii));
}

static void test_multibyte_boundaries_at_256() {
    // 2-byte UTF-8: U+00E9 ('é') = C3 A9
    {
        std::string s = std::string(255, 'a') + "\xC3\xA9" + "tail";
        jni_utf8::truncate_utf8(s, 256);
        assert(s.size() == 255);
        assert(jni_utf8::is_valid_utf8(s));
    }
    {
        std::string s = std::string(254, 'a') + "\xC3\xA9" + "tail";
        jni_utf8::truncate_utf8(s, 256);
        assert(s.size() == 256);
        assert(jni_utf8::is_valid_utf8(s));
    }

    // 3-byte UTF-8 (Chinese): U+4E2D ('中') = E4 B8 AD
    for (size_t prefix : {253u, 254u, 255u}) {
        std::string s = std::string(prefix, 'x') + "\xE4\xB8\xAD" + "end";
        jni_utf8::truncate_utf8(s, 256);
        assert(s.size() <= 256);
        assert(!s.empty());
        assert(jni_utf8::is_valid_utf8(s));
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
        assert(jni_utf8::is_valid_utf8(s));
    }

    // 4-byte UTF-8 (Emoji): U+1F600 = F0 9F 98 80
    for (size_t prefix : {252u, 253u, 254u, 255u}) {
        std::string s = std::string(prefix, 'z') + "\xF0\x9F\x98\x80" + "!";
        jni_utf8::truncate_utf8(s, 256);
        assert(s.size() <= 256);
        assert(!s.empty());
        assert(jni_utf8::is_valid_utf8(s));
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
        assert(jni_utf8::is_valid_utf8(s));
    }
}

static void test_strict_utf8_validation_and_tail() {
    // Valid 1, 2, 3, 4-byte sequences including U+1F600, CJK Ext-B U+20000, U+10FFFF
    assert(jni_utf8::is_valid_utf8(""));
    assert(jni_utf8::is_valid_utf8(static_cast<const char *>(nullptr)));
    assert(jni_utf8::is_valid_utf8("hello"));
    assert(jni_utf8::is_valid_utf8("A\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80"));
    assert(jni_utf8::is_valid_utf8("\xF0\xA0\x80\x80")); // U+20000 (CJK Ext B)
    assert(jni_utf8::is_valid_utf8("\xF4\x8F\xBF\xBF")); // U+10FFFF (max valid Unicode)

    // Overlong encodings must be rejected (old llama_jni is_valid_utf8 accepted them!)
    assert(!jni_utf8::is_valid_utf8(std::string("\xC0\xAF", 2)));          // overlong '/'
    assert(!jni_utf8::is_valid_utf8(std::string("\xC1\xBF", 2)));          // overlong 2-byte
    assert(!jni_utf8::is_valid_utf8(std::string("\xE0\x80\xAF", 3)));      // overlong 3-byte
    assert(!jni_utf8::is_valid_utf8(std::string("\xF0\x80\x80\xAF", 4)));  // overlong 4-byte

    // UTF-16 surrogates (U+D800..U+DFFF) must be rejected
    assert(!jni_utf8::is_valid_utf8(std::string("\xED\xA0\x80", 3)));      // U+D800
    assert(!jni_utf8::is_valid_utf8(std::string("\xED\xBF\xBF", 3)));      // U+DFFF

    // Codepoints > U+10FFFF and invalid lead/continuation bytes must be rejected
    assert(!jni_utf8::is_valid_utf8(std::string("\xF4\x90\x80\x80", 4)));  // U+110000
    assert(!jni_utf8::is_valid_utf8(std::string("\xF5\x80\x80\x80", 4)));
    assert(!jni_utf8::is_valid_utf8(std::string("\x80", 1)));
    assert(!jni_utf8::is_valid_utf8(std::string("\xFF", 1)));

    // Incomplete tail detection for streaming BPE pieces
    assert(!jni_utf8::has_incomplete_utf8_tail(""));
    assert(!jni_utf8::has_incomplete_utf8_tail("abc"));
    assert(jni_utf8::has_incomplete_utf8_tail(std::string("\xC2", 1)));
    assert(jni_utf8::has_incomplete_utf8_tail(std::string("hi\xE4\xB8", 4)));
    assert(jni_utf8::has_incomplete_utf8_tail(std::string("\xF0", 1)));
    assert(jni_utf8::has_incomplete_utf8_tail(std::string("\xF0\x9F", 2)));
    assert(jni_utf8::has_incomplete_utf8_tail(std::string("\xF0\x9F\x98", 3)));
    assert(jni_utf8::has_incomplete_utf8_tail(std::string("\xF4\x8F\xBF", 3)));

    // Permanently malformed prefixes must NOT stall streaming
    assert(!jni_utf8::has_incomplete_utf8_tail(std::string("\xC0", 1)));
    assert(!jni_utf8::has_incomplete_utf8_tail(std::string("\xE0\x80", 2)));
    assert(!jni_utf8::has_incomplete_utf8_tail(std::string("\xED\xA0", 2)));
    assert(!jni_utf8::has_incomplete_utf8_tail(std::string("\xF0\x80", 2)));
    assert(!jni_utf8::has_incomplete_utf8_tail(std::string("\xF4\x90", 2)));
    assert(!jni_utf8::has_incomplete_utf8_tail(std::string("\x80", 1)));
}

static void test_utf8_to_utf16_and_new_jstring() {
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
                            std::string("\xED\xA0\x80", 3) + std::string("\xF4\x90\x80\x80", 4) + "Z";
    const auto sanitized = jni_utf8::utf8_to_utf16(bad);
    assert(!sanitized.empty());
    assert(sanitized.front() == 'o');
    assert(sanitized.back() == 'Z');
    bool saw_replacement = false;
    for (uint16_t ch : sanitized) {
        if (ch == 0xFFFD) saw_replacement = true;
    }
    assert(saw_replacement);

    // new_jstring: null env -> nullptr
    assert(jni_utf8::new_jstring(static_cast<FakeJniEnv *>(nullptr), valid) == nullptr);

    FakeJniEnv env;
    env.allocated.reserve(32);

    // Short stack-buffer fast path (<= 128 bytes) with 4-byte Emoji
    FakeJString * js_short = jni_utf8::new_jstring(&env, valid);
    assert(js_short != nullptr);
    assert(js_short->utf16 == u16);

    // Empty and null C-string produce valid 0-length jstring without null data ptr
    FakeJString * js_empty = jni_utf8::new_jstring(&env, "");
    assert(js_empty != nullptr && js_empty->utf16.empty());
    FakeJString * js_null = jni_utf8::new_jstring(&env, static_cast<const char *>(nullptr));
    assert(js_null != nullptr && js_null->utf16.empty());

    // Long heap path (> 128 bytes) mixing ASCII, 4-byte emoji, and overlong/invalid bytes
    std::string long_str(140, 'x');
    long_str += "\xF0\x9F\x98\x80";      // 😀 -> 0xD83D, 0xDE00
    long_str += std::string("\xC0\xAF", 2); // overlong -> 0xFFFD, 0xFFFD
    long_str += "end";
    FakeJString * js_long = jni_utf8::new_jstring(&env, long_str);
    assert(js_long != nullptr);
    assert(js_long->utf16.size() == 140 + 2 + 2 + 3);
    assert(js_long->utf16[140] == 0xD83D);
    assert(js_long->utf16[141] == 0xDE00);
    assert(js_long->utf16[142] == 0xFFFD);
    assert(js_long->utf16[143] == 0xFFFD);
    assert(js_long->utf16.back() == 'd');

    // Simulated streaming decoder for split 4-byte Emoji + malformed token
    const std::vector<std::string> pieces = {
        "Hi ",
        std::string("\xF0\x9F", 2),       // first half of 😀
        std::string("\x98\x80", 2),       // second half of 😀
        std::string("\xC0\xAF", 2),       // overlong invalid sequence (must flush, not stall)
        "!"
    };
    std::string cache;
    std::vector<uint16_t> emitted;
    for (const auto & piece : pieces) {
        cache += piece;
        if (jni_utf8::is_valid_utf8(cache) || !jni_utf8::has_incomplete_utf8_tail(cache)) {
            FakeJString * out = jni_utf8::new_jstring(&env, cache);
            assert(out != nullptr);
            emitted.insert(emitted.end(), out->utf16.begin(), out->utf16.end());
            cache.clear();
        }
    }
    assert(cache.empty());
    // Expected UTF-16: 'H','i',' ', 0xD83D, 0xDE00, 0xFFFD, 0xFFFD, '!'
    const std::vector<uint16_t> expected = {'H', 'i', ' ', 0xD83D, 0xDE00, 0xFFFD, 0xFFFD, '!'};
    assert(emitted == expected);
}

// MiniCPM-o duplex frames carry raw byte-level BPE pieces: a codepoint can be
// split across two 1 Hz frames. The poll must carry the prefix forward and its
// JSON dump must not throw on what remains malformed.
static void test_stream_chunk_carry_and_poll_json() {
    const std::string emoji = "\xF0\x9F\x98\x8A"; // U+1F60A
    const std::string frame1 = "\xE4\xBD\xA0\xE5\xA5\xBD" + emoji.substr(0, 2);
    const std::string frame2 = emoji.substr(2) + "!";
    const auto poll_json = [](const std::string & text) {
        // Same dump mode as nativeDuplexPollResult / nativeDecodeUnit.
        return nlohmann::json({{"text", text}}).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    };

    bool strict_threw = false;
    try {
        (void) nlohmann::json({{"text", frame1}}).dump();
    } catch (const nlohmann::json::type_error &) {
        strict_threw = true;
    }
    assert(strict_threw); // dev's strict dump dropped the whole frame

    std::string carry;
    const std::string out1 = jni_utf8::join_utf8_stream_chunk(carry, frame1, /*more_expected=*/true);
    const std::string out2 = jni_utf8::join_utf8_stream_chunk(carry, frame2, /*more_expected=*/true);
    assert(out1 == "\xE4\xBD\xA0\xE5\xA5\xBD");
    assert(out2 == emoji + "!");
    assert(carry.empty());
    assert(nlohmann::json::parse(poll_json(out1))["text"] == out1);
    assert(nlohmann::json::parse(poll_json(out2))["text"] == out2);

    for (size_t cut = 1; cut < 4; ++cut) {
        std::string s = "a" + emoji.substr(0, cut);
        assert(jni_utf8::take_incomplete_utf8_tail(s) == emoji.substr(0, cut));
        assert(s == "a");
    }
    std::string cjk = "\xE5\xA5";
    assert(jni_utf8::take_incomplete_utf8_tail(cjk) == "\xE5\xA5" && cjk.empty());
    std::string whole = "ok" + emoji;
    assert(jni_utf8::take_incomplete_utf8_tail(whole).empty() && whole == "ok" + emoji);
    std::string stray = "a\x80";
    assert(jni_utf8::take_incomplete_utf8_tail(stray).empty() && stray == "a\x80");

    // A final (listen / failed) frame flushes the carry; replace keeps the frame.
    carry = emoji.substr(0, 2);
    const std::string final_text = jni_utf8::join_utf8_stream_chunk(carry, "x", /*more_expected=*/false);
    assert(carry.empty() && final_text == emoji.substr(0, 2) + "x");
    const auto parsed = nlohmann::json::parse(poll_json(final_text))["text"].get<std::string>();
    assert(parsed.size() >= 1 && parsed.back() == 'x');
}

int main() {
    test_ascii_and_short_strings();
    test_multibyte_boundaries_at_256();
    test_strict_utf8_validation_and_tail();
    test_utf8_to_utf16_and_new_jstring();
    test_stream_chunk_carry_and_poll_json();
    std::printf("PASS: test-jni-utf8\n");
    return 0;
}
