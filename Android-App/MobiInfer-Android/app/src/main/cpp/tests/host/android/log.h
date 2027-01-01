#pragma once

// Host stand-in for the NDK logging header, for host tests that compile
// Android JNI sources. Warnings and errors go to stderr; the rest is dropped.

#include <cstdarg>
#include <cstdio>

enum {
    ANDROID_LOG_UNKNOWN = 0,
    ANDROID_LOG_DEFAULT,
    ANDROID_LOG_VERBOSE,
    ANDROID_LOG_DEBUG,
    ANDROID_LOG_INFO,
    ANDROID_LOG_WARN,
    ANDROID_LOG_ERROR,
    ANDROID_LOG_FATAL,
    ANDROID_LOG_SILENT,
};

inline int __android_log_print(int prio, const char * tag, const char * fmt, ...) {
    if (prio < ANDROID_LOG_WARN) {
        return 0;
    }
    std::fprintf(stderr, "%s: ", tag);
    va_list args;
    va_start(args, fmt);
    const int n = std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fputc('\n', stderr);
    return n;
}

inline int __android_log_write(int prio, const char * tag, const char * text) {
    return prio < ANDROID_LOG_WARN ? 0 : std::fprintf(stderr, "%s: %s\n", tag, text);
}
