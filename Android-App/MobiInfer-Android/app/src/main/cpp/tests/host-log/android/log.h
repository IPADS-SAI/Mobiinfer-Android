#pragma once

// Host adapter for the Android logging calls in the production dense sources.
#include <cstdarg>
#include <cstdio>

enum {
    ANDROID_LOG_UNKNOWN, ANDROID_LOG_DEFAULT, ANDROID_LOG_VERBOSE,
    ANDROID_LOG_DEBUG, ANDROID_LOG_INFO, ANDROID_LOG_WARN, ANDROID_LOG_ERROR,
    ANDROID_LOG_FATAL, ANDROID_LOG_SILENT,
};

inline int __android_log_print(int priority, const char *, const char * format, ...) {
    if (priority < ANDROID_LOG_WARN) {
        return 0;
    }
    va_list args;
    va_start(args, format);
    const int result = std::vfprintf(stderr, format, args);
    va_end(args);
    std::fputc('\n', stderr);
    return result;
}

inline int __android_log_write(int priority, const char * tag, const char * text) {
    return __android_log_print(priority, tag, "%s", text);
}
