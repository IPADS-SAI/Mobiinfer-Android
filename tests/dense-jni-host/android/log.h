#pragma once

// Host adapter for the Android logging calls in the production dense sources.
#define ANDROID_LOG_UNKNOWN 0
#define ANDROID_LOG_DEFAULT 1
#define ANDROID_LOG_VERBOSE 2
#define ANDROID_LOG_DEBUG 3
#define ANDROID_LOG_INFO 4
#define ANDROID_LOG_WARN 5
#define ANDROID_LOG_ERROR 6
#define ANDROID_LOG_FATAL 7
#define ANDROID_LOG_SILENT 8

#include <cstdarg>
#include <cstdio>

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

inline int __android_log_write(int priority, const char * tag, const char * message) {
    return __android_log_print(priority, tag, "%s", message);
}
