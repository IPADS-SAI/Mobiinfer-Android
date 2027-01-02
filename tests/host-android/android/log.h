#pragma once
#include <cstdarg>
#include <cstdio>
enum { ANDROID_LOG_UNKNOWN, ANDROID_LOG_DEFAULT, ANDROID_LOG_VERBOSE, ANDROID_LOG_DEBUG,
       ANDROID_LOG_INFO, ANDROID_LOG_WARN, ANDROID_LOG_ERROR, ANDROID_LOG_FATAL, ANDROID_LOG_SILENT };
inline int __android_log_print(int prio, const char * tag, const char * fmt, ...) {
    if (prio < ANDROID_LOG_WARN) return 0;
    std::fprintf(stderr, "%s: ", tag);
    va_list ap; va_start(ap, fmt);
    const int n = std::vfprintf(stderr, fmt, ap); va_end(ap);
    std::fputc('\n', stderr); return n;
}
inline int __android_log_write(int prio, const char * tag, const char * s) {
    return prio < ANDROID_LOG_WARN ? 0 : std::fprintf(stderr, "%s: %s\n", tag, s);
}
