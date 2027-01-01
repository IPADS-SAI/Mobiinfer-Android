#pragma once

#include <cstdint>
#include <exception>
#include <string>
#include <type_traits>
#include <utility>

namespace jni_guard {

// RAII wrapper for JNI GetStringUTFChars / ReleaseStringUTFChars.
// Safely handles null env/jstring inputs and OOM (GetStringUTFChars returning
// null) without leaking UTF buffers on early returns or C++ exceptions, and
// without ever calling ReleaseStringUTFChars with a null pointer.
template <typename Env, typename JString>
class BasicScopedJniUtfChars {
public:
    BasicScopedJniUtfChars(Env * env, JString jstr) noexcept
        : env_(env), jstr_(jstr), chars_(nullptr) {
        if (env_ != nullptr && jstr_ != nullptr) {
            chars_ = env_->GetStringUTFChars(jstr_, nullptr);
        }
    }

    ~BasicScopedJniUtfChars() {
        release();
    }

    BasicScopedJniUtfChars(const BasicScopedJniUtfChars &) = delete;
    BasicScopedJniUtfChars & operator=(const BasicScopedJniUtfChars &) = delete;

    explicit operator bool() const noexcept { return chars_ != nullptr; }
    const char * c_str() const noexcept { return chars_; }
    std::string str() const { return chars_ != nullptr ? std::string(chars_) : std::string(); }

    void release() noexcept {
        if (env_ != nullptr && jstr_ != nullptr && chars_ != nullptr) {
            env_->ReleaseStringUTFChars(jstr_, chars_);
            chars_ = nullptr;
        }
    }

private:
    Env *        env_;
    JString      jstr_;
    const char * chars_;
};

// RAII wrapper for JNI local references acquired in loops (e.g. GetObjectArrayElement).
template <typename Env, typename JRef>
class ScopedJniLocalRef {
public:
    ScopedJniLocalRef(Env * env, JRef ref) noexcept : env_(env), ref_(ref) {}

    ~ScopedJniLocalRef() {
        reset();
    }

    ScopedJniLocalRef(const ScopedJniLocalRef &) = delete;
    ScopedJniLocalRef & operator=(const ScopedJniLocalRef &) = delete;

    explicit operator bool() const noexcept { return ref_ != nullptr; }
    JRef get() const noexcept { return ref_; }

    void reset() noexcept {
        if (env_ != nullptr && ref_ != nullptr) {
            env_->DeleteLocalRef(ref_);
            ref_ = nullptr;
        }
    }

private:
    Env * env_;
    JRef  ref_;
};

// RAII wrapper for JNI GetByteArrayElements / ReleaseByteArrayElements.
// Records the array length up front, handles null env/array and OOM safely,
// and guarantees ReleaseByteArrayElements is invoked on early returns or
// exceptions (defaults to JNI_ABORT = 2 for read-only views).
template <typename Env, typename JByteArray, typename JByte>
class BasicScopedJniByteArrayElements {
public:
    static constexpr int32_t kDefaultReleaseMode = 2; // JNI_ABORT

    BasicScopedJniByteArrayElements(Env * env, JByteArray arr, int32_t mode = kDefaultReleaseMode) noexcept
        : env_(env), arr_(arr), data_(nullptr), length_(0), mode_(mode) {
        if (env_ != nullptr && arr_ != nullptr) {
            const int32_t len = static_cast<int32_t>(env_->GetArrayLength(arr_));
            if (len >= 0 && !env_->ExceptionCheck()) {
                length_ = len;
                data_ = env_->GetByteArrayElements(arr_, nullptr);
            }
        }
    }

    ~BasicScopedJniByteArrayElements() {
        release();
    }

    BasicScopedJniByteArrayElements(const BasicScopedJniByteArrayElements &) = delete;
    BasicScopedJniByteArrayElements & operator=(const BasicScopedJniByteArrayElements &) = delete;

    explicit operator bool() const noexcept { return data_ != nullptr; }
    JByte * data() const noexcept { return data_; }
    int32_t length() const noexcept { return length_; }

    bool has_valid_prefix(int32_t requested_size) const noexcept {
        return data_ != nullptr && requested_size >= 0 && requested_size <= length_;
    }

    void release() noexcept {
        if (env_ != nullptr && arr_ != nullptr && data_ != nullptr) {
            env_->ReleaseByteArrayElements(arr_, data_, mode_);
            data_ = nullptr;
        }
    }

private:
    Env *      env_;
    JByteArray arr_;
    JByte *    data_;
    int32_t    length_;
    int32_t    mode_;
};

// RAII wrapper for JNI GetIntArrayElements / ReleaseIntArrayElements.
template <typename Env, typename JIntArray, typename JInt>
class BasicScopedJniIntArrayElements {
public:
    static constexpr int32_t kDefaultReleaseMode = 2; // JNI_ABORT

    BasicScopedJniIntArrayElements(Env * env, JIntArray arr, int32_t mode = kDefaultReleaseMode) noexcept
        : env_(env), arr_(arr), data_(nullptr), length_(0), mode_(mode) {
        if (env_ != nullptr && arr_ != nullptr) {
            const int32_t len = static_cast<int32_t>(env_->GetArrayLength(arr_));
            if (len >= 0 && !env_->ExceptionCheck()) {
                length_ = len;
                data_ = env_->GetIntArrayElements(arr_, nullptr);
            }
        }
    }

    ~BasicScopedJniIntArrayElements() {
        release();
    }

    BasicScopedJniIntArrayElements(const BasicScopedJniIntArrayElements &) = delete;
    BasicScopedJniIntArrayElements & operator=(const BasicScopedJniIntArrayElements &) = delete;

    explicit operator bool() const noexcept { return data_ != nullptr; }
    JInt * data() const noexcept { return data_; }
    int32_t length() const noexcept { return length_; }

    void release() noexcept {
        if (env_ != nullptr && arr_ != nullptr && data_ != nullptr) {
            env_->ReleaseIntArrayElements(arr_, data_, mode_);
            data_ = nullptr;
        }
    }

private:
    Env *     env_;
    JIntArray arr_;
    JInt *    data_;
    int32_t   length_;
    int32_t   mode_;
};

// Safely throws java/lang/RuntimeException if `env` is non-null and no JVM
// exception is already pending. Cleans up the local jclass ref and never throws.
template <typename Env>
inline void safe_throw_runtime_exception(Env * env, const char * message) noexcept {
    if (env == nullptr || env->ExceptionCheck()) {
        return;
    }
    auto cls = env->FindClass("java/lang/RuntimeException");
    if (cls != nullptr) {
        env->ThrowNew(cls, message != nullptr ? message : "Native C++ exception");
        env->DeleteLocalRef(cls);
    }
}

template <typename Env, typename JString>
inline std::string jstring_to_std_string(Env * env, JString jstr) {
    if (env == nullptr || jstr == nullptr) {
        return {};
    }
    BasicScopedJniUtfChars<Env, JString> scoped(env, jstr);
    if (!scoped) {
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
        }
        return {};
    }
    return scoped.str();
}

// Validates that `requested_size` is within [min_size, array_length].
inline bool is_valid_jni_slice(int32_t array_length, int32_t requested_size, int32_t min_size = 0) noexcept {
    return array_length >= 0 && requested_size >= min_size && requested_size <= array_length;
}

// Validates array lengths for restoreHistory(roles, texts, imageCounts, images).
inline bool validate_restore_history_lengths(
        int32_t roles_len,
        int32_t texts_len,
        bool has_image_counts,
        int32_t image_counts_len) noexcept {
    if (roles_len < 0 || texts_len < roles_len) {
        return false;
    }
    if (has_image_counts && image_counts_len < roles_len) {
        return false;
    }
    return true;
}

// Top-level JNI exception containment helpers.
// Any C++ exception is caught before leaving the JNI frame (avoiding
// std::terminate). `on_err(const char *)` receives the diagnostic message and
// is itself wrapped in catch (...).
template <typename Fn, typename Fallback, typename OnErr>
inline auto jni_catch_all(Fn && fn, Fallback && fallback, OnErr && on_err) noexcept
    -> std::decay_t<decltype(fn())> {
    using Ret = std::decay_t<decltype(fn())>;
    try {
        return fn();
    } catch (const std::exception & e) {
        try {
            const char * msg = e.what();
            on_err(msg != nullptr ? msg : "std::exception");
        } catch (...) {
        }
        return static_cast<Ret>(std::forward<Fallback>(fallback));
    } catch (...) {
        try {
            on_err("unknown C++ exception");
        } catch (...) {
        }
        return static_cast<Ret>(std::forward<Fallback>(fallback));
    }
}

template <typename Fn, typename FallbackFn, typename OnErr>
inline auto jni_catch_all_with_fallback(Fn && fn, FallbackFn && fallback_fn, OnErr && on_err) noexcept
    -> std::decay_t<decltype(fn())> {
    using Ret = std::decay_t<decltype(fn())>;
    try {
        return fn();
    } catch (const std::exception & e) {
        try {
            const char * msg = e.what();
            on_err(msg != nullptr ? msg : "std::exception");
        } catch (...) {
        }
    } catch (...) {
        try {
            on_err("unknown C++ exception");
        } catch (...) {
        }
    }
    try {
        return fallback_fn();
    } catch (...) {
        return Ret{};
    }
}

template <typename Fn, typename OnErr>
inline void jni_catch_all_void(Fn && fn, OnErr && on_err) noexcept {
    try {
        fn();
    } catch (const std::exception & e) {
        try {
            const char * msg = e.what();
            on_err(msg != nullptr ? msg : "std::exception");
        } catch (...) {
        }
    } catch (...) {
        try {
            on_err("unknown C++ exception");
        } catch (...) {
        }
    }
}

template <typename Env, typename Fn, typename Fallback, typename OnErr>
inline auto jni_catch_all_or_throw(Env * env, Fn && fn, Fallback && fallback, OnErr && on_err) noexcept
    -> std::decay_t<decltype(fn())> {
    return jni_catch_all(
        std::forward<Fn>(fn),
        std::forward<Fallback>(fallback),
        [&](const char * msg) {
            on_err(msg);
            safe_throw_runtime_exception(env, msg);
        });
}

template <typename Env, typename Fn, typename OnErr>
inline void jni_catch_all_void_or_throw(Env * env, Fn && fn, OnErr && on_err) noexcept {
    jni_catch_all_void(std::forward<Fn>(fn), [&](const char * msg) {
        on_err(msg);
        safe_throw_runtime_exception(env, msg);
    });
}

#if defined(JNI_VERSION_1_1) || defined(JNIEXPORT)
using ScopedJniUtfChars         = BasicScopedJniUtfChars<JNIEnv, jstring>;
using ScopedJniByteArrayElements = BasicScopedJniByteArrayElements<JNIEnv, jbyteArray, jbyte>;
using ScopedJniIntArrayElements  = BasicScopedJniIntArrayElements<JNIEnv, jintArray, jint>;

// RAII wrapper for JNI GetFloatArrayElements / ReleaseFloatArrayElements.
class ScopedJniFloatArrayElements {
public:
    explicit ScopedJniFloatArrayElements(JNIEnv * env, jfloatArray arr, jint mode = JNI_ABORT) noexcept
        : env_(env), arr_(arr), data_(nullptr), length_(0), mode_(mode) {
        if (env_ != nullptr && arr_ != nullptr) {
            const jsize len = env_->GetArrayLength(arr_);
            if (len >= 0 && !env_->ExceptionCheck()) {
                length_ = static_cast<int32_t>(len);
                if (length_ > 0) {
                    data_ = env_->GetFloatArrayElements(arr_, nullptr);
                }
            }
        }
    }

    ~ScopedJniFloatArrayElements() {
        release();
    }

    ScopedJniFloatArrayElements(const ScopedJniFloatArrayElements &) = delete;
    ScopedJniFloatArrayElements & operator=(const ScopedJniFloatArrayElements &) = delete;

    explicit operator bool() const noexcept { return data_ != nullptr && length_ > 0; }
    const jfloat * data() const noexcept { return data_; }
    int32_t length() const noexcept { return length_; }

    void release() noexcept {
        if (env_ != nullptr && arr_ != nullptr && data_ != nullptr) {
            env_->ReleaseFloatArrayElements(arr_, data_, mode_);
            data_ = nullptr;
        }
    }

private:
    JNIEnv *    env_;
    jfloatArray arr_;
    jfloat *    data_;
    int32_t     length_;
    jint        mode_;
};
#endif

} // namespace jni_guard
