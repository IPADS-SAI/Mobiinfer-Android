#include "jni_guard.h"
#include "c_abi_guard.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct FakeString {
    std::string text;
};

struct FakeByteArray {
    std::vector<int8_t> elems;
};

struct FakeIntArray {
    std::vector<int32_t> elems;
};

struct FakeClass {
    std::string name;
};

struct FakeEnv {
    bool pending_exception = false;
    bool fail_find_class = false;
    bool fail_get_utf = false;
    bool fail_get_bytes = false;
    bool fail_get_ints = false;

    int utf_acquires = 0;
    int utf_releases = 0;
    int byte_acquires = 0;
    int byte_releases = 0;
    int int_acquires = 0;
    int int_releases = 0;
    int local_ref_deletes = 0;
    int throw_count = 0;
    std::string last_throw_class;
    std::string last_throw_msg;

    FakeClass runtime_cls{"java/lang/RuntimeException"};

    const char * GetStringUTFChars(FakeString * s, void *) {
        if (!s || fail_get_utf) {
            if (fail_get_utf) pending_exception = true;
            return nullptr;
        }
        ++utf_acquires;
        return s->text.c_str();
    }

    void ReleaseStringUTFChars(FakeString * s, const char * chars) {
        assert(s != nullptr && chars != nullptr);
        ++utf_releases;
    }

    int32_t GetArrayLength(FakeByteArray * a) {
        assert(a != nullptr);
        return static_cast<int32_t>(a->elems.size());
    }

    int32_t GetArrayLength(FakeIntArray * a) {
        assert(a != nullptr);
        return static_cast<int32_t>(a->elems.size());
    }

    int8_t * GetByteArrayElements(FakeByteArray * a, void *) {
        if (!a || fail_get_bytes) {
            if (fail_get_bytes) pending_exception = true;
            return nullptr;
        }
        ++byte_acquires;
        return a->elems.data();
    }

    void ReleaseByteArrayElements(FakeByteArray * a, int8_t * elems, int32_t mode) {
        assert(a != nullptr && elems != nullptr);
        assert(mode == 2); // JNI_ABORT
        ++byte_releases;
    }

    int32_t * GetIntArrayElements(FakeIntArray * a, void *) {
        if (!a || fail_get_ints) {
            if (fail_get_ints) pending_exception = true;
            return nullptr;
        }
        ++int_acquires;
        return a->elems.data();
    }

    void ReleaseIntArrayElements(FakeIntArray * a, int32_t * elems, int32_t mode) {
        assert(a != nullptr && elems != nullptr);
        assert(mode == 2); // JNI_ABORT
        ++int_releases;
    }

    bool ExceptionCheck() const { return pending_exception; }
    void ExceptionClear() { pending_exception = false; }

    FakeClass * FindClass(const char * name) {
        if (fail_find_class) {
            return nullptr;
        }
        runtime_cls.name = name ? name : "";
        return &runtime_cls;
    }

    int ThrowNew(FakeClass * cls, const char * msg) {
        assert(cls != nullptr);
        ++throw_count;
        last_throw_class = cls->name;
        last_throw_msg = msg ? msg : "";
        pending_exception = true;
        return 0;
    }

    void DeleteLocalRef(void * ref) {
        assert(ref != nullptr);
        ++local_ref_deletes;
    }
};

extern "C" int c_abi_trampoline_throw_std(int mode, std::string * err_out) noexcept {
    return c_abi_guard::c_abi_catch_all(
        [&]() -> int {
            if (mode == 1) throw std::runtime_error("boom std");
            if (mode == 2) throw std::bad_alloc();
            if (mode == 3) throw 42;
            return 7;
        },
        -1,
        [&](const char * msg) {
            if (err_out) *err_out = msg ? msg : "";
            if (mode == 3) {
                // Throwing inside the error callback itself must still be contained!
                throw std::runtime_error("secondary error");
            }
        });
}

extern "C" void c_abi_trampoline_void(int mode, int * observed) noexcept {
    c_abi_guard::c_abi_catch_all_void(
        [&]() {
            if (mode == 1) throw std::runtime_error("void boom");
            if (mode == 2) throw 99;
            if (observed) *observed = 1;
        },
        [&](const char *) {
            if (observed) *observed = -1;
        });
}

} // namespace

static void test_c_abi_exception_containment() {
    std::string err;
    assert(c_abi_trampoline_throw_std(0, &err) == 7);
    assert(err.empty());

    assert(c_abi_trampoline_throw_std(1, &err) == -1);
    assert(err == "boom std");

    err.clear();
    assert(c_abi_trampoline_throw_std(2, &err) == -1);
    assert(!err.empty());

    err.clear();
    assert(c_abi_trampoline_throw_std(3, &err) == -1);
    assert(err == "unknown C++ exception");

    int observed = 0;
    c_abi_trampoline_void(0, &observed);
    assert(observed == 1);
    c_abi_trampoline_void(1, &observed);
    assert(observed == -1);
    c_abi_trampoline_void(2, &observed);
    assert(observed == -1);
}

static void test_jni_exception_containment_and_throw() {
    FakeEnv env;
    std::string logged;

    // jni_catch_all catches std::exception and unknown exception without JVM throw
    const int rc1 = jni_guard::jni_catch_all(
        []() -> int { throw std::runtime_error("jni failure"); },
        -2,
        [&](const char * msg) { logged = msg; });
    assert(rc1 == -2);
    assert(logged == "jni failure");
    assert(env.throw_count == 0);

    // jni_catch_all_with_fallback falls back safely even when fallback itself throws
    const int rc2 = jni_guard::jni_catch_all_with_fallback(
        []() -> int { throw 123; },
        []() -> int { return 55; },
        [&](const char * msg) { logged = msg; });
    assert(rc2 == 55);
    assert(logged == "unknown C++ exception");

    const int rc3 = jni_guard::jni_catch_all_with_fallback(
        []() -> int { throw 123; },
        []() -> int { throw std::bad_alloc(); },
        [](const char *) {});
    assert(rc3 == 0);

    // jni_catch_all_or_throw raises RuntimeException once and deletes class local ref
    const int rc4 = jni_guard::jni_catch_all_or_throw(
        &env,
        []() -> int { throw std::runtime_error("restore boom"); },
        2,
        [&](const char * msg) { logged = msg; });
    assert(rc4 == 2);
    assert(env.throw_count == 1);
    assert(env.last_throw_class == "java/lang/RuntimeException");
    assert(env.last_throw_msg == "restore boom");
    assert(env.local_ref_deletes == 1);

    // Does NOT double-throw if a JVM exception is already pending
    const int rc5 = jni_guard::jni_catch_all_or_throw(
        &env,
        []() -> int { throw std::runtime_error("second boom"); },
        2,
        [](const char *) {});
    assert(rc5 == 2);
    assert(env.throw_count == 1);

    // Handles FindClass returning nullptr safely
    env.ExceptionClear();
    env.fail_find_class = true;
    jni_guard::jni_catch_all_void_or_throw(
        &env,
        []() { throw std::runtime_error("no class"); },
        [](const char *) {});
    assert(env.throw_count == 1);
}

static void test_scoped_jni_raii_and_bounds() {
    FakeEnv env;

    // ScopedJniUtfChars: normal + null + OOM
    FakeString fs{"hello"};
    assert(jni_guard::jstring_to_std_string(&env, &fs) == "hello");
    assert(env.utf_acquires == 1 && env.utf_releases == 1);
    assert(jni_guard::jstring_to_std_string(&env, static_cast<FakeString *>(nullptr)).empty());
    assert(env.utf_acquires == 1 && env.utf_releases == 1);
    env.fail_get_utf = true;
    assert(jni_guard::jstring_to_std_string(&env, &fs).empty());
    assert(!env.ExceptionCheck()); // cleared cleanly
    assert(env.utf_releases == 1);
    env.fail_get_utf = false;

    // ScopedJniByteArrayElements releases on thrown exception
    FakeByteArray ba{{1, 2, 3, 4}};
    const int rc = jni_guard::jni_catch_all(
        [&]() -> int {
            jni_guard::BasicScopedJniByteArrayElements<FakeEnv, FakeByteArray *, int8_t> guard(&env, &ba);
            assert(static_cast<bool>(guard));
            assert(guard.length() == 4);
            assert(guard.has_valid_prefix(4));
            assert(!guard.has_valid_prefix(5));
            assert(!guard.has_valid_prefix(-1));
            throw std::runtime_error("mid-read failure");
        },
        -1,
        [](const char *) {});
    assert(rc == -1);
    assert(env.byte_acquires == 1 && env.byte_releases == 1);

    // Null byte array / OOM never calls Release
    {
        jni_guard::BasicScopedJniByteArrayElements<FakeEnv, FakeByteArray *, int8_t> null_guard(&env, nullptr);
        assert(!null_guard);
        assert(null_guard.length() == 0);
    }
    env.fail_get_bytes = true;
    {
        jni_guard::BasicScopedJniByteArrayElements<FakeEnv, FakeByteArray *, int8_t> oom_guard(&env, &ba);
        assert(!oom_guard);
    }
    assert(env.byte_acquires == 1 && env.byte_releases == 1);
    env.fail_get_bytes = false;
    env.ExceptionClear();

    // ScopedJniIntArrayElements + ScopedJniLocalRef release on exception
    FakeIntArray ia{{1, 0, 2}};
    int dummy_ref = 0;
    const int rc_int = jni_guard::jni_catch_all(
        [&]() -> int {
            jni_guard::BasicScopedJniIntArrayElements<FakeEnv, FakeIntArray *, int32_t> counts(&env, &ia);
            jni_guard::ScopedJniLocalRef<FakeEnv, int *> local(&env, &dummy_ref);
            assert(counts && counts.length() == 3);
            assert(local && local.get() == &dummy_ref);
            throw std::runtime_error("restore interrupted");
        },
        -1,
        [](const char *) {});
    assert(rc_int == -1);
    assert(env.int_acquires == 1 && env.int_releases == 1);
    assert(env.local_ref_deletes == 1);

    // Bounds validation helpers (prefillImage + restoreHistory)
    assert(jni_guard::is_valid_jni_slice(16, 16, 1));
    assert(jni_guard::is_valid_jni_slice(16, 1, 1));
    assert(!jni_guard::is_valid_jni_slice(16, 0, 1));
    assert(!jni_guard::is_valid_jni_slice(16, -1, 1));
    assert(!jni_guard::is_valid_jni_slice(16, 17, 1));
    assert(!jni_guard::is_valid_jni_slice(-1, 0, 0));

    assert(jni_guard::validate_restore_history_lengths(3, 3, true, 3));
    assert(jni_guard::validate_restore_history_lengths(3, 4, true, 5));
    assert(jni_guard::validate_restore_history_lengths(3, 3, false, 0));
    assert(!jni_guard::validate_restore_history_lengths(3, 2, true, 3));  // texts shorter than roles
    assert(!jni_guard::validate_restore_history_lengths(3, 3, true, 2));  // counts shorter than roles
    assert(!jni_guard::validate_restore_history_lengths(-1, 0, false, 0));
}

int main() {
    test_c_abi_exception_containment();
    test_jni_exception_containment_and_throw();
    test_scoped_jni_raii_and_bounds();
    std::printf("PASS: test-jni-c-abi-guard\n");
    return 0;
}
