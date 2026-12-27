#pragma once

#include <exception>
#include <type_traits>
#include <utility>

namespace c_abi_guard {

// Executes `fn()` inside a noexcept C-ABI containment boundary. Any C++
// exception (std::exception or non-std::exception) is intercepted before it
// can cross `extern "C"` and trigger std::terminate(), reported to `on_err`
// (itself exception-contained), and replaced with `fallback`.
template <typename Fn, typename Fallback, typename OnErr>
inline auto c_abi_catch_all(Fn && fn, Fallback && fallback, OnErr && on_err) noexcept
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

template <typename Fn, typename Fallback>
inline auto c_abi_catch_all(Fn && fn, Fallback && fallback) noexcept
    -> std::decay_t<decltype(fn())> {
    return c_abi_catch_all(
        std::forward<Fn>(fn),
        std::forward<Fallback>(fallback),
        [](const char *) noexcept {});
}

template <typename Fn, typename OnErr>
inline void c_abi_catch_all_void(Fn && fn, OnErr && on_err) noexcept {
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

template <typename Fn>
inline void c_abi_catch_all_void(Fn && fn) noexcept {
    c_abi_catch_all_void(std::forward<Fn>(fn), [](const char *) noexcept {});
}

} // namespace c_abi_guard
