// R4a demand 读路径硬化 host 单测（不需要模型/后端/HTP）。
//
// 编译 + 运行（host）：
//   g++ -std=c++11 -O2 -Wall -Wextra -o /tmp/test-moe-merge-read-hardening
//       tests/test-moe-merge-read-hardening.cpp
//   /tmp/test-moe-merge-read-hardening
//
// 覆盖：
//   * O_DIRECT 对齐判据真值表（o_direct × offset%512 × total%512）；
//   * 独立探测文件系统的非对齐 O_DIRECT 行为，始终验证缓冲读、部分读推进和 EOF；
//   * 注入「合并读抛异常」：非 managed 的 k 个专家各被读一次；
//   * 注入「合并读返回 false」：同上；
//   * managed 合并异常保持 fail-all + rethrow，不逐专家重读。

#include "../src/llama-moe-merge-read-hardening.h"

#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <stdlib.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace h = llama_moe::merge_read_hardening;

static int failures = 0;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #c); ++failures; } } while (false)

static void test_truth_table() {
    struct test_case {
        bool o_direct;
        size_t offset;
        size_t total;
        bool want;
    };
    const test_case cases[] = {
        // O_DIRECT 关闭：永远不需要回退。
        { false, 0,    0,    false },
        { false, 0,    4096, false },
        { false, 1,    1000, false },
        { false, 511,  511,  false },
        // O_DIRECT 打开：offset 与 total 都必须 512B 对齐。
        { true,  0,    0,    false },   // 空读不递归
        { true,  0,    512,  false },
        { true,  0,    4096, false },
        { true,  512,  1024, false },
        { true,  1024, 512,  false },
        { true,  1,    512,  true  },
        { true,  511,  512,  true  },
        { true,  512,  1,    true  },
        { true,  512,  511,  true  },
        { true,  1,    1,    true  },
        { true,  513,  1025, true  },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const test_case & c = cases[i];
        const bool got = h::span_needs_buffered_fallback(c.o_direct, c.offset, c.total);
        if (got != c.want) {
            std::fprintf(stderr, "FAIL truth[%zu]: o_direct=%d offset=%zu total=%zu got=%d want=%d\n",
                         i, (int) c.o_direct, c.offset, c.total, (int) got, (int) c.want);
            ++failures;
        }
    }
    std::printf("ok   truth table (%zu cases)\n", sizeof(cases) / sizeof(cases[0]));
}

static bool write_all(int fd, const uint8_t * data, size_t n) {
    size_t done = 0;
    while (done < n) {
        const ssize_t w = write(fd, data + done, n - done);
        if (w <= 0) {
            return false;
        }
        done += (size_t) w;
    }
    return true;
}

static constexpr size_t span_offset = 17;
static constexpr size_t a_len = 1500;
static constexpr size_t b_len = 2500;

#ifdef O_DIRECT
// 文件系统可能拒绝非对齐请求，也可能直接返回数据。两者都不改变回退判据。
static void probe_nonaligned_odirect(const char * path, const uint8_t * expected) {
    const int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) {
        const int err = errno;
        if (err == EINVAL || err == EOPNOTSUPP) {
            std::printf("skip O_DIRECT probe: %s\n", std::strerror(err));
        } else {
            std::fprintf(stderr, "FAIL open O_DIRECT: %s\n", std::strerror(err));
            ++failures;
        }
        return;
    }

    alignas(4096) uint8_t bytes[a_len + b_len];
    struct iovec iov = {bytes, sizeof(bytes)};
    const ssize_t n = preadv(fd, &iov, 1, span_offset);
    const int err = errno;
    CHECK(close(fd) == 0);
    if (n < 0 && err == EINVAL) {
        std::printf("probe unaligned O_DIRECT rejected (EINVAL)\n");
    } else if (n == static_cast<ssize_t>(sizeof(bytes))) {
        CHECK(std::memcmp(bytes, expected, sizeof(bytes)) == 0);
        std::printf("probe unaligned O_DIRECT returned %zd bytes\n", n);
    } else {
        std::fprintf(stderr, "FAIL O_DIRECT preadv returned %zd (%s)\n", n,
                     n < 0 ? std::strerror(err) : "short read");
        ++failures;
    }
}
#endif

static void test_buffered_fallback(int fd, const std::vector<uint8_t> & data) {
    const int before = failures;
    CHECK(h::span_needs_buffered_fallback(true, span_offset, a_len + b_len));
    uint8_t a[a_len] = {};
    uint8_t b[b_len] = {};
    struct iovec iov[] = {{a, a_len}, {b, b_len}};
    std::vector<struct iovec> scratch;
    try {
        h::readv_span_buffered_fd(fd, span_offset, iov, 2, scratch);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL buffered non-aligned read threw: %s\n", e.what());
        ++failures;
    }
    CHECK(std::memcmp(a, data.data() + span_offset, a_len) == 0);
    CHECK(std::memcmp(b, data.data() + span_offset + a_len, b_len) == 0);

    // 只剩 100 字节。首读填满第一个 iovec，再写入第二个的前 36 字节。
    // 重试应从第 101 字节开始，在 EOF 抛错，不能覆盖剩余空间。
    uint8_t tail[1024] = {};
    struct iovec parts[] = {{tail, 64}, {tail + 64, sizeof(tail) - 64}};
    bool threw = false;
    try {
        h::readv_span_buffered_fd(fd, data.size() - 100, parts, 2, scratch);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
    CHECK(std::memcmp(tail, data.data() + data.size() - 100, 100) == 0);
    const uint8_t untouched[sizeof(tail) - 100] = {};
    CHECK(std::memcmp(tail + 100, untouched, sizeof(untouched)) == 0);
    CHECK(!scratch.empty() && scratch[0].iov_base == tail + 100 && scratch[0].iov_len == sizeof(untouched));
    if (failures == before) {
        std::printf("ok   buffered fallback (bytes, partial iovec advance, EOF)\n");
    }
}

static void test_nonaligned_file() {
    const char * tmp = getenv("TMPDIR");
    std::string path = std::string(tmp && *tmp ? tmp : "/tmp") + "/llama-moe-merge-hardening-XXXXXX";
    const int fd = mkstemp(&path.front());
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }

    std::vector<uint8_t> data(8192);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = (uint8_t) ((i * 37u + 11u) & 0xffu);
    }
    const bool written = write_all(fd, data.data(), data.size());
    CHECK(written);
    if (written) {
#ifdef O_DIRECT
        probe_nonaligned_odirect(path.c_str(), data.data() + span_offset);
#else
        std::printf("skip O_DIRECT probe (O_DIRECT not defined)\n");
#endif
        // mkstemp 的普通 fd 始终可用于缓冲读，preadv 不依赖写入后的文件位置。
        test_buffered_fallback(fd, data);
    }
    CHECK(close(fd) == 0);
    CHECK(unlink(path.c_str()) == 0);
}

static void test_merge_exception_fallback() {
    const int k = 5;
    std::vector<int> hits((size_t) k, 0);
    int fallbacks = 0;
    std::string reason;
    auto result = h::read_demand_unit(
        k, false,
        []() -> bool { throw std::runtime_error("injected merged read failure"); },
        [&](int j) { hits[(size_t) j]++; },
        []() { CHECK(false); },
        [&](const char * why) { ++fallbacks; reason = why; },
        [&](const char *) { CHECK(false); });
    CHECK(result == h::demand_unit_result::per_expert);
    CHECK(fallbacks == 1);
    CHECK(reason.find("injected merged read failure") != std::string::npos);
    for (int j = 0; j < k; ++j) {
        CHECK(hits[(size_t) j] == 1);
    }
    std::printf("ok   merged exception -> %d experts read once each\n", k);
}

static void test_merge_false_fallback() {
    const int k = 4;
    std::vector<int> hits((size_t) k, 0);
    int fallbacks = 0;
    auto result = h::read_demand_unit(
        k, false,
        []() -> bool { return false; },
        [&](int j) { hits[(size_t) j]++; },
        []() { CHECK(false); },
        [&](const char * why) { ++fallbacks; CHECK(std::strstr(why, "unsupported") != nullptr); },
        [](const char *) { CHECK(false); });
    CHECK(result == h::demand_unit_result::per_expert);
    CHECK(fallbacks == 1);
    for (int j = 0; j < k; ++j) {
        CHECK(hits[(size_t) j] == 1);
    }
    std::printf("ok   merged false -> %d experts read once each\n", k);
}

static void test_managed_fail_all() {
    bool managed_failure = false;
    bool read_one_called = false;
    bool threw = false;
    try {
        (void) h::read_demand_unit(
            3, true,
            []() -> bool { throw std::runtime_error("injected managed failure"); },
            [&](int) { read_one_called = true; },
            []() { CHECK(false); },
            [](const char *) { CHECK(false); },
            [&](const char * why) {
                managed_failure = true;
                CHECK(std::strstr(why, "injected managed failure") != nullptr);
            });
    } catch (const std::runtime_error &) {
        threw = true;
    }
    CHECK(threw);
    CHECK(managed_failure);
    CHECK(!read_one_called);
    std::printf("ok   managed exception -> fail-all + rethrow, no per-expert read\n");
}

static void test_managed_false_reads_once() {
    // 布局不支持合并时，managed 仍走现有「逐专家读 + 逐个 finish」语义。
    const int k = 3;
    std::vector<int> hits((size_t) k, 0);
    auto result = h::read_demand_unit(
        k, true,
        []() -> bool { return false; },
        [&](int j) { hits[(size_t) j]++; },
        []() { CHECK(false); },
        [](const char *) { CHECK(false); },   // managed 的 false 不算“降级”
        [](const char *) { CHECK(false); });
    CHECK(result == h::demand_unit_result::per_expert);
    for (int j = 0; j < k; ++j) {
        CHECK(hits[(size_t) j] == 1);
    }
    std::printf("ok   managed layout-false -> per-expert once (existing semantics)\n");
}

static void test_single_and_merged_success() {
    bool run_called = false;
    int one_calls = 0;
    auto r1 = h::read_demand_unit(
        1, false,
        [&]() -> bool { run_called = true; return true; },
        [&](int) { ++one_calls; },
        []() { CHECK(false); },
        [](const char *) { CHECK(false); },
        [](const char *) { CHECK(false); });
    CHECK(r1 == h::demand_unit_result::per_expert);
    CHECK(!run_called);       // count=1 不尝试合并
    CHECK(one_calls == 1);

    int merged_calls = 0;
    one_calls = 0;
    auto r2 = h::read_demand_unit(
        3, false,
        []() -> bool { return true; },
        [&](int) { ++one_calls; },
        [&]() { ++merged_calls; },
        [](const char *) { CHECK(false); },
        [](const char *) { CHECK(false); });
    CHECK(r2 == h::demand_unit_result::merged);
    CHECK(merged_calls == 1);
    CHECK(one_calls == 0);    // 合并成功不再逐专家读
    std::printf("ok   single expert / merged success paths\n");
}

int main() {
    test_truth_table();
    test_nonaligned_file();
    test_merge_exception_fallback();
    test_merge_false_fallback();
    test_managed_fail_all();
    test_managed_false_reads_once();
    test_single_and_merged_success();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all merge-read-hardening tests passed\n");
    return 0;
}
