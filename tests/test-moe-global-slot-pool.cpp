#include "../src/llama-moe-global-slot-pool.h"
#include "../src/llama-moe-packed-directory.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>

// Deterministic allocation-failure injection: fail the Nth heap allocation
// while an attach() is in flight. Every possible failure point must leave the
// directory exactly as it was before the call.
static std::atomic<long> alloc_count{0};
static std::atomic<long> fail_at{-1};
void * operator new(std::size_t n) {
    const long at = fail_at.load(std::memory_order_relaxed);
    if (at >= 0 && alloc_count.fetch_add(1, std::memory_order_relaxed) == at) throw std::bad_alloc();
    if (void * p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void * operator new[](std::size_t n) { return ::operator new(n); }
[[gnu::noinline]] void operator delete(void * p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void * p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void * p, std::size_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete[](void * p, std::size_t) noexcept { std::free(p); }

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

static int attach_allocation_failure_is_atomic() {
    constexpr unsigned width = 8;
    int failures = 0;
    bool succeeded = false;
    for (long fail = 0; fail < 256 && !succeeded; ++fail) {
        llama_moe::global_slot_pool pool(width);
        bool threw = false;
        alloc_count = 0;
        fail_at = fail;
        try {
            pool.attach(42);
        } catch (const std::bad_alloc &) {
            threw = true;
        }
        fail_at = -1;
        if (!threw) {
            succeeded = true;
            CHECK(pool.size() == 1 && pool.available() == width);
            CHECK(pool.detach(42));
            break;
        }
        ++failures;
        // A failed attach must not publish a partial chunk: size/available are
        // unchanged, so the same id can be retried immediately.
        CHECK(pool.size() == 0);
        CHECK(pool.available() == 0);
        pool.attach(42);
        CHECK(pool.size() == 1 && pool.available() == width);
        llama_moe::global_slot_pool::location loc{};
        for (unsigned layer = 0; layer < width; ++layer) {
            CHECK(pool.acquire(loc) && loc.chunk == 42 && loc.offset == layer);
            pool.publish(loc, layer, 7);
        }
        CHECK(pool.detach(42));
    }
    CHECK(succeeded && failures > 0);
    return 0;
}

static int directory_node_failure_is_isolated() {
    using directory = std::unordered_map<uint32_t, int>;
    int failures = 0;
    bool succeeded = false;
    for (long fail = 0; fail < 256 && !succeeded; ++fail) {
        directory chunks;
        directory::iterator node = chunks.end();
        alloc_count = 0;
        fail_at = fail;
        const bool reserved = llama_moe::reserve_packed_directory_node(chunks, 42u, node);
        fail_at = -1;
        if (reserved) {
            succeeded = true;
            CHECK(node != chunks.end());
            CHECK(node->first == 42u);
            CHECK(chunks.size() == 1);
            break;
        }
        ++failures;
        // The directory node is reserved before any DSP mapping exists. A failed
        // reservation must leave the map empty so the caller can use the normal
        // bank fallback without an unmap/quarantine step.
        CHECK(node == chunks.end());
        CHECK(chunks.empty());
    }
    CHECK(succeeded && failures > 0);
    return 0;
}

int main() {
    if (directory_node_failure_is_isolated()) return 1;
    if (attach_allocation_failure_is_atomic()) return 1;
    for (unsigned width : {8u, 11u, 16u}) {
        llama_moe::global_slot_pool pool(width);
        llama_moe::global_slot_pool::location loc{};
        CHECK(!pool.acquire(loc));
        pool.attach(42);
        for (unsigned layer = 0; layer < width; ++layer) {
            CHECK(pool.acquire(loc) && loc.chunk == 42 && loc.offset == layer);
            pool.publish(loc, layer, 7);
        }
        CHECK(pool.contains(1, 7));
        CHECK(pool.find(0, 7, loc));
        const auto reader = loc;
        pool.pin(reader);
        pool.pin(reader);
        pool.unpin(reader);
        CHECK(pool.find(0, 7, loc) && !pool.detach(42));
        CHECK(pool.acquire(loc) && loc.offset == 1);
        CHECK(!pool.find(1, 7, loc) && !pool.detach(42));
        pool.cancel(loc);
        pool.unpin(reader);
        pool.attach(123);
        CHECK(pool.available() == width + 1);
        CHECK(pool.detach(42) && !pool.find(0, 7, loc));
        CHECK(pool.available() == width && pool.detach(123) && !pool.acquire(loc));

        // A pressure trim may detach one whole chunk while another has a reader.
        pool.attach(7);
        pool.attach(8);
        for (unsigned expert = 0; expert < 2 * width; ++expert) {
            CHECK(pool.acquire(loc));
            pool.publish(loc, expert % 2, expert);
        }
        CHECK(pool.find(1, 1, loc));
        pool.pin(loc);
        CHECK(!pool.detach(7) && pool.detach(8));
        for (unsigned expert = 0; expert < 2 * width; ++expert) {
            CHECK(pool.contains(expert % 2, expert) == (expert < width));
        }
        pool.unpin(loc);
        pool.attach(9);
        CHECK(pool.acquire(loc) && loc.chunk == 9);
        pool.publish(loc, 0, width);
        CHECK(pool.find(0, width, loc) && loc.chunk == 9);
        CHECK(pool.detach(7) && pool.detach(9) && pool.size() == 0);
    }
}
