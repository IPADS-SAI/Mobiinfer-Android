// Host tests for portable_moe pressure reclamation (trim/reclaim), concurrency
// safety under active inference, TOCTOU exclusive lease integrity, quiescent
// queued-job cancellation, real bound Provider pressure tests, and Vulkan
// adapter selection / CPU fallback / reclaim.
#include "llama-moe-portable/cache.hpp"
#include "llama-moe-portable/provider.hpp"
#include "llama-moe-portable/vulkan/adapter_select.hpp"
#ifdef MOBI_TEST_HAS_PROVIDER
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "llama-model.h"
#endif
#ifdef LLAMA_MOE_PORTABLE_VULKAN
#include "llama-moe-portable/vulkan_experts.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
namespace fs = std::filesystem;

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

struct MatrixSpec {
    const char * name;
    int64_t in, out, count;
    ggml_type type;
    size_t bytes_per_expert;
};

uint8_t byte_pattern(std::string_view name, size_t e) {
    uint32_t value = 0;
    for (unsigned char ch : name) value = value * 31 + ch;
    return uint8_t(value + e);
}

void write_mixed_fixture(const std::string & path) {
    const std::vector<MatrixSpec> matrices = {
        {"token_embd.weight",             32,  12,  1, GGML_TYPE_F32,  32 * 12 * 4},
        {"blk.2.ffn_up_exps.weight",     128,  32,  8, GGML_TYPE_Q4_0, 18 * 4 * 32},
        {"blk.2.ffn_gate_exps.weight",   128,  32,  8, GGML_TYPE_F16,  128 * 32 * 2},
        {"blk.2.ffn_down_exps.weight",    32, 128,  8, GGML_TYPE_F16,  32 * 128 * 2},
        {"blk.2.ffn_gate_inp.weight",    128,   8,  1, GGML_TYPE_F32,  128 * 8 * 4},
        {"blk.8.ffn_gate_up_exps.weight", 512, 512, 12, GGML_TYPE_Q4_0, 18 * 16 * 512},
        {"blk.8.ffn_down_exps.weight",    256, 512, 12, GGML_TYPE_Q2_K, 84 * 512},
    };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({16u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
    require(ctx && g, "cannot initialize mixed GGUF writer");
    for (const auto & m : matrices) {
        auto * t = ggml_new_tensor_3d(ctx.get(), m.type, m.in, m.out, m.count);
        require(t && ggml_nbytes(t) == m.bytes_per_expert * size_t(m.count), "fixture dimensions");
        ggml_set_name(t, m.name);
        auto * bytes = static_cast<uint8_t *>(t->data);
        for (int64_t e = 0; e < m.count; ++e) {
            std::fill_n(bytes + m.bytes_per_expert * size_t(e), m.bytes_per_expert, byte_pattern(m.name, size_t(e)));
        }
        gguf_add_tensor(g.get(), t);
    }
    require(gguf_write_to_file(g.get(), path.c_str(), false), "cannot write mixed GGUF fixture");
}

void verify_expert_bytes(const portable_moe::ExpertLayer & layer, size_t id, const uint8_t * data) {
    require(data != nullptr, "expected non-null expert bytes");
    for (const auto & p : layer.projections) {
        const uint8_t expected = byte_pattern(p.name, id);
        require(data[p.packed_offset] == expected &&
                data[p.packed_offset + p.bytes - 1] == expected,
                "corrupted or stale expert bytes");
    }
}

void test_shared_slot_cache_eviction() {
    llama_moe::shared_slot_cache sc(2, 8, 6);
    std::vector<uint8_t> sel(8, 1);
    for (int step = 0; step < 6; ++step) {
        sc.advance(0);
        sc.touch(0, 0);
        sc.touch(0, 1);
        if (step == 0) {
            for (int e = 0; e < 6; ++e) {
                sc.touch(0, e);
                require(sc.claim(0, e, sel) >= 0, "initial claim failed");
            }
        }
    }
    const int32_t s0 = sc.slot(0, 0);
    const int32_t s1 = sc.slot(0, 1);
    const int32_t s2 = sc.slot(0, 2);
    require(s0 >= 0 && s1 >= 0 && s2 >= 0, "slots should be occupied");
    require(sc.slot_occupied(s0) && !sc.slot_occupied(-1) && !sc.slot_occupied(99), "slot_occupied bounds");

    std::vector<uint8_t> prot(6, 0);
    prot[size_t(s2)] = 1;
    std::vector<int32_t> evicted;
    const size_t n_evicted = sc.evict_coldest_batch(3, prot, evicted);
    require(n_evicted == 3 && evicted.size() == 3, "expected 3 cold evictions");
    require(sc.slot(0, 0) == s0 && sc.slot(0, 1) == s1 && sc.slot(0, 2) == s2,
            "hot or protected slots should survive partial eviction");
    for (int32_t s : evicted) {
        require(!sc.slot_occupied(s), "evicted slot must become unoccupied");
    }

    // Explicit evict_slot() must evict an occupied slot and reject empty/out-of-range indices.
    require(sc.evict_slot(s2) && !sc.slot_occupied(s2) && sc.slot(0, 2) < 0, "evict_slot occupied");
    require(!sc.evict_slot(s2) && !sc.evict_slot(-1) && !sc.evict_slot(99), "evict_slot invalid");

    sc.advance(1);
    sc.touch(1, 7);
    const int32_t reclaimed_slot = sc.claim(1, 7, sel);
    require(reclaimed_slot >= 0 && sc.slot(0, 0) == s0 && sc.slot(0, 1) == s1,
            "re-claim must reuse freed slot");

    prot.assign(6, 0);
    require(sc.evict_coldest_batch(16, prot, evicted) == 3, "expected remaining 3 slots evicted");
    require(sc.evict_coldest_batch(16, prot, evicted) == 0, "empty cache eviction must be idempotent");
}

void test_cache_trim_and_reclaim_levels(const portable_moe::ExpertIndex & idx) {
    using portable_moe::Cache;
    using portable_moe::TrimLevel;

    for (const size_t readers : {0u, 1u, 4u}) {
        Cache cache(idx, {6, readers, 2, readers == 4});

        require(cache.allocated_bytes() == 0 && cache.occupied_slots() == 0 && cache.allocated_slots() == 0,
                "fresh cache must be empty");
        const auto empty_trim = cache.trim(TrimLevel::moderate);
        require(empty_trim.bytes_before == 0 && empty_trim.bytes_after == 0 &&
                empty_trim.reclaimed_bytes == 0, "empty moderate trim");
        const auto empty_reclaim = cache.reclaim();
        require(empty_reclaim.bytes_before == 0 && empty_reclaim.bytes_after == 0 &&
                empty_reclaim.reclaimed_bytes == 0, "empty reclaim");

        std::vector<int64_t> usage(idx.max_experts, 1);
        const std::vector<uint32_t> l0_all{0, 1, 2, 3, 4, 5, 6, 7};
        const std::vector<uint32_t> l1_all{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        cache.prepare(0, l0_all, usage.data(), /*decode=*/false);
        for (auto id : l0_all) verify_expert_bytes(idx.layers[0], id, cache.get(id));
        cache.prepare(0, l0_all, usage.data(), /*decode=*/true);
        for (auto id : l0_all) verify_expert_bytes(idx.layers[0], id, cache.get(id));
        cache.prepare(1, l1_all, usage.data(), /*decode=*/true);
        for (auto id : l1_all) verify_expert_bytes(idx.layers[1], id, cache.get(id));
        cache.prefetch(0, {0, 1});

        const size_t full_bytes = cache.allocated_bytes();
        require(full_bytes >= 12 * idx.max_expert_bytes, "expected populated cache bytes");

        const auto noop_ratio = cache.trim_ratio(1.0);
        require(noop_ratio.reclaimed_bytes == 0 && noop_ratio.bytes_after == noop_ratio.bytes_before, "ratio 1.0 noop");
        const auto noop_over = cache.trim_ratio(2.5);
        require(noop_over.reclaimed_bytes == 0, "ratio >1.0 noop");
        const auto noop_target = cache.trim_to_bytes(full_bytes * 4);
        require(noop_target.reclaimed_bytes == 0, "large target noop");

        const auto mod = cache.trim(TrimLevel::moderate);
        require(mod.bytes_before >= full_bytes && mod.reclaimed_bytes > 0 &&
                mod.bytes_before - mod.bytes_after == mod.reclaimed_bytes &&
                mod.bytes_after <= mod.bytes_before / 2 &&
                mod.bytes_after == cache.allocated_bytes() &&
                mod.slots_remaining == cache.allocated_slots(), "moderate trim accounting");

        const auto low = cache.trim(TrimLevel::low);
        require(low.reclaimed_bytes > 0 &&
                low.bytes_before - low.bytes_after == low.reclaimed_bytes &&
                low.bytes_after <= low.bytes_before / 4 &&
                low.bytes_after == cache.allocated_bytes(), "low trim accounting");

        const auto crit = cache.reclaim();
        require(crit.bytes_after == 0 && cache.allocated_bytes() == 0 &&
                cache.occupied_slots() == 0 && cache.allocated_slots() == 0 &&
                crit.bytes_before - crit.bytes_after == crit.reclaimed_bytes, "critical reclaim must reach 0");

        const auto again = cache.reclaim();
        require(again.bytes_before == 0 && again.bytes_after == 0 && again.reclaimed_bytes == 0,
                "double reclaim must be idempotent");

        cache.prepare(1, {0, 1, 2, 3}, usage.data(), true);
        for (auto id : {0u, 1u, 2u, 3u}) verify_expert_bytes(idx.layers[1], id, cache.get(id));
        require(cache.allocated_bytes() >= 4 * idx.max_expert_bytes, "rewarm after reclaim failed");

        const auto nan_trim = cache.trim_ratio(std::numeric_limits<double>::quiet_NaN());
        require(nan_trim.bytes_after == 0 && cache.allocated_bytes() == 0, "NaN ratio must fail-safe reclaim");

        cache.prepare(0, {0, 1, 2}, usage.data(), true);
        for (auto id : {0u, 1u, 2u}) verify_expert_bytes(idx.layers[0], id, cache.get(id));
        const auto neg_trim = cache.trim_ratio(-0.5);
        require(neg_trim.bytes_after == 0 && cache.allocated_bytes() == 0, "negative ratio must fail-safe reclaim");

        cache.prepare(1, {0, 1, 2, 3, 4, 5}, usage.data(), true);
        for (auto id : {0u, 1u, 2u, 3u, 4u, 5u}) verify_expert_bytes(idx.layers[1], id, cache.get(id));
        const auto exact2 = cache.trim_to_bytes(2 * idx.max_expert_bytes);
        require(exact2.bytes_after <= 2 * idx.max_expert_bytes && exact2.reclaimed_bytes > 0,
                "exact target_bytes trim bound");
        require(cache.counters().errors == 0, "zero read errors expected");
    }
}

// Regression for quiescent non-zero trim/trim_to_bytes after prepare() without get():
// queued background jobs must be cancelled so readers cannot grow memory past target_bytes.
void test_quiescent_nonzero_trim_cancels_queued_jobs(const portable_moe::ExpertIndex & idx) {
    using portable_moe::Cache;
    using portable_moe::TrimLevel;

    std::vector<int64_t> usage(idx.max_experts, 1);
    const std::vector<uint32_t> l0_all{0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<uint32_t> l1_all{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

    for (const size_t readers : {1u, 4u}) {
        Cache cache(idx, {6, readers, 2, false});
        const size_t target = idx.max_expert_bytes;

        for (int round = 0; round < 6; ++round) {
            cache.prepare(0, l0_all, usage.data(), true);
            cache.prefetch(1, {0, 1});
            // Immediately trim while quiescent without calling get().
            const auto stats = (round % 3 == 0)
                ? cache.trim_to_bytes(target)
                : (round % 3 == 1 ? cache.trim(TrimLevel::moderate) : cache.trim(TrimLevel::low));
            const size_t reported_after = stats.bytes_after;
            if (round % 3 == 0) {
                require(reported_after <= target, "quiescent trim_to_bytes exceeded target");
            }
            require(cache.occupied_slots() == cache.allocated_slots() &&
                    cache.allocated_slots() == stats.slots_remaining,
                    "quiescent trim slot occupancy diverged from allocated slots");

            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            const size_t after_wait = cache.allocated_bytes();
            require(after_wait == reported_after,
                    "background reader allocated memory after quiescent non-zero trim");
            if (round % 3 == 0) {
                require(after_wait <= target, "allocated bytes grew past target_bytes after trim");
            }
        }

        // Subsequent normal prepare + get must still return exact expert bytes.
        cache.prepare(1, l1_all, usage.data(), true);
        for (auto id : l1_all) verify_expert_bytes(idx.layers[1], id, cache.get(id));
        require(cache.reclaim().bytes_after == 0 && cache.allocated_bytes() == 0,
                "post-quiescent-trim reclaim failed");
    }
}

void test_cache_concurrent_stress(const portable_moe::ExpertIndex & idx) {
    using portable_moe::Cache;
    using portable_moe::TrimLevel;

    for (const size_t readers : {0u, 1u, 4u}) {
        Cache cache(idx, {6, readers, 2, readers == 4});
        std::atomic<bool> done{false};
        std::atomic<uint64_t> trims{0};
        std::atomic<uint64_t> reclaimed_total{0};

        auto trimmer = [&](int seed) {
            std::mt19937 rng{static_cast<uint32_t>(seed)};
            while (!done.load(std::memory_order_acquire)) {
                portable_moe::TrimStats s{};
                switch (rng() % 5) {
                    case 0: s = cache.trim(TrimLevel::moderate); break;
                    case 1: s = cache.trim(TrimLevel::low); break;
                    case 2: s = cache.reclaim(); break;
                    case 3: s = cache.trim_ratio(0.3); break;
                    default: s = cache.trim_to_bytes(idx.max_expert_bytes * 2); break;
                }
                require(s.bytes_before >= s.bytes_after &&
                        s.bytes_before - s.bytes_after == s.reclaimed_bytes,
                        "concurrent trim accounting mismatch");
                reclaimed_total.fetch_add(s.reclaimed_bytes, std::memory_order_relaxed);
                trims.fetch_add(1, std::memory_order_relaxed);
                (void) cache.allocated_bytes();
                (void) cache.allocated_slots();
                (void) cache.counters();
            }
        };

        std::thread t1(trimmer, 101);
        std::thread t2(trimmer, 202);

        std::mt19937 rng(42 + uint32_t(readers));
        std::vector<int64_t> usage(idx.max_experts);
        for (size_t step = 0; step < 120; ++step) {
            const auto & layer = idx.layers[step % idx.layers.size()];
            std::vector<uint32_t> ids;
            for (uint32_t e = 0; e < layer.experts; ++e) {
                usage[e] = rng() % 3;
                if (usage[e]) ids.push_back(e);
            }
            if (ids.empty()) {
                usage[0] = 1;
                ids.push_back(0);
            }
            auto pin = cache.pin();
            cache.prepare(layer.index, ids, usage.data(), step % 4 != 0);
            cache.prefetch((layer.index + 1) % idx.layers.size(), {0, 1, 2});
            std::vector<std::future<void>> futs;
            for (auto id : ids) {
                futs.push_back(std::async(std::launch::async, [&cache, &layer, id] {
                    verify_expert_bytes(layer, id, cache.get(id));
                }));
            }
            for (auto & f : futs) f.get();
        }

        done.store(true, std::memory_order_release);
        t1.join();
        t2.join();

        require(trims.load() > 0, "expected concurrent trims to execute");
        require(cache.counters().errors == 0, "concurrent stress must produce zero read errors");

        const auto final_reclaim = cache.reclaim();
        require(final_reclaim.bytes_after == 0 && cache.allocated_bytes() == 0,
                "final idle reclaim after concurrent stress must release all bytes");
    }
}

#ifdef MOBI_TEST_HAS_PROVIDER
// Regression for ggml_cpu_moe_run_exclusive() TOCTOU when a weight is
// unregistered and re-registered with the same opaque while a waiter sleeps.
void test_exclusive_reregister_toctou() {
    ggml_cpu_init();
    constexpr int side = 32;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({4u << 20, nullptr, false}), ggml_free);
    auto * w1  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, side, side, 2);
    auto * w2  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, side, side, 2);
    auto * x   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, side);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, 1);
    std::fill_n(static_cast<float *>(w1->data), ggml_nelements(w1), 1.0f);
    std::fill_n(static_cast<float *>(w2->data), ggml_nelements(w2), 1.0f);
    std::fill_n(static_cast<float *>(x->data), side, 1.0f);
    static_cast<int32_t *>(ids->data)[0] = 0;

    auto * out1 = ggml_mul_mat_id(ctx.get(), w1, x, ids);
    auto * out2 = ggml_mul_mat_id(ctx.get(), w2, x, ids);
    auto * g1   = ggml_new_graph(ctx.get());
    auto * g2   = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(g1, out1);
    ggml_build_forward_expand(g2, out2);

    auto run_once = [](ggml_cgraph * g) {
        auto plan = ggml_graph_plan(g, 1, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        require(ggml_graph_compute(g, &plan) == GGML_STATUS_SUCCESS, "toctou graph compute failed");
    };

    struct State {
        std::atomic<int> in_op{0};
        std::atomic<int> overlaps{0};
        std::atomic<int> exclusive_runs{0};
        std::atomic<bool> block_next{false};
        std::promise<void> * entered = nullptr;
        std::shared_future<void> resume;
    } st;

    ggml_cpu_moe_provider prov{
        &st,
        [](void *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const int64_t *) -> bool {
            return true;
        },
        [](void * opaque, const ggml_tensor *, int) -> const void * {
            auto & s = *static_cast<State *>(opaque);
            if (s.block_next.exchange(false, std::memory_order_acq_rel)) {
                s.in_op.store(1, std::memory_order_release);
                s.entered->set_value();
                s.resume.wait();
                s.in_op.store(0, std::memory_order_release);
            }
            return nullptr;
        },
        nullptr,
    };

    for (int round = 0; round < 32; ++round) {
        require(ggml_cpu_moe_register(w1, prov), "register w1");
        std::promise<void> entered1, resume1;
        st.entered = &entered1;
        st.resume = resume1.get_future().share();
        st.block_next.store(true, std::memory_order_release);
        auto op1 = std::async(std::launch::async, [&]() { run_once(g1); });
        entered1.get_future().wait();

        // Start exclusive waiter while op1 holds lease1.
        std::promise<void> waiter_started;
        auto waiter = std::async(std::launch::async, [&]() {
            waiter_started.set_value();
            auto fn = [](void * u) {
                auto * s = static_cast<State *>(u);
                if (s->in_op.load(std::memory_order_acquire) != 0) {
                    s->overlaps.fetch_add(1, std::memory_order_relaxed);
                }
                s->exclusive_runs.fetch_add(1, std::memory_order_relaxed);
            };
            (void) ggml_cpu_moe_run_exclusive(&st, fn, &st);
        });
        waiter_started.get_future().wait();
        std::this_thread::sleep_for(std::chrono::microseconds(300));

        // Release op1, unregister w1, re-register w2 with the SAME opaque, and run op2.
        resume1.set_value();
        op1.get();
        ggml_cpu_moe_unregister(w1);
        require(ggml_cpu_moe_register(w2, prov), "register w2");

        std::promise<void> entered2, resume2;
        st.entered = &entered2;
        st.resume = resume2.get_future().share();
        st.block_next.store(true, std::memory_order_release);
        auto op2 = std::async(std::launch::async, [&]() { run_once(g2); });
        // op2 either entered read_cb (if it beat waiter) or fell back to mmap (if waiter beat it).
        if (entered2.get_future().wait_for(std::chrono::milliseconds(5)) == std::future_status::ready) {
            std::this_thread::sleep_for(std::chrono::microseconds(300));
            resume2.set_value();
        } else {
            // Ensure op2 isn't stuck if it enters right after the wait_for timeout.
            resume2.set_value();
        }
        op2.get();
        waiter.get();
        ggml_cpu_moe_unregister(w2);
        require(st.overlaps.load(std::memory_order_acquire) == 0,
                "TOCTOU violation: exclusive callback overlapped active re-registered lease");
    }

    // Verify run_exclusive waits for a retiring active lease to drain before returning false.
    require(ggml_cpu_moe_register(w1, prov), "register w1 retiring check");
    std::promise<void> entered, resume;
    st.entered = &entered;
    st.resume = resume.get_future().share();
    st.block_next.store(true, std::memory_order_release);
    auto op = std::async(std::launch::async, [&]() { run_once(g1); });
    entered.get_future().wait();

    std::atomic<bool> excl_done{false};
    auto unreg_fut = std::async(std::launch::async, [&]() { ggml_cpu_moe_unregister(w1); });
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    auto excl_fut = std::async(std::launch::async, [&]() {
        bool invoked = false;
        const bool ok = ggml_cpu_moe_run_exclusive(&st, [](void * u) {
            *static_cast<bool *>(u) = true;
        }, &invoked);
        require(!ok && !invoked, "retiring registration must not run exclusive callback");
        require(st.in_op.load(std::memory_order_acquire) == 0,
                "run_exclusive returned before retiring active lease drained");
        excl_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    require(!excl_done.load(std::memory_order_acquire),
            "run_exclusive must block while retiring lease is still active");
    resume.set_value();
    op.get();
    unreg_fut.get();
    excl_fut.get();
}

// End-to-end test binding a REAL portable_moe::Provider to a real llama_model
// and exercising non-empty trim/trim_ratio/trim_to_bytes/reclaim under real
// 4-thread ggml_graph_compute(MUL_MAT_ID) concurrency.
void test_bound_provider_end_to_end(const std::string & dir_path) {
    constexpr int side = 64;
    constexpr int n_experts = 8;
    const std::string f32_path = dir_path + "/bound-provider-f32.gguf";

    // Write 2-layer F32 MoE GGUF (cached weights = 2.0f; router = 0.25f).
    {
        std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
            ggml_init({16u << 20, nullptr, false}), ggml_free);
        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
        require(ctx && g, "cannot init bound-provider GGUF");
        auto add_exp = [&](const char * name) {
            auto * t = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, side, side, n_experts);
            ggml_set_name(t, name);
            std::fill_n(static_cast<float *>(t->data), ggml_nelements(t), 2.0f);
            gguf_add_tensor(g.get(), t);
        };
        add_exp("blk.0.ffn_up_exps.weight");
        add_exp("blk.0.ffn_gate_exps.weight");
        add_exp("blk.0.ffn_down_exps.weight");
        add_exp("blk.1.ffn_up_exps.weight");
        add_exp("blk.1.ffn_gate_exps.weight");
        add_exp("blk.1.ffn_down_exps.weight");
        auto * router1 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, side, n_experts);
        ggml_set_name(router1, "blk.1.ffn_gate_inp.weight");
        std::fill_n(static_cast<float *>(router1->data), ggml_nelements(router1), 0.25f);
        gguf_add_tensor(g.get(), router1);
        require(gguf_write_to_file(g.get(), f32_path.c_str(), false), "cannot write bound-provider GGUF");
    }

    ggml_cpu_init();

    // Allocate real CPU-backend host weight tensors filled with fallback value 1.0f.
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_w(
        ggml_init({ggml_tensor_overhead() * 16, nullptr, /*no_alloc=*/true}), ggml_free);
    auto make_w = [&](const char * name) {
        auto * t = ggml_new_tensor_3d(ctx_w.get(), GGML_TYPE_F32, side, side, n_experts);
        ggml_set_name(t, name);
        return t;
    };
    ggml_tensor * w0_up   = make_w("blk.0.ffn_up_exps.weight");
    ggml_tensor * w0_gate = make_w("blk.0.ffn_gate_exps.weight");
    ggml_tensor * w0_down = make_w("blk.0.ffn_down_exps.weight");
    ggml_tensor * w1_up   = make_w("blk.1.ffn_up_exps.weight");
    ggml_tensor * w1_gate = make_w("blk.1.ffn_gate_exps.weight");
    ggml_tensor * w1_down = make_w("blk.1.ffn_down_exps.weight");

    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> w_buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), ggml_backend_cpu_buffer_type()),
        ggml_backend_buffer_free);
    require(w_buf != nullptr, "failed to allocate host weight buffer");
    for (auto * w : {w0_up, w0_gate, w0_down, w1_up, w1_gate, w1_down}) {
        std::fill_n(static_cast<float *>(w->data), ggml_nelements(w), 1.0f);
    }

    struct TestLlamaModel final : llama_model {
        explicit TestLlamaModel(const llama_model_params & p) : llama_model(p) {}
        void load_stats(llama_model_loader &) override {}
        void load_hparams(llama_model_loader &) override {}
        void load_vocab(llama_model_loader &) override {}
        bool load_tensors(llama_model_loader &) override { return true; }
        void load_arch_hparams(llama_model_loader &) override {}
        void load_arch_tensors(llama_model_loader &) override {}
        std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override {
            return nullptr;
        }
    };

    TestLlamaModel model(llama_model_default_params());
    for (auto * w : {w0_up, w0_gate, w0_down, w1_up, w1_gate, w1_down}) {
        model.tensors_by_name.emplace_back(w->name, w);
    }

    // Build a real compute graph referencing both layers' projections.
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_g(
        ggml_init({8u << 20, nullptr, false}), ggml_free);
    auto * x   = ggml_new_tensor_1d(ctx_g.get(), GGML_TYPE_F32, side);
    auto * ids = ggml_new_tensor_1d(ctx_g.get(), GGML_TYPE_I32, 4);
    std::fill_n(static_cast<float *>(x->data), side, 1.0f);
    auto * out0_u = ggml_mul_mat_id(ctx_g.get(), w0_up,   x, ids);
    auto * out0_g = ggml_mul_mat_id(ctx_g.get(), w0_gate, x, ids);
    auto * out0_d = ggml_mul_mat_id(ctx_g.get(), w0_down, x, ids);
    auto * out1_u = ggml_mul_mat_id(ctx_g.get(), w1_up,   x, ids);
    auto * out1_g = ggml_mul_mat_id(ctx_g.get(), w1_gate, x, ids);
    auto * out1_d = ggml_mul_mat_id(ctx_g.get(), w1_down, x, ids);
    auto * graph = ggml_new_graph(ctx_g.get());
    for (auto * node : {out0_u, out0_g, out0_d, out1_u, out1_g, out1_d}) {
        ggml_build_forward_expand(graph, node);
    }

    const size_t expert_bytes = 3u * side * side * sizeof(float);
    portable_moe::ProviderOptions opts{};
    opts.cache_mib = 4;
    opts.readers = 2;
    opts.prefetch_limit = 2;
    opts.adaptive = true;

    // Provider is scoped inside w_buf/model lifetime (destroyed before model/weights).
    portable_moe::Provider provider(f32_path.c_str(), opts);
    require(provider.allocated_bytes() == 0, "fresh Provider must allocate 0 bytes");
    require(provider.bind(&model) == 6, "Provider::bind must register all 6 projections");

    auto run_graph = [&](int base_id, bool expect_cache_only) {
        auto * route = static_cast<int32_t *>(ids->data);
        for (int k = 0; k < 4; ++k) route[k] = (base_id + k) % n_experts;
        auto plan = ggml_graph_plan(graph, 4, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        require(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS, "bound Provider graph compute failed");
        for (auto * node : {out0_u, out0_g, out0_d, out1_u, out1_g, out1_d}) {
            const float * y = static_cast<const float *>(node->data);
            for (int i = 0; i < side * 4; ++i) {
                const bool is_cached = (y[i] == float(side) * 2.0f);
                const bool is_fallback = (y[i] == float(side) * 1.0f);
                if (expect_cache_only) {
                    require(is_cached, "bound Provider must serve cached 2.0f expert bytes");
                } else {
                    require(is_cached || is_fallback, "corrupted MUL_MAT_ID output during bound Provider trim");
                }
            }
        }
    };

    // Populate all 8 experts across both layers through real Provider::prepare_cb/read_cb.
    run_graph(0, /*expect_cache_only=*/true);
    run_graph(4, /*expect_cache_only=*/true);
    const size_t populated = provider.allocated_bytes();
    require(populated >= 12 * expert_bytes, "bound Provider must hold non-zero cached expert bytes");

    // 1. Non-empty Provider::trim(moderate)
    const auto mod = provider.trim(portable_moe::TrimLevel::moderate);
    require(mod.bytes_before >= populated && mod.reclaimed_bytes > 0 &&
            mod.bytes_before - mod.bytes_after == mod.reclaimed_bytes &&
            mod.bytes_after <= mod.bytes_before / 2 &&
            mod.bytes_after == provider.allocated_bytes(),
            "bound Provider moderate trim mismatch");
    run_graph(0, /*expect_cache_only=*/true);

    // 2. Non-empty Provider::trim_ratio(0.5) & no-op >= 1.0
    const auto noop = provider.trim_ratio(1.0);
    require(noop.reclaimed_bytes == 0 && noop.bytes_after == noop.bytes_before, "bound Provider ratio 1.0 noop");
    const auto half = provider.trim_ratio(0.5);
    require(half.reclaimed_bytes > 0 && half.bytes_after <= half.bytes_before / 2 &&
            half.bytes_after == provider.allocated_bytes(),
            "bound Provider trim_ratio(0.5) mismatch");

    // 3. Non-empty Provider::trim(low)
    run_graph(4, /*expect_cache_only=*/true);
    const auto low = provider.trim(portable_moe::TrimLevel::low);
    require(low.reclaimed_bytes > 0 && low.bytes_after <= low.bytes_before / 4 &&
            low.bytes_after == provider.allocated_bytes(),
            "bound Provider low trim mismatch");

    // 4. Non-empty Provider::trim_to_bytes()
    run_graph(0, /*expect_cache_only=*/true);
    const auto bounded = provider.trim_to_bytes(2 * expert_bytes);
    require(bounded.reclaimed_bytes > 0 && bounded.bytes_after <= 2 * expert_bytes &&
            bounded.bytes_after == provider.allocated_bytes(),
            "bound Provider trim_to_bytes mismatch");

    // 5. Non-empty Provider::reclaim() -> exact 0 bytes, idempotent, then clean re-warm.
    const auto full = provider.reclaim();
    require(full.bytes_after == 0 && provider.allocated_bytes() == 0 &&
            full.bytes_before - full.bytes_after == full.reclaimed_bytes,
            "bound Provider reclaim must reach 0 bytes");
    const auto again = provider.reclaim();
    require(again.bytes_before == 0 && again.bytes_after == 0 && again.reclaimed_bytes == 0,
            "bound Provider double reclaim must be idempotent");
    run_graph(2, /*expect_cache_only=*/true);
    require(provider.allocated_bytes() > 0, "bound Provider must cleanly re-warm after reclaim");

    // 6. Concurrent stress: 4-thread ggml_graph_compute vs 2 threads hammering real Provider trim/reclaim.
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> provider_trims{0};
    auto trimmer = [&](int seed) {
        std::mt19937 rng{static_cast<uint32_t>(seed)};
        while (!stop.load(std::memory_order_acquire)) {
            portable_moe::TrimStats s{};
            switch (rng() % 5) {
                case 0: s = provider.trim(portable_moe::TrimLevel::moderate); break;
                case 1: s = provider.trim(portable_moe::TrimLevel::low); break;
                case 2: s = provider.reclaim(); break;
                case 3: s = provider.trim_ratio(0.35); break;
                default: s = provider.trim_to_bytes(2 * expert_bytes); break;
            }
            require(s.bytes_before >= s.bytes_after &&
                    s.bytes_before - s.bytes_after == s.reclaimed_bytes,
                    "concurrent bound Provider trim accounting mismatch");
            (void) provider.allocated_bytes();
            (void) provider.counters();
            provider_trims.fetch_add(1, std::memory_order_relaxed);
        }
    };
    std::thread p1(trimmer, 303);
    std::thread p2(trimmer, 404);

    for (int step = 0; step < 80; ++step) {
        run_graph(step, /*expect_cache_only=*/false);
    }

    stop.store(true, std::memory_order_release);
    p1.join();
    p2.join();

    require(provider_trims.load() > 0, "expected concurrent bound Provider trims");
    const auto stats = provider.counters();
    require(stats.groups > 0 && stats.reads > 0 && stats.errors == 0,
            "bound Provider must record real reads with zero errors");
    const auto final_rec = provider.reclaim();
    require(final_rec.bytes_after == 0 && provider.allocated_bytes() == 0,
            "final bound Provider reclaim must reach 0 bytes");
}
#endif

void test_vulkan_adapter_selection() {
    using portable_moe::AdapterCandidate;
    using portable_moe::AdapterKind;
    using portable_moe::AdapterRequirements;
    using portable_moe::kAutoSelectGpu;
    using portable_moe::select_best_adapter;

    AdapterRequirements req{};
    req.min_workgroup_count_y = 16;
    req.min_storage_buffer_range = 16u << 20;
    req.min_host_visible_heap_bytes = 32u << 20;

    auto make_good = [&](AdapterKind kind, bool hv_dl, uint64_t heap_bytes) {
        AdapterCandidate c{};
        c.kind = kind;
        c.has_compute_queue = true;
        c.has_host_visible_device_local = hv_dl;
        c.max_workgroup_invocations = 256;
        c.max_workgroup_size_x = 256;
        c.max_workgroup_count_y = 65535;
        c.max_shared_memory_size = 16384;
        c.max_storage_buffers = 16;
        c.max_push_constants_size = 128;
        c.max_storage_buffer_range = 128u << 20;
        c.max_host_visible_heap_bytes = heap_bytes;
        return c;
    };

    require(select_best_adapter({}, req, kAutoSelectGpu) == -1, "empty adapters");
    const auto cpu = make_good(AdapterKind::cpu, true, 4ULL << 30);
    require(select_best_adapter({cpu}, req, kAutoSelectGpu) == -1, "CPU-only must reject");

    const auto igpu = make_good(AdapterKind::integrated_gpu, true, 2ULL << 30);
    require(select_best_adapter({cpu, igpu}, req, kAutoSelectGpu) == 1, "skip CPU adapter[0]");

    const auto vgpu = make_good(AdapterKind::virtual_gpu, true, 8ULL << 30);
    const auto dgpu = make_good(AdapterKind::discrete_gpu, false, 1ULL << 30);
    require(select_best_adapter({vgpu, dgpu}, req, kAutoSelectGpu) == 1, "prefer hardware GPU over virtual");

    const auto igpu_small = make_good(AdapterKind::integrated_gpu, true, 512ULL << 20);
    const auto igpu_big = make_good(AdapterKind::integrated_gpu, true, 4ULL << 30);
    require(select_best_adapter({dgpu, igpu_small, igpu_big}, req, kAutoSelectGpu) == 2,
            "prefer hv+dl and larger heap");

    auto bad_queue = igpu;
    bad_queue.has_compute_queue = false;
    auto bad_heap = igpu;
    bad_heap.max_host_visible_heap_bytes = 8u << 20;
    auto bad_range = igpu;
    bad_range.max_storage_buffer_range = 8u << 20;
    auto bad_smem = igpu;
    bad_smem.max_shared_memory_size = 512;
    require(select_best_adapter({bad_queue, bad_heap, bad_range, bad_smem}, req, kAutoSelectGpu) == -1,
            "all unqualified must return -1");
    require(select_best_adapter({bad_queue, bad_heap, bad_range, igpu_small}, req, kAutoSelectGpu) == 3,
            "fallback to first qualifying adapter");

    require(select_best_adapter({cpu, igpu}, req, 0) == -1, "explicit CPU index rejected");
    require(select_best_adapter({cpu, igpu}, req, 1) == 1, "explicit valid index accepted");
    require(select_best_adapter({cpu, igpu}, req, 2) == -1, "explicit out-of-range rejected");
    require(select_best_adapter({cpu, igpu}, req, 999) == -1, "explicit huge index rejected");
}

#ifdef LLAMA_MOE_PORTABLE_VULKAN
void test_vulkan_runtime_fallback_and_reclaim(const std::string & dir_path) {
    bool threw = false;
    try {
        portable_moe::VulkanDot bad(portable_moe::Limits{256, 256, 4, 32u << 20}, 999u);
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw, "invalid explicit Vulkan index must fail cleanly");

    constexpr int cols = 256, rows = 256, experts = 4, n = 3;
    const std::string vk_path = dir_path + "/vk-q2k.gguf";
    std::mt19937 rng(789);
    auto sample = [&] { return (int(rng() % 10001) - 5000) * 0.00001f; };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({16u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
    require(ctx && file, "cannot create Vulkan reclaim fixture");
    auto weight = [&](const char * name, int in, int out) {
        auto * w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q2_K, in, out, experts);
        ggml_set_name(w, name);
        std::vector<float> values(size_t(in) * size_t(out) * size_t(experts));
        std::generate(values.begin(), values.end(), sample);
        require(ggml_quantize_chunk(GGML_TYPE_Q2_K, values.data(), w->data, 0, out * experts, in, nullptr) ==
                ggml_nbytes(w), "quantize chunk size");
        gguf_add_tensor(file.get(), w);
        return w;
    };
    auto * up = weight("blk.0.ffn_up_exps.weight", cols, rows);
    auto * gate = weight("blk.0.ffn_gate_exps.weight", cols, rows);
    auto * down = weight("blk.0.ffn_down_exps.weight", rows, cols);
    require(gguf_write_to_file(file.get(), vk_path.c_str(), false), "write Vulkan fixture");

    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, cols);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n);
    auto * u = ggml_mul_mat_id(ctx.get(), up, x, ids);
    auto * g = ggml_mul_mat_id(ctx.get(), gate, x, ids);
    auto * y = ggml_mul_mat_id(ctx.get(), down, ggml_swiglu_split(ctx.get(), g, u), ids);
    std::generate_n(static_cast<float *>(x->data), cols, sample);
    static_cast<int32_t *>(ids->data)[0] = 0;
    static_cast<int32_t *>(ids->data)[1] = 1;
    static_cast<int32_t *>(ids->data)[2] = 2;

    const portable_moe::ExpertIndex idx(vk_path.c_str());
    portable_moe::VulkanExperts gpu;
    auto opt = gpu.configure(idx, {64, 2, 0, false, portable_moe::VulkanMode::overlap});
    require(gpu.enabled(), "VulkanExperts should accept Q2_K fixture");
    portable_moe::Cache cache(idx, opt);

    require(gpu.allocated_bytes() == 0 && gpu.trim_overlap() == 0 && gpu.reclaim() == 0,
            "empty VulkanExperts reclaim must be no-op");

    const auto * usage = gpu.plan(idx.layers.front(), u, g, y);
    if (!usage) {
        require(!gpu.enabled() && gpu.allocated_bytes() == 0 && gpu.counters().errors == 1,
                "failed Vulkan init must cleanly disable and fall back to CPU");
        std::cout << "Vulkan runtime fallback verified (no hardware GPU; clean CPU fallback)\n";
        return;
    }

    require(gpu.allocated_bytes() > 0, "expected active Vulkan staging bytes");
    std::vector<uint32_t> routed{0, 1, 2};
    cache.prepare(0, routed, usage, true);
    require(gpu.execute(idx.layers.front(), cache, x, y), "initial Vulkan execute failed");
    const auto before_reclaim_stats = gpu.counters();
    (void) gpu.trim_overlap();
    const size_t freed = gpu.reclaim();
    require(freed > 0 && gpu.allocated_bytes() == 0 && gpu.enabled(),
            "Vulkan reclaim must release device/staging while preserving mode for re-init");
    require(gpu.reclaim() == 0, "second Vulkan reclaim must be idempotent");

    const auto * usage2 = gpu.plan(idx.layers.front(), u, g, y);
    require(usage2 != nullptr && gpu.allocated_bytes() > 0, "lazy Vulkan re-init after reclaim failed");
    cache.prepare(0, routed, usage2, true);
    require(gpu.execute(idx.layers.front(), cache, x, y), "post-reclaim Vulkan execute failed");
    const auto after_reinit_stats = gpu.counters();
    // Monotonic counter invariant across reclaim + lazy re-init.
    require(after_reinit_stats.submissions > before_reclaim_stats.submissions &&
            after_reinit_stats.waits > before_reclaim_stats.waits &&
            after_reinit_stats.bytes > before_reclaim_stats.bytes,
            "Vulkan counters must remain monotonic across reclaim and lazy re-init");
    require(gpu.reclaim() > 0 && gpu.allocated_bytes() == 0, "final Vulkan reclaim failed");
    std::cout << "Vulkan hardware execute + trim_overlap + reclaim + lazy re-init verified\n";
}

#ifdef MOBI_TEST_HAS_PROVIDER
// End-to-end bound Provider test exercising Vulkan zero-copy UMA BDA with mixed
// Q4_K+Q5_K and Q4_0+Q4_0 layers, pressure trim/reclaim, and concurrent stress.
void test_bound_provider_vulkan_uma_pressure(const std::string & dir_path) {
    constexpr int cols = 512, rows = 256, n_experts = 6, n = 3;
    const std::string path = dir_path + "/bound-vk-mixed.gguf";
    std::mt19937 rng(2027);
    auto sample = [&] { return (int(rng() % 10001) - 5000) * 0.00005f; };

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_w(
        ggml_init({ggml_tensor_overhead() * 16, nullptr, /*no_alloc=*/true}), ggml_free);
    auto make_w = [&](const char * name, int in, int out, ggml_type t) {
        auto * w = ggml_new_tensor_3d(ctx_w.get(), t, in, out, n_experts);
        ggml_set_name(w, name);
        return w;
    };
    ggml_tensor * w0_up   = make_w("blk.0.ffn_up_exps.weight",   cols, rows, GGML_TYPE_Q4_K);
    ggml_tensor * w0_gate = make_w("blk.0.ffn_gate_exps.weight", cols, rows, GGML_TYPE_Q4_K);
    ggml_tensor * w0_down = make_w("blk.0.ffn_down_exps.weight", rows, cols, GGML_TYPE_Q5_K);
    ggml_tensor * w1_up   = make_w("blk.1.ffn_up_exps.weight",   cols, rows, GGML_TYPE_Q4_0);
    ggml_tensor * w1_gate = make_w("blk.1.ffn_gate_exps.weight", cols, rows, GGML_TYPE_Q4_0);
    ggml_tensor * w1_down = make_w("blk.1.ffn_down_exps.weight", rows, cols, GGML_TYPE_Q4_0);

    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> w_buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), ggml_backend_cpu_buffer_type()),
        ggml_backend_buffer_free);
    require(w_buf != nullptr, "failed to allocate mixed Vulkan host weights");

    {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
        require(g != nullptr, "cannot init mixed Vulkan GGUF");
        for (auto * w : {w0_up, w0_gate, w0_down, w1_up, w1_gate, w1_down}) {
            std::vector<float> vals(size_t(w->ne[0]) * size_t(w->ne[1]) * size_t(w->ne[2]));
            std::generate(vals.begin(), vals.end(), sample);
            require(ggml_quantize_chunk(w->type, vals.data(), w->data, 0,
                                        w->ne[1] * w->ne[2], w->ne[0], nullptr) == ggml_nbytes(w),
                    "mixed Vulkan quantize size");
            gguf_add_tensor(g.get(), w);
        }
        require(gguf_write_to_file(g.get(), path.c_str(), false), "cannot write mixed Vulkan GGUF");
    }

    struct VkTestModel final : llama_model {
        explicit VkTestModel(const llama_model_params & p) : llama_model(p) {}
        void load_stats(llama_model_loader &) override {}
        void load_hparams(llama_model_loader &) override {}
        void load_vocab(llama_model_loader &) override {}
        bool load_tensors(llama_model_loader &) override { return true; }
        void load_arch_hparams(llama_model_loader &) override {}
        void load_arch_tensors(llama_model_loader &) override {}
        std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override {
            return nullptr;
        }
    };

    VkTestModel model(llama_model_default_params());
    for (auto * w : {w0_up, w0_gate, w0_down, w1_up, w1_gate, w1_down}) {
        model.tensors_by_name.emplace_back(w->name, w);
    }

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_g(
        ggml_init({16u << 20, nullptr, false}), ggml_free);
    auto * x   = ggml_new_tensor_1d(ctx_g.get(), GGML_TYPE_F32, cols);
    auto * ids = ggml_new_tensor_1d(ctx_g.get(), GGML_TYPE_I32, n);
    std::generate_n(static_cast<float *>(x->data), cols, sample);
    static_cast<int32_t *>(ids->data)[0] = 0;
    static_cast<int32_t *>(ids->data)[1] = 2;
    static_cast<int32_t *>(ids->data)[2] = 5;

    auto build_layer_graph = [&](ggml_tensor * wu, ggml_tensor * wg, ggml_tensor * wd) {
        auto * u = ggml_mul_mat_id(ctx_g.get(), wu, x, ids);
        auto * g = ggml_mul_mat_id(ctx_g.get(), wg, x, ids);
        auto * y = ggml_mul_mat_id(ctx_g.get(), wd, ggml_swiglu_split(ctx_g.get(), g, u), ids);
        auto * gr = ggml_new_graph(ctx_g.get());
        ggml_build_forward_expand(gr, y);
        return std::make_pair(gr, y);
    };
    auto [g0, y0] = build_layer_graph(w0_up, w0_gate, w0_down);
    auto [g1, y1] = build_layer_graph(w1_up, w1_gate, w1_down);

    auto eval_graph = [](ggml_cgraph * gr) {
        auto plan = ggml_graph_plan(gr, 2, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        require(ggml_graph_compute(gr, &plan) == GGML_STATUS_SUCCESS, "mixed Vulkan graph compute failed");
    };

    // CPU reference before binding Provider.
    eval_graph(g0);
    std::vector<float> ref0(static_cast<float *>(y0->data), static_cast<float *>(y0->data) + n * cols);
    eval_graph(g1);
    std::vector<float> ref1(static_cast<float *>(y1->data), static_cast<float *>(y1->data) + n * cols);

    auto check_rel = [&](const float * got, const std::vector<float> & ref, const char * msg) {
        double err = 0, r2 = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = double(got[i]) - ref[i];
            err += d * d;
            r2 += double(ref[i]) * ref[i];
        }
        const double rel = std::sqrt(err / std::max(r2, 1e-12));
        if (!std::isfinite(rel) || rel >= 1e-3) {
            std::cerr << "MISMATCH " << msg << " relL2=" << rel << '\n';
        }
        require(std::isfinite(rel) && rel < 1e-3, msg);
    };

    portable_moe::ProviderOptions opts{};
    opts.cache_mib = 64;
    opts.readers = 2;
    opts.prefetch_limit = 2;
    opts.vulkan = portable_moe::VulkanMode::overlap;

    portable_moe::Provider provider(path.c_str(), opts);
    require(provider.allocated_bytes() == 0, "fresh Vulkan Provider must allocate 0 bytes");
    require(provider.bind(&model) == 6, "Vulkan Provider bind failed");

    ggml_set_f32(y0, -1.0f);
    ggml_set_f32(y1, -1.0f);
    eval_graph(g0);
    eval_graph(g1);
    check_rel(static_cast<float *>(y0->data), ref0, "Provider Vulkan Q4_K+Q5_K parity failed");
    check_rel(static_cast<float *>(y1->data), ref1, "Provider Vulkan Q4_0+Q4_0 parity failed");

    const auto c1 = provider.counters();
    require(c1.errors == 0, "Provider must produce zero read errors");
    if (c1.gpu.fused == 0 && c1.gpu.errors > 0) {
        std::cout << "Bound Vulkan Provider clean CPU fallback verified (no hardware GPU)\n";
        require(provider.reclaim().bytes_after == 0 && provider.allocated_bytes() == 0,
                "CPU fallback Provider reclaim failed");
        return;
    }
    require(c1.gpu.fused >= 2 && c1.gpu.errors == 0,
            "Provider Vulkan must fuse both Q4_K+Q5_K and Q4_0+Q4_0 layers");

    // Pressure trim(moderate), trim(low), reclaim -> 0, and re-warm with parity.
    const auto mod = provider.trim(portable_moe::TrimLevel::moderate);
    require(mod.bytes_before >= mod.bytes_after &&
            mod.bytes_before - mod.bytes_after == mod.reclaimed_bytes, "Vulkan Provider moderate trim");
    const auto low = provider.trim(portable_moe::TrimLevel::low);
    require(low.bytes_before >= low.bytes_after &&
            low.bytes_before - low.bytes_after == low.reclaimed_bytes, "Vulkan Provider low trim");
    const auto rec = provider.reclaim();
    require(rec.bytes_after == 0 && provider.allocated_bytes() == 0,
            "Vulkan Provider reclaim must reach exact 0 bytes");

    ggml_set_f32(y0, -1.0f);
    ggml_set_f32(y1, -1.0f);
    eval_graph(g0);
    eval_graph(g1);
    check_rel(static_cast<float *>(y0->data), ref0, "Post-reclaim Provider Vulkan Q4_K+Q5_K parity failed");
    check_rel(static_cast<float *>(y1->data), ref1, "Post-reclaim Provider Vulkan Q4_0+Q4_0 parity failed");

    // Concurrent compute vs trim/reclaim stress.
    std::atomic<bool> stop{false};
    std::thread trimmer([&]() {
        for (int i = 0; !stop.load(std::memory_order_acquire); ++i) {
            if (i % 3 == 0) (void) provider.trim(portable_moe::TrimLevel::moderate);
            else if (i % 3 == 1) (void) provider.trim(portable_moe::TrimLevel::low);
            else (void) provider.reclaim();
        }
    });
    for (int step = 0; step < 16; ++step) {
        eval_graph(step % 2 == 0 ? g0 : g1);
        check_rel(static_cast<float *>((step % 2 == 0 ? y0 : y1)->data),
                  step % 2 == 0 ? ref0 : ref1,
                  "Concurrent Vulkan Provider compute parity failed");
    }
    stop.store(true, std::memory_order_release);
    trimmer.join();

    const auto final_rec = provider.reclaim();
    require(final_rec.bytes_after == 0 && provider.allocated_bytes() == 0,
            "Final Vulkan Provider reclaim must reach 0 bytes");
    const auto c2 = provider.counters();
    std::cout << "Bound Vulkan Provider Q4_K+Q5_K & Q4_0+Q4_0 verified: fused=" << c2.gpu.fused
              << " upload_bytes=" << c2.gpu.bytes << " max_rel_l2=" << c2.gpu.max_relative_l2 << '\n';
}

// Regression test for lazy-init UMA BDA poisoning:
// Bind Provider with VulkanExperts, run multi-token prefill (n_tokens > 1,
// ggml_cpu_moe_begin warming Cache::slots_) BEFORE the first single-token decode
// fuse_cb call, and also repeat prefill -> decode after pressure reclaim().
// Asserts fused > 0, exact parity, prefill_hits > 0, and upload_bytes == 0
// whenever UMA BDA is enabled on the device.
void test_bound_provider_vulkan_prefill_then_decode_bda(const std::string & dir_path) {
    constexpr int cols = 512, rows = 256, n_experts = 6, n = 3, n_tokens = 8;
    const std::string path = dir_path + "/bound-vk-prefill-decode.gguf";
    std::mt19937 rng(20270102);
    auto sample = [&] { return (int(rng() % 10001) - 5000) * 0.00005f; };

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_w(
        ggml_init({ggml_tensor_overhead() * 16, nullptr, /*no_alloc=*/true}), ggml_free);
    auto make_w = [&](const char * name, int in, int out, ggml_type t) {
        auto * w = ggml_new_tensor_3d(ctx_w.get(), t, in, out, n_experts);
        ggml_set_name(w, name);
        return w;
    };
    ggml_tensor * w0_up   = make_w("blk.0.ffn_up_exps.weight",   cols, rows, GGML_TYPE_Q2_K);
    ggml_tensor * w0_gate = make_w("blk.0.ffn_gate_exps.weight", cols, rows, GGML_TYPE_Q2_K);
    ggml_tensor * w0_down = make_w("blk.0.ffn_down_exps.weight", rows, cols, GGML_TYPE_Q2_K);
    ggml_tensor * w1_up   = make_w("blk.1.ffn_up_exps.weight",   cols, rows, GGML_TYPE_Q4_0);
    ggml_tensor * w1_gate = make_w("blk.1.ffn_gate_exps.weight", cols, rows, GGML_TYPE_Q4_0);
    ggml_tensor * w1_down = make_w("blk.1.ffn_down_exps.weight", rows, cols, GGML_TYPE_Q4_0);

    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> w_buf(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), ggml_backend_cpu_buffer_type()),
        ggml_backend_buffer_free);
    require(w_buf != nullptr, "failed to allocate prefill-decode Vulkan host weights");

    {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
        require(g != nullptr, "cannot init prefill-decode Vulkan GGUF");
        for (auto * w : {w0_up, w0_gate, w0_down, w1_up, w1_gate, w1_down}) {
            std::vector<float> vals(size_t(w->ne[0]) * size_t(w->ne[1]) * size_t(w->ne[2]));
            std::generate(vals.begin(), vals.end(), sample);
            require(ggml_quantize_chunk(w->type, vals.data(), w->data, 0,
                                        w->ne[1] * w->ne[2], w->ne[0], nullptr) == ggml_nbytes(w),
                    "prefill-decode Vulkan quantize size");
            gguf_add_tensor(g.get(), w);
        }
        require(gguf_write_to_file(g.get(), path.c_str(), false), "cannot write prefill-decode GGUF");
    }

    struct VkPrefillModel final : llama_model {
        explicit VkPrefillModel(const llama_model_params & p) : llama_model(p) {}
        void load_stats(llama_model_loader &) override {}
        void load_hparams(llama_model_loader &) override {}
        void load_vocab(llama_model_loader &) override {}
        bool load_tensors(llama_model_loader &) override { return true; }
        void load_arch_hparams(llama_model_loader &) override {}
        void load_arch_tensors(llama_model_loader &) override {}
        std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override {
            return nullptr;
        }
    };

    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_g(
        ggml_init({32u << 20, nullptr, false}), ggml_free);
    // Multi-token prefill inputs: [cols, 1, n_tokens] and [n, n_tokens].
    auto * x_pf   = ggml_new_tensor_3d(ctx_g.get(), GGML_TYPE_F32, cols, 1, n_tokens);
    auto * ids_pf = ggml_new_tensor_2d(ctx_g.get(), GGML_TYPE_I32, n, n_tokens);
    std::generate_n(static_cast<float *>(x_pf->data), cols * n_tokens, sample);
    auto * pf_routes = static_cast<int32_t *>(ids_pf->data);
    for (int t = 0; t < n_tokens; ++t) {
        // Repeat experts {0, 2, 5} across tokens so usage[e] > 1 and mark_hot() admits them.
        pf_routes[t * n + 0] = 0;
        pf_routes[t * n + 1] = 2;
        pf_routes[t * n + 2] = (t < n_tokens - 1) ? 5 : 1;
    }

    // Single-token decode inputs: [cols] and [n], routing to the exact prefill-warmed experts.
    auto * x_dec   = ggml_new_tensor_1d(ctx_g.get(), GGML_TYPE_F32, cols);
    auto * ids_dec = ggml_new_tensor_1d(ctx_g.get(), GGML_TYPE_I32, n);
    std::generate_n(static_cast<float *>(x_dec->data), cols, sample);
    static_cast<int32_t *>(ids_dec->data)[0] = 0;
    static_cast<int32_t *>(ids_dec->data)[1] = 2;
    static_cast<int32_t *>(ids_dec->data)[2] = 5;

    auto build_graph = [&](ggml_tensor * wu, ggml_tensor * wg, ggml_tensor * wd,
                           ggml_tensor * x, ggml_tensor * ids) {
        auto * u = ggml_mul_mat_id(ctx_g.get(), wu, x, ids);
        auto * g = ggml_mul_mat_id(ctx_g.get(), wg, x, ids);
        auto * y = ggml_mul_mat_id(ctx_g.get(), wd, ggml_swiglu_split(ctx_g.get(), g, u), ids);
        auto * gr = ggml_new_graph(ctx_g.get());
        ggml_build_forward_expand(gr, y);
        return std::make_pair(gr, y);
    };
    auto [pf0, y_pf0]   = build_graph(w0_up, w0_gate, w0_down, x_pf, ids_pf);
    auto [pf1, y_pf1]   = build_graph(w1_up, w1_gate, w1_down, x_pf, ids_pf);
    auto [dec0, y_dec0] = build_graph(w0_up, w0_gate, w0_down, x_dec, ids_dec);
    auto [dec1, y_dec1] = build_graph(w1_up, w1_gate, w1_down, x_dec, ids_dec);

    auto eval_graph = [](ggml_cgraph * gr) {
        auto plan = ggml_graph_plan(gr, 2, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        require(ggml_graph_compute(gr, &plan) == GGML_STATUS_SUCCESS, "prefill-decode graph compute failed");
    };

    // CPU reference before binding Provider.
    eval_graph(pf0);
    std::vector<float> ref_pf0(static_cast<float *>(y_pf0->data),
                               static_cast<float *>(y_pf0->data) + size_t(cols) * n * n_tokens);
    eval_graph(pf1);
    std::vector<float> ref_pf1(static_cast<float *>(y_pf1->data),
                               static_cast<float *>(y_pf1->data) + size_t(cols) * n * n_tokens);
    eval_graph(dec0);
    std::vector<float> ref_dec0(static_cast<float *>(y_dec0->data),
                                static_cast<float *>(y_dec0->data) + size_t(cols) * n);
    eval_graph(dec1);
    std::vector<float> ref_dec1(static_cast<float *>(y_dec1->data),
                                static_cast<float *>(y_dec1->data) + size_t(cols) * n);

    auto check_rel = [&](const float * got, const std::vector<float> & ref, const char * msg) {
        double err = 0, r2 = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const double d = double(got[i]) - ref[i];
            err += d * d;
            r2 += double(ref[i]) * ref[i];
        }
        const double rel = std::sqrt(err / std::max(r2, 1e-12));
        if (!std::isfinite(rel) || rel >= 1e-3) {
            std::cerr << "MISMATCH " << msg << " relL2=" << rel << '\n';
        }
        require(std::isfinite(rel) && rel < 1e-3, msg);
    };

    // Test both VulkanMode::fused (with explicit hparams.n_expert_used = n) and
    // VulkanMode::overlap (with hparams.n_expert_used = 0 fallback).
    for (int mode_idx = 0; mode_idx < 2; ++mode_idx) {
        VkPrefillModel model(llama_model_default_params());
        model.hparams.n_expert_used = (mode_idx == 0) ? uint32_t(n) : 0u;
        for (auto * w : {w0_up, w0_gate, w0_down, w1_up, w1_gate, w1_down}) {
            model.tensors_by_name.emplace_back(w->name, w);
        }

        portable_moe::ProviderOptions opts{};
        opts.cache_mib = 64;
        opts.readers = 2;
        opts.prefetch_limit = 2;
        opts.vulkan = (mode_idx == 0) ? portable_moe::VulkanMode::fused : portable_moe::VulkanMode::overlap;

        portable_moe::Provider provider(path.c_str(), opts);
        require(provider.allocated_bytes() == 0, "fresh Provider must allocate 0 bytes before bind");
        require(provider.bind(&model) == 6, "prefill-decode Provider bind failed");

        const auto c_bind = provider.counters();
        const bool cpu_fallback_only = (c_bind.gpu.errors > 0);
        const bool bda_enabled = provider.vulkan_zero_copy_enabled();

        // Phase 1: multi-token prefill BEFORE any decode fuse_cb call.
        ggml_set_f32(y_pf0, -1.0f);
        ggml_set_f32(y_pf1, -1.0f);
        eval_graph(pf0);
        eval_graph(pf1);
        check_rel(static_cast<float *>(y_pf0->data), ref_pf0, "Prefill layer 0 parity failed");
        check_rel(static_cast<float *>(y_pf1->data), ref_pf1, "Prefill layer 1 parity failed");
        const auto c_pf = provider.counters();
        require(c_pf.errors == 0, "Prefill must have zero read errors");
        require(c_pf.prefill_admitted >= 6, "Prefill must warm Cache::slots_ for both layers");
        require(c_pf.gpu.fused == 0, "Multi-token prefill must not invoke decode fuse_cb");

        // Phase 2: single-token decode hitting those prefill-warmed slots.
        ggml_set_f32(y_dec0, -1.0f);
        ggml_set_f32(y_dec1, -1.0f);
        eval_graph(dec0);
        eval_graph(dec1);
        check_rel(static_cast<float *>(y_dec0->data), ref_dec0, "Decode layer 0 parity after prefill failed");
        check_rel(static_cast<float *>(y_dec1->data), ref_dec1, "Decode layer 1 parity after prefill failed");
        const auto c_dec = provider.counters();
        require(c_dec.errors == 0, "Decode after prefill must have zero read errors");
        require(c_dec.prefill_hits >= 6, "Decode must hit prefill-warmed Cache::slots_");

        if (cpu_fallback_only) {
            require(c_dec.gpu.fused == 0 && !bda_enabled, "CPU fallback must not fuse");
            require(provider.reclaim().bytes_after == 0 && provider.allocated_bytes() == 0,
                    "CPU fallback prefill-decode reclaim failed");
            std::cout << "Bound Vulkan Provider prefill-then-decode CPU fallback verified (mode=" << mode_idx << ")\n";
            continue;
        }

        require(c_dec.gpu.fused >= 2 && c_dec.gpu.errors == 0,
                "Decode after prefill must fuse both Q2_K and Q4_0 layers");
        require(c_dec.gpu.max_relative_l2 < 1e-3, "Decode max_relative_l2 exceeded threshold");
        if (bda_enabled) {
            require(c_dec.gpu.bytes == 0,
                    "UMA BDA prefill-then-decode poisoned: upload_bytes must be 0");
            require(c_dec.gpu.zero_copy_dispatches >= c_dec.gpu.fused,
                    "UMA BDA prefill-then-decode must use zero-copy dispatches");
        }

        // Phase 3: full pressure reclaim -> multi-token prefill -> single-token decode.
        // Verifies Provider::prepare() eagerly re-initializes VulkanDot & UMA allocator
        // after reclaim() before prefill can poison Cache::slots_ on CPU heap.
        const auto rec = provider.reclaim();
        require(rec.bytes_after == 0 && provider.allocated_bytes() == 0,
                "Prefill-decode pressure reclaim must reach 0 bytes");

        ggml_set_f32(y_pf0, -1.0f);
        ggml_set_f32(y_pf1, -1.0f);
        eval_graph(pf0);
        eval_graph(pf1);
        check_rel(static_cast<float *>(y_pf0->data), ref_pf0, "Post-reclaim prefill layer 0 parity failed");
        check_rel(static_cast<float *>(y_pf1->data), ref_pf1, "Post-reclaim prefill layer 1 parity failed");

        ggml_set_f32(y_dec0, -1.0f);
        ggml_set_f32(y_dec1, -1.0f);
        eval_graph(dec0);
        eval_graph(dec1);
        check_rel(static_cast<float *>(y_dec0->data), ref_dec0, "Post-reclaim decode layer 0 parity failed");
        check_rel(static_cast<float *>(y_dec1->data), ref_dec1, "Post-reclaim decode layer 1 parity failed");

        const auto c_post = provider.counters();
        require(c_post.errors == 0 && c_post.gpu.errors == 0, "Post-reclaim prefill-decode errors");
        require(c_post.prefill_admitted >= c_dec.prefill_admitted + 6,
                "Post-reclaim prefill must warm Cache::slots_");
        require(c_post.prefill_hits >= c_dec.prefill_hits + 6,
                "Post-reclaim decode must hit prefill-warmed slots");
        require(c_post.gpu.fused >= c_dec.gpu.fused + 2,
                "Post-reclaim decode must fuse both layers");
        require(c_post.gpu.max_relative_l2 < 1e-3, "Post-reclaim max_relative_l2 exceeded threshold");
        if (provider.vulkan_zero_copy_enabled()) {
            require(c_post.gpu.bytes == 0,
                    "Post-reclaim UMA BDA prefill-then-decode poisoned: upload_bytes must be 0");
            require(c_post.gpu.zero_copy_dispatches >= c_post.gpu.fused,
                    "Post-reclaim UMA BDA must use zero-copy dispatches");
        }

        const auto final_rec = provider.reclaim();
        require(final_rec.bytes_after == 0 && provider.allocated_bytes() == 0,
                "Final prefill-decode reclaim must reach 0 bytes");
        std::cout << "Bound Vulkan Provider prefill-then-decode (mode=" << mode_idx
                  << ", bda=" << bda_enabled
                  << ") verified: prefill_hits=" << c_post.prefill_hits
                  << " fused=" << c_post.gpu.fused
                  << " zero_copy_dispatches=" << c_post.gpu.zero_copy_dispatches
                  << " upload_bytes=" << c_post.gpu.bytes
                  << " max_rel_l2=" << c_post.gpu.max_relative_l2 << '\n';
    }
}
#endif
#endif

struct TempDir {
    fs::path dir;
    TempDir() : dir(fs::temp_directory_path() /
        ("moe-portable-pressure-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        require(fs::create_directory(dir), "cannot create temp test directory");
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

} // namespace

int main() {
    try {
        test_shared_slot_cache_eviction();
        test_vulkan_adapter_selection();
        TempDir tmp;
        const std::string mixed_path = (tmp.dir / "mixed.gguf").u8string();
        write_mixed_fixture(mixed_path);
        {
            const portable_moe::ExpertIndex idx(mixed_path.c_str());
            test_cache_trim_and_reclaim_levels(idx);
            test_quiescent_nonzero_trim_cancels_queued_jobs(idx);
            test_cache_concurrent_stress(idx);
        }
#ifdef MOBI_TEST_HAS_PROVIDER
        test_exclusive_reregister_toctou();
        test_bound_provider_end_to_end(tmp.dir.u8string());
#endif
#ifdef LLAMA_MOE_PORTABLE_VULKAN
        ggml_cpu_init();
        test_vulkan_runtime_fallback_and_reclaim(tmp.dir.u8string());
#ifdef MOBI_TEST_HAS_PROVIDER
        test_bound_provider_vulkan_uma_pressure(tmp.dir.u8string());
        test_bound_provider_vulkan_prefill_then_decode_bda(tmp.dir.u8string());
#endif
#endif
        std::cout << "PASS portable_moe pressure trim/reclaim, TOCTOU exclusive lease, bound Provider E2E, and Vulkan adapter selection\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
