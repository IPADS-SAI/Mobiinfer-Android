// Host-only fixtures. LLAMA_TEST_MOE_VULKAN also exercises the actual shaders.
#include "llama-moe-portable/cache.hpp"
#include "llama-moe-portable/placement.hpp"
#include "llama-moe-portable/vulkan/overlap.hpp"
#ifdef LLAMA_MOE_PORTABLE_VULKAN
#include "llama-moe-portable/vulkan_experts.hpp"
#endif

#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <future>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using portable_moe::ExpertIndex;

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

void test_hybrid_mmap() {
    using portable_moe::demand_page_hybrid;
    // Only buffer type identity is needed, independent of any installed device.
    llama_model_params p{};
    auto cpu = reinterpret_cast<ggml_backend_buffer_type_t>(&p);
    llama_model_tensor_buft_override rules[] = {
        {portable_moe::expert_pattern, cpu}, {portable_moe::ple_pattern, cpu}, {}
    };
    p.load_mode = LLAMA_LOAD_MODE_MMAP;
    p.no_host = true;
    p.n_gpu_layers = 999;
    require(!demand_page_hybrid(p, cpu, "Vulkan0"), "ordinary Vulkan mmap");
    p.tensor_buft_overrides = rules;
    require(demand_page_hybrid(p, cpu, "Vulkan0"), "hybrid Vulkan mmap");
    require(!demand_page_hybrid(p, cpu, "HTP0"), "HTP mmap");
    p.n_gpu_layers = 0;
    require(!demand_page_hybrid(p, cpu, "Vulkan0"), "CPU fallback");
    p.n_gpu_layers = 999;
    p.use_extra_bufts = true;
    require(!demand_page_hybrid(p, cpu, "Vulkan0"), "repacked weights");
    p.use_extra_bufts = false;
    p.load_mode = LLAMA_LOAD_MODE_AUTO;
    require(!demand_page_hybrid(p, cpu, "Vulkan0"), "automatic mmap");
    p.load_mode = LLAMA_LOAD_MODE_MMAP;
    rules[1] = {};
    require(!demand_page_hybrid(p, cpu, "Vulkan0"), "unrelated overrides");
}

// Use the GGUF writer for framing, but compute expected block sizes and fill
// patterns independently. These are storage fixtures, not valid inference data.
struct Matrix {
    const char * name;
    int64_t in, out, count;
    ggml_type type;
    size_t bytes_per_expert;
};

const std::vector<Matrix> standard = {
    {"token_embd.weight",         32, 12,  1, GGML_TYPE_F32,  32*12*4},
    {"per_layer_token_embd.weight",32, 14,  1, GGML_TYPE_F16,  32*14*2},
    {"blk.8.ffn_down_exps.weight", 256, 512, 11, GGML_TYPE_Q2_K, 84*512},
    {"blk.8.ffn_gate_up_exps.weight", 512, 512, 11, GGML_TYPE_Q4_0, 18*16*512},
    {"blk.2.ffn_down_exps.weight", 32, 128, 5, GGML_TYPE_F16, 32*128*2},
    {"blk.2.ffn_up_exps.weight", 128, 32, 5, GGML_TYPE_Q4_0, 18*4*32},
    {"blk.2.ffn_gate_inp.weight", 128, 5, 1, GGML_TYPE_F32, 128*5*4},
    {"blk.2.ffn_gate_exps.weight", 128, 32, 5, GGML_TYPE_F16, 128*32*2},
};

uint8_t pattern(std::string_view name, size_t e) {
    uint32_t value = 0;
    for (unsigned char ch : name) value = value * 31 + ch;
    return uint8_t(value + e);
}

void write_fixture(const std::string & path, const std::vector<Matrix> & matrices, bool shard = false) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({8u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
    require(ctx && g, "cannot initialize GGUF writer");
    if (shard) gguf_set_val_u16(g.get(), "split.count", 2);
    for (const auto & m : matrices) {
        auto * t = ggml_new_tensor_3d(ctx.get(), m.type, m.in, m.out, m.count);
        require(t && ggml_nbytes(t) == m.bytes_per_expert * m.count, "fixture dimensions");
        ggml_set_name(t, m.name);
        auto * bytes = static_cast<uint8_t *>(t->data);
        for (int64_t e = 0; e < m.count; ++e) {
            std::fill_n(bytes + m.bytes_per_expert * e, m.bytes_per_expert, pattern(m.name, e));
        }
        gguf_add_tensor(g.get(), t);
    }
    require(gguf_write_to_file(g.get(), path.c_str(), false), "cannot write fixture");
}

void exercise(const ExpertIndex & idx, size_t worker) {
    std::vector<uint8_t> buf(idx.max_expert_bytes + 16, 0xCC), part(idx.max_expert_bytes);
    require(!idx.read_expert(1, 0, buf.data(), idx.max_expert_bytes - 1), "short destination");
    require(!idx.read_projection(1, 0, 1, buf.data(), 8), "short projection destination");
    require(!idx.read_expert(0, 5, buf.data(), buf.size()), "bad expert id");
    require(!idx.read_expert(2, 0, buf.data(), buf.size()), "bad layer");
    require(!idx.read_router(1, buf.data(), buf.size()), "absent router");
    require(idx.read_router(0, buf.data(), buf.size()), "router read");
    require(std::all_of(buf.begin(), buf.begin() + 128*5*4, [](uint8_t v) {
        return v == pattern("blk.2.ffn_gate_inp.weight", 0);
    }), "router bytes");

    std::vector<uint8_t> left(idx.max_expert_bytes + 1, 0xCD), right(left);
    uint8_t *batch[] = {right.data(), left.data()};
    for (const auto &l : idx.layers) {
        require(!idx.read_run(l.index, l.experts-1, batch, 2), "run across tensor boundary");
        require(!idx.read_run(l.index, 0, batch, 0), "empty run");
        for (size_t i=0; i+1<l.experts; ++i) {
            require(idx.read_run(l.index, i, batch, 2), "scattered read");
            for (size_t j=0;j<2;++j) {
                require(idx.read_expert(l.index, i+j, buf.data(), buf.size()), "reference read");
                require(std::equal(buf.begin(),buf.begin()+l.expert_bytes,batch[j]), "run differs");
                require(batch[j][idx.max_expert_bytes]==0xCD, "slot overrun");
            }
        }
    }
    for (size_t i = 0; i < 32; ++i) {
        const auto & layer = idx.layers[(worker + i) % 2];
        const size_t e = (i*3 + worker*11) % layer.experts;
        require(idx.read_expert(layer.index, e, buf.data(), buf.size()), "expert read");
        size_t offset = 0;
        for (size_t p = 0; p < layer.projections.size(); ++p) {
            const auto & pr = layer.projections[p];
            require(offset == pr.packed_offset, "unexpected slot offset");
            require(idx.read_projection(layer.index, e, p, part.data(), part.size()), "projection read");
            require(std::equal(part.begin(), part.begin() + pr.bytes, buf.begin() + offset), "read disagreement");
            const uint8_t value = pattern(pr.name, e);
            require(std::all_of(part.begin(), part.begin() + pr.bytes, [value](uint8_t v) {
                return v == value;
            }), "wrong bytes");
            offset += pr.bytes;
        }
        require(offset == layer.expert_bytes && buf[idx.max_expert_bytes] == 0xCC, "slot extent");
    }
}

void cache_test(const ExpertIndex & idx) {
    using portable_moe::Cache;
    try {
        Cache invalid(idx, {1, 2, 2});
        throw std::runtime_error("accepted insufficient expert budget");
    } catch (const std::invalid_argument &) {}

    for (const size_t readers : {0u, 1u, 4u}) {
        Cache cache(idx, {4, readers, 2, readers == 4});
        std::vector<int64_t> usage(idx.max_experts);
        usage[0] = 3;
        usage[1] = 5;
        usage[2] = 2;
        cache.prepare(0, {0, 1, 2}, usage.data(), false);
        require(cache.counters().prefill_admitted >= 2, "hot prefill did not warm slots");
        cache.prepare(0, {1, 0}, usage.data(), true);
        require(cache.counters().prefill_hits == 2, "hot prefill did not survive transition");
        cache.prefetch(1, {8, 4});
        require(cache.counters().predictions == (readers ? 2u : 0u), "prefetch limit");
        const std::vector<uint32_t> all{8, 0, 10, 7, 2, 3, 4, 1, 9, 5, 6};
        cache.prepare(1, all, usage.data(), true);
        std::vector<std::future<void>> consumers;
        for (auto id : all) {
            consumers.push_back(std::async(std::launch::async, [&cache, &idx, id] {
                const uint8_t * data = cache.get(id);
                require(data, "missing concurrent read");
                for (const auto & p : idx.layers[1].projections) {
                    require(data[p.packed_offset] == pattern(p.name, id), "stale prediction");
                }
            }));
        }
        for (auto & consumer : consumers) consumer.get();
        require(cache.counters().merged_experts > 0, "no run coalescing");

        // Alternate layers with different expert counts and physical layouts.
        // Include one-element routes, prefill unions larger than the cache,
        // and wrong predictions that may still be reading on the next layer.
        std::mt19937 rng(837);
        for (size_t n = 0; n < 256; ++n) {
            const auto & layer = idx.layers[n % 2];
            std::vector<uint32_t> ids;
            for (uint32_t i = 0; i < layer.experts; ++i) {
                usage[i] = rng() % 3;
                if (usage[i]) ids.push_back(i);
            }
            if (ids.empty()) ids.push_back(0);
            cache.prepare(layer.index, ids, usage.data(), n % 5 != 0);
            cache.prefetch((n + 1) % 2, {1, 0, 2});
            require(!cache.get(uint32_t(idx.max_experts)), "unselected expert");
            for (auto id : ids) {
                const auto * data = cache.get(id);
                require(data, "expert not ready");
                for (const auto & p : layer.projections) {
                    require(data[p.packed_offset] == pattern(p.name, id) &&
                            data[p.packed_offset + p.bytes - 1] == pattern(p.name, id),
                            "wrong resident data");
                }
            }
        }
        const auto s = cache.counters();
        require(s.errors == 0 && s.selected == s.demand + s.useful + s.hits, "invalid accounting");
    }
}

// Exercise the same partition and output scatter as the Vulkan executor.
// No GPU, Vulkan SDK, or driver is required.
void test_overlap() {
    portable_moe::OverlapPolicy policy;
    const auto even = [](uint32_t id) { return id % 2 == 0; };
    const auto never = [](uint32_t) {
        throw std::runtime_error("unexpected scratch allocation");
        return false;
    };
    int32_t invalid[] = {0, -1, 2};
    require(!policy.choose(nullptr, 2, 3, even, never), "null route");
    require(!policy.choose(invalid, 1, 3, even, never), "single route");
    require(!policy.choose(invalid, 3, 3, even, never), "masked route");
    invalid[1] = 3;
    require(!policy.choose(invalid, 3, 3, even, never), "expert out of bounds");
    require(!policy.choose(invalid, 257, 3, even, never), "too many ranks");

    constexpr int32_t ids[] = {4, 0, 2, 0, 3, 4, 1, 3};
    require(!policy.choose(ids, 8, 5, even, [](uint32_t) { return false; }), "single batch on allocation failure");
    // Include all ready, none ready, and all partial masks. Repeated expert
    // IDs must keep distinct occurrences and retain their router ranks.
    for (uint32_t mask = 0; mask < 32; ++mask) {
        const auto ready = [mask](uint32_t id) { return (mask & (1u << id)) != 0; };
        unsigned allocations = 0;
        const auto split = policy.choose(ids, 8, 5, ready, [&](uint32_t n) {
            ++allocations;
            return n == 8;
        });
        if (mask == 0 || mask == 31) {
            require(!split && !allocations, "uniform readiness must skip overlap");
            continue;
        }
        require(split && split < 8 && allocations == 1, "partial readiness must split");
        std::array<int32_t, 8> restored{};
        for (uint32_t i = 0; i < 8; ++i) {
            const auto rank = policy.rank(i);
            require(rank < 8 && ready(ids[rank]) == (i < split), "wrong wave membership");
            if (i && i != split) require(policy.rank(i - 1) < rank, "unstable wave ordering");
            restored[rank] = ids[rank] + 1;
        }
        for (size_t i = 0; i < 8; ++i) require(restored[i] == ids[i] + 1, "router rank scatter");
    }
    std::array<int32_t, 256> full{};
    full[0] = 1;
    require(policy.choose(full.data(), 256, 2, even, [](uint32_t) { return true; }) == 255 &&
            policy.rank(255) == 0 && policy.rank(254) == 255, "maximal split");
}

void test(const std::string & path) {
    write_fixture(path, standard);
    {
        const ExpertIndex idx(path.c_str());
        require(idx.resident_bytes==32*12*4+128*5*4, "resident set excludes externalized projections");
        require(idx.layers.size() == 2 && idx.max_experts == 11, "layer/expert count");
        require(idx.max_expert_bytes == 84*512 + 18*16*512, "slot bytes");
        require(idx.layers[0].index == 0 && idx.layers[0].block == 2 && idx.layers[1].block == 8, "block mapping");
        require(idx.layers[0].router && !idx.layers[1].router, "router discovery");
        require(idx.layers[1].projections[0].part == "gate_up", "fused projection");
        size_t l, p;
        require(idx.find("blk.8.ffn_down_exps.weight", l, p) && l == 1 && p == 1, "name lookup");
        require(!idx.find("blk.0.ffn_down_exps.weight", l, p), "unknown tensor");
        std::vector<std::future<void>> readers;
        for (size_t i = 0; i < 8; ++i) {
            readers.push_back(std::async(std::launch::async, [&idx, i] { exercise(idx, i); }));
        }
        for (auto & reader : readers) reader.get();
        cache_test(idx);
    }
    const auto reject = [&](const char * reason) {
        try {
            ExpertIndex invalid(path.c_str());
        } catch (const std::runtime_error & e) {
            std::cout << "rejected " << reason << " (" << e.what() << ")\n";
            return;
        }
        throw std::runtime_error(std::string("accepted ") + reason);
    };
    const auto file = fs::u8path(path);
    fs::resize_file(file, fs::file_size(file) - 1);
    reject("truncation");
    write_fixture(path, standard, true);
    reject("shard");
    auto m = standard;
    m.pop_back();
    write_fixture(path, m);
    reject("missing gate");
    m.push_back({"blk.2.ffn_gate_exps.weight", 128, 36, 5, GGML_TYPE_F16, 128*36*2});
    write_fixture(path, m);
    reject("inconsistent shapes");
    m = standard;
    m.push_back({"blk.8.ffn_up_exps.weight", 512, 256, 11, GGML_TYPE_Q4_0, 18*16*256});
    write_fixture(path, m);
    reject("mixed fused/split");
    write_fixture(path, {standard.front()});
    reject("no experts");
}

#ifdef LLAMA_MOE_PORTABLE_VULKAN
// Compare every output against a normal GGML CPU graph, including repeated
// expert IDs, cache reuse, non-power-of-two block counts, and both staged and
// zero-copy UMA BDA paths in the original rank order after a split.
void test_vulkan(const std::string & path, ggml_type up_type, ggml_type down_type,
                 int cols, int rows, bool use_uma_allocator = false) {
    constexpr int experts = 4, n = 3;
    std::mt19937 rng(456);
    auto sample = [&] { return (int(rng() % 10001) - 5000) * 0.00001f; };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({48u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
    require(ctx && file, "cannot create Vulkan fixture");
    auto weight = [&](const char * name, int in, int out, ggml_type type) {
        auto * w = ggml_new_tensor_3d(ctx.get(), type, in, out, experts);
        ggml_set_name(w, name);
        std::vector<float> values(size_t(in) * size_t(out) * size_t(experts));
        std::generate(values.begin(), values.end(), sample);
        require(ggml_quantize_chunk(type, values.data(), w->data, 0, out * experts, in, nullptr) ==
                ggml_nbytes(w), "invalid quantized extent");
        gguf_add_tensor(file.get(), w);
        return w;
    };
    auto * up = weight("blk.0.ffn_up_exps.weight", cols, rows, up_type);
    auto * gate = weight("blk.0.ffn_gate_exps.weight", cols, rows, up_type);
    auto * down = weight("blk.0.ffn_down_exps.weight", rows, cols, down_type);
    require(gguf_write_to_file(file.get(), path.c_str(), false), "cannot write Vulkan fixture");
    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, cols);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n);
    auto * u = ggml_mul_mat_id(ctx.get(), up, x, ids);
    auto * g = ggml_mul_mat_id(ctx.get(), gate, x, ids);
    auto * y = ggml_mul_mat_id(ctx.get(), down, ggml_swiglu_split(ctx.get(), g, u), ids);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    auto plan = ggml_graph_plan(graph, 2, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();

    const ExpertIndex idx(path.c_str());
    const auto & layer = idx.layers.front();
    portable_moe::VulkanExperts gpu;
    auto opt = gpu.configure(idx, {64, 2, 0, false, portable_moe::VulkanMode::overlap});
    require(gpu.enabled(), "VulkanExperts should accept supported quant pair");
    portable_moe::Cache cache(idx, opt, use_uma_allocator ? gpu.allocator_proxy() : nullptr);
    double worst = 0;
    std::vector<double> step_l2;
    step_l2.reserve(12);
    for (int step = 0; step < 12; ++step) {
        std::generate_n(static_cast<float *>(x->data), cols, sample);
        auto * route = static_cast<int32_t *>(ids->data);
        for (int i = 0; i < n; ++i) route[i] = (i + step) % experts;
        if (step % 3 == 2) route[1] = route[2];
        require(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS, "CPU reference failed");
        auto * result = static_cast<float *>(y->data);
        std::vector<float> expected(result, result + n * cols);
        ggml_set_f32(y, -1.f);
        const auto * usage = gpu.plan(layer, u, g, y);
        require(usage, "unexpected Vulkan rejection");
        std::vector<uint32_t> routed;
        for (int i = 0; i < experts; ++i) if (usage[i]) routed.push_back(i);
        cache.prepare(0, routed, usage, true);
        require(gpu.execute(layer, cache, x, y), "Vulkan execution failed");
        double err = 0, ref = 0;
        for (int i = 0; i < n * cols; ++i) {
            const double delta = double(expected[i]) - result[i];
            err += delta * delta;
            ref += double(expected[i]) * expected[i];
        }
        const double relative = std::sqrt(err / std::max(ref, 1e-12));
        if (!std::isfinite(relative) || relative >= 5e-3) {
            std::cerr << "MISMATCH " << ggml_type_name(up_type) << "+" << ggml_type_name(down_type)
                      << " " << cols << "x" << rows << " step=" << step << " relL2=" << relative << '\n';
        }
        // Individual steps may occasionally cross a 1-ULP SiLU->Q8 rounding boundary (~1e-3);
        // median across steps must remain < 1e-4 (typically ~1e-7) to prove bit-exact dot parity.
        require(std::isfinite(relative) && relative < 5e-3, "Vulkan disagrees with CPU (rel L2 >= 5e-3)");
        step_l2.push_back(relative);
        worst = std::max(worst, relative);
    }
    std::sort(step_l2.begin(), step_l2.end());
    const double median = step_l2[step_l2.size() / 2];
    require(median < 1e-4, "Vulkan median rel L2 >= 1e-4");
    const auto stats = gpu.counters();
    if (use_uma_allocator && gpu.zero_copy_enabled()) {
        require(stats.bytes == 0, "UMA zero-copy path must upload 0 staging bytes");
    }
    std::cout << ggml_type_name(up_type) << "+" << ggml_type_name(down_type)
              << (use_uma_allocator ? " [UMA]" : " [STG]")
              << " " << cols << "x" << rows
              << " fused=" << stats.fused << " split=" << stats.split
              << " upload_bytes=" << stats.bytes
              << " median/worst relative L2=" << median << "/" << worst << '\n';
}

// Regression test: eager VulkanDot + UMA BDA init before prefill warms Cache::slots_
// prevents CPU-heap slot poisoning on subsequent decode fuse dispatches.
void test_vulkan_prefill_then_decode_uma(const std::string & path) {
    constexpr int cols = 512, rows = 256, experts = 4, n = 3;
    std::mt19937 rng(9876);
    auto sample = [&] { return (int(rng() % 10001) - 5000) * 0.00002f; };
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({32u << 20, nullptr, false}), ggml_free);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
    require(ctx && file, "cannot create prefill-then-decode Vulkan fixture");
    auto weight = [&](const char * name, int in, int out, ggml_type type) {
        auto * w = ggml_new_tensor_3d(ctx.get(), type, in, out, experts);
        ggml_set_name(w, name);
        std::vector<float> values(size_t(in) * size_t(out) * size_t(experts));
        std::generate(values.begin(), values.end(), sample);
        require(ggml_quantize_chunk(type, values.data(), w->data, 0, out * experts, in, nullptr) ==
                ggml_nbytes(w), "invalid quantized extent");
        gguf_add_tensor(file.get(), w);
        return w;
    };
    auto * up = weight("blk.0.ffn_up_exps.weight", cols, rows, GGML_TYPE_Q2_K);
    auto * gate = weight("blk.0.ffn_gate_exps.weight", cols, rows, GGML_TYPE_Q2_K);
    auto * down = weight("blk.0.ffn_down_exps.weight", rows, cols, GGML_TYPE_Q2_K);
    require(gguf_write_to_file(file.get(), path.c_str(), false), "cannot write prefill-then-decode fixture");

    auto * x = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, cols);
    auto * ids = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, n);
    std::generate_n(static_cast<float *>(x->data), cols, sample);
    static_cast<int32_t *>(ids->data)[0] = 0;
    static_cast<int32_t *>(ids->data)[1] = 1;
    static_cast<int32_t *>(ids->data)[2] = 2;

    auto * u = ggml_mul_mat_id(ctx.get(), up, x, ids);
    auto * g = ggml_mul_mat_id(ctx.get(), gate, x, ids);
    auto * y = ggml_mul_mat_id(ctx.get(), down, ggml_swiglu_split(ctx.get(), g, u), ids);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, y);
    auto plan = ggml_graph_plan(graph, 2, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    require(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS, "CPU reference failed");
    std::vector<float> expected(static_cast<float *>(y->data), static_cast<float *>(y->data) + n * cols);

    const ExpertIndex idx(path.c_str());
    const auto & layer = idx.layers.front();
    portable_moe::VulkanExperts gpu;
    auto opt = gpu.configure(idx, {64, 2, 0, false, portable_moe::VulkanMode::fused});
    require(gpu.enabled(), "VulkanExperts should enable fused mode");
    portable_moe::Cache cache(idx, opt, gpu.allocator_proxy());
    require(gpu.ensure_device(n), "eager VulkanDot initialization failed");

    // Simulate multi-token prefill warming Cache::slots_ BEFORE first decode plan().
    std::vector<int64_t> prefill_usage{4, 3, 2, 0};
    cache.prepare(0, {0, 1, 2}, prefill_usage.data(), /*decode=*/false);
    for (uint32_t e : {0u, 1u, 2u}) {
        require(cache.get(e) != nullptr, "prefill slot read failed");
    }
    require(cache.counters().prefill_admitted == 3, "prefill must warm all 3 repeated experts");

    // Now run first decode hitting the exact prefill-warmed slots.
    ggml_set_f32(y, -1.f);
    const auto * usage = gpu.plan(layer, u, g, y);
    require(usage != nullptr, "decode plan rejected");
    std::vector<uint32_t> routed;
    for (int i = 0; i < experts; ++i) if (usage[i]) routed.push_back(i);
    cache.prepare(0, routed, usage, /*decode=*/true);
    require(cache.counters().prefill_hits == 3, "decode must reuse prefill-warmed slots");
    require(gpu.execute(layer, cache, x, y), "decode execute failed");

    double err = 0, ref = 0;
    const auto * got = static_cast<const float *>(y->data);
    for (int i = 0; i < n * cols; ++i) {
        const double d = double(expected[i]) - got[i];
        err += d * d;
        ref += double(expected[i]) * expected[i];
    }
    const double rel = std::sqrt(err / std::max(ref, 1e-12));
    require(std::isfinite(rel) && rel < 5e-3, "prefill-then-decode Vulkan parity failed");

    const auto stats = gpu.counters();
    require(stats.fused == 1 && stats.errors == 0, "expected 1 clean fused dispatch");
    if (gpu.zero_copy_enabled()) {
        require(stats.bytes == 0 && stats.zero_copy_dispatches >= 1,
                "UMA BDA prefill-then-decode must upload 0 bytes");
    }
    std::cout << "prefill-then-decode Q2_K+Q2_K [UMA=" << gpu.zero_copy_enabled()
              << "] prefill_hits=" << cache.counters().prefill_hits
              << " fused=" << stats.fused << " upload_bytes=" << stats.bytes
              << " zero_copy_dispatches=" << stats.zero_copy_dispatches
              << " relL2=" << rel << '\n';
}
#endif

struct Fixture {
    fs::path dir;
    Fixture() : dir(fs::temp_directory_path() /
        ("moe-index-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        require(fs::create_directory(dir), "could not create an isolated test directory");
    }
    ~Fixture() {
        std::error_code ec;
        fs::remove(dir / "sample.gguf", ec);
        fs::remove(dir, ec);
    }
};
} // namespace

int main() {
    try {
        test_hybrid_mmap();
        test_overlap();
        Fixture f;
        const auto path = (f.dir / "sample.gguf").u8string();
        test(path);
#ifdef LLAMA_MOE_PORTABLE_VULKAN
        ggml_cpu_init();
        const std::pair<ggml_type, ggml_type> pairs[] = {
            {GGML_TYPE_Q2_K, GGML_TYPE_Q2_K},
            {GGML_TYPE_Q2_K, GGML_TYPE_Q3_K},
            {GGML_TYPE_Q3_K, GGML_TYPE_Q3_K},
            {GGML_TYPE_Q4_K, GGML_TYPE_Q4_K},
            {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K},
            {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K},
            {GGML_TYPE_Q4_0, GGML_TYPE_Q4_0},
            {GGML_TYPE_Q4_0, GGML_TYPE_Q4_K},
            {GGML_TYPE_Q4_K, GGML_TYPE_Q4_0},
        };
        for (const auto & pr : pairs) {
            test_vulkan(path, pr.first, pr.second, 256, 256, false);
            test_vulkan(path, pr.first, pr.second, 768, 512, false);
            test_vulkan(path, pr.first, pr.second, 768, 768, true);
        }
        // Exercise blocks=6 (1536 -> PARTS=4 in choose_layout) on both staged and UMA BDA paths.
        test_vulkan(path, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 1536, 512, false);
        test_vulkan(path, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, 1536, 512, true);
        test_vulkan(path, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, 1536, 512, true);
        test_vulkan_prefill_then_decode_uma(path);
#endif
        std::cout << "PASS decode overlap, split+fused, F32/F16/Q4_0/Q2_K, 8 readers x 32 rounds, "
                     "768 mixed cache plans, 6 invalid files\n";
    } catch (const std::exception & e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
