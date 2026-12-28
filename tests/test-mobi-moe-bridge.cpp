// Host unit tests for mobi_moe::expert_store and mobi_moe::expert_executor
// (SDCPP MoE bridge runtime). No SDCPP checkout, Android SDK, or DSP required.

#include "expert_executor.h"
#include "expert_store.h"
#include "sd_moe_abi.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(expr) do { \
    if (!(expr)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        std::abort(); \
    } \
} while (0)
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace fs = std::filesystem;

static fs::path make_unique_temp_dir() {
#if defined(_WIN32)
    std::random_device rd;
    std::mt19937_64 rng(rd());
    const fs::path base = fs::temp_directory_path();
    for (int attempt = 0; attempt < 100; ++attempt) {
        const fs::path candidate = base / ("test-mobi-moe-bridge-" + std::to_string(rng()));
        std::error_code ec;
        if (fs::create_directory(candidate, ec) && !ec) {
            return candidate;
        }
    }
    CHECK(false && "failed to create unique temp dir");
    return {};
#else
    std::string tmpl = (fs::temp_directory_path() / "test-mobi-moe-bridge-XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char * created = ::mkdtemp(buf.data());
    CHECK(created != nullptr);
    return fs::path(created);
#endif
}

static uint32_t test_crc32(const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= bytes[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

// Reference F32 SwiGLU routed FFN: Y[t] = sum_r w[r,t] * down_e(SiLU(gate_e(X[t])) * up_e(X[t]))
static void reference_moe_f32(
        const std::vector<float> & gate, // [E, F, H]
        const std::vector<float> & up,   // [E, F, H]
        const std::vector<float> & down, // [E, H, F]
        int H, int F, int E, int K, int T,
        const std::vector<float> & x,    // [T, H]
        const std::vector<int32_t> & ids,// [T, K]
        const std::vector<float> & w,    // [T, K]
        std::vector<float> & y_out) {    // [T, H]
    y_out.assign(static_cast<size_t>(T * H), 0.0f);
    std::vector<float> act(static_cast<size_t>(F));
    (void) E;
    for (int t = 0; t < T; ++t) {
        const float * xt = x.data() + static_cast<size_t>(t * H);
        float * yt = y_out.data() + static_cast<size_t>(t * H);
        for (int r = 0; r < K; ++r) {
            const int e = ids[static_cast<size_t>(t * K + r)];
            const float wr = w[static_cast<size_t>(t * K + r)];
            const float * g_e = gate.data() + static_cast<size_t>(e * F * H);
            const float * u_e = up.data()   + static_cast<size_t>(e * F * H);
            const float * d_e = down.data() + static_cast<size_t>(e * H * F);
            for (int f = 0; f < F; ++f) {
                double sg = 0.0, su = 0.0;
                for (int h = 0; h < H; ++h) {
                    sg += static_cast<double>(g_e[f * H + h]) * xt[h];
                    su += static_cast<double>(u_e[f * H + h]) * xt[h];
                }
                act[static_cast<size_t>(f)] = silu(static_cast<float>(sg)) * static_cast<float>(su);
            }
            for (int h = 0; h < H; ++h) {
                double sd = 0.0;
                for (int f = 0; f < F; ++f) {
                    sd += static_cast<double>(d_e[h * F + f]) * act[static_cast<size_t>(f)];
                }
                yt[h] += wr * static_cast<float>(sd);
            }
        }
    }
}

static float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    CHECK(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK(std::isfinite(a[i]));
        CHECK(std::isfinite(b[i]));
        const float err = std::fabs(a[i] - b[i]);
        CHECK(std::isfinite(err));
        if (err > m) m = err;
    }
    return m;
}

static sd_moe_layer_v1 make_layer_spec(
        uint64_t gen,
        const char * path,
        const char * down_name,
        int H, int F, int E, int K,
        uint32_t dtype) {
    sd_moe_layer_v1 s{};
    s.abi_version = SD_MOE_ABI_VERSION;
    s.struct_bytes = sizeof(sd_moe_layer_v1);
    s.generation = gen;
    s.component = "conditioner";
    s.component_len = static_cast<uint32_t>(std::strlen(s.component));
    s.layer_path = path;
    s.layer_path_len = static_cast<uint32_t>(std::strlen(path));
    s.down_tensor_name = down_name;
    s.down_tensor_name_len = static_cast<uint32_t>(std::strlen(down_name));
    s.hidden = static_cast<uint32_t>(H);
    s.intermediate = static_cast<uint32_t>(F);
    s.num_experts = static_cast<uint32_t>(E);
    s.top_k = static_cast<uint32_t>(K);
    s.layout = SD_MOE_LAYOUT_SEPARATE_GATE_UP_DOWN;
    s.activation = SD_MOE_ACT_SWIGLU;
    s.weight_apply = SD_MOE_WEIGHT_APPLY_AFTER_DOWN;
    s.gate_dtype = dtype;
    s.up_dtype = dtype;
    s.down_dtype = dtype;
    return s;
}

static sd_moe_call_v1 make_call(
        uint64_t req_id, uint64_t gen, uint64_t handle,
        int H, int K, int T,
        const std::vector<float> & x,
        const std::vector<int32_t> & ids,
        const std::vector<float> & w,
        std::vector<float> & y) {
    sd_moe_call_v1 c{};
    c.abi_version = SD_MOE_ABI_VERSION;
    c.struct_bytes = sizeof(sd_moe_call_v1);
    c.request_id = req_id;
    c.generation = gen;
    c.layer_handle = handle;
    c.rows = static_cast<uint32_t>(T);
    c.hidden = static_cast<uint32_t>(H);
    c.top_k = static_cast<uint32_t>(K);
    c.x = x.data();
    c.logical_ids = ids.data();
    c.weights = w.data();
    c.y = y.data();
    c.x_bytes = x.size() * sizeof(float);
    c.ids_bytes = ids.size() * sizeof(int32_t);
    c.weights_bytes = w.size() * sizeof(float);
    c.y_bytes = y.size() * sizeof(float);
    return c;
}

static std::string write_file_backed_pack(
        const fs::path & dir,
        const std::vector<float> & gate,
        const std::vector<float> & up,
        const std::vector<float> & down,
        int H, int F, int E, int K,
        bool reverse_order) {
    fs::create_directories(dir);
    const size_t gate_bpe = static_cast<size_t>(H * F) * sizeof(float);
    const size_t up_bpe   = static_cast<size_t>(H * F) * sizeof(float);
    const size_t down_bpe = static_cast<size_t>(F * H) * sizeof(float);
    const size_t stride   = gate_bpe + up_bpe + down_bpe;

    std::vector<int32_t> pos_to_logical(static_cast<size_t>(E));
    for (int p = 0; p < E; ++p) {
        pos_to_logical[static_cast<size_t>(p)] = reverse_order ? (E - 1 - p) : p;
    }

    std::vector<uint32_t> g_crc, u_crc, d_crc;
    {
        std::ofstream ofs(dir / "layer_000.bin", std::ios::binary);
        for (int p = 0; p < E; ++p) {
            const int l = pos_to_logical[static_cast<size_t>(p)];
            const char * gp = reinterpret_cast<const char *>(gate.data() + static_cast<size_t>(l * F * H));
            const char * up_p = reinterpret_cast<const char *>(up.data() + static_cast<size_t>(l * F * H));
            const char * dp = reinterpret_cast<const char *>(down.data() + static_cast<size_t>(l * H * F));
            ofs.write(gp, static_cast<std::streamsize>(gate_bpe));
            ofs.write(up_p, static_cast<std::streamsize>(up_bpe));
            ofs.write(dp, static_cast<std::streamsize>(down_bpe));
            g_crc.push_back(test_crc32(gp, gate_bpe));
            u_crc.push_back(test_crc32(up_p, up_bpe));
            d_crc.push_back(test_crc32(dp, down_bpe));
        }
    }

    nlohmann::json manifest = {
        {"schema_version", 1},
        {"experts_kind", "sdcpp_moe_gguf"},
        {"layout", "layer_major_expert"},
        {"pack_id", "test-llada2-pack"},
        {"model", {{"arch", "conditioner"}, {"expert_count", E}, {"expert_used_count", K}}},
        {"entries", nlohmann::json::array({
            {
                {"layer", 0}, {"sdcpp_component", "conditioner"},
                {"sdcpp_layer_path", "model.layers.0.mlp"},
                {"tensor_name", "blk.0.ffn_gate_exps.weight"},
                {"source_tensor_name", "model.layers.0.mlp.experts.gate_proj.weight"},
                {"tensor_family", "ffn_gate_exps"},
                {"quant_type", "F32"}, {"shape", {H, F, E}},
                {"repacked_file", "layer_000.bin"}, {"repacked_offset", 0},
                {"exact_byte_length", gate_bpe * E}, {"bytes_per_expert", gate_bpe},
                {"expert_stride", stride}, {"expert_count", E},
            },
            {
                {"layer", 0}, {"sdcpp_component", "conditioner"},
                {"sdcpp_layer_path", "model.layers.0.mlp"},
                {"tensor_name", "blk.0.ffn_up_exps.weight"},
                {"source_tensor_name", "model.layers.0.mlp.experts.up_proj.weight"},
                {"tensor_family", "ffn_up_exps"},
                {"quant_type", "F32"}, {"shape", {H, F, E}},
                {"repacked_file", "layer_000.bin"}, {"repacked_offset", gate_bpe},
                {"exact_byte_length", up_bpe * E}, {"bytes_per_expert", up_bpe},
                {"expert_stride", stride}, {"expert_count", E},
            },
            {
                {"layer", 0}, {"sdcpp_component", "conditioner"},
                {"sdcpp_layer_path", "model.layers.0.mlp"},
                {"tensor_name", "blk.0.ffn_down_exps.weight"},
                {"source_tensor_name", "model.layers.0.mlp.experts.down_proj.weight"},
                {"tensor_family", "ffn_down_exps"},
                {"quant_type", "F32"}, {"shape", {F, H, E}},
                {"repacked_file", "layer_000.bin"}, {"repacked_offset", gate_bpe + up_bpe},
                {"exact_byte_length", down_bpe * E}, {"bytes_per_expert", down_bpe},
                {"expert_stride", stride}, {"expert_count", E},
            }
        })},
        {"entry_checksums", {
            {"model.layers.0.mlp.experts.gate_proj.weight", g_crc},
            {"model.layers.0.mlp.experts.up_proj.weight", u_crc},
            {"model.layers.0.mlp.experts.down_proj.weight", d_crc},
        }}
    };
    if (reverse_order) {
        manifest["expert_order"] = {
            {"format", "dpsk-pack-order-v1"},
            {"orders", {{"0", pos_to_logical}}}
        };
    }

    const fs::path mpath = dir / "manifest.json";
    std::ofstream mfs(mpath);
    mfs << manifest.dump(2);
    return mpath.string();
}

static void test_file_backed_strategies_and_recovery() {
    constexpr int H = 32;
    constexpr int F = 64;
    constexpr int E = 32;
    constexpr int K = 8;
    constexpr int T = 37;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> wdist(-0.25f, 0.25f);
    std::vector<float> gate(static_cast<size_t>(E * F * H));
    std::vector<float> up(static_cast<size_t>(E * F * H));
    std::vector<float> down(static_cast<size_t>(E * H * F));
    for (auto & v : gate) v = wdist(rng);
    for (auto & v : up)   v = wdist(rng);
    for (auto & v : down) v = wdist(rng);

    std::vector<float> x(static_cast<size_t>(T * H));
    for (auto & v : x) v = wdist(rng);

    std::vector<int32_t> ids(static_cast<size_t>(T * K));
    std::vector<float> w(static_cast<size_t>(T * K));
    std::vector<uint8_t> seen(static_cast<size_t>(E), 0);
    for (int t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (int r = 0; r < K; ++r) {
            const int eid = (t * 3 + r) % E;
            ids[static_cast<size_t>(t * K + r)] = eid;
            seen[static_cast<size_t>(eid)] = 1;
            const float wr = 0.1f + 0.05f * static_cast<float>(r + 1);
            w[static_cast<size_t>(t * K + r)] = wr;
            sum += wr;
        }
        for (int r = 0; r < K; ++r) {
            w[static_cast<size_t>(t * K + r)] /= sum;
        }
    }
    const uint64_t unique_count = static_cast<uint64_t>(std::count(seen.begin(), seen.end(), uint8_t{1}));

    std::vector<float> ref_y;
    reference_moe_f32(gate, up, down, H, F, E, K, T, x, ids, w, ref_y);

    const fs::path tmp = make_unique_temp_dir();
    std::error_code ec;

    // File-backed pack with reversed expert_order bijection + IEEE CRC32.
    const std::string mpath = write_file_backed_pack(tmp / "pack", gate, up, down, H, F, E, K, /*reverse_order=*/true);
    std::string err;
    auto store = mobi_moe::expert_store::from_manifest(mpath, &err);
    CHECK(store != nullptr);

    struct Case {
        const char * name;
        uint32_t max_slots;
        uint32_t max_tile_rows;
        mobi_moe::batch_strategy strategy;
        bool check_single_load_per_unique;
    };
    const Case cases[] = {
        {"full-resident",      E,  64, mobi_moe::batch_strategy::AUTO,              true},
        {"grouped-c16",        16, 64, mobi_moe::batch_strategy::GROUPED_BY_EXPERT, true},
        {"grouped-c4-lt-k",    4,  64, mobi_moe::batch_strategy::GROUPED_BY_EXPERT, true},
        {"contiguous-c16",     16, 64, mobi_moe::batch_strategy::BATCH_CONTIGUOUS,  false},
        {"grouped-tiled-t8",   8,  8,  mobi_moe::batch_strategy::GROUPED_BY_EXPERT, false},
    };

    for (const auto & tc : cases) {
        mobi_moe::executor_options opts;
        opts.max_slots = tc.max_slots;
        opts.max_tile_rows = tc.max_tile_rows;
        opts.n_threads = 1;
        opts.strategy = tc.strategy;

        mobi_moe::expert_executor exec(store, opts);
        sd_moe_provider_v1 tbl = mobi_moe::expert_executor::make_provider_table();
        const sd_moe_layer_v1 spec = make_layer_spec(
            7, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight",
            H, F, E, K, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(tbl.prepare(&exec, &spec, &handle) == SD_MOE_OK);
        CHECK(handle != 0);

        std::vector<float> y(static_cast<size_t>(T * H), 123.0f);
        const sd_moe_call_v1 call = make_call(1, 7, handle, H, K, T, x, ids, w, y);
        const int32_t rc = tbl.run(&exec, &call);
        CHECK(rc == SD_MOE_OK);

        const float diff = max_abs_diff(ref_y, y);
        const auto st = exec.stats();
        std::printf("  [%s] max_abs=%.3e batches=%llu loads=%llu bytes=%llu pins=%llu\n",
                    tc.name, diff,
                    (unsigned long long) st.batches,
                    (unsigned long long) st.slot_loads,
                    (unsigned long long) st.bytes_read,
                    (unsigned long long) st.active_pins);
        CHECK(diff < 1e-5f);
        CHECK(st.active_pins == 0);
        if (tc.check_single_load_per_unique) {
            CHECK(st.slot_loads == unique_count);
        }

        // Negative checks on live handle: stale gen, OOB ID, NaN weight, overlap, cancel, fault injection.
        {
            std::vector<float> bad_y(static_cast<size_t>(T * H), 99.0f);
            auto stale_call = make_call(2, 999, handle, H, K, T, x, ids, w, bad_y);
            CHECK(tbl.run(&exec, &stale_call) == SD_MOE_STALE_GEN);
            CHECK(bad_y[0] == 0.0f);

            auto bad_ids = ids;
            bad_ids[3] = E; // OOB
            bad_y.assign(static_cast<size_t>(T * H), 99.0f);
            auto oob_call = make_call(3, 7, handle, H, K, T, x, bad_ids, w, bad_y);
            CHECK(tbl.run(&exec, &oob_call) == SD_MOE_BAD_ARG);
            CHECK(bad_y[0] == 0.0f);

            auto bad_w = w;
            bad_w[1] = std::numeric_limits<float>::quiet_NaN();
            bad_y.assign(static_cast<size_t>(T * H), 99.0f);
            auto nan_call = make_call(4, 7, handle, H, K, T, x, ids, bad_w, bad_y);
            CHECK(tbl.run(&exec, &nan_call) == SD_MOE_BAD_ARG);
            CHECK(bad_y[0] == 0.0f);

            auto ov_call = make_call(5, 7, handle, H, K, T, x, ids, w, bad_y);
            ov_call.y = const_cast<float *>(x.data());
            CHECK(tbl.run(&exec, &ov_call) == SD_MOE_BAD_ARG);

            // Pre-cancelled request zeroes output and leaves no pins.
            tbl.cancel(&exec, 42);
            bad_y.assign(static_cast<size_t>(T * H), 99.0f);
            auto cancel_call = make_call(42, 7, handle, H, K, T, x, ids, w, bad_y);
            CHECK(tbl.run(&exec, &cancel_call) == SD_MOE_CANCELLED);
            CHECK(bad_y[0] == 0.0f);
            CHECK(exec.stats().active_pins == 0);
        }

        tbl.release(&exec, handle);
        // Released handle fails cleanly with STALE_GEN.
        std::vector<float> dead_y(static_cast<size_t>(T * H), 99.0f);
        auto dead_call = make_call(6, 7, handle, H, K, T, x, ids, w, dead_y);
        CHECK(tbl.run(&exec, &dead_call) == SD_MOE_STALE_GEN);
        CHECK(dead_y[0] == 0.0f);
    }

    // Fault injection + recovery test (error code return AND thrown exception).
    {
        mobi_moe::executor_options opts;
        opts.max_slots = 4;
        opts.strategy = mobi_moe::batch_strategy::GROUPED_BY_EXPERT;
        mobi_moe::expert_executor exec(store, opts);
        sd_moe_provider_v1 tbl = mobi_moe::expert_executor::make_provider_table();
        const sd_moe_layer_v1 spec = make_layer_spec(
            1, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight",
            H, F, E, K, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(tbl.prepare(&exec, &spec, &handle) == SD_MOE_OK);

        exec.set_fault_hook([](const std::string &, int32_t, uint64_t load_index) {
            return load_index == 3 ? SD_MOE_IO_ERROR : SD_MOE_OK;
        });
        std::vector<float> y(static_cast<size_t>(T * H), 77.0f);
        auto call = make_call(10, 1, handle, H, K, T, x, ids, w, y);
        CHECK(tbl.run(&exec, &call) == SD_MOE_IO_ERROR);
        CHECK(y[0] == 0.0f);
        CHECK(exec.stats().active_pins == 0);

        // Clear fault and verify full recovery.
        exec.set_fault_hook(nullptr);
        auto call2 = make_call(11, 1, handle, H, K, T, x, ids, w, y);
        CHECK(tbl.run(&exec, &call2) == SD_MOE_OK);
        CHECK(max_abs_diff(ref_y, y) < 1e-5f);
        CHECK(exec.stats().active_pins == 0);
        tbl.release(&exec, handle);
    }

    // Throwing fault hook must fail pending LOADING ticket cleanly (no deadlock on next call).
    {
        mobi_moe::executor_options opts;
        opts.max_slots = 4;
        opts.strategy = mobi_moe::batch_strategy::GROUPED_BY_EXPERT;
        mobi_moe::expert_executor exec(store, opts);
        sd_moe_provider_v1 tbl = mobi_moe::expert_executor::make_provider_table();
        const sd_moe_layer_v1 spec = make_layer_spec(
            1, "text_encoders.llm.model.layers.0.mlp", "text_encoders.llm.model.layers.0.mlp.experts.down_proj.weight",
            H, F, E, K, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(tbl.prepare(&exec, &spec, &handle) == SD_MOE_OK);

        exec.set_fault_hook([](const std::string &, int32_t, uint64_t load_index) -> sd_moe_status_t {
            if (load_index == 2) {
                throw std::runtime_error("injected throw inside loader");
            }
            return SD_MOE_OK;
        });
        std::vector<float> y(static_cast<size_t>(T * H), 77.0f);
        auto call = make_call(12, 1, handle, H, K, T, x, ids, w, y);
        CHECK(tbl.run(&exec, &call) == SD_MOE_DEVICE_ERROR);
        CHECK(y[0] == 0.0f);
        CHECK(exec.stats().active_pins == 0);

        exec.set_fault_hook(nullptr);
        auto call2 = make_call(13, 1, handle, H, K, T, x, ids, w, y);
        CHECK(tbl.run(&exec, &call2) == SD_MOE_OK);
        CHECK(max_abs_diff(ref_y, y) < 1e-5f);
        CHECK(exec.stats().active_pins == 0);
        tbl.release(&exec, handle);
    }

    // Concurrent run / drain / release stress test (P1-3) with deterministic in-flight rendezvous.
    {
        mobi_moe::executor_options opts;
        opts.max_slots = 8;
        opts.strategy = mobi_moe::batch_strategy::GROUPED_BY_EXPERT;
        mobi_moe::expert_executor exec(store, opts);
        sd_moe_provider_v1 tbl = mobi_moe::expert_executor::make_provider_table();
        const sd_moe_layer_v1 spec = make_layer_spec(
            3, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight",
            H, F, E, K, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(tbl.prepare(&exec, &spec, &handle) == SD_MOE_OK);

        std::atomic<bool> in_flight{false};
        std::atomic<bool> allow_finish{false};
        std::atomic<int> ok_runs{0};
        exec.set_fault_hook([&](const std::string &, int32_t, uint64_t load_index) {
            if (load_index == 1) {
                in_flight.store(true, std::memory_order_release);
                while (!allow_finish.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            }
            return SD_MOE_OK;
        });

        std::thread runner([&]() {
            std::vector<float> y(static_cast<size_t>(T * H), 0.0f);
            for (uint64_t i = 0; i < 16; ++i) {
                auto call = make_call(100 + i, 3, handle, H, K, T, x, ids, w, y);
                const int32_t rc = tbl.run(&exec, &call);
                CHECK(rc == SD_MOE_OK || rc == SD_MOE_STALE_GEN);
                if (rc == SD_MOE_OK) ok_runs.fetch_add(1, std::memory_order_relaxed);
            }
        });
        std::thread drainer([&]() {
            while (!in_flight.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            CHECK(tbl.drain(&exec, 3) == SD_MOE_OK);
        });
        std::thread releaser([&]() {
            while (!in_flight.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            allow_finish.store(true, std::memory_order_release);
            tbl.release(&exec, handle);
        });
        runner.join();
        drainer.join();
        releaser.join();
        CHECK(ok_runs.load() >= 1);
        CHECK(tbl.drain(&exec, 0) == SD_MOE_OK);
    }

    // Corrupt shard byte -> CRC32 mismatch rejected cleanly with zeroed output.
    {
        const fs::path shard = tmp / "pack/layer_000.bin";
        std::fstream fs_io(shard, std::ios::in | std::ios::out | std::ios::binary);
        char b = 0;
        fs_io.seekg(0);
        fs_io.read(&b, 1);
        b ^= 0x55;
        fs_io.seekp(0);
        fs_io.write(&b, 1);
        fs_io.close();

        mobi_moe::executor_options opts;
        opts.max_slots = 4;
        mobi_moe::expert_executor exec(store, opts);
        sd_moe_provider_v1 tbl = mobi_moe::expert_executor::make_provider_table();
        const sd_moe_layer_v1 spec = make_layer_spec(
            1, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight",
            H, F, E, K, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(tbl.prepare(&exec, &spec, &handle) == SD_MOE_OK);
        std::vector<float> y(static_cast<size_t>(T * H), 55.0f);
        auto call = make_call(20, 1, handle, H, K, T, x, ids, w, y);
        CHECK(tbl.run(&exec, &call) == SD_MOE_BAD_PACK);
        CHECK(y[0] == 0.0f);
        CHECK(exec.stats().active_pins == 0);
        tbl.release(&exec, handle);
    }

    fs::remove_all(tmp, ec);
}

static void test_budget_clamping_and_unsupported_abi() {
    auto store = std::make_shared<mobi_moe::expert_store>();
    mobi_moe::expert_layer_desc desc;
    desc.layer_index = 0;
    desc.layer_path = "model.layers.0.mlp";
    desc.component = "conditioner";
    desc.hidden = 32;
    desc.intermediate = 64;
    desc.num_experts = 16;
    desc.top_k = 4;
    const size_t bpe = 32u * 64u * sizeof(float);
    desc.gate = {"model.layers.0.mlp.experts.gate_proj.weight", "", GGML_TYPE_F32, {32, 64, 16}, 0, bpe, bpe, std::vector<uint8_t>(bpe * 16, 0), {}, false, {}, {}};
    desc.up   = {"model.layers.0.mlp.experts.up_proj.weight",   "", GGML_TYPE_F32, {32, 64, 16}, 0, bpe, bpe, std::vector<uint8_t>(bpe * 16, 0), {}, false, {}, {}};
    desc.down = {"model.layers.0.mlp.experts.down_proj.weight", "", GGML_TYPE_F32, {64, 32, 16}, 0, bpe, bpe, std::vector<uint8_t>(bpe * 16, 0), {}, false, {}, {}};
    store->add_layer(std::move(desc));

    // Budget for 2 slots (< top_k=4): AUTO succeeds with 2 slots; BATCH_CONTIGUOUS rejects.
    {
        mobi_moe::executor_options opts;
        opts.max_slots = 16;
        opts.memory_budget_bytes = bpe * 3 * 2;
        opts.strategy = mobi_moe::batch_strategy::AUTO;
        mobi_moe::expert_executor exec(store, opts);
        auto spec = make_layer_spec(1, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight", 32, 64, 16, 4, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(exec.prepare(&spec, &handle) == SD_MOE_OK);
        CHECK(exec.effective_slots(handle) == 2);
        CHECK(exec.reported_arena_bytes() >= static_cast<uint64_t>(2) * 3u * bpe);
        CHECK(exec.active_backend_kind(handle) == mobi_moe::executor_backend_kind::CPU);
        exec.release(handle);
        CHECK(exec.reported_arena_bytes() == 0);
    }
    // Request a missing device so the failure case also runs on phones with HTP0.
    {
        mobi_moe::executor_options opts;
        opts.max_slots = 2;
        opts.backend_kind = mobi_moe::executor_backend_kind::HTP;
        opts.backend_name = "HTP_missing";
        mobi_moe::expert_executor exec(store, opts);
        auto spec = make_layer_spec(1, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight", 32, 64, 16, 4, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(exec.prepare(&spec, &handle) == SD_MOE_DEVICE_ERROR);
        CHECK(handle == 0);
        CHECK(exec.reported_arena_bytes() == 0);
    }
    // AUTO falls back to CPU cleanly when HTP is absent.
    {
        mobi_moe::executor_options opts;
        opts.max_slots = 2;
        opts.backend_kind = mobi_moe::executor_backend_kind::AUTO;
        opts.backend_name = "HTP_missing";
        mobi_moe::expert_executor exec(store, opts);
        auto spec = make_layer_spec(1, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight", 32, 64, 16, 4, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(exec.prepare(&spec, &handle) == SD_MOE_OK);
        CHECK(exec.active_backend_kind(handle) == mobi_moe::executor_backend_kind::CPU);
        exec.release(handle);
    }
    {
        mobi_moe::executor_options opts;
        opts.max_slots = 16;
        opts.memory_budget_bytes = bpe * 3 * 2;
        opts.strategy = mobi_moe::batch_strategy::BATCH_CONTIGUOUS;
        mobi_moe::expert_executor exec(store, opts);
        auto spec = make_layer_spec(1, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight", 32, 64, 16, 4, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(exec.prepare(&spec, &handle) == SD_MOE_NO_MEMORY);
    }
    // Unsupported layout / ABI version rejected.
    {
        mobi_moe::expert_executor exec(store);
        auto spec = make_layer_spec(1, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight", 32, 64, 16, 4, SD_MOE_DTYPE_F32);
        spec.layout = SD_MOE_LAYOUT_FUSED_GATE_UP_DOWN;
        uint64_t handle = 0;
        CHECK(exec.prepare(&spec, &handle) == SD_MOE_UNSUPPORTED);

        spec.layout = SD_MOE_LAYOUT_SEPARATE_GATE_UP_DOWN;
        spec.abi_version = 999;
        CHECK(exec.prepare(&spec, &handle) == SD_MOE_UNSUPPORTED);
    }
    // P1-5: SIZE_MAX budget must not truncate to 0 on uint32 narrowing.
    {
        mobi_moe::executor_options opts;
        opts.max_slots = 4;
        opts.memory_budget_bytes = std::numeric_limits<size_t>::max();
        mobi_moe::expert_executor exec(store, opts);
        auto spec = make_layer_spec(1, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight", 32, 64, 16, 4, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(exec.prepare(&spec, &handle) == SD_MOE_OK);
        CHECK(exec.effective_slots(handle) == 4);
        CHECK(exec.reported_arena_bytes() >= static_cast<uint64_t>(4) * 3u * bpe);
        exec.release(handle);
    }
    // P0-4A: truncated struct and mismatched y_bytes must not read/write tail buffers.
    {
        mobi_moe::expert_executor exec(store);
        auto spec = make_layer_spec(1, "model.layers.0.mlp", "model.layers.0.mlp.experts.down_proj.weight", 32, 64, 16, 4, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(exec.prepare(&spec, &handle) == SD_MOE_OK);

        // Allocate only the header bytes for a short struct.
        uint32_t short_hdr[2] = { SD_MOE_ABI_VERSION, 8u };
        CHECK(exec.run(reinterpret_cast<const sd_moe_call_v1 *>(short_hdr)) == SD_MOE_UNSUPPORTED);

        std::vector<float> x(32, 1.0f), w(4, 0.25f), y(32, 7.0f);
        std::vector<int32_t> ids = {0, 1, 2, 3};
        auto bad_len = make_call(1, 1, handle, 32, 4, 1, x, ids, w, y);
        bad_len.y_bytes = 999999; // invalid length; must not write past y
        CHECK(exec.run(&bad_len) == SD_MOE_BAD_ARG);
        CHECK(y[0] == 7.0f);

        // P1-11: component mismatch rejected (pack_id mismatch tested on manifest store below).
        auto bad_comp = spec;
        bad_comp.component = "diffusion";
        bad_comp.component_len = 9;
        uint64_t h2 = 0;
        CHECK(exec.prepare(&bad_comp, &h2) == SD_MOE_BAD_PACK);
        exec.release(handle);
    }
}

static void test_manifest_edge_cases_and_tiled_format() {
    const fs::path tmp = make_unique_temp_dir();
    std::error_code ec;

    // P1-6: wrong-typed JSON manifest returns nullptr cleanly (no escaping exception).
    {
        const fs::path bad_json = tmp / "bad_type.json";
        std::ofstream(bad_json) << R"({"schema_version":"1"})";
        std::string err;
        CHECK(mobi_moe::expert_store::from_manifest(bad_json.string(), &err) == nullptr);
        CHECK(!err.empty());
    }

    // P1-2: hexagon-tiled-q3k-compact-v1 rejected loudly.
    {
        const fs::path compact = tmp / "compact.json";
        std::ofstream(compact) << R"({"schema_version":1,"layout":"layer_major_expert","backend_layout":"hexagon-tiled-q3k-compact-v1","model":{"expert_count":2,"expert_used_count":1},"entries":[]})";
        std::string err;
        CHECK(mobi_moe::expert_store::from_manifest(compact.string(), &err) == nullptr);
        CHECK(err.find("not yet supported") != std::string::npos);
    }

    // P2-4: undersized memory_data and zero stride rejected safely without unsigned underflow.
    {
        mobi_moe::expert_store store;
        mobi_moe::expert_layer_desc desc;
        desc.layer_index = 0;
        desc.layer_path = "model.layers.0.mlp";
        desc.hidden = 32; desc.intermediate = 64; desc.num_experts = 2; desc.top_k = 1;
        const size_t bpe = 32u * 64u * sizeof(float);
        desc.gate = {"g", "", GGML_TYPE_F32, {32, 64, 2}, 0, bpe, bpe, std::vector<uint8_t>(16, 0), {}, false, {}, {}};
        desc.up   = {"u", "", GGML_TYPE_F32, {32, 64, 2}, 0, bpe, 0,   std::vector<uint8_t>(bpe, 0), {}, false, {}, {}};
        desc.down = {"d", "", GGML_TYPE_F32, {64, 32, 2}, 0, bpe, bpe, std::vector<uint8_t>(bpe * 2, 0), {}, false, {}, {}};
        store.add_layer(desc);
        const auto * l = store.find_by_path("model.layers.0.mlp");
        std::vector<uint8_t> out(bpe, 0);
        std::string err;
        CHECK(store.read_expert_family(*l, mobi_moe::expert_role::GATE, 0, out.data(), out.size(), nullptr, &err) == SD_MOE_BAD_PACK);
        CHECK(store.read_expert_family(*l, mobi_moe::expert_role::UP,   0, out.data(), out.size(), nullptr, &err) == SD_MOE_BAD_PACK);
    }

    // P1-1: pack_hexagon.py hexagon-tiled-v1 format (raw entry metadata + whole-record CRC32/stride).
    {
        const fs::path tdir = tmp / "tiled";
        fs::create_directories(tdir);
        constexpr int H = 32, F = 32, E = 2, K = 1;
        const size_t raw_bpe = static_cast<size_t>(H * F) * sizeof(float);
        const size_t raw_stride = raw_bpe * 3;
        const size_t tiled_g = 2048, tiled_u = 2048, tiled_d = 2048;
        const size_t packed_stride = tiled_g + tiled_u + tiled_d;
        std::vector<uint8_t> rec0(packed_stride, 0x11), rec1(packed_stride, 0x22);
        std::ofstream(tdir / "layer_000.bin", std::ios::binary)
            .write(reinterpret_cast<const char *>(rec0.data()), static_cast<std::streamsize>(rec0.size()))
            .write(reinterpret_cast<const char *>(rec1.data()), static_cast<std::streamsize>(rec1.size()));
        nlohmann::json m = {
            {"schema_version", 1},
            {"layout", "layer_major_expert"},
            {"backend_layout", "hexagon-tiled-v1"},
            {"model", {{"expert_count", E}, {"expert_used_count", K}}},
            {"entries", nlohmann::json::array({
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "g"}, {"tensor_family", "ffn_gate_exps"}, {"quant_type", "F32"},
                 {"shape", {H, F, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", 0}, {"bytes_per_expert", raw_bpe}, {"expert_stride", raw_stride}},
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "u"}, {"tensor_family", "ffn_up_exps"}, {"quant_type", "F32"},
                 {"shape", {H, F, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", raw_bpe}, {"bytes_per_expert", raw_bpe}, {"expert_stride", raw_stride}},
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "d"}, {"tensor_family", "ffn_down_exps"}, {"quant_type", "F32"},
                 {"shape", {F, H, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", raw_bpe * 2}, {"bytes_per_expert", raw_bpe}, {"expert_stride", raw_stride}},
            })},
            {"hexagon_conversion", {
                {"expert_checksums", {
                    {"layer_000.bin", {
                        {"stride", packed_stride},
                        {"crc32", {test_crc32(rec0.data(), rec0.size()), test_crc32(rec1.data(), rec1.size())}},
                        {"materialized_experts", {0}},
                    }}
                }}
            }}
        };
        const fs::path mpath = tdir / "manifest.json";
        std::ofstream(mpath) << m.dump(2);
        std::string err;
        auto store = mobi_moe::expert_store::from_manifest(mpath.string(), &err);
        CHECK(store != nullptr);
        CHECK(store->is_tiled_pack());
        const auto * layer = store->find_by_path("model.layers.0.mlp");
        CHECK(layer != nullptr);
        std::vector<uint8_t> buf(packed_stride, 0);
        CHECK(store->read_packed_record(*layer, 0, buf.data(), buf.size(), nullptr, &err) == SD_MOE_OK);
        CHECK(buf == rec0);
        // Unmaterialized expert rejected cleanly.
        CHECK(store->read_packed_record(*layer, 1, buf.data(), buf.size(), nullptr, &err) == SD_MOE_BAD_PACK);
        // Raw reader rejects prepacked tiled entry.
        CHECK(store->read_expert_family(*layer, mobi_moe::expert_role::GATE, 0, buf.data(), raw_bpe, nullptr, &err) == SD_MOE_BAD_PACK);
        // CPU executor rejects tiled pack explicitly.
        mobi_moe::executor_options opts;
        opts.backend_kind = mobi_moe::executor_backend_kind::CPU;
        mobi_moe::expert_executor exec(store, opts);
        auto spec = make_layer_spec(1, "model.layers.0.mlp", "d", H, F, E, K, SD_MOE_DTYPE_F32);
        uint64_t handle = 0;
        CHECK(exec.prepare(&spec, &handle) == SD_MOE_UNSUPPORTED);
        // P1-11: mismatched pack_id rejected on manifest-backed store.
        spec.pack_id = "wrong-pack-id";
        spec.pack_id_len = 13;
        CHECK(exec.prepare(&spec, &handle) == SD_MOE_BAD_PACK);

        // P1-4: overlapping/non-contiguous raw family offsets in tiled manifest rejected.
        m["entries"][1]["repacked_offset"] = 0;
        const fs::path bad_off_mpath = tdir / "manifest_bad_off.json";
        std::ofstream(bad_off_mpath) << m.dump(2);
        err.clear();
        CHECK(mobi_moe::expert_store::from_manifest(bad_off_mpath.string(), &err) == nullptr);
        CHECK(err.find("non-contiguous") != std::string::npos);
    }

    // P1-11: duplicate sdcpp_layer_path rejected.
    {
        const fs::path ddir = tmp / "dup";
        fs::create_directories(ddir);
        constexpr int H = 32, F = 32, E = 1, K = 1;
        const size_t bpe = static_cast<size_t>(H * F) * sizeof(float);
        std::vector<uint8_t> zeros(bpe * 3, 0);
        std::ofstream(ddir / "l0.bin", std::ios::binary).write(reinterpret_cast<const char *>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
        std::ofstream(ddir / "l1.bin", std::ios::binary).write(reinterpret_cast<const char *>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
        nlohmann::json m = {
            {"schema_version", 1}, {"layout", "layer_major_expert"},
            {"model", {{"expert_count", E}, {"expert_used_count", K}}},
            {"entries", nlohmann::json::array({
                {{"layer", 0}, {"sdcpp_layer_path", "dup.path"}, {"tensor_name", "g0"}, {"tensor_family", "ffn_gate_exps"}, {"quant_type", "F32"}, {"shape", {H, F, E}}, {"repacked_file", "l0.bin"}, {"repacked_offset", 0}, {"bytes_per_expert", bpe}, {"expert_stride", bpe * 3}},
                {{"layer", 0}, {"sdcpp_layer_path", "dup.path"}, {"tensor_name", "u0"}, {"tensor_family", "ffn_up_exps"},   {"quant_type", "F32"}, {"shape", {H, F, E}}, {"repacked_file", "l0.bin"}, {"repacked_offset", bpe}, {"bytes_per_expert", bpe}, {"expert_stride", bpe * 3}},
                {{"layer", 0}, {"sdcpp_layer_path", "dup.path"}, {"tensor_name", "d0"}, {"tensor_family", "ffn_down_exps"}, {"quant_type", "F32"}, {"shape", {F, H, E}}, {"repacked_file", "l0.bin"}, {"repacked_offset", bpe * 2}, {"bytes_per_expert", bpe}, {"expert_stride", bpe * 3}},
                {{"layer", 1}, {"sdcpp_layer_path", "dup.path"}, {"tensor_name", "g1"}, {"tensor_family", "ffn_gate_exps"}, {"quant_type", "F32"}, {"shape", {H, F, E}}, {"repacked_file", "l1.bin"}, {"repacked_offset", 0}, {"bytes_per_expert", bpe}, {"expert_stride", bpe * 3}},
                {{"layer", 1}, {"sdcpp_layer_path", "dup.path"}, {"tensor_name", "u1"}, {"tensor_family", "ffn_up_exps"},   {"quant_type", "F32"}, {"shape", {H, F, E}}, {"repacked_file", "l1.bin"}, {"repacked_offset", bpe}, {"bytes_per_expert", bpe}, {"expert_stride", bpe * 3}},
                {{"layer", 1}, {"sdcpp_layer_path", "dup.path"}, {"tensor_name", "d1"}, {"tensor_family", "ffn_down_exps"}, {"quant_type", "F32"}, {"shape", {F, H, E}}, {"repacked_file", "l1.bin"}, {"repacked_offset", bpe * 2}, {"bytes_per_expert", bpe}, {"expert_stride", bpe * 3}},
            })}
        };
        const fs::path mpath = ddir / "manifest.json";
        std::ofstream(mpath) << m.dump(2);
        std::string err;
        CHECK(mobi_moe::expert_store::from_manifest(mpath.string(), &err) == nullptr);
        CHECK(err.find("duplicate sdcpp_layer_path") != std::string::npos);
    }

    // P1 review: RAW pack with no CRC32 must reject overlapping family offsets
    // (e.g. up repacked_offset aliased onto gate's 0) and inconsistent strides.
    {
        const fs::path rdir = tmp / "raw-overlap";
        fs::create_directories(rdir);
        constexpr int H = 32, F = 32, E = 2, K = 1;
        const size_t bpe = static_cast<size_t>(H * F) * sizeof(float);
        const size_t stride = bpe * 3;
        std::vector<uint8_t> shard(stride * E, 0);
        // Distinct byte patterns for gate, up, down so aliasing would silently corrupt weights.
        for (int e = 0; e < E; ++e) {
            std::memset(shard.data() + static_cast<size_t>(e) * stride,           0x11 + e, bpe);
            std::memset(shard.data() + static_cast<size_t>(e) * stride + bpe,     0x22 + e, bpe);
            std::memset(shard.data() + static_cast<size_t>(e) * stride + bpe * 2, 0x33 + e, bpe);
        }
        std::ofstream(rdir / "layer_000.bin", std::ios::binary)
            .write(reinterpret_cast<const char *>(shard.data()), static_cast<std::streamsize>(shard.size()));

        nlohmann::json m = {
            {"schema_version", 1}, {"layout", "layer_major_expert"},
            {"model", {{"expert_count", E}, {"expert_used_count", K}}},
            {"entries", nlohmann::json::array({
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "g"}, {"tensor_family", "ffn_gate_exps"}, {"quant_type", "F32"},
                 {"shape", {H, F, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", 0}, {"bytes_per_expert", bpe}, {"expert_stride", stride}},
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "u"}, {"tensor_family", "ffn_up_exps"}, {"quant_type", "F32"},
                 {"shape", {H, F, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", bpe}, {"bytes_per_expert", bpe}, {"expert_stride", stride}},
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "d"}, {"tensor_family", "ffn_down_exps"}, {"quant_type", "F32"},
                 {"shape", {F, H, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", bpe * 2}, {"bytes_per_expert", bpe}, {"expert_stride", stride}},
            })}
        };
        const fs::path ok_mpath = rdir / "manifest_ok.json";
        std::ofstream(ok_mpath) << m.dump(2);
        std::string err;
        CHECK(mobi_moe::expert_store::from_manifest(ok_mpath.string(), &err) != nullptr);

        // Mutate up's repacked_offset to 0 (overlapping gate) with no entry_checksums.
        nlohmann::json bad_overlap = m;
        bad_overlap["entries"][1]["repacked_offset"] = 0;
        const fs::path overlap_mpath = rdir / "manifest_overlap.json";
        std::ofstream(overlap_mpath) << bad_overlap.dump(2);
        err.clear();
        CHECK(mobi_moe::expert_store::from_manifest(overlap_mpath.string(), &err) == nullptr);
        CHECK(err.find("overlapping") != std::string::npos);

        // Mutate up's expert_stride so it disagrees with gate/down in the same shard.
        nlohmann::json bad_stride = m;
        bad_stride["entries"][1]["expert_stride"] = bpe * 2;
        const fs::path stride_mpath = rdir / "manifest_bad_stride.json";
        std::ofstream(stride_mpath) << bad_stride.dump(2);
        err.clear();
        CHECK(mobi_moe::expert_store::from_manifest(stride_mpath.string(), &err) == nullptr);
        CHECK(err.find("inconsistent expert_stride") != std::string::npos);
    }

    // P1 review: RAW F16 with non-32-aligned inner dim (H=48, F=32) must be
    // rejected by HTP shape precheck (avoiding GGML_ASSERT in MUL_MAT_ID),
    // while AUTO falls back cleanly to CPU and matches reference output.
    {
        const fs::path fdir = tmp / "f16-unaligned";
        fs::create_directories(fdir);
        constexpr int H = 48, F = 32, E = 2, K = 1, T = 3;
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<float> gate_f32(static_cast<size_t>(E * F * H));
        std::vector<float> up_f32(static_cast<size_t>(E * F * H));
        std::vector<float> down_f32(static_cast<size_t>(E * H * F));
        for (float & v : gate_f32) v = dist(rng);
        for (float & v : up_f32)   v = dist(rng);
        for (float & v : down_f32) v = dist(rng);

        // Round-trip through F16 so CPU reference matches quantized F16 weights exactly.
        std::vector<ggml_fp16_t> gate_f16(gate_f32.size()), up_f16(up_f32.size()), down_f16(down_f32.size());
        ggml_fp32_to_fp16_row(gate_f32.data(), gate_f16.data(), static_cast<int64_t>(gate_f32.size()));
        ggml_fp32_to_fp16_row(up_f32.data(),   up_f16.data(),   static_cast<int64_t>(up_f32.size()));
        ggml_fp32_to_fp16_row(down_f32.data(), down_f16.data(), static_cast<int64_t>(down_f32.size()));
        ggml_fp16_to_fp32_row(gate_f16.data(), gate_f32.data(), static_cast<int64_t>(gate_f32.size()));
        ggml_fp16_to_fp32_row(up_f16.data(),   up_f32.data(),   static_cast<int64_t>(up_f32.size()));
        ggml_fp16_to_fp32_row(down_f16.data(), down_f32.data(), static_cast<int64_t>(down_f32.size()));

        const size_t bpe = static_cast<size_t>(H * F) * sizeof(ggml_fp16_t);
        const size_t stride = bpe * 3;
        std::vector<uint8_t> shard(stride * E, 0);
        for (int e = 0; e < E; ++e) {
            std::memcpy(shard.data() + static_cast<size_t>(e) * stride,           gate_f16.data() + static_cast<size_t>(e * F * H), bpe);
            std::memcpy(shard.data() + static_cast<size_t>(e) * stride + bpe,     up_f16.data()   + static_cast<size_t>(e * F * H), bpe);
            std::memcpy(shard.data() + static_cast<size_t>(e) * stride + bpe * 2, down_f16.data() + static_cast<size_t>(e * H * F), bpe);
        }
        std::ofstream(fdir / "layer_000.bin", std::ios::binary)
            .write(reinterpret_cast<const char *>(shard.data()), static_cast<std::streamsize>(shard.size()));

        nlohmann::json m = {
            {"schema_version", 1}, {"layout", "layer_major_expert"},
            {"model", {{"expert_count", E}, {"expert_used_count", K}}},
            {"entries", nlohmann::json::array({
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "g"}, {"tensor_family", "ffn_gate_exps"}, {"quant_type", "F16"},
                 {"shape", {H, F, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", 0}, {"bytes_per_expert", bpe}, {"expert_stride", stride}},
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "u"}, {"tensor_family", "ffn_up_exps"}, {"quant_type", "F16"},
                 {"shape", {H, F, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", bpe}, {"bytes_per_expert", bpe}, {"expert_stride", stride}},
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "d"}, {"tensor_family", "ffn_down_exps"}, {"quant_type", "F16"},
                 {"shape", {F, H, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", bpe * 2}, {"bytes_per_expert", bpe}, {"expert_stride", stride}},
            })}
        };
        const fs::path mpath = fdir / "manifest.json";
        std::ofstream(mpath) << m.dump(2);
        std::string err;
        auto store = mobi_moe::expert_store::from_manifest(mpath.string(), &err);
        CHECK(store != nullptr);
        const auto * desc = store->find_by_path("model.layers.0.mlp");
        CHECK(desc != nullptr);
        // H=48 is not a multiple of 32 -> HTP shape check rejects it.
        CHECK(!mobi_moe::expert_executor::htp_supports_layer_shapes(*desc));
        // Aligned F16 H=64, F=32 passes the HTP shape check.
        mobi_moe::expert_layer_desc aligned = *desc;
        aligned.hidden = 64;
        CHECK(mobi_moe::expert_executor::htp_supports_layer_shapes(aligned));

        // Explicit HTP must fail cleanly (SD_MOE_UNSUPPORTED on HTP hosts, SD_MOE_DEVICE_ERROR without HTP).
        {
            mobi_moe::executor_options htp_opts;
            htp_opts.backend_kind = mobi_moe::executor_backend_kind::HTP;
            mobi_moe::expert_executor htp_exec(store, htp_opts);
            auto spec = make_layer_spec(1, "model.layers.0.mlp", "d", H, F, E, K, SD_MOE_DTYPE_F16);
            uint64_t h = 0;
            const sd_moe_status_t st = htp_exec.prepare(&spec, &h);
            if (ggml_backend_dev_by_name("HTP0") != nullptr) {
                CHECK(st == SD_MOE_UNSUPPORTED);
            } else {
                CHECK(st == SD_MOE_DEVICE_ERROR);
            }
            CHECK(h == 0);
        }

        // AUTO falls back to CPU cleanly and produces accurate output.
        {
            mobi_moe::executor_options auto_opts;
            auto_opts.backend_kind = mobi_moe::executor_backend_kind::AUTO;
            mobi_moe::expert_executor exec(store, auto_opts);
            auto spec = make_layer_spec(1, "model.layers.0.mlp", "d", H, F, E, K, SD_MOE_DTYPE_F16);
            uint64_t h = 0;
            CHECK(exec.prepare(&spec, &h) == SD_MOE_OK);
            CHECK(exec.active_backend_kind(h) == mobi_moe::executor_backend_kind::CPU);

            std::vector<float> x(static_cast<size_t>(T * H));
            for (float & v : x) v = dist(rng);
            std::vector<int32_t> ids = {0, 1, 0};
            std::vector<float> w = {0.75f, 1.25f, 0.5f};
            std::vector<float> y_got(static_cast<size_t>(T * H), 0.0f);
            std::vector<float> y_ref;
            reference_moe_f32(gate_f32, up_f32, down_f32, H, F, E, K, T, x, ids, w, y_ref);
            auto call = make_call(1, 1, h, H, K, T, x, ids, w, y_got);
            CHECK(exec.run(&call) == SD_MOE_OK);
            CHECK(max_abs_diff(y_got, y_ref) < 5e-3f);
            exec.release(h);
        }
    }

    fs::remove_all(tmp, ec);
}

static void test_htp_device_prepare_upload_run_if_available() {
    ggml_backend_load_all();
    ggml_backend_dev_t htp_dev = ggml_backend_dev_by_name("HTP0");
    if (!htp_dev) {
        std::printf("  [htp0-e2e] skipped (no HTP0 device on host)\n");
        return;
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(htp_dev);
    CHECK(reg != nullptr);
    using htp_pack_fn = size_t (*)(void *, const void *, int, int64_t, int64_t);
    auto pack_fn = reinterpret_cast<htp_pack_fn>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_pack_moe_expert"));
    CHECK(pack_fn != nullptr);

    const fs::path tmp = make_unique_temp_dir();
    std::error_code ec;

    // Case A: RAW F16 aligned H=64, F=64, E=4, K=2, T=6 on HTP0 (full-resident + LRU eviction C=2).
    {
        constexpr int H = 64, F = 64, E = 4, K = 2, T = 6;
        std::mt19937 rng(2026);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::vector<float> gate_f32(static_cast<size_t>(E * F * H));
        std::vector<float> up_f32(static_cast<size_t>(E * F * H));
        std::vector<float> down_f32(static_cast<size_t>(E * H * F));
        for (float & v : gate_f32) v = dist(rng);
        for (float & v : up_f32)   v = dist(rng);
        for (float & v : down_f32) v = dist(rng);

        std::vector<ggml_fp16_t> gate_f16(gate_f32.size()), up_f16(up_f32.size()), down_f16(down_f32.size());
        ggml_fp32_to_fp16_row(gate_f32.data(), gate_f16.data(), static_cast<int64_t>(gate_f32.size()));
        ggml_fp32_to_fp16_row(up_f32.data(),   up_f16.data(),   static_cast<int64_t>(up_f32.size()));
        ggml_fp32_to_fp16_row(down_f32.data(), down_f16.data(), static_cast<int64_t>(down_f32.size()));
        ggml_fp16_to_fp32_row(gate_f16.data(), gate_f32.data(), static_cast<int64_t>(gate_f32.size()));
        ggml_fp16_to_fp32_row(up_f16.data(),   up_f32.data(),   static_cast<int64_t>(up_f32.size()));
        ggml_fp16_to_fp32_row(down_f16.data(), down_f32.data(), static_cast<int64_t>(down_f32.size()));

        const fs::path dir = tmp / "htp-raw-f16";
        fs::create_directories(dir);
        const size_t bpe = static_cast<size_t>(H * F) * sizeof(ggml_fp16_t);
        const size_t stride = bpe * 3;
        std::vector<uint8_t> shard(stride * E, 0);
        for (int e = 0; e < E; ++e) {
            std::memcpy(shard.data() + static_cast<size_t>(e) * stride,           gate_f16.data() + static_cast<size_t>(e * F * H), bpe);
            std::memcpy(shard.data() + static_cast<size_t>(e) * stride + bpe,     up_f16.data()   + static_cast<size_t>(e * F * H), bpe);
            std::memcpy(shard.data() + static_cast<size_t>(e) * stride + bpe * 2, down_f16.data() + static_cast<size_t>(e * H * F), bpe);
        }
        std::ofstream(dir / "layer_000.bin", std::ios::binary)
            .write(reinterpret_cast<const char *>(shard.data()), static_cast<std::streamsize>(shard.size()));

        nlohmann::json m = {
            {"schema_version", 1}, {"layout", "layer_major_expert"}, {"pack_id", "htp-raw-f16"},
            {"model", {{"expert_count", E}, {"expert_used_count", K}}},
            {"entries", nlohmann::json::array({
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "g"}, {"tensor_family", "ffn_gate_exps"}, {"quant_type", "F16"},
                 {"shape", {H, F, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", 0}, {"bytes_per_expert", bpe}, {"expert_stride", stride}},
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "u"}, {"tensor_family", "ffn_up_exps"}, {"quant_type", "F16"},
                 {"shape", {H, F, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", bpe}, {"bytes_per_expert", bpe}, {"expert_stride", stride}},
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "d"}, {"tensor_family", "ffn_down_exps"}, {"quant_type", "F16"},
                 {"shape", {F, H, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", bpe * 2}, {"bytes_per_expert", bpe}, {"expert_stride", stride}},
            })}
        };
        const fs::path mpath = dir / "manifest.json";
        std::ofstream(mpath) << m.dump(2);
        std::string err;
        auto store = mobi_moe::expert_store::from_manifest(mpath.string(), &err);
        CHECK(store != nullptr);

        std::vector<float> x(static_cast<size_t>(T * H));
        for (float & v : x) v = dist(rng);
        std::vector<int32_t> ids = {0, 2,  1, 3,  0, 3,  2, 1,  3, 0,  1, 2};
        std::vector<float> w     = {0.6f, 0.4f,  0.7f, 0.3f,  0.5f, 0.5f,  0.8f, 0.2f,  0.25f, 0.75f,  0.9f, 0.1f};
        std::vector<float> y_ref;
        reference_moe_f32(gate_f32, up_f32, down_f32, H, F, E, K, T, x, ids, w, y_ref);

        for (uint32_t cap : {4u, 2u}) {
            mobi_moe::executor_options opts;
            opts.backend_kind = mobi_moe::executor_backend_kind::HTP;
            opts.backend_name = "HTP0";
            opts.max_slots    = cap;
            mobi_moe::expert_executor exec(store, opts);
            auto spec = make_layer_spec(1, "model.layers.0.mlp", "d", H, F, E, K, SD_MOE_DTYPE_F16);
            uint64_t h = 0;
            CHECK(exec.prepare(&spec, &h) == SD_MOE_OK);
            CHECK(exec.active_backend_kind(h) == mobi_moe::executor_backend_kind::HTP);
            std::vector<float> y_htp(static_cast<size_t>(T * H), 0.0f);
            auto call = make_call(1, 1, h, H, K, T, x, ids, w, y_htp);
            CHECK(exec.run(&call) == SD_MOE_OK);
            const float diff = max_abs_diff(y_htp, y_ref);
            std::printf("  [htp0-raw-f16 C=%u] max_abs=%.3e loads=%llu arena=%llu\n",
                cap, diff,
                static_cast<unsigned long long>(exec.stats().slot_loads),
                static_cast<unsigned long long>(exec.reported_arena_bytes()));
            CHECK(diff < 5e-2f);
            exec.release(h);
        }
    }

    // Case B + C: Q8_0 aligned H=64, F=64, E=4, K=2, T=6 on HTP0:
    // compare RAW Q8_0 on CPU vs RAW Q8_0 on HTP0 vs prepacked hexagon-tiled-v1 Q8_0 on HTP0.
    {
        constexpr int H = 64, F = 64, E = 4, K = 2, T = 6;
        std::mt19937 rng(2027);
        std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
        std::vector<float> gate_f32(static_cast<size_t>(E * F * H));
        std::vector<float> up_f32(static_cast<size_t>(E * F * H));
        std::vector<float> down_f32(static_cast<size_t>(E * H * F));
        for (float & v : gate_f32) v = dist(rng);
        for (float & v : up_f32)   v = dist(rng);
        for (float & v : down_f32) v = dist(rng);

        const size_t raw_bpe = mobi_moe::expert_store::expected_matrix_bytes(GGML_TYPE_Q8_0, H, F);
        CHECK(raw_bpe > 0);
        std::vector<uint8_t> gate_q8(raw_bpe * E), up_q8(raw_bpe * E), down_q8(raw_bpe * E);
        for (int e = 0; e < E; ++e) {
            CHECK(ggml_quantize_chunk(GGML_TYPE_Q8_0, gate_f32.data() + static_cast<size_t>(e * F * H), gate_q8.data() + static_cast<size_t>(e) * raw_bpe, 0, F, H, nullptr) == raw_bpe);
            CHECK(ggml_quantize_chunk(GGML_TYPE_Q8_0, up_f32.data()   + static_cast<size_t>(e * F * H), up_q8.data()   + static_cast<size_t>(e) * raw_bpe, 0, F, H, nullptr) == raw_bpe);
            CHECK(ggml_quantize_chunk(GGML_TYPE_Q8_0, down_f32.data() + static_cast<size_t>(e * H * F), down_q8.data() + static_cast<size_t>(e) * raw_bpe, 0, H, F, nullptr) == raw_bpe);
        }

        // Write RAW Q8_0 pack.
        const fs::path raw_dir = tmp / "htp-raw-q8";
        fs::create_directories(raw_dir);
        const size_t raw_stride = raw_bpe * 3;
        std::vector<uint8_t> raw_shard(raw_stride * E, 0);
        for (int e = 0; e < E; ++e) {
            std::memcpy(raw_shard.data() + static_cast<size_t>(e) * raw_stride,               gate_q8.data() + static_cast<size_t>(e) * raw_bpe, raw_bpe);
            std::memcpy(raw_shard.data() + static_cast<size_t>(e) * raw_stride + raw_bpe,     up_q8.data()   + static_cast<size_t>(e) * raw_bpe, raw_bpe);
            std::memcpy(raw_shard.data() + static_cast<size_t>(e) * raw_stride + raw_bpe * 2, down_q8.data() + static_cast<size_t>(e) * raw_bpe, raw_bpe);
        }
        std::ofstream(raw_dir / "layer_000.bin", std::ios::binary)
            .write(reinterpret_cast<const char *>(raw_shard.data()), static_cast<std::streamsize>(raw_shard.size()));
        nlohmann::json raw_m = {
            {"schema_version", 1}, {"layout", "layer_major_expert"}, {"pack_id", "htp-raw-q8"},
            {"model", {{"expert_count", E}, {"expert_used_count", K}}},
            {"entries", nlohmann::json::array({
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "g"}, {"tensor_family", "ffn_gate_exps"}, {"quant_type", "Q8_0"},
                 {"shape", {H, F, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", 0}, {"bytes_per_expert", raw_bpe}, {"expert_stride", raw_stride}},
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "u"}, {"tensor_family", "ffn_up_exps"}, {"quant_type", "Q8_0"},
                 {"shape", {H, F, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", raw_bpe}, {"bytes_per_expert", raw_bpe}, {"expert_stride", raw_stride}},
                {{"layer", 0}, {"sdcpp_component", "conditioner"}, {"sdcpp_layer_path", "model.layers.0.mlp"},
                 {"tensor_name", "d"}, {"tensor_family", "ffn_down_exps"}, {"quant_type", "Q8_0"},
                 {"shape", {F, H, E}}, {"repacked_file", "layer_000.bin"},
                 {"repacked_offset", raw_bpe * 2}, {"bytes_per_expert", raw_bpe}, {"expert_stride", raw_stride}},
            })}
        };
        std::ofstream(raw_dir / "manifest.json") << raw_m.dump(2);

        // Write prepacked hexagon-tiled-v1 Q8_0 pack using HTP's own pack_fn.
        const size_t packed_slot = pack_fn(nullptr, nullptr, GGML_TYPE_Q8_0, H, F);
        CHECK(packed_slot > 0);
        const size_t packed_stride = packed_slot * 3;
        const fs::path tiled_dir = tmp / "htp-tiled-q8";
        fs::create_directories(tiled_dir);
        std::vector<uint8_t> tiled_shard(packed_stride * E, 0);
        std::vector<uint32_t> rec_crcs;
        for (int e = 0; e < E; ++e) {
            uint8_t * rec = tiled_shard.data() + static_cast<size_t>(e) * packed_stride;
            CHECK(pack_fn(rec,                   gate_q8.data() + static_cast<size_t>(e) * raw_bpe, GGML_TYPE_Q8_0, H, F) == packed_slot);
            CHECK(pack_fn(rec + packed_slot,     up_q8.data()   + static_cast<size_t>(e) * raw_bpe, GGML_TYPE_Q8_0, H, F) == packed_slot);
            CHECK(pack_fn(rec + packed_slot * 2, down_q8.data() + static_cast<size_t>(e) * raw_bpe, GGML_TYPE_Q8_0, F, H) == packed_slot);
            rec_crcs.push_back(test_crc32(rec, packed_stride));
        }
        std::ofstream(tiled_dir / "layer_000.bin", std::ios::binary)
            .write(reinterpret_cast<const char *>(tiled_shard.data()), static_cast<std::streamsize>(tiled_shard.size()));
        nlohmann::json tiled_m = raw_m;
        tiled_m["pack_id"] = "htp-tiled-q8";
        tiled_m["backend_layout"] = "hexagon-tiled-v1";
        tiled_m["hexagon_conversion"] = {
            {"expert_checksums", {
                {"layer_000.bin", {
                    {"stride", packed_stride},
                    {"crc32", rec_crcs},
                }}
            }}
        };
        std::ofstream(tiled_dir / "manifest.json") << tiled_m.dump(2);

        std::string err;
        auto raw_store   = mobi_moe::expert_store::from_manifest((raw_dir / "manifest.json").string(), &err);
        CHECK(raw_store != nullptr);
        auto tiled_store = mobi_moe::expert_store::from_manifest((tiled_dir / "manifest.json").string(), &err);
        CHECK(tiled_store != nullptr && tiled_store->is_tiled_pack());

        std::vector<float> x(static_cast<size_t>(T * H));
        for (float & v : x) v = dist(rng);
        std::vector<int32_t> ids = {0, 1,  2, 3,  1, 3,  0, 2,  3, 0,  2, 1};
        std::vector<float> w     = {0.5f, 0.5f,  0.7f, 0.3f,  0.4f, 0.6f,  0.8f, 0.2f,  0.3f, 0.7f,  0.6f, 0.4f};
        std::vector<float> y_cpu(static_cast<size_t>(T * H), 0.0f);
        std::vector<float> y_raw_htp(static_cast<size_t>(T * H), 0.0f);
        std::vector<float> y_tiled_htp(static_cast<size_t>(T * H), 0.0f);

        auto spec = make_layer_spec(1, "model.layers.0.mlp", "d", H, F, E, K, SD_MOE_DTYPE_Q8_0);

        // CPU reference via ggml CPU backend on the exact Q8_0 weights.
        {
            mobi_moe::executor_options opts;
            opts.backend_kind = mobi_moe::executor_backend_kind::CPU;
            opts.max_slots = E;
            mobi_moe::expert_executor exec(raw_store, opts);
            uint64_t h = 0;
            CHECK(exec.prepare(&spec, &h) == SD_MOE_OK);
            auto call = make_call(1, 1, h, H, K, T, x, ids, w, y_cpu);
            CHECK(exec.run(&call) == SD_MOE_OK);
            exec.release(h);
        }

        // HTP0 on RAW Q8_0 with slot eviction (C=2 < E=4).
        {
            mobi_moe::executor_options opts;
            opts.backend_kind = mobi_moe::executor_backend_kind::HTP;
            opts.backend_name = "HTP0";
            opts.max_slots = 2;
            mobi_moe::expert_executor exec(raw_store, opts);
            uint64_t h = 0;
            CHECK(exec.prepare(&spec, &h) == SD_MOE_OK);
            CHECK(exec.active_backend_kind(h) == mobi_moe::executor_backend_kind::HTP);
            auto call = make_call(2, 1, h, H, K, T, x, ids, w, y_raw_htp);
            CHECK(exec.run(&call) == SD_MOE_OK);
            const float diff = max_abs_diff(y_raw_htp, y_cpu);
            std::printf("  [htp0-raw-q8_0 C=2] max_abs_vs_cpu=%.3e loads=%llu arena=%llu\n",
                diff,
                static_cast<unsigned long long>(exec.stats().slot_loads),
                static_cast<unsigned long long>(exec.reported_arena_bytes()));
            CHECK(diff < 5e-2f);
            exec.release(h);
        }

        // HTP0 on prepacked hexagon-tiled-v1 Q8_0 with slot eviction (C=2 < E=4).
        {
            mobi_moe::executor_options opts;
            opts.backend_kind = mobi_moe::executor_backend_kind::HTP;
            opts.backend_name = "HTP0";
            opts.max_slots = 2;
            mobi_moe::expert_executor exec(tiled_store, opts);
            uint64_t h = 0;
            CHECK(exec.prepare(&spec, &h) == SD_MOE_OK);
            CHECK(exec.active_backend_kind(h) == mobi_moe::executor_backend_kind::HTP);
            auto call = make_call(3, 1, h, H, K, T, x, ids, w, y_tiled_htp);
            CHECK(exec.run(&call) == SD_MOE_OK);
            const float diff_cpu = max_abs_diff(y_tiled_htp, y_cpu);
            const float diff_raw = max_abs_diff(y_tiled_htp, y_raw_htp);
            std::printf("  [htp0-tiled-q8_0 C=2] max_abs_vs_cpu=%.3e max_abs_vs_raw_htp=%.3e loads=%llu arena=%llu\n",
                diff_cpu, diff_raw,
                static_cast<unsigned long long>(exec.stats().slot_loads),
                static_cast<unsigned long long>(exec.reported_arena_bytes()));
            CHECK(diff_cpu < 5e-2f);
            CHECK(diff_raw < 1e-4f);
            exec.release(h);
        }
    }

    fs::remove_all(tmp, ec);
}

int main() {
    ggml_backend_load_all();
    test_file_backed_strategies_and_recovery();
    test_budget_clamping_and_unsupported_abi();
    test_manifest_edge_cases_and_tiled_format();
    test_htp_device_prepare_upload_run_if_available();
    std::printf("PASS: test-mobi-moe-bridge\n");
    return 0;
}
