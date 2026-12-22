// Host unit tests for mobi_moe::expert_store and mobi_moe::expert_executor
// (SDCPP MoE bridge runtime). No SDCPP checkout, Android SDK, or DSP required.

#include "expert_executor.h"
#include "expert_store.h"
#include "sd_moe_abi.h"

#include "ggml.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cassert>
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
#include <string>
#include <vector>

namespace fs = std::filesystem;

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
        m = std::max(m, std::fabs(a[i] - b[i]));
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

    const fs::path tmp = fs::temp_directory_path() / "test-mobi-moe-bridge";
    std::error_code ec;
    fs::remove_all(tmp, ec);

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

    // Fault injection + recovery test.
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
    desc.gate = {"model.layers.0.mlp.experts.gate_proj.weight", "", GGML_TYPE_F32, {32, 64, 16}, 0, bpe, bpe, std::vector<uint8_t>(bpe * 16, 0), {}, false, {}};
    desc.up   = {"model.layers.0.mlp.experts.up_proj.weight",   "", GGML_TYPE_F32, {32, 64, 16}, 0, bpe, bpe, std::vector<uint8_t>(bpe * 16, 0), {}, false, {}};
    desc.down = {"model.layers.0.mlp.experts.down_proj.weight", "", GGML_TYPE_F32, {64, 32, 16}, 0, bpe, bpe, std::vector<uint8_t>(bpe * 16, 0), {}, false, {}};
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
    // Explicit HTP requirement fails loudly on CPU-only host (no silent fallback).
    {
        mobi_moe::executor_options opts;
        opts.max_slots = 2;
        opts.backend_kind = mobi_moe::executor_backend_kind::HTP;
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
}

int main() {
    test_file_backed_strategies_and_recovery();
    test_budget_clamping_and_unsupported_abi();
    std::printf("PASS: test-mobi-moe-bridge\n");
    return 0;
}
