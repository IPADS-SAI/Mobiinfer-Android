#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-quants.h"
#include "llama-moe-decode-split.h"
#include "llama-moe-env.h"
#include "llama-moe-prefetch-schedule.h"
#include "llama-moe-slot-manager.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace {

static void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static void set_env_var(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) {
        setenv(key, val, 1);
    } else {
        unsetenv(key);
    }
#endif
}

static void test_env_and_mode_parsing() {
    using llama_moe::decode_split::mode;
    using llama_moe::decode_split::parse_mode;

    check(parse_mode(nullptr) == mode::auto_mode, "null -> auto");
    check(parse_mode("") == mode::auto_mode, "empty -> auto");
    check(parse_mode("auto") == mode::auto_mode, "auto -> auto");
    check(parse_mode("AUTO") == mode::auto_mode, "AUTO -> auto");
    check(parse_mode("0") == mode::off, "0 -> off");
    check(parse_mode("off") == mode::off, "off -> off");
    check(parse_mode("false") == mode::off, "false -> off");
    check(parse_mode("no") == mode::off, "no -> off");
    check(parse_mode("1") == mode::on, "1 -> on");
    check(parse_mode("on") == mode::on, "on -> on");
    check(parse_mode("true") == mode::on, "true -> on");
    check(parse_mode("yes") == mode::on, "yes -> on");
    check(parse_mode("unknown") == mode::auto_mode, "unknown -> auto fallback");

    set_env_var("LLAMA_MOE_DECODE_SPLIT_OVERLAP", nullptr);
    check(llama_moe_env_config::from_env().decode_split_overlap == mode::auto_mode, "env unset -> auto");
    set_env_var("LLAMA_MOE_DECODE_SPLIT_OVERLAP", "0");
    check(llama_moe_env_config::from_env().decode_split_overlap == mode::off, "env 0 -> off");
    set_env_var("LLAMA_MOE_DECODE_SPLIT_OVERLAP", "1");
    check(llama_moe_env_config::from_env().decode_split_overlap == mode::on, "env 1 -> on");
    set_env_var("LLAMA_MOE_DECODE_SPLIT_OVERLAP", "auto");
    check(llama_moe_env_config::from_env().decode_split_overlap == mode::auto_mode, "env auto -> auto");
    set_env_var("LLAMA_MOE_DECODE_SPLIT_OVERLAP", nullptr);

    set_env_var("LLAMA_MOE_DECODE_SPLIT_DEFER_LOOKAHEAD", nullptr);
    set_env_var("LLAMA_MOE_DECODE_SPLIT_PROFILE", nullptr);
    {
        const auto cfg = llama_moe_env_config::from_env();
        check(cfg.decode_split_defer_lookahead, "defer lookahead defaults to true");
        check(!cfg.decode_split_profile, "decode split profile defaults to false");
    }
    set_env_var("LLAMA_MOE_DECODE_SPLIT_DEFER_LOOKAHEAD", "0");
    set_env_var("LLAMA_MOE_DECODE_SPLIT_PROFILE", "1");
    {
        const auto cfg = llama_moe_env_config::from_env();
        check(!cfg.decode_split_defer_lookahead, "defer lookahead=0 disables deferral");
        check(cfg.decode_split_profile, "decode split profile=1 enables profiling");
    }
    set_env_var("LLAMA_MOE_DECODE_SPLIT_DEFER_LOOKAHEAD", nullptr);
    set_env_var("LLAMA_MOE_DECODE_SPLIT_PROFILE", nullptr);
}

static void test_auto_policy_matrix() {
    using llama_moe::decode_split::mode;
    using llama_moe::decode_split::policy_input;
    using llama_moe::decode_split::should_enable;

    constexpr size_t kQ2KBytes = 1024u * 1024u;        // ~1.0 MiB/expert
    constexpr size_t kQ3KBytes = 1320u * 1024u;        // ~1.29 MiB/expert
    constexpr size_t kQ4KBytes = 1920u * 1024u;        // ~1.875 MiB/expert

    auto make = [](mode m, int32_t w, size_t bytes, int32_t rows = 4) {
        policy_input in;
        in.cfg_mode         = m;
        in.n_expert         = 256;
        in.effective_window = w;
        in.n_rows           = rows;
        in.expert_bytes     = bytes;
        in.window_mode      = true;
        return in;
    };

    // Narrow batches (n_rows == 1..3):
    // - Tight-window Q2_K (<= 40%) and medium/large (<= 50%) auto-enable starting at n_rows == 1.
    // - Higher-residency Q4_K (50% < W/E <= 75%, e.g. W=160/192) stays OFF at n_rows == 1
    //   and auto-enables for speculative batches (n_rows >= 2).
    // - Explicit mode::on enables any partial window for n_rows >= 1.
    check(should_enable(make(mode::auto_mode, 64, kQ2KBytes, 1)),   "Q2_K W=64 rows=1 auto ON");
    check(should_enable(make(mode::auto_mode, 64, kQ2KBytes, 2)),   "Q2_K W=64 rows=2 auto ON");
    check(should_enable(make(mode::auto_mode, 64, kQ2KBytes, 3)),   "Q2_K W=64 rows=3 auto ON");
    check(should_enable(make(mode::auto_mode, 96, kQ3KBytes, 1)),   "Q3_K W=96 rows=1 auto ON");
    check(should_enable(make(mode::auto_mode, 128, kQ3KBytes, 1)),  "Q3_K W=128 rows=1 auto ON");
    check(should_enable(make(mode::auto_mode, 96, kQ4KBytes, 1)),   "Q4_K W=96 rows=1 auto ON");
    check(should_enable(make(mode::auto_mode, 128, kQ4KBytes, 1)),  "Q4_K W=128 rows=1 auto ON");
    check(!should_enable(make(mode::auto_mode, 160, kQ4KBytes, 1)), "Q4_K W=160 rows=1 auto OFF");
    check(!should_enable(make(mode::auto_mode, 192, kQ4KBytes, 1)), "Q4_K W=192 rows=1 auto OFF");
    check(should_enable(make(mode::auto_mode, 160, kQ4KBytes, 2)),  "Q4_K W=160 rows=2 auto ON");
    check(should_enable(make(mode::auto_mode, 192, kQ4KBytes, 2)),  "Q4_K W=192 rows=2 auto ON");
    check(should_enable(make(mode::auto_mode, 96, kQ4KBytes, 3)),   "Q4_K W=96 rows=3 auto ON");
    check(should_enable(make(mode::on, 64, kQ2KBytes, 1)),          "Q2_K W=64 rows=1 explicit ON");
    check(should_enable(make(mode::on, 192, kQ4KBytes, 1)),         "Q4_K W=192 rows=1 explicit ON");
    check(should_enable(make(mode::on, 96, kQ4KBytes, 2)),          "Q4_K W=96 rows=2 explicit ON");

    // Q2_K high-hit tiers MUST stay OFF in auto mode (0 extra FastRPC).
    check(!should_enable(make(mode::auto_mode, 256, kQ2KBytes)), "Q2_K W=256 auto OFF");
    check(!should_enable(make(mode::auto_mode, 192, kQ2KBytes)), "Q2_K W=192 auto OFF");
    check(!should_enable(make(mode::auto_mode, 160, kQ2KBytes)), "Q2_K W=160 auto OFF");
    check(!should_enable(make(mode::auto_mode, 128, kQ2KBytes)), "Q2_K W=128 auto OFF");
    // Q2_K tight windows (<= 40%): ON.
    check(should_enable(make(mode::auto_mode, 96, kQ2KBytes)),   "Q2_K W=96 auto ON");
    check(should_enable(make(mode::auto_mode, 64, kQ2KBytes)),   "Q2_K W=64 auto ON");

    // Q3_K medium expert tier: ON at W <= 128, OFF at W=192.
    check(!should_enable(make(mode::auto_mode, 192, kQ3KBytes)), "Q3_K W=192 auto OFF");
    check(should_enable(make(mode::auto_mode, 128, kQ3KBytes)),  "Q3_K W=128 auto ON");
    check(should_enable(make(mode::auto_mode, 96, kQ3KBytes)),   "Q3_K W=96 auto ON");

    // Q4_K large expert tier: ON up to W=192 (<= 75%), OFF at all-resident W=256.
    check(!should_enable(make(mode::auto_mode, 256, kQ4KBytes)), "Q4_K W=256 auto OFF");
    check(should_enable(make(mode::auto_mode, 192, kQ4KBytes)),  "Q4_K W=192 auto ON");
    check(should_enable(make(mode::auto_mode, 160, kQ4KBytes)),  "Q4_K W=160 auto ON");
    check(should_enable(make(mode::auto_mode, 96, kQ4KBytes)),   "Q4_K W=96 auto ON");

    // Explicit overrides & hard safety gates.
    check(!should_enable(make(mode::off, 96, kQ4KBytes)),        "explicit OFF disables Q4_K W=96");
    check(should_enable(make(mode::on, 192, kQ2KBytes)),         "explicit ON enables Q2_K W=192");
    check(!should_enable(make(mode::on, 256, kQ4KBytes)),        "all-resident W>=E always OFF");
    check(!should_enable(make(mode::on, 0, kQ4KBytes)),          "W=0 always OFF");

    // Prefetch-reserve aware cache_slots threshold:
    // effective_window = cache_slots + prefetch_slots; policy evaluates cache_slots so
    // e.g. 16 GB Q3_K W=128+pf12 (140 total) enables decode-split while Q2_K W=128+pf12
    // and W=176+pf16 stay OFF and all-resident W>=E stays OFF.
    {
        auto make_pf = [](int32_t cache, int32_t pf, size_t bytes, int32_t rows = 1) {
            policy_input in;
            in.cfg_mode         = mode::auto_mode;
            in.n_expert         = 256;
            in.effective_window = cache + pf;
            in.prefetch_slots   = pf;
            in.n_rows           = rows;
            in.expert_bytes     = bytes;
            in.window_mode      = true;
            return in;
        };
        check(should_enable(make_pf(128, 12, kQ3KBytes, 1)),  "Q3_K W=128+pf12 (140) rows=1 auto ON");
        check(should_enable(make_pf(128, 12, kQ3KBytes, 4)),  "Q3_K W=128+pf12 (140) rows=4 auto ON");
        check(should_enable(make_pf(56,  8,  kQ3KBytes, 1)),  "Q3_K W=56+pf8 (64) rows=1 auto ON");
        check(should_enable(make_pf(96,  8,  kQ4KBytes, 1)),  "Q4_0 W=96+pf8 (104) rows=1 auto ON");
        check(should_enable(make_pf(192, 16, kQ4KBytes, 2)),  "Q4_K W=192+pf16 (208) rows=2 auto ON");
        check(!should_enable(make_pf(192, 16, kQ4KBytes, 1)), "Q4_K W=192+pf16 (208) rows=1 auto OFF");
        check(should_enable(make_pf(96,  8,  kQ2KBytes, 1)),  "Q2_K W=96+pf8 (104) rows=1 auto ON");
        check(!should_enable(make_pf(128, 12, kQ2KBytes, 4)), "Q2_K W=128+pf12 (140) auto OFF");
        check(!should_enable(make_pf(176, 16, kQ2KBytes, 4)), "Q2_K W=176+pf16 (192) auto OFF");
        check(!should_enable(make_pf(240, 16, kQ4KBytes, 4)), "all-resident W=240+pf16 (256) auto OFF");
    }

    auto blocked = make(mode::on, 96, kQ4KBytes);
    blocked.window_mode = false;
    check(!should_enable(blocked), "!window_mode always OFF");
    blocked = make(mode::on, 96, kQ4KBytes);
    blocked.slab_released = true;
    check(!should_enable(blocked), "slab_released always OFF");
    blocked = make(mode::on, 96, kQ4KBytes);
    blocked.shared_decode = true;
    check(!should_enable(blocked), "shared_decode always OFF");
    blocked = make(mode::on, 96, kQ4KBytes);
    blocked.direct_buft = true;
    check(!should_enable(blocked), "direct_buft always OFF");
}

static void test_partition_and_refresh() {
    using llama_moe::decode_split::partition_ids;
    using llama_moe::decode_split::plan_kind;
    using llama_moe::decode_split::refresh_phase_b_ids;

    const std::vector<int32_t> experts = { 2, 5, 7, 1,   5, 3, 2, 9 };
    const std::vector<int32_t> slots   = { 0, 1, 2, 3,   1, 4, 0, 5 };
    std::vector<int32_t> ids_a, ids_b;

    // 1. All hit
    {
        std::vector<uint8_t> is_miss(16, 0);
        const auto plan = partition_ids(experts.data(), slots.data(), experts.size(),
                                        is_miss.data(), is_miss.size(), ids_a, ids_b);
        check(plan.kind == plan_kind::all_hit, "all_hit kind");
        check(plan.n_hit_pos == 8 && plan.n_miss_pos == 0, "all_hit counts");
        check(ids_a == slots, "all_hit ids_a == slots");
        for (int32_t v : ids_b) check(v == -1, "all_hit ids_b all -1");
    }

    // 2. All miss
    {
        std::vector<uint8_t> is_miss(16, 1);
        const auto plan = partition_ids(experts.data(), slots.data(), experts.size(),
                                        is_miss.data(), is_miss.size(), ids_a, ids_b);
        check(plan.kind == plan_kind::all_miss, "all_miss kind");
        check(plan.n_hit_pos == 0 && plan.n_miss_pos == 8, "all_miss counts");
        check(ids_a == slots, "all_miss fallback ids_a == slots");
        for (int32_t v : ids_b) check(v == -1, "all_miss ids_b all -1");
    }

    // 3. Partial split with duplicate missed expert (expert 5 appears at pos 1 and pos 4)
    {
        std::vector<uint8_t> is_miss(16, 0);
        is_miss[5] = 1;
        is_miss[9] = 1;
        const auto plan = partition_ids(experts.data(), slots.data(), experts.size(),
                                        is_miss.data(), is_miss.size(), ids_a, ids_b);
        check(plan.kind == plan_kind::split, "split kind");
        check(plan.n_hit_pos == 5 && plan.n_miss_pos == 3, "split counts");
        const std::vector<int32_t> exp_a = { 0, -1, 2, 3,  -1, 4, 0, -1 };
        const std::vector<int32_t> exp_b = { -1, 1, -1, -1,  1, -1, -1, 5 };
        check(ids_a == exp_a, "split ids_a exact");
        check(ids_b == exp_b, "split ids_b exact");

        // Simulate joined retry relocating expert 5 from slot 1 -> slot 7
        refresh_phase_b_ids(experts.data(), experts.size(), is_miss.data(), is_miss.size(),
                            [](int32_t e) { return e == 5 ? 7 : 5; }, ids_b);
        const std::vector<int32_t> exp_b_refreshed = { -1, 7, -1, -1,  7, -1, -1, 5 };
        check(ids_b == exp_b_refreshed, "refresh_phase_b_ids updated relocated slot");
    }
}

static void fill_deterministic(std::vector<float> & v, uint32_t seed, float scale) {
    uint32_t s = seed;
    for (float & x : v) {
        s = s * 1664525u + 1013904223u;
        const float u = (float) ((s >> 8) & 0xFFFFu) / 32768.0f - 1.0f;
        x = u * scale;
    }
}

static std::vector<uint8_t> quantize_tensor_data(ggml_type type, const std::vector<float> & src, int64_t ne0, int64_t n_rows) {
    if (type == GGML_TYPE_F32) {
        std::vector<uint8_t> out(src.size() * sizeof(float));
        std::memcpy(out.data(), src.data(), out.size());
        return out;
    }
    const size_t row_bytes = ggml_row_size(type, ne0);
    std::vector<uint8_t> out((size_t) n_rows * row_bytes);
    for (int64_t r = 0; r < n_rows; ++r) {
        ggml_quantize_chunk(type, src.data() + r * ne0, out.data() + (size_t) r * row_bytes, 0, 1, ne0, nullptr);
    }
    return out;
}

static void run_graph_parity_case(
        ggml_backend_t cpu,
        ggml_type wtype,
        int64_t n_embd,
        int64_t n_ff,
        int64_t n_expert,
        int64_t n_used,
        int64_t n_tokens,
        const std::vector<int32_t> & full_ids,
        const std::vector<int32_t> & ids_a_data,
        const std::vector<int32_t> & ids_b_data,
        const char * label) {
    // Generate deterministic weights & activations.
    std::vector<float> gate_f((size_t) n_embd * n_ff * n_expert);
    std::vector<float> up_f((size_t) n_embd * n_ff * n_expert);
    std::vector<float> down_f((size_t) n_ff * n_embd * n_expert);
    std::vector<float> inp_f((size_t) n_embd * n_tokens);
    std::vector<float> w_f((size_t) n_used * n_tokens);
    fill_deterministic(gate_f, 101u, 0.25f);
    fill_deterministic(up_f,   202u, 0.25f);
    fill_deterministic(down_f, 303u, 0.25f);
    fill_deterministic(inp_f,  404u, 0.50f);
    fill_deterministic(w_f,    505u, 0.50f);

    const auto gate_raw = quantize_tensor_data(wtype, gate_f, n_embd, n_ff * n_expert);
    const auto up_raw   = quantize_tensor_data(wtype, up_f,   n_embd, n_ff * n_expert);
    const auto down_raw = quantize_tensor_data(wtype, down_f, n_ff,   n_embd * n_expert);

    auto eval = [&](bool split) -> std::vector<float> {
        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * gate_exps = ggml_new_tensor_3d(ctx, wtype, n_embd, n_ff, n_expert);
        ggml_tensor * up_exps   = ggml_new_tensor_3d(ctx, wtype, n_embd, n_ff, n_expert);
        ggml_tensor * down_exps = ggml_new_tensor_3d(ctx, wtype, n_ff, n_embd, n_expert);
        ggml_tensor * cur       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tokens);
        ggml_tensor * weights   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, n_used, n_tokens);

        ggml_tensor * ids_full = nullptr;
        ggml_tensor * ids_a    = nullptr;
        ggml_tensor * ids_b    = nullptr;
        ggml_tensor * experts  = nullptr;

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, false);

        if (!split) {
            ids_full = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
            ggml_tensor * g = ggml_mul_mat_id(ctx, gate_exps, cur, ids_full);
            ggml_tensor * u = ggml_mul_mat_id(ctx, up_exps,   cur, ids_full);
            ggml_tensor * a = ggml_swiglu_split(ctx, g, u);
            experts = ggml_mul_mat_id(ctx, down_exps, a, ids_full);
        } else {
            ids_a = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
            ids_b = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);

            ggml_tensor * gate_a = ggml_mul_mat_id(ctx, gate_exps, cur, ids_a);
            gate_a->op_params[0] = 1;
            ggml_tensor * up_a   = ggml_mul_mat_id(ctx, up_exps, cur, ids_a);
            up_a->op_params[0] = 1;
            ggml_tensor * act_a  = ggml_swiglu_split(ctx, gate_a, up_a);
            ggml_tensor * down_a = ggml_mul_mat_id(ctx, down_exps, act_a, ids_a);
            down_a->op_params[0] = 1;
            ggml_build_forward_expand(gf, down_a);

            ggml_tensor * gate_b = ggml_mul_mat_id(ctx, gate_exps, cur, ids_b);
            gate_b->op_params[0] = 1;
            ggml_tensor * up_b   = ggml_mul_mat_id(ctx, up_exps, cur, ids_b);
            up_b->op_params[0] = 1;
            ggml_tensor * act_b  = ggml_swiglu_split(ctx, gate_b, up_b);
            experts = ggml_mul_mat_id_inplace(ctx, down_exps, act_b, ids_b, down_a);
        }

        ggml_tensor * weighted = ggml_mul(ctx, experts, weights);
        ggml_build_forward_expand(gf, weighted);

        ggml_tensor * out = nullptr;
        for (int64_t i = 0; i < n_used; ++i) {
            ggml_tensor * ei = ggml_view_2d(ctx, weighted, n_embd, n_tokens, weighted->nb[2], (size_t) i * weighted->nb[1]);
            ggml_build_forward_expand(gf, ei);
            out = out ? ggml_add(ctx, out, ei) : ei;
        }
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        check(buf != nullptr, "alloc ctx tensors");
        ggml_backend_tensor_set(gate_exps, gate_raw.data(), 0, gate_raw.size());
        ggml_backend_tensor_set(up_exps,   up_raw.data(),   0, up_raw.size());
        ggml_backend_tensor_set(down_exps, down_raw.data(), 0, down_raw.size());
        ggml_backend_tensor_set(cur,       inp_f.data(),    0, inp_f.size() * sizeof(float));
        ggml_backend_tensor_set(weights,   w_f.data(),      0, w_f.size() * sizeof(float));
        if (!split) {
            ggml_backend_tensor_set(ids_full, full_ids.data(), 0, full_ids.size() * sizeof(int32_t));
        } else {
            ggml_backend_tensor_set(ids_a, ids_a_data.data(), 0, ids_a_data.size() * sizeof(int32_t));
            ggml_backend_tensor_set(ids_b, ids_b_data.data(), 0, ids_b_data.size() * sizeof(int32_t));
        }

        const ggml_status st = ggml_backend_graph_compute(cpu, gf);
        check(st == GGML_STATUS_SUCCESS, "graph compute succeeded");

        std::vector<float> res((size_t) n_embd * n_tokens);
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    };

    const auto ref   = eval(false);
    const auto split = eval(true);
    check(ref.size() == split.size(), "output size match");
    for (size_t i = 0; i < ref.size(); ++i) {
        check(std::isfinite(ref[i]) && std::isfinite(split[i]), "finite outputs");
    }
    if (std::memcmp(ref.data(), split.data(), ref.size() * sizeof(float)) != 0) {
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(ref[i] - split[i]));
        }
        std::fprintf(stderr, "FAIL [%s]: non-bit-exact mismatch max_diff=%g\n", label, max_diff);
        std::exit(1);
    }
}

static void test_bit_exact_graph_parity() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check(cpu != nullptr, "CPU backend init");

    // 1. Single-token decode (F32 & Q4_K): partial split, 0-miss, all-miss
    const std::vector<int32_t> full_1 = { 0, 3, 5, 7 };
    const std::vector<int32_t> part_a1 = { 0, -1, 5, -1 };
    const std::vector<int32_t> part_b1 = { -1, 3, -1, 7 };
    const std::vector<int32_t> all_m1(4, -1);

    run_graph_parity_case(cpu, GGML_TYPE_F32,  256, 256, 8, 4, 1, full_1, part_a1, part_b1, "F32 1tok partial");
    run_graph_parity_case(cpu, GGML_TYPE_F32,  256, 256, 8, 4, 1, full_1, full_1,  all_m1,  "F32 1tok 0-miss");
    run_graph_parity_case(cpu, GGML_TYPE_F32,  256, 256, 8, 4, 1, full_1, all_m1,  full_1,  "F32 1tok all-miss");
    run_graph_parity_case(cpu, GGML_TYPE_Q4_K, 256, 256, 8, 4, 1, full_1, part_a1, part_b1, "Q4_K 1tok partial");
    run_graph_parity_case(cpu, GGML_TYPE_Q4_K, 256, 256, 8, 4, 1, full_1, full_1,  all_m1,  "Q4_K 1tok 0-miss");
    run_graph_parity_case(cpu, GGML_TYPE_Q4_K, 256, 256, 8, 4, 1, full_1, all_m1,  full_1,  "Q4_K 1tok all-miss");

    // 2. 4-token speculative verify batch (Q4_K): hits + misses with duplicate missed experts across rows
    const std::vector<int32_t> full_4 = {
        0, 1, 2, 3,
        1, 4, 2, 5,
        6, 0, 4, 7,
        3, 5, 6, 1
    };
    // Experts {4, 5, 7} are misses -> Phase B; {0, 1, 2, 3, 6} are hits -> Phase A.
    const std::vector<int32_t> part_a4 = {
        0,  1,  2,  3,
        1, -1,  2, -1,
        6,  0, -1, -1,
        3, -1,  6,  1
    };
    const std::vector<int32_t> part_b4 = {
        -1, -1, -1, -1,
        -1,  4, -1,  5,
        -1, -1,  4,  7,
        -1,  5, -1, -1
    };
    run_graph_parity_case(cpu, GGML_TYPE_Q4_K, 256, 256, 8, 4, 4, full_4, part_a4, part_b4, "Q4_K 4tok partial");

    ggml_backend_free(cpu);
}

static void test_slot_manager_pin_and_exception_unwind() {
    std::mutex mtx;
    llama_moe::slot_manager mgr(mtx, /*n_expert=*/16, /*n_slots=*/6, /*demand_slots=*/6,
                                /*unified=*/true, /*pf_slots=*/0, /*pf_probation=*/false);

    // Pre-populate slots 0..5 with experts 0..5 so window is full.
    for (int32_t e = 0; e < 6; ++e) {
        std::lock_guard<std::mutex> lk(mtx);
        auto r = mgr.acquire(e, {1, 0});
        check(r.owner && r.request.slot >= 0, "warmup acquire");
        check(mgr.complete(r.request), "warmup complete");
    }

    // Simulate Phase A: experts {0, 1, 2} are hits, {10, 11} are misses.
    // Pin S_hit U S_miss -> eviction for {10, 11} MUST NOT evict {0, 1, 2} (S_hit ∩ S_miss == ∅)!
    const std::vector<int32_t> selected = { 0, 1, 2, 10, 11 };
    int32_t hit_slots[3] = { -1, -1, -1 };
    for (int i = 0; i < 3; ++i) {
        std::lock_guard<std::mutex> lk(mtx);
        hit_slots[i] = mgr.resident_slot(i);
        check(hit_slots[i] >= 0, "hit resident before pin");
    }

    bool rolled_back = false;
    try {
        std::unique_lock<std::mutex> lk(mtx);
        mgr.pin_selected(selected.data(), selected.size());
        std::vector<llama_moe::slot_manager::ticket> owned;

        auto guard = llama_moe::decode_split::make_unwind_guard([&]() {
            if (!lk.owns_lock()) lk.lock();
            for (const auto & t : owned) {
                mgr.fail(t, nullptr);
            }
            mgr.release_selected();
            rolled_back = true;
        });

        for (int32_t e : selected) {
            auto r = mgr.acquire(e, {2, 0});
            check((bool) r.request, "acquire under pin");
            if (r.owner) {
                owned.push_back(r.request);
                // S_miss slot must never collide with any S_hit slot!
                for (int i = 0; i < 3; ++i) {
                    check(r.request.slot != hit_slots[i], "S_hit and S_miss slots must be disjoint");
                }
            }
        }
        check(owned.size() == 2, "two misses owned");

        // Simulate an I/O exception before Phase B commits.
        lk.unlock();
        throw std::runtime_error("simulated UFS read failure");
    } catch (const std::runtime_error &) {
        // Expected
    }

    check(rolled_back, "unwind guard executed on exception");

    // Verify zero leaks / zero stuck Loading slots after unwind:
    // Hits 0..2 are still resident, misses 10..11 are not stuck in Loading, and subsequent acquires succeed.
    {
        std::lock_guard<std::mutex> lk(mtx);
        for (int i = 0; i < 3; ++i) {
            check(mgr.resident_slot(i) == hit_slots[i], "hits intact after rollback");
        }
        check(mgr.lookup(10).state == llama_moe::slot_manager::phase::failed, "miss 10 transitioned to failed");
        check(mgr.lookup(11).state == llama_moe::slot_manager::phase::failed, "miss 11 transitioned to failed");

        // Subsequent acquire + complete succeeds cleanly with no leaked pin (including retrying expert 10).
        auto r10 = mgr.acquire(10, {3, 0});
        check(r10.owner && mgr.complete(r10.request), "post-rollback retry expert 10 succeeds");
        auto r = mgr.acquire(12, {3, 0});
        check(r.owner && mgr.complete(r.request), "post-rollback acquire/complete succeeds");
    }

    // Verify commit() suppresses rollback.
    bool fired = false;
    {
        auto g = llama_moe::decode_split::make_unwind_guard([&]() { fired = true; });
        g.commit();
    }
    check(!fired, "committed unwind guard must not run rollback");
}

static void test_last_moe_layer_refresh_routing() {
    using llama_moe::prefetch_schedule;

    // 40-layer MoE model (first=0, last=39), env_horizon=2:
    //   - L37 (horizon=2): kb=0 -> target=38 (refresh_near), kb=1 -> target=39 (refresh_far!)
    check(!prefetch_schedule::should_refresh_far(true, 2, 0, 38, 39),  "L37->L38 not far");
    check(prefetch_schedule::should_refresh_near(true, 2, 2, 0, 38, 0, 39, false), "L37->L38 near");
    check(prefetch_schedule::should_refresh_far(true, 2, 1, 39, 39),   "L37->L39 far (last_moe_layer included)");
    check(!prefetch_schedule::should_refresh_near(true, 2, 2, 1, 39, 0, 39, false), "L37->L39 not near");

    //   - L38 (horizon=1 because only L39 remains): kb=0 -> target=39 MUST near-refine L37's plan!
    check(!prefetch_schedule::should_refresh_far(true, 1, 0, 39, 39),  "L38->L39 not far");
    check(prefetch_schedule::should_refresh_near(true, 1, 2, 0, 39, 0, 39, false), "L38->L39 near-refines L37 plan");

    //   - L0 (horizon=2): kb=0 -> target=1 with extra_h1_front=true must NOT refresh_near
    check(!prefetch_schedule::should_refresh_near(true, 2, 2, 0, 1, 0, 39, true), "L0->L1 extra_h1_front skips refresh_near");

    //   - Tiny 2-layer model (first=0, last=1), env_horizon=2: L0->L1 has no far predecessor (1-2 < 0)
    check(!prefetch_schedule::should_refresh_near(true, 1, 2, 0, 1, 0, 1, false), "2-layer model L0->L1 has no far plan");

    //   - Tiny 3-layer model (first=0, last=2), env_horizon=2: L0->L2 far, L1->L2 near-refines!
    check(prefetch_schedule::should_refresh_far(true, 2, 1, 2, 2), "3-layer L0->L2 far");
    check(prefetch_schedule::should_refresh_near(true, 1, 2, 0, 2, 0, 2, false), "3-layer L1->L2 near-refines");

    //   - env_horizon == 1 or refresh_enabled == false: always OFF
    check(!prefetch_schedule::should_refresh_near(true, 1, 1, 0, 39, 0, 39, false), "env_horizon=1 disables near refresh");
    check(!prefetch_schedule::should_refresh_far(false, 2, 1, 39, 39), "refresh=0 disables far refresh");

    //   - Verify refresh_schedule allocates & refines slot `last_moe_layer` (39) cleanly without OOB.
    prefetch_schedule sched;
    sched.resize(40);
    check(sched.begin(39, /*epoch=*/7, /*limit=*/8), "begin plan for last_moe_layer=39");
    sched.created(39, 7, 12);
    sched.created(39, 7, 34);
    check(sched.refine(39, 7), "near refine plan for last_moe_layer=39");
    check(sched.allowance(39, 7, true) == 6, "near allowance accounts for 2 far-created experts");
}

} // namespace

int main() {
    test_env_and_mode_parsing();
    test_auto_policy_matrix();
    test_last_moe_layer_refresh_routing();
    test_partition_and_refresh();
    test_bit_exact_graph_parity();
    test_slot_manager_pin_and_exception_unwind();
    // Verify core auto policy stays conservative for Q2_K W=128..166 across 5/6/8 rows
    // (explicit Qwen4 single-HTP opt-in is gated in Android moe_runtime.cpp via LLAMA_MOE_DECODE_SPLIT_OVERLAP=1).
    for (int32_t w : { 128, 166, 167 }) {
        for (int32_t rows : { 5, 6, 8 }) {
            llama_moe::decode_split::policy_input pin{};
            pin.window_mode   = true;
            pin.n_rows        = rows;
            pin.effective_window  = w;
            pin.n_expert      = 256;
            pin.expert_bytes  = 1100LL * 1024LL; // ~1.07 MiB Q2_K
            if (llama_moe::decode_split::should_enable(pin)) {
                std::fprintf(stderr, "FAIL: core auto should_enable must stay false for Q2_K W=%d rows=%d\n", w, rows);
                return 1;
            }
        }
    }

    std::printf("PASS: test-moe-decode-split (all cases bit-exact & unwind clean)\n");
    return 0;
}
