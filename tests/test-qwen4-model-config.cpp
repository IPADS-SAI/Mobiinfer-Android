// Dedicated host unit tests for single-point model/graph/DFlash/Qwen4/QSA/Delta-Net
// environment config parsing (src/llama-model-config.h).

#include "llama-model-config.h"

#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

void check_cond(const char * expr, bool ok, int line) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(expr) check_cond(#expr, (bool)(expr), __LINE__)

struct ScopedEnv {
    std::string key;
    bool        had_prev = false;
    std::string prev_val;

    ScopedEnv(const char * k, const char * val) : key(k) {
        if (const char * old = std::getenv(k)) {
            had_prev = true;
            prev_val = old;
        }
        set(val);
    }

    ~ScopedEnv() {
        if (had_prev) {
            set(prev_val.c_str());
        } else {
            unset();
        }
    }

    void set(const char * val) const {
#ifdef _WIN32
        _putenv_s(key.c_str(), val ? val : "");
#else
        if (val) {
            setenv(key.c_str(), val, 1);
        } else {
            unsetenv(key.c_str());
        }
#endif
    }

    void unset() const {
#ifdef _WIN32
        _putenv_s(key.c_str(), "");
#else
        unsetenv(key.c_str());
#endif
    }

    ScopedEnv(const ScopedEnv &) = delete;
    ScopedEnv & operator=(const ScopedEnv &) = delete;
};

using kv_map = std::unordered_map<std::string, std::string>;

llama_model_config parse_map(const kv_map & env_map) {
    return llama_model_config::from_lookup([&](const char * name) -> const char * {
        if (!name) return nullptr;
        auto it = env_map.find(name);
        return it == env_map.end() ? nullptr : it->second.c_str();
    });
}

void test_defaults() {
    const auto cfg = parse_map({});
    CHECK(cfg.dflash_sel_cpu == false);
    CHECK(cfg.dflash_sync_scope == 0);
    CHECK(!cfg.dflash_tag_enc());
    CHECK(!cfg.dflash_tag_nf());
    CHECK(!cfg.dflash_tag_selector());
    CHECK(cfg.dflash_slice_opt == true);
    CHECK(cfg.a4_fake_gather == false);
    CHECK(cfg.q4_hc_fused == true);
    CHECK(cfg.q4_hc_fused_explicit == false);
    CHECK(cfg.q4_hc_group_norm == 2);
    CHECK(cfg.qwen4_ple_hoist == 1);
    CHECK(cfg.should_hoist_ple(1) == true);
    CHECK(cfg.should_hoist_ple(256) == true);
    CHECK(cfg.should_hoist_ple(257) == false);
    CHECK(cfg.qwen4_ple_prefetch == true);
    CHECK(cfg.qsa_block_topk == true);
    CHECK(cfg.qsa_blk_cache == true);
    CHECK(cfg.qsa_blk_cache_f32 == false);
    CHECK(cfg.q4_fused_rs_verify == 0);
    CHECK(cfg.mb_token_embd_debug == false);
    CHECK(cfg.mb_dump_inp_embd == false);
    CHECK(cfg.format_summary().empty());
}

void test_dflash_sync_scope_truth_table() {
    struct Case {
        const char * raw;
        int  want_scope;
        bool want_enc;
        bool want_nf;
        bool want_sel;
    };
    const Case cases[] = {
        {"0",   0, false, false, false},
        {"1",   1, false, false, true},
        {"2",   2, true,  false, true},
        {"3",   3, false, true,  true},
        {"4",   4, true,  true,  true},
        {"5",   5, true,  true,  true},
        {"6",   6, true,  true,  true},
        {"7",   7, false, false, false},
        {"8",   0, false, false, false},
        {"12",  0, false, false, false},
        {"abc", 0, false, false, false},
        {"",    0, false, false, false},
    };
    for (const auto & c : cases) {
        const auto cfg = parse_map({{"LLAMA_Q4_DFLASH_SYNC_SCOPE", c.raw}});
        CHECK(cfg.dflash_sync_scope == c.want_scope);
        CHECK(cfg.dflash_tag_enc() == c.want_enc);
        CHECK(cfg.dflash_tag_nf() == c.want_nf);
        CHECK(cfg.dflash_tag_selector() == c.want_sel);
    }

    // DFlash slice opt kill switch (exact "0" disables; "01" or "1" keeps on)
    CHECK(parse_map({{"LLAMA_Q4_DFLASH_SLICE_OPT", "0"}}).dflash_slice_opt == false);
    CHECK(parse_map({{"LLAMA_Q4_DFLASH_SLICE_OPT", "1"}}).dflash_slice_opt == true);
    CHECK(parse_map({{"LLAMA_Q4_DFLASH_SLICE_OPT", "01"}}).dflash_slice_opt == true);
    CHECK(parse_map({{"LLAMA_Q4_DFLASH_SLICE_OPT", ""}}).dflash_slice_opt == true);

    // DFlash selector CPU & A4 fake gather
    CHECK(parse_map({{"LLAMA_Q4_DFLASH_SEL_CPU", "1"}}).dflash_sel_cpu == true);
    CHECK(parse_map({{"LLAMA_Q4_DFLASH_SEL_CPU", "0"}}).dflash_sel_cpu == false);
    CHECK(parse_map({{"LLAMA_Q4_DFLASH_SEL_CPU", ""}}).dflash_sel_cpu == false);
    CHECK(parse_map({{"LLAMA_A4_FAKEGATHER", "1"}}).a4_fake_gather == true);
    CHECK(parse_map({{"LLAMA_A4_FAKEGATHER", "0"}}).a4_fake_gather == false);
}

void test_qwen4_hc_ple_qsa_and_deltanet() {
    // HC fused / group norm coupling & device auto-gating
    {
        const auto c = parse_map({{"LLAMA_Q4_HC_FUSED", "0"}});
        CHECK(c.q4_hc_fused == false);
        CHECK(c.q4_hc_fused_explicit == true);
        CHECK(c.q4_hc_group_norm == 0);
        // When group_norm takes its coupled default (0), only q4_hc_fused=0 appears
        CHECK(c.format_summary() == "q4_hc_fused=0");
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_CPU, "CPU"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "HTP0"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "CUDA0"));
    }
    {
        const auto c = parse_map({{"LLAMA_Q4_HC_FUSED", "1"}});
        CHECK(c.q4_hc_fused == true);
        CHECK(c.q4_hc_fused_explicit == true);
        CHECK(c.q4_hc_group_norm == 2);
        CHECK(c.format_summary() == "q4_hc_fused=1");
        CHECK(c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_CPU, "CPU"));
        CHECK(c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "HTP0"));
        CHECK(c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "CUDA0"));
        CHECK(c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_IGPU, "Vulkan0"));
        CHECK(c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "MTL0"));
        CHECK(c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_ACCEL, "BLAS"));
    }
    {
        const auto c = parse_map({{"LLAMA_Q4_HC_FUSED", ""}});
        CHECK(c.q4_hc_fused == true);
        CHECK(c.q4_hc_fused_explicit == false);
        CHECK(c.format_summary().empty());
    }
    {
        const auto c = parse_map({});
        CHECK(c.q4_hc_fused == true);
        CHECK(c.q4_hc_fused_explicit == false);
        CHECK(c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_CPU, "CPU"));
        CHECK(c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "HTP0"));
        CHECK(c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "HTP-MDEV"));
        CHECK(c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_ACCEL, "HTP0"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "CUDA0"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_IGPU, "CUDA0"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "Vulkan0"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_IGPU, "Vulkan0"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "MTL0"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "ROCm0"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, "SYCL0"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_ACCEL, "BLAS"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_META, "CUDA0,CUDA1"));
        CHECK(!c.should_use_q4_hc_fused(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    }
    {
        const auto c = parse_map({{"LLAMA_Q4_HC_FUSED", "0"}, {"LLAMA_Q4_HC_GROUP_NORM", "1"}});
        CHECK(c.q4_hc_fused == false);
        CHECK(c.q4_hc_group_norm == 1);
        CHECK(c.format_summary().find("q4_hc_fused=0") != std::string::npos);
        CHECK(c.format_summary().find("q4_hc_group_norm=1") != std::string::npos);
    }
    CHECK(parse_map({{"LLAMA_Q4_HC_GROUP_NORM", "2"}}).q4_hc_group_norm == 2);
    CHECK(parse_map({{"LLAMA_Q4_HC_GROUP_NORM", "0"}}).q4_hc_group_norm == 0);
    CHECK(parse_map({{"LLAMA_Q4_HC_GROUP_NORM", "invalid"}}).q4_hc_group_norm == 0);
    CHECK(parse_map({{"LLAMA_Q4_HC_GROUP_NORM", ""}}).q4_hc_group_norm == 0);

    // PLE hoist modes
    {
        const auto c0 = parse_map({{"LLAMA_QWEN4_PLE_HOIST", "0"}});
        CHECK(c0.qwen4_ple_hoist == 0);
        CHECK(!c0.should_hoist_ple(1));
        CHECK(!c0.should_hoist_ple(512));

        const auto c2 = parse_map({{"LLAMA_QWEN4_PLE_HOIST", "2"}});
        CHECK(c2.qwen4_ple_hoist == 2);
        CHECK(c2.should_hoist_ple(1));
        CHECK(c2.should_hoist_ple(1024));

        const auto c_other = parse_map({{"LLAMA_QWEN4_PLE_HOIST", "junk"}});
        CHECK(c_other.qwen4_ple_hoist == 1);
        CHECK(c_other.should_hoist_ple(256));
        CHECK(!c_other.should_hoist_ple(257));
    }

    // PLE prefetch & QSA
    CHECK(parse_map({{"LLAMA_QWEN4_PLE_PREFETCH", "0"}}).qwen4_ple_prefetch == false);
    CHECK(parse_map({{"LLAMA_QWEN4_PLE_PREFETCH", "1"}}).qwen4_ple_prefetch == true);
    CHECK(parse_map({{"LLAMA_QWEN4_PLE_PREFETCH", ""}}).qwen4_ple_prefetch == true);

    CHECK(parse_map({{"LLAMA_QSA_BLOCK_TOPK", "0"}}).qsa_block_topk == false);
    CHECK(parse_map({{"LLAMA_QSA_BLOCK_TOPK", "1"}}).qsa_block_topk == true);
    CHECK(parse_map({{"LLAMA_QSA_BLOCK_TOPK", ""}}).qsa_block_topk == true);

    CHECK(parse_map({{"LLAMA_QSA_BLK_CACHE", "0"}}).qsa_blk_cache == false);
    CHECK(parse_map({{"LLAMA_QSA_BLK_CACHE", "1"}}).qsa_blk_cache == true);
    CHECK(parse_map({{"LLAMA_QSA_BLK_CACHE_TYPE", "f32"}}).qsa_blk_cache_f32 == true);
    CHECK(parse_map({{"LLAMA_QSA_BLK_CACHE_TYPE", "F32"}}).qsa_blk_cache_f32 == true);
    CHECK(parse_map({{"LLAMA_QSA_BLK_CACHE_TYPE", "f16"}}).qsa_blk_cache_f32 == false);
    CHECK(parse_map({{"LLAMA_QSA_BLK_CACHE_TYPE", "q8_0"}}).qsa_blk_cache_f32 == false);

    // Delta-Net fused RS verify
    CHECK(parse_map({{"LLAMA_Q4_FUSED_RS_VERIFY", "1"}}).q4_fused_rs_verify == 1);
    CHECK(parse_map({{"LLAMA_Q4_FUSED_RS_VERIFY", "2"}}).q4_fused_rs_verify == 2);
    CHECK(parse_map({{"LLAMA_Q4_FUSED_RS_VERIFY", "0"}}).q4_fused_rs_verify == 0);
    CHECK(parse_map({{"LLAMA_Q4_FUSED_RS_VERIFY", "3"}}).q4_fused_rs_verify == 0);
    CHECK(parse_map({{"LLAMA_Q4_FUSED_RS_VERIFY", "12"}}).q4_fused_rs_verify == 0);

    // Diagnostics
    CHECK(parse_map({{"MB_TOKEN_EMBD_DEBUG", ""}}).mb_token_embd_debug == true);
    CHECK(parse_map({{"MB_TOKEN_EMBD_DEBUG", "1"}}).mb_token_embd_debug == true);
    CHECK(parse_map({{"MB_DUMP_INP_EMBD", ""}}).mb_dump_inp_embd == false);
    CHECK(parse_map({{"MB_DUMP_INP_EMBD", "0"}}).mb_dump_inp_embd == false);
    CHECK(parse_map({{"MB_DUMP_INP_EMBD", "1"}}).mb_dump_inp_embd == true);
}

void test_dynamic_reread_and_summary() {
    ScopedEnv g_sel("LLAMA_Q4_DFLASH_SEL_CPU", nullptr);
    ScopedEnv g_scope("LLAMA_Q4_DFLASH_SYNC_SCOPE", nullptr);
    ScopedEnv g_hc("LLAMA_Q4_HC_FUSED", nullptr);
    ScopedEnv g_gn("LLAMA_Q4_HC_GROUP_NORM", nullptr);
    ScopedEnv g_ple("LLAMA_QWEN4_PLE_HOIST", nullptr);
    ScopedEnv g_pf("LLAMA_QWEN4_PLE_PREFETCH", nullptr);
    ScopedEnv g_topk("LLAMA_QSA_BLOCK_TOPK", nullptr);
    ScopedEnv g_blk("LLAMA_QSA_BLK_CACHE", nullptr);
    ScopedEnv g_blkt("LLAMA_QSA_BLK_CACHE_TYPE", nullptr);
    ScopedEnv g_rs("LLAMA_Q4_FUSED_RS_VERIFY", nullptr);
    ScopedEnv g_dump("MB_DUMP_INP_EMBD", nullptr);

    const auto c0 = llama_model_config::from_env();
    CHECK(c0.format_summary().empty());
    CHECK(!c0.dflash_sel_cpu);
    CHECK(c0.q4_hc_fused);
    CHECK(!c0.q4_hc_fused_explicit);
    CHECK(c0.qsa_blk_cache);

    g_sel.set("1");
    g_scope.set("5");
    g_hc.set("1");
    g_ple.set("2");
    g_pf.set("0");
    g_topk.set("0");
    g_blk.set("0");
    g_blkt.set("F32");
    g_rs.set("2");
    g_dump.set("1");

    const auto c1 = llama_model_config::from_env();
    CHECK(c1.dflash_sel_cpu == true);
    CHECK(c1.dflash_sync_scope == 5);
    CHECK(c1.q4_hc_fused == true);
    CHECK(c1.q4_hc_fused_explicit == true);
    CHECK(c1.qwen4_ple_hoist == 2);
    CHECK(c1.qwen4_ple_prefetch == false);
    CHECK(c1.qsa_block_topk == false);
    CHECK(c1.qsa_blk_cache == false);
    CHECK(c1.qsa_blk_cache_f32 == true);
    CHECK(c1.q4_fused_rs_verify == 2);
    CHECK(c1.mb_dump_inp_embd == true);

    const std::string s1 = c1.format_summary();
    const std::string s2 = llama_model_config::from_env().format_summary();
    CHECK(s1 == s2);
    CHECK(s1.find("dflash_sel_cpu=1") != std::string::npos);
    CHECK(s1.find("dflash_sync_scope=5") != std::string::npos);
    CHECK(s1.find("q4_hc_fused=1") != std::string::npos);
    CHECK(s1.find("qwen4_ple_hoist=2") != std::string::npos);
    CHECK(s1.find("qwen4_ple_prefetch=0") != std::string::npos);
    CHECK(s1.find("qsa_block_topk=0") != std::string::npos);
    CHECK(s1.find("qsa_blk_cache=0") != std::string::npos);
    CHECK(s1.find("qsa_blk_cache_type=f32") != std::string::npos);
    CHECK(s1.find("q4_fused_rs_verify=2") != std::string::npos);
    CHECK(s1.find("mb_dump_inp_embd=1") != std::string::npos);

    // Mutate back within same process: must observe new values immediately (no static cache)
    g_sel.set("0");
    g_scope.unset();
    g_hc.unset();
    g_pf.set("1");
    g_topk.set("1");
    g_blk.set("1");
    g_blkt.unset();
    g_rs.unset();
    g_ple.unset();
    g_dump.unset();

    const auto c2 = llama_model_config::from_env();
    CHECK(!c2.dflash_sel_cpu);
    CHECK(c2.dflash_sync_scope == 0);
    CHECK(c2.q4_hc_fused == true);
    CHECK(!c2.q4_hc_fused_explicit);
    CHECK(c2.qwen4_ple_prefetch == true);
    CHECK(c2.qsa_block_topk == true);
    CHECK(c2.qsa_blk_cache == true);
    CHECK(c2.format_summary().empty());
}

void test_single_var_from_env_helpers() {
    ScopedEnv g_sel("LLAMA_Q4_DFLASH_SEL_CPU", nullptr);
    ScopedEnv g_topk("LLAMA_QSA_BLOCK_TOPK", nullptr);
    ScopedEnv g_rs("LLAMA_Q4_FUSED_RS_VERIFY", nullptr);
    ScopedEnv g_tokdbg("MB_TOKEN_EMBD_DEBUG", nullptr);
    ScopedEnv g_dump("MB_DUMP_INP_EMBD", nullptr);

    CHECK(llama_model_config::dflash_sel_cpu_from_env() == false);
    CHECK(llama_model_config::qsa_block_topk_from_env() == true);
    CHECK(llama_model_config::q4_fused_rs_verify_from_env() == 0);
    CHECK(llama_model_config::mb_token_embd_debug_from_env() == false);
    CHECK(llama_model_config::mb_dump_inp_embd_from_env() == false);

    g_sel.set("1");
    g_topk.set("0");
    g_rs.set("2");
    g_tokdbg.set("");
    g_dump.set("1");

    CHECK(llama_model_config::dflash_sel_cpu_from_env() == true);
    CHECK(llama_model_config::qsa_block_topk_from_env() == false);
    CHECK(llama_model_config::q4_fused_rs_verify_from_env() == 2);
    CHECK(llama_model_config::mb_token_embd_debug_from_env() == true);
    CHECK(llama_model_config::mb_dump_inp_embd_from_env() == true);

    g_rs.set("1");
    g_topk.set("1");
    CHECK(llama_model_config::q4_fused_rs_verify_from_env() == 1);
    CHECK(llama_model_config::qsa_block_topk_from_env() == true);

    g_rs.set("9");
    CHECK(llama_model_config::q4_fused_rs_verify_from_env() == 0);
}

void test_dspine_env_config() {
    // 1. Defaults via empty lookup
    {
        const auto cfg = llama_dspine_env_config::from_lookup(nullptr);
        CHECK(cfg.loaded == true);
        CHECK(cfg.tail_steps_ovr == -1);
        CHECK(cfg.topk_cand_ovr == 0);
        CHECK(cfg.no_bridge_ovr == false);
        CHECK(cfg.no_selector_ovr == false);
        CHECK(cfg.no_minitail_ovr == false);
        CHECK(cfg.mt_threads_ovr == 0);
        CHECK(cfg.mt_lm_cache == true);
        CHECK(cfg.sel_topk_ovr == 0);
        CHECK(cfg.qsa_fa_ovr == -1);
        CHECK(cfg.qsa_bucket == true);
        CHECK(cfg.core_cache_off == false);
        CHECK(cfg.core_type_ovr == GGML_TYPE_COUNT);
        CHECK(cfg.emb_on_dev == true);
        CHECK(cfg.profile_sel == false);
        CHECK(cfg.k_sel_ovr == 0);
        CHECK(cfg.fallback_mode == 0);
        CHECK(cfg.fallback_wloc == 0);
    }

    // 2. All explicit overrides via injectable lookup
    {
        std::unordered_map<std::string, std::string> env = {
            {"LLAMA_DSPINE_TAIL_STEPS",    "3"},
            {"LLAMA_DSPINE_TOPK_CAND",     "512"},
            {"LLAMA_DSPINE_NO_BRIDGE",     "1"},
            {"LLAMA_DSPINE_NO_SELECTOR",   "1"},
            {"LLAMA_DSPINE_NO_MINITAIL",   "1"},
            {"LLAMA_DSPINE_MT_THREADS",    "4"},
            {"LLAMA_DSPINE_MT_LM_CACHE",   "0"},
            {"LLAMA_DSPINE_SEL_TOPK",      "24"},
            {"LLAMA_DSPINE_QSA_FA",        "2"},
            {"LLAMA_DSPINE_QSA_BUCKET",    "0"},
            {"LLAMA_DSPINE_PROFILE_SEL",   "1"},
            {"LLAMA_DSPINE_K_SEL",         "4096"},
            {"LLAMA_DSPINE_FALLBACK_MODE", "1"},
            {"LLAMA_DSPINE_FALLBACK_WLOC", "1024"},
            {"LLAMA_DSPINE_EMB_ON_DEV",    "off"},
            {"LLAMA_DSPINE_CORE_TYPE",     "Q8_0"},
        };
        const auto cfg = llama_dspine_env_config::from_lookup([&](const char * k) -> const char * {
            auto it = env.find(k);
            return it == env.end() ? nullptr : it->second.c_str();
        });
        CHECK(cfg.loaded == true);
        CHECK(cfg.tail_steps_ovr == 3);
        CHECK(cfg.topk_cand_ovr == 512);
        CHECK(cfg.no_bridge_ovr == true);
        CHECK(cfg.no_selector_ovr == true);
        CHECK(cfg.no_minitail_ovr == true);
        CHECK(cfg.mt_threads_ovr == 4);
        CHECK(cfg.mt_lm_cache == false);
        CHECK(cfg.sel_topk_ovr == 24);
        CHECK(cfg.qsa_fa_ovr == 2);
        CHECK(cfg.qsa_bucket == false);
        CHECK(cfg.profile_sel == true);
        CHECK(cfg.k_sel_ovr == 4096);
        CHECK(cfg.fallback_mode == 1);
        CHECK(cfg.fallback_wloc == 1024);
        CHECK(cfg.emb_on_dev == false);
        CHECK(cfg.core_cache_off == false);
        CHECK(cfg.core_type_ovr == GGML_TYPE_Q8_0);
    }

    // 3. CORE_TYPE variants + malformed integer fallback
    {
        auto lookup_one = [](const char * key, const char * val) {
            return llama_dspine_env_config::from_lookup([=](const char * k) -> const char * {
                return std::strcmp(k, key) == 0 ? val : nullptr;
            });
        };
        CHECK(lookup_one("LLAMA_DSPINE_CORE_TYPE", "off").core_cache_off == true);
        CHECK(lookup_one("LLAMA_DSPINE_CORE_TYPE", "0").core_cache_off == true);
        CHECK(lookup_one("LLAMA_DSPINE_CORE_TYPE", "f16").core_type_ovr == GGML_TYPE_F16);
        CHECK(lookup_one("LLAMA_DSPINE_CORE_TYPE", "F16").core_type_ovr == GGML_TYPE_F16);
        CHECK(lookup_one("LLAMA_DSPINE_CORE_TYPE", "q4_0").core_type_ovr == GGML_TYPE_Q4_0);
        CHECK(lookup_one("LLAMA_DSPINE_CORE_TYPE", "Q4_0").core_type_ovr == GGML_TYPE_Q4_0);
        CHECK(lookup_one("LLAMA_DSPINE_EMB_ON_DEV", "0").emb_on_dev == false);
        CHECK(lookup_one("LLAMA_DSPINE_EMB_ON_DEV", "1").emb_on_dev == true);
        CHECK(lookup_one("LLAMA_DSPINE_TAIL_STEPS", "abc").tail_steps_ovr == -1);
        CHECK(lookup_one("LLAMA_DSPINE_TAIL_STEPS", "3x").tail_steps_ovr == -1);
        CHECK(lookup_one("LLAMA_DSPINE_K_SEL", "bad").k_sel_ovr == 0);
        CHECK(lookup_one("LLAMA_DSPINE_FALLBACK_MODE", "bad").fallback_mode == 0);
        CHECK(lookup_one("LLAMA_DSPINE_FALLBACK_WLOC", "12x").fallback_wloc == 0);
    }

    // 4. Live LLAMA_DSPINE_BATCH_MULTI_SEQ toggle (HTP vs non-HTP defaults + explicit overrides)
    {
        CHECK(llama_dspine_env_config::parse_batch_multi_seq(nullptr, false) == true);
        CHECK(llama_dspine_env_config::parse_batch_multi_seq(nullptr, true)  == false);
        CHECK(llama_dspine_env_config::parse_batch_multi_seq("",      false) == true);
        CHECK(llama_dspine_env_config::parse_batch_multi_seq("",      true)  == false);
        CHECK(llama_dspine_env_config::parse_batch_multi_seq("0",     false) == false);
        CHECK(llama_dspine_env_config::parse_batch_multi_seq("off",   false) == false);
        CHECK(llama_dspine_env_config::parse_batch_multi_seq("false", false) == false);
        CHECK(llama_dspine_env_config::parse_batch_multi_seq("1",     true)  == true);

        ScopedEnv g_batch("LLAMA_DSPINE_BATCH_MULTI_SEQ", nullptr);
        CHECK(llama_dspine_env_config::batch_multi_seq_from_env(false) == true);
        CHECK(llama_dspine_env_config::batch_multi_seq_from_env(true)  == false);
        g_batch.set("0");
        CHECK(llama_dspine_env_config::batch_multi_seq_from_env(false) == false);
        g_batch.set("1");
        CHECK(llama_dspine_env_config::batch_multi_seq_from_env(true)  == true);
    }
}

void test_dspine_fallback_kv_selection() {
    auto make_iota = [](int32_t n) {
        std::vector<int32_t> v((size_t) n);
        std::iota(v.begin(), v.end(), 0);
        return v;
    };
    auto check_strictly_increasing = [&](const std::vector<int32_t> & v) {
        for (size_t i = 1; i < v.size(); ++i) {
            CHECK(v[i] > v[i - 1]);
        }
    };

    // 1. resolve_fallback_w_loc defaults & overrides
    {
        // Qwen4Exp (has_hybrid_idx=true): preserves model_w_loc (512)
        CHECK(llama_dspine_env_config::resolve_fallback_w_loc(2048, 512, 0, true) == 512);
        // Qwen3.5MoE (has_hybrid_idx=false): balanced 50/50 -> 1024 sink + 1024 local at k_sel=2048
        CHECK(llama_dspine_env_config::resolve_fallback_w_loc(2048, 512, 0, false) == 1024);
        CHECK(llama_dspine_env_config::resolve_fallback_w_loc(1024, 512, 0, false) == 512);
        CHECK(llama_dspine_env_config::resolve_fallback_w_loc(512,  512, 0, false) == 256);
        CHECK(llama_dspine_env_config::resolve_fallback_w_loc(1,    512, 0, false) == 1);
        // Explicit LLAMA_DSPINE_FALLBACK_WLOC overrides both modes and clamps to [0, k_sel]
        CHECK(llama_dspine_env_config::resolve_fallback_w_loc(2048, 512, 768,  false) == 768);
        CHECK(llama_dspine_env_config::resolve_fallback_w_loc(2048, 512, 768,  true)  == 768);
        CHECK(llama_dspine_env_config::resolve_fallback_w_loc(2048, 512, 4096, false) == 2048);
        // k_sel <= 0 returns 0 safely
        CHECK(llama_dspine_env_config::resolve_fallback_w_loc(0,    512, 0,    false) == 0);
        CHECK(llama_dspine_env_config::resolve_fallback_w_loc(-16,  512, 1024, false) == 0);
    }

    // 2. Edge cases: empty, n_kv <= k_sel, k_sel == 0, k_sel < 0
    {
        std::vector<int32_t> empty;
        llama_dspine_env_config::select_fallback_kv_cells(empty, 2048, 1024, 0);
        CHECK(empty.empty());

        auto c_less = make_iota(512);
        const auto c_less_orig = c_less;
        llama_dspine_env_config::select_fallback_kv_cells(c_less, 2048, 1024, 0);
        CHECK(c_less == c_less_orig);

        auto c_eq = make_iota(2048);
        const auto c_eq_orig = c_eq;
        llama_dspine_env_config::select_fallback_kv_cells(c_eq, 2048, 1024, 1);
        CHECK(c_eq == c_eq_orig);

        auto c_k0 = make_iota(128);
        const auto c_k0_orig = c_k0;
        llama_dspine_env_config::select_fallback_kv_cells(c_k0, 0, 64, 0);
        CHECK(c_k0 == c_k0_orig);

        auto c_kneg = make_iota(128);
        const auto c_kneg_orig = c_kneg;
        llama_dspine_env_config::select_fallback_kv_cells(c_kneg, -8, 64, 1);
        CHECK(c_kneg == c_kneg_orig);
    }

    // 3. Mode 0 (sink+local) default at 16K for Qwen3.5MoE (1024 sink + 1024 local)
    {
        auto cells = make_iota(16384);
        const int32_t w_loc = llama_dspine_env_config::resolve_fallback_w_loc(2048, 512, 0, false);
        CHECK(w_loc == 1024);
        llama_dspine_env_config::select_fallback_kv_cells(cells, 2048, w_loc, 0);
        CHECK(cells.size() == 2048u);
        check_strictly_increasing(cells);
        for (int32_t i = 0; i < 1024; ++i) {
            CHECK(cells[(size_t) i] == i);
        }
        for (int32_t i = 0; i < 1024; ++i) {
            CHECK(cells[(size_t) (1024 + i)] == 16384 - 1024 + i);
        }
    }

    // 4. Mode 0 (sink+local) Qwen4Exp default (1536 sink + 512 local) + w_loc clamping
    {
        auto cells = make_iota(4096);
        const int32_t w_loc = llama_dspine_env_config::resolve_fallback_w_loc(2048, 512, 0, true);
        CHECK(w_loc == 512);
        llama_dspine_env_config::select_fallback_kv_cells(cells, 2048, w_loc, 0);
        CHECK(cells.size() == 2048u);
        check_strictly_increasing(cells);
        CHECK(cells[0] == 0);
        CHECK(cells[1535] == 1535);
        CHECK(cells[1536] == 4096 - 512);
        CHECK(cells[2047] == 4095);

        // w_loc = 0 -> pure prefix; w_loc > k_sel -> pure suffix
        auto c_pre = make_iota(100);
        llama_dspine_env_config::select_fallback_kv_cells(c_pre, 16, 0, 0);
        CHECK(c_pre.size() == 16u && c_pre.front() == 0 && c_pre.back() == 15);

        auto c_suf = make_iota(100);
        llama_dspine_env_config::select_fallback_kv_cells(c_suf, 16, 99, 0);
        CHECK(c_suf.size() == 16u && c_suf.front() == 84 && c_suf.back() == 99);

        auto c_neg_w = make_iota(100);
        llama_dspine_env_config::select_fallback_kv_cells(c_neg_w, 16, -5, 0);
        CHECK(c_neg_w.size() == 16u && c_neg_w.front() == 0 && c_neg_w.back() == 15);
    }

    // 5. Mode 1 (sink+stride+local) at 16K: 64 sink + 960 strided middle + 1024 local
    {
        auto cells = make_iota(16384);
        llama_dspine_env_config::select_fallback_kv_cells(cells, 2048, 1024, 1);
        CHECK(cells.size() == 2048u);
        check_strictly_increasing(cells);
        // Sink [0..63]
        for (int32_t i = 0; i < 64; ++i) {
            CHECK(cells[(size_t) i] == i);
        }
        // Strided middle [64..15359]
        const int64_t mid_len = 16384 - 1024 - 64;
        for (int32_t i = 0; i < 960; ++i) {
            const int32_t want = 64 + (int32_t) (((int64_t) i * mid_len) / 960);
            CHECK(cells[(size_t) (64 + i)] == want);
        }
        // Local [15360..16383]
        for (int32_t i = 0; i < 1024; ++i) {
            CHECK(cells[(size_t) (1024 + i)] == 16384 - 1024 + i);
        }
    }

    // 6. Mode 1 graceful fallback to sink+local when k_sel <= w_loc + 64, and unknown mode -> mode 0
    {
        auto c_fb = make_iota(4096);
        llama_dspine_env_config::select_fallback_kv_cells(c_fb, 2048, 2000, 1);
        CHECK(c_fb.size() == 2048u);
        check_strictly_increasing(c_fb);
        CHECK(c_fb[0] == 0);
        CHECK(c_fb[47] == 47);
        CHECK(c_fb[48] == 4096 - 2000);
        CHECK(c_fb[2047] == 4095);

        auto c_unk = make_iota(500);
        llama_dspine_env_config::select_fallback_kv_cells(c_unk, 100, 40, 99);
        CHECK(c_unk.size() == 100u);
        check_strictly_increasing(c_unk);
        CHECK(c_unk[59] == 59);
        CHECK(c_unk[60] == 460);
    }
}

} // namespace

int main() {
    test_defaults();
    test_dflash_sync_scope_truth_table();
    test_qwen4_hc_ple_qsa_and_deltanet();
    test_dynamic_reread_and_summary();
    test_single_var_from_env_helpers();
    test_dspine_env_config();
    test_dspine_fallback_kv_selection();

    if (g_failures == 0) {
        std::printf("test-qwen4-model-config: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "test-qwen4-model-config: %d FAILURE(S)\n", g_failures);
    return 1;
}
