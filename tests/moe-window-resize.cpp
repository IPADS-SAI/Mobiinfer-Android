// moe-window-resize: exercise llama_moe_resize_window() between decode calls.
// This is deliberately a standalone low-level harness (no server, no DSpark):
// it proves that the decode arena can be freed and re-created in one process
// while the model weights / KV cache survive, and records per-segment timing.
#include "llama.h"
#include "../src/llama-ext.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

static int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static int count_open_fds() {
    DIR * d = opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (readdir(d)) n++;
    closedir(d);
    return n;
}

static long read_kb(const char * path, const char * key) {
    FILE * f = fopen(path, "r");
    if (!f) return -1;
    char line[256];
    long v = -1;
    while (fgets(line, sizeof(line), f)) {
        if (key && strncmp(line, key, strlen(key)) != 0) continue;
        char * p = strchr(line, ':');
        if (!p) continue;
        v = strtol(p + 1, nullptr, 10);
        break;
    }
    fclose(f);
    return v;
}

// /proc/self/io 里按 key 取字节数（read_bytes = 实际块层读入，rchar = 所有 read 字符）。
static long read_io(const char * key) {
    return read_kb("/proc/self/io", key);
}

// 固定内存账本：model buffer + KV + compute buffer，按 buffer type 分列。
// 这是 P0 里「不可回收底座」的口径；decode arena 由 runtime 的 [moe-p0] 行单列，
// 两者不重叠（arena 不在 model/ctx 的 buffer 里）。
static void print_memory_breakdown(const llama_context * ctx, const char * tag) {
    const llama_memory_breakdown mb = llama_get_memory_breakdown(ctx);
    size_t model = 0, context = 0, compute = 0;
    for (const auto & kv : mb) {
        model   += kv.second.model;
        context += kv.second.context;
        compute += kv.second.compute;
    }
    fprintf(stderr, "LEDGER-HOST tag=%s model_bytes=%zu context_bytes=%zu compute_bytes=%zu total_bytes=%zu entries=%zu\n",
            tag, model, context, compute, model + context + compute, mb.size());
    for (const auto & kv : mb) {
        fprintf(stderr, "LEDGER-HOST-BUFT tag=%s buft=%s model=%zu context=%zu compute=%zu\n",
                tag, ggml_backend_buft_name(kv.first),
                kv.second.model, kv.second.context, kv.second.compute);
    }
}

// Measurement-only telemetry（--token-times / LLAMA_MOE_TOKEN_TIMES=1）：
// per-token decode 墙钟的统计（与 p1b-analyze.py / AB-FAIR-PLAN 同口径）：p50=中位，p95/p99=nearest-rank。
// n 个样本时 p95 = 第 ceil(0.95*n) 个（1-based）；n=10 时 p95 = max。
static double percentile_nearest_rank(std::vector<double> v, int pct) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t idx = (size_t) ((pct * v.size() + 99) / 100); // ceil(pct/100*n)
    if (idx == 0) idx = 1;
    return v[idx - 1];
}

static double sum_of(const std::vector<double> & v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s;
}

// p50 用中位（偶数个样本取中间两值平均），与 p1b/AB-FAIR-PLAN 的 median 口径一致；
// p95/p99 仍用 nearest-rank（n 较小时偏保守）。
static double median_of(const std::vector<double> & v) {
    if (v.empty()) return 0.0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    const size_t n = s.size();
    return (n % 2) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
}

static double min_of(const std::vector<double> & v) {
    return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
}

static double max_of(const std::vector<double> & v) {
    return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end());
}

// 每个 segment 一行；segment 边界与 harness 现有 `segment tokens=...` 行一致。
static void print_token_segment(int seg, const std::vector<double> & ms, int window) {
    if (ms.empty()) return;
    fprintf(stderr,
            "TOKEN-TIMES-SEGMENT seg=%d tokens=%zu sum_ms=%.3f p50_ms=%.3f p95_ms=%.3f p99_ms=%.3f min_ms=%.3f max_ms=%.3f window=%d\n",
            seg, ms.size(), sum_of(ms),
            median_of(ms), percentile_nearest_rank(ms, 95),
            percentile_nearest_rank(ms, 99), min_of(ms), max_of(ms), window);
}

struct trigger {
    int token;
    int width;
    int layer = -1; // >=0: per-layer override, rest keep current width
};

static uint64_t state_hash(llama_context * ctx) {
    const size_t sz = llama_state_get_size(ctx);
    if (sz == 0) return 0;
    std::vector<uint8_t> buf(sz);
    const size_t n = llama_state_get_data(ctx, buf.data(), buf.size());
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= buf[i]; h *= 1099511628211ull; }
    return h;
}

int main(int argc, char ** argv) {
    const char * model_path = nullptr;
    const char * experts_path = nullptr;
    std::string prompt = "Explain how rain forms in clear simple English.";
    int n_predict = 32;
    int segment_tokens = 0;
    int window = 80;
    int hold_ms = 0;
    int auto_low_mb = 0;
    int auto_start_token = 0;
    int bank_check_at = -1;
    bool start_on_bank = false;
    int pulse_mb = 0, pulse_end = 0, repeat_start = -1;
    void * pulse = MAP_FAILED;
    bool auto_slab = false;
    bool auto_api = false;
    bool check_kv = false;
    bool check_transitions = false;
    int auto_high_mb = 0;
    int auto_window = 80;
    int auto_cooldown_ms = 5000;
    int auto_need_mb = 5400;
    int cycles = 0;
    bool ignore_eog = false;
    bool allow_resize_fail = false;
    bool two_contexts = false;
    bool profile = false;
    bool token_times = false;
    bool check_retain = false;
    int final_hold_ms = 0;
    std::vector<trigger> triggers;
    std::vector<std::pair<int, size_t>> release_at;
    struct fallback_trigger { int token; int n_layers; int width; };
    std::vector<fallback_trigger> fallback_at;
    std::vector<std::pair<int, size_t>> restore_at;

    if (argc == 2 && (!strcmp(argv[1], "-h") || !strcmp(argv[1], "--help"))) {
        fprintf(stderr,
            "usage: %s -m MODEL -e EXPERTS [options]\n"
            "  -n N                         tokens (default 16)\n"
            "  --window W                   initial decode width (0 = bank-only)\n"
            "  --resize-at T:W[,T:W...]     uniform resize at token T\n"
            "  --resize-layer0-at T:W       layer-0 override, others keep state\n"
            "  --cycles N                   N W<->W0 cycles\n"
            "  --allow-resize-fail          accept rc=-1 with width 0/unchanged\n"
            "  --auto-low-mb/--auto-high-mb/--auto-need-mb/--auto-cooldown-ms\n"
            "  --auto-slab                  with auto-*: release/restore whole slab groups\n"
            "  --auto-api                   with auto-*: call llama_moe_pressure_step (P3 API)\n"
            "  --start-on-bank              simulate low memory during context creation only\n"
            "  --auto-start-token T         start --auto-api checks after T generated tokens\n"
            "  --pressure-pulse MB:END      fault in MB at auto-start-token, release at END; calibrate watermarks\n"
            "  --repeat-pressure-at T       repeat the pressure pulse at T for the same duration\n"
            "  --check-bank-at T            exercise shared-window APIs after a nine-row prefill at T\n"
            "  --check-kv                   hash llama_state before release and after same-token restore\n"
            "  --check-transitions          check same-position state and next decode graph reuse on each change\n"
            "                               (needs LLAMA_MOE_SLAB_EXPERIMENT=1)\n"
            "  --two-contexts               verify single-owner rejection\n"
            "  --profile                    print host memory ledger + post-resize token latencies\n"
            "  --token-times                opt-in: sync each decode step (like --profile) and print\n"
            "                               TOKEN-TIMES-SEGMENT/TOKEN-TIMES-SUMMARY + TELEMETRY;\n"
            "                               LLAMA_MOE_TOKEN_TIMES=1 enables it via env; "
            "                               LLAMA_MOE_TOKEN_TIMES_RAW=1 adds per-token TOKEN-TIME lines\n"
            "  --release-window-at T:BYTES  P2 slab: release whole ownership groups at token T\n"
            "                               (bytes target, 0=one group; only frees, no new backing)\n"
            "  --restore-window-at T:BYTES  P2 slab: restore missing groups at token T (bytes cap,\n"
            "                               0=all); existing groups keep their cache\n"
            "  --check-retain               with --resize-layer0-at: layers the runtime did NOT\n"
            "                               rebuild (per-layer generation unchanged) must keep\n"
            "                               their resident-expert count (P1b)\n"
            "  --segment N                  also print segment t/s every N tokens\n"
            "  --fallback-shrink-at T:N:W    P2 experiment: shrink N coldest layers to cache width W\n"
            "                               at token T (uses resize_window_layers; W+K total slots)\n"
            "  --final-hold-ms MS           hold after generation\n"
            "  --ignore-eog                 keep generating after EOG\n",
            argv[0]);
        return 0;
    }

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "-e") && i + 1 < argc) experts_path = argv[++i];
        else if (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_predict = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--window") && i + 1 < argc) window = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--hold-ms") && i + 1 < argc) hold_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--auto-low-mb") && i + 1 < argc) auto_low_mb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--auto-slab")) auto_slab = true;
        else if (!strcmp(argv[i], "--auto-api")) auto_api = true;
        else if (!strcmp(argv[i], "--auto-start-token") && i + 1 < argc) auto_start_token = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--start-on-bank")) start_on_bank = true;
        else if (!strcmp(argv[i], "--check-bank-at") && i + 1 < argc) bank_check_at = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--repeat-pressure-at") && i + 1 < argc) repeat_start = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--pressure-pulse") && i + 1 < argc) {
            char trailing;
            if (sscanf(argv[++i], "%d:%d%c", &pulse_mb, &pulse_end, &trailing) != 2 ||
                pulse_mb < 16 || pulse_mb > 1024) return 2;
        }
        else if (!strcmp(argv[i], "--check-kv")) check_kv = true;
        else if (!strcmp(argv[i], "--check-transitions")) check_transitions = true;
        else if (!strcmp(argv[i], "--auto-high-mb") && i + 1 < argc) auto_high_mb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--auto-window") && i + 1 < argc) auto_window = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--auto-cooldown-ms") && i + 1 < argc) auto_cooldown_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--auto-need-mb") && i + 1 < argc) auto_need_mb = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cycles") && i + 1 < argc) cycles = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ignore-eog")) ignore_eog = true;
        else if (!strcmp(argv[i], "--allow-resize-fail")) allow_resize_fail = true;
        else if (!strcmp(argv[i], "--two-contexts")) two_contexts = true;
        else if (!strcmp(argv[i], "--profile")) profile = true;
        else if (!strcmp(argv[i], "--token-times")) token_times = true;
        else if (!strcmp(argv[i], "--check-retain")) check_retain = true;
        else if (!strcmp(argv[i], "--release-window-at") && i + 1 < argc) {
            char * end = nullptr;
            const char * s = argv[++i];
            const long t = strtol(s, &end, 10);
            if (!end || *end != ':' || t < 0) { fprintf(stderr, "--release-window-at expects T:BYTES\n"); return 1; }
            release_at.emplace_back((int) t, (size_t) strtoull(end + 1, nullptr, 10));
        }
        else if (!strcmp(argv[i], "--fallback-shrink-at") && i + 1 < argc) {
            int t = -1, n = 0, w = 0;
            if (sscanf(argv[++i], "%d:%d:%d", &t, &n, &w) != 3 || t < 0 || n <= 0 || w <= 0) {
                fprintf(stderr, "--fallback-shrink-at expects T:N:W\n"); return 1;
            }
            fallback_at.push_back({t, n, w});
        }
        else if (!strcmp(argv[i], "--restore-window-at") && i + 1 < argc) {
            char * end = nullptr;
            const char * s = argv[++i];
            const long t = strtol(s, &end, 10);
            if (!end || *end != ':' || t < 0) { fprintf(stderr, "--restore-window-at expects T:BYTES\n"); return 1; }
            restore_at.emplace_back((int) t, (size_t) strtoull(end + 1, nullptr, 10));
        }
        else if (!strcmp(argv[i], "--segment") && i + 1 < argc) segment_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--final-hold-ms") && i + 1 < argc) final_hold_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--resize-layer0-at") && i + 1 < argc) {
            const char * s = argv[++i];
            char * end = nullptr;
            long t = strtol(s, &end, 10);
            if (end == s || *end != ':') { fprintf(stderr, "bad --resize-layer0-at: %s\n", s); return 2; }
            s = end + 1;
            long w = strtol(s, &end, 10);
            if (end == s) { fprintf(stderr, "bad --resize-layer0-at width\n"); return 2; }
            triggers.push_back({(int) t, (int) w, 0});
        }
        else if (!strcmp(argv[i], "--resize-at") && i + 1 < argc) {
            const char * s = argv[++i];
            while (*s) {
                char * end = nullptr;
                long t = strtol(s, &end, 10);
                if (end == s || *end != ':') { fprintf(stderr, "bad --resize-at: %s\n", s); return 2; }
                s = end + 1;
                long w = strtol(s, &end, 10);
                if (end == s) { fprintf(stderr, "bad --resize-at width\n"); return 2; }
                triggers.push_back({(int) t, (int) w});
                s = end;
                if (*s == ',') ++s;
            }
        } else {
            fprintf(stderr, "usage: %s -m model.gguf -e experts_dir [-p prompt] [-n N] [--window W] [--resize-at t:w,t:w] [--auto-low-mb N --auto-high-mb N]\n", argv[0]);
            return 2;
        }
    }
    // opt-in telemetry 也可由 env 打开，便于统一脚本；默认关闭，不改变默认路径。
    if (!token_times) {
        const char * tv = getenv("LLAMA_MOE_TOKEN_TIMES");
        token_times = tv && *tv && strcmp(tv, "0") != 0;
    }
    const bool token_times_raw = [] {
        const char * v = getenv("LLAMA_MOE_TOKEN_TIMES_RAW");
        return v && *v && strcmp(v, "0") != 0;
    }();

    if (pulse_mb && (!auto_api || auto_start_token < 0 || pulse_end <= auto_start_token || pulse_end >= n_predict)) {
        fprintf(stderr, "pressure pulse requires --auto-api and a pulse within generation\n");
        return 2;
    }
    if (repeat_start >= 0 && (!pulse_mb || repeat_start <= pulse_end ||
            (int64_t)repeat_start + pulse_end - auto_start_token >= n_predict)) return 2;
    if (!model_path) { fprintf(stderr, "missing -m\n"); return 2; }
    if (cycles > 0) {
        for (int c = 0; c < cycles; ++c) {
            triggers.push_back({2 * c + 1, 0});
            triggers.push_back({2 * c + 2, window});
        }
        if (n_predict < 2 * cycles + 1) {
            n_predict = 2 * cycles + 1;
        }
    }
    std::sort(triggers.begin(), triggers.end(), [](const trigger & a, const trigger & b) {
        return a.token < b.token;
    });

    if (window > 0) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%d", window);
        setenv("LLAMA_MOE_DECODE_WINDOW", buf, 1);
    } else {
        setenv("LLAMA_MOE_DECODE_WINDOW", "0", 1);
    }

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.moe_experts_path = experts_path;
    mp.moe_slot_bank = experts_path ? 256 : 0;
    ggml_backend_dev_t devices[] = {
        ggml_backend_dev_by_name("HTP0"),
        nullptr,
    };
    if (experts_path) {
        if (!devices[0]) { fprintf(stderr, "HTP0 not available\n"); return 1; }
        mp.devices = devices;
    }
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 1; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = 512;
    cp.n_ubatch = 128;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    if (start_on_bank && (getenv("LLAMA_MOE_TEST_MEMAVAIL_KB") ||
            setenv("LLAMA_MOE_TEST_MEMAVAIL_KB", "3145728", 1) != 0)) {
        fprintf(stderr, "--start-on-bank requires an unset test memory override\n");
        return 1;
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    if (start_on_bank) unsetenv("LLAMA_MOE_TEST_MEMAVAIL_KB");
    if (ctx && start_on_bank && llama_moe_window_width(ctx) != 0) {
        fprintf(stderr, "--start-on-bank did not select the shared bank\n");
        return 1;
    }
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 1; }

    if (two_contexts) {
        bool rejected = false;
        try {
            llama_context * ctx2 = llama_init_from_model(model, cp);
            if (!ctx2) {
                rejected = true;
            } else {
                fprintf(stderr, "TWO-CONTEXT: second context unexpectedly created\n");
                llama_free(ctx2);
            }
        } catch (const std::exception & e) {
            rejected = true;
            fprintf(stderr, "TWO-CONTEXT: rejected with: %s\n", e.what());
        }
        if (!rejected) {
            fprintf(stderr, "FAILED: dynamic mode allowed a second live context\n");
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        fprintf(stderr, "TWO-CONTEXT: second context rejected as expected\n");
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(prompt.size() + 8);
    int n = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(),
                           tokens.data(), (int32_t) tokens.size(), true, true);
    if (n < 0) { fprintf(stderr, "tokenize failed (%d)\n", n); return 1; }
    tokens.resize(n);

    const int fds_after_load = count_open_fds();
    fprintf(stderr, "window=%d (runtime=%d gen=%llu arena_bytes=%zu) prompt_tokens=%d n_predict=%d dynamic=%s fds=%d\n",
            window, llama_moe_window_width(ctx),
            (unsigned long long) llama_moe_window_generation(ctx), llama_moe_window_bytes(ctx), n, n_predict,
            getenv("LLAMA_MOE_DYNAMIC_WINDOW") ? getenv("LLAMA_MOE_DYNAMIC_WINDOW") : "0",
            fds_after_load);
    if (profile) {
        print_memory_breakdown(ctx, "init");
    }

    if (hold_ms > 0) {
        fprintf(stderr, "hold after load: %d ms\n", hold_ms);
        usleep((useconds_t) hold_ms * 1000);
    }
    int64_t t0 = now_us();
    for (int i = 0; i < n; ) {
        const int chunk = std::min(n - i, 128);
        if (llama_decode(ctx, llama_batch_get_one(tokens.data() + i, chunk)) != 0) {
            fprintf(stderr, "prompt decode failed at %d\n", i);
            return 1;
        }
        i += chunk;
    }
    // 仅观测臂显式等待：--profile 与 --token-times 都要求；默认路径不等待，
    // 保持基线行为不变（llama_decode 末尾的 synchronize 被注释掉，等待会落进
    // 下一次取 logits）。--token-times 是测量开关，不改变默认路径。
    if (profile || token_times) {
        llama_synchronize(ctx);
    }
    const int64_t prompt_us = now_us() - t0;
    fprintf(stderr, "prompt: %.2f t/s (%.1f ms)\n", n * 1e6 / prompt_us, prompt_us / 1000.0);

    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    const int n_layer = llama_model_n_layer(model);
    // Mirror of the currently requested per-layer widths.  The C API only
    // exposes the maximum, so a harness that rebuilt every layer from
    // llama_moe_window_width() would flatten a previous per-layer override.
    std::vector<int32_t> layer_state((size_t) n_layer, window);
    if (const char * lw = getenv("LLAMA_MOE_LAYER_WINDOWS")) {
        const char * p = lw;
        while (*p) {
            char * end = nullptr;
            long il = strtol(p, &end, 10);
            if (end == p || *end != ':') { break; }
            p = end + 1;
            long w = strtol(p, &end, 10);
            if (end == p) { break; }
            if (il >= 0 && il < n_layer) layer_state[(size_t) il] = (int32_t) w;
            p = *end == ',' ? end + 1 : end;
        }
    }

    size_t next_trigger = 0;
    size_t next_release = 0;
    size_t next_restore = 0;
    uint64_t kv_before = 0;
    bool have_kv_before = false;
    bool did_release_here = false;
    std::vector<int32_t> retain_cached;
    std::vector<uint64_t> retain_gen;
    std::vector<uint64_t> retain_digest;
    int retain_byte_fails = 0;
    bool have_retain_snapshot = false;
    int last_resize_token = -1;
    // P1b retain-check 状态：每次 resize 前后各取一次逐层 (驻留专家数, generation)。
    // 驻留数 = src/llama-ext.h 的 llama_moe_layer_cached_experts（-1 = 非 MoE/未启用）；
    // generation = llama_moe_layer_generation（变了 = 该层被合法重建，允许驻留数变化）。
    std::vector<int32_t>  retain_before;
    std::vector<uint64_t> retain_gen_before;
    int retain_checks = 0;
    int retain_fails  = 0;
    int64_t auto_next_shrink_us = 0;
    int64_t auto_next_grow_us = 0;
    int64_t seg_start = now_us();
    int seg_tokens = 0;
    // Measurement-only telemetry（仅 --token-times 时打印；默认只累加、无输出）。
    std::vector<double> token_ms_all;   // 所有 decode token 的墙钟 ms
    std::vector<int>    token_ms_tok;   // 对应 token 序号（用于 steady 过滤）
    std::vector<double> token_ms_seg;   // 当前 segment
    int token_seg_id = 0;
    int n_resize_ok = 0, n_resize_fail = 0;
    int n_window_release = 0, n_window_restore = 0;
    size_t sum_window_freed = 0, sum_window_alloc = 0;
    double sum_window_release_ms = 0.0, sum_window_restore_ms = 0.0;
    int n_auto_release = 0, n_auto_restore = 0;
    int n_auto_slab_release = 0, n_auto_slab_restore = 0;
    int n_auto_shrink = 0, n_auto_grow = 0;
    int n_fallback_shrink = 0;
    int n_kv_checks = 0, n_kv_fail = 0;
    int total_tokens = 0;
    uint64_t token_hash = 1469598103934665603ULL;
    int fds_baseline = -1;
    size_t window_full_bytes = 0;
    bool eog = false;
    std::string output;

    window_full_bytes = llama_moe_window_bytes(ctx);
    for (int i = 0; i < n_predict; ++i) {
        if (i == bank_check_at) {
            // A fresh multi-row prefill after growth has established mixed pages.
            if (tokens.size() < 9 || llama_decode(ctx, llama_batch_get_one(tokens.data(), 9)) != 0) return 3;
            llama_synchronize(ctx);
            const size_t before = llama_moe_chunk_mapped_bytes(ctx);
            if (llama_moe_release_window_slabs(ctx, 1) || llama_moe_restore_window_slabs(ctx, 1) ||
                    llama_moe_pressure_step(ctx, 99999, 100000, 0, 0) ||
                    before != llama_moe_chunk_mapped_bytes(ctx)) return 3;
            fprintf(stderr, "BANK-CHECK token=%d mapped=%zu\n", i, before);
        }
        bool changed = false;
        auto check_transition = [&](const char * action, uint64_t before, size_t bytes) {
            if (!check_transitions || bytes == 0) return;
            const uint64_t after = state_hash(ctx);
            const bool equal = before == after;
            ++n_kv_checks;
            n_kv_fail += !equal;
            changed = true;
            fprintf(stderr, "TRANSITION-KV action=%s token=%d bytes=%zu equal=%d fds=%d\n",
                    action, i, bytes, (int) equal, count_open_fds());
        };
        // Pressure-aware prototype: between decode calls (never mid-graph),
        // yield the window when MemAvailable is low, and grow it back when
        // there is headroom again.  This is the same policy an Android
        // onTrimMemory / ActivityManager monitor would drive.
        if (pulse_mb && (i == auto_start_token || i == repeat_start)) {
            const long avail = read_kb("/proc/meminfo", "MemAvailable") / 1024;
            if (avail < pulse_mb + 1536) {
                fprintf(stderr, "insufficient headroom for %d MiB pulse: %ld MiB available\n", pulse_mb, avail);
                return 2;
            }
            auto_low_mb = (int)avail - pulse_mb / 3;
            auto_high_mb = (int)avail - pulse_mb / 6;
            const size_t size = (size_t)pulse_mb << 20;
            pulse = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (pulse == MAP_FAILED) { perror("mmap pulse"); return 2; }
            memset(pulse, 0xa5, size);
            fprintf(stderr, "PRESSURE-PULSE begin token=%d mb=%d before=%ld low=%d high=%d\n",
                    i, pulse_mb, avail, auto_low_mb, auto_high_mb);
        }
        if (pulse_mb && (i == pulse_end || (repeat_start >= 0 && i == repeat_start + (pulse_end - auto_start_token)))) {
            if (munmap(pulse, (size_t)pulse_mb << 20) != 0) { perror("munmap pulse"); return 2; }
            fprintf(stderr, "PRESSURE-PULSE end token=%d\n", i);
        }
        if (pulse_mb && i >= auto_start_token) {
            fprintf(stderr, "PRESSURE-SAMPLE token=%d avail=%ld mapped=%zu\n", i,
                    read_kb("/proc/meminfo", "MemAvailable") / 1024, llama_moe_chunk_mapped_bytes(ctx));
        }
        if (auto_api && auto_low_mb > 0) {
            if (i >= auto_start_token) {
                const uint64_t kv = check_transitions ? state_hash(ctx) : 0;
                const int64_t t0 = now_us();
                const int64_t delta = llama_moe_pressure_step(ctx, auto_low_mb, auto_high_mb,
                                                              auto_need_mb, auto_cooldown_ms);
                const int64_t t1 = now_us();
                if (delta != 0) {
                    if (delta > 0) ++n_auto_release; else ++n_auto_restore;
                    const long avail = read_kb("/proc/meminfo", "MemAvailable") / 1024;
                    fprintf(stderr, "AUTO-API %s token=%d bytes=%lld window_mb=%zu pool_mb=%zu full_mb=%zu avail_mb=%ld took=%.2f ms gen=%llu\n",
                            delta > 0 ? "RELEASE" : "RESTORE", i, (long long) delta,
                            llama_moe_window_bytes(ctx) >> 20, llama_moe_pool_bytes(ctx) >> 20,
                            llama_moe_pressure_full_bytes(ctx) >> 20, avail, (t1 - t0) / 1000.0,
                            (unsigned long long) llama_moe_window_generation(ctx));
                    check_transition(delta > 0 ? "release" : "restore", kv, (size_t) (delta > 0 ? delta : -delta));
                }
            }
        } else if (auto_slab && auto_low_mb > 0 && llama_moe_window_width(ctx) > 0) {
            const long avail_raw = read_kb("/proc/meminfo", "MemAvailable");
            const long avail_mb = avail_raw < 0 ? -1 : avail_raw / 1024;
            const size_t win_mb = llama_moe_window_bytes(ctx) >> 20;
            const long miss_mb = (avail_mb >= 0 && avail_mb < auto_low_mb) ? (auto_low_mb - avail_mb) : 0;
            if (miss_mb > 0 && now_us() >= auto_next_shrink_us) {
                const long avail_before = avail_mb;
                const int64_t rt0 = now_us();
                const size_t freed = llama_moe_release_window_slabs(ctx, (size_t) miss_mb << 20);
                const int64_t rt1 = now_us();
                ++n_auto_slab_release;
                const long avail_after = read_kb("/proc/meminfo", "MemAvailable") / 1024;
                fprintf(stderr, "AUTO-SLAB-RELEASE token=%d avail_before_mb=%ld miss_mb=%ld freed=%zu "
                        "window_mb=%zu->%zu avail_after_mb=%ld took=%.2f ms gen=%llu\n",
                        i, avail_before, miss_mb, freed, win_mb, (llama_moe_window_bytes(ctx) >> 20),
                        avail_after, (rt1 - rt0) / 1000.0,
                        (unsigned long long) llama_moe_window_generation(ctx));
                auto_next_grow_us = now_us() + (int64_t) auto_cooldown_ms * 1000;
            } else if (llama_moe_window_bytes(ctx) < window_full_bytes &&
                       avail_mb >= 0 && avail_mb - auto_need_mb >= auto_high_mb && now_us() >= auto_next_grow_us) {
                const long avail_before = avail_mb;
                const int64_t rt0 = now_us();
                const size_t alloc = llama_moe_restore_window_slabs(ctx, 0);
                const int64_t rt1 = now_us();
                ++n_auto_slab_restore;
                const long avail_after = read_kb("/proc/meminfo", "MemAvailable") / 1024;
                fprintf(stderr, "AUTO-SLAB-RESTORE token=%d avail_before_mb=%ld alloc=%zu "
                        "window_mb=%zu->%zu avail_after_mb=%ld took=%.2f ms gen=%llu\n",
                        i, avail_before, alloc, win_mb, (llama_moe_window_bytes(ctx) >> 20),
                        avail_after, (rt1 - rt0) / 1000.0,
                        (unsigned long long) llama_moe_window_generation(ctx));
                if (alloc > 0) {
                    auto_next_shrink_us = now_us() + (int64_t) auto_cooldown_ms * 1000;
                }
            }
        } else if (auto_low_mb > 0 && llama_moe_window_width(ctx) > 0) {
            const long avail_raw = read_kb("/proc/meminfo", "MemAvailable");
            const long avail_mb = avail_raw < 0 ? -1 : avail_raw / 1024;
            if (avail_mb >= 0 && avail_mb < auto_low_mb && now_us() >= auto_next_shrink_us) {
                const int64_t rt0 = now_us();
                const int rc = llama_moe_resize_window(ctx, 0);
                const int64_t rt1 = now_us();
                ++n_auto_shrink;
                fprintf(stderr, "AUTO-SHRINK token=%d avail_mb=%ld rc=%d took=%.2f ms gen=%llu\n",
                        i, avail_mb, rc, (rt1 - rt0) / 1000.0,
                        (unsigned long long) llama_moe_window_generation(ctx));
                auto_next_grow_us = now_us() + (int64_t) auto_cooldown_ms * 1000;
            }
        } else if (auto_high_mb > 0 && llama_moe_window_width(ctx) == 0) {
            const long avail_raw = read_kb("/proc/meminfo", "MemAvailable");
            const long avail_mb = avail_raw < 0 ? -1 : avail_raw / 1024;
            // Reserve both the post-grow headroom (auto_high_mb) and the
            // arena we are about to allocate (auto_need_mb); otherwise the
            // grow itself makes MemAvailable low and the next token shrinks
            // again (observed oscillation).
            if (avail_mb - auto_need_mb >= auto_high_mb && now_us() >= auto_next_grow_us) {
                const int64_t rt0 = now_us();
                const int rc = llama_moe_resize_window(ctx, auto_window);
                const int64_t rt1 = now_us();
                ++n_auto_grow;
                fprintf(stderr, "AUTO-GROW token=%d avail_mb=%ld rc=%d took=%.2f ms gen=%llu\n",
                        i, avail_mb, rc, (rt1 - rt0) / 1000.0,
                        (unsigned long long) llama_moe_window_generation(ctx));
                auto_next_shrink_us = now_us() + (int64_t) auto_cooldown_ms * 1000;
            }
        }
        for (size_t fi = 0; fi < fallback_at.size(); ++fi) {
            if (fallback_at[fi].token != i || fallback_at[fi].n_layers <= 0) {
                continue;
            }
            const int nb = fallback_at[fi].n_layers;
            std::vector<std::pair<int32_t, int>> occ;
            for (int il = 0; il < n_layer; ++il) {
                const int32_t c = llama_moe_layer_cached_experts(ctx, il);
                if (c >= 0 && llama_moe_window_width(ctx) > 0) {
                    occ.push_back({c, il});
                }
            }
            std::sort(occ.begin(), occ.end());
            std::vector<int32_t> req = layer_state;
            std::string chosen;
            for (int k = 0; k < nb && k < (int) occ.size(); ++k) {
                const int il = occ[(size_t) k].second;
                req[(size_t) il] = fallback_at[fi].width;
                if (!chosen.empty()) chosen += ',';
                chosen += std::to_string(il);
            }
            const size_t bytes_before = llama_moe_window_bytes(ctx);
            const int64_t t0 = now_us();
            const int rc = llama_moe_resize_window_layers(ctx, req.data(), (int32_t) req.size());
            const int64_t t1 = now_us();
            const size_t bytes_after = llama_moe_window_bytes(ctx);
            ++n_fallback_shrink;
            printf("FALLBACK-SHRINK token=%d n=%d width=%d chosen=%s rc=%d freed=%zu window=%zu->%zu took=%.2f ms gen=%llu\n",
                   i, nb, fallback_at[fi].width, chosen.c_str(), rc,
                   bytes_before > bytes_after ? bytes_before - bytes_after : 0,
                   bytes_before, bytes_after, (t1 - t0) / 1000.0,
                   (unsigned long long) llama_moe_window_generation(ctx));
            fflush(stdout);
            if (rc == 0) {
                layer_state = req;
            }
            fallback_at[fi].token = -1;
        }
        while (next_release < release_at.size() && release_at[next_release].first == i) {
            const size_t target = release_at[next_release].second;
            std::vector<int32_t>  before_cached((size_t) n_layer, -1);
            std::vector<uint64_t> before_gen((size_t) n_layer, 0);
            const size_t bytes_before = llama_moe_window_bytes(ctx);
            for (int il = 0; il < n_layer; ++il) {
                before_cached[(size_t) il] = llama_moe_layer_cached_experts(ctx, il);
                before_gen[(size_t) il] = llama_moe_layer_generation(ctx, il);
            }
            std::vector<uint64_t> before_digest((size_t) n_layer, 0);
            if (check_retain) {
                for (int il = 0; il < n_layer; ++il) {
                    before_digest[(size_t) il] = llama_moe_layer_cache_digest(ctx, il);
                }
            }
            if (check_kv && !have_kv_before) { kv_before = state_hash(ctx); have_kv_before = true; }
            if (check_retain) {
                retain_cached = before_cached; retain_gen = before_gen; retain_digest = before_digest;
                have_retain_snapshot = true;
            }
            const int64_t rt0 = now_us();
            const uint64_t transition_kv = check_transitions ? state_hash(ctx) : 0;
            const size_t freed = llama_moe_release_window_slabs(ctx, target);
            const int64_t rt1 = now_us();
            check_transition("release", transition_kv, freed);
            ++n_window_release;
            sum_window_freed += freed;
            sum_window_release_ms += (rt1 - rt0) / 1000.0;
            if (freed > 0) did_release_here = true;
            const size_t bytes_after = llama_moe_window_bytes(ctx);
            printf("SLAB-RELEASE token=%d target=%zu freed=%zu before=%zu after=%zu took=%.2f ms gen=%llu\n",
                   i, target, freed, bytes_before, bytes_after, (rt1 - rt0) / 1000.0,
                   (unsigned long long) llama_moe_window_generation(ctx));
            fflush(stdout);
            if (check_retain) {
                std::string lost;
                int kept = 0, gone = 0;
                for (int il = 0; il < n_layer; ++il) {
                    const int32_t b = before_cached[(size_t) il];
                    const int32_t a = llama_moe_layer_cached_experts(ctx, il);
                    const uint64_t gb = before_gen[(size_t) il];
                    const uint64_t ga = llama_moe_layer_generation(ctx, il);
                    if (b < 0) continue;
                    if (a < 0 || gb != ga) { ++gone; continue; }
                    ++kept;
                    if (a != b) {
                        if (!lost.empty()) lost += ',';
                        lost += std::to_string(il) + ":" + std::to_string(b) + "->" + std::to_string(a);
                    }
                }
                ++retain_checks;
                if (lost.empty()) {
                    printf("SLAB-RETAIN ok kept=%d released_layers=%d token=%d\n", kept, gone, i);
                    fflush(stdout);
                } else {
                    printf("SLAB-RETAIN FAIL kept=%d released_layers=%d token=%d lost=%s\n", kept, gone, i, lost.c_str());
                    fflush(stdout);
                    return 1;
                }
                if (check_retain) {
                    int bad = 0;
                    for (int il = 0; il < n_layer; ++il) {
                        if (before_cached[(size_t) il] < 0 || before_digest[(size_t) il] == 0) continue;
                        if (before_gen[(size_t) il] != llama_moe_layer_generation(ctx, il)) continue;
                        const uint64_t d = llama_moe_layer_cache_digest(ctx, il);
                        if (d != 0 && d != before_digest[(size_t) il]) ++bad;
                    }
                    retain_byte_fails += bad;
                    printf("SLAB-RETAIN-BYTE %s bad=%d\n", bad ? "FAIL" : "ok", bad);
                    fflush(stdout);
                }
            }
            ++next_release;
        }
        while (next_restore < restore_at.size() && restore_at[next_restore].first == i) {
            const size_t target = restore_at[next_restore].second;
            const size_t bytes_before = llama_moe_window_bytes(ctx);
            const int64_t rt0 = now_us();
            const uint64_t transition_kv = check_transitions ? state_hash(ctx) : 0;
            const size_t alloc = llama_moe_restore_window_slabs(ctx, target);
            const int64_t rt1 = now_us();
            check_transition("restore", transition_kv, alloc);
            ++n_window_restore;
            sum_window_alloc += alloc;
            sum_window_restore_ms += (rt1 - rt0) / 1000.0;
            if (check_retain && have_retain_snapshot) {
                std::string lost;
                int kept = 0, released = 0;
                for (int il = 0; il < n_layer; ++il) {
                    const int32_t b = retain_cached[(size_t) il];
                    if (b < 0) continue;
                    const bool gen_same = retain_gen[(size_t) il] == llama_moe_layer_generation(ctx, il);
                    const int32_t a = llama_moe_layer_cached_experts(ctx, il);
                    if (!gen_same) { ++released; continue; }
                    if (a != b) lost += std::to_string(il) + ":" + std::to_string(b) + "->" + std::to_string(a) + ",";
                    ++kept;
                }
                int byte_bad = 0;
                for (int il = 0; il < n_layer; ++il) {
                    if (retain_cached[(size_t) il] < 0 || retain_digest[(size_t) il] == 0) continue;
                    if (retain_gen[(size_t) il] != llama_moe_layer_generation(ctx, il)) continue;
                    const uint64_t d = llama_moe_layer_cache_digest(ctx, il);
                    if (d != 0 && d != retain_digest[(size_t) il]) ++byte_bad;
                }
                retain_byte_fails += byte_bad;
                ++retain_checks;
                if (!lost.empty()) ++retain_fails;
                fprintf(stderr, "RETAIN-BYTE-AFTER-RESTORE token=%d %s bad=%d\n",
                        i, byte_bad ? "FAIL" : "ok", byte_bad);
                fprintf(stderr, "RETAIN-AFTER-RESTORE token=%d %s kept=%d released=%d%s%s\n",
                        i, lost.empty() ? "ok" : "fail", kept, released,
                        lost.empty() ? "" : " lost=", lost.c_str());
                have_retain_snapshot = false;
            }
            if (check_kv && have_kv_before && did_release_here) {
                const uint64_t kv_after = state_hash(ctx);
                ++n_kv_checks;
                if (kv_before != kv_after) ++n_kv_fail;
                fprintf(stderr, "KV-CHECK token=%d before=%016llx after=%016llx equal=%d\n",
                        i, (unsigned long long) kv_before, (unsigned long long) kv_after,
                        kv_before == kv_after ? 1 : 0);
                have_kv_before = false;
                did_release_here = false;
            }
            const size_t bytes_after = llama_moe_window_bytes(ctx);
            printf("SLAB-RESTORE token=%d target=%zu alloc=%zu before=%zu after=%zu took=%.2f ms gen=%llu\n",
                   i, target, alloc, bytes_before, bytes_after, (rt1 - rt0) / 1000.0,
                   (unsigned long long) llama_moe_window_generation(ctx));
            fflush(stdout);
            ++next_restore;
        }
        if (next_trigger < triggers.size() && triggers[next_trigger].token == i) {
            const int w = triggers[next_trigger].width;
            const int layer_override = triggers[next_trigger].layer;
            const int before = llama_moe_window_width(ctx);
            if (check_retain) {
                retain_before.assign((size_t) n_layer, -1);
                retain_gen_before.assign((size_t) n_layer, 0);
                for (int il = 0; il < n_layer; ++il) {
                    retain_before[(size_t) il] = llama_moe_layer_cached_experts(ctx, il);
                    retain_gen_before[(size_t) il] = llama_moe_layer_generation(ctx, il);
                }
            }
            const int64_t rt0 = now_us();
            int rc;
            std::vector<int32_t> requested = layer_state;
            if (layer_override >= 0) {
                if (layer_override < n_layer) {
                    requested[(size_t) layer_override] = w;
                }
                rc = llama_moe_resize_window_layers(
                        ctx, requested.data(), (int32_t) requested.size());
            } else {
                requested.assign((size_t) n_layer, w);
                rc = llama_moe_resize_window(ctx, w);
            }
            const int after = llama_moe_window_width(ctx);
            int expected = 0;
            for (int32_t v : requested) expected = std::max(expected, (int) v);
            if (layer_override < 0) expected = w;
            const int64_t rt1 = now_us();
            if (rc == 0 && after == expected) ++n_resize_ok; else ++n_resize_fail;
            fprintf(stderr,
                    "RESIZE token=%d %d -> %d rc=%d layer=%d took=%.2f ms gen=%llu arena_bytes=%zu rss_kb=%ld memavail_kb=%ld\n",
                    i, before, after, rc, layer_override,
                    (rt1 - rt0) / 1000.0,
                    (unsigned long long) llama_moe_window_generation(ctx),
                    llama_moe_window_bytes(ctx),
                    read_kb("/proc/self/status", "VmRSS"),
                    read_kb("/proc/meminfo", "MemAvailable"));
            if (rc != 0 || after != expected) {
                if (allow_resize_fail && rc != 0 && (after == 0 || after == before)) {
                    fprintf(stderr, "RESIZE-FAIL-OK: requested %d rejected; width unchanged (%d)\n", w, after);
                } else {
                    fprintf(stderr, "RESIZE FAILED: requested %d, got width=%d rc=%d\n", expected, after, rc);
                    llama_sampler_free(smpl);
                    llama_free(ctx);
                    llama_model_free(model);
                    llama_backend_free();
                    return 1;
                }
            }
            if (check_retain) {
                // P1b retain-check：豁免判据 = 该层的 generation 变了（= runtime 判定
                // 「这层在这次 resize 里被合法重建」，组级 arena 替换时同组兄弟层
                // 也算重建）。generation 没变的 enabled 层必须逐位保留缓存。
                std::string rebuilt;
                std::string lost;
                int unchanged = 0;   // 参与比对的层（generation 未变）
                int exempt    = 0;   // 被合法重建而豁免的层
                int skipped   = 0;
                for (int il = 0; il < n_layer; ++il) {
                    const int32_t  b  = retain_before[(size_t) il];
                    const int32_t  a  = llama_moe_layer_cached_experts(ctx, il);
                    const uint64_t gb = retain_gen_before[(size_t) il];
                    const uint64_t ga = llama_moe_layer_generation(ctx, il);
                    fprintf(stderr, "RETAIN-DETAIL layer=%d before=%d after=%d gen_before=%llu gen_after=%llu\n",
                            il, (int) b, (int) a,
                            (unsigned long long) gb, (unsigned long long) ga);
                    if (b < 0) {
                        // -1 = 非 MoE 层 / 该层没有窗口：不参与断言。
                        ++skipped;
                        continue;
                    }
                    if (ga != gb) {
                        if (!rebuilt.empty()) rebuilt += ',';
                        rebuilt += std::to_string(il);
                        ++exempt;
                        continue;
                    }
                    ++unchanged;
                    if (a != b) {   // a < 0 也走这里：该层窗口直接消失同样算丢失
                        if (!lost.empty()) lost += ',';
                        lost += std::to_string(il) + ":" + std::to_string(b) + "->" + std::to_string(a);
                    }
                }
                ++retain_checks;
                if (lost.empty()) {
                    printf("RETAIN-CHECK ok unchanged=%d exempt=%d rebuilt_layers=%s token=%d skipped=%d\n",
                           unchanged, exempt, rebuilt.empty() ? "-" : rebuilt.c_str(), i, skipped);
                    fflush(stdout);
                } else {
                    ++retain_fails;
                    printf("RETAIN-CHECK FAIL unchanged=%d exempt=%d rebuilt_layers=%s token=%d lost=%s\n",
                           unchanged, exempt, rebuilt.empty() ? "-" : rebuilt.c_str(), i, lost.c_str());
                    fflush(stdout);
                    fprintf(stderr, "RETAIN-CHECK FAIL token=%d: layers with unchanged generation lost cache: %s\n",
                            i, lost.c_str());
                }
            }
            if (rc == 0) {
                layer_state = requested;
                last_resize_token = i;
            }
            next_trigger++;
            if (hold_ms > 0) {
                usleep((useconds_t) hold_ms * 1000);
            }
            seg_start = now_us();
            seg_tokens = 0;
            if (token_times && !token_ms_seg.empty()) {
                print_token_segment(token_seg_id, token_ms_seg, llama_moe_window_width(ctx));
                ++token_seg_id;
                token_ms_seg.clear();
                fflush(stderr);
            }
        }

        if (i == 50) {
            // The first expert reads / manager setup populate the fd cache
            // (~40-50 fds); use a warm baseline, not the post-load count.
            // Short pressure runs (<51 tokens) do not assert an fd budget.
            fds_baseline = count_open_fds();
        }
        const llama_token id = llama_sampler_sample(smpl, ctx, -1);
        llama_sampler_accept(smpl, id);
        token_hash ^= (uint64_t) (uint32_t) id;
        token_hash *= 1099511628211ULL;
        char piece[256];
        const int np = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
        if (np > 0) {
            output.append(piece, np);
        }
        const int64_t d0 = now_us();
        const auto reused_before = changed ? llama_perf_context(ctx).n_reused : 0;
        if (llama_decode(ctx, llama_batch_get_one(const_cast<llama_token *>(&id), 1)) != 0) {
            fprintf(stderr, "decode failed at token %d\n", i);
            return 1;
        }
        // llama_decode() 末尾的 synchronize 在动态路径上是注释掉的：取 logits 时才
        // 等后端。P0 要量的是「resize 后这一步真正花多久」，观测臂必须自己等到
        // 完成，否则等待会漏到下一次 llama_sampler_sample() 里。默认关闭时保持
        // 基线行为不变（不额外同步、不改变等待位置）。
        if (profile || token_times) {
            llama_synchronize(ctx);
        }
        if (changed) {
            const bool reused = llama_perf_context(ctx).n_reused > reused_before;
            fprintf(stderr, "TRANSITION-GRAPH token=%d reused=%d\n", i, (int) reused);
            if (!reused || n_kv_fail > 0) return 1;
        }
        const int64_t d1 = now_us();
        const double tok_ms = (d1 - d0) / 1000.0;
        if (token_times) {
            if (token_times_raw) {
                fprintf(stderr, "TOKEN-TIME token=%d ms=%.3f seg=%d window=%d\n",
                        i, tok_ms, token_seg_id, llama_moe_window_width(ctx));
            }
            token_ms_all.push_back(tok_ms);
            token_ms_tok.push_back(i);
            token_ms_seg.push_back(tok_ms);
        }
        if (profile && last_resize_token >= 0) {
            const int since = i - last_resize_token;
            // P0 口径：首 token（since=0）即 resize 后的第一个 decode 步；再取
            // 1/8/32 步看冷缓存恢复曲线（旧机制 resize 会清空全部窗口缓存）。
            if (since == 0 || since == 1 || since == 8 || since == 32) {
                fprintf(stderr, "TOKEN-POST-RESIZE since=%d token=%d ms=%.2f window=%d "
                        "io_read_bytes=%ld io_rchar=%ld\n",
                        since, i, tok_ms, llama_moe_window_width(ctx),
                        read_io("read_bytes"), read_io("rchar"));
            }
        }
        total_tokens++;
        seg_tokens++;
        if (i + 1 == n_predict ||
            (segment_tokens > 0 ? seg_tokens >= segment_tokens
             : (next_trigger < triggers.size() && triggers[next_trigger].token == i + 1))) {
            const int64_t elapsed = now_us() - seg_start;
            fprintf(stderr, "segment tokens=%d %.2f t/s last_token=%.2f ms window=%d\n",
                    seg_tokens, seg_tokens * 1e6 / elapsed, tok_ms,
                    llama_moe_window_width(ctx));
            if (token_times) {
                print_token_segment(token_seg_id, token_ms_seg, llama_moe_window_width(ctx));
                ++token_seg_id;
                token_ms_seg.clear();
                fflush(stderr);
            }
            if (segment_tokens > 0) {
                seg_start = now_us();
                seg_tokens = 0;
            }
        }
        if (llama_vocab_is_eog(vocab, id) && !ignore_eog) {
            eog = true;
            break;
        }
    }

    if (token_times && !token_ms_seg.empty()) {
        // 正常 EOG/短 run 可能不经过 segment 收尾条件：补发最后一个 segment。
        print_token_segment(token_seg_id, token_ms_seg, llama_moe_window_width(ctx));
        ++token_seg_id;
        token_ms_seg.clear();
    }
    if (token_times) {
        // steady = 去掉前 8 个 decode token（首 token 含上下文/缓存冷启动）；
        // 与 AB-FAIR-PLAN §3.1 的 steady 口径一致。
        std::vector<double> steady;
        for (size_t k = 0; k < token_ms_all.size(); ++k) {
            if (token_ms_tok[k] >= 8) steady.push_back(token_ms_all[k]);
        }
        fprintf(stderr,
                "TOKEN-TIMES-SUMMARY n=%zu sum_ms=%.3f p50_ms=%.3f p95_ms=%.3f p99_ms=%.3f min_ms=%.3f max_ms=%.3f steady_n=%zu steady_sum_ms=%.3f steady_p50_ms=%.3f steady_p95_ms=%.3f steady_p99_ms=%.3f\n",
                token_ms_all.size(), sum_of(token_ms_all),
                median_of(token_ms_all),
                percentile_nearest_rank(token_ms_all, 95),
                percentile_nearest_rank(token_ms_all, 99),
                min_of(token_ms_all), max_of(token_ms_all),
                steady.size(), sum_of(steady),
                median_of(steady),
                percentile_nearest_rank(steady, 95),
                percentile_nearest_rank(steady, 99));
        fflush(stderr);
    }

    if (next_trigger < triggers.size()) {
        fprintf(stderr, "FAILED: %zu resize trigger(s) were not reached%s\n",
                triggers.size() - next_trigger, eog ? " (EOG)" : "");
        llama_sampler_free(smpl);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    if (final_hold_ms > 0) {
        fprintf(stderr, "final hold: %d ms window=%d\n", final_hold_ms, llama_moe_window_width(ctx));
        usleep((useconds_t) final_hold_ms * 1000);
    }
    const int fds_after = count_open_fds();
    const int fd_ref = fds_baseline >= 0 ? fds_baseline : fds_after_load;
    if (profile) {
        print_memory_breakdown(ctx, "done");
        fprintf(stderr, "done tokens=%d token_hash=%016llx rss_kb=%ld memavail_kb=%ld fds=%d (after_load=%d baseline=%d) resizes=%zu io_read_bytes=%ld io_rchar=%ld expert_unique=%lld expert_miss=%lld\n",
                total_tokens, (unsigned long long) token_hash, read_kb("/proc/self/status", "VmRSS"),
                read_kb("/proc/meminfo", "MemAvailable"), fds_after, fds_after_load, fd_ref, triggers.size(),
                read_io("read_bytes"), read_io("rchar"),
                (long long) llama_moe_total_unique(ctx), (long long) llama_moe_total_miss(ctx));
    } else {
        fprintf(stderr, "done tokens=%d token_hash=%016llx rss_kb=%ld memavail_kb=%ld fds=%d (after_load=%d baseline=%d) resizes=%zu expert_unique=%lld expert_miss=%lld\n",
                total_tokens, (unsigned long long) token_hash, read_kb("/proc/self/status", "VmRSS"),
                read_kb("/proc/meminfo", "MemAvailable"), fds_after, fds_after_load, fd_ref, triggers.size(),
                (long long) llama_moe_total_unique(ctx), (long long) llama_moe_total_miss(ctx));
    }
    if (token_times) {
        // measurement-only 导出：shrink/grow 计数与字节、fd（mapping 的进程侧代理）。
        // host/DSP mmap 计数（live_mapped/peak_mapped/dsp_*）仍由 [moe-p0-htp] JSONL
        // 输出；harness 无 C API 读取，不在此重复，避免新增 runtime 接口。
        printf("TELEMETRY tokens=%d token_hash=%016llx resizes_req=%zu resizes_ok=%d resizes_fail=%d "
               "window_release=%d window_freed_bytes=%zu window_release_ms=%.3f "
               "window_restore=%d window_alloc_bytes=%zu window_restore_ms=%.3f "
               "auto_release=%d auto_restore=%d auto_slab_release=%d auto_slab_restore=%d "
               "auto_shrink=%d auto_grow=%d fallback_shrink=%d kv_checks=%d kv_fail=%d "
               "retain_checks=%d retain_fails=%d fds_after_load=%d fds_end=%d "
               "window_bytes=%zu window_width=%d pool_bytes=%zu pressure_full_bytes=%zu "
               "expert_unique=%lld expert_miss=%lld\n",
               total_tokens, (unsigned long long) token_hash, triggers.size(),
               n_resize_ok, n_resize_fail,
               n_window_release, sum_window_freed, sum_window_release_ms,
               n_window_restore, sum_window_alloc, sum_window_restore_ms,
               n_auto_release, n_auto_restore, n_auto_slab_release, n_auto_slab_restore,
               n_auto_shrink, n_auto_grow, n_fallback_shrink, n_kv_checks, n_kv_fail,
               retain_checks, retain_fails, fds_after_load, fds_after,
               llama_moe_window_bytes(ctx), llama_moe_window_width(ctx),
               llama_moe_pool_bytes(ctx), llama_moe_pressure_full_bytes(ctx),
               (long long) llama_moe_total_unique(ctx), (long long) llama_moe_total_miss(ctx));
        fflush(stdout);
    }
    if (!triggers.empty() && fds_baseline >= 0 && fds_after > fds_baseline + 4) {
        fprintf(stderr, "FAILED: fd leak after %zu resizes: %d -> %d\n", triggers.size(), fd_ref, fds_after);
        llama_sampler_free(smpl);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    fprintf(stderr, "output: %s\n", output.c_str());

    if (check_retain) {
        // 汇总：每个 RETAIN-CHECK 行对应一次 resize；unchanged 为参与比对的层数
        // （generation 变了的层与 -1 层不算），checks=0 说明没有触发过 resize。
        printf("RETAIN-CHECK-SUMMARY checks=%d ok=%d fail=%d byte_fail=%d\n",
               retain_checks, retain_checks - retain_fails, retain_fails, retain_byte_fails);
        fflush(stdout);
        if (retain_fails > 0) {
            fprintf(stderr, "FAILED: retain-check lost cache on %d of %d resize(s)\n",
                    retain_fails, retain_checks);
            llama_sampler_free(smpl);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
    }

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
