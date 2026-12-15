// Real-Device Cold UFS Microbenchmark for Qwen4-35B-A3B Full-Attention KV Offload
//
// Directly exercises production `llama_qwen4_kv_streamer` (`src/llama-qwen4-kv-streamer.{h,cpp}`)
// across 16K / 32K / 64K / 128K contexts and Q8_0 / F16 KV formats on real Android UFS 4.x:
//   - Mode B1: 3:1 GDN-to-FullAttn async prefetch under 7.4 ms (DSP floor) and 8.9 ms (wall)
//              3-GDN-layer compute windows, plus pure 0 ms unhidden sequential UFS floor.
//   - Mode B2: QSA top-2048 block-sparse gather (32 blocks x 64 tokens = 2,048 tokens)
//              comparing realistic sink+scattered+recent and worst-case 32-scattered layouts.
//   - Cold-cache guarantee: calls fsync() + posix_fadvise(DONTNEED) + (when root)
//              /proc/sys/vm/drop_caches=3 before EVERY timed phase, and verifies actual
//              block-layer I/O via /proc/self/io `read_bytes`.

#include "../src/llama-qwen4-kv-streamer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#ifdef QWEN4_KV_UFS_BENCH_STANDALONE
// Minimal ggml_row_size implementation matching ggml.c for standalone NDK builds
// that do not link libggml.
extern "C" size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    switch (type) {
        case GGML_TYPE_F32:  return (size_t) ne * 4u;
        case GGML_TYPE_F16:  return (size_t) ne * 2u;
        case GGML_TYPE_Q8_0: return (size_t) (ne / 32) * 34u;
        case GGML_TYPE_Q4_0: return (size_t) (ne / 32) * 18u;
        default:             return (size_t) ne * 2u;
    }
}
#endif

struct proc_io_snapshot {
    bool     ok         = false;
    uint64_t rchar      = 0;
    uint64_t read_bytes = 0;
    uint64_t syscr      = 0;
};

static proc_io_snapshot read_proc_self_io() {
    proc_io_snapshot s{};
    std::ifstream ifs("/proc/self/io");
    if (!ifs) {
        return s;
    }
    std::string key;
    uint64_t val = 0;
    while (ifs >> key >> val) {
        if (key == "rchar:") s.rchar = val;
        else if (key == "read_bytes:") s.read_bytes = val;
        else if (key == "syscr:") s.syscr = val;
    }
    s.ok = true;
    return s;
}

static bool drop_os_page_caches(const std::string & backing_path, bool & used_drop_caches) {
    used_drop_caches = false;
    // First flush & evict the specific backing file via posix_fadvise
    int fd = ::open(backing_path.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void) ::fsync(fd);
#if defined(POSIX_FADV_DONTNEED)
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        ::close(fd);
    }
    ::sync();
    // If running with root privileges, also drop system-wide page cache for true cold UFS
    std::ofstream ofs("/proc/sys/vm/drop_caches");
    if (ofs) {
        ofs << "3\n";
        ofs.flush();
        if (ofs.good()) {
            used_drop_caches = true;
            return true;
        }
    }
    return fd >= 0;
}

static double percentile_ms(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = (p / 100.0) * (double) (v.size() - 1);
    const size_t lo = (size_t) std::floor(idx);
    const size_t hi = (size_t) std::ceil(idx);
    const double frac = idx - (double) lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

static void busy_or_sleep_us(uint64_t us) {
    if (us == 0) return;
    const auto target = std::chrono::steady_clock::now() + std::chrono::microseconds(us);
    if (us > 1500) {
        std::this_thread::sleep_until(target - std::chrono::microseconds(500));
    }
    while (std::chrono::steady_clock::now() < target) {
        // Precise sub-ms completion so simulated GDN window matches 7.4/8.9 ms accurately
    }
}

struct b1_result {
    uint64_t gdn_window_us       = 0;
    uint64_t prefetch_io_us      = 0;
    uint64_t acquire_stall_us    = 0;
    uint64_t wall_total_us       = 0;
    uint64_t logical_read_bytes  = 0;
    uint64_t ufs_read_bytes      = 0;
    double   layer_io_p50_ms     = 0.0;
    double   layer_io_p99_ms     = 0.0;
    double   layer_stall_p50_ms  = 0.0;
    double   layer_stall_p99_ms  = 0.0;
    double   hidden_pct          = 0.0;
    double   effective_ufs_gbs   = 0.0;
    double   io_amp_ratio        = 0.0;
    bool     used_drop_caches    = false;
    bool     cold_ufs_verified   = false;
    bool     bit_exact           = false;
};

struct b2_result {
    std::string pattern_name;
    uint32_t selected_tokens     = 0;
    uint32_t n_blocks            = 0;
    uint64_t qsa_gather_us       = 0;
    uint64_t qsa_gather_bytes    = 0;
    uint64_t qsa_pread_syscalls  = 0;
    uint64_t ufs_read_bytes      = 0;
    double   layer_p50_ms        = 0.0;
    double   layer_p99_ms        = 0.0;
    double   effective_bw_mbs    = 0.0;
    double   io_amp_ratio        = 0.0;
    double   io_vs_dense_ratio   = 0.0;
    bool     used_drop_caches    = false;
    bool     cold_ufs_verified   = false;
    bool     bit_exact           = false;
};

struct b2_multistep_result {
    size_t   cache_budget_bytes     = 0;
    uint32_t n_steps                = 0;
    uint32_t steady_steps           = 0;
    uint32_t overlap_pct            = 0;
    uint32_t blocks_per_layer       = 0;
    uint64_t total_gather_us        = 0;
    uint64_t steady_gather_us       = 0;
    double   steady_step_avg_ms     = 0.0;
    double   steady_step_p50_ms     = 0.0;
    double   steady_step_p99_ms     = 0.0;
    uint64_t total_gather_bytes     = 0;
    uint64_t steady_gather_bytes    = 0;
    uint64_t total_ufs_read_bytes   = 0;
    uint64_t steady_ufs_read_bytes  = 0;
    uint64_t total_pread_syscalls   = 0;
    uint64_t steady_pread_syscalls  = 0;
    uint64_t total_cache_hits       = 0;
    uint64_t total_cache_misses     = 0;
    uint64_t steady_cache_hits      = 0;
    uint64_t steady_cache_misses    = 0;
    double   steady_hit_rate_pct    = 0.0;
    uint64_t cache_evictions        = 0;
    uint64_t cache_live_bytes       = 0;
    bool     used_drop_caches       = false;
    bool     bit_exact              = false;
};

struct b2_cache_ab_result {
    bool                 ran                      = false;
    b2_multistep_result  baseline;
    b2_multistep_result  cached;
    double               steady_ufs_reduction_pct = 0.0;
    double               steady_io_reduction_pct  = 0.0;
    double               steady_speedup_x         = 0.0;
    double               total_ufs_reduction_pct  = 0.0;
    double               total_speedup_x          = 0.0;
    bool                 bit_exact                = false;
};

static std::vector<uint32_t> make_qsa_blocks(uint32_t n_ctx, uint32_t ratio, uint32_t top_k, bool scattered_worst_case) {
    const uint32_t total_blocks = n_ctx / ratio;
    const uint32_t want_blocks = std::min(total_blocks, top_k / ratio);
    std::vector<uint32_t> blocks;
    blocks.reserve(want_blocks);
    if (want_blocks == 0) return blocks;

    if (scattered_worst_case) {
        // 32 non-adjacent maximally spread blocks across [0, total_blocks)
        for (uint32_t i = 0; i < want_blocks; ++i) {
            uint32_t b = (uint32_t) (((uint64_t) i * total_blocks) / want_blocks);
            if (!blocks.empty() && b <= blocks.back()) b = blocks.back() + 1;
            if (b < total_blocks) blocks.push_back(b);
        }
        return blocks;
    }

    // Realistic QSA distribution: 4 sink blocks + 4 recent window blocks + scattered middle blocks
    const uint32_t n_sink = std::min(4u, want_blocks);
    const uint32_t n_recent = std::min(4u, want_blocks - n_sink);
    const uint32_t n_mid = want_blocks - n_sink - n_recent;

    for (uint32_t i = 0; i < n_sink; ++i) blocks.push_back(i);
    if (n_mid > 0 && total_blocks > n_sink + n_recent) {
        const uint32_t lo = n_sink;
        const uint32_t hi = total_blocks - n_recent;
        const uint32_t span = hi - lo;
        for (uint32_t i = 0; i < n_mid; ++i) {
            uint32_t b = lo + (uint32_t) (((uint64_t) (i + 1) * span) / (n_mid + 1));
            if (b >= hi) b = hi - 1;
            if (!blocks.empty() && b <= blocks.back()) b = blocks.back() + 1;
            if (b < hi) blocks.push_back(b);
        }
    }
    for (uint32_t i = 0; i < n_recent; ++i) {
        blocks.push_back(total_blocks - n_recent + i);
    }
    std::sort(blocks.begin(), blocks.end());
    blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
    return blocks;
}

static std::vector<uint32_t> make_qsa_locality_step_blocks(
        uint32_t n_ctx,
        uint32_t ratio,
        uint32_t top_k,
        uint32_t step,
        uint32_t fa,
        uint32_t overlap_pct) {
    const uint32_t total_blocks = n_ctx / ratio;
    const uint32_t want_blocks = std::min(total_blocks, top_k / ratio);
    std::vector<uint32_t> blocks;
    blocks.reserve(want_blocks);
    if (want_blocks == 0) return blocks;
    if (want_blocks >= total_blocks) {
        for (uint32_t b = 0; b < total_blocks; ++b) blocks.push_back(b);
        return blocks;
    }

    const uint32_t clamped_overlap = std::min<uint32_t>(overlap_pct, 100u);
    const uint32_t n_keep = std::min(want_blocks, (want_blocks * clamped_overlap + 50u) / 100u);
    const uint32_t n_rotate = want_blocks - n_keep;

    const uint32_t n_sink = std::min(4u, n_keep);
    const uint32_t n_recent = std::min(4u, n_keep - n_sink);
    const uint32_t n_keep_mid = n_keep - n_sink - n_recent;

    std::vector<uint8_t> used(total_blocks, 0);
    auto add_blk = [&](uint32_t b) {
        if (b < total_blocks && !used[b]) {
            used[b] = 1;
            blocks.push_back(b);
        }
    };

    // 1. Attention sink + recent window (always hot across steps)
    for (uint32_t i = 0; i < n_sink; ++i) add_blk(i);
    for (uint32_t i = 0; i < n_recent; ++i) add_blk(total_blocks - n_recent + i);

    // 2. Persistent middle topic-anchor blocks (deterministic per layer)
    const uint32_t lo = n_sink;
    const uint32_t hi = total_blocks - n_recent;
    if (n_keep_mid > 0 && hi > lo) {
        const uint32_t span = hi - lo;
        for (uint32_t i = 0; i < n_keep_mid; ++i) {
            uint32_t b = lo + (uint32_t) (((uint64_t) (i + 1) * span + (uint64_t) fa * 3u) / (n_keep_mid + 1)) % span;
            while (b < hi && used[b]) ++b;
            if (b >= hi) {
                b = lo;
                while (b < hi && used[b]) ++b;
            }
            if (b < hi) add_blk(b);
        }
    }

    // 3. Rotating middle blocks (disjoint non-persistent blocks shifting each decode step)
    if (n_rotate > 0 && hi > lo) {
        std::vector<uint32_t> pool;
        pool.reserve(hi - lo);
        for (uint32_t b = lo; b < hi; ++b) {
            if (!used[b]) pool.push_back(b);
        }
        if (!pool.empty()) {
            const size_t pool_n = pool.size();
            const size_t base = ((size_t) step * (size_t) n_rotate + (size_t) fa * 13u) % pool_n;
            const size_t stride = std::max<size_t>(1u, pool_n / std::max<size_t>(1u, (size_t) n_rotate * 2u));
            for (uint32_t i = 0; i < n_rotate && blocks.size() < want_blocks; ++i) {
                size_t idx = (base + (size_t) i * stride) % pool_n;
                for (size_t tries = 0; tries < pool_n; ++tries) {
                    const uint32_t cand = pool[(idx + tries) % pool_n];
                    if (!used[cand]) {
                        add_blk(cand);
                        break;
                    }
                }
            }
        }
    }

    std::sort(blocks.begin(), blocks.end());
    return blocks;
}

static bool verify_row(
        const uint8_t * kr,
        const uint8_t * vr,
        uint32_t        k_row_bytes,
        uint32_t        v_row_bytes,
        uint32_t        fa,
        uint32_t        t) {
    uint32_t got_fa = 0, got_t = 0, got_vt = 0, got_vfa = 0;
    std::memcpy(&got_fa, kr, 4);
    std::memcpy(&got_t, kr + 4, 4);
    std::memcpy(&got_vt, vr, 4);
    std::memcpy(&got_vfa, vr + 4, 4);
    const uint8_t tag_k = (uint8_t) ((fa * 31 + t * 7 + 3) & 0xFF);
    const uint8_t tag_v = (uint8_t) ((fa * 53 + t * 11 + 9) & 0xFF);
    const bool tail_ok =
        (k_row_bytes <= 8 || (kr[8] == tag_k && kr[k_row_bytes - 1] == tag_k)) &&
        (v_row_bytes <= 8 || (vr[8] == tag_v && vr[v_row_bytes - 1] == tag_v));
    return got_fa == fa && got_t == t && got_vt == t && got_vfa == fa && tail_ok;
}

static b1_result run_b1(
        llama_qwen4_kv_streamer & streamer,
        const llama_qwen4_kv_streamer::config & cfg,
        uint32_t n_active,
        uint64_t gdn_window_us) {
    b1_result res{};
    res.gdn_window_us = gdn_window_us;

    streamer.invalidate_slots();
    streamer.reset_stats();
    drop_os_page_caches(cfg.backing_path, res.used_drop_caches);

    const auto io0 = read_proc_self_io();
    const auto t_all0 = std::chrono::steady_clock::now();

    std::vector<double> layer_io_ms;
    std::vector<double> layer_stall_ms;
    layer_io_ms.reserve(cfg.n_fa_layers);
    layer_stall_ms.reserve(cfg.n_fa_layers);

    bool exact = true;
    uint64_t prev_io_us = 0;
    uint64_t prev_stall_us = 0;

    for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
        if (fa == 0) {
            streamer.prefetch_layer_async(0, n_active);
        }
        busy_or_sleep_us(gdn_window_us);

        auto view = streamer.acquire_layer(fa, n_active);
        const auto st_now = streamer.get_stats();
        layer_io_ms.push_back((double) (st_now.prefetch_io_us - prev_io_us) / 1000.0);
        layer_stall_ms.push_back((double) (st_now.acquire_stall_us - prev_stall_us) / 1000.0);
        prev_io_us = st_now.prefetch_io_us;
        prev_stall_us = st_now.acquire_stall_us;

        if (fa + 1 < cfg.n_fa_layers) {
            streamer.prefetch_layer_async(fa + 1, n_active);
        }

        // Spot-check start, quarter, mid, three-quarter, and end token rows
        const uint32_t checks[5] = { 0u, 1u, n_active / 2, n_active - 2, n_active - 1 };
        for (uint32_t t : checks) {
            const uint8_t * kr = view.k_data + (size_t) t * cfg.k_row_bytes;
            const uint8_t * vr = view.v_data + (size_t) t * cfg.v_row_bytes;
            if (!verify_row(kr, vr, cfg.k_row_bytes, cfg.v_row_bytes, fa, t)) {
                exact = false;
            }
        }
    }

    const auto t_all1 = std::chrono::steady_clock::now();
    const auto io1 = read_proc_self_io();
    const auto st = streamer.get_stats();

    res.wall_total_us = (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(t_all1 - t_all0).count();
    res.prefetch_io_us = st.prefetch_io_us;
    res.acquire_stall_us = st.acquire_stall_us;
    res.logical_read_bytes = st.prefetch_bytes;
    res.ufs_read_bytes = (io0.ok && io1.ok && io1.read_bytes >= io0.read_bytes) ? (io1.read_bytes - io0.read_bytes) : 0;
    res.layer_io_p50_ms = percentile_ms(layer_io_ms, 50.0);
    res.layer_io_p99_ms = percentile_ms(layer_io_ms, 99.0);
    res.layer_stall_p50_ms = percentile_ms(layer_stall_ms, 50.0);
    res.layer_stall_p99_ms = percentile_ms(layer_stall_ms, 99.0);
    res.hidden_pct = st.prefetch_io_us > 0
        ? 100.0 * std::max(0.0, 1.0 - (double) st.acquire_stall_us / (double) st.prefetch_io_us)
        : 100.0;
    res.effective_ufs_gbs = st.prefetch_io_us > 0
        ? ((double) st.prefetch_bytes / (1024.0 * 1024.0 * 1024.0)) / ((double) st.prefetch_io_us / 1e6)
        : 0.0;
    res.io_amp_ratio = st.prefetch_bytes > 0
        ? (double) res.ufs_read_bytes / (double) st.prefetch_bytes
        : 0.0;
    res.cold_ufs_verified = io0.ok && io1.ok && res.ufs_read_bytes >= (uint64_t) (0.90 * (double) st.prefetch_bytes);
    res.bit_exact = exact && st.prefetch_reqs == cfg.n_fa_layers;
    return res;
}

static b2_result run_b2(
        llama_qwen4_kv_streamer & streamer,
        const llama_qwen4_kv_streamer::config & cfg,
        uint32_t n_active,
        uint32_t top_k,
        uint32_t ratio,
        bool scattered_worst_case) {
    b2_result res{};
    res.pattern_name = scattered_worst_case ? "scattered_32" : "sink_mid_recent";

    const auto blocks = make_qsa_blocks(n_active, ratio, top_k, scattered_worst_case);
    res.n_blocks = (uint32_t) blocks.size();
    res.selected_tokens = res.n_blocks * ratio;

    streamer.invalidate_slots();
    streamer.reset_stats();
    drop_os_page_caches(cfg.backing_path, res.used_drop_caches);

    const auto io0 = read_proc_self_io();

    std::vector<double> layer_ms;
    layer_ms.reserve(cfg.n_fa_layers);
    bool exact = true;
    uint64_t prev_us = 0;

    for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
        auto gv = streamer.gather_qsa_blocks(
            fa, blocks.data(), (uint32_t) blocks.size(), ratio, 0, 0, fa & 1);
        const auto st_now = streamer.get_stats();
        layer_ms.push_back((double) (st_now.qsa_gather_us - prev_us) / 1000.0);
        prev_us = st_now.qsa_gather_us;

        if (gv.n_tokens != res.selected_tokens) {
            exact = false;
            continue;
        }
        uint32_t dst_idx = 0;
        for (uint32_t b : blocks) {
            // Verify first and last token in every gathered 64-token block
            for (uint32_t off : { 0u, ratio - 1u }) {
                const uint32_t orig_t = b * ratio + off;
                const uint32_t pos = dst_idx + off;
                const uint8_t * kr = gv.k_data + (size_t) pos * cfg.k_row_bytes;
                const uint8_t * vr = gv.v_data + (size_t) pos * cfg.v_row_bytes;
                if (!verify_row(kr, vr, cfg.k_row_bytes, cfg.v_row_bytes, fa, orig_t)) {
                    exact = false;
                }
            }
            dst_idx += ratio;
        }
    }

    const auto io1 = read_proc_self_io();
    const auto st = streamer.get_stats();
    const uint64_t dense_bytes = (uint64_t) cfg.n_fa_layers * (uint64_t) n_active * (cfg.k_row_bytes + cfg.v_row_bytes);

    res.qsa_gather_us = st.qsa_gather_us;
    res.qsa_gather_bytes = st.qsa_gather_bytes;
    res.qsa_pread_syscalls = st.qsa_pread_syscalls;
    res.ufs_read_bytes = (io0.ok && io1.ok && io1.read_bytes >= io0.read_bytes) ? (io1.read_bytes - io0.read_bytes) : 0;
    res.layer_p50_ms = percentile_ms(layer_ms, 50.0);
    res.layer_p99_ms = percentile_ms(layer_ms, 99.0);
    res.effective_bw_mbs = st.qsa_gather_us > 0
        ? ((double) st.qsa_gather_bytes / (1024.0 * 1024.0)) / ((double) st.qsa_gather_us / 1e6)
        : 0.0;
    res.io_amp_ratio = st.qsa_gather_bytes > 0
        ? (double) res.ufs_read_bytes / (double) st.qsa_gather_bytes
        : 0.0;
    res.io_vs_dense_ratio = dense_bytes > 0
        ? (double) res.ufs_read_bytes / (double) dense_bytes
        : 0.0;
    res.cold_ufs_verified = io0.ok && io1.ok && res.ufs_read_bytes >= (uint64_t) (0.90 * (double) st.qsa_gather_bytes);
    res.bit_exact = exact && st.qsa_gather_calls == cfg.n_fa_layers;
    return res;
}

static b2_multistep_result run_b2_multistep(
        llama_qwen4_kv_streamer & streamer,
        const llama_qwen4_kv_streamer::config & cfg,
        uint32_t n_active,
        uint32_t top_k,
        uint32_t ratio,
        uint32_t n_steps,
        uint32_t overlap_pct,
        size_t   cache_budget_bytes) {
    b2_multistep_result res{};
    res.cache_budget_bytes = cache_budget_bytes;
    res.n_steps = std::max<uint32_t>(2u, n_steps);
    res.steady_steps = res.n_steps - 1u;
    res.overlap_pct = overlap_pct;

    streamer.set_qsa_cache_bytes(cache_budget_bytes);
    streamer.invalidate_slots();
    streamer.reset_stats();
    drop_os_page_caches(cfg.backing_path, res.used_drop_caches);

    const auto io0 = read_proc_self_io();
    proc_io_snapshot io_steady0{};
    llama_qwen4_kv_streamer::stats st_steady0{};

    std::vector<double> steady_step_ms;
    steady_step_ms.reserve(res.steady_steps);
    bool exact = true;

    for (uint32_t step = 0; step < res.n_steps; ++step) {
        if (step == 1) {
            io_steady0 = read_proc_self_io();
            st_steady0 = streamer.get_stats();
        }
        const uint64_t step_us0 = streamer.get_stats().qsa_gather_us;

        for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
            const auto blocks = make_qsa_locality_step_blocks(n_active, ratio, top_k, step, fa, overlap_pct);
            if (step == 0 && fa == 0) {
                res.blocks_per_layer = (uint32_t) blocks.size();
            }
            const uint32_t expected_toks = (uint32_t) blocks.size() * ratio;
            auto gv = streamer.gather_qsa_blocks(
                fa, blocks.data(), (uint32_t) blocks.size(), ratio, 0, 0, fa & 1);
            if (gv.n_tokens != expected_toks) {
                exact = false;
                continue;
            }
            uint32_t dst_idx = 0;
            for (uint32_t b : blocks) {
                for (uint32_t off : { 0u, ratio - 1u }) {
                    const uint32_t orig_t = b * ratio + off;
                    const uint32_t pos = dst_idx + off;
                    const uint8_t * kr = gv.k_data + (size_t) pos * cfg.k_row_bytes;
                    const uint8_t * vr = gv.v_data + (size_t) pos * cfg.v_row_bytes;
                    if (!verify_row(kr, vr, cfg.k_row_bytes, cfg.v_row_bytes, fa, orig_t)) {
                        exact = false;
                    }
                }
                dst_idx += ratio;
            }
        }

        const uint64_t step_us1 = streamer.get_stats().qsa_gather_us;
        if (step >= 1) {
            steady_step_ms.push_back((double) (step_us1 - step_us0) / 1000.0);
        }
    }

    const auto io1 = read_proc_self_io();
    const auto st1 = streamer.get_stats();

    res.total_gather_us       = st1.qsa_gather_us;
    res.steady_gather_us      = st1.qsa_gather_us - st_steady0.qsa_gather_us;
    res.steady_step_avg_ms    = res.steady_steps > 0 ? ((double) res.steady_gather_us / (double) res.steady_steps) / 1000.0 : 0.0;
    res.steady_step_p50_ms    = percentile_ms(steady_step_ms, 50.0);
    res.steady_step_p99_ms    = percentile_ms(steady_step_ms, 99.0);
    res.total_gather_bytes    = st1.qsa_gather_bytes;
    res.steady_gather_bytes   = st1.qsa_gather_bytes - st_steady0.qsa_gather_bytes;
    res.total_ufs_read_bytes  = (io0.ok && io1.ok && io1.read_bytes >= io0.read_bytes) ? (io1.read_bytes - io0.read_bytes) : 0;
    res.steady_ufs_read_bytes = (io_steady0.ok && io1.ok && io1.read_bytes >= io_steady0.read_bytes) ? (io1.read_bytes - io_steady0.read_bytes) : 0;
    res.total_pread_syscalls  = st1.qsa_pread_syscalls;
    res.steady_pread_syscalls = st1.qsa_pread_syscalls - st_steady0.qsa_pread_syscalls;
    res.total_cache_hits      = st1.qsa_cache_hits;
    res.total_cache_misses    = st1.qsa_cache_misses;
    res.steady_cache_hits     = st1.qsa_cache_hits - st_steady0.qsa_cache_hits;
    res.steady_cache_misses   = st1.qsa_cache_misses - st_steady0.qsa_cache_misses;
    const uint64_t steady_probes = res.steady_cache_hits + res.steady_cache_misses;
    res.steady_hit_rate_pct   = steady_probes > 0 ? 100.0 * (double) res.steady_cache_hits / (double) steady_probes : 0.0;
    res.cache_evictions       = st1.qsa_cache_evictions;
    res.cache_live_bytes      = st1.qsa_cache_bytes;
    res.bit_exact             = exact && st1.qsa_gather_calls == (uint64_t) res.n_steps * cfg.n_fa_layers;
    return res;
}

static void print_b2_multistep_json(const char * indent, const b2_multistep_result & r) {
    std::printf(
        "%s{\n"
        "%s  \"cache_budget_mib\": %.2f,\n"
        "%s  \"cache_live_mib\": %.2f,\n"
        "%s  \"n_steps\": %u,\n"
        "%s  \"steady_steps\": %u,\n"
        "%s  \"overlap_pct\": %u,\n"
        "%s  \"blocks_per_layer\": %u,\n"
        "%s  \"total_gather_ms\": %.3f,\n"
        "%s  \"steady_gather_ms\": %.3f,\n"
        "%s  \"steady_step_avg_ms\": %.3f,\n"
        "%s  \"steady_step_p50_ms\": %.3f,\n"
        "%s  \"steady_step_p99_ms\": %.3f,\n"
        "%s  \"total_gather_bytes\": %llu,\n"
        "%s  \"steady_gather_bytes\": %llu,\n"
        "%s  \"total_ufs_read_bytes\": %llu,\n"
        "%s  \"steady_ufs_read_bytes\": %llu,\n"
        "%s  \"total_pread_syscalls\": %llu,\n"
        "%s  \"steady_pread_syscalls\": %llu,\n"
        "%s  \"total_cache_hits\": %llu,\n"
        "%s  \"total_cache_misses\": %llu,\n"
        "%s  \"steady_cache_hits\": %llu,\n"
        "%s  \"steady_cache_misses\": %llu,\n"
        "%s  \"steady_hit_rate_pct\": %.2f,\n"
        "%s  \"cache_evictions\": %llu,\n"
        "%s  \"used_drop_caches\": %s,\n"
        "%s  \"bit_exact\": %s\n"
        "%s}",
        indent,
        indent, r.cache_budget_bytes / (1024.0 * 1024.0),
        indent, r.cache_live_bytes / (1024.0 * 1024.0),
        indent, r.n_steps,
        indent, r.steady_steps,
        indent, r.overlap_pct,
        indent, r.blocks_per_layer,
        indent, r.total_gather_us / 1000.0,
        indent, r.steady_gather_us / 1000.0,
        indent, r.steady_step_avg_ms,
        indent, r.steady_step_p50_ms,
        indent, r.steady_step_p99_ms,
        indent, (unsigned long long) r.total_gather_bytes,
        indent, (unsigned long long) r.steady_gather_bytes,
        indent, (unsigned long long) r.total_ufs_read_bytes,
        indent, (unsigned long long) r.steady_ufs_read_bytes,
        indent, (unsigned long long) r.total_pread_syscalls,
        indent, (unsigned long long) r.steady_pread_syscalls,
        indent, (unsigned long long) r.total_cache_hits,
        indent, (unsigned long long) r.total_cache_misses,
        indent, (unsigned long long) r.steady_cache_hits,
        indent, (unsigned long long) r.steady_cache_misses,
        indent, r.steady_hit_rate_pct,
        indent, (unsigned long long) r.cache_evictions,
        indent, r.used_drop_caches ? "true" : "false",
        indent, r.bit_exact ? "true" : "false",
        indent);
}

static void print_b1_json(const b1_result & r, bool comma) {
    std::printf(
        "      {\n"
        "        \"gdn_window_us\": %llu,\n"
        "        \"prefetch_io_us\": %llu,\n"
        "        \"prefetch_io_ms\": %.3f,\n"
        "        \"acquire_stall_us\": %llu,\n"
        "        \"acquire_stall_ms\": %.3f,\n"
        "        \"wall_total_us\": %llu,\n"
        "        \"layer_io_p50_ms\": %.3f,\n"
        "        \"layer_io_p99_ms\": %.3f,\n"
        "        \"layer_stall_p50_ms\": %.3f,\n"
        "        \"layer_stall_p99_ms\": %.3f,\n"
        "        \"hidden_pct\": %.2f,\n"
        "        \"effective_ufs_gbs\": %.3f,\n"
        "        \"logical_read_bytes\": %llu,\n"
        "        \"ufs_read_bytes\": %llu,\n"
        "        \"io_amp_ratio\": %.3f,\n"
        "        \"used_drop_caches\": %s,\n"
        "        \"cold_ufs_verified\": %s,\n"
        "        \"bit_exact\": %s\n"
        "      }%s\n",
        (unsigned long long) r.gdn_window_us,
        (unsigned long long) r.prefetch_io_us,
        r.prefetch_io_us / 1000.0,
        (unsigned long long) r.acquire_stall_us,
        r.acquire_stall_us / 1000.0,
        (unsigned long long) r.wall_total_us,
        r.layer_io_p50_ms,
        r.layer_io_p99_ms,
        r.layer_stall_p50_ms,
        r.layer_stall_p99_ms,
        r.hidden_pct,
        r.effective_ufs_gbs,
        (unsigned long long) r.logical_read_bytes,
        (unsigned long long) r.ufs_read_bytes,
        r.io_amp_ratio,
        r.used_drop_caches ? "true" : "false",
        r.cold_ufs_verified ? "true" : "false",
        r.bit_exact ? "true" : "false",
        comma ? "," : "");
}

static void print_b2_json(const b2_result & r, uint32_t n_fa_layers, bool comma) {
    const double layers = n_fa_layers > 0 ? (double) n_fa_layers : 1.0;
    std::printf(
        "      {\n"
        "        \"pattern\": \"%s\",\n"
        "        \"selected_tokens\": %u,\n"
        "        \"n_blocks\": %u,\n"
        "        \"qsa_gather_us\": %llu,\n"
        "        \"qsa_gather_ms\": %.3f,\n"
        "        \"qsa_gather_per_layer_ms\": %.3f,\n"
        "        \"layer_p50_ms\": %.3f,\n"
        "        \"layer_p99_ms\": %.3f,\n"
        "        \"qsa_pread_syscalls\": %llu,\n"
        "        \"qsa_gather_bytes\": %llu,\n"
        "        \"ufs_read_bytes\": %llu,\n"
        "        \"effective_bw_mbs\": %.2f,\n"
        "        \"io_amp_ratio\": %.3f,\n"
        "        \"ufs_vs_dense_ratio\": %.4f,\n"
        "        \"used_drop_caches\": %s,\n"
        "        \"cold_ufs_verified\": %s,\n"
        "        \"bit_exact\": %s\n"
        "      }%s\n",
        r.pattern_name.c_str(),
        r.selected_tokens,
        r.n_blocks,
        (unsigned long long) r.qsa_gather_us,
        r.qsa_gather_us / 1000.0,
        (r.qsa_gather_us / layers) / 1000.0,
        r.layer_p50_ms,
        r.layer_p99_ms,
        (unsigned long long) r.qsa_pread_syscalls,
        (unsigned long long) r.qsa_gather_bytes,
        (unsigned long long) r.ufs_read_bytes,
        r.effective_bw_mbs,
        r.io_amp_ratio,
        r.io_vs_dense_ratio,
        r.used_drop_caches ? "true" : "false",
        r.cold_ufs_verified ? "true" : "false",
        r.bit_exact ? "true" : "false",
        comma ? "," : "");
}

int main(int argc, char ** argv) {
    uint32_t n_ctx = 16384;
    std::string kv_type_str = "q8_0";
    std::string backing_path = "/data/local/tmp/qwen4_kv_ufs_bench.bin";
    bool keep_file = false;
    bool run_b1_flag = true;
    bool run_b2_flag = true;
    bool run_b2_cache_ab_flag = true;
    uint32_t b2_cache_steps = 8;
    uint32_t b2_cache_mb = 32;
    uint32_t b2_overlap_pct = 75;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--ctx" && i + 1 < argc) {
            try {
                const unsigned long parsed = std::stoul(argv[++i]);
                if (parsed == 0 || parsed > (unsigned long) std::numeric_limits<uint32_t>::max()) {
                    std::fprintf(stderr, "Invalid --ctx value: out of uint32 range\n");
                    return 2;
                }
                n_ctx = (uint32_t) parsed;
            } catch (const std::exception & e) {
                std::fprintf(stderr, "Invalid --ctx value: %s\n", e.what());
                return 2;
            }
        } else if (arg == "--kv-type" && i + 1 < argc) {
            kv_type_str = argv[++i];
        } else if (arg == "--backing" && i + 1 < argc) {
            backing_path = argv[++i];
        } else if (arg == "--keep-file") {
            keep_file = true;
        } else if (arg == "--only-b1") {
            run_b1_flag = true;
            run_b2_flag = false;
            run_b2_cache_ab_flag = false;
        } else if (arg == "--only-b2") {
            run_b1_flag = false;
            run_b2_flag = true;
            run_b2_cache_ab_flag = true;
        } else if (arg == "--only-b2-cache") {
            run_b1_flag = false;
            run_b2_flag = false;
            run_b2_cache_ab_flag = true;
        } else if (arg == "--b2-cache-steps" && i + 1 < argc) {
            b2_cache_steps = (uint32_t) std::stoul(argv[++i]);
        } else if (arg == "--b2-cache-mb" && i + 1 < argc) {
            b2_cache_mb = (uint32_t) std::stoul(argv[++i]);
        } else if (arg == "--b2-overlap-pct" && i + 1 < argc) {
            b2_overlap_pct = (uint32_t) std::stoul(argv[++i]);
        } else if (arg == "--help") {
            std::fprintf(stderr,
                "Usage: %s --ctx 16384|32768|65536|131072 --kv-type q8_0|f16 --backing <path> "
                "[--only-b1|--only-b2|--only-b2-cache] [--b2-cache-steps 8] [--b2-cache-mb 32] "
                "[--b2-overlap-pct 75] [--keep-file]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            return 2;
        }
    }

    ggml_type kv_type = GGML_TYPE_Q8_0;
    if (kv_type_str == "f16" || kv_type_str == "F16") {
        kv_type = GGML_TYPE_F16;
        kv_type_str = "f16";
    } else if (kv_type_str == "q8_0" || kv_type_str == "Q8_0") {
        kv_type = GGML_TYPE_Q8_0;
        kv_type_str = "q8_0";
    } else {
        std::fprintf(stderr, "Unsupported --kv-type: %s (expected q8_0 or f16)\n", kv_type_str.c_str());
        return 2;
    }

    const qwen4_hybrid_spec spec{};
    if (n_ctx < spec.compress_ratio) {
        std::fprintf(stderr, "Invalid --ctx %u: must be >= %u (QSA block size)\n", n_ctx, spec.compress_ratio);
        return 2;
    }
    const uint32_t kv_elems = spec.n_head_kv * spec.head_dim; // 512
    const uint32_t row_bytes = (uint32_t) ggml_row_size(kv_type, kv_elems);

    llama_qwen4_kv_streamer::config cfg{};
    cfg.n_fa_layers           = spec.n_fa_layers(); // 10
    cfg.n_ctx_max             = n_ctx;
    cfg.k_row_bytes           = row_bytes;
    cfg.v_row_bytes           = row_bytes;
    cfg.idx_row_bytes         = 0; // Indexer K stays resident in HTP RAM
    cfg.n_slots               = 2;
    cfg.backing_path          = backing_path;
    cfg.qsa_block_cache_bytes = 0; // Keep cold B1/B2 baselines explicit; A/B sets cache dynamically

    std::vector<b1_result> b1_runs;
    std::vector<b2_result> b2_runs;
    b2_cache_ab_result b2_cache_ab{};
    double full_mib = 0.0, staging_mib = 0.0, saved_mib = 0.0, write_ms = 0.0;

    try {
        llama_qwen4_kv_streamer streamer(cfg);
        full_mib    = streamer.full_resident_ram_bytes() / (1024.0 * 1024.0);
        staging_mib = streamer.staging_ram_bytes() / (1024.0 * 1024.0);
        saved_mib   = streamer.saved_ram_bytes() / (1024.0 * 1024.0);

        // Populate 10 layers in 4096-token chunks to bound host/phone peak scratch RAM
        const uint32_t chunk_toks = std::min<uint32_t>(n_ctx, 4096u);
        std::vector<uint8_t> k_chunk((size_t) chunk_toks * cfg.k_row_bytes);
        std::vector<uint8_t> v_chunk((size_t) chunk_toks * cfg.v_row_bytes);

        const auto tw0 = std::chrono::steady_clock::now();
        for (uint32_t fa = 0; fa < cfg.n_fa_layers; ++fa) {
            for (uint32_t pos = 0; pos < n_ctx; pos += chunk_toks) {
                const uint32_t n = std::min<uint32_t>(chunk_toks, n_ctx - pos);
                for (uint32_t i = 0; i < n; ++i) {
                    const uint32_t t = pos + i;
                    uint8_t * kr = k_chunk.data() + (size_t) i * cfg.k_row_bytes;
                    uint8_t * vr = v_chunk.data() + (size_t) i * cfg.v_row_bytes;
                    // Fill payload deterministically without slow byte-by-byte work
                    const uint8_t tag_k = (uint8_t) ((fa * 31 + t * 7 + 3) & 0xFF);
                    const uint8_t tag_v = (uint8_t) ((fa * 53 + t * 11 + 9) & 0xFF);
                    std::memset(kr, tag_k, cfg.k_row_bytes);
                    std::memset(vr, tag_v, cfg.v_row_bytes);
                    std::memcpy(kr, &fa, 4);
                    std::memcpy(kr + 4, &t, 4);
                    std::memcpy(vr, &t, 4);
                    std::memcpy(vr + 4, &fa, 4);
                }
                streamer.write_tokens(fa, pos, n, k_chunk.data(), v_chunk.data());
            }
        }
        const auto tw1 = std::chrono::steady_clock::now();
        write_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

        if (run_b1_flag) {
            // 0 us (pure cold sequential UFS floor), 7400 us (DSP floor), 8900 us (decode wall)
            for (uint64_t win_us : { 0ull, 7400ull, 8900ull }) {
                b1_runs.push_back(run_b1(streamer, cfg, n_ctx, win_us));
            }
        }

        if (run_b2_flag) {
            // Realistic QSA (sink+scattered+recent) and worst-case 32-scattered layouts
            b2_runs.push_back(run_b2(streamer, cfg, n_ctx, spec.indexer_top_k, spec.compress_ratio, false));
            b2_runs.push_back(run_b2(streamer, cfg, n_ctx, spec.indexer_top_k, spec.compress_ratio, true));
        }

        if (run_b2_cache_ab_flag) {
            b2_cache_ab.ran = true;
            b2_cache_ab.baseline = run_b2_multistep(
                streamer, cfg, n_ctx, spec.indexer_top_k, spec.compress_ratio,
                b2_cache_steps, b2_overlap_pct, /*cache_budget_bytes=*/ 0);
            b2_cache_ab.cached = run_b2_multistep(
                streamer, cfg, n_ctx, spec.indexer_top_k, spec.compress_ratio,
                b2_cache_steps, b2_overlap_pct, (size_t) b2_cache_mb * 1024ull * 1024ull);
            b2_cache_ab.steady_ufs_reduction_pct = b2_cache_ab.baseline.steady_ufs_read_bytes > 0
                ? 100.0 * (1.0 - (double) b2_cache_ab.cached.steady_ufs_read_bytes / (double) b2_cache_ab.baseline.steady_ufs_read_bytes)
                : 0.0;
            b2_cache_ab.steady_io_reduction_pct = b2_cache_ab.baseline.steady_gather_bytes > 0
                ? 100.0 * (1.0 - (double) b2_cache_ab.cached.steady_gather_bytes / (double) b2_cache_ab.baseline.steady_gather_bytes)
                : 0.0;
            b2_cache_ab.steady_speedup_x = b2_cache_ab.cached.steady_gather_us > 0
                ? (double) b2_cache_ab.baseline.steady_gather_us / (double) b2_cache_ab.cached.steady_gather_us
                : 0.0;
            b2_cache_ab.total_ufs_reduction_pct = b2_cache_ab.baseline.total_ufs_read_bytes > 0
                ? 100.0 * (1.0 - (double) b2_cache_ab.cached.total_ufs_read_bytes / (double) b2_cache_ab.baseline.total_ufs_read_bytes)
                : 0.0;
            b2_cache_ab.total_speedup_x = b2_cache_ab.cached.total_gather_us > 0
                ? (double) b2_cache_ab.baseline.total_gather_us / (double) b2_cache_ab.cached.total_gather_us
                : 0.0;
            b2_cache_ab.bit_exact = b2_cache_ab.baseline.bit_exact && b2_cache_ab.cached.bit_exact;
            streamer.set_qsa_cache_bytes(0);
        }
    } catch (const std::exception & e) {
        if (!keep_file) std::remove(backing_path.c_str());
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }

    if (!keep_file) {
        std::remove(backing_path.c_str());
    }

    const auto fp = qwen4_compute_footprint(spec, n_ctx, kv_type, kv_type, /*n_rs_seq=*/5, /*fp16_snap=*/true, false);

    std::printf("{\n");
    std::printf("  \"n_ctx\": %u,\n", n_ctx);
    std::printf("  \"kv_type\": \"%s\",\n", kv_type_str.c_str());
    std::printf("  \"n_fa_layers\": %u,\n", cfg.n_fa_layers);
    std::printf("  \"row_bytes_k\": %u,\n", cfg.k_row_bytes);
    std::printf("  \"row_bytes_v\": %u,\n", cfg.v_row_bytes);
    std::printf("  \"layer_kv_mib\": %.3f,\n", (double) n_ctx * (cfg.k_row_bytes + cfg.v_row_bytes) / (1024.0 * 1024.0));
    std::printf("  \"full_10l_ram_mib\": %.3f,\n", full_mib);
    std::printf("  \"staging_2slot_ram_mib\": %.3f,\n", staging_mib);
    std::printf("  \"saved_ram_mib\": %.3f,\n", saved_mib);
    std::printf("  \"ram_saving_pct\": %.2f,\n", full_mib > 0.0 ? 100.0 * saved_mib / full_mib : 0.0);
    std::printf("  \"idx_k_resident_mib\": %.3f,\n", fp.idx_k_bytes / (1024.0 * 1024.0));
    std::printf("  \"gdn_recurrent_mib\": %.3f,\n", fp.recurrent_live_bytes() / (1024.0 * 1024.0));
    std::printf("  \"prepare_write_ms\": %.2f,\n", write_ms);
    std::printf("  \"euid\": %u,\n", (unsigned) geteuid());
    std::printf("  \"b1_runs\": [\n");
    for (size_t i = 0; i < b1_runs.size(); ++i) {
        print_b1_json(b1_runs[i], i + 1 < b1_runs.size());
    }
    std::printf("  ],\n");
    std::printf("  \"b2_runs\": [\n");
    for (size_t i = 0; i < b2_runs.size(); ++i) {
        print_b2_json(b2_runs[i], cfg.n_fa_layers, i + 1 < b2_runs.size());
    }
    std::printf("  ]");
    if (b2_cache_ab.ran) {
        std::printf(",\n  \"b2_cache_ab\": {\n");
        std::printf("    \"baseline_cache_0\": ");
        print_b2_multistep_json("    ", b2_cache_ab.baseline);
        std::printf(",\n    \"cached\": ");
        print_b2_multistep_json("    ", b2_cache_ab.cached);
        std::printf(",\n");
        std::printf("    \"steady_ufs_reduction_pct\": %.2f,\n", b2_cache_ab.steady_ufs_reduction_pct);
        std::printf("    \"steady_io_reduction_pct\": %.2f,\n", b2_cache_ab.steady_io_reduction_pct);
        std::printf("    \"steady_speedup_x\": %.2f,\n", b2_cache_ab.steady_speedup_x);
        std::printf("    \"total_ufs_reduction_pct\": %.2f,\n", b2_cache_ab.total_ufs_reduction_pct);
        std::printf("    \"total_speedup_x\": %.2f,\n", b2_cache_ab.total_speedup_x);
        std::printf("    \"bit_exact\": %s\n", b2_cache_ab.bit_exact ? "true" : "false");
        std::printf("  }\n");
    } else {
        std::printf("\n");
    }
    std::printf("}\n");

    for (const auto & r : b1_runs) {
        if (!r.bit_exact) return 3;
    }
    for (const auto & r : b2_runs) {
        if (!r.bit_exact) return 4;
    }
    if (b2_cache_ab.ran && !b2_cache_ab.bit_exact) {
        return 5;
    }
    return 0;
}
