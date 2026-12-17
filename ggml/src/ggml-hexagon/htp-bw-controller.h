#ifndef HTP_BW_CONTROLLER_H
#define HTP_BW_CONTROLLER_H

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

#if defined(__linux__) || defined(__ANDROID__)
#include <dirent.h>
#endif

#include "htp/htp-opbuf-stats.h"

// P1-I.1: Adaptive DMA Transfer / Bus-Master Pacing Controller for Hexagon HTP.
//
// Modes:
//   0 = Off (zero-overhead foreground fast-path; no sysfs reads, no DSP pacing)
//   1 = AP-guided (Qualcomm vddrbw_throughput sysfs differential attribution + AP DSP slack)
//   2 = Pure DSP autonomous (zero sysfs; works on all Snapdragon SoCs)
//   3 = Hybrid (vddrbw_throughput + AP DSP slack + Mode 2 DSP autonomous fallback)
//
// Calibrated to Hexagon v81 hex_get_cycles() (~0.90 GHz/thread x HVX threads):
//   L1 = 240 cyc/KiB (~14.6 GB/s cap), L2 = 400 cyc/KiB (~8.8 GB/s cap),
//   auto_max = 560 cyc/KiB (~6.3 GB/s cap).
//
// Prefill guard: Only decode batches update/calibrate the DMA baseline and
// receive closed-loop pacing, so compute-bound prefill chunks never poison the
// decode baseline or self-throttle.

struct htp_bw_config {
    int      pace_mode            = 0;     // GGML_HEXAGON_DMA_PACE_MODE (0..3)
    uint32_t pace_l1              = 240u;  // GGML_HEXAGON_DMA_PACE_L1 (cyc/KiB)
    uint32_t pace_l2              = 400u;  // GGML_HEXAGON_DMA_PACE_L2 (cyc/KiB)
    uint32_t pace_force           = 0u;    // GGML_HEXAGON_DMA_PACE_FORCE (open-loop override)
    bool     single_flight        = true;  // GGML_HEXAGON_DMA_PACE_SINGLE_FLIGHT (0/1)
    uint32_t auto_thresh_override = 0u;    // GGML_HEXAGON_DMA_PACE_AUTO_THRESH (0 = auto)
    uint32_t auto_max_pace        = 560u;  // GGML_HEXAGON_DMA_PACE_AUTO_MAX (cyc/KiB)
    // Hardware LPDDR5X CPU-port attribution thresholds (GB/s).
    // Default L1 = 10.0 GB/s stays safely above solo MoE UFS->RAM streaming
    // self-traffic (~7.5 GB/s on Qwen4-35B-A3B Q2_K) while catching browser
    // bursts and heavy foreground apps promptly.
    double   hw_l1_gbps           = 10.0;  // GGML_HEXAGON_DMA_PACE_HW_L1
    double   hw_l2_gbps           = 18.0;  // GGML_HEXAGON_DMA_PACE_HW_L2
};

static inline int htp_bw_env_int_lookup(
        const std::function<const char *(const char *)> & lookup,
        const char * name, int def_val, int min_val, int max_val) {
    const char * raw = lookup ? lookup(name) : std::getenv(name);
    if (!raw || !*raw) {
        return def_val;
    }
    char * end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') {
        return def_val;
    }
    if (v < min_val) return min_val;
    if (v > max_val) return max_val;
    return (int) v;
}

static inline htp_bw_config htp_bw_config_from_lookup(
        const std::function<const char *(const char *)> & lookup) {
    htp_bw_config cfg;
    cfg.pace_mode            = htp_bw_env_int_lookup(lookup, "GGML_HEXAGON_DMA_PACE_MODE",          0,   0, 3);
    cfg.pace_l1              = (uint32_t) htp_bw_env_int_lookup(lookup, "GGML_HEXAGON_DMA_PACE_L1", 240, 0, 8000);
    cfg.pace_l2              = (uint32_t) htp_bw_env_int_lookup(lookup, "GGML_HEXAGON_DMA_PACE_L2", 400, 0, 8000);
    cfg.pace_force           = (uint32_t) htp_bw_env_int_lookup(lookup, "GGML_HEXAGON_DMA_PACE_FORCE", 0, 0, 8000);
    cfg.single_flight        = htp_bw_env_int_lookup(lookup, "GGML_HEXAGON_DMA_PACE_SINGLE_FLIGHT", 1,   0, 1) != 0;
    cfg.auto_thresh_override = (uint32_t) htp_bw_env_int_lookup(lookup, "GGML_HEXAGON_DMA_PACE_AUTO_THRESH", 0, 0, 65535);
    cfg.auto_max_pace        = (uint32_t) htp_bw_env_int_lookup(lookup, "GGML_HEXAGON_DMA_PACE_AUTO_MAX", 560, 0, 4080);
    cfg.hw_l1_gbps           = (double) htp_bw_env_int_lookup(lookup, "GGML_HEXAGON_DMA_PACE_HW_L1", 10, 1, 200);
    cfg.hw_l2_gbps           = (double) htp_bw_env_int_lookup(lookup, "GGML_HEXAGON_DMA_PACE_HW_L2", 18, 2, 200);
    if (cfg.hw_l2_gbps <= cfg.hw_l1_gbps) {
        cfg.hw_l2_gbps = cfg.hw_l1_gbps + 4.0;
    }
    return cfg;
}

static inline htp_bw_config htp_bw_config_from_env() {
    return htp_bw_config_from_lookup(nullptr);
}

struct htp_bw_controller {
    // Active configuration
    int      pace_mode            = 0;
    uint32_t pace_l1              = 240u;
    uint32_t pace_l2              = 400u;
    uint32_t pace_force           = 0u;
    bool     single_flight        = true;
    uint32_t auto_thresh_override = 0u;
    uint32_t auto_max_pace        = 560u;
    double   hw_l1_gbps           = 10.0;
    double   hw_l2_gbps           = 18.0;

    // Hardware LPDDR5X CPU-port bandwidth monitor (Qualcomm bus_dcvs vddrbw_throughput)
    std::string hw_ddr_path;
    bool        hw_ddr_probed    = false;
    bool        hw_ddr_available = false;
    bool        hw_ddr_have_prev = false;
    uint64_t    hw_ddr_prev_bytes = 0;
    uint64_t    hw_ddr_prev_ms    = 0;

    // Smoothed CPU-port HW bandwidth metrics (GB/s)
    double   ewma_hw_ddr_gbps   = 0.0;
    double   ewma_fg_ddr_gbps   = 0.0;
    uint64_t hw_ddr_samples     = 0;

    // Smoothed In-DSP DMA64 slack metrics
    double   dsp_wait_base_cyc_kb = 0.0;
    double   ewma_dsp_wait_cyc_kb = 0.0;
    double   ewma_dsp_stall_pct   = 0.0;
    uint64_t dsp_dma_samples      = 0;
    uint64_t dsp_cal_samples      = 0;
    uint32_t last_dsp_pace_max    = 0;

    // Sub-window batch accumulators (coalesce small decode sub-batches to >= 4 MiB)
    uint64_t acc_bytes_kb     = 0;
    uint64_t acc_wait_kcyc    = 0;
    uint64_t acc_pops         = 0;
    uint64_t acc_stalled_pops = 0;
    uint64_t acc_batch_kcyc   = 0;
    uint32_t acc_pace_max     = 0;
    uint64_t acc_duration_us  = 0;

    // Pressure level & Schmitt-trigger hysteresis: 0 = Normal, 1 = Contended, 2 = Saturated
    int ddr_level       = 0;
    int ddr_up_streak   = 0;
    int ddr_down_streak = 0;

    // Session telemetry counters
    uint64_t ddr_yield_steps         = 0;
    uint64_t ignored_prefill_batches = 0;
    uint64_t total_dsp_dma_kb        = 0;
    uint64_t total_dsp_wait_kcyc     = 0;
    uint64_t total_dsp_pops          = 0;
    uint64_t total_dsp_stalled_pops  = 0;
    uint32_t max_dsp_pace_applied    = 0;

    void init(const htp_bw_config & cfg) {
        pace_mode            = std::clamp(cfg.pace_mode, 0, 3);
        pace_l1              = cfg.pace_l1;
        pace_l2              = cfg.pace_l2;
        pace_force           = cfg.pace_force;
        single_flight        = cfg.single_flight;
        auto_thresh_override = cfg.auto_thresh_override;
        auto_max_pace        = cfg.auto_max_pace;
        hw_l1_gbps           = cfg.hw_l1_gbps;
        hw_l2_gbps           = cfg.hw_l2_gbps;
        reset_state();
    }

    void reset_window_acc() {
        acc_bytes_kb     = 0;
        acc_wait_kcyc    = 0;
        acc_pops         = 0;
        acc_stalled_pops = 0;
        acc_batch_kcyc   = 0;
        acc_pace_max     = 0;
        acc_duration_us  = 0;
    }

    void reset_state() {
        reset_window_acc();
        hw_ddr_have_prev        = false;
        hw_ddr_prev_bytes       = 0;
        hw_ddr_prev_ms          = 0;
        ewma_hw_ddr_gbps        = 0.0;
        ewma_fg_ddr_gbps        = 0.0;
        hw_ddr_samples          = 0;
        dsp_wait_base_cyc_kb    = 0.0;
        ewma_dsp_wait_cyc_kb    = 0.0;
        ewma_dsp_stall_pct      = 0.0;
        dsp_dma_samples         = 0;
        dsp_cal_samples         = 0;
        last_dsp_pace_max       = 0;
        ddr_level               = 0;
        ddr_up_streak           = 0;
        ddr_down_streak         = 0;
        ddr_yield_steps         = 0;
        ignored_prefill_batches = 0;
        total_dsp_dma_kb        = 0;
        total_dsp_wait_kcyc     = 0;
        total_dsp_pops          = 0;
        total_dsp_stalled_pops  = 0;
        max_dsp_pace_applied    = 0;
    }

    bool is_active() const {
        return pace_mode > 0 || pace_force > 0u;
    }

    // True when adaptive pacing is actively mitigating foreground contention.
    // Host dspqueue_read() should yield CPU busy-polling (OPPOLL) instead of
    // spinning 100% of a core while the DSP is deliberately pausing DMA.
    bool should_yield_cpu_poll() const {
        return is_active() && (ddr_level > 0 || pace_force > 0u || (pace_mode == 2 && last_dsp_pace_max > 0u));
    }

    // Called on the session thread to apply an updated runtime mode safely.
    // Returns true when the effective mode changed.
    bool sync_mode(int new_mode) {
        const int clamped = std::clamp(new_mode, 0, 3);
        if (__builtin_expect(clamped == pace_mode, 1)) {
            return false;
        }
        const int prev_mode = pace_mode;
        pace_mode = clamped;

        // Drop stale pressure state and sub-window accumulators on mode switch.
        reset_window_acc();
        ddr_level         = 0;
        ddr_up_streak     = 0;
        ddr_down_streak   = 0;
        last_dsp_pace_max = 0;
        hw_ddr_have_prev  = false;
        ewma_hw_ddr_gbps  = 0.0;
        ewma_fg_ddr_gbps  = 0.0;
        hw_ddr_samples    = 0;

        // Re-anchor vddrbw counter when activating AP-guided or Hybrid mode
        // so idle time spent in mode 0 does not distort the first sample.
        if (prev_mode == 0 && (clamped == 1 || clamped == 3)) {
            uint64_t b = 0, ms = 0;
            if (read_hw_ddr_counter(b, ms)) {
                hw_ddr_prev_bytes = b;
                hw_ddr_prev_ms    = ms;
                hw_ddr_have_prev  = true;
            }
        }
        return true;
    }

    void discover_hw_ddr_node() {
        if (hw_ddr_probed) {
            return;
        }
        hw_ddr_probed    = true;
        hw_ddr_available = false;
        const char * direct = "/sys/devices/system/cpu/bus_dcvs/DDR/31091000.qcom,bwmon-ddr/vddrbw_throughput";
        if (FILE * fp = std::fopen(direct, "rb")) {
            std::fclose(fp);
            hw_ddr_path      = direct;
            hw_ddr_available = true;
            return;
        }
#if defined(__linux__) || defined(__ANDROID__)
        const char * base = "/sys/devices/system/cpu/bus_dcvs/DDR";
        if (DIR * dir = opendir(base)) {
            while (struct dirent * ent = readdir(dir)) {
                if (std::strstr(ent->d_name, "bwmon-ddr") != nullptr) {
                    std::string cand = std::string(base) + "/" + ent->d_name + "/vddrbw_throughput";
                    if (FILE * fp = std::fopen(cand.c_str(), "rb")) {
                        std::fclose(fp);
                        hw_ddr_path      = cand;
                        hw_ddr_available = true;
                        break;
                    }
                }
            }
            closedir(dir);
        }
#endif
    }

    bool read_hw_ddr_counter(uint64_t & out_bytes, uint64_t & out_ms) {
        discover_hw_ddr_node();
        if (!hw_ddr_available || hw_ddr_path.empty()) {
            return false;
        }
        FILE * fp = std::fopen(hw_ddr_path.c_str(), "rb");
        if (!fp) {
            return false;
        }
        char buf[128] = {};
        const size_t n = std::fread(buf, 1, sizeof(buf) - 1, fp);
        std::fclose(fp);
        if (n == 0) {
            return false;
        }
        unsigned long long bytes = 0;
        unsigned long long ms    = 0;
        if (std::sscanf(buf, "BW:%llu duration:%llu", &bytes, &ms) == 2 && ms > 0) {
            out_bytes = (uint64_t) bytes;
            out_ms    = (uint64_t) ms;
            return true;
        }
        return false;
    }

    static void step_hysteresis(int raw, int & level, int & up_streak, int & down_streak) {
        if (raw > level) {
            down_streak = 0;
            if (++up_streak >= 2) {
                level     = raw;
                up_streak = 0;
            }
        } else if (raw < level) {
            up_streak = 0;
            if (++down_streak >= 3) {
                level       = raw;
                down_streak = 0;
            }
        } else {
            up_streak   = 0;
            down_streak = 0;
        }
    }

    // Update controller from one completed DSP opbatch.
    // Prefill batches (is_decode == false) are ignored so prefill chunks never
    // calibrate or poison the decode DMA baseline.
    // hw_ddr_gbps_override >= 0 allows deterministic host unit testing.
    void on_batch_complete(const struct htp_dma_stats & stats,
                           uint32_t batch_usecs,
                           bool is_decode,
                           double hw_ddr_gbps_override = -1.0,
                           double self_cpu_gbps = 0.0) {
        if (!is_decode) {
            ++ignored_prefill_batches;
            hw_ddr_have_prev = false;
            return;
        }
        if (!is_active()) {
            return;
        }

        acc_bytes_kb     += stats.bytes_kb;
        acc_wait_kcyc    += stats.wait_kcyc;
        acc_pops         += stats.pops;
        acc_stalled_pops += stats.stalled_pops;
        acc_batch_kcyc   += stats.batch_kcyc;
        acc_duration_us  += batch_usecs;
        if (stats.pace_applied > acc_pace_max) {
            acc_pace_max = stats.pace_applied;
        }

        // Wait until accumulated decode DMA crosses 4 MiB and 64 pops (or explicit test override)
        // so tiny sub-batches do not inject noisy ratios.
        if (hw_ddr_gbps_override < 0.0 && (acc_bytes_kb < 4096u || acc_pops < 64u)) {
            return;
        }

        const uint64_t dsp_kb      = acc_bytes_kb;
        const uint64_t dsp_wkcyc   = acc_wait_kcyc;
        const uint64_t dsp_pops    = acc_pops;
        const uint64_t dsp_stalled = acc_stalled_pops;
        const uint32_t dsp_pmax    = acc_pace_max;
        reset_window_acc();

        total_dsp_dma_kb       += dsp_kb;
        total_dsp_wait_kcyc    += dsp_wkcyc;
        total_dsp_pops         += dsp_pops;
        total_dsp_stalled_pops += dsp_stalled;
        if (dsp_pmax > max_dsp_pace_applied) {
            max_dsp_pace_applied = dsp_pmax;
        }
        last_dsp_pace_max = dsp_pmax;

        // ------------------------------------------------------------------
        // Piece 1: CPU-Port Hardware LPDDR5X Attribution (Modes 1 & 3 only)
        // SM8850 bus_dcvs/DDR/*bwmon-ddr measures CPU-cluster DDR traffic
        // (excludes Hexagon nsp_noc DMA), giving clean foreground separation.
        // ------------------------------------------------------------------
        double step_hw_gbps = -1.0;
        if (pace_mode == 1 || pace_mode == 3) {
            if (hw_ddr_gbps_override >= 0.0) {
                step_hw_gbps = hw_ddr_gbps_override;
            } else {
                uint64_t b = 0, ms = 0;
                if (read_hw_ddr_counter(b, ms)) {
                    if (!hw_ddr_have_prev || b < hw_ddr_prev_bytes || ms <= hw_ddr_prev_ms) {
                        hw_ddr_prev_bytes = b;
                        hw_ddr_prev_ms    = ms;
                        hw_ddr_have_prev  = true;
                    } else {
                        const uint64_t d_ms = ms - hw_ddr_prev_ms;
                        if (d_ms >= 15u) {
                            if (d_ms <= 10000u) {
                                step_hw_gbps = double(b - hw_ddr_prev_bytes) / (double(d_ms) * 1e6);
                            }
                            hw_ddr_prev_bytes = b;
                            hw_ddr_prev_ms    = ms;
                        }
                    }
                }
            }
        }

        if (step_hw_gbps >= 0.0) {
            const double step_fg_gbps = std::max(0.0, step_hw_gbps - std::max(0.0, self_cpu_gbps));
            if (hw_ddr_samples == 0) {
                ewma_hw_ddr_gbps = step_hw_gbps;
                ewma_fg_ddr_gbps = step_fg_gbps;
            } else {
                ewma_hw_ddr_gbps = 0.65 * ewma_hw_ddr_gbps + 0.35 * step_hw_gbps;
                ewma_fg_ddr_gbps = 0.65 * ewma_fg_ddr_gbps + 0.35 * step_fg_gbps;
            }
            ++hw_ddr_samples;
        }
        const bool have_hw_ddr_signal = (pace_mode == 1 || pace_mode == 3) && (hw_ddr_samples > 0);

        // ------------------------------------------------------------------
        // Piece 2: In-DSP Hardware DMA64 Slack Telemetry (Modes 1, 2, 3)
        // Measures exact wait_cycles/KiB spent spinning on DMA completion.
        // Works on all Snapdragon SoCs (zero sysfs) and catches GPU/ISP too.
        // ------------------------------------------------------------------
        bool have_dsp_slack_signal = false;
        if (dsp_kb >= 4096u && dsp_pops >= 64u) {
            const double step_wait_cyc_kb = (double(dsp_wkcyc) * 1024.0) / double(dsp_kb);
            const double step_stall_pct   = 100.0 * double(dsp_stalled) / double(dsp_pops);
            if (dsp_dma_samples == 0) {
                ewma_dsp_wait_cyc_kb = step_wait_cyc_kb;
                ewma_dsp_stall_pct   = step_stall_pct;
                if (!have_hw_ddr_signal || ewma_fg_ddr_gbps < hw_l1_gbps) {
                    dsp_wait_base_cyc_kb = std::max(5.0, step_wait_cyc_kb);
                    ++dsp_cal_samples;
                }
            } else {
                ewma_dsp_wait_cyc_kb = 0.70 * ewma_dsp_wait_cyc_kb + 0.30 * step_wait_cyc_kb;
                ewma_dsp_stall_pct   = 0.70 * ewma_dsp_stall_pct   + 0.30 * step_stall_pct;
                const bool not_spiking = (dsp_wait_base_cyc_kb <= 0.0 ||
                                          step_wait_cyc_kb <= dsp_wait_base_cyc_kb * 1.25);
                const bool need_cal = (dsp_wait_base_cyc_kb <= 0.0 || dsp_cal_samples < 6);
                const bool clean_for_cal = (need_cal && dsp_pmax == 0 && not_spiking &&
                                            (!have_hw_ddr_signal || ewma_fg_ddr_gbps < hw_l1_gbps));
                if (clean_for_cal) {
                    if (dsp_wait_base_cyc_kb <= 0.0) {
                        dsp_wait_base_cyc_kb = std::max(5.0, step_wait_cyc_kb);
                    } else {
                        const double blended = 0.75 * dsp_wait_base_cyc_kb + 0.25 * step_wait_cyc_kb;
                        dsp_wait_base_cyc_kb = std::max(5.0,
                                have_hw_ddr_signal ? blended : std::min(dsp_wait_base_cyc_kb, blended));
                    }
                    ++dsp_cal_samples;
                }
            }
            ++dsp_dma_samples;
            have_dsp_slack_signal = (dsp_wait_base_cyc_kb > 0.0 && dsp_dma_samples >= 3);
        }

        // Combine Piece 1 (CPU-port HW attribution) + Piece 2 (In-DSP DMA64 slack)
        int ddr_raw = 0;
        if (have_hw_ddr_signal && hw_ddr_samples >= 2) {
            if (ewma_fg_ddr_gbps >= hw_l2_gbps) {
                ddr_raw = 2;
            } else if (ewma_fg_ddr_gbps >= hw_l1_gbps) {
                ddr_raw = 1;
            }
        }
        if (have_dsp_slack_signal) {
            const double wait_ratio = ewma_dsp_wait_cyc_kb / std::max(5.0, dsp_wait_base_cyc_kb);
            // CPU bwmon does not see GPU/ISP DDR traffic; suppress mild DSP variance
            // (<1.70x, e.g. MoE verify vs DFlash2 draft batches) when CPU bwmon reports
            // below L1, so solo MoE never false-triggers while strong GPU/ISP contenders
            // (>=1.80x) still trigger cleanly.
            const bool hw_says_cpu_idle = have_hw_ddr_signal && hw_ddr_samples >= 2 && ewma_fg_ddr_gbps < hw_l1_gbps;
            if (wait_ratio >= 1.80) {
                ddr_raw = std::max(ddr_raw, 2);
            } else if (wait_ratio >= (hw_says_cpu_idle ? 1.70 : 1.35)) {
                ddr_raw = std::max(ddr_raw, 1);
            }
        }
        step_hysteresis(ddr_raw, ddr_level, ddr_up_streak, ddr_down_streak);

        if (ddr_level > 0 || pace_force > 0u || dsp_pmax > 0u) {
            ++ddr_yield_steps;
        }
    }

    // ----------------------------------------------------------------------
    // AP -> DSP opbatch_req pacing outputs
    // ----------------------------------------------------------------------
    uint32_t desired_pace_ap(bool is_decode = true) const {
        if (pace_force > 0u) {
            return pace_force;
        }
        if (!is_decode || pace_mode == 0 || pace_mode == 2) {
            return 0u;
        }
        if (ddr_level >= 2) {
            return pace_l2;
        }
        if (ddr_level == 1) {
            return pace_l1;
        }
        return 0u;
    }

    uint32_t desired_pace_flags(bool is_decode = true) const {
        if (pace_force > 0u) {
            uint32_t flags = 1u; // AP-guided open-loop
            if (single_flight) {
                flags |= 4u;
            }
            return flags;
        }
        if (!is_decode || pace_mode <= 0) {
            return 0u;
        }
        const uint32_t mode = (uint32_t) std::clamp(pace_mode, 0, 3);
        uint32_t flags = mode;
        if (single_flight && (ddr_level >= 1 || mode >= 2u)) {
            flags |= 4u;
        }
        uint32_t auto_thresh = auto_thresh_override;
        if (auto_thresh == 0u && mode >= 2u) {
            if (dsp_wait_base_cyc_kb > 0.0 && dsp_dma_samples >= 2) {
                // Engage autonomous DSP pacing once DMA wait exceeds 1.48x calibrated clean baseline.
                auto_thresh = (uint32_t) std::clamp(dsp_wait_base_cyc_kb * 1.48, 35.0, 2000.0);
            } else {
                // Hold auto threshold inactive until clean decode baseline calibrates.
                auto_thresh = 0u;
            }
        }
        const uint32_t max_pace_x16 = std::min<uint32_t>(255u, (auto_max_pace + 15u) >> 4);
        flags |= (auto_thresh & 0xFFFFu) << 8;
        flags |= (max_pace_x16 & 0xFFu) << 24;
        return flags;
    }
};

#endif // HTP_BW_CONTROLLER_H
