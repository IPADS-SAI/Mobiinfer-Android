// Replay synthetic CPU, memory, storage and frame work in 100 ms intervals.
// Pure C++17, zero-root, compiles on both Linux x86_64 and Android ARM64 NDK.
// Copyright (c) 2026 Fang Jiacheng
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <mutex>
#include <pthread.h>
#include <sched.h>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now().time_since_epoch()).count();
}

struct trace_row {
    int64_t ts_ms = 0;
    double mem_mib = 0.0;
    double cpu_prime_pct = 0.0;
    double cpu_perf_pct = 0.0;
    double ddr_gbps = 0.0;
    double ufs_read_mbps = 0.0;
    double gpu_busy_pct = 0.0;
    double frame_budget_ms = 16.67;
    double frame_work_ddr_mib = 0.0;
    double frame_work_cpu_ms = 0.0;
    std::string phase = "default";
};

bool load_trace_csv(const std::string & path, std::vector<trace_row> & out) {
    std::ifstream in(path);
    if (!in.is_open()) {
        std::fprintf(stderr, "failed to open trace: %s\n", path.c_str());
        return false;
    }
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (first) {
            first = false;
            if (line.find("ts_ms") != std::string::npos) continue;
        }
        std::stringstream ss(line);
        std::string tok;
        std::vector<std::string> cols;
        while (std::getline(ss, tok, ',')) {
            cols.push_back(tok);
        }
        if (cols.size() < 6) continue;
        trace_row r;
        r.ts_ms = std::atoll(cols[0].c_str());
        r.mem_mib = std::atof(cols[1].c_str());
        r.cpu_prime_pct = std::atof(cols[2].c_str());
        r.cpu_perf_pct = std::atof(cols[3].c_str());
        r.ddr_gbps = std::atof(cols[4].c_str());
        r.ufs_read_mbps = std::atof(cols[5].c_str());
        if (cols.size() > 6) r.gpu_busy_pct = std::atof(cols[6].c_str());
        if (cols.size() > 7 && std::atof(cols[7].c_str()) > 1.0) r.frame_budget_ms = std::atof(cols[7].c_str());
        if (cols.size() > 8) r.frame_work_ddr_mib = std::atof(cols[8].c_str());
        if (cols.size() > 9) r.frame_work_cpu_ms = std::atof(cols[9].c_str());
        if (cols.size() > 10 && !cols[10].empty()) {
            r.phase = cols[10];
            while (!r.phase.empty() && (r.phase.back() == '\r' || r.phase.back() == '\n' || r.phase.back() == ' ')) {
                r.phase.pop_back();
            }
        }
        out.push_back(std::move(r));
    }
    return !out.empty();
}

std::vector<int> parse_cpu_list(const std::string & s) {
    std::vector<int> res;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        auto dash = item.find('-');
        if (dash != std::string::npos) {
            int a = std::atoi(item.substr(0, dash).c_str());
            int b = std::atoi(item.substr(dash + 1).c_str());
            for (int c = a; c <= b; ++c) res.push_back(c);
        } else {
            res.push_back(std::atoi(item.c_str()));
        }
    }
    return res;
}

std::atomic<uint64_t> pin_failures { 0 };

void pin_current_thread(int cpu_id) {
    if (cpu_id < 0) return;
    if (cpu_id >= CPU_SETSIZE) {
        pin_failures.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    if (::sched_setaffinity(0, sizeof(set), &set) != 0) {
        pin_failures.fetch_add(1, std::memory_order_relaxed);
    }
}

// Non-elidable pure ALU compute loop (zero DDR traffic).
static thread_local volatile uint64_t g_alu_sink = 0;

void run_alu_iters(uint64_t iters) {
    uint64_t a = 0x9e3779b97f4a7c15ULL;
    uint64_t b = 0xbf58476d1ce4e5b9ULL;
    for (uint64_t i = 0; i < iters; ++i) {
        a = (a * 6364136223846793005ULL + 1442695040888963407ULL) ^ (b >> 13);
        b = (b * 2862933555777941757ULL + 3037000493ULL) ^ (a << 7);
    }
    g_alu_sink = a ^ b;
}

double calibrate_alu_iters_per_ms(int cpu_id, int calib_ms) {
    pin_current_thread(cpu_id);
    // Warm up briefly to lift core frequency during calibration.
    run_alu_iters(400000);
    uint64_t batch = 200000;
    const int64_t t0 = now_us();
    uint64_t total_iters = 0;
    while (now_us() - t0 < int64_t(calib_ms) * 1000) {
        run_alu_iters(batch);
        total_iters += batch;
    }
    const double elapsed_ms = std::max(1.0, double(now_us() - t0) / 1000.0);
    return double(total_iters) / elapsed_ms;
}

struct mem_balloon {
    static constexpr size_t SLAB_MIB = 16;
    static constexpr size_t SLAB_BYTES = SLAB_MIB * 1024ULL * 1024ULL;
    std::vector<void *> slabs;
    size_t peak_mib = 0;

    void set_target_mib(size_t target_mib) {
        const size_t want_slabs = (target_mib + SLAB_MIB - 1) / SLAB_MIB;
        while (slabs.size() < want_slabs) {
            void * p = ::mmap(nullptr, SLAB_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) break;
            auto * bytes = static_cast<uint8_t *>(p);
            const uint8_t tag = uint8_t((slabs.size() * 37 + 11) & 0xff);
            for (size_t off = 0; off < SLAB_BYTES; off += 4096) {
                bytes[off] = tag;
            }
            slabs.push_back(p);
        }
        while (slabs.size() > want_slabs) {
            ::munmap(slabs.back(), SLAB_BYTES);
            slabs.pop_back();
        }
        peak_mib = std::max(peak_mib, slabs.size() * SLAB_MIB);
    }

    size_t current_mib() const { return slabs.size() * SLAB_MIB; }

    ~mem_balloon() {
        for (void * p : slabs) {
            ::munmap(p, SLAB_BYTES);
        }
    }
};

double percentile(std::vector<double> vals, double p) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const double idx = (p / 100.0) * double(vals.size() - 1);
    const size_t lo = size_t(std::floor(idx));
    const size_t hi = std::min(vals.size() - 1, lo + 1);
    const double frac = idx - double(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

} // namespace

int main(int argc, char ** argv) {
    std::string trace_path;
    std::string ufs_path;
    std::string json_out;
    std::string prime_cpus_str = "6,7";
    std::string perf_cpus_str = "0,1,2,3,4,5";
    double duration_s = 0.0; // 0 = run trace length once
    double mem_scale = 1.0;
    double ddr_scale = 1.0;
    double ufs_scale = 1.0;
    double cpu_scale = 1.0;
    int enable_mem = 1;
    int enable_cpu = 1;
    int enable_ddr = 1;
    int enable_ufs = 1;
    int enable_frame = 1;
    int frame_calib_ms = 400;
    double fixed_iters_per_ms = 0.0;
    bool carry_quota = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--trace" && i + 1 < argc) trace_path = argv[++i];
        else if (a == "--ufs-file" && i + 1 < argc) ufs_path = argv[++i];
        else if (a == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (a == "--prime-cpus" && i + 1 < argc) prime_cpus_str = argv[++i];
        else if (a == "--perf-cpus" && i + 1 < argc) perf_cpus_str = argv[++i];
        else if (a == "--duration-s" && i + 1 < argc) duration_s = std::atof(argv[++i]);
        else if (a == "--mem-scale" && i + 1 < argc) mem_scale = std::atof(argv[++i]);
        else if (a == "--ddr-scale" && i + 1 < argc) ddr_scale = std::atof(argv[++i]);
        else if (a == "--ufs-scale" && i + 1 < argc) ufs_scale = std::atof(argv[++i]);
        else if (a == "--cpu-scale" && i + 1 < argc) cpu_scale = std::atof(argv[++i]);
        else if (a == "--enable-mem" && i + 1 < argc) enable_mem = std::atoi(argv[++i]);
        else if (a == "--enable-cpu" && i + 1 < argc) enable_cpu = std::atoi(argv[++i]);
        else if (a == "--enable-ddr" && i + 1 < argc) enable_ddr = std::atoi(argv[++i]);
        else if (a == "--enable-ufs" && i + 1 < argc) enable_ufs = std::atoi(argv[++i]);
        else if (a == "--enable-frame" && i + 1 < argc) enable_frame = std::atoi(argv[++i]);
        else if (a == "--frame-calib-ms" && i + 1 < argc) frame_calib_ms = std::atoi(argv[++i]);
        else if (a == "--iters-per-ms" && i + 1 < argc) fixed_iters_per_ms = std::atof(argv[++i]);
        else if (a == "--carry-quota" && i + 1 < argc) carry_quota = std::atoi(argv[++i]) != 0;
    }

    if (trace_path.empty()) {
        std::fprintf(stderr, "usage: %s --trace <csv> [--ufs-file <path>] [--duration-s <sec>] [--carry-quota 0|1]\n", argv[0]);
        return 2;
    }

    std::vector<trace_row> trace;
    if (!load_trace_csv(trace_path, trace)) {
        return 1;
    }

    int64_t tick_ms = 100;
    if (trace.size() >= 2 && trace[1].ts_ms > trace[0].ts_ms) {
        tick_ms = trace[1].ts_ms - trace[0].ts_ms;
    }
    const int64_t total_ms = duration_s > 0.0
        ? int64_t(duration_s * 1000.0)
        : (trace.back().ts_ms + tick_ms);

    const auto prime_cpus = parse_cpu_list(prime_cpus_str);
    const auto perf_cpus = parse_cpu_list(perf_cpus_str);
    const int frame_cpu = prime_cpus.empty() ? -1 : prime_cpus[0];

    double iters_per_ms = fixed_iters_per_ms;
    if (enable_frame && iters_per_ms <= 0.0) {
        // Keep the coordinator and its future workers on the caller's affinity.
        std::thread calibration([&]() {
            iters_per_ms = calibrate_alu_iters_per_ms(frame_cpu, frame_calib_ms);
        });
        calibration.join();
    }

    // Shared real-time tick targets updated by coordinator every tick_ms.
    std::atomic<bool> stop { false };
    std::atomic<uint64_t> tick_seq { 0 };
    std::atomic<int> cur_prime_duty_permille { 0 }; // per-core duty 0..1000
    std::atomic<int> cur_perf_duty_permille { 0 };
    std::atomic<uint64_t> cur_ddr_bytes_per_tick { 0 };
    std::atomic<uint64_t> cur_ufs_bytes_per_tick { 0 };
    std::mutex quota_mu;
    std::atomic<double> cur_frame_budget_ms { trace[0].frame_budget_ms };
    std::atomic<double> cur_frame_ddr_mib { trace[0].frame_work_ddr_mib };
    std::atomic<double> cur_frame_cpu_ms { trace[0].frame_work_cpu_ms };
    std::mutex phase_mu;
    std::string cur_phase = trace[0].phase;

    std::atomic<uint64_t> ddr_bytes_done { 0 };
    std::atomic<uint64_t> ufs_bytes_done { 0 };
    std::atomic<uint64_t> ufs_errors { 0 };
    std::atomic<uint64_t> ddr_bytes_target_sum { 0 };
    std::atomic<uint64_t> ufs_bytes_target_sum { 0 };

    std::vector<std::thread> workers;

    // 1. CPU Cluster Workers (Prime & Perf)
    if (enable_cpu) {
        const size_t n_prime = std::min<size_t>(2, std::max<size_t>(1, prime_cpus.size()));
        for (size_t i = 0; i < n_prime; ++i) {
            const int cid = prime_cpus.empty() ? -1 : prime_cpus[i % prime_cpus.size()];
            workers.emplace_back([&, cid]() {
                pin_current_thread(cid);
                while (!stop.load(std::memory_order_relaxed)) {
                    const int duty = cur_prime_duty_permille.load(std::memory_order_relaxed);
                    if (duty <= 5) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        continue;
                    }
                    const int64_t busy_us = int64_t(duty) * 10; // out of 10,000 us
                    const int64_t t0 = now_us();
                    while (now_us() - t0 < busy_us && !stop.load(std::memory_order_relaxed)) {
                        run_alu_iters(8000);
                    }
                    const int64_t remain_us = 10000 - (now_us() - t0);
                    if (remain_us > 100) {
                        std::this_thread::sleep_for(std::chrono::microseconds(remain_us));
                    }
                }
            });
        }
        const size_t n_perf = std::min<size_t>(4, std::max<size_t>(1, perf_cpus.size()));
        for (size_t i = 0; i < n_perf; ++i) {
            const int cid = perf_cpus.empty() ? -1 : perf_cpus[i % perf_cpus.size()];
            workers.emplace_back([&, cid]() {
                pin_current_thread(cid);
                while (!stop.load(std::memory_order_relaxed)) {
                    const int duty = cur_perf_duty_permille.load(std::memory_order_relaxed);
                    if (duty <= 5) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        continue;
                    }
                    const int64_t busy_us = int64_t(duty) * 10;
                    const int64_t t0 = now_us();
                    while (now_us() - t0 < busy_us && !stop.load(std::memory_order_relaxed)) {
                        run_alu_iters(8000);
                    }
                    const int64_t remain_us = 10000 - (now_us() - t0);
                    if (remain_us > 100) {
                        std::this_thread::sleep_for(std::chrono::microseconds(remain_us));
                    }
                }
            });
        }
    }

    // 2. DDR Bandwidth Paced Workers (2 threads, 64 MiB total > SLC so traffic hits LPDDR5X)
    constexpr int DDR_THREADS = 2;
    if (enable_ddr) {
        const size_t buf_bytes = 16ULL * 1024 * 1024; // src+dst = 32 MiB/thread, 64 MiB total
        const size_t slice_bytes = 1ULL * 1024 * 1024; // 1 MiB copy = 2 MiB DDR traffic
        for (int t = 0; t < DDR_THREADS; ++t) {
            const int cid = perf_cpus.empty() ? -1 : perf_cpus[(t + 2) % perf_cpus.size()];
            workers.emplace_back([&, t, cid]() {
                pin_current_thread(cid);
                std::vector<uint8_t> src(buf_bytes, uint8_t(0x55 + t));
                std::vector<uint8_t> dst(buf_bytes, uint8_t(0xaa - t));
                uint64_t seen_seq = 0;
                size_t offset = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    const uint64_t seq = tick_seq.load(std::memory_order_acquire);
                    if (seq == seen_seq) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        continue;
                    }
                    seen_seq = seq;
                    uint64_t quota;
                    if (carry_quota) {
                        std::lock_guard<std::mutex> lk(quota_mu);
                        if (tick_seq.load(std::memory_order_relaxed) != seq) continue;
                        quota = cur_ddr_bytes_per_tick.load(std::memory_order_relaxed) / DDR_THREADS;
                    } else {
                        quota = cur_ddr_bytes_per_tick.load(std::memory_order_relaxed) / DDR_THREADS;
                    }
                    uint64_t done = 0;
                    while (done < quota && !stop.load(std::memory_order_relaxed) &&
                           tick_seq.load(std::memory_order_relaxed) == seq) {
                        std::memcpy(dst.data() + offset, src.data() + offset, slice_bytes);
                        const uint64_t moved = uint64_t(2) * slice_bytes;
                        done += moved;
                        ddr_bytes_done.fetch_add(moved, std::memory_order_relaxed);
                        offset = (offset + slice_bytes) % buf_bytes;
                        dst[offset] ^= src[offset];
                    }
                }
            });
        }
    }

    // 3. UFS Flash Paced Workers (O_DIRECT 256 KiB random reads)
    int ufs_fd = -1;
    const char * ufs_mode = "disabled";
    size_t ufs_n_chunks = 0;
    constexpr size_t UFS_CHUNK = 256 * 1024;
    constexpr int UFS_THREADS = 2;
    if (enable_ufs && !ufs_path.empty()) {
        ufs_fd = ::open(ufs_path.c_str(), O_RDONLY | O_DIRECT);
        if (ufs_fd >= 0) ufs_mode = "direct";
        if (ufs_fd < 0) {
            ufs_fd = ::open(ufs_path.c_str(), O_RDONLY);
            if (ufs_fd >= 0) ufs_mode = "buffered";
        }
        if (ufs_fd >= 0) {
            struct stat st {};
            if (::fstat(ufs_fd, &st) == 0 && st.st_size >= off_t(4 * UFS_CHUNK)) {
                ufs_n_chunks = size_t(st.st_size) / UFS_CHUNK;
            } else {
                ::close(ufs_fd);
                ufs_fd = -1;
                ufs_mode = "disabled";
            }
        }
    }
    if (ufs_fd >= 0 && ufs_n_chunks > 0) {
        for (int t = 0; t < UFS_THREADS; ++t) {
            workers.emplace_back([&, t]() {
                void * buf = nullptr;
                if (::posix_memalign(&buf, 4096, UFS_CHUNK) != 0 || !buf) return;
                uint64_t state = 0x9e3779b97f4a7c15ULL ^ (uint64_t(t + 1) * 0xbf58476d1ce4e5b9ULL);
                uint64_t seen_seq = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    const uint64_t seq = tick_seq.load(std::memory_order_acquire);
                    if (seq == seen_seq) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        continue;
                    }
                    seen_seq = seq;
                    uint64_t quota;
                    if (carry_quota) {
                        std::lock_guard<std::mutex> lk(quota_mu);
                        if (tick_seq.load(std::memory_order_relaxed) != seq) continue;
                        quota = cur_ufs_bytes_per_tick.load(std::memory_order_relaxed) / UFS_THREADS;
                    } else {
                        quota = cur_ufs_bytes_per_tick.load(std::memory_order_relaxed) / UFS_THREADS;
                    }
                    uint64_t done = 0;
                    while (done < quota && !stop.load(std::memory_order_relaxed) &&
                           tick_seq.load(std::memory_order_relaxed) == seq) {
                        state ^= state >> 12;
                        state ^= state << 25;
                        state ^= state >> 27;
                        const size_t idx = size_t((state * 0x2545F4914F6CDD1DULL) % ufs_n_chunks);
                        const ssize_t r = ::pread(ufs_fd, buf, UFS_CHUNK, off_t(idx * UFS_CHUNK));
                        if (r != ssize_t(UFS_CHUNK)) {
                            ufs_errors.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (r > 0) {
                            done += uint64_t(r);
                            ufs_bytes_done.fetch_add(uint64_t(r), std::memory_order_relaxed);
                        } else {
                            break;
                        }
                    }
                }
                std::free(buf);
            });
        }
    }

    // 4. Interactive Frame-Deadline Probe (Jank Meter)
    std::mutex frame_mu;
    std::vector<double> frame_times_ms;
    struct phase_stats {
        uint64_t total = 0;
        uint64_t jank = 0;
        uint64_t severe = 0;
    };
    std::map<std::string, phase_stats> per_phase;
    uint64_t jank_frames = 0;
    uint64_t severe_jank_frames = 0;

    std::thread frame_thread;
    if (enable_frame) {
        frame_thread = std::thread([&]() {
            pin_current_thread(frame_cpu);
            const size_t fbuf_bytes = 32ULL * 1024 * 1024;
            std::vector<uint8_t> fsrc(fbuf_bytes, 0x33);
            std::vector<uint8_t> fdst(fbuf_bytes, 0x77);
            size_t foff = 0;
            auto next_vsync = Clock::now();
            while (!stop.load(std::memory_order_relaxed)) {
                const double budget_ms = std::max(4.0, cur_frame_budget_ms.load(std::memory_order_relaxed));
                const double work_cpu_ms = std::max(0.0, cur_frame_cpu_ms.load(std::memory_order_relaxed));
                const double work_ddr_mib = std::max(0.0, cur_frame_ddr_mib.load(std::memory_order_relaxed));

                const int64_t f0 = now_us();
                if (work_cpu_ms > 0.0 && iters_per_ms > 0.0) {
                    run_alu_iters(uint64_t(work_cpu_ms * iters_per_ms));
                }
                if (work_ddr_mib > 0.0) {
                    // Read + write = 2x copy bytes, so copy work_ddr_mib/2 MiB.
                    size_t remain = size_t((work_ddr_mib * 0.5) * 1024.0 * 1024.0);
                    while (remain > 0) {
                        const size_t chunk = std::min(remain, std::min<size_t>(1024 * 1024, fbuf_bytes - foff));
                        std::memcpy(fdst.data() + foff, fsrc.data() + foff, chunk);
                        fdst[foff] ^= fsrc[foff];
                        foff = (foff + chunk) % fbuf_bytes;
                        remain -= chunk;
                    }
                }
                const double frame_ms = double(now_us() - f0) / 1000.0;
                const bool is_jank = frame_ms > budget_ms;
                const bool is_severe = frame_ms > 2.0 * budget_ms;

                std::string ph;
                {
                    std::lock_guard<std::mutex> lk(phase_mu);
                    ph = cur_phase;
                }
                {
                    std::lock_guard<std::mutex> lk(frame_mu);
                    frame_times_ms.push_back(frame_ms);
                    if (is_jank) ++jank_frames;
                    if (is_severe) ++severe_jank_frames;
                    auto & ps = per_phase[ph];
                    ++ps.total;
                    if (is_jank) ++ps.jank;
                    if (is_severe) ++ps.severe;
                }

                next_vsync += std::chrono::microseconds(int64_t(budget_ms * 1000.0));
                const auto now = Clock::now();
                if (next_vsync < now) {
                    next_vsync = now;
                } else {
                    std::this_thread::sleep_until(next_vsync);
                }
            }
        });
    }

    // Main 100ms Tick Coordinator
    mem_balloon balloon;
    const auto t_start = Clock::now();
    const int64_t n_ticks = std::max<int64_t>(1, total_ms / tick_ms);
    const size_t n_prime_eff = std::min<size_t>(2, std::max<size_t>(1, prime_cpus.size()));
    const size_t n_perf_eff = std::min<size_t>(4, std::max<size_t>(1, perf_cpus.size()));

    uint64_t prev_ddr = 0;
    uint64_t prev_ufs = 0;
    int64_t prev_log_us = now_us();
    uint64_t late_ticks = 0;
    uint64_t ddr_fraction = 0;
    uint64_t ufs_fraction = 0;

    for (int64_t ti = 0; ti < n_ticks; ++ti) {
        const auto & row = trace[size_t(ti) % trace.size()];
        if (enable_mem) {
            balloon.set_target_mib(size_t(std::max(0.0, row.mem_mib * mem_scale)));
        }
        const int prime_duty = std::clamp(int((row.cpu_prime_pct * cpu_scale / double(n_prime_eff)) * 10.0), 0, 980);
        const int perf_duty = std::clamp(int((row.cpu_perf_pct * cpu_scale / double(n_perf_eff)) * 10.0), 0, 980);
        cur_prime_duty_permille.store(prime_duty, std::memory_order_relaxed);
        cur_perf_duty_permille.store(perf_duty, std::memory_order_relaxed);

        const uint64_t ddr_q = uint64_t(std::max(0.0, row.ddr_gbps * ddr_scale) * 1e9 * (double(tick_ms) / 1000.0));
        const uint64_t ufs_q = uint64_t(std::max(0.0, row.ufs_read_mbps * ufs_scale) * 1e6 * (double(tick_ms) / 1000.0));
        uint64_t ddr_publish = ddr_q;
        uint64_t ufs_publish = ufs_q;
        if (carry_quota) {
            constexpr uint64_t DDR_PAIR_QUANTUM = DDR_THREADS * 2ULL * 1024 * 1024;
            constexpr uint64_t UFS_PAIR_QUANTUM = UFS_THREADS * UFS_CHUNK;
            // Carry only fractional demand. Unfinished published work expires each tick.
            const uint64_t ddr_total = ddr_q + ddr_fraction;
            const uint64_t ufs_total = ufs_q + ufs_fraction;
            ddr_fraction = ddr_total % DDR_PAIR_QUANTUM;
            ufs_fraction = ufs_total % UFS_PAIR_QUANTUM;
            ddr_publish = ddr_total - ddr_fraction;
            ufs_publish = ufs_total - ufs_fraction;
        }
        std::unique_lock<std::mutex> quota_lock(quota_mu, std::defer_lock);
        if (carry_quota) quota_lock.lock();
        cur_ddr_bytes_per_tick.store(ddr_publish, std::memory_order_relaxed);
        cur_ufs_bytes_per_tick.store(ufs_publish, std::memory_order_relaxed);
        if (enable_ddr) ddr_bytes_target_sum.fetch_add(ddr_q, std::memory_order_relaxed);
        if (ufs_fd >= 0) ufs_bytes_target_sum.fetch_add(ufs_q, std::memory_order_relaxed);

        cur_frame_budget_ms.store(row.frame_budget_ms, std::memory_order_relaxed);
        cur_frame_ddr_mib.store(row.frame_work_ddr_mib, std::memory_order_relaxed);
        cur_frame_cpu_ms.store(row.frame_work_cpu_ms, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(phase_mu);
            cur_phase = row.phase;
        }
        tick_seq.fetch_add(1, std::memory_order_release);
        if (carry_quota) quota_lock.unlock();

        const auto next_tick = t_start + std::chrono::milliseconds((ti + 1) * tick_ms);
        if (Clock::now() >= next_tick) ++late_ticks;
        std::this_thread::sleep_until(next_tick);

        if ((ti + 1) % 10 == 0) {
            const int64_t now = now_us();
            const double dt_s = std::max(0.001, double(now - prev_log_us) / 1e6);
            const uint64_t cur_d = ddr_bytes_done.load(std::memory_order_relaxed);
            const uint64_t cur_u = ufs_bytes_done.load(std::memory_order_relaxed);
            const double ddr_gbps = double(cur_d - prev_ddr) / 1e9 / dt_s;
            const double ufs_mbps = double(cur_u - prev_ufs) / 1e6 / dt_s;
            std::printf(
                "{\"ts_ms\":%lld,\"phase\":\"%s\",\"mem_mib\":%zu,\"ddr_gbps\":%.2f,\"ufs_mbps\":%.1f}\n",
                (long long) ((ti + 1) * tick_ms), row.phase.c_str(), balloon.current_mib(), ddr_gbps, ufs_mbps
            );
            std::fflush(stdout);
            prev_ddr = cur_d;
            prev_ufs = cur_u;
            prev_log_us = now;
        }
    }

    stop.store(true, std::memory_order_release);
    if (frame_thread.joinable()) frame_thread.join();
    for (auto & w : workers) {
        if (w.joinable()) w.join();
    }
    if (ufs_fd >= 0) ::close(ufs_fd);

    const double elapsed_s = std::max(0.001,
        std::chrono::duration<double>(Clock::now() - t_start).count());
    const double ddr_tgt_gbps = double(ddr_bytes_target_sum.load()) / 1e9 / elapsed_s;
    const double ddr_act_gbps = double(ddr_bytes_done.load()) / 1e9 / elapsed_s;
    const double ufs_tgt_mbps = double(ufs_bytes_target_sum.load()) / 1e6 / elapsed_s;
    const double ufs_act_mbps = double(ufs_bytes_done.load()) / 1e6 / elapsed_s;

    const size_t n_frames = frame_times_ms.size();
    const double jank_pct = n_frames > 0 ? 100.0 * double(jank_frames) / double(n_frames) : 0.0;
    const double p50 = percentile(frame_times_ms, 50.0);
    const double p95 = percentile(frame_times_ms, 95.0);
    const double p99 = percentile(frame_times_ms, 99.0);
    const double fmax = frame_times_ms.empty() ? 0.0 : *std::max_element(frame_times_ms.begin(), frame_times_ms.end());

    std::ostringstream summary;
    summary << "{";
    summary << "\"summary\":true,";
    summary << "\"trace\":\"" << trace_path << "\",";
    summary << "\"duration_s\":" << elapsed_s << ",";
    summary << "\"carry_quota\":" << (carry_quota ? "true" : "false") << ",";
    summary << "\"ticks\":" << tick_seq.load() << ",";
    summary << "\"late_ticks\":" << late_ticks << ",";
    summary << "\"pin_failures\":" << pin_failures.load() << ",";
    summary << "\"peak_mem_mib\":" << balloon.peak_mib << ",";
    summary << "\"iters_per_ms\":" << iters_per_ms << ",";
    summary << "\"ddr_target_gbps\":" << ddr_tgt_gbps << ",";
    summary << "\"ddr_actual_gbps\":" << ddr_act_gbps << ",";
    summary << "\"ddr_fulfillment_pct\":" << (ddr_tgt_gbps > 0.01 ? 100.0 * ddr_act_gbps / ddr_tgt_gbps : 100.0) << ",";
    summary << "\"ufs_target_mbps\":" << ufs_tgt_mbps << ",";
    summary << "\"ufs_mode\":\"" << ufs_mode << "\",";
    summary << "\"ufs_errors\":" << ufs_errors.load() << ",";
    summary << "\"ufs_actual_mbps\":" << ufs_act_mbps << ",";
    summary << "\"ufs_fulfillment_pct\":" << (ufs_tgt_mbps > 0.1 ? 100.0 * ufs_act_mbps / ufs_tgt_mbps : 100.0) << ",";
    summary << "\"frames_total\":" << n_frames << ",";
    summary << "\"jank_frames\":" << jank_frames << ",";
    summary << "\"severe_jank_frames\":" << severe_jank_frames << ",";
    summary << "\"jank_rate_pct\":" << jank_pct << ",";
    summary << "\"frame_p50_ms\":" << p50 << ",";
    summary << "\"frame_p95_ms\":" << p95 << ",";
    summary << "\"frame_p99_ms\":" << p99 << ",";
    summary << "\"frame_max_ms\":" << fmax << ",";
    summary << "\"phases\":{";
    bool pfirst = true;
    for (const auto & kv : per_phase) {
        if (!pfirst) summary << ",";
        pfirst = false;
        const double pj = kv.second.total > 0 ? 100.0 * double(kv.second.jank) / double(kv.second.total) : 0.0;
        summary << "\"" << kv.first << "\":{\"frames\":" << kv.second.total
                << ",\"jank\":" << kv.second.jank << ",\"jank_pct\":" << pj << "}";
    }
    summary << "}}";

    const std::string out_str = summary.str();
    std::printf("%s\n", out_str.c_str());
    if (!json_out.empty()) {
        std::ofstream f(json_out);
        if (f.is_open()) {
            f << out_str << "\n";
        }
    }
    return 0;
}
