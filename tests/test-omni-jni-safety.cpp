// Deterministic Host + ASan/UBSan regression tests for the Android VoxCPM2
// TTS JNI session layer, hardened WAV parsing/writing, OpenMP blocktime
// scoping, and AudioVAE non-abort error propagation.

#include "omni_jni_session.h"
#include "voxcpm2_audiovae.h"
#include "voxcpm2_runtime.h"
#include "voxcpm2_wav.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::atomic<int> g_pass{0};
std::atomic<int> g_fail{0};
std::mutex g_log_mtx;

void check_impl(bool cond, const char * expr, const std::string & msg, int line) {
    if (!cond) {
        std::lock_guard<std::mutex> lk(g_log_mtx);
        std::cerr << "[FAIL] line " << line << ": " << expr;
        if (!msg.empty()) {
            std::cerr << " (" << msg << ")";
        }
        std::cerr << "\n";
        g_fail.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_pass.fetch_add(1, std::memory_order_relaxed);
    }
}

#define CHECK(cond)          check_impl((cond), #cond, "", __LINE__)
#define CHECK_MSG(cond, msg) check_impl((cond), #cond, (msg), __LINE__)

struct ScopedTempDir {
    std::filesystem::path dir;

    explicit ScopedTempDir(const std::string & tag) {
        static std::atomic<int> counter{0};
        dir = std::filesystem::temp_directory_path() /
              ("mobi_omni_jni_test_" + tag + "_" + std::to_string(getpid()) + "_" +
               std::to_string(counter.fetch_add(1)));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

void write_bytes_file(const std::filesystem::path & p, const std::vector<uint8_t> & bytes) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!bytes.empty()) {
        f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
}

std::string read_text_file(const std::filesystem::path & p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

void append_u16(std::vector<uint8_t> & buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void append_u32(std::vector<uint8_t> & buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void append_tag(std::vector<uint8_t> & buf, const char tag[4]) {
    buf.insert(buf.end(), tag, tag + 4);
}

std::vector<uint8_t> build_raw_wav(
        uint16_t audio_format,
        uint16_t num_channels,
        uint32_t sample_rate,
        uint16_t bits_per_sample,
        const std::vector<int16_t> & samples,
        bool add_odd_junk = false,
        bool data_before_fmt = false) {
    std::vector<uint8_t> body;

    auto emit_fmt = [&]() {
        append_tag(body, "fmt ");
        append_u32(body, 16u);
        append_u16(body, audio_format);
        append_u16(body, num_channels);
        append_u32(body, sample_rate);
        const uint16_t block_align = static_cast<uint16_t>(num_channels * (bits_per_sample / 8u));
        const uint32_t byte_rate = sample_rate * block_align;
        append_u32(body, byte_rate);
        append_u16(body, block_align);
        append_u16(body, bits_per_sample);
    };

    auto emit_data = [&]() {
        append_tag(body, "data");
        append_u32(body, static_cast<uint32_t>(samples.size() * sizeof(int16_t)));
        for (int16_t s : samples) {
            append_u16(body, static_cast<uint16_t>(s));
        }
    };

    if (add_odd_junk) {
        append_tag(body, "JUNK");
        append_u32(body, 3u);
        body.push_back('x');
        body.push_back('y');
        body.push_back('z');
        body.push_back(0); // word-align pad
    }

    if (data_before_fmt) {
        emit_data();
        emit_fmt();
    } else {
        emit_fmt();
        emit_data();
    }

    std::vector<uint8_t> wav;
    append_tag(wav, "RIFF");
    append_u32(wav, static_cast<uint32_t>(4u + body.size()));
    append_tag(wav, "WAVE");
    wav.insert(wav.end(), body.begin(), body.end());
    return wav;
}

// ----------------------------------------------------------------------------
// Suite 1: Hardened WAV parsing and writing (voxcpm2_wav.h)
// ----------------------------------------------------------------------------
void test_wav_read_write_safety() {
    ScopedTempDir tmp("wav");

    // 1. Positive round-trip across chunk boundaries (4097 samples > 4096 chunk),
    //    odd lengths (1, 3), near-DC constant waveform, and finite clamping.
    for (size_t count : { size_t(1), size_t(3), size_t(4097) }) {
        std::vector<float> pcm(count);
        for (size_t i = 0; i < count; ++i) {
            if (i == 0) {
                pcm[i] = 0.002f; // near-silence positive sample
            } else if (i == 1) {
                pcm[i] = 1.5f;   // finite over-range -> clamped to +1.0
            } else if (i == 2) {
                pcm[i] = -1.5f;  // finite under-range -> clamped to -1.0
            } else {
                pcm[i] = std::sin(static_cast<float>(i) * 0.05f) * 0.5f;
            }
        }
        const auto wav_path = tmp.dir / ("roundtrip_" + std::to_string(count) + ".wav");
        std::string err;
        CHECK_MSG(voxcpm2::write_wav_pcm16_file(wav_path.string(), pcm, 48000, &err), err);
        CHECK(err.empty());

        auto parsed = voxcpm2::parse_wav_pcm16_file_f32(wav_path.string());
        CHECK_MSG(parsed.ok(), parsed.error);
        CHECK(parsed.sample_rate == 48000);
        CHECK(parsed.pcm.size() == count);
        if (parsed.pcm.size() == count) {
            CHECK(std::fabs(parsed.pcm[0] - (65.0f / 32768.0f)) < 1e-4f);
            if (count > 1) {
                CHECK(std::fabs(parsed.pcm[1] - (32767.0f / 32768.0f)) < 1e-4f);
            }
            if (count > 2) {
                CHECK(std::fabs(parsed.pcm[2] + (32767.0f / 32768.0f)) < 1e-4f);
            }
        }

        // Verify memory writer produces identical bytes.
        std::vector<uint8_t> mem_bytes;
        CHECK_MSG(voxcpm2::write_wav_pcm16_memory(pcm, 48000, mem_bytes, &err), err);
        CHECK(mem_bytes.size() == 44u + count * 2u);
        auto parsed_mem = voxcpm2::parse_wav_pcm16_memory(mem_bytes);
        CHECK(parsed_mem.ok() && parsed_mem.pcm.size() == count && parsed_mem.sample_rate == 48000);
    }

    // 2. Stereo WAV with odd JUNK chunk + data-before-fmt parsed safely via file API.
    {
        auto raw = build_raw_wav(1, 2, 24000, 16, {16384, 0, -16384, 16384, 8192, 8192},
                                 /*add_odd_junk=*/true, /*data_before_fmt=*/true);
        const auto p = tmp.dir / "stereo_junk.wav";
        write_bytes_file(p, raw);
        auto parsed = voxcpm2::parse_wav_pcm16_file_f32(p.string());
        CHECK_MSG(parsed.ok(), parsed.error);
        CHECK(parsed.sample_rate == 24000);
        CHECK(parsed.pcm.size() == 3u);
        if (parsed.pcm.size() == 3u) {
            CHECK(std::fabs(parsed.pcm[0] - 0.25f) < 1e-5f);
            CHECK(std::fabs(parsed.pcm[1] - 0.0f) < 1e-5f);
            CHECK(std::fabs(parsed.pcm[2] - 0.25f) < 1e-5f);
        }
    }

    // 3. Malformed WAV files that crashed or overflowed baseline omni_jni readWavF32:
    //    bitsPerSample < 8 (0, 4, 7 -> baseline SIGFPE!), non-16-bit (8, 24, 32),
    //    numChannels == 0 or 0xFFFF (-1 signed!), file < 44 bytes, truncated data, OOB size.
    for (uint16_t bps : { uint16_t(0), uint16_t(4), uint16_t(7), uint16_t(8), uint16_t(24), uint16_t(32) }) {
        auto bad = build_raw_wav(1, 1, 16000, 16, {1000, -1000, 2000, -2000});
        bad[34] = static_cast<uint8_t>(bps & 0xFFu);
        bad[35] = static_cast<uint8_t>((bps >> 8) & 0xFFu);
        const auto p = tmp.dir / ("bad_bps_" + std::to_string(bps) + ".wav");
        write_bytes_file(p, bad);
        auto r = voxcpm2::parse_wav_pcm16_file_f32(p.string());
        CHECK_MSG(!r.ok() && !r.error.empty(), "must reject bitsPerSample=" + std::to_string(bps));
    }

    for (uint16_t ch : { uint16_t(0), uint16_t(17), uint16_t(65535) }) {
        auto bad = build_raw_wav(1, 1, 16000, 16, {1000, -1000});
        bad[22] = static_cast<uint8_t>(ch & 0xFFu);
        bad[23] = static_cast<uint8_t>((ch >> 8) & 0xFFu);
        const auto p = tmp.dir / ("bad_ch_" + std::to_string(ch) + ".wav");
        write_bytes_file(p, bad);
        auto r = voxcpm2::parse_wav_pcm16_file_f32(p.string());
        CHECK_MSG(!r.ok() && !r.error.empty(), "must reject numChannels=" + std::to_string(ch));
    }

    for (size_t short_len : { size_t(0), size_t(12), size_t(43), size_t(44) }) {
        const auto p = tmp.dir / ("short_" + std::to_string(short_len) + ".wav");
        write_bytes_file(p, std::vector<uint8_t>(short_len, 0));
        auto r = voxcpm2::parse_wav_pcm16_file_f32(p.string());
        CHECK_MSG(!r.ok() && !r.error.empty(), "must reject short file len=" + std::to_string(short_len));
    }

    // Odd-byte trailing truncated frame in data chunk still safely truncates to whole frames,
    // while 1-byte data chunk with 0 complete frames fails cleanly.
    {
        std::vector<uint8_t> one_byte = build_raw_wav(1, 1, 16000, 16, {1000});
        one_byte[40] = 1; one_byte[41] = 0; one_byte[42] = 0; one_byte[43] = 0;
        one_byte.pop_back(); // 1 byte of data < 2-byte frame
        auto r = voxcpm2::parse_wav_pcm16_memory(one_byte);
        CHECK(!r.ok());
    }

    // Empty path, nonexistent path, directory path, and max_bytes cap violation.
    CHECK(!voxcpm2::parse_wav_pcm16_file_f32("").ok());
    CHECK(!voxcpm2::parse_wav_pcm16_file_f32((tmp.dir / "does_not_exist.wav").string()).ok());
    CHECK(!voxcpm2::parse_wav_pcm16_file_f32(tmp.dir.string()).ok());
    {
        auto valid = build_raw_wav(1, 1, 16000, 16, {100, 200, 300, 400});
        const auto p = tmp.dir / "cap_test.wav";
        write_bytes_file(p, valid);
        CHECK(!voxcpm2::parse_wav_pcm16_file_f32(p.string(), /*max_bytes=*/44u).ok());
        CHECK(!voxcpm2::parse_wav_pcm16_file_f32(p.string(), /*max_bytes=*/16u).ok());
    }

    // 4. Write pre-validation BEFORE clamp/pack and BEFORE opening/clobbering target file:
    //    NaN, +Inf, -Inf (in head, mid, and tail > 4096), empty PCM, bad SR, size cap.
    {
        const auto sentinel_path = tmp.dir / "existing_sentinel.wav";
        {
            std::ofstream f(sentinel_path, std::ios::binary | std::ios::trunc);
            f << "SENTINEL_UNTOUCHED";
        }

        const std::vector<float> bad_values = {
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
        };
        for (float bad_v : bad_values) {
            std::vector<float> pcm(4100, 0.25f);
            pcm.back() = bad_v; // tail past first 4096-sample chunk!
            std::string err;
            CHECK(!voxcpm2::write_wav_pcm16_file(sentinel_path.string(), pcm, 48000, &err));
            CHECK(!err.empty());
            CHECK_MSG(read_text_file(sentinel_path) == "SENTINEL_UNTOUCHED",
                      "pre-validation must fail before truncating existing file");

            std::vector<uint8_t> mem;
            CHECK(!voxcpm2::write_wav_pcm16_memory(pcm, 48000, mem, &err));
            CHECK(mem.empty());
        }

        std::string err;
        CHECK(!voxcpm2::write_wav_pcm16_file(sentinel_path.string(), {}, 48000, &err));
        CHECK(!voxcpm2::write_wav_pcm16_file(sentinel_path.string(), {0.1f}, 0, &err));
        CHECK(!voxcpm2::write_wav_pcm16_file(sentinel_path.string(), {0.1f}, -16000, &err));
        CHECK(!voxcpm2::write_wav_pcm16_file(sentinel_path.string(), {0.1f}, 1000000, &err));
        CHECK(!voxcpm2::write_wav_pcm16_file("", {0.1f}, 48000, &err));
        CHECK(!voxcpm2::write_wav_pcm16_file(sentinel_path.string(), {0.1f, 0.2f, 0.3f}, 48000, &err, /*max_bytes=*/46u));
        CHECK(!voxcpm2::write_wav_pcm16_file(sentinel_path.string(), {0.1f}, 48000, &err, /*max_bytes=*/32u));
        CHECK(read_text_file(sentinel_path) == "SENTINEL_UNTOUCHED");
    }

    // 5. Real disk/stream write failures (ENOSPC on /dev/full, nonexistent dir, read-only FILE*).
    {
        std::vector<float> pcm(4096, 0.25f);
        std::string err;
        CHECK(!voxcpm2::write_wav_pcm16_file((tmp.dir / "no_such_subdir" / "out.wav").string(), pcm, 48000, &err));
        CHECK(!err.empty());

        if (std::filesystem::exists("/dev/full")) {
            err.clear();
            CHECK_MSG(!voxcpm2::write_wav_pcm16_file("/dev/full", pcm, 48000, &err),
                      "writing to /dev/full must detect fwrite/fflush/fclose ENOSPC failure");
            CHECK(!err.empty());
        }

        // Write to a read-only FILE* stream via write_wav_pcm16_stream -> must detect fwrite failure.
        const auto ro_path = tmp.dir / "ro_stream.bin";
        write_bytes_file(ro_path, {1, 2, 3, 4});
        FILE * ro_f = std::fopen(ro_path.string().c_str(), "rb");
        CHECK(ro_f != nullptr);
        if (ro_f) {
            err.clear();
            CHECK(!voxcpm2::write_wav_pcm16_stream(ro_f, pcm, 48000, &err));
            CHECK(!err.empty());
            std::fclose(ro_f);
        }
        CHECK(!voxcpm2::write_wav_pcm16_stream(nullptr, pcm, 48000, &err));

        // Directory path rejected cleanly.
        CHECK(!voxcpm2::write_wav_pcm16_file(tmp.dir.string(), pcm, 48000, &err));
    }

#if !defined(_WIN32)
    // 6. Mid-write EFBIG (RLIMIT_FSIZE=4096) transaction safety:
    //    - New file fails with zero target file & zero temp debris.
    //    - Preexisting regular file survives byte-for-byte untouched.
    //    - Symlink targeting regular file survives as symlink AND target survives byte-for-byte untouched.
    //    - Symlink targeting /dev/full fails AND symlink survives untouched.
    //    - Successful write through symlink keeps symlink and atomically updates target.
    {
        auto count_tmp_debris = [](const std::filesystem::path & d) -> int {
            int n = 0;
            std::error_code ec;
            for (const auto & entry : std::filesystem::directory_iterator(d, ec)) {
                const auto name = entry.path().filename().string();
                if (name.rfind(".voxcpm2_wav_tmp.", 0) == 0) {
                    ++n;
                }
            }
            return n;
        };

        const auto tx_dir       = tmp.dir / "tx_fsize";
        std::error_code ec;
        std::filesystem::create_directories(tx_dir, ec);

        const auto new_file     = tx_dir / "new_out.wav";
        const auto existing_wav = tx_dir / "existing_good.wav";
        const auto sym_target   = tx_dir / "sym_target.wav";
        const auto sym_link     = tx_dir / "sym_link.wav";
        const auto sym_devfull  = tx_dir / "sym_devfull.wav";

        {
            std::ofstream f(existing_wav, std::ios::binary | std::ios::trunc);
            f << "PREEXISTING_GOOD_AUDIO_DATA";
        }
        {
            std::ofstream f(sym_target, std::ios::binary | std::ios::trunc);
            f << "SYMLINK_TARGET_ORIGINAL";
        }
        std::filesystem::create_symlink(sym_target, sym_link, ec);
        CHECK_MSG(!ec, "create symlink to regular file");
        const bool has_devfull = std::filesystem::exists("/dev/full");
        if (has_devfull) {
            std::filesystem::create_symlink("/dev/full", sym_devfull, ec);
        }

        const pid_t pid = ::fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            std::signal(SIGXFSZ, SIG_IGN);
            struct rlimit rl {};
            rl.rlim_cur = 4096;
            rl.rlim_max = 4096;
            if (::setrlimit(RLIMIT_FSIZE, &rl) != 0) {
                ::_exit(2);
            }
            std::vector<float> big_pcm(8192, 0.25f); // 16,428 bytes > 4096 RLIMIT_FSIZE
            std::string child_err;
            int child_fail = 0;
            if (voxcpm2::write_wav_pcm16_file(new_file.string(), big_pcm, 48000, &child_err)) {
                child_fail |= 1;
            }
            if (voxcpm2::write_wav_pcm16_file(existing_wav.string(), big_pcm, 48000, &child_err)) {
                child_fail |= 2;
            }
            if (voxcpm2::write_wav_pcm16_file(sym_link.string(), big_pcm, 48000, &child_err)) {
                child_fail |= 4;
            }
            if (has_devfull &&
                voxcpm2::write_wav_pcm16_file(sym_devfull.string(), big_pcm, 48000, &child_err)) {
                child_fail |= 8;
            }
            ::_exit(child_fail);
        } else if (pid > 0) {
            int status = 0;
            CHECK(::waitpid(pid, &status, 0) == pid);
            CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

            CHECK_MSG(!std::filesystem::exists(new_file), "failed new WAV must not exist");
            CHECK_MSG(std::filesystem::exists(existing_wav) &&
                      read_text_file(existing_wav) == "PREEXISTING_GOOD_AUDIO_DATA",
                      "mid-write EFBIG must leave preexisting WAV byte-for-byte intact");
            CHECK_MSG(std::filesystem::is_symlink(sym_link),
                      "mid-write EFBIG must not delete symlink");
            CHECK_MSG(std::filesystem::exists(sym_target) &&
                      read_text_file(sym_target) == "SYMLINK_TARGET_ORIGINAL",
                      "mid-write EFBIG must leave symlink target byte-for-byte intact");
            if (has_devfull) {
                CHECK_MSG(std::filesystem::is_symlink(sym_devfull),
                          "ENOSPC on symlink->/dev/full must not delete symlink");
            }
            CHECK_MSG(count_tmp_debris(tx_dir) == 0, "zero temp file debris after failed atomic writes");
        }

        // Normal overwrite of existing regular file and symlink->regular preserves symlink and updates content.
        std::vector<float> good_pcm = { 0.5f, -0.5f, 0.25f, -0.25f };
        std::string err;
        CHECK_MSG(voxcpm2::write_wav_pcm16_file(existing_wav.string(), good_pcm, 48000, &err), err);
        auto parsed_exist = voxcpm2::parse_wav_pcm16_file_f32(existing_wav.string());
        CHECK(parsed_exist.ok() && parsed_exist.pcm.size() == 4u && std::fabs(parsed_exist.pcm[0] - 0.5f) < 1e-3f);

        CHECK_MSG(voxcpm2::write_wav_pcm16_file(sym_link.string(), good_pcm, 24000, &err), err);
        CHECK_MSG(std::filesystem::is_symlink(sym_link), "successful write through symlink preserves symlink");
        auto parsed_sym = voxcpm2::parse_wav_pcm16_file_f32(sym_link.string());
        CHECK(parsed_sym.ok() && parsed_sym.sample_rate == 24000 && parsed_sym.pcm.size() == 4u);
        CHECK(count_tmp_debris(tx_dir) == 0);
    }
#endif
}

// ----------------------------------------------------------------------------
// Suite 2: OmniSessionController concurrency, cancel, transaction & OpenMP
// ----------------------------------------------------------------------------
struct RuntimeTelemetry {
    std::atomic<int> total_created{0};
    std::atomic<int> total_freed{0};
    std::atomic<int> total_destroyed{0};
    std::atomic<int> live_instances{0};
    std::atomic<int> active_calls{0};
    std::atomic<int> max_concurrent_calls{0};
    std::atomic<int> reset_calls{0};
    std::atomic<int> clone_calls{0};
    std::atomic<int> last_ref_sr{0};
    std::atomic<size_t> last_ref_samples{0};

    void record_enter() {
        const int now = active_calls.fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev = max_concurrent_calls.load(std::memory_order_acquire);
        while (now > prev && !max_concurrent_calls.compare_exchange_weak(prev, now)) {
        }
    }
    void record_exit() {
        active_calls.fetch_sub(1, std::memory_order_acq_rel);
    }
};

struct FakeBehavior {
    enum class InitMode { OK, FAIL_FALSE, THROW_STD, THROW_UNKNOWN };
    enum class GenMode {
        OK,
        FAIL_FALSE,
        EMPTY_OUTPUT,
        EMIT_NAN,
        EMIT_POS_INF,
        EMIT_NEG_INF,
        OVERSIZE,
        THROW_STD,
        THROW_UNKNOWN,
    };

    InitMode init_mode        = InitMode::OK;
    GenMode  gen_mode         = GenMode::OK;
    int      num_steps        = 8;
    int      step_sleep_us    = 0;
    int      out_sample_rate  = 48000;
    int      ref_sample_rate  = 16000;
    bool     throw_in_reset   = false;
    bool     throw_in_free    = false;

    std::function<void()> on_init_enter;
    std::function<void(int step)> on_step;
};

struct FakeVoxCPM2Runtime {
    RuntimeTelemetry * stats = nullptr;
    std::shared_ptr<FakeBehavior> behavior;
    std::vector<uint8_t> canary;
    std::atomic<bool> freed{false};
    std::atomic<int> steps_executed{0};
    std::string last_err;

    FakeVoxCPM2Runtime(RuntimeTelemetry * s, std::shared_ptr<FakeBehavior> b)
        : stats(s), behavior(std::move(b)), canary(128, 0x5A) {
        stats->total_created.fetch_add(1, std::memory_order_acq_rel);
        stats->live_instances.fetch_add(1, std::memory_order_acq_rel);
    }

    ~FakeVoxCPM2Runtime() {
        free();
        std::fill(canary.begin(), canary.end(), 0xDE);
        stats->total_destroyed.fetch_add(1, std::memory_order_acq_rel);
        stats->live_instances.fetch_sub(1, std::memory_order_acq_rel);
    }

    void assert_alive() const {
        if (canary.empty() || canary[0] != 0x5A || freed.load(std::memory_order_acquire)) {
            std::fprintf(stderr, "FATAL: FakeVoxCPM2Runtime accessed after free/destroy!\n");
            std::abort();
        }
    }

    bool init(const std::string & /*base_lm*/,
              const std::string & /*acoustic*/,
              int /*n_gpu_layers*/,
              bool /*use_gpu_backend*/) {
        assert_alive();
        stats->record_enter();
        struct ExitGuard {
            RuntimeTelemetry * s;
            ~ExitGuard() { s->record_exit(); }
        } guard{ stats };

        if (behavior->on_init_enter) {
            behavior->on_init_enter();
        }
        switch (behavior->init_mode) {
            case FakeBehavior::InitMode::OK:
                return true;
            case FakeBehavior::InitMode::FAIL_FALSE:
                last_err = "simulated init failure";
                return false;
            case FakeBehavior::InitMode::THROW_STD:
                throw std::runtime_error("simulated init std::runtime_error");
            case FakeBehavior::InitMode::THROW_UNKNOWN:
                throw 42;
        }
        return false;
    }

    bool run_streaming(const VoxCPM2AudioChunkCallback & cb) {
        assert_alive();
        stats->record_enter();
        struct ExitGuard {
            RuntimeTelemetry * s;
            ~ExitGuard() { s->record_exit(); }
        } guard{ stats };

        last_err.clear();
        steps_executed.store(0, std::memory_order_release);

        if (behavior->gen_mode == FakeBehavior::GenMode::FAIL_FALSE) {
            last_err = "simulated decode error";
            return false;
        }
        if (behavior->gen_mode == FakeBehavior::GenMode::EMPTY_OUTPUT) {
            return true;
        }
        if (behavior->gen_mode == FakeBehavior::GenMode::THROW_STD) {
            throw std::runtime_error("simulated decode std::runtime_error");
        }
        if (behavior->gen_mode == FakeBehavior::GenMode::THROW_UNKNOWN) {
            throw 99;
        }

        for (int step = 0; step < behavior->num_steps; ++step) {
            steps_executed.fetch_add(1, std::memory_order_acq_rel);
            if (behavior->on_step) {
                behavior->on_step(step);
            }
            if (behavior->step_sleep_us > 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(behavior->step_sleep_us));
            }

            std::vector<float> chunk(16, 0.25f * static_cast<float>((step % 3) - 1));
            if (step == 0) {
                chunk[0] = 0.5f;
            }
            if (behavior->gen_mode == FakeBehavior::GenMode::EMIT_NAN && step == 1) {
                chunk[3] = std::numeric_limits<float>::quiet_NaN();
            } else if (behavior->gen_mode == FakeBehavior::GenMode::EMIT_POS_INF && step == 1) {
                chunk[3] = std::numeric_limits<float>::infinity();
            } else if (behavior->gen_mode == FakeBehavior::GenMode::EMIT_NEG_INF && step == 1) {
                chunk[3] = -std::numeric_limits<float>::infinity();
            } else if (behavior->gen_mode == FakeBehavior::GenMode::OVERSIZE) {
                chunk.assign(512, 0.1f);
            }

            const bool is_final = (step + 1 == behavior->num_steps);
            if (cb && !cb(chunk, is_final)) {
                // Mirrors VoxCPM2Runtime: callback returning false stops cleanly and returns true.
                return true;
            }
        }
        return true;
    }

    bool generate_streaming(const std::string & /*text*/,
                            const VoxCPM2AudioChunkCallback & cb,
                            const VoxCPM2GenerateParams & /*params*/) {
        return run_streaming(cb);
    }

    bool generate_with_clone_streaming(const std::string & /*text*/,
                                       const std::vector<float> & reference_wav,
                                       const VoxCPM2AudioChunkCallback & cb,
                                       const VoxCPM2GenerateParams & params) {
        stats->clone_calls.fetch_add(1, std::memory_order_acq_rel);
        stats->last_ref_sr.store(params.reference_sample_rate, std::memory_order_release);
        stats->last_ref_samples.store(reference_wav.size(), std::memory_order_release);
        return run_streaming(cb);
    }

    int sample_rate() const {
        assert_alive();
        return behavior->out_sample_rate;
    }

    int reference_sample_rate() const {
        assert_alive();
        return behavior->ref_sample_rate;
    }

    void reset_state() {
        assert_alive();
        stats->reset_calls.fetch_add(1, std::memory_order_acq_rel);
        if (behavior->throw_in_reset) {
            throw std::runtime_error("simulated reset_state failure");
        }
    }

    void free() {
        bool expected = false;
        if (freed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            stats->total_freed.fetch_add(1, std::memory_order_acq_rel);
            if (behavior->throw_in_free) {
                throw std::runtime_error("simulated free failure");
            }
        }
    }

    const std::string & last_error() const {
        return last_err;
    }
};

// Mock OpenMP blocktime state tracking concurrent writer safety & transition log.
struct MockOmpState {
    static std::atomic<int> blocktime_ms;
    static std::atomic<int> active_writers;
    static std::atomic<int> max_concurrent_writers;
    static std::mutex log_mu;
    static std::vector<int> set_log;

    static void reset(int initial_ms = 0) {
        blocktime_ms.store(initial_ms, std::memory_order_release);
        active_writers.store(0, std::memory_order_release);
        max_concurrent_writers.store(0, std::memory_order_release);
        std::lock_guard<std::mutex> lk(log_mu);
        set_log.clear();
    }

    static void set_bt(int ms) {
        const int now = active_writers.fetch_add(1, std::memory_order_acq_rel) + 1;
        int prev = max_concurrent_writers.load(std::memory_order_acquire);
        while (now > prev && !max_concurrent_writers.compare_exchange_weak(prev, now)) {
        }
        blocktime_ms.store(ms, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(log_mu);
            set_log.push_back(ms);
        }
        active_writers.fetch_sub(1, std::memory_order_acq_rel);
    }

    static int get_bt() {
        return blocktime_ms.load(std::memory_order_acquire);
    }

    static std::vector<int> snapshot_log() {
        std::lock_guard<std::mutex> lk(log_mu);
        return set_log;
    }
};

std::atomic<int> MockOmpState::blocktime_ms{0};
std::atomic<int> MockOmpState::active_writers{0};
std::atomic<int> MockOmpState::max_concurrent_writers{0};
std::mutex MockOmpState::log_mu;
std::vector<int> MockOmpState::set_log;

void test_session_transactions_errors_and_openmp() {
    ScopedTempDir tmp("session");
    RuntimeTelemetry stats;
    auto beh = std::make_shared<FakeBehavior>();

    std::atomic<int> kmp_init_calls{0};
    std::string mock_kmp_prop;
    std::string mock_wait_policy;

    mobiinfer::OmniOpenmpHooks hooks;
    hooks.set_blocktime           = &MockOmpState::set_bt;
    hooks.get_blocktime           = &MockOmpState::get_bt;
    hooks.read_kmp_blocktime_prop = [&]() { return mock_kmp_prop; };
    hooks.env_get                 = [&](const char * name) -> const char * {
        if (name && std::strcmp(name, "OMP_WAIT_POLICY") == 0 && !mock_wait_policy.empty()) {
            return mock_wait_policy.c_str();
        }
        return nullptr;
    };
    hooks.ensure_process_kmp_init = [&]() {
        // Mirrors production std::call_once semantics: record every call from init.
        kmp_init_calls.fetch_add(1, std::memory_order_acq_rel);
    };

    MockOmpState::reset(0);
    {
        mobiinfer::OmniSessionController<FakeVoxCPM2Runtime> ctrl(
            [&]() { return std::make_unique<FakeVoxCPM2Runtime>(&stats, beh); },
            hooks,
            /*max_wav_bytes=*/4096u);

        // 1. Pre-init checks: generate fails cleanly without touching OpenMP.
        CHECK(!ctrl.has_runtime());
        mobiinfer::OmniGenerateRequest req;
        req.text = "hello";
        req.output_path = (tmp.dir / "out_uninit.wav").string();
        auto r_uninit = ctrl.generate(req);
        CHECK(!r_uninit.ok && !r_uninit.cancelled && !r_uninit.error.empty());
        CHECK(!std::filesystem::exists(req.output_path));
        CHECK(MockOmpState::snapshot_log().empty());

        // 2. Empty path rejected before constructing runtime.
        std::string err;
        CHECK(!ctrl.init("", "ac.gguf", &err));
        CHECK(!ctrl.init("lm.gguf", "", &err));
        CHECK(stats.total_created.load() == 0);

        // 3. Init failures (false, std::runtime_error, unknown exception):
        //    never publish runtime, release candidate once, cleanly retryable!
        for (auto mode : { FakeBehavior::InitMode::FAIL_FALSE,
                           FakeBehavior::InitMode::THROW_STD,
                           FakeBehavior::InitMode::THROW_UNKNOWN }) {
            beh->init_mode = mode;
            err.clear();
            CHECK(!ctrl.init("lm.gguf", "ac.gguf", &err));
            CHECK(!err.empty());
            CHECK(!ctrl.has_runtime());
            CHECK(stats.live_instances.load() == 0);
        }

        // 4. Retry valid init succeeds cleanly.
        beh->init_mode = FakeBehavior::InitMode::OK;
        CHECK_MSG(ctrl.init("lm.gguf", "ac.gguf", &err), err);
        CHECK(ctrl.has_runtime());
        CHECK(stats.live_instances.load() == 1);

        // 5. Stray request_cancel() while idle does NOT poison next generate()!
        ctrl.request_cancel();
        req.output_path = (tmp.dir / "out_ok.wav").string();
        auto r_ok = ctrl.generate(req);
        CHECK_MSG(r_ok.ok && !r_ok.cancelled, r_ok.error);
        CHECK(r_ok.sample_rate == 48000 && r_ok.num_samples == static_cast<size_t>(beh->num_steps * 16));
        auto parsed_out = voxcpm2::parse_wav_pcm16_file_f32(req.output_path);
        CHECK_MSG(parsed_out.ok(), parsed_out.error);
        CHECK(parsed_out.sample_rate == 48000 && parsed_out.pcm.size() == r_ok.num_samples);
        CHECK(std::fabs(parsed_out.pcm[0] - 0.5f) < 1e-3f);

        // OpenMP raised to 20ms during synthesis and restored to 0ms before return!
        auto omp_log = MockOmpState::snapshot_log();
        CHECK(omp_log.size() == 2u &&
              omp_log[0] == mobiinfer::kAndroidTtsActiveKmpBlocktimeMs &&
              omp_log[1] == 0);
        CHECK(MockOmpState::get_bt() == 0);

        // 6. Voice clone with valid stereo 24 kHz JUNK WAV propagates sample_rate=24000.
        {
            auto stereo = build_raw_wav(1, 2, 24000, 16, {16384, 0, -16384, 16384}, /*add_odd_junk=*/true);
            const auto ref_p = tmp.dir / "ref_stereo.wav";
            write_bytes_file(ref_p, stereo);
            mobiinfer::OmniGenerateRequest clone_req = req;
            clone_req.ref_wav_path = ref_p.string();
            clone_req.output_path = (tmp.dir / "out_clone.wav").string();
            auto r_clone = ctrl.generate(clone_req);
            CHECK_MSG(r_clone.ok, r_clone.error);
            CHECK(stats.clone_calls.load() == 1);
            CHECK(stats.last_ref_sr.load() == 24000);
            CHECK(stats.last_ref_samples.load() == 2u);
        }

        // 7. Malformed clone WAV (bitsPerSample=4) & invalid params fail pre-validation
        //    without touching runtime or OpenMP!
        {
            MockOmpState::reset(0);
            auto bad_wav = build_raw_wav(1, 1, 16000, 16, {1000, -1000});
            bad_wav[34] = 4; bad_wav[35] = 0; // bitsPerSample=4
            const auto bad_p = tmp.dir / "ref_bps4.wav";
            write_bytes_file(bad_p, bad_wav);

            mobiinfer::OmniGenerateRequest bad_req = req;
            bad_req.ref_wav_path = bad_p.string();
            bad_req.output_path = (tmp.dir / "out_should_not_exist.wav").string();
            CHECK(!ctrl.generate(bad_req).ok);
            CHECK(!std::filesystem::exists(bad_req.output_path));
            CHECK(stats.clone_calls.load() == 1); // runtime never invoked!
            CHECK(MockOmpState::snapshot_log().empty());

            // Bad params: NaN cfg, negative cfg, bad timesteps, empty text, empty output.
            for (auto mutate : std::vector<std::function<void(mobiinfer::OmniGenerateRequest &)>>{
                     [](auto & q) { q.cfg_value = std::numeric_limits<float>::quiet_NaN(); },
                     [](auto & q) { q.cfg_value = -1.0f; },
                     [](auto & q) { q.inference_timesteps = 0; },
                     [](auto & q) { q.inference_timesteps = VOXCPM2_MAX_INFERENCE_TIMESTEPS + 1; },
                     [](auto & q) { q.max_steps = 0; },
                     [](auto & q) { q.text.clear(); },
                     [](auto & q) { q.output_path.clear(); },
                 }) {
                mobiinfer::OmniGenerateRequest q = req;
                q.output_path = (tmp.dir / "out_bad_param.wav").string();
                mutate(q);
                CHECK(!ctrl.generate(q).ok);
            }
            CHECK(MockOmpState::snapshot_log().empty());
        }

        // 8. Generation errors (false, empty, NaN, ±Inf, oversize, std::exception, unknown throw):
        //    must return ok=false, restore OpenMP 0ms, call reset_state(), and NOT write output!
        for (auto gmode : { FakeBehavior::GenMode::FAIL_FALSE,
                            FakeBehavior::GenMode::EMPTY_OUTPUT,
                            FakeBehavior::GenMode::EMIT_NAN,
                            FakeBehavior::GenMode::EMIT_POS_INF,
                            FakeBehavior::GenMode::EMIT_NEG_INF,
                            FakeBehavior::GenMode::OVERSIZE,
                            FakeBehavior::GenMode::THROW_STD,
                            FakeBehavior::GenMode::THROW_UNKNOWN }) {
            MockOmpState::reset(0);
            beh->gen_mode = gmode;
            const int resets_before = stats.reset_calls.load();
            mobiinfer::OmniGenerateRequest q = req;
            q.output_path = (tmp.dir / ("out_err_" + std::to_string(static_cast<int>(gmode)) + ".wav")).string();
            auto r = ctrl.generate(q);
            CHECK_MSG(!r.ok && !r.error.empty(), "expected failure for gen_mode");
            CHECK(!std::filesystem::exists(q.output_path));
            CHECK(MockOmpState::get_bt() == 0);
            CHECK(stats.reset_calls.load() == resets_before + 1);
        }

        // 9. Recovery after errors + OpenMP override/PASSIVE/null-hook matrix!
        beh->gen_mode = FakeBehavior::GenMode::OK;
        {
            // Explicit property override disables spin.
            MockOmpState::reset(0);
            mock_kmp_prop = "0";
            req.output_path = (tmp.dir / "out_override.wav").string();
            CHECK(ctrl.generate(req).ok);
            CHECK(MockOmpState::snapshot_log().empty());
            mock_kmp_prop.clear();

            // OMP_WAIT_POLICY=PASSIVE disables spin.
            MockOmpState::reset(0);
            mock_wait_policy = "PASSIVE";
            req.output_path = (tmp.dir / "out_passive.wav").string();
            CHECK(ctrl.generate(req).ok);
            CHECK(MockOmpState::snapshot_log().empty());
            mock_wait_policy.clear();
        }

        // 10. Failed re-init retires previous runtime explicitly (no stale model left live),
        //     and subsequent valid init recovers cleanly.
        beh->init_mode = FakeBehavior::InitMode::FAIL_FALSE;
        CHECK(!ctrl.init("bad_lm.gguf", "bad_ac.gguf", &err));
        CHECK(!ctrl.has_runtime());
        CHECK(stats.live_instances.load() == 0);
        CHECK(!ctrl.generate(req).ok);

        beh->init_mode = FakeBehavior::InitMode::OK;
        CHECK(ctrl.init("lm2.gguf", "ac2.gguf", &err));
        CHECK(ctrl.has_runtime());
        CHECK(ctrl.generate(req).ok);
    }
    // Controller destructor frees runtime cleanly.
    CHECK(stats.live_instances.load() == 0);
    CHECK(stats.total_freed.load() == stats.total_created.load());
    CHECK(stats.total_destroyed.load() == stats.total_created.load());

    // 11. Unsupported / fallback OpenMP hook combinations:
    //     (a) null set_blocktime (e.g. x86_64 without libomp)
    //     (b) non-null set_blocktime + null get_blocktime fallback
    {
        RuntimeTelemetry s2;
        auto b2 = std::make_shared<FakeBehavior>();
        mobiinfer::OmniOpenmpHooks null_hooks;
        mobiinfer::OmniSessionController<FakeVoxCPM2Runtime> c_null(
            [&]() { return std::make_unique<FakeVoxCPM2Runtime>(&s2, b2); },
            null_hooks);
        CHECK(c_null.init("lm.gguf", "ac.gguf"));
        mobiinfer::OmniGenerateRequest q;
        q.text = "hi";
        q.output_path = (tmp.dir / "out_null_omp.wav").string();
        CHECK(c_null.generate(q).ok);

        MockOmpState::reset(0);
        mobiinfer::OmniOpenmpHooks fallback_hooks;
        fallback_hooks.set_blocktime = &MockOmpState::set_bt;
        fallback_hooks.get_blocktime = nullptr; // fallback without getter
        fallback_hooks.env_get       = [](const char *) -> const char * { return nullptr; };
        mobiinfer::OmniSessionController<FakeVoxCPM2Runtime> c_fb(
            [&]() { return std::make_unique<FakeVoxCPM2Runtime>(&s2, b2); },
            fallback_hooks);
        CHECK(c_fb.init("lm.gguf", "ac.gguf"));
        q.output_path = (tmp.dir / "out_fb_omp.wav").string();
        CHECK(c_fb.generate(q).ok);
        auto lg = MockOmpState::snapshot_log();
        CHECK(lg.size() == 2u && lg[0] == mobiinfer::kAndroidTtsActiveKmpBlocktimeMs && lg[1] == 0);
    }

    // 12. Extra error-chain & boundary regressions:
    //     - ensure_process_kmp_init throwing std::exception / unknown int
    //     - null factory returning nullptr
    //     - runtime->reset_state() and runtime->free() throwing (no std::terminate)
    //     - runtime returning invalid sample_rate() (0, -48000, 999, 384001)
    //     - voxcpm2_resampled_sample_count rejection (1000Hz -> 384000Hz overflow)
    //     - pre-existing non-zero OpenMP blocktime (50ms) preserved untouched
    {
        RuntimeTelemetry s3;
        auto b3 = std::make_shared<FakeBehavior>();

        // (a) ensure_process_kmp_init throwing std::runtime_error and unknown int
        for (int kind = 0; kind < 2; ++kind) {
            mobiinfer::OmniOpenmpHooks bad_kmp_hooks;
            bad_kmp_hooks.ensure_process_kmp_init = [kind]() {
                if (kind == 0) throw std::runtime_error("kmp init boom");
                throw 777;
            };
            mobiinfer::OmniSessionController<FakeVoxCPM2Runtime> c_kmp(
                [&]() { return std::make_unique<FakeVoxCPM2Runtime>(&s3, b3); },
                bad_kmp_hooks);
            std::string err;
            CHECK(!c_kmp.init("lm.gguf", "ac.gguf", &err));
            CHECK(!err.empty() && !c_kmp.has_runtime());
        }

        // (b) null factory returning nullptr
        {
            mobiinfer::OmniSessionController<FakeVoxCPM2Runtime> c_null_rt(
                []() -> std::unique_ptr<FakeVoxCPM2Runtime> { return nullptr; });
            std::string err;
            CHECK(!c_null_rt.init("lm.gguf", "ac.gguf", &err));
            CHECK(!err.empty() && !c_null_rt.has_runtime());
        }

        // (c) invalid output sample_rate, resampled count overflow, pre-existing 50ms blocktime,
        //     and throwing reset_state() / free()
        {
            MockOmpState::reset(50);
            mobiinfer::OmniOpenmpHooks pre_hooks;
            pre_hooks.set_blocktime = &MockOmpState::set_bt;
            pre_hooks.get_blocktime = &MockOmpState::get_bt;
            pre_hooks.env_get       = [](const char *) -> const char * { return nullptr; };

            mobiinfer::OmniSessionController<FakeVoxCPM2Runtime> c_edge(
                [&]() { return std::make_unique<FakeVoxCPM2Runtime>(&s3, b3); },
                pre_hooks);
            CHECK(c_edge.init("lm.gguf", "ac.gguf"));

            // Pre-existing 50ms blocktime must not be overwritten.
            mobiinfer::OmniGenerateRequest q;
            q.text = "keep 50ms";
            q.output_path = (tmp.dir / "out_keep50.wav").string();
            CHECK(c_edge.generate(q).ok);
            CHECK(MockOmpState::snapshot_log().empty() && MockOmpState::get_bt() == 50);

            // Invalid sample_rate() from runtime must fail cleanly without writing WAV.
            for (int bad_sr : { 0, -48000, 999, 384001 }) {
                b3->out_sample_rate = bad_sr;
                q.output_path = (tmp.dir / ("out_badsr_" + std::to_string(bad_sr) + ".wav")).string();
                auto r = c_edge.generate(q);
                CHECK(!r.ok && !r.error.empty());
                CHECK(!std::filesystem::exists(q.output_path));
            }
            b3->out_sample_rate = 48000;

            // Resampled sample count overflow rejection (1000 Hz * 100s = 100,000 samples -> 384,000 Hz = 38.4M > 16M cap).
            {
                std::vector<int16_t> samples_100k(100'000, 1000);
                auto raw_1khz = build_raw_wav(1, 1, 1000, 16, samples_100k);
                const auto p_1khz = tmp.dir / "ref_1khz_100s.wav";
                write_bytes_file(p_1khz, raw_1khz);

                b3->ref_sample_rate = 384000;
                const int clones_before = s3.clone_calls.load();
                mobiinfer::OmniGenerateRequest cq = q;
                cq.ref_wav_path = p_1khz.string();
                cq.output_path  = (tmp.dir / "out_resample_reject.wav").string();
                auto cr = c_edge.generate(cq);
                CHECK(!cr.ok && !cr.error.empty());
                CHECK(s3.clone_calls.load() == clones_before);
                CHECK(!std::filesystem::exists(cq.output_path));
                b3->ref_sample_rate = 16000;
            }

            // Throwing reset_state() during error cleanup and throwing free() during teardown must not std::terminate.
            b3->gen_mode = FakeBehavior::GenMode::FAIL_FALSE;
            b3->throw_in_reset = true;
            q.output_path = (tmp.dir / "out_throw_reset.wav").string();
            CHECK(!c_edge.generate(q).ok);
            b3->throw_in_reset = false;

            b3->throw_in_free = true;
            c_edge.free_runtime();
            CHECK(!c_edge.has_runtime());
            b3->throw_in_free = false;
        }
        CHECK(s3.live_instances.load() == 0);
        CHECK(s3.total_freed.load() == s3.total_created.load());
        CHECK(s3.total_destroyed.load() == s3.total_created.load());
    }
}

void test_streaming_cancel_and_supersede_races() {
    ScopedTempDir tmp("cancel");
    RuntimeTelemetry stats;
    auto beh = std::make_shared<FakeBehavior>();
    beh->num_steps = 100;
    beh->step_sleep_us = 2000;

    std::mutex step_mu;
    std::condition_variable step_cv;
    bool entered_step0 = false;
    std::atomic<int> steps_seen{0};

    beh->on_step = [&](int step) {
        steps_seen.fetch_add(1, std::memory_order_acq_rel);
        if (step == 0) {
            std::lock_guard<std::mutex> lk(step_mu);
            entered_step0 = true;
            step_cv.notify_all();
        }
    };

    mobiinfer::OmniSessionController<FakeVoxCPM2Runtime> ctrl(
        [&]() { return std::make_unique<FakeVoxCPM2Runtime>(&stats, beh); });
    CHECK(ctrl.init("lm.gguf", "ac.gguf"));

    // 1. Mid-stream request_cancel() stops synthesis promptly (< 20 of 100 steps),
    //    writes NO partial WAV, and allows subsequent generation to succeed!
    {
        entered_step0 = false;
        steps_seen.store(0);
        const auto cancel_out = tmp.dir / "cancelled.wav";
        mobiinfer::OmniGenerateOutcome res;
        std::thread gen_th([&]() {
            mobiinfer::OmniGenerateRequest q;
            q.text = "long sentence";
            q.output_path = cancel_out.string();
            res = ctrl.generate(q);
        });

        {
            std::unique_lock<std::mutex> lk(step_mu);
            CHECK(step_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return entered_step0; }));
        }
        ctrl.request_cancel();
        gen_th.join();

        CHECK(!res.ok && res.cancelled);
        CHECK(!std::filesystem::exists(cancel_out));
        CHECK_MSG(steps_seen.load() < 20, "cancel should stop streaming promptly, ran steps=" + std::to_string(steps_seen.load()));
        CHECK(ctrl.has_runtime());

        // Subsequent generate on the same runtime must succeed!
        beh->num_steps = 4;
        beh->step_sleep_us = 0;
        beh->on_step = nullptr;
        mobiinfer::OmniGenerateRequest q2;
        q2.text = "after cancel";
        q2.output_path = (tmp.dir / "after_cancel.wav").string();
        auto r2 = ctrl.generate(q2);
        CHECK_MSG(r2.ok && !r2.cancelled, r2.error);
        CHECK(std::filesystem::exists(q2.output_path));
    }

    // 2. Mid-stream free_runtime() cancels active generation, waits for clean exit,
    //    destroys runtime synchronously, and writes NO partial WAV.
    {
        beh->num_steps = 100;
        beh->step_sleep_us = 2000;
        entered_step0 = false;
        steps_seen.store(0);
        beh->on_step = [&](int step) {
            steps_seen.fetch_add(1, std::memory_order_acq_rel);
            if (step == 0) {
                std::lock_guard<std::mutex> lk(step_mu);
                entered_step0 = true;
                step_cv.notify_all();
            }
        };

        const auto free_out = tmp.dir / "freed_mid_stream.wav";
        mobiinfer::OmniGenerateOutcome res;
        std::thread gen_th([&]() {
            mobiinfer::OmniGenerateRequest q;
            q.text = "free during generation";
            q.output_path = free_out.string();
            res = ctrl.generate(q);
        });

        {
            std::unique_lock<std::mutex> lk(step_mu);
            CHECK(step_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return entered_step0; }));
        }
        ctrl.free_runtime();
        CHECK(!ctrl.has_runtime());
        CHECK(stats.live_instances.load() == 0);
        gen_th.join();

        CHECK(!res.ok && res.cancelled);
        CHECK(!std::filesystem::exists(free_out));
        CHECK(steps_seen.load() < 20);
    }

    // 3. init() superseded mid-load by free_runtime() must NEVER publish a zombie runtime!
    {
        std::mutex init_mu;
        std::condition_variable init_cv;
        bool in_init = false;
        bool release_init = false;

        beh->on_step = nullptr;
        beh->on_init_enter = [&]() {
            std::unique_lock<std::mutex> lk(init_mu);
            in_init = true;
            init_cv.notify_all();
            init_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return release_init; });
        };

        bool init_res = true;
        std::thread init_th([&]() {
            init_res = ctrl.init("slow_lm.gguf", "slow_ac.gguf");
        });

        {
            std::unique_lock<std::mutex> lk(init_mu);
            CHECK(init_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return in_init; }));
        }

        std::thread free_th([&]() {
            ctrl.free_runtime();
        });

        // Give free_th a moment to bump epoch_ while init_th still holds exec_mu_.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        {
            std::lock_guard<std::mutex> lk(init_mu);
            release_init = true;
            init_cv.notify_all();
        }

        init_th.join();
        free_th.join();

        CHECK(!init_res);
        CHECK(!ctrl.has_runtime());
        CHECK(stats.live_instances.load() == 0);
        beh->on_init_enter = nullptr;
    }

    // 4. Queued generate#2 cancelled alongside in-flight generate#1, while generate#3
    //    entered AFTER request_cancel() succeeds cleanly on the same runtime!
    {
        beh->num_steps = 100;
        beh->step_sleep_us = 2000;
        beh->on_init_enter = nullptr;
        CHECK(ctrl.init("lm_q.gguf", "ac_q.gguf"));

        entered_step0 = false;
        steps_seen.store(0);
        beh->on_step = [&](int step) {
            steps_seen.fetch_add(1, std::memory_order_acq_rel);
            if (step == 0) {
                std::lock_guard<std::mutex> lk(step_mu);
                entered_step0 = true;
                step_cv.notify_all();
            }
        };

        mobiinfer::OmniGenerateOutcome r1, r2;
        const auto out1 = tmp.dir / "queued_1.wav";
        const auto out2 = tmp.dir / "queued_2.wav";
        std::thread th1([&]() {
            mobiinfer::OmniGenerateRequest q;
            q.text = "first";
            q.output_path = out1.string();
            r1 = ctrl.generate(q);
        });

        {
            std::unique_lock<std::mutex> lk(step_mu);
            CHECK(step_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return entered_step0; }));
        }

        // Start second generate while first holds exec_mu_.
        std::thread th2([&]() {
            mobiinfer::OmniGenerateRequest q;
            q.text = "second";
            q.output_path = out2.string();
            r2 = ctrl.generate(q);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(15));

        // Cancel both in-flight #1 and queued #2.
        ctrl.request_cancel();
        th1.join();
        th2.join();

        CHECK(!r1.ok && r1.cancelled);
        CHECK(!r2.ok && r2.cancelled);
        CHECK(!std::filesystem::exists(out1));
        CHECK(!std::filesystem::exists(out2));

        // #3 entered AFTER request_cancel() must run and succeed cleanly.
        beh->num_steps = 4;
        beh->step_sleep_us = 0;
        beh->on_step = nullptr;
        mobiinfer::OmniGenerateRequest q3;
        q3.text = "third";
        q3.output_path = (tmp.dir / "queued_3.wav").string();
        auto r3 = ctrl.generate(q3);
        CHECK_MSG(r3.ok && !r3.cancelled, r3.error);
        CHECK(std::filesystem::exists(q3.output_path));
    }

    // 5. Re-init() mid-stream cancels active generate(), retires old runtime, and publishes new runtime!
    {
        beh->num_steps = 100;
        beh->step_sleep_us = 2000;
        entered_step0 = false;
        steps_seen.store(0);
        beh->on_step = [&](int step) {
            steps_seen.fetch_add(1, std::memory_order_acq_rel);
            if (step == 0) {
                std::lock_guard<std::mutex> lk(step_mu);
                entered_step0 = true;
                step_cv.notify_all();
            }
        };

        const uint64_t epoch_before = ctrl.current_epoch();
        const auto out_reinit = tmp.dir / "reinit_cancelled.wav";
        mobiinfer::OmniGenerateOutcome r_old;
        std::thread th_gen([&]() {
            mobiinfer::OmniGenerateRequest q;
            q.text = "interrupted by reinit";
            q.output_path = out_reinit.string();
            r_old = ctrl.generate(q);
        });

        {
            std::unique_lock<std::mutex> lk(step_mu);
            CHECK(step_cv.wait_for(lk, std::chrono::seconds(5), [&]() { return entered_step0; }));
        }

        CHECK(ctrl.init("lm_new.gguf", "ac_new.gguf"));
        th_gen.join();

        CHECK(!r_old.ok && r_old.cancelled);
        CHECK(!std::filesystem::exists(out_reinit));
        CHECK(steps_seen.load() < 20);
        CHECK(ctrl.has_runtime());
        CHECK(ctrl.current_epoch() > epoch_before);
        CHECK(stats.live_instances.load() == 1);

        beh->num_steps = 4;
        beh->step_sleep_us = 0;
        beh->on_step = nullptr;
        mobiinfer::OmniGenerateRequest q_new;
        q_new.text = "on new runtime";
        q_new.output_path = (tmp.dir / "after_reinit.wav").string();
        CHECK(ctrl.generate(q_new).ok);
        ctrl.free_runtime();
        CHECK(stats.live_instances.load() == 0);
    }
}

void test_multithreaded_uaf_and_openmp_stress() {
    ScopedTempDir tmp("stress");
    RuntimeTelemetry stats;
    auto beh = std::make_shared<FakeBehavior>();
    beh->num_steps = 6;
    beh->step_sleep_us = 200;

    // Prepare a valid reference WAV for clone stress threads.
    const auto ref_path = tmp.dir / "ref_stress.wav";
    write_bytes_file(ref_path, build_raw_wav(1, 1, 16000, 16, {1000, -1000, 2000, -2000}));

    MockOmpState::reset(0);
    mobiinfer::OmniOpenmpHooks hooks;
    hooks.set_blocktime = &MockOmpState::set_bt;
    hooks.get_blocktime = &MockOmpState::get_bt;
    hooks.env_get       = [](const char *) -> const char * { return nullptr; };

    {
        mobiinfer::OmniSessionController<FakeVoxCPM2Runtime> ctrl(
            [&]() { return std::make_unique<FakeVoxCPM2Runtime>(&stats, beh); },
            hooks);

        std::atomic<bool> stop{false};
        std::atomic<int> gen_successes{0};
        std::vector<std::thread> threads;

        // 2 lifecycle threads hammering init() and free_runtime().
        for (int i = 0; i < 2; ++i) {
            threads.emplace_back([&, i]() {
                for (int iter = 0; iter < 40; ++iter) {
                    if ((iter + i) % 3 == 0) {
                        ctrl.free_runtime();
                    } else {
                        ctrl.init("lm.gguf", "ac.gguf");
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(300));
                }
            });
        }

        // 4 generation threads (2 standard + 2 clone) racing against init/free/cancel.
        for (int t = 0; t < 4; ++t) {
            threads.emplace_back([&, t]() {
                int iter = 0;
                while (!stop.load(std::memory_order_acquire) && iter < 80) {
                    mobiinfer::OmniGenerateRequest q;
                    q.text = "stress " + std::to_string(t);
                    q.output_path = (tmp.dir / ("stress_" + std::to_string(t) + "_" + std::to_string(iter) + ".wav")).string();
                    if ((t % 2) == 1) {
                        q.ref_wav_path = ref_path.string();
                    }
                    auto r = ctrl.generate(q);
                    if (r.ok) {
                        gen_successes.fetch_add(1, std::memory_order_relaxed);
                    }
                    ++iter;
                }
            });
        }

        // 2 cancel threads hammering request_cancel().
        for (int c = 0; c < 2; ++c) {
            threads.emplace_back([&]() {
                while (!stop.load(std::memory_order_acquire)) {
                    ctrl.request_cancel();
                    std::this_thread::sleep_for(std::chrono::microseconds(250));
                }
            });
        }

        // Wait for lifecycle threads, then stop generators/cancellers.
        threads[0].join();
        threads[1].join();
        stop.store(true, std::memory_order_release);
        for (size_t i = 2; i < threads.size(); ++i) {
            threads[i].join();
        }

        ctrl.free_runtime();
        CHECK(!ctrl.has_runtime());
        CHECK(stats.max_concurrent_calls.load() <= 1);
        CHECK(MockOmpState::max_concurrent_writers.load() <= 1);
        CHECK(MockOmpState::get_bt() == 0);
    }

    CHECK(stats.live_instances.load() == 0);
    CHECK(stats.total_created.load() > 0);
    CHECK(stats.total_freed.load() == stats.total_created.load());
    CHECK(stats.total_destroyed.load() == stats.total_created.load());
}

// ----------------------------------------------------------------------------
// Suite 3: AudioVAEModel non-abort error propagation (voxcpm2_audiovae.cpp)
// ----------------------------------------------------------------------------
ggml_tensor * make_weight_tensor(ggml_context * ctx,
                                 int64_t ne0,
                                 int64_t ne1 = 1,
                                 int64_t ne2 = 1,
                                 ggml_type type = GGML_TYPE_F32) {
    if (ne2 > 1) return ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2);
    if (ne1 > 1) return ggml_new_tensor_2d(ctx, type, ne0, ne1);
    return ggml_new_tensor_1d(ctx, type, ne0);
}

void populate_tiny_audiovae(ggml_context * ctx,
                            const std::string & cond_type,
                            VoxCPM2AudioVAEConfig & cfg,
                            VoxCPM2AudioVAEWeights & w,
                            int n_dec_blocks = 1,
                            bool with_sr_out_layer = false) {
    cfg = {};
    cfg.encoder_dim   = 4;
    cfg.latent_dim    = 4;
    cfg.decoder_dim   = 4;
    cfg.encoder_rates = { 2 };
    cfg.decoder_rates.assign(static_cast<size_t>(n_dec_blocks), 2);
    cfg.cond_type     = cond_type;

    w = {};
    w.encoder_block_0_weight    = make_weight_tensor(ctx, 7, 1, 4);
    w.encoder_fc_mu_weight      = make_weight_tensor(ctx, 3, 4, 4);
    w.encoder_blocks.resize(1);
    auto fill_res = [&](VoxCPM2AudioVAEResidualUnitWeights & r) {
        r.snake1_alpha = make_weight_tensor(ctx, 4);
        r.conv1_weight = make_weight_tensor(ctx, 7, 1, 4, GGML_TYPE_F16); // ggml_conv_1d_dw uses F16 kernel
        r.snake2_alpha = make_weight_tensor(ctx, 4);
        r.conv2_weight = make_weight_tensor(ctx, 1, 4, 4);
    };
    {
        auto & eb = w.encoder_blocks[0];
        fill_res(eb.res0);
        fill_res(eb.res1);
        fill_res(eb.res2);
        eb.snake_alpha = make_weight_tensor(ctx, 4);
        eb.conv_weight = make_weight_tensor(ctx, 4, 4, 4);
    }

    w.decoder_model_0_weight    = make_weight_tensor(ctx, 7, 1, 4, GGML_TYPE_F16); // ggml_conv_1d_dw uses F16 kernel
    w.decoder_model_1_weight    = make_weight_tensor(ctx, 1, 4, 4);
    w.decoder_final_snake_alpha = make_weight_tensor(ctx, 4);
    w.decoder_final_conv_weight = make_weight_tensor(ctx, 7, 4, 1);

    w.decoder_blocks.resize(static_cast<size_t>(n_dec_blocks));
    for (int b = 0; b < n_dec_blocks; ++b) {
        auto & db = w.decoder_blocks[static_cast<size_t>(b)];
        if (cond_type == "add") {
            db.sr_cond.cond_embed = make_weight_tensor(ctx, 4, 4);
        } else {
            db.sr_cond.scale_embed = make_weight_tensor(ctx, 4, 4);
            db.sr_cond.bias_embed  = make_weight_tensor(ctx, 4, 4);
        }
        if (with_sr_out_layer) {
            db.sr_cond.out_snake_alpha = make_weight_tensor(ctx, 4);
            db.sr_cond.out_weight      = make_weight_tensor(ctx, 1, 4, 4);
            db.sr_cond.out_bias        = make_weight_tensor(ctx, 4);
        }
        db.snake_alpha = make_weight_tensor(ctx, 4);
        db.conv_weight = make_weight_tensor(ctx, 4, 4, 4);
        fill_res(db.res0);
        fill_res(db.res1);
        fill_res(db.res2);
    }
}

void test_audiovae_non_abort_error_propagation() {
    ggml_init_params p{ 64ull * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(p);
    CHECK(ctx != nullptr);
    if (!ctx) {
        return;
    }

    // 0. Uninitialized (default-constructed) AudioVAEModel must return nullptr cleanly
    //    on decode() and encode() (never SIGSEGV / GGML_ASSERT SIGABRT!).
    {
        AudioVAEModel uninit_vae;
        ggml_tensor * latents_default = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, uninit_vae.config.latent_dim);
        ggml_tensor * wave            = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        CHECK_MSG(uninit_vae.decode(ctx, latents_default, 48000) == nullptr,
                  "default-constructed AudioVAEModel::decode must return nullptr");
        CHECK_MSG(uninit_vae.encode(ctx, wave) == nullptr,
                  "default-constructed AudioVAEModel::encode must return nullptr");
    }

    // 1. Real CPU backend graph build AND compute for ALL 3 supported cond_types
    //    ("scale_bias", "scale_bias_init", "add") x with/without sr_cond.out_weight!
    {
        ggml_backend_t cpu = ggml_backend_init_by_name("cpu", nullptr);
        CHECK(cpu != nullptr);
        if (cpu) {
            for (const std::string & valid_cond : { std::string("scale_bias"),
                                                    std::string("scale_bias_init"),
                                                    std::string("add") }) {
                for (bool with_out : { false, true }) {
                    ggml_init_params wp{ 16ull * 1024 * 1024, nullptr, true };
                    ggml_context * wctx = ggml_init(wp);
                    CHECK(wctx != nullptr);
                    if (!wctx) continue;

                    VoxCPM2AudioVAEConfig cfg;
                    VoxCPM2AudioVAEWeights w;
                    populate_tiny_audiovae(wctx, valid_cond, cfg, w, /*n_dec_blocks=*/1, with_out);

                    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
                    CHECK(wbuf != nullptr);
                    if (wbuf) {
                        // Fill all weight tensors with small finite non-zero values (snake alpha != 0).
                        for (ggml_tensor * t = ggml_get_first_tensor(wctx); t != nullptr; t = ggml_get_next_tensor(wctx, t)) {
                            const size_t ne = static_cast<size_t>(ggml_nelements(t));
                            if (t->type == GGML_TYPE_F16) {
                                std::vector<ggml_fp16_t> vals(ne, ggml_fp32_to_fp16(0.05f));
                                ggml_backend_tensor_set(t, vals.data(), 0, vals.size() * sizeof(ggml_fp16_t));
                            } else {
                                std::vector<float> vals(ne, 0.05f);
                                ggml_backend_tensor_set(t, vals.data(), 0, vals.size() * sizeof(float));
                            }
                        }

                        AudioVAEModel vae;
                        CHECK_MSG(vae.init_manual(cfg, w),
                                  "valid cond_type=" + valid_cond + " out=" + std::to_string(with_out) + " must init");

                        ggml_init_params gp{ 32ull * 1024 * 1024, nullptr, true };
                        ggml_context * gctx = ggml_init(gp);
                        CHECK(gctx != nullptr);
                        if (gctx) {
                            ggml_tensor * latents = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 4, 4);
                            ggml_set_input(latents);
                            ggml_tensor * decoded = vae.decode(gctx, latents, 48000);
                            CHECK_MSG(decoded != nullptr,
                                      "valid cond_type=" + valid_cond + " out=" + std::to_string(with_out) + " decode");
                            CHECK(vae.last_decode_sr_cond_tensor != nullptr);

                            if (decoded) {
                                ggml_cgraph * graph = ggml_new_graph_custom(gctx, 8192, false);
                                ggml_set_output(decoded);
                                ggml_build_forward_expand(graph, decoded);
                                ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
                                CHECK(galloc != nullptr && ggml_gallocr_reserve(galloc, graph) &&
                                      ggml_gallocr_alloc_graph(galloc, graph));
                                std::vector<float> in_lat(16, 0.1f);
                                ggml_backend_tensor_set(latents, in_lat.data(), 0, in_lat.size() * sizeof(float));
                                vae.prepare_decode_inputs();
                                CHECK(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);

                                std::vector<float> out_wave(static_cast<size_t>(ggml_nelements(decoded)));
                                ggml_backend_tensor_get(decoded, out_wave.data(), 0, out_wave.size() * sizeof(float));
                                CHECK(!out_wave.empty());
                                bool all_finite = true;
                                for (float v : out_wave) {
                                    if (!std::isfinite(v)) {
                                        all_finite = false;
                                        break;
                                    }
                                }
                                CHECK_MSG(all_finite, "decoded waveform samples must all be finite");
                                ggml_gallocr_free(galloc);
                            }

                            ggml_tensor * wave = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 16);
                            CHECK(vae.encode(gctx, wave) != nullptr);
                            ggml_free(gctx);
                        }
                        ggml_backend_buffer_free(wbuf);
                    }
                    ggml_free(wctx);
                }
            }
            ggml_backend_free(cpu);
        }
    }

    // 2. Unsupported cond_type rejected cleanly at init_manual (no GGML_ABORT!),
    //    rolls back config+weights completely, and subsequent decode()/encode() MUST
    //    return nullptr cleanly (regression for failed-init null deref).
    {
        VoxCPM2AudioVAEConfig cfg;
        VoxCPM2AudioVAEWeights w;
        populate_tiny_audiovae(ctx, "scale_bias", cfg, w);
        cfg.cond_type = "unsupported_cond_type";

        AudioVAEModel vae;
        CHECK(!vae.init_manual(cfg, w));

        ggml_tensor * latents_4x4 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
        ggml_tensor * wave        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
        CHECK_MSG(vae.decode(ctx, latents_4x4, 48000) == nullptr,
                  "decode() after failed init_manual must return nullptr (no SIGSEGV)");
        CHECK_MSG(vae.encode(ctx, wave) == nullptr,
                  "encode() after failed init_manual must return nullptr (no SIGABRT)");
    }

    // 3. Missing sr_cond tensors rejected cleanly at init_manual (no GGML_ASSERT!).
    {
        VoxCPM2AudioVAEConfig cfg;
        VoxCPM2AudioVAEWeights w;
        populate_tiny_audiovae(ctx, "scale_bias", cfg, w);
        w.decoder_blocks[0].sr_cond.bias_embed = nullptr;
        AudioVAEModel vae;
        CHECK(!vae.init_manual(cfg, w));
        CHECK(vae.decode(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4), 48000) == nullptr);

        populate_tiny_audiovae(ctx, "add", cfg, w);
        w.decoder_blocks[0].sr_cond.cond_embed = nullptr;
        w.decoder_blocks[0].sr_cond.scale_embed = make_weight_tensor(ctx, 4, 4); // active() == true
        CHECK(!vae.init_manual(cfg, w));

        populate_tiny_audiovae(ctx, "scale_bias", cfg, w);
        w.decoder_blocks[0].sr_cond.out_weight = make_weight_tensor(ctx, 1, 4, 4);
        w.decoder_blocks[0].sr_cond.out_snake_alpha = nullptr;
        CHECK(!vae.init_manual(cfg, w));
    }

    // 4. Runtime fallback: post-init mutations (unsupported cond_type, missing block weights,
    //    2-block partial failure + recovery in decode_chunk) MUST return nullptr cleanly.
    {
        VoxCPM2AudioVAEConfig cfg;
        VoxCPM2AudioVAEWeights w;
        populate_tiny_audiovae(ctx, "scale_bias", cfg, w, /*n_dec_blocks=*/2);

        AudioVAEModel vae;
        CHECK(vae.init_manual(cfg, w));
        vae.config.cond_type = "unsupported_cond_type";

        ggml_tensor * latents = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 4);
        ggml_tensor * decoded = vae.decode(ctx, latents, 48000);
        CHECK_MSG(decoded == nullptr, "unsupported cond_type must return nullptr instead of GGML_ABORT");
        CHECK(vae.last_decode_sr_cond_tensor == nullptr);

        // decode_chunk before stream_begin must return nullptr (no GGML_ASSERT).
        CHECK(vae.decode_chunk(ctx, latents, 48000) == nullptr);

        // With CPU backend + stream_begin: unsupported cond_type & 2-block partial failure + recovery.
        ggml_backend_t cpu = ggml_backend_init_by_name("cpu", nullptr);
        CHECK(cpu != nullptr);
        if (cpu) {
            vae.backend = cpu;
            CHECK(vae.stream_begin());
            CHECK(vae.decode_chunk(ctx, latents, 48000) == nullptr);

            // Restore cond_type, break block 1 bias_embed (block 0 succeeds, block 1 fails).
            vae.config.cond_type = "scale_bias";
            ggml_tensor * saved_bias = vae.weights.decoder_blocks[1].sr_cond.bias_embed;
            vae.weights.decoder_blocks[1].sr_cond.bias_embed = nullptr;
            CHECK(vae.decode_chunk(ctx, latents, 48000) == nullptr);
            CHECK(vae.last_decode_sr_cond_tensor == nullptr);

            // Restore block 1 bias_embed -> retry succeeds cleanly!
            vae.weights.decoder_blocks[1].sr_cond.bias_embed = saved_bias;
            CHECK(vae.decode_chunk(ctx, latents, 48000) != nullptr);

            vae.stream_end();
            vae.backend = nullptr;
            ggml_backend_free(cpu);
        }

        // Missing block conv weight caught by validate_{decoder,encoder}_weights_ready.
        vae.config.cond_type = "scale_bias";
        ggml_tensor * saved_dec_conv = vae.weights.decoder_blocks[0].conv_weight;
        vae.weights.decoder_blocks[0].conv_weight = nullptr;
        CHECK(vae.decode(ctx, latents, 48000) == nullptr);
        vae.weights.decoder_blocks[0].conv_weight = saved_dec_conv;

        ggml_tensor * saved_enc_conv = vae.weights.encoder_blocks[0].res0.conv1_weight;
        vae.weights.encoder_blocks[0].res0.conv1_weight = nullptr;
        CHECK(vae.encode(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16)) == nullptr);
        vae.weights.encoder_blocks[0].res0.conv1_weight = saved_enc_conv;

        // Invalid input shapes / null args return nullptr cleanly.
        CHECK(vae.decode(nullptr, latents, 48000) == nullptr);
        CHECK(vae.decode(ctx, nullptr, 48000) == nullptr);
        ggml_tensor * wrong_dim = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8); // latent_dim=4 != 8
        CHECK(vae.decode(ctx, wrong_dim, 48000) == nullptr);

        CHECK(vae.encode(nullptr, nullptr) == nullptr);
        ggml_tensor * stereo_wave = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 16, 2);
        CHECK(vae.encode(ctx, stereo_wave) == nullptr);
    }

    ggml_free(ctx);
}

} // namespace

int main() {
    test_wav_read_write_safety();
    test_session_transactions_errors_and_openmp();
    test_streaming_cancel_and_supersede_races();
    test_multithreaded_uaf_and_openmp_stress();
    test_audiovae_non_abort_error_propagation();

    std::printf("test-omni-jni-safety: %d passed, %d failed\n", g_pass.load(), g_fail.load());
    return g_fail.load() == 0 ? 0 : 1;
}
