// T0040 / B04+B11 / C09+C17: production expert short-read error and recovery.
//
// Standalone build + run against the existing production libllama (no shared
// build-file edits; replace <libdir> / <outdir> with local build paths):
//   g++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -Iinclude -Iggml/include tests/test-moe-graph-recovery-short-read.cpp -L<libdir> -Wl,-rpath,<libdir> -lllama -lggml -lggml-base -o <outdir>/test-moe-graph-recovery-short-read
//   LD_LIBRARY_PATH=<libdir> <outdir>/test-moe-graph-recovery-short-read <qwen3moe-model.gguf> <experts_dir>
// The model/experts paths may also be supplied via MOE_PROD_DECODE_MODEL and
// MOE_PROD_DECODE_EXPERTS. Missing fixture files exit 77 (SKIP).
//
// The primary case keeps T0006 production parameters (bank=4, io_threads=2,
// decode_window=0, lookahead=0, shared_decode=0). The fault is injected only
// into a private temporary copy of the expert package: the model loads from a
// complete copy, then that copy's layer file is truncated to produce a real
// short read in production preadv. The original fixture is never modified.
// A second case keeps the same load/decode parameters and adds a small fixed
// decode window plus MATMUL_SPLIT=1 so the failure lands in the deferred phase
// B read; an abort callback truncates the copy after phase A has read, using
// production counters as the trigger (no sleeps, no simulated error state).
// Both cases call llama_synchronize(), restore the valid copy bytes, clear KV
// positions from the rejected request, and regenerate in the same process and
// context. A no-fault control with the same parameters is run on the shared
// read-only fixture for token comparison and counter diagnostics.

#include "test-moe-recovery-common.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using namespace moe_test;

constexpr int kSkipReturnCode = 77;
constexpr int kVocabSize = 32;
constexpr llama_token kPrompt[2] = { 1, 2 };
constexpr llama_token kExpectedTokens[5] = { 16, 31, 31, 31, 31 };
constexpr size_t kShortReadBytes = 4096; // aligned prefix: partial read, then EOF

int g_checks = 0;
int g_fail = 0;

#define CHECK(cond, ...) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s | ", __FILE__, __LINE__, #cond); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++g_fail; \
    } \
} while (0)

void clear_moe_env() {
    static const char * const names[] = {
        "LLAMA_MOE_DECODE_WINDOW",
        "LLAMA_MOE_DYNAMIC_WINDOW",
        "LLAMA_MOE_LOOKAHEAD_PREFETCH",
        "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH",
        "LLAMA_MOE_LOOKAHEAD_HORIZON",
        "LLAMA_MOE_LOOKAHEAD_ADAPTIVE",
        "LLAMA_MOE_IO_THREADS",
        "LLAMA_MOE_IO_POOL",
        "LLAMA_MOE_IO_NICE",
        "LLAMA_MOE_PIN_NON_PRIME",
        "LLAMA_MOE_SHARED_DECODE",
        "LLAMA_MOE_MATMUL_SPLIT",
        "LLAMA_MOE_WINDOW_MAX_ROWS",
        "LLAMA_MOE_OWNERSHIP_GROUP",
        "LLAMA_MOE_SLAB_EXPERIMENT",
        "LLAMA_MOE_SLAB_FALLBACK_W",
        "LLAMA_MOE_SLAB_POOL",
        "LLAMA_MOE_SLAB_POOL_PREALLOC",
        "LLAMA_MOE_SLAB_POOL_BUDGET_MB",
        "LLAMA_MOE_CHUNK_PAGING",
        "LLAMA_MOE_GLOBAL_POOL",
        "LLAMA_MOE_BASELESS_POOL",
        "LLAMA_MOE_K8_RECLAIM",
        "LLAMA_MOE_K8_VIEW",
        "LLAMA_MOE_K8_SPLIT_LAYERS",
        "LLAMA_MOE_K8_LAYER",
        "LLAMA_MOE_MERGE_READS",
        "LLAMA_MOE_MERGE_PREFETCH",
        "LLAMA_MOE_MERGE_MAX_EXPERTS",
        "LLAMA_MOE_DUMMY_READ",
        "LLAMA_MOE_SKIP_READ",
        "LLAMA_MOE_READ_DELAY_US",
        "LLAMA_MOE_VERIFY_SLOT",
        "LLAMA_MOE_VERIFY_CRC",
        "LLAMA_MOE_HANDOFF_TRACE",
        "LLAMA_MOE_Q4_IO_TIMING",
        "LLAMA_Q4_IO_TIMING",
        "LLAMA_MOE_TEST_CLOCK_MS",
        "LLAMA_MOE_TEST_MEMAVAIL_KB",
        "LLAMA_MOE_TEST_BUSY",
        "LLAMA_MOE_TEST_FAIL_ARENA",
        "LLAMA_MOE_TEST_FAIL_ARENA_RESIZE",
        "LLAMA_MOE_EXPERT_READY",
        "LLAMA_MOE_PREFETCH_REFRESH",
        "LLAMA_MOE_PREFILL_PREFETCH_ALL_ROWS",
        "LLAMA_MOE_PHASE_REUSE",
        "LLAMA_MOE_PARK_WINDOW",
        "LLAMA_MOE_O_DIRECT",
        "LLAMA_MOE_LAYER_WINDOWS",
        "LLAMA_MOE_HTP_PACKED_DIR",
        "LLAMA_MOE_EXPERT_ORDER",
    };
    for (const char * name : names) {
        unsetenv(name);
    }
}

void set_t0006_env() {
    clear_moe_env();
    setenv("LLAMA_MOE_DECODE_WINDOW", "0", 1);
    setenv("LLAMA_MOE_LOOKAHEAD_PREFETCH", "0", 1);
    setenv("LLAMA_MOE_IO_THREADS", "2", 1);
    setenv("LLAMA_MOE_SHARED_DECODE", "0", 1);
}

void set_deferred_env() {
    set_t0006_env();
    setenv("LLAMA_MOE_DECODE_WINDOW", "8", 1);
    setenv("LLAMA_MOE_WINDOW_MAX_ROWS", "4", 1);
    setenv("LLAMA_MOE_MATMUL_SPLIT", "1", 1);
}

bool copy_file(const std::string & src, const std::string & dst) {
    FILE * in = std::fopen(src.c_str(), "rb");
    if (!in) {
        return false;
    }
    FILE * out = std::fopen(dst.c_str(), "wb");
    if (!out) {
        std::fclose(in);
        return false;
    }
    bool ok = true;
    uint8_t buf[16384];
    while (ok) {
        const size_t n = std::fread(buf, 1, sizeof(buf), in);
        if (n > 0 && std::fwrite(buf, 1, n, out) != n) {
            ok = false;
            break;
        }
        if (n < sizeof(buf)) {
            if (std::ferror(in)) {
                ok = false;
            }
            break;
        }
    }
    if (std::fclose(out) != 0) {
        ok = false;
    }
    std::fclose(in);
    return ok;
}

bool read_file(const std::string & path, std::vector<uint8_t> & out) {
    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    out.clear();
    uint8_t buf[16384];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof(buf), f);
        if (n > 0) {
            out.insert(out.end(), buf, buf + n);
        }
        if (n < sizeof(buf)) {
            if (std::ferror(f)) {
                std::fclose(f);
                return false;
            }
            break;
        }
    }
    std::fclose(f);
    return true;
}

bool write_file_same_inode(const std::string & path, const std::vector<uint8_t> & bytes) {
    const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        return false;
    }
    size_t off = 0;
    bool ok = true;
    while (off < bytes.size()) {
        const ssize_t n = write(fd, bytes.data() + off, bytes.size() - off);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            ok = false;
            break;
        }
        off += (size_t) n;
    }
    if (ok && fsync(fd) != 0) {
        ok = false;
    }
    if (close(fd) != 0) {
        ok = false;
    }
    return ok;
}

bool truncate_file_path(const std::string & path, off_t size) {
    if (truncate(path.c_str(), size) != 0) {
        return false;
    }
    const int fd = open(path.c_str(), O_WRONLY);
    if (fd >= 0) {
        (void) fsync(fd);
        close(fd);
    }
    return true;
}

bool ends_with(const std::string & s, const char * suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

struct TempExperts {
    std::string dir;
    std::string layer_path;
    std::vector<uint8_t> full_layer;
    std::vector<std::string> copied_paths;
    bool ok = false;

    ~TempExperts() {
        for (const auto & path : copied_paths) {
            if (!path.empty()) {
                unlink(path.c_str());
            }
        }
        if (!dir.empty()) {
            rmdir(dir.c_str());
        }
    }

    bool create(const std::string & experts_src) {
        std::string base;
        if (const char * tmp = std::getenv("TMPDIR")) {
            if (*tmp) {
                base = tmp;
            }
        }
        if (base.empty()) {
#ifdef P_tmpdir
            base = P_tmpdir;
#else
            base = ".";
#endif
        }
        std::string tmpl = join_path(base, "moe-shortread-XXXXXX");
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char * made = mkdtemp(buf.data());
        if (!made) {
            std::fprintf(stderr, "error: mkdtemp(%s) failed: %s\n", tmpl.c_str(), std::strerror(errno));
            return false;
        }
        dir = made;

        DIR * d = opendir(experts_src.c_str());
        if (!d) {
            std::fprintf(stderr, "error: opendir(%s) failed: %s\n", experts_src.c_str(), std::strerror(errno));
            return false;
        }
        std::string original_layer_path;
        for (;;) {
            errno = 0;
            struct dirent * ent = readdir(d);
            if (!ent) {
                if (errno != 0) {
                    std::fprintf(stderr, "error: readdir failed: %s\n", std::strerror(errno));
                    closedir(d);
                    return false;
                }
                break;
            }
            const std::string name(ent->d_name);
            if (name == "." || name == "..") {
                continue;
            }
            const std::string src = join_path(experts_src, name.c_str());
            if (!path_is_file(src)) {
                continue;
            }
            const std::string dst = join_path(dir, name.c_str());
            if (!copy_file(src, dst)) {
                std::fprintf(stderr, "error: copy %s -> %s failed\n", src.c_str(), dst.c_str());
                closedir(d);
                return false;
            }
            copied_paths.push_back(dst);
            if (layer_path.empty() && ends_with(name, ".bin")) {
                layer_path = dst;
                original_layer_path = src;
            }
        }
        closedir(d);

        if (layer_path.empty()) {
            std::fprintf(stderr, "error: no .bin expert layer file in %s\n", experts_src.c_str());
            return false;
        }
        if (!read_file(original_layer_path, full_layer)) {
            std::fprintf(stderr, "error: failed to read %s\n", original_layer_path.c_str());
            return false;
        }
        if (full_layer.size() <= kShortReadBytes) {
            std::fprintf(stderr, "error: expert layer file too small: %zu bytes\n", full_layer.size());
            return false;
        }
        ok = true;
        return true;
    }
};

bool restore_temp_layer(const TempExperts & temp) {
    return write_file_same_inode(temp.layer_path, temp.full_layer);
}

struct Session {
    llama_model_ptr model;
    llama_context_ptr ctx;

    Session(const std::string & path, const std::string & experts) :
        model(llama_model_load_from_file(path.c_str(), cpu_model_params(experts.c_str()))),
        ctx(model ? llama_init_from_model(model.get(), cpu_context_params()) : nullptr) {}
};

struct Counters {
    int64_t unique = 0;
    int64_t miss = 0;
};

Counters read_counters(const llama_context * ctx) {
    return { llama_moe_total_unique(ctx), llama_moe_total_miss(ctx) };
}

struct Snapshot {
    int32_t window_width = 0;
    size_t window_bytes = 0;
    size_t pool_bytes = 0;
    size_t full_bytes = 0;
    uint64_t generation = 0;
    int32_t cached_layer0 = -1;
};

Snapshot take_snapshot(const llama_context * ctx) {
    Snapshot s;
    s.window_width = llama_moe_window_width(ctx);
    s.window_bytes = llama_moe_window_bytes(ctx);
    s.pool_bytes = llama_moe_pool_bytes(ctx);
    s.full_bytes = llama_moe_pressure_full_bytes(ctx);
    s.generation = llama_moe_window_generation(ctx);
    s.cached_layer0 = llama_moe_layer_cached_experts(ctx, 0);
    return s;
}

void print_snapshot(const char * tag, const Snapshot & s) {
    std::printf("SNAPSHOT tag=%s window_width=%d window_bytes=%zu pool_bytes=%zu "
                "full_bytes=%zu generation=%llu cached_layer0=%d\n",
                tag, (int) s.window_width, s.window_bytes, s.pool_bytes,
                s.full_bytes, (unsigned long long) s.generation, (int) s.cached_layer0);
}

struct GenOutcome {
    bool ok = false;
    std::string error;
    std::vector<llama_token> tokens;
    std::vector<Counters> counters;
};

GenOutcome run_generation(llama_context * ctx) {
    GenOutcome out;
    try {
        llama_token prompt[2] = { kPrompt[0], kPrompt[1] };
        int32_t rc = llama_decode(ctx, llama_batch_get_one(prompt, 2));
        if (rc != 0) {
            out.error = "prompt llama_decode rc=" + std::to_string(rc);
            return out;
        }
        out.counters.push_back(read_counters(ctx));
        llama_token tok = 0;
        if (!select_greedy_token(ctx, kVocabSize, tok)) {
            out.error = "prompt greedy selection failed";
            return out;
        }
        out.tokens.push_back(tok);
        for (int step = 0; step < 4; ++step) {
            llama_token cur = tok;
            rc = llama_decode(ctx, llama_batch_get_one(&cur, 1));
            if (rc != 0) {
                out.error = "step " + std::to_string(step) + " llama_decode rc=" + std::to_string(rc);
                return out;
            }
            out.counters.push_back(read_counters(ctx));
            if (!select_greedy_token(ctx, kVocabSize, tok)) {
                out.error = "step " + std::to_string(step) + " greedy selection failed";
                return out;
            }
            out.tokens.push_back(tok);
        }
        out.ok = true;
    } catch (const std::exception & e) {
        out.error = std::string("exception: ") + e.what();
    } catch (...) {
        out.error = "unknown exception";
    }
    return out;
}

bool tokens_equal(const std::vector<llama_token> & got, const llama_token * want, size_t n) {
    if (got.size() != n) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != want[i]) {
            return false;
        }
    }
    return true;
}

void print_tokens(const char * tag, const std::vector<llama_token> & tokens) {
    std::printf("%s tokens=", tag);
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::printf("%s%d", i ? "," : "", (int) tokens[i]);
    }
    std::printf("\n");
}

void check_generation_progress(const GenOutcome & gen, const char * tag) {
    CHECK(gen.ok, "%s generation failed: %s", tag, gen.error.c_str());
    if (!gen.ok) {
        return;
    }
    CHECK(tokens_equal(gen.tokens, kExpectedTokens, 5),
          "%s tokens mismatch (got %zu tokens, first=%d)", tag, gen.tokens.size(),
          gen.tokens.empty() ? -1 : (int) gen.tokens[0]);
    CHECK(gen.counters.size() == 5, "%s trace size=%zu", tag, gen.counters.size());
    if (gen.counters.size() != 5) {
        return;
    }
    CHECK(gen.counters[0].unique > 0 && gen.counters[0].miss >= 0,
          "%s prompt counters unique=%lld miss=%lld",
          tag, (long long) gen.counters[0].unique, (long long) gen.counters[0].miss);
    for (size_t i = 1; i < gen.counters.size(); ++i) {
        CHECK(gen.counters[i].unique > gen.counters[i - 1].unique,
              "%s unique stalled at step %zu (%lld -> %lld)", tag, i - 1,
              (long long) gen.counters[i - 1].unique, (long long) gen.counters[i].unique);
        CHECK(gen.counters[i].miss >= gen.counters[i - 1].miss,
              "%s miss counter decreased at step %zu (%lld -> %lld)", tag, i - 1,
              (long long) gen.counters[i - 1].miss, (long long) gen.counters[i].miss);
    }
}

struct FaultOutcome {
    int rc = 0;
    bool threw = false;
    std::string error;
};

FaultOutcome decode_fault(llama_context * ctx) {
    FaultOutcome out;
    try {
        llama_token prompt[2] = { kPrompt[0], kPrompt[1] };
        out.rc = llama_decode(ctx, llama_batch_get_one(prompt, 2));
    } catch (const std::exception & e) {
        out.threw = true;
        out.error = e.what();
    } catch (...) {
        out.threw = true;
        out.error = "unknown exception";
    }
    return out;
}

void print_fault(const char * tag, const FaultOutcome & f) {
    std::printf("FAULT tag=%s rc=%d threw=%d error=\"%s\"\n",
                tag, f.rc, f.threw ? 1 : 0, f.error.c_str());
}

void recover_kv_memory(llama_context * ctx) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (mem) {
        llama_memory_clear(mem, false);
    }
}

bool verify_control(const char * tag, const std::string & model_path,
                    const std::string & experts_path,
                    GenOutcome & control) {
    Session s(model_path, experts_path);
    if (!s.ctx) {
        return false;
    }
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(s.model.get()));
    CHECK(vocab == kVocabSize, "%s vocab=%d expected=%d", tag, (int) vocab, kVocabSize);
    const Snapshot snap0 = take_snapshot(s.ctx.get());
    print_snapshot(tag, snap0);
    control = run_generation(s.ctx.get());
    check_generation_progress(control, tag);
    print_tokens(tag, control.tokens);
    if (control.ok && !control.counters.empty()) {
        std::printf("CONTROL_COUNTERS tag=%s final_unique=%lld final_miss=%lld\n",
                    tag, (long long) control.counters.back().unique,
                    (long long) control.counters.back().miss);
    }
    return true;
}

struct AbortFaultState {
    llama_context * ctx = nullptr;
    std::string layer_path;
    int64_t baseline_unique = 0;
    bool tried = false;
    bool truncated = false;
    bool truncate_ok = false;
};

bool abort_after_phase_a(void * data) {
    auto * st = static_cast<AbortFaultState *>(data);
    if (!st->tried && llama_moe_total_unique(st->ctx) > st->baseline_unique) {
        st->tried = true;
        st->truncated = true;
        st->truncate_ok = truncate_file_path(st->layer_path, (off_t) kShortReadBytes);
    }
    return false; // never abort the graph
}

void run_sync_short_read_case(const std::string & model_path, TempExperts & temp,
                              const GenOutcome & control) {
    std::printf("CASE sync_short_read\n");
    set_t0006_env();

    Session s(model_path, temp.dir);
    if (!s.ctx) {
        CHECK(false, "sync case failed to open temp fixture");
        return;
    }
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(s.model.get()));
    CHECK(vocab == kVocabSize, "sync vocab=%d", (int) vocab);
    const Snapshot snap0 = take_snapshot(s.ctx.get());
    print_snapshot("sync_before_fault", snap0);
    const Counters c0 = read_counters(s.ctx.get());

    CHECK(truncate_file_path(temp.layer_path, (off_t) kShortReadBytes),
          "sync truncate temp layer failed");
    const FaultOutcome fault = decode_fault(s.ctx.get());
    print_fault("sync", fault);
    CHECK(fault.threw || fault.rc < 0, "sync fault did not reach caller (rc=%d threw=%d)",
          fault.rc, fault.threw ? 1 : 0);

    const Counters c_after_fault = read_counters(s.ctx.get());
    const Snapshot snap_fault = take_snapshot(s.ctx.get());
    print_snapshot("sync_after_fault", snap_fault);
    std::printf("COUNTERS tag=sync_fault unique_before=%lld unique_after=%lld delta_unique=%lld "
                "miss_before=%lld miss_after=%lld delta_miss=%lld\n",
                (long long) c0.unique, (long long) c_after_fault.unique,
                (long long) (c_after_fault.unique - c0.unique),
                (long long) c0.miss, (long long) c_after_fault.miss,
                (long long) (c_after_fault.miss - c0.miss));
    CHECK(c_after_fault.unique > c0.unique, "sync fault did not hit demand expert path");
    CHECK(c_after_fault.miss >= c0.miss, "sync failed read decreased miss counter");

    llama_synchronize(s.ctx.get());
    const Counters c_after_sync = read_counters(s.ctx.get());
    const Snapshot snap_sync = take_snapshot(s.ctx.get());
    print_snapshot("sync_after_synchronize", snap_sync);
    CHECK(c_after_sync.unique == c_after_fault.unique && c_after_sync.miss == c_after_fault.miss,
          "sync synchronize changed counters");

    CHECK(restore_temp_layer(temp), "sync restore temp layer failed");
    recover_kv_memory(s.ctx.get());
    const GenOutcome recovered = run_generation(s.ctx.get());
    check_generation_progress(recovered, "sync_recovered");
    print_tokens("sync_recovered", recovered.tokens);
    CHECK(control.ok && recovered.ok && recovered.tokens == control.tokens,
          "sync recovery tokens differ from no-fault control");
    const Counters c_recovered = read_counters(s.ctx.get());
    print_snapshot("sync_after_recovery", take_snapshot(s.ctx.get()));
    CHECK(c_recovered.unique > c_after_fault.unique && c_recovered.miss >= c_after_fault.miss,
          "sync recovery did not advance production counters");
    std::printf("RESULT tag=sync_recovered unique=%lld miss=%lld\n",
                (long long) c_recovered.unique, (long long) c_recovered.miss);
}

void run_deferred_short_read_case(const std::string & model_path,
                                  const std::string & experts_path,
                                  TempExperts & temp,
                                  const GenOutcome & control) {
    std::printf("CASE deferred_short_read\n");
    set_deferred_env();

    Session s(model_path, temp.dir);
    if (!s.ctx) {
        CHECK(false, "deferred case failed to open temp fixture");
        return;
    }
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(s.model.get()));
    CHECK(vocab == kVocabSize, "deferred vocab=%d", (int) vocab);
    const Snapshot snap0 = take_snapshot(s.ctx.get());
    print_snapshot("deferred_before_fault", snap0);
    CHECK(snap0.window_width > 0, "deferred window width not active: %d", (int) snap0.window_width);
    const Counters c0 = read_counters(s.ctx.get());

    AbortFaultState fstate;
    fstate.ctx = s.ctx.get();
    fstate.layer_path = temp.layer_path;
    fstate.baseline_unique = c0.unique;
    llama_set_abort_callback(s.ctx.get(), abort_after_phase_a, &fstate);

    const FaultOutcome fault = decode_fault(s.ctx.get());
    llama_set_abort_callback(s.ctx.get(), nullptr, nullptr);
    print_fault("deferred", fault);
    CHECK(fault.threw || fault.rc < 0, "deferred fault did not reach caller (rc=%d threw=%d)",
          fault.rc, fault.threw ? 1 : 0);
    CHECK(fstate.truncated, "deferred callback never observed phase A completion");
    CHECK(fstate.truncate_ok, "deferred callback truncate failed");

    const Counters c_after_fault = read_counters(s.ctx.get());
    const Snapshot snap_fault = take_snapshot(s.ctx.get());
    print_snapshot("deferred_after_fault", snap_fault);
    std::printf("COUNTERS tag=deferred_fault unique_before=%lld unique_after=%lld delta_unique=%lld "
                "miss_before=%lld miss_after=%lld delta_miss=%lld\n",
                (long long) c0.unique, (long long) c_after_fault.unique,
                (long long) (c_after_fault.unique - c0.unique),
                (long long) c0.miss, (long long) c_after_fault.miss,
                (long long) (c_after_fault.miss - c0.miss));
    CHECK(c_after_fault.unique > c0.unique, "deferred fault did not hit process()");
    CHECK(c_after_fault.miss > c0.miss, "deferred phase A did not complete a real read");

    llama_synchronize(s.ctx.get());
    const Counters c_after_sync = read_counters(s.ctx.get());
    print_snapshot("deferred_after_synchronize", take_snapshot(s.ctx.get()));
    CHECK(c_after_sync.unique == c_after_fault.unique && c_after_sync.miss == c_after_fault.miss,
          "deferred synchronize changed counters");

    CHECK(restore_temp_layer(temp), "deferred restore temp layer failed");
    recover_kv_memory(s.ctx.get());
    const GenOutcome recovered = run_generation(s.ctx.get());
    check_generation_progress(recovered, "deferred_recovered");
    print_tokens("deferred_recovered", recovered.tokens);
    CHECK(control.ok && recovered.ok && recovered.tokens == control.tokens,
          "deferred recovery tokens differ from no-fault control");
    const Counters c_recovered = read_counters(s.ctx.get());
    print_snapshot("deferred_after_recovery", take_snapshot(s.ctx.get()));
    CHECK(c_recovered.unique > c_after_fault.unique && c_recovered.miss >= c_after_fault.miss,
          "deferred recovery did not advance production counters");
    std::printf("RESULT tag=deferred_recovered unique=%lld miss=%lld\n",
                (long long) c_recovered.unique, (long long) c_recovered.miss);
    (void) experts_path;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 1 && argc != 3) {
        std::fprintf(stderr, "usage: %s [<model.gguf> <experts_dir>]\n", argc > 0 ? argv[0] : "test");
        return 2;
    }
    std::string model_path;
    std::string experts_path;
    if (argc == 3) {
        model_path = argv[1];
        experts_path = argv[2];
    } else {
        model_path = env_path("MOE_PROD_DECODE_MODEL");
        experts_path = env_path("MOE_PROD_DECODE_EXPERTS");
    }
    const std::string manifest_path = join_path(experts_path, "manifest.json");
    if (!path_is_file(model_path) || !path_is_dir(experts_path) || !path_is_file(manifest_path)) {
        std::printf("SKIP: production MoE fixture not available model=%s file=%d experts=%s dir=%d manifest=%d\n",
                    model_path.c_str(), path_is_file(model_path) ? 1 : 0,
                    experts_path.c_str(), path_is_dir(experts_path) ? 1 : 0,
                    path_is_file(manifest_path) ? 1 : 0);
        return kSkipReturnCode;
    }

    std::printf("smoke_model=%s\n", model_path.c_str());
    std::printf("smoke_experts=%s\n", experts_path.c_str());

    BackendGuard backend;

    TempExperts temp;
    if (!temp.create(experts_path)) {
        std::fprintf(stderr, "error: failed to prepare independent expert copy\n");
        return 1;
    }
    std::printf("TEMP_COPY dir=%s layer_bytes=%zu fault_bytes=%zu\n",
                temp.dir.c_str(), temp.full_layer.size(), kShortReadBytes);

    // No-fault controls on the untouched public fixture.
    set_t0006_env();
    GenOutcome sync_control;
    if (!verify_control("sync_control", model_path, experts_path, sync_control)) {
        return 1;
    }

    set_deferred_env();
    GenOutcome deferred_control;
    if (!verify_control("deferred_control", model_path, experts_path, deferred_control)) {
        return 1;
    }
    CHECK(deferred_control.ok && sync_control.ok && deferred_control.tokens == sync_control.tokens,
          "deferred no-fault control diverged from T0006 control");

    // Independent temp copy is complete and valid before each fault scenario.
    CHECK(restore_temp_layer(temp), "initial temp restore failed");
    run_sync_short_read_case(model_path, temp, sync_control);

    CHECK(restore_temp_layer(temp), "pre-deferred temp restore failed");
    run_deferred_short_read_case(model_path, experts_path, temp, deferred_control);

    std::printf("SUMMARY checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
