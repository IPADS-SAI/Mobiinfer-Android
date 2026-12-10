#pragma once
// Profile-only scheduler split timing for the Qwen4 decode investigation.
//
// This is the same record the earlier handoff profile APK produced from
// /tmp/q4-host/instrument.py, moved behind a switch and into a testable header.
// It records one TSV row per backend split:
//
//   ts_ms <TAB> backend <TAB> n_nodes <TAB> ready_us <TAB> exec_us <TAB> op <TAB> tensor
//
// `ready_us` is the input-copy/prepare time before the split is submitted and
// `exec_us` is the time spent in ggml_backend_graph_compute_async() plus the
// eval-callback loop.  For the PLE investigation the interesting row is
// `CPU ... GET_ROWS per_layer_token_embd.weight`.
//
// Switch: LLAMA_Q4_IO_TIMING (same switch as the q4io I/O timing).  The Android
// property debug.mobiinfer.q4_io_timing is bridged to this environment
// variable by llama_jni.cpp before the engine starts.  Missing, empty or "0"
// means off, which is the clean baseline: no clock reads and no file I/O.
//
// Output: Q4_SPLIT_PATH if set (host tests), otherwise the app files path used
// by the earlier profile APK.  The file is opened once and truncated at the
// first split of the process.  Line buffering keeps the tail available even if
// the app is force-stopped instead of exiting normally.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>

// Pure parser, kept separate from the cached environment lookup so the host
// test can cover all values in one process.
inline bool ggml_q4_split_timing_value_enabled(const char * value) {
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

inline bool ggml_q4_split_timing_enabled() {
    static const bool enabled = ggml_q4_split_timing_value_enabled(std::getenv("LLAMA_Q4_IO_TIMING"));
    return enabled;
}

inline const char * ggml_q4_split_timing_path() {
    const char * path = std::getenv("Q4_SPLIT_PATH");
    return (path != nullptr && path[0] != '\0')
        ? path
        : "/data/user/0/com.mobiinfer.demo/files/q4-splits.tsv";
}

inline FILE * ggml_q4_split_timing_file() {
    static FILE * file = [] {
        if (!ggml_q4_split_timing_enabled()) {
            return static_cast<FILE *>(nullptr);
        }
        FILE * f = std::fopen(ggml_q4_split_timing_path(), "w");
        if (f != nullptr) {
            std::setvbuf(f, nullptr, _IOLBF, 0);
        }
        return f;
    }();
    return file;
}

inline int64_t ggml_q4_split_timing_now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (int64_t) ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

// Writes one split row.  `file` may be null (disabled or open failure); the
// caller passes ggml_q4_split_timing_file().  Columns are fixed so the device
// analysis can parse the file exactly like the handoff q4-splits.tsv.
inline void ggml_q4_split_timing_write(FILE * file, int64_t ts_ms, const char * backend,
                                       int n_nodes, int64_t ready_us, int64_t exec_us,
                                       const char * op, const char * tensor) {
    if (file == nullptr) {
        return;
    }
    std::fprintf(file, "%lld\t%s\t%d\t%lld\t%lld\t%s\t%s\n",
                 (long long) ts_ms,
                 backend != nullptr ? backend : "?",
                 n_nodes,
                 (long long) ready_us,
                 (long long) exec_us,
                 op != nullptr ? op : "?",
                 tensor != nullptr ? tensor : "?");
}
