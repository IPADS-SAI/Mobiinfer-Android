#pragma once

// Shared host-only fixture helpers for the independent MoE adapter tests.
// No production implementation is included or modified here.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace moe_fixture {

struct TempDir {
    std::filesystem::path path;

    TempDir(const char * prefix) {
        static uint64_t serial = 0;
        const auto base = std::filesystem::temp_directory_path();
        path = base / (std::string(prefix) + "-" + std::to_string((long long) ::getpid()) + "-" +
                       std::to_string(++serial));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

    TempDir(const TempDir &) = delete;
    TempDir & operator=(const TempDir &) = delete;

    std::string file(const char * name) const {
        return (path / name).string();
    }
};

inline bool write_file(const std::string & path, const void * data, size_t size) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    if (size != 0) {
        out.write(reinterpret_cast<const char *>(data), (std::streamsize) size);
    }
    return (bool) out;
}

inline bool write_text(const std::string & path, const std::string & text) {
    return write_file(path, text.data(), text.size());
}

inline uint64_t fnv1a64(const char * data, size_t size, uint64_t h = 1469598103934665603ULL) {
    for (size_t i = 0; i < size; ++i) {
        h ^= (uint8_t) data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint32_t seed_for(const std::string & name, uint32_t salt = 0) {
    uint64_t h = fnv1a64(name.data(), name.size(), 0xcbf29ce484222325ULL ^ (uint64_t) salt);
    return (uint32_t) (h ^ (h >> 32));
}

// Canonical logical weights. All GGUF / external-shard fixture generators and
// the independent reference derive from this one deterministic function.
inline std::vector<float> gen_matrix(const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2 = 1,
                                     float sigma = 0.1f) {
    const size_t n = (size_t) (ne0 * ne1 * ne2);
    std::vector<float> out(n);
    std::mt19937 gen(seed_for(name, 150));
    std::normal_distribution<float> dis(0.0f, sigma);
    for (size_t i = 0; i < n; ++i) {
        out[i] = dis(gen);
    }
    return out;
}

inline std::vector<float> gen_norm(const std::string & name, int64_t ne0, float sigma = 0.05f) {
    std::vector<float> out((size_t) ne0);
    std::mt19937 gen(seed_for(name, 151));
    std::normal_distribution<float> dis(1.0f, sigma);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = dis(gen);
    }
    return out;
}

inline float tensor_at(const std::vector<float> & w, int64_t ne0, int64_t ne1, int64_t e, int64_t row, int64_t col) {
    return w[(size_t) ((e * ne1 + row) * ne0 + col)];
}

inline std::vector<float> make_fused_gate_up(const std::vector<float> & gate, const std::vector<float> & up,
                                             int64_t ne0, int64_t n_ff, int64_t n_expert) {
    std::vector<float> out((size_t) (ne0 * 2 * n_ff * n_expert));
    for (int64_t e = 0; e < n_expert; ++e) {
        for (int64_t r = 0; r < 2 * n_ff; ++r) {
            for (int64_t c = 0; c < ne0; ++c) {
                const auto & src = r < n_ff ? gate : up;
                const int64_t sr  = r < n_ff ? r : r - n_ff;
                out[(size_t) ((e * (2 * n_ff) + r) * ne0 + c)] =
                    src[(size_t) ((e * n_ff + sr) * ne0 + c)];
            }
        }
    }
    return out;
}

struct GgufBuilder {
    gguf_context * ctx = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;

    GgufBuilder() {
        ctx = gguf_init_empty();
        ggml_init_params gp = {
            /*.mem_size   =*/ 64u * 1024u * 1024u,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        gctx = ggml_init(gp);
    }

    ~GgufBuilder() {
        if (gctx) {
            ggml_free(gctx);
        }
        if (ctx) {
            gguf_free(ctx);
        }
    }

    void set_str(const char * key, const char * val) { gguf_set_val_str(ctx, key, val); }
    void set_u32(const char * key, uint32_t val) { gguf_set_val_u32(ctx, key, val); }
    void set_f32(const char * key, float val) { gguf_set_val_f32(ctx, key, val); }
    void set_bool(const char * key, bool val) { gguf_set_val_bool(ctx, key, val); }

    void set_u32_arr(const char * key, const std::vector<uint32_t> & vals) {
        gguf_set_arr_data(ctx, key, GGUF_TYPE_UINT32, vals.data(), vals.size());
    }

    bool add_f32(const char * name, const std::vector<int64_t> & ne, const std::vector<float> & vals) {
        int64_t count = 1;
        for (int64_t d : ne) {
            count *= d;
        }
        if ((int64_t) vals.size() != count || ne.empty() || ne.size() > 4) {
            std::fprintf(stderr, "fixture: tensor '%s' element count mismatch\n", name);
            return false;
        }
        ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_F32, (int) ne.size(), ne.data());
        if (!t) {
            return false;
        }
        ggml_set_name(t, name);
        storage.emplace_back(vals.size() * sizeof(float));
        std::memcpy(storage.back().data(), vals.data(), storage.back().size());
        t->data = storage.back().data();
        gguf_add_tensor(ctx, t);
        return true;
    }

    bool write(const std::string & path) const {
        return gguf_write_to_file(ctx, path.c_str(), false);
    }
};

inline double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) {
        return 1e30;
    }
    double diff = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return 1e30;
        }
        diff = std::max(diff, (double) std::fabs(a[i] - b[i]));
    }
    return diff;
}

inline double max_rel_diff(const std::vector<float> & a, const std::vector<float> & b, double floor = 1e-3) {
    if (a.size() != b.size()) {
        return 1e30;
    }
    double diff = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return 1e30;
        }
        const double scale = std::max(floor, std::max(std::fabs((double) a[i]), std::fabs((double) b[i])));
        diff = std::max(diff, std::fabs((double) a[i] - (double) b[i]) / scale);
    }
    return diff;
}

// Reads logits for every token in a batch (all logits must be requested).
inline bool decode_all_logits(llama_context * ctx, llama_model * model, const std::vector<llama_token> & tokens,
                              int32_t pos_start, std::vector<float> & out_logits, std::string & err) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const int32_t n = (int32_t) tokens.size();
    llama_batch batch = llama_batch_init(n, 0, 1);
    batch.n_tokens = n;
    for (int32_t i = 0; i < n; ++i) {
        batch.token[i] = tokens[(size_t) i];
        batch.pos[i]   = pos_start + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    const int32_t rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        err = "llama_decode rc=" + std::to_string(rc);
        return false;
    }
    out_logits.assign((size_t) n * (size_t) n_vocab, 0.0f);
    for (int32_t i = 0; i < n; ++i) {
        const float * row = llama_get_logits_ith(ctx, i);
        if (!row) {
            err = "null logits row " + std::to_string(i);
            return false;
        }
        std::memcpy(out_logits.data() + (size_t) i * (size_t) n_vocab, row,
                    (size_t) n_vocab * sizeof(float));
    }
    return true;
}

} // namespace moe_fixture
