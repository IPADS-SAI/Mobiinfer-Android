#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <chrono>
#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <omp.h>

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

static constexpr int N_LAYERS  = 40;
static constexpr int N_EXPERTS = 256;
static constexpr int N_EMBD    = 2048;
static constexpr int N_FF      = 512;
static constexpr int N_TOPK    = 8;

struct Collector {
    bool active = false;
    bool printed_shapes = false;
    std::string out_dir;

    // File handles for X [n_tok, 2048] fp16 and ids [n_tok, 8] int16 per layer
    FILE * f_X[N_LAYERS] = {};
    FILE * f_ids[N_LAYERS] = {};
    int64_t total_tok_gate[N_LAYERS] = {};
    int64_t total_tok_down[N_LAYERS] = {};

    // Per-layer, per-expert H_down [N_LAYERS][N_EXPERTS][512 * 512] in FP64 (~21.5 GiB host RAM)
    std::vector<double> H_down;
    std::vector<int64_t> n_tok;      // [N_LAYERS, N_EXPERTS]
    std::vector<float> z_max;        // [N_LAYERS, N_EXPERTS, N_FF]
    std::vector<double> z_sum_abs;   // [N_LAYERS, N_EXPERTS, N_FF]
    std::vector<double> z_sum_sq;    // [N_LAYERS, N_EXPERTS, N_FF]

    std::vector<uint8_t> tmp_src1;
    std::vector<uint8_t> tmp_ids;
    std::vector<ggml_fp16_t> tmp_fp16;
    std::vector<int16_t> tmp_ids16;

    std::mutex mtx;

    static std::string layer_filename(const std::string & dir, const char * prefix, int layer, const char * ext) {
        char suffix[64];
        snprintf(suffix, sizeof(suffix), "/%s_L%02d.%s", prefix, layer, ext);
        return dir + suffix;
    }

    static bool write_all_file(const std::string & path, const void * ptr, size_t nbytes) {
        FILE * f = fopen(path.c_str(), "wb");
        if (!f) {
            fprintf(stderr, "Failed to open %s for writing\n", path.c_str());
            return false;
        }
        const bool ok = (nbytes == 0) || (fwrite(ptr, 1, nbytes, f) == nbytes);
        const bool closed = (fclose(f) == 0);
        if (!ok || !closed) {
            fprintf(stderr, "Failed to write %zu bytes to %s\n", nbytes, path.c_str());
            return false;
        }
        return true;
    }

    bool init(const std::string & dir) {
        out_dir = dir;
        H_down.assign((size_t) N_LAYERS * N_EXPERTS * N_FF * N_FF, 0.0);
        n_tok.assign((size_t) N_LAYERS * N_EXPERTS, 0);
        z_max.assign((size_t) N_LAYERS * N_EXPERTS * N_FF, 0.0f);
        z_sum_abs.assign((size_t) N_LAYERS * N_EXPERTS * N_FF, 0.0);
        z_sum_sq.assign((size_t) N_LAYERS * N_EXPERTS * N_FF, 0.0);
        for (int l = 0; l < N_LAYERS; ++l) {
            const std::string p1 = layer_filename(out_dir, "X", l, "fp16");
            const std::string p2 = layer_filename(out_dir, "ids", l, "i16");
            f_X[l] = fopen(p1.c_str(), "wb");
            f_ids[l] = fopen(p2.c_str(), "wb");
            if (!f_X[l] || !f_ids[l]) {
                fprintf(stderr, "Failed to open output files for layer %d (%s, %s)\n",
                        l, p1.c_str(), p2.c_str());
                close_stream_handles();
                return false;
            }
        }
        return true;
    }

    bool close_stream_handles() {
        bool ok = true;
        for (int l = 0; l < N_LAYERS; ++l) {
            if (f_X[l]) {
                if (fclose(f_X[l]) != 0) ok = false;
                f_X[l] = nullptr;
            }
            if (f_ids[l]) {
                if (fclose(f_ids[l]) != 0) ok = false;
                f_ids[l] = nullptr;
            }
        }
        return ok;
    }

    bool finalize() {
        if (!close_stream_handles()) {
            fprintf(stderr, "Failed to close streamed activation/routing files\n");
            return false;
        }
        // Symmetrize upper -> lower and save H_down in FP32 per layer
        std::vector<float> h_buf((size_t) N_EXPERTS * N_FF * N_FF);
        for (int l = 0; l < N_LAYERS; ++l) {
            #pragma omp parallel for schedule(static)
            for (int e = 0; e < N_EXPERTS; ++e) {
                const double * src = H_down.data() + ((size_t) l * N_EXPERTS + e) * N_FF * N_FF;
                float * dst = h_buf.data() + (size_t) e * N_FF * N_FF;
                for (int i = 0; i < N_FF; ++i) {
                    for (int j = i; j < N_FF; ++j) {
                        float v = (float) src[(size_t) i * N_FF + j];
                        dst[(size_t) i * N_FF + j] = v;
                        dst[(size_t) j * N_FF + i] = v;
                    }
                }
            }
            const std::string p = layer_filename(out_dir, "H_down", l, "f32");
            if (!write_all_file(p, h_buf.data(), h_buf.size() * sizeof(float))) {
                return false;
            }
        }

        // Save stats
        if (!write_all_file(out_dir + "/n_tok.i64", n_tok.data(), n_tok.size() * sizeof(int64_t)) ||
            !write_all_file(out_dir + "/z_max.f32", z_max.data(), z_max.size() * sizeof(float))) {
            return false;
        }
        std::vector<float> z_abs_f32(z_sum_abs.size()), z_sq_f32(z_sum_sq.size());
        for (size_t i = 0; i < z_sum_abs.size(); ++i) {
            z_abs_f32[i] = (float) z_sum_abs[i];
            z_sq_f32[i]  = (float) z_sum_sq[i];
        }
        if (!write_all_file(out_dir + "/z_sum_abs.f32", z_abs_f32.data(), z_abs_f32.size() * sizeof(float)) ||
            !write_all_file(out_dir + "/z_sum_sq.f32", z_sq_f32.data(), z_sq_f32.size() * sizeof(float))) {
            return false;
        }

        const std::string mp = out_dir + "/meta.json";
        FILE * fm = fopen(mp.c_str(), "w");
        if (!fm) {
            fprintf(stderr, "Failed to open %s for writing\n", mp.c_str());
            return false;
        }
        int64_t min_e = n_tok[0], max_e = n_tok[0], zero_e = 0;
        double sum_e = 0;
        for (auto c : n_tok) {
            if (c < min_e) min_e = c;
            if (c > max_e) max_e = c;
            if (c == 0) zero_e++;
            sum_e += c;
        }
        const int n_printed = fprintf(
                fm,
                "{\n"
                "  \"n_layers\": %d,\n"
                "  \"n_experts\": %d,\n"
                "  \"n_embd\": %d,\n"
                "  \"n_ff\": %d,\n"
                "  \"n_topk\": %d,\n"
                "  \"total_tok_L0\": %lld,\n"
                "  \"total_tok_last_layer\": %lld,\n"
                "  \"min_expert_tok\": %lld,\n"
                "  \"max_expert_tok\": %lld,\n"
                "  \"mean_expert_tok\": %.2f,\n"
                "  \"zero_experts\": %lld\n"
                "}\n",
                N_LAYERS, N_EXPERTS, N_EMBD, N_FF, N_TOPK,
                (long long) total_tok_gate[0], (long long) total_tok_gate[N_LAYERS - 1], (long long) min_e, (long long) max_e,
                sum_e / (N_LAYERS * N_EXPERTS), (long long) zero_e);
        const bool closed = (fclose(fm) == 0);
        if (n_printed < 0 || !closed) {
            fprintf(stderr, "Failed to write metadata to %s\n", mp.c_str());
            return false;
        }
        printf("[DONE] total_tok_L0=%lld min_e=%lld max_e=%lld mean_e=%.1f zero_e=%lld\n",
               (long long) total_tok_gate[0], (long long) min_e, (long long) max_e,
               sum_e / (N_LAYERS * N_EXPERTS), (long long) zero_e);
        return true;
    }
};

static bool parse_moe_tensor(const char * name, int & layer, int & kind) {
    // kind: 1 = gate, 2 = down
    if (!name || strncmp(name, "blk.", 4) != 0) return false;
    const char * dot = strchr(name + 4, '.');
    if (!dot) return false;
    layer = atoi(name + 4);
    if (layer < 0 || layer >= N_LAYERS) return false;
    if (strcmp(dot + 1, "ffn_gate_exps.weight") == 0) { kind = 1; return true; }
    if (strcmp(dot + 1, "ffn_down_exps.weight") == 0) { kind = 2; return true; }
    return false;
}

static bool eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    Collector * col = (Collector *) user_data;
    if (!col->active) return false;
    if (t->op != GGML_OP_MUL_MAT_ID) return false;
    const struct ggml_tensor * src0 = t->src[0];
    int layer = -1, kind = 0;
    if (!parse_moe_tensor(src0->name, layer, kind)) return false;

    if (ask) return true;

    const struct ggml_tensor * src1 = t->src[1];
    const struct ggml_tensor * ids  = t->src[2];

    std::lock_guard<std::mutex> lock(col->mtx);

    if (!col->printed_shapes && layer == 0) {
        printf("[SHAPE] %s: src0=[%lld,%lld,%lld] src1=[%lld,%lld,%lld] type=%d ids=[%lld,%lld]\n",
               src0->name,
               (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2],
               (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2],
               (int) src1->type,
               (long long) ids->ne[0], (long long) ids->ne[1]);
        fflush(stdout);
        if (kind == 2) col->printed_shapes = true;
    }

    if (src1->type != GGML_TYPE_F32) {
        fprintf(stderr, "Unexpected src1 type %d for %s\n", (int) src1->type, src0->name);
        exit(1);
    }

    const bool is_host = ggml_backend_buffer_is_host(src1->buffer);
    const uint8_t * s1_ptr = nullptr;
    if (!is_host) {
        size_t nb = ggml_nbytes(src1);
        col->tmp_src1.resize(nb);
        ggml_backend_tensor_get(src1, col->tmp_src1.data(), 0, nb);
        s1_ptr = col->tmp_src1.data();
    } else {
        s1_ptr = (const uint8_t *) src1->data;
    }

    size_t ids_nb = ggml_nbytes(ids);
    col->tmp_ids.resize(ids_nb);
    ggml_backend_tensor_get(ids, col->tmp_ids.data(), 0, ids_nb);
    const uint8_t * ids_ptr = col->tmp_ids.data();

    const int64_t n_tok = src1->ne[2];
    const int64_t n_ids = ids->ne[0];

    if (kind == 1) {
        // ffn_gate_exps: src1=[2048, 1, n_tok], ids=[8, n_tok]
        if (src1->ne[0] != N_EMBD || src1->ne[1] != 1 || n_ids != N_TOPK) {
            fprintf(stderr, "Unexpected gate shape [%lld,%lld,%lld] ids [%lld,%lld]\n",
                    (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2],
                    (long long) ids->ne[0], (long long) ids->ne[1]);
            exit(1);
        }
        col->tmp_fp16.resize((size_t) n_tok * N_EMBD);
        col->tmp_ids16.resize((size_t) n_tok * N_TOPK);
        #pragma omp parallel for schedule(static)
        for (int64_t r = 0; r < n_tok; ++r) {
            const float * x = (const float *) (s1_ptr + r * src1->nb[2]);
            ggml_fp16_t * dst = col->tmp_fp16.data() + r * N_EMBD;
            for (int j = 0; j < N_EMBD; ++j) {
                dst[j] = ggml_fp32_to_fp16(x[j]);
            }
            int16_t * id_dst = col->tmp_ids16.data() + r * N_TOPK;
            for (int k = 0; k < N_TOPK; ++k) {
                int32_t ex = *(const int32_t *) (ids_ptr + r * ids->nb[1] + k * ids->nb[0]);
                id_dst[k] = (int16_t) ex;
            }
        }
        if (fwrite(col->tmp_fp16.data(), sizeof(ggml_fp16_t), col->tmp_fp16.size(), col->f_X[layer]) != col->tmp_fp16.size() ||
            fwrite(col->tmp_ids16.data(), sizeof(int16_t), col->tmp_ids16.size(), col->f_ids[layer]) != col->tmp_ids16.size()) {
            fprintf(stderr, "Short write streaming activations/ids for layer %d\n", layer);
            exit(1);
        }
        col->total_tok_gate[layer] += n_tok;
    } else if (kind == 2) {
        // ffn_down_exps: src1=[512, 8, n_tok], ids=[8, n_tok]
        if (src1->ne[0] != N_FF || src1->ne[1] != N_TOPK || n_ids != N_TOPK) {
            fprintf(stderr, "Unexpected down shape [%lld,%lld,%lld] ids [%lld,%lld]\n",
                    (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2],
                    (long long) ids->ne[0], (long long) ids->ne[1]);
            exit(1);
        }
        // Group (row, k) pairs by expert id
        std::vector<std::pair<int32_t, int32_t>> by_exp[N_EXPERTS];
        for (int64_t r = 0; r < n_tok; ++r) {
            for (int k = 0; k < N_TOPK; ++k) {
                int32_t ex = *(const int32_t *) (ids_ptr + r * ids->nb[1] + k * ids->nb[0]);
                if (ex >= 0 && ex < N_EXPERTS) {
                    by_exp[ex].emplace_back((int32_t) r, k);
                }
            }
        }

        #pragma omp parallel for schedule(dynamic, 4)
        for (int e = 0; e < N_EXPERTS; ++e) {
            const auto & pairs = by_exp[e];
            if (pairs.empty()) continue;
            const int m = (int) pairs.size();
            const size_t base_e = (size_t) layer * N_EXPERTS + e;
            col->n_tok[base_e] += m;

            float * zmax = col->z_max.data() + base_e * N_FF;
            double * zabs = col->z_sum_abs.data() + base_e * N_FF;
            double * zsq  = col->z_sum_sq.data() + base_e * N_FF;

            // Pack contiguous Z_e [m, 512]
            std::vector<float> Z((size_t) m * N_FF);
            for (int t_i = 0; t_i < m; ++t_i) {
                int r = pairs[t_i].first;
                int k = pairs[t_i].second;
                const float * z = (const float *) (s1_ptr + (size_t) k * src1->nb[1] + (size_t) r * src1->nb[2]);
                float * dst = Z.data() + (size_t) t_i * N_FF;
                for (int j = 0; j < N_FF; ++j) {
                    float v = z[j];
                    dst[j] = v;
                    float av = fabsf(v);
                    if (av > zmax[j]) zmax[j] = av;
                    zabs[j] += (double) av;
                    zsq[j]  += (double) v * (double) v;
                }
            }

            // Accumulate upper triangle H_down[l, e] += Z^T @ Z in FP64
            double * H = col->H_down.data() + base_e * N_FF * N_FF;
            for (int i = 0; i < N_FF; ++i) {
                double * Hi = H + (size_t) i * N_FF;
                for (int t_i = 0; t_i < m; ++t_i) {
                    const float * Zt = Z.data() + (size_t) t_i * N_FF;
                    const double zi = (double) Zt[i];
                    for (int j = i; j < N_FF; ++j) {
                        Hi[j] += zi * (double) Zt[j];
                    }
                }
            }
        }
        col->total_tok_down[layer] += n_tok;
    }

    return true;
}

// Collect dense inputs in their native coordinates for W8A8 replay. Keep a
// bounded, evenly spaced sample across all chunks for each weight tensor.
struct DenseSamples {
    struct Rows {
        int64_t width = 0;
        int64_t seen  = 0;
        std::vector<float> data;
    };

    int64_t total = 0;
    int64_t limit = 0;
    std::map<std::string, Rows> samples;
    std::vector<uint8_t> scratch;

    static bool collect(ggml_tensor * t, bool ask, void * user) {
        auto & self = *static_cast<DenseSamples *>(user);
        if (t->op != GGML_OP_MUL_MAT || !self.total) {
            return false;
        }
        const auto * w = t->src[0];
        const auto * x = t->src[1];
        const char * suffix = strrchr(w->name, '.');
        if (!ggml_is_matrix(w) || !ggml_is_matrix(x) || x->type != GGML_TYPE_F32 ||
            w->ne[0] % 64 || w->ne[1] % 64 || w->ne[0] > 8192 || !ggml_is_contiguous_rows(x) ||
            strncmp(w->name, "blk.", 4) || !suffix || strcmp(suffix, ".weight") != 0) {
            return false;
        }
        if (ask) {
            return true;
        }
        auto & rows = self.samples[w->name];
        rows.width = x->ne[0];
        self.scratch.resize(ggml_nbytes(x));
        ggml_backend_tensor_get(x, self.scratch.data(), 0, self.scratch.size());
        for (int64_t i = 0; i < x->ne[1]; ++i, ++rows.seen) {
            if (rows.seen >= self.total ||
                (rows.seen + 1) * self.limit / self.total == rows.seen * self.limit / self.total) {
                continue;
            }
            const size_t first = rows.data.size();
            rows.data.resize(first + rows.width);
            memcpy(rows.data.data() + first, self.scratch.data() + i * x->nb[1], rows.width * sizeof(float));
        }
        return true;
    }

    bool save(const char * path) {
        if (samples.empty()) {
            fprintf(stderr, "No dense projections found\n");
            return false;
        }
        for (const auto & kv : samples) {
            const Rows & rows = kv.second;
            if (rows.seen != total || rows.data.size() != size_t(rows.width * limit) ||
                !std::all_of(rows.data.begin(), rows.data.end(), [](float v) { return std::isfinite(v); })) {
                fprintf(stderr, "Incomplete or non-finite dense inputs for %s\n", kv.first.c_str());
                return false;
            }
        }
        auto * ctx = ggml_init({ ggml_tensor_overhead() * samples.size(), nullptr, true });
        auto * file = gguf_init_empty();
        for (auto & kv : samples) {
            auto * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kv.second.width, limit);
            ggml_set_name(t, kv.first.c_str());
            t->data = kv.second.data.data();
            gguf_add_tensor(file, t);
        }
        FILE * f = fopen(path, "wbx");
        const bool created = f != nullptr;
        bool ok = created && gguf_write_to_file_ptr(file, f, false);
        if (f && fclose(f) != 0) {
            ok = false;
        }
        gguf_free(file);
        ggml_free(ctx);
        if (!ok) {
            if (created) {
                std::remove(path);
            }
            fprintf(stderr, "Cannot create %s (provide a new output path)\n", path);
        }
        return ok;
    }
};

static int parse_positive_int(const char * s, int fallback) {
    if (!s || !*s) return fallback;
    char * end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v <= 0 || v > 1000000000L) {
        return fallback;
    }
    return (int) v;
}

int main(int argc, char ** argv) {
    const bool all_rows = argc > 1 && strcmp(argv[argc - 1], "--all-rows") == 0;
    if (all_rows) {
        --argc;
    }
    const bool dense = argc >= 3 && !strcmp(argv[argc - 2], "--dense-rows");
    DenseSamples samples;
    if (dense) {
        samples.limit = parse_positive_int(argv[argc - 1], 0);
        argc -= 2;
    }
    const int max_chunks = argc > 4 ? parse_positive_int(argv[4], 0) : 400;
    const int chunk_len  = argc > 5 ? parse_positive_int(argv[5], 0) : 512;
    const int n_seq      = argc > 6 ? parse_positive_int(argv[6], 0) : 4;
    if (argc < 4 || argc > 7 || (dense && (!samples.limit || all_rows)) || !max_chunks || !chunk_len || !n_seq) {
        fprintf(stderr, "Usage: %s <model.gguf> <calib.txt> <out_dir|samples.gguf> "
                        "[max_chunks=400] [chunk_len=512] [n_seq=4] [--all-rows | --dense-rows N]\n", argv[0]);
        return 1;
    }
    const char * model_path = argv[1];
    const char * calib_path = argv[2];
    const char * out_dir    = argv[3];
    if (chunk_len > std::numeric_limits<int>::max() / n_seq) {
        fprintf(stderr, "Calibration batch is too large\n");
        return 1;
    }

    const char * omp_env = getenv("OMP_NUM_THREADS");
    int n_omp = parse_positive_int(omp_env, 16);
    if (n_omp < 1 || n_omp > 16) n_omp = 16;
    omp_set_num_threads(n_omp);
    llama_backend_init();

    // Load calibration text
    std::ifstream ifs(calib_path, std::ios::binary);
    if (!ifs) { fprintf(stderr, "Cannot open %s\n", calib_path); return 1; }
    std::stringstream ss;
    ss << ifs.rdbuf();
    std::string text = ss.str();
    printf("[INIT] Loaded calib text: %zu bytes\n", text.size());
    if (text.empty() || text.size() > (size_t) std::numeric_limits<int>::max() - 16) {
        fprintf(stderr, "Empty or oversized calibration text\n");
        llama_backend_free();
        return 1;
    }

    // Load model onto visible GPUs (split equally across all visible devices via CUDA_VISIBLE_DEVICES)
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    std::vector<float> tsplit(llama_max_devices(), 1.0f);
    mparams.tensor_split = tsplit.empty() ? nullptr : tsplit.data();

    auto t0 = std::chrono::steady_clock::now();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "Failed to load model\n"); return 1; }
    printf("[INIT] Model loaded in %.1fs\n",
           std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    // Tokenize
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(text.size() + 16);
    int n_tok_total = llama_tokenize(vocab, text.c_str(), (int) text.size(), tokens.data(), (int) tokens.size(), true, false);
    if (n_tok_total < 0 && n_tok_total != std::numeric_limits<int>::min()) {
        tokens.resize(-n_tok_total);
        n_tok_total = llama_tokenize(vocab, text.c_str(), (int) text.size(), tokens.data(), (int) tokens.size(), true, false);
    }
    // Collector::init opens output files for writing. Reject a failed or
    // incomplete corpus before it can replace a previous calibration.
    if (n_tok_total < chunk_len) {
        fprintf(stderr, "Need a complete calibration chunk of %d tokens (tokenizer returned %d)\n",
                chunk_len, n_tok_total);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    tokens.resize(n_tok_total);
    int total_chunks = n_tok_total / chunk_len;
    int run_chunks = std::min(total_chunks, max_chunks);
    printf("[INIT] Tokenized: %d tokens -> %d chunks of %d (running %d chunks = %d tokens, n_seq=%d)\n",
           n_tok_total, total_chunks, chunk_len, run_chunks, run_chunks * chunk_len, n_seq);
    fflush(stdout);

    Collector col;
    if (dense && samples.limit > (int64_t) run_chunks * chunk_len) {
        fprintf(stderr, "Need at least as many calibration tokens as requested rows\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    if (!dense && !col.init(out_dir)) {
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) (chunk_len * n_seq);
    cparams.n_batch = (uint32_t) (chunk_len * n_seq);
    cparams.n_ubatch = (uint32_t) (chunk_len * n_seq);
    cparams.n_seq_max = (uint32_t) n_seq;
    cparams.n_threads = n_omp;
    cparams.n_threads_batch = n_omp;
    cparams.cb_eval = dense ? DenseSamples::collect : eval_cb;
    cparams.cb_eval_user_data = dense ? static_cast<void *>(&samples) : static_cast<void *>(&col);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "Failed to create context\n"); return 1; }

    llama_batch batch = llama_batch_init(chunk_len * n_seq, 0, 1);

    col.active = !dense;
    samples.total = (int64_t) run_chunks * chunk_len;
    auto t_start = std::chrono::steady_clock::now();

    for (int c = 0; c < run_chunks; c += n_seq) {
        int cur_seq = std::min(n_seq, run_chunks - c);
        llama_memory_clear(llama_get_memory(ctx), true);
        batch.n_tokens = cur_seq * chunk_len;
        int idx = 0;
        for (int s = 0; s < cur_seq; ++s) {
            int offset = (c + s) * chunk_len;
            for (int p = 0; p < chunk_len; ++p) {
                batch.token[idx]     = tokens[offset + p];
                batch.pos[idx]       = p;
                batch.n_seq_id[idx]  = 1;
                batch.seq_id[idx][0] = s;
                // Qwen4 selects output rows before the final MoE. Requesting every
                // logit keeps the last layer's calibration corpus at full size.
                batch.logits[idx]    = dense || all_rows || p == chunk_len - 1;
                idx++;
            }
        }
        int rc = llama_decode(ctx, batch);
        if (rc != 0) {
            fprintf(stderr, "llama_decode failed with rc=%d at chunk %d\n", rc, c);
            return 1;
        }
        int done = c + cur_seq;
        if (done % (int64_t(n_seq) * 5) == 0 || done == run_chunks) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            double eta = elapsed * (run_chunks - done) / std::max(done, 1);
            printf("[PROG] %d/%d chunks (%d tok) | %.1fs elapsed | ETA %.1fs\n",
                   done, run_chunks, done * chunk_len, elapsed, eta);
            fflush(stdout);
        }
    }

    col.active = false;
    if (all_rows) {
        const int64_t expected = (int64_t) run_chunks * chunk_len;
        for (int layer = 0; layer < N_LAYERS; ++layer) {
            if (col.total_tok_gate[layer] != expected || col.total_tok_down[layer] != expected) {
                fprintf(stderr, "Incomplete calibration at layer %d: gate=%lld down=%lld expected=%lld\n",
                        layer, (long long) col.total_tok_gate[layer], (long long) col.total_tok_down[layer],
                        (long long) expected);
                return 1;
            }
        }
    }
    printf("[SAVE] Writing calibration data...\n");
    fflush(stdout);
    const bool ok = dense ? samples.save(out_dir) : col.finalize();

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
