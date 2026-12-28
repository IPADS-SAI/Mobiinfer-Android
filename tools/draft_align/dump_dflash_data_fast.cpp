// Fast hidden-state (htap) and top-K target logit dumper for DFlash / DSpark
// quantization-drift alignment training.
//
// Reads a packed token-sequence binary file (<in-bin>) produced by
// rollout_and_dump_fast.py, runs forward passes through the exact target GGUF
// via libllama, verifies optional greedy top-1 token parity, and writes:
//   <out-prefix>.htap.f16        [total_tokens, n_tap_layers * n_embd] fp16
//   <out-prefix>.topk_ids.i32    [total_tokens, topk] int32   (if topk > 0)
//   <out-prefix>.topk_logits.f16 [total_tokens, topk] fp16    (if topk > 0)
//   <out-prefix>.meta.json       metadata JSON

#include "llama.h"
#include "llama-ext.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s --model <gguf> --in-bin <path> --out-prefix <path> [options]\n"
        "\n"
        "Options:\n"
        "  --model <gguf>         Target quantized GGUF model (required)\n"
        "  --in-bin <path>        Input packed token sequence binary (required)\n"
        "  --out-prefix <path>    Output file prefix (required)\n"
        "  --layers <csv>         Comma-separated 0-based tap layer IDs (default: 20,24,28,32,36)\n"
        "  --topk <int>           Number of top target logits per token, 0..64 (0 disables, default: 16)\n"
        "  --n-ctx <int>          Context window size (default: 4096)\n"
        "  --n-batch <int>        Batch / ubatch size (default: 1024)\n"
        "  --n-gpu-layers <int>   Number of GPU layers to offload (default: 99)\n"
        "  --threads <int>        CPU threads for eval and OpenMP postprocessing (default: 16)\n"
        "  --no-verify            Skip top-1 greedy verification printouts\n"
        "  -h, --help             Show this help message and exit\n",
        prog);
}

static bool parse_layers_csv(const std::string & csv, std::vector<uint32_t> & out) {
    out.clear();
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) {
            return false;
        }
        char * end = nullptr;
        unsigned long val = std::strtoul(tok.c_str(), &end, 10);
        if (end == tok.c_str() || *end != '\0' || val > 10000UL) {
            return false;
        }
        out.push_back(static_cast<uint32_t>(val));
    }
    return !out.empty();
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string in_bin;
    std::string out_prefix;
    std::string layers_csv = "20,24,28,32,36";
    int n_ctx = 4096;
    int n_batch = 1024;
    int n_gpu_layers = 99;
    int n_threads = 16;
    int topk = 16;
    bool verify = true;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--model" && i + 1 < argc) {
            model_path = argv[++i];
        } else if (a == "--in-bin" && i + 1 < argc) {
            in_bin = argv[++i];
        } else if (a == "--out-prefix" && i + 1 < argc) {
            out_prefix = argv[++i];
        } else if (a == "--layers" && i + 1 < argc) {
            layers_csv = argv[++i];
        } else if (a == "--n-ctx" && i + 1 < argc) {
            n_ctx = std::atoi(argv[++i]);
        } else if (a == "--n-batch" && i + 1 < argc) {
            n_batch = std::atoi(argv[++i]);
        } else if (a == "--n-gpu-layers" && i + 1 < argc) {
            n_gpu_layers = std::atoi(argv[++i]);
        } else if (a == "--threads" && i + 1 < argc) {
            n_threads = std::atoi(argv[++i]);
        } else if (a == "--topk" && i + 1 < argc) {
            topk = std::atoi(argv[++i]);
        } else if (a == "--no-verify") {
            verify = false;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", a.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty() || in_bin.empty() || out_prefix.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    std::vector<uint32_t> tap_layers;
    if (!parse_layers_csv(layers_csv, tap_layers)) {
        std::fprintf(stderr, "Invalid --layers value: %s\n", layers_csv.c_str());
        return 1;
    }
    if (topk < 0 || topk > 64) {
        std::fprintf(stderr, "Invalid --topk value: %d (must be in 0..64)\n", topk);
        return 1;
    }
    if (n_ctx <= 0 || n_batch <= 0 || n_threads <= 0) {
        std::fprintf(stderr, "Invalid positive integer option: n_ctx=%d n_batch=%d threads=%d\n",
                     n_ctx, n_batch, n_threads);
        return 1;
    }

#ifdef _OPENMP
    omp_set_num_threads(n_threads);
#endif

    // Read sequences: int32 n_seqs; for each: int32 len, int32[len] tokens
    FILE * fin = std::fopen(in_bin.c_str(), "rb");
    if (!fin) {
        std::fprintf(stderr, "Failed to open input binary: %s\n", in_bin.c_str());
        return 1;
    }
    int32_t n_seqs = 0;
    if (std::fread(&n_seqs, sizeof(int32_t), 1, fin) != 1 || n_seqs < 0) {
        std::fprintf(stderr, "Failed to read sequence count from %s\n", in_bin.c_str());
        std::fclose(fin);
        return 1;
    }
    std::vector<std::vector<int32_t>> seqs(static_cast<size_t>(n_seqs));
    int64_t total_tokens = 0;
    for (int32_t s = 0; s < n_seqs; s++) {
        int32_t len = 0;
        if (std::fread(&len, sizeof(int32_t), 1, fin) != 1 || len < 0) {
            std::fprintf(stderr, "Failed to read length for seq %d\n", s);
            std::fclose(fin);
            return 1;
        }
        seqs[s].resize(static_cast<size_t>(len));
        if (len > 0 && std::fread(seqs[s].data(), sizeof(int32_t), static_cast<size_t>(len), fin) != static_cast<size_t>(len)) {
            std::fprintf(stderr, "Failed to read tokens for seq %d\n", s);
            std::fclose(fin);
            return 1;
        }
        total_tokens += len;
    }
    std::fclose(fin);

    std::fprintf(stderr, "Loaded %d sequences, %lld total tokens, %zu tap layers (%s)\n",
                 n_seqs, (long long) total_tokens, tap_layers.size(), layers_csv.c_str());

    ggml_backend_load_all();
    llama_backend_init();

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "Failed to load model: %s\n", model_path.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd = llama_model_n_embd(model);
    const int n_layer = llama_model_n_layer(model);
    const int n_tap = static_cast<int>(tap_layers.size());
    const int n_enc = n_embd * n_tap;

    if (n_vocab <= 0 || n_embd <= 0 || n_layer <= 0) {
        std::fprintf(stderr, "Invalid model dimensions: n_vocab=%d n_embd=%d n_layer=%d\n",
                     n_vocab, n_embd, n_layer);
        llama_model_free(model);
        return 1;
    }

    for (uint32_t lid : tap_layers) {
        if (static_cast<int>(lid) >= n_layer) {
            std::fprintf(stderr, "Tap layer %u out of range for model with %d layers\n", lid, n_layer);
            llama_model_free(model);
            return 1;
        }
    }
    if (topk > n_vocab) {
        topk = n_vocab;
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_batch;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create llama_context\n");
        llama_model_free(model);
        return 1;
    }

    for (uint32_t lid : tap_layers) {
        llama_set_embeddings_layer_inp(ctx, lid, true);
    }

    std::string htap_path = out_prefix + ".htap.f16";
    std::string tkid_path = out_prefix + ".topk_ids.i32";
    std::string tklg_path = out_prefix + ".topk_logits.f16";
    std::string meta_path = out_prefix + ".meta.json";

    FILE * f_htap = std::fopen(htap_path.c_str(), "wb");
    FILE * f_tkid = (topk > 0) ? std::fopen(tkid_path.c_str(), "wb") : nullptr;
    FILE * f_tklg = (topk > 0) ? std::fopen(tklg_path.c_str(), "wb") : nullptr;
    if (!f_htap || (topk > 0 && (!f_tkid || !f_tklg))) {
        std::fprintf(stderr, "Failed to open output files under prefix: %s\n", out_prefix.c_str());
        if (f_htap) std::fclose(f_htap);
        if (f_tkid) std::fclose(f_tkid);
        if (f_tklg) std::fclose(f_tklg);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    // Large buffered output streams to minimize write syscalls
    static std::vector<char> buf_htap(16 << 20);
    static std::vector<char> buf_tkid(4 << 20);
    static std::vector<char> buf_tklg(4 << 20);
    std::setvbuf(f_htap, buf_htap.data(), _IOFBF, buf_htap.size());
    if (f_tkid) std::setvbuf(f_tkid, buf_tkid.data(), _IOFBF, buf_tkid.size());
    if (f_tklg) std::setvbuf(f_tklg, buf_tklg.data(), _IOFBF, buf_tklg.size());

    // Double-buffered async host write/postprocess buffers
    std::vector<ggml_fp16_t> htap_buf[2];
    std::vector<int32_t> tkid_buf[2];
    std::vector<ggml_fp16_t> tklg_buf[2];
    std::vector<float> logits_copy[2];
    std::vector<float> layer_copy[2];
    int cur_buf = 0;

    std::thread writer_thread;
    bool writer_busy = false;
    bool io_error = false;
    auto wait_writer = [&]() {
        if (writer_busy && writer_thread.joinable()) {
            writer_thread.join();
            writer_busy = false;
        }
    };

    llama_batch batch = llama_batch_init(n_batch, 0, 1);

    auto t0 = std::chrono::steady_clock::now();
    int64_t done_tokens = 0;
    int64_t verify_hit = 0, verify_tot = 0;
    std::vector<int64_t> seq_offsets(static_cast<size_t>(n_seqs), 0);

    for (int32_t s = 0; s < n_seqs; s++) {
        const auto & toks = seqs[s];
        const int L = static_cast<int>(toks.size());
        if (L > n_ctx) {
            wait_writer();
            std::fprintf(stderr, "Sequence %d length %d exceeds --n-ctx %d\n", s, L, n_ctx);
            llama_batch_free(batch);
            std::fclose(f_htap);
            if (f_tkid) std::fclose(f_tkid);
            if (f_tklg) std::fclose(f_tklg);
            llama_free(ctx);
            llama_model_free(model);
            return 1;
        }
        seq_offsets[s] = done_tokens;

        llama_memory_clear(llama_get_memory(ctx), true);

        for (int pos = 0; pos < L; pos += n_batch) {
            const int n = std::min(n_batch, L - pos);
            batch.n_tokens = n;
            for (int i = 0; i < n; i++) {
                batch.token[i]     = toks[pos + i];
                batch.pos[i]       = pos + i;
                batch.n_seq_id[i]  = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i]    = (topk > 0) ? 1 : 0;
            }
            if (llama_decode(ctx, batch) != 0) {
                wait_writer();
                std::fprintf(stderr, "llama_decode failed at seq=%d pos=%d\n", s, pos);
                llama_batch_free(batch);
                std::fclose(f_htap);
                if (f_tkid) std::fclose(f_tkid);
                if (f_tklg) std::fclose(f_tklg);
                llama_free(ctx);
                llama_model_free(model);
                return 1;
            }

            // Wait for any previous write using cur_buf before overwriting it
            wait_writer();

            const int b = cur_buf;
            cur_buf ^= 1;

            // Fast memcpy of tapped layer hidden states out of llama_context
            layer_copy[b].resize(static_cast<size_t>(n) * static_cast<size_t>(n_enc));
            for (int k = 0; k < n_tap; k++) {
                const float * ptr = llama_get_embeddings_layer_inp(ctx, tap_layers[k]);
                if (!ptr) {
                    std::fprintf(stderr, "NULL layer_inp pointer for layer %u\n", tap_layers[k]);
                    llama_batch_free(batch);
                    std::fclose(f_htap);
                    if (f_tkid) std::fclose(f_tkid);
                    if (f_tklg) std::fclose(f_tklg);
                    llama_free(ctx);
                    llama_model_free(model);
                    return 1;
                }
                std::memcpy(layer_copy[b].data() + static_cast<size_t>(k) * n * n_embd,
                            ptr,
                            static_cast<size_t>(n) * n_embd * sizeof(float));
            }

            // Copy logits while they are live in ctx (only when topk > 0)
            if (topk > 0) {
                logits_copy[b].resize(static_cast<size_t>(n) * static_cast<size_t>(n_vocab));
                const float * lg0 = llama_get_logits_ith(ctx, 0);
                if (!lg0) {
                    std::fprintf(stderr, "NULL logits pointer at seq=%d pos=%d\n", s, pos);
                    llama_batch_free(batch);
                    std::fclose(f_htap);
                    std::fclose(f_tkid);
                    std::fclose(f_tklg);
                    llama_free(ctx);
                    llama_model_free(model);
                    return 1;
                }
                std::memcpy(logits_copy[b].data(), lg0,
                            static_cast<size_t>(n) * n_vocab * sizeof(float));
            }

            // Quick spot-check verification on the first 5 sequences
            if (verify && topk > 0 && s < 5) {
                for (int i = 0; i < n; i++) {
                    if (pos + i + 1 < L) {
                        const float * lg = logits_copy[b].data() + static_cast<size_t>(i) * n_vocab;
                        int best = 0;
                        float bv = lg[0];
                        for (int v = 1; v < n_vocab; v++) {
                            if (lg[v] > bv) {
                                bv = lg[v];
                                best = v;
                            }
                        }
                        if (best == toks[pos + i + 1]) {
                            verify_hit++;
                        }
                        verify_tot++;
                    }
                }
            }

            // Background OpenMP thread: interleave htap -> fp16, compute top-K, and write to disk
            writer_busy = true;
            writer_thread = std::thread([&, b, n]() {
                auto & hb = htap_buf[b];
                auto & ib = tkid_buf[b];
                auto & lb = tklg_buf[b];
                hb.resize(static_cast<size_t>(n) * static_cast<size_t>(n_enc));
                if (topk > 0) {
                    ib.resize(static_cast<size_t>(n) * static_cast<size_t>(topk));
                    lb.resize(static_cast<size_t>(n) * static_cast<size_t>(topk));
                }

                const float * lc = layer_copy[b].data();
                const float * lg_all = logits_copy[b].data();

                #pragma omp parallel for schedule(static)
                for (int i = 0; i < n; i++) {
                    ggml_fp16_t * dst_h = hb.data() + static_cast<size_t>(i) * n_enc;
                    for (int k = 0; k < n_tap; k++) {
                        const float * src = lc + (static_cast<size_t>(k) * n + i) * n_embd;
                        ggml_fp32_to_fp16_row(src, dst_h + static_cast<size_t>(k) * n_embd, n_embd);
                    }

                    if (topk > 0) {
                        const float * lg = lg_all + static_cast<size_t>(i) * n_vocab;
                        // Maintain a sorted top-K buffer (for small K <= 32, a linear scan with
                        // min-threshold rejection is much faster than a heap on n_vocab ~ 250k).
                        std::pair<float, int32_t> top[64];
                        const int K = std::min(topk, 64);
                        float min_v = -1e30f;
                        int min_idx = 0;
                        for (int j = 0; j < K; j++) {
                            top[j] = { lg[j], j };
                            if (j == 0 || lg[j] < min_v) {
                                min_v = lg[j];
                                min_idx = j;
                            }
                        }
                        for (int v = K; v < n_vocab; v++) {
                            const float val = lg[v];
                            if (val > min_v) {
                                top[min_idx] = { val, v };
                                min_v = top[0].first;
                                min_idx = 0;
                                for (int j = 1; j < K; j++) {
                                    if (top[j].first < min_v) {
                                        min_v = top[j].first;
                                        min_idx = j;
                                    }
                                }
                            }
                        }
                        std::sort(top, top + K, [](const auto & x, const auto & y) {
                            return x.first > y.first;
                        });
                        int32_t * di = ib.data() + static_cast<size_t>(i) * topk;
                        ggml_fp16_t * dl = lb.data() + static_cast<size_t>(i) * topk;
                        for (int j = 0; j < K; j++) {
                            di[j] = top[j].second;
                            dl[j] = ggml_fp32_to_fp16(top[j].first);
                        }
                    }
                }

                if (std::fwrite(hb.data(), sizeof(ggml_fp16_t), hb.size(), f_htap) != hb.size()) {
                    io_error = true;
                }
                if (topk > 0) {
                    if (std::fwrite(ib.data(), sizeof(int32_t), ib.size(), f_tkid) != ib.size() ||
                        std::fwrite(lb.data(), sizeof(ggml_fp16_t), lb.size(), f_tklg) != lb.size()) {
                        io_error = true;
                    }
                }
            });
        }

        done_tokens += L;
        if ((s + 1) % 25 == 0 || s + 1 == n_seqs) {
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::fprintf(stderr, "  [%d/%d] tokens=%lld (%.1f tok/s, %.1fs)\n",
                         s + 1, n_seqs, (long long) done_tokens, done_tokens / std::max(dt, 1e-6), dt);
        }
    }

    wait_writer();
    if (std::fclose(f_htap) != 0) io_error = true;
    if (f_tkid && std::fclose(f_tkid) != 0) io_error = true;
    if (f_tklg && std::fclose(f_tklg) != 0) io_error = true;

    if (io_error) {
        std::fprintf(stderr, "I/O write error occurred while dumping files under %s\n", out_prefix.c_str());
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    if (verify && verify_tot > 0) {
        std::fprintf(stderr, "VERIFY first 5 seqs top-1 match: %lld / %lld (%.2f%%)\n",
                     (long long) verify_hit, (long long) verify_tot, 100.0 * verify_hit / verify_tot);
    }

    FILE * fm = std::fopen(meta_path.c_str(), "w");
    if (!fm) {
        std::fprintf(stderr, "Failed to write metadata file: %s\n", meta_path.c_str());
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }
    std::fprintf(fm, "{\"n_seqs\": %d, \"total_tokens\": %lld, \"n_embd\": %d, \"n_enc\": %d, \"n_vocab\": %d, \"topk\": %d, \"layers\": [",
                 n_seqs, (long long) total_tokens, n_embd, n_enc, n_vocab, topk);
    for (size_t k = 0; k < tap_layers.size(); k++) {
        std::fprintf(fm, "%s%u", k ? ", " : "", tap_layers[k]);
    }
    std::fprintf(fm, "], \"offsets\": [");
    for (int32_t s = 0; s < n_seqs; s++) {
        std::fprintf(fm, "%s%lld", s ? "," : "", (long long) seq_offsets[s]);
    }
    std::fprintf(fm, "], \"lens\": [");
    for (int32_t s = 0; s < n_seqs; s++) {
        std::fprintf(fm, "%s%zu", s ? "," : "", seqs[s].size());
    }
    std::fprintf(fm, "]}\n");
    const bool meta_err = std::ferror(fm) != 0;
    if (std::fclose(fm) != 0 || meta_err) {
        std::fprintf(stderr, "Failed to flush/close metadata file: %s\n", meta_path.c_str());
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        return 1;
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
