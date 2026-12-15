#include "q4-rs-probe.h"

#include "llama.h"
#include "log.h"
#include "q4-sha256.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

struct probe_case {
    std::string id;
    std::string kind; // "batch", "rollback", "chain"
    int H = 0;
    int L = 0;
    int D = 0;
    std::vector<int> chain;
};

struct probe_stats {
    double max_diff = 0.0;
    double rms_diff = 0.0;
    int argmax_a = -1;
    int argmax_b = -1;
    int nonfinite = 0;
    std::string top5;
};

static bool starts_with(const std::string & s, const std::string & prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

static std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return (char) std::tolower(c);
    });
    return s;
}

static std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= s.size()) {
        const size_t comma = s.find(',', start);
        std::string item = s.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        while (!item.empty() && std::isspace((unsigned char) item.front())) item.erase(item.begin());
        while (!item.empty() && std::isspace((unsigned char) item.back()))  item.pop_back();
        if (!item.empty()) out.push_back(item);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

static llama_token probe_token(int i, int n_vocab) {
    static const llama_token seed[] = {
        1212, 374, 264, 1296, 13, 220, 198, 323, 279, 389, 1212, 374,
    };
    if (i >= 0 && i < (int) (sizeof(seed) / sizeof(seed[0]))) {
        return (llama_token) ((int64_t) seed[i] % n_vocab);
    }
    return (llama_token) (((int64_t) i * 131 + 1212) % (n_vocab > 1 ? n_vocab - 1 : 1) + (n_vocab > 1 ? 1 : 0));
}

static bool reset_sequence(llama_context * ctx) {
    return llama_memory_seq_rm(llama_get_memory(ctx), 0, 0, -1);
}

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens,
                          llama_pos pos0, bool logits_last) {
    if (tokens.empty()) return true;
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    batch.n_tokens = (int32_t) tokens.size();
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = pos0 + i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (logits_last && i == batch.n_tokens - 1) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    return rc == 0;
}

static bool decode_history(llama_context * ctx, int H, int n_vocab, int n_ubatch) {
    int done = 0;
    const int chunk_max = std::max(1, n_ubatch);
    while (done < H) {
        const int n = std::min(chunk_max, H - done);
        std::vector<llama_token> chunk;
        chunk.reserve(n);
        for (int i = 0; i < n; ++i) chunk.push_back(probe_token(done + i, n_vocab));
        if (!decode_tokens(ctx, chunk, done, false)) return false;
        done += n;
    }
    return true;
}

static bool decode_reference_prefix(llama_context * ctx, int H, int L, int ref_width,
                                    int n_vocab, int n_ubatch) {
    int done = 0;
    const int chunk_max = std::max(1, std::min(ref_width, n_ubatch));
    while (done < L) {
        const int n = std::min(chunk_max, L - done);
        std::vector<llama_token> chunk;
        chunk.reserve(n);
        for (int i = 0; i < n; ++i) chunk.push_back(probe_token(H + done + i, n_vocab));
        if (!decode_tokens(ctx, chunk, H + done, false)) return false;
        done += n;
    }
    return true;
}

static bool decode_continuation(llama_context * ctx, int pos, int n_vocab) {
    const llama_token c = probe_token(4, n_vocab); // 13 in the fixed handoff prefix
    const std::vector<llama_token> one = { c };
    return decode_tokens(ctx, one, pos, true);
}

static std::vector<float> copy_logits(llama_context * ctx, int n_vocab) {
    const float * p = llama_get_logits_ith(ctx, -1);
    if (p == nullptr) return {};
    return std::vector<float>(p, p + n_vocab);
}

static probe_stats compare_logits(const std::vector<float> & a, const std::vector<float> & b) {
    probe_stats st;
    if (a.empty() || b.empty() || a.size() != b.size()) {
        st.nonfinite = -1;
        return st;
    }

    double sq = 0.0;
    int argmax_a = 0;
    int argmax_b = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++st.nonfinite;
            continue;
        }
        const double d = (double) a[i] - (double) b[i];
        st.max_diff = std::max(st.max_diff, std::abs(d));
        sq += d * d;
        if (a[i] > a[argmax_a]) argmax_a = (int) i;
        if (b[i] > b[argmax_b]) argmax_b = (int) i;
    }
    st.rms_diff = std::sqrt(sq / (double) a.size());
    st.argmax_a = argmax_a;
    st.argmax_b = argmax_b;

    std::vector<int> idx(a.size());
    std::iota(idx.begin(), idx.end(), 0);
    const size_t top_n = std::min<size_t>(5, idx.size());
    auto sort_key = [&](int i) {
        const float v = a[(size_t) i];
        return std::isfinite(v) ? v : -std::numeric_limits<float>::infinity();
    };
    std::partial_sort(idx.begin(), idx.begin() + top_n, idx.end(), [&](int i, int j) {
        return sort_key(i) > sort_key(j);
    });
    std::string top;
    for (size_t i = 0; i < top_n; ++i) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s%d:%.9g", i == 0 ? "" : ",", idx[i], (double) a[(size_t) idx[i]]);
        top += buf;
    }
    st.top5 = top;
    return st;
}

static std::string env_or_na(const char * name) {
    const char * v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? std::string(v) : std::string("n/a");
}

class probe_log {
public:
    probe_log(std::ofstream * file, std::string model, std::string apk_sha, std::string model_sha)
        : file(file), model(std::move(model)), apk_sha(std::move(apk_sha)), model_sha(std::move(model_sha)) {}

    void line(const std::string & s) {
        LOG_INF("%s\n", s.c_str());
        if (file != nullptr && file->is_open()) {
            (*file) << s << "\n";
            file->flush();
        }
    }

    std::string common_fields() const {
        return "model=" + model + " apk_sha=" + apk_sha + " model_sha=" + model_sha;
    }

private:
    std::ofstream * file;
    std::string model;
    std::string apk_sha;
    std::string model_sha;
};

static std::vector<probe_case> build_cases() {
    std::vector<probe_case> cases;
    cases.push_back({"A1-repeat",  "batch", 0, 4, 0, {}});
    cases.push_back({"A2-batch4",  "batch", 0, 4, 0, {}});
    cases.push_back({"A5-batch8",  "batch", 0, 8, 0, {}});

    // B: retained length x rollback depth, no history.
    for (int L = 2; L <= 4; ++L) {
        for (int D = 1; D <= 3; ++D) {
            cases.push_back({"B-L" + std::to_string(L) + "D" + std::to_string(D),
                             "rollback", 0, L, D, {}});
        }
    }

    // C: the same grid, but selected by the n_rs_seq launch property.  D > n
    // is skipped at run time and recorded in the log.
    for (int L : {2, 4}) {
        for (int D = 1; D <= 4; ++D) {
            cases.push_back({"C-L" + std::to_string(L) + "D" + std::to_string(D),
                             "rollback", 0, L, D, {}});
        }
    }

    // D: history length sweep; H=0 is covered by B.
    for (int H : {8, 32, 128}) {
        for (int L : {2, 4}) {
            for (int D : {1, 3}) {
                cases.push_back({"D-H" + std::to_string(H) + "L" + std::to_string(L) + "D" + std::to_string(D),
                                 "rollback", H, L, D, {}});
            }
        }
    }

    // E: consecutive partial rejects.  Each round decodes retained(1)+D,
    // rolls back D, decodes the continuation, then advances the prefix.
    cases.push_back({"E-S1", "chain", 0, 1, 0, {3, 2, 1, 3, 2, 1}});
    cases.push_back({"E-S2", "chain", 0, 1, 0, {3, 3, 3, 3, 3, 3, 3, 3}});
    return cases;
}

static bool case_matches(const probe_case & c, const std::vector<std::string> & selectors) {
    if (selectors.empty()) return true;
    for (const auto & sel : selectors) {
        if (sel == "all" || sel == "full") return true;
        if (c.id == sel) return true;
        if (sel.size() == 1 && !c.id.empty() && c.id[0] == sel[0]) return true;
        if (starts_with(c.id, sel + "-")) return true;
    }
    return false;
}

static std::vector<int> default_refs(const probe_case & c) {
    if (c.kind == "rollback" && c.L > 1) return {1, c.L};
    return {1};
}

static std::vector<int> parse_refs(const probe_case & c) {
    const char * env = std::getenv("LLAMA_Q4_PROBE_REFS");
    if (env == nullptr || *env == '\0') return default_refs(c);
    std::vector<int> refs;
    for (const auto & item : split_csv(env)) {
        int w = 0;
        if (item == "L" || item == "l") w = c.L;
        else w = std::atoi(item.c_str());
        if (w >= 1 && w <= std::max(1, c.L) && std::find(refs.begin(), refs.end(), w) == refs.end()) {
            refs.push_back(w);
        }
    }
    if (refs.empty()) refs = default_refs(c);
    return refs;
}

static bool probe_enabled() {
    const char * p = std::getenv("LLAMA_Q4_PROBE");
    if (p == nullptr || *p == '\0') return false;
    return std::strcmp(p, "0") != 0;
}

static std::vector<std::string> probe_selectors() {
    const char * p = std::getenv("LLAMA_Q4_PROBE_CASES");
    if (p == nullptr || *p == '\0') return {};
    std::vector<std::string> out = split_csv(p);
    if (out.size() == 1 && (out[0] == "smoke" || out[0] == "all" || out[0] == "full")) {
        return out;
    }
    return out;
}

} // namespace

int q4_rs_probe_run(llama_model * model, llama_context * ctx, const char * model_path) {
    if (model == nullptr || ctx == nullptr || model_path == nullptr) return 0;
    if (!probe_enabled()) return 0;

    const std::string path = model_path;
    const std::string base = lower(std::filesystem::path(path).filename().string());
    if (base.find("qwen4") == std::string::npos) {
        LOG_INF("%s: q4 probe skipped: model '%s' is not a Qwen4 model\n", __func__, path.c_str());
        return 0;
    }

    const auto * vocab = llama_model_get_vocab(model);
    const int n_vocab = (int) llama_vocab_n_tokens(vocab);
    const uint32_t n_rs_seq = llama_n_rs_seq(ctx);
    const int n_ubatch = (int) llama_n_ubatch(ctx);
    const int n_ctx = (int) llama_n_ctx(ctx);
    const std::string path_kind = n_rs_seq > 0 ? "rs" : "checkpoint";

    if (n_vocab <= 0 || n_ubatch <= 0 || n_ctx <= 0) {
        LOG_INF("%s: q4 probe skipped: invalid context geometry n_vocab=%d n_ubatch=%d n_ctx=%d\n",
                __func__, n_vocab, n_ubatch, n_ctx);
        return 0;
    }

    struct stat st = {};
    const bool have_stat = ::stat(path.c_str(), &st) == 0;

    std::ofstream probe_file;
    const std::filesystem::path p(path);
    const std::filesystem::path dir = p.parent_path();
    if (!dir.empty()) {
        const std::string log_path = (dir / "q4-probe.log").string();
        probe_file.open(log_path, std::ios::out | std::ios::app);
    }

    probe_log log(&probe_file, path, env_or_na("LLAMA_Q4_APK_SHA256"), env_or_na("LLAMA_Q4_MODEL_SHA256"));

    char header[512];
    std::snprintf(header, sizeof(header),
                  "q4-probe begin: n_ctx=%d n_batch=%u n_ubatch=%d n_rs_seq=%u path=%s n_vocab=%d "
                  "model_bytes=%lld model_mtime=%lld",
                  n_ctx, llama_n_batch(ctx), n_ubatch, n_rs_seq, path_kind.c_str(), n_vocab,
                  have_stat ? (long long) st.st_size : -1LL,
                  have_stat ? (long long) st.st_mtime : -1LL);
    log.line(std::string(header) + " " + log.common_fields());

    auto cases = build_cases();
    auto selectors = probe_selectors();
    if (selectors.size() == 1 && selectors[0] == "smoke") {
        selectors = {"A1", "A2", "A5", "B-L2D3", "B-L3D3", "B-L4D3", "D-H32L2D1", "D-H128L4D1", "E-S1"};
    }
    if (selectors.size() == 1 && (selectors[0] == "all" || selectors[0] == "full")) {
        selectors.clear();
    }

    std::vector<probe_case> selected;
    for (const auto & c : cases) {
        if (case_matches(c, selectors)) selected.push_back(c);
    }
    if (const char * max_cases = std::getenv("LLAMA_Q4_PROBE_MAX_CASES")) {
        const int n_max = std::atoi(max_cases);
        if (n_max > 0 && (int) selected.size() > n_max) selected.resize((size_t) n_max);
    }

    const bool do_repeat = [] {
        const char * p = std::getenv("LLAMA_Q4_PROBE_REPEAT");
        return !(p != nullptr && *p != '\0' && std::strcmp(p, "0") == 0);
    }();

    LOG_INF("%s: q4 probe start: cases=%zu n_rs_seq=%u path=%s repeat=%d\n",
            __func__, selected.size(), n_rs_seq, path_kind.c_str(), do_repeat ? 1 : 0);

    int attempted = 0;
    for (const auto & c : selected) {
        if ((c.kind == "rollback" || c.kind == "chain") && n_rs_seq == 0) {
            log.line("rs-probe id=" + c.id + " kind=" + c.kind + " H=" + std::to_string(c.H) +
                     " L=" + std::to_string(c.L) + " D=" + std::to_string(c.D) +
                     " n_rs_seq=" + std::to_string(n_rs_seq) + " path=" + path_kind +
                     " skip=no_rs " + log.common_fields());
            continue;
        }
        if (c.kind == "rollback" && c.D > (int) n_rs_seq) {
            log.line("rs-probe id=" + c.id + " kind=" + c.kind + " H=" + std::to_string(c.H) +
                     " L=" + std::to_string(c.L) + " D=" + std::to_string(c.D) +
                     " n_rs_seq=" + std::to_string(n_rs_seq) + " path=" + path_kind +
                     " skip=D_gt_n_rs_seq " + log.common_fields());
            continue;
        }
        if (c.kind == "chain") {
            const int max_d = *std::max_element(c.chain.begin(), c.chain.end());
            if (max_d > (int) n_rs_seq) {
                log.line("rs-probe id=" + c.id + " kind=" + c.kind + " n_rs_seq=" + std::to_string(n_rs_seq) +
                         " path=" + path_kind + " skip=maxD_gt_n_rs_seq " + log.common_fields());
                continue;
            }
        }

        if (c.kind == "chain") {
            std::vector<llama_token> prefix;
            for (size_t round = 0; round < c.chain.size(); ++round) {
                const int d = c.chain[round];
                const int retained = c.L;
                std::vector<float> test1, test2, ref;
                bool ok = true;

                for (int repeat = 0; repeat < (do_repeat ? 2 : 1) && ok; ++repeat) {
                    if (!reset_sequence(ctx)) { ok = false; break; }
                    // Accepted prefix from the previous rounds.
                    if (!prefix.empty() && !decode_tokens(ctx, prefix, 0, false)) { ok = false; break; }
                    std::vector<llama_token> block;
                    for (int i = 0; i < retained + d; ++i) {
                        block.push_back(probe_token((int) prefix.size() + i, n_vocab));
                    }
                    if (!decode_tokens(ctx, block, (llama_pos) prefix.size(), false)) { ok = false; break; }
                    if (!llama_memory_seq_rm(llama_get_memory(ctx), 0,
                                             (llama_pos) (prefix.size() + retained), -1)) {
                        ok = false; break;
                    }
                    if (!decode_continuation(ctx, (int) prefix.size() + retained, n_vocab)) { ok = false; break; }
                    auto out = copy_logits(ctx, n_vocab);
                    if (out.empty()) { ok = false; break; }
                    if (repeat == 0) test1 = std::move(out); else test2 = std::move(out);
                }

                if (ok) {
                    if (!reset_sequence(ctx)) { ok = false; }
                }
                if (ok) {
                    if (!prefix.empty() && !decode_tokens(ctx, prefix, 0, false)) { ok = false; }
                }
                if (ok) {
                    std::vector<llama_token> keep;
                    for (int i = 0; i < retained; ++i) keep.push_back(probe_token((int) prefix.size() + i, n_vocab));
                    if (!decode_tokens(ctx, keep, (llama_pos) prefix.size(), false)) { ok = false; }
                }
                if (ok && !decode_continuation(ctx, (int) prefix.size() + retained, n_vocab)) { ok = false; }
                if (ok) {
                    ref = copy_logits(ctx, n_vocab);
                    if (ref.empty()) ok = false;
                }

                if (!ok || test1.empty() || ref.empty()) {
                    log.line("rs-probe id=" + c.id + " kind=chain H=0 L=" + std::to_string(retained) +
                             " D=" + std::to_string(d) + " n_rs_seq=" + std::to_string(n_rs_seq) +
                             " path=" + path_kind + " round=" + std::to_string(round) +
                             " error=decode_or_rollback " + log.common_fields());
                    break;
                }

                const probe_stats st = compare_logits(test1, ref);
                const probe_stats rep = test2.empty() ? probe_stats{} : compare_logits(test1, test2);
                char buf[1024];
                std::snprintf(buf, sizeof(buf),
                              "rs-probe id=%s kind=chain H=0 L=%d D=%d n_rs_seq=%u path=%s round=%zu "
                              "max=%.9g rms=%.9g argmax=%d/%d top5=%s max_repeat=%.9g rms_repeat=%.9g "
                              "nonfinite=%d logits=%zu logits_sha=%s ref_sha=%s %s",
                              c.id.c_str(), retained, d, n_rs_seq, path_kind.c_str(), round,
                              st.max_diff, st.rms_diff, st.argmax_a, st.argmax_b, st.top5.c_str(),
                              rep.max_diff, rep.rms_diff, st.nonfinite, test1.size(),
                              q4::sha256_hex(test1.data(), test1.size() * sizeof(float)).c_str(),
                              q4::sha256_hex(ref.data(), ref.size() * sizeof(float)).c_str(),
                              log.common_fields().c_str());
                log.line(buf);
                prefix.push_back(probe_token(4, n_vocab)); // continuation token 13
                ++attempted;
            }
            continue;
        }

        const auto refs = parse_refs(c);
        std::vector<float> test1, test2;
        bool ok = true;

        for (int repeat = 0; repeat < (do_repeat ? 2 : 1) && ok; ++repeat) {
            if (!reset_sequence(ctx)) { ok = false; break; }
            if (!decode_history(ctx, c.H, n_vocab, n_ubatch)) { ok = false; break; }
            if (c.D > 0) {
                std::vector<llama_token> block;
                for (int i = 0; i < c.L + c.D; ++i) block.push_back(probe_token(c.H + i, n_vocab));
                if (!decode_tokens(ctx, block, c.H, false)) { ok = false; break; }
                if (!llama_memory_seq_rm(llama_get_memory(ctx), 0, c.H + c.L, -1)) { ok = false; break; }
            } else {
                std::vector<llama_token> prefix;
                for (int i = 0; i < c.L; ++i) prefix.push_back(probe_token(c.H + i, n_vocab));
                if (!decode_tokens(ctx, prefix, c.H, false)) { ok = false; break; }
            }
            if (!decode_continuation(ctx, c.H + c.L, n_vocab)) { ok = false; break; }
            auto out = copy_logits(ctx, n_vocab);
            if (out.empty()) { ok = false; break; }
            if (repeat == 0) test1 = std::move(out); else test2 = std::move(out);
        }

        if (!ok || test1.empty()) {
            log.line("rs-probe id=" + c.id + " kind=" + c.kind + " H=" + std::to_string(c.H) +
                     " L=" + std::to_string(c.L) + " D=" + std::to_string(c.D) +
                     " n_rs_seq=" + std::to_string(n_rs_seq) + " path=" + path_kind +
                     " error=decode_or_rollback " + log.common_fields());
            continue;
        }

        for (int ref_width : refs) {
            if (!reset_sequence(ctx)) {
                log.line("rs-probe id=" + c.id + " error=reset " + log.common_fields());
                break;
            }
            bool ref_ok = decode_history(ctx, c.H, n_vocab, n_ubatch);
            if (ref_ok) ref_ok = decode_reference_prefix(ctx, c.H, c.L, ref_width, n_vocab, n_ubatch);
            if (ref_ok) ref_ok = decode_continuation(ctx, c.H + c.L, n_vocab);
            std::vector<float> ref;
            if (ref_ok) ref = copy_logits(ctx, n_vocab);
            if (ref.empty()) {
                log.line("rs-probe id=" + c.id + " ref=" + std::to_string(ref_width) +
                         " error=ref_decode " + log.common_fields());
                continue;
            }

            const probe_stats st = compare_logits(test1, ref);
            const probe_stats rep = test2.empty() ? probe_stats{} : compare_logits(test1, test2);
            char buf[1024];
            std::snprintf(buf, sizeof(buf),
                          "rs-probe id=%s kind=%s H=%d L=%d D=%d n_rs_seq=%u path=%s ref=%d "
                          "max=%.9g rms=%.9g argmax=%d/%d top5=%s max_repeat=%.9g rms_repeat=%.9g "
                          "nonfinite=%d logits=%zu logits_sha=%s ref_sha=%s %s",
                          c.id.c_str(), c.kind.c_str(), c.H, c.L, c.D, n_rs_seq, path_kind.c_str(),
                          ref_width, st.max_diff, st.rms_diff, st.argmax_a, st.argmax_b, st.top5.c_str(),
                          rep.max_diff, rep.rms_diff, st.nonfinite, test1.size(),
                          q4::sha256_hex(test1.data(), test1.size() * sizeof(float)).c_str(),
                          q4::sha256_hex(ref.data(), ref.size() * sizeof(float)).c_str(),
                          log.common_fields().c_str());
            log.line(buf);
        }
        ++attempted;
    }

    // Leave the server context exactly as start_loop() expects it: empty seq 0.
    if (!reset_sequence(ctx)) {
        LOG_INF("%s: q4 probe warning: failed to clear seq 0 after probe\n", __func__);
    }
    llama_perf_context_reset(ctx);
    log.line("q4-probe end: cases_attempted=" + std::to_string(attempted) +
             " n_rs_seq=" + std::to_string(n_rs_seq) + " path=" + path_kind + " " + log.common_fields());
    LOG_INF("%s: q4 probe done: cases_attempted=%d\n", __func__, attempted);
    return attempted;
}
