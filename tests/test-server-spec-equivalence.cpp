// spec-equivalence: speculative decoding greedy-equivalence differential test (host, synthetic models).
// Oracle: temp=0 output with speculation == output without speculation, and a follow-up
// turn (prompt = turn1 prompt + turn1 output + suffix, cache_prompt=true) also matches.
// Pull in every header first, so the main-rename below only reaches the smoke test's
// own main() and not any identifier named `main` in the (include-guarded) headers.
#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "log.h"
#include "server-common.h"
#include "server-context.h"
#include "server-context-impl.h"
#include "server-http.h"
#include "speculative.h"
#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-model-saver.h"
#include <cpp-httplib/httplib.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <arpa/inet.h>
int smoke_main_unused();
#define main smoke_main_unused
#include "test-server-e2e-smoke.cpp"
#undef main

namespace {

struct Req {
    std::string prompt;
    int n_predict;
    std::vector<std::string> stop;
};

struct Out {
    std::vector<int32_t> toks;
    std::string content;
    std::string stop_type;
    int draft_n = 0;
    int draft_acc = 0;
    int http_status = 0;
};

Out do_req(httplib::Client & cli, const Req & r, int id_slot) {
    json body = {
        {"prompt", r.prompt},
        {"n_predict", r.n_predict},
        {"temperature", 0.0},
        {"top_k", 1},
        {"seed", 42},
        {"cache_prompt", true},
        {"return_tokens", true},
        {"ignore_eos", true},
        {"id_slot", id_slot},
    };
    if (!r.stop.empty()) {
        body["stop"] = r.stop;
    }
    // No assertion helpers here: this runs on several client threads at once.
    auto res = cli.Post("/completion", body.dump(), "application/json");
    const int st = res ? res->status : -1;
    const json j = res ? json::parse(res->body, nullptr, false) : json();
    Out o;
    o.http_status = st;
    if (st != 200 || j.is_discarded()) {
        o.content = "<HTTP " + std::to_string(st) + "> " + (res ? res->body : std::string());
        return o;
    }
    if (j.contains("tokens") && j["tokens"].is_array()) {
        for (const auto & t : j["tokens"]) {
            o.toks.push_back(t.get<int32_t>());
        }
    }
    o.content = j.value("content", "");
    o.stop_type = j.value("stop_type", "");
    o.draft_n = j["timings"].value("draft_n", 0);
    o.draft_acc = j["timings"].value("draft_n_accepted", 0);
    return o;
}

std::string toks_str(const std::vector<int32_t> & v) {
    std::string s;
    for (auto t : v) { s += std::to_string(t) + " "; }
    return s;
}

// Run a sequence of (req, follow-up) on a server; returns outputs.
std::vector<Out> run_seq(std::vector<std::string> args, const std::vector<Req> & reqs, int n_par_clients = 1) {
    EmbeddedHttpServer srv(std::move(args));
    std::vector<Out> outs(reqs.size() * 2);
    auto worker = [&](size_t i0, int slot) {
        auto cli = srv.make_client();
        for (size_t i = i0; i < reqs.size(); i += (size_t) n_par_clients) {
            Out o1 = do_req(cli, reqs[i], slot);
            Req r2 = reqs[i];
            r2.prompt = reqs[i].prompt + o1.content + " next";
            r2.stop.clear();
            Out o2 = do_req(cli, r2, slot);
            outs[2*i] = o1;
            outs[2*i+1] = o2;
        }
    };
    if (n_par_clients == 1) {
        worker(0, 0);
    } else {
        std::vector<std::thread> th;
        for (int c = 0; c < n_par_clients; ++c) th.emplace_back(worker, (size_t) c, c);
        for (auto & t : th) t.join();
    }
    return outs;
}

void compare(const char * label, const std::vector<Out> & ref, const std::vector<Out> & got) {
    int d = 0, a = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        d += got[i].draft_n; a += got[i].draft_acc;
        const bool ok = ref[i].http_status == 200 && got[i].http_status == 200 &&
                        ref[i].toks == got[i].toks && ref[i].content == got[i].content && ref[i].stop_type == got[i].stop_type;
        CHECK_MSG(ok, std::string(label) + " req#" + std::to_string(i) + "\n  ref(" + ref[i].stop_type + ")=" + toks_str(ref[i].toks) +
                      "\n  got(" + got[i].stop_type + ")=" + toks_str(got[i].toks) + " content_eq=" + std::to_string(ref[i].content == got[i].content) +
                      (got[i].toks.empty() ? ("\n  " + got[i].content) : std::string()));
    }
    std::printf("  %-40s draft=%d acc=%d\n", label, d, a);
}

std::vector<std::string> base_args(const std::string & m, const char * ctx, const char * par) {
    return {"llama-server", "-m", m, "-c", ctx, "--parallel", par, "--no-warmup", "-ngl", "0", "-t", "2"};
}

std::vector<std::string> cat(std::vector<std::string> a, const std::vector<std::string> & b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

} // namespace

int main(int argc, char ** argv) {
    ::signal(SIGPIPE, SIG_IGN);
    common_log_set_verbosity_thold(-1);
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    const std::string only = argc > 1 ? argv[1] : "";

    const std::string tmp_root = "/tmp/spec-equivalence-spec-" + std::to_string((long long) getpid());
    TempDirGuard tmp_guard(tmp_root);
    try {
        const std::string tgt   = write_synthetic_llama_gguf(tmp_root + "/t.gguf", 2, 2048, 42);
        const std::string dft   = write_synthetic_llama_gguf(tmp_root + "/d.gguf", 1, 2048, 99);
        const std::string q4    = write_synthetic_qwen4_gguf(tmp_root + "/q4.gguf", 4, 512, 2026);
        const std::string q4d   = write_synthetic_qwen4_gguf(tmp_root + "/q4d.gguf", 4, 512, 7);
        const std::string dfl   = write_synthetic_dflash2_gguf(tmp_root + "/dfl.gguf", 1, 512, 777);

        std::vector<Req> reqs;
        const std::string p1 = "alpha beta gamma delta spec smoke server check ";
        const std::string p2 = "one two one two one two one two one two one two ";
        for (int n : {1, 2, 3, 5, 7, 13, 30}) {
            reqs.push_back({p1, n, {}});
        }
        reqs.push_back({p2, 40, {}});

        // stop strings: derive from reference output mid-stream
        auto add_stop_reqs = [&](const std::vector<Out> & ref_plain, std::vector<Req> & rs) {
            const std::string & c = ref_plain[2*6].content; // n=30 output
            for (size_t off : {3u, 8u, 15u}) {
                if (c.size() > off + 2) rs.push_back({p1, 30, {c.substr(off, 2)}});
            }
        };

        auto suite = [&](const std::string & model, const char * ctx, const std::vector<std::pair<std::string, std::vector<std::string>>> & cfgs) {
            std::vector<Out> ref0 = run_seq(base_args(model, ctx, "1"), reqs);
            std::vector<Req> rs = reqs;
            add_stop_reqs(ref0, rs);
            std::vector<Out> ref = run_seq(base_args(model, ctx, "1"), rs);
            std::vector<Out> refp = run_seq(base_args(model, ctx, "2"), rs, 2);
            for (auto & c : cfgs) {
                if (!only.empty() && c.first.find(only) == std::string::npos) continue;
                auto got = run_seq(cat(base_args(model, ctx, "1"), c.second), rs);
                compare(c.first.c_str(), ref, got);
                auto got2 = run_seq(cat(base_args(model, ctx, "2"), c.second), rs, 2);
                compare((c.first + " np2").c_str(), refp, got2);
            }
        };

        const std::vector<std::string> ng = {"--spec-draft-n-max", "4", "--spec-draft-n-min", "0"};
        std::printf("[llama target]\n");
        suite(tgt, "512", {
            {"llama draft",         cat({"-md", dft, "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"}, {})},
            {"llama self-draft",    {"-md", tgt, "--spec-draft-n-max", "5", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"}},
            {"ngram-simple",        cat({"--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "2", "--spec-ngram-simple-size-m", "4"}, ng)},
            {"ngram-map-k",         cat({"--spec-type", "ngram-map-k", "--spec-ngram-map-k-size-n", "2", "--spec-ngram-map-k-size-m", "4"}, ng)},
            {"ngram-map-k4v",       cat({"--spec-type", "ngram-map-k4v", "--spec-ngram-map-k4v-size-n", "2", "--spec-ngram-map-k4v-size-m", "4"}, ng)},
            {"ngram-mod",           {"--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "2", "--spec-ngram-mod-n-min", "1", "--spec-ngram-mod-n-max", "4"}},
            {"ngram-cache",         cat({"--spec-type", "ngram-cache"}, ng)},
        });
        std::printf("[llama target, tiny ctx]\n");
        suite(tgt, "64", {
            {"ctx64 llama self-draft", {"-md", tgt, "--spec-draft-n-max", "5", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"}},
            {"ctx64 llama draft",      {"-md", dft, "--spec-draft-n-max", "5", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"}},
        });
        std::printf("[llama target, tiny ctx, ngram]\n");
        suite(tgt, "64", {
            {"ctx64 ngram-mod",     {"--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "2", "--spec-ngram-mod-n-min", "1", "--spec-ngram-mod-n-max", "4"}},
            {"ctx64 ngram-map-k",   cat({"--spec-type", "ngram-map-k", "--spec-ngram-map-k-size-n", "2", "--spec-ngram-map-k-size-m", "4"}, ng)},
        });
        std::printf("[qwen4 hybrid target, tiny ctx]\n");
        suite(q4, "64", {
            {"q4 ctx64 self-draft",   {"-md", q4, "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"}},
        });
        std::printf("[qwen4 hybrid target]\n");
        suite(q4, "256", {
            {"q4 self-draft",   {"-md", q4, "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"}},
            {"q4 other draft",  {"-md", q4d, "--spec-draft-n-max", "4", "--spec-draft-n-min", "0", "--spec-draft-p-min", "0"}},
            {"q4 ngram-simple", cat({"--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "2", "--spec-ngram-simple-size-m", "4"}, ng)},
            {"q4 dflash",       {"-md", dfl, "--spec-type", "draft-dflash", "--spec-draft-n-max", "5", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0", "-fa", "on", "-b", "64", "-ub", "64"}},
        });
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }
    llama_backend_free();
    std::printf("\nspec-equivalence: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
