// Host CPU end-to-end tests for deferred mmproj capability reporting and
// thread-safe on-demand multimodal projector loading in server_context / server_routes.
//
// Zero external model files required: synthesizes a tiny (< 2 MiB) Llama GGUF
// into a per-PID temp dir and runs real loopback HTTP (127.0.0.1:0).

#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"
#include "server-common.h"
#include "server-context.h"
#include "server-http.h"

#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"

#include <cpp-httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <dirent.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool cond, const char * expr, const std::string & detail, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL [line %d]: %s%s%s\n",
                     line, expr, detail.empty() ? "" : " -- ", detail.c_str());
        std::fflush(stderr);
    }
}

#define CHECK(cond) check_cond((cond), #cond, "", __LINE__)
#define CHECK_MSG(cond, msg) check_cond((cond), #cond, (msg), __LINE__)
#define REQUIRE(cond, msg)                                                      \
    do {                                                                        \
        const bool _ok = (cond);                                                \
        check_cond(_ok, #cond, (msg), __LINE__);                                \
        if (!_ok) {                                                             \
            throw std::runtime_error(std::string("REQUIRE failed: ") + (msg));  \
        }                                                                       \
    } while (0)

// Minimal valid 1x1 transparent PNG encoded in base64.
constexpr const char * kTinyPngDataUri =
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=";

// Distinct minimal valid 1x1 red PNG encoded in base64 (for multi-image reload checks).
constexpr const char * kTinyRedPngDataUri =
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

struct TempDirGuard {
    std::string path;

    explicit TempDirGuard(const std::string & p) : path(p) {
        ::mkdir(path.c_str(), 0755);
    }

    static void remove_recursive(const std::string & dir) {
        DIR * d = ::opendir(dir.c_str());
        if (!d) {
            std::remove(dir.c_str());
            return;
        }
        while (struct dirent * ent = ::readdir(d)) {
            if (std::strcmp(ent->d_name, ".") == 0 || std::strcmp(ent->d_name, "..") == 0) {
                continue;
            }
            std::string child = dir + "/" + ent->d_name;
            struct stat st{};
            if (::lstat(child.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                remove_recursive(child);
            } else {
                std::remove(child.c_str());
            }
        }
        ::closedir(d);
        ::rmdir(dir.c_str());
    }

    ~TempDirGuard() {
        remove_recursive(path);
    }
};

bool silent_progress(float, void *) {
    return true;
}

void set_tensor_data_det(struct ggml_tensor * tensor, void * userdata) {
    std::hash<std::string> hasher;
    std::mt19937 gen(static_cast<uint32_t>(hasher(tensor->name) + *static_cast<const size_t *>(userdata)));
    std::normal_distribution<float> dis(0.0f, 0.15f);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            tmp[static_cast<size_t>(i)] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(static_cast<size_t>(ne));
        for (int64_t i = 0; i < ne; ++i) {
            tmp[static_cast<size_t>(i)] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unsupported synthetic tensor type");
    }
}

std::string write_synthetic_llama_gguf(const std::string & path, size_t seed) {
    gguf_context_ptr gguf(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_LLAMA, gguf.get());

    constexpr size_t kVocabSize = 128;
    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,        llm_arch_name(LLM_ARCH_LLAMA));
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,              static_cast<uint32_t>(512));
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,            static_cast<uint32_t>(64));
    ms.add_kv(LLM_KV_BLOCK_COUNT,                 static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,         static_cast<uint32_t>(128));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        static_cast<uint32_t>(4));
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ROPE_FREQ_BASE,              10000.0f);
    ms.add_kv(LLM_KV_VOCAB_SIZE,                  static_cast<uint32_t>(kVocabSize));
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "llama");
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID,            static_cast<uint32_t>(1));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID,            static_cast<uint32_t>(2));
    ms.add_kv(LLM_KV_TOKENIZER_UNK_ID,            static_cast<uint32_t>(0));
    ms.add_kv(LLM_KV_TOKENIZER_CHAT_TEMPLATE,
              "{% for message in messages %}"
              "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
              "{% endfor %}"
              "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");

    std::vector<std::string> tok_strs(kVocabSize);
    std::vector<const char *> tok_ptrs(kVocabSize);
    std::vector<float> tok_scores(kVocabSize, 0.0f);
    std::vector<int32_t> tok_types(kVocabSize, 1);

    tok_strs[0] = "<unk>"; tok_types[0] = 2;
    tok_strs[1] = "<s>";   tok_types[1] = 3;
    tok_strs[2] = "</s>";  tok_types[2] = 3;
    tok_strs[3] = "\xe2\x96\x81";
    for (int ch = 33; ch <= 126; ++ch) {
        tok_strs[static_cast<size_t>(4 + (ch - 33))] = std::string(1, static_cast<char>(ch));
    }
    tok_strs[98] = "\n";
    static const char * kExtra[29] = {
        "<|im_start|>", "<|im_end|>", "user", "assistant", "system",
        "hello", "world", "image", "vision", "describe",
        "alpha", "beta", "gamma", "delta", "turn",
        "cache", "prefix", "token", "query", "reply",
        "context", "memory", "server", "client", "status",
        "health", "<think>", "</think>", "media",
    };
    for (size_t i = 0; i < 29; ++i) {
        tok_strs[99 + i]   = kExtra[i];
        tok_scores[99 + i] = 1.0f;
    }
    tok_types[99]  = 3;
    tok_types[100] = 3;

    for (size_t i = 0; i < kVocabSize; ++i) {
        tok_ptrs[i] = tok_strs[i].c_str();
    }
    gguf_set_arr_str(gguf.get(),  "tokenizer.ggml.tokens",     tok_ptrs.data(),   tok_ptrs.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(gguf.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   tok_types.data(),  tok_types.size());

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = silent_progress;
    std::vector<ggml_backend_dev_t> devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            devs.push_back(dev);
            break;
        }
    }
    devs.push_back(nullptr);
    mparams.devices = devs.data();

    llama_model_ptr model(llama_model_init_from_user(gguf.get(), set_tensor_data_det, &seed, mparams));
    REQUIRE(model != nullptr, "synthetic llama model init failed");
    llama_model_save_to_file(model.get(), path.c_str());
    return path;
}

std::vector<char *> to_argv(std::vector<std::string> & args) {
    std::vector<char *> out;
    out.reserve(args.size());
    for (auto & s : args) {
        out.push_back(s.data());
    }
    return out;
}

class EmbeddedVisionTestServer {
public:
    common_params params;
    server_context ctx_server;
    std::unique_ptr<server_routes> routes;
    std::unique_ptr<httplib::Server> http_srv;
    std::thread worker_thread;
    std::thread http_thread;
    int port = -1;
    std::atomic<std::thread::id> worker_tid{};

    EmbeddedVisionTestServer(
            std::vector<std::string> argv_strs,
            std::function<void(server_context &)> configure_before_routes = {}) {
        auto argv = to_argv(argv_strs);
        REQUIRE(common_params_parse(static_cast<int>(argv.size()), argv.data(), params, LLAMA_EXAMPLE_SERVER),
                "common_params_parse failed");
        params.fit_params = false;

        REQUIRE(ctx_server.load_model(params), "server_context::load_model failed");
        if (configure_before_routes) {
            configure_before_routes(ctx_server);
        }

        routes = std::make_unique<server_routes>(params, ctx_server);
        routes->update_meta(ctx_server);

        http_srv = std::make_unique<httplib::Server>();
        http_srv->set_read_timeout(10, 0);
        http_srv->set_write_timeout(10, 0);
        http_srv->set_exception_handler([](const httplib::Request &, httplib::Response & res, const std::exception_ptr & ep) {
            std::string msg = "unknown exception";
            try {
                if (ep) {
                    std::rethrow_exception(ep);
                }
            } catch (const std::exception & e) {
                msg = e.what();
            } catch (...) {
            }
            res.status = 500;
            res.set_content(
                safe_json_to_str(json {
                    {"error", format_error_response(msg, ERROR_TYPE_SERVER)}
                }),
                "application/json; charset=utf-8");
        });

        register_get("/health",               routes->get_health);
        register_get("/props",                routes->get_props);
        register_get("/v1/models",            routes->get_models);
        register_post("/v1/chat/completions", routes->post_chat_completions);
        register_post("/completion",          routes->post_completions);

        port = http_srv->bind_to_any_port("127.0.0.1");
        REQUIRE(port > 0, "bind_to_any_port failed");

        worker_thread = std::thread([this]() {
            worker_tid.store(std::this_thread::get_id(), std::memory_order_release);
            ctx_server.start_loop();
        });
        http_thread = std::thread([this]() {
            http_srv->listen_after_bind();
        });
        http_srv->wait_until_ready();
    }

    ~EmbeddedVisionTestServer() {
        stop();
    }

    void stop() {
        if (http_srv) {
            http_srv->stop();
        }
        if (http_thread.joinable()) {
            http_thread.join();
        }
        ctx_server.terminate();
        if (worker_thread.joinable()) {
            worker_thread.join();
        }
    }

    httplib::Client make_client() const {
        httplib::Client cli("127.0.0.1", port);
        cli.set_connection_timeout(5, 0);
        cli.set_read_timeout(15, 0);
        cli.set_write_timeout(10, 0);
        return cli;
    }

private:
    static server_http_req to_server_req(const httplib::Request & req) {
        std::map<std::string, std::string> params_map;
        for (const auto & [k, v] : req.params) {
            params_map[k] = v;
        }
        std::map<std::string, std::string> headers_map;
        for (const auto & [k, v] : req.headers) {
            headers_map[k] = v;
        }
        return server_http_req {
            std::move(params_map),
            std::move(headers_map),
            req.path,
            /* query_string */ "",
            req.body,
            /* files */ {},
            [&req]() { return req.is_connection_closed(); },
            req.remote_addr,
        };
    }

    static void write_server_res(const server_http_res_ptr & sres, httplib::Response & res) {
        if (!sres) {
            res.status = 500;
            res.set_content("{\"error\":{\"message\":\"null response\"}}", "application/json; charset=utf-8");
            return;
        }
        res.status = sres->status;
        for (const auto & [k, v] : sres->headers) {
            res.set_header(k, v);
        }
        res.set_content(sres->data, sres->content_type);
    }

    void register_get(const std::string & path, const server_http_context::handler_t & handler) {
        http_srv->Get(path, [handler](const httplib::Request & req, httplib::Response & res) {
            write_server_res(handler(to_server_req(req)), res);
        });
    }

    void register_post(const std::string & path, const server_http_context::handler_t & handler) {
        http_srv->Post(path, [handler](const httplib::Request & req, httplib::Response & res) {
            write_server_res(handler(to_server_req(req)), res);
        });
    }
};

json make_text_chat_body(const std::string & text) {
    return json {
        {"model", "test-model"},
        {"stream", false},
        {"max_tokens", 4},
        {"temperature", 0.0},
        {"seed", 42},
        {"messages", json::array({
            {{"role", "user"}, {"content", text}}
        })}
    };
}

json make_image_chat_body(const std::string & image_url, const std::string & text = "describe") {
    return json {
        {"model", "test-model"},
        {"stream", false},
        {"max_tokens", 4},
        {"temperature", 0.0},
        {"seed", 42},
        {"messages", json::array({
            {
                {"role", "user"},
                {"content", json::array({
                    {{"type", "text"}, {"text", text}},
                    {{"type", "image_url"}, {"image_url", {{"url", image_url}}}}
                })}
            }
        })}
    };
}

bool capabilities_contains(const json & models_body, const std::string & cap) {
    if (!models_body.contains("models") || !models_body["models"].is_array() || models_body["models"].empty()) {
        return false;
    }
    const auto & caps = models_body["models"][0]["capabilities"];
    if (!caps.is_array()) {
        return false;
    }
    for (const auto & item : caps) {
        if (item.is_string() && item.get<std::string>() == cap) {
            return true;
        }
    }
    return false;
}

void expect_prewarm(server_context & ctx, const std::string & skip_reason) {
    auto rd = ctx.get_response_reader();
    server_task task(SERVER_TASK_TYPE_ENSURE_MMPROJ);
    task.prewarm_mmproj = true;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));
    auto reply = rd.next([] { return false; });
    auto * mm = dynamic_cast<server_task_result_ensure_mmproj *>(reply.get());
    REQUIRE(mm != nullptr, "missing prewarm result");
    CHECK(mm->prewarm_skip_reason == skip_reason);
    CHECK(mm->ok == skip_reason.empty());
    CHECK(mm->error.empty());
}

void test_case_1_no_mmproj(const std::string & model_path) {
    std::fprintf(stderr, "=== Case 1: Model without mmproj (no deferred projector) ===\n");
    EmbeddedVisionTestServer srv({
        "test-server-deferred-mmproj",
        "-m", model_path,
        "-c", "256",
        "-np", "1",
        "--jinja",
    });

    CHECK(!srv.ctx_server.has_deferred_mmproj());
    CHECK(!srv.ctx_server.is_mmproj_loaded());

    auto cli = srv.make_client();
    auto r_models = cli.Get("/v1/models");
    REQUIRE(r_models && r_models->status == 200, "GET /v1/models failed");
    const json jm = json::parse(r_models->body);
    CHECK(capabilities_contains(jm, "completion"));
    CHECK(!capabilities_contains(jm, "multimodal"));

    auto r_props = cli.Get("/props");
    REQUIRE(r_props && r_props->status == 200, "GET /props failed");
    const json jp = json::parse(r_props->body);
    CHECK(!jp["modalities"]["vision"].get<bool>());

    auto r_img = cli.Post("/v1/chat/completions", make_image_chat_body(kTinyPngDataUri).dump(), "application/json");
    REQUIRE(r_img != nullptr, "POST image without mmproj returned null");
    CHECK(r_img->status == 500);
    CHECK_MSG(r_img->body.find("image input is not supported") != std::string::npos, r_img->body);

    // Server stays healthy for subsequent text-only chat.
    auto r_txt = cli.Post("/v1/chat/completions", make_text_chat_body("hello world").dump(), "application/json");
    REQUIRE(r_txt && r_txt->status == 200, "subsequent text chat failed");
}

void test_case_2_deferred_mmproj_lazy_load(const std::string & model_path) {
    std::fprintf(stderr, "=== Case 2: Deferred mmproj advertises multimodal & loads once on first image ===\n");
    std::atomic<int> before_calls{0};
    std::atomic<int> prewarm_checks{0};
    std::atomic<int> loader_calls{0};
    std::atomic<int> on_loaded_calls{0};
    std::atomic<bool> loaded_on_worker{false};
    EmbeddedVisionTestServer * srv_ptr = nullptr;

    EmbeddedVisionTestServer srv(
        {
            "test-server-deferred-mmproj",
            "-m", model_path,
            "-c", "256",
            "-np", "1",
            "--jinja",
        },
        [&](server_context & ctx) {
            server_deferred_mmproj_config cfg{};
            cfg.path = "/virtual/deferred-mmproj.gguf";
            cfg.use_gpu = true;
            cfg.allow_image = true;
            cfg.allow_audio = false;
            cfg.can_prewarm = [&](llama_context *, bool) {
                ++prewarm_checks;
                return true;
            };
            cfg.before_load = [&](llama_context * lctx, bool is_cpu_fallback) {
                CHECK(lctx != nullptr);
                CHECK(!is_cpu_fallback);
                before_calls.fetch_add(1, std::memory_order_acq_rel);
            };
            cfg.custom_loader = [&](llama_context * lctx, const std::string & path, bool use_gpu) {
                CHECK(lctx != nullptr);
                CHECK(path == "/virtual/deferred-mmproj.gguf");
                CHECK(use_gpu);
                if (srv_ptr != nullptr &&
                    std::this_thread::get_id() == srv_ptr->worker_tid.load(std::memory_order_acquire)) {
                    loaded_on_worker.store(true, std::memory_order_release);
                }
                loader_calls.fetch_add(1, std::memory_order_acq_rel);
                return server_deferred_mmproj_config::custom_load_result{true, true, false, ""};
            };
            cfg.on_loaded = [&](bool actual_use_gpu) {
                CHECK(actual_use_gpu);
                auto * lctx = srv_ptr->ctx_server.get_llama_context();
                CHECK(llama_memory_seq_pos_max(llama_get_memory(lctx), 0) < 0);
                on_loaded_calls.fetch_add(1, std::memory_order_acq_rel);
            };
            ctx.set_deferred_mmproj(std::move(cfg));
        });
    srv_ptr = &srv;

    CHECK(srv.ctx_server.has_deferred_mmproj());
    CHECK(!srv.ctx_server.is_mmproj_loaded());
    CHECK(loader_calls.load() == 0);

    auto cli = srv.make_client();

    // 1. /v1/models advertises "multimodal" BEFORE mmproj is ever loaded.
    auto r_models = cli.Get("/v1/models");
    REQUIRE(r_models && r_models->status == 200, "GET /v1/models failed");
    const json jm = json::parse(r_models->body);
    CHECK(capabilities_contains(jm, "completion"));
    CHECK(capabilities_contains(jm, "multimodal"));

    auto r_props = cli.Get("/props");
    REQUIRE(r_props && r_props->status == 200, "GET /props failed");
    const json jp = json::parse(r_props->body);
    CHECK(jp["modalities"]["vision"].get<bool>());
    CHECK(!jp["modalities"]["audio"].get<bool>());

    // 2. Pure text chat MUST NOT trigger mmproj load (zero startup/text overhead).
    auto r_txt1 = cli.Post("/v1/chat/completions", make_text_chat_body("hello alpha beta").dump(), "application/json");
    REQUIRE(r_txt1 && r_txt1->status == 200, "text chat before image failed");
    CHECK(loader_calls.load() == 0);

    // Skipping optional work must neither reclaim memory nor poison the next real request.
    expect_prewarm(srv.ctx_server, "cached_prompt");
    CHECK(prewarm_checks.load() == 0);
    CHECK(srv.ctx_server.has_deferred_mmproj());
    CHECK(!srv.ctx_server.mmproj_load_failed());
    CHECK(loader_calls.load() == 0);
    CHECK(before_calls.load() == 0);
    CHECK(on_loaded_calls.load() == 0);
    CHECK(!srv.ctx_server.is_mmproj_loaded());

    // 3. First image_url request triggers lazy load ONCE on the worker thread.
    auto r_img1 = cli.Post("/v1/chat/completions", make_image_chat_body(kTinyPngDataUri, "describe image").dump(), "application/json");
    REQUIRE(r_img1 != nullptr, "first image request returned null");
    CHECK_MSG(r_img1->status == 200, r_img1->body);
    CHECK(loader_calls.load() == 1);
    CHECK(before_calls.load() == 1);
    CHECK(on_loaded_calls.load() == 1);
    CHECK(loaded_on_worker.load());
    CHECK(srv.ctx_server.is_mmproj_loaded());

    // 4. Second image_url request reuses the loaded projector (loader does not fire again).
    expect_prewarm(srv.ctx_server, "");
    CHECK(prewarm_checks.load() == 0);
    auto r_img2 = cli.Post("/v1/chat/completions", make_image_chat_body(kTinyPngDataUri, "second image").dump(), "application/json");
    REQUIRE(r_img2 != nullptr, "second image request returned null");
    CHECK_MSG(r_img2->status == 200, r_img2->body);
    CHECK(loader_calls.load() == 1);

    // 5. Subsequent text-only turn after has_mtmd flipped false -> true stays healthy.
    auto r_txt2 = cli.Post("/v1/chat/completions", make_text_chat_body("gamma delta").dump(), "application/json");
    REQUIRE(r_txt2 != nullptr, "post-vision text chat returned null");
    CHECK_MSG(r_txt2->status == 200, r_txt2->body);
    CHECK(loader_calls.load() == 1);
}

void test_case_3_concurrent_first_image_requests(const std::string & model_path) {
    std::fprintf(stderr, "=== Case 3: Concurrent image_url requests serialize & load exactly once ===\n");
    std::atomic<int> loader_calls{0};

    EmbeddedVisionTestServer srv(
        {
            "test-server-deferred-mmproj",
            "-m", model_path,
            "-c", "256",
            "-np", "1",
            "--jinja",
        },
        [&](server_context & ctx) {
            server_deferred_mmproj_config cfg{};
            cfg.path = "/virtual/concurrent-mmproj.gguf";
            cfg.custom_loader = [&](llama_context *, const std::string &, bool) {
                loader_calls.fetch_add(1, std::memory_order_acq_rel);
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                return server_deferred_mmproj_config::custom_load_result{true, true, false, ""};
            };
            ctx.set_deferred_mmproj(std::move(cfg));
        });

    std::atomic<int> status_a{0};
    std::atomic<int> status_b{0};
    std::thread ta([&]() {
        auto cli = srv.make_client();
        auto r = cli.Post("/v1/chat/completions", make_image_chat_body(kTinyPngDataUri, "req a").dump(), "application/json");
        status_a.store(r ? r->status : -1, std::memory_order_release);
    });
    std::thread tb([&]() {
        auto cli = srv.make_client();
        auto r = cli.Post("/v1/chat/completions", make_image_chat_body(kTinyPngDataUri, "req b").dump(), "application/json");
        status_b.store(r ? r->status : -1, std::memory_order_release);
    });
    ta.join();
    tb.join();

    CHECK(status_a.load() == 200);
    CHECK(status_b.load() == 200);
    CHECK(loader_calls.load() == 1);
    CHECK(srv.ctx_server.is_mmproj_loaded());
}

void test_case_4_real_loader_failures_and_cpu_retry(const std::string & model_path, const std::string & tmp_dir) {
    std::fprintf(stderr, "=== Case 4: Real mtmd_init_from_file failure (missing & corrupt + CPU retry) ===\n");
    // 4a. Missing file fails fast & cleanly without crashing.
    {
        EmbeddedVisionTestServer srv(
            {
                "test-server-deferred-mmproj",
                "-m", model_path,
                "-c", "256",
                "-np", "1",
                "--jinja",
            },
            [&](server_context & ctx) {
                server_deferred_mmproj_config cfg{};
                cfg.path = tmp_dir + "/does-not-exist-mmproj.gguf";
                cfg.use_gpu = true;
                ctx.set_deferred_mmproj(std::move(cfg));
            });

        auto cli = srv.make_client();
        auto r_img = cli.Post("/v1/chat/completions", make_image_chat_body(kTinyPngDataUri).dump(), "application/json");
        REQUIRE(r_img != nullptr, "missing mmproj request returned null");
        CHECK(r_img->status == 500);
        CHECK(!srv.ctx_server.is_mmproj_loaded());
        CHECK(srv.ctx_server.mmproj_load_failed());

        // Subsequent text chat still works cleanly.
        auto r_txt = cli.Post("/v1/chat/completions", make_text_chat_body("still alive").dump(), "application/json");
        REQUIRE(r_txt && r_txt->status == 200, "text chat failed after missing mmproj");
    }

    // 4b. Corrupt file exercises real mtmd_init_from_file + GPU->CPU retry hook.
    {
        const std::string corrupt_path = tmp_dir + "/corrupt-mmproj.gguf";
        {
            std::ofstream ofs(corrupt_path, std::ios::binary);
            ofs << "NOT_A_VALID_GGUF_PROJECTOR";
        }
        std::atomic<int> initial_before_calls{0};
        std::atomic<int> cpu_fallback_before_calls{0};
        std::atomic<int> prewarm_checks{0};
        EmbeddedVisionTestServer srv(
            {
                "test-server-deferred-mmproj",
                "-m", model_path,
                "-c", "256",
                "-np", "1",
                "--jinja",
            },
            [&](server_context & ctx) {
                server_deferred_mmproj_config cfg{};
                cfg.path = corrupt_path;
                cfg.warmup = false;
                cfg.use_gpu = true;
                cfg.retry_timeout_ms = 5000;
                cfg.can_prewarm = [&](llama_context * lctx, bool is_cpu_fallback) {
                    CHECK(lctx != nullptr);
                    ++prewarm_checks;
                    return !is_cpu_fallback;
                };
                cfg.before_load = [&](llama_context *, bool is_cpu_fallback) {
                    if (is_cpu_fallback) {
                        cpu_fallback_before_calls.fetch_add(1, std::memory_order_acq_rel);
                    } else {
                        initial_before_calls.fetch_add(1, std::memory_order_acq_rel);
                    }
                };
                ctx.set_deferred_mmproj(std::move(cfg));
            });

        // The first attempt fails. A denied CPU retry must leave an on-demand retry possible.
        expect_prewarm(srv.ctx_server, "insufficient_headroom");
        CHECK(prewarm_checks.load() == 2);
        CHECK(initial_before_calls.load() == 0);
        CHECK(cpu_fallback_before_calls.load() == 0);
        CHECK(!srv.ctx_server.mmproj_load_failed());
        CHECK(!srv.ctx_server.is_mmproj_loaded());

        auto cli = srv.make_client();
        auto r_img = cli.Post("/v1/chat/completions", make_image_chat_body(kTinyPngDataUri).dump(), "application/json");
        REQUIRE(r_img != nullptr, "corrupt mmproj request returned null");
        CHECK(r_img->status == 500);
        CHECK(prewarm_checks.load() == 2);
        CHECK(initial_before_calls.load() == 1);
        CHECK(cpu_fallback_before_calls.load() == 1);
        CHECK(!srv.ctx_server.is_mmproj_loaded());

        auto r_txt = cli.Post("/v1/chat/completions", make_text_chat_body("alive after corrupt").dump(), "application/json");
        REQUIRE(r_txt && r_txt->status == 200, "text chat failed after corrupt mmproj");
    }
}

void test_case_5_capability_mismatch_and_offline_http_url(const std::string & model_path) {
    std::fprintf(stderr, "=== Case 5: Loaded capability check & offline remote URL clean error ===\n");
    // 5a. Deferred projector loads audio-only (allow_image=false) -> rejects image_url cleanly.
    {
        EmbeddedVisionTestServer srv(
            {
                "test-server-deferred-mmproj",
                "-m", model_path,
                "-c", "256",
                "-np", "1",
                "--jinja",
            },
            [&](server_context & ctx) {
                server_deferred_mmproj_config cfg{};
                cfg.path = "/virtual/audio-only-mmproj.gguf";
                cfg.allow_image = true;
                cfg.custom_loader = [&](llama_context *, const std::string &, bool) {
                    return server_deferred_mmproj_config::custom_load_result{true, false, true, ""};
                };
                ctx.set_deferred_mmproj(std::move(cfg));
            });

        auto cli = srv.make_client();
        auto r_img = cli.Post("/v1/chat/completions", make_image_chat_body(kTinyPngDataUri).dump(), "application/json");
        REQUIRE(r_img != nullptr, "audio-only image request returned null");
        CHECK(r_img->status == 500);
        CHECK_MSG(r_img->body.find("image input is not supported") != std::string::npos, r_img->body);
    }

    // 5b. Unreachable external HTTP image URL returns a clean JSON error instead of crashing.
    {
        EmbeddedVisionTestServer srv(
            {
                "test-server-deferred-mmproj",
                "-m", model_path,
                "-c", "256",
                "-np", "1",
                "--jinja",
            },
            [&](server_context & ctx) {
                server_deferred_mmproj_config cfg{};
                cfg.path = "/virtual/vision-mmproj.gguf";
                cfg.custom_loader = [&](llama_context *, const std::string &, bool) {
                    return server_deferred_mmproj_config::custom_load_result{true, true, false, ""};
                };
                ctx.set_deferred_mmproj(std::move(cfg));
            });

        auto cli = srv.make_client();
        auto r_http = cli.Post(
            "/v1/chat/completions",
            make_image_chat_body("http://127.0.0.1:1/offline.png").dump(),
            "application/json");
        REQUIRE(r_http != nullptr, "offline http URL request returned null");
        CHECK(r_http->status == 500);
        CHECK(r_http->body.find("error") != std::string::npos);
    }
}

llama_token next_token(server_context & ctx, const llama_tokens & prompt, int expected_cached) {
    auto rd = ctx.get_response_reader();
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = rd.get_new_id();
    task.id_slot = 0;
    task.params.n_predict = 1;
    task.params.cache_prompt = true;
    task.params.stream = false;
    task.params.return_tokens = true;
    task.params.sampling.temp = 0.0f;
    task.tokens.insert(prompt);
    rd.post_task(std::move(task));
    auto response = rd.next([] { return false; });
    auto * completion = dynamic_cast<server_task_result_cmpl_final *>(response.get());
    REQUIRE(completion && completion->tokens.size() == 1, "expected one real token");
    CHECK(completion->n_prompt_tokens_cache == expected_cached);
    return completion->tokens.front();
}

void test_case_6_prewarm_retry(const std::string & model_path) {
    std::atomic<int> available_mib{1876};
    std::atomic<int> loader_calls{0};
    EmbeddedVisionTestServer srv(
        {"test-server-deferred-mmproj", "-m", model_path, "-c", "256", "-np", "1", "--jinja"},
        [&](server_context & ctx) {
            server_deferred_mmproj_config cfg{};
            cfg.path = "/virtual/prewarm-mmproj.gguf";
            cfg.use_gpu = false;
            cfg.can_prewarm = [&](llama_context *, bool use_cpu) {
                CHECK(use_cpu); // The first attempt can already target CPU.
                return available_mib.load() >= (use_cpu ? 2048 : 1876);
            };
            cfg.custom_loader = [&](llama_context *, const std::string &, bool use_gpu) {
                CHECK(!use_gpu);
                ++loader_calls;
                return server_deferred_mmproj_config::custom_load_result{true, true, false, ""};
            };
            ctx.set_deferred_mmproj(std::move(cfg));
        });

    auto cli = srv.make_client();
    auto & ctx = srv.ctx_server;
    expect_prewarm(ctx, "insufficient_headroom");
    available_mib.store(2047);
    expect_prewarm(ctx, "insufficient_headroom");
    CHECK(loader_calls.load() == 0);
    CHECK(!ctx.mmproj_load_failed());

    // Compare a cached continuation after opening the picker against an
    // uninterrupted turn. Require a cache hit and an identical sampled token.
    const llama_tokens prefix{3, 4, 5, 6, 7, 8};
    const llama_tokens followup{3, 4, 5, 6, 7, 8, 9, 10};
    next_token(ctx, prefix, 0);
    const auto reference = next_token(ctx, followup, prefix.size());
    REQUIRE(ctx.reset_conversation(0, 0, true).ok, "reset before picker comparison");
    next_token(ctx, prefix, 0);
    available_mib.store(2048);
    expect_prewarm(ctx, "cached_prompt");
    CHECK(loader_calls.load() == 0);
    CHECK(next_token(ctx, followup, prefix.size()) == reference);
    REQUIRE(ctx.reset_conversation(0, 0, true).ok, "reset before retry");

    expect_prewarm(ctx, "");
    CHECK(srv.ctx_server.is_mmproj_loaded());
    auto image = cli.Post("/v1/chat/completions", make_image_chat_body(kTinyPngDataUri).dump(), "application/json");
    REQUIRE(image && image->status == 200, "image chat after prewarm failed");
    CHECK(loader_calls.load() == 1);
}

static float det_mmproj_val(uint32_t seed, size_t idx, float scale) {
    uint32_t x = seed * 2654435761u ^ static_cast<uint32_t>(idx * 2246822519u + 0x9e3779b9u);
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    const float u = static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f;
    return u * scale;
}

// Synthesize a tiny valid qwen3vl_merger vision mmproj GGUF matching the synthetic
// Llama model's n_embd=64 so real mtmd_init_from_file / encode / unload / reload
// execute end-to-end without external model files.
std::string write_synthetic_qwen3vl_mmproj_gguf(const std::string & path) {
    constexpr int n_embd   = 32;
    constexpr int n_head   = 2;
    constexpr int n_ff     = 64;
    constexpr int n_layer  = 1;
    constexpr int proj_dim = 64;
    constexpr int patch_sz = 4;
    constexpr int n_merge  = 2;
    constexpr int n_side   = 4;
    constexpr int img_size = n_side * patch_sz;

    gguf_context_ptr gctx(gguf_init_empty());
    REQUIRE(gctx != nullptr, "gguf_init_empty failed for synthetic mmproj");

    gguf_set_val_str (gctx.get(), "general.architecture",                 "clip");
    gguf_set_val_str (gctx.get(), "general.name",                         "synthetic-qwen3vl-deferred-test");
    gguf_set_val_bool(gctx.get(), "clip.has_vision_encoder",              true);
    gguf_set_val_str (gctx.get(), "clip.projector_type",                  "qwen3vl_merger");
    gguf_set_val_bool(gctx.get(), "clip.use_gelu",                        true);
    gguf_set_val_u32 (gctx.get(), "clip.vision.embedding_length",         n_embd);
    gguf_set_val_u32 (gctx.get(), "clip.vision.attention.head_count",     n_head);
    gguf_set_val_u32 (gctx.get(), "clip.vision.feed_forward_length",      n_ff);
    gguf_set_val_u32 (gctx.get(), "clip.vision.block_count",              n_layer);
    gguf_set_val_u32 (gctx.get(), "clip.vision.projection_dim",           proj_dim);
    gguf_set_val_f32 (gctx.get(), "clip.vision.attention.layer_norm_epsilon", 1e-5f);
    gguf_set_val_u32 (gctx.get(), "clip.vision.image_size",               img_size);
    gguf_set_val_u32 (gctx.get(), "clip.vision.patch_size",               patch_sz);
    gguf_set_val_u32 (gctx.get(), "clip.vision.spatial_merge_size",       n_merge);

    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    const float stdv[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(gctx.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(gctx.get(), "clip.vision.image_std",  GGUF_TYPE_FLOAT32, stdv, 3);

    struct ggml_init_params gparams = {
        /*.mem_size   =*/ 4u * 1024u * 1024u,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr ctx(ggml_init(gparams));
    REQUIRE(ctx != nullptr, "ggml_init failed for synthetic mmproj");

    uint32_t seed = 17;
    auto add_f32 = [&](const char * name, int64_t ne0, int64_t ne1 = 1, float scale = 0.08f, float bias_val = 0.0f) {
        ggml_tensor * t = (ne1 == 1)
            ? ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ne0)
            : ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name);
        float * data = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = bias_val + det_mmproj_val(seed, static_cast<size_t>(i), scale);
        }
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };

    auto add_conv_f16 = [&](const char * name) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, patch_sz, patch_sz, 3, n_embd);
        ggml_set_name(t, name);
        ggml_fp16_t * data = static_cast<ggml_fp16_t *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) {
            data[i] = ggml_fp32_to_fp16(det_mmproj_val(seed, static_cast<size_t>(i), 0.1f));
        }
        ++seed;
        gguf_add_tensor(gctx.get(), t);
    };

    add_conv_f16("v.patch_embd.weight");
    add_conv_f16("v.patch_embd.weight.1");
    add_f32("v.patch_embd.bias",       n_embd);
    add_f32("v.position_embd.weight",  n_embd, n_side * n_side, 0.15f);

    add_f32("v.blk.0.ln1.weight",      n_embd, 1, 0.05f, 1.0f);
    add_f32("v.blk.0.ln1.bias",        n_embd);
    add_f32("v.blk.0.attn_qkv.weight", n_embd, 3 * n_embd);
    add_f32("v.blk.0.attn_qkv.bias",   3 * n_embd);
    add_f32("v.blk.0.attn_out.weight", n_embd, n_embd);
    add_f32("v.blk.0.attn_out.bias",   n_embd);
    add_f32("v.blk.0.ln2.weight",      n_embd, 1, 0.05f, 1.0f);
    add_f32("v.blk.0.ln2.bias",        n_embd);
    add_f32("v.blk.0.ffn_up.weight",   n_embd, n_ff);
    add_f32("v.blk.0.ffn_up.bias",     n_ff);
    add_f32("v.blk.0.ffn_down.weight", n_ff, n_embd);
    add_f32("v.blk.0.ffn_down.bias",   n_embd);

    add_f32("v.post_ln.weight",        n_embd, 1, 0.05f, 1.0f);
    add_f32("v.post_ln.bias",          n_embd);

    const int merged_embd = n_embd * n_merge * n_merge;
    add_f32("mm.0.weight",             merged_embd, merged_embd);
    add_f32("mm.0.bias",               merged_embd);
    add_f32("mm.2.weight",             merged_embd, proj_dim);
    add_f32("mm.2.bias",               proj_dim);

    REQUIRE(gguf_write_to_file(gctx.get(), path.c_str(), false), "failed to write synthetic mmproj GGUF");
    return path;
}

bool wait_for_mmproj_unload(
        server_context & ctx,
        const std::atomic<int> & on_unloaded_calls,
        int expected_min_unloads,
        int timeout_ms = 2000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (!ctx.is_mmproj_loaded() &&
            on_unloaded_calls.load(std::memory_order_acquire) >= expected_min_unloads) {
            return true;
        }
        ctx.wakeup();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return !ctx.is_mmproj_loaded() &&
           on_unloaded_calls.load(std::memory_order_acquire) >= expected_min_unloads;
}

json make_fast_text_chat_body(const std::string & text) {
    auto body = make_text_chat_body(text);
    body["max_tokens"] = 1;
    return body;
}

json make_fast_image_chat_body(const std::string & image_url, const std::string & text = "describe") {
    auto body = make_image_chat_body(image_url, text);
    body["max_tokens"] = 1;
    return body;
}

void test_case_7_real_mmproj_post_encode_unload_and_multiturn_reload(
        const std::string & model_path,
        const std::string & tmp_dir) {
    std::fprintf(stderr, "=== Case 7: Real mmproj post-encode unload, multi-turn reload, concurrency & error recovery ===\n");
    const std::string mmproj_path = write_synthetic_qwen3vl_mmproj_gguf(tmp_dir + "/tiny-qwen3vl-mmproj.gguf");
    const std::string mmproj_backup = tmp_dir + "/tiny-qwen3vl-mmproj.gguf.bak";

    std::atomic<int> on_loaded_calls{0};
    std::atomic<int> on_unloaded_calls{0};
    std::atomic<int> before_load_calls{0};

    EmbeddedVisionTestServer srv(
        {
            "test-server-deferred-mmproj",
            "-m", model_path,
            "-c", "256",
            "-np", "1",
            "-t", "2",
            "--no-warmup",
            "--jinja",
        },
        [&](server_context & ctx) {
            server_deferred_mmproj_config cfg{};
            cfg.path                 = mmproj_path;
            cfg.use_gpu              = false; // CPU fallback (HyperOS policy)
            cfg.warmup               = false;
            cfg.allow_image          = true;
            cfg.allow_audio          = false;
            cfg.image_min_tokens     = 4;
            cfg.image_max_tokens     = 256;
            cfg.image_max_slice_nums = 2;
            cfg.unload_after_encode  = true;
            cfg.before_load = [&before_load_calls](llama_context * lctx, bool) {
                CHECK(lctx != nullptr);
                before_load_calls.fetch_add(1, std::memory_order_acq_rel);
            };
            cfg.on_loaded = [&on_loaded_calls](bool actual_use_gpu) {
                CHECK(!actual_use_gpu);
                on_loaded_calls.fetch_add(1, std::memory_order_acq_rel);
            };
            cfg.on_unloaded = [&on_unloaded_calls]() {
                on_unloaded_calls.fetch_add(1, std::memory_order_acq_rel);
            };
            ctx.set_deferred_mmproj(std::move(cfg));
        });

    auto cli = srv.make_client();

    // 7a. Prewarm is skipped under unload_after_encode policy.
    expect_prewarm(srv.ctx_server, "unload_after_encode");
    CHECK(!srv.ctx_server.is_mmproj_loaded());
    CHECK(on_loaded_calls.load() == 0);

    // 7b. Turn 1 image chat loads CPU mmproj, encodes real PNG, and unloads after encoding.
    auto r1 = cli.Post("/v1/chat/completions", make_fast_image_chat_body(kTinyPngDataUri, "describe image one").dump(), "application/json");
    REQUIRE(r1 && r1->status == 200, r1 ? r1->body : "null response on turn 1 image");
    const json j1 = json::parse(r1->body);
    CHECK(j1.contains("choices") && !j1["choices"].empty());
    CHECK(on_loaded_calls.load() == 1);
    CHECK(wait_for_mmproj_unload(srv.ctx_server, on_unloaded_calls, 1));
    CHECK(on_unloaded_calls.load() >= 1);

    // 7c. Turn 2 multi-turn stateless follow-up with Turn 1 image + Turn 2 text reloads cleanly,
    //     preserves slot KV prefix reuse (skipping image re-encode), and unloads again afterward.
    const std::string reply1 = j1["choices"][0]["message"]["content"].get<std::string>();
    json multiturn_body = {
        {"model", "test-model"},
        {"stream", false},
        {"max_tokens", 1},
        {"temperature", 0.0},
        {"seed", 42},
        {"messages", json::array({
            {
                {"role", "user"},
                {"content", json::array({
                    {{"type", "text"}, {"text", "describe image one"}},
                    {{"type", "image_url"}, {"image_url", {{"url", kTinyPngDataUri}}}}
                })}
            },
            {{"role", "assistant"}, {"content", reply1}},
            {{"role", "user"}, {"content", "turn two follow up"}}
        })}
    };
    const int unloads_before_t2 = on_unloaded_calls.load();
    auto r2 = cli.Post("/v1/chat/completions", multiturn_body.dump(), "application/json");
    REQUIRE(r2 && r2->status == 200, r2 ? r2->body : "null response on multiturn image follow-up");
    const auto diag_t2 = srv.ctx_server.get_last_request_diagnostics();
    CHECK_MSG(diag_t2.cached_tokens > 0, "expected KV prefix reuse across mmproj unload/reload");
    CHECK_MSG(diag_t2.vision_encode_ms == 0.0, "expected cached Turn 1 image to skip vision re-encode");
    CHECK(on_loaded_calls.load() == 2);
    CHECK(wait_for_mmproj_unload(srv.ctx_server, on_unloaded_calls, unloads_before_t2 + 1));
    CHECK(on_unloaded_calls.load() > unloads_before_t2);

    // 7d. Turn 3 pure text follow-up succeeds WITHOUT reloading mmproj weights.
    const int loads_before_text = on_loaded_calls.load();
    auto r_txt = cli.Post("/v1/chat/completions", make_fast_text_chat_body("hello text turn").dump(), "application/json");
    REQUIRE(r_txt && r_txt->status == 200, r_txt ? r_txt->body : "null response on text turn");
    CHECK(on_loaded_calls.load() == loads_before_text);
    CHECK(!srv.ctx_server.is_mmproj_loaded());

    // 7e. Turn 4 distinct new image triggers reload + real vision encode + unload.
    const int loads_before_t4 = on_loaded_calls.load();
    const int unloads_before_t4 = on_unloaded_calls.load();
    auto r4 = cli.Post("/v1/chat/completions", make_fast_image_chat_body(kTinyRedPngDataUri, "describe red pixel").dump(), "application/json");
    REQUIRE(r4 && r4->status == 200, r4 ? r4->body : "null response on turn 4 red image");
    CHECK(on_loaded_calls.load() == loads_before_t4 + 1);
    CHECK(wait_for_mmproj_unload(srv.ctx_server, on_unloaded_calls, unloads_before_t4 + 1));

    // 7f. Concurrent multi-image burst under unload_after_encode: zero UAF, zero 500s.
    const int unloads_before_burst = on_unloaded_calls.load();
    constexpr int kWorkers = 3;
    std::vector<int> statuses(kWorkers, 0);
    std::vector<std::thread> threads;
    for (int i = 0; i < kWorkers; ++i) {
        threads.emplace_back([&, i]() {
            auto c = srv.make_client();
            const char * uri = (i % 2 == 0) ? kTinyPngDataUri : kTinyRedPngDataUri;
            auto r = c.Post("/v1/chat/completions", make_fast_image_chat_body(uri, "burst " + std::to_string(i)).dump(), "application/json");
            statuses[static_cast<size_t>(i)] = r ? r->status : -1;
        });
    }
    for (auto & t : threads) {
        t.join();
    }
    for (int i = 0; i < kWorkers; ++i) {
        CHECK_MSG(statuses[static_cast<size_t>(i)] == 200, "concurrent image worker failed");
    }
    CHECK(wait_for_mmproj_unload(srv.ctx_server, on_unloaded_calls, unloads_before_burst + 1));

    // 7g. Reload failure (missing mmproj file on disk) returns clean 500 without crashing,
    //     keeps text chat working, and cleanly recovers once the file returns.
    REQUIRE(std::rename(mmproj_path.c_str(), mmproj_backup.c_str()) == 0, "rename mmproj to backup failed");
    auto r_fail = cli.Post("/v1/chat/completions", make_fast_image_chat_body(kTinyPngDataUri, "should fail cleanly").dump(), "application/json");
    REQUIRE(r_fail != nullptr, "failed reload returned null HTTP response");
    CHECK(r_fail->status == 500);
    CHECK(!srv.ctx_server.is_mmproj_loaded());

    auto r_txt_after_fail = cli.Post("/v1/chat/completions", make_fast_text_chat_body("text still works").dump(), "application/json");
    REQUIRE(r_txt_after_fail && r_txt_after_fail->status == 200, "text chat broken after mmproj reload failure");

    REQUIRE(std::rename(mmproj_backup.c_str(), mmproj_path.c_str()) == 0, "restore mmproj from backup failed");
    const int unloads_before_recover = on_unloaded_calls.load();
    auto r_recover = cli.Post("/v1/chat/completions", make_fast_image_chat_body(kTinyPngDataUri, "recovered image").dump(), "application/json");
    REQUIRE(r_recover && r_recover->status == 200, r_recover ? r_recover->body : "null response on recovery");
    CHECK(wait_for_mmproj_unload(srv.ctx_server, on_unloaded_calls, unloads_before_recover + 1));

    // 7h. Conversation reset fully drops the retained shell and allows fresh load afterward.
    const auto reset_res = srv.ctx_server.reset_conversation(0, 0, true);
    CHECK(reset_res.ok);
    CHECK(reset_res.mmproj_unloaded);
    CHECK(!srv.ctx_server.is_mmproj_loaded());

    const int unloads_before_reset_img = on_unloaded_calls.load();
    auto r_after_reset = cli.Post("/v1/chat/completions", make_fast_image_chat_body(kTinyPngDataUri, "after reset").dump(), "application/json");
    REQUIRE(r_after_reset && r_after_reset->status == 200, r_after_reset ? r_after_reset->body : "null response after reset");
    CHECK(wait_for_mmproj_unload(srv.ctx_server, on_unloaded_calls, unloads_before_reset_img + 1));
}

void test_case_8_non_hyperos_keeps_mmproj_resident(
        const std::string & model_path,
        const std::string & tmp_dir) {
    std::fprintf(stderr, "=== Case 8: Non-HyperOS default (unload_after_encode=false) keeps mmproj resident ===\n");
    const std::string mmproj_path = write_synthetic_qwen3vl_mmproj_gguf(tmp_dir + "/tiny-qwen3vl-resident.gguf");

    std::atomic<int> on_loaded_calls{0};
    std::atomic<int> on_unloaded_calls{0};

    EmbeddedVisionTestServer srv(
        {
            "test-server-deferred-mmproj",
            "-m", model_path,
            "-c", "256",
            "-np", "1",
            "-t", "2",
            "--no-warmup",
            "--jinja",
        },
        [&](server_context & ctx) {
            server_deferred_mmproj_config cfg{};
            cfg.path                = mmproj_path;
            cfg.use_gpu             = false;
            cfg.warmup              = false;
            cfg.allow_image         = true;
            cfg.allow_audio         = false;
            cfg.unload_after_encode = false;
            cfg.on_loaded = [&on_loaded_calls](bool) {
                on_loaded_calls.fetch_add(1, std::memory_order_acq_rel);
            };
            cfg.on_unloaded = [&on_unloaded_calls]() {
                on_unloaded_calls.fetch_add(1, std::memory_order_acq_rel);
            };
            ctx.set_deferred_mmproj(std::move(cfg));
        });

    auto cli = srv.make_client();
    auto r1 = cli.Post("/v1/chat/completions", make_fast_image_chat_body(kTinyPngDataUri, "resident one").dump(), "application/json");
    REQUIRE(r1 && r1->status == 200, r1 ? r1->body : "null response resident turn 1");
    CHECK(srv.ctx_server.is_mmproj_loaded());
    CHECK(on_loaded_calls.load() == 1);
    CHECK(on_unloaded_calls.load() == 0);

    auto r2 = cli.Post("/v1/chat/completions", make_fast_image_chat_body(kTinyRedPngDataUri, "resident two").dump(), "application/json");
    REQUIRE(r2 && r2->status == 200, r2 ? r2->body : "null response resident turn 2");
    CHECK(srv.ctx_server.is_mmproj_loaded());
    CHECK(on_loaded_calls.load() == 1);
    CHECK(on_unloaded_calls.load() == 0);
}

} // namespace

int main() {
    std::signal(SIGPIPE, SIG_IGN);
    llama_backend_init();

    const std::string tmp_dir = "/tmp/test-server-deferred-mmproj-" + std::to_string(::getpid());
    TempDirGuard dir_guard(tmp_dir);

    try {
        const std::string model_path = write_synthetic_llama_gguf(tmp_dir + "/tiny-llama.gguf", 1337);
        test_case_1_no_mmproj(model_path);
        test_case_2_deferred_mmproj_lazy_load(model_path);
        test_case_3_concurrent_first_image_requests(model_path);
        test_case_4_real_loader_failures_and_cpu_retry(model_path, tmp_dir);
        test_case_5_capability_mismatch_and_offline_http_url(model_path);
        test_case_6_prewarm_retry(model_path);
        test_case_7_real_mmproj_post_encode_unload_and_multiturn_reload(model_path, tmp_dir);
        test_case_8_non_hyperos_keeps_mmproj_resident(model_path, tmp_dir);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    llama_backend_free();

    std::fprintf(stderr, "\n=== test-server-deferred-mmproj summary: %d passed, %d failed ===\n",
                 g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
