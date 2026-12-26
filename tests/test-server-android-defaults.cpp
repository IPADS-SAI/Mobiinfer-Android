#define main server_android_entry_point_for_test
#include "../tools/server/server-android.cpp"
#undef main

#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

bool check(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
    }
    return condition;
}

void clear_target_scope() {
    unsetenv("LLAMA_Q4_TARGET_SYNC_SCOPE");
}

} // namespace

int main() {
#if defined(_WIN32)
    return 0;
#else
    common_params params;
    params.model.path = "/data/models/qwen4-35b-a3b-gsq-rco-q3k/model.gguf";
    params.speculative.types.push_back(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH);

    setenv("GGML_HEXAGON_ARCH", "v81", 1);
    clear_target_scope();
    apply_android_runtime_defaults(params);
    bool ok = check(std::string(std::getenv("LLAMA_Q4_TARGET_SYNC_SCOPE")) == "0",
                    "GSQ-RCO Q3_K on v81 defaults to sync scope 0");

    setenv("LLAMA_Q4_TARGET_SYNC_SCOPE", "2", 1);
    apply_android_runtime_defaults(params);
    ok &= check(std::string(std::getenv("LLAMA_Q4_TARGET_SYNC_SCOPE")) == "2",
                "explicit sync scope remains authoritative");

    setenv("GGML_HEXAGON_ARCH", "v79", 1);
    clear_target_scope();
    apply_android_runtime_defaults(params);
    ok &= check(std::string(std::getenv("LLAMA_Q4_TARGET_SYNC_SCOPE")) == "3",
                "non-v81 Q3_K keeps scope 3");

    unsetenv("GGML_HEXAGON_ARCH");
    clear_target_scope();
    return ok ? 0 : 1;
#endif
}
