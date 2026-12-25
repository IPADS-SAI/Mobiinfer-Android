// Each mutation must prevent model loading. Restoring the manifest in the
// same process must allow the normal one-layer Qwen3MoE decode to succeed.
#include "test-moe-fixture.h"
#include "../vendor/nlohmann/json.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

void write_manifest(const fs::path & path, const json & manifest) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(path);
    out << manifest << '\n';
    out.close();
}

void expect_rejected(const char * model_path, const fs::path & scratch,
                     const json & manifest, const char * mutation) {
    write_manifest(scratch / "manifest.json", manifest);
    const auto dir = scratch.string();
    moe_test::ErrorLog errors;
    llama_model_ptr model(llama_model_load_from_file(model_path, moe_test::cpu_model_params(dir.c_str())));
    if (model || !errors.seen) {
        throw std::runtime_error(std::string("Expected rejection with an error for ") + mutation);
    }
}

json::iterator find_tensor(json & entries, const char * name) {
    auto it = std::find_if(entries.begin(), entries.end(), [name](const json & entry) {
        return entry.at("tensor_name") == name;
    });
    if (it == entries.end()) {
        throw std::runtime_error(std::string("Missing fixture tensor ") + name);
    }
    return it;
}

} // namespace

int main(int argc, char ** argv) try {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <source-experts-dir> <new-scratch-dir>\n", argv[0]);
        return 2;
    }
    const fs::path source = argv[2];
    const fs::path scratch = argv[3];
    if (!fs::create_directory(scratch)) {
        std::fprintf(stderr, "Scratch directory must be a new path\n");
        return 2;
    }
    fs::copy_file(source / "layer_000.bin", scratch / "layer_000.bin");
    const json valid = json::parse(std::ifstream(source / "manifest.json"));
    moe_test::BackendGuard backend;

    json bad = valid;
    auto & used = bad.at("model").at("expert_used_count");
    used = used.get<int>() + 1;
    expect_rejected(argv[1], scratch, bad, "expert count mismatch");

    bad = valid;
    auto gate = find_tensor(bad.at("entries"), "blk.0.ffn_gate_exps.weight");
    for (const char * field : { "exact_byte_length", "bytes_per_expert" }) {
        auto & bytes = gate->at(field);
        bytes = bytes.get<int64_t>() / 2;
    }
    expect_rejected(argv[1], scratch, bad, "tensor size mismatch");

    bad = valid;
    auto & entries = bad.at("entries");
    entries.erase(find_tensor(entries, "blk.0.ffn_up_exps.weight"));
    expect_rejected(argv[1], scratch, bad, "missing routed tensor");

    write_manifest(scratch / "manifest.json", valid);
    llama_model_ptr model(llama_model_load_from_file(argv[1], moe_test::cpu_model_params(argv[3])));
    if (!model) {
        throw std::runtime_error("Failed to load the restored manifest");
    }
    llama_context_ptr ctx(llama_init_from_model(model.get(), moe_test::cpu_context_params()));
    llama_token next = -1;
    if (!ctx || !moe_test::check_qwen3_decode(ctx.get(), next)) {
        throw std::runtime_error("Failed to decode after restoring the manifest");
    }
    return 0;
} catch (const std::exception & err) {
    std::fprintf(stderr, "FAIL: %s\n", err.what());
    return 1;
}
