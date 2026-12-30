// Host unit tests for the MoE Logical / File-Position / Slot ID decoupling
// contract, role index domains, physical-to-named view bindings, and
// manifest-to-declaration execution compilation.

#include "../src/llama-moe-bindings.h"
#include "../src/llama-moe-compute.h"
#include "../src/llama-moe-experts.h"
#include "../src/llama-moe-model-spec.h"
#include "../src/llama-moe-live-union.h"
#include "../src/llama-moe-slot-manager.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

int failures = 0;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #expr); ++failures; } } while (0)

using namespace llama_moe;

int logical_obj = 10;
int slot_obj    = 20;

ggml_tensor * logical_tensor() { return reinterpret_cast<ggml_tensor *>(&logical_obj); }
ggml_tensor * slot_tensor()    { return reinterpret_cast<ggml_tensor *>(&slot_obj); }

// Compile-time guarantee: Logical ID, File Position, and Slot ID are distinct
// C++ types and cannot be silently interchanged.
static_assert(!std::is_same<moe_logical_id, moe_file_pos>::value,
              "moe_logical_id and moe_file_pos must be distinct types");
static_assert(!std::is_same<moe_logical_id, moe_slot_id>::value,
              "moe_logical_id and moe_slot_id must be distinct types");
static_assert(!std::is_same<moe_file_pos, moe_slot_id>::value,
              "moe_file_pos and moe_slot_id must be distinct types");

void test_typed_ids_and_file_position_mapping() {
    moe_logical_id invalid_l;
    moe_file_pos   invalid_f;
    moe_slot_id    invalid_s;
    CHECK(!invalid_l.valid() && !invalid_f.valid() && !invalid_s.valid());

    // Non-self-inverse bijection (3-cycle: 0->2, 1->0, 2->1, 3->3).
    const std::vector<int32_t> logical_to_pos = { 2, 0, 1, 3 };
    CHECK(resolve_file_pos(moe_logical_id{ 0 }, &logical_to_pos, 4) == moe_file_pos{ 2 });
    CHECK(resolve_file_pos(moe_logical_id{ 1 }, &logical_to_pos, 4) == moe_file_pos{ 0 });
    CHECK(resolve_file_pos(moe_logical_id{ 2 }, &logical_to_pos, 4) == moe_file_pos{ 1 });
    CHECK(resolve_file_pos(moe_logical_id{ 3 }, &logical_to_pos, 4) == moe_file_pos{ 3 });

    // Identity fallback when no permutation table is supplied.
    CHECK(resolve_file_pos(moe_logical_id{ 2 }, nullptr, 4) == moe_file_pos{ 2 });

    // Out-of-range logical IDs or table entries return invalid file positions.
    CHECK(!resolve_file_pos(moe_logical_id{ -1 }, &logical_to_pos, 4).valid());
    CHECK(!resolve_file_pos(moe_logical_id{ 4 }, &logical_to_pos, 4).valid());
    const std::vector<int32_t> corrupt_table = { 0, 99, 1, 2 };
    CHECK(!resolve_file_pos(moe_logical_id{ 1 }, &corrupt_table, 4).valid());

    // Record byte offset calculation + overflow guard.
    CHECK(file_record_offset(moe_file_pos{ 2 }, 4096, 512) == 2u * 4096u + 512u);

    bool threw_invalid = false;
    try {
        (void) file_record_offset(moe_file_pos{ -1 }, 4096, 0);
    } catch (const std::invalid_argument &) {
        threw_invalid = true;
    }
    CHECK(threw_invalid);

    bool threw_overflow = false;
    try {
        (void) file_record_offset(moe_file_pos{ 2 }, std::numeric_limits<size_t>::max() / 2 + 1, 0);
    } catch (const std::overflow_error &) {
        threw_overflow = true;
    }
    CHECK(threw_overflow);
}

void test_role_index_domains_and_split_ranges() {
    // Main weight matrices MUST consume resident SLOT IDs.
    for (auto role : {
            moe_expert_role::MOE_EXPERT_ROLE_UP,
            moe_expert_role::MOE_EXPERT_ROLE_GATE,
            moe_expert_role::MOE_EXPERT_ROLE_DOWN,
            moe_expert_role::MOE_EXPERT_ROLE_GATE_UP }) {
        CHECK(moe_role_index_domain(role) == moe_index_domain::MOE_INDEX_DOMAIN_SLOT);
        const auto binding = moe_bind_role(role, slot_tensor());
        CHECK(binding.tensor == slot_tensor());
        CHECK(moe_binding_ids(binding, logical_tensor(), slot_tensor()) == slot_tensor());
    }

    // Auxiliary full tables (biases, scales) MUST consume router LOGICAL IDs.
    for (auto role : {
            moe_expert_role::MOE_EXPERT_ROLE_UP_BIAS,
            moe_expert_role::MOE_EXPERT_ROLE_GATE_BIAS,
            moe_expert_role::MOE_EXPERT_ROLE_DOWN_BIAS,
            moe_expert_role::MOE_EXPERT_ROLE_GATE_UP_BIAS,
            moe_expert_role::MOE_EXPERT_ROLE_UP_SCALE,
            moe_expert_role::MOE_EXPERT_ROLE_GATE_SCALE,
            moe_expert_role::MOE_EXPERT_ROLE_DOWN_SCALE }) {
        CHECK(moe_role_index_domain(role) == moe_index_domain::MOE_INDEX_DOMAIN_LOGICAL);
        const auto binding = moe_bind_role(role, logical_tensor());
        CHECK(moe_binding_ids(binding, logical_tensor(), slot_tensor()) == logical_tensor());
    }

    // FILE_POS and NONE never bind to graph index tensors.
    moe_role_binding file_binding;
    file_binding.domain = moe_index_domain::MOE_INDEX_DOMAIN_FILE_POS;
    CHECK(moe_binding_ids(file_binding, logical_tensor(), slot_tensor()) == nullptr);
    moe_role_binding none_binding;
    CHECK(moe_binding_ids(none_binding, logical_tensor(), slot_tensor()) == nullptr);

    // Matmul split ranges partition [0, K) cleanly without dropping or duplicating ranks.
    moe_rank_range a, b;
    moe_matmul_split_ranges(8, 3, a, b);
    CHECK(a.begin == 0 && a.end == 5 && a.width() == 5);
    CHECK(b.begin == 5 && b.end == 8 && b.width() == 3);

    moe_matmul_split_ranges(8, 0, a, b);
    CHECK(a.width() == 8 && b.width() == 0);

    moe_matmul_split_ranges(8, 16, a, b);
    CHECK(a.width() == 0 && b.width() == 8);

    moe_matmul_split_ranges(8, -2, a, b);
    CHECK(a.width() == 8 && b.width() == 0);
}

void test_family_publication_and_dynamic_bindings() {
    int objects[4] = {};
    ggml_tensor * families[4];
    for (int i = 0; i < 4; ++i) {
        families[i] = reinterpret_cast<ggml_tensor *>(&objects[i]);
    }

    CHECK(expert_families[0].tensor == LLM_TENSOR_FFN_GATE_UP_EXPS);
    CHECK(expert_families[1].tensor == LLM_TENSOR_FFN_GATE_EXPS);
    CHECK(expert_families[2].tensor == LLM_TENSOR_FFN_UP_EXPS);
    CHECK(expert_families[3].tensor == LLM_TENSOR_FFN_DOWN_EXPS);
    CHECK(routed_family_bit("ffn_gate_exps") == MOE_EXPERT_FAMILY_BIT_GATE);
    CHECK(routed_family_bit("ffn_up_exps") == MOE_EXPERT_FAMILY_BIT_UP);
    CHECK(routed_family_bit("ffn_down_exps") == MOE_EXPERT_FAMILY_BIT_DOWN);
    CHECK(routed_family_bit("ffn_gate_up_exps") == MOE_EXPERT_FAMILY_BIT_GATE_UP);
    CHECK(routed_family_bit("other") == 0);

    using namespace llama_moe_detail;
    llama_layer layer;
    layer.ffn_gate_up_exps = families[0];
    layer.ffn_gate_exps    = families[1];
    layer.ffn_up_exps      = families[2];
    layer.ffn_down_exps    = families[3];
    // Distinct permutation for Decode so swapped phase members fail immediately.
    layer.ffn_gate_up_exps_dec = families[3];
    layer.ffn_gate_exps_dec    = families[2];
    layer.ffn_up_exps_dec      = families[0];
    layer.ffn_down_exps_dec    = families[1];

    const auto decode = expert_views(layer, true);
    CHECK(decode.gate_up == families[3] && decode.gate == families[2] &&
          decode.up == families[0] && decode.down == families[1]);

    layer.ffn_gate_exps_dec = nullptr;
    CHECK(!expert_views(layer, true).gate);
    const auto fallback = expert_views(layer, true, /*fallback_to_prefill=*/true);
    CHECK(fallback.up == decode.up && fallback.gate == layer.ffn_gate_exps &&
          fallback.gate_up == decode.gate_up && fallback.down == decode.down);

    auto prefill = expert_views(layer, false);
    for (int i = 0; i < 4; ++i) {
        CHECK(expert_view(prefill, i) == families[i]);
    }

    const uint8_t bits[] = {
        MOE_EXPERT_FAMILY_BIT_GATE_UP,
        MOE_EXPERT_FAMILY_BIT_GATE,
        MOE_EXPERT_FAMILY_BIT_UP,
        MOE_EXPERT_FAMILY_BIT_DOWN,
    };
    const moe_expert_role roles[] = {
        moe_expert_role::MOE_EXPERT_ROLE_GATE_UP,
        moe_expert_role::MOE_EXPERT_ROLE_GATE,
        moe_expert_role::MOE_EXPERT_ROLE_UP,
        moe_expert_role::MOE_EXPERT_ROLE_DOWN,
    };
    for (int i = 0; i < 4; ++i) {
        CHECK(expert_families[i].bit == bits[i]);
        CHECK(expert_families[i].role == roles[i]);
        CHECK(expert_family_index(bits[i]) == i);
        CHECK(moe_role_index_domain(expert_families[i].role) == moe_index_domain::MOE_INDEX_DOMAIN_SLOT);
    }
    for (uint8_t invalid : { 0, 3, 7, 9, 15, 255 }) {
        bool rejected = false;
        try {
            (void) expert_family_index(invalid);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        CHECK(rejected);
    }

    // Phase 2 dynamic view binding seam: full-layer atomic publish/clear.
    moe_dynamic_dec_bindings bindings(2);
    CHECK(bindings.get(0) == nullptr && bindings.get(1) == nullptr && bindings.get(99) == nullptr);
    bindings.publish(0, prefill);
    const auto * view = bindings.get(0);
    CHECK(view && view->gate_up == families[0] && view->gate == families[1] &&
          view->up == families[2] && view->down == families[3]);
    // Switching from split to fused clears obsolete split pointers.
    llama_moe_routed_views fused_view;
    fused_view.gate_up = families[0];
    fused_view.down = families[3];
    bindings.publish(0, fused_view);
    view = bindings.get(0);
    CHECK(view && view->gate_up == families[0] && view->down == families[3] &&
          !view->gate && !view->up);
    bindings.clear_layer(0);
    CHECK(bindings.get(0) == nullptr);
    bindings.publish(1, fused_view);
    CHECK(bindings.get(1) != nullptr);
    // Out-of-bounds publish must be a safe no-op.
    bindings.publish(99, fused_view);
    CHECK(bindings.get(99) == nullptr);
    bindings.clear_all();
    CHECK(bindings.get(1) == nullptr);

    // Context isolation: two independent dynamic binding tables sharing an
    // immutable const llama_layer never mutate the model or alias each other.
    const llama_layer & immutable_layer = layer;
    moe_dynamic_dec_bindings ctx_a(1);
    moe_dynamic_dec_bindings ctx_b(1);
    llama_moe_routed_views a_view;
    a_view.gate = families[1];
    a_view.up   = families[2];
    a_view.down = families[3];
    llama_moe_routed_views b_view;
    b_view.gate_up = families[0];
    b_view.down    = families[3];
    ctx_a.publish(0, a_view);
    ctx_b.publish(0, b_view);
    CHECK(ctx_a.get(0) && ctx_a.get(0)->gate == families[1] && !ctx_a.get(0)->gate_up);
    CHECK(ctx_b.get(0) && ctx_b.get(0)->gate_up == families[0] && !ctx_b.get(0)->gate);
    // Clearing ctx_a leaves ctx_b and the immutable model layer untouched.
    ctx_a.clear_all();
    CHECK(ctx_a.get(0) == nullptr);
    CHECK(ctx_b.get(0) && ctx_b.get(0)->gate_up == families[0]);
    CHECK(immutable_layer.ffn_up_exps_dec == families[0]);
}

struct temp_dir_guard {
    std::filesystem::path dir;
    explicit temp_dir_guard(const char * tag) {
        const long pid =
#if defined(_WIN32)
            (long) _getpid();
#else
            (long) getpid();
#endif
        dir = std::filesystem::temp_directory_path() / (std::string(tag) + "-" + std::to_string(pid));
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir);
    }
    ~temp_dir_guard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

// End-to-end verification that llama_moe_experts loads a manifest, preserves
// non-self-inverse logical->file_pos mapping, and compiles execution plans
// against moe_model_declaration while rejecting mismatched arch/dimensions.
void test_manifest_compile_and_order() {
    temp_dir_guard tmp("test-moe-compute-manifest");

    // Tiny valid Q4_0 geometry: n_embd=32, n_ff_exp=32, n_expert=4, n_expert_used=2, 2 layers.
    // Q4_0 block=32, type_size=18 -> 32x32 matrix = 32 * 18 = 576 bytes per expert.
    const size_t bpe = 576;
    const size_t stride = 3 * bpe;
    const size_t shard_bytes = 4 * stride;

    for (int il = 0; il < 2; ++il) {
        std::ofstream bin(tmp.dir / ("layer_" + std::to_string(il) + ".bin"), std::ios::binary);
        std::vector<char> zeros(shard_bytes, 0);
        bin.write(zeros.data(), (std::streamsize) zeros.size());
    }

    // position_to_logical = [1, 2, 0, 3] => inverse logical_to_position = [2, 0, 1, 3] (non-self-inverse!).
    const std::string manifest_json = R"({
        "schema_version": 1,
        "experts_kind": "omni_moe_gguf",
        "layout": "layer_major_expert",
        "model": {
            "arch": "qwen4exp",
            "expert_count": 4,
            "expert_used_count": 2
        },
        "entries": [
            { "layer": 0, "tensor_name": "blk.0.ffn_gate_exps.weight", "tensor_family": "ffn_gate_exps",
              "repacked_file": "layer_0.bin", "quant_type": "q4_0", "repacked_offset": 0,
              "exact_byte_length": 2304, "bytes_per_expert": 576, "expert_stride": 1728, "shape": [32, 32, 4] },
            { "layer": 0, "tensor_name": "blk.0.ffn_up_exps.weight", "tensor_family": "ffn_up_exps",
              "repacked_file": "layer_0.bin", "quant_type": "q4_0", "repacked_offset": 576,
              "exact_byte_length": 2304, "bytes_per_expert": 576, "expert_stride": 1728, "shape": [32, 32, 4] },
            { "layer": 0, "tensor_name": "blk.0.ffn_down_exps.weight", "tensor_family": "ffn_down_exps",
              "repacked_file": "layer_0.bin", "quant_type": "q4_0", "repacked_offset": 1152,
              "exact_byte_length": 2304, "bytes_per_expert": 576, "expert_stride": 1728, "shape": [32, 32, 4] },
            { "layer": 1, "tensor_name": "blk.1.ffn_gate_exps.weight", "tensor_family": "ffn_gate_exps",
              "repacked_file": "layer_1.bin", "quant_type": "q4_0", "repacked_offset": 0,
              "exact_byte_length": 2304, "bytes_per_expert": 576, "expert_stride": 1728, "shape": [32, 32, 4] },
            { "layer": 1, "tensor_name": "blk.1.ffn_up_exps.weight", "tensor_family": "ffn_up_exps",
              "repacked_file": "layer_1.bin", "quant_type": "q4_0", "repacked_offset": 576,
              "exact_byte_length": 2304, "bytes_per_expert": 576, "expert_stride": 1728, "shape": [32, 32, 4] },
            { "layer": 1, "tensor_name": "blk.1.ffn_down_exps.weight", "tensor_family": "ffn_down_exps",
              "repacked_file": "layer_1.bin", "quant_type": "q4_0", "repacked_offset": 1152,
              "exact_byte_length": 2304, "bytes_per_expert": 576, "expert_stride": 1728, "shape": [32, 32, 4] }
        ],
        "expert_order": {
            "format": "dpsk-pack-order-v1",
            "direction": "position_to_logical",
            "orders": {
                "0": [1, 2, 0, 3],
                "1": [3, 0, 1, 2]
            }
        }
    })";

    {
        std::ofstream out(tmp.dir / "manifest.json");
        out << manifest_json;
    }

    llama_moe_experts experts(tmp.dir.string().c_str());
    CHECK(experts.pack_layout() == moe_pack_layout::MOE_PACK_LAYOUT_RAW);
    CHECK(experts.model_arch() == "qwen4exp");
    CHECK(experts.layer_count() == 2);
    CHECK(experts.layer_families(0) == moe_expert_family_split);
    CHECK(experts.layer_families(1) == moe_expert_family_split);
    CHECK(experts.layer_families(2) == 0);

    // Non-self-inverse lookup: logical 0 -> file_pos 2 on layer 0, logical 0 -> file_pos 1 on layer 1.
    CHECK(experts.file_pos_for(0, moe_logical_id{ 0 }) == moe_file_pos{ 2 });
    CHECK(experts.file_pos_for(0, moe_logical_id{ 1 }) == moe_file_pos{ 0 });
    CHECK(experts.file_pos_for(0, moe_logical_id{ 2 }) == moe_file_pos{ 1 });
    CHECK(experts.file_pos_for(1, moe_logical_id{ 0 }) == moe_file_pos{ 1 });
    CHECK(experts.file_pos_for(1, moe_logical_id{ 3 }) == moe_file_pos{ 0 });

    moe_model_meta meta;
    meta.n_layer = 2;
    meta.n_expert = 4;
    meta.n_expert_used = 2;
    meta.n_embd = 32;
    meta.n_ff_exp = 32;
    const auto decl = moe_model_declare(LLM_ARCH_QWEN4EXP, meta);
    const auto plan = experts.compile_execution(decl);
    CHECK(plan.size() == 2);
    CHECK(plan[0].slots && plan[0].standard_split && plan[0].paging);
    CHECK(plan[1].slots && plan[1].standard_split && plan[1].paging);
    CHECK(paging_rejection(plan) == nullptr);

    // Mismatched arch must be rejected.
    bool arch_mismatch = false;
    try {
        (void) experts.compile_execution(moe_model_declare(LLM_ARCH_QWEN35MOE, meta));
    } catch (const std::runtime_error &) {
        arch_mismatch = true;
    }
    CHECK(arch_mismatch);

    // Mismatched n_ff_exp must be rejected.
    moe_model_meta bad_meta = meta;
    bad_meta.n_ff_exp = 64;
    bool shape_mismatch = false;
    try {
        (void) experts.compile_execution(moe_model_declare(LLM_ARCH_QWEN4EXP, bad_meta));
    } catch (const std::runtime_error &) {
        shape_mismatch = true;
    }
    CHECK(shape_mismatch);

    // Malicious repacked_file traversal paths must be rejected at manifest load time.
    for (const char * bad_file : { "../escape.bin", "..\\\\escape.bin", "shards/", "a//b.bin" }) {
        temp_dir_guard bad_tmp("test-moe-compute-badpath");
        std::ofstream bad_out(bad_tmp.dir / "manifest.json");
        bad_out << R"({
            "schema_version": 1,
            "experts_kind": "omni_moe_gguf",
            "layout": "layer_major_expert",
            "model": { "arch": "qwen4exp", "expert_count": 4, "expert_used_count": 2 },
            "entries": [{
                "layer": 0, "tensor_name": "blk.0.ffn_gate_exps.weight",
                "tensor_family": "ffn_gate_exps", "repacked_file": ")" << bad_file << R"(",
                "quant_type": "q4_0", "repacked_offset": 0,
                "exact_byte_length": 2304, "bytes_per_expert": 576, "expert_stride": 1728
            }]
        })";
        bad_out.close();

        bool rejected = false;
        try {
            llama_moe_experts bad_experts(bad_tmp.dir.string().c_str());
            (void) bad_experts;
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        CHECK(rejected);
    }
}

void check_same_occupancy(const slot_manager & cache, const std::vector<int32_t> & ids) {
    std::array<uint8_t, 256> mask{};
    for (int32_t id : ids) {
        mask[id] = 1;
    }
    const auto scan = cache.occupancy_of(mask.data());
    const auto indexed = cache.occupancy_of(ids.data(), ids.size());
    CHECK(scan.resident == indexed.resident);
    CHECK(scan.loading == indexed.loading);
    CHECK(scan.pinned == indexed.pinned);
    CHECK(scan.evictable == indexed.evictable);
}

void test_indexed_occupancy_lifecycle() {
    std::mutex mutex;
    slot_manager cache(mutex, 256, 80, 72, true, 8, true);
    const std::lock_guard<std::mutex> lock(mutex);
    cache.set_slot_backed_range(64, 72, false);
    cache.set_persistent(4, true);
    const auto queued = cache.enqueue(2, {}).request;
    const auto prefetch = cache.start_queued(queued).request;
    const auto demand = cache.acquire(4, {}).request;
    CHECK(cache.complete(demand));
    check_same_occupancy(cache, {2});
    check_same_occupancy(cache, {2, 4, 99});

    CHECK(cache.complete(prefetch));
    cache.set_hints({4, 2});
    cache.pin(2);
    check_same_occupancy(cache, {});
    check_same_occupancy(cache, {4});
    check_same_occupancy(cache, {2, 4});
    cache.unpin(2);
    check_same_occupancy(cache, {4});
    cache.touch(2);
    const auto failed = cache.acquire(8, {}).request;
    CHECK(cache.fail(failed, {}));
    check_same_occupancy(cache, {2, 4, 8});
    cache.reset_binding();
    check_same_occupancy(cache, {2, 4, 8});
}

void test_backed_window_admission_scan() {
    constexpr int chunks = 8;
    for (int width : {80, 96, 112, 128, 160}) {
        const int chunk_width = width / chunks;
        for (int mask = 0; mask < (1 << chunks); ++mask) {
            for (int end : {width - chunk_width - 3, width, width + 1}) {
                std::vector<int32_t> baseline;
                std::vector<int32_t> indexed;
                for (int slot = 3; slot < end; ++slot) {
                    const int chunk = slot / chunk_width;
                    if (chunk < chunks && !(mask & (1 << chunk))) {
                        baseline.push_back(slot);
                    }
                }
                visit_backed_window_slots(3, end, chunk_width, chunks, (uint8_t) mask,
                    [&](int32_t slot) { indexed.push_back(slot); });
                CHECK(baseline == indexed);
            }
        }
        int visited = 0;
        visit_backed_window_slots(0, width, chunk_width, chunks, 0b11111100,
            [&](int32_t) { ++visited; });
        CHECK(visited == 2 * chunk_width);
        std::printf("paged admission W=%d backed_slots=%d chunk_probes=%d (was %d slot backing probes)\n",
                    width, visited, chunks, width);
    }
}

struct duplex_trace_result {
    int decode_hits = 0;
    int decode_routes = 0;
    int prefill_reads = 0;
    int slot_evictions = 0;
    int occupancy_probes = 0;
};

duplex_trace_result run_duplex_trace(int width, int max_rows, bool indexed) {
    constexpr int32_t expert_count = 256;
    constexpr int32_t top_k = 8;
    constexpr int32_t layers = 40;
    constexpr int32_t prefill_rows[] = {64, 14, 96, 160};
    constexpr int32_t decode_rows[] = {20, 30, 40, 50};
    duplex_trace_result result;

    for (int32_t layer = 0; layer < layers; ++layer) {
        std::mutex mutex;
        const auto policy = width <= 128 ? slot_manager::evict_policy::lrfu : slot_manager::evict_policy::lru;
        slot_manager cache(mutex, expert_count, width, width, true, 0, false, policy);
        const std::lock_guard<std::mutex> lock(mutex);
        const auto logical_id = [layer](int32_t id) { return (id + 11 * layer) % expert_count; };
        auto demand = [&](const std::vector<int32_t> & committed_routes, int32_t rows, bool decode) {
            std::array<uint8_t, expert_count> mask{};
            std::vector<int32_t> ids;
            for (int32_t expert : committed_routes) {
                if (!mask[expert]) {
                    ids.push_back(expert);
                    mask[expert] = 1;
                }
            }

            check_same_occupancy(cache, ids);
            const auto occupancy = indexed
                ? cache.occupancy_of(ids.data(), ids.size())
                : cache.occupancy_of(mask.data());
            result.occupancy_probes += indexed ? (int) ids.size() : width;
            const auto decision = decide_admission((int32_t) ids.size(),
                width - occupancy.loading - occupancy.pinned - occupancy.evictable, occupancy.evictable);
            CHECK(decision.v != admission_decision::verdict::bank);
            cache.pin_selected(committed_routes.data(), committed_routes.size());
            for (int32_t expert : ids) {
                const auto claim = cache.acquire(expert, {});
                if (decode) {
                    ++result.decode_routes;
                    result.decode_hits += claim.action == slot_manager::outcome::reused;
                } else {
                    result.prefill_reads += claim.owner;
                }
                result.slot_evictions += (bool) claim.victim;
                if (claim.owner) {
                    CHECK(cache.complete(claim.request));
                }
                CHECK(cache.resident_slot(expert) == claim.request.slot);
            }
            cache.begin_step(rows);
            for (size_t i = 0; i < committed_routes.size(); ++i) {
                cache.touch(committed_routes[i], nullptr, (int32_t) (i % top_k));
            }
            cache.release_selected();
        };

        // Text/vision routes use up to 120 transient experts. Decode cycles
        // through a disjoint 32-expert hot set. Bank prefill has disjoint storage
        // and zero-evict decode residency. The listen pause has no routing.
        for (size_t turn = 0; turn < std::size(prefill_rows); ++turn) {
            const int32_t rows = prefill_rows[turn];
            if (rows <= max_rows) {
                std::vector<int32_t> routes;
                for (int32_t i = 0; i < rows * top_k; ++i) {
                    routes.push_back(logical_id(32 + i % 120));
                }
                demand(routes, rows, false);
            } else {
                result.prefill_reads += std::min(rows * top_k, 120);
            }
            for (int32_t row = 0; row < decode_rows[turn]; ++row) {
                std::vector<int32_t> routes;
                for (int32_t rank = 0; rank < top_k; ++rank) {
                    routes.push_back(logical_id((row % 4) * top_k + rank));
                }
                demand(routes, 1, true);
            }
        }
    }
    return result;
}

void test_duplex_live_union_admission() {
    for (int width : {80, 96, 112, 128, 160}) {
        for (int max_rows : {1, live_union_max_rows(160, 8, 256, width)}) {
            const auto scan = run_duplex_trace(width, max_rows, false);
            const auto indexed = run_duplex_trace(width, max_rows, true);
            const bool short_prefill_in_window = max_rows >= 14;
            const int displaced = short_prefill_in_window ? std::max(0, 144 - width) : 0;
            CHECK(scan.decode_routes == 44800);
            CHECK(scan.decode_hits == (1088 - displaced) * 40);
            CHECK(scan.prefill_reads == 472 * 40);
            CHECK(scan.decode_hits == indexed.decode_hits);
            CHECK(scan.decode_routes == indexed.decode_routes);
            CHECK(scan.prefill_reads == indexed.prefill_reads);
            CHECK(scan.slot_evictions == indexed.slot_evictions);
            CHECK(scan.slot_evictions == 2 * displaced * 40);
            CHECK(scan.occupancy_probes == (140 + short_prefill_in_window) * width * 40);
            CHECK(indexed.occupancy_probes == (1120 + (short_prefill_in_window ? 112 : 0)) * 40);
            std::printf("duplex W=%d max_rows=%d decode_hits=%d/%d prefill_reads=%d evictions=%d occupancy_probes=%d->%d\n",
                        width, max_rows, scan.decode_hits, scan.decode_routes, scan.prefill_reads,
                        scan.slot_evictions, scan.occupancy_probes, indexed.occupancy_probes);
        }
    }
}

} // namespace

int main() {
    test_typed_ids_and_file_position_mapping();
    test_role_index_domains_and_split_ranges();
    test_family_publication_and_dynamic_bindings();
    test_manifest_compile_and_order();
    test_indexed_occupancy_lifecycle();
    test_backed_window_admission_scan();
    test_duplex_live_union_admission();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok   moe-compute\n");
    return 0;
}
