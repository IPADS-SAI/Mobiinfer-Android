// Host checks for the graph-side MoE role/index contract (src/llama-moe-compute.h).
// Exercises non-self-inverse logical->slot reordering and confirms every
// auxiliary role resolves logical IDs while windowed main matrices use slots.

#include "../src/llama-moe-compute.h"
#include "../src/llama-moe-bindings.h"
#include "../src/llama-moe-model-spec.h"

#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace {
int failures = 0;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __func__, __LINE__, #expr); ++failures; } } while (0)

using namespace llama_moe;

// Small sentinel objects stand in for distinct ggml tensors.
int logical_obj = 10;
int slot_obj    = 20;

ggml_tensor * logical_tensor() { return reinterpret_cast<ggml_tensor *>(&logical_obj); }
ggml_tensor * slot_tensor()    { return reinterpret_cast<ggml_tensor *>(&slot_obj); }

// Lock physical family order independently from named graph-view order.
void test_family_publication() {
    int objects[4] = {};
    ggml_tensor * families[4];
    for (int i = 0; i < 4; ++i) families[i] = reinterpret_cast<ggml_tensor *>(&objects[i]);
    CHECK(expert_families[0].tensor == LLM_TENSOR_FFN_GATE_UP_EXPS);
    CHECK(expert_families[1].tensor == LLM_TENSOR_FFN_GATE_EXPS);
    CHECK(expert_families[2].tensor == LLM_TENSOR_FFN_UP_EXPS);
    CHECK(expert_families[3].tensor == LLM_TENSOR_FFN_DOWN_EXPS);
    CHECK(routed_family_bit("ffn_gate_exps") == 1);
    CHECK(routed_family_bit("ffn_up_exps") == 2);
    CHECK(routed_family_bit("ffn_down_exps") == 4);
    CHECK(routed_family_bit("ffn_gate_up_exps") == 8);
    CHECK(routed_family_bit("other") == 0);

    using namespace llama_moe_detail;
    llama_layer layer;
    layer.ffn_gate_up_exps = families[0];
    layer.ffn_gate_exps = families[1];
    layer.ffn_up_exps = families[2];
    layer.ffn_down_exps = families[3];
    // Use a different permutation for Decode so swapped phase members fail.
    layer.ffn_gate_up_exps_dec = families[3];
    layer.ffn_gate_exps_dec = families[2];
    layer.ffn_up_exps_dec = families[0];
    layer.ffn_down_exps_dec = families[1];
    const auto decode = expert_views(layer, true);
    CHECK(decode.gate_up == families[3] && decode.gate == families[2] &&
          decode.up == families[0] && decode.down == families[1]);
    layer.ffn_gate_exps_dec = nullptr;
    CHECK(!expert_views(layer, true).gate);
    const auto fallback = expert_views(layer, true, /*fallback_to_prefill=*/true);
    CHECK(fallback.up == decode.up && fallback.gate == layer.ffn_gate_exps &&
          fallback.gate_up == decode.gate_up && fallback.down == decode.down);
    auto prefill = expert_views(layer, false);
    for (int i = 0; i < 4; ++i) CHECK(expert_view(prefill, i) == families[i]);
    const uint8_t bits[] = { 8, 1, 2, 4 };
    const moe_expert_role roles[] = { moe_expert_role::MOE_EXPERT_ROLE_GATE_UP, moe_expert_role::MOE_EXPERT_ROLE_GATE,
                                    moe_expert_role::MOE_EXPERT_ROLE_UP, moe_expert_role::MOE_EXPERT_ROLE_DOWN };
    for (int i = 0; i < 4; ++i) {
        CHECK(expert_families[i].bit == bits[i]);
        CHECK(expert_families[i].role == roles[i]);
        CHECK(expert_family_index(bits[i]) == i);
        CHECK(moe_role_index_domain(expert_families[i].role) == moe_index_domain::MOE_INDEX_DOMAIN_SLOT);
    }
    for (uint8_t invalid : { 0, 3, 7, 9, 15, 255 }) {
        bool rejected = false;
        try { (void) expert_family_index(invalid); }
        catch (const std::invalid_argument &) { rejected = true; }
        CHECK(rejected);
    }

    moe_dynamic_dec_bindings bindings(1);
    bindings.publish(0, prefill);
    const auto * view = bindings.get(0);
    CHECK(view && view->gate_up == families[0] && view->gate == families[1] &&
          view->up == families[2] && view->down == families[3]);
    // Start with a legal split layout, then replace it by a fused layout.
    prefill.gate_up = nullptr;
    bindings.publish(0, prefill);
    view = bindings.get(0);
    CHECK(view && !view->gate_up && view->gate == families[1] &&
          view->up == families[2] && view->down == families[3]);
    prefill.gate_up = families[0];
    prefill.gate = prefill.up = nullptr;
    bindings.publish(0, prefill);
    view = bindings.get(0);
    CHECK(view && view->gate_up == families[0] && view->down == families[3]);
    CHECK(!view->gate && !view->up);
    // Reverting to split must clear the old fused tensor as well.
    prefill = expert_views(layer, false);
    prefill.gate_up = nullptr;
    bindings.publish(0, prefill);
    CHECK(!bindings.get(0)->gate_up);
    bindings.clear_layer(0);
    CHECK(!bindings.get(0));
    bindings.publish(0, prefill);
    bindings.clear_all();
    CHECK(!bindings.get(0));
}

void test_role_domains() {
    for (moe_expert_role r : { moe_expert_role::MOE_EXPERT_ROLE_UP, moe_expert_role::MOE_EXPERT_ROLE_GATE,
                               moe_expert_role::MOE_EXPERT_ROLE_DOWN, moe_expert_role::MOE_EXPERT_ROLE_GATE_UP }) {
        CHECK(moe_role_index_domain(r) == moe_index_domain::MOE_INDEX_DOMAIN_SLOT);
    }
    for (moe_expert_role r : { moe_expert_role::MOE_EXPERT_ROLE_UP_BIAS, moe_expert_role::MOE_EXPERT_ROLE_GATE_BIAS,
                               moe_expert_role::MOE_EXPERT_ROLE_DOWN_BIAS, moe_expert_role::MOE_EXPERT_ROLE_GATE_UP_BIAS,
                               moe_expert_role::MOE_EXPERT_ROLE_UP_SCALE, moe_expert_role::MOE_EXPERT_ROLE_GATE_SCALE,
                               moe_expert_role::MOE_EXPERT_ROLE_DOWN_SCALE }) {
        CHECK(moe_role_index_domain(r) == moe_index_domain::MOE_INDEX_DOMAIN_LOGICAL);
    }
    CHECK(moe_role_index_domain(static_cast<moe_expert_role>(255)) == moe_index_domain::MOE_INDEX_DOMAIN_NONE);
}

void test_reordered_roles_and_auxiliary_tensors() {
    // Non-self-inverse logical -> slot permutation: slot(logical) = perm[logical].
    const int32_t perm[8] = { 3, 0, 6, 1, 7, 5, 4, 2 };
    bool self_inverse = true;
    for (int i = 0; i < 8; ++i) {
        self_inverse = self_inverse && (perm[perm[i]] == i);
    }
    CHECK(!self_inverse);

    // Repeated logical expert 7 and 5 across two rows; 7 maps to slot 2, not 7.
    const int32_t logical_ids[4] = { 7, 5, 7, 1 };
    int32_t main_ids[4] = {};
    for (int i = 0; i < 4; ++i) {
        main_ids[i] = perm[logical_ids[i]];
    }
    CHECK(main_ids[0] == 2 && main_ids[2] == 2);
    CHECK(std::memcmp(logical_ids, main_ids, sizeof(logical_ids)) != 0);

    ggml_tensor * logical = logical_tensor();
    ggml_tensor * slot    = slot_tensor();

    const moe_expert_role main_roles[] = {
        moe_expert_role::MOE_EXPERT_ROLE_UP, moe_expert_role::MOE_EXPERT_ROLE_GATE,
        moe_expert_role::MOE_EXPERT_ROLE_DOWN, moe_expert_role::MOE_EXPERT_ROLE_GATE_UP,
    };
    for (moe_expert_role role : main_roles) {
        const moe_role_binding b = moe_bind_role(role, slot);
        CHECK(b.tensor == slot);
        CHECK(b.domain == moe_index_domain::MOE_INDEX_DOMAIN_SLOT);
        CHECK(moe_binding_ids(b, logical, slot) == slot);
    }

    const moe_expert_role aux_roles[] = {
        moe_expert_role::MOE_EXPERT_ROLE_UP_BIAS, moe_expert_role::MOE_EXPERT_ROLE_GATE_BIAS,
        moe_expert_role::MOE_EXPERT_ROLE_DOWN_BIAS, moe_expert_role::MOE_EXPERT_ROLE_GATE_UP_BIAS,
        moe_expert_role::MOE_EXPERT_ROLE_UP_SCALE, moe_expert_role::MOE_EXPERT_ROLE_GATE_SCALE,
        moe_expert_role::MOE_EXPERT_ROLE_DOWN_SCALE,
    };
    for (moe_expert_role role : aux_roles) {
        const moe_role_binding b = moe_bind_role(role, logical);
        CHECK(b.tensor == logical);
        CHECK(b.domain == moe_index_domain::MOE_INDEX_DOMAIN_LOGICAL);
        CHECK(moe_binding_ids(b, logical, slot) == logical);
    }

    // A fused gate_up matrix uses slot IDs; its full-axis bias and scale keep logical IDs.
    moe_weight_bindings w;
    w.gate_up = moe_bind_role(moe_expert_role::MOE_EXPERT_ROLE_GATE_UP, slot);
    w.gate_up_bias = moe_bind_role(moe_expert_role::MOE_EXPERT_ROLE_GATE_UP_BIAS, logical);
    w.up_scale = moe_bind_role(moe_expert_role::MOE_EXPERT_ROLE_UP_SCALE, logical);
    w.down_scale = moe_bind_role(moe_expert_role::MOE_EXPERT_ROLE_DOWN_SCALE, logical);
    CHECK(moe_binding_ids(w.gate_up, logical, slot) == slot);
    CHECK(moe_binding_ids(w.gate_up_bias, logical, slot) == logical);
    CHECK(moe_binding_ids(w.up_scale, logical, slot) == logical);
    CHECK(moe_binding_ids(w.down_scale, logical, slot) == logical);

    // Canonical LoRA key is carried by the role binding, independent of tensor name.
    w.gate_up.weight_name = "blk.2.ffn_gate_up_exps.weight";
    CHECK(std::strcmp(w.gate_up.weight_name, "blk.2.ffn_gate_up_exps.weight") == 0);
}

void test_matmul_split_order() {
    const int64_t k = 8;
    for (int64_t split = 0; split <= k + 2; ++split) {
        moe_rank_range a, b;
        moe_matmul_split_ranges(k, split, a, b);
        CHECK(a.begin == 0);
        CHECK(b.end == k);
        CHECK(a.end == b.begin);
        const int64_t clamped = split < 0 ? 0 : (split > k ? k : split);
        CHECK(a.width() == k - clamped);
        CHECK(b.width() == clamped);

        // Concatenating A then B visits every original rank exactly once in order.
        int64_t next = 0;
        for (int64_t r = a.begin; r < a.end; ++r) {
            CHECK(r == next++);
        }
        for (int64_t r = b.begin; r < b.end; ++r) {
            CHECK(r == next++);
        }
        CHECK(next == k);
    }

    // With a non-self-inverse reorder, slicing slots and logical IDs separately
    // keeps the same rank positions, so concatenation restores both original orders.
    const int32_t slot_ids[8]    = { 4, 1, 7, 0, 6, 2, 5, 3 };
    const int32_t logical_ids[8] = { 5, 3, 0, 7, 2, 6, 1, 4 };
    moe_rank_range a, b;
    moe_matmul_split_ranges(8, 3, a, b);
    int32_t merged_slot[8] = {};
    int32_t merged_logical[8] = {};
    int out = 0;
    for (int64_t r = a.begin; r < a.end; ++r) {
        merged_slot[out] = slot_ids[r];
        merged_logical[out] = logical_ids[r];
        ++out;
    }
    for (int64_t r = b.begin; r < b.end; ++r) {
        merged_slot[out] = slot_ids[r];
        merged_logical[out] = logical_ids[r];
        ++out;
    }
    CHECK(out == 8);
    CHECK(std::memcmp(merged_slot, slot_ids, sizeof(slot_ids)) == 0);
    CHECK(std::memcmp(merged_logical, logical_ids, sizeof(logical_ids)) == 0);
}

} // namespace

int main() {
    test_family_publication();
    test_role_domains();
    test_reordered_roles_and_auxiliary_tensors();
    test_matmul_split_order();
    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-moe-compute: all checks passed\n");
    return 0;
}
