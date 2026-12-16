#pragma once

#include "llama-model.h"

namespace llama_moe_detail {

// Generated from the same role registry as manifest metadata and bank order.
struct moe_expert_members {
    ggml_tensor * llama_layer::* prefill;
    ggml_tensor * llama_layer::* decode;
    ggml_tensor * llama_moe_routed_views::* view;
};
constexpr std::array<moe_expert_members, llama_moe::expert_families.size()> expert_members = {{
#define LLAMA_MOE_EXPERT_ROLE(role, key) \
    { &llama_layer::ffn_##role##_exps, &llama_layer::ffn_##role##_exps_dec, &llama_moe_routed_views::role },
#include "llama-moe-expert-roles.inc"
#undef LLAMA_MOE_EXPERT_ROLE
}};

inline ggml_tensor * & expert_view(llama_moe_routed_views & views, int family) {
    return views.*expert_members[family].view;
}

inline llama_moe_routed_views expert_views(const llama_layer & layer, bool decode, bool fallback_to_prefill = false) {
    llama_moe_routed_views views;
    for (const auto & members : expert_members) {
        auto * t = layer.*(decode ? members.decode : members.prefill);
        views.*members.view = t || !fallback_to_prefill ? t : layer.*members.prefill;
    }
    return views;
}

// First member of the slot runtime. Claims outlive its workers and arenas,
// including on a constructor exception.
class moe_context_lease {
public:
    explicit moe_context_lease(const llama_model & model) : model(model) {}
    moe_context_lease(const moe_context_lease &) = delete;
    moe_context_lease & operator=(const moe_context_lease &) = delete;

    ~moe_context_lease() {
        if (shared_bank) model.release_moe_shared_bank();
        if (dynamic) model.moe_release_dynamic_context();
    }
    bool acquire_dynamic() {
        if (dynamic) return false;
        dynamic = model.moe_claim_dynamic_context();
        return dynamic;
    }
    bool acquire_shared_bank() {
        if (shared_bank) return false;
        shared_bank = model.acquire_moe_shared_bank();
        return shared_bank;
    }

private:
    const llama_model & model;
    bool dynamic = false;
    bool shared_bank = false;
};

// Context-owned graph views. Publish all four families together at a quiescent
// graph boundary, after their arena has been fully allocated and validated.
class moe_dynamic_dec_bindings {
public:
    explicit moe_dynamic_dec_bindings(size_t n_layers) : views(n_layers) {}

    void publish(size_t il, const llama_moe_routed_views & view) noexcept {
        views[il] = view;
    }
    const llama_moe_routed_views * get(size_t il) const noexcept {
        const auto & view = views[il];
        return view.up || view.gate || view.down || view.gate_up ? &view : nullptr;
    }
    void clear_layer(size_t il) noexcept {
        views[il] = {};
    }
    void clear_all() noexcept {
        std::fill(views.begin(), views.end(), llama_moe_routed_views{});
    }

private:
    std::vector<llama_moe_routed_views> views;
};

} // namespace llama_moe_detail
