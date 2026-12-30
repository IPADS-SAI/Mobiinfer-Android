#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <vector>

namespace {
constexpr int side = 64;

struct fixture {
    ggml_context * ctx = ggml_init({1024*1024, nullptr, false});
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, side, side, 3);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, side);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    ggml_tensor * out = ggml_mul_mat_id(ctx, w, x, ids);
    ggml_cgraph * graph = ggml_new_graph(ctx);

    fixture() {
        ggml_set_name(w, "same-name");
        std::fill_n(static_cast<float *>(w->data), ggml_nelements(w), 1.f);
        std::fill_n(static_cast<float *>(x->data), side, 1.f);
        static_cast<int32_t *>(ids->data)[0] = 2;
        static_cast<int32_t *>(ids->data)[1] = 0;
        ggml_build_forward_expand(graph, out);
    }

    ~fixture() { ggml_free(ctx); }

    void check(int nth, float factor) {
        auto plan = ggml_graph_plan(graph, nth, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        GGML_ASSERT(ggml_graph_compute(graph, &plan) == GGML_STATUS_SUCCESS);
        const float * y = static_cast<const float *>(out->data);
        for (int i = 0; i < side; ++i) {
            GGML_ASSERT(y[i] == side * factor);
            GGML_ASSERT(y[i + side] == side); // expert 0 falls back independently
        }
    }
};

struct owner {
    std::vector<float> data;
    std::atomic<int> plans{0};
    bool decline = false;
    std::atomic<bool> block_one{false};
    std::promise<void> entered, resume;

    explicit owner(float factor) : data(side * side, factor) {}
    static bool prepare(void * opaque, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                        const int64_t * usage) {
        auto & state = *static_cast<owner *>(opaque);
        ++state.plans;
        GGML_ASSERT(usage[0] == 1 && usage[1] == 0 && usage[2] == 1);
        return !state.decline;
    }
    static const void * read(void * opaque, const ggml_tensor *, int expert) {
        auto & state = *static_cast<owner *>(opaque);
        GGML_ASSERT(expert == 0 || expert == 2);
        if (expert == 0) {
            return nullptr;
        }
        if (state.block_one.exchange(false)) {
            state.entered.set_value();
            state.resume.get_future().wait();
        }
        return state.data.data();
    }
    ggml_cpu_moe_provider callbacks() { return {this, prepare, read, nullptr}; }
};

struct split : fixture {
    ggml_tensor * gate_w = ggml_dup_tensor(ctx, w);
    ggml_tensor * down_w = ggml_dup_tensor(ctx, w);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, gate_w, x, ids);
    ggml_tensor * act = ggml_swiglu_split(ctx, gate, out);
    ggml_tensor * down = ggml_mul_mat_id(ctx, down_w, act, ids);
    int calls = 0;
    bool decline = false;
    bool block = false;
    std::promise<void> entered, resume;

    split() {
        ggml_set_f32(gate_w, 1.f);
        ggml_set_f32(down_w, 1.f);
        ggml_build_forward_expand(graph, down);
        GGML_ASSERT(ggml_graph_n_nodes(graph) == 4);
    }

    static bool fuse(void * opaque, const ggml_tensor * up, const ggml_tensor * gate, ggml_tensor * down) {
        auto & s = *static_cast<split *>(opaque);
        GGML_ASSERT(up == s.out && gate == s.gate && down == s.down);
        ++s.calls;
        if (s.decline) {
            return false;
        }
        if (s.block) {
            s.entered.set_value();
            s.resume.get_future().wait();
        }
        ggml_set_f32(down, -2.f); // sentinel distinct from any CPU result
        return true;
    }

    ggml_cpu_moe_provider callbacks() {
        return {this, [](void *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
                         const int64_t *) { return false; },
                [](void *, const ggml_tensor *, int) -> const void * { return nullptr; }, fuse};
    }

    void run(bool fused, bool reference = false, bool abort = false) {
        auto plan = ggml_graph_plan(graph, 4, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        plan.use_ref = reference;
        if (abort) {
            plan.abort_callback = [](void *) { return true; };
        }
        ggml_set_f32(down, -1.f);
        GGML_ASSERT(ggml_graph_compute(graph, &plan) == (abort ? GGML_STATUS_ABORTED : GGML_STATUS_SUCCESS));
        const auto * y = static_cast<const float *>(down->data);
        for (int i = 0; i < side*2; ++i) {
            GGML_ASSERT(fused ? y[i] == -2.f : y[i] >= 0.f);
        }
    }
};

void test_split() {
    split s;
    owner other(2);
    other.decline = true;
    GGML_ASSERT(ggml_cpu_moe_register(s.w, s.callbacks()));
    GGML_ASSERT(ggml_cpu_moe_register(s.gate_w, s.callbacks()));
    GGML_ASSERT(ggml_cpu_moe_register(s.down_w, other.callbacks()));
    s.run(false); // no fusion across providers
    ggml_cpu_moe_unregister(s.down_w);
    GGML_ASSERT(ggml_cpu_moe_register(s.down_w, s.callbacks()));
    s.run(false, true);
    ggml_set_output(s.gate);
    s.run(false); // visible intermediate
    s.gate->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
    auto * ids = static_cast<int32_t *>(s.ids->data);
    ids[0] = -1;
    s.run(false); // masked expert
    ids[0] = 2;
    GGML_ASSERT(s.calls == 0);
    s.decline = true;
    s.run(false);
    s.decline = false;
    s.run(true);
    auto ** nodes = ggml_graph_nodes(s.graph);
    std::swap(nodes[0], nodes[1]);
    s.run(true, false, true); // reversed DFS order and an abort request
    GGML_ASSERT(s.calls == 3);

    s.block = true;
    auto in_flight = std::async(std::launch::async, [&] { s.run(true); });
    s.entered.get_future().wait();
    auto unload = std::async(std::launch::async, [&] { ggml_cpu_moe_unregister(s.down_w); });
    GGML_ASSERT(unload.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout);
    s.resume.set_value();
    in_flight.get();
    unload.get();
    s.run(false);
    ggml_cpu_moe_unregister(s.gate_w);
    ggml_cpu_moe_unregister(s.w);
}
} // namespace

int main() {
    fixture a, b, c;
    owner first(2), second(3);
    a.check(1, 1);
    GGML_ASSERT(!ggml_cpu_moe_register(nullptr, first.callbacks()));
    GGML_ASSERT(ggml_cpu_moe_register(a.w, first.callbacks()));
    GGML_ASSERT(!ggml_cpu_moe_register(a.w, second.callbacks()));
    a.check(1, 2);
    b.check(4, 1);
    first.decline = true;
    a.check(4, 1);
    first.decline = false;
    GGML_ASSERT(ggml_cpu_moe_register(b.w, first.callbacks()));
    GGML_ASSERT(ggml_cpu_moe_register(c.w, second.callbacks()));

    // Forward progress of a separate model and raw fallback for another
    // projection sharing the busy owner. Teardown waits for the last reader.
    first.block_one = true;
    auto in_flight = std::async(std::launch::async, [&] { a.check(4, 2); });
    first.entered.get_future().wait();
    b.check(2, 1);
    c.check(2, 3);
    std::promise<void> starting;
    auto unload = std::async(std::launch::async, [&] {
        starting.set_value();
        ggml_cpu_moe_unregister(a.w);
    });
    starting.get_future().wait();
    GGML_ASSERT(unload.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout);
    first.resume.set_value();
    in_flight.get();
    unload.get();
    a.check(4, 1);
    b.check(4, 2);
    GGML_ASSERT(first.plans == 4 && second.plans == 1);
    ggml_cpu_moe_unregister(b.w);
    ggml_cpu_moe_unregister(c.w);
    c.check(1, 1);
    test_split();
}
