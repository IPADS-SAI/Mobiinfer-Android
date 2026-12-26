// The real submission helpers operate on deterministic host queues. No DSP,
// device handles or blocked worker threads are needed to exercise rejection.
#include "ggml-hexagon-submit.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <new>
#include <unordered_set>

namespace {

struct batch {
    int pending = 0;
    void reset() { pending = 0; }
};

struct session {
    batch queue;
    batch * op_batch = &queue;
    int submitted = 0;
    int completed = 0;
    std::unordered_set<session *> phys_peers;
    bool fail_link = false;
    int fence_buf = 0;
    bool mapping_ok = true;
    bool enqueue_ok = true;

    bool clone_buffer(int) const { return mapping_ok; }
    bool enqueue_fence(int *, unsigned, bool) {
        if (!enqueue_ok) return false;
        ++queue.pending;
        return true;
    }
    void add_peer(session * peer) {
        if (fail_link) throw std::bad_alloc();
        phys_peers.insert(peer);
    }
    void flush_async() {
        phys_peers.clear();
        submitted += queue.pending;
        queue.reset();
    }
    void flush_sync() {
        flush_async();
        completed = submitted;
    }
};

struct event {
    session * sess;
    session * fence_sess;
    unsigned seq;
    int fence_tensor = 0;
};

void test_events() {
    session producer, consumer;
    event e{&producer, &producer, 17};
    producer.queue.pending = 1;
    producer.enqueue_ok = false;
    assert(!ggml_hexagon_submit::record_fence(&producer, &e));
    assert(producer.completed == 1);
    assert(e.seq == 0); // event_synchronize and event_free will not wait on sequence 17

    e.seq = 18;
    producer.enqueue_ok = true;
    assert(ggml_hexagon_submit::record_fence(&producer, &e));
    assert(e.seq == 18 && producer.completed == 1 && producer.queue.pending == 1);
    consumer.mapping_ok = false;
    assert(!ggml_hexagon_submit::wait_fence(&consumer, &e));
    assert(producer.completed == 2 && consumer.phys_peers.empty() && consumer.queue.pending == 0);

    ++e.seq;
    assert(ggml_hexagon_submit::record_fence(&producer, &e));
    consumer.mapping_ok = true;
    consumer.enqueue_ok = false;
    assert(!ggml_hexagon_submit::wait_fence(&consumer, &e));
    assert(producer.completed == 3 && consumer.phys_peers.empty());

    ++e.seq;
    assert(ggml_hexagon_submit::record_fence(&producer, &e));
    consumer.enqueue_ok = true;
    assert(ggml_hexagon_submit::wait_fence(&consumer, &e));
    assert(producer.completed == 3 && producer.queue.pending == 1);
    assert(consumer.queue.pending == 1 && consumer.phys_peers.count(&producer) == 1);

    consumer.flush_sync();
    consumer.fail_link = true;
    assert(!ggml_hexagon_submit::wait_fence(&consumer, &e));
    assert(producer.completed == 4 && consumer.phys_peers.empty());

    // Rejected / stale producer events (seq == 0, null sess, null event) must be
    // rejected immediately without queuing a cross-device wait or dereferencing null.
    consumer.flush_sync();
    consumer.fail_link = false;
    event stale{&producer, &producer, 0};
    const int before_completed = producer.completed;
    assert(!ggml_hexagon_submit::wait_fence(&consumer, &stale));
    assert(producer.completed == before_completed && consumer.queue.pending == 0 && consumer.phys_peers.empty());
    event no_sess{nullptr, &producer, 21};
    assert(!ggml_hexagon_submit::wait_fence(&consumer, &no_sess));
    assert(!ggml_hexagon_submit::wait_fence(&consumer, static_cast<event *>(nullptr)));
    event no_fence_sess{&producer, nullptr, 22};
    producer.queue.pending = 1;
    assert(!ggml_hexagon_submit::wait_fence(&consumer, &no_fence_sess));
    assert(producer.completed == before_completed + 1 && consumer.queue.pending == 0);
}

enum class failure { reject_op, allocate_op, link_peer };

void test_allreduce(size_t count, size_t reject, failure fail) {
    std::array<session, 4> ranks;
    auto at = [&](size_t i) { return &ranks[i]; };
    for (size_t i = 0; i < count; ++i) ranks[i].queue.pending = 2;
    ranks[reject].fail_link = fail == failure::link_peer;
    const bool ok = ggml_hexagon_submit::stage_allreduce(count, at, [&](size_t i) {
        ++ranks[i].queue.pending;
        if (i != reject || fail == failure::link_peer) return true;
        if (fail == failure::allocate_op) throw std::bad_alloc();
        return false;
    });
    assert(!ok);
    ranks[reject].fail_link = false;
    for (size_t i = 0; i < count; ++i) {
        assert(ranks[i].submitted == 2); // no orphaned barrier was dispatched
        assert(ranks[i].queue.pending == 0);
        assert(ranks[i].phys_peers.empty());
    }
    assert(ggml_hexagon_submit::stage_allreduce(count, at, [&](size_t i) {
        ++ranks[i].queue.pending;
        return true;
    }));
    for (size_t i = 0; i < count; ++i) {
        assert(ranks[i].submitted == 2 && ranks[i].queue.pending == 1);
        assert(ranks[i].phys_peers.size() == count - 1 && !ranks[i].phys_peers.count(at(i)));
    }
}

} // namespace

int main() {
    test_events();
    for (size_t n = 2; n <= 4; ++n) {
        for (size_t rank = 0; rank < n; ++rank) {
            test_allreduce(n, rank, failure::reject_op);
            test_allreduce(n, rank, failure::allocate_op);
            test_allreduce(n, rank, failure::link_peer);
        }
    }
    std::puts("Hexagon submission recovery passed");
}
