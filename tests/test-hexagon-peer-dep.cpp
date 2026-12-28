// Host unit tests for Hexagon peer-dependency flush planning and batch ordering
// (ggml-hexagon-sync.h).
//
// Verifies:
//   1. Exhaustive truth table of ggml_hexagon_plan_peer_dependency_flushes().
//   2. Self-dependency (peer == self) and null peer are strict no-ops.
//   3. One-way dependency with an idle consumer flushes only the virtual peer.
//   4. Bidirectional round-trip HTP1(B1) -> HTP0(A1) -> HTP1(B2) on a shared
//      physical NPU: legacy ordering inverts B2 ahead of A1, while
//      prepare_peer_dependency() enforces strict causal order B1 -> A1 -> B2
//      (including multi-hop ping-pong across splits).
//   5. Three-session chained cycle A -> B -> C -> A (both clean and with a
//      pre-existing open batch on A) completes with zero cycles and strict
//      causal order.
//   6. Cross-physical-NPU (flush_peer_batch = false) preserves batch coalescing
//      on one-way dependencies and breaks round-trip cycles by flushing self
//      first without prematurely flushing peer, executing hardware fences
//      without deadlock.
//   7. Boundary case where self has an empty op_batch but non-empty peer sets
//      (self_has_peers == true) still triggers flush_self to drain transitive
//      dependencies before adding a new edge.

#include "ggml-hexagon-sync.h"

#include <algorithm>
#include <cstdio>
#include <deque>
#include <map>
#include <set>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_fail; \
    } else { \
        ++g_pass; \
    } \
} while (0)

// ---------------------------------------------------------------------------
// Simulated multi-session Hexagon batch / peer scheduler
//
// Models ggml_hexagon_session's open `op_batch`, `virt_peers`, `phys_peers`,
// `prepare_peer_dependency()`, `flush_peers()`, `flush_async()`, and
// `flush_sync()` faithfully, along with per-physical-NPU FIFO submission queues
// and cross-NPU hardware fences.
// ---------------------------------------------------------------------------

struct SimOp {
    std::string label;
    int         wait_fence   = 0;
    int         signal_fence = 0;
};

struct SimBatch {
    std::string        session_name;
    int                phys_idx = 0;
    std::vector<SimOp> ops;
};

struct SimRuntime {
    std::map<int, std::deque<SimBatch>> phys_queues; // phys_idx -> FIFO submitted batches
    std::vector<std::string>            exec_log;    // committed op execution order
    std::set<int>                       signaled_fences;
    bool                                cycle_detected = false;
    int                                 next_fence_id  = 1;

    // Drain a single physical NPU FIFO queue (used by flush_sync on virtual peers).
    // Stops if the head batch is blocked on an unsignaled cross-NPU fence.
    bool drain_phys(int phys_idx) {
        bool progressed = false;
        auto & q = phys_queues[phys_idx];
        while (!q.empty()) {
            auto & batch = q.front();
            bool blocked = false;
            for (const auto & op : batch.ops) {
                if (op.wait_fence != 0 && signaled_fences.count(op.wait_fence) == 0) {
                    blocked = true;
                    break;
                }
            }
            if (blocked) {
                break;
            }
            for (const auto & op : batch.ops) {
                if (!op.label.empty()) {
                    exec_log.push_back(op.label);
                }
                if (op.signal_fence != 0) {
                    signaled_fences.insert(op.signal_fence);
                }
            }
            q.pop_front();
            progressed = true;
        }
        return progressed;
    }

    // Step all physical NPU queues to completion; returns false on fence deadlock.
    bool run_all_to_completion() {
        for (int iter = 0; iter < 1024; ++iter) {
            bool any_pending  = false;
            bool any_progress = false;
            for (auto & kv : phys_queues) {
                if (!kv.second.empty()) {
                    any_pending = true;
                    if (drain_phys(kv.first)) {
                        any_progress = true;
                    }
                }
            }
            if (!any_pending) {
                return true;
            }
            if (!any_progress) {
                return false; // deadlocked on unsignaled fence
            }
        }
        return false;
    }
};

struct SimSession {
    std::string  name;
    int          phys_idx = 0;
    SimRuntime * rt       = nullptr;

    std::vector<SimOp>                op_batch;
    std::unordered_set<SimSession *>  virt_peers;
    std::unordered_set<SimSession *>  phys_peers;

    bool in_flush_peers = false;
    int  flush_async_calls = 0;
    int  flush_sync_calls  = 0;
    int  batches_submitted = 0;

    SimSession(std::string n, int p, SimRuntime * r)
        : name(std::move(n)), phys_idx(p), rt(r) {}

    void enqueue(const std::string & label, int wait_fence = 0, int signal_fence = 0) {
        op_batch.push_back(SimOp{label, wait_fence, signal_fence});
    }

    void add_peer(SimSession * peer) {
        if (this->phys_idx == peer->phys_idx) {
            virt_peers.insert(peer);
        } else {
            phys_peers.insert(peer);
        }
    }

    void prepare_peer_dependency(SimSession * peer, bool flush_peer_batch = true) {
        if (!peer || peer == this) {
            return;
        }

        const bool self_has_peers      = !this->virt_peers.empty() || !this->phys_peers.empty();
        const bool peer_has_peers      = !peer->virt_peers.empty() || !peer->phys_peers.empty();
        const bool self_has_open_batch = !this->op_batch.empty();
        const bool peer_has_open_batch = !peer->op_batch.empty();

        bool flush_self       = false;
        bool flush_peer       = false;
        bool flush_peer_peers = false;
        ggml_hexagon_plan_peer_dependency_flushes(
            self_has_open_batch || self_has_peers,
            peer_has_open_batch,
            peer_has_peers,
            flush_peer_batch,
            flush_self,
            flush_peer,
            flush_peer_peers);

        if (flush_self) {
            this->flush_async();
        }
        if (flush_peer) {
            peer->flush_async();
        } else if (flush_peer_peers) {
            peer->flush_peers();
        }
    }

    void flush_peers() {
        if (in_flush_peers) {
            rt->cycle_detected = true;
            return;
        }
        in_flush_peers = true;

        std::unordered_set<SimSession *> vpeers;
        std::unordered_set<SimSession *> ppeers;
        vpeers.swap(virt_peers);
        ppeers.swap(phys_peers);

        for (auto * peer : vpeers) {
            peer->flush_sync();
        }
        for (auto * peer : ppeers) {
            peer->flush_async();
        }

        in_flush_peers = false;
    }

    void flush_batch() {
        if (op_batch.empty()) {
            return;
        }
        SimBatch b;
        b.session_name = name;
        b.phys_idx     = phys_idx;
        b.ops.swap(op_batch);
        rt->phys_queues[phys_idx].push_back(std::move(b));
        ++batches_submitted;
    }

    void flush_async() {
        ++flush_async_calls;
        flush_peers();
        flush_batch();
    }

    void flush_sync() {
        ++flush_sync_calls;
        flush_async();
        rt->drain_phys(phys_idx);
    }
};

// Helper: virtual-peer dependency edge (`dst` consumes output of `src`, same phys_idx).
void sim_depend_virt(SimSession & dst, SimSession & src, const std::string & dst_op, bool use_prepare) {
    if (use_prepare) {
        dst.prepare_peer_dependency(&src, /*flush_peer_batch=*/ true);
    }
    dst.enqueue(dst_op);
    dst.add_peer(&src);
}

// Helper: cross-physical-NPU copy (`src` enqueues cpy+signal(f), `dst` enqueues wait(f)).
void sim_cpy_phys(SimSession & dst, SimSession & src, const std::string & cpy_label, bool use_prepare) {
    if (use_prepare) {
        dst.prepare_peer_dependency(&src, /*flush_peer_batch=*/ false);
    }
    const int f = dst.rt->next_fence_id++;
    src.enqueue(cpy_label, /*wait_fence=*/ 0, /*signal_fence=*/ f);
    dst.enqueue("", /*wait_fence=*/ f, /*signal_fence=*/ 0);
    dst.add_peer(&src);
}

int index_of(const std::vector<std::string> & log, const std::string & label) {
    for (size_t i = 0; i < log.size(); ++i) {
        if (log[i] == label) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

// ---------------------------------------------------------------------------
// Test cases
// ---------------------------------------------------------------------------

void test_truth_table() {
    for (int s = 0; s <= 1; ++s) {
        for (int pb = 0; pb <= 1; ++pb) {
            for (int pp = 0; pp <= 1; ++pp) {
                for (int fp = 0; fp <= 1; ++fp) {
                    bool flush_self       = true;
                    bool flush_peer       = true;
                    bool flush_peer_peers = true;
                    ggml_hexagon_plan_peer_dependency_flushes(
                        s != 0, pb != 0, pp != 0, fp != 0,
                        flush_self, flush_peer, flush_peer_peers);

                    const bool peer_pending     = (pb != 0) || (pp != 0);
                    const bool expect_self      = (s != 0) && peer_pending;
                    const bool expect_peer      = (fp != 0) && peer_pending;
                    const bool expect_peer_only = !expect_peer && (pp != 0);
                    CHECK(flush_self == expect_self &&
                          flush_peer == expect_peer &&
                          flush_peer_peers == expect_peer_only,
                          "truth table (self=%d peer_batch=%d peer_peers=%d flush_peer_batch=%d): "
                          "got (%d,%d,%d), expected (%d,%d,%d)",
                          s, pb, pp, fp,
                          (int) flush_self, (int) flush_peer, (int) flush_peer_peers,
                          (int) expect_self, (int) expect_peer, (int) expect_peer_only);
                }
            }
        }
    }
}

void test_self_and_null_noop() {
    SimRuntime rt;
    SimSession htp0{"HTP0", 0, &rt};
    htp0.enqueue("X0");

    htp0.prepare_peer_dependency(nullptr, true);
    htp0.prepare_peer_dependency(nullptr, false);
    htp0.prepare_peer_dependency(&htp0, true);
    htp0.prepare_peer_dependency(&htp0, false);

    CHECK(htp0.flush_async_calls == 0, "null/self prepare must not flush");
    CHECK(htp0.op_batch.size() == 1 && htp0.op_batch[0].label == "X0",
          "null/self prepare must leave open batch untouched");
}

void test_one_way_clean_consumer() {
    SimRuntime rt;
    SimSession htp0{"HTP0", 0, &rt};
    SimSession htp1{"HTP1", 0, &rt};

    htp1.enqueue("B1");
    sim_depend_virt(htp0, htp1, "A1", /*use_prepare=*/ true);

    CHECK(htp0.flush_async_calls == 0, "idle consumer must not flush itself");
    CHECK(htp1.flush_async_calls == 1, "virtual producer with open batch must be flushed once");
    CHECK(htp1.op_batch.empty(), "producer open batch sealed after prepare");

    htp0.flush_sync();
    CHECK(rt.run_all_to_completion(), "one-way execution finishes cleanly");
    CHECK(!rt.cycle_detected, "no cycle on one-way dependency");
    CHECK(rt.exec_log == std::vector<std::string>({"B1", "A1"}),
          "strict causal order B1 -> A1");
}

void test_bidirectional_roundtrip_virt() {
    // Control check: without prepare_peer_dependency, B2 merges into B1's open
    // batch and executes before A1 when HTP0 later flushes.
    {
        SimRuntime rt;
        SimSession htp0{"HTP0", 0, &rt};
        SimSession htp1{"HTP1", 0, &rt};

        htp1.enqueue("B1");
        sim_depend_virt(htp0, htp1, "A1", /*use_prepare=*/ false);
        sim_depend_virt(htp1, htp0, "B2", /*use_prepare=*/ false);

        htp0.flush_sync();
        htp1.flush_sync();
        rt.run_all_to_completion();

        const bool bug_reproduced =
            rt.cycle_detected || index_of(rt.exec_log, "B2") < index_of(rt.exec_log, "A1");
        CHECK(bug_reproduced,
              "control check: legacy path without prepare_peer_dependency reproduces cycle or B2-before-A1 inversion");
    }

    // Fixed path: HTP1(B1) -> HTP0(A1) -> HTP1(B2) enforces strict B1 -> A1 -> B2.
    {
        SimRuntime rt;
        SimSession htp0{"HTP0", 0, &rt};
        SimSession htp1{"HTP1", 0, &rt};

        htp1.enqueue("B1");
        sim_depend_virt(htp0, htp1, "A1", /*use_prepare=*/ true);
        sim_depend_virt(htp1, htp0, "B2", /*use_prepare=*/ true);

        htp1.flush_sync();
        CHECK(rt.run_all_to_completion(), "round-trip finishes cleanly");
        CHECK(!rt.cycle_detected, "no cycle on fixed dual-HTP round-trip");
        CHECK(rt.exec_log == std::vector<std::string>({"B1", "A1", "B2"}),
              "strict causal order B1 -> A1 -> B2");
    }

    // Multi-split ping-pong across 8 alternating splits (HTP1 <-> HTP0).
    {
        SimRuntime rt;
        SimSession htp0{"HTP0", 0, &rt};
        SimSession htp1{"HTP1", 0, &rt};

        std::vector<std::string> expected;
        htp1.enqueue("S0");
        expected.push_back("S0");
        for (int i = 1; i < 8; ++i) {
            const std::string lbl = "S" + std::to_string(i);
            expected.push_back(lbl);
            if (i % 2 == 1) {
                sim_depend_virt(htp0, htp1, lbl, /*use_prepare=*/ true);
            } else {
                sim_depend_virt(htp1, htp0, lbl, /*use_prepare=*/ true);
            }
        }
        htp0.flush_sync();
        htp1.flush_sync();
        CHECK(rt.run_all_to_completion(), "8-split ping-pong completes");
        CHECK(!rt.cycle_detected, "8-split ping-pong has zero cycles");
        CHECK(rt.exec_log == expected, "8-split ping-pong preserves exact causal order S0..S7");
    }
}

void test_three_session_chain_cycle_virt() {
    // Clean return edge: A(A1) -> B(B1) -> C(C1) -> A(A2).
    {
        SimRuntime rt;
        SimSession a{"HTP0", 0, &rt};
        SimSession b{"HTP1", 0, &rt};
        SimSession c{"HTP2", 0, &rt};

        a.enqueue("A1");
        sim_depend_virt(b, a, "B1", /*use_prepare=*/ true);
        sim_depend_virt(c, b, "C1", /*use_prepare=*/ true);
        sim_depend_virt(a, c, "A2", /*use_prepare=*/ true);

        a.flush_sync();
        CHECK(rt.run_all_to_completion(), "3-session cycle completes cleanly");
        CHECK(!rt.cycle_detected, "3-session cycle has zero peer recursion cycles");
        CHECK(rt.exec_log == std::vector<std::string>({"A1", "B1", "C1", "A2"}),
              "3-session chain preserves strict A1 -> B1 -> C1 -> A2 order");
    }

    // Pre-existing open batch on A before the closing edge C -> A:
    // A has A_pre open while C still holds C1 -> B1 -> A1.
    {
        SimRuntime rt;
        SimSession a{"HTP0", 0, &rt};
        SimSession b{"HTP1", 0, &rt};
        SimSession c{"HTP2", 0, &rt};

        a.enqueue("A1");
        sim_depend_virt(b, a, "B1", /*use_prepare=*/ true);
        sim_depend_virt(c, b, "C1", /*use_prepare=*/ true);
        a.enqueue("A_pre");
        sim_depend_virt(a, c, "A2", /*use_prepare=*/ true);

        a.flush_sync();
        CHECK(rt.run_all_to_completion(), "3-session cycle with A_pre completes cleanly");
        CHECK(!rt.cycle_detected, "3-session cycle with A_pre has zero cycles");
        CHECK(rt.exec_log.size() == 5, "all 5 ops executed");
        CHECK(index_of(rt.exec_log, "A1") < index_of(rt.exec_log, "B1"), "A1 before B1");
        CHECK(index_of(rt.exec_log, "B1") < index_of(rt.exec_log, "C1"), "B1 before C1");
        CHECK(index_of(rt.exec_log, "C1") < index_of(rt.exec_log, "A2"), "C1 before A2");
        CHECK(index_of(rt.exec_log, "A_pre") < index_of(rt.exec_log, "A2"), "A_pre before A2");
    }
}

void test_cross_phys_fenced_order() {
    // Two distinct physical NPUs (phys_idx 0 and 1): flush_peer_batch = false.
    SimRuntime rt;
    SimSession a{"HTP_P0", 0, &rt};
    SimSession b{"HTP_P1", 1, &rt};

    // Step 1: B produces B1; A depends on B via phys async copy.
    // B must NOT be flushed prematurely so B1 and cpy1+signal(f1) coalesce.
    b.enqueue("B1");
    sim_cpy_phys(a, b, "cpy_B_to_A", /*use_prepare=*/ true);
    CHECK(b.flush_async_calls == 0,
          "cross-phys one-way copy must not prematurely flush peer B");
    CHECK(a.flush_async_calls == 0,
          "cross-phys one-way copy must not flush idle self A");
    CHECK(b.op_batch.size() == 2,
          "B1 and cpy_B_to_A coalesce in peer B's open batch");

    a.enqueue("A1");

    // Step 2: Round-trip back to B while B still holds [B1, cpy_B_to_A] and
    // A holds [wait(f1), A1] with phys_peers={B}.
    // prepare_peer_dependency(A, flush_peer_batch=false) must flush self (B)
    // first so B1+signal(f1) is submitted ahead of B's upcoming wait(f2), while
    // NOT prematurely flushing peer A so cpy_A_to_B+signal(f2) coalesces with A1.
    sim_cpy_phys(b, a, "cpy_A_to_B", /*use_prepare=*/ true);
    CHECK(b.batches_submitted == 1,
          "B1 + cpy_B_to_A submitted as one coalesced batch before wait(f2)");
    CHECK(a.flush_async_calls == 0,
          "cross-phys round-trip must not prematurely flush peer A's open batch");
    CHECK(a.phys_peers.empty() && a.virt_peers.empty(),
          "cross-phys round-trip drained peer A's pending peer sets to prevent cycles");
    CHECK(a.op_batch.size() == 3,
          "wait(f1), A1, and cpy_A_to_B coalesce in peer A's open batch");

    b.enqueue("B2");

    // Step 3: Flush consumer B and drain both physical NPU queues.
    b.flush_async();
    CHECK(!rt.cycle_detected,
          "cross-phys fenced round-trip has zero peer recursion cycles");
    CHECK(rt.run_all_to_completion(),
          "cross-phys fenced round-trip finishes with zero hardware fence deadlock");
    CHECK(rt.exec_log == std::vector<std::string>({"B1", "cpy_B_to_A", "A1", "cpy_A_to_B", "B2"}),
          "cross-phys fenced round-trip preserves exact causal order B1 -> cpy -> A1 -> cpy -> B2");
}

void test_three_session_mixed_virt_phys_no_deadlock() {
    // Mixed topology: B and B_v are virtual sessions on phys_idx 1; A is on phys_idx 0.
    // Cycle without flush_peer_peers:
    //   B_v --virt--> B, A --phys--> B_v, B --phys--> A
    // When B later flushes synchronously, B -> A -> B_v -> B would deadlock
    // waiting on fence f2 while A's batch producing f2 is still unsubmitted.
    SimRuntime rt;
    SimSession b  {"HTP_P1_V0", 1, &rt};
    SimSession b_v{"HTP_P1_V1", 1, &rt};
    SimSession a  {"HTP_P0",    0, &rt};

    b.enqueue("B1");
    sim_depend_virt(b_v, b, "Bv1", /*use_prepare=*/ true);
    CHECK(b.op_batch.empty(), "B1 submitted before virtual consumer B_v");

    sim_cpy_phys(a, b_v, "cpy_Bv_to_A", /*use_prepare=*/ true);
    CHECK(b_v.virt_peers.empty(),
          "prepare_peer_dependency drained B_v's virt_peers while keeping B_v open");
    CHECK(b_v.op_batch.size() == 2,
          "Bv1 and cpy_Bv_to_A coalesce in B_v's open batch");
    a.enqueue("A1");

    // Now B has an empty op_batch and empty peers; closing edge B --phys--> A
    // must drain A->phys_peers ({B_v}) so B_v submits [Bv1, sig(f1)] and A's
    // peer set is empty before adding B -> A.
    sim_cpy_phys(b, a, "cpy_A_to_B", /*use_prepare=*/ true);
    CHECK(a.phys_peers.empty() && a.virt_peers.empty(),
          "A's pending peers drained before adding closing edge B -> A");
    CHECK(b_v.op_batch.empty(),
          "B_v's producer batch flushed when A's peers were drained");
    CHECK(a.op_batch.size() == 3,
          "wait(f1), A1, and cpy_A_to_B remain coalesced in A's open batch");
    b.enqueue("B2");

    // Synchronous flush of B (mirroring flush_sync / graph end) must not cycle or deadlock.
    b.flush_sync();
    CHECK(!rt.cycle_detected,
          "mixed virt+phys 3-session ring has zero peer recursion cycles");
    CHECK(rt.run_all_to_completion(),
          "mixed virt+phys 3-session ring completes with zero fence deadlock");
    CHECK(rt.exec_log == std::vector<std::string>(
              {"B1", "Bv1", "cpy_Bv_to_A", "A1", "cpy_A_to_B", "B2"}),
          "mixed virt+phys 3-session ring preserves exact causal order");
}

void test_self_has_peers_empty_batch_boundary() {
    // Boundary case: `self` has an EMPTY op_batch (!self_has_open_batch) but
    // non-empty peer set (self_has_peers == true), while `peer` has pending work.
    // Test both flush_peer_batch = true (virt) and flush_peer_batch = false (phys).

    // Case A: virtual peers (flush_peer_batch = true)
    {
        SimRuntime rt;
        SimSession a{"HTP0", 0, &rt};
        SimSession b{"HTP1", 0, &rt};
        SimSession c{"HTP2", 0, &rt};

        // C has pending work; A records an event_wait on C (empty A.op_batch, A.virt_peers={C}).
        c.enqueue("C1");
        a.add_peer(&c); // simulate pending peer edge on A with empty op_batch
        b.enqueue("B1");

        CHECK(a.op_batch.empty(), "A op_batch is empty before prepare");
        CHECK(!a.virt_peers.empty(), "A has pending virt_peers before prepare");

        a.prepare_peer_dependency(&b, /*flush_peer_batch=*/ true);

        CHECK(a.flush_async_calls == 1,
              "self with empty op_batch + non-empty virt_peers must trigger flush_self");
        CHECK(a.virt_peers.empty(), "flush_self drained A's prior virt_peers");
        CHECK(c.op_batch.empty() && c.flush_sync_calls == 1,
              "flush_self flushed transitive peer C");
        CHECK(b.flush_async_calls == 1 && b.op_batch.empty(),
              "flush_peer also flushed virtual peer B");
        CHECK(!rt.cycle_detected, "no cycle in self_has_peers virt boundary test");
    }

    // Case B: physical peers (flush_peer_batch = false)
    {
        SimRuntime rt;
        SimSession a{"HTP_P0", 0, &rt};
        SimSession b{"HTP_P1", 1, &rt};
        SimSession c{"HTP_P2", 2, &rt};

        c.enqueue("C1");
        a.add_peer(&c); // empty A.op_batch, non-empty A.phys_peers={C}
        b.enqueue("B1");

        CHECK(a.op_batch.empty(), "A op_batch is empty before phys prepare");
        CHECK(!a.phys_peers.empty(), "A has pending phys_peers before phys prepare");

        a.prepare_peer_dependency(&b, /*flush_peer_batch=*/ false);

        CHECK(a.flush_async_calls == 1,
              "self with empty op_batch + non-empty phys_peers must trigger flush_self");
        CHECK(a.phys_peers.empty(), "flush_self drained A's prior phys_peers");
        CHECK(c.flush_async_calls == 1 && c.op_batch.empty(),
              "flush_self flushed transitive phys peer C");
        CHECK(b.flush_async_calls == 0 && b.op_batch.size() == 1,
              "flush_peer_batch=false keeps peer B's open batch un-flushed");
        CHECK(!rt.cycle_detected, "no cycle in self_has_peers phys boundary test");
    }
}

} // namespace

int main() {
    test_truth_table();
    test_self_and_null_noop();
    test_one_way_clean_consumer();
    test_bidirectional_roundtrip_virt();
    test_three_session_chain_cycle_virt();
    test_cross_phys_fenced_order();
    test_three_session_mixed_virt_phys_no_deadlock();
    test_self_has_peers_empty_batch_boundary();

    std::printf("test-hexagon-peer-dep: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
