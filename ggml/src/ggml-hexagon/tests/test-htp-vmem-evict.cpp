// Deterministic host unit test & Qwen4 40-layer trace replay for
// ggml/src/ggml-hexagon/htp/htp-vmem-evict.h (32-bit CDSP VMEM eviction policy).
//
// Verifies:
//   1. Slot-0 LIFO ping-pong elimination & hot small-buffer protection.
//   2. Active-op m_reuse / m_skip protection and bounded termination under drop failure.
//   3. HTP_BUF_EXTENDED / RESERVED / LEAKED immunity (v81/v85 dma64 untouched).
//   4. Multi-victim m_vmem + e_vmem <= max_vmem postcondition, zero m_vmem underflow,
//      and full HTP_MAX_MMAPS=512 table handling.
//   5. Stale / dead prefill buffer eviction (Tier 0 overrides prior hits/small tier).
//   6. 6-scenario trace replay comparing Baseline (linear slot-0), Pure LRU, and
//      Production (htp-vmem-evict.h) across Qwen4 OwnGrp W=56, OwnGrp Heavy,
//      Monolithic OwnGrp=0, Spec DFlash2+Target, Prefill->Decode Dead Bufs, and Zipf.

#include "htp-mmap-mask.h"
#include "htp-vmem-evict.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                   \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::printf("FAIL: " fmt "\n", ##__VA_ARGS__);                      \
            g_failures++;                                                       \
        }                                                                       \
    } while (0)

static constexpr uint64_t MiB         = 1024ULL * 1024ULL;
static constexpr uint64_t GiB         = 1024ULL * MiB;
static constexpr uint64_t MAX_VMEM    = (uint64_t) (3.19 * (double) GiB);
static constexpr uint32_t MAX_MMAPS   = 512u;
static constexpr uint32_t FL_EXTENDED = 1u << 0;
static constexpr uint32_t FL_RESERVED = 1u << 1;
static constexpr uint32_t FL_LEAKED   = 1u << 2;

struct SimSlot {
    uint64_t                   size  = 0;
    uint32_t                   fd    = 0xFFFFFFFFu;
    uint32_t                   flags = 0;
    struct htp_vmem_evict_meta evict = { 0, 0, 0, 0 };
};

struct BufDesc {
    uint32_t fd;
    uint64_t size;
    uint32_t flags = 0;
};

struct SimStats {
    uint64_t drops      = 0;
    uint64_t drop_bytes = 0;
    uint64_t maps       = 0;
    uint64_t map_bytes  = 0;
};

enum class Policy {
    Slot0,
    PureLRU,
    Production,
};

static int32_t pick_victim_prod(
        const SimSlot * table, const uint64_t m_skip[HTP_MMAP_MASK_WORDS], uint64_t cur_seq) {
    int32_t best_idx = -1;
    struct htp_vmem_evict_key best_key = { 0, 0, 0, 0 };
    for (uint32_t i = 0; i < MAX_MMAPS; ++i) {
        if (htp_mmap_mask_test(m_skip, i)) {
            continue;
        }
        const SimSlot & m = table[i];
        if (!m.size || (m.flags & (FL_EXTENDED | FL_RESERVED | FL_LEAKED))) {
            continue;
        }
        const struct htp_vmem_evict_key key = htp_vmem_evict_make_key(m.size, &m.evict, cur_seq);
        if (best_idx < 0 || htp_vmem_evict_key_better(key, best_key)) {
            best_idx = (int32_t) i;
            best_key = key;
        }
    }
    return best_idx;
}

static int32_t pick_victim_lru(
        const SimSlot * table, const uint64_t m_skip[HTP_MMAP_MASK_WORDS]) {
    int32_t best_idx = -1;
    for (uint32_t i = 0; i < MAX_MMAPS; ++i) {
        if (htp_mmap_mask_test(m_skip, i)) {
            continue;
        }
        const SimSlot & m = table[i];
        if (!m.size || (m.flags & (FL_EXTENDED | FL_RESERVED | FL_LEAKED))) {
            continue;
        }
        if (best_idx < 0 ||
            m.evict.last_used_seq < table[best_idx].evict.last_used_seq ||
            (m.evict.last_used_seq == table[best_idx].evict.last_used_seq && m.size > table[best_idx].size)) {
            best_idx = (int32_t) i;
        }
    }
    return best_idx;
}

static SimStats replay_trace(const std::vector<std::vector<BufDesc>> & batches, Policy policy, uint64_t max_vmem = MAX_VMEM) {
    SimSlot table[MAX_MMAPS];
    uint64_t seq = 0;
    SimStats st;

    for (const auto & batch : batches) {
        seq++;
        uint64_t m_reuse[HTP_MMAP_MASK_WORDS];
        htp_mmap_mask_clear(m_reuse);
        uint64_t e_vmem = 0;
        std::vector<BufDesc> to_map;

        for (const auto & b : batch) {
            int32_t hit = -1;
            for (uint32_t i = 0; i < MAX_MMAPS; ++i) {
                if (table[i].size && !(table[i].flags & (FL_RESERVED | FL_LEAKED)) &&
                    table[i].fd == b.fd && table[i].flags == b.flags) {
                    hit = (int32_t) i;
                    break;
                }
            }
            if (hit >= 0) {
                htp_vmem_evict_note_reuse(&table[hit].evict, seq);
                htp_mmap_mask_set(m_reuse, (uint32_t) hit);
            } else {
                if (!(b.flags & FL_EXTENDED)) {
                    e_vmem += b.size;
                }
                to_map.push_back(b);
            }
        }

        if (to_map.empty()) {
            continue;
        }

        uint64_t m_vmem = 0;
        for (uint32_t i = 0; i < MAX_MMAPS; ++i) {
            if (table[i].size && !(table[i].flags & (FL_EXTENDED | FL_RESERVED))) {
                m_vmem += table[i].size;
            }
        }

        if (m_vmem + e_vmem > max_vmem) {
            uint64_t m_skip[HTP_MMAP_MASK_WORDS];
            std::memcpy(m_skip, m_reuse, sizeof(m_skip));
            if (policy == Policy::Slot0) {
                for (uint32_t i = 0; i < MAX_MMAPS; ++i) {
                    if (htp_mmap_mask_test(m_skip, i)) continue;
                    SimSlot & m = table[i];
                    if (!m.size || (m.flags & (FL_EXTENDED | FL_RESERVED | FL_LEAKED))) continue;
                    const uint64_t dropped = m.size;
                    st.drops++;
                    st.drop_bytes += dropped;
                    m_vmem = dropped <= m_vmem ? m_vmem - dropped : 0;
                    m = SimSlot{};
                    if (m_vmem + e_vmem <= max_vmem) break;
                }
            } else {
                while (m_vmem + e_vmem > max_vmem) {
                    const int32_t v = (policy == Policy::Production)
                                    ? pick_victim_prod(table, m_skip, seq)
                                    : pick_victim_lru(table, m_skip);
                    if (v < 0) break;
                    htp_mmap_mask_set(m_skip, (uint32_t) v);
                    const uint64_t dropped = table[v].size;
                    st.drops++;
                    st.drop_bytes += dropped;
                    m_vmem = dropped <= m_vmem ? m_vmem - dropped : 0;
                    table[v] = SimSlot{};
                }
            }
        }

        // Postcondition: if batch itself fits max_vmem, eviction must leave m_vmem + e_vmem <= max_vmem
        uint64_t batch_32b = 0;
        for (const auto & b : batch) {
            if (!(b.flags & FL_EXTENDED)) batch_32b += b.size;
        }
        if (batch_32b <= max_vmem) {
            CHECK(m_vmem + e_vmem <= max_vmem, "postcondition violated: m_vmem+e_vmem=%llu > max=%llu",
                  (unsigned long long) (m_vmem + e_vmem), (unsigned long long) max_vmem);
        }

        for (const auto & b : to_map) {
            int32_t free_idx = -1;
            for (uint32_t i = 0; i < MAX_MMAPS; ++i) {
                if (!table[i].size) {
                    free_idx = (int32_t) i;
                    break;
                }
            }
            CHECK(free_idx >= 0, "table exhausted in replay");
            if (free_idx >= 0) {
                table[free_idx].size  = b.size;
                table[free_idx].fd    = b.fd;
                table[free_idx].flags = b.flags;
                htp_vmem_evict_meta_init(&table[free_idx].evict, seq);
                st.maps++;
                st.map_bytes += b.size;
            }
        }
    }
    return st;
}

static void test_slot0_pingpong_and_invariants() {
    std::printf("=== [1] Unit Invariants: Slot-0 Ping-Pong, Flags Immunity, Stale, Full-512, Drop-Fail ===\n");
    SimSlot table[MAX_MMAPS];
    uint64_t m_skip[HTP_MMAP_MASK_WORDS];
    htp_mmap_mask_clear(m_skip);

    // 1a. Slot 0 has small hot scratch (4 MiB, reused), slot 1 has extended dma64 (512 MiB),
    //     slot 2 has reserved (512 MiB), slot 3 has leaked (512 MiB), slot 4 has active m_reuse (417 MiB),
    //     slot 5 has mature probation large (200 MiB), slot 6 has stale small buf (age > 256),
    //     slot 10 has freshly-mapped large (170 MiB, age <= 4), slot 11 has non-stale huge lm_head (510 MiB),
    //     slot 12 has stale huge prefill buf (510 MiB, age > 256 -> Tier 0!).
    const uint64_t cur_seq = 500;
    table[0]  = { 4 * MiB,   10, 0,           { 499, 100, 100, 100 } }; // hot small scratch
    table[1]  = { 512 * MiB, 11, FL_EXTENDED, { 1,   0,   0,   0   } }; // v81/v85 extended (immune!)
    table[2]  = { 512 * MiB, 12, FL_RESERVED, { 1,   0,   0,   0   } }; // in-flight unmap (immune!)
    table[3]  = { 512 * MiB, 13, FL_LEAKED,   { 1,   0,   0,   0   } }; // leaked (immune!)
    table[4]  = { 417 * MiB, 14, 0,           { 500, 0,   0,   0   } }; // active in m_reuse (immune!)
    table[5]  = { 200 * MiB, 15, 0,           { 490, 0,   0,   0   } }; // mature probation large (age=10 > 2 -> Tier 1)
    table[6]  = { 8 * MiB,   16, 0,           { 100, 50,  0,   0   } }; // stale small (age=400 > 256 -> Tier 0)
    table[7]  = { 256 * MiB, 17, 0,           { 499, 20,  5,   5   } }; // active hot-looping large (Tier 4.0)
    table[8]  = { 256 * MiB, 18, 0,           { 490, 5,   0,   0   } }; // mature cyclic non-hot XL (Tier 2.0)
    table[9]  = { 76 * MiB,  19, 0,           { 495, 5,   0,   0   } }; // mature cyclic non-hot large (Tier 2.1)
    table[10] = { 170 * MiB, 20, 0,           { 499, 0,   0,   0   } }; // freshly mapped large (age=1 <= 2 -> Tier 2.3 grace!)
    table[11] = { 510 * MiB, 21, 0,           { 480, 0,   0,   0   } }; // non-stale huge lm_head (>= 384 MiB -> Tier 2.2 MRU)
    table[12] = { 510 * MiB, 22, 0,           { 100, 5,   0,   0   } }; // stale huge prefill buf (age=400 > 256 -> Tier 0 largest first!)
    table[13] = { 1021 * MiB, 23, 0,          { 480, 25,  0,   25  } }; // persistent multi-layer huge dense slab (age=20 <= 128 -> Tier 4.1!)
    htp_mmap_mask_set(m_skip, 4);

    // Exact tier eviction order check:
    const int32_t v0a = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v0a == 12, "Tier 0 stale huge should be evicted first (got %d)", v0a);
    htp_mmap_mask_set(m_skip, (uint32_t) v0a);

    const int32_t v0 = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v0 == 6, "Tier 0 stale small should be evicted second (got %d)", v0);
    htp_mmap_mask_set(m_skip, (uint32_t) v0);

    const int32_t v1 = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v1 == 5, "Tier 1 mature probation large should be evicted third (got %d)", v1);
    htp_mmap_mask_set(m_skip, (uint32_t) v1);

    const int32_t v2 = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v2 == 8, "Tier 2.0 mature cyclic XL should be evicted fourth (got %d)", v2);
    htp_mmap_mask_set(m_skip, (uint32_t) v2);

    const int32_t v3 = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v3 == 9, "Tier 2.1 mature cyclic large should be evicted fifth (got %d)", v3);
    htp_mmap_mask_set(m_skip, (uint32_t) v3);

    const int32_t v3a = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v3a == 11, "Tier 2.2 non-stale huge (older last=480) should be evicted only after mature Tier 1/2.0/2.1 (got %d)", v3a);
    htp_mmap_mask_set(m_skip, (uint32_t) v3a);

    const int32_t v3b = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v3b == 10, "Tier 2.2 freshly mapped large (age<=4 grace, last=499) should be evicted after older Tier 2.2 (got %d)", v3b);
    htp_mmap_mask_set(m_skip, (uint32_t) v3b);

    const int32_t v4 = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v4 == 0, "Tier 3 small scratch should only be evicted after Tier 0/1/2 (got %d)", v4);
    htp_mmap_mask_set(m_skip, (uint32_t) v4);

    const int32_t v5 = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v5 == 7, "Tier 4.0 active hot-looping large should be evicted before Tier 4.1 persistent huge (got %d)", v5);
    htp_mmap_mask_set(m_skip, (uint32_t) v5);

    const int32_t v5b = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v5b == 13, "Tier 4.1 persistent multi-layer huge slab should be evicted last (got %d)", v5b);
    htp_mmap_mask_set(m_skip, (uint32_t) v5b);

    const int32_t v6 = pick_victim_prod(table, m_skip, cur_seq);
    CHECK(v6 == -1, "Extended/Reserved/Leaked/m_reuse slots must NEVER be evicted (got %d)", v6);

    // 1b. Full 512-slot table + persistent drop failure terminates cleanly in <= 512 steps
    SimSlot full_tbl[MAX_MMAPS];
    htp_mmap_mask_clear(m_skip);
    for (uint32_t i = 0; i < MAX_MMAPS; ++i) {
        full_tbl[i] = { 16 * MiB, 1000u + i, (i & 1u) ? FL_EXTENDED : 0u, { 10u + (i % 7u), i % 3u, 0u, 0u } };
    }
    htp_mmap_mask_set(m_skip, 0);
    htp_mmap_mask_set(m_skip, 510);
    uint32_t tries = 0;
    while (true) {
        const int32_t v = pick_victim_prod(full_tbl, m_skip, 100u);
        if (v < 0) break;
        CHECK((full_tbl[v].flags & FL_EXTENDED) == 0u && v != 0 && v != 510, "invalid victim %d in full-512", v);
        htp_mmap_mask_set(m_skip, (uint32_t) v);
        tries++;
        CHECK(tries <= MAX_MMAPS, "eviction loop failed to terminate");
        if (tries > MAX_MMAPS) break;
    }
    CHECK(tries == 254u, "expected 254 evictable 32-bit entries out of 512 (got %u)", tries);

    // 1c. Slot-0 ping-pong + small hot-buffer shredding micro-test:
    //     8 small hot buffers (8x8 MiB = 64 MiB at slots 0..7) + 3 large cyclic bufs (200 MiB each)
    //     in a 440 MiB cap. When bB runs without scr0..scr7 in m_reuse, slot0 shreds scr0..scr3
    //     every cycle; Production keeps scr0..scr7 resident (Tier 3) and evicts 1 large buf.
    std::vector<std::vector<BufDesc>> ping;
    std::vector<BufDesc> scrs;
    for (uint32_t i = 0; i < 8u; ++i) scrs.push_back({ 1u + i, 8 * MiB, 0 });
    BufDesc bA = { 20, 200 * MiB, 0 };
    BufDesc bB = { 21, 200 * MiB, 0 };
    BufDesc bC = { 22, 200 * MiB, 0 };
    for (int t = 0; t < 20; ++t) {
        std::vector<BufDesc> step0 = scrs; step0.push_back(bA);
        ping.push_back(std::move(step0));
        ping.push_back({ bB }); // scrs NOT in m_reuse -> slot0 shreds slots 0..3!
        std::vector<BufDesc> step2 = scrs; step2.push_back(bC);
        ping.push_back(std::move(step2));
    }
    const SimStats pp_s0 = replay_trace(ping, Policy::Slot0, 440 * MiB);
    const SimStats pp_pr = replay_trace(ping, Policy::Production, 440 * MiB);
    std::printf("  [1c] Slot-0 small-buf shredding: slot0 drops=%llu (%.2f GiB) -> prod drops=%llu (%.2f GiB)\n",
                (unsigned long long) pp_s0.drops, (double) pp_s0.drop_bytes / (double) GiB,
                (unsigned long long) pp_pr.drops, (double) pp_pr.drop_bytes / (double) GiB);
    CHECK(pp_pr.drops * 2u <= pp_s0.drops, "Production must cut slot0 small-buf shredding by >= 2x (%llu vs %llu)",
          (unsigned long long) pp_pr.drops, (unsigned long long) pp_s0.drops);

    // 1d. note_reuse same-seq idempotency & saturation check
    struct htp_vmem_evict_meta meta;
    htp_vmem_evict_meta_init(&meta, 10u);
    htp_vmem_evict_note_reuse(&meta, 10u); // same seq: no-op
    CHECK(meta.reuse_hits == 0u && meta.hot_streak == 0u && meta.last_used_seq == 10u, "same-seq reuse must be no-op");
    htp_vmem_evict_note_reuse(&meta, 12u); // gap=2 <= 4
    CHECK(meta.reuse_hits == 1u && meta.hot_streak == 1u && meta.last_used_seq == 12u, "short-gap reuse");
    htp_vmem_evict_note_reuse(&meta, 15u); // gap=3 <= 4
    CHECK(meta.reuse_hits == 2u && meta.hot_streak == 2u && meta.peak_streak == 2u && meta.last_used_seq == 15u, "hot streak increment");
    htp_vmem_evict_note_reuse(&meta, 30u); // gap=15 > 4 -> resets hot_streak, preserves peak_streak
    CHECK(meta.reuse_hits == 3u && meta.hot_streak == 0u && meta.peak_streak == 2u && meta.last_used_seq == 30u, "long-gap resets hot_streak");
    std::printf("  [1] All unit invariants PASSED\n");
}

static std::vector<std::vector<BufDesc>> make_owngrp_trace(uint64_t moe_mb, int n_dense, int n_tok) {
    uint32_t fd = 1;
    BufDesc scratch = { fd++, 4 * MiB, 0 };
    BufDesc rope    = { fd++, 8 * MiB, 0 };
    std::vector<BufDesc> kvs, gdns, denses, moes;
    for (int i = 0; i < 10; ++i) kvs.push_back({ fd++, 16 * MiB, 0 });
    for (int i = 0; i < 30; ++i) gdns.push_back({ fd++, 4 * MiB, 0 });
    for (int i = 0; i < n_dense; ++i) denses.push_back({ fd++, 256 * MiB, 0 });
    for (int i = 0; i < 20; ++i) moes.push_back({ fd++, moe_mb * MiB, 0 });
    BufDesc lm_head = { fd++, 417 * MiB, 0 };

    std::vector<std::vector<BufDesc>> batches;
    const int div = (40 + n_dense - 1) / n_dense;
    for (int tok = 0; tok < n_tok; ++tok) {
        for (int l = 0; l < 40; ++l) {
            const BufDesc & d  = denses[std::min(l / div, n_dense - 1)];
            const BufDesc & m  = moes[l / 2];
            const BufDesc & st = (l % 4 == 3) ? kvs[l / 4] : gdns[l - l / 4];
            batches.push_back({ scratch, rope, d, st });
            batches.push_back({ scratch, d, m });
        }
        batches.push_back({ scratch, lm_head });
    }
    return batches;
}

static std::vector<std::vector<BufDesc>> make_monolithic_trace(int n_tok) {
    uint32_t fd = 1;
    BufDesc scratch = { fd++, 4 * MiB, 0 };
    std::vector<BufDesc> kvs, gdns, denses;
    for (int i = 0; i < 10; ++i) kvs.push_back({ fd++, 16 * MiB, 0 });
    for (int i = 0; i < 30; ++i) gdns.push_back({ fd++, 4 * MiB, 0 });
    for (int i = 0; i < 6; ++i)  denses.push_back({ fd++, 256 * MiB, 0 });
    BufDesc gate    = { fd++, 1010 * MiB, 0 };
    BufDesc up      = { fd++, 1010 * MiB, 0 };
    BufDesc down4   = { fd++, 1170 * MiB, 0 };
    BufDesc down5   = { fd++, 200 * MiB, 0 };
    BufDesc lm_head = { fd++, 417 * MiB, 0 };

    std::vector<std::vector<BufDesc>> batches;
    for (int tok = 0; tok < n_tok; ++tok) {
        for (int l = 0; l < 40; ++l) {
            const BufDesc & d  = denses[std::min(l / 7, 5)];
            const BufDesc & st = (l % 4 == 3) ? kvs[l / 4] : gdns[l - l / 4];
            batches.push_back({ scratch, d, st });
            batches.push_back({ scratch, gate, up });
            batches.push_back({ scratch, l < 2 ? down5 : down4 });
        }
        batches.push_back({ scratch, lm_head });
    }
    return batches;
}

static std::vector<std::vector<BufDesc>> make_spec_dflash_trace(int n_rounds) {
    uint32_t fd = 1;
    BufDesc scratch = { fd++, 4 * MiB, 0 };
    std::vector<BufDesc> kvs, gdns, denses, moes;
    for (int i = 0; i < 10; ++i) kvs.push_back({ fd++, 16 * MiB, 0 });
    for (int i = 0; i < 30; ++i) gdns.push_back({ fd++, 4 * MiB, 0 });
    for (int i = 0; i < 6; ++i)  denses.push_back({ fd++, 256 * MiB, 0 });
    for (int i = 0; i < 20; ++i) moes.push_back({ fd++, 76 * MiB, 0 });
    BufDesc lm_head = { fd++, 417 * MiB, 0 };
    BufDesc draft0  = { fd++, 200 * MiB, 0 };
    BufDesc draft1  = { fd++, 160 * MiB, 0 };

    std::vector<std::vector<BufDesc>> batches;
    for (int r = 0; r < n_rounds; ++r) {
        for (int s = 0; s < 5; ++s) {
            batches.push_back({ scratch, draft0, draft1 });
        }
        for (int l = 0; l < 40; ++l) {
            const BufDesc & d  = denses[std::min(l / 7, 5)];
            const BufDesc & m  = moes[l / 2];
            const BufDesc & st = (l % 4 == 3) ? kvs[l / 4] : gdns[l - l / 4];
            batches.push_back({ scratch, d, st });
            batches.push_back({ scratch, d, m });
        }
        batches.push_back({ scratch, lm_head });
    }
    return batches;
}

static std::vector<std::vector<BufDesc>> make_prefill_to_decode_trace() {
    uint32_t fd = 1;
    BufDesc pf_scr  = { fd++, 90 * MiB, 0 };
    BufDesc pf_b0   = { fd++, 256 * MiB, 0 };
    BufDesc pf_b1   = { fd++, 256 * MiB, 0 };
    BufDesc scratch = { fd++, 4 * MiB, 0 };
    std::vector<BufDesc> kvs, gdns, denses, moes;
    for (int i = 0; i < 10; ++i) kvs.push_back({ fd++, 16 * MiB, 0 });
    for (int i = 0; i < 30; ++i) gdns.push_back({ fd++, 4 * MiB, 0 });
    for (int i = 0; i < 6; ++i)  denses.push_back({ fd++, 256 * MiB, 0 });
    for (int i = 0; i < 20; ++i) moes.push_back({ fd++, 76 * MiB, 0 });
    BufDesc lm_head = { fd++, 417 * MiB, 0 };

    std::vector<std::vector<BufDesc>> batches;
    for (int ch = 0; ch < 8; ++ch) {
        for (int l = 0; l < 40; ++l) {
            const BufDesc & d  = denses[std::min(l / 7, 5)];
            const BufDesc & st = (l % 4 == 3) ? kvs[l / 4] : gdns[l - l / 4];
            batches.push_back({ pf_scr, d, st, (l & 1) ? pf_b1 : pf_b0 });
        }
    }
    for (int tok = 0; tok < 32; ++tok) {
        for (int l = 0; l < 40; ++l) {
            const BufDesc & d  = denses[std::min(l / 7, 5)];
            const BufDesc & m  = moes[l / 2];
            const BufDesc & st = (l % 4 == 3) ? kvs[l / 4] : gdns[l - l / 4];
            batches.push_back({ scratch, d, st });
            batches.push_back({ scratch, d, m });
        }
        batches.push_back({ scratch, lm_head });
    }
    return batches;
}

static std::vector<std::vector<BufDesc>> make_zipf_trace() {
    std::vector<BufDesc> hots, colds;
    for (uint32_t i = 0; i < 10; ++i) hots.push_back({ 1u + i, 200 * MiB, 0 });
    for (uint32_t i = 0; i < 20; ++i) colds.push_back({ 11u + i, 150 * MiB, 0 });
    uint32_t s = 0x12345678u;
    auto next_u32 = [&]() {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return s;
    };
    std::vector<std::vector<BufDesc>> batches;
    for (int t = 0; t < 1000; ++t) {
        std::vector<BufDesc> b;
        b.push_back(hots[next_u32() % 10u]);
        b.push_back(hots[next_u32() % 10u]);
        if ((next_u32() & 3u) == 0u) {
            b.push_back(colds[next_u32() % 20u]);
        }
        batches.push_back(std::move(b));
    }
    return batches;
}

static std::vector<std::vector<BufDesc>> make_decode_split_disjoint_dense_trace(int n_tok) {
    // Mirrors real SM8750/v79 Qwen4 decode_split_overlap with OwnGrp=1 W=80:
    // Attention/GDN uses dense[g], MoE Phase A & Phase B use only scratch + moe[l]
    // (dense[g] is NOT in MoE batches!), then Shared Expert reuses dense[g].
    // Without HTP_VMEM_GRACE_AGE, Phase A immediately self-evicts freshly-mapped dense[g].
    uint32_t fd = 1;
    BufDesc scratch = { fd++, 4 * MiB, 0 };
    std::vector<BufDesc> kvs, gdns, denses, moes;
    for (int i = 0; i < 10; ++i) kvs.push_back({ fd++, 20 * MiB, 0 });
    for (int i = 0; i < 30; ++i) gdns.push_back({ fd++, 4 * MiB, 0 });
    denses.push_back({ fd++, 462 * MiB, 0 });
    for (int i = 1; i < 6; ++i)  denses.push_back({ fd++, 170 * MiB, 0 });
    for (int i = 0; i < 40; ++i) moes.push_back({ fd++, 143 * MiB, 0 });
    BufDesc lm_head = { fd++, 417 * MiB, 0 };

    std::vector<std::vector<BufDesc>> batches;
    for (int tok = 0; tok < n_tok; ++tok) {
        for (int l = 0; l < 40; ++l) {
            const BufDesc & d  = denses[std::min(l / 7, 5)];
            const BufDesc & st = (l % 4 == 3) ? kvs[l / 4] : gdns[l - l / 4];
            const BufDesc & m  = moes[l];
            batches.push_back({ scratch, d, st });
            batches.push_back({ scratch, m });
            if ((l & 1) == 0) {
                batches.push_back({ scratch, m });
            }
            batches.push_back({ scratch, d });
        }
        batches.push_back({ scratch, lm_head });
    }
    return batches;
}

static std::vector<std::vector<BufDesc>> make_grouped_moe_1gib_dense_trace(int n_tok) {
    // Mirrors SM8750/v79 40-layer MoE with 1021 MiB dense slab (L0..L27), 259 MiB dense slab
    // (L28..L39), 336 MiB lm_head, 273 MiB token_embd, 40 MiB KV, and 10 grouped MoE arenas
    // (378..635 MiB each). Tier 4.1 must keep the 1021 MiB dense slab resident across L28..L39.
    uint32_t fd = 1;
    std::vector<BufDesc> smalls, rs_bufs, moes;
    for (int i = 0; i < 10; ++i) smalls.push_back({ fd++, 18 * MiB, 0 });
    for (int i = 0; i < 30; ++i) rs_bufs.push_back({ fd++, 2 * MiB, 0 });
    BufDesc dense_a = { fd++, 1021 * MiB, 0 };
    BufDesc dense_b = { fd++, 259 * MiB, 0 };
    BufDesc embd    = { fd++, 273 * MiB, 0 };
    BufDesc lm_head = { fd++, 336 * MiB, 0 };
    BufDesc kv      = { fd++, 40 * MiB, 0 };
    const uint64_t grp_mb[10] = { 540, 540, 540, 483, 483, 541, 483, 483, 483, 378 };
    for (int g = 0; g < 10; ++g) moes.push_back({ fd++, grp_mb[g] * MiB, 0 });

    std::vector<std::vector<BufDesc>> batches;
    for (int tok = 0; tok < n_tok; ++tok) {
        std::vector<BufDesc> b0 = smalls;
        b0.push_back(embd);
        b0.push_back(dense_a);
        batches.push_back(std::move(b0));
        for (int l = 0; l < 40; ++l) {
            std::vector<BufDesc> b = smalls;
            b.push_back(l < 28 ? dense_a : dense_b);
            b.push_back(moes[l / 4]);
            b.push_back((l % 4 == 3) ? kv : rs_bufs[l - l / 4]);
            batches.push_back(std::move(b));
        }
        std::vector<BufDesc> b_end = smalls;
        b_end.push_back(dense_b);
        b_end.push_back(lm_head);
        batches.push_back(std::move(b_end));
    }
    return batches;
}

static void test_trace_replays() {
    std::printf("\n=== [2] 40-Layer Qwen4 & Workload Trace Replay (Baseline slot0 vs Pure LRU vs Production) ===\n");
    struct Case {
        const char * name;
        std::vector<std::vector<BufDesc>> batches;
        bool require_fewer_drops_than_slot0;
        bool require_fewer_bytes_than_lru;
    };
    std::vector<Case> cases;
    cases.push_back({ "A1: OwnGrp W=56 (~500MiB over)",  make_owngrp_trace(76, 6, 32),  true,  true });
    cases.push_back({ "A2: OwnGrp Heavy (~1.4GiB over)", make_owngrp_trace(110, 7, 32), true,  true });
    cases.push_back({ "B:  Monolithic OwnGrp=0",         make_monolithic_trace(16),     false, true });
    cases.push_back({ "C:  Spec DFlash2 + Target",       make_spec_dflash_trace(16),    true,  true });
    cases.push_back({ "D:  Prefill->Decode Dead Bufs",   make_prefill_to_decode_trace(), true, true });
    cases.push_back({ "E:  Zipf Skewed Hot+Cold",        make_zipf_trace(),             true,  false });
    cases.push_back({ "F:  Split-Overlap OwnGrp1 W=80",  make_decode_split_disjoint_dense_trace(16), true, true });
    cases.push_back({ "G:  Grouped MoE + 1GiB Dense",    make_grouped_moe_1gib_dense_trace(24), true, true });

    for (const auto & c : cases) {
        const SimStats s0  = replay_trace(c.batches, Policy::Slot0);
        const SimStats lru = replay_trace(c.batches, Policy::PureLRU);
        const SimStats pr  = replay_trace(c.batches, Policy::Production);
        const double r_s0  = pr.drops ? (double) s0.drops / (double) pr.drops : 0.0;
        const double r_lru = pr.drops ? (double) lru.drops / (double) pr.drops : 0.0;
        std::printf("  %-32s | slot0=%4llu (%6.2f GiB) | lru=%4llu (%7.2f GiB) | prod=%4llu (%6.2f GiB) | vs_slot0=%.2fx vs_lru=%.2fx\n",
                    c.name,
                    (unsigned long long) s0.drops,  (double) s0.drop_bytes  / (double) GiB,
                    (unsigned long long) lru.drops, (double) lru.drop_bytes / (double) GiB,
                    (unsigned long long) pr.drops,  (double) pr.drop_bytes  / (double) GiB,
                    r_s0, r_lru);
        if (c.require_fewer_drops_than_slot0) {
            CHECK(pr.drops < s0.drops, "%s: prod drops (%llu) >= slot0 (%llu)",
                  c.name, (unsigned long long) pr.drops, (unsigned long long) s0.drops);
        } else {
            CHECK(pr.drop_bytes < s0.drop_bytes, "%s: prod bytes (%llu) >= slot0 (%llu)",
                  c.name, (unsigned long long) pr.drop_bytes, (unsigned long long) s0.drop_bytes);
        }
        if (c.require_fewer_bytes_than_lru) {
            CHECK(pr.drop_bytes < lru.drop_bytes && pr.drops < lru.drops,
                  "%s: prod must beat pure LRU on cyclic workloads", c.name);
        }
    }

    // Explicit strong regression floor on primary target A1 (OwnGrp W=56): >= 3.5x fewer drops vs slot0 & >= 15x vs LRU
    const auto a1 = make_owngrp_trace(76, 6, 32);
    const SimStats a1_s0  = replay_trace(a1, Policy::Slot0);
    const SimStats a1_lru = replay_trace(a1, Policy::PureLRU);
    const SimStats a1_pr  = replay_trace(a1, Policy::Production);
    CHECK(a1_pr.drops * 35u <= a1_s0.drops * 10u, "A1 OwnGrp drop reduction < 3.5x (%llu vs %llu)",
          (unsigned long long) a1_pr.drops, (unsigned long long) a1_s0.drops);
    CHECK(a1_pr.drops * 15u <= a1_lru.drops, "A1 OwnGrp vs LRU reduction < 15x (%llu vs %llu)",
          (unsigned long long) a1_pr.drops, (unsigned long long) a1_lru.drops);
    CHECK(a1_pr.drop_bytes < a1_s0.drop_bytes, "A1 OwnGrp drop_bytes must drop vs slot0");
}

int main() {
    test_slot0_pingpong_and_invariants();
    test_trace_replays();
    if (g_failures != 0) {
        std::printf("\nFAIL: test-htp-vmem-evict (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("\nPASS: test-htp-vmem-evict\n");
    return 0;
}
