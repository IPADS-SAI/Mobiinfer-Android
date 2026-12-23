// Bit-exact verification and microbenchmark for llama_kv_cache::set_input_kq_mask
// incremental identity-prefix (`id_prefix`) + `used_max_p1` fast path.
//
// Asserts `memcmp == 0` (100% bit-identical output for BOTH F32 and F16) between
// the fast path and the reference scalar loop across:
//   1. Standard causal full-attention (n_swa == 0, M = 1, 6, 8 at 4K / 8K / 16K)
//   2. Non-causal attention (!causal, e.g. DSpark / DFlash draft)
//   3. Standard SWA (n_swa = 2048, n_swa_sink = 0) AND Attention-Sink SWA
//      (n_swa = 2048, n_swa_sink = 128) — both causal and non-causal, pre-eviction
//      and post-eviction
//   4. Chunked SWA and Symmetric SWA
//   5. Multi-sequence (`seq_cp`, 2 active sequences -> fast path cleanly falls back)
//   6. Post-`seq_rm` / `seq_add` / `seq_div` / rollback / sparse holes / `prepare()`
//      restore -> fast path cleanly shrinks/falls back with 0 mismatches
//   7. Speculative tree-verify masking (including tree cells overlapping prefix)
//   8. 2D M-RoPE (`is_2d = true`) and ALiBi (`use_alibi = true`)
//   9. Microbenchmark (`ns/step`) at `n_kv = 16384, M = 1` and `M = 6` (F32 & F16)

#include "../src/llama-kv-kq-mask.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

struct test_ubatch_holder {
    llama_ubatch ub{};
    std::vector<llama_pos>    pos;
    std::vector<int32_t>      n_seq_id;
    std::vector<llama_seq_id> seq_ids_storage;
    std::vector<llama_seq_id *> seq_id_ptrs;

    void init(uint32_t n_tokens,
              const std::vector<llama_pos> & p,
              const std::vector<llama_seq_id> & sids,
              bool is_2d = false,
              const std::vector<llama_pos> & px = {},
              const std::vector<llama_pos> & py = {}) {
        ub = {};
        ub.n_tokens = n_tokens;
        ub.n_seq_tokens = n_tokens;
        ub.n_seqs = 1;
        ub.b_equal_seqs = 0;

        if (is_2d) {
            pos.resize(n_tokens * 4, 0);
            for (uint32_t i = 0; i < n_tokens; ++i) {
                pos[i]              = p[i];
                pos[i + n_tokens]   = py[i];
                pos[i + n_tokens*2] = px[i];
            }
            ub.n_pos = 4;
        } else {
            pos = p;
            ub.n_pos = 1;
        }

        n_seq_id.assign(n_tokens, 1);
        seq_ids_storage = sids;
        seq_id_ptrs.resize(n_tokens);
        std::vector<llama_seq_id> uniq;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            seq_id_ptrs[i] = &seq_ids_storage[i];
            if (std::find(uniq.begin(), uniq.end(), sids[i]) == uniq.end()) {
                uniq.push_back(sids[i]);
            }
        }
        ub.n_seqs_unq = (uint32_t) uniq.size();
        ub.pos      = pos.data();
        ub.n_seq_id = n_seq_id.data();
        ub.seq_id   = seq_id_ptrs.data();
    }
};

static void verify_id_prefix_invariant(const llama_kv_cells & cells) {
    const uint32_t     pfx = cells.id_prefix_size();
    const llama_seq_id seq = cells.id_prefix_seq_get();
    if (pfx == 0) {
        CHECK(seq == -1);
        return;
    }
    CHECK(pfx <= cells.size());
    CHECK(pfx <= cells.used_max_p1());
    for (uint32_t j = 0; j < pfx; ++j) {
        CHECK(!cells.is_empty(j));
        CHECK(cells.pos_get(j) == (llama_pos) j);
        CHECK(cells.seq_count(j) == 1);
        CHECK(cells.seq_has(j, seq));
    }
}

template<typename T>
static void check_bit_exact(
        const llama_kv_kq_mask_args & args,
        bool causal,
        const char * label) {
    const size_t total = (size_t) args.n_kv * (size_t) args.ubatch->n_tokens;
    std::vector<T> buf_ref(total);
    std::vector<T> buf_fast(total);

    // Poison both buffers with distinct non-zero byte patterns so any uninitialized
    // element immediately fails memcmp.
    std::memset(buf_ref.data(),  0xA5, total * sizeof(T));
    std::memset(buf_fast.data(), 0x5A, total * sizeof(T));

    llama_kv_set_input_kq_mask<T, false>(args, buf_ref.data(),  causal);
    llama_kv_set_input_kq_mask<T, true> (args, buf_fast.data(), causal);

    if (std::memcmp(buf_ref.data(), buf_fast.data(), total * sizeof(T)) != 0) {
        for (size_t idx = 0; idx < total; ++idx) {
            if (std::memcmp(&buf_ref[idx], &buf_fast[idx], sizeof(T)) != 0) {
                const size_t row = idx / (size_t) args.n_kv;
                const size_t col = idx % (size_t) args.n_kv;
                std::fprintf(stderr,
                        "BIT-EXACT MISMATCH [%s] sizeof(T)=%zu causal=%d row=%zu col=%zu ref=%g fast=%g\n",
                        label, sizeof(T), causal ? 1 : 0, row, col,
                        (double) llama_cast<float>(buf_ref[idx]),
                        (double) llama_cast<float>(buf_fast[idx]));
                std::exit(1);
            }
        }
        std::fprintf(stderr, "BIT-EXACT MISMATCH [%s] (unknown byte diff)\n", label);
        std::exit(1);
    }
}

static void check_both_types(
        const llama_kv_kq_mask_args & args,
        bool causal,
        const char * label) {
    for (const auto & cells : args.v_cells) {
        verify_id_prefix_invariant(cells);
    }
    check_bit_exact<float>(args, causal, label);
    check_bit_exact<ggml_fp16_t>(args, causal, label);
}

static llama_kv_cells make_contiguous_cells(uint32_t capacity, uint32_t n_live, llama_seq_id seq_id = 0) {
    llama_kv_cells cells;
    cells.resize(capacity);
    for (uint32_t i = 0; i < n_live; ++i) {
        cells.pos_set(i, (llama_pos) i);
        cells.seq_add(i, seq_id);
    }
    CHECK(cells.id_prefix_size() == n_live);
    CHECK(cells.id_prefix_seq_get() == (n_live > 0 ? seq_id : -1));
    return cells;
}

static void test_full_attn_causal_and_noncausal() {
    std::printf("[1] Full-attention causal & non-causal at 4K / 8K / 16K (M = 1, 6, 8)\n");

    llama_hparams hp{};
    hp.use_alibi = false;
    std::vector<uint32_t> seq_to_stream(LLAMA_MAX_SEQ, 0);

    const uint32_t ctx_sizes[] = { 4096, 8192, 16384 };
    const uint32_t m_sizes[]   = { 1, 6, 8 };

    for (uint32_t n_kv : ctx_sizes) {
        const uint32_t n_prefill = n_kv - 64;
        for (uint32_t M : m_sizes) {
            std::vector<llama_kv_cells> v_cells(1);
            v_cells[0] = make_contiguous_cells(n_kv, n_prefill + M, 0);

            std::vector<llama_pos> pos(M);
            std::vector<llama_seq_id> sids(M, 0);
            for (uint32_t k = 0; k < M; ++k) {
                pos[k] = (llama_pos) (n_prefill + k);
            }
            test_ubatch_holder ubh;
            ubh.init(M, pos, sids);

            llama_kv_kq_mask_args args = {
                hp, &ubh.ub, v_cells, seq_to_stream,
                0, 0, LLAMA_SWA_TYPE_NONE,
                (int64_t) n_kv, 1, (int64_t) M,
                nullptr, 0
            };

            check_both_types(args, /*causal=*/true,  "full-causal");
            check_both_types(args, /*causal=*/false, "full-noncausal-dspark");
        }
    }

    // Also test empty cache and tiny cache (n_live = 1, n_kv = 16384)
    {
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0].resize(16384);
        test_ubatch_holder ubh;
        ubh.init(1, { 0 }, { 0 });
        llama_kv_kq_mask_args args = {
            hp, &ubh.ub, v_cells, seq_to_stream,
            0, 0, LLAMA_SWA_TYPE_NONE,
            16384, 1, 1, nullptr, 0
        };
        check_both_types(args, true,  "empty-cache-causal");
        check_both_types(args, false, "empty-cache-noncausal");

        v_cells[0].pos_set(0, 0);
        v_cells[0].seq_add(0, 0);
        CHECK(v_cells[0].id_prefix_size() == 1);
        check_both_types(args, true,  "1tok-cache-causal");
        check_both_types(args, false, "1tok-cache-noncausal");
    }
}

static void test_swa_and_swa_sink() {
    std::printf("[2] SWA (n_swa=2048, sink=0) & Attention-Sink SWA (n_swa=2048, sink=128) + Chunked/Symmetric\n");

    llama_hparams hp{};
    hp.use_alibi = false;
    std::vector<uint32_t> seq_to_stream(LLAMA_MAX_SEQ, 0);

    const uint32_t n_kv = 8192;
    const uint32_t pos_points[] = { 16, 127, 128, 129, 1920, 2047, 2048, 2049, 4096, 8000 };
    const uint32_t m_sizes[]    = { 1, 6 };

    for (uint32_t p_base : pos_points) {
        for (uint32_t M : m_sizes) {
            std::vector<llama_kv_cells> v_cells(1);
            v_cells[0] = make_contiguous_cells(n_kv, p_base + M, 0);

            std::vector<llama_pos> pos(M);
            std::vector<llama_seq_id> sids(M, 0);
            for (uint32_t k = 0; k < M; ++k) {
                pos[k] = (llama_pos) (p_base + k);
            }
            test_ubatch_holder ubh;
            ubh.init(M, pos, sids);

            // Standard SWA (sink=0)
            {
                llama_kv_kq_mask_args args = {
                    hp, &ubh.ub, v_cells, seq_to_stream,
                    2048, 0, LLAMA_SWA_TYPE_STANDARD,
                    (int64_t) n_kv, 1, (int64_t) M, nullptr, 0
                };
                check_both_types(args, true,  "swa-std-causal");
                check_both_types(args, false, "swa-std-noncausal");
            }

            // Attention-Sink SWA (n_swa=2048, n_swa_sink=128)
            {
                llama_kv_kq_mask_args args = {
                    hp, &ubh.ub, v_cells, seq_to_stream,
                    2048, 128, LLAMA_SWA_TYPE_STANDARD,
                    (int64_t) n_kv, 1, (int64_t) M, nullptr, 0
                };
                check_both_types(args, true,  "swa-sink-causal");
                check_both_types(args, false, "swa-sink-noncausal");
            }

            // Chunked SWA
            {
                llama_kv_kq_mask_args args = {
                    hp, &ubh.ub, v_cells, seq_to_stream,
                    512, 0, LLAMA_SWA_TYPE_CHUNKED,
                    (int64_t) n_kv, 1, (int64_t) M, nullptr, 0
                };
                check_both_types(args, true,  "swa-chunked-causal");
                check_both_types(args, false, "swa-chunked-noncausal");
            }

            // Symmetric SWA
            {
                llama_kv_kq_mask_args args = {
                    hp, &ubh.ub, v_cells, seq_to_stream,
                    512, 0, LLAMA_SWA_TYPE_SYMMETRIC,
                    (int64_t) n_kv, 1, (int64_t) M, nullptr, 0
                };
                check_both_types(args, true,  "swa-sym-causal");
                check_both_types(args, false, "swa-sym-noncausal");
            }
        }
    }

    // Ring-evicted Attention-Sink SWA: sink [0, 128) preserved at pos 0..127,
    // cells [128, 2048) overwritten with pos 2048..3967.
    {
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0] = make_contiguous_cells(2048, 2048, 0);
        for (uint32_t j = 128; j < 2048; ++j) {
            v_cells[0].seq_rm(j, 0);
            v_cells[0].pos_set(j, (llama_pos) (j + 1920));
            v_cells[0].seq_add(j, 0);
        }
        CHECK(v_cells[0].id_prefix_size() == 128);
        CHECK(v_cells[0].id_prefix_seq_get() == 0);

        test_ubatch_holder ubh;
        ubh.init(6, { 3962, 3963, 3964, 3965, 3966, 3967 }, { 0, 0, 0, 0, 0, 0 });
        llama_kv_kq_mask_args args = {
            hp, &ubh.ub, v_cells, seq_to_stream,
            2048, 128, LLAMA_SWA_TYPE_STANDARD,
            2048, 1, 6, nullptr, 0
        };
        check_both_types(args, true,  "swa-sink-ring-evicted-causal");
        check_both_types(args, false, "swa-sink-ring-evicted-noncausal");
    }
}

static void test_multiseq_rollback_and_mutations() {
    std::printf("[3] Multi-sequence (seq_cp), seq_rm rollback, seq_add/div, sparse holes, prepare() restore\n");

    llama_hparams hp{};
    hp.use_alibi = false;
    std::vector<uint32_t> seq_to_stream(LLAMA_MAX_SEQ, 0);

    const uint32_t n_kv = 4096;

    // 3a. seq_cp sharing prefix [0, 1024) between seq 0 and seq 1 -> id_prefix shrinks to 0
    {
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0] = make_contiguous_cells(n_kv, 2048, 0);
        for (uint32_t j = 0; j < 1024; ++j) {
            v_cells[0].seq_add(j, 1);
        }
        CHECK(v_cells[0].id_prefix_size() == 0);
        CHECK(v_cells[0].id_prefix_seq_get() == -1);

        // Append seq 1 tokens at 2048..2053
        for (uint32_t k = 0; k < 6; ++k) {
            v_cells[0].pos_set(2048 + k, (llama_pos) (1024 + k));
            v_cells[0].seq_add(2048 + k, 1);
        }

        test_ubatch_holder ubh;
        ubh.init(4, { 2046, 2047, 1028, 1029 }, { 0, 0, 1, 1 });
        llama_kv_kq_mask_args args = {
            hp, &ubh.ub, v_cells, seq_to_stream,
            0, 0, LLAMA_SWA_TYPE_NONE,
            (int64_t) n_kv, 1, 4, nullptr, 0
        };
        check_both_types(args, true,  "multiseq-seq-cp-causal");
        check_both_types(args, false, "multiseq-seq-cp-noncausal");
    }

    // 3b. Partial seq_cp sharing [512, 1024) -> id_prefix shrinks to 512; query BOTH seq 0 and seq 1
    {
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0] = make_contiguous_cells(n_kv, 1500, 0);
        for (uint32_t j = 512; j < 1024; ++j) {
            v_cells[0].seq_add(j, 1);
        }
        CHECK(v_cells[0].id_prefix_size() == 512);
        CHECK(v_cells[0].id_prefix_seq_get() == 0);

        test_ubatch_holder ubh;
        ubh.init(2, { 1499, 1023 }, { 0, 1 });
        llama_kv_kq_mask_args args = {
            hp, &ubh.ub, v_cells, seq_to_stream,
            0, 0, LLAMA_SWA_TYPE_NONE,
            (int64_t) n_kv, 1, 2, nullptr, 0
        };
        check_both_types(args, true,  "multiseq-partial-prefix-causal");
        check_both_types(args, false, "multiseq-partial-prefix-noncausal");
    }

    // 3c. Speculative rollback (seq_rm tail) + re-append advances id_prefix back monotonically
    {
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0] = make_contiguous_cells(n_kv, 3006, 0);
        for (uint32_t j = 3002; j < 3006; ++j) {
            v_cells[0].seq_rm(j, 0);
        }
        CHECK(v_cells[0].id_prefix_size() == 3002);
        for (uint32_t j = 3002; j < 3008; ++j) {
            v_cells[0].pos_set(j, (llama_pos) j);
            v_cells[0].seq_add(j, 0);
        }
        CHECK(v_cells[0].id_prefix_size() == 3008);

        test_ubatch_holder ubh;
        ubh.init(6, { 3002, 3003, 3004, 3005, 3006, 3007 }, { 0, 0, 0, 0, 0, 0 });
        llama_kv_kq_mask_args args = {
            hp, &ubh.ub, v_cells, seq_to_stream,
            0, 0, LLAMA_SWA_TYPE_NONE,
            (int64_t) n_kv, 1, 6, nullptr, 0
        };
        check_both_types(args, true, "spec-rollback-reappend");
    }

    // 3d. Sparse holes, pos_add shift, pos_div, prepare() cp/set restore
    {
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0] = make_contiguous_cells(n_kv, 2000, 0);

        // Save snapshot before dry-run, mutate, restore
        std::vector<uint32_t> idxs = { 1998, 1999, 2000, 2001 };
        auto saved = v_cells[0].cp(idxs);
        v_cells[0].seq_rm(1998, 0);
        v_cells[0].seq_rm(1999, 0);
        CHECK(v_cells[0].id_prefix_size() == 1998);
        v_cells[0].set(idxs, saved);
        CHECK(v_cells[0].id_prefix_size() == 2000);

        // Punch sparse interior hole at 700
        v_cells[0].rm(700);
        CHECK(v_cells[0].id_prefix_size() == 700);

        // Shift positions [400, 600) by +10 -> shrinks to 400
        for (uint32_t j = 400; j < 600; ++j) {
            v_cells[0].pos_add(j, 10);
        }
        CHECK(v_cells[0].id_prefix_size() == 400);

        // pos_div on [200, 300) -> shrinks to 200
        for (uint32_t j = 200; j < 300; ++j) {
            v_cells[0].pos_div(j, 2);
        }
        CHECK(v_cells[0].id_prefix_size() == 200);

        test_ubatch_holder ubh;
        ubh.init(6, { 1995, 1996, 1997, 1998, 1999, 2000 }, { 0, 0, 0, 0, 0, 0 });
        llama_kv_kq_mask_args args = {
            hp, &ubh.ub, v_cells, seq_to_stream,
            1024, 64, LLAMA_SWA_TYPE_STANDARD,
            (int64_t) n_kv, 1, 6, nullptr, 0
        };
        check_both_types(args, true,  "holes-shift-div-swa-sink-causal");
        check_both_types(args, false, "holes-shift-div-swa-sink-noncausal");
    }
}

static void test_tree_verify_2d_and_alibi() {
    std::printf("[4] Tree-verify (overlapping prefix), M-RoPE 2D, and ALiBi\n");

    std::vector<uint32_t> seq_to_stream(LLAMA_MAX_SEQ, 0);
    const uint32_t n_kv = 4096;

    // 4a. Tree-verify where root & spine cells fall inside id_prefix
    {
        llama_hparams hp{};
        hp.use_alibi = false;
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0] = make_contiguous_cells(n_kv, 3000, 0);
        // 6-node speculative tree:
        //   node 0 (root): cell 3000, pos 3000, parent -1
        //   node 1:        cell 3001, pos 3001, parent 0
        //   node 2:        cell 3002, pos 3002, parent 1
        //   node 3 (alt):  cell 3003, pos 3001, parent 0
        //   node 4 (alt):  cell 3004, pos 3002, parent 3
        //   node 5 (alt):  cell 3005, pos 3002, parent 1
        const uint32_t tree_cells[6] = { 3000, 3001, 3002, 3003, 3004, 3005 };
        const llama_pos tree_pos[6]  = { 3000, 3001, 3002, 3001, 3002, 3002 };
        const int8_t tree_par[6]     = {   -1,    0,    1,    0,    3,    1 };
        for (int k = 0; k < 6; ++k) {
            v_cells[0].pos_set(tree_cells[k], tree_pos[k]);
            v_cells[0].seq_add(tree_cells[k], 0);
        }
        // Notice id_prefix_size() advanced through nodes 0, 1, 2 -> 3003!
        CHECK(v_cells[0].id_prefix_size() == 3003);

        test_ubatch_holder ubh;
        ubh.init(6, { 3000, 3001, 3002, 3001, 3002, 3002 }, { 0, 0, 0, 0, 0, 0 });
        ubh.ub.n_tree_nodes = 6;
        for (int k = 0; k < 6; ++k) {
            ubh.ub.tree_parent[k] = tree_par[k];
        }

        llama_kv_kq_mask_args args = {
            hp, &ubh.ub, v_cells, seq_to_stream,
            0, 0, LLAMA_SWA_TYPE_NONE,
            (int64_t) n_kv, 1, 6, tree_cells, 6
        };
        check_both_types(args, true, "tree-verify-overlapping-prefix");
    }

    // 4b. M-RoPE 2D
    {
        llama_hparams hp{};
        hp.use_alibi = false;
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0] = make_contiguous_cells(n_kv, 512, 0);
        for (uint32_t j = 500; j < 512; ++j) {
            llama_kv_cell_ext ext{};
            ext.x = (llama_pos) (j % 4);
            ext.y = (llama_pos) ((j - 500) / 4);
            v_cells[0].ext_set(j, ext);
        }
        test_ubatch_holder ubh;
        ubh.init(3, { 509, 510, 511 }, { 0, 0, 0 }, /*is_2d=*/true, { 1, 2, 3 }, { 2, 2, 2 });
        llama_kv_kq_mask_args args = {
            hp, &ubh.ub, v_cells, seq_to_stream,
            0, 0, LLAMA_SWA_TYPE_NONE,
            (int64_t) n_kv, 1, 3, nullptr, 0
        };
        check_both_types(args, true, "mrope-2d-causal");
    }

    // 4c. ALiBi
    {
        llama_hparams hp{};
        hp.use_alibi = true;
        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0] = make_contiguous_cells(n_kv, 1024, 0);
        test_ubatch_holder ubh;
        ubh.init(4, { 1020, 1021, 1022, 1023 }, { 0, 0, 0, 0 });
        llama_kv_kq_mask_args args = {
            hp, &ubh.ub, v_cells, seq_to_stream,
            0, 0, LLAMA_SWA_TYPE_NONE,
            (int64_t) n_kv, 1, 4, nullptr, 0
        };
        check_both_types(args, true, "alibi-causal");
    }
}

static void test_randomized_differential() {
    std::printf("[5] Randomized differential sweep (200 cases across F32/F16, SWA, mutations)\n");

    std::mt19937 rng(0x5EED1234u);
    std::vector<uint32_t> seq_to_stream(LLAMA_MAX_SEQ, 0);
    llama_hparams hp{};
    hp.use_alibi = false;

    const llama_swa_type swa_types[] = {
        LLAMA_SWA_TYPE_NONE,
        LLAMA_SWA_TYPE_STANDARD,
        LLAMA_SWA_TYPE_CHUNKED,
        LLAMA_SWA_TYPE_SYMMETRIC,
    };

    for (int iter = 0; iter < 200; ++iter) {
        const uint32_t n_kv   = 512 + (rng() % 3) * 512;
        const uint32_t n_live = 1 + (rng() % n_kv);
        const uint32_t M      = 1 + (rng() % 8);
        const bool causal     = (rng() & 1u) != 0;
        const llama_swa_type stype = swa_types[rng() % 4];
        const uint32_t n_swa      = (stype == LLAMA_SWA_TYPE_NONE) ? 0 : (64u + (rng() % 512u));
        const uint32_t n_swa_sink = (stype == LLAMA_SWA_TYPE_STANDARD && (rng() & 1u) && n_swa > 32)
            ? (1u + (rng() % (n_swa - 16u)))
            : 0u;

        std::vector<llama_kv_cells> v_cells(1);
        v_cells[0] = make_contiguous_cells(n_kv, n_live, 0);

        // Apply random mutations in ~50% of cases
        const uint32_t mut = rng() % 6;
        if (mut == 1 && n_live > 8) {
            const uint32_t idx = rng() % n_live;
            v_cells[0].rm(idx);
        } else if (mut == 2 && n_live > 8) {
            const uint32_t idx = rng() % n_live;
            v_cells[0].seq_add(idx, 1);
        } else if (mut == 3 && n_live > 8) {
            const uint32_t idx = rng() % n_live;
            v_cells[0].pos_add(idx, 5);
        } else if (mut == 4 && n_live > 8) {
            const uint32_t idx = rng() % n_live;
            v_cells[0].pos_div(idx, 2);
        }

        std::vector<llama_pos> pos(M);
        std::vector<llama_seq_id> sids(M, 0);
        const llama_pos base_p = (llama_pos) (rng() % (n_kv + 64));
        for (uint32_t k = 0; k < M; ++k) {
            pos[k]  = base_p + (llama_pos) k;
            sids[k] = (mut == 2 && (rng() & 1u)) ? 1 : 0;
        }

        test_ubatch_holder ubh;
        ubh.init(M, pos, sids);
        llama_kv_kq_mask_args args = {
            hp, &ubh.ub, v_cells, seq_to_stream,
            n_swa, n_swa_sink, stype,
            (int64_t) n_kv, 1, (int64_t) M, nullptr, 0
        };
        check_both_types(args, causal, "rand-diff");
    }
}

template<typename T>
static void run_bench_case(const char * type_name, uint32_t n_kv, uint32_t n_live, uint32_t M,
                           uint32_t n_swa, uint32_t n_swa_sink, llama_swa_type swa_type, bool causal) {
    llama_hparams hp{};
    hp.use_alibi = false;
    std::vector<uint32_t> seq_to_stream(LLAMA_MAX_SEQ, 0);
    std::vector<llama_kv_cells> v_cells(1);
    v_cells[0] = make_contiguous_cells(n_kv, n_live, 0);

    std::vector<llama_pos> pos(M);
    std::vector<llama_seq_id> sids(M, 0);
    for (uint32_t k = 0; k < M; ++k) {
        pos[k] = (llama_pos) (n_live - M + k);
    }
    test_ubatch_holder ubh;
    ubh.init(M, pos, sids);

    llama_kv_kq_mask_args args = {
        hp, &ubh.ub, v_cells, seq_to_stream,
        n_swa, n_swa_sink, swa_type,
        (int64_t) n_kv, 1, (int64_t) M, nullptr, 0
    };

    const size_t total = (size_t) n_kv * (size_t) M;
    std::vector<T> buf_ref(total);
    std::vector<T> buf_fast(total);

    // Warm up + verify exact equality
    llama_kv_set_input_kq_mask<T, false>(args, buf_ref.data(),  causal);
    llama_kv_set_input_kq_mask<T, true> (args, buf_fast.data(), causal);
    CHECK(std::memcmp(buf_ref.data(), buf_fast.data(), total * sizeof(T)) == 0);

    constexpr int kIters = 2000;
    volatile uint8_t sink = 0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        llama_kv_set_input_kq_mask<T, false>(args, buf_ref.data(), causal);
        sink ^= reinterpret_cast<const uint8_t *>(buf_ref.data())[it & 63];
    }
    const auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        llama_kv_set_input_kq_mask<T, true>(args, buf_fast.data(), causal);
        sink ^= reinterpret_cast<const uint8_t *>(buf_fast.data())[it & 63];
    }
    const auto t2 = std::chrono::steady_clock::now();
    (void) sink;

    const double ref_ns  = (double) std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / kIters;
    const double fast_ns = (double) std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count() / kIters;
    const double speedup = fast_ns > 0.0 ? (ref_ns / fast_ns) : 0.0;

    std::printf("  %-3s n_kv=%5u live=%5u M=%u causal=%d swa=%4u sink=%3u : ref=%8.1f ns/step  fast=%7.1f ns/step  speedup=%5.2fx\n",
            type_name, n_kv, n_live, M, causal ? 1 : 0, n_swa, n_swa_sink, ref_ns, fast_ns, speedup);
}

static void run_microbenchmarks() {
    std::printf("[6] Microbenchmark (n_kv=16384, live=16000, M=1 and M=6):\n");
    run_bench_case<float>      ("F32", 16384, 16000, 1, 0,    0,   LLAMA_SWA_TYPE_NONE,     true);
    run_bench_case<ggml_fp16_t>("F16", 16384, 16000, 1, 0,    0,   LLAMA_SWA_TYPE_NONE,     true);
    run_bench_case<float>      ("F32", 16384, 16000, 6, 0,    0,   LLAMA_SWA_TYPE_NONE,     true);
    run_bench_case<ggml_fp16_t>("F16", 16384, 16000, 6, 0,    0,   LLAMA_SWA_TYPE_NONE,     true);
    run_bench_case<ggml_fp16_t>("F16", 16384, 16000, 6, 0,    0,   LLAMA_SWA_TYPE_NONE,     false);
    run_bench_case<ggml_fp16_t>("F16", 16384, 16000, 1, 2048, 128, LLAMA_SWA_TYPE_STANDARD, true);
    run_bench_case<ggml_fp16_t>("F16", 16384, 16000, 6, 2048, 128, LLAMA_SWA_TYPE_STANDARD, true);
}

} // namespace

int main() {
    test_full_attn_causal_and_noncausal();
    test_swa_and_swa_sink();
    test_multiseq_rollback_and_mutations();
    test_tree_verify_2d_and_alibi();
    test_randomized_differential();
    run_microbenchmarks();
    std::printf("test-kv-kq-mask-fastpath: ALL PASSED\n");
    return 0;
}
