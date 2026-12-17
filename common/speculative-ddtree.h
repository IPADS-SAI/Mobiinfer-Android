#pragma once

#include "llama.h"
#include "common-runtime-config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <queue>
#include <vector>

// Conditional Dynamic DDTree (Best-First Heap Speculative Draft Tree)
//
// Builds an optimal rooted draft tree of size m <= max_rows (typically m = 6 or 8,
// matching on-device WINDOW_MAX_ROWS=6/8) by maximizing expected accepted length:
//
//     argmax_{|T| <= m}  sum_{v in T \ {root}} prod_{u in anc(v)} p_hat(u)
//
// where p_hat(u) = softmax(z_u / T) comes from either:
//   - a conditional Markov / Selector scorer P(x_d | x_{d-1}) with zero extra draft trunk
//     forward passes, or
//   - independent per-depth block distributions P(x_d).
//
// Because path probabilities decrease monotonically down any branch, greedy Best-First
// expansion over the frontier is provably globally optimal for any budget m. On low-entropy
// stretches (code, math) the tree automatically collapses into a deep chain; on high-entropy
// stretches (free-form QA) it automatically branches wide at uncertain positions.
//
// Stage-1 Engine Scope:
//   - Full-Attention / Standard Transformer models with unified KV cache (n_seq_max >= L):
//     single-pass llama_decode() tree verification via nested leaf-subtree seq_ids, exact
//     ancestor causal masking, and slot-scoped winning-path KV commit.
//   - Hybrid / Recurrent models (e.g. GDN linear attention): safely rejected by
//     can_use_unified_kv_tree() so they fall back to lossless chain verify until Stage-2
//     GDN tree-parent DSP & Conv1D/PLE support lands.

static constexpr int32_t COMMON_SPEC_DDTREE_MAX_ROWS_CAP = 16;

struct common_speculative_ddtree_config {
    bool    enabled      = false; // default OFF (enable via LLAMA_SPEC_DDTREE=1 or --spec-ddtree)
    int32_t max_rows     = 6;     // total target verify rows m (1 root + m-1 draft nodes; 6 or 8)
    float   temp         = 1.3f;  // Best-First softmax temperature T (calibrated 1.25-1.3)
    int32_t top_k        = 4;     // max children expanded per tree node
    int32_t max_depth    = 0;     // <= 0 means auto (max_rows - 1)
    float   min_cum_prob = 0.0f;  // optional cumulative probability floor (0 = disabled)

    int32_t effective_max_rows() const {
        return std::clamp<int32_t>(max_rows, 1, COMMON_SPEC_DDTREE_MAX_ROWS_CAP);
    }

    int32_t effective_top_k() const {
        return std::clamp<int32_t>(top_k, 1, COMMON_SPEC_DDTREE_MAX_ROWS_CAP);
    }

    int32_t effective_max_depth() const {
        const int32_t cap = std::max<int32_t>(0, effective_max_rows() - 1);
        if (max_depth <= 0) {
            return cap;
        }
        return std::min<int32_t>(max_depth, cap);
    }

    float effective_temp() const {
        return (std::isfinite(temp) && temp > 1e-4f) ? temp : 1.0f;
    }
};

inline bool common_speculative_ddtree_parse_bool_env(const char * val, bool fallback) {
    if (val == nullptr || *val == '\0') {
        return fallback;
    }
    if (std::strcmp(val, "0") == 0 || std::strcmp(val, "false") == 0 ||
        std::strcmp(val, "FALSE") == 0 || std::strcmp(val, "off") == 0 ||
        std::strcmp(val, "OFF") == 0) {
        return false;
    }
    if (std::strcmp(val, "1") == 0 || std::strcmp(val, "true") == 0 ||
        std::strcmp(val, "TRUE") == 0 || std::strcmp(val, "on") == 0 ||
        std::strcmp(val, "ON") == 0) {
        return true;
    }
    return fallback;
}

inline bool common_speculative_ddtree_parse_i32_env(const char * val, int32_t & out) {
    if (val == nullptr || *val == '\0') {
        return false;
    }
    char * end = nullptr;
    const long parsed = std::strtol(val, &end, 10);
    if (end == val || *end != '\0') {
        return false;
    }
    if (parsed < std::numeric_limits<int32_t>::min() || parsed > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(parsed);
    return true;
}

inline bool common_speculative_ddtree_parse_f32_env(const char * val, float & out) {
    if (val == nullptr || *val == '\0') {
        return false;
    }
    char * end = nullptr;
    const float parsed = std::strtof(val, &end);
    if (end == val || *end != '\0' || !std::isfinite(parsed)) {
        return false;
    }
    out = parsed;
    return true;
}

// Overlay optional environment overrides (LLAMA_SPEC_DDTREE*) onto a base config.
template <typename Lookup>
inline common_speculative_ddtree_config common_speculative_ddtree_apply_lookup(
        common_speculative_ddtree_config cfg, const Lookup & lookup) {
    if (const char * v = lookup("LLAMA_SPEC_DDTREE"); v != nullptr && *v != '\0') {
        cfg.enabled = common_speculative_ddtree_parse_bool_env(v, cfg.enabled);
    }
    int32_t iv = 0;
    if (common_speculative_ddtree_parse_i32_env(lookup("LLAMA_SPEC_DDTREE_ROWS"), iv) && iv >= 2) {
        cfg.max_rows = std::clamp<int32_t>(iv, 2, COMMON_SPEC_DDTREE_MAX_ROWS_CAP);
    }
    if (common_speculative_ddtree_parse_i32_env(lookup("LLAMA_SPEC_DDTREE_TOPK"), iv) && iv >= 1) {
        cfg.top_k = std::clamp<int32_t>(iv, 1, COMMON_SPEC_DDTREE_MAX_ROWS_CAP);
    }
    if (common_speculative_ddtree_parse_i32_env(lookup("LLAMA_SPEC_DDTREE_MAX_DEPTH"), iv) && iv >= 1) {
        cfg.max_depth = std::clamp<int32_t>(iv, 1, COMMON_SPEC_DDTREE_MAX_ROWS_CAP - 1);
    }
    float fv = 0.0f;
    if (common_speculative_ddtree_parse_f32_env(lookup("LLAMA_SPEC_DDTREE_TEMP"), fv) && fv > 1e-4f) {
        cfg.temp = fv;
    }
    if (common_speculative_ddtree_parse_f32_env(lookup("LLAMA_SPEC_DDTREE_MIN_PROB"), fv) && fv >= 0.0f && fv <= 1.0f) {
        cfg.min_cum_prob = fv;
    }
    return cfg;
}

inline common_speculative_ddtree_config common_speculative_ddtree_apply_env(
        common_speculative_ddtree_config cfg) {
    return common_speculative_ddtree_apply_lookup(cfg, common_runtime_config::raw_env);
}

struct common_speculative_ddtree_cand {
    llama_token token    = LLAMA_TOKEN_NULL;
    float       log_prob = -std::numeric_limits<float>::infinity();
};

// Extract the top-k tokens and their exact temperature-scaled log-softmax probabilities
// from a contiguous logit vector of length n_vocab. Numerically stable and O(n_vocab + k log k).
inline void common_speculative_ddtree_topk_log_probs(
        const float * logits,
        int32_t       n_vocab,
        float         temperature,
        int32_t       top_k,
        std::vector<common_speculative_ddtree_cand> & out) {
    out.clear();
    if (logits == nullptr || n_vocab <= 0 || top_k <= 0) {
        return;
    }

    const int32_t k = std::min<int32_t>(top_k, n_vocab);
    const float inv_t = (std::isfinite(temperature) && temperature > 1e-4f) ? (1.0f / temperature) : 1.0f;

    // Maintain a tiny sorted top-k buffer (k <= 16 -> insertion sort is faster than heap).
    struct top_entry {
        llama_token token;
        float       scaled;
    };
    top_entry top[COMMON_SPEC_DDTREE_MAX_ROWS_CAP];
    const int32_t cap = std::min<int32_t>(k, COMMON_SPEC_DDTREE_MAX_ROWS_CAP);
    int32_t n_top = 0;

    float max_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i] * inv_t;
        if (!std::isfinite(v)) {
            continue;
        }
        if (v > max_val) {
            max_val = v;
        }
        if (n_top < cap || v > top[n_top - 1].scaled) {
            int32_t pos = n_top < cap ? n_top++ : (cap - 1);
            while (pos > 0 && (v > top[pos - 1].scaled ||
                               (v == top[pos - 1].scaled && i < top[pos - 1].token))) {
                top[pos] = top[pos - 1];
                --pos;
            }
            top[pos] = { static_cast<llama_token>(i), v };
        }
    }

    if (n_top == 0 || !std::isfinite(max_val)) {
        return;
    }

    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i] * inv_t;
        if (std::isfinite(v)) {
            sum_exp += std::exp(static_cast<double>(v - max_val));
        }
    }
    const double log_z = static_cast<double>(max_val) + std::log(std::max(sum_exp, 1e-300));

    out.reserve(static_cast<size_t>(n_top));
    for (int32_t i = 0; i < n_top; ++i) {
        const float lp = static_cast<float>(std::min(0.0, static_cast<double>(top[i].scaled) - log_z));
        out.push_back({ top[i].token, lp });
    }
}

// Same as above, but over a candidate subset (e.g. DFlash2 selector top-K lattice or A4 pool).
inline void common_speculative_ddtree_topk_from_subset(
        const llama_token * token_ids,
        const float *       logits,
        int32_t             n_subset,
        float               temperature,
        int32_t             top_k,
        std::vector<common_speculative_ddtree_cand> & out) {
    out.clear();
    if (token_ids == nullptr || logits == nullptr || n_subset <= 0 || top_k <= 0) {
        return;
    }

    const int32_t cap = std::min<int32_t>({ top_k, n_subset, COMMON_SPEC_DDTREE_MAX_ROWS_CAP });
    const float inv_t = (std::isfinite(temperature) && temperature > 1e-4f) ? (1.0f / temperature) : 1.0f;

    struct top_entry {
        llama_token token;
        float       scaled;
    };
    top_entry top[COMMON_SPEC_DDTREE_MAX_ROWS_CAP];
    int32_t n_top = 0;

    float max_val = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_subset; ++i) {
        const float v = logits[i] * inv_t;
        if (!std::isfinite(v)) {
            continue;
        }
        if (v > max_val) {
            max_val = v;
        }
        const llama_token tok = token_ids[i];
        if (n_top < cap || v > top[n_top - 1].scaled) {
            int32_t pos = n_top < cap ? n_top++ : (cap - 1);
            while (pos > 0 && (v > top[pos - 1].scaled ||
                               (v == top[pos - 1].scaled && tok < top[pos - 1].token))) {
                top[pos] = top[pos - 1];
                --pos;
            }
            top[pos] = { tok, v };
        }
    }

    if (n_top == 0 || !std::isfinite(max_val)) {
        return;
    }

    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_subset; ++i) {
        const float v = logits[i] * inv_t;
        if (std::isfinite(v)) {
            sum_exp += std::exp(static_cast<double>(v - max_val));
        }
    }
    const double log_z = static_cast<double>(max_val) + std::log(std::max(sum_exp, 1e-300));

    out.reserve(static_cast<size_t>(n_top));
    for (int32_t i = 0; i < n_top; ++i) {
        const float lp = static_cast<float>(std::min(0.0, static_cast<double>(top[i].scaled) - log_z));
        out.push_back({ top[i].token, lp });
    }
}

struct common_speculative_ddtree_node {
    llama_token token          = LLAMA_TOKEN_NULL;
    int32_t     parent         = -1;    // -1 for root (node 0); strictly 0 <= parent < idx otherwise
    int32_t     depth          = 0;     // 0 for root; parent.depth + 1 otherwise
    float       log_prob       = 0.0f;  // conditional log P(token | parent)
    float       cum_log_prob   = 0.0f;  // sum of log_prob along root -> node path
    llama_seq_id first_leaf_seq = 0;    // seq_ids[0] after build_leaf_seq_map()
    std::vector<int32_t>      children; // indices of direct child nodes
    std::vector<llama_seq_id> seq_ids;  // sorted leaf seq_ids in this node's subtree
};

// In-place-safe KV compaction step: copy tree row `src_node` into contiguous slot
// `anchor_pos + dst_offset`. Because nodes are topologically ordered (parent < child),
// every path satisfies `src_node >= dst_offset`, so executing moves in ascending
// `dst_offset` order never clobbers an unread source row.
struct common_speculative_ddtree_kv_move {
    int32_t src_node   = 0;
    int32_t dst_offset = 0;
};

struct common_speculative_ddtree_verify_result {
    int32_t      win_node      = 0;                // deepest accepted tree node (0 = only root committed)
    int32_t      n_accepted    = 0;                // number of accepted draft tokens (= depth[win_node])
    llama_token  bonus_token   = LLAMA_TOKEN_NULL; // target token sampled/argmaxed at win_node
    llama_seq_id win_leaf_seq  = 0;                // leaf seq_id representing the winning root->win_node path
    std::vector<int32_t>                         path_nodes;      // [0, v_1, ..., win_node]
    std::vector<llama_token>                     accepted_tokens; // [token(v_1), ..., token(win_node)]
    std::vector<common_speculative_ddtree_kv_move> kv_moves;      // (src_node -> dst_offset) compaction map
};

struct common_speculative_ddtree_stats {
    uint64_t n_calls           = 0;
    uint64_t n_chain_fastpath  = 0; // n_leaves() == 1 -> linear q4_fused_verify fast path (0.00 ms tree overhead)
    uint64_t n_tree_steps      = 0; // n_leaves() > 1  -> single-seq tree_verify path
    uint64_t n_total_nodes     = 0;
    uint64_t n_total_leaves    = 0;
    uint64_t n_branch_accepted = 0; // tree steps where winning path took a non-primary branch (kv_moves non-empty)
};

class common_speculative_ddtree {
public:
    std::vector<common_speculative_ddtree_node> nodes;
    std::vector<int32_t>                        leaf_nodes;
    std::vector<llama_seq_id>                   used_seqs;

    void clear() {
        nodes.clear();
        leaf_nodes.clear();
        used_seqs.clear();
    }

    int32_t size() const {
        return static_cast<int32_t>(nodes.size());
    }

    int32_t n_draft_nodes() const {
        return nodes.empty() ? 0 : static_cast<int32_t>(nodes.size()) - 1;
    }

    int32_t n_leaves() const {
        return static_cast<int32_t>(leaf_nodes.size());
    }

    // Analytical expected accepted draft length (excluding the free bonus token):
    //   EAL_draft = sum_{v in T \ {0}} exp(cum_log_prob(v))
    double expected_accepted_draft() const {
        double eal = 0.0;
        for (size_t i = 1; i < nodes.size(); ++i) {
            eal += std::exp(static_cast<double>(nodes[i].cum_log_prob));
        }
        return eal;
    }

    // Best-First heap expansion using a conditional scorer:
    //   scorer(int32_t child_depth, llama_token parent_token, int32_t parent_node_idx,
    //          std::vector<common_speculative_ddtree_cand> & out_cands)
    //
    // `child_depth` is 1-based (1 = direct children of root anchor).
    // `out_cands` must contain candidate (token, log_prob) entries with log_prob <= 0.
    template <typename ConditionalScorer>
    void expand_conditional(
            llama_token root_token,
            const common_speculative_ddtree_config & cfg,
            ConditionalScorer && scorer) {
        clear();

        const int32_t max_rows  = cfg.effective_max_rows();
        const int32_t max_depth = cfg.effective_max_depth();
        const int32_t top_k     = cfg.effective_top_k();
        const float   min_log_p = (cfg.min_cum_prob > 0.0f)
            ? std::log(std::clamp(cfg.min_cum_prob, 1e-12f, 1.0f))
            : -std::numeric_limits<float>::infinity();

        nodes.reserve(static_cast<size_t>(max_rows));

        common_speculative_ddtree_node root{};
        root.token        = root_token;
        root.parent       = -1;
        root.depth        = 0;
        root.log_prob     = 0.0f;
        root.cum_log_prob = 0.0f;
        nodes.push_back(std::move(root));

        if (max_rows <= 1 || max_depth <= 0) {
            leaf_nodes.push_back(0);
            return;
        }

        struct frontier_item {
            int32_t     parent;
            int32_t     depth;
            llama_token token;
            float       log_prob;
            float       cum_log_prob;

            // std::priority_queue pops the largest element; deterministic tie-breaking prefers
            // shallower depth, earlier parent, then smaller token id.
            bool operator<(const frontier_item & o) const {
                if (cum_log_prob != o.cum_log_prob) {
                    return cum_log_prob < o.cum_log_prob;
                }
                if (depth != o.depth) {
                    return depth > o.depth;
                }
                if (parent != o.parent) {
                    return parent > o.parent;
                }
                return token > o.token;
            }
        };

        std::priority_queue<frontier_item> pq;
        std::vector<common_speculative_ddtree_cand> cands;
        cands.reserve(static_cast<size_t>(top_k));

        auto enqueue_children = [&](int32_t parent_idx) {
            const auto & pnode = nodes[static_cast<size_t>(parent_idx)];
            const int32_t next_depth = pnode.depth + 1;
            if (next_depth > max_depth) {
                return;
            }
            cands.clear();
            scorer(next_depth, pnode.token, parent_idx, cands);
            if (cands.empty()) {
                return;
            }
            // Filter invalid tokens and non-finite log_prob before std::sort to preserve strict weak ordering.
            cands.erase(
                std::remove_if(cands.begin(), cands.end(),
                               [](const common_speculative_ddtree_cand & c) {
                                   return c.token < 0 || !std::isfinite(c.log_prob);
                               }),
                cands.end());
            if (cands.empty()) {
                return;
            }
            // Sort candidates by descending log_prob and deduplicate tokens within this parent.
            std::sort(cands.begin(), cands.end(),
                      [](const common_speculative_ddtree_cand & a, const common_speculative_ddtree_cand & b) {
                          if (a.log_prob != b.log_prob) {
                              return a.log_prob > b.log_prob;
                          }
                          return a.token < b.token;
                      });
            int32_t pushed = 0;
            for (size_t i = 0; i < cands.size() && pushed < top_k; ++i) {
                const auto & c = cands[i];
                bool dup = false;
                for (size_t j = 0; j < i; ++j) {
                    if (cands[j].token == c.token) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    continue;
                }
                const float clamped_lp = std::min(0.0f, c.log_prob);
                const float cum_lp = pnode.cum_log_prob + clamped_lp;
                if (cum_lp < min_log_p) {
                    continue;
                }
                pq.push({ parent_idx, next_depth, c.token, clamped_lp, cum_lp });
                ++pushed;
            }
        };

        enqueue_children(0);

        while (static_cast<int32_t>(nodes.size()) < max_rows && !pq.empty()) {
            const frontier_item best = pq.top();
            pq.pop();

            if (best.cum_log_prob < min_log_p) {
                break;
            }

            // Defensive duplicate-sibling guard.
            bool dup_sibling = false;
            for (int32_t ch : nodes[static_cast<size_t>(best.parent)].children) {
                if (nodes[static_cast<size_t>(ch)].token == best.token) {
                    dup_sibling = true;
                    break;
                }
            }
            if (dup_sibling) {
                continue;
            }

            const int32_t new_idx = static_cast<int32_t>(nodes.size());
            common_speculative_ddtree_node node{};
            node.token        = best.token;
            node.parent       = best.parent;
            node.depth        = best.depth;
            node.log_prob     = best.log_prob;
            node.cum_log_prob = best.cum_log_prob;
            nodes.push_back(std::move(node));
            nodes[static_cast<size_t>(best.parent)].children.push_back(new_idx);

            if (static_cast<int32_t>(nodes.size()) < max_rows && best.depth < max_depth) {
                enqueue_children(new_idx);
            }
        }

        // Canonicalize node numbering via canonical DFS pre-order so that:
        //   1. All isomorphic tree shapes map to ONE unique parent[] array (collapsing hundreds
        //      of PQ orderings for m=6 into at most 20 canonical topologies, keeping >90% graph
        //      cache hit rate in llama_context's 12-slot graph_cache).
        //   2. Every downward edge along a branch satisfies parent[t] == t - 1, achieving the
        //      mathematically minimal number of GDN state reloads (exactly n_leaves() - 1).
        //   3. The heaviest / highest-probability spine occupies contiguous rows [0, 1, ...],
        //      minimizing kv_moves during seq_commit_tree().
        canonicalize_topology();
    }

    // Relabel nodes[0..m-1] into canonical DFS pre-order using an exact collision-free
    // balanced-parentheses subtree encoding (2*size <= 32 bits for m <= 16). Preserves
    // root == 0, topological order (0 <= parent[i] < i), and exact tree semantics.
    void canonicalize_topology() {
        const size_t m = nodes.size();
        if (m <= 1) {
            leaf_nodes.clear();
            if (m == 1) {
                leaf_nodes.push_back(0);
            }
            return;
        }

        std::vector<uint32_t> sub_size(m, 1);
        std::vector<uint32_t> sub_code(m, 0);

        // Bottom-up pass (valid because existing nodes are topologically ordered: parent < child).
        for (size_t idx = m; idx-- > 0; ) {
            auto & chs = nodes[idx].children;
            if (chs.empty()) {
                sub_size[idx] = 1;
                sub_code[idx] = 0b10u; // exact 2-bit leaf encoding
                continue;
            }
            std::sort(chs.begin(), chs.end(), [&](int32_t a, int32_t b) {
                const size_t ua = static_cast<size_t>(a);
                const size_t ub = static_cast<size_t>(b);
                if (sub_size[ua] != sub_size[ub]) {
                    return sub_size[ua] > sub_size[ub];
                }
                if (sub_code[ua] != sub_code[ub]) {
                    return sub_code[ua] > sub_code[ub];
                }
                if (nodes[ua].log_prob != nodes[ub].log_prob) {
                    return nodes[ua].log_prob > nodes[ub].log_prob;
                }
                return nodes[ua].token < nodes[ub].token;
            });

            uint32_t total_sz = 1;
            uint32_t code = 1u; // leading '(' bit
            for (int32_t c : chs) {
                const size_t uc = static_cast<size_t>(c);
                total_sz += sub_size[uc];
                const uint32_t bits = 2u * sub_size[uc];
                if (bits < 32u) {
                    code = (code << bits) | sub_code[uc];
                }
            }
            code = (code << 1u); // trailing ')' bit
            sub_size[idx] = total_sz;
            sub_code[idx] = code;
        }

        // DFS pre-order relabeling starting from root (node 0).
        std::vector<common_speculative_ddtree_node> reordered;
        reordered.reserve(m);
        std::vector<int32_t> old_to_new(m, -1);

        std::function<void(int32_t, int32_t)> dfs = [&](int32_t old_u, int32_t new_parent) {
            const int32_t new_u = static_cast<int32_t>(reordered.size());
            old_to_new[static_cast<size_t>(old_u)] = new_u;
            reordered.push_back(nodes[static_cast<size_t>(old_u)]);
            reordered.back().parent = new_parent;
            reordered.back().children.clear();
            if (new_parent >= 0) {
                reordered[static_cast<size_t>(new_parent)].children.push_back(new_u);
            }
            for (int32_t old_c : nodes[static_cast<size_t>(old_u)].children) {
                dfs(old_c, new_u);
            }
        };
        dfs(0, -1);

        nodes = std::move(reordered);

        // Populate leaf_nodes immediately so n_leaves() is always accurate right after expansion
        // (enabling the zero-overhead n_leaves() == 1 pure-chain fast path without build_leaf_seq_map()).
        leaf_nodes.clear();
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (nodes[i].children.empty()) {
                leaf_nodes.push_back(static_cast<int32_t>(i));
            }
        }
    }

    // Extract the highest-probability linear chain starting from root (excluding root node 0).
    // When n_leaves() == 1 (pure chain), returns all draft tokens nodes[1..size-1] in exact order.
    std::vector<llama_token> extract_primary_chain() const {
        std::vector<llama_token> chain;
        if (nodes.size() <= 1) {
            return chain;
        }
        chain.reserve(nodes.size() - 1);
        int32_t cur = 0;
        while (!nodes[static_cast<size_t>(cur)].children.empty()) {
            const auto & chs = nodes[static_cast<size_t>(cur)].children;
            int32_t best_ch = chs[0];
            float best_lp = nodes[static_cast<size_t>(best_ch)].log_prob;
            for (size_t j = 1; j < chs.size(); ++j) {
                const int32_t ch = chs[j];
                if (nodes[static_cast<size_t>(ch)].log_prob > best_lp) {
                    best_lp = nodes[static_cast<size_t>(ch)].log_prob;
                    best_ch = ch;
                }
            }
            chain.push_back(nodes[static_cast<size_t>(best_ch)].token);
            cur = best_ch;
        }
        return chain;
    }

    // Convenience wrapper for independent per-depth block distributions (depth 1..D).
    void expand_independent_cands(
            llama_token root_token,
            const common_speculative_ddtree_config & cfg,
            const std::vector<std::vector<common_speculative_ddtree_cand>> & step_cands) {
        expand_conditional(root_token, cfg,
            [&](int32_t child_depth, llama_token, int32_t, std::vector<common_speculative_ddtree_cand> & out) {
                const size_t idx = static_cast<size_t>(child_depth - 1);
                if (idx < step_cands.size()) {
                    out = step_cands[idx];
                }
            });
    }

    // Convenience wrapper for independent per-depth raw logit rows.
    void expand_independent_logits(
            llama_token root_token,
            const common_speculative_ddtree_config & cfg,
            const std::vector<const float *> & step_logits,
            int32_t n_vocab) {
        const float temp = cfg.effective_temp();
        const int32_t top_k = cfg.effective_top_k();
        std::vector<std::vector<common_speculative_ddtree_cand>> step_cands(step_logits.size());
        for (size_t d = 0; d < step_logits.size(); ++d) {
            common_speculative_ddtree_topk_log_probs(step_logits[d], n_vocab, temp, top_k, step_cands[d]);
        }
        expand_independent_cands(root_token, cfg, step_cands);
    }

    // Build explicit row-major m x m ancestor causal attention mask:
    //   mask[i * m + j] == 1  iff  node j is an ancestor of node i (including j == i).
    std::vector<uint8_t> build_ancestor_mask() const {
        const size_t m = nodes.size();
        std::vector<uint8_t> mask(m * m, 0);
        for (size_t i = 0; i < m; ++i) {
            int32_t cur = static_cast<int32_t>(i);
            while (cur >= 0) {
                mask[i * m + static_cast<size_t>(cur)] = 1;
                cur = nodes[static_cast<size_t>(cur)].parent;
            }
        }
        return mask;
    }

    // Assign leaf seq_ids and populate each node's subtree seq_ids list.
    // If `seq_pool` is non-empty, leaf l gets `seq_pool[l]` (must have seq_pool[0] == base_seq_id
    // and size >= n_leaves); otherwise leaf l gets `base_seq_id + l`.
    bool build_leaf_seq_map(
            llama_seq_id base_seq_id = 0,
            const std::vector<llama_seq_id> & seq_pool = {}) {
        leaf_nodes.clear();
        used_seqs.clear();
        if (nodes.empty()) {
            return false;
        }

        for (size_t i = 0; i < nodes.size(); ++i) {
            nodes[i].seq_ids.clear();
            if (nodes[i].children.empty()) {
                leaf_nodes.push_back(static_cast<int32_t>(i));
            }
        }

        if (!seq_pool.empty() && seq_pool.size() < leaf_nodes.size()) {
            return false;
        }

        used_seqs.reserve(leaf_nodes.size());
        for (size_t l = 0; l < leaf_nodes.size(); ++l) {
            const llama_seq_id sid = seq_pool.empty()
                ? static_cast<llama_seq_id>(base_seq_id + static_cast<llama_seq_id>(l))
                : seq_pool[l];
            used_seqs.push_back(sid);

            // Propagate leaf seq_id up to the root so every ancestor carries the union of its
            // subtree leaves -> guarantees seq_set[child] subseteq seq_set[parent].
            int32_t cur = leaf_nodes[l];
            while (cur >= 0) {
                nodes[static_cast<size_t>(cur)].seq_ids.push_back(sid);
                cur = nodes[static_cast<size_t>(cur)].parent;
            }
        }

        for (auto & node : nodes) {
            std::sort(node.seq_ids.begin(), node.seq_ids.end());
            node.first_leaf_seq = node.seq_ids.empty() ? base_seq_id : node.seq_ids[0];
        }
        return true;
    }

    // Stage-2 single-sequence tree verification gate (supports both pure-Attention and
    // Hybrid GDN/Conv1D/PLE/QSA architectures with n_seq_max >= 1 and m <= 8):
    //   - Hybrid / recurrent models require n_rs_seq >= max(1, max_rows - 1) so per-node
    //     snapshot planes 0..m-1 fit in the recurrent snapshot ring.
    static bool can_use_single_seq_tree(
            const llama_model *   model,
            const llama_context * ctx,
            int32_t               max_rows = 6) {
        if (model == nullptr || ctx == nullptr) {
            return false;
        }
        if (!llama_model_supports_tree_verify(model)) {
            return false;
        }
        const int32_t clamped_rows = std::clamp<int32_t>(max_rows, 1, 8);
        if (max_rows > 8 || llama_n_seq_max(ctx) < 1) {
            return false;
        }
        if (llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) {
            if (llama_memory_is_deferred_gdn_commit(ctx)) {
                return false;
            }
            const uint32_t needed_rs = static_cast<uint32_t>(std::max<int32_t>(1, clamped_rows - 1));
            return llama_n_rs_seq(ctx) >= needed_rs;
        }
        return true;
    }

    // Architectural safety gate for Stage-1 unified-KV multi-seq tree verification:
    //   - Requires pure attention / non-recurrent, non-hybrid model.
    //   - Requires context n_seq_max >= required leaf sequences (<= max_rows - 1, min 1).
    static bool can_use_unified_kv_tree(
            const llama_model *   model,
            const llama_context * ctx,
            int32_t               max_rows = 6) {
        if (model == nullptr || ctx == nullptr) {
            return false;
        }
        if (llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) {
            return false;
        }
        const int32_t clamped_rows = std::clamp<int32_t>(max_rows, 1, COMMON_SPEC_DDTREE_MAX_ROWS_CAP);
        const uint32_t needed_seqs = static_cast<uint32_t>(std::max<int32_t>(1, clamped_rows - 1));
        return llama_n_seq_max(ctx) >= needed_seqs;
    }

    // Stage-2 single-sequence verify batch builder (works for both pure-Attention and Hybrid GDN).
    bool fill_verify_batch_single_seq(
            llama_batch & batch,
            llama_pos     anchor_pos,
            llama_seq_id  seq_id = 0) const {
        if (nodes.empty() || nodes.size() > 8 || batch.token == nullptr || batch.pos == nullptr ||
            batch.n_seq_id == nullptr || batch.seq_id == nullptr || batch.logits == nullptr) {
            return false;
        }
        batch.n_tokens = 0;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto & node = nodes[i];
            const int32_t idx = batch.n_tokens;
            batch.token[idx]     = node.token;
            batch.pos[idx]       = anchor_pos + node.depth;
            batch.n_seq_id[idx]  = 1;
            batch.seq_id[idx][0] = seq_id;
            batch.logits[idx]    = 1;
            ++batch.n_tokens;
        }
        return true;
    }

    // Arm the next llama_decode() on ctx with this tree's parent topology.
    bool arm_tree_verify(llama_context * ctx) const {
        if (ctx == nullptr || nodes.empty() || nodes.size() > 8) {
            return false;
        }
        int8_t parents[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
        for (size_t i = 0; i < nodes.size(); ++i) {
            parents[i] = static_cast<int8_t>(nodes[i].parent);
        }
        return llama_set_tree_verify(ctx, parents, static_cast<int32_t>(nodes.size()));
    }

    // Commit winning path in single-sequence mode (both KV/QSA and Recurrent GDN/Conv1D/PLE).
    bool commit_tree_single_seq(
            llama_memory_t mem,
            llama_seq_id   seq_id,
            llama_pos      anchor_pos,
            const common_speculative_ddtree_verify_result & res) const {
        if (mem == nullptr || res.path_nodes.empty()) {
            return false;
        }
        return llama_memory_seq_commit_tree(
            mem, seq_id, anchor_pos, res.path_nodes.data(), static_cast<int32_t>(res.path_nodes.size()));
    }

    // Prepare unified KV cache before decoding the tree batch:
    // copies prefix cell metadata from base_seq_id to every scratch leaf seq_id (zero KV data copy
    // when kv_unified=true).
    void prepare_kv_unified(llama_memory_t mem, llama_seq_id base_seq_id = 0) const {
        if (mem == nullptr) {
            return;
        }
        for (llama_seq_id sid : used_seqs) {
            if (sid == base_seq_id) {
                continue;
            }
            llama_memory_seq_rm(mem, sid, -1, -1);
            llama_memory_seq_cp(mem, base_seq_id, sid, -1, -1);
        }
    }

    // Fill a llama_batch with all m tree nodes for single-pass llama_decode() verification.
    // Caller must have called build_leaf_seq_map() and allocated batch with capacity >= size()
    // and n_seq_max >= n_leaves().
    bool fill_verify_batch(llama_batch & batch, llama_pos anchor_pos) const {
        if (nodes.empty() || batch.token == nullptr || batch.pos == nullptr ||
            batch.n_seq_id == nullptr || batch.seq_id == nullptr || batch.logits == nullptr) {
            return false;
        }
        batch.n_tokens = 0;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto & node = nodes[i];
            if (node.seq_ids.empty()) {
                return false;
            }
            const int32_t idx = batch.n_tokens;
            batch.token[idx]    = node.token;
            batch.pos[idx]      = anchor_pos + node.depth;
            batch.n_seq_id[idx] = static_cast<int32_t>(node.seq_ids.size());
            for (size_t s = 0; s < node.seq_ids.size(); ++s) {
                batch.seq_id[idx][s] = node.seq_ids[s];
            }
            batch.logits[idx] = 1;
            ++batch.n_tokens;
        }
        return true;
    }

    // Extract winning root -> win_node path, accepted draft tokens, and in-place-safe KV moves.
    common_speculative_ddtree_verify_result build_verify_result(
            int32_t     win_node,
            llama_token bonus_token) const {
        common_speculative_ddtree_verify_result res{};
        if (nodes.empty() || win_node < 0 || win_node >= static_cast<int32_t>(nodes.size())) {
            res.bonus_token = bonus_token;
            return res;
        }

        res.win_node     = win_node;
        res.bonus_token  = bonus_token;
        res.win_leaf_seq = nodes[static_cast<size_t>(win_node)].first_leaf_seq;

        std::vector<int32_t> rev_path;
        int32_t cur = win_node;
        while (cur >= 0) {
            rev_path.push_back(cur);
            cur = nodes[static_cast<size_t>(cur)].parent;
        }
        res.path_nodes.assign(rev_path.rbegin(), rev_path.rend());
        res.n_accepted = static_cast<int32_t>(res.path_nodes.size()) - 1;

        res.accepted_tokens.reserve(static_cast<size_t>(std::max<int32_t>(0, res.n_accepted)));
        for (size_t k = 1; k < res.path_nodes.size(); ++k) {
            res.accepted_tokens.push_back(nodes[static_cast<size_t>(res.path_nodes[k])].token);
        }

        // Build contiguous compaction moves: move tree row v_k -> anchor + k (only when v_k != k).
        // Because nodes are topologically ordered (v_0 = 0 < v_1 < ... < v_d), v_k >= k always holds.
        for (size_t k = 0; k < res.path_nodes.size(); ++k) {
            const int32_t src_node = res.path_nodes[k];
            const int32_t dst_off  = static_cast<int32_t>(k);
            if (src_node != dst_off) {
                res.kv_moves.push_back({ src_node, dst_off });
            }
        }
        return res;
    }

    // Exact lossless greedy (temp = 0) tree verification.
    // `get_logits(node_idx)` returns a float pointer of length `n_vocab` for tree row `node_idx`.
    template <typename LogitsFn>
    common_speculative_ddtree_verify_result verify_greedy(LogitsFn && get_logits, int32_t n_vocab) const {
        if (nodes.empty() || n_vocab <= 0) {
            return {};
        }

        int32_t cur = 0;
        llama_token target_tok = LLAMA_TOKEN_NULL;

        while (true) {
            const float * logits = get_logits(cur);
            if (logits == nullptr) {
                break;
            }
            int32_t best = 0;
            float best_val = logits[0];
            for (int32_t v = 1; v < n_vocab; ++v) {
                if (logits[v] > best_val) {
                    best_val = logits[v];
                    best = v;
                }
            }
            target_tok = static_cast<llama_token>(best);

            int32_t matched_child = -1;
            for (int32_t ch : nodes[static_cast<size_t>(cur)].children) {
                if (nodes[static_cast<size_t>(ch)].token == target_tok) {
                    matched_child = ch;
                    break;
                }
            }
            if (matched_child < 0) {
                break;
            }
            cur = matched_child;
        }

        return build_verify_result(cur, target_tok);
    }

    // Exact lossless tree verification driven by an arbitrary target sampler callback
    // `sample_fn(node_idx) -> llama_token` (e.g. common_sampler_sample + common_sampler_accept).
    // Because the Best-First draft tree is deterministic given the prefix (independent of the
    // target verify RNG), drawing once per visited node from the target sampler preserves the
    // EXACT seed-for-seed token trajectory (including temp/top-k/top-p/min-p/penalties/grammar)
    // while achieving maximal acceptance rate sum_{c in children(u)} P(c).
    template <typename SampleFn>
    common_speculative_ddtree_verify_result verify_sampler(SampleFn && sample_fn) const {
        if (nodes.empty()) {
            return {};
        }

        int32_t cur = 0;
        llama_token target_tok = LLAMA_TOKEN_NULL;

        while (true) {
            target_tok = sample_fn(cur);
            if (target_tok == LLAMA_TOKEN_NULL) {
                break;
            }
            int32_t matched_child = -1;
            for (int32_t ch : nodes[static_cast<size_t>(cur)].children) {
                if (nodes[static_cast<size_t>(ch)].token == target_tok) {
                    matched_child = ch;
                    break;
                }
            }
            if (matched_child < 0) {
                break;
            }
            cur = matched_child;
        }

        return build_verify_result(cur, target_tok);
    }

    // Exact lossless stochastic tree verification for deterministic draft trees (Best-First DDTree).
    //
    // Theorem: Because the candidate child set C(u) = {x_1, ..., x_r} (all distinct) is
    // deterministically determined by the prefix + draft model (independent of the verify RNG),
    // accepting child x_k with exact probability p(x_k) and, on rejection (prob 1 - sum_{k} p(x_k)),
    // sampling the bonus token from p_rem(x) = p(x) * 1[x not in C] / (1 - sum_{k} p(x_k)) yields
    // the EXACT target distribution p(x) with zero bias AND maximizes acceptance rate = sum_{k} p(x_k).
    //
    // `get_probs(node_idx, std::vector<double> & probs_out)` fills a normalized probability vector
    // of length n_vocab for node_idx.
    // `uniform_01()` returns an independent Uniform[0, 1) sample.
    template <typename ProbsFn, typename UniformFn>
    common_speculative_ddtree_verify_result verify_sample(
            ProbsFn &&   get_probs,
            UniformFn && uniform_01) const {
        if (nodes.empty()) {
            return {};
        }

        int32_t cur = 0;
        llama_token bonus_tok = LLAMA_TOKEN_NULL;
        std::vector<double> probs;

        while (true) {
            probs.clear();
            get_probs(cur, probs);
            if (probs.empty()) {
                break;
            }
            const int32_t n_vocab = static_cast<int32_t>(probs.size());
            const auto & children = nodes[static_cast<size_t>(cur)].children;

            double sum_acc = 0.0;
            for (int32_t ch : children) {
                const llama_token tok = nodes[static_cast<size_t>(ch)].token;
                if (tok >= 0 && tok < n_vocab && probs[static_cast<size_t>(tok)] > 0.0) {
                    sum_acc += probs[static_cast<size_t>(tok)];
                }
            }
            if (sum_acc > 1.0) {
                sum_acc = 1.0;
            }

            const double u = std::clamp(static_cast<double>(uniform_01()), 0.0, std::nextafter(1.0, 0.0));
            if (!children.empty() && u < sum_acc) {
                double cdf = 0.0;
                int32_t picked = -1;
                int32_t last_pos_child = -1;
                for (int32_t ch : children) {
                    const llama_token tok = nodes[static_cast<size_t>(ch)].token;
                    const double p = (tok >= 0 && tok < n_vocab && probs[static_cast<size_t>(tok)] > 0.0)
                        ? probs[static_cast<size_t>(tok)] : 0.0;
                    if (p > 0.0) {
                        last_pos_child = ch;
                        cdf += p;
                        if (u < cdf) {
                            picked = ch;
                            break;
                        }
                    }
                }
                if (picked < 0) {
                    picked = last_pos_child;
                }
                if (picked >= 0) {
                    cur = picked;
                    continue;
                }
            }

            // Rejected all children (or cur is a leaf): sample bonus token from complement distribution.
            double rem_mass = 0.0;
            auto is_child_tok = [&](int32_t tok) -> bool {
                for (int32_t ch : children) {
                    if (nodes[static_cast<size_t>(ch)].token == tok) {
                        return true;
                    }
                }
                return false;
            };
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (!is_child_tok(v) && probs[static_cast<size_t>(v)] > 0.0) {
                    rem_mass += probs[static_cast<size_t>(v)];
                }
            }

            if (rem_mass > 1e-12) {
                const double u_rem = std::clamp(static_cast<double>(uniform_01()), 0.0, std::nextafter(1.0, 0.0));
                const double target = u_rem * rem_mass;
                double cdf = 0.0;
                llama_token last_valid = 0;
                bonus_tok = LLAMA_TOKEN_NULL;
                for (int32_t v = 0; v < n_vocab; ++v) {
                    if (is_child_tok(v)) {
                        continue;
                    }
                    const double p = probs[static_cast<size_t>(v)];
                    if (p > 0.0) {
                        last_valid = static_cast<llama_token>(v);
                        cdf += p;
                        if (target < cdf) {
                            bonus_tok = static_cast<llama_token>(v);
                            break;
                        }
                    }
                }
                if (bonus_tok == LLAMA_TOKEN_NULL) {
                    bonus_tok = last_valid;
                }
            } else {
                // Degenerate case: children covered 100% of probability mass; pick argmax fallback.
                int32_t best = 0;
                for (int32_t v = 1; v < n_vocab; ++v) {
                    if (probs[static_cast<size_t>(v)] > probs[static_cast<size_t>(best)]) {
                        best = v;
                    }
                }
                bonus_tok = static_cast<llama_token>(best);
            }
            break;
        }

        return build_verify_result(cur, bonus_tok);
    }

    // Slot-scoped unified-KV commit after tree verification:
    //   - Retains prefix [0 .. anchor_pos - 1] and winning tree path [anchor_pos .. anchor_pos + n_accepted]
    //     on `base_seq_id`.
    //   - Discards all rejected branches, trailing descendants, and scratch leaf seq_ids.
    //   - Leaves any unrelated active client slots (seq_ids outside `used_seqs`) untouched.
    void commit_kv_unified(
            llama_memory_t mem,
            llama_seq_id   base_seq_id,
            llama_pos      anchor_pos,
            const common_speculative_ddtree_verify_result & res) const {
        if (mem == nullptr || nodes.empty()) {
            return;
        }

        const llama_pos keep_end = anchor_pos + res.n_accepted + 1;
        const llama_seq_id s_win = res.win_leaf_seq;

        if (s_win == base_seq_id) {
            for (llama_seq_id sid : used_seqs) {
                if (sid != base_seq_id) {
                    llama_memory_seq_rm(mem, sid, -1, -1);
                }
            }
            llama_memory_seq_rm(mem, base_seq_id, keep_end, -1);
        } else {
            // Drop rejected base_seq_id tree branch while keeping prefix [0 .. anchor_pos - 1].
            llama_memory_seq_rm(mem, base_seq_id, anchor_pos, -1);
            // Copy exact winning path [anchor_pos, anchor_pos + n_accepted + 1) onto base_seq_id.
            llama_memory_seq_cp(mem, s_win, base_seq_id, anchor_pos, keep_end);
            // Release all scratch leaf sequences (freeing rejected branches and descendants).
            for (llama_seq_id sid : used_seqs) {
                if (sid != base_seq_id) {
                    llama_memory_seq_rm(mem, sid, -1, -1);
                }
            }
        }
    }
};
