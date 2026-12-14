# Conditional Dynamic DDTree Speculative Decoding & GDN Tree-Parent Blueprint

## 1. Overview

Conditional Dynamic DDTree replaces static speculative trees and fixed-width draft chains with a **Best-First max-heap tree expansion** that maximizes expected accepted length under a fixed target verification row budget `m <= 8` (`WINDOW_MAX_ROWS=6` or `8`, i.e., `1` anchor root + `m - 1` draft slots):

$$\mathcal{T}^* = \arg\max_{|\mathcal{T}| \le m} \sum_{v \in \mathcal{T} \setminus \{0\}} \prod_{u \in \text{anc}(v)} \hat{p}(u), \qquad \hat{p}(u) = \operatorname{softmax}(z_u / T)$$

Key properties:
- **Zero extra draft trunk forwards**: Conditional draft heads (e.g., DSpark Markov head or DFlash2 Selector head) run a single parallel block trunk forward and score conditional child candidates $P(x_d \mid x_{d-1})$ on host CPU in `< 50 us`.
- **Entropy-adaptive geometry**: On low-entropy code/math stretches the tree collapses into a deep chain; on high-entropy free-form QA stretches it automatically allocates width at uncertain steps (avoiding the `-1.4%` to `-12.1%` regressions observed with static trees).
- **Mathematically lossless**:
  - Greedy (`T = 0`): accepts the unique path matching target `argmax` at each depth and emits the target `argmax` bonus token at the terminal accepted node (100% token-for-token identical to autoregressive target decode).
  - Stochastic sampling (`T > 0`): because the Best-First tree child set $C(u)$ is a deterministic function of the prefix and draft weights (independent of verification RNG), accepting child $x_k \in C(u)$ with exact probability $p(x_k)$ and sampling rejected bonus tokens from $p_{\text{rem}}(x) \propto p(x)\mathbf{1}[x \notin C(u)]$ preserves the exact target distribution with zero total-variation bias.

---

## 2. Stage-1 Implementation (Merged in This PR — Full-Attention / Unified-KV Models)

Stage 1 (`common/speculative-ddtree.h`, `common/speculative.{h,cpp}`, `common/arg.cpp`, `tests/test-spec-ddtree.cpp`) is **default OFF** (`LLAMA_SPEC_DDTREE=1` or `--spec-ddtree`) with zero impact on existing chain verification:

1. **Best-First Conditional Heap Expansion (`common_speculative_ddtree`)**:
   - Topological node table (`0 <= parent[i] < i`, `depth[i] = depth[parent[i]] + 1`).
   - Explicit `m x m` ancestor causal attention mask (`build_ancestor_mask()`).
   - Nested leaf-subtree `seq_id` assignment (`build_leaf_seq_map()`) compatible with `llama_batch_allocr::init` and `llama_kv_cache::set_input_kq_mask` (`kv_unified=true`, `n_stream=1`, zero extra KV tensor RAM).
   - In-place-safe contiguous KV compaction map (`kv_moves` with `src_node >= dst_offset`).
   - Slot-scoped unified-KV commit (`commit_kv_unified()`) that retains `[0 .. anchor + n_accepted]` on `base_seq_id`, frees all rejected branches and trailing descendants, and leaves unrelated concurrent client slots untouched.
2. **Strict Hybrid/Recurrent Safety Gate (`can_use_unified_kv_tree`)**:
   - Explicitly checks `!llama_model_is_recurrent(model) && !llama_model_is_hybrid(model)` and `llama_n_seq_max(ctx) >= max(1, max_rows - 1)`.
   - Hybrid GDN architectures (Qwen3.5 / Qwen4Exp) safely fall back to lossless chain verification until Stage 2 lands.

---

## 3. Stage-2 Blueprint: Hybrid GDN + Conv1D + PLE Tree-Parent Wiring

Hybrid architectures (30 GDN linear-attention layers + 10 Full-Attention / QSA layers) cannot reuse Stage-1 multi-`seq_id` leaf branching because:
- `llama_memory_hybrid::init_batch` (`src/llama-memory-hybrid.cpp`) uses `balloc.split_seq()` when `n_rs_seq > 0`, which would split branching `seq_id` sets into multiple ubatches and multiply MoE weight reads.
- `llama_memory_recurrent` stores 30 layers of FP32/FP16 SSM states per sequence; replicating `n_seq_max` to `8` would multiply recurrent state RAM by `8x`.

Instead, Stage 2 executes **single-sequence (`n_seq_max = 1`) tree verification** by carrying a compact `int8_t tree_parent[8]` vector (`parent[0] = -1`, `0 <= parent[t] < t`) on the verify `llama_ubatch`:

### Component A: `GGML_OP_GATED_DELTA_NET` & Hexagon HTP DSP ABI (`htp_gdn_kernel_params`)
- **Zero RPC ABI breakage**: `sizeof(struct htp_gdn_kernel_params)` in `ggml/src/ggml-hexagon/htp/gated-delta-net-ops.h` is currently **116 bytes** against the `128`-byte `static_assert` limit, leaving **12 bytes free**.
  - Add `int8_t tree_parent[8]` (8 bytes) and `HTP_GDN_FLAG_TREE_VERIFY = (1U << 3)`.
  - Pass `parent[0..7]` via `op->op_params[1..2]` (packed `8 x int8_t` in 2 `int32_t` words) so both CPU (`ggml-cpu`) and HTP (`htp-kparams.cpp`) read the identical tree topology.
- **HVX Decode Kernel (`gated-delta-net-ops.c`)**:
  - For `n_tokens <= 8` with `HTP_GDN_FLAG_TREE_VERIFY`:
    - Maintain a per-HVX-thread VTCM node-state bank for active branching ancestors (at most `m - 2 <= 6` internal nodes; at FP16 `128 * 128 * 2 = 32 KiB` per node, `6 * 32 KiB = 192 KiB` per HVX thread = `768 KiB` total for 4 HVX threads, comfortably within the 8 MiB VTCM budget).
    - At step `t`: if `tree_parent[t] != t - 1`, reload `s_work_curr` from `vtcm_node_bank[tree_parent[t]]` (in-place F16->F32 upcast via existing `gdn_convert_f16_to_f32_inplace_a`); if `tree_parent[t] == t - 1`, continue directly in-place with zero extra copy.
    - After `gdn_step_*`, write node `t`'s state to rollback snapshot slot `t` (indexed by node id rather than linear `n_tokens - 1 - t`), and if node `t` has `>= 1` non-consecutive child in `tree_parent[t+1..m-1]`, save FP16 copy into `vtcm_node_bank[t]`.
- **Recurrent Memory Commit (`src/llama-memory-recurrent.{h,cpp}`)**:
  - Add `seq_select_snapshot(llama_seq_id seq_id, uint32_t node_idx)` (generalizing linear `rollback = n_tokens - 1 - n_acc` to arbitrary tree node index `win_node`, copying/selecting snapshot plane `win_node` as the new live slot 0).

### Component B: 30-Layer Depthwise Conv1D (`delta-net-base.cpp`, `qwen4exp.cpp`)
- In `build_conv_state()` and `build_conv_state_at()`, linear `ggml_ssm_conv` assumes node `t`'s 4-tap window is `[t-3, t-2, t-1, t]`.
- For tree verification (`m <= 8`, `conv_kernel_size = 4`, `state_cols = 3`):
  - Precompute on host a tiny `I32 [4, m]` index tensor `conv_tree_idx` mapping each node `t` to `[anc3(t), anc2(t), anc1(t), t]` in `conv_input` (indices `0..2` address the pre-anchor `conv_state`, indices `3..3+m-1` address tree nodes `0..m-1`).
  - Gather the exact `[4, channels, m]` window before depthwise conv dot product (negligible cost for `m <= 8`), and store each node `t`'s 3-column tail `[anc2(t), anc1(t), t]` into snapshot plane `t` so `seq_select_snapshot(seq_id, win_node)` restores the exact Conv1D state alongside the GDN state.

### Component C: Qwen4Exp PLE N-Gram Embeddings (`src/models/qwen4exp.cpp`)
- `llm_graph_input_ple::set_input()` currently walks linear positions via `mctx->get_prev_tokens()` and asserts `n_seq_id[i] == 1`.
- With single-sequence `tree_parent[m]`, `n_seq_id[i] == 1` stays satisfied; for each tree node `i`, walk `p = tree_parent[p]` for `s = 1..n_gram-1` inside the tree batch and fall back to the pre-anchor `mctx->get_prev_tokens()` prefix once `p < 0` (~15 lines of host C++).

### Component D: Single-Sequence Attention / QSA Ancestor Mask (`src/llama-kv-cache.cpp`)
- In `llama_kv_cache::set_input_kq_mask_impl()`, when `ubatch` carries an explicit `m x m` ancestor bitmask (`m <= 8`), apply `ancestor_mask[i * m + k]` between in-batch cells `(i, k)` instead of the `p0 <= p1` tie-break, and apply `res.kv_moves` (`src_node >= dst_offset`) to compact the winning path into contiguous `[anchor .. anchor + n_accepted]` cells (with QSA `mem_idx` mirroring the exact same compaction).
