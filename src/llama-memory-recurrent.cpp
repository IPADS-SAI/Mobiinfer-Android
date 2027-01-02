#include "llama-memory-recurrent.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-kv-config.h"
#include "llama-batch.h"
#include "llama-model.h"
#include "q4-rs-dump.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

static bool llama_gdn_deferred_commit_requested(
        const llama_kv_runtime_config & kv_cfg,
        const llama_model & model,
                ggml_type   type_s,
                 uint32_t   mem_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq) {
    if (!kv_cfg.gdn_deferred_commit) {
        return false;
    }
    if (type_s != GGML_TYPE_F32 || mem_size != 1 || n_seq_max != 1 || n_rs_seq == 0 || q4rsdump::enabled()) {
        return false;
    }
    if (model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }
    const auto & hp = model.hparams;
    if (hp.ssm_d_state == 0 || hp.ssm_n_group == 0 || hp.ssm_dt_rank == 0) {
        return false;
    }
    return hp.n_embd_s() == (uint64_t) hp.ssm_d_state * hp.ssm_d_state * hp.ssm_dt_rank;
}

static bool llama_gdn_fp16_snap_requested(
        const llama_kv_runtime_config & kv_cfg,
        const llama_model & model,
                ggml_type   type_s,
                 uint32_t   mem_size,
                 uint32_t   n_rs_seq,
                     bool   offload) {
    if (!offload || type_s != GGML_TYPE_F32 || n_rs_seq == 0 || mem_size != 1) {
        return false;
    }
    if (!kv_cfg.q4_gdn_fp16_snap ||
        !kv_cfg.q4_gdn_direct_slot ||
        !kv_cfg.htp_opfusion_gdn_cpy ||
        !kv_cfg.htp_gdn_select ||
        kv_cfg.htp_opfilter_excludes_gdn() ||
        q4rsdump::enabled()) {
        return false;
    }
    switch (model.arch) {
        case LLM_ARCH_QWEN4EXP: {
            // q4_fused_verify in delta-net-base.cpp requires n_seq_tokens <= 9 (i.e. K <= 9 -> n_rs_seq <= 8)
            // and LLAMA_Q4_FUSED_RS_VERIFY=2 so q4_side_snapshots can never run against 1-row s_l[i].
            return n_rs_seq <= 8 && kv_cfg.q4_fused_rs_verify == 2;
        }
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
            return true;
        default:
            return false;
    }
}


//
// llama_memory_recurrent
//

llama_memory_recurrent::llama_memory_recurrent(
        const llama_model & model,
                ggml_type   type_r,
                ggml_type   type_s,
                     bool   offload,
                 uint32_t   mem_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
    const layer_filter_cb & filter) : hparams(model.hparams), n_seq_max(n_seq_max) {
    const int32_t n_layer = hparams.n_layer;

    head = 0;
    size = mem_size;
    used = 0;

    this->n_rs_seq = n_rs_seq;
    // QWEN4EXP / QWEN35 / QWEN35MOE: prefill graphs (T > K) write only slot 0, so rollback
    // after a prefill must be refused instead of reading a stale snapshot.  Other
    // archs still write all K slots in every graph.
    this->strict_snapshots = n_rs_seq > 0 &&
        (model.arch == LLM_ARCH_QWEN4EXP || model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE);
    rs_idx.assign(n_seq_max, 0);

    cells.clear();
    cells.resize(mem_size);

    const llama_kv_runtime_config kv_cfg = llama_kv_runtime_config::from_env();
    this->a4_gdn_dbg_enabled  = kv_cfg.a4_gdn_dbg;
    this->deferred_gdn_commit = llama_gdn_deferred_commit_requested(kv_cfg, model, type_s, mem_size, n_seq_max, n_rs_seq);

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            const uint32_t tensors_per_layer =
                (hparams.ple_conv_state() > 0 ? 4u : 3u) + (deferred_gdn_commit ? 4u : 0u);
            ggml_init_params params = {
                // r, s, optional s_snap or deferred replay tapes (k, v, g, b) per layer, plus optional PLE conv row
                /*.mem_size   =*/ size_t(tensors_per_layer * n_layer * ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    r_l.resize(n_layer);
    s_l.resize(n_layer);
    s_snap_l.resize(n_layer);
    s_tape_k_l.resize(n_layer);
    s_tape_v_l.resize(n_layer);
    s_tape_g_l.resize(n_layer);
    s_tape_b_l.resize(n_layer);
    p_l.resize(n_layer);

    const bool fp16_snap_req = !deferred_gdn_commit && llama_gdn_fp16_snap_requested(kv_cfg, model, type_s, mem_size, n_rs_seq, offload);
    uint32_t n_fp16_snap_layers = 0;

    for (int i = 0; i < n_layer; i++) {
        if (filter && !filter(i)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: skipped\n", __func__, i);
            continue;
        }

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(i);
            buft = ggml_backend_dev_buffer_type(dev);

            // Diagnostic: raw recurrent state is never a tiled model weight.
            // The Hexagon HOST type uses the same DSP-accessible shared allocator
            // while avoiding speculative weight-layout allocation padding.
            if (model.arch == LLM_ARCH_QWEN4EXP &&
                    kv_cfg.q4_rs_host_buffer &&
                    std::strncmp(ggml_backend_dev_name(dev), "HTP", 3) == 0) {
                auto host_buft = ggml_backend_dev_host_buffer_type(dev);
                if (!host_buft || !ggml_backend_dev_supports_buft(dev, host_buft)) {
                    throw std::runtime_error("HTP recurrent host buffer unavailable");
                }
                buft = host_buft;
                LLAMA_LOG_INFO("%s: raw recurrent state layer %d uses %s\n",
                        __func__, i, ggml_backend_buft_name(buft));
            }

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s, layer %3d: dev = %s\n", __func__, i, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for rs cache");
        }

        // n_rows is a uint32 tensor dimension; guard the arithmetic before narrowing so a bad
        // n_rs_seq (e.g. an attacker/user supplied env override) cannot wrap into a tiny ring.
        const uint64_t n_rows64 = (uint64_t) mem_size * (1ull + (uint64_t) n_rs_seq);
        if (n_rows64 == 0 || n_rows64 > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("llama_memory_recurrent: invalid rs cache size (mem_size=" +
                    std::to_string(mem_size) + ", n_rs_seq=" + std::to_string(n_rs_seq) + ")");
        }
        const uint32_t n_rows = (uint32_t) n_rows64;
        ggml_tensor * r = ggml_new_tensor_2d(ctx, type_r, hparams.n_embd_r(), n_rows);
        ggml_format_name(r, "cache_r_l%d", i);
        r_l[i] = r;

        const bool layer_fp16_snap = fp16_snap_req && offload && std::strncmp(dev_name, "HTP", 3) == 0;
        if (deferred_gdn_commit) {
            // Single FP32 live row in s_l[i] plus tiny per-token (k, v, g, b) replay tapes;
            // eliminates all n_rs_seq rollback snapshot planes (e.g. -146 MiB ION on 30-layer GDN).
            const uint32_t max_tape_tokens = n_rs_seq + 1u;
            ggml_tensor * s = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd_s(), mem_size);
            ggml_tensor * tk = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hparams.ssm_d_state, hparams.ssm_n_group, max_tape_tokens, 1);
            ggml_tensor * tv = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hparams.ssm_d_state, hparams.ssm_dt_rank, max_tape_tokens, 1);
            ggml_tensor * tg = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,                   hparams.ssm_dt_rank, max_tape_tokens, 1);
            ggml_tensor * tb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,                   hparams.ssm_dt_rank, max_tape_tokens, 1);
            ggml_format_name(s,  "cache_s_l%d",        i);
            ggml_format_name(tk, "cache_s_tape_k_l%d", i);
            ggml_format_name(tv, "cache_s_tape_v_l%d", i);
            ggml_format_name(tg, "cache_s_tape_g_l%d", i);
            ggml_format_name(tb, "cache_s_tape_b_l%d", i);
            s_l[i]        = s;
            s_snap_l[i]   = nullptr;
            s_tape_k_l[i] = tk;
            s_tape_v_l[i] = tv;
            s_tape_g_l[i] = tg;
            s_tape_b_l[i] = tb;
        } else if (layer_fp16_snap) {
            // Slot 0 stays 100% FP32 in s_l[i]; rollback snapshot planes 1..n_rs_seq live in FP16 s_snap_l[i].
            const uint32_t n_snap_rows = (uint32_t) ((uint64_t) mem_size * n_rs_seq);
            ggml_tensor * s      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd_s(), mem_size);
            ggml_tensor * s_snap = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hparams.n_embd_s(), n_snap_rows);
            ggml_format_name(s, "cache_s_l%d", i);
            ggml_format_name(s_snap, "cache_s_snap_l%d", i);
            s_l[i]      = s;
            s_snap_l[i] = s_snap;
            n_fp16_snap_layers++;
        } else {
            ggml_tensor * s = ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(), n_rows);
            ggml_format_name(s, "cache_s_l%d", i);
            s_l[i]      = s;
            s_snap_l[i] = nullptr;
        }

        // the PLE history needs its own row: Meta must mirror it while the delta-net conv state next door stays split
        if (hparams.ple_conv_state() > 0 && hparams.is_ple(i)) {
            ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r, hparams.ple_conv_state(), n_rows);
            ggml_format_name(p, "cache_ple_r_l%d", i);
            p_l[i] = p;
        }
    }

    // allocate tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft);
        if (!buf) {
            throw std::runtime_error("failed to allocate buffer for rs cache");
        }
        ggml_backend_buffer_clear(buf, 0);
        LLAMA_LOG_INFO("%s: %10s RS buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
        ctxs_bufs.push_back({ buft, std::move(ctx), ggml_backend_buffer_ptr(buf) });
    }

    {
        const size_t memory_size_r = size_r_bytes();
        const size_t memory_size_s = size_s_bytes();
        const size_t memory_size_p = size_p_bytes();

        const char * s_type_str = deferred_gdn_commit
            ? "f32+deferred_tape"
            : (n_fp16_snap_layers > 0 ? "f32+f16_snap" : ggml_type_name(type_s));
        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u seqs %2u rs_seq), R (%s): %7.2f MiB, S (%s): %7.2f MiB, P (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_r + memory_size_s + memory_size_p) / (1024.0f * 1024.0f), mem_size, n_layer, n_seq_max, n_rs_seq,
                ggml_type_name(type_r), (float)memory_size_r / (1024.0f * 1024.0f),
                s_type_str, (float)memory_size_s / (1024.0f * 1024.0f),
                ggml_type_name(type_r), (float)memory_size_p / (1024.0f * 1024.0f));
    }
}

void llama_memory_recurrent::clear(bool data) {
    for (int32_t i = 0; i < (int32_t) size; ++i) {
        cells[i].pos = -1;
        cells[i].seq_id.clear();
        cells[i].src = -1;
        cells[i].tail = -1;
        cells[i].n_snapshots = 0;
        cells[i].tree_snapshots = false;
    }

    head = 0;
    used = 0;

    if (data) {
        for (auto & entry : ctxs_bufs) {
            if (entry.buf) {
                ggml_backend_buffer_clear(entry.buf.get(), 0);
            }
        }
    }

    std::fill(rs_idx.begin(), rs_idx.end(), 0);
    clear_pending_gdn_commit();
    ubatch_tx_discard();
    ++clear_gen;
}

bool llama_memory_recurrent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    uint32_t new_head = size;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    const bool rm_all = p0 == 0 && p1 == std::numeric_limits<llama_pos>::max();
    if (evicted) {
        if (!rm_all) {
            // Partial truncation while backing buffers are evicted cannot safely
            // discard or roll back the offloaded snapshot tail; force caller to
            // restore first or perform a full clear.
            return false;
        }
        if (seq_id >= (int64_t) size) {
            return false;
        }
        if (seq_id >= 0) {
            set_rs_idx(seq_id, 0);
        } else {
            std::fill(rs_idx.begin(), rs_idx.end(), 0);
        }
        clear_pending_gdn_commit();
        ++clear_gen;
    } else if (rm_all) {
        if (seq_id >= 0) {
            set_rs_idx(seq_id, 0);
        } else {
            std::fill(rs_idx.begin(), rs_idx.end(), 0);
            ++clear_gen;
        }
        clear_pending_gdn_commit();
    }

    // models like Mamba or RWKV can't have a state partially erased at the end
    // of the sequence because their state isn't preserved for previous tokens
    if (seq_id >= (int64_t) size) {
        // could be fatal
        return false;
    }
    if (0 <= seq_id) {
        int32_t & tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];

            // partial rollback via per-token snapshot index (bounded by n_rs_seq
            // and by the snapshots the last graph actually wrote)
            if (0 < p0 && p0 <= cell.pos && p1 > cell.pos) {
                if (cell.seq_id.size() > 1) {
                    // The tail cell is shared with other sequences (e.g. after seq_cp).
                    // Rolling it back would also truncate those sequences' position while
                    // only rs_idx[seq_id] moves, so they would disagree on the state plane.
                    // Refuse without mutating, like any other unsupported partial removal.
                    return false;
                }
                const bool no_recr_layers =
                    std::all_of(s_l.begin(), s_l.end(), [](const ggml_tensor * t) { return t == nullptr; }) &&
                    std::all_of(r_l.begin(), r_l.end(), [](const ggml_tensor * t) { return t == nullptr; });
                if (no_recr_layers && cell.seq_id.size() == 1) {
                    cell.pos = p0 - 1;
                    return true;
                }
                const llama_pos rollback = cell.pos - (p0 - 1);
                const bool bounded = rollback >= 1 && rollback <= (llama_pos) n_rs_seq;
                const bool valid   = !cell.tree_snapshots && bounded && (uint32_t) rollback < cell.n_snapshots;
                if (a4_gdn_dbg_enabled) {
                    LLAMA_LOG_INFO("%s: GDNROLL seq=%d rollback=%d n_rs_seq=%u n_snapshots=%u rs_idx_before=%u pos_before=%d pos_after=%d ok=%d\n",
                            __func__, (int) seq_id, (int) rollback, n_rs_seq,
                            cell.n_snapshots,
                            (seq_id >= 0 && (size_t) seq_id < rs_idx.size()) ? rs_idx[seq_id] : 0U,
                            (int) cell.pos, (int) (p0 - 1), valid ? 1 : 0);
                }
                if (valid) {
                    // s/r are allocated for every layer; p_l exists only for
                    // the PLE layer (llama-memory-recurrent.cpp:134).  Reading
                    // p_l[0] on a non-PLE layer used to print a bogus nan
                    // because that row is never allocated.
                    int32_t dump_il = -1;
                    ggml_tensor * dump_s = nullptr;
                    ggml_tensor * dump_r = nullptr;
                    int32_t p_il = -1;
                    ggml_tensor * dump_p = nullptr;
                    if (q4rsdump::enabled()) {
                        for (size_t i = 0; i < s_l.size(); ++i) {
                            if (s_l[i] != nullptr) {
                                dump_il = (int32_t) i;
                                dump_s  = s_l[i];
                                dump_r  = i < r_l.size() ? r_l[i] : nullptr;
                                break;
                            }
                        }
                        for (size_t i = 0; i < p_l.size(); ++i) {
                            if (p_l[i] != nullptr) {
                                p_il   = (int32_t) i;
                                dump_p = p_l[i];
                                break;
                            }
                        }
                        const float nan = std::numeric_limits<float>::quiet_NaN();
                        auto plane_off = [&](ggml_tensor * t) {
                            return ((size_t) rollback * size + (size_t) tail_id) * t->nb[1];
                        };
                        auto first_plane = [&](ggml_tensor * t, float fallback) {
                            if (t == nullptr) {
                                return fallback;
                            }
                            float v = fallback;
                            return q4rsdump::tensor_float_at(t, plane_off(t), v) ? v : fallback;
                        };
                        LLAMA_LOG_INFO("Qwen4 RS dump: seq_rm seq=%d rollback=%d plane=%d "
                                "rs_idx_before=%u rs_idx_after=%u n_snapshots=%u mem_size=%u il=%d "
                                "s_first=%.9g r_first=%.9g p_il=%d p_first=%.9g row=%zu\n",
                                (int) seq_id, (int) rollback, (int) rollback,
                                (seq_id >= 0 && (size_t) seq_id < rs_idx.size()) ? rs_idx[seq_id] : 0U,
                                (uint32_t) std::min<llama_pos>(rollback, (llama_pos) n_rs_seq),
                                cell.n_snapshots, size, (int) dump_il,
                                (double) first_plane(dump_s, nan),
                                (double) first_plane(dump_r, nan),
                                (int) p_il,
                                (double) first_plane(dump_p, nan),
                                (size_t) rollback * size + (size_t) tail_id);
                    }
                    if (deferred_gdn_commit && pending_gdn_commit) {
                        if ((uint32_t) rollback >= pending_gdn_total_tokens) {
                            return false;
                        }
                        pending_gdn_commit_tokens = pending_gdn_total_tokens - (uint32_t) rollback;
                    }
                    set_rs_idx(seq_id, (uint32_t) rollback);
                    if (q4rsdump::enabled() && rollback == 3) {
                        // Plane-3 lifetime probe: remember the row seq_rm just
                        // selected (64 bytes of s/r/p) and compare it again
                        // before/after the next graph compute.
                        auto remember = [&](const char * kind, ggml_tensor * t, int32_t il) {
                            if (t != nullptr) {
                                q4rsdump::remember_plane(kind, t,
                                        ((size_t) rollback * size + (size_t) tail_id) * t->nb[1],
                                        std::min<size_t>(64, t->nb[1]), il, (int32_t) rollback);
                            }
                        };
                        remember("s", dump_s, dump_il);
                        remember("r", dump_r, dump_il);
                        remember("p", dump_p, p_il);
                    }
                    cell.pos = p0 - 1;
                    // A second partial rm without a new graph must not re-base
                    // the rollback against the already truncated tail.
                    cell.n_snapshots = 0;
                    return true;
                }
                if (bounded) {
                    LLAMA_LOG_DEBUG("%s: refusing partial rollback of %d tokens: last graph produced only %u valid snapshot(s)\n",
                            __func__, (int) rollback, cell.n_snapshots);
                }
                return false;
            }
            // invalidate tails which will be cleared
            if (p0 <= cell.pos && cell.pos < p1) {
                tail_id = -1;
                // A sequence without a tail has no rollback plane to read; a stale index would
                // make the next fresh decode of this sequence start from an old snapshot plane.
                set_rs_idx(seq_id, 0);
            }
        }
    } else {
        // seq_id is negative, then the range should include everything or nothing
        if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
            //printf("[DEBUG] inside `llama_memory_recurrent::seq_rm`: `seq_id` is negative, so returning false\n");
            return false;
        }
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].pos >= p0 && cells[i].pos < p1) {
            if (seq_id < 0) {
                // Drop the tails that point at this cell; otherwise the next find_slot()
                // follows a tail into a cell that no longer holds the sequence and asserts.
                for (const llama_seq_id s : cells[i].seq_id) {
                    if (s >= 0 && (uint32_t) s < size && cells[s].tail == (int32_t) i) {
                        cells[s].tail = -1;
                    }
                }
                cells[i].seq_id.clear();
            } else if (cells[i].has_seq_id(seq_id)) {
                cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cells[i].pos >= 0) {
                    used--;
                }
                cells[i].pos = -1;
                cells[i].src = -1;
                cells[i].n_snapshots = 0;
                cells[i].tree_snapshots = false;
                clear_pending_gdn_commit();
                if (new_head == size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }

    return true;
}

bool llama_memory_recurrent::can_commit_tree(
        llama_seq_id seq_id,
        const int32_t * path_nodes,
        int32_t path_len) const {
    if (deferred_gdn_commit || evicted || path_nodes == nullptr || path_len <= 0 || seq_id < 0 || (uint32_t) seq_id >= size) {
        return false;
    }
    const int32_t win_node = path_nodes[path_len - 1];
    if (win_node < 0) {
        return false;
    }
    const int32_t tail_id = cells[seq_id].tail;
    if (tail_id < 0 || (uint32_t) tail_id >= size) {
        return false;
    }
    const auto & cell = cells[tail_id];
    const bool no_recr_layers =
        std::all_of(s_l.begin(), s_l.end(), [](const ggml_tensor * t) { return t == nullptr; }) &&
        std::all_of(r_l.begin(), r_l.end(), [](const ggml_tensor * t) { return t == nullptr; }) &&
        std::all_of(p_l.begin(), p_l.end(), [](const ggml_tensor * t) { return t == nullptr; });
    if (no_recr_layers && cell.seq_id.size() == 1) {
        return true;
    }
    if (cell.seq_id.size() != 1) {
        // selecting a snapshot of a shared tail would move the other sequences too
        return false;
    }
    const uint32_t node_idx = (uint32_t) win_node;
    return cell.tree_snapshots && node_idx < cell.n_snapshots && node_idx <= n_rs_seq;
}

bool llama_memory_recurrent::seq_select_snapshot(llama_seq_id seq_id, uint32_t node_idx, llama_pos new_pos) {
    if (deferred_gdn_commit || evicted || seq_id < 0 || (uint32_t) seq_id >= size) {
        return false;
    }
    const int32_t tail_id = cells[seq_id].tail;
    if (tail_id < 0 || (uint32_t) tail_id >= size) {
        return false;
    }
    auto & cell = cells[tail_id];
    const bool no_recr_layers =
        std::all_of(s_l.begin(), s_l.end(), [](const ggml_tensor * t) { return t == nullptr; }) &&
        std::all_of(r_l.begin(), r_l.end(), [](const ggml_tensor * t) { return t == nullptr; }) &&
        std::all_of(p_l.begin(), p_l.end(), [](const ggml_tensor * t) { return t == nullptr; });
    if (no_recr_layers && cell.seq_id.size() == 1) {
        cell.pos = new_pos;
        cell.n_snapshots = 0;
        cell.tree_snapshots = false;
        return true;
    }
    if (cell.seq_id.size() != 1 || !cell.tree_snapshots || node_idx >= cell.n_snapshots || node_idx > n_rs_seq) {
        LLAMA_LOG_ERROR("%s: invalid tree snapshot selection seq=%d node=%u n_snapshots=%u n_rs_seq=%u tree=%d shared=%d\n",
                __func__, (int) seq_id, node_idx, cell.n_snapshots, n_rs_seq, cell.tree_snapshots ? 1 : 0,
                cell.seq_id.size() != 1 ? 1 : 0);
        return false;
    }
    set_rs_idx(seq_id, node_idx);
    cell.pos = new_pos;
    cell.n_snapshots = 0;
    cell.tree_snapshots = false;
    return true;
}

bool llama_memory_recurrent::seq_commit_tree(
        llama_seq_id seq_id,
        llama_pos    anchor_pos,
        const int32_t * path_nodes,
        int32_t      path_len) {
    if (path_nodes == nullptr || path_len <= 0) {
        return false;
    }
    const int32_t win_node = path_nodes[path_len - 1];
    if (win_node < 0) {
        return false;
    }
    return seq_select_snapshot(seq_id, (uint32_t) win_node, anchor_pos + path_len - 1);
}

void llama_memory_recurrent::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id_dst < size && (uint32_t) seq_id_src < size) {
        auto & tail_src = cells[seq_id_src];
        auto & tail_dst = cells[seq_id_dst];
        if (tail_dst.tail >= 0) {
            // clear destination seq_id if it wasn't empty
            auto & cell_dst = cells[tail_dst.tail];

            cell_dst.seq_id.erase(seq_id_dst);
            tail_dst.tail = -1;
            if (cell_dst.seq_id.empty()) {
                cell_dst.pos = -1;
                cell_dst.src = -1;
                used -= 1;
            }
        }
        if (tail_src.tail >= 0) {
            auto & cell_src = cells[tail_src.tail];

            cell_src.seq_id.insert(seq_id_dst);
            tail_dst.tail = tail_src.tail;
        }

        // The destination now shares the source's tail cell, so it must also read that
        // cell's state from the same rollback plane. After a partial seq_rm, the source's
        // current state is in plane rs_idx[src] rather than plane 0. If rs_idx[dst] were
        // left unchanged, dst's next decode would start from a different plane (e.g. the
        // pre-rollback state that still includes the rejected draft tokens), and
        // state_write(-1) would abort on the shared cell's mismatched indices.
        const uint32_t src_rs_idx = (tail_src.tail >= 0 && (size_t) seq_id_src < rs_idx.size()) ? rs_idx[seq_id_src] : 0;
        set_rs_idx(seq_id_dst, src_rs_idx);
    }
}

void llama_memory_recurrent::seq_keep(llama_seq_id seq_id) {
    uint32_t new_head = size;

    for (uint32_t i = 0; i < size; ++i) {
        if ((llama_seq_id) i != seq_id) {
            cells[i].tail = -1;
            set_rs_idx((llama_seq_id) i, 0);
        }

        if (!cells[i].has_seq_id(seq_id)) {
            if (cells[i].pos >= 0) {
                used--;
            }

            cells[i].pos = -1;
            cells[i].src = -1;
            cells[i].seq_id.clear();

            if (new_head == size){
                new_head = i;
            }
        } else {
            cells[i].seq_id.clear();
            cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }
}

void llama_memory_recurrent::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (shift == 0) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be shifted
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos += shift;
            }
        }
    }
}

void llama_memory_recurrent::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    // for Mamba-like or RWKV models, only the pos needs to be changed
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                cell.pos /= d;
            }
        }
    }
}

llama_pos llama_memory_recurrent::seq_pos_min(llama_seq_id seq_id) const {
    llama_pos result = std::numeric_limits<llama_pos>::max();

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::min(result, cells[i].pos);
        }
    }

    if (result == std::numeric_limits<llama_pos>::max()) {
        result = -1;
    }

    return result;
}

llama_pos llama_memory_recurrent::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos result = -1;

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cells[i].pos);
        }
    }

    return result;
}

void llama_memory_recurrent::set_rs_idx(llama_seq_id seq_id, uint32_t idx) {
    if (seq_id < 0 || (size_t) seq_id >= rs_idx.size()) {
        return;
    }
    rs_idx[seq_id] = (idx > n_rs_seq) ? n_rs_seq : idx;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & entry : ctxs_bufs) {
        if (entry.buf) {
            ret[ggml_backend_buffer_get_type(entry.buf.get())] += ggml_backend_buffer_get_size(entry.buf.get());
        }
    }
    return ret;
}

size_t llama_memory_recurrent::release_buffers() {
    if (evicted) {
        return 0;
    }

    size_t freed = 0;
    for (auto & entry : ctxs_bufs) {
        if (entry.buf) {
            freed += ggml_backend_buffer_get_size(entry.buf.get());
            for (ggml_tensor * t = ggml_get_first_tensor(entry.ctx.get()); t != nullptr; t = ggml_get_next_tensor(entry.ctx.get(), t)) {
                t->data   = nullptr;
                t->buffer = nullptr;
            }
            entry.buf.reset();
        }
    }

    clear(false);
    evicted = true;
    ++buf_gen;

    LLAMA_LOG_INFO("%s: released RS buffers (%.2f MiB freed)\n", __func__, freed / 1024.0 / 1024.0);
    return freed;
}

bool llama_memory_recurrent::ensure_buffers() {
    if (!evicted) {
        return true;
    }

    for (auto & entry : ctxs_bufs) {
        if (!entry.buf) {
            ggml_backend_buffer_t new_buf = ggml_backend_alloc_ctx_tensors_from_buft(entry.ctx.get(), entry.buft);
            if (!new_buf) {
                LLAMA_LOG_ERROR("%s: failed to reallocate RS buffer for %s\n", __func__, ggml_backend_buft_name(entry.buft));
                for (auto & prev : ctxs_bufs) {
                    for (ggml_tensor * t = ggml_get_first_tensor(prev.ctx.get()); t != nullptr; t = ggml_get_next_tensor(prev.ctx.get(), t)) {
                        t->data   = nullptr;
                        t->buffer = nullptr;
                    }
                    prev.buf.reset();
                }
                return false;
            }
            ggml_backend_buffer_clear(new_buf, 0);
            entry.buf.reset(new_buf);
        }
    }

    evicted = false;
    ++buf_gen;

    LLAMA_LOG_INFO("%s: reallocated RS buffers (%.2f MiB)\n", __func__, total_size() / 1024.0 / 1024.0);
    return true;
}

bool llama_memory_recurrent::is_evicted() const {
    return evicted;
}

uint64_t llama_memory_recurrent::buffer_generation() const {
    return buf_gen;
}

uint64_t llama_memory_recurrent::clear_generation() const {
    return clear_gen;
}

llama_memory_context_ptr llama_memory_recurrent::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                if (n_rs_seq > 0) {
                    // [TAG_RECURRENT_ROLLBACK_SPLITS]
                    // TODO: recurrent state rollback does not support equal splits
                    ubatch = balloc.split_seq(n_ubatch);
                } else {
                    // TODO: non-sequential equal split can be done if using unified KV cache
                    //       for simplicity, we always use sequential equal split for now
                    ubatch = balloc.split_equal(n_ubatch, true);
                }
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        if (!prepare(ubatches)) {
            break;
        }

        return std::make_unique<llama_memory_recurrent_context>(this, std::move(ubatches));
    } while (false);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_recurrent::init_full() {
    return std::make_unique<llama_memory_recurrent_context>(this);
}

llama_memory_context_ptr llama_memory_recurrent::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

llama_memory_recurrent::slot_state llama_memory_recurrent::save_slot_state() const {
    return {cells, rs_idx, used, head, n, rs_z, pending_gdn_commit, pending_gdn_total_tokens, pending_gdn_commit_tokens};
}

void llama_memory_recurrent::restore_slot_state(slot_state && state) {
    cells  = std::move(state.cells);
    rs_idx = std::move(state.rs_idx);
    used   = state.used;
    head   = state.head;
    n      = state.n;
    rs_z   = state.rs_z;
    pending_gdn_commit        = state.pending;
    pending_gdn_total_tokens  = state.total_tokens;
    pending_gdn_commit_tokens = state.commit_tokens;
    ubatch_tx_discard();
}

bool llama_memory_recurrent::prepare(const std::vector<llama_ubatch> & ubatches) {
    // simply remember the full state because it is very small for this type of cache
    // TODO: optimize
    auto org_cells = cells;
    auto org_used = used;
    auto org_head = head;
    const bool     org_pending        = pending_gdn_commit;
    const uint32_t org_pending_total  = pending_gdn_total_tokens;
    const uint32_t org_pending_commit = pending_gdn_commit_tokens;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        if (!find_slot(ubatch)) {
            success = false;
            break;
        }
    }

    // restore the original state
    cells = std::move(org_cells);
    used = org_used;
    head = org_head;
    pending_gdn_commit        = org_pending;
    pending_gdn_total_tokens  = org_pending_total;
    pending_gdn_commit_tokens = org_pending_commit;

    return success;
}

bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch) {
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;
    const uint32_t n_seqs       = ubatch.n_seqs;

    // if we have enough unused cells before the current head ->
    //   better to start searching from the beginning of the cache, hoping to fill it
    if (head > used + 2*n_seqs) {
        head = 0;
    }

    // For recurrent state architectures (like Mamba or RWKV),
    // each cache cell can store the state for a whole sequence.
    // A slot should be always be contiguous.

    // can only process batches with an equal number of new tokens in each sequence
    GGML_ASSERT(ubatch.equal_seqs());

    int32_t min = size - 1;
    int32_t max = 0;

    // everything should fit if all seq_ids are smaller than the max
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens; // first token of sequence set s
        const uint32_t n_seq_id = ubatch.n_seq_id[i];

        for (uint32_t j = 0; j < n_seq_id; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];

            if (seq_id < 0 || (uint32_t) seq_id >= size) {
                // too big seq_id
                // TODO: would it be possible to resize the cache instead?
                LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%u Try using a bigger --parallel value\n", __func__, seq_id, n_seq_max);
                return false;
            }
            if (j > 0) {
                auto & seq = cells[seq_id];
                if (seq.tail >= 0) {
                    auto & cell = cells[seq.tail];
                    // clear cells from seq_ids that become shared
                    // (should not normally happen, but let's handle it anyway)
                    cell.seq_id.erase(seq_id);
                    seq.tail = -1;
                    if (cell.seq_id.empty()) {
                        cell.pos = -1;
                        cell.src = -1;
                        used -= 1;
                    }
                }
            }
        }
    }

#ifndef NDEBUG
    {
        std::vector<int32_t> tails_verif;
        tails_verif.assign(size, -1);
        for (uint32_t i = 0; i < size; ++i) {
            auto & cell = cells[i];
            for (llama_seq_id seq_id : cell.seq_id) {
                if (tails_verif[seq_id] != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails_verif[seq_id]);
                }
                tails_verif[seq_id] = i;
            }
        }
        for (uint32_t i = 0; i < size; ++i) {
            if (tails_verif[i] != cells[i].tail) {
                LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cells[i].tail, tails_verif[i]);
            }
        }
    }
#endif

    // find next empty cell
    uint32_t next_empty_cell = head;

    for (uint32_t i = 0; i < size; ++i) {
        if (next_empty_cell >= size) { next_empty_cell -= size; }
        auto & cell = cells[next_empty_cell];
        if (cell.is_empty()) { break; }
        next_empty_cell += 1;
    }

    // find usable cell range
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        auto & seq_meta = cells[seq_id];
        bool has_cell = false;
        if (seq_meta.tail >= 0) {
            auto & cell = cells[seq_meta.tail];
            GGML_ASSERT(cell.has_seq_id(seq_id));
            // does this seq_id "own" the cell?
            if (cell.seq_id.size() == 1) { has_cell = true; }
        }
        if (!has_cell) {
            auto & empty_cell = cells[next_empty_cell];
            GGML_ASSERT(empty_cell.is_empty());
            // copy old tail into the empty cell
            if (seq_meta.tail >= 0) {
                auto & orig_cell = cells[seq_meta.tail];
                empty_cell.pos = orig_cell.pos;
                empty_cell.src = orig_cell.src;
                empty_cell.n_snapshots = orig_cell.n_snapshots;
                empty_cell.tree_snapshots = orig_cell.tree_snapshots;
                orig_cell.seq_id.erase(seq_id);
                empty_cell.seq_id.insert(seq_id); // will be overwritten
                GGML_ASSERT(!orig_cell.is_empty()); // has at least one remaining seq_id
            }
            seq_meta.tail = next_empty_cell;
            // find next empty cell
            if (s + 1 < n_seqs) {
                for (uint32_t j = 0; j < size; ++j) {
                    next_empty_cell += 1;
                    if (next_empty_cell >= size) { next_empty_cell -= size; }
                    auto & cell = cells[next_empty_cell];
                    if (cell.is_empty()) { break; }
                }
            }
        }
        if (min > seq_meta.tail) { min = seq_meta.tail; }
        if (max < seq_meta.tail) { max = seq_meta.tail; }
    }

    // gather and re-order
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const int32_t dst_id = s + min;
        const int32_t src_id = cells[ubatch.seq_id[i][0]].tail;
        if (dst_id != src_id) {
            auto & dst_cell = cells[dst_id];
            auto & src_cell = cells[src_id];

            std::swap(dst_cell.pos, src_cell.pos);
            std::swap(dst_cell.src, src_cell.src);
            std::swap(dst_cell.seq_id, src_cell.seq_id);
            std::swap(dst_cell.n_snapshots, src_cell.n_snapshots);
            std::swap(dst_cell.tree_snapshots, src_cell.tree_snapshots);

            // swap tails
            for (uint32_t j = 0; j < size; ++j) {
                int32_t & tail = cells[j].tail;
                if (tail == src_id) {
                    tail = dst_id;
                } else if (tail == dst_id) {
                    tail = src_id;
                }
            }
        }
    }

    // update the pos of the used seqs
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_pos last_pos = ubatch.pos[i + n_seq_tokens - 1];
        const int32_t cell_id = s + min;
        auto & cell = cells[cell_id];

        if (ubatch.n_tree_nodes == 0 && cell.pos >= 0 && last_pos != cell.pos + (llama_pos) n_seq_tokens) {
            // What should happen when the pos backtracks or skips a value?
            // Clearing the state mid-batch would require special-casing which isn't done.
            LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                __func__, last_pos, cell.pos, ubatch.seq_id[i][0], n_seq_tokens);
        }
        cell.pos = last_pos;
        cell.tree_snapshots = (ubatch.n_tree_nodes > 0 && n_seq_tokens == (uint32_t) ubatch.n_tree_nodes);
        if (n_rs_seq == 0) {
            cell.n_snapshots = 0;
            cell.tree_snapshots = false;
        } else if (cell.tree_snapshots) {
            cell.n_snapshots = std::min<uint32_t>(n_seq_tokens, n_rs_seq + 1);
        } else if (strict_snapshots && n_seq_tokens > n_rs_seq + 1) {
            // Strict-snapshot archs (QWEN4EXP / QWEN35 / QWEN35MOE) keep the K=1 prefill graph and write only slot 0.
            cell.n_snapshots = 1;
        } else {
            // Verify-sized graphs write slots 0..min(T,K)-1.
            cell.n_snapshots = std::min<uint32_t>(n_seq_tokens, n_rs_seq + 1);
        }
        // All sequences of this token continue from the state of the first one, whose tail is the
        // source of this cell, so the cell reads that sequence's rollback plane.
        const llama_seq_id base_seq = ubatch.seq_id[i][0];
        cell.rs0 = (base_seq >= 0 && (size_t) base_seq < rs_idx.size()) ? rs_idx[base_seq] : 0;
        cell.seq_id.clear();
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];
            cell.seq_id.insert(seq_id);
            cells[seq_id].tail = cell_id;
        }
    }

    // Find first cell without src refs, to use as the zero-ed state
    {
        // TODO: bake-in src refcounts in the cell metadata
        std::vector<int32_t> refcounts(size, 0);
        for (size_t i = 0; i < size; ++i) {
            const int32_t src = cells[i].src;
            if (src >= 0) {
                refcounts[src] += 1;
            }
        }

        rs_z = -1;
        for (int i = min; i <= max; ++i) {
            if (refcounts[i] == 0) {
                rs_z = i;
                break;
            }
        }

        for (int i = min; i <= max; ++i) {
            if (cells[i].src < 0) {
                GGML_ASSERT(rs_z >= 0);
                cells[i].src0 = rs_z;
                cells[i].rs0  = 0; // the zeroed state is only written to plane 0
            } else {
                // Stage the source ids for all used cells to allow correct seq_* behavior
                // and still make these values available when setting the inputs
                cells[i].src0 = cells[i].src;
                if (i >= min + (int) n_seqs) {
                    // a cell in the copy range that this ubatch does not decode into is copied from
                    // the plane of its own sequences (with n_rs_seq > 0 ubatches are split per
                    // sequence set, so this range is normally just the ubatch's own cells)
                    const auto & sids = cells[i].seq_id;
                    const llama_seq_id s0 = sids.empty() ? -1 : *sids.begin();
                    cells[i].rs0 = (s0 >= 0 && (size_t) s0 < rs_idx.size()) ? rs_idx[s0] : 0;
                }
            }
            cells[i].src = i; // avoid moving or clearing twice
        }
    }

    // allow getting the range of used cells, from head to head + n
    head = min;
    n    = max - min + 1;
    used = std::count_if(cells.begin(), cells.end(),
        [](const mem_cell & cell){ return !cell.is_empty(); });

    if (deferred_gdn_commit) {
        if (n_seqs == 1 && ubatch.n_tree_nodes == 0 &&
                n_seq_tokens >= 2 && n_seq_tokens <= n_rs_seq + 1) {
            pending_gdn_commit        = true;
            pending_gdn_total_tokens  = n_seq_tokens;
            pending_gdn_commit_tokens = n_seq_tokens;
        } else {
            clear_pending_gdn_commit();
        }
    }

    // sanity check
    return n >= n_seqs;
}

void llama_memory_recurrent::ubatch_tx_begin() {
    ubatch_tx.active = true;
    ubatch_tx.cells  = cells;
    ubatch_tx.rs_idx = rs_idx;
    ubatch_tx.head   = head;
    ubatch_tx.used   = used;
    ubatch_tx.n      = n;
    ubatch_tx.rs_z   = rs_z;
    ubatch_tx.pending_gdn_commit        = pending_gdn_commit;
    ubatch_tx.pending_gdn_total_tokens  = pending_gdn_total_tokens;
    ubatch_tx.pending_gdn_commit_tokens = pending_gdn_commit_tokens;
}

bool llama_memory_recurrent::ubatch_tx_rollback(bool data_written, std::vector<llama_seq_id> & lost) {
    if (!ubatch_tx.active) {
        return false;
    }
    ubatch_tx.active = false;

    // the graph of this ubatch writes only rows [head, head + n) (in every plane)
    const uint32_t w0 = head;
    const uint32_t w1 = head + n;

    cells  = std::move(ubatch_tx.cells);
    rs_idx = std::move(ubatch_tx.rs_idx);
    head   = ubatch_tx.head;
    used   = ubatch_tx.used;
    n      = ubatch_tx.n;
    rs_z   = ubatch_tx.rs_z;
    pending_gdn_commit        = ubatch_tx.pending_gdn_commit;
    pending_gdn_total_tokens  = ubatch_tx.pending_gdn_total_tokens;
    pending_gdn_commit_tokens = ubatch_tx.pending_gdn_commit_tokens;

    if (data_written) {
        // States are updated in place, so a pre-ubatch state row inside the written range
        // may be partially overwritten. Its sequences cannot be restored.
        for (uint32_t s = 0; s < size; ++s) {
            const int32_t tail = cells[s].tail;
            if (tail >= 0 && (uint32_t) tail >= w0 && (uint32_t) tail < w1) {
                lost.push_back((llama_seq_id) s);
            }
        }
    }

    return true;
}

bool llama_memory_recurrent::get_can_shift() const {
    // shifting the pos is trivial for recurrent models
    return true;
}

bool llama_memory_recurrent::get_can_seq_rm_part() const {
    return std::all_of(s_l.begin(), s_l.end(), [](const ggml_tensor * t) { return t == nullptr; }) &&
           std::all_of(r_l.begin(), r_l.end(), [](const ggml_tensor * t) { return t == nullptr; });
}

size_t llama_memory_recurrent::total_size() const {
    size_t size = 0;
    for (const auto & entry : ctxs_bufs) {
        if (entry.buf) {
            size += ggml_backend_buffer_get_size(entry.buf.get());
        }
    }

    return size;
}

size_t llama_memory_recurrent::size_r_bytes() const {
    size_t size_r_bytes = 0;

    for (const auto & r : r_l) {
        if (r != nullptr) {
            size_r_bytes += ggml_nbytes(r);
        }
    }

    return size_r_bytes;
}

size_t llama_memory_recurrent::size_s_bytes() const {
    size_t size_s_bytes = 0;

    for (const auto & s : s_l) {
        if (s != nullptr) {
            size_s_bytes += ggml_nbytes(s);
        }
    }
    for (const auto & s_snap : s_snap_l) {
        if (s_snap != nullptr) {
            size_s_bytes += ggml_nbytes(s_snap);
        }
    }
    for (const auto & t : s_tape_k_l) { if (t != nullptr) size_s_bytes += ggml_nbytes(t); }
    for (const auto & t : s_tape_v_l) { if (t != nullptr) size_s_bytes += ggml_nbytes(t); }
    for (const auto & t : s_tape_g_l) { if (t != nullptr) size_s_bytes += ggml_nbytes(t); }
    for (const auto & t : s_tape_b_l) { if (t != nullptr) size_s_bytes += ggml_nbytes(t); }

    return size_s_bytes;
}

size_t llama_memory_recurrent::size_p_bytes() const {
    size_t size_p_bytes = 0;

    for (const auto & p : p_l) {
        if (p != nullptr) {
            size_p_bytes += ggml_nbytes(p);
        }
    }

    return size_p_bytes;
}

void llama_memory_recurrent::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    GGML_UNUSED(flags);

    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges; // ranges, from inclusive, to exclusive
    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges_data; // logical source row ranges
    uint32_t cell_count = 0;

    // Count the number of cells with the specified seq_id
    // Find all the ranges of cells with this seq id (or all, when -1)
    uint32_t cell_range_begin = size;
    for (uint32_t i = 0; i < size; ++i) {
        const auto & cell = cells[i];
        if ((seq_id == -1 && !cell.is_empty()) || cell.has_seq_id(seq_id)) {
            ++cell_count;
            uint32_t rs_idx_cur = 0;

            if (n_rs_seq != 0) {
                if (seq_id != -1) {
                    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < rs_idx.size());
                    rs_idx_cur = rs_idx[seq_id];
                } else {
                    bool has_rs_idx = false;
                    for (const llama_seq_id cell_seq_id : cell.seq_id) {
                        GGML_ASSERT(cell_seq_id >= 0 && (size_t) cell_seq_id < rs_idx.size());

                        const uint32_t seq_rs_idx = rs_idx[cell_seq_id];
                        if (!has_rs_idx) {
                            rs_idx_cur = seq_rs_idx;
                            has_rs_idx = true;
                        } else if (rs_idx_cur != seq_rs_idx) {
                            GGML_ABORT("cannot write shared recurrent state with different rollback indices");
                        }
                    }
                }
            }

            const uint32_t cell_id = rs_idx_cur * size + (cell.src >= 0 ? cell.src : (int32_t) i);
            if (cell_ranges_data.empty() || cell_ranges_data.back().second != cell_id) {
                cell_ranges_data.emplace_back(cell_id, cell_id + 1);
            } else {
                cell_ranges_data.back().second++;
            }

            if (cell_range_begin == size) {
                cell_range_begin = i;
            }
        } else {
            if (cell_range_begin != size) {
                cell_ranges.emplace_back(cell_range_begin, i);
                cell_range_begin = size;
            }
        }
    }
    if (cell_range_begin != size) {
        cell_ranges.emplace_back(cell_range_begin, size);
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) && cell_ranges.size() > 1) {
        GGML_ABORT("cannot save/load multiple ranges of cells to/from device memory\n");
    }

    // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
    uint32_t cell_count_check = 0;
    for (const auto & range : cell_ranges) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    cell_count_check = 0;
    for (const auto & range : cell_ranges_data) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    io.write(&cell_count, sizeof(cell_count));

    state_write_meta(io, cell_ranges, seq_id);
    state_write_data(io, cell_ranges_data, flags);
}

void llama_memory_recurrent::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // Reading the count can itself fail. A partial restore has not touched any cache yet.
    state_read_rejected_without_mutation_ = true;

    uint32_t cell_count;
    io.read(&cell_count, sizeof(cell_count));

    // A recurrent sequence has at most one tail, even in a multi-sequence context.
    if (seq_id != -1 && (seq_id < 0 || (uint32_t) seq_id >= size || cell_count > 1)) {
        throw std::runtime_error("invalid recurrent sequence id or cell count");
    }

    state_read_rejected_without_mutation_ = false;
    bool res = true;

    res = res && state_read_meta(io, cell_count, seq_id);
    res = res && state_read_data(io, cell_count, flags);

    if (!res) {
        if (seq_id == -1) {
            clear(true);
        } else {
            seq_rm(seq_id, -1, -1);
        }
        throw std::runtime_error("failed to restore kv cache");
    }

    clear_pending_gdn_commit();
    if (n_rs_seq != 0) {
        if (seq_id == -1) {
            std::fill(rs_idx.begin(), rs_idx.end(), 0);
            for (auto & cell : cells) {
                cell.n_snapshots = 0;
                cell.tree_snapshots = false;
            }
        } else {
            set_rs_idx(seq_id, 0);
            // The serialized state is the logical current state, not the ring
            // planes; invalidate rollback slots only for the restored sequence.
            for (auto & cell : cells) {
                if (cell.has_seq_id(seq_id)) {
                    cell.n_snapshots = 0;
                    cell.tree_snapshots = false;
                }
            }
        }
    } else {
        for (auto & cell : cells) {
            if (seq_id == -1 || cell.has_seq_id(seq_id)) {
                cell.tree_snapshots = false;
            }
        }
    }
}

void llama_memory_recurrent::state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id) const {
    for (const auto & range : cell_ranges) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const auto & cell = cells[i];
            const llama_pos pos      = cell.pos;
            const uint32_t  n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id) {
                for (auto seq_id : cell.seq_id) {
                    io.write(&seq_id, sizeof(seq_id));
                }
            }
        }
    }
}

void llama_memory_recurrent::state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_state_seq_flags flags) const {
    const uint32_t s_trans = 0;
    const uint32_t n_layer = hparams.n_layer;
    const bool on_device   = (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0;
    const bool compact_s   = (flags & LLAMA_STATE_SEQ_FLAGS_COMPACT_RECURRENT) != 0 && !on_device;

    io.write(&s_trans, sizeof(s_trans));
    io.write(&n_layer, sizeof(n_layer));

    // Iterate and write all the R tensors first, each row is a cell
    // Get whole range at a time
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
        if (r_l[il] == nullptr) continue;

        // Write R tensor type
        const int32_t r_type_i = (int32_t)r_l[il]->type;
        io.write(&r_type_i, sizeof(r_type_i));

        // Write row size of R tensor
        const uint64_t r_size_row = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
        io.write(&r_size_row, sizeof(r_size_row));

        // Write each logical cell row range. With pending recurrent rollback,
        // the logical current state may live in a rollback snapshot plane.
        for (const auto & range : cell_ranges) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * r_size_row;
            io.write_tensor(r_l[il], range.first * r_size_row, buf_size);
        }

        // the PLE conv history is a second recurrent row, so it has to travel with the first
        if (p_l[il] != nullptr) {
            const uint64_t p_size_row = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
            io.write(&p_size_row, sizeof(p_size_row));

            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                io.write_tensor(p_l[il], range.first * p_size_row, range_size * p_size_row);
            }
        }
    }

    if (!s_trans) {
        constexpr size_t kChunkElems = 65536;
        std::vector<ggml_fp16_t> tmp_f16;
        std::vector<float>       tmp_f32;
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            const size_t n_embd_s = hparams.n_embd_s();
            const bool write_f16 = compact_s && s_l[il]->type == GGML_TYPE_F32;
            const ggml_type wire_type = write_f16 ? GGML_TYPE_F16 : s_l[il]->type;

            // Write S tensor type
            const int32_t s_type_i = (int32_t) wire_type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write row size of S tensor
            const uint64_t s_size_row_wire = ggml_row_size(wire_type, n_embd_s);
            const uint64_t s_size_row_live = ggml_row_size(s_l[il]->type, n_embd_s);
            io.write(&s_size_row_wire, sizeof(s_size_row_wire));

            // Write each logical cell row range. With pending recurrent rollback,
            // the logical current state may live in a rollback snapshot plane.
            for (const auto & range : cell_ranges) {
                if (write_f16) {
                    const size_t snap_row_bytes = s_snap_l[il] ? ggml_row_size(s_snap_l[il]->type, n_embd_s) : 0;
                    for (uint32_t row = range.first; row < range.second; ++row) {
                        if (s_snap_l[il] != nullptr && row >= size) {
                            // Snapshot plane is already stored in FP16; stream directly.
                            const uint32_t snap_row = row - size;
                            io.write_tensor(s_snap_l[il], (size_t) snap_row * snap_row_bytes, snap_row_bytes);
                        } else {
                            const uint32_t s_row = deferred_gdn_commit ? (row % size) : row;
                            // Quantize FP32 state row to clamped FP16 in bounded chunks.
                            size_t elem_off = 0;
                            while (elem_off < n_embd_s) {
                                const size_t n_cur = std::min(kChunkElems, n_embd_s - elem_off);
                                tmp_f32.resize(n_cur);
                                tmp_f16.resize(n_cur);
                                ggml_backend_tensor_get(s_l[il], tmp_f32.data(),
                                        (size_t) s_row * s_size_row_live + elem_off * sizeof(float),
                                        n_cur * sizeof(float));
                                for (size_t j = 0; j < n_cur; ++j) {
                                    const float v = std::clamp(tmp_f32[j], -65504.0f, 65504.0f);
                                    tmp_f16[j] = ggml_fp32_to_fp16(v);
                                }
                                io.write(tmp_f16.data(), n_cur * sizeof(ggml_fp16_t));
                                elem_off += n_cur;
                            }
                        }
                    }
                } else if (s_snap_l[il] != nullptr && range.second > size) {
                    if (on_device) {
                        throw std::runtime_error("cannot save FP16 rollback snapshot plane with LLAMA_STATE_SEQ_FLAGS_ON_DEVICE");
                    }
                    const size_t snap_row_bytes = ggml_row_size(s_snap_l[il]->type, n_embd_s);
                    for (uint32_t row = range.first; row < range.second; ++row) {
                        if (row < size) {
                            io.write_tensor(s_l[il], (size_t) row * s_size_row_live, s_size_row_live);
                        } else {
                            const uint32_t snap_row = row - size;
                            size_t elem_off = 0;
                            while (elem_off < n_embd_s) {
                                const size_t n_cur = std::min(kChunkElems, n_embd_s - elem_off);
                                tmp_f16.resize(n_cur);
                                tmp_f32.resize(n_cur);
                                ggml_backend_tensor_get(s_snap_l[il], tmp_f16.data(),
                                        (size_t) snap_row * snap_row_bytes + elem_off * sizeof(ggml_fp16_t),
                                        n_cur * sizeof(ggml_fp16_t));
                                for (size_t j = 0; j < n_cur; ++j) {
                                    tmp_f32[j] = ggml_fp16_to_fp32(tmp_f16[j]);
                                }
                                io.write(tmp_f32.data(), n_cur * sizeof(float));
                                elem_off += n_cur;
                            }
                        }
                    }
                } else if (deferred_gdn_commit && range.second > size) {
                    // Live GDN state always resides in row (row % size) of single-row s_l[il]
                    // after flush_pending_gdn_commit(), even while conv states use rs_idx > 0.
                    for (uint32_t row = range.first; row < range.second; ++row) {
                        const uint32_t s_row = row % size;
                        io.write_tensor(s_l[il], (size_t) s_row * s_size_row_live, s_size_row_live);
                    }
                } else {
                    const size_t range_size = range.second - range.first;
                    const size_t buf_size = range_size * s_size_row_live;
                    io.write_tensor(s_l[il], range.first * s_size_row_live, buf_size);
                }
            }
        }
    } else {
        // When S tensor is transposed, we also need the element size and get the element ranges from each row
        const uint32_t mem_size = size;
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write element size
            const uint32_t s_size_el = ggml_type_size(s_l[il]->type);
            io.write(&s_size_el, sizeof(s_size_el));

            // Write GQA embedding size
            io.write(&n_embd_s, sizeof(n_embd_s));

            // For each row, we get the element values of each logical cell
            for (uint32_t j = 0; j < n_embd_s; ++j) {
                for (const auto & range : cell_ranges) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * mem_size) * s_size_el;
                    const size_t buf_size = range_size * s_size_el;
                    io.write_tensor(s_l[il], src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_memory_recurrent::state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id) {
    if (dest_seq_id != -1) {
        // single sequence
        seq_rm(dest_seq_id, -1, -1);

        if (cell_count == 0) {
            return true;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            ubatch.pos[i] = pos;
        }
        ubatch.n_seq_id[0] = 1;
        ubatch.seq_id[0] = &dest_seq_id;

        if (!find_slot(ubatch)) {
            LLAMA_LOG_ERROR("%s: failed to find available cells in kv cache\n", __func__);
            return false;
        }

        // DEBUG CHECK: kv.head should be our first cell, kv.head + cell_count - 1 should be our last cell (verify seq_id and pos values)
        // Assume that this is one contiguous block of cells
        GGML_ASSERT(head + cell_count <= size);
        GGML_ASSERT(cells[head].pos == ubatch.pos[0]);
        GGML_ASSERT(cells[head + cell_count - 1].pos == ubatch.pos[cell_count - 1]);
        GGML_ASSERT(cells[head].has_seq_id(dest_seq_id));
        GGML_ASSERT(cells[head + cell_count - 1].has_seq_id(dest_seq_id));
    } else {
        // whole KV cache restore

        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        clear(true);

        for (uint32_t i = 0; i < cell_count; ++i) {
            auto & cell = cells[i];

            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cell.pos = pos;

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= this->n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, this->n_seq_max);
                    return false;
                }

                cell.seq_id.insert(seq_id);

                int32_t & tail = cells[seq_id].tail;
                if (tail != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tail);
                    return false;
                }
                tail = i;
            }
        }

        head = 0;
        used = cell_count;
    }

    for (uint32_t i = 0; i < cell_count; ++i) {
        uint32_t cell_id = head + i;
        // make sure the recurrent states will keep their restored state
        cells[cell_id].src = cell_id;
    }

    return true;
}

bool llama_memory_recurrent::state_read_data(llama_io_read_i & io, uint32_t cell_count, llama_state_seq_flags flags) {
    const bool on_device = (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) != 0;
    uint32_t s_trans;
    uint32_t n_layer;
    io.read(&s_trans, sizeof(s_trans));
    io.read(&n_layer, sizeof(n_layer));

    if (n_layer != hparams.n_layer) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer);
        return false;
    }
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, size);
        return false;
    }
    if (false != (bool) s_trans) {
        LLAMA_LOG_ERROR("%s: incompatible s transposition\n", __func__);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers
        if (r_l[il] == nullptr) continue;

        // Read type of key
        int32_t r_type_i_ref;
        io.read(&r_type_i_ref, sizeof(r_type_i_ref));
        const int32_t r_type_i = (int32_t) r_l[il]->type;
        if (r_type_i != r_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r type (%d != %d, layer %d)\n", __func__, r_type_i, r_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t r_size_row_ref;
        io.read(&r_size_row_ref, sizeof(r_size_row_ref));
        const size_t r_size_row = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
        if (r_size_row != r_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r row size (%zu != %zu, layer %d)\n", __func__, r_size_row, (size_t) r_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            // Read and set the keys for the whole cell range
            io.read_tensor(r_l[il], head * r_size_row, cell_count * r_size_row);
        }

        if (p_l[il] != nullptr) {
            uint64_t p_size_row_ref;
            io.read(&p_size_row_ref, sizeof(p_size_row_ref));
            const size_t p_size_row = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
            if (p_size_row != p_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched ple row size (%zu != %zu, layer %d)\n", __func__, p_size_row, (size_t) p_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                io.read_tensor(p_l[il], head * p_size_row, cell_count * p_size_row);
            }
        }
    }

    if (!s_trans) {
        constexpr size_t kChunkElems = 65536;
        std::vector<ggml_fp16_t> tmp_f16;
        std::vector<float>       tmp_f32;
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            const size_t n_embd_s = hparams.n_embd_s();

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t) s_l[il]->type;

            const bool upcast_f16_to_f32 =
                !on_device && s_l[il]->type == GGML_TYPE_F32 && s_type_i_ref == (int32_t) GGML_TYPE_F16;

            if (s_type_i != s_type_i_ref && !upcast_f16_to_f32) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t s_size_row_ref;
            io.read(&s_size_row_ref, sizeof(s_size_row_ref));
            const ggml_type expected_wire_type = upcast_f16_to_f32 ? GGML_TYPE_F16 : s_l[il]->type;
            const size_t s_size_row_wire = ggml_row_size(expected_wire_type, n_embd_s);
            const size_t s_size_row_live = ggml_row_size(s_l[il]->type, n_embd_s);
            if (s_size_row_wire != s_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s row size (%zu != %zu, layer %d)\n", __func__, s_size_row_wire, (size_t) s_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                if (upcast_f16_to_f32) {
                    // Upcast compact FP16 serialized state back into FP32 live tensor in bounded chunks.
                    for (uint32_t c = 0; c < cell_count; ++c) {
                        const uint32_t dst_row = head + c;
                        size_t elem_off = 0;
                        while (elem_off < n_embd_s) {
                            const size_t n_cur = std::min(kChunkElems, n_embd_s - elem_off);
                            tmp_f16.resize(n_cur);
                            tmp_f32.resize(n_cur);
                            io.read(tmp_f16.data(), n_cur * sizeof(ggml_fp16_t));
                            for (size_t j = 0; j < n_cur; ++j) {
                                tmp_f32[j] = ggml_fp16_to_fp32(tmp_f16[j]);
                            }
                            ggml_backend_tensor_set(s_l[il], tmp_f32.data(),
                                    (size_t) dst_row * s_size_row_live + elem_off * sizeof(float),
                                    n_cur * sizeof(float));
                            elem_off += n_cur;
                        }
                    }
                } else {
                    // Read and set the values for the whole cell range
                    io.read_tensor(s_l[il], head * s_size_row_live, cell_count * s_size_row_live);
                }
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Read type of value
            int32_t s_type_i_ref;
            io.read(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t s_size_el_ref;
            io.read(&s_size_el_ref, sizeof(s_size_el_ref));
            const size_t s_size_el = ggml_type_size(s_l[il]->type);
            if (s_size_el != s_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s element size (%zu != %zu, layer %d)\n", __func__, s_size_el, (size_t) s_size_el_ref, il);
                return false;
            }

            // Read state embedding size
            uint32_t n_embd_s_ref;
            io.read(&n_embd_s_ref, sizeof(n_embd_s_ref));
            if (n_embd_s != n_embd_s_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s embedding size (%u != %u, layer %d)\n", __func__, n_embd_s, n_embd_s_ref, il);
                return false;
            }

            if (cell_count) {
                // For each row in the transposed matrix, read the values for the whole cell range
                for (uint32_t j = 0; j < n_embd_s; ++j) {
                    const size_t dst_offset = (head + j * size) * s_size_el;
                    io.read_tensor(s_l[il], dst_offset, cell_count * s_size_el);
                }
            }
        }
    }

    return true;
}

//
// llama_memory_recurrent_context
//

llama_memory_recurrent_context::llama_memory_recurrent_context(llama_memory_status status) : status(status) {}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), is_full(true) {
}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), ubatches(std::move(ubatches)) {}

llama_memory_recurrent_context::~llama_memory_recurrent_context() = default;

bool llama_memory_recurrent_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_recurrent_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is an update
    if (ubatches.empty()) {
        // recurrent cache never performs updates
        assert(status == LLAMA_MEMORY_STATUS_NO_UPDATE);

        return true;
    }

    mem->ubatch_tx_begin();
    mem->find_slot(ubatches[i_next]);

    return true;
}

llama_memory_status llama_memory_recurrent_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_recurrent_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

uint32_t llama_memory_recurrent_context::get_n_rs() const {
    return is_full ? mem->size : mem->n;
}

uint32_t llama_memory_recurrent_context::get_head() const {
    return is_full ? 0 : mem->head;
}

int32_t llama_memory_recurrent_context::get_rs_z() const {
    return is_full ? 0 : mem->rs_z;
}

uint32_t llama_memory_recurrent_context::get_size() const {
    return mem->size;
}

ggml_tensor * llama_memory_recurrent_context::get_r_l(int32_t il) const {
    return mem->r_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_l(int32_t il) const {
    return mem->s_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_snap_l(int32_t il) const {
    return mem->s_snap_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_tape_k_l(int32_t il) const {
    return mem->s_tape_k_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_tape_v_l(int32_t il) const {
    return mem->s_tape_v_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_tape_g_l(int32_t il) const {
    return mem->s_tape_g_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_tape_b_l(int32_t il) const {
    return mem->s_tape_b_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_p_l(int32_t il) const {
    return mem->p_l[il];
}

bool llama_memory_recurrent_context::is_deferred_gdn_commit() const {
    return mem->is_deferred_gdn_commit();
}

int32_t llama_memory_recurrent_context::s_copy(int i) const {
    const uint32_t cell_idx = i + mem->head;
    const int32_t  src0     = mem->cells[cell_idx].src0;

    if (mem->n_rs_seq == 0) {
        return src0;
    }

    uint32_t idx = 0;
    if (!mem->cells[cell_idx].seq_id.empty()) {
        const llama_seq_id seq = *mem->cells[cell_idx].seq_id.begin();
        if (seq >= 0 && (size_t) seq < mem->rs_idx.size()) {
            // plane staged by find_slot() together with src0
            idx = mem->cells[cell_idx].rs0;
            if (mem->a4_gdn_dbg_enabled) {
                LLAMA_LOG_INFO("%s: GDNSC cell=%u seq=%d src0=%d gen=%u n_rs_seq=%u size=%u src_row=%d head=%d rs_z=%d\n",
                        __func__, i, (int) seq, src0, idx, mem->n_rs_seq, mem->size,
                        (int) ((int32_t)(idx * mem->size) + src0), (int) mem->head, (int) mem->rs_z);
            }
            // reset rollback idx of every sequence in this cell: the graph copies the
            // selected plane into plane 0, which is where they all continue from
            for (const llama_seq_id s : mem->cells[cell_idx].seq_id) {
                if (s >= 0 && (size_t) s < mem->rs_idx.size()) {
                    mem->rs_idx[s] = 0;
                }
            }
        }
    }
    return (int32_t)(idx * mem->size) + src0;
}
