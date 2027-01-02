// MoE slot runtime: graph-step FIFO lifecycle, C-ABI exception containment,
// error rollback, speculative feedback, and per-ubatch/per-layer telemetry.

#include "llama-moe-slot-impl.h"
#include "llama-moe-lookahead-momentum.h"

using namespace llama_moe_detail;

bool llama_moe_slot_runtime::impl::should_log_ubatch(int n_tokens, uint64_t idx) const {
    // LLAMA_MOE_LOG_EVERY_STEP=1：每步都打，供性能归因用。
    // 稀疏打印时 counter 的累计窗口和 span 容易搞错（实测踩过），
    // 逐步打印后 span 恒为 1，消费方不用做任何归一。
    if (env.log_every_step) {
        return true;
    }
    if (idx <= 8) {
        return true;
    }
    if (n_tokens <= 1) {
        return idx <= 4 || (idx % 32) == 0;
    }
    return (idx % 8) == 0;
}



const char * llama_moe_slot_runtime::impl::merge_gate_managed_name(const llama_moe::merge_gate::inputs & in) {
    if (!in.any_managed && in.all_managed) return "none";
    if (in.any_managed && in.all_managed) return "all";
    return "mixed";
}



void llama_moe_slot_runtime::impl::record_merge_gate_demand(const llama_moe::merge_gate::decision & d, int n,
                              bool any_managed, bool all_managed) {
    if (!merge_gate_log_enabled()) return;
    std::lock_guard<std::mutex> lock(merge_gate_mutex);
    merge_gate_state.demand_seen = true;
    merge_gate_state.demand_inputs.n = n;
    merge_gate_state.demand_inputs.any_managed = any_managed;
    merge_gate_state.demand_inputs.all_managed = all_managed;
    merge_gate_state.demand_decision = d;
}



void llama_moe_slot_runtime::impl::record_merge_gate_prefetch(const llama_moe::merge_gate::decision & d, int n) {
    if (!merge_gate_log_enabled()) return;
    std::lock_guard<std::mutex> lock(merge_gate_mutex);
    merge_gate_state.prefetch_seen = true;
    merge_gate_state.prefetch_inputs.n = n;
    merge_gate_state.prefetch_decision = d;
}



/// 每步（每个 ubatch）一行。字段固定，方便和手机日志/脚本对照：
///   merge-gate: reads=%d prefetch=%d io_budget=%d read_mode=%d managed=%s n=%d
///               -> demand=%d prefetch=%d reason=%s
/// `demand`/`prefetch` 是门控是否允许合并（不表示本步真的发生了合并）；
/// reason 选 demand 侧最常见的原因，demand 允许时再看 prefetch 侧。
void llama_moe_slot_runtime::impl::log_merge_gate_step() {
    if (!merge_gate_log_enabled()) return;

    merge_gate_step snap;
    {
        std::lock_guard<std::mutex> lock(merge_gate_mutex);
        snap = merge_gate_state;
        merge_gate_state = merge_gate_step{};
    }

    const int reads    = merge_reads_mode();
    const int prefetch = merge_prefetch_mode();
    const int budget   = io_budget ? 1 : 0;
    const int rm       = read_mode();

    const char * managed = "none";
    int n = 0;
    if (snap.demand_seen) {
        n = snap.demand_inputs.n;
        managed = merge_gate_managed_name(snap.demand_inputs);
    } else if (snap.prefetch_seen) {
        n = snap.prefetch_inputs.n;
    }

    const bool demand_merge = snap.demand_seen && snap.demand_decision.merge_demand;
    const bool prefetch_merge = snap.prefetch_seen && snap.prefetch_decision.merge_prefetch;

    llama_moe::merge_gate::reason why = llama_moe::merge_gate::reason::ok;
    if (snap.demand_seen && !snap.demand_decision.merge_demand &&
        snap.demand_decision.why != llama_moe::merge_gate::reason::ok) {
        why = snap.demand_decision.why;
    } else if (snap.prefetch_seen && !snap.prefetch_decision.merge_prefetch &&
               snap.prefetch_decision.why != llama_moe::merge_gate::reason::ok) {
        why = snap.prefetch_decision.why;
    } else if (!snap.demand_seen && !snap.prefetch_seen) {
        // 本步没有任何 demand/prefetch 批（全部命中）时也要给一个原因。
        why = llama_moe::merge_gate::decide({
            reads, prefetch, budget, rm, 0, false, true}).why;
    }

    moe_log("merge-gate: reads=%d prefetch=%d io_budget=%d read_mode=%d managed=%s "
            "n=%d -> demand=%d prefetch=%d reason=%s",
        reads, prefetch, budget, rm, managed, n,
        demand_merge ? 1 : 0, prefetch_merge ? 1 : 0,
        llama_moe::merge_gate::reason_name(why));
}



void llama_moe_slot_runtime::impl::flush_ubatch(const char * kind, uint64_t idx) {
    // Periodic even when Stage-2 never engages (end_stage2_step never runs);
    // throttled so it does not add a log line to every decode step.
    if ((++stage2_attrib_flushes % 64) == 1) {
        report_stage2_attribution();
    }
    if (cur.n_layers <= 0) {
        return;
    }
    // 本步的**完整** I/O：主路径 + 预读。用全局计数器的增量，避免口径混淆。
    const uint64_t all_now = io_bytes_all.load(std::memory_order_relaxed);
    const uint64_t calls_now = io_calls_all.load(std::memory_order_relaxed);
    const int64_t proc_now = process_ns.load(std::memory_order_relaxed);
    const int64_t install_now = install_ns.load(std::memory_order_relaxed);
    const int64_t readids_now = readids_ns.load(std::memory_order_relaxed);
    const int64_t writeids_now = writeids_ns.load(std::memory_order_relaxed);
    const uint64_t arm_skip_now = lookahead.n_arm_skipped.load(std::memory_order_relaxed);
    const uint64_t wait_now     = lookahead.n_waits.load(std::memory_order_relaxed);
    const int64_t  wait_ns_now  = lookahead.n_wait_ns.load(std::memory_order_relaxed);
    const uint64_t pred_read_now = lookahead.n_pred_read.load(std::memory_order_relaxed);
    const uint64_t pf_hits_now = lookahead.n_hits.load(std::memory_order_relaxed);
    const uint64_t pf_pub_now  = lookahead.n_pred_published.load(std::memory_order_relaxed);
    const uint64_t pf_proj_runs_now = pf_proj_runs.load(std::memory_order_relaxed);
    const uint64_t pf_proj_syscalls_now = pf_proj_syscalls.load(std::memory_order_relaxed);
    const uint64_t all_delta = all_now - last_io_bytes;
    const uint64_t calls_delta = calls_now - last_io_calls;
    const int64_t proc_delta = proc_now - last_process_ns;
    // 子项与 pmgmt 用**同一段**增量（同一 span）。三者是 process_ns 的子集，
    // 差值 pmgmt_other 包含分配/淘汰/LRU/锁等待/统计等其余部分；若子项存在
    // 嵌套/重叠导致差值为负，如实打印负数，不 clamp。
    const int64_t install_delta = install_now - last_install_ns;
    const int64_t readids_delta = readids_now - last_readids_ns;
    const int64_t writeids_delta = writeids_now - last_writeids_ns;
    const int64_t pmgmt_other_delta =
        proc_delta - install_delta - readids_delta - writeids_delta;
    const uint64_t arm_skip_delta = arm_skip_now - last_arm_skipped;
    const uint64_t wait_delta = wait_now - last_wait_count;
    const int64_t wait_ns_delta = wait_ns_now - last_wait_ns;
    const uint64_t pred_read_delta = pred_read_now - last_pred_read;
    const uint64_t pf_hits_delta = pf_hits_now - last_pf_hits;
    const uint64_t pf_pub_delta  = pf_pub_now - last_pf_pub;
    const uint64_t pf_proj_runs_delta = pf_proj_runs_now - last_pf_proj_runs;
    const uint64_t pf_proj_syscalls_delta = pf_proj_syscalls_now - last_pf_proj_syscalls;
    last_io_bytes = all_now;
    last_io_calls = calls_now;
    last_process_ns = proc_now;
    last_install_ns = install_now;
    last_readids_ns = readids_now;
    last_writeids_ns = writeids_now;
    last_arm_skipped = arm_skip_now;
    last_wait_count = wait_now;
    last_wait_ns = wait_ns_now;
    last_pred_read = pred_read_now;
    last_pf_hits = pf_hits_now;
    last_pf_pub  = pf_pub_now;
    last_pf_proj_runs = pf_proj_runs_now;
    last_pf_proj_syscalls = pf_proj_syscalls_now;

    // 这些计数器只在 flush 时前进，而 flush 受 should_log_ubatch 节流。
    // 所以必须把「本次 flush 覆盖了多少步」一起打出来，否则消费方会把
    // 多步累计当成单步值（实测虚报过 24 倍）。`span=` 就是干这个的。
    const uint64_t span = idx > last_flush_idx ? idx - last_flush_idx : 1;
    last_flush_idx = idx;
    const int64_t flush_ns = now_ns();
    const double interval_s = (flush_ns - last_io_flush_ns) / 1e9;
    last_io_flush_ns = flush_ns;
    const double wall_s = cur.wall_ns / 1e9;
    const double mibs = wall_s > 0.0 ? (cur.bytes / (1024.0 * 1024.0)) / wall_s : 0.0;
    const double uniq = cur.n_layers > 0 ? (double) cur.unique_sum / (double) cur.n_layers : 0.0;
    const double avg_run = cur.runs.n > 0 ? (double) cur.runs.experts / (double) cur.runs.n : 0.0;
    // runs/step = cur.runs.n（本 ubatch 一条日志的窗口就是 step 的 span），
    // merge_syscalls/step = 按 MERGE_MAX_EXPERTS 切段后的 preadv 次数投影；
    // MERGE=0/1 的实际 syscall 数仍等于专家数（看同一行的 calls=）。
    const double scatter_pct = cur.runs.experts > 0
        ? 100.0 * (double) cur.runs.scatter_ex / (double) cur.runs.experts : 0.0;
    moe_log("%s #%llu tok=%d used=%d layers=%d unique/l=%.0f miss=%d hit=%d pack=%d/%d nth=%d "
            "pread_wall=%.0fms pread_sum=%.0fms bytes=%.0fMiB par=%.2f io=%.0fMiB/s "
            "readall=%.0fMiB calls=%llu realio=%.0fMiB/s interval_ms=%.1f span=%llu pmgmt=%.1fms "
            "pfskip=%llu pfwait=%llu/%.1fms pfread=%llu pfpub=%llu pfhit=%llu pfpredict=%llu pevsave=%llu pevforced=%llu pfcached=%llu usedpf=%llu "
            "runs=%d merge_syscalls=%d avg_run=%.1f max_run=%d zerocopy=%.0f%% scatter=%.0f%% "
            "prefetch_runs=%llu prefetch_syscalls=%llu prefetch_mode=%d "
            "install=%.1fms readids=%.1fms writeids=%.1fms pmgmt_other=%.1fms",
        kind,
        (unsigned long long) idx,
        cur.n_tokens,
        cur.n_used,
        cur.n_layers,
        uniq,
        cur.miss_sum,
        cur.unique_sum - cur.miss_sum,
        cur.pack_layers,
        cur.n_layers,
        cur.n_th,
        ms_of(cur.wall_ns),
        ms_of(cur.pread_sum_ns),
        mib_of(cur.bytes),
        par_of(cur.pread_sum_ns, cur.wall_ns),
        mibs,
        mib_of(all_delta),
        (unsigned long long) calls_delta,
        // Complete bytes and elapsed time cover the same logging interval.
        // This is process throughput, including compute between callbacks.
        interval_s > 0.0 ? (double) all_delta / (1024.0 * 1024.0) / interval_s : 0.0,
        interval_s * 1000.0,
        (unsigned long long) span,
        ms_of(proc_delta),
        (unsigned long long) arm_skip_delta,
        (unsigned long long) wait_delta,
        ms_of(wait_ns_delta),
        (unsigned long long) pred_read_delta,
        (unsigned long long) pf_pub_delta,
        (unsigned long long) pf_hits_delta,
        (unsigned long long) lookahead.n_predict_only.load(std::memory_order_relaxed),
        (unsigned long long) lookahead.n_evict_saved.load(std::memory_order_relaxed),
        (unsigned long long) lookahead.n_evict_forced.load(std::memory_order_relaxed),
        (unsigned long long) lookahead.n_pred_cached.load(std::memory_order_relaxed),
        (unsigned long long) lookahead.n_used_from_pf.load(std::memory_order_relaxed),
        cur.runs.n,
        cur.runs.syscalls,
        avg_run,
        cur.runs.max,
        cur.runs.experts > 0 ? 100.0 * (double) cur.runs.ok_ex / (double) cur.runs.experts : 0.0,
        scatter_pct,
        (unsigned long long) pf_proj_runs_delta,
        (unsigned long long) pf_proj_syscalls_delta,
        merge_prefetch_mode(),
        ms_of(install_delta),
        ms_of(readids_delta),
        ms_of(writeids_delta),
        ms_of(pmgmt_other_delta));
    cur = ubatch_acc{};
}



/// 整个进程的「合并读」汇总：先答「形状」（物理连续段多少、平均多长、多少要
/// scratch 散写），再答「实际执行」（MERGE=2 下合并了多少次、省了多少 syscall）。
/// 形状统计与 MERGE 开关无关（MERGE=0/1/2 都会算），所以可以直接对照 identity /
/// ordered 两种 pack；执行计数只在 MERGE=2 时非零。
void llama_moe_slot_runtime::impl::report_merge() {
    // R4a：预读合并的投影/执行计数。MERGE_PREFETCH=0 时明确标 disabled，
    // 不产生任何非零计数，旧日志解析不受影响。
    const int pmode = merge_prefetch_mode();
    if (pmode == 0) {
        moe_log("merge-prefetch-exec: disabled merge_prefetch=0");
    } else {
        const uint64_t pe = pf_proj_experts.load(std::memory_order_relaxed);
        if (pe > 0) {
            moe_log("merge-prefetch-scan: experts=%llu runs=%llu syscalls=%llu zerocopy_runs=%llu scatter_runs=%llu merge_prefetch=%d",
                (unsigned long long) pe,
                (unsigned long long) pf_proj_runs.load(std::memory_order_relaxed),
                (unsigned long long) pf_proj_syscalls.load(std::memory_order_relaxed),
                (unsigned long long) pf_proj_zerocopy.load(std::memory_order_relaxed),
                (unsigned long long) pf_proj_scatter.load(std::memory_order_relaxed), pmode);
        }
        moe_log("merge-prefetch-exec: runs=%llu syscalls_saved=%llu zerocopy_runs=%llu scatter_runs=%llu "
                "experts=%llu fallback_runs=%llu merge_prefetch=%d",
            (unsigned long long) pf_exec_runs.load(std::memory_order_relaxed),
            (unsigned long long) pf_exec_saved.load(std::memory_order_relaxed),
            (unsigned long long) pf_exec_zerocopy.load(std::memory_order_relaxed),
            (unsigned long long) pf_exec_scatter.load(std::memory_order_relaxed),
            (unsigned long long) pf_exec_experts.load(std::memory_order_relaxed),
            (unsigned long long) pf_exec_fallback.load(std::memory_order_relaxed), pmode);
    }
    if (g_runs.experts <= 0) {
        return;
    }
    const double avg_run = (double) g_runs.experts / (double) g_runs.n;
    const double zc_pct  = 100.0 * (double) g_runs.ok_ex / (double) g_runs.experts;
    const double sc_pct  = 100.0 * (double) g_runs.scatter_ex / (double) g_runs.experts;
    // 全合并（按 MERGE_MAX_EXPERTS 切段）后 syscall 数占「每专家一次」的比例。
    const double syscall_ratio = (double) g_runs.syscalls / (double) g_runs.experts;
    const uint64_t mr = n_merge_runs.load(std::memory_order_relaxed);
    const uint64_t me = n_merge_experts.load(std::memory_order_relaxed);
    const uint64_t mz = n_merge_zerocopy.load(std::memory_order_relaxed);
    const uint64_t ms = n_merge_scatter.load(std::memory_order_relaxed);
    const uint64_t mf = n_merge_fallback_runs.load(std::memory_order_relaxed);
    moe_log("merge-scan: experts=%d runs=%d avg_run=%.2f max_run=%d "
            "zerocopy=%.1f%% scatter_experts=%d (%.1f%%) "
            "syscalls=%d (%.1f%% of current, avg read = %.2f experts) merge=%d",
        g_runs.experts, g_runs.n, avg_run, g_runs.max,
        zc_pct, g_runs.scatter_ex, sc_pct,
        g_runs.syscalls, 100.0 * syscall_ratio, avg_run, merge_reads_mode());
    if (mr > 0 || mf > 0) {
        moe_log("merge-exec: runs=%llu experts=%llu zerocopy_runs=%llu scatter_runs=%llu "
                "fallback_runs=%llu syscalls_saved=%llu",
            (unsigned long long) mr, (unsigned long long) me,
            (unsigned long long) mz, (unsigned long long) ms,
            (unsigned long long) mf,
            (unsigned long long) (me > mr ? me - mr : 0));
    }
}



void llama_moe_slot_runtime::impl::log_io(const char * tag) {
    const uint64_t miss = stats.n_miss.load(std::memory_order_relaxed);
    if (miss == 0) {
        return;
    }
    const int64_t pread_ns = stats.pread_ns.load(std::memory_order_relaxed);
    const uint64_t bytes = stats.n_bytes.load(std::memory_order_relaxed);
    moe_log("total[%s]: miss=%llu bytes=%.1f MiB pread=%.0fms",
        tag,
        (unsigned long long) miss,
        mib_of((size_t) bytes),
        pread_ns / 1e6);
}

void llama_moe_slot_runtime::impl::release_protected_layer_locked() {
    if (protected_layer >= 0 && protected_layer < (int) layers.size()) {
        auto & previous = layers[(size_t) protected_layer];
        std::lock_guard<std::mutex> release(previous.mutex);
        if (previous.manager) {
            previous.manager->release_selected();
        } else {
            std::fill(previous.protected_experts.begin(), previous.protected_experts.end(), 0);
        }
        protected_layer = -1;
    }
}

void llama_moe_slot_runtime::impl::compute_partial_residency(uint32_t & res_num, uint32_t & res_den) const {
    res_num = 0;
    res_den = 0;
    for (const auto & st : layers) {
        if (!st.enabled || st.slab_released || st.window_width <= 0 ||
            st.window_width >= n_expert ||
            st.dsp_fastpath_ready.load(std::memory_order_acquire)) {
            continue;
        }
        int32_t backed = st.window_width;
        if (st.manager) {
            backed = st.manager->backed_slots();
        } else if (chunk_paging && pager) {
            const int32_t pl = chunk_paging_pl((size_t) (&st - layers.data()));
            if (pl >= 0) {
                backed = pager->resident_chunks_in_layer(pl) *
                         pager->slots_per_chunk();
            }
        }
        res_num += (uint32_t) std::max<int32_t>(0, std::min<int32_t>(backed, n_expert));
        res_den += (uint32_t) n_expert;
    }
}

void llama_moe_slot_runtime::impl::commit_step_transitions(const llama_moe::step_runtime_state & captured) {
    bool graph_gen_bumped = false;
    bool adaptive_changed = false;
    int32_t adaptive_new_depth = effective_lookahead_depth();

    // Phase 1: Residency- and utility-aware adaptive lookahead depth control.
    if (adaptive_lookahead.enabled() &&
        lookahead.enabled &&
        decode_window > 0 &&
        lookahead.window_mode &&
        !shared_decode_cache &&
        !direct_buft) {
        const uint64_t pf_pub_now = captured.pf_published_end;
        const uint32_t delta_pf_pub = (pf_pub_now >= adaptive_prev_pf_pub)
            ? (uint32_t) std::min<uint64_t>(pf_pub_now - adaptive_prev_pf_pub, UINT32_MAX)
            : 0u;
        adaptive_prev_pf_pub = pf_pub_now;

        llama_moe::adaptive_lookahead_decision dec{};
        if (captured.telemetry.prefill_rows > 0 && captured.telemetry.decode_layers == 0) {
            dec = adaptive_lookahead.on_prefill(
                captured.telemetry.prefill_rows, captured.telemetry.cleared_decode_layers);
        } else if (captured.telemetry.decode_layers > 0 && captured.telemetry.unique > 0) {
            llama_moe::adaptive_lookahead_sample sample{};
            sample.unique_experts = captured.telemetry.unique;
            sample.demand_misses  = captured.telemetry.misses;
            sample.pf_published   = delta_pf_pub;
            sample.pf_used        = captured.telemetry.pf_used;
            sample.residency_num  = captured.residency_num;
            sample.residency_den  = captured.residency_den;
            dec = adaptive_lookahead.observe_decode_step(sample);
        }

        if (dec.changed) {
            // Drain all in-flight lookahead tasks before mutating effective depth/read_n.
            lookahead.drain();
            adaptive_eff_depth.store(dec.new_depth, std::memory_order_release);
            lookahead.read_n = std::min(lookahead_configured_read_n, dec.new_depth);
            if (dec.new_depth <= 0 && managers_active()) {
                for (auto & st : layers) {
                    if (!st.manager) continue;
                    std::lock_guard<std::mutex> lk(st.mutex);
                    st.manager->set_hints({});
                }
            }
            adaptive_changed   = ((dec.prev_depth == 0) != (dec.new_depth == 0));
            adaptive_new_depth = dec.new_depth;
            moe_log("adaptive-lookahead: depth %d -> %d (reason=%s hit=%.1f%% self=%.1f%% pf_hit=%.1f%% saved=%.1f%% res=%.1f%% graph_flip=%d)",
                    (int) dec.prev_depth, (int) dec.new_depth, dec.reason,
                    dec.win_hit_pct, dec.win_self_hit_pct, dec.win_pf_hit_pct,
                    dec.win_pf_saved_share_pct, dec.residency_pct,
                    (int) adaptive_changed);

            // Stage-2 synergy: once lookahead converges to depth=0, no partial layer
            // benefits from CPU map_custom + lookahead; promote all eligible Stage-2
            // layers in the same graph flip so zero-repack slice resume covers 100%
            // of partial-resident layers without extra graph rebuilds.
            if (dec.new_depth == 0 &&
                env.dsp_slot_map_stage2 &&
                env.dsp_slot_map_stage2_streak > 0 &&
                env.dsp_slot_map_stage2_warm_promote &&
                stage2_n_tables > 0) {
                int32_t n_warm_prom = 0;
                for (auto & st : layers) {
                    if (!st.enabled || st.slab_released || !st.stage2_slot_table ||
                        !layer_stage2_window_meets_floor(st, /*check_backed=*/true)) {
                        continue;
                    }
                    // Also assert stage2_want_hot on already-hot layers so Phase 2
                    // cannot demote them in the same flip.
                    st.stage2_want_hot.store(true, std::memory_order_release);
                    st.stage2_miss_streak = 0;
                    if (!st.stage2_hot.load(std::memory_order_relaxed)) {
                        st.stage2_hot.store(true, std::memory_order_release);
                        mark_stage2_table_dirty(st);
                        ++n_warm_prom;
                    }
                }
                if (n_warm_prom > 0) {
                    ++stage2_graph_flips;
                    stage2_last_grad_step = stage2_decode_steps;
                    moe_log("dsp-slot-stage2: warm-promoted %d layer(s) as adaptive lookahead reached depth=0",
                            (int) n_warm_prom);
                }
            } else if (dec.prev_depth == 0 && dec.new_depth > 0 &&
                       env.dsp_slot_map_stage2 &&
                       env.dsp_slot_map_stage2_streak > 0 &&
                       stage2_n_tables > 0) {
                for (auto & st : layers) {
                    st.stage2_miss_streak = 0;
                }
            }
        }
    }

    // Phase 2: Stage-2 per-layer graduation/demotion transitions.
    if (env.dsp_slot_map_stage2 &&
        env.dsp_slot_map_stage2_streak > 0 &&
        stage2_n_tables > 0) {
        ++stage2_decode_steps;
        if (stage2_flip_pending.load(std::memory_order_acquire)) {
            int32_t n_grad = 0;
            int32_t n_demote = 0;
            for (const auto & st : layers) {
                if (!st.enabled || !st.stage2_slot_table) {
                    continue;
                }
                const bool is_hot   = st.stage2_hot.load(std::memory_order_relaxed);
                const bool want_hot = st.stage2_want_hot.load(std::memory_order_acquire);
                if (!is_hot && want_hot) {
                    ++n_grad;
                } else if (is_hot && !want_hot) {
                    ++n_demote;
                }
            }
            if (n_grad == 0 && n_demote == 0) {
                stage2_flip_pending.store(false, std::memory_order_release);
            } else {
                // Throttle graph rebuild flips (both graduations and demotions) so a decode
                // run triggers at most a handful of graph rebuilds instead of flipping on
                // every single step.
                const bool interval_ready =
                    adaptive_changed ||
                    (stage2_graph_flips == 0 && (n_grad >= 4 || stage2_decode_steps >= 16)) ||
                    (stage2_decode_steps - stage2_last_grad_step) >= 16;
                if (interval_ready) {
                    bool any_grad = false;
                    bool any_changed = false;
                    for (auto & st : layers) {
                        if (!st.enabled || !st.stage2_slot_table) {
                            continue;
                        }
                        const bool is_hot   = st.stage2_hot.load(std::memory_order_relaxed);
                        const bool want_hot = st.stage2_want_hot.load(std::memory_order_acquire);
                        if (is_hot && !want_hot) {
                            st.stage2_hot.store(false, std::memory_order_release);
                            st.stage2_hit_streak  = 0;
                            st.stage2_miss_streak = 0;
                            any_changed = true;
                        } else if (!is_hot && want_hot &&
                                   layer_stage2_window_meets_floor(st, /*check_backed=*/true)) {
                            st.stage2_hot.store(true, std::memory_order_release);
                            st.stage2_miss_streak = 0;
                            mark_stage2_table_dirty(st);
                            any_grad    = true;
                            any_changed = true;
                        } else if (!is_hot && want_hot) {
                            st.stage2_want_hot.store(false, std::memory_order_release);
                        }
                    }

                    if (any_grad && !adaptive_changed) {
                        // One-time drain ensures no in-flight background lookahead prefetch
                        // touches a newly graduated layer's slot manager or DSP slot table.
                        if (lookahead.enabled && adaptive_new_depth > 0) {
                            lookahead.drain();
                        }
                    }
                    if (any_changed) {
                        ++stage2_graph_flips;
                        stage2_last_grad_step = stage2_decode_steps;
                        dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
                        graph_gen_bumped = true;
                    }
                    stage2_flip_pending.store(false, std::memory_order_release);
                }
            }
        }
    }

    if (adaptive_changed && !graph_gen_bumped) {
        dsp_fastpath_gen.fetch_add(1, std::memory_order_release);
    }
    if (hot_cache_active) {
        maybe_save_hot_cache(/*force=*/false);
    }
}

void llama_moe_slot_runtime::impl::record_step_error(int layer, const std::string & msg) {
    record_step_error_cstr(layer, msg.empty() ? nullptr : msg.c_str());
}

void llama_moe_slot_runtime::impl::record_step_error_cstr(int layer, const char * msg) noexcept {
    const char * text = (msg && msg[0] != '\0') ? msg : "prefill/slot error";
    const bool first = !step_error_flag.exchange(true, std::memory_order_acq_rel);
    try {
        std::lock_guard<std::mutex> lk(step_error_mtx);
        if (step_error_msg.empty()) {
            step_error_msg = format("layer %d: %s", layer, text);
        }
    } catch (...) {
        // step_error_flag is already latched; never let OOM escape a noexcept barrier.
    }
    if (first) {
        try {
            moe_log("step-error: layer=%d what=%s", layer, text);
        } catch (...) {
        }
    }
}

bool llama_moe_slot_runtime::impl::layer_supports_negative_slot_id(int layer, bool partial_scatter) const noexcept {
    if (partial_scatter) {
        return true;
    }
    if (layer < 0 || (size_t) layer >= layers.size()) {
        return true;
    }
    const auto & st = layers[(size_t) layer];
    const ggml_tensor * wt = nullptr;
    if (!st.bindings.empty()) {
        wt = st.bindings.front().tensor;
    } else if (!st.dec_bindings.empty()) {
        wt = st.dec_bindings.front().tensor;
    }
    if (!wt || !wt->buffer) {
        return true;
    }
    if (ggml_backend_buffer_is_host(wt->buffer)) {
        return true;
    }
    const char * bname = ggml_backend_buffer_name(wt->buffer);
    return bname && std::strncmp(bname, "HTP", 3) == 0;
}

void llama_moe_slot_runtime::impl::write_error_slot_ids(int layer, ggml_tensor * tensor, bool partial_scatter) const noexcept {
    const int32_t value = layer_supports_negative_slot_id(layer, partial_scatter) ? -1 : 0;
    fill_i32_ids_noexcept(tensor, value);
}

void llama_moe_slot_runtime::impl::rollback_deferred_layer_locked(int layer) noexcept {
    if (layer < 0 || (size_t) layer >= deferred.size() || (size_t) layer >= layers.size()) {
        return;
    }
    auto & dlist = deferred[(size_t) layer];
    if (dlist.empty()) {
        return;
    }
    auto & st = layers[(size_t) layer];
    for (const auto & d : dlist) {
        if (d.slot >= 0 && (size_t) d.slot < st.slot_to_expert.size() &&
            st.slot_to_expert[(size_t) d.slot] == kSlotPending) {
            clear_legacy_pf_fresh(st, d.slot, false);
            st.slot_to_expert[(size_t) d.slot] = kSlotFree;
        }
    }
    dlist.clear();
}

void llama_moe_slot_runtime::impl::rollback_deferred_layer(int layer) noexcept {
    if (layer < 0 || (size_t) layer >= deferred.size() || (size_t) layer >= layers.size()) {
        return;
    }
    if (deferred[(size_t) layer].empty()) {
        return;
    }
    try {
        std::lock_guard<std::mutex> lk(layers[(size_t) layer].mutex);
        rollback_deferred_layer_locked(layer);
    } catch (...) {
    }
}

void llama_moe_slot_runtime::impl::rollback_unmanaged_pending_locked(
        int layer, layer_state & state,
        const std::vector<pending_install> & pending,
        bool window_mode) noexcept {
    // Zero-evict shared prefill routes via identity logical slots (slot == expert)
    // and never mutates Decode's slot_to_expert / expert_to_slot tables.
    const bool zero_evict_shared_prefill =
        !window_mode && pf_shared_routes_active && !state.dec_overlaps_prefill;
    if (!zero_evict_shared_prefill) {
        for (const auto & p : pending) {
            if (p.slot >= 0 && (size_t) p.slot < state.slot_to_expert.size()) {
                const int32_t cur = state.slot_to_expert[(size_t) p.slot];
                if (cur == p.expert || cur == kSlotPending) {
                    clear_legacy_pf_fresh(state, p.slot, false);
                    state.slot_to_expert[(size_t) p.slot] = kSlotFree;
                }
            }
            if (p.expert >= 0 && (size_t) p.expert < state.expert_to_slot.size() &&
                state.expert_to_slot[(size_t) p.expert] == p.slot) {
                state.expert_to_slot[(size_t) p.expert] = kSlotFree;
                mark_stage2_table_dirty(state);
            }
        }
    }
    rollback_deferred_layer_locked(layer);
    if (shared_decode_cache) {
        shared_decode_cache->clear();
    }
}

void llama_moe_slot_runtime::impl::discard_layer_transient_state(int layer) noexcept {
    if (layer < 0) {
        return;
    }
    try {
        rollback_deferred_layer(layer);
        if ((size_t) layer < phase_b_states.size()) {
            phase_b_states[(size_t) layer].active = false;
            phase_b_states[(size_t) layer].has_b  = false;
        }
        if ((size_t) layer < decode_split_states.size()) {
            abort_decode_split_layer(layer);
        }
    } catch (...) {
    }
}

void llama_moe_slot_runtime::handle_custom_op_exception(
        int layer, ggml_tensor * dst, bool partial_scatter,
        const char * op_name, const char * what) noexcept {
    if (!pimpl) {
        return;
    }
    const char * detail = (what && what[0] != '\0') ? what : "unknown exception";
    pimpl->record_step_error_cstr(layer, detail);
    pimpl->discard_layer_transient_state(layer);
    pimpl->write_error_slot_ids(layer, dst, partial_scatter);
    try {
        moe_log("%s: contained exception at layer=%d: %s",
                op_name ? op_name : "map_custom", layer, detail);
    } catch (...) {
    }
}

void llama_moe_slot_runtime::impl::clear_step_error() {
    step_error_flag.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lk(step_error_mtx);
    step_error_msg.clear();
}

bool llama_moe_slot_runtime::impl::has_step_error() const {
    return step_error_flag.load(std::memory_order_acquire);
}

std::string llama_moe_slot_runtime::impl::step_error_message() {
    std::lock_guard<std::mutex> lk(step_error_mtx);
    return step_error_msg;
}

bool llama_moe_slot_runtime::begin_graph_step(uint64_t epoch, int n_rows) {
    if (!pimpl) {
        return false;
    }
    pimpl->clear_step_error();
    pimpl->active_step_epoch = epoch;
    pimpl->active_step_n_rows.store(n_rows, std::memory_order_release);
    if (pimpl->full_resident_identity_active.load(std::memory_order_acquire)) {
        pimpl->prepare_pf_delta_for_graph(/*is_prefill=*/false, 0);
        return false;
    }
    const bool phase_window = pimpl->decode_window > 0 && n_rows <= pimpl->window_max_rows;
    pimpl->prepare_pf_delta_for_graph(/*is_prefill=*/!phase_window, n_rows);
    const bool s2_active = begin_stage2_step(n_rows);
    if (!s2_active) {
        pimpl->stage2_prev_step_active = false;
    }
    return s2_active;
}

bool llama_moe_slot_runtime::has_step_error() const {
    return pimpl && pimpl->has_step_error();
}

void llama_moe_slot_runtime::clear_step_error() {
    if (pimpl) {
        pimpl->clear_step_error();
    }
}

std::string llama_moe_slot_runtime::step_error_message() const {
    return pimpl ? pimpl->step_error_message() : std::string();
}

void llama_moe_slot_runtime::capture_step_state(llama_moe::step_runtime_state & out) {
    if (!pimpl) {
        return;
    }
    out.telemetry             = pimpl->step_telemetry;
    out.residency_num         = 0;
    out.residency_den         = 0;
    if (pimpl->adaptive_lookahead.enabled() && out.telemetry.decode_layers > 0 && out.telemetry.unique > 0) {
        pimpl->compute_partial_residency(out.residency_num, out.residency_den);
    }
    out.pf_published_end      = pimpl->lookahead.n_pred_published.load(std::memory_order_relaxed);
    out.touched               = out.telemetry.decode_layers > 0 ||
                                out.telemetry.prefill_rows > 0 ||
                                out.telemetry.cleared_decode_layers > 0;
    pimpl->reset_step_telemetry();
    pimpl->active_step_epoch  = 0;

    out.history.tokens.clear();
    out.history.experts.clear();
    out.history.l0_stride = 0;
    out.history.rows = 0;
    if (momentum_state && !momentum_state->pending_l0.empty() &&
        !momentum_state->cur_tokens.empty() && momentum_state->pending_l0_stride > 0) {
        out.history.tokens.swap(momentum_state->cur_tokens);
        out.history.experts.swap(momentum_state->pending_l0);
        out.history.l0_stride = momentum_state->pending_l0_stride;
        out.history.rows      = (int32_t) out.history.tokens.size();
        momentum_state->pending_l0_stride = 0;
    }
}

bool llama_moe_slot_runtime::finish_graph_step(
        uint64_t epoch, bool committed, llama_moe::step_runtime_state & captured) {
    (void) epoch;
    if (!pimpl) {
        return false;
    }
    if (momentum_state && !captured.history.experts.empty()) {
        if (committed && !captured.history.tokens.empty() && captured.history.l0_stride > 0) {
            const int32_t n_rows = (int32_t) captured.history.tokens.size();
            if ((size_t) n_rows * (size_t) captured.history.l0_stride == captured.history.experts.size()) {
                momentum_state->l0_lut.update_batch(
                    captured.history.tokens.data(),
                    captured.history.experts.data(),
                    n_rows,
                    captured.history.l0_stride);
            }
        }
        captured.history.tokens.clear();
        captured.history.experts.clear();
        captured.history.l0_stride = 0;
        captured.history.rows = 0;
        if (momentum_state->cur_tokens.empty() && momentum_state->cur_tokens.capacity() == 0) {
            momentum_state->cur_tokens.swap(captured.history.tokens);
        }
        if (momentum_state->pending_l0.empty() && momentum_state->pending_l0.capacity() == 0) {
            momentum_state->pending_l0.swap(captured.history.experts);
        }
    }
    if (committed) {
        pimpl->commit_step_transitions(captured);
    }
    return committed;
}

void llama_moe_slot_runtime::spec_feedback(int32_t n_accepted) {
    if (!pimpl->spec_demote_enabled) {
        for (auto & st : pimpl->layers) {
            if (!st.enabled) {
                continue;
            }
            std::lock_guard<std::mutex> lk(st.mutex);
            st.spec_miss_count = 0;
        }
        return;
    }
    if (n_accepted < 0) {
        return;
    }
    for (auto & st : pimpl->layers) {
        if (!st.enabled) {
            continue;
        }
        std::lock_guard<std::mutex> lk(st.mutex);
        const size_t n = st.spec_miss_count;
        st.spec_miss_count = 0;
        if (n == 0) {
            continue;
        }
        for (size_t i = 0; i < n; ++i) {
            if ((int32_t) st.spec_miss_min_row[i] <= n_accepted) {
                continue;
            }
            const int32_t expert = st.spec_miss_exp[i];
            if (expert < 0 || expert >= pimpl->n_expert) {
                continue;
            }
            if (st.manager) {
                st.manager->demote(expert);
            } else if ((size_t) expert < st.expert_to_slot.size()) {
                const int32_t slot = st.expert_to_slot[(size_t) expert];
                if (slot >= 0 && (size_t) slot < st.slot_age.size()) {
                    st.slot_age[(size_t) slot] = 0;
                }
            }
        }
    }
}

void llama_moe_slot_runtime::impl::process_record_and_log_layer(
        int layer, layer_state & state, const ggml_tensor * expert_ids, int n_unique,
        int32_t resident_at_lookup, bool window_mode, bool managed, const install_timing & timing) {
    const auto & experts = state.scratch_experts;
    const auto & requested = state.scratch_requested;
    auto & pending = state.scratch_pending;
    const bool decode = expert_ids->ne[1] == 1;
    // 命中率扫描：decode 记录整批的 E（真实用到）；prefill 只记**最后一个 token** 的 E
    // （用于判断 prefill 能否给 decode 留初始缓存）。
    if (sweep_fp) {
        if (decode) {
            auto & used = state.scratch_used;
            used.clear();
            if (used.capacity() < 32) {
                used.reserve(32);
            }
            for (int32_t e = 0; e < n_expert; ++e) {
                if (requested[e]) {
                    used.push_back(e);
                }
            }
            sweep_write(layer, used, sweep_pred[layer]);
        } else {
            sweep_write_prefill(layer, experts.data(),
                                       (int) expert_ids->ne[0], (int) expert_ids->ne[1]);
        }
    }

    const int n_tokens = (int) expert_ids->ne[1];
    const int n_used = (int) expert_ids->ne[0];
    const int n_miss = (int) pending.size();
    const int n_hit = n_unique - n_miss;
    demand_miss_sum.fetch_add((uint64_t) n_miss, std::memory_order_relaxed);
    // Count every layer and batch, including multi-token draft verification.
    // Periodic ubatch diagnostics sample batches and cannot establish this rate.
    if (window_mode) {
        window_unique += (uint64_t) n_unique;
        window_miss += (uint64_t) (managed ? n_unique - resident_at_lookup : n_miss);
    } else {
        bank_unique += (uint64_t) n_unique;
        bank_miss += (uint64_t) n_miss;
    }

    if (layer == first_moe_layer) {
        if (cur.n_layers > 0) {
            flush_ubatch(cur.n_tokens <= 1 ? "decode" : "prefill",
                cur.n_tokens <= 1 ? n_decode_step : n_prefill_ubatch);
        }
        if (n_tokens <= 1) {
            n_decode_step++;
            miss_per_layer_steps++;   // 每 decode 步一次（不是每层）
        } else {
            n_prefill_ubatch++;
        }
        cur.n_tokens = n_tokens;
        cur.n_used = n_used;
    }

    cur.n_layers++;
    cur.unique_sum += n_unique;
    cur.miss_sum += n_miss;
    cur.n_th = std::max(cur.n_th, timing.n_th);
    cur.pack_layers += state.pack_ok ? 1 : 0;
    cur.wall_ns += timing.wall_ns;
    cur.pread_sum_ns += timing.pread_sum_ns;
    cur.bytes += timing.bytes;
    cur.unit_total_sum_ns += timing.unit_total_sum_ns;
    cur.sum_layer_max_read_ns += timing.unit_total_max_ns;
    cur.sum_layer_max_pread_ns += timing.pread_seg_max_ns;
    cur.sum_layer_max_copy_ns += timing.copy_seg_max_ns;
    cur.pread_calls += timing.pread_calls;
    cur.pread_bytes += timing.pread_bytes;
    cur.copy_bytes += timing.copy_bytes;
    cur.units += timing.units;
    if (window_mode && n_tokens <= 1 && layer < (int) miss_per_layer.size()) {
        miss_per_layer[(size_t) layer] += (uint64_t) n_miss;
    }

    const uint64_t ubatch_idx = n_tokens <= 1 ? n_decode_step : n_prefill_ubatch;
    const bool sample_layer = (layer == first_moe_layer || layer == first_moe_layer + 1 ||
        layer == last_moe_layer / 2 || layer == last_moe_layer);
    if (ubatch_idx <= 2 && sample_layer && (n_miss > 0 || layer == first_moe_layer)) {
        moe_log("layer l=%d tok=%d used=%d unique=%d miss=%d hit=%d pack=%d nth=%d "
                "pread_wall=%.1fms pread_sum=%.1fms pread_max=%.1fms bytes=%.1fMiB par=%.2f",
            layer, n_tokens, n_used, n_unique, n_miss, n_hit,
            timing.pack ? 1 : 0, timing.n_th,
            llama_moe_slot_runtime::impl::ms_of(timing.wall_ns),
            llama_moe_slot_runtime::impl::ms_of(timing.pread_sum_ns),
            llama_moe_slot_runtime::impl::ms_of(timing.pread_max_ns),
            llama_moe_slot_runtime::impl::mib_of(timing.bytes),
            llama_moe_slot_runtime::impl::par_of(timing.pread_sum_ns, timing.wall_ns));
    }

    if (env.q4_io_timing && io_round_active && layer == last_moe_layer) {
        const int64_t round_wall = now_ns() - io_round_begin_ns;
        const q4_self_io self_end = q4_read_self_io();
        const uint64_t pread_calls = io_direct.pread_calls.load(std::memory_order_relaxed)
            - io_round_start_pread_calls;
        const uint64_t pread_bytes = io_direct.pread_bytes.load(std::memory_order_relaxed)
            - io_round_start_pread_bytes;
        const uint64_t copy_bytes = io_direct.copy_bytes.load(std::memory_order_relaxed)
            - io_round_start_copy_bytes;
        const uint64_t direct_ok = io_direct.direct_ok.load(std::memory_order_relaxed)
            - io_round_start_direct_ok;
        const uint64_t direct_fallback = io_direct.direct_fallback.load(std::memory_order_relaxed)
            - io_round_start_direct_fallback;
        const uint64_t all_bytes = io_bytes_all.load(std::memory_order_relaxed)
            - io_round_start_io_bytes;
        const uint64_t all_calls = io_calls_all.load(std::memory_order_relaxed)
            - io_round_start_io_calls;
        const bool self_ok = io_round_self_start.ok && self_end.ok;
        const uint64_t self_rchar = self_ok ? self_end.rchar - io_round_self_start.rchar : 0;
        const uint64_t self_read = self_ok ? self_end.read_bytes - io_round_self_start.read_bytes : 0;
        const uint64_t self_syscr = self_ok ? self_end.syscr - io_round_self_start.syscr : 0;
        moe_log("q4io-round schema=1 apk_sha=%s round=%llu kind=%s layers=%d wall_ns=%lld "
                "unit_total_sum_ns=%lld sum_max_read_ns=%lld sum_max_pread_ns=%lld sum_max_copy_ns=%lld "
                "syscalls=%llu bytes=%llu copy_bytes=%llu direct_ok=%llu direct_fallback=%llu "
                "self_io_ok=%d self_io_rchar=%llu self_io_read_bytes=%llu self_io_syscr=%llu "
                "io_bytes_all=%llu io_calls=%llu",
            env.q4_io_apk_sha.c_str(),
            (unsigned long long) (n_tokens <= 1 ? n_decode_step : n_prefill_ubatch),
            n_tokens <= 1 ? "decode" : "prefill", cur.n_layers,
            (long long) round_wall,
            (long long) cur.unit_total_sum_ns,
            (long long) cur.sum_layer_max_read_ns,
            (long long) cur.sum_layer_max_pread_ns,
            (long long) cur.sum_layer_max_copy_ns,
            (unsigned long long) pread_calls,
            (unsigned long long) pread_bytes,
            (unsigned long long) copy_bytes,
            (unsigned long long) direct_ok,
            (unsigned long long) direct_fallback,
            self_ok ? 1 : 0,
            (unsigned long long) self_rchar,
            (unsigned long long) self_read,
            (unsigned long long) self_syscr,
            (unsigned long long) all_bytes,
            (unsigned long long) all_calls);
        io_round_active = false;
    }

    if (layer == last_moe_layer - 1 && n_tokens > 8 &&
        (prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
         prefill_pf_submitted.load(std::memory_order_relaxed) > 0)) {
        moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu",
                n_tokens,
                (unsigned long long) prefill_ram_hits.load(std::memory_order_relaxed),
                (double) prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                (unsigned long long) prefill_pf_submitted.load(std::memory_order_relaxed),
                (unsigned long long) prefill_pf_hits.load(std::memory_order_relaxed));
    }
    if (layer == last_moe_layer) {
        const char * kind = n_tokens <= 1 ? "decode" : "prefill";
        const uint64_t idx = n_tokens <= 1 ? n_decode_step : n_prefill_ubatch;
        if (should_log_ubatch(n_tokens, idx)) {
            flush_ubatch(kind, idx);
        } else {
            cur = llama_moe_slot_runtime::impl::ubatch_acc{};
        }
        if (n_tokens > 8 && (prefill_ram_hits.load(std::memory_order_relaxed) > 0 ||
                             prefill_pf_submitted.load(std::memory_order_relaxed) > 0)) {
            moe_log("prefill-accel-chunk: tok=%d dec_ram_hits=%llu (%.1f MiB) pf_submitted=%llu pf_hits=%llu",
                    n_tokens,
                    (unsigned long long) prefill_ram_hits.load(std::memory_order_relaxed),
                    (double) prefill_ram_bytes.load(std::memory_order_relaxed) / (1024.0 * 1024.0),
                    (unsigned long long) prefill_pf_submitted.load(std::memory_order_relaxed),
                    (unsigned long long) prefill_pf_hits.load(std::memory_order_relaxed));
        }
        // 显式设置 MERGE_READS / MERGE_PREFETCH 时每步一行；默认关闭时零开销、零新行。
        log_merge_gate_step();
        if (idx == 8 || (idx > 8 && (idx % 8) == 0)) {
            log_io(kind);
        }
    }
}
