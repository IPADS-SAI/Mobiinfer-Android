// Chunk 分页器实现（backend 无关）。契约与状态机见 llama-moe-chunk-pager.h
// 与 exps/chunk-paging-20261119/DESIGN.md。

#include "llama-moe-chunk-pager.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace llama_moe {

namespace {
[[noreturn]] void fail(const std::string & msg) {
    throw std::invalid_argument("chunk_pager: " + msg);
}
} // namespace

int64_t chunk_pager::required_base_slots(const config & cfg) {
    // rows == 1 也走同一公式（单行仍需要 top_k 个 slot），与 runtime 的
    // chunk_required_base_slots() 同源。
    return chunk_required_base_slots(cfg.rows, cfg.n_expert_used, cfg.n_expert,
                                     cfg.prefetch_slots, cfg.live_union);
}

int32_t chunk_pager::base_chunks_for(const config & cfg, int32_t chunks_per_layer) {
    if (cfg.slots_per_chunk <= 0) {
        return 1;
    }
    int64_t chunks = chunk_base_chunks_for(cfg.slots_per_chunk, cfg.rows, cfg.n_expert_used,
                                           cfg.n_expert, cfg.prefetch_slots, cfg.live_union);
    // 不允许把整窗都当 base 推导：必须按 required_base_slots() 另行校验，
    // 装不下就让构造函数拒绝，而不是这里静默截断成"能放下多少算多少"。
    chunks = std::min<int64_t>(chunks, (int64_t) std::max(1, chunks_per_layer - 1));
    return (int32_t) chunks;
}

chunk_pager::chunk_pager(const config & cfg) {
    if (cfg.n_layers <= 0) fail("n_layers must be > 0");
    if (cfg.slots_per_layer <= 0) fail("slots_per_layer must be > 0");
    if (cfg.slots_per_chunk <= 0) fail("slots_per_chunk must be > 0");
    if (cfg.rows < 1) fail("rows must be >= 1");
    if (cfg.n_expert_used < 0) fail("n_expert_used must be >= 0");
    if (cfg.n_expert < 0) fail("n_expert must be >= 0");
    if (cfg.prefetch_slots < 0) fail("prefetch_slots must be >= 0");
    if (cfg.base_chunks < 0) fail("base_chunks must be >= 0 (0 = derive from rows)");
    if (cfg.max_resident_chunks < 0) fail("max_resident_chunks must be >= 0");
    if (cfg.hot_age < 0) fail("hot_age must be >= 0");
    if (cfg.grow_burst < 1) fail("grow_burst must be >= 1");
    if (cfg.grow_burst > 8) fail("grow_burst must be <= 8");
    if (cfg.grow_floor_kb < 0) fail("grow_floor_kb must be >= 0");

    n_layers_        = cfg.n_layers;
    slots_per_layer_ = cfg.slots_per_layer;
    slots_per_chunk_ = cfg.slots_per_chunk;
    chunks_per_layer_ = (cfg.slots_per_layer + cfg.slots_per_chunk - 1) / cfg.slots_per_chunk;
    grow_burst_      = cfg.grow_burst;
    max_resident_    = cfg.max_resident_chunks;
    hot_age_         = cfg.hot_age;
    grow_floor_kb_   = cfg.grow_floor_kb;
    memavail_kb_     = cfg.memavail_kb;

    // base chunk 数：显式值优先；0 = 按批宽自动推导（P1：投机解码）。
    base_chunks_ = cfg.base_chunks > 0 ? cfg.base_chunks
                                       : base_chunks_for(cfg, chunks_per_layer_);
    if (base_chunks_ < 1) fail("base_chunks must be >= 1");
    if ((int64_t) base_chunks_ * cfg.slots_per_chunk > cfg.slots_per_layer) {
        fail("base_chunks exceeds slots_per_layer");
    }
    if (base_chunks_ >= chunks_per_layer_ && chunks_per_layer_ > 1) {
        fail("base_chunks must leave at least one paged chunk");
    }
    // 每层 base 容量（slot）。b 个 chunk 是**连续**的 slot 段 [0, b*s)，最后一块
    // 可能比 slots_per_chunk 短（非整除几何），所以按页表求和而不是直接相乘。
    base_slots_ = 0;
    for (int32_t chunk = 0; chunk < base_chunks_; ++chunk) {
        const int32_t first = chunk * slots_per_chunk_;
        base_slots_ += std::min(slots_per_chunk_, slots_per_layer_ - first);
    }
    // base 容量必须真的装得下最坏并集 + 预读保留位。自动推导已保证（推导装不下
    // 时 base_chunks_for() 只能给到 chunks_per_layer-1，这里就会拒绝）；显式
    // base_chunks 也可能不够 —— 这里**拒绝**而不是静默降级成单行。
    // rows == 1 同样校验：单行请求的 top_k 个 slot 是硬需求，不能靠"窗口所有
    // slot 都是 backed"的旧假设（paging 下只有 base chunk 是 backed）。
    if (cfg.n_expert_used > 0) {
        const int64_t need = required_base_slots(cfg);
        if ((int64_t) base_slots_ < need) {
            fail("base capacity too small: slots_per_layer=" +
                 std::to_string(cfg.slots_per_layer) + " slots_per_chunk=" +
                 std::to_string(cfg.slots_per_chunk) + " base_chunks=" +
                 std::to_string(base_chunks_) + " gives " + std::to_string(base_slots_) +
                 " base slots but rows=" + std::to_string(cfg.rows) + " x top_k=" +
                 std::to_string(cfg.n_expert_used) + " + prefetch " +
                 std::to_string(cfg.live_union ? 0 : cfg.prefetch_slots) + " needs " + std::to_string(need));
        }
    }

    const int32_t base_total = base_chunks_ * n_layers_;
    if (max_resident_ != 0 && max_resident_ < base_total) {
        fail("max_resident_chunks below base chunk floor");
    }

    chunks_.assign((size_t) n_layers_ * (size_t) chunks_per_layer_, {});
    shortage_.assign((size_t) n_layers_, 0);
    miss_ema_.assign((size_t) n_layers_, 0.0);
    access_ema_.assign((size_t) n_layers_, 0.0);
    lower_miss_mem_.assign((size_t) n_layers_, 0.0);
    lower_chunks_mem_.assign((size_t) n_layers_, -1);
    obs_steps_.assign((size_t) n_layers_, 0);
    last_rebalance_step_.assign((size_t) n_layers_, -1);

    // base chunk 常驻，标记为 warm（未被访问过）。
    for (int32_t layer = 0; layer < n_layers_; ++layer) {
        for (int32_t chunk = 0; chunk < base_chunks_; ++chunk) {
            auto & c = chunks_[index(layer, chunk)];
            c.resident = true;
            resident_total_ += 1;
        }
    }
}

size_t chunk_pager::index(int32_t layer, int32_t chunk) const {
    return (size_t) layer * (size_t) chunks_per_layer_ + (size_t) chunk;
}

bool chunk_pager::valid_layer(int32_t layer) const {
    return layer >= 0 && layer < n_layers_;
}

bool chunk_pager::valid_chunk(int32_t chunk) const {
    return chunk >= 0 && chunk < chunks_per_layer_;
}

int32_t chunk_pager::chunk_of_slot(int32_t slot) const {
    if (slot < 0 || slot >= slots_per_layer_) fail("slot out of range");
    return slot / slots_per_chunk_;
}

int32_t chunk_pager::chunk_first_slot(int32_t chunk) const {
    if (!valid_chunk(chunk)) fail("chunk out of range");
    return chunk * slots_per_chunk_;
}

int32_t chunk_pager::chunk_slots(int32_t chunk) const {
    if (!valid_chunk(chunk)) fail("chunk out of range");
    const int32_t first = chunk_first_slot(chunk);
    return std::min(slots_per_chunk_, slots_per_layer_ - first);
}

bool chunk_pager::resident(int32_t layer, int32_t chunk) const {
    if (!valid_layer(layer) || !valid_chunk(chunk)) return false;
    return chunks_[index(layer, chunk)].resident;
}

chunk_pager::cls chunk_pager::class_of(int32_t layer, int32_t chunk, int64_t age) const {
    if (!valid_layer(layer) || !valid_chunk(chunk)) fail("layer/chunk out of range");
    if (age < 0) fail("age must be >= 0");
    const auto & c = chunks_[index(layer, chunk)];
    if (!c.resident) return cls::cold;
    if (c.protected_) return cls::hot;
    if (hot_age_ > 0 && c.last_age > 0 && age >= c.last_age && age - c.last_age <= hot_age_) {
        return cls::hot;
    }
    return cls::warm;
}

int32_t chunk_pager::resident_chunks_in_layer(int32_t layer) const {
    if (!valid_layer(layer)) fail("layer out of range");
    int32_t n = 0;
    for (int32_t chunk = 0; chunk < chunks_per_layer_; ++chunk) {
        if (chunks_[index(layer, chunk)].resident) ++n;
    }
    return n;
}

int32_t chunk_pager::absent_chunks_in_layer(int32_t layer) const {
    if (!valid_layer(layer)) fail("layer out of range");
    return chunks_per_layer_ - resident_chunks_in_layer(layer);
}

int32_t chunk_pager::pending_shortage(int32_t layer) const {
    if (!valid_layer(layer)) fail("layer out of range");
    return shortage_[(size_t) layer];
}

chunk_pager::chunk_info chunk_pager::info(int32_t layer, int32_t chunk, int64_t age) const {
    if (!valid_layer(layer) || !valid_chunk(chunk)) fail("layer/chunk out of range");
    if (age < 0) fail("age must be >= 0");
    const auto & c = chunks_[index(layer, chunk)];
    chunk_info out;
    out.resident   = c.resident;
    out.class_     = class_of(layer, chunk, age);
    out.base       = chunk < base_chunks_;
    out.protected_ = c.protected_;
    out.live_slots = c.live_slots;
    out.last_age   = c.last_age;
    out.first_slot = chunk_first_slot(chunk);
    out.n_slots    = chunk_slots(chunk);
    return out;
}

bool chunk_pager::can_free(int32_t layer, int32_t chunk, int64_t age) const {
    if (!valid_layer(layer) || !valid_chunk(chunk)) return false;
    if (age < 0) fail("age must be >= 0");
    if (chunk < base_chunks_) return false;
    const auto & c = chunks_[index(layer, chunk)];
    if (!c.resident) return false;
    if (c.protected_) return false;
    // 同一边界刚 alloc 的 chunk 不回收（防 alloc/free 抖动；review P1-6）。
    if (c.alloc_age == age) return false;
    return class_of(layer, chunk, age) != cls::hot;
}

bool chunk_pager::can_alloc(int32_t layer, int32_t chunk) const {
    if (!valid_layer(layer) || !valid_chunk(chunk)) return false;
    if (chunk < base_chunks_) return false;
    return !chunks_[index(layer, chunk)].resident;
}

bool chunk_pager::touch(int32_t layer, int32_t slot, int64_t age) {
    if (!valid_layer(layer)) fail("layer out of range");
    if (age < 0) fail("age must be >= 0");
    const int32_t chunk = chunk_of_slot(slot);
    auto & c = chunks_[index(layer, chunk)];
    if (!c.resident) return false;
    c.last_age = std::max(c.last_age, age);
    return true;
}

void chunk_pager::note_shortage(int32_t layer) {
    if (!valid_layer(layer)) fail("layer out of range");
    // 一次 shortage 信号按 grow_burst 记积压：tick 循环会连续 apply_alloc，
    // 直到积压清空 / ops_max / 时间上限 / 没有 absent。apply_alloc 每次消费 1。
    int32_t & s = shortage_[(size_t) layer];
    const int64_t want = (int64_t) s + (int64_t) grow_burst_;
    s = (int32_t) std::min<int64_t>(want, INT32_MAX);
}

void chunk_pager::set_protected(int32_t layer, int32_t chunk, bool on) {
    if (!valid_layer(layer) || !valid_chunk(chunk)) fail("layer/chunk out of range");
    auto & c = chunks_[index(layer, chunk)];
    if (on && !c.resident) fail("cannot protect an absent chunk");
    c.protected_ = on;
}

void chunk_pager::set_live_slots(int32_t layer, int32_t chunk, int32_t n) {
    if (!valid_layer(layer) || !valid_chunk(chunk)) fail("layer/chunk out of range");
    if (n < 0 || n > chunk_slots(chunk)) fail("live slot count out of range");
    auto & c = chunks_[index(layer, chunk)];
    if (!c.resident) {
        if (n != 0) fail("absent chunk cannot hold live slots");
        return;
    }
    c.live_slots = n;
}

void chunk_pager::set_budget(int32_t max_resident_chunks) {
    if (max_resident_chunks < 0) fail("budget must be >= 0");
    const int32_t base_total = base_chunks_ * n_layers_;
    if (max_resident_chunks != 0 && max_resident_chunks < base_total) {
        fail("budget below base chunk floor");
    }
    max_resident_ = max_resident_chunks;
    if (max_resident_ != 0 && resident_total_ >= max_resident_) {
        rebalance_pending_active_ = false;
        rebalance_pending_donor_  = -1;
        rebalance_pending_group_  = -1;
    }
}

void chunk_pager::set_hot_age(int64_t hot_age) {
    if (hot_age < 0) fail("hot_age must be >= 0");
    hot_age_ = hot_age;
}

void chunk_pager::set_evict_priority(std::vector<int32_t> priority) {
    if (!priority.empty() && (int32_t) priority.size() != n_layers_) {
        fail("evict_priority size must match n_layers");
    }
    evict_priority_ = std::move(priority);
}

void chunk_pager::set_elastic_eviction_config(const elastic_eviction_config & cfg) {
    if (cfg.min_floor_chunks < 0 || cfg.min_floor_chunks > chunks_per_layer_) {
        fail("elastic eviction min_floor_chunks out of range");
    }
    if (!cfg.resident_floor.empty() && (int32_t) cfg.resident_floor.size() != n_layers_) {
        fail("elastic eviction resident_floor size must match n_layers");
    }
    if (!cfg.compute_margin.empty() && (int32_t) cfg.compute_margin.size() != n_layers_) {
        fail("elastic eviction compute_margin size must match n_layers");
    }
    for (const int32_t floor : cfg.resident_floor) {
        if (floor < 0 || floor > chunks_per_layer_) {
            fail("elastic eviction resident_floor out of range");
        }
    }
    elastic_eviction_cfg_ = cfg;
}

void chunk_pager::set_rebalance_config(const rebalance_config & rcfg) {
    if (!std::isfinite(rcfg.ema_alpha) || rcfg.ema_alpha <= 0.0 || rcfg.ema_alpha > 1.0) {
        fail("rebalance ema_alpha must be in (0, 1]");
    }
    if (!std::isfinite(rcfg.hysteresis_ratio) || rcfg.hysteresis_ratio < 1.0) {
        fail("rebalance hysteresis_ratio must be >= 1.0");
    }
    if (!std::isfinite(rcfg.min_delta) || rcfg.min_delta < 0.0) {
        fail("rebalance min_delta must be >= 0.0");
    }
    if (!std::isfinite(rcfg.min_miss_rate_delta) || rcfg.min_miss_rate_delta < 0.0 || rcfg.min_miss_rate_delta > 1.0) {
        fail("rebalance min_miss_rate_delta must be in [0.0, 1.0]");
    }
    if (rcfg.warmup_steps < 1) {
        fail("rebalance warmup_steps must be >= 1");
    }
    if (rcfg.cooldown_steps < 0) {
        fail("rebalance cooldown_steps must be >= 0");
    }
    if (rcfg.global_cooldown_steps < 0) {
        fail("rebalance global_cooldown_steps must be >= 0");
    }
    if (rcfg.min_floor_chunks < 0 || rcfg.min_floor_chunks > chunks_per_layer_) {
        fail("rebalance min_floor_chunks out of range");
    }
    rebalance_cfg_ = rcfg;
    if (!rebalance_cfg_.enabled) {
        rebalance_pending_active_ = false;
        rebalance_pending_donor_  = -1;
        rebalance_pending_group_  = -1;
    }
}

void chunk_pager::set_layer_groups(std::vector<int32_t> groups) {
    if (!groups.empty() && (int32_t) groups.size() != n_layers_) {
        fail("layer_groups size must match n_layers");
    }
    layer_groups_ = std::move(groups);
}

int32_t chunk_pager::layer_group(int32_t layer) const {
    if (!valid_layer(layer)) fail("layer out of range");
    return layer_groups_.empty() ? 0 : layer_groups_[(size_t) layer];
}

int32_t chunk_pager::effective_rebalance_floor() const {
    if (rebalance_cfg_.min_floor_chunks > 0) {
        return std::max(base_chunks_, rebalance_cfg_.min_floor_chunks);
    }
    int32_t auto_floor = std::min<int32_t>(2, std::max<int32_t>(1, chunks_per_layer_ - 1));
    // Coarse 4-chunk non-uniform geometries (e.g. K=4 x 60 slots = 240,
    // budget >= 3 * n_layers) provision every layer with a 3-chunk floor plus
    // bonus 4th chunks on high-entropy layers. Stripping a 3-chunk layer down
    // to 2 chunks (-33% capacity in one step) drops it below the active working
    // set and triggers a multi-layer musical-chairs eviction ring. Keep the
    // donor floor at 3 chunks whenever resident_total_ >= 3 * n_layers_ (bonus
    // 4th chunks still migrate 4->3->4), and automatically relax back to 2
    // chunks if memory pressure shrinks resident_total_ below 3 * n_layers_.
    if (chunks_per_layer_ == 4 && n_layers_ > 0 &&
        (int64_t) resident_total_ >= 3LL * (int64_t) n_layers_) {
        auto_floor = 3;
    }
    return std::max(base_chunks_, auto_floor);
}

void chunk_pager::note_layer_access(int32_t layer, int32_t accessed, int32_t missed) {
    if (!valid_layer(layer)) fail("layer out of range");
    const int32_t eff_acc  = std::max<int32_t>(0, accessed);
    int32_t       eff_miss = std::max<int32_t>(0, missed);
    if (eff_acc > 0 && eff_miss > eff_acc) {
        eff_miss = eff_acc;
    }
    const int64_t step = ++obs_steps_[(size_t) layer];
    if (step > global_obs_step_) {
        global_obs_step_ = step;
    }
    if (step == 1) {
        miss_ema_[(size_t) layer]   = (double) eff_miss;
        access_ema_[(size_t) layer] = (double) eff_acc;
    } else {
        const double alpha = rebalance_cfg_.ema_alpha;
        miss_ema_[(size_t) layer]   = (1.0 - alpha) * miss_ema_[(size_t) layer] + alpha * (double) eff_miss;
        access_ema_[(size_t) layer] = (1.0 - alpha) * access_ema_[(size_t) layer] + alpha * (double) eff_acc;
        // Gently decay remembered pre-growth miss so long-horizon domain shifts re-adapt smoothly.
        if (lower_chunks_mem_[(size_t) layer] >= 0) {
            lower_miss_mem_[(size_t) layer] *= 0.996;
            if (lower_miss_mem_[(size_t) layer] < 1e-4) {
                lower_miss_mem_[(size_t) layer]   = 0.0;
                lower_chunks_mem_[(size_t) layer] = -1;
            }
        }
    }
}

void chunk_pager::note_rebalance_free(int32_t donor_layer, int64_t age) {
    if (!valid_layer(donor_layer)) fail("layer out of range");
    if (age < 0) fail("age must be >= 0");
    if (!rebalance_cfg_.enabled) return;
    last_rebalance_step_[(size_t) donor_layer] = obs_steps_[(size_t) donor_layer];
    rebalance_pending_active_ = true;
    rebalance_pending_donor_  = donor_layer;
    rebalance_pending_group_  = layer_group(donor_layer);
}

double chunk_pager::layer_miss_ema(int32_t layer) const {
    if (!valid_layer(layer)) fail("layer out of range");
    return miss_ema_[(size_t) layer];
}

double chunk_pager::layer_access_ema(int32_t layer) const {
    if (!valid_layer(layer)) fail("layer out of range");
    return access_ema_[(size_t) layer];
}

double chunk_pager::layer_hit_rate(int32_t layer) const {
    if (!valid_layer(layer)) fail("layer out of range");
    const double acc = access_ema_[(size_t) layer];
    if (acc <= 1e-9) return 1.0;
    const double hr = 1.0 - (miss_ema_[(size_t) layer] / acc);
    return std::clamp(hr, 0.0, 1.0);
}

int64_t chunk_pager::layer_obs_steps(int32_t layer) const {
    if (!valid_layer(layer)) fail("layer out of range");
    return obs_steps_[(size_t) layer];
}

bool chunk_pager::layer_in_cooldown(int32_t layer) const {
    const int64_t last = last_rebalance_step_[(size_t) layer];
    return last >= 0 && (obs_steps_[(size_t) layer] - last) < (int64_t) rebalance_cfg_.cooldown_steps;
}

int32_t chunk_pager::pick_donor_chunk(int32_t donor_layer, int64_t age) const {
    int32_t best_chunk = -1;
    for (int32_t chunk = base_chunks_; chunk < chunks_per_layer_; ++chunk) {
        if (!can_free(donor_layer, chunk, age)) continue;
        if (best_chunk < 0) {
            best_chunk = chunk;
            continue;
        }
        const auto & c = chunks_[index(donor_layer, chunk)];
        const auto & b = chunks_[index(donor_layer, best_chunk)];
        const bool c_empty = c.live_slots == 0;
        const bool b_empty = b.live_slots == 0;
        if (c_empty != b_empty) {
            if (c_empty) best_chunk = chunk;
            continue;
        }
        if (c.last_age != b.last_age) {
            if (c.last_age < b.last_age) best_chunk = chunk;
            continue;
        }
        // Tie-break: prefer highest chunk index to keep lower chunks compact.
        if (chunk > best_chunk) {
            best_chunk = chunk;
        }
    }
    return best_chunk;
}

bool chunk_pager::pick_rebalance_pair(int64_t age, const std::vector<int32_t> & skip_free_layers,
                                      int32_t & out_receiver, int32_t & out_donor,
                                      int32_t & out_donor_chunk) const {
    if (!rebalance_cfg_.enabled || rebalance_pending_active_) return false;
    if (!memavail_allows(0)) return false;
    if (last_global_rebalance_age_ == age) return false;
    if (last_global_rebalance_step_ >= 0 &&
        (global_obs_step_ - last_global_rebalance_step_) < (int64_t) rebalance_cfg_.global_cooldown_steps) {
        return false;
    }

    const int32_t eff_floor = effective_rebalance_floor();
    if (eff_floor >= chunks_per_layer_) return false;

    std::vector<int32_t> res_cnt((size_t) n_layers_, 0);
    for (int32_t l = 0; l < n_layers_; ++l) {
        res_cnt[(size_t) l] = resident_chunks_in_layer(l);
    }

    bool    found          = false;
    int32_t best_r         = -1;
    int32_t best_d         = -1;
    int32_t best_dc        = -1;
    double  best_score     = -1.0;
    double  best_r_miss    = -1.0;
    double  best_d_miss    = 0.0;
    int32_t best_d_res     = 0;

    for (int32_t r = 0; r < n_layers_; ++r) {
        if (res_cnt[(size_t) r] >= chunks_per_layer_) continue;
        if (obs_steps_[(size_t) r] < (int64_t) rebalance_cfg_.warmup_steps) continue;
        if (layer_in_cooldown(r)) continue;
        const double r_miss = miss_ema_[(size_t) r];
        const double eff_min_delta = std::max(
            rebalance_cfg_.min_delta,
            rebalance_cfg_.min_miss_rate_delta * access_ema_[(size_t) r]);
        if (r_miss < eff_min_delta) continue;
        const int32_t r_grp = layer_group(r);

        for (int32_t d = 0; d < n_layers_; ++d) {
            if (d == r) continue;
            if (layer_group(d) != r_grp) continue;
            if (res_cnt[(size_t) d] <= eff_floor) continue;
            if (obs_steps_[(size_t) d] < (int64_t) rebalance_cfg_.warmup_steps) continue;
            if (layer_in_cooldown(d)) continue;
            if (!skip_free_layers.empty() &&
                std::find(skip_free_layers.begin(), skip_free_layers.end(), d) != skip_free_layers.end()) {
                continue;
            }
            const double d_miss = miss_ema_[(size_t) d];
            if (r_miss < d_miss * rebalance_cfg_.hysteresis_ratio + eff_min_delta) {
                continue;
            }
            // Anti-cliff-swap memory: if shrinking donor `d` returns it to a chunk count where
            // we recently observed its pre-growth miss_ema, require the receiver to beat
            // 1.5x that remembered post-shrink cost + eff_min_delta (eliminating equal-layer
            // boundary oscillation while allowing genuine higher-miss shifts to re-adapt).
            if (lower_chunks_mem_[(size_t) d] == res_cnt[(size_t) d] - 1 &&
                r_miss < lower_miss_mem_[(size_t) d] * 1.5 + eff_min_delta) {
                continue;
            }
            const int32_t dc = pick_donor_chunk(d, age);
            if (dc < 0) continue;

            const double score = r_miss - d_miss;
            bool better = false;
            if (!found) {
                better = true;
            } else if (score != best_score) {
                better = score > best_score;
            } else if (r_miss != best_r_miss) {
                better = r_miss > best_r_miss;
            } else if (d_miss != best_d_miss) {
                better = d_miss < best_d_miss;
            } else if (res_cnt[(size_t) d] != best_d_res) {
                better = res_cnt[(size_t) d] > best_d_res;
            } else if (r != best_r) {
                better = r < best_r;
            } else if (d != best_d) {
                better = d < best_d;
            } else {
                better = dc > best_dc;
            }
            if (better) {
                found       = true;
                best_r      = r;
                best_d      = d;
                best_dc     = dc;
                best_score  = score;
                best_r_miss = r_miss;
                best_d_miss = d_miss;
                best_d_res  = res_cnt[(size_t) d];
            }
        }
    }
    if (!found) return false;
    out_receiver    = best_r;
    out_donor       = best_d;
    out_donor_chunk = best_dc;
    return true;
}

bool chunk_pager::pick_rebalance_alloc(int32_t & out_layer, int32_t & out_chunk) const {
    if (!rebalance_pending_active_) return false;
    bool    found          = false;
    int32_t best_r         = -1;
    bool    best_ready     = false;
    double  best_miss      = -1.0;
    int32_t best_resident  = INT32_MAX;

    for (int32_t r = 0; r < n_layers_; ++r) {
        if (r == rebalance_pending_donor_) continue;
        if (layer_group(r) != rebalance_pending_group_) continue;
        if (!has_absent(r)) continue;
        const bool    ready = !layer_in_cooldown(r);
        const double  m     = miss_ema_[(size_t) r];
        const int32_t res   = resident_chunks_in_layer(r);
        bool better = false;
        if (!found) {
            better = true;
        } else if (ready != best_ready) {
            better = ready;
        } else if (m != best_miss) {
            better = m > best_miss;
        } else if (res != best_resident) {
            better = res < best_resident;
        } else {
            better = r < best_r;
        }
        if (better) {
            found         = true;
            best_r        = r;
            best_ready    = ready;
            best_miss     = m;
            best_resident = res;
        }
    }
    if (!found) return false;
    for (int32_t chunk = base_chunks_; chunk < chunks_per_layer_; ++chunk) {
        if (!chunks_[index(best_r, chunk)].resident) {
            out_layer = best_r;
            out_chunk = chunk;
            return true;
        }
    }
    return false;
}

bool chunk_pager::has_rebalance_candidate(int64_t age, const std::vector<int32_t> & skip_free_layers) const {
    if (!rebalance_cfg_.enabled || age < 0) return false;
    if (over_budget()) return false;
    const bool budget_full = max_resident_ != 0 && resident_total_ >= max_resident_;
    if (!budget_full && rebalance_pending_active_) {
        int32_t rl = -1, rc = -1;
        return memavail_allows(0) && pick_rebalance_alloc(rl, rc);
    }
    if (budget_full) {
        int32_t rl = -1, dl = -1, dc = -1;
        return pick_rebalance_pair(age, skip_free_layers, rl, dl, dc);
    }
    return false;
}

bool chunk_pager::over_budget() const {
    return max_resident_ != 0 && resident_total_ > max_resident_;
}

int32_t chunk_pager::auto_pressure_floor() const {
    if (n_layers_ <= 0 || max_resident_ <= 0) {
        return base_chunks_;
    }
    const int32_t max_non_full = std::max(base_chunks_, chunks_per_layer_ - 1);
    return std::clamp(max_resident_ / n_layers_, base_chunks_, max_non_full);
}

int32_t chunk_pager::configured_pressure_floor(int32_t layer) const {
    if (!valid_layer(layer)) fail("layer out of range");
    int32_t floor = elastic_eviction_cfg_.min_floor_chunks > 0
            ? elastic_eviction_cfg_.min_floor_chunks
            : auto_pressure_floor();
    if (!elastic_eviction_cfg_.resident_floor.empty() &&
        elastic_eviction_cfg_.resident_floor[(size_t) layer] > 0) {
        floor = elastic_eviction_cfg_.resident_floor[(size_t) layer];
    }
    return std::clamp(floor, base_chunks_, chunks_per_layer_);
}

bool chunk_pager::pressure_floors_fit_budget() const {
    if (max_resident_ <= 0) {
        return false;
    }
    int64_t floor_total = 0;
    for (int32_t layer = 0; layer < n_layers_; ++layer) {
        floor_total += configured_pressure_floor(layer);
        if (floor_total > max_resident_) {
            return false;
        }
    }
    return true;
}

int32_t chunk_pager::effective_pressure_floor(int32_t layer) const {
    if (!valid_layer(layer)) fail("layer out of range");
    if (!pressure_floors_fit_budget()) {
        return base_chunks_;
    }
    return configured_pressure_floor(layer);
}

bool chunk_pager::has_absent(int32_t layer) const {
    for (int32_t chunk = base_chunks_; chunk < chunks_per_layer_; ++chunk) {
        if (!chunks_[index(layer, chunk)].resident) return true;
    }
    return false;
}

bool chunk_pager::pick_free(int64_t age, int32_t & out_layer, int32_t & out_chunk,
                            const std::vector<int32_t> & skip_layers,
                            bool pressure) const {
    // 候选：can_free() 为真（常驻、非 base、非 protected、非 hot，且非同一 age 刚分配）。
    // 非压力路径沿用原全序：可选 evict_priority（降序 + 高 chunk 优先）→ 空 chunk 优先
    // → last_age 最小（最老）→ (layer, chunk) 升序。
    // 压力收缩路径（over_budget）：先保护层下限（若下限总和可满足目标预算且存在高于
    // 下限的可回收候选，否则回退至 base_chunks_ 保证可推进），再按常驻深度降序 → 可选
    // compute_margin 降序 → 可选 evict_priority 降序 →（有权重/裕度时高 chunk 优先保持
    // 紧凑）→ 空 chunk → 最老 → (layer, chunk) 升序。比较为严格全序，完全确定性。
    const bool has_prio   = evict_priority_.size() == (size_t) n_layers_;
    const bool has_margin = elastic_eviction_cfg_.compute_margin.size() == (size_t) n_layers_;

    std::vector<int32_t> resident_cnt;
    if (pressure) {
        resident_cnt.resize((size_t) n_layers_);
        for (int32_t l = 0; l < n_layers_; ++l) {
            resident_cnt[(size_t) l] = resident_chunks_in_layer(l);
        }
    }

    auto better = [&](const chunk_state & a, int32_t al, int32_t ac,
                      const chunk_state & b, int32_t bl, int32_t bc) {
        if (pressure) {
            const int32_t ra = resident_cnt[(size_t) al];
            const int32_t rb = resident_cnt[(size_t) bl];
            if (ra != rb) return ra > rb;
            if (has_margin) {
                const int32_t ma = elastic_eviction_cfg_.compute_margin[(size_t) al];
                const int32_t mb = elastic_eviction_cfg_.compute_margin[(size_t) bl];
                if (ma != mb) return ma > mb;
            }
            if (has_prio) {
                const int32_t pa = evict_priority_[(size_t) al];
                const int32_t pb = evict_priority_[(size_t) bl];
                if (pa != pb) return pa > pb;
            }
            if (has_margin || has_prio) {
                if (ac != bc) return ac > bc;
            }
        } else if (has_prio) {
            const int32_t pa = evict_priority_[(size_t) al];
            const int32_t pb = evict_priority_[(size_t) bl];
            if (pa != pb) return pa > pb;
            if (ac != bc) return ac > bc;
        }
        const bool a_empty = a.live_slots == 0;
        const bool b_empty = b.live_slots == 0;
        if (a_empty != b_empty) return a_empty;
        if (a.last_age != b.last_age) return a.last_age < b.last_age;
        if (al != bl) return al < bl;
        return ac < bc;
    };

    auto scan = [&](bool enforce_floor) -> bool {
        bool    found      = false;
        int32_t best_layer = -1;
        int32_t best_chunk = -1;
        for (int32_t layer = 0; layer < n_layers_; ++layer) {
            if (enforce_floor && resident_cnt[(size_t) layer] <= configured_pressure_floor(layer)) {
                continue;
            }
            if (!skip_layers.empty() &&
                std::find(skip_layers.begin(), skip_layers.end(), layer) != skip_layers.end()) {
                continue;
            }
            for (int32_t chunk = base_chunks_; chunk < chunks_per_layer_; ++chunk) {
                if (!can_free(layer, chunk, age)) continue;
                if (!found) {
                    found      = true;
                    best_layer = layer;
                    best_chunk = chunk;
                    continue;
                }
                const auto & c = chunks_[index(layer, chunk)];
                const auto & b = chunks_[index(best_layer, best_chunk)];
                if (better(c, layer, chunk, b, best_layer, best_chunk)) {
                    best_layer = layer;
                    best_chunk = chunk;
                }
            }
        }
        out_layer = best_layer;
        out_chunk = best_chunk;
        return found;
    };

    if (pressure && pressure_floors_fit_budget()) {
        if (scan(/*enforce_floor=*/true)) {
            return true;
        }
    }
    return scan(/*enforce_floor=*/false);
}

bool chunk_pager::pick_alloc(int32_t & out_layer, int32_t & out_chunk, bool by_shortage) const {
    // 优先 shortage 最大者，或（headroom 增长时）常驻最少者；并列取小层号。
    // 再取该层最小的 absent chunk。
    bool found = false;
    int32_t best_layer = -1;
    int32_t best_shortage = 0;
    int32_t best_resident = 0;
    for (int32_t layer = 0; layer < n_layers_; ++layer) {
        if (!has_absent(layer)) continue;
        const int32_t resident = resident_chunks_in_layer(layer);
        if (by_shortage) {
            const int32_t s = shortage_[(size_t) layer];
            if (s <= 0) continue;
            if (!found || s > best_shortage) {
                found = true;
                best_layer = layer;
                best_shortage = s;
            }
        } else {
            if (!found || resident < best_resident) {
                found = true;
                best_layer = layer;
                best_resident = resident;
            }
        }
    }
    if (!found) return false;
    for (int32_t chunk = base_chunks_; chunk < chunks_per_layer_; ++chunk) {
        if (!chunks_[index(best_layer, chunk)].resident) {
            out_layer = best_layer;
            out_chunk = chunk;
            return true;
        }
    }
    return false;
}

bool chunk_pager::has_absent_any() const {
    for (int32_t layer = 0; layer < n_layers_; ++layer) {
        if (has_absent(layer)) return true;
    }
    return false;
}

bool chunk_pager::has_alloc_target() const {
    for (int32_t layer = 0; layer < n_layers_; ++layer) {
        if (shortage_[(size_t) layer] > 0 && has_absent(layer)) return true;
    }
    return false;
}

void chunk_pager::set_memavail_kb(int64_t kb) {
    memavail_kb_ = kb;
}

void chunk_pager::set_grow_floor_kb(int64_t kb) {
    if (kb < 0) fail("grow_floor_kb must be >= 0");
    grow_floor_kb_ = kb;
    // headroom 增长的"富余"门限就是 grow_floor：内存高于它才允许主动长。
    // 0 = 关闭 headroom 增长（旧行为）。shrink_low 固定取 0：headroom 分支
    // 只用来判断"够不够富余到可以主动长"，释放方向由 pressure_step 的
    // decide() 统一负责，这里不重复判。
    headroom_wm_.grow_high_kb = kb;
    headroom_wm_.shrink_low_kb = 0;
    headroom_wm_.grow_needs_shortage = false;
}

bool chunk_pager::memavail_allows(int64_t need_kb) const {
    // 门限关闭（0）或内存未知（INT64_MIN）→ 不施加门限：这是"默认行为不变"的保证。
    if (grow_floor_kb_ <= 0 || memavail_kb_ == INT64_MIN) return true;
    // 未知的负值一律当"紧张"处理（fail-safe：宁可不长，也不要 OOM）。
    if (memavail_kb_ < 0) return false;
    if (need_kb < 0) need_kb = 0;
    return memavail_kb_ - need_kb >= grow_floor_kb_;
}

chunk_pager::decision chunk_pager::decide(const decide_input & in, const watermarks & wm) {
    decision d;
    d.dir = in.last_dir;

    // 1) 内存未知 → 不动。fail-safe：不知道水位时不要主动改映射。
    if (in.memavail_kb == INT64_MIN || in.memavail_kb < 0) {
        d.v = verdict::hold;
        d.why = reason::none;
        return d;
    }

    // 释放阈值：watermark 与外部覆盖取更**激进**的那个（更高的下限 = 更早释放）。
    int64_t low_kb = wm.shrink_low_kb;
    if (in.override_low_kb > low_kb) low_kb = in.override_low_kb;

    // 2) 内存低于下限 → 释放，**不看 shortage**。先于增长判定，
    //    否则会出现"同一个边界里一边分配一边回收"。
    //    base 保护：常驻已经只剩 base 时无 chunk 可收，直接 hold。
    if (in.memavail_kb < low_kb) {
        if (in.resident <= in.base_total) {
            d.v = verdict::hold;
            d.why = reason::none;
            d.dir = 0;
            return d;
        }
        d.v = verdict::free_one;
        d.why = reason::shrink_lowmem;
        d.dir = -1;
        return d;
    }

    // 3) 内存富余 → 增长。预算满时不长（不是不回收：腾位置只在规则 2 做）。
    const bool budget_full = in.budget != 0 && in.resident >= in.budget;
    if (in.memavail_kb > wm.grow_high_kb && in.can_grow && !budget_full) {
        if (in.shortage_sum > 0) {
            d.v = verdict::grow_one;
            d.why = reason::grow_shortage;
            d.dir = 1;
            return d;
        }
        if (!wm.grow_needs_shortage) {
            d.v = verdict::grow_one;
            d.why = reason::grow_headroom;
            d.dir = 1;
            return d;
        }
    }

    // 4) 滞回带（或本可增长但没有目标 / 有短缺但内存不够富余）→ 不动，方向沿用。
    d.v = verdict::hold;
    d.why = reason::hold_hysteresis;
    return d;
}

chunk_pager::action chunk_pager::next(int64_t age, const std::vector<int32_t> & skip_free_layers) const {
    if (age < 0) fail("age must be >= 0");
    action a;
    a.memavail_kb = memavail_kb_ == INT64_MIN ? -1 : memavail_kb_;

    // 1) 超预算：先回收，绝不无界增长。
    if (over_budget()) {
        if (pick_free(age, a.layer, a.chunk, skip_free_layers, /*pressure=*/true)) a.k = kind::free;
        return a;
    }

    // 2) 增长：预算未满时，两条增长路径**并列**判定，都受 decide() 的内存门限管辖。
    //
    //    这里曾有一个结构缺陷（pager-fairness-sim 实验 C1）：headroom 分支原本写在
    //    `if (!shortage)` 之内，于是只要**任何**一层有 shortage（热层永远有），
    //    公平抬升就永远不可达 —— 结果"总数 157/160 看着快满窗，却有层停在 base"，
    //    且 200 token 后零改善。公平抬升本来就不该依赖"没有 shortage"，故移出。
    //
    //    仍然受门限约束（不能变成无脑长满）：
    //      shortage 路径 → memavail_allows(0)（沿用原语义：门限关=恒真）
    //      headroom 路径 → decide() 的 grow_high 判定
    bool short_any = false;
    for (int32_t s : shortage_) short_any = short_any || s > 0;
    const bool budget_full = max_resident_ != 0 && resident_total_ >= max_resident_;
    if (!budget_full && rebalance_pending_active_) {
        if (memavail_allows(0) && pick_rebalance_alloc(a.layer, a.chunk)) {
            a.k = kind::alloc;
            a.why = reason::rebalance_alloc;
            return a;
        }
    }
    if (!budget_full) {
        // 2a) 有短缺：优先喂最缺的层（by_shortage=true）。
        if (short_any && memavail_allows(0) &&
            pick_alloc(a.layer, a.chunk, /*by_shortage=*/true)) {
            a.k = kind::alloc;
            a.why = reason::shortage;
            return a;
        }
        // 2b) 公平抬升（P2，默认关闭）：无论有没有 shortage，只要内存富余就照顾
        //     **常驻最少**的层。故意用独立的 decide_input（shortage_sum=0）：
        //     走的是 grow_headroom 分支，不与 shortage 抢配额。
        if (headroom_wm_.valid() && headroom_wm_.grow_high_kb > 0) {
            decide_input di;
            di.memavail_kb = memavail_kb_;
            di.shortage_sum = 0;
            di.resident = resident_total_;
            di.budget = max_resident_;
            di.base_total = base_chunks_ * n_layers_;
            di.can_grow = has_absent_any();
            const auto d = decide(di, headroom_wm_);
            if (d.v == verdict::grow_one && pick_alloc(a.layer, a.chunk, /*by_shortage=*/false)) {
                a.k = kind::alloc;
                a.why = reason::headroom;
                return a;
            }
        }
    }

    // 3) Online miss-rate-driven asymmetric W_l rebalancing at full budget:
    //    replaces both the static evict_priority freeze and unthrottled budget-full churn
    //    with hysteresis-, cooldown-, floor-, and quant-group-guarded donor->receiver moves.
    if (budget_full && rebalance_cfg_.enabled) {
        int32_t recv_layer  = -1;
        int32_t donor_layer = -1;
        int32_t donor_chunk = -1;
        if (pick_rebalance_pair(age, skip_free_layers, recv_layer, donor_layer, donor_chunk)) {
            a.k     = kind::free;
            a.layer = donor_layer;
            a.chunk = donor_chunk;
            a.why   = reason::rebalance_free;
        }
        return a;
    }

    // 4) 没有可分配目标（shortage 只落在已满层，或全窗已满）时，腾位置没有去处：不回收。
    // 否则会白丢一个 chunk 的 slots_per_chunk 个专家，且下一次 next() 仍无法 alloc
    // （review V12 的全窗已满情形 + V12b 的"有 absent 但无 shortage"情形）。
    if (!has_alloc_target()) return a;

    // 5) 预算已满 / 内存紧张时才走"free 腾位置"。**内存紧张时不要腾位置**：腾位是为了
    // 紧接着 alloc，而 alloc 已被内存门限挡住 → 只会白丢一个 chunk 的专家。
    // 当启用了熵感知驱逐优先级（evict_priority_）且未开启在线重平衡时，保留原有满预算冻结语义；
    // 压力超预算（步骤 1）仍按 evict_priority 从最冷层开始回收，压力缓解后（步骤 2）仍可按需恢复。
    if (budget_full && evict_priority_.size() == (size_t) n_layers_) {
        return a;
    }
    if (budget_full && memavail_allows(0) &&
        pick_free(age, a.layer, a.chunk, skip_free_layers, /*pressure=*/false)) {
        a.k = kind::free;
        return a;
    }
    return a;
}

void chunk_pager::apply_alloc(int32_t layer, int32_t chunk, int64_t age) {
    if (!valid_layer(layer) || !valid_chunk(chunk)) fail("layer/chunk out of range");
    if (age < 0) fail("age must be >= 0");
    auto & c = chunks_[index(layer, chunk)];
    if (c.resident) fail("alloc on a resident chunk");
    // 诊断：预算已满还提交 alloc = runtime 违约（不改变接受行为，只记账）。
    if (max_resident_ != 0 && resident_total_ >= max_resident_) ++stats_.alloc_rejected_budget;
    c.resident    = true;
    c.live_slots  = 0;
    c.last_age    = age;
    c.alloc_age   = age;
    c.protected_  = false;
    ++resident_total_;
    if (shortage_[(size_t) layer] > 0) --shortage_[(size_t) layer];
    if (rebalance_pending_active_) {
        // Remember this layer's pre-growth miss_ema at (new_res - 1) chunks to prevent cliff-swap ping-pong.
        const int32_t prev_res = resident_chunks_in_layer(layer) - 1;
        lower_chunks_mem_[(size_t) layer] = prev_res;
        lower_miss_mem_[(size_t) layer]   = miss_ema_[(size_t) layer];
        rebalance_pending_active_   = false;
        rebalance_pending_donor_    = -1;
        rebalance_pending_group_    = -1;
        last_rebalance_step_[(size_t) layer] = obs_steps_[(size_t) layer];
        last_global_rebalance_step_ = global_obs_step_;
        last_global_rebalance_age_  = age;
        ++stats_.rebalance_moves;
    }
    ++stats_.allocs;
}

void chunk_pager::apply_free(int32_t layer, int32_t chunk) {
    if (!valid_layer(layer) || !valid_chunk(chunk)) fail("layer/chunk out of range");
    if (chunk < base_chunks_) fail("base chunk is not reclaimable");
    auto & c = chunks_[index(layer, chunk)];
    if (!c.resident) fail("free on an absent chunk");
    if (c.protected_) fail("free on a protected chunk");
    if (over_budget()) ++stats_.frees_while_over_budget; // 压力路径：先记账
    c.resident   = false;
    c.live_slots = 0;
    c.protected_ = false;
    c.last_age   = 0;
    c.alloc_age  = -1;
    --resident_total_;
    ++stats_.frees;
}

void chunk_pager::apply_free(int32_t layer, int32_t chunk, int64_t age) {
    if (!valid_layer(layer) || !valid_chunk(chunk)) fail("layer/chunk out of range");
    if (age < 0) fail("age must be >= 0");
    if (chunk < base_chunks_) fail("base chunk is not reclaimable");
    const auto & c = chunks_[index(layer, chunk)];
    if (!c.resident) fail("free on an absent chunk");
    if (c.protected_) fail("free on a protected chunk");
    if (c.alloc_age == age) fail("free on a chunk allocated at the same age");
    if (class_of(layer, chunk, age) == cls::hot) fail("free on a hot chunk");
    apply_free(layer, chunk); // 上述检查已全部通过；复用 2 参版本的提交路径
}

void chunk_pager::apply_free(int32_t layer, int32_t chunk, int64_t age, reason why) {
    apply_free(layer, chunk, age);
    if (why == reason::rebalance_free) {
        note_rebalance_free(layer, age);
    }
}

} // namespace llama_moe
