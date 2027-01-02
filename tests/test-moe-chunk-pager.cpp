// Host test: chunk pager (backend-agnostic). 见 exps/chunk-paging-20261119/DESIGN.md。
//
// 覆盖：
//   G  几何/页表：chunk = 连续 slot 段、非法几何拒绝、base chunk 常驻
//   T  三类迁移：touch → hot（hot_age 内）/ warm（超龄）/ cold（absent）
//   A  alloc：shortage → 一次一个 alloc；预算满 → 先 free 腾位；shortage 消耗
//   F  free：空 chunk 优先 → 最老 → 层/组序；base / protected / hot 永不回收
//   B  预算：set_budget 收缩后逐个 free 到上限；低于 base 拒绝
//   S  trace 查询：每层常驻/缺失 chunk 数、pending_shortage、chunk_info
//      （last_age / live_slots / class / base / protected / 页表段）
//   D  确定性：同输入两次运行 trace 完全一致；并列一律按 (layer, chunk) 升序
//   E  边界/失败：未 apply 的 next() 幂等、apply_alloc 清 shortage、apply_free
//      拒绝 base/absent/protected/hot、预算低于 base floor、chunk_of_slot 越界
//   J  防抖动（review P1-6）：同一 age（同一边界）刚 apply_alloc 的空 chunk 不被
//      优先回收；唯一候选都是同 age 新块时 next() 返回 none；边界推进后才可回收
//   V  shortage 但无 absent（review V12）：全窗已满时 next() 不回收（腾位置无意义）；
//      部分层有 absent + 预算满时仍按"free 腾位 → 下次 alloc"工作（防回归）
//   W  无 alloc 目标（review V12b）：shortage 只在已满层、另有 absent 但 shortage=0 时
//      next() 不回收；该层也 note_shortage 后恢复"free 腾位 → alloc"
//   L  真实尺寸模拟：40 层 × 8 chunk × 200 token（W80/per10/base1），budget=0 与
//      budget=40 两档；每边界 ≤1 动作、增长阶梯、账本一致、miss 递减、
//      压力收紧逐 chunk 回落到 base floor、无状态泄漏
//   R  fixed-seed 1e5 随机操作 + 不变量（base 常驻、resident ≤ budget、
//      class cold ⇔ absent、hot/protected 不被 free、one action per next）
//   K1 88-slot 窗口（K=8：cache80 + prefetch8）+ chunk=10（88/10 非整除）：
//      构造必须明确拒绝（不能静默截断成 8 chunk 而让 slot 80..87 越界）；
//      对照 80/10 旧窗口不回归
//   K2 88-slot 窗口 + chunk=11（88/11 = 8 chunk，满宽）：页表全覆盖 0..87、
//      prefetch 区 slot 80..87 落在 chunk 7（77..87）、touch/alloc/free/预算/
//      有界 token 循环均正常；全窗填满后不再增长/回收
#include "../src/llama-moe-chunk-pager.h"
#include "../src/llama-moe-paging-pressure.h"
#include "../src/llama-moe-progressive-boot.h"
#include "../src/llama-moe-shared-pf-pool.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <stdexcept>
#include <string>
#include <vector>

using namespace llama_moe;

static int g_failures = 0;
static const char * g_case = "";

#define SECTION(name) do { \
    g_case = (name); \
    std::fprintf(stderr, "[case] %s\n", g_case); \
} while (0)

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d (%s) %s\n", __FILE__, __LINE__, g_case, #cond); \
        ++g_failures; \
    } \
} while (0)

#define CHECK_THROWS(expr) do { \
    bool threw = false; \
    try { expr; } catch (const std::invalid_argument &) { threw = true; } \
    if (!threw) { \
        std::fprintf(stderr, "[FAIL] %s:%d (%s) expected throw: %s\n", __FILE__, __LINE__, g_case, #expr); \
        ++g_failures; \
    } \
} while (0)

static chunk_pager::config cfg(int32_t layers = 2, int32_t width = 80, int32_t per = 10,
                               int32_t budget = 0, int64_t hot_age = 0) {
    chunk_pager::config c;
    c.n_layers = layers;
    c.slots_per_layer = width;
    c.slots_per_chunk = per;
    c.max_resident_chunks = budget;
    c.hot_age = hot_age;
    c.base_chunks = 1;
    return c;
}

static void expect_action(const chunk_pager::action & a, chunk_pager::kind k,
                          int32_t layer, int32_t chunk) {
    CHECK(a.k == k);
    CHECK(a.layer == layer);
    CHECK(a.chunk == chunk);
}

// ── G：几何 / 页表 / base ────────────────────────────────────────────────────
static void test_geometry() {
    SECTION("G: geometry + page table");
    // Auto-selection (LLAMA_MOE_CHUNK_PAGING unset) must reject geometries that
    // the hard validation would otherwise throw on. W80 + default 11 slots is
    // 88 / 11 = 8 peers; a legacy K8_BACKINGS=4 must fall back to the per-layer
    // window instead of failing context creation (review P1).
    CHECK(chunk_geometry_matches_k8(88, 11, 8));
    CHECK(!chunk_geometry_matches_k8(88, 11, 4));
    CHECK(!chunk_geometry_matches_k8(88, 10, 8));   // not divisible
    CHECK(!chunk_geometry_matches_k8(88, 22, 8));   // 4 chunks != K
    CHECK(chunk_geometry_matches_k8(88, 22, 4));    // explicit slot override still OK
    CHECK(!chunk_geometry_matches_k8(0, 11, 8));
    CHECK(!chunk_geometry_matches_k8(88, 0, 8));
    CHECK(!chunk_geometry_matches_k8(88, 11, 1));

    // Auto-selection must also keep at least one growth page. The review case
    // W80/D8 (88 slots), 8 rows, top-8, prefetch 8, K8_BACKINGS=4 and 22
    // slots/chunk passes the K8 geometry (88/22 = 4 peers) but needs
    // ceil(72/22)=4 base chunks out of 4, so paging could never grow.
    CHECK(chunk_required_base_slots(8, 8, 256, 8) == 72);
    CHECK(chunk_base_chunks_for(22, 8, 8, 256, 8) == 4);
    CHECK(!chunk_geometry_has_growth_page(88, 22, 4, 8, 8, 256, 8));
    CHECK(chunk_geometry_has_growth_page(88, 11, 8, 8, 8, 256, 8));
    CHECK(chunk_base_chunks_for(11, 8, 8, 256, 8) == 7);
    // Explicit paging uses the same capacity requirement and must reject the
    // tight geometry instead of silently clamping the base to the whole window.
    {
        chunk_pager::config tight = cfg(2, 88, 22);
        tight.rows = 8;
        tight.n_expert_used = 8;
        tight.n_expert = 256;
        tight.prefetch_slots = 8;
        tight.base_chunks = 0;
        CHECK_THROWS(chunk_pager{tight});
    }
    chunk_pager p(cfg());
    CHECK(p.n_layers() == 2);
    CHECK(p.chunks_per_layer() == 8);
    CHECK(p.slots_per_layer() == 80);
    CHECK(p.slots_per_chunk() == 10);
    CHECK(p.resident_chunks() == 2); // 只有 base

    for (int32_t slot = 0; slot < 80; ++slot) {
        CHECK(p.chunk_of_slot(slot) == slot / 10);
    }
    CHECK(p.chunk_first_slot(3) == 30);
    CHECK(p.chunk_slots(7) == 10);

    // 非整除几何：纯页表允许，最后一页短
    {
        chunk_pager q(cfg(2, 85, 10));
        CHECK(q.chunks_per_layer() == 9);
        CHECK(q.chunk_slots(8) == 5);
    }
    // 非法几何
    CHECK_THROWS(chunk_pager(cfg(0, 80, 10)));   // 0 层
    CHECK_THROWS(chunk_pager(cfg(2, 0, 10)));
    CHECK_THROWS(chunk_pager(cfg(2, 80, 0)));
    CHECK_THROWS(chunk_pager(cfg(2, 80, 10, 0, -1))); // 负 hot_age

    // base 常驻且 class = warm（未 touch）
    for (int32_t layer = 0; layer < 2; ++layer) {
        CHECK(p.resident(layer, 0));
        CHECK(p.class_of(layer, 0, 0) == chunk_pager::cls::warm);
        CHECK(p.class_of(layer, 1, 0) == chunk_pager::cls::cold);
    }

    // 越界
    CHECK_THROWS(p.chunk_of_slot(80));
    CHECK_THROWS(p.chunk_of_slot(-1));
    CHECK_THROWS(p.chunk_first_slot(8));
}

// ── T：三类迁移 ─────────────────────────────────────────────────────────────
static void test_classes() {
    SECTION("T: touch → hot/warm/cold");
    chunk_pager p(cfg(2, 80, 10, 0, 50));
    CHECK(p.touch(0, 5, 100)); // chunk 0（base，常驻）
    CHECK(p.class_of(0, 0, 100) == chunk_pager::cls::hot);
    CHECK(p.class_of(0, 0, 149) == chunk_pager::cls::hot); // 差 49 ≤ 50
    CHECK(p.class_of(0, 0, 151) == chunk_pager::cls::warm); // 差 51 > 50
    CHECK(p.touch(0, 0, 200)); // 刷新年龄
    CHECK(p.class_of(0, 0, 210) == chunk_pager::cls::hot);
    // 分配一个 chunk1 后 touch 也生效
    p.note_shortage(0);
    auto a = p.next(210);
    CHECK(a.k == chunk_pager::kind::alloc);
    p.apply_alloc(a.layer, a.chunk, 210);
    CHECK(p.touch(0, 15, 220));
    CHECK(p.class_of(0, 1, 220) == chunk_pager::cls::hot);

    // absent chunk 的 touch 返回 false（批内不做映射）
    CHECK(!p.touch(0, 75, 300));
    CHECK(p.class_of(0, 7, 300) == chunk_pager::cls::cold);

    // hot_age = 0：只有 protected 算 hot
    chunk_pager q(cfg(2, 80, 10, 0, 0));
    CHECK(q.touch(0, 5, 100));
    CHECK(q.class_of(0, 0, 100) == chunk_pager::cls::warm);
    q.set_protected(0, 0, true);
    CHECK(q.class_of(0, 0, 100) == chunk_pager::cls::hot);
    q.set_protected(0, 0, false);
    CHECK(q.class_of(0, 0, 100) == chunk_pager::cls::warm);

    CHECK_THROWS(q.set_protected(0, 5, true)); // absent 不能 protect
}

// ── A：alloc 流程 ───────────────────────────────────────────────────────────
static void test_alloc() {
    SECTION("A: shortage → one alloc per step");
    chunk_pager p(cfg(2, 80, 10)); // budget 不限

    // 没有 shortage → 不动作
    expect_action(p.next(1), chunk_pager::kind::none, -1, -1);

    p.note_shortage(1);
    p.note_shortage(1);
    expect_action(p.next(10), chunk_pager::kind::alloc, 1, 1);
    // 未 apply 前结果稳定
    expect_action(p.next(10), chunk_pager::kind::alloc, 1, 1);

    p.apply_alloc(1, 1, 10);
    CHECK(p.resident(1, 1));
    CHECK(p.resident_chunks() == 3);
    CHECK(p.class_of(1, 1, 10) == chunk_pager::cls::warm);
    // shortage 消耗一次
    expect_action(p.next(11), chunk_pager::kind::alloc, 1, 2);
    p.apply_alloc(1, 2, 11);
    expect_action(p.next(12), chunk_pager::kind::none, -1, -1); // shortage 用尽

    // 层 0 与层 1 都缺：选 shortage 更大者
    p.note_shortage(0);
    for (int i = 0; i < 3; ++i) p.note_shortage(1);
    expect_action(p.next(20), chunk_pager::kind::alloc, 1, 3);
}

// ── B：预算 ─────────────────────────────────────────────────────────────────
static void test_budget() {
    SECTION("B: budget caps + make room");
    chunk_pager p(cfg(2, 80, 10, 3)); // base 2 + 允许 1 个
    CHECK(p.resident_chunks() == 2);

    p.note_shortage(1);
    expect_action(p.next(1), chunk_pager::kind::alloc, 1, 1);
    p.apply_alloc(1, 1, 1);
    CHECK(p.resident_chunks() == 3);

    // 预算已满 + 还有 shortage → 先 free 一个腾位置
    p.note_shortage(0);
    p.note_shortage(0);
    auto a = p.next(2);
    CHECK(a.k == chunk_pager::kind::free);
    CHECK(a.layer == 1 && a.chunk == 1); // 唯一可回收的 warm
    p.apply_free(a.layer, a.chunk);
    CHECK(p.resident_chunks() == 2);
    expect_action(p.next(2), chunk_pager::kind::alloc, 0, 1);
    p.apply_alloc(0, 1, 2);
    CHECK(p.resident_chunks() == 3);

    // 预算低于 base floor 拒绝
    CHECK_THROWS(p.set_budget(1));
    p.set_budget(0); // 不限
    CHECK(p.budget() == 0);
}

// ── F：free 选择顺序与保护 ──────────────────────────────────────────────────
static void test_free_order() {
    SECTION("F: empty-first, oldest, never base/hot/protected");
    chunk_pager p(cfg(2, 80, 10, 0, 50));

    // 造出 3 个可回收 warm：chunk1(layer0) 有空 slot、chunk2 有数据老、chunk3 新
    p.note_shortage(0); p.apply_alloc(0, 1, 100);
    p.note_shortage(0); p.apply_alloc(0, 2, 100);
    p.note_shortage(0); p.apply_alloc(0, 3, 100);
    p.set_live_slots(0, 2, 10);
    p.set_live_slots(0, 3, 10);
    p.touch(0, 20, 100); // chunk2 → hot @100
    p.touch(0, 30, 300); // chunk3 → hot @300

    // 超预算：空 chunk1 优先
    p.set_budget(3); // resident = 2 base + 3 = 5 > 3
    auto a = p.next(320);
    CHECK(a.k == chunk_pager::kind::free);
    CHECK(a.layer == 0 && a.chunk == 1);
    p.apply_free(0, 1);

    // 下一个：chunk2 更老（100 vs 300）
    a = p.next(320);
    CHECK(a.k == chunk_pager::kind::free);
    CHECK(a.layer == 0 && a.chunk == 2);
    p.apply_free(0, 2);

    // chunk3 是 hot（300 + 50 ≥ 320）→ 不可回收；此时 resident=3 == budget → none
    expect_action(p.next(320), chunk_pager::kind::none, -1, -1);
    // 变 warm 后，预算收紧即可回收（无 shortage 时 next 不会主动 free）
    p.set_budget(2);
    a = p.next(400);
    CHECK(a.k == chunk_pager::kind::free);
    CHECK(a.layer == 0 && a.chunk == 3);
    p.apply_free(a.layer, a.chunk);

    // base 不可 free、protect 的不可 free
    CHECK_THROWS(p.apply_free(0, 0));
    p.set_protected(1, 0, true);
    p.set_budget(0);
    p.note_shortage(1);
    p.note_shortage(1);
    p.note_shortage(1);
    expect_action(p.next(500), chunk_pager::kind::alloc, 1, 1);
    p.apply_alloc(1, 1, 500);
    p.set_protected(1, 1, true);
    p.note_shortage(0);
    p.note_shortage(0);
    p.set_budget(3);
    a = p.next(600);
    // 唯一可回收候选是 protected 的 (1,1)：pager 不应为了腾位置而破坏保护
    CHECK(a.k == chunk_pager::kind::none);
}

// ── R：随机不变量 ───────────────────────────────────────────────────────────
static void test_random_invariants() {
    SECTION("R: fixed-seed 1e5 randomized ops");
    std::mt19937 rng(20261119u);

    chunk_pager p(cfg(3, 80, 10, 0, 20));
    int64_t age = 1;

    auto check_invariants = [&]() {
        CHECK(p.resident_chunks() >= 3); // base 3 层
        CHECK(p.resident(0, 0) && p.resident(1, 0) && p.resident(2, 0));
        for (int32_t layer = 0; layer < 3; ++layer) {
            for (int32_t chunk = 0; chunk < 8; ++chunk) {
                const bool res = p.resident(layer, chunk);
                const auto c = p.class_of(layer, chunk, age);
                CHECK(res == (c != chunk_pager::cls::cold));
                if (chunk == 0) CHECK(res);
            }
        }
    };

    for (int i = 0; i < 100000; ++i) {
        const int op = (int) (rng() % 100);
        const int32_t layer = (int32_t) (rng() % 3);
        const int32_t chunk = (int32_t) (rng() % 8);
        if (op < 40) {
            const int32_t slot = chunk * 10 + (int32_t) (rng() % 10);
            p.touch(layer, slot, age);
        } else if (op < 55) {
            p.note_shortage(layer);
        } else if (op < 65) {
            // 只对常驻 chunk 设置 live slots / protected
            if (p.resident(layer, chunk)) {
                p.set_live_slots(layer, chunk, (int32_t) (rng() % 11));
                p.set_protected(layer, chunk, (rng() % 4) == 0);
            }
        } else if (op < 70) {
            p.set_budget((int32_t) ((rng() % 2) ? 0 : (3 + (rng() % 21))));
            // runtime 在边界会回收超预算部分；测试同样 drain（可能被 hot/protected 挡住）
            while (p.budget() != 0 && p.resident_chunks() > p.budget()) {
                auto d = p.next(age);
                if (d.k != chunk_pager::kind::free) break;
                p.apply_free(d.layer, d.chunk);
            }
        } else if (op < 75) {
            p.set_hot_age((int64_t) (rng() % 40));
        } else {
            auto a = p.next(age);
            if (a.k == chunk_pager::kind::alloc) {
                CHECK(!p.resident(a.layer, a.chunk));
                p.apply_alloc(a.layer, a.chunk, age);
            } else if (a.k == chunk_pager::kind::free) {
                CHECK(a.chunk >= 1);
                CHECK(p.resident(a.layer, a.chunk));
                CHECK(p.class_of(a.layer, a.chunk, age) != chunk_pager::cls::hot);
                p.apply_free(a.layer, a.chunk);
            }
        }
        if ((i % 97) == 0) {
            ++age;
            check_invariants();
        }
    }
    age += 40;
    check_invariants();

    // 收尾：把预算压到 base 总量，必须能逐个 free 干净
    // （hot_age=0 且清掉保护后，所有非 base chunk 都是 warm）
    p.set_hot_age(0);
    for (int32_t layer = 0; layer < 3; ++layer) {
        for (int32_t chunk = 0; chunk < 8; ++chunk) {
            if (p.resident(layer, chunk)) p.set_protected(layer, chunk, false);
        }
    }
    p.set_budget(3);
    int guard = 0;
    while (p.resident_chunks() > 3 && guard++ < 1000) {
        auto a = p.next(age);
        CHECK(a.k == chunk_pager::kind::free);
        if (a.k != chunk_pager::kind::free) break;
        p.apply_free(a.layer, a.chunk);
    }
    CHECK(p.resident_chunks() == 3);
    CHECK(p.chunk_of_slot(0) == 0);
}

// ── 计数器 ──────────────────────────────────────────────────────────────────
static void test_counters() {
    SECTION("C: counters");
    chunk_pager p(cfg(1, 80, 10, 0));
    p.note_shortage(0);
    auto a = p.next(1);
    CHECK(a.k == chunk_pager::kind::alloc);
    p.apply_alloc(a.layer, a.chunk, 1);
    p.apply_free(a.layer, a.chunk);
    CHECK(p.counters().allocs == 1);
    CHECK(p.counters().frees == 1);
}

// ── S：trace 查询 ───────────────────────────────────────────────────────────
static void test_trace_queries() {
    SECTION("S: per-layer counts + chunk_info trace");
    chunk_pager p(cfg(3, 80, 10, 0, 10));

    for (int32_t layer = 0; layer < 3; ++layer) {
        CHECK(p.resident_chunks_in_layer(layer) == 1); // 只有 base
        CHECK(p.absent_chunks_in_layer(layer) == 7);
        CHECK(p.pending_shortage(layer) == 0);
    }

    p.note_shortage(2);
    p.note_shortage(2);
    p.note_shortage(2);
    CHECK(p.pending_shortage(2) == 3);
    auto a = p.next(100);
    expect_action(a, chunk_pager::kind::alloc, 2, 1);
    CHECK(p.resident_chunks_in_layer(2) == 1); // next() 不改状态
    p.apply_alloc(a.layer, a.chunk, 100);
    CHECK(p.resident_chunks_in_layer(2) == 2);
    CHECK(p.absent_chunks_in_layer(2) == 6);
    CHECK(p.pending_shortage(2) == 2); // 消耗一次
    // 计数恒等式
    for (int32_t layer = 0; layer < 3; ++layer) {
        CHECK(p.resident_chunks_in_layer(layer) + p.absent_chunks_in_layer(layer) == p.chunks_per_layer());
    }

    // chunk_info：常驻新 chunk（last_age=100，hot_age=10 → age 105 为 hot）
    auto i1 = p.info(2, 1, 105);
    CHECK(i1.resident);
    CHECK(i1.class_ == chunk_pager::cls::hot);
    CHECK(!i1.base);
    CHECK(!i1.protected_);
    CHECK(i1.live_slots == 0);
    CHECK(i1.last_age == 100);
    CHECK(i1.first_slot == 10);
    CHECK(i1.n_slots == 10);
    CHECK(p.info(2, 1, 500).class_ == chunk_pager::cls::warm); // 超龄
    // 缺失 chunk：cold / last_age 0 / live_slots 0
    auto i2 = p.info(2, 3, 500);
    CHECK(!i2.resident);
    CHECK(i2.class_ == chunk_pager::cls::cold);
    CHECK(i2.live_slots == 0);
    CHECK(i2.last_age == 0);
    CHECK(i2.first_slot == 30);
    // base chunk
    auto i3 = p.info(0, 0, 500);
    CHECK(i3.resident && i3.base);
    CHECK(i3.class_ == chunk_pager::cls::warm);
    // live_slots / protected 透传，protected 无年龄也 hot
    p.set_live_slots(2, 1, 7);
    p.set_protected(2, 1, true);
    auto i4 = p.info(2, 1, 500);
    CHECK(i4.live_slots == 7);
    CHECK(i4.protected_);
    CHECK(i4.class_ == chunk_pager::cls::hot);
    // free 后 last_age/live_slots/class 全部归零（无泄漏）
    p.set_protected(2, 1, false);
    p.apply_free(2, 1);
    auto i5 = p.info(2, 1, 500);
    CHECK(!i5.resident);
    CHECK(i5.class_ == chunk_pager::cls::cold);
    CHECK(i5.live_slots == 0);
    CHECK(i5.last_age == 0);

    // 越界
    CHECK_THROWS(p.resident_chunks_in_layer(3));
    CHECK_THROWS(p.absent_chunks_in_layer(-1));
    CHECK_THROWS(p.pending_shortage(3));
    CHECK_THROWS(p.info(0, 8, 0));
    CHECK_THROWS(p.info(0, 0, -1));
}

// ── D：确定性 ───────────────────────────────────────────────────────────────
// 同输入脚本跑两遍，动作 trace 必须逐字节一致（无 RNG/时钟/后台线程）。
static std::vector<std::string> run_determinism_script() {
    std::vector<std::string> trace;
    chunk_pager p(cfg(4, 80, 10, 0, 20));
    char buf[64];
    auto log = [&](const chunk_pager::action & a) {
        std::snprintf(buf, sizeof(buf), "%d:%d:%d", (int) a.k, a.layer, a.chunk);
        trace.push_back(buf);
    };
    int64_t age = 1;
    // 逆序 note：4 层 shortage 并列 → 每次都应选最小层号（tie-break 与插入顺序无关）
    for (int32_t layer = 3; layer >= 0; --layer) p.note_shortage(layer);
    for (int step = 0; step < 4; ++step) {
        const auto a = p.next(age);
        log(a);
        CHECK(a.k == chunk_pager::kind::alloc);
        if (a.k != chunk_pager::kind::alloc) break;
        p.apply_alloc(a.layer, a.chunk, age); // 四块同 last_age，free 时仍按层序
        ++age;
    }
    // 全部转 warm 后收紧预算：free 并列 → (layer, chunk) 升序
    age += 30;
    p.set_budget(4); // 4 层 base floor；resident 8 > 4
    while (p.resident_chunks() > 4) {
        const auto a = p.next(age);
        log(a);
        CHECK(a.k == chunk_pager::kind::free);
        if (a.k != chunk_pager::kind::free) break;
        CHECK(a.chunk >= 1);
        p.apply_free(a.layer, a.chunk);
    }
    return trace;
}

static void test_determinism() {
    SECTION("D: deterministic tie-break");
    const auto t1 = run_determinism_script();
    const auto t2 = run_determinism_script();
    CHECK(t1.size() == 8); // 4 alloc + 4 free
    CHECK(t1 == t2);

    // alloc 并列：shortage 相同 → 每次取最小层号；再取层内最小 absent chunk
    chunk_pager p(cfg(4, 80, 10, 0, 0));
    for (int32_t layer = 0; layer < 4; ++layer) p.note_shortage(layer);
    expect_action(p.next(1), chunk_pager::kind::alloc, 0, 1);
    p.apply_alloc(0, 1, 1);
    expect_action(p.next(2), chunk_pager::kind::alloc, 1, 1);
    p.apply_alloc(1, 1, 2);
    // free 并列（同 last_age 且均空）：(layer, chunk) 升序
    p.set_budget(4);
    const auto f = p.next(3);
    CHECK(f.k == chunk_pager::kind::free);
    CHECK(f.layer == 0 && f.chunk == 1);
}

// ── E：边界与失败语义 ───────────────────────────────────────────────────────
static void test_edge_cases() {
    SECTION("E: idempotent next / apply contract / rejects");
    chunk_pager p(cfg(2, 80, 10, 0, 0));

    // 预算低于 base floor：构造期与运行期都拒绝
    CHECK_THROWS(chunk_pager(cfg(2, 80, 10, 1)));
    CHECK_THROWS(p.set_budget(1));
    CHECK_THROWS(p.set_budget(-1));

    // 未 apply 的 next() 幂等：重复调用结果一致，且不改状态
    p.note_shortage(1);
    const auto a1 = p.next(5);
    const auto a2 = p.next(5);
    const auto a3 = p.next(9);
    expect_action(a1, chunk_pager::kind::alloc, 1, 1);
    CHECK(a2.k == a1.k && a2.layer == a1.layer && a2.chunk == a1.chunk);
    CHECK(a3.k == a1.k && a3.layer == a1.layer && a3.chunk == a1.chunk);
    CHECK(p.resident_chunks() == 2);
    CHECK(p.pending_shortage(1) == 1); // next() 不消耗 shortage

    // apply_alloc 清一次 shortage
    p.apply_alloc(a1.layer, a1.chunk, 5);
    CHECK(p.pending_shortage(1) == 0);
    expect_action(p.next(5), chunk_pager::kind::none, -1, -1);
    CHECK_THROWS(p.apply_alloc(1, 1, 5)); // 已常驻
    CHECK_THROWS(p.apply_alloc(0, 0, 5)); // base
    CHECK_THROWS(p.apply_alloc(0, 1, -1)); // 负 age
    CHECK_THROWS(p.apply_alloc(3, 1, 0));

    // apply_free 拒绝：base / absent / protected
    CHECK_THROWS(p.apply_free(0, 0));
    CHECK_THROWS(p.apply_free(1, 2));
    p.set_protected(1, 1, true);
    CHECK_THROWS(p.apply_free(1, 1));
    CHECK_THROWS(p.apply_free(1, 1, 100));
    p.set_protected(1, 1, false);

    // 按 hot_age 判定的 hot 拒绝回收；超龄后允许（strict 变体）
    p.set_hot_age(50);
    CHECK(p.touch(1, 15, 100));
    CHECK(p.class_of(1, 1, 120) == chunk_pager::cls::hot);
    CHECK(!p.can_free(1, 1, 120));
    CHECK_THROWS(p.apply_free(1, 1, 120));
    CHECK(p.can_free(1, 1, 200));
    p.apply_free(1, 1, 200);
    CHECK(!p.resident(1, 1));

    // hot_age = 0：只有 protected 算 hot
    p.set_hot_age(0);
    p.note_shortage(1);
    auto a = p.next(300);
    expect_action(a, chunk_pager::kind::alloc, 1, 1);
    p.apply_alloc(1, 1, 300);
    CHECK(p.touch(1, 15, 1000));
    CHECK(p.class_of(1, 1, 1001) == chunk_pager::cls::warm);
    p.set_protected(1, 1, true);
    CHECK(p.class_of(1, 1, 1001) == chunk_pager::cls::hot);
    p.set_protected(1, 1, false);

    // can_alloc / can_free：越界一律 false（不抛），合法前提才 true
    CHECK(p.can_alloc(1, 2));
    CHECK(!p.can_alloc(1, 1));
    CHECK(!p.can_alloc(1, 0)); // base 永不 alloc
    CHECK(!p.can_alloc(9, 1));
    CHECK(!p.can_free(9, 1, 0));
    CHECK(!p.can_free(1, 9, 0));
    CHECK(p.can_free(1, 1, 1001)); // hot_age=0 且无保护 → warm，可回收
    CHECK(!p.can_free(0, 0, 1001)); // base 永不可回收

    // 越界与非法输入
    CHECK_THROWS(p.chunk_of_slot(80));
    CHECK_THROWS(p.chunk_of_slot(-1));
    CHECK_THROWS(p.chunk_first_slot(-1));
    CHECK_THROWS(p.chunk_slots(8));
    CHECK_THROWS(p.touch(0, 80, 1));
    CHECK_THROWS(p.touch(0, -1, 1));
    CHECK_THROWS(p.touch(0, 0, -1));
    CHECK_THROWS(p.note_shortage(2));
    CHECK_THROWS(p.set_live_slots(9, 0, 0));
    CHECK_THROWS(p.set_live_slots(0, 0, 11)); // > chunk_slots
    CHECK_THROWS(p.set_live_slots(1, 2, 1));  // absent 非 0
    p.set_live_slots(1, 2, 0);                // absent + 0：no-op
    CHECK_THROWS(p.set_protected(9, 0, true));
    CHECK_THROWS(p.set_hot_age(-1));
}

// ── J：防抖动（同一边界刚 alloc 的 chunk 不被回收，review P1-6）──────────────
static void test_no_same_age_reclaim() {
    SECTION("J: no reclaim of a chunk allocated at the same age");
    // hot_age = 0（runtime 默认）：新 alloc 的空 chunk 是 warm，最容易被"空 chunk 优先"
    // 误选，正是 review P1-6 的抖动场景。
    {
        // (a) 老 chunk 有 live slot（非空）＋ 同 age 新 alloc 的空 chunk：腾位时必须选老的
        chunk_pager p(cfg(2, 80, 10, 0, 0));
        p.note_shortage(0);
        auto old_alloc = p.next(50);
        expect_action(old_alloc, chunk_pager::kind::alloc, 0, 1);
        p.apply_alloc(old_alloc.layer, old_alloc.chunk, 50); // (0,1) @50
        p.set_live_slots(0, 1, 10);
        CHECK(p.touch(0, 15, 50));
        p.note_shortage(1);
        auto new_alloc = p.next(100);
        expect_action(new_alloc, chunk_pager::kind::alloc, 1, 1);
        p.apply_alloc(new_alloc.layer, new_alloc.chunk, 100); // (1,1) @100，仍为空

        // 预算满 + shortage → free 腾位：必须选 (0,1)，不能选刚 alloc 的 (1,1)
        p.set_budget(3); // 2 base + 2 = 4 > 3
        p.note_shortage(0);
        const auto f = p.next(100);
        CHECK(f.k == chunk_pager::kind::free);
        CHECK(f.layer == 0 && f.chunk == 1); // 老的，而不是同 age 的空块
        CHECK(!p.can_free(1, 1, 100));       // 同 age 新块不可回收
        CHECK(p.can_free(1, 1, 101));        // 边界推进后才可以
    }
    {
        // (b) 唯一候选就是同 age 新块 → next() 返回 none，不产生 alloc/free 抖动
        chunk_pager p(cfg(2, 80, 10, 0, 0));
        p.note_shortage(0);
        auto a = p.next(7);
        expect_action(a, chunk_pager::kind::alloc, 0, 1);
        p.apply_alloc(a.layer, a.chunk, 7); // (0,1) @7，空
        p.set_budget(3);                    // resident 3 == budget（满）
        p.note_shortage(0);                 // 预算满 + shortage
        expect_action(p.next(7), chunk_pager::kind::none, -1, -1); // 跳过，不抖动
        // 反复调用仍幂等（不会先给 free 再变卦）
        expect_action(p.next(7), chunk_pager::kind::none, -1, -1);
        // 同 age 反复 alloc/free 不可能发生：free 一个同 age 新块会被 strict 版本拒绝
        CHECK_THROWS(p.apply_free(0, 1, 7));
        // 下一个边界（age 推进）才可以回收
        const auto f = p.next(8);
        CHECK(f.k == chunk_pager::kind::free);
        CHECK(f.layer == 0 && f.chunk == 1);
        p.apply_free(f.layer, f.chunk, 8);
        CHECK(p.resident_chunks() == 2);
    }
    {
        // (c) 40 token 循环：预算满 + 每 token shortage，验证无 alloc/free 抖动
        chunk_pager p(cfg(2, 80, 10, 4, 0)); // base 2 + 2 个可增长
        int32_t prev_resident = p.resident_chunks();
        int32_t allocs = 0;
        int32_t frees  = 0;
        int64_t age = 10;
        for (int t = 0; t < 40; ++t) {
            for (int32_t layer = 0; layer < 2; ++layer) {
                // 每 token 每层访问 8 个 slot（与 L 段同口径）
                for (int32_t k = 0; k < 8; ++k) {
                    const int32_t slot = (int32_t) ((age * 13 + layer * 7 + k * 11) % 80);
                    if (!p.touch(layer, slot, age)) p.note_shortage(layer);
                }
            }
            const auto a = p.next(age);
            if (a.k == chunk_pager::kind::alloc) {
                CHECK(p.can_alloc(a.layer, a.chunk));
                p.apply_alloc(a.layer, a.chunk, age);
                ++allocs;
            } else if (a.k == chunk_pager::kind::free) {
                // 关键断言：free 目标必须真的可回收（can_free 已排除同一 age 新分配的块）
                CHECK(a.chunk >= 1);
                CHECK(p.can_free(a.layer, a.chunk, age));
                p.apply_free(a.layer, a.chunk, age);
                ++frees;
            } else {
                CHECK(a.none());
            }
            const int32_t r = p.resident_chunks();
            CHECK(r >= 2);
            CHECK(r <= 4);
            CHECK(r == 2 + allocs - frees); // 账本一致
            if (t > 0) {
                // 同一边界最多一个动作 → resident 变化 ∈ {-1, 0, +1}
                CHECK(r - prev_resident >= -1 && r - prev_resident <= 1);
            }
            prev_resident = r;
            age += 16; // 一个 token 的全局 slot 更新量
        }
        CHECK(p.counters().allocs == (uint64_t) allocs);
        CHECK(p.counters().frees == (uint64_t) frees);
        CHECK(p.counters().alloc_rejected_budget == 0);
        CHECK(frees > 0);   // 预算满 + shortage → 腾位路径确实被走到
        CHECK(allocs > 0);
    }
}

// ── V：shortage 但无 absent chunk → 不回收（review V12）──────────────────────
static void test_shortage_without_absent() {
    SECTION("V: shortage with no absent chunk -> no reclaim (V12)");
    {
        // (a) 全窗已满（2 层 × 8 chunk 全部 resident），budget=16 = 全窗：
        //     有 shortage 也不得回收 —— 没有地方可分配，回收只会白丢 10 个专家。
        chunk_pager p(cfg(2, 80, 10, 16, 0));
        CHECK(p.has_absent_any()); // 初始每层只有 base
        int64_t age = 1;
        for (int32_t layer = 0; layer < 2; ++layer) {
            for (int32_t chunk = 1; chunk < 8; ++chunk) {
                p.note_shortage(layer);
                const auto a = p.next(age);
                expect_action(a, chunk_pager::kind::alloc, layer, chunk);
                p.apply_alloc(a.layer, a.chunk, age);
                ++age; // 每个 alloc 用不同 age，避免"同 age 新块不可回收"干扰
            }
        }
        CHECK(p.resident_chunks() == 16);
        CHECK(p.resident_chunks() == p.budget()); // 预算已满
        CHECK(!p.has_absent_any());
        CHECK(p.absent_chunks_in_layer(0) == 0);
        CHECK(p.absent_chunks_in_layer(1) == 0);

        p.note_shortage(0);
        p.note_shortage(1);
        const int32_t resident_before = p.resident_chunks();
        const uint64_t frees_before    = p.counters().frees;
        expect_action(p.next(age), chunk_pager::kind::none, -1, -1); // 关键：不 free
        CHECK(p.resident_chunks() == resident_before);
        CHECK(p.counters().frees == frees_before);
        CHECK(p.pending_shortage(0) == 1); // none 不消耗 shortage
        // 未 apply 前幂等
        expect_action(p.next(age), chunk_pager::kind::none, -1, -1);

        // 预算放开到不限也一样：没有 absent 就没有可增长的去处 → 仍 none
        p.set_budget(0);
        expect_action(p.next(age), chunk_pager::kind::none, -1, -1);
        CHECK(p.resident_chunks() == resident_before);
        CHECK(p.counters().frees == frees_before);
    }
    {
        // (b) 防回归：部分层已满、部分层仍有 absent，预算满 → 仍应 free 腾位，
        //     下一次 next() 给 alloc。
        chunk_pager q(cfg(2, 80, 10, 10, 0)); // base floor 2，预算 10
        int64_t age = 1;
        for (int32_t chunk = 1; chunk < 8; ++chunk) { // 填满层 0
            q.note_shortage(0);
            const auto a = q.next(age);
            expect_action(a, chunk_pager::kind::alloc, 0, chunk);
            q.apply_alloc(a.layer, a.chunk, age);
            ++age;
        }
        q.note_shortage(1); // 层 1 只增长到 chunk 1
        const auto a1 = q.next(age);
        expect_action(a1, chunk_pager::kind::alloc, 1, 1);
        q.apply_alloc(a1.layer, a1.chunk, age);
        ++age;

        CHECK(q.resident_chunks() == 10);
        CHECK(q.resident_chunks() == q.budget()); // 预算已满
        CHECK(q.has_absent_any());                // 层 1 还有 6 个 absent
        CHECK(q.absent_chunks_in_layer(0) == 0);
        CHECK(q.absent_chunks_in_layer(1) == 6);

        // 预算满 + shortage（层 1）+ 有 absent → free 腾位
        q.note_shortage(1);
        const auto f = q.next(age);
        CHECK(f.k == chunk_pager::kind::free);
        if (f.k == chunk_pager::kind::free) {
            CHECK(f.chunk >= 1);
            CHECK(q.can_free(f.layer, f.chunk, age));
            q.apply_free(f.layer, f.chunk);
        }
        CHECK(q.resident_chunks() == 9);
        // 腾出位置后立刻可增长到层 1 的下一个 absent chunk
        const auto a2 = q.next(age);
        CHECK(a2.k == chunk_pager::kind::alloc);
        CHECK(a2.layer == 1 && a2.chunk == 2);
        q.apply_alloc(a2.layer, a2.chunk, age);
        CHECK(q.resident_chunks() == 10);
        CHECK(q.counters().allocs == 9);
        CHECK(q.counters().frees == 1);
    }
}

// ── W：无 alloc 目标时不得回收（review V12b）────────────────────────────────
static void test_no_alloc_target_no_reclaim() {
    SECTION("W: no reclaim without an alloc target (V12b)");
    {
        // (i) shortage 只落在"已满层"：层 0 填满 → 无 absent；层 1 有 absent 但 shortage=0。
        //     has_absent_any()==true（旧的粗守卫会白回收一个 chunk），但 has_alloc_target()==false。
        chunk_pager p(cfg(2, 80, 10, 10, 0)); // 预算 10 = base 2 + 8 增长
        int64_t age = 1;
        for (int32_t chunk = 1; chunk < 8; ++chunk) {
            p.note_shortage(0);
            const auto a = p.next(age);
            expect_action(a, chunk_pager::kind::alloc, 0, chunk);
            p.apply_alloc(a.layer, a.chunk, age);
            ++age;
        }
        p.note_shortage(1);
        const auto a1 = p.next(age);
        expect_action(a1, chunk_pager::kind::alloc, 1, 1);
        p.apply_alloc(a1.layer, a1.chunk, age);
        ++age; // age = 9

        CHECK(p.resident_chunks() == 10);
        CHECK(p.resident_chunks() == p.budget()); // 预算满
        CHECK(p.absent_chunks_in_layer(0) == 0);  // 层 0 已满
        CHECK(p.absent_chunks_in_layer(1) == 6);  // 层 1 还有 absent
        CHECK(!p.has_alloc_target());

        p.note_shortage(0);           // shortage 只落在已满层
        CHECK(p.has_absent_any());    // 全窗确实还有空闲 chunk（旧守卫不够精确）
        CHECK(!p.has_alloc_target()); // 但没有"shortage>0 且有 absent"的层
        const int32_t resident_before = p.resident_chunks();
        const uint64_t frees_before    = p.counters().frees;
        expect_action(p.next(age), chunk_pager::kind::none, -1, -1); // 不得 free 腾位
        CHECK(p.resident_chunks() == resident_before);
        CHECK(p.counters().frees == frees_before);
        CHECK(p.pending_shortage(0) == 1); // none 不消耗 shortage
        expect_action(p.next(age), chunk_pager::kind::none, -1, -1); // 幂等
    }
    {
        // (ii) 防回归：两层都有 shortage + absent（预算满）→ 恢复 "free 腾位 → alloc"。
        chunk_pager q(cfg(2, 80, 10, 6, 0)); // 预算 6 = base 2 + 4
        int64_t age = 1;
        for (int32_t chunk = 1; chunk <= 3; ++chunk) { // 层 0 到 chunk 3，均有 live slot
            q.note_shortage(0);
            const auto a = q.next(age);
            expect_action(a, chunk_pager::kind::alloc, 0, chunk);
            q.apply_alloc(a.layer, a.chunk, age);
            q.set_live_slots(0, chunk, 4);
            CHECK(q.touch(0, chunk * 10 + 1, age));
            ++age;
        }
        q.note_shortage(1); // 层 1 只到 chunk 1（空）
        const auto a1 = q.next(age);
        expect_action(a1, chunk_pager::kind::alloc, 1, 1);
        q.apply_alloc(a1.layer, a1.chunk, age);
        ++age; // age = 5

        CHECK(q.resident_chunks() == 6);
        CHECK(q.resident_chunks() == q.budget()); // 预算满
        CHECK(q.absent_chunks_in_layer(0) == 4);  // chunk 4..7
        CHECK(q.absent_chunks_in_layer(1) == 6);
        CHECK(!q.has_alloc_target());             // 还没 note shortage → 无目标

        q.note_shortage(0);
        q.note_shortage(1);
        CHECK(q.has_alloc_target());              // 两层都有 shortage+absent
        const auto f = q.next(age);
        CHECK(f.k == chunk_pager::kind::free);
        if (f.k == chunk_pager::kind::free) {
            CHECK(f.layer == 1 && f.chunk == 1); // 唯一空 chunk（层 0 的都带 live slot）
            CHECK(q.can_free(f.layer, f.chunk, age));
            q.apply_free(f.layer, f.chunk);
        }
        CHECK(q.resident_chunks() == 5); // 腾出一个位置
        const auto a2 = q.next(age);
        CHECK(a2.k == chunk_pager::kind::alloc);
        CHECK(a2.layer == 0 && a2.chunk == 4); // shortage 并列取小层号；层内取最小 absent
        q.apply_alloc(a2.layer, a2.chunk, age);
        CHECK(q.resident_chunks() == 6);
        CHECK(q.counters().allocs == 5);
        CHECK(q.counters().frees == 1);
        CHECK(q.counters().alloc_rejected_budget == 0);
    }
}

// ── L：40 层 × 8 chunk × 200 token 模拟 ─────────────────────────────────────
// 真实尺寸（DESIGN §1.2/§3.2）：W80、10 slot/chunk、每层 8 chunk、base=1/层。
struct sim_cfg {
    int32_t n_layers          = 40;
    int32_t slots_per_layer   = 80;
    int32_t slots_per_chunk   = 10;  // → 8 chunk/层
    int32_t budget            = 0;   // 0 = 不限
    int64_t hot_age           = 320; // 一个 token 的全局 slot 更新量 = 40 层 × 8
    int32_t tokens            = 200;
    int32_t touches_per_layer = 8;
};

static chunk_pager::config sim_chunk_cfg(const sim_cfg & s) {
    chunk_pager::config c;
    c.n_layers            = s.n_layers;
    c.slots_per_layer     = s.slots_per_layer;
    c.slots_per_chunk     = s.slots_per_chunk;
    c.max_resident_chunks = s.budget;
    c.hot_age             = s.hot_age;
    c.base_chunks         = 1;
    return c;
}

// decode 边界驱动：每 token 每层 touch N 个 slot（miss → note_shortage 信号），
// 然后该边界**只调度一个动作**（DESIGN §3.4：每层最多 +1 chunk/token）。
struct sim_driver {
    chunk_pager              p;
    std::mt19937             rng;
    const sim_cfg &          s;
    int64_t                  age    = 1;
    int64_t                  hits   = 0;
    int64_t                  misses = 0;
    int32_t                  allocs = 0;
    int32_t                  frees  = 0;
    int32_t                  max_actions_per_boundary = 0;
    std::vector<int32_t>     resident_after;
    std::vector<int64_t>     misses_per_token;
    std::vector<std::string> trace;

    sim_driver(const sim_cfg & cfg_in, uint32_t seed = 20261119u)
        : p(sim_chunk_cfg(cfg_in)), rng(seed), s(cfg_in) {}

    void token() {
        int64_t token_misses = 0;
        for (int32_t layer = 0; layer < s.n_layers; ++layer) {
            int32_t layer_misses = 0;
            for (int32_t k = 0; k < s.touches_per_layer; ++k) {
                const int32_t slot = (int32_t) (rng() % (uint32_t) s.slots_per_layer);
                if (p.touch(layer, slot, age)) {
                    ++hits;
                } else {
                    ++misses;
                    ++token_misses;
                    ++layer_misses;
                }
            }
            // 批内不映射：容量不足信号留给下一个边界（该层本 token 有 miss）
            if (layer_misses > 0) p.note_shortage(layer);
        }

        // 边界：至多一个动作，成功才 apply（失败回滚时 pager 状态不变）
        int32_t actions = 0;
        const auto a = p.next(age);
        char buf[48];
        if (a.k == chunk_pager::kind::alloc) {
            CHECK(p.can_alloc(a.layer, a.chunk));
            p.apply_alloc(a.layer, a.chunk, age);
            ++allocs;
            ++actions;
            std::snprintf(buf, sizeof(buf), "A:%d:%d", a.layer, a.chunk);
        } else if (a.k == chunk_pager::kind::free) {
            CHECK(p.can_free(a.layer, a.chunk, age));
            p.apply_free(a.layer, a.chunk, age);
            ++frees;
            ++actions;
            std::snprintf(buf, sizeof(buf), "F:%d:%d", a.layer, a.chunk);
        } else {
            std::snprintf(buf, sizeof(buf), "-");
        }
        trace.emplace_back(buf);
        if (actions > max_actions_per_boundary) max_actions_per_boundary = actions;
        resident_after.push_back(p.resident_chunks());
        misses_per_token.push_back(token_misses);
        age += (int64_t) s.n_layers * s.touches_per_layer;
    }

    void run(int32_t n) { for (int32_t i = 0; i < n; ++i) token(); }
};

static void test_sim_40x8x200_unlimited() {
    SECTION("L: 40L x 8C x 200tok, budget=0 (unlimited)");
    sim_cfg s;
    s.budget = 0;
    sim_driver d(s);
    const int32_t base_total = s.n_layers;                                       // 40
    const int32_t capacity   = s.n_layers * (s.slots_per_layer / s.slots_per_chunk); // 320

    d.run(s.tokens);

    CHECK(d.misses > 0);
    CHECK(d.hits > 0);
    CHECK(d.misses < (int64_t) s.tokens * s.n_layers * s.touches_per_layer);
    CHECK(d.allocs > 0);
    CHECK(d.frees == 0);                  // 无压力 → 从不回收
    CHECK(d.max_actions_per_boundary <= 1); // 每个边界至多一个动作
    CHECK(d.max_actions_per_boundary == 1); // 且每个边界恰好一个（200 token 全部增长）

    // 增长阶梯：每边界至多 +1；永不低于 base floor、不超过容量
    CHECK((int32_t) d.resident_after.size() == s.tokens);
    for (size_t t = 0; t < d.resident_after.size(); ++t) {
        const int32_t r = d.resident_after[t];
        CHECK(r >= base_total);
        CHECK(r <= capacity);
        if (t > 0) {
            const int32_t delta = r - d.resident_after[t - 1];
            CHECK(delta == 0 || delta == 1);
        }
    }
    // 账本一致：resident = base + allocs - frees
    CHECK(d.resident_after.back() == base_total + d.allocs - d.frees);
    CHECK(d.p.counters().allocs == (uint64_t) d.allocs);
    CHECK(d.p.counters().frees == (uint64_t) d.frees);
    CHECK(d.p.counters().alloc_rejected_budget == 0);  // 契约未被违反
    CHECK(d.p.counters().frees_while_over_budget == 0); // 无压力回收
    CHECK(d.p.resident_chunks() == 240); // 200 token × 1 alloc + 40 base（确定性）
    // 容量增长确实降低 miss：后 20 token 的 miss 少于前 20 token
    int64_t early = 0;
    int64_t late  = 0;
    for (size_t t = 0; t < 20; ++t) early += d.misses_per_token[t];
    for (size_t t = (size_t) s.tokens - 20; t < (size_t) s.tokens; ++t) late += d.misses_per_token[t];
    CHECK(late < early);
}

static void test_sim_40x8x200_determinism() {
    SECTION("L: 40L x 8C x 200tok deterministic re-run");
    sim_cfg s;
    s.budget = 0;
    sim_driver d1(s);
    sim_driver d2(s);
    d1.run(s.tokens);
    d2.run(s.tokens);
    CHECK(d1.trace == d2.trace);            // 每个边界的动作完全一致
    CHECK(d1.resident_after == d2.resident_after);
    CHECK(d1.misses == d2.misses);
    CHECK(d1.hits == d2.hits);
    CHECK(d1.p.resident_chunks() == d2.p.resident_chunks());
}

static void test_sim_40x8x200_base_floor() {
    SECTION("L: 40L x 8C x 200tok, budget=40 (= base floor)");
    sim_cfg s;
    s.budget = s.n_layers; // 40 == base floor：只允许 base chunk，全窗容量为 0 增长
    sim_driver d(s);
    const int32_t base_total = s.n_layers;
    const int32_t capacity   = s.n_layers * (s.slots_per_layer / s.slots_per_chunk);

    d.run(s.tokens);

    CHECK(base_total < capacity);         // base floor 严格小于全窗（否则场景退化）
    CHECK(d.allocs == 0);                  // 预算满 → 永不 alloc
    CHECK(d.frees == 0);                   // base 不可回收 → 永不 free
    CHECK(d.max_actions_per_boundary == 0);
    CHECK((int32_t) d.resident_after.size() == s.tokens);
    for (size_t t = 0; t < d.resident_after.size(); ++t) {
        CHECK(d.resident_after[t] == base_total); // 恒在 base floor
    }
    CHECK(d.resident_after.back() <= base_total);
    CHECK(d.misses > 0);
    CHECK(d.hits > 0); // 每个 token 仍有 slot < 10 命中 base
    CHECK(d.p.counters().allocs == 0);
    CHECK(d.p.counters().frees == 0);
    CHECK(d.p.counters().alloc_rejected_budget == 0);
    // 无状态泄漏：只有 base chunk 常驻，其余全 cold/空
    for (int32_t layer = 0; layer < s.n_layers; ++layer) {
        CHECK(d.p.resident_chunks_in_layer(layer) == 1);
        CHECK(d.p.absent_chunks_in_layer(layer) == 7);
        CHECK(d.p.resident(layer, 0));
        const auto info = d.p.info(layer, 1, d.age);
        CHECK(!info.resident);
        CHECK(info.class_ == chunk_pager::cls::cold);
        CHECK(info.live_slots == 0);
        CHECK(info.last_age == 0);
    }
    CHECK(d.p.next(d.age).k == chunk_pager::kind::none); // 预算满 + 有 shortage 也不越界
    CHECK(d.p.resident_chunks() <= d.p.budget());
}

static void test_sim_pressure_tighten() {
    SECTION("L: pressure tighten -> base floor -> re-grow");
    sim_cfg s;
    s.budget = 0;
    sim_driver d(s);
    d.run(s.tokens);

    const int32_t base_total = s.n_layers;
    CHECK(d.p.resident_chunks() == base_total + 200); // 长满 200 个 chunk

    // 压力路径：收紧预算只改上限；随后边界逐个 free（一次一个）
    d.p.set_budget(base_total);
    CHECK(d.p.budget() == base_total);
    // hot 是"当前工作集"：停手后推进年龄越过 hot_age，chunk 自然转 warm（DESIGN §3.4）
    d.age += s.hot_age + 80;
    int guard = 0;
    while (d.p.resident_chunks() > base_total && guard++ < 1000) {
        const auto a = d.p.next(d.age);
        CHECK(a.k == chunk_pager::kind::free);
        if (a.k != chunk_pager::kind::free) break;
        CHECK(a.layer >= 0 && a.layer < s.n_layers);
        CHECK(a.chunk >= 1 && a.chunk < s.slots_per_layer / s.slots_per_chunk);
        CHECK(d.p.can_free(a.layer, a.chunk, d.age));
        d.p.apply_free(a.layer, a.chunk, d.age); // strict：hot 会被拒绝
        ++d.frees;
    }
    CHECK(guard < 1000);
    CHECK(d.p.resident_chunks() == base_total);   // 回落到 base floor
    CHECK(d.p.resident_chunks() <= d.p.budget());
    CHECK(d.p.counters().allocs == 200);
    CHECK(d.p.counters().frees == 200);
    CHECK(d.p.counters().alloc_rejected_budget == 0);
    CHECK(d.p.counters().frees_while_over_budget == 200); // 全部是压力路径回收
    CHECK(d.p.counters().allocs - d.p.counters().frees ==
          (uint64_t) (d.p.resident_chunks() - base_total));
    CHECK(d.p.next(d.age).k == chunk_pager::kind::none); // 无可回收候选 → 不破坏保护

    // 无状态泄漏：所有非 base chunk 回到 cold/absent，live_slots 与 last_age 归零
    for (int32_t layer = 0; layer < s.n_layers; ++layer) {
        for (int32_t chunk = 0; chunk < s.slots_per_layer / s.slots_per_chunk; ++chunk) {
            const auto info = d.p.info(layer, chunk, d.age);
            if (chunk == 0) {
                CHECK(info.resident);
                CHECK(info.base);
                continue;
            }
            CHECK(!info.resident);
            CHECK(info.class_ == chunk_pager::cls::cold);
            CHECK(info.live_slots == 0);
            CHECK(info.last_age == 0);
            CHECK(!info.protected_);
        }
        CHECK(d.p.resident_chunks_in_layer(layer) == 1);
        CHECK(d.p.absent_chunks_in_layer(layer) == 7);
    }

    // 放宽预算 → 可再次增长（无状态泄漏），仍每个边界 ≤1 动作
    d.p.set_budget(0);
    d.run(10);
    CHECK(d.p.resident_chunks() == base_total + 10);
    CHECK(d.frees == 200); // 无压力下 run() 不回收
    CHECK(d.resident_after[d.resident_after.size() - 10] == base_total + 1); // 恢复增长
    for (size_t t = d.resident_after.size() - 9; t < d.resident_after.size(); ++t) {
        CHECK(d.resident_after[t] - d.resident_after[t - 1] == 1); // 增长阶梯恢复
    }
}

// ── X：grow_burst（增长批量；LLAMA_MOE_CHUNK_GROW_BURST）─────────────────────
static void test_grow_burst_default_one() {
    SECTION("X1 grow_burst 默认 1 = 旧行为");
    auto c = cfg();
    CHECK(c.grow_burst == 1);
    chunk_pager p(c);
    p.note_shortage(0);
    CHECK(p.pending_shortage(0) == 1);
    auto a = p.next(1);
    expect_action(a, chunk_pager::kind::alloc, 0, 1);
    p.apply_alloc(a.layer, a.chunk, 1);
    CHECK(p.pending_shortage(0) == 0);
    CHECK(p.next(1).none());
}

static void test_grow_burst_accumulate() {
    SECTION("X2 grow_burst=3 → 同层连续 3 个 alloc");
    auto c = cfg(); c.grow_burst = 3;
    chunk_pager p(c);
    p.note_shortage(1);
    CHECK(p.pending_shortage(1) == 3);
    for (int i = 0; i < 3; ++i) {
        auto a = p.next(1);
        expect_action(a, chunk_pager::kind::alloc, 1, 1 + i);
        p.apply_alloc(a.layer, a.chunk, 1);
    }
    CHECK(p.pending_shortage(1) == 0);
    CHECK(p.next(1).none());
    CHECK(p.resident_chunks() == 2 + 3);
}

static void test_grow_burst_tie_break() {
    SECTION("X3 grow_burst=2 两层各 2 个（layer 升序 tie-break）");
    auto c = cfg(); c.grow_burst = 2;
    chunk_pager p(c);
    p.note_shortage(0);
    p.note_shortage(1);
    std::vector<std::pair<int32_t, int32_t>> got;
    for (int i = 0; i < 4; ++i) {
        auto a = p.next(1);
        CHECK(a.k == chunk_pager::kind::alloc);
        got.push_back({a.layer, a.chunk});
        p.apply_alloc(a.layer, a.chunk, 1);
    }
    CHECK(got.size() == 4);
    // 优先选 shortage 最大的层，同 shortage 取小层号：2,2 → 0; 1,2 → 1; 1,1 → 0; 0,1 → 1
    CHECK(got[0].first == 0 && got[1].first == 1 && got[2].first == 0 && got[3].first == 1);
    int32_t n0 = 0, n1 = 0;
    for (const auto & g : got) (g.first == 0 ? n0 : n1) += 1;
    CHECK(n0 == 2 && n1 == 2);
    CHECK(p.next(1).none());
}

static void test_grow_burst_budget() {
    SECTION("X4 grow_burst 受预算约束（不越界、不抖动）");
    auto c = cfg(2, 80, 10, 4 /*base 2 + 2*/); c.grow_burst = 8;
    chunk_pager p(c);
    p.note_shortage(0);
    for (int i = 0; i < 2; ++i) {
        auto a = p.next(1);
        CHECK(a.k == chunk_pager::kind::alloc);
        p.apply_alloc(a.layer, a.chunk, 1);
    }
    CHECK(p.resident_chunks() == 4);
    CHECK(p.next(1).none()); // 预算满 + 唯一候选是同 age 新块/base → 不 free
    CHECK(p.resident_chunks() <= p.budget());
}

static void test_grow_burst_validation() {
    SECTION("X5 grow_burst 非法值拒绝 / 上限 8");
    { auto c = cfg(); c.grow_burst = 0; CHECK_THROWS(chunk_pager p(c)); }
    { auto c = cfg(); c.grow_burst = 9; CHECK_THROWS(chunk_pager p(c)); }
    { auto c = cfg(); c.grow_burst = 8; chunk_pager p(c); CHECK(p.grow_burst() == 8); }
}


// ── Y：free 候选跳过 busy layer（devlock/trim 诊断用） ───────────────────────
static void test_skip_free_layers() {
    SECTION("Y skip_free_layers");
    auto c = cfg(2, 80, 10, 4);
    chunk_pager p(c);
    p.apply_alloc(0, 1, 0);
    p.apply_alloc(1, 1, 0);
    p.note_shortage(0);
    p.note_shortage(1);
    CHECK(p.resident_chunks() == 4);

    // age=1：两个候选都可回收；skip layer0 → 必须选 layer1。
    auto a = p.next(1, {0});
    CHECK(a.k == chunk_pager::kind::free);
    CHECK(a.layer == 1 && a.chunk == 1);

    // 两个都 skip → 没有可回收候选，next 返回 none。
    auto b = p.next(1, {0, 1});
    CHECK(b.none());

    // 默认参数仍按原规则选 layer0（空 chunk 最老、层号小）。
    auto d = p.next(1);
    CHECK(d.k == chunk_pager::kind::free);
    CHECK(d.layer == 0 && d.chunk == 1);
}

// ── K1：88-slot 窗口 + chunk=10（非整除）→ 明确拒绝 ─────────────────────────
// 断言构造被拒绝，并且错误信息可定位（比 CHECK_THROWS 多一层：拒绝语义明确）。
template <typename Fn>
static void expect_reject_with(const char * what, Fn && fn) {
    bool threw = false;
    std::string msg;
    try {
        fn();
    } catch (const std::invalid_argument & e) {
        threw = true;
        msg = e.what();
    } catch (...) {
        threw = true;
        msg = "<non-invalid_argument>";
    }
    CHECK(threw);
    if (threw) {
        CHECK(msg.find(what) != std::string::npos);
        if (msg.find(what) == std::string::npos) {
            std::fprintf(stderr, "  (unexpected message: %s)\n", msg.c_str());
        }
    }
}

static void test_geometry_88_chunk10_rejected() {
    SECTION("K1: 88-slot window + chunk=10 -> 9 pages, last 8");
    // 88 = cache 80 + prefetch K=8（K=8 修复后的 canonical window）。
    // 88 % 10 != 0：pager 构造必须明确拒绝，不能静默按 8 chunk 截断——否则
    // slot 80..87 会映射到不存在的 chunk 8（页表越界）。
    // 纯页表：88 % 10 != 0 不再拒绝；9 个物理页，最后一页 8 slot。
    {
        chunk_pager p(cfg(2, 88, 10));
        CHECK(p.chunks_per_layer() == 9);
        CHECK(p.chunk_of_slot(87) == 8);
        CHECK(p.chunk_slots(8) == 8);
        CHECK(p.chunk_first_slot(8) == 80);
        CHECK(p.info(0, 8, 0).n_slots == 8);
    }
    {
        chunk_pager p(cfg(1, 88, 9));   // ceil(88/9)=10
        CHECK(p.chunks_per_layer() == 10);
        CHECK(p.chunk_slots(9) == 7);
    }
    {
        chunk_pager p(cfg(1, 88, 13));  // ceil(88/13)=7, last 10
        CHECK(p.chunks_per_layer() == 7);
        CHECK(p.chunk_slots(6) == 10);
    }
    // 拒绝只发生在构造期：同一份 cfg 改成 11 立刻可用（无残留状态/无崩溃）
    chunk_pager ok(cfg(2, 88, 11));
    CHECK(ok.chunks_per_layer() == 8);
    CHECK(ok.slots_per_layer() == 88);
    // 对照：80/10（旧 W80 窗口）不回归
    chunk_pager w80(cfg(2, 80, 10));
    CHECK(w80.chunks_per_layer() == 8);
    CHECK(w80.slots_per_chunk() == 10);
    CHECK(w80.chunk_of_slot(79) == 7);
    CHECK_THROWS(w80.chunk_of_slot(80)); // 80 不在 80-slot 窗口内
    // pager 只校验"可整除"这一条几何约束；backend 约束（chunks ∈ [2,8]、
    // chunk_slots >= n_expert_used）不在 pager 里，必须由 runtime init 拒绝。
    // 例：88/8 = 11 chunks 在 pager 层是合法几何（会构造成功）。
    chunk_pager wide(cfg(1, 88, 8));
    CHECK(wide.chunks_per_layer() == 11);
    CHECK(wide.slots_per_chunk() == 8);
}

// ── K2：88-slot 窗口 + chunk=11（88/11 = 8 chunk）正常 ──────────────────────
static void test_geometry_88_chunk11() {
    SECTION("K2: 88-slot window + chunk=11 (8 chunks) normal");
    chunk_pager p(cfg(2, 88, 11));
    CHECK(p.n_layers() == 2);
    CHECK(p.slots_per_layer() == 88);
    CHECK(p.slots_per_chunk() == 11);
    CHECK(p.chunks_per_layer() == 8);
    CHECK(p.resident_chunks() == 2); // 只有 base chunk

    // 页表：slot 0..87 全覆盖，8 个 chunk 都是满宽 11（11×8 == 88，末块不短）
    for (int32_t slot = 0; slot < 88; ++slot) {
        CHECK(p.chunk_of_slot(slot) == slot / 11);
    }
    for (int32_t chunk = 0; chunk < 8; ++chunk) {
        CHECK(p.chunk_first_slot(chunk) == 11 * chunk);
        CHECK(p.chunk_slots(chunk) == 11);
    }
    // prefetch 区（80..87）落在最后一个 chunk：chunk 7 覆盖 cache 尾部 77..79 + prefetch 80..87
    CHECK(p.chunk_of_slot(76) == 6);
    CHECK(p.chunk_of_slot(77) == 7);
    CHECK(p.chunk_of_slot(79) == 7); // cache 最后一个 slot
    CHECK(p.chunk_of_slot(80) == 7); // prefetch 起点
    CHECK(p.chunk_of_slot(87) == 7); // 窗口最后一个 slot
    // 越界保护按 88（不是 80）为界
    CHECK_THROWS(p.chunk_of_slot(88));
    CHECK_THROWS(p.chunk_of_slot(-1));
    CHECK_THROWS(p.chunk_first_slot(8));
    CHECK_THROWS(p.chunk_slots(-1));
    CHECK_THROWS(p.touch(0, 88, 1));
    CHECK_THROWS(p.touch(0, -1, 1));

    // base 常驻；chunk 1..7 absent/cold；计数恒等式
    for (int32_t layer = 0; layer < 2; ++layer) {
        CHECK(p.resident(layer, 0));
        CHECK(p.class_of(layer, 0, 0) == chunk_pager::cls::warm);
        for (int32_t c = 1; c < 8; ++c) {
            CHECK(!p.resident(layer, c));
            CHECK(p.class_of(layer, c, 0) == chunk_pager::cls::cold);
        }
        CHECK(p.resident_chunks_in_layer(layer) == 1);
        CHECK(p.absent_chunks_in_layer(layer) == 7);
    }

    // touch：base chunk 的 slot 命中；absent chunk（含 prefetch 区）返回 false 且不越界
    CHECK(p.touch(0, 0, 10));
    CHECK(p.touch(0, 10, 10));  // base 最后一个 slot（chunk 0 = 0..10）
    CHECK(!p.touch(0, 11, 10)); // chunk 1 absent
    CHECK(!p.touch(0, 80, 10)); // prefetch 区在 chunk 7，absent
    CHECK(!p.touch(0, 87, 10));
    CHECK(p.pending_shortage(0) == 0); // touch 只记录年龄，shortage 由 runtime note

    // 增长：一次一个 alloc；apply 后新 chunk 的 slot 可 touch，info 页表正确
    p.note_shortage(0);
    const auto a = p.next(20);
    expect_action(a, chunk_pager::kind::alloc, 0, 1);
    CHECK(p.can_alloc(a.layer, a.chunk));
    p.apply_alloc(a.layer, a.chunk, 20);
    CHECK(p.resident_chunks() == 3);
    CHECK(p.touch(0, 11, 21));
    CHECK(p.touch(0, 21, 22)); // chunk 1 = 11..21
    const auto i1 = p.info(0, 1, 22);
    CHECK(i1.resident);
    CHECK(i1.first_slot == 11);
    CHECK(i1.n_slots == 11);
    CHECK(i1.last_age == 22);
    CHECK(p.class_of(0, 1, 22) == chunk_pager::cls::warm); // hot_age = 0

    // 预算：base floor = 2（2 层），全窗 = 2 × 8 = 16
    CHECK_THROWS(p.set_budget(1));
    p.set_budget(16);
    CHECK(p.budget() == 16);

    // 有界 token 循环（覆盖 88 个 slot，含 prefetch 80..87），预算 0 = 全窗
    chunk_pager r(cfg(4, 88, 11, 0, 320)); // 4 层 × 8 chunk = 32 容量
    const int32_t cap = 4 * 8;
    const int32_t base_total = 4;
    int64_t age = 1;
    int32_t allocs = 0;
    int32_t frees = 0;
    int32_t prev_resident = r.resident_chunks();
    int32_t touches = 0;
    for (int t = 0; t < 40; ++t) {
        for (int32_t layer = 0; layer < 4; ++layer) {
            for (int32_t k = 0; k < 8; ++k) {
                const int32_t slot = (int32_t) ((age * 37 + layer * 11 + k * 5) % 88);
                CHECK(slot >= 0 && slot < r.slots_per_layer());
                ++touches;
                if (!r.touch(layer, slot, age)) r.note_shortage(layer);
            }
        }
        const auto act = r.next(age);
        if (act.k == chunk_pager::kind::alloc) {
            CHECK(act.layer >= 0 && act.layer < 4);
            CHECK(act.chunk >= 1 && act.chunk < 8); // 永不 alloc base；chunk 在页表内
            CHECK(r.can_alloc(act.layer, act.chunk));
            r.apply_alloc(act.layer, act.chunk, age);
            ++allocs;
        } else if (act.k == chunk_pager::kind::free) {
            CHECK(act.layer >= 0 && act.layer < 4);
            CHECK(act.chunk >= 1 && act.chunk < 8);
            CHECK(r.can_free(act.layer, act.chunk, age));
            r.apply_free(act.layer, act.chunk);
            ++frees;
        }
        const int32_t res = r.resident_chunks();
        CHECK(res >= base_total && res <= cap);
        CHECK(res == base_total + allocs - frees);
        if (t > 0) CHECK(res - prev_resident >= -1 && res - prev_resident <= 1);
        prev_resident = res;
        age += 4 * 8; // 一个 token 的全局 slot 更新量（4 层 × 8 touch）
    }
    CHECK(touches == 40 * 4 * 8);
    CHECK(allocs > 0);
    CHECK(frees == 0); // 预算 0 = 全窗 → 只增长、不回收

    // 填满全窗（显式 note 所有层：满层没有 absent 时不算 alloc 目标，V12b 语义）
    int64_t fill_age = age;
    int guard = 0;
    while (r.has_absent_any() && guard++ < 200) {
        for (int32_t layer = 0; layer < 4; ++layer) r.note_shortage(layer);
        const auto a2 = r.next(fill_age);
        if (a2.k != chunk_pager::kind::alloc) break;
        CHECK(a2.chunk >= 1 && a2.chunk < 8);
        r.apply_alloc(a2.layer, a2.chunk, fill_age);
        ++fill_age;
    }
    CHECK(guard < 200);
    CHECK(r.resident_chunks() == cap);
    CHECK(!r.has_absent_any());
    CHECK(!r.has_alloc_target()); // 全窗已满：没有可分配目标
    // 末块页表：chunk 7 = 77..87（含 prefetch 区）
    const auto i7 = r.info(0, 7, fill_age);
    CHECK(i7.resident);
    CHECK(i7.first_slot == 77);
    CHECK(i7.n_slots == 11);
    CHECK(r.chunk_of_slot(87) == 7);
    // 全窗已满时再 note shortage：不回收、不增长（V12），也不越界
    r.note_shortage(0);
    CHECK(r.next(fill_age).k == chunk_pager::kind::none);
    CHECK(r.resident_chunks() == cap);
    CHECK(r.counters().frees == 0);
}

// ── P1：投机解码的 base 容量（rows × top_k）─────────────────────────────────
static chunk_pager::config cfg_rows(int32_t rows, int32_t top_k, int32_t width = 80,
                                    int32_t per = 10, int32_t budget = 0) {
    chunk_pager::config c;
    c.n_layers = 2;
    c.slots_per_layer = width;
    c.slots_per_chunk = per;
    c.max_resident_chunks = budget;
    c.hot_age = 0;
    c.base_chunks = 0;      // 0 = 按批宽自动推导
    c.rows = rows;
    c.n_expert_used = top_k;
    c.n_expert = 256;
    return c;
}

static void test_p1_base_capacity_rows() {
    SECTION("P1-1 base chunk 数随 rows 推导（rows=1 保持旧行为）");
    // rows=1 → base = 1（与旧实现逐字节一致）
    chunk_pager p1(cfg_rows(1, 8));
    CHECK(p1.base_chunks() == 1);
    CHECK(p1.base_slots() == 10);
    CHECK(p1.resident_chunks() == 2);   // 2 层 × 1 base

    // rows=2 → 需要 16 slot → ceil(16/10) = 2 chunk
    chunk_pager p2(cfg_rows(2, 8));
    CHECK(p2.base_chunks() == 2);
    CHECK(p2.base_slots() == 20);
    CHECK(p2.resident_chunks() == 4);

    // rows=4 → 需要 32 slot → ceil(32/10) = 4 chunk（用户要求的 8×4）
    chunk_pager p4(cfg_rows(4, 8));
    CHECK(p4.base_chunks() == 4);
    CHECK(p4.base_slots() == 40);       // 40 >= 32：多出的 8 是 chunk 粒度余量
    CHECK(p4.resident_chunks() == 8);   // 2 层 × 4 base

    // rows=4 时 base 也要留出可分页的 chunk
    CHECK(p4.base_chunks() < p4.chunks_per_layer());
}

static void test_p1_base_capacity_multi_layer_w80() {
    SECTION("P1-2 真实几何 W80/8 chunk：rows=4 → base=4 chunk/层 = 40 slot");
    chunk_pager::config c = cfg_rows(4, 8, 80, 10);
    c.n_layers = 40;
    chunk_pager p(c);
    CHECK(p.chunks_per_layer() == 8);
    CHECK(p.base_chunks() == 4);
    CHECK(p.base_slots() == 40);
    CHECK(p.resident_chunks() == 160);          // 40 层 × 4
    // 满窗 = 40 × 8 = 320 chunk；base 占 160，恰好一半
    CHECK(p.chunks_per_layer() * 40 == 320);
}

static void test_p1_base_capacity_n_expert_clamp() {
    SECTION("P1-3 rows*top_k 超过 n_expert 时按 n_expert 夹紧");
    chunk_pager::config c = cfg_rows(4, 8);
    c.n_expert = 16;                    // 全库只有 16 个专家 → 最坏并集是 16 不是 32
    chunk_pager p(c);
    CHECK(p.base_chunks() == 2);        // ceil(16/10)
    CHECK(p.base_slots() == 20);

    // n_expert 不设 = 不做上限夹紧
    chunk_pager::config c2 = cfg_rows(4, 8);
    c2.n_expert = 0;
    chunk_pager p2(c2);
    CHECK(p2.base_chunks() == 4);
}

static void test_p1_base_reserve_rows1() {
    SECTION("P1-7 rows=1 也要算预读保留位：8 pending + 8 互异 demand 必须装进 base");
    // 真实几何 W80 / chunk_slots=11（K=8）：旧实现 rows=1 → need=0 → base=1
    // （11 slot）。同窗 8 个 pending 预读 + 本行 8 个互异专家 = 16 slot，
    // 首次 demand 增长前就抛容量不足。
    {
        chunk_pager::config c = cfg_rows(1, 8, 88, 11);
        c.prefetch_slots = 8;
        chunk_pager p(c);
        CHECK(p.base_slots() >= 16);                  // 8（本行） + 8（预读）
        CHECK(p.base_chunks() == 2);                  // ceil(16/11)
        CHECK(p.base_slots() == 22);
    }
    // W80 / chunk_slots=10：16 slot → 2 chunk（保留旧测试里 rows=1 无预读 = 1 chunk）
    {
        chunk_pager::config c = cfg_rows(1, 8);
        c.prefetch_slots = 0;
        CHECK(chunk_pager(c).base_chunks() == 1);
        c.prefetch_slots = 8;
        chunk_pager p(c);
        CHECK(p.base_chunks() == 2);
        CHECK(p.base_slots() == 20);
    }
    // 显式 base_chunks 也要被同一判据拒绝（旧实现只在 rows>1 时校验）
    {
        chunk_pager::config c = cfg_rows(1, 8, 88, 11);
        c.prefetch_slots = 8;
        c.base_chunks = 1;                            // 11 < 8+8
        CHECK_THROWS(chunk_pager p(c));
        c.base_chunks = 2;                            // 22 >= 16
        CHECK(chunk_pager(c).base_slots() == 22);
    }
    // 窗口装不下：W77/11 = 7 chunk，最多 6 个 base（66 slot）< 64+8=72
    // → 自动推导和显式 base 都拒绝，而不是截断成 6 个 base 静默不够用。
    {
        chunk_pager::config c = cfg_rows(1, 64, 77, 11);
        c.prefetch_slots = 8;
        CHECK_THROWS(chunk_pager p(c));
        c.base_chunks = 6;
        CHECK_THROWS(chunk_pager q(c));
    }
    // n_expert 夹紧后按夹紧值算
    {
        chunk_pager::config c = cfg_rows(1, 8, 88, 11);
        c.prefetch_slots = 0;
        c.n_expert = 16;
        CHECK(chunk_pager(c).base_chunks() == 1);     // min(1*8,16)=8 → 1 chunk
    }
}

static void test_p1_base_capacity_rejects() {
    SECTION("P1-4 base 容量不足 / 几何装不下 → 明确拒绝");
    // 窗口太小：rows=4 需要 4 chunk 的 base，但整个窗口只有 4 chunk → 没有可分页的
    {
        const auto bad = cfg_rows(4, 8, 40, 10);
        CHECK_THROWS(chunk_pager p(bad));
    }
    // rows=4、窗口 5 chunk：base 4，剩 1 个可分页 → 允许
    {
        chunk_pager::config c = cfg_rows(4, 8, 50, 10);
        chunk_pager p(c);
        CHECK(p.base_chunks() == 4);
    }
    // 显式 base_chunks 不足 → 构造失败（给出需要的 slot 数）
    {
        const chunk_pager::config c = [] { auto x = cfg_rows(4, 8); x.base_chunks = 1; return x; }();
        CHECK_THROWS(chunk_pager p(c));   // 只有 10 slot，但需要 32
    }
    // 显式 base_chunks 够大 → 允许
    {
        chunk_pager::config c = cfg_rows(4, 8);
        c.base_chunks = 4;
        chunk_pager p(c);
        CHECK(p.base_chunks() == 4);
    }
    // base_chunks 超过每层 chunk 数 → 拒绝
    {
        const chunk_pager::config c = [] { auto x = cfg_rows(1, 8); x.base_chunks = 9; return x; }();
        CHECK_THROWS(chunk_pager p(c));
    }
    // 负数/非法 rows 拒绝
    {
        const auto bad_rows = [] { auto x = cfg_rows(1, 8); x.rows = 0; return x; }();
        CHECK_THROWS(chunk_pager p(bad_rows));
        const auto bad_topk = [] { auto x = cfg_rows(1, 8); x.n_expert_used = -1; return x; }();
        CHECK_THROWS(chunk_pager q(bad_topk));
    }
    // 预算低于 base floor → 拒绝（base_total = 2*4 = 8 > 4）
    {
        const auto bad = cfg_rows(4, 8, 80, 10, 4);
        CHECK_THROWS(chunk_pager p(bad));
    }
}

static void test_p1_base_never_reclaimed() {
    SECTION("P1-5 rows=4：所有 base chunk 常驻且永不回收（k8_pick_victim 下界）");
    chunk_pager p(cfg_rows(4, 8));
    for (int32_t layer = 0; layer < 2; ++layer) {
        for (int32_t chunk = 0; chunk < 4; ++chunk) {
            CHECK(p.resident(layer, chunk));
            CHECK(p.info(layer, chunk, 0).base);
            CHECK(!p.can_free(layer, chunk, 100));
        }
        // chunk >= base 才是可回收候选
        CHECK(!p.resident(layer, 4));
        CHECK(p.can_alloc(layer, 4));
    }
    // 预算收紧到 base floor：一个都收不掉（不能把 base 当作释放对象）
    p.set_budget(8);                    // = base_total
    CHECK(p.next(1).none());
    CHECK(p.resident_chunks() == 8);
    // 预算低于 base floor 直接拒绝（预算仍是 8）
    CHECK_THROWS(p.set_budget(7));
    p.set_budget(0);                    // 恢复全窗，后续才能增长

    // 增长只发生在 chunk >= base_chunks 的区间
    p.note_shortage(0);
    auto a = p.next(2);
    CHECK(a.k == chunk_pager::kind::alloc);
    CHECK(a.layer == 0);
    CHECK(a.chunk == 4);                // 不是 1/2/3（那些是 base）
    p.apply_alloc(a.layer, a.chunk, 2);
    CHECK(p.resident_chunks() == 9);

    // 压力释放也必须跳过 base：把预算临时收紧一格，收掉的是刚 alloc 的 chunk 4
    p.set_budget(8);
    auto f = p.next(3);
    CHECK(f.k == chunk_pager::kind::free);
    CHECK(f.chunk == 4);
    p.apply_free(f.layer, f.chunk, 3);
    CHECK(p.resident_chunks() == 8);
}

static void test_p1_base_rows1_unchanged() {
    SECTION("P1-6 rows=1 走旧路径：base=1，增长/回收序列与旧实现一致");
    chunk_pager::config c = cfg_rows(1, 8);
    chunk_pager p(c);
    CHECK(p.base_chunks() == 1);
    p.note_shortage(1);
    auto a = p.next(1);
    expect_action(a, chunk_pager::kind::alloc, 1, 1);   // 第一个非 base chunk
    p.apply_alloc(a.layer, a.chunk, 1);
    CHECK(p.resident_chunks() == 3);
}

static void test_p2_decide_watermarks() {
    SECTION("P2-1 decide(): grow_high / shrink_low 边界");
    chunk_pager::watermarks wm;   // 3 GiB / 1.5 GiB
    CHECK(wm.valid());
    // 单位一律 KB（1 GiB = 1024*1024 KB）。别把 GiB 算成 KiB 的平方。
    const int64_t three_gib = 3ll * 1024 * 1024;      // 3 GiB
    const int64_t one5_gib  = 1536ll * 1024;          // 1.5 GiB
    CHECK(wm.grow_high_kb == three_gib);
    CHECK(wm.shrink_low_kb == one5_gib);

    chunk_pager::decide_input in;
    in.resident = 100;
    in.base_total = 40;
    in.can_grow = true;

    // 内存未知 → hold
    in.memavail_kb = INT64_MIN;
    in.shortage_sum = 5;
    CHECK(chunk_pager::decide(in, wm).v == chunk_pager::verdict::hold);

    // 富余 + 有 shortage → grow_shortage
    in.memavail_kb = three_gib + 1;
    auto d = chunk_pager::decide(in, wm);
    CHECK(d.v == chunk_pager::verdict::grow_one);
    CHECK(d.why == chunk_pager::reason::grow_shortage);
    CHECK(d.dir == 1);

    // 正好等于 grow_high：不严格大于 → 不增长（滞回带内）
    in.memavail_kb = three_gib;
    d = chunk_pager::decide(in, wm);
    CHECK(d.v == chunk_pager::verdict::hold);
    CHECK(d.why == chunk_pager::reason::hold_hysteresis);

    // 富余但无 shortage，且默认要求 shortage → hold
    in.memavail_kb = three_gib + 1;
    in.shortage_sum = 0;
    CHECK(chunk_pager::decide(in, wm).v == chunk_pager::verdict::hold);

    // 放宽为"内存富余就长" → grow_headroom
    chunk_pager::watermarks wm2 = wm;
    wm2.grow_needs_shortage = false;
    d = chunk_pager::decide(in, wm2);
    CHECK(d.v == chunk_pager::verdict::grow_one);
    CHECK(d.why == chunk_pager::reason::grow_headroom);

    // 低于 shrink_low → free_one（不管 shortage 是多少）
    in.memavail_kb = one5_gib - 1;
    in.shortage_sum = 0;
    d = chunk_pager::decide(in, wm);
    CHECK(d.v == chunk_pager::verdict::free_one);
    CHECK(d.why == chunk_pager::reason::shrink_lowmem);
    CHECK(d.dir == -1);

    // 正好等于 shrink_low → 不释放（滞回带内）
    in.memavail_kb = one5_gib;
    CHECK(chunk_pager::decide(in, wm).v == chunk_pager::verdict::hold);

    // 中间地带 → hold_hysteresis，且方向沿用 last_dir
    in.memavail_kb = (three_gib + one5_gib) / 2;
    in.last_dir = -1;
    d = chunk_pager::decide(in, wm);
    CHECK(d.v == chunk_pager::verdict::hold);
    CHECK(d.why == chunk_pager::reason::hold_hysteresis);
    CHECK(d.dir == -1);
}

static void test_p2_decide_budget_and_base() {
    SECTION("P2-2 decide(): 预算满 / base 保护");
    chunk_pager::watermarks wm;
    const int64_t three_gib = 3ll * 1024 * 1024;     // KB
    const int64_t one5_gib  = 1536ll * 1024;         // KB

    chunk_pager::decide_input in;
    in.base_total = 40;
    in.can_grow = false;          // 全窗已满（没有 absent chunk）
    in.shortage_sum = 10;

    // 富余但没地方长 → hold（不回收）
    in.memavail_kb = three_gib + 1;
    in.resident = 320;
    in.budget = 0;
    CHECK(chunk_pager::decide(in, wm).v == chunk_pager::verdict::hold);

    // 预算满 + 富余 + 有 shortage → **不**为腾位置而 free
    in.can_grow = true;
    in.budget = 100;
    in.resident = 100;
    CHECK(chunk_pager::decide(in, wm).v == chunk_pager::verdict::hold);

    // 但内存低于 shrink_low 时，即使预算满也要释放
    in.memavail_kb = one5_gib - 1;
    auto d = chunk_pager::decide(in, wm);
    CHECK(d.v == chunk_pager::verdict::free_one);
    CHECK(d.why == chunk_pager::reason::shrink_lowmem);

    // base 保护：只剩 base 时，内存再低也不释放
    in.resident = 40;             // == base_total
    d = chunk_pager::decide(in, wm);
    CHECK(d.v == chunk_pager::verdict::hold);
    CHECK(d.why == chunk_pager::reason::none);

    // 外部覆盖：low_mb 抬高释放阈值 → 在 2 GiB 也触发释放
    in.resident = 100;
    in.memavail_kb = 2ll * 1024 * 1024;             // 2 GiB in KB
    CHECK(chunk_pager::decide(in, wm).v == chunk_pager::verdict::hold);
    chunk_pager::decide_input in2 = in;
    in2.override_low_kb = (int64_t) 2500 * 1024;   // 2.5 GiB
    CHECK(chunk_pager::decide(in2, wm).v == chunk_pager::verdict::free_one);
}

static void test_p2_decide_determinism() {
    SECTION("P2-3 decide() 纯函数：同输入恒同输出，且不读 /proc");
    chunk_pager::watermarks wm;
    chunk_pager::decide_input in;
    in.memavail_kb = 4ll * 1024 * 1024;             // 4 GiB in KB
    in.shortage_sum = 3;
    in.resident = 120;
    in.base_total = 40;
    in.can_grow = true;
    const auto a = chunk_pager::decide(in, wm);
    for (int i = 0; i < 100; ++i) {
        const auto b = chunk_pager::decide(in, wm);
        CHECK(b.v == a.v && b.why == a.why && b.dir == a.dir);
    }
    CHECK(std::string(a.name()) == "grow_shortage");
}


// ── P2：统一水位控制器 —— "长满要多少次 decode" 的前后对比 ─────────────────
// 模拟 runtime 的 tick：每边界最多 ops_max 次 next()+apply_alloc。
static void test_p2_time_to_fill() {
    SECTION("P2-4 满窗从 base 长满需要多少次 decode（前后对比）");
    // W80 / slot10 / 40 层 / rows=4 → base=4 chunk/层 = 160 常驻，满窗 320
    chunk_pager::config c;
    c.n_layers = 40;
    c.slots_per_layer = 80;
    c.slots_per_chunk = 10;
    c.base_chunks = 4;
    c.base_chunks = 4;   // 显式 4（等价于 rows=4 的推导值）
    c.grow_burst = 2;

    auto fill_ticks = [](chunk_pager & p, int32_t ops_max) {
        int64_t age = 0;
        int ticks = 0;
        while (p.has_absent_any() && ticks < 100000) {
            ++ticks;
            ++age;
            for (int32_t layer = 0; layer < p.n_layers(); ++layer) p.note_shortage(layer);
            for (int32_t op = 0; op < ops_max; ++op) {
                const auto a = p.next(age);
                if (a.k != chunk_pager::kind::alloc) break;
                p.apply_alloc(a.layer, a.chunk, age);
            }
        }
        return ticks;
    };

    // 旧默认：ops_max=4、grow_burst=2
    {
        chunk_pager p(c);
        CHECK(p.resident_chunks() == 160);
        const int ticks = fill_ticks(p, 4);
        CHECK(p.resident_chunks() == 320);
        // 需要补 160 个 chunk，每 tick 最多 4 个 → 40 个 tick
        CHECK(ticks == 40);
    }
    // ops_max=1（最保守）：160 tick
    {
        chunk_pager p(c);
        const int ticks = fill_ticks(p, 1);
        CHECK(ticks == 160);
    }
    // ops_max=16：10 tick
    {
        chunk_pager p(c);
        const int ticks = fill_ticks(p, 16);
        CHECK(ticks == 10);
    }

    // 对照 rows=1（base=1）：要补 280 个 chunk
    chunk_pager::config c1;
    c1.n_layers = 40; c1.slots_per_layer = 80; c1.slots_per_chunk = 10;
    c1.base_chunks = 1; c1.grow_burst = 2;
    chunk_pager p1(c1);
    CHECK(p1.resident_chunks() == 40);
    const int ticks1 = fill_ticks(p1, 4);
    CHECK(p1.resident_chunks() == 320);
    CHECK(ticks1 == 70);    // ceil(280/4)
}

static void test_p2_no_grow_and_free_conflict() {
    SECTION("P2-5 统一判定：任何时刻不会同时给出 grow 与 free");
    chunk_pager::watermarks wm;
    // 扫过整个内存区间：每个点只可能有一个方向
    for (int64_t mb = 0; mb <= 6000; mb += 37) {
        chunk_pager::decide_input in;
        in.memavail_kb = mb * 1024;
        in.shortage_sum = 7;
        in.resident = 200;
        in.budget = 0;
        in.base_total = 160;
        in.can_grow = true;
        const auto d = chunk_pager::decide(in, wm);
        // verdict 只有一个值：grow 与 free 互斥（结构上如此，这里断言语义）
        CHECK(d.v == chunk_pager::verdict::grow_one ||
              d.v == chunk_pager::verdict::free_one ||
              d.v == chunk_pager::verdict::hold);
        // 内存低于下限时必须 free（有可回收）
        if (mb * 1024 < wm.shrink_low_kb) CHECK(d.v == chunk_pager::verdict::free_one);
        // 内存高于上沿且缺槽位必须 grow
        if (mb * 1024 > wm.grow_high_kb) CHECK(d.v == chunk_pager::verdict::grow_one);
    }
}

static void test_p2_boundary_semantics() {
    SECTION("P2-6 验收要求的两类边界情形");
    chunk_pager::watermarks wm;                       // 3 GiB / 1.5 GiB
    const int64_t gib = 1024ll * 1024;
    chunk_pager::decide_input in;
    in.resident = 200; in.base_total = 160; in.can_grow = true; in.budget = 0;

    // (a) 内存富余但**无 shortage**：默认策略下 hold（不无脑把全窗映射满）
    in.memavail_kb = 8 * gib;
    in.shortage_sum = 0;
    auto d = chunk_pager::decide(in, wm);
    CHECK(d.v == chunk_pager::verdict::hold);
    CHECK(d.why == chunk_pager::reason::hold_hysteresis);
    // 打开 headroom（grow_needs_shortage=false）→ 富余就长
    chunk_pager::watermarks wh = wm;
    wh.grow_needs_shortage = false;
    d = chunk_pager::decide(in, wh);
    CHECK(d.v == chunk_pager::verdict::grow_one);
    CHECK(d.why == chunk_pager::reason::grow_headroom);

    // (b) 内存紧张但**有 shortage**：必须 free，绝不 grow
    in.memavail_kb = 1 * gib;
    in.shortage_sum = 50;
    d = chunk_pager::decide(in, wm);
    CHECK(d.v == chunk_pager::verdict::free_one);
    CHECK(d.why == chunk_pager::reason::shrink_lowmem);
    CHECK(d.dir == -1);
}


// ── P2 回归：headroom 必须与 shortage 路径并列（不被 `if (!shortage)` 挡住）──
// 历史缺陷：headroom 分支曾在 `if (!shortage)` 之内 → 只要有热层一直 shortage，
// 冷层就永远轮不到增长，而总数看起来仍接近满窗（157/160）。见
// exps/chunk-paging-20261119/scripts/pager-fairness-sim.cpp 实验 B/C1。
static void test_p2_headroom_not_blocked_by_shortage() {
    SECTION("P2-7 headroom 不被 shortage 挡住（冷层饿死回归用例）");
    chunk_pager::config c;
    c.n_layers = 40; c.slots_per_layer = 80; c.slots_per_chunk = 20;
    c.base_chunks = 1; c.grow_burst = 2;
    chunk_pager p(c);
    CHECK(p.chunks_per_layer() == 4);

    // headroom 开：注入"内存富余"
    p.set_memavail_kb(4ll * 1024 * 1024);     // 4 GiB
    p.set_grow_floor_kb(1ll * 1024 * 1024);   // 门限 1 GiB

    // 每 token 只有 layer 1..39 有 shortage；layer 0 永远没有
    for (int tok = 1; tok <= 200; ++tok) {
        for (int32_t l = 1; l < 40; ++l) p.note_shortage(l);
        for (int op = 0; op < 4; ++op) {
            const auto a = p.next(tok);
            if (a.k != chunk_pager::kind::alloc) break;
            p.apply_alloc(a.layer, a.chunk, tok);
        }
    }
    // 修复前：layer 0 永远是 1（只有 base）
    CHECK(p.resident_chunks_in_layer(0) == 4);
    CHECK(p.resident_chunks() == 160);

    // 关掉 headroom（门限 0）→ 冷层必须仍停在 base（证明确实是 headroom 在起作用）
    chunk_pager q(c);
    for (int tok = 1; tok <= 200; ++tok) {
        for (int32_t l = 1; l < 40; ++l) q.note_shortage(l);
        for (int op = 0; op < 4; ++op) {
            const auto a = q.next(tok);
            if (a.k != chunk_pager::kind::alloc) break;
            q.apply_alloc(a.layer, a.chunk, tok);
        }
    }
    CHECK(q.resident_chunks_in_layer(0) == 1);   // 没有 headroom 就饿死（预期行为）
    CHECK(q.resident_chunks() == 157);
}

static void test_p2_headroom_still_gated_by_memory() {
    SECTION("P2-8 headroom 移出后仍受内存门限约束（不会无脑长满）");
    chunk_pager::config c;
    c.n_layers = 40; c.slots_per_layer = 80; c.slots_per_chunk = 20;
    c.base_chunks = 1; c.grow_burst = 2;
    chunk_pager p(c);
    // 内存**低于**门限
    p.set_memavail_kb(512ll * 1024);          // 512 MiB
    p.set_grow_floor_kb(1ll * 1024 * 1024);   // 门限 1 GiB
    for (int tok = 1; tok <= 50; ++tok) {
        for (int32_t l = 0; l < 40; ++l) p.note_shortage(l);
        for (int op = 0; op < 4; ++op) {
            const auto a = p.next(tok);
            if (a.k != chunk_pager::kind::alloc) break;
            p.apply_alloc(a.layer, a.chunk, tok);
        }
    }
    CHECK(p.resident_chunks() == 40);   // 一个都没长
}

static void test_p2_headroom_respects_budget() {
    SECTION("P2-9 headroom 不越过预算");
    chunk_pager::config c;
    c.n_layers = 40; c.slots_per_layer = 80; c.slots_per_chunk = 20;
    c.base_chunks = 1; c.grow_burst = 2; c.max_resident_chunks = 60;
    chunk_pager p(c);
    p.set_memavail_kb(8ll * 1024 * 1024);
    p.set_grow_floor_kb(1ll * 1024 * 1024);
    for (int tok = 1; tok <= 200; ++tok) {
        for (int op = 0; op < 4; ++op) {
            const auto a = p.next(tok);
            if (a.k != chunk_pager::kind::alloc) break;
            p.apply_alloc(a.layer, a.chunk, tok);
        }
    }
    CHECK(p.resident_chunks() == 60);
    CHECK(p.counters().alloc_rejected_budget == 0);
}

static void test_p2_budget_full_free_gated_by_memory() {
    SECTION("P2-10 满预算腾位 free 同样受内存门限约束（低内存时不白丢 chunk）");
    chunk_pager::config c;
    c.n_layers = 2; c.slots_per_layer = 30; c.slots_per_chunk = 10;
    c.base_chunks = 1; c.max_resident_chunks = 3;
    chunk_pager p(c);

    // Layer 0 分配一个 growth chunk，使常驻数恰好达到 budget=3
    p.apply_alloc(0, 1, /*age=*/1);
    p.set_live_slots(0, 1, 5);
    CHECK(p.resident_chunks() == 3);

    // Layer 1 出现 shortage 且有 absent chunk，满足 has_alloc_target()
    p.note_shortage(1);
    CHECK(p.has_alloc_target());

    // 1) 内存低于门限：满预算下不应 free 腾位（紧接着的 alloc 会被门限挡住）
    p.set_grow_floor_kb(1ll * 1024 * 1024);   // 1 GiB
    p.set_memavail_kb(512ll * 1024);          // 512 MiB
    CHECK(!p.memavail_allows(0));
    CHECK(p.next(/*age=*/2).none());
    CHECK(p.resident_chunks() == 3);

    // 2) 负值 memavail_kb（非 INT64_MIN）按 fail-safe 紧张处理：同样不腾位
    p.set_memavail_kb(-1);
    CHECK(!p.memavail_allows(0));
    CHECK(p.next(/*age=*/2).none());

    // 3) 超预算压力回收（step 1）不受 grow_floor_kb 阻塞：收紧预算后仍能正常 free
    p.set_memavail_kb(512ll * 1024);
    p.set_budget(2);
    expect_action(p.next(/*age=*/2), chunk_pager::kind::free, 0, 1);
    p.set_budget(3);

    // 4) 内存恢复至门限以上后，满预算恢复“先 free 腾位 → 下次 alloc”行为
    p.set_memavail_kb(2ll * 1024 * 1024);     // 2 GiB
    CHECK(p.memavail_allows(0));
    const auto a_free = p.next(/*age=*/2);
    expect_action(a_free, chunk_pager::kind::free, 0, 1);
    p.apply_free(a_free.layer, a_free.chunk, /*age=*/2);
    const auto a_alloc = p.next(/*age=*/2);
    expect_action(a_alloc, chunk_pager::kind::alloc, 1, 1);
    CHECK(a_alloc.why == chunk_pager::reason::shortage);
    p.apply_alloc(a_alloc.layer, a_alloc.chunk, /*age=*/2);
    CHECK(p.resident_chunks() == 3);
}

static void test_evict_priority() {
    SECTION("Z: set_evict_priority sheds higher-priority layers first");
    chunk_pager::config c;
    c.n_layers = 4; c.slots_per_layer = 40; c.slots_per_chunk = 10;
    c.base_chunks = 2; c.max_resident_chunks = 0;
    chunk_pager p(c);
    // Reject mismatched size
    CHECK_THROWS(p.set_evict_priority({1, 2}));
    // Higher priority = evict first: L2 (100) > L3 (80) > L1 (40) > L0 (10)
    p.set_evict_priority({10, 40, 100, 80});
    int64_t age = 1;
    for (int32_t g = 2; g < 4; ++g) {
        for (int32_t l = 0; l < 4; ++l) {
            p.apply_alloc(l, g, age++);
            p.set_live_slots(l, g, 5);
        }
    }
    CHECK(p.resident_chunks() == 16);
    // Shrink 4 chunks: pressure eviction sheds deepest layers first in Decode
    // evict_priority order (L2 -> L3 -> L1 -> L0), taking highest chunk index 3
    // so every layer drops uniformly 4 -> 3 while keeping lower chunks compact.
    const std::pair<int32_t, int32_t> expected[4] = {{2, 3}, {3, 3}, {1, 3}, {0, 3}};
    for (int i = 0; i < 4; ++i) {
        p.set_budget(p.resident_chunks() - 1);
        const auto a = p.next(age++);
        expect_action(a, chunk_pager::kind::free, expected[i].first, expected[i].second);
        p.apply_free(a.layer, a.chunk);
    }
    CHECK(p.resident_chunks_in_layer(0) == 3);
    CHECK(p.resident_chunks_in_layer(1) == 3);
    CHECK(p.resident_chunks_in_layer(2) == 3);
    CHECK(p.resident_chunks_in_layer(3) == 3);

    // Budget-full with evict_priority configured: prealloc has already placed the calibrated
    // non-uniform distribution, so budget-full shortages must NOT steal chunks across layers
    // (preventing cold-layer cannibalization and mid-decode unmap/map churn).
    p.set_budget(p.resident_chunks());
    p.note_shortage(2);
    expect_action(p.next(age++), chunk_pager::kind::none, -1, -1);
    p.note_shortage(3);
    expect_action(p.next(age++), chunk_pager::kind::none, -1, -1);
    // Even if L0 (hot) has shortage while budget is full and L2 has a growth chunk, no steal:
    p.set_budget(p.resident_chunks() + 1);
    p.apply_alloc(2, 3, age++);
    p.apply_free(0, 2);
    p.set_budget(p.resident_chunks()); // full at 12: L0=2, L1=3, L2=4, L3=3
    p.note_shortage(0);
    expect_action(p.next(age + 5), chunk_pager::kind::none, -1, -1);
    // Raising budget (regrow) still allocates to the shortage layer cleanly:
    p.set_budget(p.resident_chunks() + 1);
    const auto regrow = p.next(age + 5);
    expect_action(regrow, chunk_pager::kind::alloc, 0, 2);
    p.apply_alloc(regrow.layer, regrow.chunk, age + 5);

    // Production non-uniform geometry with base_chunks=1 and equal-priority layers:
    // pressure shrink sheds deepest layers first while protecting the feasible
    // 2-chunk floor, then relaxes cleanly to evict_priority order down to base=1
    // when budget drops below 2 * n_layers.
    chunk_pager::config c1;
    c1.n_layers = 4; c1.slots_per_layer = 240; c1.slots_per_chunk = 60;
    c1.base_chunks = 1; c1.max_resident_chunks = 10;
    chunk_pager p1(c1);
    p1.set_evict_priority({10, 40, 100, 100}); // L2 & L3 equal coldest priority
    int64_t a1 = 1;
    // Non-uniform layout: L0=4, L1=2, L2=2, L3=2 (total 10 = budget)
    for (int32_t g = 1; g < 4; ++g) p1.apply_alloc(0, g, a1++);
    p1.apply_alloc(1, 1, a1++);
    p1.apply_alloc(2, 1, a1++);
    p1.apply_alloc(3, 1, a1++);
    CHECK(p1.resident_chunks() == 10);
    p1.note_shortage(1);
    p1.note_shortage(2);
    expect_action(p1.next(a1 + 5), chunk_pager::kind::none, -1, -1);
    CHECK(p1.resident_chunks_in_layer(2) == 2);
    CHECK(p1.resident_chunks_in_layer(3) == 2);
    // Pressure shrink to 8 (feasible 2-chunk floor): sheds deepest L0 highest chunks first (3, then 2):
    p1.set_budget(8);
    CHECK(p1.effective_pressure_floor(0) == 2);
    auto sh1 = p1.next(a1 + 5);
    expect_action(sh1, chunk_pager::kind::free, 0, 3);
    p1.apply_free(sh1.layer, sh1.chunk);
    auto sh2 = p1.next(a1 + 6);
    expect_action(sh2, chunk_pager::kind::free, 0, 2);
    p1.apply_free(sh2.layer, sh2.chunk);
    CHECK(p1.resident_chunks_in_layer(0) == 2);
    CHECK(p1.resident(0, 0) && p1.resident(0, 1));
    CHECK(p1.resident_chunks_in_layer(2) == 2);
    CHECK(p1.resident_chunks_in_layer(3) == 2);
    // Further pressure shrink to 6 (< 2*4): relaxes floor to base=1 and sheds coldest L2 then L3:
    p1.set_budget(6);
    CHECK(p1.effective_pressure_floor(2) == 1);
    auto sh3 = p1.next(a1 + 7);
    expect_action(sh3, chunk_pager::kind::free, 2, 1);
    p1.apply_free(sh3.layer, sh3.chunk);
    auto sh4 = p1.next(a1 + 8);
    expect_action(sh4, chunk_pager::kind::free, 3, 1);
    p1.apply_free(sh4.layer, sh4.chunk);
    CHECK(p1.resident_chunks_in_layer(0) == 2);
    CHECK(p1.resident_chunks_in_layer(1) == 2);
    CHECK(p1.resident_chunks_in_layer(2) == 1);
    CHECK(p1.resident_chunks_in_layer(3) == 1);
}

static void seed_qwen4_boot_layout(chunk_pager & p,
                                   const std::vector<int32_t> & wt,
                                   int32_t cap,
                                   int64_t & age) {
    const int32_t n_pl = p.n_layers();
    const int32_t base_n = p.base_chunks();
    const int32_t k_chunks = p.chunks_per_layer();
    const int32_t cs = p.slots_per_chunk();
    std::vector<int32_t> prio((size_t) n_pl, 0);
    std::vector<int32_t> order((size_t) n_pl, 0);
    for (int32_t l = 0; l < n_pl; ++l) {
        prio[(size_t) l] = 1000 - wt[(size_t) l];
        order[(size_t) l] = l;
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return prio[(size_t) a] < prio[(size_t) b];
    });
    p.set_evict_priority(prio);

    std::vector<int32_t> res_c((size_t) n_pl, base_n);
    int32_t resident = n_pl * base_n;
    int32_t floor_c = base_n;
    if (k_chunks >= 3 && cap >= n_pl * 3) {
        floor_c = std::max<int32_t>(floor_c, 3);
    } else if (k_chunks >= 2 && cap >= n_pl * 2) {
        floor_c = std::max<int32_t>(floor_c, 2);
    }
    for (int32_t g = base_n; g < floor_c && resident < cap; ++g) {
        for (int32_t pl : order) {
            if (resident >= cap) break;
            p.apply_alloc(pl, g, age++);
            res_c[(size_t) pl] = g + 1;
            ++resident;
        }
    }
    double sum_wt = 0.0;
    for (int32_t w : wt) sum_wt += (double) w;
    const double mean_wt = sum_wt / (double) n_pl;
    const double avg_slots = (double) cap * (double) cs / (double) n_pl;
    while (resident < cap) {
        int32_t best_pl = -1;
        double best_def = -1e18;
        for (int32_t pl = 0; pl < n_pl; ++pl) {
            if (res_c[(size_t) pl] >= k_chunks) continue;
            const double desired = (double) wt[(size_t) pl] * (avg_slots / mean_wt);
            const double def = desired - (double) res_c[(size_t) pl] * (double) cs;
            if (best_pl < 0 || def > best_def + 1e-6 ||
                (std::abs(def - best_def) <= 1e-6 && prio[(size_t) pl] < prio[(size_t) best_pl])) {
                best_pl = pl;
                best_def = def;
            }
        }
        if (best_pl < 0) break;
        p.apply_alloc(best_pl, res_c[(size_t) best_pl], age++);
        ++res_c[(size_t) best_pl];
        ++resident;
    }
    CHECK(p.resident_chunks() == cap);
}

static std::vector<int32_t> qwen4_decode_weights_40() {
    return {
        236, 220, 232, 212, 204, 180, 152, 148, 148, 160,
        144, 148, 176, 188, 204, 152, 156, 176, 188, 156,
        136, 136, 184, 152, 132, 128, 160, 144, 132, 140,
        124, 144, 136, 132, 156, 144, 152, 160, 168, 216
    };
}

static void test_elastic_pressure_q2k_cal112_and_restore() {
    SECTION("Pressure floor: Q2_K cal112 9-chunk borrow protects all GDN layers and preserves Decode weights");
    const auto wt = qwen4_decode_weights_40();
    for (const int32_t spc : {10, 20, 60}) {
        chunk_pager::config c;
        c.n_layers            = 40;
        c.slots_per_layer     = 4 * spc;
        c.slots_per_chunk     = spc;
        c.base_chunks         = 1;
        c.max_resident_chunks = 112;
        chunk_pager p(c);
        int64_t age = 1;
        seed_qwen4_boot_layout(p, wt, 112, age);
        const auto orig_prio = p.evict_priority();

        // Simulate runtime chunk_paging_free_next() borrowing 9 chunks via
        // temporary budget-1 tightening followed by restoring orig_budget.
        for (int i = 0; i < 9; ++i) {
            const int32_t orig_budget = p.budget();
            p.set_budget(p.resident_chunks() - 1);
            const auto a = p.next(++age);
            p.set_budget(orig_budget);
            CHECK(a.k == chunk_pager::kind::free);
            if (a.k != chunk_pager::kind::free) break;
            // Must shed the highest resident chunk index to keep chunks compact.
            const int32_t res_before = p.resident_chunks_in_layer(a.layer);
            CHECK(a.chunk == res_before - 1);
            p.apply_free(a.layer, a.chunk, age);
        }
        CHECK(p.resident_chunks() == 103);
        int32_t cnt_1 = 0, cnt_2 = 0, cnt_3 = 0, cnt_4 = 0;
        for (int32_t l = 0; l < 40; ++l) {
            const int32_t r = p.resident_chunks_in_layer(l);
            CHECK(r >= 2); // zero GDN (or QSA) layers starved to 1 chunk
            // Resident chunks remain compact [0 .. r-1].
            for (int32_t g = 0; g < 4; ++g) {
                CHECK(p.resident(l, g) == (g < r));
            }
            if (r == 1) ++cnt_1;
            else if (r == 2) ++cnt_2;
            else if (r == 3) ++cnt_3;
            else if (r == 4) ++cnt_4;
        }
        CHECK(cnt_1 == 0);
        CHECK(cnt_2 == 17);
        CHECK(cnt_3 == 23);
        CHECK(cnt_4 == 0);
        // High-entropy early/late layers stay at 3 chunks instead of being double-evicted to 2.
        for (int32_t hot_l : {0, 1, 2, 3, 39}) {
            CHECK(p.resident_chunks_in_layer(hot_l) == 3);
        }

        // Simulate shrink_elastic_compute() restoring 9 chunks via round-robin cursor from L0.
        size_t cursor = 0;
        for (int i = 0; i < 9; ++i) {
            bool restored = false;
            for (int32_t k = 0; k < 40 && !restored; ++k) {
                const int32_t pl = (int32_t) ((cursor + (size_t) k) % 40u);
                for (int32_t g = 1; g < 4; ++g) {
                    if (!p.resident(pl, g)) {
                        p.apply_alloc(pl, g, ++age);
                        cursor = (size_t) (pl + 1) % 40u;
                        restored = true;
                        break;
                    }
                }
            }
            CHECK(restored);
        }
        CHECK(p.resident_chunks() == 112);
        // L0..L3 immediately rebound to 4 chunks for Decode, and Decode priority table is untouched.
        for (int32_t l = 0; l < 4; ++l) {
            CHECK(p.resident_chunks_in_layer(l) == 4);
        }
        for (int32_t l = 0; l < 40; ++l) {
            CHECK(p.resident_chunks_in_layer(l) >= 2);
        }
        CHECK(p.evict_priority() == orig_prio);
    }
}

static void test_elastic_pressure_smooth_120_threshold_16g_and_12g() {
    SECTION("Pressure floor: 16G (128->119) and 12G (130->118) relax smoothly across 3*n_layers");
    const auto wt = qwen4_decode_weights_40();
    for (const auto & scenario : std::vector<std::pair<int32_t, int32_t>>{{128, 9}, {130, 12}}) {
        const int32_t init_cap = scenario.first;
        const int32_t borrow   = scenario.second;
        chunk_pager::config c;
        c.n_layers            = 40;
        c.slots_per_layer     = 240;
        c.slots_per_chunk     = 60;
        c.base_chunks         = 1;
        c.max_resident_chunks = init_cap;
        chunk_pager p(c);
        int64_t age = 1;
        seed_qwen4_boot_layout(p, wt, init_cap, age);

        for (int i = 0; i < borrow; ++i) {
            const int32_t orig_budget = p.budget();
            const int32_t target = p.resident_chunks() - 1;
            p.set_budget(target);
            CHECK(p.effective_pressure_floor(0) == (target >= 120 ? 3 : 2));
            const auto a = p.next(++age);
            p.set_budget(orig_budget);
            CHECK(a.k == chunk_pager::kind::free);
            if (a.k != chunk_pager::kind::free) break;
            p.apply_free(a.layer, a.chunk, age);
        }
        CHECK(p.resident_chunks() == init_cap - borrow);
        int32_t cnt_2 = 0, cnt_3 = 0;
        for (int32_t l = 0; l < 40; ++l) {
            const int32_t r = p.resident_chunks_in_layer(l);
            CHECK(r >= 2 && r <= 3);
            if (r == 2) ++cnt_2;
            else if (r == 3) ++cnt_3;
        }
        CHECK(cnt_2 == 120 - (init_cap - borrow));
        CHECK(cnt_3 == 40 - cnt_2);
    }
}

static void test_elastic_pressure_q4_0_low_budget_fallback() {
    SECTION("Pressure floor: Q4_0 K=3 sheds deep layers before falling back to base floor");
    const auto wt = qwen4_decode_weights_40();
    // 1) K=3 budget 84 -> 72 (crosses 2*40=80): must shed all four 3-chunk layers first,
    //    so only 8 coldest layers drop to 1 chunk (never crossing base=1).
    {
        chunk_pager::config c;
        c.n_layers            = 40;
        c.slots_per_layer     = 96;
        c.slots_per_chunk     = 32;
        c.base_chunks         = 1;
        c.max_resident_chunks = 84;
        chunk_pager p(c);
        int64_t age = 1;
        seed_qwen4_boot_layout(p, wt, 84, age);
        p.set_budget(72);
        while (p.resident_chunks() > 72) {
            const auto a = p.next(++age);
            CHECK(a.k == chunk_pager::kind::free);
            if (a.k != chunk_pager::kind::free) break;
            p.apply_free(a.layer, a.chunk, age);
        }
        CHECK(p.resident_chunks() == 72);
        int32_t cnt_1 = 0, cnt_2 = 0, cnt_3 = 0;
        for (int32_t l = 0; l < 40; ++l) {
            const int32_t r = p.resident_chunks_in_layer(l);
            CHECK(r >= p.base_chunks());
            if (r == 1) ++cnt_1;
            else if (r == 2) ++cnt_2;
            else if (r == 3) ++cnt_3;
        }
        CHECK(cnt_3 == 0);
        CHECK(cnt_2 == 32);
        CHECK(cnt_1 == 8);
    }
    // 2) Very low budget 64 -> 55 (< 2*40): makes deterministic progress down to 55 in
    //    Decode evict_priority order without crossing base_chunks=1.
    {
        chunk_pager::config c;
        c.n_layers            = 40;
        c.slots_per_layer     = 96;
        c.slots_per_chunk     = 32;
        c.base_chunks         = 1;
        c.max_resident_chunks = 64;
        chunk_pager p(c);
        int64_t age = 1;
        seed_qwen4_boot_layout(p, wt, 64, age);
        p.set_budget(55);
        while (p.resident_chunks() > 55) {
            const auto a = p.next(++age);
            CHECK(a.k == chunk_pager::kind::free);
            if (a.k != chunk_pager::kind::free) break;
            p.apply_free(a.layer, a.chunk, age);
        }
        CHECK(p.resident_chunks() == 55);
        for (int32_t l = 0; l < 40; ++l) {
            CHECK(p.resident_chunks_in_layer(l) >= p.base_chunks());
        }
    }
}

static void test_elastic_pressure_without_entropy_weights() {
    SECTION("Pressure floor: deterministic no-weight default sheds deepest layers first");
    chunk_pager::config c;
    c.n_layers            = 4;
    c.slots_per_layer     = 80;
    c.slots_per_chunk     = 20;
    c.base_chunks         = 1;
    c.max_resident_chunks = 0;
    chunk_pager p(c);
    int64_t age = 1;
    p.apply_alloc(0, 1, age++);
    p.apply_alloc(0, 2, age++);
    p.apply_alloc(1, 1, age++);
    p.apply_alloc(1, 2, age++);
    p.apply_alloc(2, 1, age++);
    p.apply_alloc(3, 1, age++);
    CHECK(p.resident_chunks() == 10);

    p.set_budget(9);
    const auto a1 = p.next(age++);
    expect_action(a1, chunk_pager::kind::free, 0, 1); // deepest layer (L0/L1 at 3), oldest empty chunk
    p.apply_free(a1.layer, a1.chunk, age);
    p.set_budget(8);
    const auto a2 = p.next(age++);
    expect_action(a2, chunk_pager::kind::free, 1, 1); // next deepest layer (L1 at 3)
    p.apply_free(a2.layer, a2.chunk, age);
    for (int32_t l = 0; l < 4; ++l) {
        CHECK(p.resident_chunks_in_layer(l) == 2);
    }
}

static void test_elastic_pressure_explicit_margin_floor_and_retry() {
    SECTION("Pressure floor: explicit margin/floor validation, failed-tx retry, and protected fallback");
    chunk_pager::config c;
    c.n_layers        = 3;
    c.slots_per_layer = 80;
    c.slots_per_chunk = 20;
    c.base_chunks     = 1;
    chunk_pager p(c);

    // Valid baseline policy, then verify failed validation leaves it intact (strong exception guarantee).
    chunk_pager::elastic_eviction_config policy;
    policy.resident_floor = {2, 2, 2};
    policy.compute_margin = {1, 9, 5}; // L1 highest compute margin (e.g., QSA)
    p.set_elastic_eviction_config(policy);

    chunk_pager::elastic_eviction_config bad;
    bad.resident_floor = {2, 2};
    CHECK_THROWS(p.set_elastic_eviction_config(bad));
    bad.resident_floor = {2, 2, 5};
    CHECK_THROWS(p.set_elastic_eviction_config(bad));
    bad.resident_floor = {};
    bad.compute_margin = {1, 2};
    CHECK_THROWS(p.set_elastic_eviction_config(bad));
    bad.compute_margin = {};
    bad.min_floor_chunks = -1;
    CHECK_THROWS(p.set_elastic_eviction_config(bad));
    CHECK(p.get_elastic_eviction_config().resident_floor == policy.resident_floor);
    CHECK(p.get_elastic_eviction_config().compute_margin == policy.compute_margin);

    int64_t age = 1;
    p.apply_alloc(0, 1, age++);
    p.apply_alloc(0, 2, age++);
    p.apply_alloc(0, 3, age++);
    p.apply_alloc(1, 1, age++);
    p.apply_alloc(1, 2, age++);
    p.apply_alloc(2, 1, age++);
    p.apply_alloc(2, 2, age++);
    CHECK(p.resident_chunks() == 10); // L0=4, L1=3, L2=3

    // Failed backend transaction / retry: set_budget(9) -> next() -> restore budget(10)
    // without calling apply_free() must leave zero stale pressure state, and retry gives
    // the exact same deterministic decision.
    p.set_budget(10);
    p.set_budget(9);
    const auto attempt1 = p.next(age + 1);
    expect_action(attempt1, chunk_pager::kind::free, 0, 3); // deepest layer, highest chunk index
    p.set_budget(10);
    expect_action(p.next(age + 2), chunk_pager::kind::none, -1, -1); // no leaked pressure state!
    p.set_budget(9);
    const auto attempt2 = p.next(age + 2);
    expect_action(attempt2, chunk_pager::kind::free, 0, 3); // deterministic retry
    p.apply_free(attempt2.layer, attempt2.chunk, age + 2);

    // Now all three layers are at depth 3; higher compute_margin (L1=9 > L2=5 > L0=1) is shed first.
    p.set_budget(8);
    const auto margin_pick = p.next(age + 3);
    expect_action(margin_pick, chunk_pager::kind::free, 1, 2);
    p.apply_free(margin_pick.layer, margin_pick.chunk, age + 3);

    // Explicit per-layer asymmetric floor: protect L0 at 3 chunks even while L2 is at 3 chunks.
    chunk_pager::elastic_eviction_config asym;
    asym.resident_floor = {3, 2, 2};
    asym.compute_margin = {10, 5, 1}; // L0 has higher margin, yet floor=3 must protect L0
    p.set_elastic_eviction_config(asym);
    p.set_budget(7); // floor sum 3+2+2 = 7 fits
    CHECK(p.effective_pressure_floor(0) == 3);
    const auto asym_pick = p.next(age + 4);
    expect_action(asym_pick, chunk_pager::kind::free, 2, 2); // L2 shed instead of protected-floor L0
    p.apply_free(asym_pick.layer, asym_pick.chunk, age + 4);
    CHECK(p.resident_chunks_in_layer(0) == 3);
    CHECK(p.resident_chunks_in_layer(1) == 2);
    CHECK(p.resident_chunks_in_layer(2) == 2);

    // Protected-layer fallback: when the only layer above floor (L0) is fully protected
    // (or skipped), pressure shrink relaxes to base_chunks_ so OOM shrink makes progress
    // on warm layers without touching protected/base chunks.
    p.set_protected(0, 1, true);
    p.set_protected(0, 2, true);
    p.set_budget(6); // floor sum 7 > 6 relaxes to base; also test feasible floor with protected deep layer
    const auto fb = p.next(age + 5);
    CHECK(fb.k == chunk_pager::kind::free);
    CHECK(fb.layer == 1 && fb.chunk == 1); // L1/L2 warm, L1 has higher margin (5 > 1)
    p.apply_free(fb.layer, fb.chunk, age + 5);
    CHECK(p.resident_chunks_in_layer(0) == 3); // protected chunks untouched
    CHECK(p.resident_chunks_in_layer(1) == 1);

    // Feasible explicit floor where the only layer above floor is protected:
    // L0=3 (protected chunks 1,2), L1=1, L2=2 (warm); set floor={2,1,2} (sum=5 <= budget=5)
    // while resident=6 > 5 -> Pass 1 sees only L0>floor(0) which is protected, Pass 2 frees L2!
    chunk_pager::elastic_eviction_config prot_floor;
    prot_floor.resident_floor = {2, 1, 2};
    p.set_elastic_eviction_config(prot_floor);
    p.set_budget(5);
    CHECK(p.effective_pressure_floor(2) == 2);
    const auto fb2 = p.next(age + 6);
    expect_action(fb2, chunk_pager::kind::free, 2, 1);
    p.apply_free(fb2.layer, fb2.chunk, age + 6);
    CHECK(p.resident_chunks() == 5);
}

int main() {
    test_grow_burst_default_one();
    test_grow_burst_accumulate();
    test_grow_burst_tie_break();
    test_grow_burst_budget();
    test_grow_burst_validation();
    test_skip_free_layers();
    test_geometry();
    test_geometry_88_chunk10_rejected();
    test_geometry_88_chunk11();
    test_classes();
    test_alloc();
    test_budget();
    test_free_order();
    test_counters();
    test_trace_queries();
    test_determinism();
    test_edge_cases();
    test_no_same_age_reclaim();
    test_shortage_without_absent();
    test_no_alloc_target_no_reclaim();
    test_sim_40x8x200_unlimited();
    test_sim_40x8x200_determinism();
    test_sim_40x8x200_base_floor();
    test_sim_pressure_tighten();
    test_random_invariants();
    test_p1_base_capacity_rows();
    test_p1_base_capacity_multi_layer_w80();
    test_p1_base_capacity_n_expert_clamp();
    test_p1_base_reserve_rows1();
    test_p1_base_capacity_rejects();
    test_p1_base_never_reclaimed();
    test_p1_base_rows1_unchanged();
    test_p2_decide_watermarks();
    test_p2_decide_budget_and_base();
    test_p2_decide_determinism();
    test_p2_time_to_fill();
    test_p2_no_grow_and_free_conflict();
    test_p2_boundary_semantics();
    test_p2_headroom_not_blocked_by_shortage();
    test_p2_headroom_still_gated_by_memory();
    test_p2_headroom_respects_budget();
    test_p2_budget_full_free_gated_by_memory();
    test_evict_priority();
    test_elastic_pressure_q2k_cal112_and_restore();
    test_elastic_pressure_smooth_120_threshold_16g_and_12g();
    test_elastic_pressure_q4_0_low_budget_fallback();
    test_elastic_pressure_without_entropy_weights();
    test_elastic_pressure_explicit_margin_floor_and_retry();

    // ── live_union under chunk_paging (omits static +prefetch_slots reserve) ─
    {
        // W=32 total (4x8), rows=3, top-8, pf=8: rejected without live_union, valid with live_union.
        chunk_pager::config c32 = cfg(4, 32, 8);
        c32.rows = 3;
        c32.n_expert_used = 8;
        c32.n_expert = 256;
        c32.prefetch_slots = 8;
        c32.base_chunks = 0;
        c32.live_union = false;
        CHECK_THROWS(chunk_pager{c32});
        c32.live_union = true;
        chunk_pager p32(c32);
        CHECK(p32.base_chunks() == 3);
        CHECK(p32.base_slots() == 24);
        CHECK(p32.resident_chunks() == 12);
        // Grow chunk 3 on layer 0 then shrink back to base floor (never frees base chunks 0..2).
        p32.note_shortage(0);
        auto a = p32.next(1);
        CHECK(a.k == chunk_pager::kind::alloc && a.layer == 0 && a.chunk == 3);
        p32.apply_alloc(a.layer, a.chunk, 1);
        CHECK(p32.resident_chunks() == 13);
        p32.set_budget(12);
        auto f = p32.next(2);
        CHECK(f.k == chunk_pager::kind::free && f.layer == 0 && f.chunk == 3);
        p32.apply_free(f.layer, f.chunk, 2);
        CHECK(p32.resident_chunks() == 12);
        CHECK(p32.next(3).none());

        // W=48 total (4x12), rows=4, top-8, pf=8 -> base_chunks=3 (36 slots) with live_union.
        chunk_pager::config c48 = cfg(2, 48, 12);
        c48.rows = 4;
        c48.n_expert_used = 8;
        c48.n_expert = 256;
        c48.prefetch_slots = 8;
        c48.base_chunks = 0;
        c48.live_union = true;
        chunk_pager p48(c48);
        CHECK(p48.base_chunks() == 3);
        CHECK(p48.base_slots() == 36);

        // W=64 total (4x16), rows=6, top-8, pf=8 -> base_chunks=3 (48 slots) with live_union.
        chunk_pager::config c64 = cfg(2, 64, 16);
        c64.rows = 6;
        c64.n_expert_used = 8;
        c64.n_expert = 256;
        c64.prefetch_slots = 8;
        c64.base_chunks = 0;
        c64.live_union = true;
        chunk_pager p64(c64);
        CHECK(p64.base_chunks() == 3);
        CHECK(p64.base_slots() == 48);

        // Explicit base_chunks too small for rows*top_k still throws even with live_union=true.
        chunk_pager::config bad = c48;
        bad.base_chunks = 2; // 24 slots < 4*8=32
        CHECK_THROWS(chunk_pager{bad});

        // MAX_MAPS resident-capacity preservation under live_union:
        // W=192 (40L, 8 chunks x 24 slots, rows=6, top-8, pf=8): lu_base=2, pf_base=3.
        // Under MAX_MAPS=200 reserve=8 (152 growth maps): lu_eff=232 < 320, so keep pf_base=3 (272 chunks).
        CHECK(llama_moe::chunk_live_union_should_keep_pf_base(
                /*n_layers=*/40, /*chunks_per_layer=*/8, /*lu_base=*/2, /*pf_base=*/3,
                /*max_maps=*/200, /*map_reserve=*/8, /*pool_chunks=*/0, /*budget_mb=*/0, /*budget_chunks=*/0));
        // W=96 (40L, 8 chunks x 12 slots, rows=6, top-8, pf=8): lu_base=4, pf_base=5.
        // lu_eff=160+152=312 < 320, so keep pf_base=5 (full 320 chunks).
        CHECK(llama_moe::chunk_live_union_should_keep_pf_base(
                40, 8, 4, 5, 200, 8, 0, 0, 0));
        // W=32/48/64 (4 chunks, lu_base=3, pf_base=4): pf_base > chunks-1 -> keep lu_base=3!
        CHECK(!llama_moe::chunk_live_union_should_keep_pf_base(
                40, 4, 3, 4, 200, 8, 0, 0, 0));
        // Respect explicit budgets / global pool / unlimited maps / sufficient map budget:
        CHECK(!llama_moe::chunk_live_union_should_keep_pf_base(
                40, 8, 2, 3, /*max_maps=*/0, 8, 0, 0, 0));
        CHECK(!llama_moe::chunk_live_union_should_keep_pf_base(
                40, 8, 2, 3, 200, 8, /*pool_chunks=*/64, 0, 0));
        CHECK(!llama_moe::chunk_live_union_should_keep_pf_base(
                40, 8, 2, 3, 200, 8, 0, /*budget_mb=*/1024, 0));
        CHECK(!llama_moe::chunk_live_union_should_keep_pf_base(
                40, 8, 2, 3, 200, 8, 0, 0, /*budget_chunks=*/200));
        CHECK(!llama_moe::chunk_live_union_should_keep_pf_base(
                40, 8, 2, 3, /*max_maps=*/400, 8, 0, 0, 0));

        // Explicit pf_base=3 with live_union=true in chunk_pager succeeds and matches base_chunks=3.
        chunk_pager::config c192 = cfg(40, 192, 24);
        c192.rows = 6;
        c192.n_expert_used = 8;
        c192.n_expert = 256;
        c192.prefetch_slots = 8;
        c192.live_union = true;
        c192.base_chunks = 3;
        c192.max_resident_chunks = 272;
        chunk_pager p192(c192);
        CHECK(p192.base_chunks() == 3);
        CHECK(p192.base_slots() == 72);
        CHECK(p192.resident_chunks() == 120);
    }

    {
        SECTION("Decoupled prealloc/boot & elastic_compute repay RAM reserve resolution");
        // Neither env var explicit -> preserves legacy 1200 MiB default even when unset watermark defaults to 3072 MiB.
        CHECK(chunk_pager::resolve_prealloc_reserve_kib(false, 3072LL * 1024, false, 1536LL * 1024) == 1200LL * 1024);
        CHECK(chunk_pager::resolve_repay_reserve_kib(false, 3072LL * 1024, false, 1536LL * 1024) == 0);
        // Both watermarks explicit (RAM-tiered defaults): decoupled from grow_high (shrink_low + 150 MiB prealloc, +128 MiB repay).
        CHECK(chunk_pager::resolve_prealloc_reserve_kib(true, 1550LL * 1024, true, 1200LL * 1024) == 1350LL * 1024);
        CHECK(chunk_pager::resolve_prealloc_reserve_kib(true, 1450LL * 1024, true,  950LL * 1024) == 1100LL * 1024);
        CHECK(chunk_pager::resolve_prealloc_reserve_kib(true, 1000LL * 1024, true,  600LL * 1024) ==  750LL * 1024);
        CHECK(chunk_pager::resolve_prealloc_reserve_kib(true, 2400LL * 1024, true, 1600LL * 1024) == 1750LL * 1024);
        CHECK(chunk_pager::resolve_repay_reserve_kib(true, 1550LL * 1024, true, 1200LL * 1024) == 1328LL * 1024);
        CHECK(chunk_pager::resolve_repay_reserve_kib(true, 1450LL * 1024, true,  950LL * 1024) == 1078LL * 1024);
        CHECK(chunk_pager::resolve_repay_reserve_kib(true, 1000LL * 1024, true,  600LL * 1024) ==  728LL * 1024);
        CHECK(chunk_pager::resolve_repay_reserve_kib(true, 2400LL * 1024, true, 1600LL * 1024) == 1728LL * 1024);
        // Tight / inverted grow_high clamping: stays within [shrink_low, max(shrink_low, grow_high)].
        CHECK(chunk_pager::resolve_prealloc_reserve_kib(true, 1300LL * 1024, true, 1200LL * 1024) == 1300LL * 1024);
        CHECK(chunk_pager::resolve_repay_reserve_kib(true, 1280LL * 1024, true, 1200LL * 1024) == 1280LL * 1024);
        CHECK(chunk_pager::resolve_prealloc_reserve_kib(true, 1100LL * 1024, true, 1200LL * 1024) == 1200LL * 1024);
        CHECK(chunk_pager::resolve_repay_reserve_kib(true, 1100LL * 1024, true, 1200LL * 1024) == 1200LL * 1024);
        // Single-sided explicit overrides: shrink_low only -> shrink_low + buffer; grow_high only -> grow_high.
        CHECK(chunk_pager::resolve_prealloc_reserve_kib(false, 3072LL * 1024, true, 1600LL * 1024) == 1750LL * 1024);
        CHECK(chunk_pager::resolve_prealloc_reserve_kib(false, 3072LL * 1024, true,  800LL * 1024) ==  950LL * 1024);
        CHECK(chunk_pager::resolve_repay_reserve_kib(false, 3072LL * 1024, true, 1200LL * 1024) == 1328LL * 1024);
        CHECK(chunk_pager::resolve_prealloc_reserve_kib(true, 2000LL * 1024, false, 1536LL * 1024) == 2000LL * 1024);
        CHECK(chunk_pager::resolve_repay_reserve_kib(true, 2000LL * 1024, false, 1536LL * 1024) == 2000LL * 1024);

        // Elastic-compute repayment temporary budget helper.
        const size_t chunk_b = 60u * 1024u * 1024u;
        // Tightened budget (prev=104 < full=132) with resident=103 repaying 2 chunks (120 MiB) -> budget 105.
        CHECK(chunk_pager::resolve_repay_budget(104, 132, 103, 2u * chunk_b, chunk_b) == 105);
        // Never exceeds full_budget even if target_bytes is larger.
        CHECK(chunk_pager::resolve_repay_budget(130, 132, 130, 5u * chunk_b, chunk_b) == 132);
        // Unlimited budget (prev=0), target_bytes=0, or already at full_budget -> unchanged.
        CHECK(chunk_pager::resolve_repay_budget(0, 132, 103, 2u * chunk_b, chunk_b) == 0);
        CHECK(chunk_pager::resolve_repay_budget(104, 132, 103, 0, chunk_b) == 104);
        CHECK(chunk_pager::resolve_repay_budget(132, 132, 130, 2u * chunk_b, chunk_b) == 132);
        // Never shrinks below prev_budget if resident + need_chunks < prev_budget.
        CHECK(chunk_pager::resolve_repay_budget(110, 132, 103, 2u * chunk_b, chunk_b) == 110);
    }

    SECTION("a long media graph can consume prefill headroom after the first loan");
    {
        // Qwen4, W=92, base=3, one growth chunk per layer. At 82K
        // history the 272-row graph needed ~208 MiB even though only
        // (272 - 256) rows contributed to the upfront elastic loan.
        constexpr int64_t chunk_kb = 23 * 1728;
        constexpr int64_t floor_kb = 1024 * 1024;
        const int32_t chunks = pf_delta_missing_chunks(9, 23, 272, 8, 0, 0);
        CHECK(chunks == 9);
        const int64_t bank_kb = chunks * chunk_kb;
        int64_t available = 1051 * 1024;
        const auto reclaim_chunks = [&]() {
            const size_t deficit = pf_delta_reclaim_bytes(available, floor_kb, bank_kb);
            return (int64_t) ((deficit + chunk_kb * 1024 - 1) / (chunk_kb * 1024));
        };
        CHECK(reclaim_chunks() == 9);
        available += reclaim_chunks() * chunk_kb;
        CHECK(pf_delta_prealloc_mem_allows(available, floor_kb, bank_kb));
        available += chunk_kb - 208 * 1024;
        CHECK(!pf_delta_prealloc_mem_allows(available, floor_kb, bank_kb));
        CHECK(reclaim_chunks() == 4);
        available += reclaim_chunks() * chunk_kb;
        CHECK(pf_delta_prealloc_mem_allows(available, floor_kb, bank_kb));
        CHECK(reclaim_chunks() == 0);
    }

    SECTION("prefill headroom can only evict unprotected growth chunks");
    {
        auto config = cfg(40, 100, 25);
        config.base_chunks = 3;
        chunk_pager pager(config);
        for (int32_t layer = 0; layer < 40; ++layer) {
            pager.apply_alloc(layer, 3, 1);
            pager.set_protected(layer, 3, layer < 32);
        }
        constexpr int64_t chunk_kb = 44 * 1024;
        constexpr int64_t floor_kb = 1024 * 1024;
        int64_t available = 1051 * 1024;
        const auto reclaim = [&](int32_t missing) {
            const size_t target = pf_delta_reclaim_bytes(available, floor_kb, missing * chunk_kb);
            size_t freed = 0;
            while (freed < target) {
                pager.set_budget(pager.resident_chunks() - 1);
                const auto action = pager.next(2);
                if (action.k != chunk_pager::kind::free) {
                    break;
                }
                CHECK(action.chunk == 3 && action.layer >= 32);
                pager.apply_free(action.layer, action.chunk, 2);
                freed += chunk_kb * 1024;
                available += chunk_kb;
            }
            pager.set_budget(pager.resident_chunks());
            return freed;
        };
        CHECK(reclaim(7) == 7 * chunk_kb * 1024);
        CHECK(pf_delta_prealloc_mem_allows(available, floor_kb, 7 * chunk_kb));
        CHECK(reclaim(7) == 0);
        CHECK(reclaim(9) == chunk_kb * 1024); // only one more safe chunk
        CHECK(!pf_delta_prealloc_mem_allows(available, floor_kb, 9 * chunk_kb));
        CHECK(reclaim(9) == 0);
        CHECK(pager.resident_chunks() == 40 * 3 + 32);
        CHECK(pager.budget() == pager.resident_chunks());
    }

    SECTION("decide_paging_pressure: explicit SHRINK_LOW_MB steady-state vs urgent need_mb > 0");
    {
        auto make_input = [](bool pool_mode) {
            paging_pressure_input in;
            in.avail_kb = 1272LL * 1024;
            in.low_mb = 1876;
            in.high_mb = 2388;
            in.need_mb = 0;
            in.current_bytes = 200ULL * 55ULL * 1024ULL * 1024ULL;
            in.pressure_full_bytes = 220ULL * 55ULL * 1024ULL * 1024ULL;
            in.pool_mode = pool_mode;
            in.full_budget = 220;
            in.pager_budget = 220;
            in.resident = 200;
            in.base_total = 120;
            in.shortage_sum = 0;
            in.can_grow = true;
            in.shrink_low_explicit = true;
            in.grow_high_explicit = true;
            in.chunk_bytes = 55ULL * 1024ULL * 1024ULL;
            in.configured_watermarks.shrink_low_kb = 1200LL * 1024;
            in.configured_watermarks.grow_high_kb  = 1600LL * 1024;
            in.pool_state.alive = 80;
            in.pool_state.target = 100;
            in.pool_state.floor = 16;
            in.pool_state.free_entries = 4;
            in.pool_state.trim_enabled = true;
            return in;
        };

        // 1) Steady-state poll (need_mb == 0) with explicit SHRINK_LOW_MB=1200:
        //    must still respect 1200 MiB and NOT shrink at avail=1272 MiB (both non-pool & pool).
        for (bool pool_mode : { false, true }) {
            auto in = make_input(pool_mode);
            in.need_mb = 0;
            const auto plan = decide_paging_pressure(in);
            CHECK(plan.low_eff_kb == 1200LL * 1024);
            CHECK(plan.decide_in.override_low_kb == 1200LL * 1024);
            CHECK(plan.decision.v == chunk_pager::verdict::hold);
            CHECK(plan.motion == paging_motion::hold);
        }

        // 2) Urgent demand reclaim (low_mb=1876, need_mb=980) at avail=1272 MiB:
        //    must honor caller low_mb=1876 instead of clamping down to SHRINK_LOW_MB=1200,
        //    and keep low_eff_kb == override_low_kb so no misleading warning is logged.
        {
            auto in = make_input(/*pool_mode=*/false);
            in.need_mb = 980;
            const auto plan = decide_paging_pressure(in);
            CHECK(plan.low_eff_kb == 1876LL * 1024);
            CHECK(plan.decide_in.override_low_kb == 1876LL * 1024);
            CHECK(plan.decision.v == chunk_pager::verdict::free_one);
            CHECK(plan.decision.why == chunk_pager::reason::shrink_lowmem);
            CHECK(plan.motion == paging_motion::release_chunks);
            CHECK(paging_motion_releases(plan.motion));
        }
        {
            // Pool mode with free entries -> release_pool_trim.
            auto in = make_input(/*pool_mode=*/true);
            in.need_mb = 980;
            const auto plan = decide_paging_pressure(in);
            CHECK(plan.low_eff_kb == 1876LL * 1024);
            CHECK(plan.decide_in.override_low_kb == 1876LL * 1024);
            CHECK(plan.decision.v == chunk_pager::verdict::free_one);
            CHECK(plan.pool_action == pool_pressure_action::trim_one);
            CHECK(plan.motion == paging_motion::release_pool_trim);
            CHECK(paging_motion_releases(plan.motion));

            // Pool mode without free entries -> release_pool_unbind.
            in.pool_state.free_entries = 0;
            const auto plan_unbind = decide_paging_pressure(in);
            CHECK(plan_unbind.pool_action == pool_pressure_action::unbind_logical);
            CHECK(plan_unbind.motion == paging_motion::release_pool_unbind);
            CHECK(paging_motion_releases(plan_unbind.motion));
        }

        // 3) Urgent caller with lower low_mb (1000) than explicit SHRINK_LOW_MB (1200):
        //    still honors max(1200, 1000) = 1200 MiB and keeps low_eff_kb == override_low_kb.
        {
            auto in = make_input(/*pool_mode=*/false);
            in.avail_kb = 1100LL * 1024;
            in.low_mb = 1000;
            in.high_mb = 1500;
            in.need_mb = 500;
            const auto plan = decide_paging_pressure(in);
            CHECK(plan.low_eff_kb == 1200LL * 1024);
            CHECK(plan.decide_in.override_low_kb == 1200LL * 1024);
            CHECK(plan.motion == paging_motion::release_chunks);
        }

        // 4) Non-explicit shrink_low with explicit grow_high=1600 and urgent low_mb=1876:
        //    wm stays valid while override_low_kb still triggers shrink at avail=1700.
        {
            auto in = make_input(/*pool_mode=*/false);
            in.shrink_low_explicit = false;
            in.grow_high_explicit = true;
            in.avail_kb = 1700LL * 1024;
            in.low_mb = 1876;
            in.high_mb = 2388;
            in.need_mb = 980;
            const auto plan = decide_paging_pressure(in);
            CHECK(plan.wm.valid());
            CHECK(plan.low_eff_kb == 1876LL * 1024);
            CHECK(plan.motion == paging_motion::release_chunks);
        }

        // 5) Base-chunk floor stays strictly protected even on urgent need_mb > 0.
        {
            auto in = make_input(/*pool_mode=*/false);
            in.resident = in.base_total;
            in.need_mb = 980;
            const auto plan = decide_paging_pressure(in);
            CHECK(plan.decision.v == chunk_pager::verdict::hold);
            CHECK(plan.motion == paging_motion::hold);
        }

        // 6) Urgent pre-allocation caller (need_mb > 0) at avail above low_mb and above
        //    explicit GROW_HIGH_MB=1600 (e.g. avail=1950 < high_mb+need_mb=3368) with
        //    prealloc=true must NOT grow/restore MoE chunks right before mmproj loads
        //    (both non-pool and pool modes).
        for (bool pool_mode : { false, true }) {
            auto in = make_input(pool_mode);
            in.avail_kb = 1950LL * 1024;
            in.low_mb = 1876;
            in.high_mb = 2388;
            in.need_mb = 980;
            in.grow_high_explicit = true;
            in.prealloc = true;
            const auto plan = decide_paging_pressure(in);
            CHECK(!plan.restore_watermark_ok);
            CHECK(plan.motion == paging_motion::hold);
            CHECK(!paging_motion_restores(plan.motion));
        }
        // Contrast: steady-state (need_mb == 0) with explicit GROW_HIGH_MB=1600 at
        // avail=1950 MiB still honors explicit 1600 MiB and permits restore.
        for (bool pool_mode : { false, true }) {
            auto in = make_input(pool_mode);
            in.avail_kb = 1950LL * 1024;
            in.low_mb = 1200;
            in.high_mb = 2388;
            in.need_mb = 0;
            in.grow_high_explicit = true;
            in.prealloc = true;
            const auto plan = decide_paging_pressure(in);
            CHECK(plan.restore_watermark_ok);
            CHECK(paging_motion_restores(plan.motion));
        }
        // 7) P1-2: pressure_step() re-reads avail_kb after release_pf_delta_pool().
        //    Before releasing 320 MiB of retained delta chunks, avail=1350 MiB < low=1500 MiB
        //    would trigger release_chunks (evicting resident Decode MoE chunks); after refreshing
        //    avail to 1670 MiB, decide_paging_pressure sees hold & pf_delta_pressure_resolved_after_release
        //    returns true so zero resident Decode chunks are evicted.
        {
            auto in = make_input(/*pool_mode=*/false);
            in.avail_kb = 1350LL * 1024;
            in.low_mb   = 1500;
            in.high_mb  = 1850;
            in.need_mb  = 0;
            in.shrink_low_explicit = true;
            in.configured_watermarks.shrink_low_kb = 1500LL * 1024;
            in.configured_watermarks.grow_high_kb  = 1850LL * 1024;
            const auto plan_before = decide_paging_pressure(in);
            CHECK(plan_before.motion == paging_motion::release_chunks);

            const size_t delta_freed = 320ULL * 1024 * 1024;
            in.avail_kb += (int64_t) (delta_freed / 1024);
            const auto plan_after = decide_paging_pressure(in);
            CHECK(plan_after.motion == paging_motion::hold);
            CHECK(pf_delta_pressure_resolved_after_release(delta_freed, in.avail_kb, plan_after.low_eff_kb));
        }

        // 7b) Partial pf_delta_pool release in execute_paging_release():
        //     Releasing 64 MiB delta leaves 40 MiB deficit below low_eff_kb after
        //     MemAvailable refresh. Chunk reclamation MUST compare chunk_freed (not
        //     delta_freed + chunk_freed) against the post-delta 40 MiB deficit,
        //     freeing 5 x 8 MiB chunks instead of stopping prematurely after 1 chunk.
        {
            constexpr size_t kMiB = 1024ULL * 1024ULL;
            const int64_t low_eff_kb = 1500LL * 1024;
            const size_t delta_freed = 64ULL * kMiB;
            const size_t chunk_bytes = 8ULL * kMiB;

            // (a) Refreshed avail_kb = 1460 MiB (remaining deficit = 40 MiB):
            //     must reclaim 5 chunks (40 MiB), total freed = 104 MiB.
            {
                const int64_t refreshed_avail_kb = 1460LL * 1024;
                CHECK(!pf_delta_pressure_resolved_after_release(delta_freed, refreshed_avail_kb, low_eff_kb));
                const size_t deficit = paging_release_chunk_deficit_bytes(
                        low_eff_kb, refreshed_avail_kb, delta_freed, /*avail_refreshed=*/true);
                CHECK(deficit == 40ULL * kMiB);
                int32_t remaining_chunks = 8;
                const auto res = reclaim_paging_chunks_to_deficit(deficit, delta_freed, [&]() -> size_t {
                    if (remaining_chunks <= 0) return 0;
                    --remaining_chunks;
                    return chunk_bytes;
                });
                CHECK(res.n_freed == 5);
                CHECK(res.chunk_freed == 40ULL * kMiB);
                CHECK(delta_freed + res.chunk_freed == 104ULL * kMiB);
                CHECK(remaining_chunks == 3);
            }

            // (b) MemAvailable refresh failed (avail_kb still pre-delta = 1396 MiB,
            //     raw deficit = 104 MiB): deduct delta_freed once -> 40 MiB remaining (5 chunks).
            {
                const int64_t stale_avail_kb = 1396LL * 1024;
                const size_t deficit = paging_release_chunk_deficit_bytes(
                        low_eff_kb, stale_avail_kb, delta_freed, /*avail_refreshed=*/false);
                CHECK(deficit == 40ULL * kMiB);
                int32_t remaining_chunks = 8;
                const auto res = reclaim_paging_chunks_to_deficit(deficit, delta_freed, [&]() -> size_t {
                    if (remaining_chunks <= 0) return 0;
                    --remaining_chunks;
                    return chunk_bytes;
                });
                CHECK(res.n_freed == 5);
                CHECK(res.chunk_freed == 40ULL * kMiB);
            }

            // (c) MemAvailable refresh failed, but delta_freed (64 MiB) >= pre-delta deficit (40 MiB):
            //     remaining chunk deficit is 0 -> evict 0 Decode chunks.
            {
                const int64_t stale_avail_kb = 1460LL * 1024;
                const size_t deficit = paging_release_chunk_deficit_bytes(
                        low_eff_kb, stale_avail_kb, delta_freed, /*avail_refreshed=*/false);
                CHECK(deficit == 0);
                int32_t calls = 0;
                const auto res = reclaim_paging_chunks_to_deficit(deficit, delta_freed, [&]() -> size_t {
                    ++calls;
                    return chunk_bytes;
                });
                CHECK(calls == 0);
                CHECK(res.n_freed == 0);
                CHECK(res.chunk_freed == 0);
            }

            // (d) No delta release (delta_freed == 0) with zero deficit: preserves
            //     legacy single-chunk release behavior.
            {
                const size_t deficit = paging_release_chunk_deficit_bytes(
                        low_eff_kb, low_eff_kb, /*delta_freed=*/0, /*avail_refreshed=*/false);
                CHECK(deficit == 0);
                int32_t remaining_chunks = 4;
                const auto res = reclaim_paging_chunks_to_deficit(deficit, /*delta_freed=*/0, [&]() -> size_t {
                    if (remaining_chunks <= 0) return 0;
                    --remaining_chunks;
                    return chunk_bytes;
                });
                CHECK(res.n_freed == 1);
                CHECK(res.chunk_freed == chunk_bytes);
            }

            // (e) Huge KiB gap clamps cleanly to SIZE_MAX instead of wrapping on multiply.
            {
                const int64_t huge_low_kb = INT64_MAX;
                const size_t deficit = paging_release_chunk_deficit_bytes(
                        huge_low_kb, /*avail_kb=*/0, /*delta_freed=*/0, /*avail_refreshed=*/true);
                CHECK(deficit == std::numeric_limits<size_t>::max());
            }
        }

        // 8) P1-3: progressive_boot_step() releasing retained delta chunks prevents premature
        //    ram_stopped permanent budget clamp when delta ION occupied headroom above boot_reserve_kb.
        {
            const int64_t chunk_kb = 40LL * 1024;
            const int64_t boot_reserve_kb = 1850LL * 1024;
            // Control: without releasing 320 MiB retained delta (avail=1620 < 1850), run_step hits ram_stopped immediately.
            {
                progressive_boot_state blocked_boot;
                std::vector<std::vector<bool>> res_grid(2, std::vector<bool>(3, false));
                res_grid[0][0] = true;
                res_grid[1][0] = true;
                blocked_boot.arm({ {0, 1}, {1, 1}, {0, 2}, {1, 2} }, /*target_chunks=*/6, /*now_ns_val=*/0);
                int64_t live_avail_kb = 1620LL * 1024;
                const auto step = blocked_boot.run_step(
                    /*max_chunks=*/2, /*max_ms=*/0,
                    [&](int32_t pl, int32_t g) { return res_grid[(size_t) pl][(size_t) g]; },
                    [&]() { return live_avail_kb - chunk_kb >= boot_reserve_kb; },
                    [&](int32_t pl, int32_t g) -> size_t {
                        res_grid[(size_t) pl][(size_t) g] = true;
                        live_avail_kb -= chunk_kb;
                        return (size_t) chunk_kb * 1024;
                    },
                    []() -> int64_t { return 0; });
                CHECK(step.ram_stopped);
                CHECK(step.allocated_chunks == 0);
                CHECK(!blocked_boot.pending());
            }
            // Fix: releasing 320 MiB retained delta raises avail to 1940 MiB -> both chunks allocate cleanly with !ram_stopped.
            {
                progressive_boot_state boot;
                std::vector<std::vector<bool>> res_grid(2, std::vector<bool>(3, false));
                res_grid[0][0] = true;
                res_grid[1][0] = true;
                boot.arm({ {0, 1}, {1, 1}, {0, 2}, {1, 2} }, /*target_chunks=*/6, /*now_ns_val=*/0);
                int64_t live_avail_kb = 1620LL * 1024;
                CHECK(pf_delta_should_release_for_progressive_boot(
                        /*in_shared_tick=*/false, /*pf_delta_in_use=*/true,
                        /*pf_delta_prealloc_active=*/false, /*has_pf_borrowed=*/true));
                live_avail_kb += 320LL * 1024; // 1940 MiB -> enough for 2 x 40 MiB chunks above 1850 MiB reserve
                const auto step = boot.run_step(
                    /*max_chunks=*/2, /*max_ms=*/0,
                    [&](int32_t pl, int32_t g) { return res_grid[(size_t) pl][(size_t) g]; },
                    [&]() { return live_avail_kb - chunk_kb >= boot_reserve_kb; },
                    [&](int32_t pl, int32_t g) -> size_t {
                        res_grid[(size_t) pl][(size_t) g] = true;
                        live_avail_kb -= chunk_kb;
                        return (size_t) chunk_kb * 1024;
                    },
                    []() -> int64_t { return 0; });
                CHECK(!step.ram_stopped);
                CHECK(step.allocated_chunks == 2);
                CHECK(boot.pending());
            }
        }
    }

    std::fprintf(stderr, "MOE-CHUNK-PAGER %s (%d failure(s))\n",
                 g_failures == 0 ? "PASS" : "FAIL", g_failures);
    return g_failures == 0 ? 0 : 1;
}
