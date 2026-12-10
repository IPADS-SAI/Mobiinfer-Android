#include "../src/llama-moe-release-compaction.h"
#include <algorithm>
#include <cstdio>

using namespace llama_moe;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

int main() {
    int32_t e[20]; uint8_t hot[256] = {0}; uint64_t age[20];
    for (int i = 0; i < 20; ++i) { e[i] = -1; age[i] = 1000; }
    hot[1] = hot[2] = hot[3] = 1;
    e[0] = 1; age[0] = 1;   // victim chunk 0: 3 hot, 1 free
    e[1] = 2; age[1] = 2;
    e[2] = 3; age[2] = 3;
    e[10] = 4; age[10] = 100; // cold target
    e[11] = 5; age[11] = 50;  // colder target
    e[12] = 6; age[12] = 10;  // coldest target
    e[13] = 7; age[13] = 999; // free? no, cold
    e[14] = 8; age[14] = 999;

    CHECK(count_hot_slots(e, hot, 0, 5) == 3);
    CHECK(count_hot_slots(e, hot, 10, 5) == 0);

    auto m = plan_release_moves(e, hot, age, 20, 0, 5, 2);
    CHECK(m.size() == 2);
    // budget cap
    auto m4 = plan_release_moves(e, hot, age, 20, 0, 5, 4);
    CHECK(m4.size() == 3);  // only 3 hot
    // zero budget
    CHECK(plan_release_moves(e, hot, age, 20, 0, 5, 0).empty());
    // no hot -> no moves
    for (int i = 0; i < 3; ++i) hot[i + 1] = 0;
    CHECK(plan_release_moves(e, hot, age, 20, 0, 5, 4).empty());

    std::printf("MOE-RELEASE-COMPACTION %s (%d failure(s))\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
