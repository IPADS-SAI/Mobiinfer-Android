// Keep the policy checks active in Release and RelWithDebInfo builds.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../jni_moe_plan.h"

#include <cassert>
#include <limits>

int main() {
    using mobiinfer::plan_standard_moe;
    constexpr size_t mib = 1024 * 1024;
    const auto plan = [](int64_t available, uint64_t vk, size_t bytes, int ctx = 16384) {
        return plan_standard_moe(15360, available, vk, bytes, ctx, 256, mib, 2);
    };
    auto hybrid = plan(7200, 6200, 1600 * mib);
    assert(hybrid.vulkan && hybrid.cache_mib == 1280);
    auto tight = plan(6208, 4096, 1600 * mib + 1);
    assert(tight.vulkan && tight.cache_mib == 511);
    auto cpu = plan(7200, 0, 1600 * mib);
    assert(!cpu.vulkan && cpu.cache_mib == hybrid.cache_mib);
    assert(!plan(7200, 2048, 1600 * mib).vulkan);
    assert(!plan(-1, 8192, 1).cache_mib);
    assert(!plan(5000, 8192, 1600 * mib).cache_mib);
    assert(!plan(7200, 8192, 1600 * mib, 65536).cache_mib);
    assert(!plan(7200, 8192, std::numeric_limits<size_t>::max()).cache_mib);
    assert(!plan(5954, 8192, 1600 * mib).cache_mib);
    assert(plan(5955, 8192, 1600 * mib).cache_mib == 259);
    return 0;
}
