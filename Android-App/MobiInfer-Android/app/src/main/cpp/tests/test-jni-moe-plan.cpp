// Keep the policy checks active in Release and RelWithDebInfo builds.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "../jni_moe_plan.h"

#include <cassert>
#include <limits>

int main() {
    using mobiinfer::RamTier;
    using mobiinfer::StandardMoeConstraints;
    using mobiinfer::StandardMoeTrimLevel;
    using mobiinfer::kHyperOsDmaBufHardCapMib;
    using mobiinfer::plan_standard_moe;
    using mobiinfer::resolve_dense_pressure_trim_level;

    constexpr size_t mib = 1024 * 1024;
    constexpr uint64_t gib = 1024ULL * 1024ULL * 1024ULL;

    // Existing 16 GB baseline invariants (unconstrained, non-HyperOS).
    const auto plan = [](int64_t available, uint64_t vk, size_t bytes, int ctx = 16384) {
        return plan_standard_moe(15360, available, vk, bytes, ctx, 256, mib, 2);
    };
    auto hybrid = plan(7200, 6200, 1600 * mib);
    assert(hybrid.vulkan && hybrid.cache_mib == 1280 && hybrid.ram_tier == RamTier::RAM_16G);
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

    // RAM tier matrix: 4 GB / 6 GB / 8 GB / 12 GB / 16 GB / 24 GB+.
    // 4 GB and 6 GB (RAM_LE_6G): never allocate anonymous expert cache or Vulkan hybrid.
    auto p4g = plan_standard_moe(4096, 3500, 3500, 512 * mib, 4096, 32, mib, 2);
    assert(p4g.ram_tier == RamTier::RAM_LE_6G && p4g.cache_mib == 0 && !p4g.vulkan);
    auto p6g = plan_standard_moe(6144, 5200, 5200, 512 * mib, 4096, 32, mib, 2);
    assert(p6g.ram_tier == RamTier::RAM_LE_6G && p6g.cache_mib == 0 && !p6g.vulkan);

    // 8 GB (RAM_8G): stricter 2560 MiB base reserve, capped at 384 MiB, CPU-only (no Vulkan hybrid).
    auto p8g_small = plan_standard_moe(8192, 6000, 6000, 800 * mib, 4096, 64, mib, 2);
    assert(p8g_small.ram_tier == RamTier::RAM_8G && p8g_small.cache_mib == 384 && !p8g_small.vulkan);
    // 8 GB with typical 35B MoE resident (1600 MiB) and moderate MemAvailable -> safely stays mmap.
    auto p8g_large = plan_standard_moe(8192, 4200, 4200, 1600 * mib, 8192, 256, mib, 2);
    assert(p8g_large.ram_tier == RamTier::RAM_8G && p8g_large.cache_mib == 0 && !p8g_large.vulkan);

    // 12 GB (RAM_12G): 2560 MiB base reserve, capped at 768 MiB (never 1280 MiB).
    auto p12g = plan_standard_moe(12288, 9000, 9000, 1600 * mib, 8192, 256, mib, 2);
    assert(p12g.ram_tier == RamTier::RAM_12G && p12g.cache_mib == 768 && p12g.vulkan);

    // 24 GB+ (RAM_24G_PLUS): conservative 2560 MiB base reserve, capped at 1280 MiB.
    auto p24g = plan_standard_moe(24576, 18000, 18000, 1600 * mib, 16384, 256, mib, 2);
    assert(p24g.ram_tier == RamTier::RAM_24G_PLUS && p24g.cache_mib == 1280 && p24g.vulkan);

    // HyperOS 1.5 GiB DMA-BUF cap: large resident (1600 MiB > 1536 MiB) must disable Vulkan hybrid
    // while still permitting bounded CPU expert cache when RAM headroom allows.
    StandardMoeConstraints hyperos{};
    hyperos.hyperos_dmabuf_cap = true;
    auto p16g_hyperos_big = plan_standard_moe(15360, 8000, 8000, 1600 * mib, 8192, 256, mib, 2, hyperos);
    assert(p16g_hyperos_big.ram_tier == RamTier::RAM_16G);
    assert(p16g_hyperos_big.cache_mib > 0 && p16g_hyperos_big.cache_mib <= 1280);
    assert(!p16g_hyperos_big.vulkan);

    // HyperOS with compact model (resident=500 MiB, ctx=2048 -> kv=256 + 32 + 256 = 1044 <= 1536) allows Vulkan.
    auto p16g_hyperos_small = plan_standard_moe(15360, 8000, 8000, 500 * mib, 2048, 64, mib, 2, hyperos);
    assert(p16g_hyperos_small.cache_mib > 0 && p16g_hyperos_small.vulkan);

    // HyperOS + wider explicit dmabuf_hard_cap_mib (3072 MiB): must still clamp to 1536 MiB!
    // resident=1400, ctx=4096 -> kv=512 + 32 + 256 = 2200 > 1536 (must disable Vulkan).
    StandardMoeConstraints hyperos_wide = hyperos;
    hyperos_wide.dmabuf_hard_cap_mib = 3072;
    auto p16g_hyperos_wide = plan_standard_moe(15360, 8000, 8000, 1400 * mib, 4096, 256, mib, 2, hyperos_wide);
    assert(p16g_hyperos_wide.cache_mib > 0 && !p16g_hyperos_wide.vulkan);

    // HyperOS + stricter explicit dmabuf_hard_cap_mib (1024 MiB < 1536 MiB): must honor stricter 1024 MiB!
    // resident=500, ctx=2048 -> total 1044 > 1024 (must disable Vulkan even though <= 1536).
    StandardMoeConstraints hyperos_strict = hyperos;
    hyperos_strict.dmabuf_hard_cap_mib = 1024;
    auto p16g_hyperos_strict = plan_standard_moe(15360, 8000, 8000, 500 * mib, 2048, 64, mib, 2, hyperos_strict);
    assert(p16g_hyperos_strict.cache_mib > 0 && !p16g_hyperos_strict.vulkan);

    // Explicit capability arbitrator caps: max_cache_mib & dmabuf_hard_cap_mib.
    StandardMoeConstraints arb{};
    arb.max_cache_mib = 400;
    arb.dmabuf_hard_cap_mib = kHyperOsDmaBufHardCapMib;
    auto p16g_arb = plan_standard_moe(15360, 8000, 8000, 1400 * mib, 4096, 256, mib, 2, arb);
    assert(p16g_arb.cache_mib == 400 && !p16g_arb.vulkan);

    // Co-residency halves cache cap, increases reserve by 1024 MiB, and disables Vulkan hybrid.
    StandardMoeConstraints cores{};
    cores.co_resident = true;
    auto p16g_cores = plan_standard_moe(15360, 9000, 9000, 1600 * mib, 8192, 256, mib, 2, cores);
    assert(p16g_cores.cache_mib == 640 && !p16g_cores.vulkan);

    // Active OS low-memory signal forces clean mmap regardless of nominal RAM.
    StandardMoeConstraints lowmem{};
    lowmem.low_memory = true;
    auto p16g_lowmem = plan_standard_moe(15360, 10000, 10000, 500 * mib, 4096, 64, mib, 2, lowmem);
    assert(p16g_lowmem.cache_mib == 0 && !p16g_lowmem.vulkan);

    // Boundary / overflow / underflow safety checks.
    assert(!plan_standard_moe(0, 8000, 8000, 100 * mib, 4096, 64, mib, 2).cache_mib);
    assert(!plan_standard_moe(15360, 0, 8000, 100 * mib, 4096, 64, mib, 2).cache_mib);
    assert(!plan_standard_moe(15360, 8000, 8000, 100 * mib, 0, 64, mib, 2).cache_mib);
    assert(!plan_standard_moe(15360, 8000, 8000, 100 * mib, -4096, 64, mib, 2).cache_mib);
    assert(!plan_standard_moe(15360, 8000, 8000, 100 * mib, 4096, 0, mib, 2).cache_mib);
    assert(!plan_standard_moe(15360, 8000, 8000, 100 * mib, 4096, 64, 0, 2).cache_mib);
    assert(!plan_standard_moe(15360, 8000, 8000, 100 * mib, std::numeric_limits<int>::max(), 64, mib, 2).cache_mib);
    // Extreme saturating physical/available values must never overflow uint64_t arithmetic.
    auto p_huge = plan_standard_moe(std::numeric_limits<uint64_t>::max(), std::numeric_limits<int64_t>::max(),
                                    std::numeric_limits<uint64_t>::max(), std::numeric_limits<uint64_t>::max(),
                                    16384, 256, mib, 2);
    assert(p_huge.ram_tier == RamTier::RAM_24G_PLUS && p_huge.cache_mib == 1280);
    assert(!plan_standard_moe(24576, 18000, 18000, std::numeric_limits<uint64_t>::max(),
                              16384, 256, mib, 2).cache_mib);
    assert(!plan_standard_moe(15360, 8000, 8000, 100 * mib, 4096, 64, mib,
                              std::numeric_limits<size_t>::max()).cache_mib);

    // Pressure trim level escalation checks (monotonic across MemAvailable, RamTier, and HyperOS).
    assert(resolve_dense_pressure_trim_level(-1, 16ULL * gib, false) == StandardMoeTrimLevel::critical);
    assert(resolve_dense_pressure_trim_level(1200, 16ULL * gib, false) == StandardMoeTrimLevel::critical);
    assert(resolve_dense_pressure_trim_level(2000, 16ULL * gib, false) == StandardMoeTrimLevel::low);
    assert(resolve_dense_pressure_trim_level(3500, 16ULL * gib, false) == StandardMoeTrimLevel::moderate);
    // HyperOS tightens thresholds upward (+512 MiB).
    assert(resolve_dense_pressure_trim_level(1900, 16ULL * gib, true) == StandardMoeTrimLevel::critical);
    assert(resolve_dense_pressure_trim_level(2800, 16ULL * gib, true) == StandardMoeTrimLevel::low);
    assert(resolve_dense_pressure_trim_level(3500, 16ULL * gib, true) == StandardMoeTrimLevel::moderate);
    // Constrained RAM tier (8 GB) also escalates earlier.
    assert(resolve_dense_pressure_trim_level(1900, 8ULL * gib, false) == StandardMoeTrimLevel::critical);
    assert(resolve_dense_pressure_trim_level(2800, 8ULL * gib, false) == StandardMoeTrimLevel::low);
    return 0;
}
