package com.mobiinfer.demo.capability

import com.mobiinfer.demo.RamTier
import java.util.Locale

/**
 * Model categories supported by the declarative compatibility engine.
 */
enum class ModelCategory {
    LLM,
    MOE,
    VLM,
    IMAGE_GEN,
    TTS,
    UNKNOWN;

    companion object {
        fun fromWire(value: String?): ModelCategory {
            val normalized = value?.trim()?.uppercase(Locale.ROOT) ?: return UNKNOWN
            return entries.firstOrNull { it.name == normalized } ?: UNKNOWN
        }
    }
}

/**
 * Pure declarative hardware and runtime requirement specification for a model.
 *
 * Replaces ad-hoc model ID prefix checks with explicit capability declarations
 * covering target/fallback backends, Hexagon architecture and capability mask,
 * required Vulkan smoke operators, [RamTier] thresholds, VMEM tier, Android
 * SDK/ABI/CPU ISA floors, HyperOS DMA-BUF sensitivity, and CPU fallback policy.
 */
data class ModelCapabilitySpec(
    val specVersion: Int = SPEC_VERSION,
    val category: ModelCategory,
    val preferredBackends: List<CapabilityBackend>,
    val fallbackBackends: List<CapabilityBackend> = emptyList(),
    val minHexagonArch: Int? = null,
    val recommendedHexagonArch: Int? = null,
    val requiredHexagonCapabilitiesMask: Long = 0L,
    val requiredVulkanSmokeOps: Set<String> = emptySet(),
    val minRamTier: RamTier = RamTier.RAM_LE_6G,
    val recommendedRamTier: RamTier = minRamTier,
    val minAvailableRamBytes: Long? = null,
    val minVmemTier: CapabilityVmemTier = CapabilityVmemTier.NONE,
    val recommendedVmemTier: CapabilityVmemTier = minVmemTier,
    val minSdkInt: Int = DEFAULT_MIN_SDK_INT,
    val requiredAbis: Set<String> = DEFAULT_REQUIRED_ABIS,
    val requiredCpuIsaFeatures: Set<String> = emptySet(),
    val recommendedCpuIsaFeatures: Set<String> = emptySet(),
    val hyperOsDmabufSensitive: Boolean = false,
    val allowCpuFallback: Boolean = true,
    val maxContextTokens: Int? = null,
    val architectureFamily: String? = null,
    val quantization: String? = null,
    val modelSizeBytes: Long? = null,
    val unknownFields: Map<String, String> = emptyMap(),
) {
    /**
     * Ordered, deduplicated candidate backends honoring [allowCpuFallback].
     *
     * If [CapabilityBackend.CPU] is explicitly listed in [preferredBackends]
     * (e.g. CPU-native TTS), it remains eligible as a primary backend even
     * when [allowCpuFallback] is `false`.
     */
    fun candidateBackends(): List<CapabilityBackend> {
        val ordered = LinkedHashSet<CapabilityBackend>()
        preferredBackends.forEach { ordered.add(it) }
        fallbackBackends.forEach { backend ->
            if (backend != CapabilityBackend.CPU || allowCpuFallback) {
                ordered.add(backend)
            }
        }
        if (allowCpuFallback) {
            ordered.add(CapabilityBackend.CPU)
        }
        return ordered.toList()
    }

    companion object {
        const val SPEC_VERSION: Int = 1
        const val DEFAULT_MIN_SDK_INT: Int = 24
        const val IMAGE_GEN_MIN_SDK_INT: Int = 29
        val DEFAULT_REQUIRED_ABIS: Set<String> = setOf("arm64-v8a")
    }
}

/**
 * Self-describing metadata extracted from a local GGUF file (e.g. downloaded
 * catalog weights or sideloaded user GGUFs).
 *
 * Unknown architecture families, quantization labels, and extra KV fields are
 * retained verbatim for forward compatibility.
 */
data class LocalGgufCapabilityHints(
    val fileSizeBytes: Long? = null,
    val quantization: String? = null,
    val isMoe: Boolean? = null,
    val maxContextTokens: Int? = null,
    val architectureFamily: String? = null,
    val hasVisionProjector: Boolean? = null,
    val hasHexagonTiledWeights: Boolean? = null,
    val unknownFields: Map<String, String> = emptyMap(),
)

/**
 * Pure merge rule uniting optional catalog metadata with local GGUF metadata.
 *
 * Merge precedence:
 * 1. **Platform/runtime contract**: When [catalog] is present, it stays
 *    authoritative for hardware backend lists, SDK/ABI/CPU ISA floors,
 *    Hexagon arch/capability requirements, VMEM requirements, and CPU fallback
 *    policy. When [catalog] is `null`, a conservative spec is synthesized from
 *    [localHints] (standard GGUF targets Vulkan -> CPU; Hexagon-tiled packs
 *    target Hexagon without CPU fallback).
 * 2. **Physical local file facts**: Positive [LocalGgufCapabilityHints.fileSizeBytes],
 *    non-blank [LocalGgufCapabilityHints.quantization], and non-blank
 *    [LocalGgufCapabilityHints.architectureFamily] override catalog metadata.
 * 3. **Safety tightening**:
 *    - RAM tiers inferred from [LocalGgufCapabilityHints.fileSizeBytes] (via
 *      [RamTier.fromBytes] with zero duplicated byte thresholds) only tighten
 *      (never loosen) catalog `minRamTier` / `recommendedRamTier`.
 *    - Context length takes `min(catalog.maxContextTokens, localHints.maxContextTokens)`
 *      when both are positive.
 *    - `isMoe == true` upgrades `LLM` / `UNKNOWN` to `MOE` (without clobbering
 *      `VLM`, `IMAGE_GEN`, or `TTS`) and enables HyperOS DMA-BUF sensitivity
 *      for `>= RAM_12G` MoE models.
 *    - `hasVisionProjector == true` upgrades `LLM` / `UNKNOWN` to `VLM`.
 *    - Local quantization updates Q4_K Vulkan smoke operator requirements when
 *      Vulkan is a candidate backend while keeping baseline `RMS_NORM_F32_64`.
 * 4. **Forward compatibility**: Unrecognized quantization names, architecture
 *    families, and [LocalGgufCapabilityHints.unknownFields] are preserved
 *    deterministically without throwing.
 */
fun mergeCatalogAndLocalGgufSpec(
    catalog: ModelCapabilitySpec?,
    localHints: LocalGgufCapabilityHints,
): ModelCapabilitySpec {
    val sanitizedSize = localHints.fileSizeBytes?.takeIf { it > 0L }
    val sanitizedQuant = localHints.quantization?.trim()?.takeIf { it.isNotEmpty() }
    val sanitizedFamily = localHints.architectureFamily?.trim()?.takeIf { it.isNotEmpty() }
    val sanitizedContext = localHints.maxContextTokens?.takeIf { it > 0 }

    val baseSpec = catalog ?: synthesizeLocalSpec(
        localHints = localHints,
        sanitizedQuant = sanitizedQuant,
        sanitizedFamily = sanitizedFamily,
        sanitizedContext = sanitizedContext,
        sanitizedSize = sanitizedSize,
    )

    val mergedCategory = resolveMergedCategory(baseSpec.category, localHints)
    val effectiveIsMoe = localHints.isMoe == true || mergedCategory == ModelCategory.MOE

    val effectiveSize = sanitizedSize ?: baseSpec.modelSizeBytes?.takeIf { it > 0L }
    val effectiveQuant = sanitizedQuant ?: baseSpec.quantization?.trim()?.takeIf { it.isNotEmpty() }
    val effectiveFamily = sanitizedFamily ?: baseSpec.architectureFamily?.trim()?.takeIf { it.isNotEmpty() }

    val mergedContext = mergeMaxContext(
        catalogContext = baseSpec.maxContextTokens?.takeIf { it > 0 },
        localContext = sanitizedContext,
    )

    val localRamTiers = sanitizedSize?.let { deriveRamTiersFromFileSize(it, effectiveIsMoe) }
    val mergedMinRamTier = maxKnownRamTier(baseSpec.minRamTier, localRamTiers?.first)
    val mergedRecommendedRamTier = maxKnownRamTier(
        maxKnownRamTier(baseSpec.recommendedRamTier, localRamTiers?.second),
        mergedMinRamTier,
    )

    val vulkanUsed = CapabilityBackend.VULKAN in baseSpec.preferredBackends ||
        CapabilityBackend.VULKAN in baseSpec.fallbackBackends
    val mergedVulkanOps = resolveMergedVulkanOps(
        catalogOps = baseSpec.requiredVulkanSmokeOps,
        vulkanUsed = vulkanUsed,
        localQuantOverride = sanitizedQuant,
        effectiveQuant = effectiveQuant,
        hasCatalog = catalog != null,
    )

    val mergedHyperOsSensitive = baseSpec.hyperOsDmabufSensitive ||
        (effectiveIsMoe && mergedMinRamTier >= RamTier.RAM_12G)

    val mergedUnknownFields = LinkedHashMap<String, String>(baseSpec.unknownFields).apply {
        putAll(localHints.unknownFields)
    }

    return baseSpec.copy(
        category = mergedCategory,
        requiredVulkanSmokeOps = mergedVulkanOps,
        minRamTier = mergedMinRamTier,
        recommendedRamTier = mergedRecommendedRamTier,
        hyperOsDmabufSensitive = mergedHyperOsSensitive,
        maxContextTokens = mergedContext,
        architectureFamily = effectiveFamily,
        quantization = effectiveQuant,
        modelSizeBytes = effectiveSize,
        unknownFields = mergedUnknownFields,
    )
}

private fun synthesizeLocalSpec(
    localHints: LocalGgufCapabilityHints,
    sanitizedQuant: String?,
    sanitizedFamily: String?,
    sanitizedContext: Int?,
    sanitizedSize: Long?,
): ModelCapabilitySpec {
    val category = when {
        localHints.isMoe == true -> ModelCategory.MOE
        localHints.hasVisionProjector == true -> ModelCategory.VLM
        else -> ModelCategory.LLM
    }

    val isTiledHexagon = localHints.hasHexagonTiledWeights == true
    val preferred = if (isTiledHexagon) {
        listOf(CapabilityBackend.HEXAGON)
    } else {
        listOf(CapabilityBackend.VULKAN)
    }
    val fallback = if (isTiledHexagon) {
        emptyList()
    } else {
        listOf(CapabilityBackend.CPU)
    }

    val inferredRam = sanitizedSize?.let { deriveRamTiersFromFileSize(it, category == ModelCategory.MOE) }
    val minRam = inferredRam?.first ?: RamTier.RAM_LE_6G
    val recRam = inferredRam?.second ?: minRam

    return ModelCapabilitySpec(
        category = category,
        preferredBackends = preferred,
        fallbackBackends = fallback,
        minHexagonArch = if (isTiledHexagon) HexagonCapabilities.MIN_SUPPORTED_ARCH else null,
        requiredVulkanSmokeOps = if (isTiledHexagon) emptySet() else vulkanSmokeOpsForQuant(sanitizedQuant),
        minRamTier = minRam,
        recommendedRamTier = recRam,
        minVmemTier = if (isTiledHexagon) CapabilityVmemTier.CONSTRAINED else CapabilityVmemTier.NONE,
        recommendedVmemTier = if (isTiledHexagon) CapabilityVmemTier.STANDARD else CapabilityVmemTier.NONE,
        minSdkInt = ModelCapabilitySpec.DEFAULT_MIN_SDK_INT,
        requiredAbis = ModelCapabilitySpec.DEFAULT_REQUIRED_ABIS,
        hyperOsDmabufSensitive = category == ModelCategory.MOE && minRam >= RamTier.RAM_12G,
        allowCpuFallback = !isTiledHexagon,
        maxContextTokens = sanitizedContext,
        architectureFamily = sanitizedFamily,
        quantization = sanitizedQuant,
        modelSizeBytes = sanitizedSize,
        unknownFields = localHints.unknownFields,
    )
}

private fun resolveMergedCategory(
    baseCategory: ModelCategory,
    localHints: LocalGgufCapabilityHints,
): ModelCategory {
    if (baseCategory == ModelCategory.IMAGE_GEN ||
        baseCategory == ModelCategory.TTS ||
        baseCategory == ModelCategory.VLM
    ) {
        return baseCategory
    }
    if (localHints.isMoe == true) {
        return ModelCategory.MOE
    }
    if (localHints.hasVisionProjector == true &&
        (baseCategory == ModelCategory.LLM || baseCategory == ModelCategory.UNKNOWN)
    ) {
        return ModelCategory.VLM
    }
    return baseCategory
}

private fun mergeMaxContext(catalogContext: Int?, localContext: Int?): Int? = when {
    catalogContext != null && localContext != null -> minOf(catalogContext, localContext)
    localContext != null -> localContext
    else -> catalogContext
}

private fun resolveMergedVulkanOps(
    catalogOps: Set<String>,
    vulkanUsed: Boolean,
    localQuantOverride: String?,
    effectiveQuant: String?,
    hasCatalog: Boolean,
): Set<String> {
    if (!vulkanUsed) return catalogOps
    if (hasCatalog && localQuantOverride == null) {
        return catalogOps
    }
    val updated = LinkedHashSet(catalogOps)
    updated.add(CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64)
    if (isQ4KQuantization(effectiveQuant)) {
        updated.add(CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256)
    } else if (localQuantOverride != null) {
        updated.remove(CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256)
    }
    return updated
}

private fun vulkanSmokeOpsForQuant(quantization: String?): Set<String> = buildSet {
    add(CapabilitySmokeOps.VULKAN_RMS_NORM_F32_64)
    if (isQ4KQuantization(quantization)) {
        add(CapabilitySmokeOps.VULKAN_MUL_MAT_VEC_Q4_K_256)
    }
}

private fun isQ4KQuantization(quantization: String?): Boolean {
    val upper = quantization?.trim()?.uppercase(Locale.ROOT) ?: return false
    return upper.contains("Q4_K")
}

/**
 * Derives minimum and recommended [RamTier] from an on-disk GGUF file size by
 * scaling into estimated total system memory and delegating strictly to
 * [RamTier.fromBytes] — zero duplicated RAM thresholds.
 */
private fun deriveRamTiersFromFileSize(
    fileSizeBytes: Long,
    isMoe: Boolean,
): Pair<RamTier, RamTier> {
    // MoE models stream inactive experts from storage so resident working-set
    // ratios are lower than dense models of equal disk footprint.
    val minProjectedSystemBytes = if (isMoe) {
        saturatingScale(fileSizeBytes, numerator = 3L, denominator = 4L)
    } else {
        saturatingScale(fileSizeBytes, numerator = 8L, denominator = 5L)
    }
    val recProjectedSystemBytes = if (isMoe) {
        fileSizeBytes
    } else {
        saturatingScale(fileSizeBytes, numerator = 5L, denominator = 2L)
    }
    val minTier = RamTier.fromBytes(minProjectedSystemBytes)
    val recTier = maxKnownRamTier(minTier, RamTier.fromBytes(recProjectedSystemBytes))
    return minTier to recTier
}

private fun saturatingScale(value: Long, numerator: Long, denominator: Long): Long {
    if (value <= 0L) return 0L
    val quotient = value / denominator
    val remainder = value % denominator
    if (quotient > Long.MAX_VALUE / numerator) return Long.MAX_VALUE
    val scaled = quotient * numerator
    val extra = (remainder * numerator) / denominator
    return if (scaled > Long.MAX_VALUE - extra) Long.MAX_VALUE else scaled + extra
}

private fun maxKnownRamTier(a: RamTier, b: RamTier?): RamTier {
    if (b == null || b == RamTier.UNKNOWN) return a
    if (a == RamTier.UNKNOWN) return b
    return if (b > a) b else a
}
