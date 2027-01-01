package com.mobiinfer.demo.capability

import com.mobiinfer.demo.RamTier
import java.util.Locale

/**
 * Five-level model compatibility states specified by the device capability plan.
 */
enum class CompatibilityStatus {
    PENDING,
    RECOMMENDED,
    SUPPORTED_LIMITED,
    NOT_RECOMMENDED,
    UNAVAILABLE,
}

/**
 * Machine-readable compatibility reason codes.
 *
 * The evaluator emits only structured codes and never embeds hardcoded UI prose
 * so presentation layers remain decoupled and localizable.
 */
enum class CompatibilityReasonCode {
    // Hard platform or backend incompatibility codes
    SDK_VERSION_TOO_LOW,
    UNSUPPORTED_ABI,
    NO_CANDIDATE_BACKEND,
    UNSUPPORTED_BACKEND,
    BACKEND_DISABLED,
    BACKEND_TEMPORARILY_UNAVAILABLE,
    IMAGE_SKEL_MISSING,
    DUPLEX_REQUIRES_HEXAGON,
    WEIGHT_VARIANT_MISMATCH,
    HEXAGON_NOT_PRESENT,
    HEXAGON_UNSUPPORTED,
    HEXAGON_PROBE_FAILED,
    HEXAGON_ARCH_BELOW_SUPPORTED_FLOOR,
    HEXAGON_ARCH_BELOW_MODEL_MIN,
    HEXAGON_SKEL_UNAVAILABLE,
    HEXAGON_CAPABILITY_MISSING,
    HEXAGON_SMOKE_FAILED,
    HEXAGON_VMEM_BELOW_MIN,
    VULKAN_NOT_PRESENT,
    VULKAN_UNSUPPORTED,
    VULKAN_PROBE_FAILED,
    VULKAN_REQUIRED_SMOKE_OP_FAILED,
    CPU_FALLBACK_DISALLOWED,
    CPU_ISA_FEATURES_MISSING,
    BACKEND_QUARANTINED,

    // Pending / incomplete Tier 1 probe codes
    BACKEND_PROBE_PENDING,
    HEXAGON_UNKNOWN_GEN_PROBE_PENDING,
    VULKAN_SMOKE_OP_UNVERIFIED,
    CPU_ISA_UNKNOWN,

    // Informational / limited / soft-risk codes
    HEXAGON_DOWNWARD_COMPAT_SKEL,
    USING_FALLBACK_BACKEND,
    PREFERRED_BACKEND_QUARANTINED,
    HEXAGON_ARCH_BELOW_RECOMMENDED,
    HEXAGON_VMEM_CONSTRAINED,
    RAM_TIER_BELOW_RECOMMENDED,
    RAM_TIER_BELOW_MIN,
    RAM_TIER_UNKNOWN,
    LIVE_AVAILABLE_RAM_LOW,
    HYPEROS_DMABUF_RISK,
    CPU_RECOMMENDED_ISA_MISSING,
    THERMAL_THROTTLED,
    DUPLEX_CROWN_REQUIREMENTS,
}

/**
 * Deterministic result produced by [CompatibilityEvaluator.evaluate].
 *
 * Invariants:
 * - [CompatibilityStatus.UNAVAILABLE]: `hardBlocked = true`, `overrideAllowed = false`, `selectedBackend = null`.
 * - [CompatibilityStatus.PENDING]: `hardBlocked = false`, `overrideAllowed = false`, `selectedBackend = null`.
 * - [CompatibilityStatus.RECOMMENDED]: `hardBlocked = false`, `overrideAllowed = false`, `selectedBackend != null`.
 * - [CompatibilityStatus.SUPPORTED_LIMITED] / [CompatibilityStatus.NOT_RECOMMENDED]:
 *   `hardBlocked = false`, `overrideAllowed = true`, `selectedBackend != null`.
 */
data class CompatibilityVerdict(
    val status: CompatibilityStatus,
    val selectedBackend: CapabilityBackend? = null,
    val hardBlocked: Boolean,
    val overrideAllowed: Boolean,
    val reasonCodes: List<CompatibilityReasonCode> = emptyList(),
    val safeMaxContextTokens: Int? = null,
)

/**
 * Pure, stateless, deterministic model compatibility evaluator.
 *
 * Performs zero I/O, holds zero mutable state, and enforces strict separation
 * between hard hardware/OS gates (`UNAVAILABLE`, `hardBlocked = true`) and
 * overridable memory/OEM/performance risks (`SUPPORTED_LIMITED` or
 * `NOT_RECOMMENDED`, `overrideAllowed = true`).
 */
object CompatibilityEvaluator {

    private sealed class BackendCheck {
        data class Eligible(
            val backend: CapabilityBackend,
            val infoReasons: List<CompatibilityReasonCode> = emptyList(),
            val limitedReasons: List<CompatibilityReasonCode> = emptyList(),
        ) : BackendCheck()

        data class Pending(
            val backend: CapabilityBackend,
            val reasons: List<CompatibilityReasonCode>,
        ) : BackendCheck()

        data class Ineligible(
            val backend: CapabilityBackend,
            val reasons: List<CompatibilityReasonCode>,
            val quarantined: Boolean = false,
        ) : BackendCheck()
    }

    fun evaluate(
        profile: DeviceCapabilitySnapshot,
        spec: ModelCapabilitySpec,
        liveContext: LiveEvaluationContext = LiveEvaluationContext.NONE,
    ): CompatibilityVerdict {
        // 1. Global hard platform gates (checked before backend probes).
        val globalHardReasons = LinkedHashSet<CompatibilityReasonCode>()
        if (profile.sdkInt < spec.minSdkInt) {
            globalHardReasons.add(CompatibilityReasonCode.SDK_VERSION_TOO_LOW)
        }
        if (spec.requiredAbis.isNotEmpty()) {
            val deviceAbi = profile.abi.trim().lowercase(Locale.ROOT)
            val acceptedAbis = spec.requiredAbis.mapTo(HashSet()) { it.trim().lowercase(Locale.ROOT) }
            if (deviceAbi.isEmpty() || deviceAbi !in acceptedAbis) {
                globalHardReasons.add(CompatibilityReasonCode.UNSUPPORTED_ABI)
            }
        }
        val candidates = orderedCandidates(spec, liveContext)
        if (candidates.isEmpty()) {
            globalHardReasons.add(CompatibilityReasonCode.NO_CANDIDATE_BACKEND)
        }
        if (globalHardReasons.isNotEmpty()) {
            return CompatibilityVerdict(
                status = CompatibilityStatus.UNAVAILABLE,
                selectedBackend = null,
                hardBlocked = true,
                overrideAllowed = false,
                reasonCodes = globalHardReasons.toList(),
                safeMaxContextTokens = null,
            )
        }

        // 2. Evaluate candidate backends in strict priority order.
        val checks = candidates.map { backend -> evaluateBackend(profile, spec, liveContext, backend) }
        val priorFailureReasons = LinkedHashSet<CompatibilityReasonCode>()
        var preferredWasQuarantined = false
        var pending = false

        for (check in checks) {
            when (check) {
                is BackendCheck.Ineligible -> {
                    priorFailureReasons.addAll(check.reasons)
                    if (check.quarantined && check.backend in spec.preferredBackends) {
                        preferredWasQuarantined = true
                    }
                }

                is BackendCheck.Pending -> {
                    pending = true
                    priorFailureReasons.addAll(check.reasons)
                }

                is BackendCheck.Eligible -> {
                    // An independently admitted GPU remains usable while HTP is pending.
                    // An implicit CPU fallback must still wait for registry selection.
                    if (pending && check.backend == CapabilityBackend.CPU &&
                        check.backend !in spec.preferredBackends && liveContext.userPreferredBackend != check.backend
                    ) continue
                    return finalizeEligibleVerdict(
                        profile = profile,
                        spec = spec,
                        liveContext = liveContext,
                        eligible = check,
                        priorFailureReasons = priorFailureReasons,
                        preferredWasQuarantined = preferredWasQuarantined,
                    )
                }
            }
        }

        // A failed probe or a process-scoped quarantine proves nothing about a later startup.
        if (pending || priorFailureReasons.any {
                it == CompatibilityReasonCode.HEXAGON_PROBE_FAILED ||
                    it == CompatibilityReasonCode.VULKAN_PROBE_FAILED ||
                    it == CompatibilityReasonCode.BACKEND_QUARANTINED
            }
        ) {
            return CompatibilityVerdict(
                status = CompatibilityStatus.PENDING,
                hardBlocked = false,
                overrideAllowed = false,
                reasonCodes = priorFailureReasons.toList(),
            )
        }

        // 3. Every candidate backend is explicitly ineligible -> hard block.
        if (!spec.allowCpuFallback && CapabilityBackend.CPU !in spec.preferredBackends) {
            priorFailureReasons.add(CompatibilityReasonCode.CPU_FALLBACK_DISALLOWED)
        }
        return CompatibilityVerdict(
            status = CompatibilityStatus.UNAVAILABLE,
            selectedBackend = null,
            hardBlocked = true,
            overrideAllowed = false,
            reasonCodes = priorFailureReasons.toList(),
            safeMaxContextTokens = null,
        )
    }

    private fun orderedCandidates(
        spec: ModelCapabilitySpec,
        liveContext: LiveEvaluationContext,
    ): List<CapabilityBackend> {
        val base = spec.candidateBackends()
        val preferred = liveContext.userPreferredBackend
        if (preferred == null || preferred !in base) return base
        return buildList(base.size) {
            add(preferred)
            base.forEach { if (it != preferred) add(it) }
        }
    }

    private fun evaluateBackend(
        profile: DeviceCapabilitySnapshot,
        spec: ModelCapabilitySpec,
        liveContext: LiveEvaluationContext,
        backend: CapabilityBackend,
    ): BackendCheck {
        if (backend == CapabilityBackend.UNKNOWN) {
            return BackendCheck.Ineligible(backend, listOf(CompatibilityReasonCode.UNSUPPORTED_BACKEND))
        }
        if (backend in liveContext.quarantinedBackends) {
            return BackendCheck.Ineligible(
                backend = backend,
                reasons = listOf(CompatibilityReasonCode.BACKEND_QUARANTINED),
                quarantined = true,
            )
        }
        return when (backend) {
            CapabilityBackend.HEXAGON -> evaluateHexagon(profile, spec)
            CapabilityBackend.VULKAN -> evaluateVulkan(profile, spec)
            CapabilityBackend.CPU -> evaluateCpu(profile, spec)
            CapabilityBackend.UNKNOWN -> BackendCheck.Ineligible(
                backend,
                listOf(CompatibilityReasonCode.UNSUPPORTED_BACKEND),
            )
        }
    }

    private fun evaluateHexagon(
        profile: DeviceCapabilitySnapshot,
        spec: ModelCapabilitySpec,
    ): BackendCheck {
        val probe = profile.backends[CapabilityBackend.HEXAGON]
            ?: return BackendCheck.Pending(
                CapabilityBackend.HEXAGON,
                listOf(CompatibilityReasonCode.BACKEND_PROBE_PENDING),
            )

        val floorArch = HexagonCapabilities.MIN_SUPPORTED_ARCH
        // Defense-in-depth against corrupted/upward-clamped arch metadata:
        // negative values, raw arches below the supported floor (e.g. v68/v69),
        // or any skel higher than rawArch are rejected regardless of status.
        if (probe.rawArch < 0 || probe.rawArch in 1 until floorArch) {
            return BackendCheck.Ineligible(
                CapabilityBackend.HEXAGON,
                listOf(CompatibilityReasonCode.HEXAGON_ARCH_BELOW_SUPPORTED_FLOOR),
            )
        }
        if (probe.selectedSkel < 0 || (probe.rawArch > 0 && probe.selectedSkel > probe.rawArch)) {
            return BackendCheck.Ineligible(
                CapabilityBackend.HEXAGON,
                listOf(CompatibilityReasonCode.HEXAGON_SKEL_UNAVAILABLE),
            )
        }

        val maxKnownArch = maxOf(
            HexagonCapabilities.MAX_KNOWN_SHIPPED_ARCH,
            profile.shippedSkels.maxOrNull() ?: 0,
        )
        val isUnknownFutureGen = probe.rawArch > maxKnownArch

        return when (probe.status) {
            BackendProbeStatus.NOT_PRESENT -> BackendCheck.Ineligible(
                CapabilityBackend.HEXAGON,
                listOf(CompatibilityReasonCode.HEXAGON_NOT_PRESENT),
            )

            BackendProbeStatus.UNSUPPORTED -> BackendCheck.Ineligible(
                CapabilityBackend.HEXAGON,
                listOf(CompatibilityReasonCode.HEXAGON_UNSUPPORTED),
            )

            BackendProbeStatus.FAILED -> {
                val reasons = buildList {
                    add(CompatibilityReasonCode.HEXAGON_PROBE_FAILED)
                    if (probe.failedOps.isNotEmpty()) {
                        add(CompatibilityReasonCode.HEXAGON_SMOKE_FAILED)
                    }
                }
                BackendCheck.Ineligible(CapabilityBackend.HEXAGON, reasons)
            }

            BackendProbeStatus.UNKNOWN,
            BackendProbeStatus.PENDING,
            -> {
                val reasons = if (isUnknownFutureGen) {
                    listOf(
                        CompatibilityReasonCode.HEXAGON_UNKNOWN_GEN_PROBE_PENDING,
                        CompatibilityReasonCode.BACKEND_PROBE_PENDING,
                    )
                } else {
                    listOf(CompatibilityReasonCode.BACKEND_PROBE_PENDING)
                }
                BackendCheck.Pending(CapabilityBackend.HEXAGON, reasons)
            }

            BackendProbeStatus.READY -> evaluateReadyHexagon(
                profile = profile,
                spec = spec,
                probe = probe,
                floorArch = floorArch,
                isUnknownFutureGen = isUnknownFutureGen,
            )
        }
    }

    private fun evaluateReadyHexagon(
        profile: DeviceCapabilitySnapshot,
        spec: ModelCapabilitySpec,
        probe: BackendProbeSnapshot,
        floorArch: Int,
        isUnknownFutureGen: Boolean,
    ): BackendCheck {
        if (probe.failedOps.isNotEmpty()) {
            return BackendCheck.Ineligible(
                CapabilityBackend.HEXAGON,
                listOf(CompatibilityReasonCode.HEXAGON_SMOKE_FAILED),
            )
        }

        // Unknown future Qualcomm generations (e.g. v87) must prove both
        // downward-compatible skel selection (selectedSkel > 0) and smoke-op
        // pass before activation; incomplete probes stay PENDING.
        if (isUnknownFutureGen) {
            if (probe.selectedSkel < floorArch || probe.smokeOps.isEmpty()) {
                return BackendCheck.Pending(
                    CapabilityBackend.HEXAGON,
                    listOf(
                        CompatibilityReasonCode.HEXAGON_UNKNOWN_GEN_PROBE_PENDING,
                        CompatibilityReasonCode.BACKEND_PROBE_PENDING,
                    ),
                )
            }
        } else if (probe.selectedSkel < floorArch) {
            return BackendCheck.Ineligible(
                CapabilityBackend.HEXAGON,
                listOf(CompatibilityReasonCode.HEXAGON_SKEL_UNAVAILABLE),
            )
        }

        if (!profile.hasVerifiedHexagon(probe)) {
            return BackendCheck.Pending(
                CapabilityBackend.HEXAGON, listOf(CompatibilityReasonCode.BACKEND_PROBE_PENDING),
            )
        }

        val effectiveArch = probe.selectedSkel

        val failures = ArrayList<CompatibilityReasonCode>()
        if (spec.minHexagonArch != null && effectiveArch < spec.minHexagonArch) {
            failures.add(CompatibilityReasonCode.HEXAGON_ARCH_BELOW_MODEL_MIN)
        }
        val reqMask = spec.requiredHexagonCapabilitiesMask
        if (reqMask != 0L && (probe.capabilitiesMask and reqMask) != reqMask) {
            failures.add(CompatibilityReasonCode.HEXAGON_CAPABILITY_MISSING)
        }
        val actualVmem = profile.effectiveVmemTier()
        if (spec.minVmemTier != CapabilityVmemTier.NONE &&
            spec.minVmemTier != CapabilityVmemTier.UNKNOWN &&
            actualVmem != CapabilityVmemTier.UNKNOWN &&
            !actualVmem.isAtLeast(spec.minVmemTier)
        ) {
            failures.add(CompatibilityReasonCode.HEXAGON_VMEM_BELOW_MIN)
        }
        if (failures.isNotEmpty()) {
            return BackendCheck.Ineligible(CapabilityBackend.HEXAGON, failures)
        }

        val infoReasons = ArrayList<CompatibilityReasonCode>()
        if (isUnknownFutureGen) {
            infoReasons.add(CompatibilityReasonCode.HEXAGON_DOWNWARD_COMPAT_SKEL)
        }

        val limitedReasons = ArrayList<CompatibilityReasonCode>()
        val effectiveRecArch = listOfNotNull(spec.minHexagonArch, spec.recommendedHexagonArch).maxOrNull()
        if (effectiveRecArch != null && effectiveArch < effectiveRecArch) {
            limitedReasons.add(CompatibilityReasonCode.HEXAGON_ARCH_BELOW_RECOMMENDED)
        }
        val effectiveRecVmem = maxVmemTier(spec.minVmemTier, spec.recommendedVmemTier)
        if (effectiveRecVmem != CapabilityVmemTier.NONE &&
            effectiveRecVmem != CapabilityVmemTier.UNKNOWN &&
            !actualVmem.isAtLeast(effectiveRecVmem)
        ) {
            limitedReasons.add(CompatibilityReasonCode.HEXAGON_VMEM_CONSTRAINED)
        }

        return BackendCheck.Eligible(
            backend = CapabilityBackend.HEXAGON,
            infoReasons = infoReasons,
            limitedReasons = limitedReasons,
        )
    }

    private fun evaluateVulkan(
        profile: DeviceCapabilitySnapshot,
        spec: ModelCapabilitySpec,
    ): BackendCheck {
        val probe = profile.backends[CapabilityBackend.VULKAN]
            ?: return BackendCheck.Pending(
                CapabilityBackend.VULKAN,
                listOf(CompatibilityReasonCode.BACKEND_PROBE_PENDING),
            )

        return when (probe.status) {
            BackendProbeStatus.NOT_PRESENT -> BackendCheck.Ineligible(
                CapabilityBackend.VULKAN,
                listOf(CompatibilityReasonCode.VULKAN_NOT_PRESENT),
            )

            BackendProbeStatus.UNSUPPORTED -> BackendCheck.Ineligible(
                CapabilityBackend.VULKAN,
                listOf(CompatibilityReasonCode.VULKAN_UNSUPPORTED),
            )

            BackendProbeStatus.FAILED -> {
                val reasons = buildList {
                    add(CompatibilityReasonCode.VULKAN_PROBE_FAILED)
                    if (spec.requiredVulkanSmokeOps.any { it in probe.failedOps }) {
                        add(CompatibilityReasonCode.VULKAN_REQUIRED_SMOKE_OP_FAILED)
                    }
                }
                BackendCheck.Ineligible(CapabilityBackend.VULKAN, reasons)
            }

            BackendProbeStatus.UNKNOWN,
            BackendProbeStatus.PENDING,
            -> BackendCheck.Pending(
                CapabilityBackend.VULKAN,
                listOf(CompatibilityReasonCode.BACKEND_PROBE_PENDING),
            )

            BackendProbeStatus.READY -> {
                // Operator-scoped failure check: only reject Vulkan if a
                // smoke op required by THIS model failed. Unrelated failed ops
                // (e.g. Q4_K failing while an F16/Q8 model only needs RMS_NORM)
                // do not disable Vulkan.
                if (spec.requiredVulkanSmokeOps.any { it in probe.failedOps }) {
                    return BackendCheck.Ineligible(
                        CapabilityBackend.VULKAN,
                        listOf(CompatibilityReasonCode.VULKAN_REQUIRED_SMOKE_OP_FAILED),
                    )
                }
                if (spec.requiredVulkanSmokeOps.any { it !in probe.smokeOps }) {
                    return BackendCheck.Pending(
                        CapabilityBackend.VULKAN,
                        listOf(CompatibilityReasonCode.VULKAN_SMOKE_OP_UNVERIFIED),
                    )
                }
                if (profile.source != "PROBED" || profile.status != BackendProbeStatus.READY ||
                    probe.apiVersion <= 0L || probe.reasonCode.isNotEmpty()
                ) {
                    return BackendCheck.Pending(
                        CapabilityBackend.VULKAN, listOf(CompatibilityReasonCode.BACKEND_PROBE_PENDING),
                    )
                }
                BackendCheck.Eligible(CapabilityBackend.VULKAN)
            }
        }
    }

    private fun evaluateCpu(
        profile: DeviceCapabilitySnapshot,
        spec: ModelCapabilitySpec,
    ): BackendCheck {
        val normalizedFeatures = profile.cpuIsaFeatures?.mapTo(HashSet()) { it.trim().lowercase(Locale.ROOT) }
        val requiredIsa = spec.requiredCpuIsaFeatures.mapTo(LinkedHashSet()) { it.trim().lowercase(Locale.ROOT) }
        if (requiredIsa.isNotEmpty()) {
            if (normalizedFeatures == null) {
                return BackendCheck.Pending(
                    CapabilityBackend.CPU,
                    listOf(CompatibilityReasonCode.CPU_ISA_UNKNOWN),
                )
            }
            if (!normalizedFeatures.containsAll(requiredIsa)) {
                return BackendCheck.Ineligible(
                    CapabilityBackend.CPU,
                    listOf(CompatibilityReasonCode.CPU_ISA_FEATURES_MISSING),
                )
            }
        }

        val limitedReasons = ArrayList<CompatibilityReasonCode>()
        val recommendedIsa = spec.recommendedCpuIsaFeatures.mapTo(LinkedHashSet()) { it.trim().lowercase(Locale.ROOT) }
        if (recommendedIsa.isNotEmpty()) {
            if (normalizedFeatures == null) {
                limitedReasons.add(CompatibilityReasonCode.CPU_ISA_UNKNOWN)
            } else if (!normalizedFeatures.containsAll(recommendedIsa)) {
                limitedReasons.add(CompatibilityReasonCode.CPU_RECOMMENDED_ISA_MISSING)
            }
        }

        return BackendCheck.Eligible(
            backend = CapabilityBackend.CPU,
            limitedReasons = limitedReasons,
        )
    }

    private fun finalizeEligibleVerdict(
        profile: DeviceCapabilitySnapshot,
        spec: ModelCapabilitySpec,
        liveContext: LiveEvaluationContext,
        eligible: BackendCheck.Eligible,
        priorFailureReasons: Set<CompatibilityReasonCode>,
        preferredWasQuarantined: Boolean,
    ): CompatibilityVerdict {
        val reasons = LinkedHashSet<CompatibilityReasonCode>()
        var hasLimited = false
        var hasNotRecommended = false

        val isFallbackBackend = eligible.backend !in spec.preferredBackends
        if (isFallbackBackend) {
            reasons.addAll(priorFailureReasons)
            reasons.add(CompatibilityReasonCode.USING_FALLBACK_BACKEND)
            hasLimited = true
        }
        if (preferredWasQuarantined) {
            reasons.add(CompatibilityReasonCode.PREFERRED_BACKEND_QUARANTINED)
            hasLimited = true
        }

        reasons.addAll(eligible.infoReasons)
        if (eligible.limitedReasons.isNotEmpty()) {
            reasons.addAll(eligible.limitedReasons)
            hasLimited = true
        }

        // RAM-tier soft risk checks (strictly via RamTier from origin/dev).
        val deviceRamTier = profile.ramTier
        val effectiveMinRam = spec.minRamTier
        val effectiveRecRam = if (spec.recommendedRamTier != RamTier.UNKNOWN &&
            effectiveMinRam != RamTier.UNKNOWN &&
            spec.recommendedRamTier < effectiveMinRam
        ) {
            effectiveMinRam
        } else {
            spec.recommendedRamTier
        }

        if (deviceRamTier == RamTier.UNKNOWN) {
            reasons.add(CompatibilityReasonCode.RAM_TIER_UNKNOWN)
            if (effectiveMinRam != RamTier.UNKNOWN && effectiveMinRam > RamTier.RAM_LE_6G) {
                hasNotRecommended = true
            } else {
                hasLimited = true
            }
        } else {
            if (effectiveMinRam != RamTier.UNKNOWN && deviceRamTier < effectiveMinRam) {
                reasons.add(CompatibilityReasonCode.RAM_TIER_BELOW_MIN)
                hasNotRecommended = true
            } else if (effectiveRecRam != RamTier.UNKNOWN && deviceRamTier < effectiveRecRam) {
                reasons.add(CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED)
                hasLimited = true
            }
        }

        // Live available RAM pressure check (never cached).
        val minAvail = spec.minAvailableRamBytes?.takeIf { it > 0L }
        val liveAvail = liveContext.availableRamBytes?.takeIf { it >= 0L }
        if (minAvail != null && liveAvail != null && liveAvail < minAvail) {
            reasons.add(CompatibilityReasonCode.LIVE_AVAILABLE_RAM_LOW)
            hasNotRecommended = true
        }

        // OEM HyperOS 1.5 GiB DMA-BUF kill risk check.
        if (spec.hyperOsDmabufSensitive && profile.isHyperOsDmabufRiskDevice) {
            reasons.add(CompatibilityReasonCode.HYPEROS_DMABUF_RISK)
            hasNotRecommended = true
        }

        // Live thermal throttling check.
        if (liveContext.thermalThrottled) {
            reasons.add(CompatibilityReasonCode.THERMAL_THROTTLED)
            hasLimited = true
        }

        val status = when {
            hasNotRecommended -> CompatibilityStatus.NOT_RECOMMENDED
            hasLimited -> CompatibilityStatus.SUPPORTED_LIMITED
            else -> CompatibilityStatus.RECOMMENDED
        }

        val overrideAllowed = status == CompatibilityStatus.SUPPORTED_LIMITED ||
            status == CompatibilityStatus.NOT_RECOMMENDED

        return CompatibilityVerdict(
            status = status,
            selectedBackend = eligible.backend,
            hardBlocked = false,
            overrideAllowed = overrideAllowed,
            reasonCodes = reasons.toList(),
            safeMaxContextTokens = computeSafeMaxContext(profile, spec),
        )
    }

    private fun computeSafeMaxContext(
        profile: DeviceCapabilitySnapshot,
        spec: ModelCapabilitySpec,
    ): Int? {
        val specCap = spec.maxContextTokens?.takeIf { it > 0 }
        val isTextModel = spec.category == ModelCategory.LLM ||
            spec.category == ModelCategory.MOE ||
            spec.category == ModelCategory.VLM
        if (!isTextModel) return specCap
        if (profile.ramBytes <= 0L) return specCap
        val ramCap = RamTier.longContextCapForMb(profile.ramBytes / 1_000_000L)
        return if (specCap != null) minOf(specCap, ramCap) else ramCap
    }

    private fun maxVmemTier(a: CapabilityVmemTier, b: CapabilityVmemTier): CapabilityVmemTier {
        if (b == CapabilityVmemTier.UNKNOWN || b == CapabilityVmemTier.NONE) return a
        if (a == CapabilityVmemTier.UNKNOWN || a == CapabilityVmemTier.NONE) return b
        return if (b.isAtLeast(a)) b else a
    }
}
