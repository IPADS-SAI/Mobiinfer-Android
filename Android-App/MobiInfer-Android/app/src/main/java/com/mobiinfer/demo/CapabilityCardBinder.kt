package com.mobiinfer.demo

import androidx.annotation.StringRes
import com.mobiinfer.demo.capability.CompatibilityReasonCode
import com.mobiinfer.demo.capability.CompatibilityStatus
import com.mobiinfer.demo.capability.CompatibilityVerdict
import kotlinx.coroutines.CancellationException
import java.io.File

/**
 * Pure-Kotlin state assembly, re-probe state machine, and hard/soft model
 * compatibility gate for [ModelManagerActivity] and [ModelAdapter].
 *
 * Security & correctness invariants:
 * - Never exposes local filesystem paths, URIs, IP addresses, cache fingerprints,
 *   or device serial numbers in any user-facing capability field.
 * - Never duplicates RAM byte thresholds (delegates strictly to [RamTier] and [VmemTier]).
 * - Never clamps Hexagon architectures below [VmemTier.MIN_SUPPORTED_HEXAGON_ARCH] upward.
 * - Never branches on model ID string prefixes; all gates inspect [CompatibilityVerdict].
 * - Never swallows [CancellationException] inside suspend/re-probe flows.
 */
internal object CapabilityCardBinder {

    const val DEFAULT_REPROBE_DEBOUNCE_MS: Long = 1_500L
    private const val MAX_SMOKE_OPS_DISPLAYED: Int = 6
    private const val MAX_TOKEN_LEN: Int = 48
    private val SAFE_OP_TOKEN_REGEX = Regex("^[A-Za-z0-9_.-]{1,$MAX_TOKEN_LEN}$")
    private val SAFE_REASON_REPLACE_REGEX = Regex("[^A-Za-z0-9_.-]+")

    enum class CardTone {
        PROBING,
        READY,
        LIMITED,
        WARNING,
        ERROR,
    }

    enum class WarningSeverity {
        LIMITED,
        NOT_RECOMMENDED,
    }

    enum class ActionType {
        ACTIVATE,
        DOWNLOAD,
    }

    enum class BackendDisplayStatus {
        READY,
        PENDING,
        FAILED,
        NOT_PRESENT,
        UNSUPPORTED,
        UNKNOWN;

        companion object {
            fun from(status: CapabilityStatus): BackendDisplayStatus = when (status) {
                CapabilityStatus.READY -> READY
                CapabilityStatus.PENDING -> PENDING
                CapabilityStatus.FAILED -> FAILED
                CapabilityStatus.NOT_PRESENT -> NOT_PRESENT
                CapabilityStatus.UNSUPPORTED -> UNSUPPORTED
                CapabilityStatus.UNKNOWN -> UNKNOWN
            }
        }
    }

    data class HexagonSummary(
        val status: BackendDisplayStatus,
        val rawArch: Int,
        val selectedSkel: Int,
        val downwardCompatSkel: Boolean,
        val smokeOps: List<String>,
        val failedOps: List<String>,
        val reasonCode: String,
    )

    data class VulkanSummary(
        val status: BackendDisplayStatus,
        val smokeOps: List<String>,
        val failedOps: List<String>,
        val reasonCode: String,
    )

    data class QuarantinedBackendUi(
        val backend: RuntimeBackendQuarantine.Backend,
        val reasonCode: String,
        val occurrenceCount: Int,
    )

    sealed class ReprobeState {
        data object Idle : ReprobeState()
        data object Probing : ReprobeState()
        data class Succeeded(
            val restartRequired: Boolean,
            val durationMs: Long,
        ) : ReprobeState()

        data class ConservativeFallback(
            val hasTimeout: Boolean,
            val hasFailure: Boolean,
        ) : ReprobeState()

        data object Failed : ReprobeState()
    }

    enum class ReprobeTriggerStatus {
        STARTED,
        IGNORED_IN_PROGRESS,
        IGNORED_DEBOUNCED,
    }

    data class CapabilityCardUiModel(
        val overallTone: CardTone,
        @StringRes val badgeRes: Int,
        val ramTier: RamTier,
        val vmemTier: VmemTier,
        val hexagon: HexagonSummary,
        val vulkan: VulkanSummary,
        val hyperOsDmaBufCapped: Boolean,
        val unverifiedNpuHardware: Boolean = false,
        val quarantinedBackends: List<QuarantinedBackendUi>,
        val reprobeState: ReprobeState,
        val reprobeButtonEnabled: Boolean,
        val reprobeButtonBusy: Boolean,
    ) {
        val hasSessionQuarantine: Boolean
            get() = quarantinedBackends.isNotEmpty()
    }

    sealed class ActionGateDecision {
        data object Allow : ActionGateDecision()

        data class HardBlock(
            val reasonResIds: List<Int>,
        ) : ActionGateDecision()

        data class PendingBlock(
            val reasonResIds: List<Int>,
        ) : ActionGateDecision()

        data class SoftWarningConfirm(
            val severity: WarningSeverity,
            val reasonResIds: List<Int>,
        ) : ActionGateDecision()
    }

    data class ModelRowCompatibilityUi(
        val tone: CardTone,
        @StringRes val badgeRes: Int,
        @StringRes val detailRes: Int,
        val hardBlocked: Boolean,
        val overrideAllowed: Boolean,
    )

    /**
     * Produces the effective [RuntimeCapabilities] snapshot for model
     * compatibility checks in the Model Manager without fabricating an
     * unregistered backend or hiding a failed re-probe behind a stale startup
     * profile.
     */
    fun effectiveRuntime(
        baseRuntime: RuntimeCapabilities?,
        latestProfile: DeviceCapabilityProfile?,
    ): RuntimeCapabilities? {
        if (baseRuntime == null) return null
        if (latestProfile == null) return baseRuntime
        return baseRuntime.copy(profile = latestProfile)
    }

    /**
     * Selects the backend probe mask for a user-initiated manual re-probe.
     * MediaTek SoCs skip Hexagon FastRPC probing; all other devices probe both
     * isolated services so previously timed-out or crash-guarded HTP can recover.
     */
    fun manualReprobeAllowedMask(isMediaTek: Boolean): Int =
        if (isMediaTek) CapabilityProbePolicy.VULKAN else CapabilityProbePolicy.ALL

    /**
     * Deletes persistent Tier 0 / Tier 1 capability cache files and any
     * interrupted HTP startup marker under [noBackupDir].
     *
     * Never throws for missing files; returns true if at least one file was removed.
     */
    fun clearPersistentProbeCache(noBackupDir: File): Boolean {
        var removedAny = false
        val capDir = File(noBackupDir, "capability")
        for (name in listOf("tier1.json", "tier0.json")) {
            val file = File(capDir, name)
            if (file.isFile && file.delete()) {
                removedAny = true
            }
        }
        if (HtpProbeLog(noBackupDir).clearInterruptedMarker()) {
            removedAny = true
        }
        return removedAny
    }

    /**
     * Builds the strictly sanitized UI model for the device capability card.
     */
    fun buildCardModel(
        probed: Boolean,
        runtime: RuntimeCapabilities?,
        latestProfile: DeviceCapabilityProfile? = null,
        staticFallback: DeviceCapabilityProfile? = null,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
        reprobeState: ReprobeState = ReprobeState.Idle,
    ): CapabilityCardUiModel {
        val profile = latestProfile ?: runtime?.profile ?: staticFallback
        val ramBytes = profile?.ramBytes?.takeIf { it > 0L } ?: 0L
        val ramTier = RamTier.fromBytes(ramBytes)
        val hyperOsCapped = runtime?.hyperOsDmaBufCapped == true

        val activeQuarantine = quarantine.activeRecords()
        val quarantineList = activeQuarantine.values.map { rec ->
            QuarantinedBackendUi(
                backend = rec.backend,
                reasonCode = sanitizeToken(rec.reasonCode).ifEmpty { "runtime_fault" },
                occurrenceCount = rec.occurrenceCount.coerceAtLeast(1),
            )
        }
        val hexagonQuarantined = RuntimeBackendQuarantine.Backend.HEXAGON in activeQuarantine

        val hexSummary = buildHexagonSummary(probed = probed, profile = profile)
        val vkSummary = buildVulkanSummary(probed = probed, profile = profile)
        val unverifiedNpu = probed && InferenceBackendPolicy.hasUnverifiedNpuHardware(profile)

        // Pre-validate arch and status before delegating to VmemTier.resolve so
        // malformed upward-clamped or legacy (<v73) profiles always yield NONE.
        val vmemTier = if (
            hexSummary.status == BackendDisplayStatus.READY &&
            hexSummary.selectedSkel >= VmemTier.MIN_SUPPORTED_HEXAGON_ARCH &&
            hexSummary.selectedSkel <= VmemTier.MAX_SUPPORTED_HEXAGON_ARCH &&
            (hexSummary.rawArch == 0 || hexSummary.selectedSkel <= hexSummary.rawArch)
        ) {
            VmemTier.resolve(
                hexagonArchVersion = hexSummary.selectedSkel,
                ramTier = ramTier,
                hyperOsDmaBufCapped = hyperOsCapped,
                hexagonQuarantined = hexagonQuarantined,
                lowMemoryPressure = false,
            )
        } else {
            VmemTier.NONE
        }

        val (tone, badgeRes) = resolveOverallBadge(
            probed = probed,
            runtime = runtime,
            hex = hexSummary,
            vk = vkSummary,
            hasQuarantine = quarantineList.isNotEmpty(),
            reprobeState = reprobeState,
        )

        val isBusy = reprobeState is ReprobeState.Probing
        return CapabilityCardUiModel(
            overallTone = tone,
            badgeRes = badgeRes,
            ramTier = ramTier,
            vmemTier = vmemTier,
            hexagon = hexSummary,
            vulkan = vkSummary,
            hyperOsDmaBufCapped = hyperOsCapped,
            unverifiedNpuHardware = unverifiedNpu,
            quarantinedBackends = quarantineList,
            reprobeState = reprobeState,
            reprobeButtonEnabled = !isBusy,
            reprobeButtonBusy = isBusy,
        )
    }

    /**
     * Classifies whether a manual re-probe result requires an app restart to
     * activate a newly verified higher-priority backend in the process-wide
     * native registry.
     */
    fun needsRestartToApply(
        baseRuntime: RuntimeCapabilities?,
        freshProfile: DeviceCapabilityProfile,
        preference: InferenceBackendPreference = InferenceBackendPreference.AUTO,
    ): Boolean {
        val freshHtpReady = CapabilityProbePolicy.ready(freshProfile, ProbeBackend.HEXAGON)
        val freshVkReady = CapabilityProbePolicy.ready(freshProfile, ProbeBackend.VULKAN)
        val wantsHtp = freshHtpReady && when (preference) {
            InferenceBackendPreference.VULKAN -> false
            InferenceBackendPreference.NPU -> true
            InferenceBackendPreference.AUTO -> !InferenceBackendPolicy.hasUnverifiedNpuHardware(freshProfile)
        }
        if (baseRuntime == null) {
            return wantsHtp || freshVkReady
        }
        return when {
            wantsHtp && !baseRuntime.activeBackend.isHexagonNpu -> true
            freshVkReady && baseRuntime.activeBackend == RuntimeBackend.CPU -> true
            else -> false
        }
    }

    /**
     * Classifies a completed re-probe profile into [ReprobeState.Succeeded] or
     * [ReprobeState.ConservativeFallback]. Hardware absence (`NOT_PRESENT` /
     * `UNSUPPORTED`) is a clean completed measurement, whereas `PENDING`
     * (timeout) or `FAILED` (crash / handshake / smoke failure) on any enabled
     * backend yields a conservative fallback state.
     */
    fun classifyReprobeResult(
        baseRuntime: RuntimeCapabilities?,
        freshProfile: DeviceCapabilityProfile,
        allowedMask: Int,
        preference: InferenceBackendPreference = InferenceBackendPreference.AUTO,
    ): ReprobeState {
        var hasTimeout = false
        var hasFailure = false
        for (backend in ProbeBackend.entries) {
            if (!CapabilityProbePolicy.enabled(allowedMask, backend)) continue
            val cap = freshProfile.backends[backend]
            when (cap?.status) {
                CapabilityStatus.PENDING -> hasTimeout = true
                CapabilityStatus.FAILED -> hasFailure = true
                CapabilityStatus.UNKNOWN, null -> hasFailure = true
                CapabilityStatus.READY -> {
                    if (!CapabilityProbePolicy.ready(freshProfile, backend)) {
                        hasFailure = true
                    }
                }
                CapabilityStatus.NOT_PRESENT,
                CapabilityStatus.UNSUPPORTED,
                -> Unit
            }
        }
        if (hasTimeout || hasFailure) {
            return ReprobeState.ConservativeFallback(
                hasTimeout = hasTimeout,
                hasFailure = hasFailure,
            )
        }
        return ReprobeState.Succeeded(
            restartRequired = needsRestartToApply(baseRuntime, freshProfile, preference),
            durationMs = freshProfile.probeDurationMs.coerceAtLeast(0L),
        )
    }

    /**
     * Evaluates the user-action gate (activation or download) from a
     * [CompatibilityVerdict].
     *
     * Precedence (conservative):
     * 1. Hard blocks (`hardBlocked` or `UNAVAILABLE`) ALWAYS block with no override.
     * 2. Pending / no selected backend blocks temporarily without override.
     * 3. Soft warnings (`SUPPORTED_LIMITED` / `NOT_RECOMMENDED` / `overrideAllowed`)
     *    require explicit user confirmation.
     * 4. `RECOMMENDED` proceeds immediately with zero confirmation dialog.
     */
    fun evaluateActionGate(verdict: CompatibilityVerdict): ActionGateDecision {
        if (verdict.hardBlocked || verdict.status == CompatibilityStatus.UNAVAILABLE) {
            return ActionGateDecision.HardBlock(resolveReasonStringResIds(verdict))
        }
        if (verdict.status == CompatibilityStatus.PENDING || verdict.selectedBackend == null) {
            return ActionGateDecision.PendingBlock(resolveReasonStringResIds(verdict))
        }
        if (verdict.overrideAllowed ||
            verdict.status == CompatibilityStatus.SUPPORTED_LIMITED ||
            verdict.status == CompatibilityStatus.NOT_RECOMMENDED
        ) {
            val severity = if (verdict.status == CompatibilityStatus.NOT_RECOMMENDED) {
                WarningSeverity.NOT_RECOMMENDED
            } else {
                WarningSeverity.LIMITED
            }
            return ActionGateDecision.SoftWarningConfirm(
                severity = severity,
                reasonResIds = resolveReasonStringResIds(verdict),
            )
        }
        return ActionGateDecision.Allow
    }

    /**
     * Maps a [CompatibilityVerdict] into an inline model-card compatibility
     * notice, or `null` for healthy [CompatibilityStatus.RECOMMENDED] models.
     */
    fun buildRowCompatibility(verdict: CompatibilityVerdict): ModelRowCompatibilityUi? {
        if (verdict.status == CompatibilityStatus.RECOMMENDED &&
            !verdict.hardBlocked &&
            !verdict.overrideAllowed &&
            verdict.selectedBackend != null
        ) {
            return null
        }
        val reasons = resolveReasonStringResIds(verdict)
        val detailRes = reasons.first()
        return when {
            verdict.hardBlocked || verdict.status == CompatibilityStatus.UNAVAILABLE ->
                ModelRowCompatibilityUi(
                    tone = CardTone.ERROR,
                    badgeRes = R.string.compat_badge_unavailable,
                    detailRes = detailRes,
                    hardBlocked = true,
                    overrideAllowed = false,
                )
            verdict.status == CompatibilityStatus.PENDING || verdict.selectedBackend == null -> {
                val badge = if (CompatibilityReasonCode.BACKEND_PROBE_PENDING in verdict.reasonCodes) {
                    R.string.compat_badge_checking
                } else {
                    R.string.compat_badge_temporarily_unavailable
                }
                ModelRowCompatibilityUi(
                    tone = CardTone.PROBING,
                    badgeRes = badge,
                    detailRes = detailRes,
                    hardBlocked = false,
                    overrideAllowed = false,
                )
            }
            verdict.status == CompatibilityStatus.NOT_RECOMMENDED ->
                ModelRowCompatibilityUi(
                    tone = CardTone.WARNING,
                    badgeRes = R.string.compat_badge_not_recommended,
                    detailRes = detailRes,
                    hardBlocked = false,
                    overrideAllowed = true,
                )
            else ->
                ModelRowCompatibilityUi(
                    tone = CardTone.LIMITED,
                    badgeRes = R.string.compat_badge_limited,
                    detailRes = detailRes,
                    hardBlocked = false,
                    overrideAllowed = true,
                )
        }
    }

    /**
     * Maps all [CompatibilityReasonCode] entries in [verdict] to deduplicated,
     * localized string resource IDs, guaranteed non-empty.
     */
    fun resolveReasonStringResIds(verdict: CompatibilityVerdict): List<Int> {
        val mapped = LinkedHashSet<Int>()
        for (code in verdict.reasonCodes) {
            mapped.add(reasonStringRes(code))
        }
        if (mapped.isEmpty()) {
            mapped.add(
                when {
                    verdict.hardBlocked || verdict.status == CompatibilityStatus.UNAVAILABLE ->
                        R.string.model_activation_unsupported
                    verdict.status == CompatibilityStatus.PENDING || verdict.selectedBackend == null ->
                        R.string.model_activation_temporary
                    else -> R.string.compat_reason_limited_generic
                }
            )
        }
        return mapped.toList()
    }

    @StringRes
    fun reasonStringRes(code: CompatibilityReasonCode): Int = when (code) {
        CompatibilityReasonCode.BACKEND_DISABLED -> R.string.model_activation_disabled
        CompatibilityReasonCode.DUPLEX_REQUIRES_HEXAGON -> R.string.config_duplex_requires_npu
        CompatibilityReasonCode.DUPLEX_CROWN_REQUIREMENTS -> R.string.config_duplex_crown_warning
        CompatibilityReasonCode.IMAGE_SKEL_MISSING -> R.string.model_activation_image_library
        CompatibilityReasonCode.HEXAGON_VMEM_BELOW_MIN -> R.string.model_activation_memory
        CompatibilityReasonCode.WEIGHT_VARIANT_MISMATCH -> R.string.model_activation_variant
        CompatibilityReasonCode.BACKEND_PROBE_PENDING,
        CompatibilityReasonCode.HEXAGON_UNKNOWN_GEN_PROBE_PENDING,
        CompatibilityReasonCode.VULKAN_SMOKE_OP_UNVERIFIED,
        CompatibilityReasonCode.CPU_ISA_UNKNOWN,
        -> R.string.model_activation_checking
        CompatibilityReasonCode.BACKEND_TEMPORARILY_UNAVAILABLE -> R.string.model_activation_temporary
        CompatibilityReasonCode.BACKEND_QUARANTINED,
        CompatibilityReasonCode.PREFERRED_BACKEND_QUARANTINED,
        -> R.string.compat_reason_backend_quarantined
        CompatibilityReasonCode.HEXAGON_VMEM_CONSTRAINED -> R.string.model_activation_tiling
        CompatibilityReasonCode.RAM_TIER_BELOW_MIN,
        CompatibilityReasonCode.RAM_TIER_BELOW_RECOMMENDED,
        -> R.string.model_activation_large_weights
        CompatibilityReasonCode.RAM_TIER_UNKNOWN -> R.string.compat_reason_ram_unknown
        CompatibilityReasonCode.LIVE_AVAILABLE_RAM_LOW -> R.string.compat_reason_low_available_ram
        CompatibilityReasonCode.HYPEROS_DMABUF_RISK -> R.string.compat_reason_hyperos_dmabuf
        CompatibilityReasonCode.THERMAL_THROTTLED -> R.string.compat_reason_thermal_throttled
        CompatibilityReasonCode.USING_FALLBACK_BACKEND -> R.string.compat_reason_fallback_backend
        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_SUPPORTED_FLOOR,
        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_MODEL_MIN,
        -> R.string.compat_reason_hexagon_arch_too_low
        CompatibilityReasonCode.HEXAGON_ARCH_BELOW_RECOMMENDED ->
            R.string.compat_reason_hexagon_arch_below_recommended
        CompatibilityReasonCode.HEXAGON_DOWNWARD_COMPAT_SKEL ->
            R.string.compat_reason_hexagon_downward_skel
        CompatibilityReasonCode.SDK_VERSION_TOO_LOW -> R.string.compat_reason_sdk_too_low
        CompatibilityReasonCode.UNSUPPORTED_ABI -> R.string.compat_reason_unsupported_abi
        CompatibilityReasonCode.HEXAGON_PROBE_FAILED,
        CompatibilityReasonCode.HEXAGON_SMOKE_FAILED,
        CompatibilityReasonCode.VULKAN_PROBE_FAILED,
        CompatibilityReasonCode.VULKAN_REQUIRED_SMOKE_OP_FAILED,
        -> R.string.compat_reason_backend_smoke_failed
        CompatibilityReasonCode.CPU_ISA_FEATURES_MISSING,
        CompatibilityReasonCode.CPU_RECOMMENDED_ISA_MISSING,
        -> R.string.compat_reason_cpu_isa_missing
        CompatibilityReasonCode.NO_CANDIDATE_BACKEND,
        CompatibilityReasonCode.UNSUPPORTED_BACKEND,
        CompatibilityReasonCode.HEXAGON_NOT_PRESENT,
        CompatibilityReasonCode.HEXAGON_UNSUPPORTED,
        CompatibilityReasonCode.HEXAGON_SKEL_UNAVAILABLE,
        CompatibilityReasonCode.HEXAGON_CAPABILITY_MISSING,
        CompatibilityReasonCode.VULKAN_NOT_PRESENT,
        CompatibilityReasonCode.VULKAN_UNSUPPORTED,
        CompatibilityReasonCode.CPU_FALLBACK_DISALLOWED,
        -> R.string.model_activation_unsupported
    }

    @StringRes
    fun ramTierLabelRes(tier: RamTier): Int = when (tier) {
        RamTier.UNKNOWN -> R.string.capability_ram_unknown
        RamTier.RAM_LE_6G -> R.string.capability_ram_le_6g
        RamTier.RAM_8G -> R.string.capability_ram_8g
        RamTier.RAM_12G -> R.string.capability_ram_12g
        RamTier.RAM_16G -> R.string.capability_ram_16g
        RamTier.RAM_24G_PLUS -> R.string.capability_ram_24g_plus
    }

    @StringRes
    fun vmemTierLabelRes(tier: VmemTier): Int = when (tier) {
        VmemTier.NONE -> R.string.capability_vmem_none
        VmemTier.CONSTRAINED -> R.string.capability_vmem_constrained
        VmemTier.STANDARD -> R.string.capability_vmem_standard
        VmemTier.HIGH -> R.string.capability_vmem_high
    }

    @StringRes
    fun backendStatusLabelRes(status: BackendDisplayStatus): Int = when (status) {
        BackendDisplayStatus.READY -> R.string.capability_status_ready
        BackendDisplayStatus.PENDING -> R.string.capability_status_pending
        BackendDisplayStatus.FAILED -> R.string.capability_status_failed
        BackendDisplayStatus.NOT_PRESENT -> R.string.capability_status_not_present
        BackendDisplayStatus.UNSUPPORTED -> R.string.capability_status_unsupported
        BackendDisplayStatus.UNKNOWN -> R.string.capability_status_unknown
    }

    @StringRes
    fun quarantineBackendLabelRes(backend: RuntimeBackendQuarantine.Backend): Int = when (backend) {
        RuntimeBackendQuarantine.Backend.HEXAGON -> R.string.capability_backend_hexagon
        RuntimeBackendQuarantine.Backend.VULKAN -> R.string.capability_backend_vulkan
        RuntimeBackendQuarantine.Backend.IMAGE_HEXAGON -> R.string.capability_backend_image_hexagon
    }

    @StringRes
    fun softWarningTitleRes(severity: WarningSeverity): Int = when (severity) {
        WarningSeverity.NOT_RECOMMENDED -> R.string.compat_dialog_not_recommended_title
        WarningSeverity.LIMITED -> R.string.compat_dialog_limited_title
    }

    @StringRes
    fun softWarningConfirmButtonRes(action: ActionType): Int = when (action) {
        ActionType.ACTIVATE -> R.string.compat_dialog_continue_activate
        ActionType.DOWNLOAD -> R.string.compat_dialog_continue_download
    }

    /**
     * Strictly sanitizes any dynamic operator name or reason token before UI display.
     * Strips paths, URIs, IPs, and device identifiers first so corrupted cache data
     * can never leak sensitive strings into TextViews.
     */
    fun sanitizeToken(raw: String?): String {
        if (raw.isNullOrBlank()) return ""
        val redacted = DiagnosticReportBuilder.sanitizeDiagnosticText(raw)
            .replace("<redacted-path>", "")
            .replace("<redacted-uri>", "")
            .replace("<redacted-ip>", "")
            .replace("<redacted-id>", "")
            .replace("[REDACTED]", "")
            .replace("[redacted]", "")
        val cleaned = SAFE_REASON_REPLACE_REGEX.replace(redacted.trim(), "_")
            .trim('_', '.', '-')
            .take(MAX_TOKEN_LEN)
        return cleaned
    }

    fun sanitizeOpList(ops: Collection<String>?): List<String> {
        if (ops.isNullOrEmpty()) return emptyList()
        val result = LinkedHashSet<String>()
        for (raw in ops) {
            if (result.size >= MAX_SMOKE_OPS_DISPLAYED) break
            val sanitized = DiagnosticReportBuilder.sanitizeDiagnosticText(raw).trim()
            if (SAFE_OP_TOKEN_REGEX.matches(sanitized)) {
                result.add(sanitized)
            }
        }
        return result.toList()
    }

    /**
     * Formats a sanitized Hexagon architecture/skel descriptor (e.g. `v79` or
     * `v87 -> skel v85`), or `null` when no valid version is known.
     */
    fun formatHexagonArchTag(summary: HexagonSummary): String? {
        val raw = summary.rawArch
        val skel = summary.selectedSkel
        return when {
            skel >= VmemTier.MIN_SUPPORTED_HEXAGON_ARCH && raw > skel -> "v$raw -> v$skel"
            skel >= VmemTier.MIN_SUPPORTED_HEXAGON_ARCH -> "v$skel"
            raw in 1..VmemTier.MAX_SUPPORTED_HEXAGON_ARCH -> "v$raw"
            else -> null
        }
    }

    private fun buildHexagonSummary(
        probed: Boolean,
        profile: DeviceCapabilityProfile?,
    ): HexagonSummary {
        val cap = profile?.backends?.get(ProbeBackend.HEXAGON)
        if (cap == null) {
            val status = if (!probed) BackendDisplayStatus.PENDING else BackendDisplayStatus.UNKNOWN
            return HexagonSummary(
                status = status,
                rawArch = 0,
                selectedSkel = 0,
                downwardCompatSkel = false,
                smokeOps = emptyList(),
                failedOps = emptyList(),
                reasonCode = "",
            )
        }
        val validRaw = cap.rawArch.takeIf { it in 1..VmemTier.MAX_SUPPORTED_HEXAGON_ARCH } ?: 0
        val belowFloor = validRaw in 1 until VmemTier.MIN_SUPPORTED_HEXAGON_ARCH
        val upwardClamped = cap.selectedSkel > 0 && validRaw > 0 && cap.selectedSkel > validRaw
        val validSkel = if (
            !belowFloor &&
            !upwardClamped &&
            cap.selectedSkel in VmemTier.MIN_SUPPORTED_HEXAGON_ARCH..VmemTier.MAX_SUPPORTED_HEXAGON_ARCH
        ) {
            cap.selectedSkel
        } else {
            0
        }
        val effectiveStatus = when {
            belowFloor && cap.status == CapabilityStatus.READY -> BackendDisplayStatus.UNSUPPORTED
            upwardClamped && cap.status == CapabilityStatus.READY -> BackendDisplayStatus.FAILED
            else -> BackendDisplayStatus.from(cap.status)
        }
        return HexagonSummary(
            status = effectiveStatus,
            rawArch = validRaw,
            selectedSkel = validSkel,
            downwardCompatSkel = validRaw > validSkel && validSkel >= VmemTier.MIN_SUPPORTED_HEXAGON_ARCH,
            smokeOps = sanitizeOpList(cap.smokeOps),
            failedOps = sanitizeOpList(cap.failedOps),
            reasonCode = sanitizeToken(cap.reasonCode),
        )
    }

    private fun buildVulkanSummary(
        probed: Boolean,
        profile: DeviceCapabilityProfile?,
    ): VulkanSummary {
        val cap = profile?.backends?.get(ProbeBackend.VULKAN)
        if (cap == null) {
            val status = if (!probed) BackendDisplayStatus.PENDING else BackendDisplayStatus.UNKNOWN
            return VulkanSummary(
                status = status,
                smokeOps = emptyList(),
                failedOps = emptyList(),
                reasonCode = "",
            )
        }
        return VulkanSummary(
            status = BackendDisplayStatus.from(cap.status),
            smokeOps = sanitizeOpList(cap.smokeOps),
            failedOps = sanitizeOpList(cap.failedOps),
            reasonCode = sanitizeToken(cap.reasonCode),
        )
    }

    private fun resolveOverallBadge(
        probed: Boolean,
        runtime: RuntimeCapabilities?,
        hex: HexagonSummary,
        vk: VulkanSummary,
        hasQuarantine: Boolean,
        reprobeState: ReprobeState,
    ): Pair<CardTone, Int> = when {
        reprobeState is ReprobeState.Probing || !probed ->
            CardTone.PROBING to R.string.capability_badge_checking
        hasQuarantine ->
            CardTone.ERROR to R.string.capability_badge_quarantined
        reprobeState is ReprobeState.Failed ->
            CardTone.ERROR to R.string.capability_badge_attention
        reprobeState is ReprobeState.ConservativeFallback ->
            CardTone.WARNING to R.string.capability_badge_fallback
        reprobeState is ReprobeState.Succeeded && reprobeState.restartRequired ->
            CardTone.LIMITED to R.string.capability_badge_restart_required
        hex.status == BackendDisplayStatus.READY || vk.status == BackendDisplayStatus.READY -> {
            if (runtime?.temporaryFallback == true) {
                CardTone.WARNING to R.string.capability_badge_fallback
            } else {
                CardTone.READY to R.string.capability_badge_ready
            }
        }
        hex.status == BackendDisplayStatus.FAILED || vk.status == BackendDisplayStatus.FAILED ->
            CardTone.ERROR to R.string.capability_badge_attention
        hex.status == BackendDisplayStatus.PENDING || vk.status == BackendDisplayStatus.PENDING ->
            CardTone.PROBING to R.string.capability_badge_checking
        else ->
            CardTone.LIMITED to R.string.capability_badge_cpu_only
    }

    /**
     * Stateful, coroutine-safe controller for manual capability re-probing.
     *
     * Guarantees:
     * - Serializes manual triggers: rejects concurrent taps while probing and
     *   enforces a configurable cooldown ([debounceMs]) after completion.
     * - Never publishes a stale cached profile when re-probing fails or is cancelled.
     * - Rethrows [CancellationException] while restoring clean idle state in `finally`.
     */
    class ReprobeController(
        private val debounceMs: Long = DEFAULT_REPROBE_DEBOUNCE_MS,
        private val clockMs: () -> Long = { System.nanoTime() / 1_000_000L },
    ) {
        @Volatile
        var state: ReprobeState = ReprobeState.Idle
            private set

        @Volatile
        var latestProfile: DeviceCapabilityProfile? = null
            private set

        private var inFlight: Boolean = false
        private var lastCompletedAtMs: Long = Long.MIN_VALUE

        fun tryBegin(): ReprobeTriggerStatus {
            val now = clockMs()
            synchronized(this) {
                if (inFlight) return ReprobeTriggerStatus.IGNORED_IN_PROGRESS
                if (lastCompletedAtMs != Long.MIN_VALUE && debounceMs > 0L) {
                    val elapsed = now - lastCompletedAtMs
                    if (elapsed in 0L until debounceMs) {
                        return ReprobeTriggerStatus.IGNORED_DEBOUNCED
                    }
                }
                inFlight = true
                state = ReprobeState.Probing
                return ReprobeTriggerStatus.STARTED
            }
        }

        /**
         * Runs the full manual re-probe workflow:
         * Clears the persistent probe cache and runs [runProbe] with [allowedMask].
         * Calls [onBackendRevalidated] only for a permitted backend that passed its probe,
         * then updates [latestProfile] and [state].
         *
         * Returns the resulting [ReprobeState], or `null` if the trigger was
         * ignored due to an in-flight probe or debounce cooldown.
         */
        suspend fun runManualReprobe(
            allowedMask: Int,
            baseRuntimeProvider: () -> RuntimeCapabilities?,
            clearPersistentCache: suspend () -> Unit,
            onBackendRevalidated: (ProbeBackend) -> Unit,
            runProbe: suspend (allowedMask: Int) -> DeviceCapabilityProfile,
            onStateUpdated: (ReprobeState, DeviceCapabilityProfile?) -> Unit = { _, _ -> },
            preferenceProvider: () -> InferenceBackendPreference = { InferenceBackendPreference.AUTO },
        ): ReprobeState? {
            if (tryBegin() != ReprobeTriggerStatus.STARTED) return null
            onStateUpdated(ReprobeState.Probing, latestProfile)

            var settledState: ReprobeState? = null
            var settledProfile: DeviceCapabilityProfile? = null
            try {
                // Best-effort clear of persistent cache files; failure here must not
                // abort force=true probing which bypasses and overwrites/deletes disk cache.
                runCatchingNonCancellation { clearPersistentCache() }

                val probeOutcome = runCatchingNonCancellation { runProbe(allowedMask) }
                val fresh = probeOutcome.getOrNull()
                if (fresh == null) {
                    settledState = ReprobeState.Failed
                    settledProfile = null
                } else {
                    for (backend in ProbeBackend.entries) {
                        if (CapabilityProbePolicy.enabled(allowedMask, backend) &&
                            CapabilityProbePolicy.ready(fresh, backend)
                        ) {
                            onBackendRevalidated(backend)
                        }
                    }
                    settledProfile = fresh
                    settledState = classifyReprobeResult(
                        baseRuntime = baseRuntimeProvider(),
                        freshProfile = fresh,
                        allowedMask = allowedMask,
                        preference = preferenceProvider(),
                    )
                }
                synchronized(this) {
                    latestProfile = settledProfile
                    state = settledState
                    lastCompletedAtMs = clockMs()
                    inFlight = false
                }
                onStateUpdated(settledState, settledProfile)
                return settledState
            } catch (e: CancellationException) {
                synchronized(this) {
                    if (inFlight) {
                        inFlight = false
                        if (state is ReprobeState.Probing) {
                            state = ReprobeState.Idle
                        }
                    }
                }
                throw e
            } finally {
                synchronized(this) {
                    if (inFlight) {
                        inFlight = false
                        if (state is ReprobeState.Probing) {
                            state = ReprobeState.Failed
                            lastCompletedAtMs = clockMs()
                        }
                    }
                }
            }
        }
    }
}
