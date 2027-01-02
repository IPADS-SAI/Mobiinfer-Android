package com.mobiinfer.demo

import androidx.annotation.StringRes
import java.util.Locale

/**
 * User-selected inference backend preference persisted in [ModelPrefsStore].
 *
 * Developer override (`debug.mobiinfer.force_backend`) always takes precedence
 * over this preference when explicitly set.
 */
enum class InferenceBackendPreference(val prefValue: String) {
    AUTO("auto"),
    NPU("npu"),
    VULKAN("vulkan");

    companion object {
        fun fromPrefValue(raw: String?): InferenceBackendPreference =
            when (raw?.trim()?.lowercase(Locale.US)) {
                NPU.prefValue, "htp", "hexagon" -> NPU
                VULKAN.prefValue, "gpu" -> VULKAN
                else -> AUTO
            }
    }
}

/**
 * Pure-Kotlin policy for:
 * 1. Distinguishing verified adapted NPU SoCs (`HexagonArch.SOC_SPECS` with `arch != null`)
 *    from unverified NPU hardware (e.g. `SM8735` where isolated HTP probe detects
 *    `HTP0 >= v73` but the SoC is not in the verified allowlist).
 * 2. Resolving the effective runtime backend for `AUTO / NPU / VULKAN` preferences
 *    (with `debug.mobiinfer.force_backend` taking precedence when non-blank).
 * 3. Selecting the Home welcome chipset banner status without falsely showing
 *    "✓ NPU supported" on unverified SoCs.
 */
internal object InferenceBackendPolicy {

    data class ChipsetBannerDecision(
        @param:StringRes val statusRes: Int,
        val standardTone: Boolean,
    )

    fun normalizeForceBackendProp(raw: String?): String =
        raw.orEmpty().trim().lowercase(Locale.US)

    fun isHtpPermanentlyUnsupported(
        profile: DeviceCapabilityProfile?,
        socModel: String = profile?.socModel.orEmpty(),
        mediaTek: Boolean = CapabilityProbePolicy.isMediaTekSoc(socModel),
    ): Boolean {
        val effectiveSoc = socModel.ifBlank { profile?.socModel.orEmpty() }
        return mediaTek ||
            CapabilityProbePolicy.isMediaTekSoc(effectiveSoc) ||
            HexagonArch.knownUnsupportedSocArch(effectiveSoc) != null ||
            CapabilityProbePolicy.unsupportedHtp(profile)
    }

    /**
     * True when isolated probing detected ready Hexagon HTP hardware (`>= v73`)
     * on an unlisted SoC that is not in [HexagonArch]'s verified allowlist and
     * not permanently unsupported (e.g. `SM8735` / Snapdragon 8s Gen 4).
     */
    fun hasUnverifiedNpuHardware(
        profile: DeviceCapabilityProfile?,
        socModel: String = profile?.socModel.orEmpty(),
    ): Boolean {
        val effectiveSoc = socModel.ifBlank { profile?.socModel.orEmpty() }.trim()
        if (effectiveSoc.isEmpty()) return false
        if (HexagonArch.isVerifiedNpuSoc(effectiveSoc)) return false
        if (isHtpPermanentlyUnsupported(profile, effectiveSoc)) return false
        return CapabilityProbePolicy.ready(profile, ProbeBackend.HEXAGON)
    }

    /**
     * True when the user can manually select `NPU` in Settings.
     * Allowed whenever HTP hardware is available and not permanently unsupported,
     * including unverified NPU hardware such as `SM8735`.
     */
    fun canSelectNpu(
        profile: DeviceCapabilityProfile?,
        socModel: String = profile?.socModel.orEmpty(),
        mediaTek: Boolean = CapabilityProbePolicy.isMediaTekSoc(socModel),
        activeBackend: RuntimeBackend? = null,
    ): Boolean {
        if (isHtpPermanentlyUnsupported(profile, socModel, mediaTek)) return false
        return activeBackend?.isHexagonNpu == true ||
            CapabilityProbePolicy.ready(profile, ProbeBackend.HEXAGON)
    }

    /**
     * True when the user can manually select `Vulkan` in Settings.
     */
    fun canSelectVulkan(
        profile: DeviceCapabilityProfile?,
        activeBackend: RuntimeBackend? = null,
    ): Boolean =
        activeBackend == RuntimeBackend.GPU_VULKAN ||
            CapabilityProbePolicy.ready(profile, ProbeBackend.VULKAN)

    /**
     * Resolves the effective runtime backend from the persisted [preference],
     * probed capability [profile], [socModel], and optional developer override
     * [forceBackendProp] (`debug.mobiinfer.force_backend`).
     */
    fun resolveEffectiveBackend(
        preference: InferenceBackendPreference,
        profile: DeviceCapabilityProfile?,
        socModel: String = profile?.socModel.orEmpty(),
        forceBackendProp: String = "",
    ): RuntimeBackend {
        val effectiveSoc = socModel.ifBlank { profile?.socModel.orEmpty() }
        val htpUnsupported = isHtpPermanentlyUnsupported(profile, effectiveSoc)
        val htpReady = !htpUnsupported && CapabilityProbePolicy.ready(profile, ProbeBackend.HEXAGON)
        val vulkanReady = CapabilityProbePolicy.ready(profile, ProbeBackend.VULKAN)
        val force = normalizeForceBackendProp(forceBackendProp)

        when (force) {
            "cpu" -> return RuntimeBackend.CPU
            "vulkan", "gpu" -> return if (vulkanReady) RuntimeBackend.GPU_VULKAN else RuntimeBackend.CPU
            "npu", "htp" -> return when {
                htpReady -> RuntimeBackend.NPU_HEXAGON
                vulkanReady -> RuntimeBackend.GPU_VULKAN
                else -> RuntimeBackend.CPU
            }
        }

        return when (preference) {
            InferenceBackendPreference.AUTO -> when {
                htpReady && (effectiveSoc.isBlank() || HexagonArch.isVerifiedNpuSoc(effectiveSoc)) ->
                    RuntimeBackend.NPU_HEXAGON
                vulkanReady -> RuntimeBackend.GPU_VULKAN
                else -> RuntimeBackend.CPU
            }
            InferenceBackendPreference.NPU -> when {
                htpReady -> RuntimeBackend.NPU_HEXAGON
                vulkanReady -> RuntimeBackend.GPU_VULKAN
                else -> RuntimeBackend.CPU
            }
            InferenceBackendPreference.VULKAN ->
                if (vulkanReady) RuntimeBackend.GPU_VULKAN else RuntimeBackend.CPU
        }
    }

    /**
     * Token written to `<cache_dir>/inference_backend.pref` for native
     * `resolve_runtime_backend()` when `debug.mobiinfer.force_backend` is unset:
     * - `""` (delete file): default auto path (verified NPU SoC or unknown empty SoC -> HTP0 -> Vulkan -> CPU)
     * - `"vulkan"`: user selected Vulkan OR `AUTO` on an unverified non-empty SoC (defaults to Vulkan,
     *   falling back to CPU rather than forcing unverified NPU)
     * - `"npu"`: user explicitly selected NPU (allows manual NPU opt-in on unverified SoCs)
     */
    fun resolveNativeBackendPrefToken(
        preference: InferenceBackendPreference,
        socModel: String,
    ): String = when (preference) {
        InferenceBackendPreference.VULKAN -> "vulkan"
        InferenceBackendPreference.NPU -> "npu"
        InferenceBackendPreference.AUTO ->
            if (socModel.isBlank() || HexagonArch.isVerifiedNpuSoc(socModel)) "" else "vulkan"
    }

    /**
     * Selects the localized status string and tone for the Home chipset banner.
     *
     * Invariant: Never returns [R.string.home_chipset_htp] ("✓ NPU supported")
     * when [unverifiedNpuHardware] is true.
     */
    fun resolveChipsetBanner(
        probing: Boolean,
        htpProbeCrashed: Boolean,
        htpRejected: Boolean,
        activeBackend: RuntimeBackend,
        preference: InferenceBackendPreference,
        unverifiedNpuHardware: Boolean,
        willRetryHtpOnRestart: Boolean,
    ): ChipsetBannerDecision = when {
        probing -> ChipsetBannerDecision(
            statusRes = R.string.home_chipset_checking,
            standardTone = false,
        )
        htpProbeCrashed -> ChipsetBannerDecision(
            statusRes = R.string.htp_probe_crashed_fallback,
            standardTone = true,
        )
        htpRejected -> ChipsetBannerDecision(
            statusRes = R.string.home_chipset_htp_rejected,
            standardTone = true,
        )
        unverifiedNpuHardware && activeBackend.isHexagonNpu -> ChipsetBannerDecision(
            statusRes = R.string.home_chipset_unverified_npu_manual,
            standardTone = true,
        )
        unverifiedNpuHardware && activeBackend == RuntimeBackend.GPU_VULKAN &&
            preference == InferenceBackendPreference.AUTO -> ChipsetBannerDecision(
            statusRes = R.string.home_chipset_unverified_npu_vulkan,
            standardTone = true,
        )
        preference == InferenceBackendPreference.VULKAN &&
            activeBackend == RuntimeBackend.GPU_VULKAN -> ChipsetBannerDecision(
            statusRes = R.string.home_chipset_vulkan_manual,
            standardTone = true,
        )
        willRetryHtpOnRestart -> ChipsetBannerDecision(
            statusRes = R.string.home_chipset_temporary_fallback,
            standardTone = true,
        )
        !activeBackend.isHexagonNpu -> ChipsetBannerDecision(
            statusRes = R.string.home_chipset_standard,
            standardTone = true,
        )
        else -> ChipsetBannerDecision(
            statusRes = R.string.home_chipset_htp,
            standardTone = false,
        )
    }
}
