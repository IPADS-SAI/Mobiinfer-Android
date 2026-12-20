package com.mobiinfer.demo

/**
 * Visual state of the inline per-model `无限制` / `Uncensored` pill on a model card.
 */
enum class UncensoredPillVisualState {
    HIDDEN,
    DISABLED_NOT_DOWNLOADED,
    OFF,
    LOADING,
    ON,
}

/**
 * Per-family UI state for the optional residual projection adapter, keyed by
 * [ResidualAdapterManager.AdapterSpec.key] (`qwen4`, `qwen35`, `minicpm5`, `minicpm-v-4_7`).
 */
data class ResidualAdapterFamilyUi(
    val enabled: Boolean = false,
    val busy: Boolean = false,
)

/**
 * Pure Kotlin visibility and state-resolution helpers for the per-card
 * `无限制` / `Uncensored` residual-adapter toggle. Extracted without Android
 * framework dependencies for direct JVM unit testing.
 */
object ModelCardUncensoredState {

    /**
     * Resolves the pill state for a model card's currently displayed [model] tier.
     *
     * Visible on non-retired, non-image, non-TTS Hexagon NPU MoE models with a
     * configured [ResidualAdapterManager.AdapterSpec]:
     * - Interactive (`OFF` / `LOADING` / `ON`) when the active tier is installed
     *   (`READY` or `UPDATE_AVAILABLE`).
     * - Muted (`DISABLED_NOT_DOWNLOADED`) when the active tier is not yet
     *   installed on disk so users can see the capability and get a hint toast.
     */
    fun resolveVisualState(
        model: ModelInfo?,
        backend: RuntimeBackend?,
        rowState: ModelRowState,
        familyStates: Map<String, ResidualAdapterFamilyUi>,
    ): UncensoredPillVisualState {
        if (model == null || model.retired || model.isImage || model.isTts) {
            return UncensoredPillVisualState.HIDDEN
        }
        if (backend?.isHexagonNpu != true) {
            return UncensoredPillVisualState.HIDDEN
        }
        if (!ResidualAdapterManager.isApplicableModel(model, backend)) {
            return UncensoredPillVisualState.HIDDEN
        }
        val spec = ResidualAdapterManager.adapterForModelId(model.id)
            ?: return UncensoredPillVisualState.HIDDEN
        if (rowState != ModelRowState.READY && rowState != ModelRowState.UPDATE_AVAILABLE) {
            return UncensoredPillVisualState.DISABLED_NOT_DOWNLOADED
        }
        val familyUi = familyStates[spec.key] ?: ResidualAdapterFamilyUi()
        return when {
            familyUi.busy -> UncensoredPillVisualState.LOADING
            familyUi.enabled -> UncensoredPillVisualState.ON
            else -> UncensoredPillVisualState.OFF
        }
    }

    /**
     * Returns true when Row 3 (`chip_group_tiers`) should be shown: either the
     * family has multiple quantization tiers to pick from, or the inline
     * `无限制` / `Uncensored` mini toggle switch is visible for this card
     * (including single-tier supported NPU models such as MiniCPM-V-4.7).
     */
    fun shouldShowTierChipGroup(
        isMultiTier: Boolean,
        pillState: UncensoredPillVisualState,
    ): Boolean = isMultiTier || pillState != UncensoredPillVisualState.HIDDEN

    /**
     * Merges freshly disk-verified per-family states from `refreshStates()` with
     * any families that currently have an in-flight download/toggle job, ensuring
     * a background refresh never clobbers an active `LOADING` pill.
     */
    fun mergeVerifiedStates(
        verifiedByFamily: Map<String, Boolean>,
        activeBusyFamilies: Set<String>,
        previousStates: Map<String, ResidualAdapterFamilyUi>,
    ): Map<String, ResidualAdapterFamilyUi> {
        val merged = LinkedHashMap<String, ResidualAdapterFamilyUi>(previousStates)
        for ((familyKey, verifiedEnabled) in verifiedByFamily) {
            if (familyKey in activeBusyFamilies) {
                val prev = previousStates[familyKey]
                merged[familyKey] = ResidualAdapterFamilyUi(
                    enabled = prev?.enabled ?: verifiedEnabled,
                    busy = true,
                )
            } else {
                merged[familyKey] = ResidualAdapterFamilyUi(
                    enabled = verifiedEnabled,
                    busy = false,
                )
            }
        }
        for (busyFamily in activeBusyFamilies) {
            val existing = merged[busyFamily] ?: ResidualAdapterFamilyUi()
            merged[busyFamily] = existing.copy(busy = true)
        }
        return merged
    }
}
