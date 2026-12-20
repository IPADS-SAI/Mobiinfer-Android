package com.mobiinfer.demo

/**
 * Visual state of the inline per-model `无限制` / `Uncensored` pill on a model card.
 */
enum class UncensoredPillVisualState {
    HIDDEN,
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
     * Visible ONLY on installed (`READY` or `UPDATE_AVAILABLE`), non-retired,
     * non-image, non-TTS Hexagon NPU MoE models with a configured
     * [ResidualAdapterManager.AdapterSpec].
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
        if (rowState != ModelRowState.READY && rowState != ModelRowState.UPDATE_AVAILABLE) {
            return UncensoredPillVisualState.HIDDEN
        }
        if (!ResidualAdapterManager.isApplicableModel(model, backend)) {
            return UncensoredPillVisualState.HIDDEN
        }
        val spec = ResidualAdapterManager.adapterForModelId(model.id)
            ?: return UncensoredPillVisualState.HIDDEN
        val familyUi = familyStates[spec.key] ?: ResidualAdapterFamilyUi()
        return when {
            familyUi.busy -> UncensoredPillVisualState.LOADING
            familyUi.enabled -> UncensoredPillVisualState.ON
            else -> UncensoredPillVisualState.OFF
        }
    }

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
