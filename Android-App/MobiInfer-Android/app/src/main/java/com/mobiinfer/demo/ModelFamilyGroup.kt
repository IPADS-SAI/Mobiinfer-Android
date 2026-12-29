package com.mobiinfer.demo

import android.content.Context

/**
 * Groups catalog [ModelInfo] entries that share a base model architecture into
 * a single family card with selectable quantization tier chips.
 *
 * Pure grouping and active-tier selection helpers have zero Android runtime
 * dependencies so they can be verified directly in JVM unit tests.
 */
data class ModelFamilyGroup(
    /** Stable grouping key (e.g. `"qwen4-35b-a3b"`, or `"retired:<id>"` for retired models). */
    val familyId: String,
    /** Card header title (clean family name when multi-tier, or `model.displayName` when single-tier). */
    val title: String,
    /** Compact accelerator pill (`"NPU"`, `"GPU"`, `"CPU"`) for multi-tier cards, or null for single-tier cards. */
    val backendBadge: String?,
    /** Ordered quantization tiers belonging to this family card (always non-empty). */
    val tiers: List<ModelInfo>,
) {
    val isMultiTier: Boolean
        get() = tiers.size > 1

    companion object {
        fun familyIdFor(model: ModelInfo): String = when {
            model.isLocal -> model.id
            model.retired && model.weights.tier == null -> "retired:${model.id}"
            else -> model.family.id
        }

        fun tierLabelKeyFor(model: ModelInfo): ModelTierLabelKey? = model.weights.tier

        /**
         * String resource name for the tier chip label of [model], or null for
         * models that do not belong to a registered multi-tier family.
         */
        fun tierLabelResNameFor(model: ModelInfo): String? =
            tierLabelKeyFor(model)?.resName

        /**
         * Groups [models] in first-appearance order into [ModelFamilyGroup] cards.
         *
         * When a family contains multiple tiers (e.g. 5 Qwen4 tiers on NPU, plus
         * any locally installed legacy tiers), the card gets the clean family
         * title plus a compact accelerator badge (`NPU` / `GPU` / `CPU`). When
         * only a single tier is present, the card keeps `tier.displayName` with
         * `backendBadge = null` and no chip bar.
         */
        fun group(models: List<ModelInfo>): List<ModelFamilyGroup> =
            models.groupBy(::familyIdFor).map { (familyId, tiers) ->
                val first = tiers.first()
                val multi = tiers.size > 1
                ModelFamilyGroup(
                    familyId = familyId,
                    title = if (multi && first.weights.tier != null) first.family.title else first.displayName,
                    backendBadge = if (multi) first.backendBadge else null,
                    tiers = tiers,
                )
            }

        /**
         * Picks the active tier to display on a family card.
         *
         * Priority:
         * 1. [pinnedTierId] (explicit user chip tap / active download focus), if still in [group]
         * 2. [selectedModelId], if in [group]
         * 3. First tier in `DOWNLOADING` state
         * 4. First tier currently `running` (loaded in engine)
         * 5. First tier in `READY` or `UPDATE_AVAILABLE` state
         * 6. First (default recommended) tier in [group]
         */
        fun resolveActiveTier(
            group: ModelFamilyGroup,
            pinnedTierId: String?,
            selectedModelId: String,
            states: Map<String, ModelRowUi>,
        ): ModelInfo {
            val tiers = group.tiers
            if (tiers.size == 1) return tiers.first()
            if (!pinnedTierId.isNullOrEmpty()) {
                tiers.firstOrNull { it.id == pinnedTierId }?.let { return it }
            }
            if (selectedModelId.isNotEmpty()) {
                tiers.firstOrNull { it.id == selectedModelId }?.let { return it }
            }
            tiers.firstOrNull { states[it.id]?.state == ModelRowState.DOWNLOADING }?.let { return it }
            tiers.firstOrNull { states[it.id]?.running == true }?.let { return it }
            tiers.firstOrNull {
                val st = states[it.id]?.state
                st == ModelRowState.READY || st == ModelRowState.UPDATE_AVAILABLE
            }?.let { return it }
            return tiers.first()
        }

        /**
         * Appends a compact status glyph to [baseLabel] so users can tell at a
         * glance which quantization tiers are already downloaded or updating.
         */
        fun formatChipLabel(baseLabel: String, state: ModelRowState): String = when (state) {
            ModelRowState.READY -> "$baseLabel ✓"
            ModelRowState.UPDATE_AVAILABLE -> "$baseLabel ↑"
            ModelRowState.DOWNLOADING -> "$baseLabel ↓"
            ModelRowState.PAUSED -> "$baseLabel ⏸"
            ModelRowState.NOT_DOWNLOADED -> baseLabel
        }

        /** Resolves the localized tier chip label for [model] via compile-time [ModelTextCatalog]. */
        fun resolveTierLabel(context: Context, model: ModelInfo): String {
            val key = tierLabelKeyFor(model)
            if (key != null) {
                return ModelTextCatalog.resolveTierLabel(context, key)
            }
            return model.quant.ifEmpty { model.displayName }
        }

        /**
         * Formats a human-friendly localized model name (e.g. `"Qwen4-35B-A3B (IQ3 推荐)"`)
         * for status toasts when a model belongs to a multi-tier family.
         */
        fun localizedDisplayName(context: Context, model: ModelInfo): String {
            if (model.isLocal) {
                return model.displayName.replaceLastLocalLabel(context.getString(R.string.local_import_label))
            }
            if (model.weights.tier == null) return model.displayName
            val tierLabel = resolveTierLabel(context, model)
            return "${model.family.title} ($tierLabel)"
        }

        private fun String.replaceLastLocalLabel(label: String): String {
            val index = lastIndexOf("Local")
            return if (index < 0) this else replaceRange(index, index + "Local".length, label)
        }
    }
}
