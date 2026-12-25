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
        private data class FamilyMeta(
            val familyId: String,
            val familyTitle: String,
            val tierLabelKey: ModelTierLabelKey,
        )

        private val FAMILY_META_BY_MODEL_ID: Map<String, FamilyMeta> = mapOf(
            // Qwen4-35B-A3B Pure-NPU zero-K-quant lineup (5 tiers)
            "qwen4-35b-a3b-iq2-nl-g16" to FamilyMeta(
                familyId = "qwen4-35b-a3b",
                familyTitle = "Qwen4-35B-A3B",
                tierLabelKey = ModelTierLabelKey.IQ2_PURE_NPU,
            ),
            "qwen4-35b-a3b-mix23" to FamilyMeta(
                familyId = "qwen4-35b-a3b",
                familyTitle = "Qwen4-35B-A3B",
                tierLabelKey = ModelTierLabelKey.MIX23_PURE_NPU,
            ),
            "qwen4-35b-a3b-iq3-nl-g16" to FamilyMeta(
                familyId = "qwen4-35b-a3b",
                familyTitle = "Qwen4-35B-A3B",
                tierLabelKey = ModelTierLabelKey.IQ3_PURE_NPU,
            ),
            "qwen4-35b-a3b-iq4-nl" to FamilyMeta(
                familyId = "qwen4-35b-a3b",
                familyTitle = "Qwen4-35B-A3B",
                tierLabelKey = ModelTierLabelKey.IQ4_PURE_NPU,
            ),
            "qwen4-35b-a3b-iq5-nl-g16" to FamilyMeta(
                familyId = "qwen4-35b-a3b",
                familyTitle = "Qwen4-35B-A3B",
                tierLabelKey = ModelTierLabelKey.IQ5_PURE_NPU,
            ),
            // Qwen3.5-35B-A3B (3 tiers)
            "qwen35-35b-a3b-q2k" to FamilyMeta(
                familyId = "qwen35-35b-a3b",
                familyTitle = "Qwen3.5-35B-A3B",
                tierLabelKey = ModelTierLabelKey.Q2K_FAST,
            ),
            "qwen35-35b-a3b-q3km" to FamilyMeta(
                familyId = "qwen35-35b-a3b",
                familyTitle = "Qwen3.5-35B-A3B",
                tierLabelKey = ModelTierLabelKey.Q3KM_BALANCED,
            ),
            "qwen35-35b-a3b" to FamilyMeta(
                familyId = "qwen35-35b-a3b",
                familyTitle = "Qwen3.5-35B-A3B",
                tierLabelKey = ModelTierLabelKey.Q4KM_HIGH,
            ),
            // MiniCPM5-15B-A2.5B (2 tiers)
            "minicpm5-15b-a2.5b-q3k-compact" to FamilyMeta(
                familyId = "minicpm5-15b-a2.5b",
                familyTitle = "MiniCPM5-15B-A2.5B",
                tierLabelKey = ModelTierLabelKey.Q3K_FAST,
            ),
            "minicpm5-15b-a2.5b-q40" to FamilyMeta(
                familyId = "minicpm5-15b-a2.5b",
                familyTitle = "MiniCPM5-15B-A2.5B",
                tierLabelKey = ModelTierLabelKey.Q40_HIGH,
            ),
            // MiniCPM-V 4.7 35B-A3B (2 tiers)
            "q2k-full" to FamilyMeta(
                familyId = "minicpm-v-4.7",
                familyTitle = "MiniCPM-V-4.7 35B-A3B",
                tierLabelKey = ModelTierLabelKey.Q2K_FAST,
            ),
            "minicpm-v-4_7" to FamilyMeta(
                familyId = "minicpm-v-4.7",
                familyTitle = "MiniCPM-V-4.7 35B-A3B",
                tierLabelKey = ModelTierLabelKey.Q3_HIGH,
            ),
        )

        /**
         * Stable family key for [model]. Retired entries always receive a
         * dedicated `"retired:<id>"` key so they never merge into active family
         * chips.
         */
        fun familyIdFor(model: ModelInfo): String {
            if (model.retired) return "retired:${model.id}"
            return FAMILY_META_BY_MODEL_ID[model.id]?.familyId ?: model.id
        }

        /**
         * Strongly-typed tier chip label key for [model], or null for models
         * that do not belong to a registered multi-tier family.
         */
        fun tierLabelKeyFor(model: ModelInfo): ModelTierLabelKey? {
            if (model.retired) return null
            return FAMILY_META_BY_MODEL_ID[model.id]?.tierLabelKey
        }

        /**
         * String resource name for the tier chip label of [model], or null for
         * models that do not belong to a registered multi-tier family.
         */
        fun tierLabelResNameFor(model: ModelInfo): String? =
            tierLabelKeyFor(model)?.resName

        /**
         * Groups [models] in first-appearance order into [ModelFamilyGroup] cards.
         *
         * When a family contains multiple tiers (e.g. 4 Qwen4 tiers on NPU), the
         * card gets the clean family title plus a compact accelerator badge
         * (`NPU` / `GPU` / `CPU`). When only a single tier is present (single-tier
         * models, retired entries, image models, or non-Snapdragon backends where
         * only one standard GGUF tier exists), the card keeps `tier.displayName`
         * with `backendBadge = null` and no chip bar.
         */
        fun group(models: List<ModelInfo>): List<ModelFamilyGroup> {
            if (models.isEmpty()) return emptyList()
            val buckets = LinkedHashMap<String, MutableList<ModelInfo>>()
            for (model in models) {
                val key = familyIdFor(model)
                buckets.getOrPut(key) { ArrayList() }.add(model)
            }
            return buckets.map { (familyId, tiers) ->
                if (tiers.size > 1) {
                    val first = tiers.first()
                    val title = FAMILY_META_BY_MODEL_ID[first.id]?.familyTitle ?: first.displayName
                    ModelFamilyGroup(
                        familyId = familyId,
                        title = title,
                        backendBadge = extractBackendBadge(first.displayName),
                        tiers = tiers,
                    )
                } else {
                    val only = tiers.first()
                    ModelFamilyGroup(
                        familyId = familyId,
                        title = only.displayName,
                        backendBadge = null,
                        tiers = tiers,
                    )
                }
            }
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
            val meta = FAMILY_META_BY_MODEL_ID[model.id]
            if (meta != null && !model.retired) {
                return ModelTextCatalog.resolveTierLabel(context, meta.tierLabelKey)
            }
            return model.quant.ifEmpty { model.displayName }
        }

        /**
         * Formats a human-friendly localized model name (e.g. `"Qwen4-35B-A3B (满血高智)"`)
         * for status toasts when a model belongs to a multi-tier family.
         */
        fun localizedDisplayName(context: Context, model: ModelInfo): String {
            val meta = FAMILY_META_BY_MODEL_ID[model.id]
            if (meta == null || model.retired) return model.displayName
            val tierLabel = resolveTierLabel(context, model)
            return "${meta.familyTitle} ($tierLabel)"
        }

        internal fun extractBackendBadge(displayName: String): String? = when {
            displayName.endsWith(", NPU)") || displayName.endsWith("(NPU)") -> "NPU"
            displayName.endsWith(", GPU)") || displayName.endsWith("(GPU)") -> "GPU"
            displayName.endsWith(", CPU)") || displayName.endsWith("(CPU)") -> "CPU"
            else -> null
        }
    }
}
