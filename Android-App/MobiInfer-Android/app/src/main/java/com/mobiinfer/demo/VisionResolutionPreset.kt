package com.mobiinfer.demo

import android.content.Context

/**
 * User-selectable Vision Resolution / token budget presets for dynamic-resolution
 * multimodal encoders (e.g. Qwen4 / Qwen3.5 / Qwen3-VL / Sage-A1.5).
 *
 * Kept Android-free in its core resolution logic so JVM unit tests can verify
 * default preservation, preset clamping, and low-VMEM ceiling enforcement directly.
 */
enum class VisionResolutionPreset(val maxTokens: Int) {
    FAST(256),
    BALANCED(512),
    HIGH_RES(1024);

    companion object {
        val DEFAULT: VisionResolutionPreset = HIGH_RES
        const val DEFAULT_MAX_TOKENS: Int = 1024
        const val DEFAULT_MIN_TOKENS: Int = 64
        const val TIGHT_VMEM_MAX_TOKENS: Int = 1024
        const val HYPEROS_DEFAULT_MAX_TOKENS: Int = 256
        const val HYPEROS_DEFAULT_IMAGE_MAX_SLICE: Int = 2
        const val HYPEROS_DMABUF_CAP_ENV: String = "MOBI_HYPEROS_DMABUF_CAP"

        fun defaultPreset(hyperOsDmaBufCapped: Boolean): VisionResolutionPreset =
            if (hyperOsDmaBufCapped) FAST else DEFAULT

        fun defaultImageMaxSliceNums(
            hyperOsDmaBufCapped: Boolean,
            standardDefault: Int = ModelPrefsStore.DEFAULT_IMAGE_SLICE,
        ): Int = if (hyperOsDmaBufCapped) HYPEROS_DEFAULT_IMAGE_MAX_SLICE else standardDefault

        fun fromMaxTokens(raw: Int): VisionResolutionPreset = fromMaxTokens(raw, DEFAULT)

        fun fromMaxTokens(raw: Int, fallback: VisionResolutionPreset): VisionResolutionPreset = when (raw) {
            FAST.maxTokens -> FAST
            BALANCED.maxTokens -> BALANCED
            HIGH_RES.maxTokens -> HIGH_RES
            else -> fallback
        }

        /**
         * Resolves the active resolution preset, tightening unset or malformed
         * preferences to [FAST] (`256`) on HyperOS DMA-BUF-capped devices while
         * honoring any explicit user selection and keeping non-HyperOS defaults
         * untouched.
         */
        fun resolveEffectivePreset(
            hasStoredValue: Boolean,
            storedMaxTokens: Int?,
            hyperOsDmaBufCapped: Boolean,
        ): VisionResolutionPreset {
            val fallback = defaultPreset(hyperOsDmaBufCapped)
            if (!hasStoredValue || storedMaxTokens == null) {
                return fallback
            }
            return fromMaxTokens(storedMaxTokens, fallback)
        }

        /**
         * Resolves the active multi-tile slice ceiling, tightening unset or
         * malformed preferences to [HYPEROS_DEFAULT_IMAGE_MAX_SLICE] (`2`) on
         * HyperOS DMA-BUF-capped devices while preserving explicit user choices
         * and non-HyperOS defaults.
         */
        fun resolveEffectiveImageMaxSliceNums(
            hasStoredValue: Boolean,
            storedSliceNums: Int?,
            hyperOsDmaBufCapped: Boolean,
            minSlice: Int = ModelPrefsStore.MIN_IMAGE_SLICE,
            maxSlice: Int = ModelPrefsStore.MAX_IMAGE_SLICE,
            standardDefault: Int = ModelPrefsStore.DEFAULT_IMAGE_SLICE,
        ): Int {
            val raw = if (!hasStoredValue || storedSliceNums == null) {
                defaultImageMaxSliceNums(hyperOsDmaBufCapped, standardDefault)
            } else {
                storedSliceNums
            }
            return raw.coerceIn(minSlice, maxSlice)
        }

        /**
         * Resolves whether chat vision encoding defaults to Hexagon `HTP0`.
         * Disabled by default on low-VMEM (v73/v75) and HyperOS DMA-BUF-capped
         * devices unless an explicit override is supplied.
         */
        fun resolveDefaultVisionHtpEnabled(
            isHexagonBackend: Boolean,
            lowVmem: Boolean,
            hyperOsDmaBufCapped: Boolean,
            explicitOverride: Boolean? = null,
        ): Boolean {
            if (!isHexagonBackend) return false
            if (explicitOverride != null) return explicitOverride
            return !lowVmem && !hyperOsDmaBufCapped
        }

        /**
         * Resolves the `(minTokens, maxTokens)` pair passed to
         * `LlamaEngine.setImageTokenLimitsNative(min, max)` for [model].
         *
         * Invariants:
         * - At [DEFAULT] ([HIGH_RES], 1024), preserves each model's built-in
         *   `imageMinTokens` / `imageMaxTokens` untouched so zero existing accuracy
         *   or grounding behavior regresses.
         * - At [BALANCED] (512) or [FAST] (256), caps `maxTokens` to the preset and
         *   keeps `minTokens <= maxTokens` (defaulting `minTokens` to `64` so small
         *   images stay compact instead of upscaling).
         * - Always enforces [TIGHT_VMEM_MAX_TOKENS] as a ceiling when [lowVmem] is true
         *   without raising lower presets (e.g. 256/512 stay 256/512).
         */
        fun resolveTokenLimits(
            model: ModelInfo,
            preset: VisionResolutionPreset,
            lowVmem: Boolean = false,
        ): Pair<Int, Int> {
            val vmemCap = if (lowVmem) TIGHT_VMEM_MAX_TOKENS else Int.MAX_VALUE
            if (preset == DEFAULT) {
                if (model.imageMaxTokens <= 0) {
                    return if (lowVmem) {
                        val effMin = if (model.imageMinTokens > 0) {
                            minOf(model.imageMinTokens, vmemCap)
                        } else {
                            -1
                        }
                        effMin to vmemCap
                    } else {
                        model.imageMinTokens to model.imageMaxTokens
                    }
                }
                val effMax = minOf(model.imageMaxTokens, vmemCap)
                val effMin = if (model.imageMinTokens > 0) {
                    minOf(model.imageMinTokens, effMax)
                } else {
                    -1
                }
                return effMin to effMax
            }

            val effMax = minOf(preset.maxTokens, vmemCap)
            val effMin = if (model.imageMinTokens > 0) {
                minOf(model.imageMinTokens, DEFAULT_MIN_TOKENS, effMax)
            } else {
                minOf(DEFAULT_MIN_TOKENS, effMax)
            }
            return effMin to effMax
        }

        fun formatValueLabel(
            preset: VisionResolutionPreset,
            fastLabel: String,
            balancedLabel: String,
            highResLabel: String,
        ): String {
            val tier = when (preset) {
                FAST -> fastLabel
                BALANCED -> balancedLabel
                HIGH_RES -> highResLabel
            }
            return "${preset.maxTokens} tok · $tier"
        }

        fun formatValueLabel(context: Context, preset: VisionResolutionPreset): String =
            formatValueLabel(
                preset = preset,
                fastLabel = context.getString(R.string.vision_res_tier_fast),
                balancedLabel = context.getString(R.string.vision_res_tier_balanced),
                highResLabel = context.getString(R.string.vision_res_tier_high),
            )

        fun hintResId(preset: VisionResolutionPreset): Int = when (preset) {
            FAST -> R.string.vision_res_hint_fast
            BALANCED -> R.string.vision_res_hint_balanced
            HIGH_RES -> R.string.vision_res_hint_high
        }
    }
}
