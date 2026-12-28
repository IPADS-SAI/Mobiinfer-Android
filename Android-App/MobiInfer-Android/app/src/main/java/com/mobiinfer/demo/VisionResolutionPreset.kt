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

        fun fromMaxTokens(raw: Int): VisionResolutionPreset = when (raw) {
            FAST.maxTokens -> FAST
            BALANCED.maxTokens -> BALANCED
            HIGH_RES.maxTokens -> HIGH_RES
            else -> DEFAULT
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
