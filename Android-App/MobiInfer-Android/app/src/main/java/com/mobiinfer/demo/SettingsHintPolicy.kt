package com.mobiinfer.demo

import androidx.annotation.StringRes

/**
 * Pure-Kotlin policy computing cross-parameter UI hint states for Settings.
 *
 * Keeps constraint rules (e.g. negative prompts only taking effect when
 * `CFG > 1.0`, LAN warning reflecting whether an API key is configured, and
 * image tool availability on non-Hexagon devices) in one unit-testable place
 * instead of scattering ad-hoc conditions across layouts and Activities.
 */
object SettingsHintPolicy {

    const val CFG_INACTIVE_EPSILON = 1e-5f
    const val LARGE_CANVAS_PIXEL_THRESHOLD = 768 * 768

    enum class NegativePromptHint {
        INACTIVE_AT_CFG_ONE,
        ACTIVE_WITH_CFG,
    }

    enum class ImageCanvasHint {
        STANDARD,
        LARGE_AREA,
    }

    enum class ImageToolHint {
        AVAILABLE_NPU,
        UNSUPPORTED_NON_NPU,
    }

    enum class LocalApiLanWarningHint {
        NO_AUTH_KEY,
        KEY_PROTECTED,
    }

    fun resolveNegativePromptHint(cfg: Float): NegativePromptHint =
        if (cfg <= 1.0f + CFG_INACTIVE_EPSILON) {
            NegativePromptHint.INACTIVE_AT_CFG_ONE
        } else {
            NegativePromptHint.ACTIVE_WITH_CFG
        }

    fun resolveImageCanvasHint(width: Int, height: Int): ImageCanvasHint {
        val pixels = width.toLong() * height.toLong()
        return if (pixels >= LARGE_CANVAS_PIXEL_THRESHOLD) {
            ImageCanvasHint.LARGE_AREA
        } else {
            ImageCanvasHint.STANDARD
        }
    }

    fun resolveImageToolHint(isHexagonNpu: Boolean): ImageToolHint =
        if (isHexagonNpu) ImageToolHint.AVAILABLE_NPU else ImageToolHint.UNSUPPORTED_NON_NPU

    fun resolveLocalApiLanWarning(
        apiKey: CharSequence?,
        hasConfiguredKey: Boolean = false,
    ): LocalApiLanWarningHint =
        if (hasConfiguredKey || !apiKey.isNullOrBlank()) LocalApiLanWarningHint.KEY_PROTECTED
        else LocalApiLanWarningHint.NO_AUTH_KEY

    @StringRes
    fun stringRes(hint: NegativePromptHint): Int = when (hint) {
        NegativePromptHint.INACTIVE_AT_CFG_ONE -> R.string.image_param_negative_helper_inactive
        NegativePromptHint.ACTIVE_WITH_CFG -> R.string.image_param_negative_helper_active
    }

    @StringRes
    fun stringRes(hint: ImageCanvasHint): Int = when (hint) {
        ImageCanvasHint.STANDARD -> R.string.image_param_size_hint
        ImageCanvasHint.LARGE_AREA -> R.string.image_param_size_hint_large
    }

    @StringRes
    fun stringRes(hint: ImageToolHint): Int = when (hint) {
        ImageToolHint.AVAILABLE_NPU -> R.string.config_image_tool_description
        ImageToolHint.UNSUPPORTED_NON_NPU -> R.string.config_image_tool_unsupported_npu
    }

    @StringRes
    fun stringRes(hint: LocalApiLanWarningHint): Int = when (hint) {
        LocalApiLanWarningHint.NO_AUTH_KEY -> R.string.local_api_lan_warning
        LocalApiLanWarningHint.KEY_PROTECTED -> R.string.local_api_lan_warning_with_key
    }
}
