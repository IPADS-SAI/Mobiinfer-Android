package com.mobiinfer.demo

import java.text.NumberFormat
import java.util.Locale

internal enum class OmniFloatingPillMode {
    HIDDEN,
    VOICE_CALL,
    SCREEN_SHARE,
    LOCAL_API_SERVER;

    val showsMuteButton: Boolean
        get() = this == VOICE_CALL || this == SCREEN_SHARE

    val showsSessionControls: Boolean
        get() = this != HIDDEN
}

internal enum class OmniFloatingSpeechState {
    LISTENING,
    SPEAKING,
    MUTED,
    CONNECTING,
}

internal data class OmniFloatingOverlayState(
    val mode: OmniFloatingPillMode,
    val speechState: OmniFloatingSpeechState = OmniFloatingSpeechState.CONNECTING,
    val subtitlePreview: String? = null,
    val isScreenSharing: Boolean = false,
    val isMuted: Boolean = false,
    val sessionGeneration: Long,
    val localApiPort: Int = 8080,
    val isLocalApiBusy: Boolean = false,
    val localApiTokensPerSec: Float? = null,
)

internal enum class OverlayShowResult {
    SHOWN,
    HIDDEN,
    FALLBACK_TO_NOTIFICATION,
    IGNORED_STALE_SESSION,
}

internal fun shouldShowFloatingOverlay(
    isOmniFullDuplexActive: Boolean,
    isAppInBackground: Boolean,
    hasOverlayPermission: Boolean,
    isSessionEnding: Boolean,
    isLocalApiServerActive: Boolean = false,
    localApiUserExposed: Boolean = false,
): Boolean = !isSessionEnding && isAppInBackground && hasOverlayPermission &&
    (isOmniFullDuplexActive || (isLocalApiServerActive && localApiUserExposed))

internal fun resolveFloatingPillMode(
    mode: OmniFloatingPillMode,
    isOmniFullDuplexActive: Boolean,
    isAppInBackground: Boolean,
    hasOverlayPermission: Boolean,
    isSessionEnding: Boolean,
    isLocalApiServerActive: Boolean = false,
    localApiUserExposed: Boolean = false,
): OmniFloatingPillMode {
    val eligible = shouldShowFloatingOverlay(
        isOmniFullDuplexActive = isOmniFullDuplexActive &&
            (mode == OmniFloatingPillMode.VOICE_CALL || mode == OmniFloatingPillMode.SCREEN_SHARE),
        isAppInBackground = isAppInBackground,
        hasOverlayPermission = hasOverlayPermission,
        isSessionEnding = isSessionEnding,
        isLocalApiServerActive = mode == OmniFloatingPillMode.LOCAL_API_SERVER && isLocalApiServerActive,
        localApiUserExposed = localApiUserExposed,
    )
    return if (eligible) mode else OmniFloatingPillMode.HIDDEN
}

internal fun floatingOverlayShowDecision(
    state: OmniFloatingOverlayState,
    isOmniFullDuplexActive: Boolean,
    isAppInBackground: Boolean,
    hasOverlayPermission: () -> Boolean,
    isSessionEnding: Boolean,
    isLocalApiServerActive: Boolean = false,
    localApiUserExposed: Boolean = false,
): OverlayShowResult = when {
    resolveFloatingPillMode(
        state.mode, isOmniFullDuplexActive, isAppInBackground, true, isSessionEnding,
        isLocalApiServerActive, localApiUserExposed,
    ) == OmniFloatingPillMode.HIDDEN -> OverlayShowResult.HIDDEN
    !hasOverlayPermission() -> OverlayShowResult.FALLBACK_TO_NOTIFICATION
    else -> OverlayShowResult.SHOWN
}

private val localApiKeycap = Regex("""[0-9#*]\uFE0F?\u20E3""")
// Retain ASCII protocol delimiters so the subtitle formatter can remove tagged payloads.
private val localApiEmojiOrSymbol = Regex(
    """[^\p{L}\p{M}\p{N}\p{Z}\s\x20-\x7E·…]|[\u2139\u20E3\uFE00-\uFE0F\x{E0100}-\x{E01EF}]""",
)

internal fun formatLocalApiStatus(
    state: OmniFloatingOverlayState,
    idle: String,
    generating: String,
    locale: Locale,
    generatingWithRate: (String) -> String,
): String {
    val preview = formatFloatingSubtitle(
        state.subtitlePreview?.replace(localApiKeycap, "")?.replace(localApiEmojiOrSymbol, ""),
    )
    if (preview.isNotEmpty()) return preview
    if (!state.isLocalApiBusy) return idle
    val rate = state.localApiTokensPerSec ?: return generating
    if (!rate.isFinite() || rate < 0f) return generating
    val numberFormat = NumberFormat.getNumberInstance(locale).apply {
        maximumFractionDigits = 1
        isGroupingUsed = false
    }
    return generatingWithRate(numberFormat.format(rate))
}

/** Only the owner may begin a generation. Updates can never activate a session. */
internal class OmniFloatingOverlaySessionGuard {
    private var latestGeneration: Long? = null
    private var active = false

    fun begin(generation: Long): Boolean {
        val latest = latestGeneration
        if (latest != null && generation <= latest) return false
        latestGeneration = generation
        active = true
        return true
    }

    fun accepts(generation: Long): Boolean = active && latestGeneration == generation

    fun end(generation: Long): Boolean {
        if (!accepts(generation)) return false
        active = false
        return true
    }
}

private const val FLOATING_SUBTITLE_LIMIT = 42
private val floatingToolBlock = Regex(
    """<(tool_call|tool_response)\b[^>]*>.*?(?:</\1\s*>|$)""",
    setOf(RegexOption.IGNORE_CASE, RegexOption.DOT_MATCHES_ALL),
)
private val floatingProtocolTag = Regex(
    """<\|[^>]*(?:>|$)|</?tool_(?:call|response)\b[^>]*(?:>|$)""",
    RegexOption.IGNORE_CASE,
)
private val floatingToolTagPrefixes = listOf("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
private val floatingWhitespace = Regex("""[\s\p{Z}]+""")
private val floatingControl = Regex("""\p{Cc}""")
private val floatingLatencySuffix = Regex(
    """(?:^|\s*[·•|–—]\s*|\s+-\s*|\s+|\s*(?=[(\[]))[(\[]?\s*\d+(?:[.,]\d+)?\s*ms\s*[)\]]?$""",
    RegexOption.IGNORE_CASE,
)

internal fun formatFloatingSubtitle(raw: String?): String {
    val withoutTags = raw.orEmpty()
        .replace(floatingToolBlock, " ")
        .replace(floatingProtocolTag, " ")
    val tailStart = withoutTags.lastIndexOf('<')
    val tail = if (tailStart >= 0) withoutTags.substring(tailStart).trimEnd() else ""
    val visible = if (tail.length > 1 && floatingToolTagPrefixes.any { it.startsWith(tail, ignoreCase = true) }) {
        withoutTags.substring(0, tailStart)
    } else {
        withoutTags
    }
    val cleaned = visible
        .replace(floatingWhitespace, " ")
        .replace(floatingControl, "")
        .trim()
        .replace(floatingLatencySuffix, "")
        .trim()
    if (cleaned.length <= FLOATING_SUBTITLE_LIMIT) return cleaned

    return truncateSurrogateSafe(cleaned, FLOATING_SUBTITLE_LIMIT - 1).trimEnd() + "…"
}

internal data class OmniFloatingPillPosition(val x: Int, val y: Int)

/** Coordinates are relative to the usable screen area, with the origin at its top left. */
internal fun snapFloatingPillPosition(
    x: Int,
    y: Int,
    screenWidth: Int,
    screenHeight: Int,
    pillWidth: Int,
    pillHeight: Int,
    safeVerticalMargin: Int,
    snapToEdge: Boolean = true,
): OmniFloatingPillPosition {
    val maxX = (screenWidth - pillWidth).coerceAtLeast(0)
    val maxY = (screenHeight - pillHeight).coerceAtLeast(0)
    val margin = safeVerticalMargin.coerceIn(0, maxY / 2)
    val clampedX = x.coerceIn(0, maxX)
    val finalX = if (!snapToEdge) clampedX else if (clampedX <= maxX / 2) 0 else maxX
    return OmniFloatingPillPosition(finalX, y.coerceIn(margin, maxY - margin))
}
