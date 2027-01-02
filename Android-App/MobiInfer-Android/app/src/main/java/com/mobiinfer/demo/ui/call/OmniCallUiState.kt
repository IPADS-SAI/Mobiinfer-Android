package com.mobiinfer.demo.ui.call

import androidx.compose.runtime.Immutable
import java.util.Locale

internal enum class OmniCallMode {
    VOICE,
    VIDEO,
    SCREEN_SHARE,
}

internal enum class OmniCallPhase {
    CONNECTING,
    UPGRADING_VISION,
    LISTENING,
    AI_SPEAKING,
    BARGE_IN,
    MUTED,
    ERROR,
}

internal enum class OmniToolNoticeKind {
    RUNNING,
    SUCCESS,
    WARNING,
    INFO,
}

@Immutable
internal data class OmniToolNotice(
    val text: String,
    val kind: OmniToolNoticeKind,
)

@Immutable
internal data class OmniCallAudioTelemetry(
    val micLevel: Float = 0f,
    val aiLevel: Float = 0f,
    val userSpeaking: Boolean = false,
    val aiSpeaking: Boolean = false,
    val bargeInNonce: Long = 0L,
)

@Immutable
internal data class OmniCallUiState(
    val modelTitle: String = "",
    val mode: OmniCallMode = OmniCallMode.VOICE,
    val phase: OmniCallPhase = OmniCallPhase.CONNECTING,
    val connected: Boolean = false,
    val elapsedText: String = "00:00",
    val micMuted: Boolean = false,
    val cameraActive: Boolean = false,
    val cameraToggleVisible: Boolean = true,
    val cameraToggleEnabled: Boolean = false,
    val visionUpgrading: Boolean = false,
    val canFlipCamera: Boolean = false,
    val torchVisible: Boolean = false,
    val torchEnabled: Boolean = false,
    val visionLoaded: Boolean = false,
    val subtitleText: String? = null,
    val subtitleIsSpeaking: Boolean = false,
    val subtitleIsError: Boolean = false,
    val subtitlesEnabled: Boolean = true,
    val toolNotice: OmniToolNotice? = null,
    val debugHudEnabled: Boolean = false,
    val toolsMenuOpen: Boolean = false,
    val linkPromptOpen: Boolean = false,
    val visionFrameSeq: Long = 0L,
    val visionEncodeMs: Int = 0,
    val fatalErrorMessage: String? = null,
)

@Immutable
internal data class OmniCallActions(
    val onToggleMute: () -> Unit,
    val onToggleCamera: () -> Unit,
    val onFlipCamera: () -> Unit,
    val onToggleTorch: () -> Unit,
    val onHangup: () -> Unit,
    val onQuickNote: () -> Unit,
    val onQuickOcr: () -> Unit,
    val onQuickStatus: () -> Unit,
    val onSubmitLink: (String) -> Unit,
    val onToggleSubtitles: () -> Unit,
    val onToggleDebugHud: () -> Unit,
    val onSetToolsMenuOpen: (Boolean) -> Unit,
    val onSetLinkPromptOpen: (Boolean) -> Unit,
    val onRetryFatalError: () -> Unit,
)

internal enum class CallVisionTelemetryKind {
    SYNCED_WITH_MS,
    SYNCED_SEQ_ONLY,
    READY,
    VOICE_ONLY,
}

internal data class CallBackResolution(
    val state: OmniCallUiState,
    val shouldHangup: Boolean,
)

internal fun shouldShowCallTorchButton(state: OmniCallUiState): Boolean =
    state.torchEnabled || (state.torchVisible && state.cameraActive)

internal fun resolveCallVisionTelemetryKind(state: OmniCallUiState): CallVisionTelemetryKind {
    val visionActive = state.cameraActive || state.mode == OmniCallMode.SCREEN_SHARE
    return when {
        visionActive && state.visionFrameSeq > 0L && state.visionEncodeMs > 0 ->
            CallVisionTelemetryKind.SYNCED_WITH_MS
        visionActive && state.visionFrameSeq > 0L ->
            CallVisionTelemetryKind.SYNCED_SEQ_ONLY
        visionActive -> CallVisionTelemetryKind.READY
        else -> CallVisionTelemetryKind.VOICE_ONLY
    }
}

internal fun resolveCallBackPress(state: OmniCallUiState): CallBackResolution = when {
    state.linkPromptOpen -> CallBackResolution(state.copy(linkPromptOpen = false), shouldHangup = false)
    state.toolsMenuOpen -> CallBackResolution(state.copy(toolsMenuOpen = false), shouldHangup = false)
    else -> CallBackResolution(state, shouldHangup = true)
}

internal fun formatCallElapsed(elapsedSec: Long): String {
    val safeSec = elapsedSec.coerceAtLeast(0L)
    val hours = safeSec / 3_600L
    val mins = (safeSec % 3_600L) / 60L
    val secs = safeSec % 60L
    return if (hours > 0L) {
        String.format(Locale.US, "%d:%02d:%02d", hours, mins, secs)
    } else {
        String.format(Locale.US, "%02d:%02d", mins, secs)
    }
}

internal fun resolveOmniCallPhase(
    fatalError: Boolean,
    connected: Boolean,
    visionUpgrading: Boolean,
    micMuted: Boolean,
    bargeInVisible: Boolean,
    aiSpeaking: Boolean,
): OmniCallPhase = when {
    fatalError -> OmniCallPhase.ERROR
    visionUpgrading -> OmniCallPhase.UPGRADING_VISION
    !connected -> OmniCallPhase.CONNECTING
    micMuted -> OmniCallPhase.MUTED
    bargeInVisible -> OmniCallPhase.BARGE_IN
    aiSpeaking -> OmniCallPhase.AI_SPEAKING
    else -> OmniCallPhase.LISTENING
}

internal fun trimCallSubtitleWindow(raw: String, maxChars: Int = 140): String {
    val trimmed = raw.trim()
    if (trimmed.isEmpty()) return ""
    if (trimmed.length <= maxChars) return trimmed
    return "…" + trimmed.takeLast((maxChars - 1).coerceAtLeast(1))
}
