package com.mobiinfer.demo

import java.util.Locale
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OmniFloatingOverlayStateTest {
    private val voiceCall = OmniFloatingOverlayState(
        mode = OmniFloatingPillMode.VOICE_CALL,
        speechState = OmniFloatingSpeechState.LISTENING,
        subtitlePreview = null,
        isScreenSharing = false,
        isMuted = false,
        sessionGeneration = 1,
    )
    private val localApiServer = OmniFloatingOverlayState(
        mode = OmniFloatingPillMode.LOCAL_API_SERVER,
        sessionGeneration = 1,
    )

    @Test
    fun qwen4AndOtherTextSessionsNeverShowOrCheckOverlayPermission() {
        for (background in listOf(false, true)) {
            for (permission in listOf(false, true)) {
                assertFalse(shouldShowFloatingOverlay(false, background, permission, false))
            }
            assertEquals(
                OverlayShowResult.HIDDEN,
                floatingOverlayShowDecision(voiceCall, false, background, ::unexpectedPermissionCheck, false),
            )
        }
    }

    @Test
    fun activeOmniShowsOnlyInBackgroundBeforeEnding() {
        assertFalse(shouldShowFloatingOverlay(true, false, true, false))
        assertFalse(shouldShowFloatingOverlay(true, true, true, true))
        assertTrue(shouldShowFloatingOverlay(true, true, true, false))
        assertEquals(
            OverlayShowResult.SHOWN,
            floatingOverlayShowDecision(voiceCall, true, true, { true }, false),
        )
        assertEquals(
            OverlayShowResult.HIDDEN,
            floatingOverlayShowDecision(voiceCall, true, false, ::unexpectedPermissionCheck, false),
        )
        assertEquals(
            OverlayShowResult.HIDDEN,
            floatingOverlayShowDecision(voiceCall, true, true, ::unexpectedPermissionCheck, true),
        )
        assertEquals(
            OverlayShowResult.HIDDEN,
            floatingOverlayShowDecision(
                voiceCall.copy(mode = OmniFloatingPillMode.HIDDEN), true, true, ::unexpectedPermissionCheck, false,
            ),
        )
    }

    @Test
    fun eligibleCallsFallBackToNotificationWithoutPermission() {
        assertFalse(shouldShowFloatingOverlay(true, true, false, false))
        val screenShare = voiceCall.copy(mode = OmniFloatingPillMode.SCREEN_SHARE, isScreenSharing = true)
        val videoCall = voiceCall.copy(mode = OmniFloatingPillMode.VIDEO_CALL)
        for (state in listOf(voiceCall, videoCall, screenShare)) {
            assertEquals(
                OverlayShowResult.SHOWN,
                floatingOverlayShowDecision(state, true, true, { true }, false),
            )
            assertEquals(
                OverlayShowResult.FALLBACK_TO_NOTIFICATION,
                floatingOverlayShowDecision(state, true, true, { false }, false),
            )
        }
    }

    @Test
    fun qwen4AndUnexposedLocalApiServerNeverShow() {
        assertLocalApiVisibility(active = false, exposed = false, expected = OverlayShowResult.HIDDEN)
        assertLocalApiVisibility(active = true, exposed = false, expected = OverlayShowResult.HIDDEN)
        assertLocalApiVisibility(active = false, exposed = true, expected = OverlayShowResult.HIDDEN)
    }

    @Test
    fun exposedLocalApiServerShowsInBackgroundWithPermission() {
        assertLocalApiVisibility(expected = OverlayShowResult.SHOWN)
    }

    @Test
    fun exposedLocalApiServerWithoutPermissionFallsBackToNotification() {
        assertLocalApiVisibility(permission = false, expected = OverlayShowResult.FALLBACK_TO_NOTIFICATION)
    }

    @Test
    fun foregroundAndEndingLocalApiServerHideWithoutCheckingPermission() {
        assertLocalApiVisibility(background = false, expected = OverlayShowResult.HIDDEN)
        assertLocalApiVisibility(ending = true, expected = OverlayShowResult.HIDDEN)
    }

    @Test
    fun activityInOneScopeDoesNotAuthorizeAnotherScopesPill() {
        assertEquals(
            OverlayShowResult.HIDDEN,
            floatingOverlayShowDecision(
                localApiServer, true, true, ::unexpectedPermissionCheck, false,
                isLocalApiServerActive = true, localApiUserExposed = false,
            ),
        )
        assertEquals(
            OverlayShowResult.HIDDEN,
            floatingOverlayShowDecision(
                voiceCall, false, true, ::unexpectedPermissionCheck, false,
                isLocalApiServerActive = true, localApiUserExposed = true,
            ),
        )
    }

    @Test
    fun localApiPillShowsReturnAndStopWithoutMute() {
        assertFalse(localApiServer.mode.showsMuteButton)
        assertTrue(localApiServer.mode.showsSessionControls)
        assertFalse(OmniFloatingPillMode.HIDDEN.showsMuteButton)
        assertFalse(OmniFloatingPillMode.HIDDEN.showsSessionControls)
        assertTrue(OmniFloatingPillMode.VOICE_CALL.showsMuteButton)
        assertTrue(OmniFloatingPillMode.VIDEO_CALL.showsMuteButton)
        assertTrue(OmniFloatingPillMode.SCREEN_SHARE.showsMuteButton)
    }

    @Test
    fun localApiStatusShowsIdleOrGeneratingWithOptionalLocalizedRate() {
        assertEquals(8080, localApiServer.localApiPort)
        assertEquals("Idle", localApiStatus(localApiServer.copy(localApiTokensPerSec = 12f)))
        val busy = localApiServer.copy(isLocalApiBusy = true)
        for (rate in listOf(null, -1f, Float.NaN, Float.POSITIVE_INFINITY)) {
            assertEquals("Generating", localApiStatus(busy.copy(localApiTokensPerSec = rate)))
        }
        assertEquals("Generating · 0 tok/s", localApiStatus(busy.copy(localApiTokensPerSec = 0f)))
        assertEquals("Generating · 12.3 tok/s", localApiStatus(busy.copy(localApiTokensPerSec = 12.34f)))
        assertEquals(
            "Generating · 12,3 tok/s",
            localApiStatus(busy.copy(localApiTokensPerSec = 12.34f), Locale.GERMANY),
        )
    }

    @Test
    fun localApiStatusPreviewDropsEmojiAndProtocolPayloads() {
        val emoji = "\uD83D\uDE80\u2764\uFE0F1\uFE0F\u20E3\u2139\uFE0F\uD83C\uDDEF\uD83C\uDDF5"
        assertEquals(
            "推論中 · 24 tok/s",
            localApiStatus(localApiServer.copy(
                subtitlePreview = "$emoji 推論中 <tool_call>private</tool_call> · 24 tok/s · 120 ms",
            )),
        )
        assertEquals("Idle", localApiStatus(localApiServer.copy(subtitlePreview = emoji.repeat(10))))
        assertEquals(
            "a".repeat(41) + "…",
            localApiStatus(localApiServer.copy(subtitlePreview = emoji + "a".repeat(60))),
        )
    }

    @Test
    fun endedGenerationCannotUpdateOrRestart() {
        val guard = OmniFloatingOverlaySessionGuard()
        assertFalse(guard.accepts(1))
        assertTrue(guard.begin(1))
        assertTrue(guard.accepts(1))
        assertTrue(guard.end(1))
        assertFalse(guard.accepts(1))
        assertFalse(guard.begin(1))
        assertFalse(guard.end(1))
    }

    @Test
    fun staleHideAndUpdateCannotAffectNewGeneration() {
        val guard = OmniFloatingOverlaySessionGuard()
        assertTrue(guard.begin(1))
        assertTrue(guard.begin(2))

        assertFalse(guard.accepts(1)) // Both updates and temporary hides use this check.
        assertFalse(guard.accepts(3)) // Future updates cannot activate themselves.
        assertFalse(guard.begin(1))
        assertFalse(guard.end(1))
        assertTrue(guard.accepts(2))
    }

    @Test
    fun subtitleStripsProtocolPayloadsAndTrailingLatency() {
        val raw = " \n<|assistant|>Hello<tool_call>\n{\"name\":\"device_status\"}</tool_call>" +
            "<tool_response>private result</tool_response> there<|end|> · 1873 ms "
        assertEquals("Hello there", formatFloatingSubtitle(raw))
        assertEquals("Hello", formatFloatingSubtitle("Hello (1873ms)"))
        assertEquals("Hello", formatFloatingSubtitle("Hello|1873.5 ms"))
        assertEquals("Hello", formatFloatingSubtitle("Hello - 1873 ms"))
        assertEquals("", formatFloatingSubtitle("1873 ms"))
        assertEquals("A 1873 ms delay", formatFloatingSubtitle("A 1873 ms delay"))
    }

    @Test
    fun subtitleDropsIncompleteTagsFromStreamingCallbacks() {
        assertEquals("Hello", formatFloatingSubtitle("Hello <tool_call>{\"name\":"))
        assertEquals("Hello", formatFloatingSubtitle("Hello <tool_call"))
        assertEquals("Hello", formatFloatingSubtitle("Hello <tool_cal"))
        assertEquals("Hello", formatFloatingSubtitle("Hello <|end"))
        assertEquals("", formatFloatingSubtitle(null))
    }

    @Test
    fun subtitleTruncatesCleanlyWithoutSplittingSurrogatePairs() {
        assertEquals("a".repeat(42), formatFloatingSubtitle("a".repeat(42)))
        assertEquals("a".repeat(41) + "…", formatFloatingSubtitle("a".repeat(60)))
        val supplementaryCharacter = "\uD840\uDC00"
        assertEquals(
            "a".repeat(40) + "…",
            formatFloatingSubtitle("a".repeat(40) + supplementaryCharacter + "tail"),
        )
    }

    @Test
    fun pillSnapsToNearestEdgeAndClampsToVerticalMargins() {
        assertEquals(OmniFloatingPillPosition(0, 16), snapFloatingPillPosition(399, -50, 1000, 600, 200, 48, 16))
        assertEquals(OmniFloatingPillPosition(800, 536), snapFloatingPillPosition(401, 620, 1000, 600, 200, 48, 16))
        assertEquals(OmniFloatingPillPosition(0, 100), snapFloatingPillPosition(400, 100, 1000, 600, 200, 48, 16))
    }

    @Test
    fun draggingRemainsUnsnappedAndSmallScreensReduceTheMargin() {
        assertEquals(
            OmniFloatingPillPosition(399, 100),
            snapFloatingPillPosition(399, 100, 1000, 600, 200, 48, 16, snapToEdge = false),
        )
        assertEquals(
            OmniFloatingPillPosition(800, 536),
            snapFloatingPillPosition(2000, 900, 1000, 600, 200, 48, 16, snapToEdge = false),
        )
        assertEquals(OmniFloatingPillPosition(0, 3), snapFloatingPillPosition(50, -10, 100, 54, 200, 48, 16))
        assertEquals(OmniFloatingPillPosition(0, 0), snapFloatingPillPosition(50, 10, 100, 30, 200, 48, 16))
    }

    private fun assertLocalApiVisibility(
        active: Boolean = true,
        exposed: Boolean = true,
        background: Boolean = true,
        permission: Boolean = true,
        ending: Boolean = false,
        expected: OverlayShowResult,
    ) {
        assertEquals(
            expected == OverlayShowResult.SHOWN,
            shouldShowFloatingOverlay(false, background, permission, ending, active, exposed),
        )
        assertEquals(
            if (expected == OverlayShowResult.SHOWN) localApiServer.mode else OmniFloatingPillMode.HIDDEN,
            resolveFloatingPillMode(localApiServer.mode, false, background, permission, ending, active, exposed),
        )
        assertEquals(
            expected,
            floatingOverlayShowDecision(
                localApiServer, false, background,
                { if (expected == OverlayShowResult.HIDDEN) unexpectedPermissionCheck() else permission },
                ending, active, exposed,
            ),
        )
    }

    private fun localApiStatus(state: OmniFloatingOverlayState, locale: Locale = Locale.US): String =
        formatLocalApiStatus(state, "Idle", "Generating", locale) { rate -> "Generating · $rate tok/s" }

    private fun unexpectedPermissionCheck(): Boolean = error("Ineligible sessions must skip overlay permission")
}
