package com.mobiinfer.demo

import android.media.AudioAttributes
import android.media.AudioDeviceInfo
import android.os.Build
import com.sun.management.ThreadMXBean
import java.lang.management.ManagementFactory
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test

class OmniVoiceSessionTest {
    @Test
    fun voiceRunRegistersHtpLifecycleUntilEngineWorkReturnsOrCancels() = runBlocking {
        val session = OmniVoiceSession()
        assertFalse(HtpLifecycleDefenseManager.isOmniSessionActive())
        session.withRegisteredOmniSession {
            assertTrue(HtpLifecycleDefenseManager.isOmniSessionActive())
        }
        assertFalse(HtpLifecycleDefenseManager.isOmniSessionActive())

        val cancellation = CancellationException("voice session stopped")
        val failure = runCatching {
            session.withRegisteredOmniSession {
                assertTrue(HtpLifecycleDefenseManager.isOmniSessionActive())
                throw cancellation
            }
        }.exceptionOrNull()
        assertSame(cancellation, failure)
        assertFalse(HtpLifecycleDefenseManager.isOmniSessionActive())
    }

    @Test
    fun saturatedSpeechIsDeferredInsteadOfTreatedAsIdleOrAnImmediatePush() {
        for (camera in listOf(true, false)) for (inFlight in 0..3) {
            val plan = OmniVoiceSession.planDuplexAudioUnitDispatch(
                isInitialOpenUnit = false, hasUserSpeech = true, trailingSilenceAfterSpeech = 2,
                modelSpeakingTurnActive = true, playbackAiSpeaking = true,
                pendingUnitsInEngine = inFlight, cameraEnabled = camera, visionRefreshRequested = true,
            )
            assertEquals(inFlight >= 2, plan.deferSpeech)
            assertEquals(inFlight < 2, plan.pushAudio)
            assertEquals(camera && inFlight == 0, plan.attachVision)
            assertFalse(plan.trailingSilence)
        }
    }

    @Test
    fun queuedTrailingSilenceSurvivesBackpressureAndJniRejection() {
        val trailing = OmniVoiceSession.DuplexTrailingSilence()
        trailing.onSpeech()
        trailing.onQuiet(5_760)
        trailing.trySubmit(2) { error("Native queue is full") }
        trailing.trySubmit(1) { false }
        assertEquals(2, trailing.remaining)
        trailing.onQuiet(16_000)
        val accepted = mutableListOf<Int>()
        trailing.trySubmit(1, accepted::add)
        assertEquals(1, trailing.remaining)
        trailing.trySubmit(1, accepted::add)
        trailing.trySubmit(0) { error("All trailing cues were accepted") }
        assertEquals(listOf(5_760, 16_000), accepted)
        assertEquals(0, trailing.remaining)
    }

    @Test
    fun hardwareDrainAdvancesFromPreStopHeadThroughFinalSamples() {
        val start = 1_000_000_000L
        val drain = OmniVoiceSession.PlaybackDrain(4_800L, 7_200L, start, 24_000)
        assertEquals(4_800L, drain.head(start))
        assertEquals(6_000L, drain.head(start + 50_000_000L))
        assertEquals(7_199L, drain.head(drain.endNs - 1L))
        assertEquals(7_200L, drain.head(drain.endNs))
        assertEquals(7_200L, drain.head(drain.endNs + 500_000_000L))
    }

    @Test
    fun captureChunksKeepPrerollAndSplitFramesExactlyAcrossReusedSlots() {
        val pool = OmniVoiceSession.CaptureUnitPool(queueCapacity = 1, unitSamples = 8)
        val ring = OmniVoiceSession.AudioPreRollRing(capacitySamples = 3)
        val frame = floatArrayOf(1f, 2f, 3f, 4f)
        val first = pool.acquire()
        ring.write(frame)
        first.sampleCount = ring.drainInto(first.samples)
        assertEquals(3, first.sampleCount)
        assertEquals(4, first.appendFrame(floatArrayOf(5f, 6f, 7f, 8f)))
        val lastFrame = floatArrayOf(9f, 10f, 11f, 12f)
        val consumed = first.appendFrame(lastFrame)
        assertEquals(1, consumed)
        assertEquals(8, first.sampleCount)

        val next = pool.acquire()
        assertEquals(3, next.appendFrame(lastFrame, start = consumed))
        assertEquals(3, next.sampleCount)
        assertArrayEquals(floatArrayOf(10f, 11f, 12f), next.samples.copyOf(next.sampleCount), 0f)
        assertArrayEquals(floatArrayOf(2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f), first.samples, 0f)
        pool.recycle(first)
        val reused = pool.acquire()
        assertSame(first, reused)
        assertSame(first.samples, reused.samples)
        assertEquals(0, reused.sampleCount)
        assertEquals(4, reused.appendFrame(frame))
        assertArrayEquals(frame, reused.samples.copyOf(reused.sampleCount), 0f)
    }

    @Test
    fun captureChunkAndPrerollOperationsAllocateNothingAfterSetup() {
        val bean = ManagementFactory.getThreadMXBean()
        assumeTrue(bean is ThreadMXBean && bean.isThreadAllocatedMemorySupported)
        bean as ThreadMXBean
        bean.isThreadAllocatedMemoryEnabled = true

        val pool = OmniVoiceSession.CaptureUnitPool(queueCapacity = 4, unitSamples = 16_000)
        val ring = OmniVoiceSession.AudioPreRollRing()
        val frame = FloatArray(OmniAudioVad.FRAME_SAMPLES)
        fun assembleChunks(): Int {
            var sampleCount = 0
            repeat(1000) {
                val unit = pool.acquire()
                unit.sampleCount = ring.drainInto(unit.samples)
                while (unit.sampleCount < unit.samples.size) unit.appendFrame(frame)
                sampleCount += unit.sampleCount
                ring.write(unit.samples, unit.sampleCount)
                pool.recycle(unit)
            }
            return sampleCount
        }
        repeat(12) { assembleChunks() }
        val before = bean.currentThreadAllocatedBytes
        val samples = assembleChunks()
        val allocated = bean.currentThreadAllocatedBytes - before
        assertEquals(16_000_000, samples)
        assertEquals(0L, allocated)
    }

    @Test
    fun playbackConfigurationTriesLowLatencyOnApi26AndRetriesWithDefaultsOnRejection() {
        val attempts = mutableListOf<Boolean>()
        val rejected = mutableListOf<RuntimeException>()
        val failure = IllegalArgumentException("unsupported configuration")
        fun open(sdk: Int, rejectLowLatency: Boolean) =
            OmniVoiceSession.buildPlaybackWithFallback(sdk, onRejection = { rejected.add(it) }) { lowLatency ->
                attempts.add(lowLatency)
                if (lowLatency && rejectLowLatency) throw failure
                lowLatency
            }

        assertFalse(open(25, rejectLowLatency = true))
        assertEquals(listOf(false), attempts)
        assertTrue(rejected.isEmpty())
        attempts.clear()

        assertTrue(open(26, rejectLowLatency = false))
        assertEquals(listOf(true), attempts)
        assertTrue(rejected.isEmpty())
        attempts.clear()

        assertFalse(open(26, rejectLowLatency = true))
        assertEquals(listOf(true, false), attempts)
        assertEquals(listOf(failure), rejected)
    }

    private fun duplexVisionModel() =
        requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))

    @Test
    fun enablesVisionOnTheSameActiveVoiceCall() = runBlocking {
        val call = OmniVoiceSession.DuplexCall(enableVision = false, firstTurnId = 12)
        call.setMicMuted(true)
        val path = "MiniCPM-o-5-vision-Q8_0-pad4320.gguf"
        val tried = mutableListOf<String>()
        call.visionEnabler = {
            tried.add(it)
            assertTrue(call.active.get())
            assertFalse(call.cameraEnabled.get())
            true
        }

        assertTrue(call.enableVision(path, duplexVisionModel()))
        assertEquals(listOf(path), tried)
        assertTrue(call.fastUpgradedVision)
        assertTrue(call.active.get())
        assertTrue(call.micMuted.get())
        assertEquals(12L, call.firstTurnId)
        assertFalse(call.cameraEnabled.get())
        call.setCameraEnabled(true)
        call.requestVisionRefresh()
        assertTrue(call.visionRefreshRequested.get())
    }

    @Test
    fun rejectedVisionUpgradePreservesVoiceAndCanBeRetried() = runBlocking {
        val call = OmniVoiceSession.DuplexCall(enableVision = false)
        call.visionEnabler = { false }
        assertFalse(call.enableVision("bad.gguf", duplexVisionModel()))
        assertTrue(call.active.get())
        assertFalse(call.cameraEnabled.get())
        assertFalse(call.fastUpgradedVision)

        call.visionEnabler = { true }
        assertTrue(call.enableVision("valid.gguf", duplexVisionModel()))
    }

    @Test
    fun lateVisionCompletionDoesNotEnableAStoppedCall() = runBlocking {
        val call = OmniVoiceSession.DuplexCall(enableVision = false)
        call.visionEnabler = {
            call.active.set(false)
            true
        }
        assertFalse(call.enableVision("MiniCPM-o-5-vision-Q8_0-pad4320.gguf", duplexVisionModel()))
        assertFalse(call.cameraEnabled.get())
        assertFalse(call.fastUpgradedVision)
    }

    @Test
    fun micMeterMapsQuietSpeechAndKeepsBothFramesUntilTheUiPoll() {
        assertEquals(0f, OmniVoiceSession.computeNormalizedMicLevel(0.0018f), 0.0001f)
        assertEquals(0f, OmniVoiceSession.computeNormalizedMicLevel(0.0025118864f), 0.0001f)
        assertEquals(1f, OmniVoiceSession.computeNormalizedMicLevel(0.15848932f), 0.0001f)
        val soft = OmniVoiceSession.computeNormalizedMicLevel(0.004f)
        val normal = OmniVoiceSession.computeNormalizedMicLevel(0.020f)
        assertTrue(soft in 0.24f..0.28f)
        assertTrue(normal in 0.62f..0.75f)
        val peak = OmniVoiceSession.MicLevelPeak()
        peak.offer(normal)
        peak.offer(soft)
        assertEquals(normal, peak.consume(), 0f)
        assertEquals(0f, peak.consume(), 0f)
        peak.offer(soft)
        peak.offer(normal)
        assertEquals(normal, peak.consume(), 0f)
    }

    @Test
    fun simplexTranscriptionUsesNoTtsButSpokenRepliesAndDuplexDo() {
        assertFalse(OmniVoiceSession.needsVoiceTts(duplexMode = false, spokenReply = false))
        assertTrue(OmniVoiceSession.needsVoiceTts(duplexMode = false, spokenReply = true))
        assertTrue(OmniVoiceSession.needsVoiceTts(duplexMode = true, spokenReply = false))
    }

    @Test
    fun captureLimitNotifiesWhileWaitingForTheReleaseGesture() = runBlocking {
        val turn = OmniVoiceSession.Turn(reply = false)
        val notified = CompletableDeferred<Unit>()
        val waiting = launch {
            turn.awaitReleaseAfterCapture { check(notified.complete(Unit)) }
        }

        withTimeout(2_000) { notified.await() }
        assertTrue(waiting.isActive)
        assertTrue(turn.held.get())

        turn.discarded.set(true)
        turn.held.set(false)
        withTimeout(2_000) { waiting.join() }
    }

    @Test
    fun ordinaryReleaseBeforeCaptureEndsDoesNotReportTheLimit() = runBlocking {
        val turn = OmniVoiceSession.Turn(reply = false)
        turn.held.set(false)
        turn.awaitReleaseAfterCapture { error("Capture already released") }
    }

    @Test
    fun durationCheckIsIndependentOfEmptyAsrAndUsesOnlyHeldSamples() {
        assertTrue(OmniVoiceSession.isShortRecording(4_799))
        assertFalse(OmniVoiceSession.isShortRecording(4_800))
        assertEquals("", OmniVoiceSession.sanitizeHeldTranscript("<|listen|>"))
        assertEquals("你好", OmniVoiceSession.sanitizeHeldTranscript("你好<|im_end|>"))
    }

    @Test
    fun toolDispatchWaitsForEachSupportedClosingTag() {
        val calls = listOf(
            """<tool_call>{"name":"toggle_flashlight","arguments":{"enabled":true}}""" to "</tool_call>",
            "<|tool_call_start|>[toggle_flashlight(enabled=1)]" to "<|tool_call_end|>",
            """<function name="toggle_flashlight"><param name="enabled">on</param>""" to "</function>",
        )
        for ((partial, close) in calls) {
            val text = "Turning on the flashlight. $partial"
            assertTrue(OmniVoiceSession.completedToolCallsForDispatch(text).isEmpty())
            val parsed = OmniVoiceSession.completedToolCallsForDispatch(text + close).single()
            assertEquals("toggle_flashlight", parsed.name)
            assertEquals("""{"enabled":true}""", parsed.argumentsJson)
        }
    }

    @Test
    fun nativeVisionCompletionFeedsEncodeAndPrefillCostToIdleGate() {
        val gate = CameraAdaptiveFpsGate.forLiveVideo()
        val costs = mutableListOf<Long>()
        val call = OmniVoiceSession.DuplexCall(
            enableVision = true,
            onVisionCostMs = {
                costs.add(it)
                gate.recordVisionCostMs(it)
            },
        )
        val generation = call.camGen.get()
        val result = OmniDuplexFrameResult(
            hasFrame = true, ok = true, userSeq = 1L, frameId = 1L, isSpeak = false,
            text = "", nPast = 0, msEncode = 10.0, msPrefill = 1_250.0,
            msDecode = 400.0, msTotal = 1_660.0, inFlight = 0,
        )

        assertEquals(2_500L, gate.snapshot().intervalMs)
        call.publishVisionCompletion(result.copy(ok = false), generation)
        assertTrue(costs.isEmpty())
        assertEquals(1_260, call.publishVisionCompletion(result, generation))
        assertEquals(3_150L, gate.snapshot().intervalMs)
        call.bumpCameraGeneration()
        call.publishVisionCompletion(result, generation)
        assertEquals(listOf(1_260L), costs)
    }

    @Test
    fun heldTranscriptRemovesBlankAndControlTags() {
        assertEquals("", OmniVoiceSession.sanitizeHeldTranscript(" \n\t"))
        assertEquals("", OmniVoiceSession.sanitizeHeldTranscript("<|listen|> <user_audio_slot>"))
        assertEquals("Could you help me?", OmniVoiceSession.sanitizeHeldTranscript(
            "<|speak|>Could you help me?<|im_end|>",
        ))
        assertEquals(
            "More, I'll give you four hundred dollars.",
            OmniVoiceSession.sanitizeHeldTranscript("<ref>More, I'll give you four hundred dollars."),
        )
        assertEquals(
            "Is it?",
            OmniVoiceSession.sanitizeHeldTranscript("<ref>Is it?"),
        )
        assertEquals(
            "Hello world",
            OmniVoiceSession.sanitizeHeldTranscript("<REF>Hello</ref> world"),
        )
        assertEquals("", OmniVoiceSession.sanitizeHeldTranscript("<ref></ref>"))
    }

    @Test
    fun heldTranscriptPreservesWordsEvenIfTheReplyRepeatsThem() {
        val spokenWords = "Of course! I'd be happy to help."
        assertEquals(spokenWords, OmniVoiceSession.sanitizeHeldTranscript(spokenWords))
    }

    @Test
    fun visionPushTimestampPrefersCaptureTimeAndRestores1HzGating() {
        // Valid capture timestamp <= enqueue time is preserved; invalid/future values fall back to enqueue time.
        assertEquals(1_000L, OmniVoiceSession.resolveVisionPushTimestampMs(capturedAtMs = 1_000L, enqueueElapsedMs = 1_020L))
        assertEquals(1_020L, OmniVoiceSession.resolveVisionPushTimestampMs(capturedAtMs = 0L, enqueueElapsedMs = 1_020L))
        assertEquals(1_020L, OmniVoiceSession.resolveVisionPushTimestampMs(capturedAtMs = -5L, enqueueElapsedMs = 1_020L))
        assertEquals(1_020L, OmniVoiceSession.resolveVisionPushTimestampMs(capturedAtMs = 1_500L, enqueueElapsedMs = 1_020L))

        // Simulate 10 consecutive 1 Hz speech ticks where each frame completes 500 ms after capture.
        // Completion-time stamping kills every second frame (500 ms < 950 ms -> 0.5 Hz);
        // capture/enqueue-time stamping sustains full 1.0 Hz when engine pending == 0.
        var lastCaptureStamped = 0L
        var lastCompletionStamped = 0L
        var admittedCapture = 0
        var admittedCompletion = 0
        for (tick in 1..10) {
            val captureMs = tick * 1_000L
            val enqueueMs = captureMs + 15L
            val completeMs = captureMs + 500L

            val planCapture = OmniVoiceSession.planDuplexAudioUnitDispatch(
                isInitialOpenUnit = tick == 1,
                hasUserSpeech = true,
                trailingSilenceAfterSpeech = 0,
                modelSpeakingTurnActive = false,
                playbackAiSpeaking = false,
                pendingUnitsInEngine = 0,
                cameraEnabled = true,
                nowElapsedMs = captureMs,
                lastVisionPushElapsedMs = lastCaptureStamped,
                fastDuplexVision1Hz = true,
            )
            if (planCapture.attachVision) {
                admittedCapture++
                lastCaptureStamped = maxOf(
                    lastCaptureStamped,
                    OmniVoiceSession.resolveVisionPushTimestampMs(captureMs, enqueueMs),
                )
            }

            val planCompletion = OmniVoiceSession.planDuplexAudioUnitDispatch(
                isInitialOpenUnit = tick == 1,
                hasUserSpeech = true,
                trailingSilenceAfterSpeech = 0,
                modelSpeakingTurnActive = false,
                playbackAiSpeaking = false,
                pendingUnitsInEngine = 0,
                cameraEnabled = true,
                nowElapsedMs = captureMs,
                lastVisionPushElapsedMs = lastCompletionStamped,
                fastDuplexVision1Hz = true,
            )
            if (planCompletion.attachVision) {
                admittedCompletion++
                lastCompletionStamped = completeMs
            }
        }
        assertEquals(5, admittedCompletion)
        assertEquals(10, admittedCapture)

        // Idle fast-vision 1 Hz path (cost <= 550 ms) also sustains 1.0 Hz under capture-time stamping.
        var idleStamped = 1_000L
        var idleAdmitted = 0
        for (tick in 2..6) {
            val nowMs = tick * 1_000L
            if (OmniVoiceSession.idleVisionCooldownElapsed(
                    nowMs = nowMs,
                    lastAcceptedMs = idleStamped,
                    costMs = 450,
                )
            ) {
                idleAdmitted++
                idleStamped = OmniVoiceSession.resolveVisionPushTimestampMs(nowMs, nowMs + 20L)
            }
        }
        assertEquals(5, idleAdmitted)

        // Pending backpressure protection still suppresses duplicate vision attachment while in flight.
        val inFlightPlan = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = true,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 1,
            cameraEnabled = true,
            nowElapsedMs = 3_000L,
            lastVisionPushElapsedMs = 1_000L,
            fastDuplexVision1Hz = true,
        )
        assertTrue(inFlightPlan.pushAudio)
        assertFalse(inFlightPlan.attachVision)

        // Deferred coalesced drain regression: a frame buffered while busy (e.g. captured at t=1000,
        // drained at t=3000) must stamp enqueue time (3000) instead of backdating cooldown to 1000,
        // preventing an immediate back-to-back vision push 200 ms later.
        val coalescer = OmniVideoFrameCoalescer()
        val bufferedFrame = OmniVideoFrameCoalescer.Frame(
            image = OmniDuplexImage.Encoded(byteArrayOf(1, 2, 3)),
            generation = 0L,
            capturedAtMs = 1_000L,
        )
        assertNull(coalescer.offer(bufferedFrame, nowMs = 1_000L, isSpeakingOrDecoding = true, forced = false))
        val drained = coalescer.drain(nowMs = 3_000L, isSpeakingOrDecoding = false)
        assertEquals(1_000L, drained?.capturedAtMs)
        val drainedStamp = OmniVoiceSession.resolveVisionPushTimestampMs(
            capturedAtMs = drained!!.capturedAtMs,
            enqueueElapsedMs = 3_000L,
        )
        assertEquals(3_000L, drainedStamp)
        // Exact lag boundary check (<= 500 ms retains capture time; > 500 ms clamps to enqueue time).
        assertEquals(
            2_500L,
            OmniVoiceSession.resolveVisionPushTimestampMs(capturedAtMs = 2_500L, enqueueElapsedMs = 3_000L),
        )
        assertEquals(
            3_000L,
            OmniVoiceSession.resolveVisionPushTimestampMs(capturedAtMs = 2_499L, enqueueElapsedMs = 3_000L),
        )
        val followUpPlan = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = true,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            nowElapsedMs = 3_200L,
            lastVisionPushElapsedMs = drainedStamp,
            fastDuplexVision1Hz = true,
        )
        assertTrue(followUpPlan.pushAudio)
        assertFalse(followUpPlan.attachVision)

        // Active AI speaking turns must suppress non-forced periodic video frame attachment
        // (preventing 1.2s VPM+prefill HTP0 stalls mid-reply), while keeping explicit refresh allowed.
        val duringModelSpeak = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = true,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = true,
            playbackAiSpeaking = false,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            visionRefreshRequested = false,
            nowElapsedMs = 8_000L,
            lastVisionPushElapsedMs = 1_000L,
            fastDuplexVision1Hz = true,
        )
        assertTrue(duringModelSpeak.pushAudio)
        assertFalse(duringModelSpeak.attachVision)

        val duringPlaybackSpeak = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = true,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = false,
            playbackAiSpeaking = true,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            visionRefreshRequested = false,
            nowElapsedMs = 8_000L,
            lastVisionPushElapsedMs = 1_000L,
            fastDuplexVision1Hz = true,
        )
        assertTrue(duringPlaybackSpeak.pushAudio)
        assertFalse(duringPlaybackSpeak.attachVision)

        val forcedDuringSpeak = OmniVoiceSession.planDuplexAudioUnitDispatch(
            isInitialOpenUnit = false,
            hasUserSpeech = true,
            trailingSilenceAfterSpeech = 0,
            modelSpeakingTurnActive = true,
            playbackAiSpeaking = true,
            pendingUnitsInEngine = 0,
            cameraEnabled = true,
            visionRefreshRequested = true,
            nowElapsedMs = 8_000L,
            lastVisionPushElapsedMs = 1_000L,
            fastDuplexVision1Hz = true,
        )
        assertTrue(forcedDuringSpeak.pushAudio)
        assertTrue(forcedDuringSpeak.attachVision)
    }

    @Test
    fun defaultDuplexPrompt_enforcesBilingualLanguageMirroring() {
        val prompt = OmniVoiceSession.DEFAULT_DUPLEX_SYSTEM_PROMPT
        assertTrue(prompt.contains("语言规则（最高优先级）"))
        assertTrue(prompt.contains("Language rule (highest priority)"))
        assertTrue(prompt.contains("再次提醒：用户说中文时务必全程用中文回复"))
    }

    @Test
    fun spokenHardwareFallbackForDispatch_waitsForClauseWhileStreamingAndRespectsUnclosedTags() {
        // Streaming partial clause without boundary punctuation waits until clause completes or turn commits.
        assertEquals(
            null,
            OmniVoiceSession.spokenHardwareFallbackForDispatch(
                rawText = "好的这就帮你打开手电筒",
                spokenText = "好的这就帮你打开手电筒",
                allowIncomplete = false,
            ),
        )
        // Once a clause boundary arrives, streaming fallback fires immediately.
        val streaming = OmniVoiceSession.spokenHardwareFallbackForDispatch(
            rawText = "Sure, I'm turning on the flashlight for you now.",
            spokenText = "Sure, I'm turning on the flashlight for you now.",
            allowIncomplete = false,
        )
        assertEquals(DuplexHardwareActionController.TOOL_TOGGLE_FLASHLIGHT, streaming?.name)
        assertEquals("""{"enabled":true}""", streaming?.argumentsJson)

        // On turn commit (allowIncomplete = true), even punctuation-free confirmations fire.
        val onCommit = OmniVoiceSession.spokenHardwareFallbackForDispatch(
            rawText = "手电筒已关闭",
            spokenText = "手电筒已关闭",
            allowIncomplete = true,
        )
        assertEquals("""{"enabled":false}""", onCommit?.argumentsJson)

        // Unclosed <tool_call> suppresses spoken fallback so the native tool call wins.
        assertEquals(
            null,
            OmniVoiceSession.spokenHardwareFallbackForDispatch(
                rawText = """好的，帮你打开手电筒。<tool_call>{"name":"toggle_flashlight","arg""",
                spokenText = "好的，帮你打开手电筒。",
                allowIncomplete = false,
            ),
        )
    }

    @Test
    fun runUtteranceBackfill_transcribesNewestFirstAndFallsBackOnBlankErrorOrCancel() = runBlocking {
        val tempDir = java.nio.file.Files.createTempDirectory("omni-backfill-test").toFile()
        try {
            fun wav(name: String) = java.io.File(tempDir, name).apply { writeText("RIFF") }
            val captures = listOf(
                1L to CapturedUtterance(1, wav("t1.wav"), 1_500L, 100L),
                4L to CapturedUtterance(4, wav("t4.wav"), 2_000L, 200L),
                7L to CapturedUtterance(7, wav("t7.wav"), 2_500L, 300L),
                9L to CapturedUtterance(9, wav("t9.wav"), 3_000L, 400L),
            )
            val attemptedOrder = mutableListOf<Long>()
            val transcribed = mutableListOf<Pair<Long, String>>()
            val fallbacks = mutableListOf<Pair<Long, Long>>()
            val discarded = mutableListOf<Int>()

            // Case 1: Newest-first order, blank ASR and thrown error trigger fallback instead of hanging.
            OmniVoiceSession.runUtteranceBackfill(
                pendingBackfill = captures,
                isCancelled = { false },
                canTranscribe = { true },
                transcribe = { capture ->
                    attemptedOrder.add(capture.turnId.toLong())
                    when (capture.turnId) {
                        9 -> "读一下文档"
                        7 -> "<|listen|>" // sanitizes to blank -> fallback
                        4 -> throw IllegalStateException("asr error")
                        1 -> "你现在看到了什么"
                        else -> ""
                    }
                },
                discard = { discarded.add(it) },
                onTranscribed = { turnId, text -> transcribed.add(turnId to text) },
                onFallback = { turnId, dur -> fallbacks.add(turnId to dur) },
            )

            assertEquals(listOf(9L, 7L, 4L, 1L), attemptedOrder)
            assertEquals(listOf(9L to "读一下文档", 1L to "你现在看到了什么"), transcribed)
            assertEquals(listOf(7L to 2_500L, 4L to 2_000L), fallbacks)
            assertEquals(listOf(9, 7, 4, 1), discarded)

            // Case 2: Cancel mid-backfill emits fallback for every unresolved older turn.
            val cancelledTranscribed = mutableListOf<Pair<Long, String>>()
            val cancelledFallbacks = mutableListOf<Pair<Long, Long>>()
            var cancelAfterFirst = false
            OmniVoiceSession.runUtteranceBackfill(
                pendingBackfill = captures.take(2),
                isCancelled = { cancelAfterFirst },
                canTranscribe = { true },
                transcribe = { capture ->
                    cancelAfterFirst = true
                    "turn-${capture.turnId}"
                },
                discard = {},
                onTranscribed = { turnId, text -> cancelledTranscribed.add(turnId to text) },
                onFallback = { turnId, dur -> cancelledFallbacks.add(turnId to dur) },
            )
            assertEquals(listOf(4L to "turn-4"), cancelledTranscribed)
            assertEquals(listOf(1L to 1_500L), cancelledFallbacks)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun runUtteranceBackfill_enforcesMaxTurnsAndWallClockBudgetWithGracefulFallback() = runBlocking {
        val tempDir = java.nio.file.Files.createTempDirectory("omni-backfill-cap-test").toFile()
        try {
            fun wav(name: String) = java.io.File(tempDir, name).apply { writeText("RIFF") }
            val captures = (1..12).map { idx ->
                idx.toLong() to CapturedUtterance(idx, wav("t$idx.wav"), idx * 500L, idx * 100L)
            }

            // Case 1: Turn cap (default MAX_BACKFILL_TURNS = 8) transcribes newest 8 turns,
            // and falls back gracefully on the 4 oldest turns.
            val transcribedByCap = mutableListOf<Pair<Long, String>>()
            val fallbacksByCap = mutableListOf<Pair<Long, Long>>()
            var fakeNowMs = 1_000L
            OmniVoiceSession.runUtteranceBackfill(
                pendingBackfill = captures,
                isCancelled = { false },
                canTranscribe = { true },
                transcribe = { capture ->
                    fakeNowMs += 500L
                    "<ref>turn-${capture.turnId}</ref>"
                },
                discard = {},
                onTranscribed = { turnId, text -> transcribedByCap.add(turnId to text) },
                onFallback = { turnId, dur -> fallbacksByCap.add(turnId to dur) },
                maxTurns = OmniVoiceSession.MAX_BACKFILL_TURNS,
                maxWallMs = OmniVoiceSession.MAX_BACKFILL_WALL_MS,
                elapsedMs = { fakeNowMs },
            )
            assertEquals(8, transcribedByCap.size)
            assertEquals((12L downTo 5L).map { it to "turn-$it" }, transcribedByCap)
            assertEquals((4L downTo 1L).map { it to it * 500L }, fallbacksByCap)

            // Case 2: Wall-clock budget stops after exceeding MAX_BACKFILL_WALL_MS and falls back on remaining turns.
            val transcribedByWall = mutableListOf<Long>()
            val fallbacksByWall = mutableListOf<Long>()
            var wallClockMs = 0L
            OmniVoiceSession.runUtteranceBackfill(
                pendingBackfill = captures.take(5),
                isCancelled = { false },
                canTranscribe = { true },
                transcribe = { capture ->
                    wallClockMs += 5_000L
                    "ok-${capture.turnId}"
                },
                discard = {},
                onTranscribed = { turnId, _ -> transcribedByWall.add(turnId) },
                onFallback = { turnId, _ -> fallbacksByWall.add(turnId) },
                maxTurns = 8,
                maxWallMs = 10_000L,
                elapsedMs = { wallClockMs },
            )
            assertEquals(listOf(5L, 4L), transcribedByWall)
            assertEquals(listOf(3L, 2L, 1L), fallbacksByWall)

            // Case 3: In-flight native interrupt returns empty string and sets cancelled -> emits fallback for all turns.
            val inFlightTranscribed = mutableListOf<Long>()
            val inFlightFallbacks = mutableListOf<Long>()
            var inFlightCancelled = false
            OmniVoiceSession.runUtteranceBackfill(
                pendingBackfill = captures.take(3),
                isCancelled = { inFlightCancelled },
                canTranscribe = { true },
                transcribe = {
                    inFlightCancelled = true
                    ""
                },
                discard = {},
                onTranscribed = { turnId, _ -> inFlightTranscribed.add(turnId) },
                onFallback = { turnId, _ -> inFlightFallbacks.add(turnId) },
                elapsedMs = { 0L },
            )
            assertTrue(inFlightTranscribed.isEmpty())
            assertEquals(listOf(3L, 2L, 1L), inFlightFallbacks)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun evaluateCaptureSpeechFrame_triggersBargeInDuringInFlightAiTurnAndSkipsCameraGrab() {
        // AI is generating / between audio chunks (playing == false, so vadBargeIn == false,
        // but modelSpeakingTurnActive == true): speech onset must barge in immediately and skip camera grab!
        val midTurnBargeIn = OmniVoiceSession.evaluateCaptureSpeechFrame(
            vadBargeIn = false,
            frameHasSpeech = true,
            prevFrameHasSpeech = false,
            modelSpeakingTurnActive = true,
            bargeInPendingCommit = false,
            quietSpeechFrames = OmniVoiceSession.SPEECH_ONSET_QUIET_FRAMES,
            cameraEnabled = true,
        )
        assertTrue(midTurnBargeIn.triggerBargeIn)
        assertFalse(midTurnBargeIn.triggerSpeechOnsetCamera)
        assertEquals(9_600, midTurnBargeIn.bargeInFastFlushSamples)

        // Already pending commit: barge-in fires only once per interrupted turn.
        val alreadyPending = OmniVoiceSession.evaluateCaptureSpeechFrame(
            vadBargeIn = true,
            frameHasSpeech = true,
            prevFrameHasSpeech = false,
            modelSpeakingTurnActive = true,
            bargeInPendingCommit = true,
            quietSpeechFrames = OmniVoiceSession.SPEECH_ONSET_QUIET_FRAMES,
            cameraEnabled = true,
        )
        assertFalse(alreadyPending.triggerBargeIn)

        // Acoustic playback barge-in (vadBargeIn == true): skips redundant camera grab.
        val playbackBargeIn = OmniVoiceSession.evaluateCaptureSpeechFrame(
            vadBargeIn = true,
            frameHasSpeech = true,
            prevFrameHasSpeech = true,
            modelSpeakingTurnActive = false,
            bargeInPendingCommit = false,
            quietSpeechFrames = OmniVoiceSession.SPEECH_ONSET_QUIET_FRAMES,
            cameraEnabled = true,
        )
        assertTrue(playbackBargeIn.triggerBargeIn)
        assertFalse(playbackBargeIn.triggerSpeechOnsetCamera)

        // Idle speech onset (AI not speaking): no barge-in, normal camera grab fires!
        val idleSpeech = OmniVoiceSession.evaluateCaptureSpeechFrame(
            vadBargeIn = false,
            frameHasSpeech = true,
            prevFrameHasSpeech = false,
            modelSpeakingTurnActive = false,
            bargeInPendingCommit = false,
            quietSpeechFrames = OmniVoiceSession.SPEECH_ONSET_QUIET_FRAMES,
            cameraEnabled = true,
        )
        assertFalse(idleSpeech.triggerBargeIn)
        assertTrue(idleSpeech.triggerSpeechOnsetCamera)

        // Fast-flush target: 600ms early flush near unit start, capped at 1000ms with >=200ms post-speech.
        assertEquals(9_600, OmniVoiceSession.computeBargeInFlushTargetSamples(1_600, 9_600, 16_000))
        assertEquals(14_400, OmniVoiceSession.computeBargeInFlushTargetSamples(11_200, 9_600, 16_000))
        assertEquals(16_000, OmniVoiceSession.computeBargeInFlushTargetSamples(14_400, 9_600, 16_000))
    }

    @Test
    fun resolveDuplexMaxSliceNums_keepsNormalCameraSingleSliceAndUpgradesScreenShare() {
        assertEquals(1, OmniVoiceSession.resolveDuplexMaxSliceNums(forceScreenShareFrames = false))
        assertEquals(2, OmniVoiceSession.resolveDuplexMaxSliceNums(forceScreenShareFrames = true))
        assertEquals(
            2,
            OmniVoiceSession.resolveDuplexMaxSliceNums(forceScreenShareFrames = false, isQuickVisionPrompt = true),
        )
        assertEquals(
            2,
            OmniVoiceSession.resolveDuplexMaxSliceNums(forceScreenShareFrames = true, isQuickVisionPrompt = true),
        )
    }

    @Test
    fun duplexMediaAudio_defaultsToCallAudioWithAecAndSwitchesToMediaAudioWithEchoGuard() {
        val defaultCall = OmniVoiceSession.DuplexCall(enableVision = false)
        assertFalse(defaultCall.useMediaAudio.get())
        assertEquals(
            AudioAttributes.USAGE_VOICE_COMMUNICATION,
            OmniVoiceSession.resolveDuplexAudioUsage(defaultCall.useMediaAudio.get()),
        )
        assertTrue(OmniVoiceSession.resolveDuplexVadAecEnabled(defaultCall.useMediaAudio.get(), aecAttached = true))
        assertFalse(OmniVoiceSession.resolveDuplexVadAecEnabled(defaultCall.useMediaAudio.get(), aecAttached = false))
        assertFalse(
            OmniVoiceSession.shouldAllowPlaybackCapture(
                sdkInt = Build.VERSION_CODES.Q,
                usage = AudioAttributes.USAGE_VOICE_COMMUNICATION,
            ),
        )

        val appliedUsages = mutableListOf<Int>()
        defaultCall.audioUsageApplier = { appliedUsages.add(it) }

        // Toggling to true switches playback usage to USAGE_MEDIA and disables hardware-AEC VAD assumption.
        defaultCall.setUseMediaAudio(true)
        defaultCall.setUseMediaAudio(true) // idempotent no-op
        assertTrue(defaultCall.useMediaAudio.get())
        assertEquals(listOf(AudioAttributes.USAGE_MEDIA), appliedUsages)
        assertEquals(
            AudioAttributes.USAGE_MEDIA,
            OmniVoiceSession.resolveDuplexAudioUsage(defaultCall.useMediaAudio.get()),
        )
        assertFalse(OmniVoiceSession.resolveDuplexVadAecEnabled(defaultCall.useMediaAudio.get(), aecAttached = true))
        assertFalse(OmniVoiceSession.resolveDuplexVadAecEnabled(defaultCall.useMediaAudio.get(), aecAttached = false))
        assertTrue(
            OmniVoiceSession.shouldAllowPlaybackCapture(
                sdkInt = Build.VERSION_CODES.Q,
                usage = AudioAttributes.USAGE_MEDIA,
            ),
        )
        assertFalse(
            OmniVoiceSession.shouldAllowPlaybackCapture(
                sdkInt = Build.VERSION_CODES.P,
                usage = AudioAttributes.USAGE_MEDIA,
            ),
        )

        // Toggling back to false restores USAGE_VOICE_COMMUNICATION and re-enables AEC-aware VAD.
        defaultCall.setUseMediaAudio(false)
        assertFalse(defaultCall.useMediaAudio.get())
        assertEquals(
            listOf(AudioAttributes.USAGE_MEDIA, AudioAttributes.USAGE_VOICE_COMMUNICATION),
            appliedUsages,
        )
        assertTrue(OmniVoiceSession.resolveDuplexVadAecEnabled(defaultCall.useMediaAudio.get(), aecAttached = true))
        assertEquals(DuplexBargeInSensitivity.BALANCED, defaultCall.bargeInSensitivity)

        val highCall = OmniVoiceSession.DuplexCall(
            enableVision = false,
            bargeInSensitivity = DuplexBargeInSensitivity.HIGH,
        )
        assertEquals(DuplexBargeInSensitivity.HIGH, highCall.bargeInSensitivity)
    }

    @Test
    fun playbackQueueInterruptRejectsStaleGenerationsAndSurvivesNativeFailure() {
        val queue = OmniVoiceSession.PlaybackQueue(capacity = 4)
        val gen0 = queue.current()
        assertTrue(queue.offer(gen0, floatArrayOf(0.25f, -0.25f), 24_000, isFinal = false, nativeGeneration = 3L))
        assertTrue(queue.offer(gen0, floatArrayOf(0.5f), 24_000, isFinal = true, nativeGeneration = 3L))

        // Normal barge-in advances native generation to 4 and discards queued gen0 chunks.
        val prev = queue.interrupt { 4L }
        assertEquals(gen0.id, prev.id)
        val gen1 = queue.current()
        assertEquals(gen0.id + 1L, gen1.id)
        assertEquals(4L, gen1.firstNativeGeneration)
        assertNull(queue.poll(gen0))
        assertNull(queue.poll(gen1))

        // Stale native generation callbacks (<= 3) are dropped; gen 4 is admitted cleanly.
        assertFalse(queue.offer(gen1, floatArrayOf(0.1f), 24_000, isFinal = false, nativeGeneration = 3L))
        assertFalse(queue.offer(gen0, floatArrayOf(0.1f), 24_000, isFinal = false, nativeGeneration = 4L))
        assertTrue(queue.offer(gen1, floatArrayOf(0.75f), 24_000, isFinal = false, nativeGeneration = 4L))
        val accepted = queue.poll(gen1)
        assertEquals(0.75f, accepted?.samples?.firstOrNull())

        // Native failure (-1L) or thrown RuntimeException still discards queued packets and never regresses native floor.
        assertTrue(queue.offer(gen1, floatArrayOf(0.2f), 24_000, isFinal = false, nativeGeneration = 4L))
        queue.interrupt { -1L }
        val gen2 = queue.current()
        assertEquals(gen1.id + 1L, gen2.id)
        assertEquals(4L, gen2.firstNativeGeneration)
        assertNull(queue.poll(gen2))
        assertFalse(queue.offer(gen2, floatArrayOf(0.2f), 24_000, isFinal = false, nativeGeneration = 3L))

        assertTrue(queue.offer(gen2, floatArrayOf(0.3f), 24_000, isFinal = false, nativeGeneration = 4L))
        queue.interrupt { throw IllegalStateException("simulated JNI failure") }
        val gen3 = queue.current()
        assertEquals(gen2.id + 1L, gen3.id)
        assertEquals(4L, gen3.firstNativeGeneration)
        assertNull(queue.poll(gen3))
        assertTrue(queue.offer(gen3, floatArrayOf(0.9f), 24_000, isFinal = true, nativeGeneration = 5L))
        val recovered = queue.poll(gen3)
        assertEquals(0.9f, recovered?.samples?.firstOrNull())
        assertTrue(recovered?.isFinal == true)
    }

    @Test
    fun builtInSpeakerBargeInGuardUsesConservativeAecDuringSettleAndHardenedAecInSteadyState() {
        // Headsets/earpieces retain the AEC gate regardless of elapsed time or speaker route.
        assertTrue(
            OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
                useMediaAudio = false,
                aecAttached = true,
                builtInSpeaker = false,
                communicationSpeakerActive = false,
                playbackElapsedMs = 0L,
            ),
        )
        // Media audio or missing hardware AEC always disables the AEC gate.
        assertFalse(
            OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
                useMediaAudio = true,
                aecAttached = true,
                builtInSpeaker = false,
                communicationSpeakerActive = true,
                playbackElapsedMs = 2_000L,
            ),
        )
        assertFalse(
            OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
                useMediaAudio = false,
                aecAttached = false,
                builtInSpeaker = true,
                communicationSpeakerActive = true,
                playbackElapsedMs = 2_000L,
            ),
        )
        // Built-in speaker with unaligned communication route stays conservative for the full turn.
        assertFalse(
            OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
                useMediaAudio = false,
                aecAttached = true,
                builtInSpeaker = true,
                communicationSpeakerActive = false,
                playbackElapsedMs = 2_000L,
            ),
        )
        // Built-in speaker with aligned communication route uses conservative non-AEC only during
        // the initial HAL convergence settle window, then switches to steady-state AEC=true.
        assertFalse(
            OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
                useMediaAudio = false,
                aecAttached = true,
                builtInSpeaker = true,
                communicationSpeakerActive = true,
                playbackElapsedMs = 0L,
            ),
        )
        assertFalse(
            OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
                useMediaAudio = false,
                aecAttached = true,
                builtInSpeaker = true,
                communicationSpeakerActive = true,
                playbackElapsedMs = OmniVoiceSession.SPEAKER_AEC_SETTLE_MS - 1L,
            ),
        )
        assertTrue(
            OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
                useMediaAudio = false,
                aecAttached = true,
                builtInSpeaker = true,
                communicationSpeakerActive = true,
                playbackElapsedMs = OmniVoiceSession.SPEAKER_AEC_SETTLE_MS,
            ),
        )
        assertTrue(
            OmniVoiceSession.resolveEffectivePlaybackVadAecEnabled(
                useMediaAudio = false,
                aecAttached = true,
                builtInSpeaker = true,
                communicationSpeakerActive = true,
                playbackElapsedMs = 2_000L,
            ),
        )

        // Initial loudspeaker AEC settle grace window holds the playback level floor at 0.85f.
        assertEquals(
            OmniVoiceSession.SPEAKER_INITIAL_LEVEL_FLOOR,
            OmniVoiceSession.resolveEffectivePlaybackLevel(0.1f, builtInSpeaker = true, playbackElapsedMs = 0L),
            1e-6f,
        )
        assertEquals(
            OmniVoiceSession.SPEAKER_INITIAL_LEVEL_FLOOR,
            OmniVoiceSession.resolveEffectivePlaybackLevel(0.2f, builtInSpeaker = true, playbackElapsedMs = 740L),
            1e-6f,
        )
        assertEquals(
            0.95f,
            OmniVoiceSession.resolveEffectivePlaybackLevel(0.95f, builtInSpeaker = true, playbackElapsedMs = 400L),
            1e-6f,
        )
        assertEquals(
            0.2f,
            OmniVoiceSession.resolveEffectivePlaybackLevel(
                0.2f,
                builtInSpeaker = true,
                playbackElapsedMs = OmniVoiceSession.SPEAKER_AEC_SETTLE_MS,
            ),
            1e-6f,
        )
        assertEquals(
            0.2f,
            OmniVoiceSession.resolveEffectivePlaybackLevel(0.2f, builtInSpeaker = false, playbackElapsedMs = 100L),
            1e-6f,
        )

        // Brief micro-underruns preserve settled AEC convergence time instead of re-arming 850 ms;
        // silent pause time does not advance the settle timer, and long pauses cleanly reset it.
        assertEquals(
            5_000L,
            OmniVoiceSession.resolveResumedPlaybackStartMs(
                previousStartMs = 0L,
                pausedAtMs = 0L,
                resumedAtMs = 5_000L,
            ),
        )
        val microResumeStart = OmniVoiceSession.resolveResumedPlaybackStartMs(
            previousStartMs = 1_000L,
            pausedAtMs = 3_000L,
            resumedAtMs = 3_300L,
        )
        assertEquals(2_000L, 3_300L - microResumeStart)
        val earlyPauseResumeStart = OmniVoiceSession.resolveResumedPlaybackStartMs(
            previousStartMs = 1_000L,
            pausedAtMs = 1_300L,
            resumedAtMs = 1_600L,
        )
        assertEquals(300L, 1_600L - earlyPauseResumeStart)
        assertEquals(
            4_500L,
            OmniVoiceSession.resolveResumedPlaybackStartMs(
                previousStartMs = 1_000L,
                pausedAtMs = 3_000L,
                resumedAtMs = 4_500L,
            ),
        )

        // Echo-window peak tracks trailing 240 ms (6 slots) across afLatency and ring wrap-around.
        val ring = java.util.concurrent.atomic.AtomicIntegerArray(OmniVoiceSession.PLAYBACK_LEVEL_RING_SIZE)
        val chunk = OmniVoiceSession.PLAYBACK_LEVEL_CHUNK_FRAMES.toLong()
        ring.set(510, 0.72f.toRawBits())
        ring.set(511, 0.15f.toRawBits())
        ring.set(0, 0.05f.toRawBits())
        ring.set(1, 0.02f.toRawBits())
        // At frame corresponding to slot 514 (index 2 after wrap), slot 510 is 4 slots back (within 6-slot window).
        assertEquals(0.72f, OmniVoiceSession.computeEchoWindowPeakLevel(ring, 514L * chunk), 1e-6f)
        // Once head moves 6 slots past slot 510 (slot 516), 0.72f expires and peak drops to 0.15f (slot 511).
        assertEquals(0.15f, OmniVoiceSession.computeEchoWindowPeakLevel(ring, 516L * chunk), 1e-6f)
    }

    @Test
    fun communicationRouteCoordinatorHandlesMidCallHeadsetHotSwapAndPostTeardownImmunity() {
        var externalConnected = false
        var enableCalls = 0
        var clearCalls = 0
        val coordinator = OmniVoiceSession.CommunicationRouteCoordinator(
            hasExternalOutput = { externalConnected },
            enableSpeakerRoute = {
                enableCalls++
                true
            },
            clearSpeakerRoute = { clearCalls++ },
        )

        // Before entering communication mode, device callbacks must not touch the route.
        assertFalse(coordinator.syncCommunicationRoute(hasExternalHeadset = false))
        assertEquals(0, enableCalls)
        assertEquals(0, clearCalls)

        // Call entry on built-in speaker enables speakerphone communication route once.
        assertTrue(coordinator.enterCommunicationMode())
        assertTrue(coordinator.communicationModeActive)
        assertTrue(coordinator.communicationSpeakerActive)
        assertEquals(1, enableCalls)
        assertEquals(0, clearCalls)

        // Redundant speaker sync is idempotent.
        assertTrue(coordinator.syncCommunicationRoute(hasExternalHeadset = false))
        assertEquals(1, enableCalls)

        // Mid-call Bluetooth/wired headset attach clears speakerphone route immediately.
        externalConnected = true
        assertFalse(coordinator.syncCommunicationRoute(hasExternalHeadset = true))
        assertTrue(coordinator.communicationModeActive)
        assertFalse(coordinator.communicationSpeakerActive)
        assertEquals(1, enableCalls)
        assertEquals(1, clearCalls)

        // Redundant headset sync does not double-clear.
        assertFalse(coordinator.syncCommunicationRoute(hasExternalHeadset = true))
        assertEquals(1, clearCalls)

        // Mid-call headset detach restores speakerphone communication route.
        externalConnected = false
        assertTrue(coordinator.syncCommunicationRoute(hasExternalHeadset = false))
        assertTrue(coordinator.communicationSpeakerActive)
        assertEquals(2, enableCalls)
        assertEquals(1, clearCalls)

        // Call teardown clears speakerphone route and blocks late callbacks from re-enabling it.
        assertTrue(coordinator.exitCommunicationMode())
        assertFalse(coordinator.communicationModeActive)
        assertFalse(coordinator.communicationSpeakerActive)
        assertEquals(2, enableCalls)
        assertEquals(2, clearCalls)

        // Late main-thread AudioDeviceCallback after teardown must be ignored.
        assertFalse(coordinator.syncCommunicationRoute(hasExternalHeadset = false))
        assertFalse(coordinator.communicationModeActive)
        assertFalse(coordinator.communicationSpeakerActive)
        assertEquals(2, enableCalls)
        assertEquals(2, clearCalls)

        // Re-entering communication mode with a headset already attached keeps speakerphone off
        // until the headset is removed mid-call.
        externalConnected = true
        assertFalse(coordinator.enterCommunicationMode())
        assertTrue(coordinator.communicationModeActive)
        assertFalse(coordinator.communicationSpeakerActive)
        assertEquals(2, enableCalls)
        assertEquals(2, clearCalls)

        externalConnected = false
        assertTrue(coordinator.syncCommunicationRoute(hasExternalHeadset = false))
        assertEquals(3, enableCalls)
        assertTrue(coordinator.exitCommunicationMode())
        assertEquals(3, clearCalls)
    }

    @Test
    fun externalAudioOutputClassificationAndCachedBuiltInSpeakerResolution() {
        assertTrue(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_WIRED_HEADSET, 24))
        assertTrue(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_WIRED_HEADPHONES, 24))
        assertTrue(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_BLUETOOTH_SCO, 24))
        assertTrue(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_BLUETOOTH_A2DP, 24))
        assertTrue(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_USB_DEVICE, 24))
        assertFalse(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_USB_HEADSET, 25))
        assertTrue(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_USB_HEADSET, 26))
        assertFalse(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_HEARING_AID, 27))
        assertTrue(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_HEARING_AID, 28))
        assertFalse(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_BLE_HEADSET, 30))
        assertTrue(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_BLE_HEADSET, 31))
        assertFalse(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_BLE_SPEAKER, 30))
        assertTrue(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_BLE_SPEAKER, 31))
        assertFalse(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_BUILTIN_SPEAKER, 34))
        assertFalse(OmniVoiceSession.isExternalAudioOutputDeviceType(AudioDeviceInfo.TYPE_BUILTIN_EARPIECE, 34))

        assertTrue(
            OmniVoiceSession.resolveBuiltInSpeakerActive(
                cachedRoutedDeviceType = AudioDeviceInfo.TYPE_BUILTIN_SPEAKER,
                routedToBuiltInSpeakerFallback = false,
            ),
        )
        assertFalse(
            OmniVoiceSession.resolveBuiltInSpeakerActive(
                cachedRoutedDeviceType = AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
                routedToBuiltInSpeakerFallback = true,
            ),
        )
        assertTrue(
            OmniVoiceSession.resolveBuiltInSpeakerActive(
                cachedRoutedDeviceType = AudioDeviceInfo.TYPE_UNKNOWN,
                routedToBuiltInSpeakerFallback = true,
            ),
        )
        assertFalse(
            OmniVoiceSession.resolveBuiltInSpeakerActive(
                cachedRoutedDeviceType = AudioDeviceInfo.TYPE_UNKNOWN,
                routedToBuiltInSpeakerFallback = false,
            ),
        )
    }
}
