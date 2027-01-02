package com.mobiinfer.demo

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ChatReadAloudControllerTest {
    @get:Rule val files = TemporaryFolder()

    @Test
    fun toggleSwitchAndReleaseUpdateTheActiveMessage() = runBlocking {
        val setup = Setup(this)
        val controller = setup.controller
        controller.toggleSpeak(1, "First reply text.")
        assertEquals(1L, controller.speakingMessageId.value)
        assertTrue(controller.isPreparing.value)
        setup.system.entered.await()
        assertFalse(controller.isPreparing.value)
        assertEquals(listOf("First reply text."), setup.system.sentences)
        assertEquals(1.25f, setup.system.rate)
        assertNull(setup.neural.sentences)

        controller.toggleSpeak(2, "Second reply text.")
        setup.system.nextEntered.await()
        assertEquals(2L, controller.speakingMessageId.value)
        assertEquals(listOf("Second reply text."), setup.system.sentences)
        assertEquals(1, setup.system.cancelled)
        controller.toggleSpeak(2, "")
        assertNull(controller.speakingMessageId.value)
        assertFalse(controller.isPreparing.value)
        controller.release()
        assertTrue(setup.system.released && setup.neural.released)
    }

    @Test
    fun neuralSelectionAndAutoSpeakHonorPreferences() = runBlocking {
        val setup = Setup(this, ChatReadAloudEngine.VOXCPM)
        setup.controller.speakIfAutoEnabled(1, "Read this aloud.")
        assertNull(setup.controller.speakingMessageId.value)
        setup.auto = true
        setup.controller.speakIfAutoEnabled(1, "<think>private</think>Read this aloud.")
        setup.neural.entered.await()
        assertEquals(listOf("Read this aloud."), setup.neural.sentences)
        assertNull(setup.system.sentences)
        assertTrue(setup.fallbacks.isEmpty())
        setup.neural.finish.complete(Unit)
        withTimeout(1_000) {
            while (setup.controller.speakingMessageId.value != null) kotlinx.coroutines.yield()
        }
    }

    @Test
    fun missingWeightsBusyLlmAndLoadFailureFallBack() = runBlocking {
        for (reason in VoxCpmFallback.entries) {
            val setup = Setup(this, ChatReadAloudEngine.VOXCPM)
            setup.neural.failure = VoxCpmUnavailable(reason)
            setup.controller.toggleSpeak(8, "Read this aloud.")
            setup.system.entered.await()
            assertEquals(listOf(reason), setup.fallbacks)
            assertEquals(listOf("Read this aloud."), setup.system.sentences)
            assertEquals(8L, setup.controller.speakingMessageId.value)
            setup.controller.stop()
            assertNull(setup.controller.speakingMessageId.value)
        }
    }

    @Test
    fun streamingOverlapsSynthesisAndPlaybackAndDeletesAllFilesOnCancellation() = runBlocking {
        val directory = files.newFolder()
        val firstPlaying = CompletableDeferred<Unit>()
        val fourthSynthesizing = CompletableDeferred<Unit>()
        val played = mutableListOf<String>()
        val job = launch {
            streamReadAloudSentences(
                directory,
                listOf("first", "second", "third", "fourth", "fifth"),
                synthesize = { sentence, file ->
                    file.writeText(sentence)
                    if (sentence == "second") firstPlaying.await()
                    if (sentence == "fourth") fourthSynthesizing.complete(Unit)
                },
                play = { wav ->
                    played += wav.readText()
                    firstPlaying.complete(Unit)
                    awaitCancellation()
                },
            )
        }
        withTimeout(1_000) { fourthSynthesizing.await() }
        assertEquals(listOf("first"), played)
        assertEquals(4, directory.listFiles()?.size)
        job.cancelAndJoin()
        assertTrue(directory.listFiles()?.isEmpty() == true)
    }

    @Test
    fun streamingDeletesPlayedFilesAndCleansUpOnSynthesisFailure() = runBlocking {
        val directory = files.newFolder()
        val firstPlayed = CompletableDeferred<File>()
        val failure = runCatching {
            streamReadAloudSentences(
                directory,
                listOf("first", "second", "bad"),
                synthesize = { sentence, wav ->
                    wav.writeText(sentence)
                    if (sentence == "bad") {
                        firstPlayed.await()
                        error("Failed synthesis")
                    }
                },
                play = { wav -> firstPlayed.complete(wav) },
            )
        }.exceptionOrNull()
        assertEquals("Failed synthesis", failure?.message)
        assertFalse(firstPlayed.await().exists())
        assertTrue(directory.listFiles()?.isEmpty() == true)
    }

    @Test
    fun audioFocusGrantsAbandonsDeniesAndCancelsOnLossOrStop() = runBlocking {
        var abandoned = 0
        var denied = 0
        var bodyRan = false
        val granted = ChatSpeechAudioFocus { { abandoned++ } }
        granted.play({ denied++ }) { bodyRan = true }
        assertTrue(bodyRan)
        assertEquals(0, denied)
        assertEquals(1, abandoned)

        bodyRan = false
        val refused = ChatSpeechAudioFocus { null }
        refused.play({ denied++ }) { bodyRan = true }
        assertFalse(bodyRan)
        assertEquals(1, denied)

        var triggerLoss: (() -> Unit)? = null
        val enteredLoss = CompletableDeferred<Unit>()
        val lossFocus = ChatSpeechAudioFocus { onLoss ->
            triggerLoss = onLoss
            { abandoned++ }
        }
        val lossJob = launch {
            lossFocus.play({ denied++ }) {
                enteredLoss.complete(Unit)
                awaitCancellation()
            }
        }
        enteredLoss.await()
        triggerLoss!!.invoke()
        lossJob.join()
        assertTrue(lossJob.isCancelled)
        assertEquals(2, abandoned)

        val enteredStop = CompletableDeferred<Unit>()
        val stopFocus = ChatSpeechAudioFocus { { abandoned++ } }
        val stopJob = launch {
            stopFocus.play({ denied++ }) {
                enteredStop.complete(Unit)
                awaitCancellation()
            }
        }
        enteredStop.await()
        stopFocus.stop()
        stopJob.join()
        assertTrue(stopJob.isCancelled)
        assertEquals(3, abandoned)
    }

    @Test
    fun staticAudioTrackDrainHandlesStallUnsignedHeadDelayedStartAndCancellation() = runBlocking {
        // 1. Stalls 1 frame short on Qualcomm HAL with speed > 1.0 -> exits cleanly after expectedDuration + stagnationGrace.
        var clockMs = 0L
        var head = 0
        awaitStaticAudioTrackDrain(
            totalFrames = 48_000L,
            sampleRate = 48_000,
            playbackRate = 1.25f, // expected = 800ms
            readHeadPosition = { head },
            nowMs = { clockMs },
            sleepMs = { dt ->
                clockMs += dt
                head = minOf(47_999, (clockMs * 60).toInt())
            },
            pollIntervalMs = 10L,
            stagnationGraceMs = 150L,
            maxOverrunMs = 3_000L,
        )
        assertTrue("Expected graceful exit near 950ms, was $clockMs", clockMs in 900L..1_050L)

        // 2. Delayed HAL startup: head is still advancing at expectedDuration -> does NOT clip early.
        clockMs = 0L
        head = 0
        awaitStaticAudioTrackDrain(
            totalFrames = 24_000L,
            sampleRate = 48_000,
            playbackRate = 1.0f, // expected = 500ms
            readHeadPosition = { head },
            nowMs = { clockMs },
            sleepMs = { dt ->
                clockMs += dt
                if (clockMs >= 300L) {
                    head = ((clockMs - 300L) * 48).toInt()
                }
            },
            pollIntervalMs = 10L,
            stagnationGraceMs = 150L,
            maxOverrunMs = 3_000L,
        )
        assertTrue("Expected full playback to 24000 frames, got $head at ${clockMs}ms", head >= 24_000)
        assertTrue("Expected completion around 800ms, got $clockMs", clockMs in 790L..850L)

        // 3. Unsigned 32-bit head with sign bit set (negative Int) is masked, never treated as < totalFrames.
        clockMs = 0L
        var sleeps = 0
        awaitStaticAudioTrackDrain(
            totalFrames = 10_000L,
            sampleRate = 48_000,
            playbackRate = 1.0f,
            readHeadPosition = { Int.MIN_VALUE },
            nowMs = { clockMs },
            sleepMs = { sleeps++ },
        )
        assertEquals(0, sleeps)

        // 4. Cancellation mid-drain propagates CancellationException promptly.
        val startedDrain = CompletableDeferred<Unit>()
        val drainJob = launch {
            awaitStaticAudioTrackDrain(
                totalFrames = 48_000L,
                sampleRate = 48_000,
                playbackRate = 1.0f,
                readHeadPosition = { 0 },
                sleepMs = {
                    startedDrain.complete(Unit)
                    awaitCancellation()
                },
            )
        }
        startedDrain.await()
        drainJob.cancelAndJoin()
        assertTrue(drainJob.isCancelled)
    }

    private class Setup(scope: CoroutineScope, engine: ChatReadAloudEngine = ChatReadAloudEngine.SYSTEM) {
        val system = FakeSpeaker()
        val neural = FakeSpeaker()
        val fallbacks = mutableListOf<VoxCpmFallback>()
        var auto = false
        val controller = ChatReadAloudController(
            scope, system, neural, { engine }, { auto }, { 1.25f }, "Code.", "Table.",
            { fallbacks += it }, { error(it) }, "Playback failed",
        )
    }

    private class FakeSpeaker : ChatReadAloudSpeaker {
        val entered = CompletableDeferred<Unit>()
        val nextEntered = CompletableDeferred<Unit>()
        val finish = CompletableDeferred<Unit>()
        var sentences: List<String>? = null
        var rate = 0f
        var cancelled = 0
        var released = false
        var failure: VoxCpmUnavailable? = null

        override suspend fun speak(
            sentences: List<String>,
            speechRate: Float,
            onStarted: () -> Unit,
            onFinished: () -> Unit,
            onError: (String) -> Unit,
        ) {
            failure?.let { throw it }
            this.sentences = sentences
            rate = speechRate
            onStarted()
            if (!entered.complete(Unit)) nextEntered.complete(Unit)
            try {
                finish.await()
                onFinished()
            } catch (e: kotlinx.coroutines.CancellationException) {
                cancelled++
                throw e
            }
        }

        override fun stop() = Unit

        override fun release() {
            released = true
        }
    }
}
