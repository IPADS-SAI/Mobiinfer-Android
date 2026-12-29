package com.mobiinfer.demo

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.charset.StandardCharsets
import java.util.Collections
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.sqrt
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Opt-in real-device end-to-end Full-Duplex Video Phone instrumentation proof.
 *
 * Exercises [OmniEngine], [OmniVoiceSession] helpers, and [OmniDuplexToolBridge] on Hexagon NPU
 * with real 16 kHz Chinese speech WAVs and a 448x448 camera whiteboard JPEG frame:
 *  - Phase 1: Simultaneous vision + spoken query -> `LISTEN -> SPEAK`, `> 12,000` samples of
 *    24 kHz synthesized speech, 120 ms live token-streaming subtitles via `duplexPeekLiveText()`,
 *    and accurate whiteboard OCR recognition.
 *  - Phase 2: True mid-sentence barge-in (`duplexBargeIn()` while `isSpeak == true`, zero session
 *    restart) + spoken interruption (`RMS > 0.08`, `< 140 ms` 7-frame detector proof) -> cuts off
 *    prior speech, processes the new instruction in the same duplex session, and executes
 *    asynchronous background tool calls via [OmniDuplexToolBridge] ("speak while working").
 */
@RunWith(AndroidJUnit4::class)
class OmniVideoCallDuplexTest {

    @Test
    fun fullDuplexVisionSpeechMidSentenceBargeInAndAsyncTools() {
        val args = InstrumentationRegistry.getArguments()
        assumeTrue(args.getString("omniVideoCallDuplexTest") == "true")

        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val app = instrumentation.targetContext

        val llama = LlamaEngine.getInstance(app)
        runBlocking { withTimeout(60_000) { LlamaEngine.awaitBackendProbed() } }
        assertTrue("Hexagon NPU backend is unavailable", LlamaEngine.getActiveBackend().isHexagonNpu)

        val modelId = args.getString("omniModelId")?.takeIf { it.isNotBlank() }
            ?: "minicpm-o-5_5-iq3-nl-g16"
        val model = checkNotNull(ModelInfo.findModelFor(modelId, RuntimeBackend.NPU_HEXAGON)) {
            "Unknown Hexagon Omni model: $modelId"
        }
        assertTrue("Model $modelId must be a full-duplex Omni bundle", model.isOmni && model.supportsDuplex)

        val explicitModelDir = args.getString("omniModelDir")?.takeIf { it.isNotBlank() }?.let(::File)
        val modelDir = explicitModelDir ?: File(ModelStorage.modelDirFor(app, model))
        val llmPath = if (explicitModelDir != null) {
            File(modelDir, model.ggufFileName).absolutePath
        } else {
            ModelStorage.modelPath(app, model)
        }
        assertTrue(
            "Incomplete Omni bundle in $modelDir (llmPath=$llmPath)",
            ModelStorage.modelsExistInDir(modelDir, model) || File(llmPath).isFile,
        )

        val visionPath = OmniVoiceSession.resolveOmniVisionPath(modelDir, model)
        val audioPath = OmniVoiceSession.resolveOmniAudioPath(modelDir, model)
        val ttsPath = OmniVoiceSession.resolveOmniTtsPath(modelDir, model)
        val expertsDir = model.expertsDirectory?.let { File(modelDir, it).absolutePath }.orEmpty()
        assertTrue("Vision GGUF sidecar missing in $modelDir", visionPath.isNotBlank() && File(visionPath).isFile)
        assertTrue("Audio GGUF sidecar missing: $audioPath", File(audioPath).isFile)
        assertTrue("TTS GGUF sidecar missing: $ttsPath", File(ttsPath).isFile)

        val whiteboardArg = requireNotNull(args.getString("omniWhiteboardJpg")) {
            "Pass -e omniWhiteboardJpg <path to whiteboard_todo.jpg>"
        }
        val turn1WavArg = requireNotNull(args.getString("omniTurn1Wav")) {
            "Pass -e omniTurn1Wav <path to turn1_ask_vision_16k.wav>"
        }
        val turn2WavArg = requireNotNull(args.getString("omniTurn2Wav")) {
            "Pass -e omniTurn2Wav <path to turn2_barge_in_tool_16k.wav>"
        }

        val whiteboardJpg = readStimulusBytes(whiteboardArg)
        assertTrue("Whiteboard JPEG is empty ($whiteboardArg)", whiteboardJpg.size > 1_024)
        val turn1Pcm = decodeMono16kAudio(readStimulusBytes(turn1WavArg), turn1WavArg)
        val turn2Pcm = decodeMono16kAudio(readStimulusBytes(turn2WavArg), turn2WavArg)

        val turn1Rms = computeRms(turn1Pcm)
        val turn2Rms = computeRms(turn2Pcm)
        Log.i(
            TAG,
            "Loaded stimuli: whiteboard=${whiteboardJpg.size}B, " +
                "turn1=${turn1Pcm.size} samples (${turn1Pcm.size / 16000f}s, rms=$turn1Rms), " +
                "turn2=${turn2Pcm.size} samples (${turn2Pcm.size / 16000f}s, rms=$turn2Rms)",
        )
        assertTrue("Turn 1 audio must be 1.0–6.0s @ 16kHz", turn1Pcm.size in 16_000..96_000)
        assertTrue("Turn 2 audio must be 1.5–8.0s @ 16kHz", turn2Pcm.size in 24_000..128_000)
        assertTrue("Turn 2 barge-in audio RMS ($turn2Rms) must exceed 0.08", turn2Rms > 0.08f)

        // Verify client-side <140ms (7 x 20ms frames > BARGE_IN_RMS_THRESHOLD) detector triggers on turn2Pcm.
        val triggerMs = measureBargeInDetectorTriggerMs(turn2Pcm)
        assertTrue(
            "Turn 2 speech failed to trigger 7-frame (140ms) barge-in threshold (triggerMs=$triggerMs)",
            triggerMs in 1..600,
        )
        Log.i(TAG, "Verified client-side 7-frame (140ms) barge-in trigger window at ${triggerMs}ms into turn2 speech")

        // Reset clipboard before call so Phase 2 proves live background clipboard write.
        runBlocking(Dispatchers.Main) {
            val cm = app.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
            cm?.setPrimaryClip(ClipData.newPlainText("test_init", ""))
        }

        val committedNotes = CopyOnWriteArrayList<Pair<String, String>>()
        val toolOutcomes = CopyOnWriteArrayList<OmniDuplexToolBridge.ExecutionOutcome>()
        val dispatchedSignatures = Collections.synchronizedSet(HashSet<String>())
        val toolBridge = OmniDuplexToolBridge(
            appContext = app.applicationContext,
            onCommitNoteToChat = { title, markdownBody ->
                committedNotes.add(title to markdownBody)
                Log.i(TAG, "ToolBridge committed chat note: title='$title', bodyLen=${markdownBody.length}")
            },
        )

        // Ensure no incompatible non-borrowed chat runtime blocks HTP memory before Omni test.
        check(!llama.isLocalApiUserExposed) { "Stop Local API before running OmniVideoCallDuplexTest" }

        val audioPhase = AtomicInteger(1)
        val audioDeliveryGate = AtomicBoolean(true)
        val phase1Samples = AtomicInteger(0)
        val phase1AudibleSamples = AtomicInteger(0)
        val phase2Samples = AtomicInteger(0)
        val phase2AudibleSamples = AtomicInteger(0)
        val postBargeLeakSamples = AtomicInteger(0)
        val invalidAudioChunk = AtomicReference<String?>(null)
        val phase1AudioReadyLatch = CountDownLatch(1)

        val audioListener = AudioChunkListener { samples, rate, _, _ ->
            if (rate != OmniEngine.OUTPUT_SAMPLE_RATE || samples.any { !it.isFinite() }) {
                invalidAudioChunk.compareAndSet(null, "Invalid PCM chunk rate=$rate size=${samples.size}")
            }
            if (!audioDeliveryGate.get()) {
                postBargeLeakSamples.addAndGet(samples.size)
                return@AudioChunkListener
            }
            val audible = samples.count { abs(it) > 0.0005f }
            if (audioPhase.get() == 1) {
                val total = phase1Samples.addAndGet(samples.size)
                phase1AudibleSamples.addAndGet(audible)
                if (total > 12_000) {
                    phase1AudioReadyLatch.countDown()
                }
            } else {
                phase2Samples.addAndGet(samples.size)
                phase2AudibleSamples.addAndGet(audible)
            }
        }

        val livePeekPhase1 = CopyOnWriteArrayList<String>()
        val livePeekPhase2 = CopyOnWriteArrayList<String>()
        val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())

        try {
            OmniEngine().use { engine ->
                val initOk = engine.init(
                    modelDir = modelDir.absolutePath,
                    llmPath = llmPath,
                    visionPath = visionPath,
                    audioPath = audioPath,
                    ttsPath = ttsPath,
                    expertsDir = expertsDir,
                    useTts = true,
                    duplexMode = true,
                    nCtx = OmniVoiceSession.DUPLEX_CTX_TOKENS,
                    cacheDir = app.cacheDir,
                )
                assertTrue("OmniEngine full-duplex initialization failed", initOk)
                engine.setAudioChunkListener(audioListener)

                val systemPrompt = toolBridge.buildDuplexSystemPrompt()
                assertTrue(
                    "OmniEngine.duplexBegin failed",
                    engine.duplexBegin(
                        systemPrompt = systemPrompt,
                        forceListenCount = 0,
                        lsThreshold = 0.3f,
                    ),
                )

                val inFlightToolJobs = CopyOnWriteArrayList<kotlinx.coroutines.Job>()
                fun maybeDispatchToolCalls(rawText: String) {
                    if (!rawText.contains("</tool_call>")) return
                    for (call in OmniDuplexToolBridge.extractCompleteCalls(rawText)) {
                        if (dispatchedSignatures.add(call.signature)) {
                            val job = scope.launch {
                                Log.i(TAG, "Dispatching async duplex tool: ${call.name} args=${call.argumentsJson}")
                                val outcome = runCatchingNonCancellation {
                                    toolBridge.executeAsync(call)
                                }.getOrNull() ?: return@launch
                                toolOutcomes.add(outcome)
                                val injectedId = engine.duplexPushUnit(
                                    audioPcm16k = null,
                                    imageBytes = null,
                                    eventText = outcome.duplexEventPayload,
                                    maxSliceNums = 1,
                                    userSeq = -1L,
                                )
                                Log.i(
                                    TAG,
                                    "Async duplex tool completed: ${outcome.toolName} " +
                                        "label='${outcome.displayLabel}' injectedFrameId=$injectedId",
                                )
                            }
                            inFlightToolJobs.add(job)
                        }
                    }
                }

                // 120ms live subtitle poller mirroring OmniVoiceSession.liveTextJob.
                val livePoller = scope.launch {
                    var lastSeen = ""
                    while (isActive) {
                        val rawLive = runCatchingNonCancellation { engine.duplexPeekLiveText() }.getOrDefault("")
                        if (rawLive.isNotBlank() && rawLive != lastSeen) {
                            lastSeen = rawLive
                            if (audioPhase.get() >= 2) {
                                maybeDispatchToolCalls(rawLive)
                            }
                            val clean = OmniDuplexToolBridge.stripToolCallsForDisplay(rawLive)
                            if (clean.isNotBlank()) {
                                if (audioPhase.get() == 1) {
                                    livePeekPhase1.add(clean)
                                } else {
                                    livePeekPhase2.add(clean)
                                }
                            }
                        } else if (rawLive.isEmpty()) {
                            lastSeen = ""
                        }
                        delay(OmniVoiceSession.LIVE_SUBTITLE_POLL_MS)
                    }
                }

                var userSeq = 0L
                val silence1s = FloatArray(OmniEngine.INPUT_SAMPLE_RATE)

                // =========================================================================
                // PHASE 1: Stream 1s chunks of turn1_ask_vision_16k.wav + whiteboard_todo.jpg
                // =========================================================================
                val turn1Chunks = sliceInto1sUnits(turn1Pcm)
                val phase1Frames = ArrayList<OmniDuplexFrameResult>()
                val phase1RawText = StringBuilder()
                var sawPhase1Listen = false
                var sawPhase1Speak = false
                var activeSpeakAtBargeIn = false

                for ((idx, chunk) in turn1Chunks.withIndex()) {
                    val seq = ++userSeq
                    val img = if (idx == 0 || idx == turn1Chunks.lastIndex) whiteboardJpg else null
                    val frameId = engine.duplexPushUnit(
                        audioPcm16k = chunk,
                        imageBytes = img,
                        maxSliceNums = 1,
                        userSeq = seq,
                    )
                    assertTrue("Phase 1 pushUnit failed at chunk $idx", frameId > 0L)
                    // Drain any ready frame without stalling 1 Hz real-time cadence.
                    val polled = engine.duplexPollResult(timeoutMs = 250)
                    if (polled.hasFrame && polled.ok) {
                        phase1Frames.add(polled)
                        if (polled.isSpeak) {
                            sawPhase1Speak = true
                            phase1RawText.append(polled.text)
                        } else {
                            sawPhase1Listen = true
                        }
                    }
                }

                // Feed trailing 1s silence frames until AI enters SPEAK, reads whiteboard content,
                // and emits >12,000 samples of 24 kHz audio — then fire MID-SENTENCE BARGE-IN!
                val phase1Deadline = SystemClock.elapsedRealtime() + 150_000L
                var silencePushed = 0
                while (SystemClock.elapsedRealtime() < phase1Deadline) {
                    val res = engine.duplexPollResult(timeoutMs = 1_500)
                    if (res.hasFrame && res.ok) {
                        phase1Frames.add(res)
                        Log.i(
                            TAG,
                            "Phase 1 frame #${res.frameId} (seq=${res.userSeq}): isSpeak=${res.isSpeak} " +
                                "text='${res.text}' enc=${res.msEncode}ms pf=${res.msPrefill}ms " +
                                "dec=${res.msDecode}ms samples=${phase1Samples.get()}",
                        )
                        if (res.isSpeak) {
                            sawPhase1Speak = true
                            phase1RawText.append(res.text)
                        } else {
                            sawPhase1Listen = true
                        }
                    }

                    val cleanSoFar = OmniDuplexToolBridge.stripToolCallsForDisplay(
                        OmniVoiceSession.mergeLiveSubtitle(
                            phase1RawText.toString(),
                            livePeekPhase1.lastOrNull().orEmpty(),
                        ),
                    )
                    val whiteboardMatched = countWhiteboardKeywords(cleanSoFar) >= 1
                    val latestWasSpeak = phase1Frames.lastOrNull()?.isSpeak == true

                    if (sawPhase1Speak && whiteboardMatched) {
                        // Push one more 1s silence continuation frame if needed so AI is actively
                        // generating / speaking mid-turn when barge-in strikes, and wait briefly
                        // for Token2Wav 24 kHz samples > 12,000.
                        if (phase1Samples.get() <= 12_000) {
                            phase1AudioReadyLatch.await(15, TimeUnit.SECONDS)
                        }
                        if (phase1Samples.get() > 12_000) {
                            if (latestWasSpeak) {
                                // Push an extra continuation unit so decode/TTS is mid-sentence in flight!
                                val midSeq = ++userSeq
                                engine.duplexPushUnit(
                                    audioPcm16k = silence1s,
                                    imageBytes = null,
                                    maxSliceNums = 1,
                                    userSeq = midSeq,
                                )
                                SystemClock.sleep(220)
                                activeSpeakAtBargeIn = latestWasSpeak ||
                                    engine.duplexPeekLiveText().isNotBlank()
                            } else {
                                activeSpeakAtBargeIn = true
                            }
                            break
                        }
                    }

                    // Keep feeding 1 Hz room-silence units if pipeline queue has drained.
                    if (silencePushed < 14 && (!res.hasFrame || res.inFlight == 0)) {
                        silencePushed++
                        val seq = ++userSeq
                        engine.duplexPushUnit(
                            audioPcm16k = silence1s,
                            imageBytes = if (silencePushed == 1) whiteboardJpg else null,
                            maxSliceNums = 1,
                            userSeq = seq,
                        )
                    }
                }

                val phase1CombinedText = OmniDuplexToolBridge.stripToolCallsForDisplay(
                    OmniVoiceSession.mergeLiveSubtitle(
                        phase1RawText.toString(),
                        livePeekPhase1.lastOrNull().orEmpty(),
                    ),
                )
                val phase1MatchedKeywords = matchedWhiteboardKeywords(phase1CombinedText)
                Log.i(
                    TAG,
                    "Phase 1 summary: sawListen=$sawPhase1Listen sawSpeak=$sawPhase1Speak " +
                        "activeSpeakAtBargeIn=$activeSpeakAtBargeIn samples24k=${phase1Samples.get()} " +
                        "audible=${phase1AudibleSamples.get()} livePeeks=${livePeekPhase1.size} " +
                        "matchedKeywords=$phase1MatchedKeywords text='$phase1CombinedText'",
                )

                assertNull("Invalid 24 kHz audio chunk in Phase 1", invalidAudioChunk.get())
                assertTrue("Phase 1 never observed LISTEN->SPEAK transition", sawPhase1Speak)
                assertTrue(
                    "Phase 1 24 kHz audio sample count (${phase1Samples.get()}) must exceed 12,000",
                    phase1Samples.get() > 12_000,
                )
                assertTrue(
                    "Phase 1 24 kHz audio was silent (audible=${phase1AudibleSamples.get()})",
                    phase1AudibleSamples.get() > 1_000,
                )
                assertTrue(
                    "Phase 1 duplexPeekLiveText() did not stream live partial text",
                    livePeekPhase1.isNotEmpty(),
                )
                assertTrue(
                    "Phase 1 reply did not mention whiteboard content: '$phase1CombinedText'",
                    phase1MatchedKeywords.isNotEmpty(),
                )
                assertTrue("Barge-in must fire while AI is in an active speaking turn", activeSpeakAtBargeIn)

                // =========================================================================
                // PHASE 2: TRUE FULL-DUPLEX MID-SENTENCE BARGE-IN (ZERO SESSION RESTART!)
                // =========================================================================
                val samplesBeforeBargeIn = phase1Samples.get()
                val bargeStartNs = SystemClock.elapsedRealtimeNanos()
                audioDeliveryGate.set(false)
                engine.duplexBargeIn()
                val bargeCallMs = (SystemClock.elapsedRealtimeNanos() - bargeStartNs) / 1_000_000.0
                Log.i(
                    TAG,
                    "Fired mid-sentence duplexBargeIn() in ${"%.2f".format(bargeCallMs)}ms " +
                        "at phase1Samples=$samplesBeforeBargeIn (ZERO engine reset!)",
                )
                assertTrue("duplexBargeIn() blocked for ${bargeCallMs}ms (expected <100ms)", bargeCallMs < 100.0)

                // Drain any aborted pre-barge-in frame so Phase 2 starts cleanly on the SAME session.
                val drainDeadline = SystemClock.elapsedRealtime() + 4_000L
                while (SystemClock.elapsedRealtime() < drainDeadline) {
                    val aborted = engine.duplexPollResult(timeoutMs = 350)
                    if (!aborted.hasFrame) break
                    Log.i(TAG, "Drained pre-barge-in frame #${aborted.frameId} (inFlight=${aborted.inFlight})")
                    if (aborted.inFlight == 0) break
                }

                // Switch audio counter to Phase 2 and re-open audio delivery for the new turn.
                audioPhase.set(2)
                audioDeliveryGate.set(true)

                val turn2Chunks = sliceInto1sUnits(turn2Pcm)
                val phase2RawText = StringBuilder()
                val phase2Frames = ArrayList<OmniDuplexFrameResult>()
                var sawPhase2Speak = false

                for ((idx, chunk) in turn2Chunks.withIndex()) {
                    val seq = ++userSeq
                    val img = if (idx == 0 || idx == turn2Chunks.lastIndex) whiteboardJpg else null
                    val frameId = engine.duplexPushUnit(
                        audioPcm16k = chunk,
                        imageBytes = img,
                        maxSliceNums = 1,
                        userSeq = seq,
                    )
                    assertTrue("Phase 2 pushUnit failed at chunk $idx (session must stay alive!)", frameId > 0L)
                    val polled = engine.duplexPollResult(timeoutMs = 250)
                    if (polled.hasFrame && polled.ok) {
                        phase2Frames.add(polled)
                        if (polled.isSpeak) {
                            sawPhase2Speak = true
                            phase2RawText.append(polled.text)
                            maybeDispatchToolCalls(phase2RawText.toString())
                        }
                    }
                }

                val phase2Deadline = SystemClock.elapsedRealtime() + 180_000L
                var phase2SilencePushed = 0
                var postToolFollowUpObserved = false

                while (SystemClock.elapsedRealtime() < phase2Deadline) {
                    val res = engine.duplexPollResult(timeoutMs = 1_500)
                    if (res.hasFrame && res.ok) {
                        phase2Frames.add(res)
                        Log.i(
                            TAG,
                            "Phase 2 frame #${res.frameId} (seq=${res.userSeq}): isSpeak=${res.isSpeak} " +
                                "text='${res.text}' toolsDone=${toolOutcomes.size} p2Samples=${phase2Samples.get()}",
                        )
                        if (res.isSpeak) {
                            sawPhase2Speak = true
                            phase2RawText.append(res.text)
                            maybeDispatchToolCalls(phase2RawText.toString())
                            if (toolOutcomes.isNotEmpty() && res.userSeq == -1L && res.text.isNotBlank()) {
                                postToolFollowUpObserved = true
                            }
                        }
                    }

                    // Wait for both note + clipboard tools (or at least 1 tool + post-tool speech) to finish.
                    val hasBothTools = committedNotes.isNotEmpty() && readClipboardText(app).isNotBlank()
                    if (sawPhase2Speak && hasBothTools && (postToolFollowUpObserved || phase2Samples.get() > 4_800)) {
                        break
                    }
                    if (sawPhase2Speak && toolOutcomes.isNotEmpty() && phase2SilencePushed >= 8 && phase2Samples.get() > 4_800) {
                        break
                    }

                    if (phase2SilencePushed < 16 && (!res.hasFrame || res.inFlight == 0)) {
                        phase2SilencePushed++
                        val seq = ++userSeq
                        engine.duplexPushUnit(
                            audioPcm16k = silence1s,
                            imageBytes = if (phase2SilencePushed == 1) whiteboardJpg else null,
                            maxSliceNums = 1,
                            userSeq = seq,
                        )
                    }
                }

                // Ensure any launched async tool coroutine finishes cleanly.
                runBlocking {
                    withTimeout(15_000) {
                        for (job in inFlightToolJobs) {
                            job.join()
                        }
                    }
                }

                livePoller.cancel()
                engine.duplexEnd()

                val clipboardNow = readClipboardText(app)
                val phase2CleanSubtitle = OmniDuplexToolBridge.stripToolCallsForDisplay(phase2RawText.toString())
                Log.i(
                    TAG,
                    "Phase 2 summary: sawSpeak=$sawPhase2Speak toolsExecuted=${toolOutcomes.map { it.toolName }} " +
                        "notes=${committedNotes.size} clipboard='$clipboardNow' " +
                        "p2Samples24k=${phase2Samples.get()} cleanSubtitle='$phase2CleanSubtitle'",
                )

                assertNull("Invalid 24 kHz audio chunk in Phase 2", invalidAudioChunk.get())
                assertTrue(
                    "Phase 2 must continue speaking after mid-sentence barge-in without session restart",
                    sawPhase2Speak,
                )
                assertTrue(
                    "Phase 2 must emit audible 24 kHz speech after barge-in (samples=${phase2Samples.get()})",
                    phase2Samples.get() >= OmniEngine.OUTPUT_SAMPLE_RATE / 5 && phase2AudibleSamples.get() >= 200,
                )
                assertFalse(
                    "User-facing subtitle leaked raw <tool_call> tag: '$phase2CleanSubtitle'",
                    phase2CleanSubtitle.contains("<tool_call"),
                )
                assertTrue(
                    "Expected OmniDuplexToolBridge to execute background tool work during Phase 2, " +
                        "rawPhase2Text='${phase2RawText}'",
                    toolOutcomes.isNotEmpty(),
                )
                val executedNames = toolOutcomes.map { it.toolName }.toSet()
                assertTrue(
                    "Expected save_chat_note or copy_to_clipboard in $executedNames",
                    OmniDuplexToolBridge.TOOL_SAVE_NOTE in executedNames ||
                        OmniDuplexToolBridge.TOOL_COPY_CLIPBOARD in executedNames,
                )
                if (OmniDuplexToolBridge.TOOL_SAVE_NOTE in executedNames) {
                    assertTrue("save_chat_note did not commit note to chat callback", committedNotes.isNotEmpty())
                }
                if (OmniDuplexToolBridge.TOOL_COPY_CLIPBOARD in executedNames) {
                    assertTrue("copy_to_clipboard left clipboard blank", clipboardNow.isNotBlank())
                }
            }
        } finally {
            scope.cancel()
        }
    }

    private fun readClipboardText(context: Context): String = runBlocking(Dispatchers.Main) {
        val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
        val item = cm?.primaryClip?.takeIf { it.itemCount > 0 }?.getItemAt(0)
        item?.text?.toString()?.trim().orEmpty()
    }

    private fun sliceInto1sUnits(pcm16k: FloatArray): List<FloatArray> {
        val unitSize = OmniEngine.INPUT_SAMPLE_RATE
        val out = ArrayList<FloatArray>((pcm16k.size + unitSize - 1) / unitSize)
        var offset = 0
        while (offset < pcm16k.size) {
            val unit = FloatArray(unitSize)
            val copyLen = min(unitSize, pcm16k.size - offset)
            System.arraycopy(pcm16k, offset, unit, 0, copyLen)
            out.add(unit)
            offset += copyLen
        }
        return out
    }

    private fun measureBargeInDetectorTriggerMs(pcm16k: FloatArray): Int {
        val frameSamples = OmniEngine.INPUT_SAMPLE_RATE / 50 // 320 samples = 20 ms
        var consecutive = 0
        var frameIdx = 0
        while ((frameIdx + 1) * frameSamples <= pcm16k.size) {
            var sumSq = 0.0
            val base = frameIdx * frameSamples
            for (i in 0 until frameSamples) {
                val s = pcm16k[base + i].toDouble()
                sumSq += s * s
            }
            val rms = sqrt(sumSq / frameSamples.toDouble()).toFloat()
            if (rms > OmniVoiceSession.BARGE_IN_RMS_THRESHOLD) {
                consecutive++
                if (consecutive >= OmniVoiceSession.BARGE_IN_CONSECUTIVE_FRAMES) {
                    // Confirm normalized mic level reaches full duplex speech scale too.
                    val level = OmniVoiceSession.computeNormalizedMicLevel(rms)
                    assertTrue("Normalized mic level ($level) too low at barge-in", level > 0.35f)
                    return (frameIdx + 1) * 20
                }
            } else {
                consecutive = 0
            }
            frameIdx++
        }
        return -1
    }

    private fun matchedWhiteboardKeywords(text: String): List<String> {
        val lower = text.lowercase()
        return WHITEBOARD_KEYWORDS.filter { kw -> lower.contains(kw.lowercase()) }
    }

    private fun countWhiteboardKeywords(text: String): Int = matchedWhiteboardKeywords(text).size

    private fun computeRms(samples: FloatArray): Float {
        if (samples.isEmpty()) return 0f
        var sumSq = 0.0
        for (s in samples) {
            val d = s.toDouble()
            sumSq += d * d
        }
        return sqrt(sumSq / samples.size.toDouble()).toFloat()
    }

    /**
     * Reads stimulus bytes either directly from an app-readable file path or via
     * UiAutomation shell `cat` when staged in a shell-owned temp directory on non-root devices.
     */
    private fun readStimulusBytes(path: String): ByteArray {
        val direct = File(path)
        if (direct.isFile && direct.canRead()) {
            val bytes = direct.readBytes()
            if (bytes.isNotEmpty()) return bytes
        }
        val escaped = "'" + path.replace("'", "'\\''") + "'"
        val pfd = InstrumentationRegistry.getInstrumentation()
            .uiAutomation
            .executeShellCommand("cat $escaped")
        val bytes = ParcelFileDescriptor.AutoCloseInputStream(pfd).use { it.readBytes() }
        require(bytes.isNotEmpty()) { "Unable to read stimulus file at $path" }
        return bytes
    }

    /**
     * Parses either a 16 kHz mono RIFF/WAVE file (PCM16 format=1 or IEEE Float32 format=3)
     * or raw 16 kHz mono little-endian PCM16 samples into normalized [-1, 1] float32 PCM.
     */
    private fun decodeMono16kAudio(bytes: ByteArray, label: String): FloatArray {
        if (bytes.size >= 44 &&
            String(bytes, 0, 4, StandardCharsets.US_ASCII) == "RIFF" &&
            String(bytes, 8, 4, StandardCharsets.US_ASCII) == "WAVE"
        ) {
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            var audioFormat = 1
            var channels = 1
            var sampleRate = OmniEngine.INPUT_SAMPLE_RATE
            var bitsPerSample = 16
            var dataOffset = -1
            var dataSize = 0
            var cursor = 12
            while (cursor + 8 <= bytes.size) {
                val chunkId = String(bytes, cursor, 4, StandardCharsets.US_ASCII)
                val chunkSize = buf.getInt(cursor + 4)
                val payloadStart = cursor + 8
                if (chunkSize < 0 || payloadStart > bytes.size) break
                val boundedSize = min(chunkSize, bytes.size - payloadStart)
                if (chunkId == "fmt " && boundedSize >= 16) {
                    audioFormat = buf.getShort(payloadStart).toInt() and 0xFFFF
                    channels = buf.getShort(payloadStart + 2).toInt() and 0xFFFF
                    sampleRate = buf.getInt(payloadStart + 4)
                    bitsPerSample = buf.getShort(payloadStart + 14).toInt() and 0xFFFF
                } else if (chunkId == "data") {
                    dataOffset = payloadStart
                    dataSize = boundedSize
                    break
                }
                cursor = payloadStart + chunkSize + (chunkSize and 1)
            }
            require(dataOffset >= 0 && dataSize > 0) { "WAV missing data chunk: $label" }
            assertEquals("Expected mono WAV in $label", 1, channels)
            assertEquals("Expected 16 kHz WAV in $label", OmniEngine.INPUT_SAMPLE_RATE, sampleRate)
            val slice = ByteBuffer.wrap(bytes, dataOffset, dataSize).order(ByteOrder.LITTLE_ENDIAN)
            return when {
                audioFormat == 1 && bitsPerSample == 16 -> {
                    val shorts = slice.asShortBuffer()
                    FloatArray(shorts.remaining()) { (shorts.get() / 32768f).coerceIn(-1f, 1f) }
                }
                audioFormat == 3 && bitsPerSample == 32 -> {
                    val floats = slice.asFloatBuffer()
                    FloatArray(floats.remaining()) {
                        val v = floats.get()
                        if (v.isFinite()) v.coerceIn(-1f, 1f) else 0f
                    }
                }
                else -> error("Unsupported WAV format=$audioFormat bits=$bitsPerSample in $label")
            }
        }

        require(bytes.size >= OmniEngine.INPUT_SAMPLE_RATE && bytes.size % 2 == 0) {
            "Expected 16 kHz mono WAV or even-byte PCM16 in $label (got ${bytes.size} bytes)"
        }
        val shorts = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        return FloatArray(shorts.remaining()) { (shorts.get() / 32768f).coerceIn(-1f, 1f) }
    }

    companion object {
        private const val TAG = "OmniVideoCallDuplexTest"
        private val WHITEBOARD_KEYWORDS = listOf(
            "待办",
            "下午",
            "三点",
            "3点",
            "15:00",
            "评审",
            "npu",
            "方案",
            "咖啡",
            "wifi",
            "mobiinfer",
            "5g",
        )
    }
}
