package com.mobiinfer.demo

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import androidx.annotation.ChecksSdkIntAtLeast
import android.media.AudioDeviceInfo
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.media.audiofx.NoiseSuppressor
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.widget.Toast
import com.mobiinfer.demo.imagegen.MemoryBudget
import com.mobiinfer.demo.model.ExternalMoEPackage
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.File
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.CountDownLatch
import java.util.concurrent.ConcurrentSkipListMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicIntegerArray
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.atomic.AtomicReferenceArray
import java.util.concurrent.locks.LockSupport
import kotlin.math.log10
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** Owns a single warm Omni runtime, simplex microphone turns, 1 Hz live full-duplex calls, and 24 kHz reply playback. */
internal class OmniVoiceSession(
    stopDispatcher: CoroutineDispatcher = Dispatchers.IO,
) {
    class Turn(val reply: Boolean) {
        val held = AtomicBoolean(true)
        val discarded = AtomicBoolean(false)

        /** Called once capture has stopped and the gesture still controls sending or discarding. */
        suspend fun awaitReleaseAfterCapture(onRecordingLimit: suspend () -> Unit) {
            if (held.get() && !discarded.get()) onRecordingLimit()
            while (held.get()) delay(20)
        }
    }

    class DuplexCall(
        val enableVision: Boolean,
        val systemPrompt: String = DUPLEX_PROMPT,
        val toolBridge: OmniDuplexToolBridge? = null,
        val frameProvider: (suspend () -> OmniDuplexImage?)? = null,
        val onConnecting: () -> Unit = {},
        val onInitStage: (Int) -> Unit = {},
        val onListening: (latencyMs: Int?) -> Unit = {},
        val onSpeaking: (partialTurn: DuplexTranscriptTurn, latencyMs: Int) -> Unit = { _, _ -> },
        val onBargeIn: () -> Unit = {},
        val onTurnCommitted: (replyText: String) -> Unit = {},
        val onToolRunning: (toolName: String) -> Unit = {},
        val onToolCompleted: (toolName: String, displayLabel: String, chatSummary: String) -> Unit = { _, _, _ -> },
        val onAudioLevels: (micLevel: Float, aiLevel: Float, userSpeaking: Boolean, aiSpeaking: Boolean) -> Unit = { _, _, _, _ -> },
        val recentFrameProvider: (() -> OmniDuplexImage?)? = null,
        val adaptiveVisionPending: (() -> Boolean)? = null,
        val forceAdaptiveFrame: (() -> Unit)? = null,
        val quickFrameProvider: (suspend () -> OmniDuplexImage?)? = null,
        val onTranscriptTurn: ((DuplexTranscriptTurn) -> Unit)? = null,
        val onTranscriptTool: ((Long?, OmniDuplexToolBridge.ExecutionOutcome) -> Unit)? = null,
        val onQuickPromptRejected: (Long, Boolean) -> Unit = { _, _ -> },
        val onVisionFrameSynced: (frameSeq: Long, encodeMs: Int, inFlight: Int) -> Unit = { _, _, _ -> },
        val firstTurnId: Long = 1L,
        val onPerfStats: (String, Int) -> Unit = { _, _ -> },
        val forceScreenShareFrames: Boolean = false,
        val onVisionCostMs: (Long) -> Unit = {},
        val onCallEnded: () -> Unit = {},
        val onUserTurnTranscribed: (turnId: Long, transcript: String) -> Unit = { _, _ -> },
        val onUserTurnBackfillFallback: (turnId: Long, durationMs: Long) -> Unit = { _, _ -> },
        val onBackfillStateChanged: (Boolean) -> Unit = {},
        val initialUseMediaAudio: Boolean = false,
        val bargeInSensitivity: DuplexBargeInSensitivity = DuplexBargeInSensitivity.BALANCED,
    ) {
        val active = AtomicBoolean(true)
        private val toolTurns = LinkedHashMap<Long, OmniDuplexToolBridge.Turn>()
        val focusPaused = AtomicBoolean(false)
        val micMuted = AtomicBoolean(false)
        val useMediaAudio = AtomicBoolean(initialUseMediaAudio)

        @Volatile
        internal var audioUsageApplier: ((Int) -> Unit)? = null

        fun setUseMediaAudio(enabled: Boolean) {
            if (useMediaAudio.getAndSet(enabled) != enabled) {
                audioUsageApplier?.invoke(resolveDuplexAudioUsage(enabled))
            }
        }

        @Synchronized
        fun toolTurn(id: Long, explicitUserText: String = ""): OmniDuplexToolBridge.Turn =
            toolTurns.getOrPut(id) {
                if (toolTurns.size >= 16) toolTurns.remove(toolTurns.keys.first())
                OmniDuplexToolBridge.Turn(active::get, explicitUserText)
            }

        fun isMicSuppressed(): Boolean = micMuted.get() || focusPaused.get()
        val cameraEnabled = AtomicBoolean(enableVision)
        val visionRefreshRequested = AtomicBoolean(enableVision)
        val micGen = AtomicLong(0L)
        val camGen = AtomicLong(0L)
        val videoFrames = OmniVideoFrameCoalescer()
        val manualPromptQueue = Channel<QuickPrompt>(capacity = 4)

        @Volatile
        internal var visionEnabler: ((String) -> Boolean)? = null

        @Volatile
        internal var fastUpgradedVision = false
            private set

        internal suspend fun enableVision(path: String, model: ModelInfo): Boolean = withContext(Dispatchers.IO) {
            val enable = visionEnabler ?: return@withContext false
            if (!active.get() || !enable(path) || !active.get() || visionEnabler !== enable) {
                return@withContext false
            }
            fastUpgradedVision = model.isFastDuplexVisionPath(path)
            true
        }

        fun setMicMuted(muted: Boolean) {
            if (micMuted.getAndSet(muted) != muted) {
                micGen.incrementAndGet()
            }
        }

        fun setCameraEnabled(enabled: Boolean) {
            if (cameraEnabled.getAndSet(enabled) != enabled) {
                bumpCameraGeneration()
                if (!enabled) {
                    visionRefreshRequested.set(false)
                }
            }
        }

        fun bumpCameraGeneration(): Long =
            camGen.incrementAndGet().also(videoFrames::advanceGeneration)

        /** Publish a native vision completion on the main thread for the current camera generation. */
        internal fun publishVisionCompletion(
            result: OmniDuplexFrameResult,
            submittedGeneration: Long,
        ): Int? {
            if (!active.get() || !cameraEnabled.get() || submittedGeneration != camGen.get() ||
                !result.ok || result.userSeq <= 0L
            ) return null

            val encodeMs = result.msEncode.takeIf { it.isFinite() && it > 0.0 } ?: 0.0
            val prefillMs = result.msPrefill.takeIf { it.isFinite() && it > 0.0 } ?: 0.0
            val totalVisionCost = (encodeMs + prefillMs).roundToInt()
            onVisionCostMs(totalVisionCost.toLong())
            onVisionFrameSynced(result.userSeq, encodeMs.roundToInt(), result.inFlight.coerceAtLeast(0))
            return totalVisionCost
        }

        fun requestVisionRefresh() {
            if (cameraEnabled.get()) {
                forceAdaptiveFrame?.invoke()
                visionRefreshRequested.set(true)
            }
        }

        fun sendQuickPrompt(
            text: String,
            label: String = "",
            requiresVision: Boolean = false,
            requestId: Long = 0,
            toolOutcome: OmniDuplexToolBridge.ExecutionOutcome? = null,
            explicitUserText: String = "",
        ): Boolean {
            val clean = text.trim()
            if (clean.isEmpty() || !active.get()) return false
            return manualPromptQueue.trySend(QuickPrompt(clean, label, requiresVision, requestId, toolOutcome, explicitUserText)).isSuccess
        }
    }

    data class QuickPrompt(
        val text: String,
        val label: String,
        val requiresVision: Boolean,
        val requestId: Long,
        val toolOutcome: OmniDuplexToolBridge.ExecutionOutcome?,
        val explicitUserText: String = "",
    )

    data class DuplexTranscriptTurn(
        val id: Long,
        val reply: String,
        val promptLabel: String,
        val video: Boolean,
        val interrupted: Boolean,
        val dispatchedTools: Set<String>,
        val requestId: Long,
        val userSpeechDurationMs: Long = 0L,
        val explicitUserText: String = "",
    )

    internal class DuplexTranscript(firstTurnId: Long = 1L) {
        var turnId = firstTurnId
            private set
        var promptLabel = ""
        var video = false
        var requestId = 0L
        var explicitUserText = ""

        fun snapshot(
            reply: String,
            interrupted: Boolean,
            dispatchedTools: Set<String> = emptySet(),
        ): DuplexTranscriptTurn =
            DuplexTranscriptTurn(turnId, reply, promptLabel, video, interrupted, dispatchedTools, requestId,
                explicitUserText = explicitUserText)

        fun finish(
            expectedId: Long,
            reply: String,
            interrupted: Boolean,
            dispatchedTools: Set<String> = emptySet(),
        ): DuplexTranscriptTurn? {
            if (expectedId != turnId || (reply.isBlank() && promptLabel.isBlank() && dispatchedTools.isEmpty())) {
                return null
            }
            return snapshot(reply.trim(), interrupted, dispatchedTools).also {
                turnId++
                promptLabel = ""
                explicitUserText = ""
                requestId = 0
            }
        }
    }

    internal class CapturedAudioUnit(capacity: Int) {
        val samples = FloatArray(capacity)
        var sampleCount = 0
        var micGen = 0L
        var capturedAtMs = 0L
        var speechEpoch = 0L
        var mutedAtCapture = false
        var hasSpeech = false
        var isBargeIn = false

        fun appendFrame(frame: FloatArray, start: Int = 0): Int {
            val count = minOf(frame.size - start, samples.size - sampleCount)
            frame.copyInto(samples, destinationOffset = sampleCount, startIndex = start, endIndex = start + count)
            sampleCount += count
            return count
        }
    }

    internal class CaptureUnitPool(queueCapacity: Int, unitSamples: Int) {
        // The capture coroutine borrows one slot. The submitter and channel can hold queueCapacity + 1.
        private val free = AtomicReferenceArray(Array(queueCapacity + 2) { CapturedAudioUnit(unitSamples) })

        fun acquire(): CapturedAudioUnit {
            for (index in 0 until free.length()) {
                val unit = free.get(index) ?: continue
                // Only the capture coroutine removes slots. Returns publish into empty slots.
                free.set(index, null)
                unit.sampleCount = 0
                unit.isBargeIn = false
                return unit
            }
            error("No duplex capture buffer available")
        }

        fun recycle(unit: CapturedAudioUnit) {
            for (index in 0 until free.length()) {
                if (free.compareAndSet(index, null, unit)) return
            }
            error("Duplex capture buffer returned twice")
        }
    }

    private sealed interface Command {
        data class Simplex(val turn: Turn) : Command
        data class Duplex(val call: DuplexCall) : Command
    }

    private val commands = Channel<Command>(capacity = 1)
    private val sessionSupervisor = SupervisorJob()
    private val sessionScope = CoroutineScope(stopDispatcher + sessionSupervisor)
    private val activeStopJob = AtomicReference<Job?>(null)
    private val activePlayback = AtomicReference<VoicePlayback?>(null)
    private val activeEngine = AtomicReference<OmniEngine?>(null)
    private val engineStopLock = Any()
    private val activeDuplexCall = AtomicReference<DuplexCall?>(null)
    private val backfillCancelled = AtomicBoolean(false)
    private val backfillingOnly = AtomicBoolean(false)
    private val activeBackfillJob = AtomicReference<Job?>(null)

    internal val isSessionScopeActive: Boolean get() = sessionSupervisor.isActive

    val isBackfillingOnly: Boolean get() = backfillingOnly.get()

    internal fun attachActiveEngineForTest(engine: OmniEngine?) {
        activeEngine.set(engine)
    }

    internal fun closeSessionScope() {
        activeStopJob.getAndSet(null)?.cancel()
        sessionSupervisor.cancel()
    }

    fun cancelBackfill() {
        backfillCancelled.set(true)
        activeBackfillJob.get()?.cancel()
        activeEngine.get()?.cancelTranscribe()
    }

    fun enqueue(turn: Turn): Boolean = commands.trySend(Command.Simplex(turn)).isSuccess

    fun enqueueDuplex(call: DuplexCall): Boolean = commands.trySend(Command.Duplex(call)).isSuccess

    fun sendQuickPrompt(text: String): Boolean =
        activeDuplexCall.get()?.sendQuickPrompt(text) == true

    fun stopDuplexCall() {
        activeDuplexCall.get()?.active?.set(false)
        activePlayback.get()?.setEnabled(false)
    }

    fun stop() {
        activeDuplexCall.get()?.active?.set(false)
        cancelBackfill()
        activePlayback.get()?.setEnabled(false)
        val engine = activeEngine.get()
        if (engine != null && sessionSupervisor.isActive) {
            val job = sessionScope.launch {
                synchronized(engineStopLock) {
                    if (activeEngine.get() === engine) engine.requestStop()
                }
            }
            activeStopJob.getAndSet(job)?.cancel()
        } else {
            closeSessionScope()
        }
        commands.cancel()
    }

    suspend fun run(
        context: Context,
        model: ModelInfo,
        transcribeReplies: Boolean,
        startInDuplexWithVision: Boolean = false,
        heldTurn: Turn? = null,
        onReady: () -> Unit,
        onProcessing: () -> Unit,
        onShort: () -> Unit,
        onPlaybackError: () -> Unit,
        onResult: (text: String, transcript: String?) -> Unit,
        onMicLevel: ((Float) -> Unit)? = null,
        onRecordingLimit: (() -> Unit)? = null,
        beforeAcquireEngine: (suspend () -> Unit)? = null,
        onNoSpeech: () -> Unit = {
            Toast.makeText(context, R.string.omni_voice_no_speech, Toast.LENGTH_SHORT).show()
        },
    ) = withContext(Dispatchers.IO) {
        suspend fun awaitRelease(turn: Turn) {
            turn.awaitReleaseAfterCapture {
                if (onRecordingLimit != null) withContext(Dispatchers.Main) {
                    if (turn.held.get() && !turn.discarded.get()) onRecordingLimit()
                }
            }
        }

        val heldPcm = heldTurn?.let { turn ->
            val recording = capture(turn, onMicLevel)
            awaitRelease(turn)
            if (turn.discarded.get()) return@withContext
            if (isShortRecording(recording.heldSamples)) {
                withContext(Dispatchers.Main) { onShort() }
                return@withContext
            }
            withContext(Dispatchers.Main) { onProcessing() }
            recording.pcm
        }
        model.requireActivation(context)
        val directory = File(ModelStorage.modelDirFor(context, model))
        requireModelFiles(context, directory, model, requireVision = heldTurn == null)
        val llmPath = ModelStorage.modelPath(context, model)
        val audioPath = resolveOmniAudioPath(directory, model)
        val ttsPath = resolveOmniTtsPath(directory, model)
        val visionPath = when {
            heldTurn != null -> ""
            startInDuplexWithVision -> resolveOmniVisionPath(directory, model)
            else -> ModelStorage.resolveEffectiveMmprojPath(directory, model).orEmpty()
        }
        val isFastQ8DuplexVision = model.isFastDuplexVisionPath(visionPath)
        val expertsDir = model.expertsDirectory?.let { File(directory, it).absolutePath }.orEmpty()

        val isolateLlm = ModelStorage.needsIsolatedOmniDraftSearch(directory, model)
        try {
            val arbitration = arbitrateOmniLaunch(
                context = context,
                model = model,
                hasVision = heldTurn == null && startInDuplexWithVision && visionPath.isNotEmpty(),
                duplexMode = heldTurn == null && startInDuplexWithVision,
                allowBorrowResidentLlm = !isolateLlm,
            )
            var hyperOsDmaBufCapped = arbitration.memoryWindow.hyperOsDmaBufCapped
            beforeAcquireEngine?.invoke()
            withBorrowedOrExclusiveLlm(context, model, allowBorrow = !isolateLlm) {
                currentCoroutineContext().ensureActive()
                val sessionContext = currentCoroutineContext()
                val mainHandler = Handler(Looper.getMainLooper())
                val playback = VoicePlayback(
                    appContext = context.applicationContext,
                    sessionActive = { sessionContext.isActive },
                ) { error ->
                    Log.e(TAG, "Omni audio playback failed", error)
                    mainHandler.post { if (sessionContext.isActive) onPlaybackError() }
                }
                val engine = OmniEngine()
                activeEngine.set(engine)
                activePlayback.set(playback)
                var currentDuplexLoaded = false
                var currentVisionLoaded = false
                var currentTtsLoaded = false
                var engineWasReady = false
                var currentPromptCache: String? = null
                try {
                    fun ensureEngineMode(duplexMode: Boolean, wantVision: Boolean, useTts: Boolean) {
                        val effectiveVision = if (wantVision && visionPath.isNotEmpty()) visionPath else ""
                        val needVision = effectiveVision.isNotEmpty()
                        val promptCache = if (useTts) OmniVoicePresetRegistry.selectedOverride(context, directory, model) else null
                        if (engine.isInitialized && currentDuplexLoaded == duplexMode &&
                            currentVisionLoaded == needVision && currentTtsLoaded == useTts &&
                            currentPromptCache == promptCache
                        ) {
                            return
                        }
                        ModelPrefsStore.syncKvCachePrecisionPrefFile(context)
                        val initialized = initOmniEngine(
                            engine = engine,
                            context = context,
                            directory = directory,
                            model = model,
                            isolateLlm = isolateLlm,
                            llmPath = llmPath,
                            visionPath = effectiveVision,
                            audioPath = audioPath,
                            ttsPath = ttsPath,
                            expertsDir = expertsDir,
                            duplexMode = duplexMode,
                            useTts = useTts,
                            nCtx = if (duplexMode) DUPLEX_CTX_TOKENS else SIMPLEX_CTX_TOKENS,
                            promptCache = promptCache,
                            hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                        )
                        if (!initialized) {
                            if (!engineWasReady) {
                                throw OmniInitException(readProcMemAvailableMiB(), needVision, hyperOsDmaBufCapped)
                            }
                            error("Omni model initialization failed")
                        }
                        engineWasReady = true
                        engine.setAudioChunkListener(playback)
                        currentDuplexLoaded = duplexMode
                        currentVisionLoaded = needVision
                        currentTtsLoaded = useTts
                        currentPromptCache = promptCache
                    }

                    suspend fun processSimplex(turn: Turn, pcm: FloatArray, speakReply: Boolean) {
                        val transcript = if (!turn.reply || transcribeReplies) {
                            sanitizeHeldTranscript(decode(engine, TRANSCRIBE_PROMPT, pcm, allowBlank = true))
                        } else {
                            null
                        }
                        if (transcript?.isBlank() == true) {
                            withContext(Dispatchers.Main) { onNoSpeech() }
                            return
                        }
                        val text = if (turn.reply) {
                            playback.setEnabled(speakReply)
                            decode(
                                engine,
                                REPLY_PROMPT,
                                pcm = pcm.takeIf { transcript == null },
                                inputText = transcript.orEmpty(),
                                speak = speakReply,
                            )
                        } else {
                            checkNotNull(transcript)
                        }
                        withContext(Dispatchers.Main) { onResult(text, transcript) }
                    }

                    currentCoroutineContext().ensureActive()
                    ensureEngineMode(
                        duplexMode = heldTurn == null && startInDuplexWithVision,
                        wantVision = heldTurn == null && startInDuplexWithVision && visionPath.isNotEmpty(),
                        useTts = needsVoiceTts(duplexMode = heldTurn == null && startInDuplexWithVision, spokenReply = false),
                    )
                    if (heldTurn != null && heldPcm != null) {
                        processSimplex(heldTurn, heldPcm, speakReply = false)
                        return@withBorrowedOrExclusiveLlm
                    }
                    withContext(Dispatchers.Main) { onReady() }

                    for (cmd in commands) {
                        when (cmd) {
                            is Command.Simplex -> {
                                val turn = cmd.turn
                                playback.setEnabled(false)
                                playback.discardQueuedAudio()
                                playback.setAudioUsage(AudioAttributes.USAGE_MEDIA)
                                val recording = capture(turn, onMicLevel)
                                awaitRelease(turn)
                                if (!turn.discarded.get() && !isShortRecording(recording.heldSamples)) {
                                    withContext(Dispatchers.Main) { onProcessing() }
                                    ensureEngineMode(
                                        duplexMode = false,
                                        wantVision = false,
                                        useTts = needsVoiceTts(duplexMode = false, spokenReply = turn.reply),
                                    )
                                    processSimplex(turn, recording.pcm, speakReply = turn.reply)
                                } else if (!turn.discarded.get()) {
                                    withContext(Dispatchers.Main) { onShort() }
                                }
                                withContext(Dispatchers.Main) { onReady() }
                            }

                            is Command.Duplex -> {
                                val call = cmd.call
                                if (call.active.get()) {
                                    activeDuplexCall.set(call)
                                    try {
                                        withContext(Dispatchers.Main) { call.onConnecting() }
                                        playback.setEnabled(false)
                                        playback.discardQueuedAudio()
                                        playback.setAudioUsage(resolveDuplexAudioUsage(call.useMediaAudio.get()))
                                        val initialUnderruns = playback.audioUnderruns
                                        val perfStatsEmitted = AtomicBoolean(false)
                                        val emitPerfStatsOnce = {
                                            if (perfStatsEmitted.compareAndSet(false, true)) {
                                                call.onPerfStats(
                                                    engine.getSessionPerfStats(),
                                                    playback.audioUnderruns - initialUnderruns,
                                                )
                                            }
                                        }
                                        val wantDuplexVision = visionPath.isNotEmpty()
                                        val upgradeArbitration = arbitrateInSessionUpgrade(
                                            context = context,
                                            model = model,
                                            hasVision = wantDuplexVision,
                                            duplexMode = true,
                                        )
                                        hyperOsDmaBufCapped = upgradeArbitration.memoryWindow.hyperOsDmaBufCapped
                                        ensureEngineMode(
                                            duplexMode = true,
                                            wantVision = wantDuplexVision,
                                            useTts = true,
                                        )
                                        try {
                                            executeDuplexCall(
                                                context = context,
                                                engine = engine,
                                                playback = playback,
                                                call = call,
                                                fastDuplexVision1Hz = isFastQ8DuplexVision && wantDuplexVision,
                                                hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                                                emitPerfStatsOnce = emitPerfStatsOnce,
                                            )
                                        } finally {
                                            emitPerfStatsOnce()
                                        }
                                    } finally {
                                        call.active.set(false)
                                        activeDuplexCall.compareAndSet(call, null)
                                        playback.setEnabled(false)
                                        playback.discardQueuedAudio()
                                    }
                                }
                                withContext(Dispatchers.Main) { onReady() }
                            }
                        }
                    }
                } finally {
                    activeDuplexCall.set(null)
                    playback.setEnabled(false)
                    engine.setAudioChunkListener(null)
                    try {
                        engine.close()
                    } finally {
                        synchronized(engineStopLock) { activeEngine.compareAndSet(engine, null) }
                        activePlayback.compareAndSet(playback, null)
                        playback.close()
                    }
                }
            }
        } finally {
            closeSessionScope()
        }
    }

    /** Standalone full-duplex call. An empty vision path initializes the audio-only runtime. */
    suspend fun runDuplexCall(
        context: Context,
        model: ModelInfo,
        call: DuplexCall,
        visionPath: String,
        foregroundServiceMs: Long = 0,
        onPlaybackError: () -> Unit = {},
    ) = withContext(Dispatchers.IO) {
        val validateStart = SystemClock.elapsedRealtime()
        withContext(Dispatchers.Main) { call.onInitStage(R.string.omni_vc_connect_checking) }
        model.requireActivation(context)
        val directory = File(ModelStorage.modelDirFor(context, model))
        requireModelFiles(context, directory, model, requireVision = visionPath.isNotEmpty())
        val llmPath = ModelStorage.modelPath(context, model)
        val audioPath = resolveOmniAudioPath(directory, model)
        val ttsPath = resolveOmniTtsPath(directory, model)
        val isFastQ8DuplexVision = model.isFastDuplexVisionPath(visionPath)
        val expertsDir = model.expertsDirectory?.let { File(directory, it).absolutePath }.orEmpty()

        val stageStart = SystemClock.elapsedRealtime()
        val validateMs = stageStart - validateStart
        val logCallEntry = {
            Log.i(TAG, "Omni call entry fgs_ms=$foregroundServiceMs validate_ms=$validateMs " +
                "stage_ms=${SystemClock.elapsedRealtime() - stageStart}")
            Unit
        }
        val sessionJob = checkNotNull(currentCoroutineContext()[Job])
        val released = CountDownLatch(1)
        HtpLifecycleDefenseManager.registerOmniSession {
            call.active.set(false)
            sessionJob.cancel()
            activeEngine.get()?.requestStop()
            released.await()
        }
        try {
            val isolateLlm = ModelStorage.needsIsolatedOmniDraftSearch(directory, model)
            val arbitration = arbitrateOmniLaunch(
                context = context,
                model = model,
                hasVision = visionPath.isNotEmpty(),
                duplexMode = true,
                allowBorrowResidentLlm = !isolateLlm,
            )
            val hyperOsDmaBufCapped = arbitration.memoryWindow.hyperOsDmaBufCapped
            withBorrowedOrExclusiveLlm(
                context, model, preserveWarmOmni = true, allowBorrow = !isolateLlm,
            ) { borrowed ->
                currentCoroutineContext().ensureActive()
                val sessionContext = currentCoroutineContext()
                val mainHandler = Handler(Looper.getMainLooper())
                val playbackFailed = AtomicBoolean(false)
                val preferences = ModelPrefsStore.prefs(context)
                val key = WarmSessionKey(
                    model.id, OmniVoicePresetRegistry.getSelectedPresetId(preferences),
                    duplexMode = true, visionEnabled = visionPath.isNotEmpty(), isolateLlm = isolateLlm,
                )
                if (borrowed) OmniWarmSessions.evictAndAwait()
                val (warmGeneration, warmEngine) = OmniWarmSessions.begin(key)
                val engine = warmEngine ?: run {
                    OmniWarmSessions.awaitDisposal()
                    OmniEngine()
                }
                val playback = VoicePlayback(
                    appContext = context.applicationContext,
                    sessionActive = { sessionContext.isActive },
                    initialUsage = resolveDuplexAudioUsage(call.useMediaAudio.get()),
                ) { error ->
                    playbackFailed.set(true)
                    Log.e(TAG, "Omni duplex audio playback failed", error)
                    mainHandler.post { if (sessionContext.isActive) onPlaybackError() }
                }
                var cleanEnd = false
                val perfStatsEmitted = AtomicBoolean(false)
                val emitPerfStatsOnce = {
                    if (perfStatsEmitted.compareAndSet(false, true)) {
                        call.onPerfStats(engine.getSessionPerfStats(), playback.audioUnderruns)
                    }
                }
                activeEngine.set(engine)
                activePlayback.set(playback)
                activeDuplexCall.set(call)
                try {
                    withContext(Dispatchers.Main) {
                        call.onConnecting()
                        call.onInitStage(R.string.omni_vc_connect_loading)
                    }
                    ModelPrefsStore.syncKvCachePrecisionPrefFile(context)
                    if (warmEngine != null) logCallEntry()
                    val initialized = warmEngine != null || initOmniEngine(
                        engine = engine,
                        context = context,
                        directory = directory,
                        model = model,
                        isolateLlm = isolateLlm,
                        llmPath = llmPath,
                        visionPath = visionPath,
                        audioPath = audioPath,
                        ttsPath = ttsPath,
                        expertsDir = expertsDir,
                        duplexMode = true,
                        nCtx = DUPLEX_CTX_TOKENS,
                        promptCache = OmniVoicePresetRegistry.selectedOverride(context, directory, model),
                        hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                        onStaged = logCallEntry,
                    )
                    if (!initialized) {
                        throw OmniInitException(readProcMemAvailableMiB(), visionPath.isNotEmpty(), hyperOsDmaBufCapped)
                    }
                    engine.setAudioChunkListener(playback)
                    cleanEnd = executeDuplexCall(
                        context = context,
                        engine = engine,
                        playback = playback,
                        call = call,
                        fastDuplexVision1Hz = isFastQ8DuplexVision && visionPath.isNotEmpty(),
                        hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                        emitPerfStatsOnce = emitPerfStatsOnce,
                    )
                } finally {
                    call.active.set(false)
                    activeDuplexCall.compareAndSet(call, null)
                    playback.setEnabled(false)
                    engine.setAudioChunkListener(null)
                    try {
                        emitPerfStatsOnce()
                    } finally {
                        synchronized(engineStopLock) { activeEngine.compareAndSet(engine, null) }
                        activePlayback.compareAndSet(playback, null)
                        var retained = false
                        try {
                            playback.close()
                            if (cleanEnd && !borrowed && !playbackFailed.get() && sessionContext.isActive &&
                                OmniVoicePresetRegistry.getSelectedPresetId(preferences) == key.voicePresetId &&
                                engine.isRestartable
                            ) {
                                // The engine retains its private sidecar view for the lifetime of the warm entry.
                                retained = OmniWarmSessions.offer(engine, key, warmGeneration)
                            }
                        } finally {
                            if (!retained) engine.close()
                        }
                    }
                }
            }
        } finally {
            released.countDown()
            HtpLifecycleDefenseManager.unregisterOmniSession()
            closeSessionScope()
        }
    }

    private fun initOmniEngine(
        engine: OmniEngine,
        context: Context,
        directory: File,
        model: ModelInfo,
        isolateLlm: Boolean,
        llmPath: String,
        visionPath: String,
        audioPath: String,
        ttsPath: String,
        expertsDir: String,
        duplexMode: Boolean,
        nCtx: Int,
        promptCache: String?,
        useTts: Boolean = true,
        hyperOsDmaBufCapped: Boolean = LlamaEngine.isHyperOsDmaBufCapped(),
        onStaged: () -> Unit = {},
    ): Boolean {
        val tts = File(ttsPath)
        val audio = audioPath.takeIf(String::isNotEmpty)?.let(::File)
        val vision = visionPath.takeIf(String::isNotEmpty)?.let(::File)
        val token2wavSource = if (ModelStorage.supportsSharedOmniSidecars(model)) {
            checkNotNull(ModelStorage.resolveOmniToken2WavDir(directory, model))
        } else null
        val view = ModelStorage.prepareOmniSidecarView(
            context.cacheDir, directory, model, tts, isolateLlm, audio, vision,
            token2wavSource = token2wavSource,
        )
        fun stagedPath(source: File?, componentDir: String, originalPath: String): String =
            if (view != null && source != null && !source.startsWith(directory)) {
                File(view, "$componentDir/${source.name}").absolutePath
            } else {
                originalPath
            }
        val nativeLlm = if (isolateLlm) File(checkNotNull(view), model.ggufFileName).absolutePath else llmPath
        var initialized = false
        try {
            val effectivePromptCache = if (view != null && promptCache != null) {
                val source = checkNotNull(token2wavSource)
                val staged = File(view, checkNotNull(model.token2wavDir))
                OmniVoicePresetRegistry.stagePromptCache(source, staged, File(promptCache)).absolutePath
            } else promptCache
            onStaged()
            initialized = engine.init(
                modelDir = (view ?: directory).absolutePath,
                llmPath = nativeLlm,
                visionPath = stagedPath(vision, "vision", visionPath),
                audioPath = stagedPath(audio, "audio", audioPath),
                ttsPath = view?.let { File(it, "tts/${tts.name}").absolutePath } ?: ttsPath,
                expertsDir = expertsDir,
                useTts = useTts,
                duplexMode = duplexMode,
                nCtx = nCtx,
                cacheDir = context.cacheDir,
                promptCache = effectivePromptCache,
                sidecarView = view,
                hyperOsDmaBufCapped = hyperOsDmaBufCapped,
            )
            return initialized
        } finally {
            if (!initialized && view != null) ModelStorage.deleteDirectoryTreeSafe(view)
        }
    }

    private fun requireModelFiles(context: Context, directory: File, model: ModelInfo, requireVision: Boolean) {
        ModelStorage.ensureDigestCacheLoaded(context)
        val weights = model.weights
        val projector = model.projector
        val filesToCheck = if (!requireVision && weights is ExternalMoEPackage && projector != null) {
            // Scope the optional projector to file validation. Keep the original model
            // identity for activation, paths and the resident LLM borrow.
            val projectorRelativePath = model.localBundleDir
                ?.takeUnless { it.isEmpty() || it == "." }
                ?.let { "$it/${projector.path}" } ?: projector.path
            model.copy(
                variant = model.variant.copy(packages = model.variant.packages.map {
                    if (it === weights) weights.copy(projector = projector.copy(optional = true)) else it
                }),
                localFiles = model.localFiles.filterNot { it.path == projectorRelativePath },
            )
        } else {
            model
        }
        val exists = if (filesToCheck.isLocal || filesToCheck.extraFiles.isNotEmpty()) {
            ModelStorage.modelsExist(context, filesToCheck) && ModelStorage.modelsExistInDir(directory, filesToCheck)
        } else {
            ModelStorage.modelsExistInDir(directory, filesToCheck)
        }
        check(exists) {
            "Required Omni model files are missing"
        }
    }

    internal class OmniArbitrationException(
        val decision: EngineCapabilityArbitrator.ArbitrationDecision,
    ) : IllegalStateException(
        "Omni session blocked by capability arbitration: ${decision.formatDiagnosticSummary()}",
    )

    internal class OmniInitException(
        val availableMiB: Long,
        val hasVision: Boolean,
        val hyperOsDmaBufCapped: Boolean = false,
        val requiredBorrowHeadroomMiB: Long =
            EngineCapabilityArbitrator.omniBorrowBaseHeadroomMiB(
                hasVision = hasVision,
                hyperOsDmaBufCapped = hyperOsDmaBufCapped,
            ),
    ) : IllegalStateException("Omni model initialization failed") {
        // Unified with C++ omni_borrow_base_headroom_mib (tools/omni/omni-impl.h).
        val underBorrowHeadroom: Boolean = availableMiB in 1L until requiredBorrowHeadroomMiB
    }

    private suspend fun arbitrateOmniLaunch(
        context: Context,
        model: ModelInfo,
        hasVision: Boolean,
        duplexMode: Boolean,
        allowBorrowResidentLlm: Boolean,
    ): EngineCapabilityArbitrator.ArbitrationDecision = arbitrateOmniStart(
        model = model,
        hasVision = hasVision,
        duplexMode = duplexMode,
        allowBorrowResidentLlm = allowBorrowResidentLlm,
        awaitCapabilities = { EngineCapabilityArbitrator.awaitRuntimeCapabilities(context) },
        sampleMemory = { EngineCapabilityArbitrator.sampleLiveMemory(context) },
        snapshotStacks = { EngineCapabilityArbitrator.snapshotActiveStacks() },
        evictIdlePeers = { targets -> evictIdleOmniPeers(targets) },
    )

    private suspend fun withBorrowedOrExclusiveLlm(
        context: Context,
        model: ModelInfo,
        preserveWarmOmni: Boolean = false,
        allowBorrow: Boolean = true,
        block: suspend (borrowed: Boolean) -> Unit,
    ) = DualStackArbitrator.withLlmLease(
        isTargetLlmMoe = model.expertsDirectory != null,
        memAvailableBytes = { MemoryBudget.availableBytes(context) },
        exclusive = true,
        preserveWarmOmni = preserveWarmOmni,
    ) {
        val llama = LlamaEngine.getInstanceOrNull()
        suspend fun unloadChatIfLoaded() {
            if (llama == null) return
            check(!llama.isLocalApiUserExposed) { "Stop the Local API before starting Omni" }
            if (llama.isLoadedForImageArbitration() || llama.activeLocalServerPorts().isNotEmpty()) {
                llama.unloadModel()
                check(!llama.isLoadedForImageArbitration() && llama.activeLocalServerPorts().isEmpty()) {
                    "The existing chat runtime did not unload"
                }
            }
        }

        if (llama == null || !allowBorrow) {
            unloadChatIfLoaded()
            block(false)
        } else {
            val lowMemoryRetry = llama.withBorrowedResidentLlm(model) { canBorrow ->
                if (!canBorrow) unloadChatIfLoaded()
                try {
                    // nativeInit discovers the leased runtime by model path and runs native reclaim.
                    block(canBorrow)
                    false
                } catch (failure: OmniInitException) {
                    currentCoroutineContext().ensureActive()
                    // JNI reports a zero handle for all init failures. Retry only when RAM
                    // pressure and an active borrow make unloading chat a meaningful recovery.
                    if (!canBorrow || !failure.underBorrowHeadroom) throw failure
                    Log.w(TAG, "Omni borrow init failed with ${failure.availableMiB} MiB available; retrying standalone")
                    true
                }
            }
            if (lowMemoryRetry) {
                // Exit the borrow lease before unloading the chat runtime.
                currentCoroutineContext().ensureActive()
                unloadChatIfLoaded()
                block(false)
            }
        }
    }

    @SuppressLint("MissingPermission")
    private suspend fun executeDuplexCall(
        context: Context,
        engine: OmniEngine,
        playback: VoicePlayback,
        call: DuplexCall,
        fastDuplexVision1Hz: Boolean,
        hyperOsDmaBufCapped: Boolean = false,
        emitPerfStatsOnce: () -> Unit = {},
    ): Boolean {
        if (!call.active.get()) return false
        currentCoroutineContext().ensureActive()
        backfillCancelled.set(false)
        backfillingOnly.set(false)
        withContext(Dispatchers.Main) { call.onInitStage(R.string.omni_vc_connect_audio) }
        val effectivePrompt = call.toolBridge?.buildDuplexSystemPrompt()?.takeIf { call.systemPrompt == DUPLEX_PROMPT }
            ?: call.systemPrompt.ifBlank { DEFAULT_DUPLEX_SYSTEM_PROMPT }
        check(engine.duplexBegin(
            systemPrompt = effectivePrompt,
            forceListenCount = 0,
            lsThreshold = 0.3f,
        )) { "Could not start the full-duplex runtime" }

        val audioManager = context.getSystemService(AudioManager::class.java)
        val focusLost = AtomicBoolean(false)
        val initialUseMediaAudio = call.useMediaAudio.get()
        val initialAudioUsage = resolveDuplexAudioUsage(initialUseMediaAudio)
        playback.setAudioUsage(initialAudioUsage)
        val focus = DuplexAudioFocusGuard(
            context,
            onPermanentLoss = {
                focusLost.set(true)
                call.active.set(false)
            },
            onTransientPause = {
                call.focusPaused.set(true)
                call.micGen.incrementAndGet()
                playback.setEnabled(false)
            },
            onDuck = { ducked ->
                if (ducked) {
                    call.focusPaused.set(true)
                    call.micGen.incrementAndGet()
                    playback.setEnabled(false)
                }
            },
            onFocusRegained = {
                call.focusPaused.set(false)
                call.micGen.incrementAndGet()
                if (call.active.get()) playback.setEnabled(true)
            },
            audioUsage = initialAudioUsage,
        )
        val utterances = runCatchingNonCancellation { DuplexUtteranceRecorder(context.cacheDir) }.getOrNull()
        val retainedUtterances = LinkedHashMap<Long, CapturedUtterance>()
        val callOk: Boolean
        val teardownOk: Boolean
        try {
            var enteredCommunicationMode = false
            try {
                check(focus.request()) { "Could not acquire call audio focus" }
                if (!initialUseMediaAudio) {
                    enteredCommunicationMode = runCatchingNonCancellation {
                        audioManager?.mode = AudioManager.MODE_IN_COMMUNICATION
                        true
                    }.onFailure { Log.w(TAG, "Could not enter communication audio mode", it) }.getOrDefault(false)
                }
                try {
                    call.visionEnabler = engine::enableVision
                    call.audioUsageApplier = playback::setAudioUsage
                    playback.setAudioUsage(resolveDuplexAudioUsage(call.useMediaAudio.get()))
                    callOk = executeDuplexAudio(
                        engine, playback, call, fastDuplexVision1Hz, hyperOsDmaBufCapped, utterances, retainedUtterances,
                    )
                } finally {
                    call.audioUsageApplier = null
                    call.visionEnabler = null
                }
            } finally {
                try {
                    teardownOk = engine.duplexEnd()
                } finally {
                    focus.release()
                    if (enteredCommunicationMode) {
                        runCatchingNonCancellation { audioManager?.mode = AudioManager.MODE_NORMAL }
                            .onFailure { Log.w(TAG, "Could not restore audio mode", it) }
                    }
                }
            }
            // Capture duplex perf counters BEFORE offline post-call WAV transcription resets session state.
            emitPerfStatsOnce()
            withContext(NonCancellable + Dispatchers.Main) { call.onCallEnded() }

            val pendingBackfill = synchronized(retainedUtterances) { retainedUtterances.entries.map { it.key to it.value } }
            val canTranscribe = callOk && teardownOk && !focusLost.get() &&
                engine.isRestartable && !backfillCancelled.get()
            if (pendingBackfill.isNotEmpty() && canTranscribe) {
                transcribeRetainedUtterances(engine, call, utterances, pendingBackfill) { turnId ->
                    synchronized(retainedUtterances) { retainedUtterances.remove(turnId) }
                }
            }
        } finally {
            try {
                // Cancellation can arrive before the ASR child enters its own cleanup.
                val remaining = synchronized(retainedUtterances) { retainedUtterances.entries.map { it.key to it.value } }
                emitBackfillFallbacks(call, utterances, remaining)
            } finally {
                utterances?.clearAll()
            }
        }
        return callOk && teardownOk && !focusLost.get()
    }

    private suspend fun emitBackfillFallbacks(
        call: DuplexCall,
        utterances: DuplexUtteranceRecorder?,
        pendingBackfill: List<Pair<Long, CapturedUtterance>>,
    ) {
        for ((turnId, capture) in pendingBackfill.asReversed()) {
            utterances?.discardTurn(capture.turnId)
            withContext(NonCancellable + Dispatchers.Main) {
                call.onUserTurnBackfillFallback(turnId, capture.durationMs)
            }
        }
    }

    private suspend fun transcribeRetainedUtterances(
        engine: OmniEngine,
        call: DuplexCall,
        utterances: DuplexUtteranceRecorder?,
        pendingBackfill: List<Pair<Long, CapturedUtterance>>,
        onResolved: (Long) -> Unit,
    ) {
        backfillingOnly.set(true)
        try {
            withContext(Dispatchers.Main) { call.onBackfillStateChanged(true) }
            coroutineScope {
                val job = launch(Dispatchers.IO) {
                    runUtteranceBackfill(
                        pendingBackfill = pendingBackfill,
                        isCancelled = { backfillCancelled.get() || !isActive },
                        canTranscribe = { engine.isRestartable },
                        transcribe = { capture ->
                            engine.transcribeWav(capture.wavFile, TRANSCRIBE_PROMPT, maxTokens = 96)
                        },
                        discard = { utterances?.discardTurn(it) },
                        onTranscribed = { turnId, clean ->
                            withContext(NonCancellable + Dispatchers.Main) {
                                onResolved(turnId)
                                call.onUserTurnTranscribed(turnId, clean)
                            }
                        },
                        onFallback = { turnId, durationMs ->
                            withContext(NonCancellable + Dispatchers.Main) {
                                onResolved(turnId)
                                call.onUserTurnBackfillFallback(turnId, durationMs)
                            }
                        },
                    )
                }
                activeBackfillJob.set(job)
                try {
                    job.join()
                } finally {
                    activeBackfillJob.compareAndSet(job, null)
                }
            }
        } finally {
            activeBackfillJob.set(null)
            backfillingOnly.set(false)
            withContext(NonCancellable + Dispatchers.Main) { call.onBackfillStateChanged(false) }
        }
    }

    private suspend fun executeDuplexAudio(
        engine: OmniEngine,
        playback: VoicePlayback,
        call: DuplexCall,
        fastDuplexVision1Hz: Boolean,
        hyperOsDmaBufCapped: Boolean,
        utterances: DuplexUtteranceRecorder?,
        retainedUtterances: MutableMap<Long, CapturedUtterance>,
    ): Boolean {
        if (!call.active.get()) return false
        currentCoroutineContext().ensureActive()
        val rate = OmniEngine.INPUT_SAMPLE_RATE
        val encoding = AudioFormat.ENCODING_PCM_FLOAT
        val minBuffer = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, encoding)
        check(minBuffer > 0) { "Could not allocate a microphone recording buffer" }
        val bufferBytes = maxOf(minBuffer, rate * Float.SIZE_BYTES)
        val useMediaAudioAtStart = call.useMediaAudio.get()
        val recorder = buildDuplexRecorder(
            rate = rate,
            encoding = encoding,
            bufferBytes = bufferBytes,
            preferVoiceCommunication = !useMediaAudioAtStart,
        )
        val aec = if (!useMediaAudioAtStart) {
            runCatchingNonCancellation {
                if (AcousticEchoCanceler.isAvailable()) {
                    AcousticEchoCanceler.create(recorder.audioSessionId)?.apply { enabled = true }
                } else {
                    null
                }
            }.onFailure { Log.w(TAG, "AcousticEchoCanceler unavailable", it) }.getOrNull()
        } else {
            null
        }
        val ns = runCatchingNonCancellation {
            if (NoiseSuppressor.isAvailable()) {
                NoiseSuppressor.create(recorder.audioSessionId)?.apply { enabled = true }
            } else {
                null
            }
        }.onFailure { Log.w(TAG, "NoiseSuppressor unavailable", it) }.getOrNull()
        val aecAttached = runCatchingNonCancellation { aec?.enabled == true }.getOrDefault(false) ||
            recorder.audioSource == MediaRecorder.AudioSource.VOICE_COMMUNICATION

        val queueCapacity = 4
        val unitPool = CaptureUnitPool(queueCapacity, rate)
        val unitChannel = Channel<CapturedAudioUnit>(queueCapacity, onUndeliveredElement = unitPool::recycle)
        val modelSpeakingTurnActive = AtomicBoolean(false)
        val nativeFailed = AtomicBoolean(false)
        val pendingUnitsInEngine = AtomicInteger(0)
        val lastKnownInFlight = AtomicInteger(0)
        val latestSubmittedFrame = AtomicLong(0)
        val firstTranscriptFrame = AtomicLong(0)
        val visionSeqCounter = AtomicLong(0L)
        val submittedVisionGenerations = ConcurrentSkipListMap<Long, Long>()
        val lastVisionPushElapsedMs = AtomicLong(0L)
        val lastVisionCostMs = AtomicInteger(0)
        val prioritizingQuickPrompt = AtomicBoolean(false)

        val lastLatencyMs = AtomicInteger(0)
        val lastEmittedSubtitle = AtomicReference("")
        val micPeak = MicLevelPeak()
        val latestUserSpeaking = AtomicBoolean(false)
        val transcript = DuplexTranscript(call.firstTurnId).apply { video = call.cameraEnabled.get() }
        val replyBuilder = StringBuilder()
        val toolNames = HashSet<String>()
        val dispatchedTools = HashSet<String>()
        val replyLock = Any()
        val trailingSilence = DuplexTrailingSilence()
        val pendingSpeech = OmniPendingSpeech(rate)
        val speechEpoch = AtomicLong()
        var trailingMicGeneration = -1L
        val silence = FloatArray(rate)

        // Serialize admission with native submissions and completion bookkeeping. A queued unit can
        // already be decoding before the live-text or playback callbacks mark the turn as speaking.
        fun isSpeakingOrDecoding(nowMs: Long): Boolean =
            pendingUnitsInEngine.get() > 0 || lastKnownInFlight.get() > 0 ||
                modelSpeakingTurnActive.get() || playback.isAiSpeaking(nowMs)

        fun pushDuplexUnitTracked(
            audioPcm16k: FloatArray?,
            image: OmniDuplexImage?,
            eventText: String = "",
            maxSliceNums: Int = 1,
            userSeq: Long = 0L,
            cameraGeneration: Long = call.camGen.get(),
            audioSampleCount: Int = audioPcm16k?.size ?: 0,
            retryOnBackpressure: Boolean = false,
            visionCapturedElapsedMs: Long = 0L,
        ): Long = synchronized(replyLock) {
            if (!call.active.get()) return@synchronized 0L
            val hasVision = image != null && userSeq > 0L
            if (hasVision) {
                submittedVisionGenerations[userSeq] = cameraGeneration
                // Bound bookkeeping even if native cancels frames without returning results.
                if (submittedVisionGenerations.size > 16) submittedVisionGenerations.pollFirstEntry()
            }
            pendingUnitsInEngine.incrementAndGet()
            val frameId = try {
                engine.duplexPushImageUnit(
                    audioPcm16k = audioPcm16k,
                    image = image,
                    eventText = eventText,
                    maxSliceNums = maxSliceNums,
                    userSeq = userSeq,
                    audioSampleCount = audioSampleCount,
                )
            } catch (t: Throwable) {
                if (hasVision) submittedVisionGenerations.remove(userSeq)
                decrementFloorZero(pendingUnitsInEngine)
                throw t
            }
            if (frameId <= 0L) {
                if (call.active.get() && (!retryOnBackpressure || pendingUnitsInEngine.get() == 1)) {
                    nativeFailed.set(true)
                }
                if (hasVision) submittedVisionGenerations.remove(userSeq)
                decrementFloorZero(pendingUnitsInEngine)
            } else {
                latestSubmittedFrame.updateAndGet { maxOf(it, frameId) }
                lastKnownInFlight.incrementAndGet()
                if (hasVision && cameraGeneration == call.camGen.get() && call.cameraEnabled.get()) {
                    val acceptedMs = resolveVisionPushTimestampMs(
                        capturedAtMs = visionCapturedElapsedMs,
                        enqueueElapsedMs = SystemClock.elapsedRealtime(),
                    )
                    lastVisionPushElapsedMs.updateAndGet { prev -> maxOf(prev, acceptedMs) }
                }
            }
            frameId
        }

        // Called under replyLock, both from the mic producer and after native completion.
        fun submitPendingSpeech() {
            if (!pendingSpeech.pending || !call.active.get() || prioritizingQuickPrompt.get()) return
            val accepted = pendingSpeech.trySubmit(
                SystemClock.elapsedRealtime(), call.micGen.get(), call.isMicSuppressed(), pendingUnitsInEngine.get(),
            ) { pcm, count ->
                pushDuplexUnitTracked(
                    audioPcm16k = pcm, image = null, audioSampleCount = count, retryOnBackpressure = true,
                ) > 0L
            }
            if (!accepted && !pendingSpeech.pending) trailingSilence.clear()
        }

        fun submitTrailingSilence() {
            if (pendingSpeech.pending) return
            if (!call.active.get() || prioritizingQuickPrompt.get()) return
            if (trailingMicGeneration != call.micGen.get() || call.isMicSuppressed()) {
                trailingSilence.clear()
                return
            }
            trailingSilence.trySubmit(pendingUnitsInEngine.get()) { samples ->
                pushDuplexUnitTracked(
                    audioPcm16k = silence,
                    image = null,
                    audioSampleCount = samples,
                    retryOnBackpressure = true,
                ) > 0L
            }
        }

        // Call under replyLock immediately before submitting. Camera changes invalidate the slot
        // independently of capture and submission, including when a provider is suspended.
        fun offerVideoFrame(
            frame: OmniVideoFrameCoalescer.Frame?,
            now: Long,
            forced: Boolean,
            prioritizeSpeech: Boolean = false,
            forEvent: Boolean = false,
        ): OmniVideoFrameCoalescer.Frame? {
            if (frame == null || !call.cameraEnabled.get()) return null
            val busy = isSpeakingOrDecoding(now)
            val hasCapacity = forEvent || (!pendingSpeech.pending && pendingUnitsInEngine.get() < 2)
            return call.videoFrames.offer(frame, now, busy || prioritizeSpeech, forced, hasCapacity)
                ?.takeIf { forced || !busy }
                ?.takeIf { it.generation == call.camGen.get() && call.cameraEnabled.get() }
        }

        fun pushVideoOnly(frame: OmniVideoFrameCoalescer.Frame, useEnqueueTimestamp: Boolean = false) {
            if (frame.generation != call.camGen.get() || !call.cameraEnabled.get()) return
            pushDuplexUnitTracked(
                audioPcm16k = null,
                image = frame.image,
                maxSliceNums = resolveDuplexMaxSliceNums(
                    forceScreenShareFrames = call.forceScreenShareFrames,
                    hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                ),
                userSeq = visionSeqCounter.incrementAndGet(),
                cameraGeneration = frame.generation,
                visionCapturedElapsedMs = if (useEnqueueTimestamp) 0L else frame.capturedAtMs,
            )
        }

        fun drainPendingInput() = synchronized(replyLock) {
            submitPendingSpeech()
            if (pendingSpeech.pending) return@synchronized
            if (!call.active.get() || !call.cameraEnabled.get() ||
                prioritizingQuickPrompt.get() || latestUserSpeaking.get()
            ) return@synchronized
            val now = SystemClock.elapsedRealtime()
            val frame = call.videoFrames.drain(now, isSpeakingOrDecoding(now)) ?: return@synchronized
            // Deferred coalesced frames were buffered while the engine or AI playback was busy;
            // stamp enqueue time so cooldown is not backdated into an immediate follow-up push.
            pushVideoOnly(frame, useEnqueueTimestamp = true)
        }

        fun finishTurn(expectedId: Long, interrupted: Boolean): DuplexTranscriptTurn? =
            synchronized(replyLock) {
                if (expectedId != transcript.turnId) return@synchronized null
                val lastLive = lastEmittedSubtitle.getAndSet("")
                val clean = OmniDuplexToolBridge.stripToolCallsForDisplay(replyBuilder.toString())
                replyBuilder.clear()
                dispatchedTools.clear()
                val reply = if (clean.isBlank() || (interrupted && lastLive.startsWith(clean))) lastLive else clean
                transcript.finish(expectedId, reply, interrupted, toolNames.toSet())
                    .also { toolNames.clear() }
            }

        suspend fun publishTurn(turn: DuplexTranscriptTurn?) {
            if (turn == null) return
            val liveDurationMs = utterances?.currentDurationMs(turn.id.toInt()) ?: 0L
            val capture = utterances?.finishTurn(turn.id.toInt())
            val retainForBackfill = capture != null &&
                turn.reply.isNotBlank() &&
                turn.promptLabel.isBlank() &&
                turn.explicitUserText.isBlank()
            if (retainForBackfill) {
                synchronized(retainedUtterances) { retainedUtterances[turn.id] = capture }
            } else {
                utterances?.discardTurn(turn.id.toInt())
            }
            withContext(Dispatchers.Main.immediate) {
                val callback = call.onTranscriptTurn
                if (callback != null) callback(turn.copy(userSpeechDurationMs = capture?.durationMs ?: 0L))
                else if (turn.reply.isNotBlank()) call.onTurnCommitted(turn.reply)
                if (capture == null && liveDurationMs > 0L &&
                    turn.reply.isNotBlank() && turn.promptLabel.isBlank() && turn.explicitUserText.isBlank()
                ) {
                    call.onUserTurnBackfillFallback(turn.id, liveDurationMs)
                }
            }
        }

        fun showPartialReply(reply: String, latencyMs: Int, turnId: Long) {
            val partialTurn = synchronized(replyLock) {
                if (transcript.turnId != turnId) return
                transcript.snapshot(reply, interrupted = true)
                    .copy(userSpeechDurationMs = utterances?.currentDurationMs(turnId.toInt()) ?: 0L)
            }
            call.onSpeaking(partialTurn, latencyMs)
        }

        suspend fun commitPendingReplyIfAny(interrupted: Boolean) {
            val id = synchronized(replyLock) { transcript.turnId }
            publishTurn(finishTurn(id, interrupted))
        }

        try {
            recorder.startRecording()
            check(recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) { "Could not start microphone recording" }
            playback.setEnabled(!call.focusPaused.get())
            withContext(Dispatchers.Main) { call.onListening(null) }

            coroutineScope {
                val toolSupervisor = SupervisorJob(currentCoroutineContext()[Job])
                val toolScope = CoroutineScope(Dispatchers.IO + toolSupervisor)

                fun dispatchNewToolCalls(
                    candidateText: String,
                    turnId: Long,
                    spokenForFallback: String = candidateText,
                    allowIncompleteFallback: Boolean = false,
                ) {
                    val bridge = call.toolBridge ?: return
                    val completedCalls = completedToolCallsForDispatch(candidateText)
                    val newToolCalls = ArrayList<OmniDuplexToolBridge.ParsedCall>(1)
                    val claims = synchronized(replyLock) {
                        if (transcript.turnId != turnId) return
                        for (parsed in completedCalls) {
                            if (dispatchedTools.add(parsed.signature)) {
                                toolNames.add(parsed.name)
                                newToolCalls.add(parsed)
                            }
                        }
                        if (DuplexHardwareActionController.TOOL_TOGGLE_FLASHLIGHT !in toolNames) {
                            val fallback = spokenHardwareFallbackForDispatch(
                                rawText = candidateText,
                                spokenText = spokenForFallback,
                                allowIncomplete = allowIncompleteFallback,
                            )
                            if (fallback != null && dispatchedTools.add(fallback.signature)) {
                                toolNames.add(fallback.name)
                                newToolCalls.add(fallback)
                            }
                        }
                        if (newToolCalls.isEmpty()) return
                        call.toolTurn(turnId)
                    }
                    for (toolCall in newToolCalls) {
                        val isSpokenFallback = toolCall.signature.startsWith(
                            OmniDuplexToolBridge.SPOKEN_FALLBACK_SIGNATURE_PREFIX,
                        )
                        toolScope.launch {
                            withContext(Dispatchers.Main) {
                                if (call.active.get()) call.onToolRunning(toolCall.name)
                            }
                            val outcome = runCatchingNonCancellation {
                                bridge.executeAsync(toolCall, claims)
                            }.getOrNull() ?: return@launch
                            withContext(Dispatchers.Main.immediate) {
                                val callback = call.onTranscriptTool
                                if (callback != null) callback(turnId, outcome)
                                else if (call.active.get()) {
                                    call.onToolCompleted(outcome.toolName, outcome.displayLabel, outcome.chatSummary)
                                }
                            }
                            if (call.active.get() && (!isSpokenFallback || outcome.errorCode != null)) {
                                pushDuplexUnitTracked(
                                    audioPcm16k = null,
                                    image = null,
                                    eventText = outcome.duplexEventPayload,
                                    maxSliceNums = 1,
                                    userSeq = -1L,
                                )
                            }
                        }
                    }
                }

                val speechOnset = Channel<Long>(Channel.CONFLATED)
                val speechFrame = AtomicReference<Pair<Long, OmniVideoFrameCoalescer.Frame>?>(null)
                val initialOpenUnitSent = AtomicBoolean(false)

                suspend fun captureVideoFrame(refreshCamera: Boolean = false): OmniVideoFrameCoalescer.Frame? {
                    val cameraGeneration = call.camGen.get()
                    if (refreshCamera) {
                        call.forceAdaptiveFrame?.invoke()
                        val ready = withTimeoutOrNull(SPEECH_ONSET_FRAME_WAIT_MS) {
                            // A forced camera tick invalidates its previous slot. Wait for the
                            // next preview frame in the video coroutine while audio keeps flowing.
                            while (call.active.get() && call.cameraEnabled.get() &&
                                call.camGen.get() == cameraGeneration && call.adaptiveVisionPending?.invoke() == false
                            ) delay(10)
                            call.active.get() && call.cameraEnabled.get() && call.camGen.get() == cameraGeneration
                        }
                        if (ready != true) return null
                    }
                    val startedAt = SystemClock.elapsedRealtime()
                    val image = runCatchingNonCancellation { call.frameProvider?.invoke() }.getOrNull() ?: return null
                    if (!call.cameraEnabled.get() || call.camGen.get() != cameraGeneration) return null
                    return OmniVideoFrameCoalescer.Frame(image, cameraGeneration, startedAt)
                }

                val micJob = launch(Dispatchers.IO) {
                    val vad = OmniAudioVad()
                    val frameSamples = OmniAudioVad.FRAME_SAMPLES
                    val frameBuf = FloatArray(frameSamples)
                    var unit = unitPool.acquire() // 1000 ms = 16,000 samples
                    val preRollRing = AudioPreRollRing(SPEECH_PREROLL_SAMPLES)
                    var initialUnitEmitted = false
                    var collectingUnit = true // Emit initial call-open greeting/scene unit first
                    var activeSpeechHoldUnits = 0
                    val quietTail = DuplexQuietTail(rate)
                    var lastMuted = call.isMicSuppressed()
                    var unitStartMicGen = call.micGen.get()
                    var prevFrameHasSpeech = false
                    var bargeInFastFlushPending = false
                    var bargeInFlushTargetSamples = rate

                    var quietSpeechFrames = SPEECH_ONSET_QUIET_FRAMES
                    while (isActive && call.active.get()) {
                        var frameOffset = 0
                        while (frameOffset < frameSamples && isActive && call.active.get()) {
                            val read = recorder.read(
                                frameBuf,
                                frameOffset,
                                frameSamples - frameOffset,
                                AudioRecord.READ_NON_BLOCKING,
                            )
                            check(read >= 0) { "Duplex microphone read failed: $read" }
                            if (read == 0) {
                                delay(4)
                            } else {
                                frameOffset += read
                            }
                        }
                        if (!call.active.get() || frameOffset < frameSamples) break

                        val muted = call.isMicSuppressed()
                        var currentMicGen = call.micGen.get()
                        if (muted != lastMuted) {
                            lastMuted = muted
                            currentMicGen = call.micGen.incrementAndGet()
                        }
                        if (currentMicGen != unitStartMicGen) {
                            // Mute, focus changes, and quick-prompt interruptions invalidate
                            // buffered audio and its quiet tail.
                            preRollRing.clear()
                            vad.reset()
                            unit.sampleCount = 0
                            unit.isBargeIn = false
                            quietTail.reset()
                            unitStartMicGen = currentMicGen
                            activeSpeechHoldUnits = 0
                            prevFrameHasSpeech = false
                            bargeInFastFlushPending = false
                            bargeInFlushTargetSamples = rate
                        }
                        val nowElapsed = SystemClock.elapsedRealtime()
                        val playing = !muted && playback.isAiSpeaking(nowElapsed)
                        val speechDecision: DuplexCaptureSpeechDecision
                        val frameHasSpeech = if (muted) {
                            frameBuf.fill(0f)
                            micPeak.consume()
                            speechDecision = DuplexCaptureSpeechDecision(
                                triggerBargeIn = false,
                                triggerSpeechOnsetCamera = false,
                                bargeInFastFlushSamples = rate,
                            )
                            false
                        } else {
                            val speech = vad.processFrame(
                                frameBuf,
                                playing = playing,
                                playbackLevel = if (playing) playback.currentAiLevel(nowElapsed) else 0f,
                                aecEnabled = resolveDuplexVadAecEnabled(call.useMediaAudio.get(), aecAttached),
                                sensitivity = call.bargeInSensitivity,
                            )
                            micPeak.offer(computeNormalizedMicLevel(vad.frameRms.toFloat()))
                            speechDecision = evaluateCaptureSpeechFrame(
                                vadBargeIn = vad.bargeIn,
                                frameHasSpeech = speech,
                                prevFrameHasSpeech = prevFrameHasSpeech,
                                modelSpeakingTurnActive = modelSpeakingTurnActive.get(),
                                bargeInPendingCommit = false,
                                quietSpeechFrames = quietSpeechFrames,
                                cameraEnabled = call.cameraEnabled.get(),
                                sampleRate = rate,
                            )
                            if (speechDecision.triggerBargeIn) {
                                val interruptedTurn = synchronized(replyLock) {
                                    modelSpeakingTurnActive.set(false)
                                    speechEpoch.incrementAndGet()
                                    pendingSpeech.clear()
                                    trailingSilence.clear()
                                    lastLatencyMs.set(0)
                                    firstTranscriptFrame.updateAndGet { maxOf(it, latestSubmittedFrame.get() + 1) }
                                    speechFrame.set(null)
                                    playback.interruptTurn(engine::duplexBargeIn)
                                    finishTurn(transcript.turnId, interrupted = true)
                                }
                                bargeInFastFlushPending = true
                                bargeInFlushTargetSamples = computeBargeInFlushTargetSamples(
                                    currentUnitSamples = if (collectingUnit) unit.sampleCount else preRollRing.size,
                                    fastFlushSamples = speechDecision.bargeInFastFlushSamples,
                                    maxUnitSamples = rate,
                                )
                                launch(Dispatchers.Main) {
                                    if (call.active.get()) call.onBargeIn()
                                }
                                if (interruptedTurn != null) {
                                    launch { publishTurn(interruptedTurn) }
                                }
                            }
                            speech
                        }
                        prevFrameHasSpeech = frameHasSpeech
                        latestUserSpeaking.set(frameHasSpeech)
                        if (frameHasSpeech) {
                            if (speechDecision.triggerSpeechOnsetCamera) {
                                speechOnset.trySend(currentMicGen)
                            }
                            quietSpeechFrames = 0
                        } else {
                            quietSpeechFrames = minOf(SPEECH_ONSET_QUIET_FRAMES, quietSpeechFrames + 1)
                        }

                        quietTail.onFrame(
                            frameHasSpeech,
                            frameSamples,
                            voiceOnly = !muted && !playing && !call.cameraEnabled.get() &&
                                !call.forceScreenShareFrames && !modelSpeakingTurnActive.get() &&
                                !bargeInFastFlushPending,
                            vad = vad,
                        )

                        if (!collectingUnit) {
                            preRollRing.write(frameBuf, frameSamples)
                            val needWakeFromIdle = frameHasSpeech || modelSpeakingTurnActive.get()
                            if (needWakeFromIdle) {
                                unit.sampleCount = preRollRing.drainInto(unit.samples)
                                collectingUnit = true
                                if (frameHasSpeech) {
                                    activeSpeechHoldUnits = TRAILING_SILENCE_UNITS_AFTER_SPEECH
                                }
                            }
                            continue
                        }

                        val copyCount = unit.appendFrame(frameBuf)
                        val quietTailReady = quietTail.isReady(unit.sampleCount)
                        val flushThreshold = if (bargeInFastFlushPending && quietTail.unitSawSpeech) {
                            bargeInFlushTargetSamples
                        } else {
                            rate
                        }
                        if (unit.sampleCount >= flushThreshold || quietTailReady) {
                            val unitHasSpeech = !muted && quietTail.unitSawSpeech
                            unit.micGen = unitStartMicGen
                            unit.speechEpoch = speechEpoch.get()
                            unit.capturedAtMs = SystemClock.elapsedRealtime()
                            unit.mutedAtCapture = muted
                            unit.hasSpeech = unitHasSpeech
                            unit.isBargeIn = bargeInFastFlushPending && unitHasSpeech
                            if (bargeInFastFlushPending && unitHasSpeech) {
                                bargeInFastFlushPending = false
                                bargeInFlushTargetSamples = rate
                            }
                            // Keep the trailing pre-roll before transferring ownership to the reader.
                            preRollRing.clear()
                            preRollRing.write(unit.samples, unit.sampleCount)
                            if (unitHasSpeech || quietTailReady || activeSpeechHoldUnits > 0 || !initialUnitEmitted) {
                                unitChannel.send(unit)
                            } else if (unitChannel.trySend(unit).isFailure) {
                                unitPool.recycle(unit)
                            }
                            unit = unitPool.acquire()
                            quietTail.onUnitFlushed(quietTailReady)
                            initialUnitEmitted = true
                            if (unitHasSpeech) {
                                activeSpeechHoldUnits = TRAILING_SILENCE_UNITS_AFTER_SPEECH
                            } else if (activeSpeechHoldUnits > 0) {
                                activeSpeechHoldUnits--
                            }
                            collectingUnit = activeSpeechHoldUnits > 0 || modelSpeakingTurnActive.get()
                            if (!collectingUnit) quietTail.reset()
                            if (collectingUnit && copyCount < frameSamples) {
                                unit.appendFrame(frameBuf, start = copyCount)
                            }
                        }
                    }
                    unitChannel.close()
                }

                micJob.invokeOnCompletion { unitChannel.close() }

                val audioLevelJob = launch(Dispatchers.Main) {
                    var smoothedAi = 0f
                    while (isActive && call.active.get()) {
                        val now = SystemClock.elapsedRealtime()
                        val muted = call.isMicSuppressed()
                        val peak = micPeak.consume()
                        val micLevel = if (muted) 0f else peak
                        val userSpeaking = !muted && latestUserSpeaking.get()
                        val aiSpeaking = playback.isAiSpeaking(now)
                        val rawAi = if (aiSpeaking) playback.currentAiLevel(now) else 0f
                        smoothedAi = if (!aiSpeaking) {
                            0f
                        } else if (rawAi >= smoothedAi) {
                            smoothedAi * 0.30f + rawAi * 0.70f
                        } else {
                            smoothedAi * 0.60f + rawAi * 0.40f
                        }
                        val aiLevel = if (smoothedAi < 0.004f) 0f else smoothedAi.coerceIn(0f, 1f)
                        call.onAudioLevels(micLevel, aiLevel, userSpeaking, aiSpeaking)
                        delay(AUDIO_LEVEL_INTERVAL_MS)
                    }
                }

                val videoJob = launch(Dispatchers.IO) {
                    var lastRoutineAttemptMs = 0L
                    while (isActive && call.active.get()) {
                        if (!initialOpenUnitSent.get()) {
                            delay(AUDIO_LEVEL_INTERVAL_MS)
                            continue
                        }
                        val onsetMicGen = withTimeoutOrNull(AUDIO_LEVEL_INTERVAL_MS) { speechOnset.receive() }
                        if (!call.cameraEnabled.get() || prioritizingQuickPrompt.get()) continue
                        val now = SystemClock.elapsedRealtime()
                        if (onsetMicGen != null && onsetMicGen == call.micGen.get() && !call.isMicSuppressed()) {
                            speechFrame.set(null)
                            if (!modelSpeakingTurnActive.get() && !playback.isAiSpeaking(now)) {
                                captureVideoFrame(refreshCamera = true)?.let { speechFrame.set(onsetMicGen to it) }
                            }
                            continue
                        }

                        val explicitRefresh = call.visionRefreshRequested.get()
                        val busy = isSpeakingOrDecoding(now)
                        val routineDue = call.adaptiveVisionPending?.invoke()
                            ?: (fastDuplexVision1Hz || call.fastUpgradedVision || call.forceScreenShareFrames)
                        if (!explicitRefresh) {
                            val lastAttempt = maxOf(lastRoutineAttemptMs, lastVisionPushElapsedMs.get())
                            if (!routineDue || busy ||
                                !idleVisionCooldownElapsed(now, lastAttempt, lastVisionCostMs.get())
                            ) continue
                            // A previous capture may have completed just as audio became busy.
                            // Submit that slot first, before starting any new routine capture.
                            drainPendingInput()
                            if (isSpeakingOrDecoding(now)) continue
                        }
                        if (explicitRefresh && (pendingUnitsInEngine.get() >= 2)) continue
                        if (explicitRefresh) {
                            if (!call.visionRefreshRequested.compareAndSet(true, false)) continue
                        } else {
                            lastRoutineAttemptMs = now
                        }
                        val cameraGeneration = call.camGen.get()
                        val frame = captureVideoFrame(refreshCamera = explicitRefresh)
                        synchronized(replyLock) {
                            if (!call.active.get() || call.camGen.get() != cameraGeneration ||
                                !call.cameraEnabled.get()
                            ) return@synchronized
                            val admitted = if (prioritizingQuickPrompt.get()) null else
                                offerVideoFrame(
                                    frame, SystemClock.elapsedRealtime(), forceVideoCapture(explicitRefresh),
                                    prioritizeSpeech = latestUserSpeaking.get(),
                                )
                            if (admitted != null) {
                                pushVideoOnly(admitted)
                            } else if (explicitRefresh) {
                                call.visionRefreshRequested.set(true)
                            }
                        }
                    }
                }

                val producerJob = launch(Dispatchers.IO) {
                    suspend fun processCapturedUnit(captured: CapturedAudioUnit) {
                        if (captured.speechEpoch != speechEpoch.get()) return
                        val nowElapsedMs = SystemClock.elapsedRealtime()
                        val liveMuted = call.isMicSuppressed()
                        val staleAudio = isCapturedAudioStale(
                            capturedMicGen = captured.micGen,
                            currentMicGen = call.micGen.get(),
                            capturedMuted = captured.mutedAtCapture,
                            currentMuted = liveMuted,
                        )
                        val audioUnit = captured.samples
                        val hasUserSpeech = !staleAudio && captured.hasSpeech
                        if (hasUserSpeech) {
                            val turn = synchronized(replyLock) { transcript.turnId.toInt() }
                            val count = captured.sampleCount
                            utterances?.appendPcm(turn, audioUnit, count * 1_000L / rate, sampleCount = count)
                        }
                        val camEnabled = call.cameraEnabled.get()
                        val isSpeakingTurn = modelSpeakingTurnActive.get()
                        val isPlaybackSpeaking = playback.isAiSpeaking(nowElapsedMs)
                        val wasInitialOpenUnit = !initialOpenUnitSent.get()
                        val plan = synchronized(replyLock) {
                            if (captured.speechEpoch != speechEpoch.get()) return
                            submitPendingSpeech()
                            val micGeneration = call.micGen.get()
                            if (trailingMicGeneration != micGeneration || call.isMicSuppressed()) {
                                trailingSilence.clear()
                            }
                            if (hasUserSpeech) {
                                if (captured.micGen != micGeneration || call.isMicSuppressed()) return
                                trailingMicGeneration = micGeneration
                                trailingSilence.onSpeech()
                            }
                            val decision = planDuplexAudioUnitDispatch(
                                isInitialOpenUnit = wasInitialOpenUnit,
                                hasUserSpeech = hasUserSpeech,
                                trailingSilenceAfterSpeech = trailingSilence.remaining,
                                modelSpeakingTurnActive = isSpeakingTurn,
                                playbackAiSpeaking = isPlaybackSpeaking,
                                pendingUnitsInEngine = pendingUnitsInEngine.get(),
                                cameraEnabled = camEnabled,
                                visionRefreshRequested = call.visionRefreshRequested.get(),
                                nowElapsedMs = nowElapsedMs,
                                lastVisionPushElapsedMs = lastVisionPushElapsedMs.get(),
                                fastDuplexVision1Hz = (fastDuplexVision1Hz || call.fastUpgradedVision) && call.adaptiveVisionPending == null,
                            )
                            if (decision.deferSpeech || (hasUserSpeech && pendingSpeech.pending)) {
                                pendingSpeech.offer(audioUnit, captured.sampleCount, captured.capturedAtMs, captured.micGen)
                                return
                            }
                            if (decision.trailingSilence) {
                                if (!staleAudio && captured.micGen == trailingMicGeneration) {
                                    trailingSilence.onQuiet(captured.sampleCount)
                                    if (decision.pushAudio) submitTrailingSilence()
                                }
                                return
                            }
                            decision
                        }
                        if (!plan.pushAudio) return
                        val cameraGeneration = call.camGen.get()
                        var explicitRefresh = false
                        val frame = if (wasInitialOpenUnit && plan.attachVision && !prioritizingQuickPrompt.get()) {
                            explicitRefresh = call.visionRefreshRequested.getAndSet(false)
                            var openingFrame = captureVideoFrame()
                            if (openingFrame == null && call.active.get()) {
                                // Camera2 may still be setting up the initial preview.
                                delay(120)
                                if (call.camGen.get() == cameraGeneration && call.cameraEnabled.get()) {
                                    openingFrame = captureVideoFrame()
                                }
                            }
                            openingFrame
                        } else null
                        synchronized(replyLock) {
                            val quickPromptActive = prioritizingQuickPrompt.get()
                            if (!call.active.get() || (quickPromptActive && !hasUserSpeech && !wasInitialOpenUnit)) {
                                return@synchronized
                            }
                            if (captured.speechEpoch != speechEpoch.get()) return@synchronized
                            val effectiveHasSpeech = hasUserSpeech && !isCapturedAudioStale(
                                captured.micGen, call.micGen.get(), captured.mutedAtCapture, call.isMicSuppressed(),
                            )
                            // A camera callback can occupy the last slot after planning.
                            if (effectiveHasSpeech && !wasInitialOpenUnit && pendingUnitsInEngine.get() >= 2) {
                                pendingSpeech.offer(audioUnit, captured.sampleCount, captured.capturedAtMs, captured.micGen)
                                return@synchronized
                            }
                            val now = SystemClock.elapsedRealtime()
                            val aiSpeechActive = modelSpeakingTurnActive.get() || playback.isAiSpeaking(now)
                            val onsetFrame = if (effectiveHasSpeech && !quickPromptActive && !captured.isBargeIn &&
                                (!aiSpeechActive || explicitRefresh)
                            ) {
                                speechFrame.getAndSet(null)?.takeIf { it.first == captured.micGen }?.second
                            } else null
                            val forcedCapture = forceVideoCapture(explicitRefresh, onsetFrame != null)
                            val admitted = when {
                                quickPromptActive || captured.isBargeIn -> null
                                onsetFrame != null || frame != null -> offerVideoFrame(onsetFrame ?: frame, now, forcedCapture)
                                plan.attachVision && effectiveHasSpeech && (!aiSpeechActive || explicitRefresh) ->
                                    call.videoFrames.drain(now, isSpeakingOrDecoding(now))
                                        ?.takeIf { it.generation == call.camGen.get() && call.cameraEnabled.get() }
                                else -> null
                            }
                            if (admitted == null && explicitRefresh && call.camGen.get() == cameraGeneration &&
                                call.cameraEnabled.get()
                            ) call.visionRefreshRequested.set(true)
                            val audioPayload = resolveDuplexUnitAudioPayload(
                                audioUnit = audioUnit,
                                silence = silence,
                                wasInitialOpenUnit = wasInitialOpenUnit,
                                hasUserSpeech = effectiveHasSpeech,
                                hasImageBytes = admitted != null,
                                aiSpeechActive = aiSpeechActive,
                            )
                            pushDuplexUnitTracked(
                                audioPcm16k = audioPayload,
                                image = admitted?.image,
                                maxSliceNums = if (admitted != null) {
                                    resolveDuplexMaxSliceNums(
                                        forceScreenShareFrames = call.forceScreenShareFrames,
                                        hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                                    )
                                } else {
                                    1
                                },
                                userSeq = if (admitted != null) visionSeqCounter.incrementAndGet() else 0L,
                                cameraGeneration = admitted?.generation ?: cameraGeneration,
                                audioSampleCount = if (audioPayload != null) captured.sampleCount else 0,
                                visionCapturedElapsedMs = admitted?.capturedAtMs ?: 0L,
                            )
                            initialOpenUnitSent.set(true)
                        }
                    }
                    for (captured in unitChannel) {
                        try {
                            if (!isActive || !call.active.get()) break
                            processCapturedUnit(captured)
                        } finally {
                            unitPool.recycle(captured)
                        }
                    }
                }

                producerJob.invokeOnCompletion { cause ->
                    if (cause != null || !call.active.get()) unitChannel.cancel()
                }

                val quickPromptJob = launch(Dispatchers.IO) {
                    for (prompt in call.manualPromptQueue) {
                        var toolTurnId: Long? = null
                        try {
                            if (!isActive || !call.active.get()) break
                            prioritizingQuickPrompt.set(true)
                            val cameraGeneration = call.camGen.get()
                            if (call.cameraEnabled.get()) call.forceAdaptiveFrame?.invoke()
                            val captureStartedMs = SystemClock.elapsedRealtime()
                            val captured = if (call.cameraEnabled.get() && prompt.requiresVision) {
                                val quickFrame = call.quickFrameProvider
                                if (quickFrame != null) runCatchingNonCancellation { quickFrame() }.getOrNull()
                                else runCatchingNonCancellation { call.recentFrameProvider?.invoke() }.getOrNull()
                                    ?: runCatchingNonCancellation { call.frameProvider?.invoke() }.getOrNull()
                            } else null
                            val image = captured.takeIf {
                                isCapturedFrameValid(it, call.cameraEnabled.get(), cameraGeneration, call.camGen.get())
                            }
                            if (prompt.requiresVision && image == null) {
                                withContext(Dispatchers.Main) { call.onQuickPromptRejected(prompt.requestId, true) }
                                continue
                            }

                            val hadSpeech = playback.isAiSpeaking() || modelSpeakingTurnActive.get()
                            val oldTurn = synchronized(replyLock) {
                                if (hadSpeech) {
                                    playback.interruptTurn(engine::duplexBargeIn)
                                    modelSpeakingTurnActive.set(false)
                                    lastLatencyMs.set(0)
                                }
                                finishTurn(transcript.turnId, interrupted = true)
                            }
                            publishTurn(oldTurn)
                            if (hadSpeech) {
                                withContext(Dispatchers.Main) {
                                    if (call.active.get()) call.onBargeIn()
                                }
                            }

                            val pushedId = synchronized(replyLock) {
                                val now = SystemClock.elapsedRealtime()
                                val admitted = image?.let {
                                    offerVideoFrame(
                                        OmniVideoFrameCoalescer.Frame(it, cameraGeneration, captureStartedMs),
                                        now, forced = true, forEvent = true,
                                    )
                                }
                                if (prompt.requiresVision && admitted == null) return@synchronized 0L
                                call.micGen.incrementAndGet()
                                pendingSpeech.clear()
                                val id = pushDuplexUnitTracked(
                                    audioPcm16k = null,
                                    image = admitted?.image,
                                    eventText = prompt.text,
                                    maxSliceNums = if (admitted != null) {
                                        resolveDuplexMaxSliceNums(
                                            forceScreenShareFrames = call.forceScreenShareFrames,
                                            isQuickVisionPrompt = prompt.requiresVision,
                                            hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                                        )
                                    } else {
                                        1
                                    },
                                    userSeq = if (admitted != null) visionSeqCounter.incrementAndGet() else -2L,
                                    cameraGeneration = cameraGeneration,
                                    visionCapturedElapsedMs = admitted?.capturedAtMs ?: 0L,
                                )
                                if (id > 0L) {
                                    trailingSilence.clear()
                                    firstTranscriptFrame.updateAndGet { maxOf(it, id) }
                                    transcript.promptLabel = prompt.label
                                    transcript.requestId = prompt.requestId
                                    transcript.explicitUserText = prompt.explicitUserText
                                    toolTurnId = transcript.turnId
                                    call.toolTurn(transcript.turnId, prompt.explicitUserText)
                                    transcript.video = call.cameraEnabled.get()
                                    modelSpeakingTurnActive.set(true)
                                }
                                id
                            }
                            if (pushedId <= 0L) {
                                withContext(Dispatchers.Main) { call.onQuickPromptRejected(prompt.requestId, false) }
                            }
                        } finally {
                            prioritizingQuickPrompt.set(false)
                            val outcome = prompt.toolOutcome
                            if (outcome != null) {
                                withContext(Dispatchers.Main.immediate) {
                                    call.onTranscriptTool?.invoke(toolTurnId, outcome)
                                }
                            }
                        }
                    }
                }

                val liveTextJob = launch(Dispatchers.IO) {
                    while (isActive && call.active.get()) {
                        delay(LIVE_SUBTITLE_POLL_MS)
                        if (!call.active.get()) continue
                        val turnId = synchronized(replyLock) { transcript.turnId }
                        val liveText = runCatchingNonCancellation {
                            engine.duplexPeekLiveText()
                        }.getOrDefault("")
                        if (liveText.isBlank()) continue
                        val (cleanLive, mergedForFallback) = synchronized(replyLock) {
                            if (transcript.turnId != turnId) return@synchronized "" to ""
                            modelSpeakingTurnActive.set(true)
                            if (replyBuilder.isEmpty() && lastEmittedSubtitle.get().isEmpty() && transcript.promptLabel.isEmpty()) {
                                transcript.video = call.cameraEnabled.get()
                            }
                            val committedClean = OmniDuplexToolBridge.stripToolCallsForDisplay(replyBuilder.toString())
                            val liveStripped = OmniDuplexToolBridge.stripToolCallsForDisplay(liveText)
                            val merged = mergeLiveSubtitle(committedClean, liveStripped)
                            merged.takeIf { lastEmittedSubtitle.getAndSet(it) != it }.orEmpty() to merged
                        }
                        dispatchNewToolCalls(
                            candidateText = liveText,
                            turnId = turnId,
                            spokenForFallback = mergedForFallback,
                            allowIncompleteFallback = false,
                        )
                        if (cleanLive.isNotEmpty()) {
                            val latency = lastLatencyMs.get()
                            withContext(Dispatchers.Main) {
                                if (call.active.get()) {
                                    showPartialReply(cleanLive, latency, turnId)
                                }
                            }
                        }
                    }
                }

                val consumerJob = launch(Dispatchers.IO) {
                    var lastResultFrame = 0L
                    while (isActive && call.active.get()) {
                        drainPendingInput()
                        val res = engine.duplexPollResult(timeoutMs = 500)
                        if (!call.active.get()) break
                        if (!res.hasFrame || res.frameId <= lastResultFrame) continue
                        lastResultFrame = res.frameId

                        val turnState = synchronized(replyLock) {
                            val remainingLocal = decrementFloorZero(pendingUnitsInEngine)
                            lastKnownInFlight.set(res.inFlight.coerceAtLeast(0))
                            submitPendingSpeech()
                            if (res.ok) submitTrailingSilence()
                            if (res.frameId < firstTranscriptFrame.get()) {
                                return@synchronized null
                            }
                            if (!res.ok) {
                                nativeFailed.set(true)
                                if (remainingLocal == 0) modelSpeakingTurnActive.set(false)
                                return@synchronized null
                            }
                            modelSpeakingTurnActive.set(res.isSpeak)
                            if (res.text.isNotBlank()) {
                                if (replyBuilder.isEmpty() && lastEmittedSubtitle.get().isEmpty() &&
                                    transcript.promptLabel.isEmpty()
                                ) {
                                    transcript.video = call.cameraEnabled.get()
                                }
                                replyBuilder.append(res.text)
                            }
                            transcript.turnId to replyBuilder.toString()
                        }
                        val submittedVisionGen = submittedVisionGenerations.remove(res.userSeq)
                        if (!res.ok) continue

                        val latencyMs = computeFrameInferenceMs(res)
                        lastLatencyMs.set(latencyMs)
                        if (submittedVisionGen != null && submittedVisionGen == call.camGen.get() &&
                            call.cameraEnabled.get()
                        ) {
                            val totalVisionCost = withContext(Dispatchers.Main) {
                                call.publishVisionCompletion(res, submittedVisionGen)
                            }
                            if (totalVisionCost != null) {
                                lastVisionCostMs.set(totalVisionCost)
                            }
                        }

                        val (turnId, rawSoFar) = turnState ?: continue
                        if (res.isSpeak) {
                            dispatchNewToolCalls(rawSoFar, turnId, spokenForFallback = rawSoFar, allowIncompleteFallback = false)
                            val partial = OmniDuplexToolBridge.stripToolCallsForDisplay(rawSoFar)
                            withContext(Dispatchers.Main) {
                                if (call.active.get()) showPartialReply(partial, latencyMs, turnId)
                            }
                        } else {
                            dispatchNewToolCalls(rawSoFar, turnId, spokenForFallback = rawSoFar, allowIncompleteFallback = true)
                            publishTurn(finishTurn(turnId, interrupted = false))
                            withContext(Dispatchers.Main) {
                                if (call.active.get()) call.onListening(latencyMs)
                            }
                        }
                    }
                }

                try {
                    micJob.join()
                    producerJob.join()
                } finally {
                    call.active.set(false)
                    micJob.cancel()
                    call.manualPromptQueue.close()
                    engine.duplexBargeIn()
                    withContext(NonCancellable) {
                        audioLevelJob.cancelAndJoin()
                        videoJob.cancelAndJoin()
                        liveTextJob.cancelAndJoin()
                        quickPromptJob.cancelAndJoin()
                        while (true) {
                            val prompt = call.manualPromptQueue.tryReceive().getOrNull() ?: break
                            val outcome = prompt.toolOutcome ?: continue
                            Handler(Looper.getMainLooper()).post { call.onTranscriptTool?.invoke(null, outcome) }
                        }
                        consumerJob.cancelAndJoin()
                        toolSupervisor.cancelAndJoin()
                    }
                }
            }
        } finally {
            call.active.set(false)
            call.bumpCameraGeneration()
            Log.d(TAG, "Duplex video admission: ${call.videoFrames.snapshot()}")
            pendingSpeech.clear()
            Log.d(TAG, "Duplex speech admission: $pendingSpeech")
            playback.setEnabled(false)
            runCatchingNonCancellation {
                if (recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) recorder.stop()
            }
            runCatchingNonCancellation { aec?.release() }
            runCatchingNonCancellation { ns?.release() }
            runCatchingNonCancellation { recorder.release() }
            try {
                commitPendingReplyIfAny(interrupted = true)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Failed to commit final duplex turn", e)
            }
        }
        return !nativeFailed.get()
    }

    @SuppressLint("MissingPermission")
    private fun buildDuplexRecorder(
        rate: Int,
        encoding: Int,
        bufferBytes: Int,
        preferVoiceCommunication: Boolean = true,
    ): AudioRecord {
        val format = AudioFormat.Builder()
            .setSampleRate(rate)
            .setEncoding(encoding)
            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
            .build()
        if (preferVoiceCommunication) {
            val comm = runCatchingNonCancellation {
                AudioRecord.Builder()
                    .setAudioSource(MediaRecorder.AudioSource.VOICE_COMMUNICATION)
                    .setAudioFormat(format)
                    .setBufferSizeInBytes(bufferBytes)
                    .build()
            }.getOrNull()
            if (comm != null && comm.state == AudioRecord.STATE_INITIALIZED) {
                return comm
            }
            runCatchingNonCancellation { comm?.release() }
        }
        val fallback = AudioRecord.Builder()
            .setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
            .setAudioFormat(format)
            .setBufferSizeInBytes(bufferBytes)
            .build()
        if (fallback.state != AudioRecord.STATE_INITIALIZED) {
            runCatchingNonCancellation { fallback.release() }
            error("Duplex fallback AudioRecord failed to initialize")
        }
        return fallback
    }

    private suspend fun decode(
        engine: OmniEngine,
        prompt: String,
        pcm: FloatArray?,
        inputText: String = "",
        speak: Boolean = false,
        allowBlank: Boolean = false,
    ): String {
        currentCoroutineContext().ensureActive()
        check(engine.initSystemPrompt(systemPrompt = prompt))
        currentCoroutineContext().ensureActive()
        check(engine.prefillUnit(audioPcm16k = pcm, text = inputText, isEnd = true))
        currentCoroutineContext().ensureActive()
        val result = engine.decodeUnit(maxTokens = 160, speak = speak)
        currentCoroutineContext().ensureActive()
        check(result.ok && (allowBlank || result.text.isNotBlank()))
        return result.text.trim()
    }

    private data class Recording(val pcm: FloatArray, val heldSamples: Int)

    @SuppressLint("MissingPermission")
    private suspend fun capture(turn: Turn, onMicLevel: ((Float) -> Unit)? = null): Recording {
        val rate = OmniEngine.INPUT_SAMPLE_RATE
        val encoding = AudioFormat.ENCODING_PCM_FLOAT
        val minBuffer = AudioRecord.getMinBufferSize(rate, AudioFormat.CHANNEL_IN_MONO, encoding)
        check(minBuffer > 0)
        val recorder = AudioRecord.Builder()
            .setAudioSource(MediaRecorder.AudioSource.VOICE_RECOGNITION)
            .setAudioFormat(AudioFormat.Builder().setSampleRate(rate)
                .setEncoding(encoding).setChannelMask(AudioFormat.CHANNEL_IN_MONO).build())
            .setBufferSizeInBytes(maxOf(minBuffer, rate / 5 * Float.SIZE_BYTES))
            .build()
        try {
            check(recorder.state == AudioRecord.STATE_INITIALIZED)
            val samples = FloatArray(rate * MAX_RECORD_SECONDS)
            val deadline = SystemClock.elapsedRealtime() + MAX_RECORD_SECONDS * 1_000L
            val frameSamples = OmniAudioVad.FRAME_SAMPLES
            val peak = MicLevelPeak()
            var count = 0
            var metered = 0
            var nextLevelSample = 2 * frameSamples
            recorder.startRecording()
            check(recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING)
            suspend fun readUntil(limit: Int, stopAt: Long, holding: Boolean) {
                while (!turn.discarded.get() && (!holding || turn.held.get()) &&
                    count < limit && SystemClock.elapsedRealtime() < stopAt
                ) {
                    currentCoroutineContext().ensureActive()
                    val read = recorder.read(samples, count, limit - count, AudioRecord.READ_NON_BLOCKING)
                    check(read >= 0) { "Microphone read failed: $read" }
                    count += read
                    if (holding && onMicLevel != null) {
                        while (metered + frameSamples <= count) {
                            val end = metered + frameSamples
                            var sumSquares = 0f
                            for (i in metered until end) sumSquares += samples[i] * samples[i]
                            peak.offer(computeNormalizedMicLevel(sqrt(sumSquares / frameSamples)))
                            metered = end
                            if (metered >= nextLevelSample) {
                                val level = peak.consume()
                                nextLevelSample += 2 * frameSamples
                                withContext(Dispatchers.Main) { if (turn.held.get()) onMicLevel(level) }
                            }
                        }
                    }
                    if (read == 0) delay(5)
                }
            }

            readUntil(samples.size, deadline, holding = true)
            val heldSamples = count
            if (!turn.held.get() && !turn.discarded.get()) {
                val tailLimit = minOf(samples.size, count + (rate * RECORD_TAIL_MS / 1_000).toInt())
                readUntil(tailLimit, SystemClock.elapsedRealtime() + RECORD_TAIL_MS, holding = false)
            }
            return Recording(samples.copyOf(count), heldSamples)
        } finally {
            try {
                if (recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) recorder.stop()
            } finally {
                recorder.release()
            }
        }
    }

    internal class MicLevelPeak {
        private val bits = AtomicInteger(0f.toRawBits())

        fun offer(level: Float) {
            // Normalized levels are nonnegative, so their bit patterns sort in level order.
            bits.accumulateAndGet(level.toRawBits(), ::maxOf)
        }

        fun consume(): Float = Float.fromBits(bits.getAndSet(0f.toRawBits()))
    }

    internal class PlaybackQueue(
        capacity: Int,
        private val maxQueuedFrames: Long = MAX_PLAYBACK_QUEUED_FRAMES,
    ) {
        private val maxPackets: Int = capacity.coerceAtLeast(1)

        data class Packet(val samples: FloatArray, val sampleRate: Int, val isFinal: Boolean)

        class Generation(
            val id: Long,
            val firstNativeGeneration: Long = 0L,
            maxPackets: Int = 16,
        ) {
            // Structurally bounded queue: maxPackets PCM chunks + 1 reserved slot for an end marker.
            internal val packets = ArrayBlockingQueue<Packet>(maxPackets.coerceAtLeast(1) + 1)
            internal val size = AtomicInteger()
            internal val dropped = AtomicInteger()
            internal val queuedFrames = AtomicLong(0L)
            internal val finalPackets = AtomicInteger(0)
        }

        private val playbackGen = AtomicReference(Generation(0, 0L, maxPackets))
        fun current(): Generation = playbackGen.get()
        fun discard(firstNativeGeneration: Long = -1L) {
            playbackGen.updateAndGet {
                Generation(it.id + 1, maxOf(it.firstNativeGeneration, firstNativeGeneration), maxPackets)
            }
        }

        fun interrupt(bargeIn: () -> Long): Generation {
            val previous = current()
            var nextNativeGen = -1L
            try {
                nextNativeGen = runCatchingNonCancellation { bargeIn() }.getOrDefault(-1L)
            } finally {
                discard(nextNativeGen)
            }
            return previous
        }

        fun offer(
            generation: Generation, samples: FloatArray, sampleRate: Int, isFinal: Boolean,
            nativeGeneration: Long = generation.firstNativeGeneration,
        ): Boolean {
            if (current() !== generation || nativeGeneration < generation.firstNativeGeneration) return false
            val index = generation.size.getAndIncrement()
            if (index > maxPackets) {
                generation.size.decrementAndGet()
                generation.dropped.incrementAndGet()
                return false
            }
            var reservedFrames = 0L
            var pcm = FloatArray(0)
            var countedDrop = false
            if (index < maxPackets && samples.isNotEmpty()) {
                val requested = samples.size.toLong()
                if (maxQueuedFrames <= 0L) {
                    generation.queuedFrames.addAndGet(requested)
                    reservedFrames = requested
                    pcm = samples.copyOf()
                } else {
                    // Atomically reserve frame quota via CAS so concurrent producers can never
                    // exceed maxQueuedFrames.
                    var admitted = false
                    while (true) {
                        val cur = generation.queuedFrames.get()
                        if (cur + requested > maxQueuedFrames) {
                            break
                        }
                        if (generation.queuedFrames.compareAndSet(cur, cur + requested)) {
                            admitted = true
                            break
                        }
                    }
                    if (admitted) {
                        reservedFrames = requested
                        pcm = samples.copyOf()
                    } else {
                        generation.dropped.incrementAndGet()
                        countedDrop = true
                        if (!isFinal) {
                            generation.size.decrementAndGet()
                            return false
                        }
                    }
                }
            } else if (index >= maxPackets) {
                // Reserve the extra slot solely for a zero-length end marker when packet backlog is full.
                if (samples.isNotEmpty() || !isFinal) {
                    generation.dropped.incrementAndGet()
                    countedDrop = true
                }
                if (!isFinal) {
                    generation.size.decrementAndGet()
                    return false
                }
            }
            if (isFinal) {
                generation.finalPackets.incrementAndGet()
            }
            if (!generation.packets.offer(Packet(pcm, sampleRate, isFinal))) {
                if (reservedFrames > 0L) {
                    generation.queuedFrames.addAndGet(-reservedFrames)
                }
                if (isFinal) {
                    generation.finalPackets.updateAndGet { (it - 1).coerceAtLeast(0) }
                }
                generation.size.decrementAndGet()
                if (!countedDrop) {
                    generation.dropped.incrementAndGet()
                }
                return false
            }
            return true
        }

        fun poll(generation: Generation): Packet? {
            if (current() !== generation) return null
            val packet = generation.packets.poll() ?: return null
            generation.size.decrementAndGet()
            if (packet.samples.isNotEmpty()) {
                generation.queuedFrames.addAndGet(-packet.samples.size.toLong())
            }
            if (packet.isFinal) {
                generation.finalPackets.updateAndGet { (it - 1).coerceAtLeast(0) }
            }
            return packet.takeIf { current() === generation }
        }

        fun queuedFrames(generation: Generation): Long =
            if (current() === generation) generation.queuedFrames.get().coerceAtLeast(0L) else 0L

        fun hasFinal(generation: Generation): Boolean =
            current() === generation && generation.finalPackets.get() > 0
    }

    internal class PlaybackContinuityStats {
        var pauseCount = 0
            private set
        var totalPauseMs = 0L
            private set
        var maxPauseMs = 0L
            private set
        var playStartedMs = 0L
            private set
        private var pausedAtMs = 0L

        fun onPlay(nowElapsedMs: Long) {
            if (playStartedMs == 0L) {
                playStartedMs = nowElapsedMs
            }
            if (pausedAtMs > 0L) {
                val pauseMs = (nowElapsedMs - pausedAtMs).coerceAtLeast(0L)
                totalPauseMs += pauseMs
                maxPauseMs = maxOf(maxPauseMs, pauseMs)
                pausedAtMs = 0L
            }
        }

        fun onPause(nowElapsedMs: Long) {
            pauseCount++
            if (pausedAtMs == 0L) {
                pausedAtMs = nowElapsedMs
            }
        }

        fun reset() {
            pauseCount = 0
            totalPauseMs = 0L
            maxPauseMs = 0L
            playStartedMs = 0L
            pausedAtMs = 0L
        }
    }

    internal class PlaybackBuffer {
        enum class Action { WAIT, PLAY, PAUSE, FINISH }

        var playing = false
            private set
        var draining = false
            private set
        var rebuffering = false
            private set

        val startThresholdFrames: Long
            get() = if (rebuffering) PLAYBACK_REBUFFER_FRAMES else PLAYBACK_PREFILL_FRAMES

        fun reset() {
            playing = false
            draining = false
            rebuffering = false
        }

        fun finalPaddingFrames(unplayedFrames: Long, startThreshold: Int): Int =
            if (unplayedFrames in 1L until startThreshold.toLong()) startThreshold - unplayedFrames.toInt() else 0

        fun onPacket(bufferedFrames: Long, isFinal: Boolean, packetWritten: Boolean): Action {
            draining = isFinal && packetWritten
            if (draining && bufferedFrames == 0L) return finish()

            if (!playing && (bufferedFrames >= startThresholdFrames || (isFinal && bufferedFrames > 0))) {
                playing = true
                rebuffering = false
                return Action.PLAY
            }
            return Action.WAIT
        }

        fun onIdle(unplayedFrames: Long): Action {
            if (draining && unplayedFrames == 0L) return finish()
            if (!draining && playing && unplayedFrames <= PLAYBACK_PAUSE_CUSHION_FRAMES) {
                playing = false
                rebuffering = true
                return Action.PAUSE
            }
            return Action.WAIT
        }

        private fun finish(): Action {
            reset()
            return Action.FINISH
        }
    }

    internal data class PlaybackDrain(
        val startFrame: Long,
        val endFrame: Long,
        val startedNs: Long,
        val sampleRate: Int,
    ) {
        val endNs: Long = startedNs + ((endFrame - startFrame) * 1_000_000_000L + sampleRate - 1) / sampleRate

        fun head(nowNs: Long): Long =
            if (nowNs >= endNs) endFrame
            else startFrame + (nowNs - startedNs).coerceAtLeast(0L) * sampleRate / 1_000_000_000L
    }

    private class VoicePlayback(
        private val appContext: Context,
        private val sessionActive: () -> Boolean,
        initialUsage: Int = AudioAttributes.USAGE_MEDIA,
        private val onError: (Exception) -> Unit,
    ) : AudioChunkListener, AutoCloseable {
        @Volatile private var enabled = false
        @Volatile private var audioUsage = initialUsage
        private val queue = PlaybackQueue(capacity = 16)
        private val writerLock = Any()
        private val closed = AtomicBoolean(false)
        private val audibleGeneration = AtomicLong(-1L)
        private val lastAudioWriteElapsedMs = AtomicLong(0L)
        private val trackRef = AtomicReference<AudioTrack?>(null)
        private val releasedUnderruns = AtomicInteger(0)
        val audioUnderruns: Int get() = releasedUnderruns.get() + (trackRef.get()?.underrunCount ?: 0)
        private val writtenFrames = AtomicLong(0L)
        private val hardwareDrain = AtomicReference<PlaybackDrain?>(null)
        // Lock-free 512-slot ring buffer of 40 ms (960 frames @ 24 kHz) normalized RMS levels
        // indexed by `(frameIndex / 960) & 511` so UI reads the exact syllable playing out now.
        private val levelRingBits = AtomicIntegerArray(PLAYBACK_LEVEL_RING_SIZE)
        private var slotAccumSumSq = 0.0
        private var slotAccumCount = 0
        private var track: AudioTrack? = null
        private var trackUsage: Int = initialUsage
        private var underrunsAtStart: Int? = null
        private val continuity = PlaybackContinuityStats()
        private val writer = Thread(::writeAudio, "omni-audio-writer").apply { start() }

        fun setEnabled(value: Boolean) {
            enabled = value
            if (value) LockSupport.unpark(writer) else discardQueuedAudio()
        }

        private fun clearLevelRing(resetWrittenTo: Long = 0L) {
            slotAccumSumSq = 0.0
            slotAccumCount = 0
            val zeroBits = 0f.toRawBits()
            for (i in 0 until PLAYBACK_LEVEL_RING_SIZE) {
                levelRingBits.set(i, zeroBits)
            }
            writtenFrames.set(resetWrittenTo)
        }

        private fun recordWrittenChunk(samples: FloatArray, offset: Int, count: Int) {
            if (count <= 0) return
            val baseFrame = writtenFrames.get()
            val chunkLen = PLAYBACK_LEVEL_CHUNK_FRAMES.toLong()
            for (i in 0 until count) {
                val frameIdx = baseFrame + i.toLong()
                val s = samples[offset + i].toDouble()
                if (s.isFinite()) {
                    slotAccumSumSq += s * s
                }
                slotAccumCount++
                val endOfSlot = ((frameIdx + 1L) % chunkLen) == 0L
                if (endOfSlot || i == count - 1) {
                    val rms = if (slotAccumCount > 0) {
                        sqrt(slotAccumSumSq / slotAccumCount.toDouble()).toFloat()
                    } else {
                        0f
                    }
                    val norm = (rms / AI_LEVEL_FULL_SCALE_RMS).coerceIn(0f, 1f)
                    val slot = ((frameIdx / chunkLen).toInt()) and PLAYBACK_LEVEL_RING_MASK
                    levelRingBits.set(slot, norm.toRawBits())
                    if (endOfSlot) {
                        slotAccumSumSq = 0.0
                        slotAccumCount = 0
                    }
                }
            }
            writtenFrames.addAndGet(count.toLong())
        }

        fun setAudioUsage(usage: Int) {
            val changed = synchronized(writerLock) {
                if (audioUsage == usage) return@synchronized false
                audioUsage = usage
                queue.discard()
                true
            }
            if (changed) LockSupport.unpark(writer)
        }

        fun isAiSpeaking(nowElapsedMs: Long = SystemClock.elapsedRealtime()): Boolean {
            if (!enabled || audibleGeneration.get() != queue.current().id) return false
            hardwareDrain.get()?.let { return SystemClock.elapsedRealtimeNanos() < it.endNs }
            val written = writtenFrames.get()
            val player = trackRef.get()
            if (player != null && written > 0L) {
                val head = runCatchingNonCancellation {
                    player.playbackHeadPosition.toLong() and 0xFFFF_FFFFL
                }.getOrDefault(written)
                val pending = written - head
                if (pending in (PLAYBACK_ACTIVE_MIN_FRAMES + 1L)..MAX_PLAUSIBLE_PENDING_FRAMES) {
                    return true
                }
            }
            val last = lastAudioWriteElapsedMs.get()
            return last > 0L && (nowElapsedMs - last) <= AI_SPEAKING_HOLD_MS
        }

        fun currentAiLevel(nowElapsedMs: Long = SystemClock.elapsedRealtime()): Float {
            if (!isAiSpeaking(nowElapsedMs)) return 0f
            val drain = hardwareDrain.get()
            val written = drain?.endFrame ?: writtenFrames.get()
            val player = trackRef.get() ?: return 0f
            val head = drain?.head(SystemClock.elapsedRealtimeNanos()) ?: runCatchingNonCancellation {
                playbackHead(player)
            }.getOrDefault(written)
            val pending = written - head
            if (pending <= 0L || pending > MAX_PLAUSIBLE_PENDING_FRAMES) return 0f
            val slot = ((head / PLAYBACK_LEVEL_CHUNK_FRAMES.toLong()).toInt()) and PLAYBACK_LEVEL_RING_MASK
            val level = Float.fromBits(levelRingBits.get(slot))
            return if (level.isFinite()) level.coerceIn(0f, 1f) else 0f
        }

        override fun onAudioChunk(samples: FloatArray, sampleRate: Int, isFinal: Boolean, generation: Long) {
            val playbackGeneration = queue.current()
            if (!enabled || closed.get() || !sessionActive()) return
            if (queue.offer(playbackGeneration, samples, sampleRate, isFinal, generation)) LockSupport.unpark(writer)
        }

        fun interruptTurn(bargeIn: () -> Long) {
            synchronized(writerLock) {
                val previous = queue.current()
                try {
                    queue.interrupt(bargeIn)
                } finally {
                    // Silence the active AudioTrack synchronously even if bargeIn is cancelled.
                    finishTurn("barge_in", previous.dropped.get(), discard = true)
                }
            }
            LockSupport.unpark(writer)
        }

        private fun writeAudio() {
            var generation = queue.current()
            var packet: PlaybackQueue.Packet? = null
            var offset = 0
            var paddingRemaining: Int? = null
            val silence = FloatArray(PLAYBACK_LEVEL_CHUNK_FRAMES)
            val buffer = PlaybackBuffer()
            var lastProgressMs = 0L
            var attemptedIdleTrack = false
            try {
                android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_AUDIO)
                while (!closed.get() && sessionActive()) {
                    val waitNs = synchronized(writerLock) {
                        val latest = queue.current()
                        if (generation !== latest) {
                            finishTurn("discarded", generation.dropped.get())
                            if (trackUsage != audioUsage) {
                                releaseTrack()
                                attemptedIdleTrack = false
                            }
                            generation = latest
                            packet = null
                            buffer.reset()
                        }
                        if (closed.get() || !enabled) return@synchronized 50_000_000L

                        hardwareDrain.get()?.let { drain ->
                            val remainingNs = drain.endNs - SystemClock.elapsedRealtimeNanos()
                            if (remainingNs > 0) return@synchronized remainingNs
                            buffer.reset()
                            finishTurn("drained", generation.dropped.getAndSet(0), discard = false)
                        }

                        if (packet == null && !buffer.draining) {
                            packet = queue.poll(generation)
                            if (packet != null) {
                                offset = 0
                                paddingRemaining = null
                                lastProgressMs = SystemClock.elapsedRealtime()
                            }
                        }
                        val current = packet
                        if (current == null) {
                            if (!attemptedIdleTrack && audioUsage == AudioAttributes.USAGE_VOICE_COMMUNICATION && track == null) {
                                attemptedIdleTrack = true
                                try {
                                    openTrack(OmniEngine.OUTPUT_SAMPLE_RATE, audioUsage)
                                } catch (error: Exception) {
                                    Log.w(TAG, "Could not prepare the call playback track", error)
                                }
                            }
                            val player = track
                            when (buffer.onIdle(player?.let(::unplayedFrames) ?: 0L)) {
                                PlaybackBuffer.Action.PAUSE -> {
                                    // Keep the remaining PCM and playback head for the next burst.
                                    checkNotNull(player).pause()
                                    continuity.onPause(SystemClock.elapsedRealtime())
                                    audibleGeneration.set(-1L)
                                }
                                else -> Unit
                            }
                            return@synchronized if (buffer.playing) 2_000_000L else 50_000_000L
                        }

                        check(current.sampleRate == OmniEngine.OUTPUT_SAMPLE_RATE)
                        if (offset < current.samples.size && track == null) {
                            openTrack(current.sampleRate, audioUsage)
                        }
                        val player = track
                        fun write(samples: FloatArray, start: Int, size: Int): Int {
                            checkNotNull(player)
                            if (underrunsAtStart == null) underrunsAtStart = player.underrunCount
                            val count = player.write(samples, start, size, AudioTrack.WRITE_NON_BLOCKING)
                            check(count >= 0) { "Omni audio write failed ($count)" }
                            if (count == 0) {
                                check(SystemClock.elapsedRealtime() - lastProgressMs < 2_000L) {
                                    "Omni audio output stalled while writing"
                                }
                            } else {
                                recordWrittenChunk(samples, start, count)
                                lastProgressMs = SystemClock.elapsedRealtime()
                                lastAudioWriteElapsedMs.set(lastProgressMs)
                            }
                            return count
                        }

                        var trackPrefillCap = 0L
                        if (offset < current.samples.size) {
                            checkNotNull(player)
                            val remaining = current.samples.size - offset
                            trackPrefillCap = minOf(PLAYBACK_TRACK_MIN_FRAMES, player.bufferSizeInFrames).toLong()
                            val prefillRoom = if (buffer.playing) {
                                remaining.toLong()
                            } else {
                                (trackPrefillCap - unplayedFrames(player)).coerceAtLeast(0L)
                            }
                            val size = minOf(remaining.toLong(), prefillRoom).toInt()
                            if (size > 0) {
                                val count = write(current.samples, offset, size)
                                if (count == 0) return@synchronized 2_000_000L
                                offset += count
                            }
                        }

                        val pcmWritten = offset == current.samples.size
                        val queuedFollowUpFrames = queue.queuedFrames(generation)
                        val endOfAudioStream = shouldStopTrackOnFinalPacket(current.isFinal, queuedFollowUpFrames)
                        if (pcmWritten && endOfAudioStream && player != null && Build.VERSION.SDK_INT < 31) {
                            // Legacy streaming tracks may wait for a full buffer after play().
                            val padding = paddingRemaining ?: if (!buffer.playing || playbackHead(player) == 0L) {
                                buffer.finalPaddingFrames(unplayedFrames(player), player.bufferSizeInFrames)
                            } else {
                                0
                            }
                            paddingRemaining = padding
                            if (padding > 0) {
                                val count = write(silence, 0, minOf(padding, silence.size))
                                paddingRemaining = padding - count
                                if (paddingRemaining != 0) return@synchronized if (count == 0) 2_000_000L else 0L
                            }
                        }
                        val trackUnplayed = player?.let(::unplayedFrames) ?: 0L
                        val currentRemaining = (current.samples.size - offset).toLong()
                        val totalBuffered = trackUnplayed + currentRemaining + queuedFollowUpFrames
                        val finalPending = current.isFinal || queue.hasFinal(generation)
                        if (buffer.onPacket(totalBuffered, finalPending, pcmWritten && endOfAudioStream) == PlaybackBuffer.Action.PLAY) {
                            checkNotNull(player).play()
                            val nowMs = SystemClock.elapsedRealtime()
                            continuity.onPlay(nowMs)
                            lastProgressMs = nowMs
                            audibleGeneration.set(generation.id)
                        }
                        if (pcmWritten) {
                            packet = null
                            if (endOfAudioStream) {
                                // MODE_STREAM stop drains submitted frames on the audio server.
                                // Allow that playback to finish before writing the next turn.
                                if (player != null && underrunsAtStart != null) {
                                    val written = writtenFrames.get()
                                    val head = playbackHead(player).coerceAtMost(written)
                                    val drain = PlaybackDrain(head, written, SystemClock.elapsedRealtimeNanos(), current.sampleRate)
                                    hardwareDrain.set(drain)
                                    player.stop()
                                }
                                if (hardwareDrain.get()?.let { it.endFrame > it.startFrame } != true) {
                                    buffer.reset()
                                    finishTurn("drained", generation.dropped.getAndSet(0), discard = false)
                                }
                            }
                        } else if (!buffer.playing && trackUnplayed >= trackPrefillCap) {
                            // AudioTrack is pre-filled and paused while waiting for the jitter cushion
                            // or final marker; park until offer() unparks us instead of busy-writing.
                            return@synchronized 50_000_000L
                        }
                        0L
                    }
                    if (waitNs > 0) LockSupport.parkNanos(waitNs)
                }
            } catch (error: Exception) {
                if (!closed.get() && sessionActive()) onError(error)
            } finally {
                synchronized(writerLock) {
                    closed.set(true)
                    queue.discard()
                    try {
                        finishTurn("closed", generation.dropped.get())
                    } finally {
                        releaseTrack()
                    }
                }
            }
        }

        private fun playbackHead(player: AudioTrack): Long =
            player.playbackHeadPosition.toLong() and 0xFFFF_FFFFL

        private fun unplayedFrames(player: AudioTrack): Long =
            (writtenFrames.get() - playbackHead(player)).coerceAtLeast(0L)

        private fun finishTurn(reason: String, dropped: Int, discard: Boolean = true) {
            val player = track ?: run {
                continuity.reset()
                return
            }
            audibleGeneration.set(-1L)
            hardwareDrain.set(null)
            lastAudioWriteElapsedMs.set(0L)
            val baseline = underrunsAtStart
            if (baseline != null) {
                if (discard) {
                    player.pause()
                    player.flush()
                }
                Log.i(
                    "OmniPerf",
                    "AudioTrack turn=$reason pauses=${continuity.pauseCount} pause_ms=${continuity.totalPauseMs} max_pause_ms=${continuity.maxPauseMs} underruns=${player.underrunCount - baseline} droppedPackets=$dropped",
                )
                underrunsAtStart = null
            }
            continuity.reset()
            clearLevelRing()
        }

        private fun releaseTrack() {
            val player = trackRef.getAndSet(null)
            track = null
            if (player != null) {
                try {
                    releasedUnderruns.addAndGet(player.underrunCount)
                } finally {
                    player.release()
                }
            }
        }

        fun discardQueuedAudio() {
            synchronized(writerLock) { queue.discard() }
            LockSupport.unpark(writer)
        }

        private fun openTrack(rate: Int, usage: Int): AudioTrack = createTrack(rate, usage).also {
            track = it
            trackRef.set(it)
        }

        @Suppress("DEPRECATION") // Request the flag alongside performance mode on supported releases.
        private fun createTrack(rate: Int, usage: Int): AudioTrack {
            trackUsage = usage
            val encoding = AudioFormat.ENCODING_PCM_FLOAT
            val buffer = AudioTrack.getMinBufferSize(rate, AudioFormat.CHANNEL_OUT_MONO, encoding)
            check(buffer > 0)
            val format = AudioFormat.Builder()
                .setSampleRate(rate)
                .setEncoding(encoding)
                .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                .build()
            val player = buildPlaybackWithFallback(Build.VERSION.SDK_INT, onRejection = {
                Log.w(TAG, "Low-latency audio track unavailable", it)
            }) { lowLatency ->
                val attributes = AudioAttributes.Builder()
                    .setUsage(usage)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                if (shouldAllowPlaybackCapture(Build.VERSION.SDK_INT, usage)) {
                    attributes.setAllowedCapturePolicy(AudioAttributes.ALLOW_CAPTURE_BY_ALL)
                }
                val builder = AudioTrack.Builder().setAudioFormat(format).setTransferMode(AudioTrack.MODE_STREAM)
                if (lowLatency && Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    attributes.setFlags(AudioAttributes.FLAG_LOW_LATENCY)
                    builder.setPerformanceMode(AudioTrack.PERFORMANCE_MODE_LOW_LATENCY)
                }
                val bufferBytes = if (lowLatency) maxOf(buffer, PLAYBACK_TRACK_MIN_FRAMES * Float.SIZE_BYTES)
                    else maxOf(buffer * 2, rate / 2 * Float.SIZE_BYTES)
                val track = builder.setAudioAttributes(attributes.build()).setBufferSizeInBytes(bufferBytes).build()
                try {
                    check(track.state == AudioTrack.STATE_INITIALIZED)
                    if (lowLatency) check(track.bufferSizeInFrames >= PLAYBACK_TRACK_MIN_FRAMES)
                    if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                        track.setStartThresholdInFrames(1)
                    }
                    track
                } catch (error: Exception) {
                    runCatchingNonCancellation { track.release() }
                    throw error
                }
            }
            if (usage == AudioAttributes.USAGE_VOICE_COMMUNICATION) {
                routeVoiceCommToLoudspeakerIfNoHeadset(player)
            }
            return player
        }

        private fun routeVoiceCommToLoudspeakerIfNoHeadset(player: AudioTrack) {
            runCatchingNonCancellation {
                val am = appContext.getSystemService(AudioManager::class.java) ?: return
                val outputs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
                val hasExternalHeadset = outputs.any { dev ->
                    when (dev.type) {
                        AudioDeviceInfo.TYPE_WIRED_HEADSET,
                        AudioDeviceInfo.TYPE_WIRED_HEADPHONES,
                        AudioDeviceInfo.TYPE_BLUETOOTH_A2DP,
                        AudioDeviceInfo.TYPE_BLUETOOTH_SCO,
                        AudioDeviceInfo.TYPE_USB_HEADSET -> true
                        else -> Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                            (dev.type == AudioDeviceInfo.TYPE_BLE_HEADSET ||
                                dev.type == AudioDeviceInfo.TYPE_BLE_SPEAKER)
                    }
                }
                if (!hasExternalHeadset) {
                    outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
                        ?.let { speaker -> player.setPreferredDevice(speaker) }
                }
            }
        }

        override fun close() {
            closed.set(true)
            queue.discard()
            LockSupport.unpark(writer)
            writer.interrupt()
            try {
                writer.join(2_000L)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
            }
            if (writer.isAlive) Log.w(TAG, "Omni audio writer is still running after close")
        }
    }

    internal data class DuplexUnitDispatchPlan(
        val pushAudio: Boolean,
        val attachVision: Boolean,
        val trailingSilence: Boolean = false,
        val deferSpeech: Boolean = false,
    )

    internal class DuplexTrailingSilence {
        private val capturedSamples = ArrayDeque<Int>(TRAILING_SILENCE_UNITS_AFTER_SPEECH)
        var remaining = 0
            private set

        fun clear() {
            remaining = 0
            capturedSamples.clear()
        }

        fun onSpeech() {
            clear()
            remaining = TRAILING_SILENCE_UNITS_AFTER_SPEECH
        }

        fun onQuiet(samples: Int) {
            if (samples > 0 && capturedSamples.size < remaining) capturedSamples.addLast(samples)
        }

        fun trySubmit(inFlight: Int, submit: (Int) -> Boolean) {
            val samples = capturedSamples.firstOrNull() ?: return
            if (inFlight < 2 && submit(samples)) {
                capturedSamples.removeFirst()
                remaining--
            }
        }
    }

    internal class DuplexQuietTail(sampleRate: Int) {
        private val requiredQuietSamples = sampleRate * 360 / 1_000
        private val cleanQuietSamples = sampleRate * 260 / 1_000
        private val flushAlignmentSamples = sampleRate / 10
        private var speechPending = false
        private var voiceOnlyThroughout = false
        private var confidentSpeech = false
        private var quietSamples = 0
        var unitSawSpeech = false
            private set

        fun onFrame(hasSpeech: Boolean, sampleCount: Int, voiceOnly: Boolean, vad: OmniAudioVad) {
            // Remember the first of the two onset frames, even across a one-second unit boundary.
            if (!speechPending && !hasSpeech) {
                voiceOnlyThroughout = voiceOnly
                return
            }
            voiceOnlyThroughout = voiceOnlyThroughout && voiceOnly
            if (hasSpeech) {
                if (quietSamples > 0) confidentSpeech = false
                confidentSpeech = confidentSpeech || vad.confidentVoice
                speechPending = true
                unitSawSpeech = true
                quietSamples = 0
            } else {
                if (!vad.quietFrame) confidentSpeech = false
                quietSamples += sampleCount
            }
        }

        fun isReady(unitSamples: Int): Boolean {
            val required = if (voiceOnlyThroughout && confidentSpeech) cleanQuietSamples else requiredQuietSamples
            return speechPending && quietSamples >= required &&
                unitSamples > 0 && unitSamples % flushAlignmentSamples == 0
        }

        fun onUnitFlushed(quietTailReady: Boolean) {
            unitSawSpeech = false
            // A cap-only flush ends the PCM unit while the utterance is still pending.
            if (quietTailReady) reset()
        }

        fun reset() {
            speechPending = false
            voiceOnlyThroughout = false
            confidentSpeech = false
            unitSawSpeech = false
            quietSamples = 0
        }
    }

    internal class AudioPreRollRing(val capacitySamples: Int = SPEECH_PREROLL_SAMPLES) {
        private val ring = FloatArray(capacitySamples.coerceAtLeast(0))
        private var writePos = 0
        var size: Int = 0
            private set

        fun clear() {
            writePos = 0
            size = 0
        }

        fun write(frame: FloatArray, frameCount: Int = frame.size) {
            val cap = ring.size
            val n = frameCount.coerceIn(0, frame.size)
            if (n <= 0 || cap <= 0) return
            if (n >= cap) {
                System.arraycopy(frame, n - cap, ring, 0, cap)
                writePos = 0
                size = cap
                return
            }
            val firstCopy = minOf(n, cap - writePos)
            System.arraycopy(frame, 0, ring, writePos, firstCopy)
            val remain = n - firstCopy
            if (remain > 0) {
                System.arraycopy(frame, firstCopy, ring, 0, remain)
            }
            writePos = (writePos + n) % cap
            size = minOf(cap, size + n)
        }

        fun drainInto(dest: FloatArray): Int {
            val cap = ring.size
            val n = minOf(size, dest.size)
            if (n <= 0 || cap <= 0) {
                clear()
                return 0
            }
            val start = (writePos - n + cap) % cap
            val firstCopy = minOf(n, cap - start)
            System.arraycopy(ring, start, dest, 0, firstCopy)
            val remain = n - firstCopy
            if (remain > 0) {
                System.arraycopy(ring, 0, dest, firstCopy, remain)
            }
            clear()
            return n
        }
    }

    internal companion object {
        const val TAG = "OmniVoiceSession"
        const val MAX_RECORD_SECONDS = 15
        private const val SPEECH_ONSET_FRAME_WAIT_MS = 300L
        const val SIMPLEX_CTX_TOKENS = 2048
        const val DUPLEX_CTX_TOKENS = 4096
        const val MIN_SAMPLES = OmniEngine.INPUT_SAMPLE_RATE * 300 / 1_000
        const val RECORD_TAIL_MS = 120L
        const val AI_SPEAKING_HOLD_MS = 350L
        const val AUDIO_LEVEL_INTERVAL_MS = 40L // ~25 Hz live full-duplex audio waveform tick
        const val LIVE_SUBTITLE_POLL_MS = 40L // ~25 FPS token-by-token live streaming subtitle tick
        const val AI_LEVEL_FULL_SCALE_RMS = 0.12f
        private val HELD_TRANSCRIPT_CONTROL_TAGS =
            Regex("<\\|[a-zA-Z0-9_]+\\|>|</?user_audio_slot>|</?ref>", RegexOption.IGNORE_CASE)
        internal const val MAX_BACKFILL_TURNS = 8
        internal const val MAX_BACKFILL_WALL_MS = 12_000L
        const val TRAILING_SILENCE_UNITS_AFTER_SPEECH = 2
        const val VISION_SPEECH_MIN_INTERVAL_MS = 2_500L
        const val FAST_Q8_SPEECH_VISION_MIN_INTERVAL_MS = 950L
        const val FAST_Q8_IDLE_VISION_FAST_INTERVAL_MS = 950L
        const val FAST_Q8_IDLE_VISION_DEFAULT_INTERVAL_MS = 1_300L
        const val FAST_Q8_VISION_COST_1HZ_CEILING_MS = 550
        const val SPEECH_PREROLL_SAMPLES = 3_200 // 200 ms @ 16 kHz
        const val PLAYBACK_TRACK_MIN_FRAMES = OmniEngine.OUTPUT_SAMPLE_RATE * 240 / 1000
        const val PLAYBACK_PREFILL_FRAMES = OmniEngine.OUTPUT_SAMPLE_RATE * 1_050L / 1_000L
        const val PLAYBACK_REBUFFER_FRAMES = OmniEngine.OUTPUT_SAMPLE_RATE * 1_200L / 1_000L
        const val PLAYBACK_PAUSE_CUSHION_FRAMES = OmniEngine.OUTPUT_SAMPLE_RATE * 50 / 1000
        const val PLAYBACK_LEVEL_CHUNK_FRAMES = 960 // 40 ms @ 24 kHz
        const val PLAYBACK_LEVEL_RING_SIZE = 512 // 512 * 40 ms = 20.48 s power-of-2 ring
        const val PLAYBACK_LEVEL_RING_MASK = PLAYBACK_LEVEL_RING_SIZE - 1
        const val PLAYBACK_ACTIVE_MIN_FRAMES = 480L // 20 ms @ 24 kHz
        const val MAX_PLAUSIBLE_PENDING_FRAMES = OmniEngine.OUTPUT_SAMPLE_RATE * 12L
        const val MAX_PLAYBACK_QUEUED_FRAMES = OmniEngine.OUTPUT_SAMPLE_RATE * 30L

        internal suspend fun evictIdleOmniPeers(targets: Set<EngineCapabilityArbitrator.PeerStack>) {
            if (EngineCapabilityArbitrator.PeerStack.TTS in targets) {
                TtsEngine.releaseIdleIfUnowned()
            }
            if (EngineCapabilityArbitrator.PeerStack.IMAGE in targets) {
                DualStackArbitrator.releaseIdleImageEngineIfUnowned(ImageEngine.getInstanceOrNull())
            }
            if (EngineCapabilityArbitrator.PeerStack.LLM in targets) {
                val llama = LlamaEngine.getInstanceOrNull()
                if (llama != null && !llama.isLocalApiUserExposed &&
                    (llama.isLoadedForImageArbitration() || llama.activeLocalServerPorts().isNotEmpty())
                ) {
                    llama.unloadModel()
                }
            }
        }

        internal suspend fun arbitrateInSessionUpgrade(
            context: Context,
            model: ModelInfo,
            hasVision: Boolean,
            duplexMode: Boolean,
        ): EngineCapabilityArbitrator.ArbitrationDecision = arbitrateInSessionUpgrade(
            model = model,
            hasVision = hasVision,
            duplexMode = duplexMode,
            awaitCapabilities = { EngineCapabilityArbitrator.awaitRuntimeCapabilities(context) },
            sampleMemory = { EngineCapabilityArbitrator.sampleLiveMemory(context) },
            snapshotStacks = { EngineCapabilityArbitrator.snapshotActiveStacks() },
            evictIdlePeers = { targets -> evictIdleOmniPeers(targets) },
        )

        internal suspend fun arbitrateInSessionUpgrade(
            model: ModelInfo,
            hasVision: Boolean,
            duplexMode: Boolean,
            awaitCapabilities: suspend () -> Pair<Boolean, RuntimeCapabilities?>,
            sampleMemory: () -> EngineCapabilityArbitrator.LiveMemorySignal,
            snapshotStacks: suspend () -> EngineCapabilityArbitrator.ActiveStacksSnapshot,
            evictIdlePeers: suspend (Set<EngineCapabilityArbitrator.PeerStack>) -> Unit,
            sdkInt: Int = Build.VERSION.SDK_INT,
            abi: String = Build.SUPPORTED_ABIS.firstOrNull().orEmpty(),
            quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
            sessionFaults: EngineCapabilityArbitrator.SessionFaultTracker = EngineCapabilityArbitrator.sessionFaults,
        ): EngineCapabilityArbitrator.ArbitrationDecision = arbitrateOmniStart(
            model = model,
            hasVision = hasVision,
            duplexMode = duplexMode,
            allowBorrowResidentLlm = false,
            awaitCapabilities = awaitCapabilities,
            sampleMemory = sampleMemory,
            // Caller already holds the Omni LLM lease; mask self-owned llmLoaded/llmBusy
            // while still checking llmLocalApiExposed, IMAGE/TTS peer state, and live RAM redlines.
            snapshotStacks = { snapshotStacks().copy(llmLoaded = false, llmBusy = false) },
            evictIdlePeers = evictIdlePeers,
            sdkInt = sdkInt,
            abi = abi,
            quarantine = quarantine,
            sessionFaults = sessionFaults,
        )

        internal suspend fun arbitrateOmniStart(
            model: ModelInfo,
            hasVision: Boolean,
            duplexMode: Boolean,
            allowBorrowResidentLlm: Boolean,
            awaitCapabilities: suspend () -> Pair<Boolean, RuntimeCapabilities?>,
            sampleMemory: () -> EngineCapabilityArbitrator.LiveMemorySignal,
            snapshotStacks: suspend () -> EngineCapabilityArbitrator.ActiveStacksSnapshot,
            evictIdlePeers: suspend (Set<EngineCapabilityArbitrator.PeerStack>) -> Unit,
            sdkInt: Int = Build.VERSION.SDK_INT,
            abi: String = Build.SUPPORTED_ABIS.firstOrNull().orEmpty(),
            quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
            sessionFaults: EngineCapabilityArbitrator.SessionFaultTracker = EngineCapabilityArbitrator.sessionFaults,
        ): EngineCapabilityArbitrator.ArbitrationDecision {
            val (probed, runtime) = awaitCapabilities()
            var memory = sampleMemory()
            var decision = EngineCapabilityArbitrator.evaluateOmniDuplex(
                model = model,
                runtime = runtime,
                probed = probed,
                sdkInt = sdkInt,
                abi = abi,
                hasVision = hasVision,
                duplexMode = duplexMode,
                memory = memory,
                stacks = snapshotStacks(),
                allowBorrowResidentLlm = allowBorrowResidentLlm,
                quarantine = quarantine,
            )
            // Bounded multi-round idle peer eviction: handles sequential idle-peer transitions
            // (e.g., evicting IMAGE/TTS then LLM under lowMemory) without looping indefinitely.
            var evictRounds = 0
            while (decision.status == EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST &&
                decision.evictTargets.isNotEmpty() &&
                evictRounds < 2
            ) {
                evictIdlePeers(decision.evictTargets)
                evictRounds++
                memory = sampleMemory()
                decision = EngineCapabilityArbitrator.evaluateOmniDuplex(
                    model = model,
                    runtime = runtime,
                    probed = probed,
                    sdkInt = sdkInt,
                    abi = abi,
                    hasVision = hasVision,
                    duplexMode = duplexMode,
                    memory = memory,
                    stacks = snapshotStacks(),
                    allowBorrowResidentLlm = allowBorrowResidentLlm,
                    quarantine = quarantine,
                )
            }
            if (decision.status != EngineCapabilityArbitrator.DecisionStatus.ADMIT &&
                decision.status != EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED
            ) {
                throwForRejectedDecision(
                    decision = decision,
                    memory = memory,
                    hasVision = hasVision,
                    sessionFaults = sessionFaults,
                )
            }
            sessionFaults.clear(EngineCapabilityArbitrator.EngineKind.OMNI_DUPLEX)
            return decision
        }

        internal fun throwForRejectedDecision(
            decision: EngineCapabilityArbitrator.ArbitrationDecision,
            memory: EngineCapabilityArbitrator.LiveMemorySignal,
            hasVision: Boolean,
            sessionFaults: EngineCapabilityArbitrator.SessionFaultTracker = EngineCapabilityArbitrator.sessionFaults,
        ): Nothing {
            sessionFaults.record(
                EngineCapabilityArbitrator.EngineKind.OMNI_DUPLEX,
                decision.primaryReason?.wireCode ?: decision.status.name,
            )
            if (EngineCapabilityArbitrator.ArbitrationReason.PEER_IMAGE_BUSY in decision.reasons) {
                throw DualStackBusyException(
                    DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE,
                    decision.formatDiagnosticSummary(),
                )
            }
            if (EngineCapabilityArbitrator.ArbitrationReason.PEER_LLM_BUSY in decision.reasons) {
                throw DualStackBusyException(
                    DualStackBusyException.Reason.LLM_GENERATION_ACTIVE,
                    decision.formatDiagnosticSummary(),
                )
            }
            if (EngineCapabilityArbitrator.ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW in decision.reasons ||
                EngineCapabilityArbitrator.ArbitrationReason.OS_LOW_MEMORY in decision.reasons
            ) {
                val availMiB = memory.availableRamBytes.takeIf { it > 0L }?.div(1024L * 1024L)
                    ?: readProcMemAvailableMiB()
                throw OmniInitException(
                    availableMiB = availMiB,
                    hasVision = hasVision,
                    hyperOsDmaBufCapped = decision.memoryWindow.hyperOsDmaBufCapped,
                )
            }
            throw OmniArbitrationException(decision)
        }

        internal fun shouldStopTrackOnFinalPacket(packetIsFinal: Boolean, queuedFollowUpFrames: Long): Boolean =
            packetIsFinal && queuedFollowUpFrames <= 0L

        internal fun sanitizeHeldTranscript(transcript: String): String =
            transcript.replace(HELD_TRANSCRIPT_CONTROL_TAGS, "").trim()

        internal fun isCapturedAudioStale(
            capturedMicGen: Long,
            currentMicGen: Long,
            capturedMuted: Boolean,
            currentMuted: Boolean,
        ): Boolean = currentMuted || capturedMuted || capturedMicGen != currentMicGen

        internal fun isCapturedFrameValid(
            frame: OmniDuplexImage?,
            cameraEnabledNow: Boolean,
            camGenBeforeCapture: Long,
            camGenNow: Long,
        ): Boolean = frame != null && cameraEnabledNow && camGenBeforeCapture == camGenNow

        internal inline fun <T> buildPlaybackWithFallback(
            sdkInt: Int,
            onRejection: (RuntimeException) -> Unit,
            build: (lowLatency: Boolean) -> T,
        ): T {
            if (sdkInt >= Build.VERSION_CODES.O) {
                try {
                    return build(true)
                } catch (error: RuntimeException) {
                    if (error is CancellationException) throw error
                    onRejection(error)
                }
            }
            return build(false)
        }

        internal fun resolveDuplexUnitAudioPayload(
            audioUnit: FloatArray,
            silence: FloatArray,
            wasInitialOpenUnit: Boolean,
            hasUserSpeech: Boolean,
            hasImageBytes: Boolean,
            aiSpeechActive: Boolean,
        ): FloatArray? {
            // While AI speech/playback is active on Vulkan0 (Token2Wav), omit silent 16 kHz PCM
            // on non-initial silent continuation ticks without vision so DuplexPipeline skips
            // the 313.5M APM Vulkan0 encode. Post-utterance trailing-silence ticks (when AI is
            // not yet speaking and Token2Wav is idle) send zero PCM so MiniCPM-o 5.5 receives
            // the end-of-speech silence <user_audio_slot> cue to flip <|listen|> -> <|speak|>.
            if (hasUserSpeech) return audioUnit
            if (!wasInitialOpenUnit && !hasImageBytes && aiSpeechActive) return null
            return silence
        }

        internal const val MAX_VISION_CAPTURE_STAMP_LAG_MS = 500L

        internal fun resolveVisionPushTimestampMs(capturedAtMs: Long, enqueueElapsedMs: Long): Long =
            if (capturedAtMs in 1L..enqueueElapsedMs &&
                enqueueElapsedMs - capturedAtMs <= MAX_VISION_CAPTURE_STAMP_LAG_MS
            ) {
                capturedAtMs
            } else {
                enqueueElapsedMs
            }

        internal fun idleVisionCooldownElapsed(nowMs: Long, lastAcceptedMs: Long, costMs: Int): Boolean {
            val intervalMs = if (costMs in 1..FAST_Q8_VISION_COST_1HZ_CEILING_MS) {
                FAST_Q8_IDLE_VISION_FAST_INTERVAL_MS
            } else {
                FAST_Q8_IDLE_VISION_DEFAULT_INTERVAL_MS
            }
            return lastAcceptedMs <= 0L || nowMs - lastAcceptedMs >= intervalMs
        }

        internal fun planDuplexAudioUnitDispatch(
            isInitialOpenUnit: Boolean,
            hasUserSpeech: Boolean,
            trailingSilenceAfterSpeech: Int,
            modelSpeakingTurnActive: Boolean,
            playbackAiSpeaking: Boolean,
            pendingUnitsInEngine: Int,
            cameraEnabled: Boolean,
            visionRefreshRequested: Boolean = false,
            nowElapsedMs: Long = 0L,
            lastVisionPushElapsedMs: Long = 0L,
            fastDuplexVision1Hz: Boolean = false,
        ): DuplexUnitDispatchPlan {
            val safePending = pendingUnitsInEngine.coerceAtLeast(0)
            val safeTrailing = trailingSilenceAfterSpeech.coerceAtLeast(0)
            val speechVisionMinIntervalMs = if (fastDuplexVision1Hz) {
                FAST_Q8_SPEECH_VISION_MIN_INTERVAL_MS
            } else {
                VISION_SPEECH_MIN_INTERVAL_MS
            }

            // 1. Initial call-open unit (seq == 1): always push greeting/context unit + initial scene frame.
            if (isInitialOpenUnit) {
                return DuplexUnitDispatchPlan(
                    pushAudio = true,
                    attachVision = cameraEnabled,
                )
            }

            // 2. Active user speech: reset 2-unit trailing pause and attach vision (1 Hz / 1.0 s when
            //    fast Q8_0 16x 64-tok duplex vision is active, else every 2.5 s) when safePending == 0.
            //    Suppress non-forced video while AI is actively speaking so a 69-token video prefill
            //    does not freeze HTP0 and starve TTS/T2W audio mid-reply.
            if (hasUserSpeech) {
                if (safePending >= 2) {
                    return DuplexUnitDispatchPlan(
                        pushAudio = false,
                        attachVision = false,
                        deferSpeech = true,
                    )
                }
                val aiSpeaking = modelSpeakingTurnActive || playbackAiSpeaking
                val visionCooldownReady = visionRefreshRequested ||
                    lastVisionPushElapsedMs <= 0L ||
                    (nowElapsedMs - lastVisionPushElapsedMs) >= speechVisionMinIntervalMs
                val shouldAttachVision = cameraEnabled && safePending == 0 && visionCooldownReady &&
                    (!aiSpeaking || visionRefreshRequested)
                return DuplexUnitDispatchPlan(
                    pushAudio = true,
                    attachVision = shouldAttachVision,
                )
            }

            // Forward captured trailing quiet before idle vision or AI continuation ticks.
            // The producer keeps the cue queued until JNI returns a frame ID.
            if (safeTrailing > 0) {
                val canSubmit = safePending < 2
                return DuplexUnitDispatchPlan(
                    pushAudio = canSubmit,
                    attachVision = false,
                    trailingSilence = true,
                )
            }

            // Give the active reply one continuation at a time and keep vision off during playback.
            if (modelSpeakingTurnActive || playbackAiSpeaking) {
                return DuplexUnitDispatchPlan(
                    pushAudio = modelSpeakingTurnActive && safePending == 0,
                    attachVision = false,
                )
            }

            return DuplexUnitDispatchPlan(
                pushAudio = false,
                attachVision = false,
            )
        }

        internal fun computeFrameInferenceMs(res: OmniDuplexFrameResult): Int {
            val encode = if (res.msEncode.isFinite() && res.msEncode > 0.0) res.msEncode else 0.0
            val prefill = if (res.msPrefill.isFinite() && res.msPrefill > 0.0) res.msPrefill else 0.0
            val decode = if (res.msDecode.isFinite() && res.msDecode > 0.0) res.msDecode else 0.0
            val total = if (res.msTotal.isFinite() && res.msTotal > 0.0) res.msTotal else 0.0
            // Because t_dec_end = max(E, Q) + P + D and ms_decode = max(E - Q, 0) + P + D,
            // min(ms_total, ms_encode + ms_decode) equals exact per-frame (E + P + D) for all queue waits Q >= 0.
            val activeMs = when {
                decode > 0.0 && total > 0.0 -> minOf(total, encode + decode)
                decode > 0.0 -> encode + decode
                prefill > 0.0 || encode > 0.0 -> encode + prefill
                else -> total
            }
            return activeMs.roundToInt().coerceAtLeast(0)
        }

        private fun decrementFloorZero(counter: AtomicInteger): Int {
            while (true) {
                val cur = counter.get()
                val next = if (cur > 0) cur - 1 else 0
                if (counter.compareAndSet(cur, next)) return next
            }
        }

        internal fun computeNormalizedMicLevel(rms: Float, muted: Boolean = false): Float {
            if (muted || !rms.isFinite() || rms <= 0f) return 0f
            val dbfs = 20f * log10(rms)
            if (dbfs < -54f) return 0f
            // Expand quiet speech while keeping the calibrated floor and full-scale endpoints.
            return ((dbfs + 52f) / 36f).coerceIn(0f, 1f).pow(0.65f)
        }

        internal fun isShortRecording(heldSamples: Int): Boolean = heldSamples < MIN_SAMPLES

        internal fun needsVoiceTts(duplexMode: Boolean, spokenReply: Boolean): Boolean =
            duplexMode || spokenReply

        internal fun forceVideoCapture(explicitRefresh: Boolean, speechOnset: Boolean = false): Boolean =
            explicitRefresh || speechOnset

        internal fun resolveDuplexMaxSliceNums(
            forceScreenShareFrames: Boolean,
            isQuickVisionPrompt: Boolean = false,
            hyperOsDmaBufCapped: Boolean = false,
        ): Int = when {
            hyperOsDmaBufCapped -> 1
            forceScreenShareFrames || isQuickVisionPrompt -> 2
            else -> 1
        }

        internal fun resolveDuplexAudioUsage(useMediaAudio: Boolean): Int =
            if (useMediaAudio) AudioAttributes.USAGE_MEDIA else AudioAttributes.USAGE_VOICE_COMMUNICATION

        internal fun resolveDuplexVadAecEnabled(useMediaAudio: Boolean, aecAttached: Boolean): Boolean =
            !useMediaAudio && aecAttached

        @ChecksSdkIntAtLeast(api = Build.VERSION_CODES.Q)
        internal fun shouldAllowPlaybackCapture(sdkInt: Int, usage: Int): Boolean =
            sdkInt >= Build.VERSION_CODES.Q && usage == AudioAttributes.USAGE_MEDIA

        internal fun completedToolCallsForDispatch(text: String): List<OmniDuplexToolBridge.ParsedCall> {
            if (!text.contains("</tool_call>") && !text.contains("<|tool_call_end|>") && !text.contains("</function>")) {
                return emptyList()
            }
            return OmniDuplexToolBridge.extractCompleteCalls(text)
        }

        // Full-width CJK and ASCII clause/sentence boundary punctuation.
        private val SPEECH_CLAUSE_BOUNDARY_CHARS = charArrayOf(
            '\u3002', '\uFF01', '\uFF1F', '\uFF0C', '\uFF1B', '.', '!', '?', ',', ';', '\n',
        )

        internal fun hasUnclosedToolTag(rawText: String): Boolean {
            if (!rawText.contains('<')) return false
            val openStandard = rawText.lastIndexOf("<tool_call>")
            if (openStandard >= 0 && rawText.indexOf("</tool_call>", openStandard) < 0) return true
            val openAlt = rawText.lastIndexOf("<|tool_call_start|>")
            if (openAlt >= 0 && rawText.indexOf("<|tool_call_end|>", openAlt) < 0) return true
            val openFn = rawText.lastIndexOf("<function")
            if (openFn >= 0 && rawText.indexOf("</function>", openFn) < 0) return true
            return false
        }

        internal fun hasCompleteSpeechClause(text: String): Boolean =
            text.indexOfAny(SPEECH_CLAUSE_BOUNDARY_CHARS) >= 0

        internal fun spokenHardwareFallbackForDispatch(
            rawText: String,
            spokenText: String,
            allowIncomplete: Boolean,
        ): OmniDuplexToolBridge.ParsedCall? {
            if (hasUnclosedToolTag(rawText)) return null
            val cleanSpoken = OmniDuplexToolBridge.stripToolCallsForDisplay(spokenText)
            if (cleanSpoken.isEmpty()) return null
            if (!allowIncomplete && !hasCompleteSpeechClause(cleanSpoken)) return null
            return OmniDuplexToolBridge.inferSpokenHardwareFallback(cleanSpoken)
        }

        internal data class DuplexCaptureSpeechDecision(
            val triggerBargeIn: Boolean,
            val triggerSpeechOnsetCamera: Boolean,
            val bargeInFastFlushSamples: Int,
        )

        internal const val SPEECH_ONSET_QUIET_FRAMES = 10
        internal const val BARGE_IN_FAST_FLUSH_MS = 600
        internal const val BARGE_IN_MIN_POST_SPEECH_MS = 200

        internal fun evaluateCaptureSpeechFrame(
            vadBargeIn: Boolean,
            frameHasSpeech: Boolean,
            prevFrameHasSpeech: Boolean,
            modelSpeakingTurnActive: Boolean,
            bargeInPendingCommit: Boolean,
            quietSpeechFrames: Int,
            cameraEnabled: Boolean,
            sampleRate: Int = OmniEngine.INPUT_SAMPLE_RATE,
        ): DuplexCaptureSpeechDecision {
            val speechStartedDuringModelTurn = !prevFrameHasSpeech && frameHasSpeech && modelSpeakingTurnActive
            val triggerBargeIn = !bargeInPendingCommit && (vadBargeIn || speechStartedDuringModelTurn)
            val triggerSpeechOnsetCamera = frameHasSpeech && !triggerBargeIn &&
                quietSpeechFrames >= SPEECH_ONSET_QUIET_FRAMES && cameraEnabled
            return DuplexCaptureSpeechDecision(
                triggerBargeIn = triggerBargeIn,
                triggerSpeechOnsetCamera = triggerSpeechOnsetCamera,
                bargeInFastFlushSamples = sampleRate * BARGE_IN_FAST_FLUSH_MS / 1_000,
            )
        }

        internal fun computeBargeInFlushTargetSamples(
            currentUnitSamples: Int,
            fastFlushSamples: Int,
            maxUnitSamples: Int,
            minPostBargeInSamples: Int = maxUnitSamples * BARGE_IN_MIN_POST_SPEECH_MS / 1_000,
        ): Int = minOf(maxUnitSamples, maxOf(fastFlushSamples, currentUnitSamples + minPostBargeInSamples))

        internal suspend fun runUtteranceBackfill(
            pendingBackfill: List<Pair<Long, CapturedUtterance>>,
            isCancelled: () -> Boolean,
            canTranscribe: () -> Boolean,
            transcribe: suspend (CapturedUtterance) -> String,
            discard: (Int) -> Unit,
            onTranscribed: suspend (turnId: Long, transcript: String) -> Unit,
            onFallback: suspend (turnId: Long, durationMs: Long) -> Unit,
            maxTurns: Int = MAX_BACKFILL_TURNS,
            maxWallMs: Long = MAX_BACKFILL_WALL_MS,
            elapsedMs: () -> Long = { System.nanoTime() / 1_000_000L },
        ) {
            val reversed = pendingBackfill.asReversed()
            val resolved = HashSet<Long>(reversed.size)
            val startedAtMs = elapsedMs()
            var attempted = 0
            try {
                for ((turnId, capture) in reversed) {
                    if (isCancelled() || !canTranscribe()) break
                    if (attempted >= maxTurns) break
                    if (attempted > 0 && elapsedMs() - startedAtMs >= maxWallMs) break
                    if (!capture.wavFile.isFile) {
                        discard(capture.turnId)
                        resolved.add(turnId)
                        onFallback(turnId, capture.durationMs)
                        continue
                    }
                    attempted++
                    val raw = try {
                        transcribe(capture)
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        runCatchingNonCancellation { Log.w(TAG, "Post-call ASR backfill failed for turn=$turnId", e) }
                        ""
                    }
                    discard(capture.turnId)
                    val clean = sanitizeHeldTranscript(raw)
                    resolved.add(turnId)
                    if (clean.isNotBlank()) {
                        onTranscribed(turnId, clean)
                    } else {
                        onFallback(turnId, capture.durationMs)
                    }
                }
            } finally {
                for ((turnId, capture) in reversed) {
                    if (turnId !in resolved) {
                        discard(capture.turnId)
                        onFallback(turnId, capture.durationMs)
                    }
                }
            }
        }

        internal fun mergeLiveSubtitle(committedClean: String, liveClean: String): String {
            if (liveClean.isEmpty()) return committedClean
            if (committedClean.isEmpty()) return liveClean
            return when {
                liveClean.startsWith(committedClean) -> liveClean
                committedClean.startsWith(liveClean) -> committedClean
                else -> committedClean + liveClean
            }
        }

        private const val TRANSCRIBE_PROMPT_ZH = "逐字转写音频，保留原语言，只输出转写内容。"
        private const val DUPLEX_LANG_RULE_TOP_ZH = "语言规则（最高优先级）：严格跟随用户说话的语言回复！用户说中文时必须全程使用自然简洁的简体中文回答，绝对不要回复英文；用户说英文时用英文回答。"
        private const val DUPLEX_LANG_RULE_BOTTOM_ZH = "再次提醒：用户说中文时务必全程用中文回复，绝不切换成英文。"
        const val TRANSCRIBE_PROMPT =
            "Transcribe the audio verbatim in its original language. Output only the transcript. " +
                TRANSCRIBE_PROMPT_ZH
        const val REPLY_PROMPT =
            "Answer the user's spoken request concisely in the language they speak."
        const val DUPLEX_PROMPT = ""
        const val DEFAULT_DUPLEX_SYSTEM_PROMPT =
            "$DUPLEX_LANG_RULE_TOP_ZH\n" +
                "Language rule (highest priority): ALWAYS match the user's spoken language. Reply ONLY in Simplified Chinese when the user speaks Chinese, and in English only when the user speaks English.\n" +
                "Streaming Omni Conversation. Keep spoken replies brief, natural, and conversational.\n" +
                DUPLEX_LANG_RULE_BOTTOM_ZH

        internal fun resolveOmniAudioPath(directory: File, model: ModelInfo): String {
            if (ModelStorage.supportsSharedOmniSidecars(model)) {
                return ModelStorage.resolveEffectiveOmniAudioPath(directory, model) ?: File(directory, checkNotNull(model.audioFileName)).absolutePath
            }
            return resolveFirstExistingSidecar(
                directory,
                listOfNotNull(
                    "audio/MiniCPM-o-5-audio-Q8_0.gguf",
                    model.audioFileName,
                    "audio/MiniCPM-o-5-audio-F16.gguf",
                ),
            ) ?: File(directory, checkNotNull(model.audioFileName)).absolutePath
        }

        internal fun resolveOmniTtsPath(directory: File, model: ModelInfo): String {
            if (ModelStorage.supportsSharedOmniSidecars(model)) {
                return ModelStorage.resolveEffectiveOmniTtsPath(directory, model) ?: File(directory, checkNotNull(model.ttsFileName)).absolutePath
            }
            return resolveFirstExistingSidecar(
                directory,
                listOfNotNull(
                    "tts/MiniCPM-o-5-tts-Q8_0.gguf",
                    model.ttsFileName,
                    "tts/MiniCPM-o-5-tts-F16.gguf",
                ),
            ) ?: File(directory, checkNotNull(model.ttsFileName)).absolutePath
        }

        internal fun resolveOmniVisionPath(directory: File, model: ModelInfo): String =
            ModelStorage.resolveOmniVideoPath(directory, model).orEmpty()

        private fun resolveFirstExistingSidecar(directory: File, relativeCandidates: List<String>): String? {
            for (rel in relativeCandidates) {
                if (rel.isBlank()) continue
                val file = File(directory, rel)
                if (file.isFile && file.canRead() && file.length() > 64L && !File(file.path + ".part").exists()) {
                    return file.absolutePath
                }
            }
            return null
        }
    }
}
