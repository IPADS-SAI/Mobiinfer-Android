package com.mobiinfer.demo

import android.util.Log
import com.mobiinfer.demo.diagnostics.ExecutionPath
import com.mobiinfer.demo.diagnostics.RequestOutcome
import com.mobiinfer.demo.diagnostics.ServerRequestDiagnostics
import com.mobiinfer.demo.diagnostics.SessionLifecycleTracker
import com.mobiinfer.demo.tools.ToolExecutionResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.FlowCollector
import kotlinx.coroutines.flow.channelFlow
import java.util.concurrent.atomic.AtomicReference

/**
 * Coordinates single-turn chat generation for [LlamaEngine] across both the
 * loopback Server-First SSE path ([LocalServerChatClient]) and the legacy
 * native JNI token-streaming path, including diagnostics recording, ADPF/
 * memory-pressure bracketing, and post-vision-reload listener restoration.
 */
internal class LlamaGenerationCoordinator(
    private val serverFirstBridge: ServerFirstChatBridge,
    private val activeServerStreamJob: AtomicReference<Job?>,
    private val pendingNativeImages: MutableList<ByteArray>,
    private val lifecycleTracker: SessionLifecycleTracker,
    private val requestDiagnosticsStore: LlamaRequestDiagnosticsStore,
    private val adpfHint: AdpfPerformanceHint,
    private val localApiCoordinator: LlamaLocalApiCoordinator,
    private val onInferenceStarted: () -> Unit,
    private val onInferenceFinished: suspend () -> Unit,
    private val isServerFirstEnabled: () -> Boolean,
    private val isDenseServerFirstEnabled: () -> Boolean,
    private val isLoadedModelMoe: () -> Boolean,
    private val isLoadedDenseUsingEmbeddedServer: () -> Boolean,
    private val isLoadedHexagonNpu: () -> Boolean,
    private val hasBenchmarkRuntimeOverride: () -> Boolean,
    private val isVisionLoadedOnServer: () -> Boolean,
    private val setVisionLoadedOnServer: (Boolean) -> Unit,
    private val hasDeferredVisionOnServer: () -> Boolean,
    private val hasPendingNativeVideoPrefill: () -> Boolean,
    private val setPendingNativeVideoPrefill: (Boolean) -> Unit,
    private val isNativeHistorySyncedWithBridge: () -> Boolean,
    private val setNativeHistorySyncedWithBridge: (Boolean) -> Unit,
    private val activeContextSize: () -> Int,
    private val activeModelId: () -> String,
    private val activeBackendName: () -> String,
    private val isThinkingEnabled: () -> Boolean,
    private val samplingTemperature: () -> Float,
    private val isKvSnapshotEnabled: () -> Boolean,
    private val isContextFoldingEnabled: () -> Boolean = { true },
    private val isCancelRequested: () -> Boolean,
    private val clearCancelRequested: () -> Unit,
    private val clearReadyForSystemPrompt: () -> Unit,
    private val setState: (LlamaState) -> Unit,
    private val setPrefillProgress: (PrefillProgress?) -> Unit,
    private val hasPrefillProgress: () -> Boolean,
    private val setContextFoldStats: (ContextFolder.FoldStats?) -> Unit = {},
    private val setLastServerTurnMetrics: (ServerFirstChatBridge.TurnPerformanceMetrics?) -> Unit,
    private val readNativeDiagnosticsSafe: () -> ServerRequestDiagnostics?,
    private val syncVisionTokenLimitsIfNeeded: suspend () -> Unit,
    private val syncBridgeHistoryToNativeLocked: () -> Unit,
    private val prefillNativeImage: (ByteArray) -> Int,
    private val consumeDeferredVideoSliceRestore: () -> Unit = {},
    private val processUserPromptNative: (String, Int) -> Int,
    private val generateNextTokenNative: () -> String?,
    private val cancelGenerationNative: () -> Unit,
    private val readPerformanceStatsNative: () -> DoubleArray,
    private val wasContextTruncatedNative: () -> Boolean,
    private val nativeErrorSuffix: () -> String,
) {
    internal data class NativePerfFallback(
        val evalTokens: Int = 0,
        val prefillMs: Double = 0.0,
        val decodeTokens: Int = 0,
        val decodeMs: Double = 0.0,
        val visionMs: Double = 0.0,
    )

    companion object {
        private const val TAG = "LlamaEngine"
        private const val PROMPT_CONTEXT_OVERFLOW = 3
        private const val PROMPT_CONTEXT_OVERFLOW_RELOAD_REQUIRED = 4

        internal fun resolveExecutionPath(
            useServerFirst: Boolean,
            usesEmbeddedServer: Boolean,
        ): ExecutionPath = when {
            useServerFirst -> ExecutionPath.SERVER_FIRST
            usesEmbeddedServer -> ExecutionPath.LEGACY_MOE_JNI
            else -> ExecutionPath.DENSE_JNI
        }

        internal fun shouldRestoreVisionListenerAfterJniTurn(
            hasAnyImages: Boolean,
            pendingVideoPrefill: Boolean,
            visionLoadedOnServer: Boolean,
            usesEmbeddedServer: Boolean,
        ): Boolean = (hasAnyImages || pendingVideoPrefill) && !visionLoadedOnServer && usesEmbeddedServer

        internal fun extractNativePerfFallback(nativePerf: DoubleArray?): NativePerfFallback {
            if (nativePerf == null) return NativePerfFallback()
            val prefillMs = nativePerf.getOrNull(0)?.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0
            val evalTokens = nativePerf.getOrNull(1)?.takeIf { it.isFinite() && it >= 0.0 }?.toInt() ?: 0
            val decodeMs = nativePerf.getOrNull(2)?.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0
            val decodeTokens = nativePerf.getOrNull(3)?.takeIf { it.isFinite() && it >= 0.0 }?.toInt() ?: 0
            val visionMs = nativePerf.getOrNull(4)?.takeIf { it.isFinite() && it > 0.0 } ?: 0.0
            return NativePerfFallback(
                evalTokens = evalTokens,
                prefillMs = prefillMs,
                decodeTokens = decodeTokens,
                decodeMs = decodeMs,
                visionMs = visionMs,
            )
        }
    }

    private fun generateViaLocalServer(
        port: Int,
        token: String,
        request: LocalServerChatClient.ChatCompletionRequest,
        formatter: ServerFirstChatBridge.StreamChunkFormatter,
        completedOut: AtomicReference<LocalServerChatClient.StreamEvent.Completed?>,
    ): Flow<String> = channelFlow {
        val streamJob = currentCoroutineContext()[Job]
        activeServerStreamJob.set(streamJob)
        try {
            val completed = LocalServerChatClient.streamChatCompletion(
                port = port,
                internalToken = token,
                request = request,
                ioDispatcher = Dispatchers.IO,
            ) { ev ->
                when (ev) {
                    is LocalServerChatClient.StreamEvent.PrefillProgress -> {
                        adpfHint.onInferenceProgress()
                        if (ev.total > 0) {
                            setPrefillProgress(
                                PrefillProgress(
                                    processed = ev.processed,
                                    total = ev.total,
                                    cached = ev.cache,
                                    elapsedMs = ev.timeMs,
                                )
                            )
                        }
                    }
                    is LocalServerChatClient.StreamEvent.ReasoningDelta -> {
                        val chunk = formatter.onReasoningDelta(ev.text)
                        if (chunk.isNotEmpty()) {
                            if (hasPrefillProgress()) setPrefillProgress(null)
                            send(chunk)
                        }
                    }
                    is LocalServerChatClient.StreamEvent.ContentDelta -> {
                        val chunk = formatter.onContentDelta(ev.text)
                        if (chunk.isNotEmpty()) {
                            if (hasPrefillProgress()) setPrefillProgress(null)
                            send(chunk)
                        }
                    }
                    is LocalServerChatClient.StreamEvent.ToolCallDelta -> {
                        // Accumulated into Completed.toolCalls and emitted cleanly at turn end.
                    }
                    is LocalServerChatClient.StreamEvent.Completed -> {
                        completedOut.set(ev)
                        val tail = formatter.onCompleted(ev.toolCalls)
                        if (tail.isNotEmpty()) {
                            if (hasPrefillProgress()) setPrefillProgress(null)
                            send(tail)
                        }
                    }
                }
            }
            completedOut.compareAndSet(null, completed)
        } finally {
            activeServerStreamJob.compareAndSet(streamJob, null)
        }
    }

    internal fun isServerFirstActive(): Boolean {
        val hasAnyImages = serverFirstBridge.hasAnyImagesInConversation()
        val loopbackPort = localApiCoordinator.internalLoopbackPort
        val loopbackToken = localApiCoordinator.internalLoopbackToken
        val loadedMoe = isLoadedModelMoe()
        val denseEmbedded = isLoadedDenseUsingEmbeddedServer()
        return ServerFirstChatBridge.shouldUseServerFirst(
            flagEnabled = isServerFirstEnabled(),
            isHexagonNpuMoe = loadedMoe && isLoadedHexagonNpu(),
            loopbackPort = loopbackPort,
            internalToken = loopbackToken,
            hasBenchmarkRuntimeOverride = hasBenchmarkRuntimeOverride(),
            hasPendingOrHistoryImages = hasAnyImages,
            visionLoadedOnServer = isVisionLoadedOnServer(),
            hasDeferredVisionOnServer = hasDeferredVisionOnServer(),
            hasPendingVideoPrefill = hasPendingNativeVideoPrefill(),
            denseServerFirstEnabled = isDenseServerFirstEnabled() || denseEmbedded,
            isDenseUsingEmbeddedServer = denseEmbedded,
        )
    }

    suspend fun streamTurn(
        collector: FlowCollector<String>,
        message: String,
        predictLength: Int,
        completion: ReplyCompletion?,
    ) {
        val ctxSize = activeContextSize()
        val effectivePredictLength = ServerFirstChatBridge.resolveChatMaxTokens(
            contextSize = ctxSize,
            explicitPredictLength = predictLength.takeIf { it > 0 },
        )

        val hasAnyImages = serverFirstBridge.hasAnyImagesInConversation()
        if (hasAnyImages) {
            syncVisionTokenLimitsIfNeeded()
        }
        val loopbackPort = localApiCoordinator.internalLoopbackPort
        val loopbackToken = localApiCoordinator.internalLoopbackToken
        val loadedMoe = isLoadedModelMoe()
        val denseEmbedded = isLoadedDenseUsingEmbeddedServer()
        val useServerFirst = isServerFirstActive()

        val reqSeq = requestDiagnosticsStore.nextSequence()
        val reqStartNs = System.nanoTime()
        val lifecycleDelta = lifecycleTracker.consumeForRequest()
        val diagModelId = activeModelId()
        val diagBackend = activeBackendName()
        val kvSnapEnabledPref = isKvSnapshotEnabled()

        if (useServerFirst) {
            streamServerFirstTurn(
                collector = collector,
                completion = completion,
                port = loopbackPort,
                token = loopbackToken,
                message = message,
                effectivePredictLength = effectivePredictLength,
                activeContextSize = ctxSize,
                hasAnyImages = hasAnyImages,
                reqSeq = reqSeq,
                reqStartNs = reqStartNs,
                lifecycleDelta = lifecycleDelta,
                modelId = diagModelId,
                diagBackend = diagBackend,
                kvSnapEnabledPref = kvSnapEnabledPref,
            )
            return
        }

        streamLegacyJniTurn(
            collector = collector,
            completion = completion,
            message = message,
            effectivePredictLength = effectivePredictLength,
            activeContextSize = ctxSize,
            hasAnyImages = hasAnyImages,
            usesEmbeddedServer = loadedMoe || denseEmbedded,
            reqSeq = reqSeq,
            reqStartNs = reqStartNs,
            lifecycleDelta = lifecycleDelta,
            diagModelId = diagModelId,
            diagBackend = diagBackend,
            kvSnapEnabledPref = kvSnapEnabledPref,
        )
    }

    suspend fun streamToolFollowUpTurn(
        collector: FlowCollector<String>,
        results: List<ToolExecutionResult>,
        forceFinalSynthesis: Boolean,
        legacyFallbackPrompt: String,
        predictLength: Int,
        completion: ReplyCompletion?,
    ) {
        val ctxSize = activeContextSize()
        val effectivePredictLength = ServerFirstChatBridge.resolveChatMaxTokens(
            contextSize = ctxSize,
            explicitPredictLength = predictLength.takeIf { it > 0 },
        )

        val hasAnyImages = serverFirstBridge.hasAnyImagesInConversation()
        if (hasAnyImages) {
            syncVisionTokenLimitsIfNeeded()
        }
        val loopbackPort = localApiCoordinator.internalLoopbackPort
        val loopbackToken = localApiCoordinator.internalLoopbackToken
        val loadedMoe = isLoadedModelMoe()
        val denseEmbedded = isLoadedDenseUsingEmbeddedServer()
        val useServerFirst = isServerFirstActive()

        val reqSeq = requestDiagnosticsStore.nextSequence()
        val reqStartNs = System.nanoTime()
        val lifecycleDelta = lifecycleTracker.consumeForRequest()
        val diagModelId = activeModelId()
        val diagBackend = activeBackendName()
        val kvSnapEnabledPref = isKvSnapshotEnabled()

        if (useServerFirst) {
            streamServerFirstToolFollowUpTurn(
                collector = collector,
                completion = completion,
                port = loopbackPort,
                token = loopbackToken,
                results = results,
                forceFinalSynthesis = forceFinalSynthesis,
                effectivePredictLength = effectivePredictLength,
                activeContextSize = ctxSize,
                hasAnyImages = hasAnyImages,
                reqSeq = reqSeq,
                reqStartNs = reqStartNs,
                lifecycleDelta = lifecycleDelta,
                modelId = diagModelId,
                diagBackend = diagBackend,
                kvSnapEnabledPref = kvSnapEnabledPref,
            )
            return
        }

        streamLegacyJniTurn(
            collector = collector,
            completion = completion,
            message = legacyFallbackPrompt,
            effectivePredictLength = effectivePredictLength,
            activeContextSize = ctxSize,
            hasAnyImages = hasAnyImages,
            usesEmbeddedServer = loadedMoe || denseEmbedded,
            reqSeq = reqSeq,
            reqStartNs = reqStartNs,
            lifecycleDelta = lifecycleDelta,
            diagModelId = diagModelId,
            diagBackend = diagBackend,
            kvSnapEnabledPref = kvSnapEnabledPref,
        )
    }

    private suspend fun streamServerFirstTurn(
        collector: FlowCollector<String>,
        completion: ReplyCompletion?,
        port: Int,
        token: String,
        message: String,
        effectivePredictLength: Int,
        activeContextSize: Int,
        hasAnyImages: Boolean,
        reqSeq: Long,
        reqStartNs: Long,
        lifecycleDelta: com.mobiinfer.demo.diagnostics.LifecycleDelta,
        modelId: String,
        diagBackend: String,
        kvSnapEnabledPref: Boolean,
    ) {
        setContextFoldStats(null)
        val foldingPolicy = if (isContextFoldingEnabled()) {
            ContextCompressionPolicy.DEFAULT
        } else {
            ContextCompressionPolicy.DISABLED
        }
        pendingNativeImages.clear()
        val formatter = ServerFirstChatBridge.StreamChunkFormatter()
        val completedRef = AtomicReference<LocalServerChatClient.StreamEvent.Completed?>(null)
        var firstTokenNs = 0L
        var builtUserMessage: LocalServerChatClient.ChatMessage.User? = null
        var overflowAlreadyCalibrated = false
        try {
            onInferenceStarted()
            adpfHint.beginInference()
            clearCancelRequested()
            setPrefillProgress(null)
            clearReadyForSystemPrompt()
            setLastServerTurnMetrics(null)
            setState(LlamaState.Generating)

            // Pre-flight landmark compaction: only when crossing threshold (not on
            // frozen-checkpoint reuse turns), run a bounded local-LLM structured
            // handoff summary with seamless deterministic fallback.
            var precomputedSummary: String? = null
            var precomputedTurnCount = 0
            if (foldingPolicy.enabled) {
                val plan = serverFirstBridge.planLandmarkCompaction(
                    userText = message,
                    contextSize = activeContextSize,
                    foldingPolicy = foldingPolicy,
                )
                if (plan.needsLandmarkCompaction && plan.turnsToSummarize.isNotEmpty()) {
                    setContextFoldStats(
                        ContextFolder.FoldStats(
                            didFold = true,
                            originalEstTokens = plan.estimatedPromptTokens,
                            foldedEstTokens = plan.estimatedPromptTokens,
                            contextSize = activeContextSize,
                            triggerTokens = plan.triggerTokens,
                            inProgress = true,
                        ),
                    )
                    Log.i(
                        TAG,
                        "Running local-LLM landmark compaction on ${plan.turnsToSummarize.size} turn(s) " +
                            "(estTokens=${plan.estimatedPromptTokens}, trigger=${plan.triggerTokens}, n_ctx=$activeContextSize)",
                    )
                    precomputedSummary = LocalLlmContextSummarizer.summarizeViaLocalServer(
                        port = port,
                        token = token,
                        modelId = modelId,
                        turns = plan.turnsToSummarize,
                        maxSummaryChars = plan.maxSummaryChars,
                        contextSize = activeContextSize,
                        isCancelRequested = isCancelRequested,
                        activeServerStreamJob = activeServerStreamJob,
                        tokenScaleFactor = serverFirstBridge.tokenCalibrationScale,
                    )
                    precomputedTurnCount = plan.turnsToSummarize.size
                }
            }

            val summarizerHook = precomputedSummary?.let { summary ->
                ContextFolder.TurnSummarizer { requestedTurns, _ ->
                    // Guard against silent turn loss if progressive shrink folded more
                    // turns than the planner summarized; return null to fall back cleanly
                    // to deterministic summarization covering all requestedTurns.
                    if (requestedTurns.size == precomputedTurnCount) summary else null
                }
            }
            var (request, userMessage) = serverFirstBridge.buildTurnRequest(
                modelId = modelId,
                userText = message,
                maxTokens = effectivePredictLength,
                enableThinking = isThinkingEnabled(),
                temperature = samplingTemperature(),
                consumePendingImages = true,
                contextSize = activeContextSize,
                foldingPolicy = foldingPolicy,
                turnSummarizer = summarizerHook,
            )
            builtUserMessage = userMessage

            fun publishFoldStats(stats: ContextFolder.FoldStats, label: String) {
                if (stats.didFold) {
                    setContextFoldStats(stats)
                    val mode = if (stats.summaryUsedAbstractiveHook) "llm-landmark" else if (stats.landmarkCreated) "det-landmark" else "micro-compact"
                    val foldSummary = "mode=$mode, foldedTurns=${stats.foldedTurns}, foldedTools=${stats.foldedToolMessages}, " +
                        "estTokens=${stats.originalEstTokens}->${stats.foldedEstTokens} " +
                        "(saved=${stats.savedEstTokens}, scale=${String.format(java.util.Locale.US, "%.2f", serverFirstBridge.tokenCalibrationScale)}, n_ctx=$activeContextSize)"
                    Log.i(TAG, "$label: $foldSummary")
                    RuntimeLogBuffer.log("context-fold", foldSummary)
                } else {
                    setContextFoldStats(null)
                    if (stats.reusedCheckpoint) {
                        Log.d(
                            TAG,
                            "Reused frozen compaction checkpoint (estTokens=${stats.foldedEstTokens}/$activeContextSize, " +
                                "scale=${String.format(java.util.Locale.US, "%.2f", serverFirstBridge.tokenCalibrationScale)})",
                        )
                    }
                }
            }

            publishFoldStats(serverFirstBridge.lastFoldStats, "Context folding applied")
            Log.i(TAG, "Streaming user prompt via loopback LocalServerChatClient (127.0.0.1:$port)")

            suspend fun runStreamOnce(activeReq: LocalServerChatClient.ChatCompletionRequest) {
                generateViaLocalServer(port, token, activeReq, formatter, completedRef).collect { chunk ->
                    if (hasAnyImages && !isVisionLoadedOnServer()) {
                        setVisionLoadedOnServer(true)
                    }
                    adpfHint.onInferenceProgress()
                    if (isCancelRequested()) {
                        throw CancellationException("Generation cancelled")
                    }
                    if (firstTokenNs == 0L && chunk.isNotEmpty()) {
                        firstTokenNs = System.nanoTime()
                    }
                    collector.emit(chunk)
                }
            }

            try {
                runStreamOnce(request)
            } catch (e: Exception) {
                // One-shot automatic overflow recovery: if real BPE tokenization still
                // exceeded n_ctx before any token was emitted, calibrate from the server's
                // exact prompt_tokens, run an emergency full landmark compaction, and retry once.
                if (foldingPolicy.enabled &&
                    firstTokenNs == 0L &&
                    !isCancelRequested() &&
                    ServerFirstChatBridge.isContextOverflowError(e)
                ) {
                    val details = ServerFirstChatBridge.parseContextOverflowDetails(e)
                    if (details != null && details.promptTokens > 0) {
                        serverFirstBridge.recordActualPromptTokens(details.promptTokens)
                        overflowAlreadyCalibrated = true
                    }
                    val (retryReq, _) = serverFirstBridge.buildTurnRequest(
                        modelId = modelId,
                        userText = message,
                        maxTokens = effectivePredictLength,
                        enableThinking = isThinkingEnabled(),
                        temperature = samplingTemperature(),
                        consumePendingImages = false,
                        contextSize = activeContextSize,
                        foldingPolicy = foldingPolicy,
                        turnSummarizer = null,
                        forceCompact = true,
                        existingUserMessage = userMessage,
                    )
                    if (serverFirstBridge.lastFoldStats.didFold && retryReq.messages != request.messages) {
                        Log.w(
                            TAG,
                            "Retrying once after HTTP 400 context overflow with emergency landmark compaction " +
                                "(serverPrompt=${details?.promptTokens ?: -1}, n_ctx=$activeContextSize)",
                        )
                        request = retryReq
                        completedRef.set(null)
                        overflowAlreadyCalibrated = false
                        publishFoldStats(serverFirstBridge.lastFoldStats, "Emergency overflow compaction applied")
                        runStreamOnce(request)
                    } else {
                        throw e
                    }
                } else {
                    throw e
                }
            }

            if (isCancelRequested()) {
                throw CancellationException("Generation cancelled")
            }

            if (hasAnyImages) {
                setVisionLoadedOnServer(true)
            }
            val completed = completedRef.get()
            val turnMetrics = if (completed != null) {
                ServerFirstChatBridge.toPerformanceMetrics(
                    completed = completed,
                    requestedMaxTokens = effectivePredictLength,
                    contextLimit = activeContextSize,
                ).also {
                    setLastServerTurnMetrics(it)
                    if (it.promptTokensTotal > 0) {
                        serverFirstBridge.recordActualPromptTokens(it.promptTokensTotal)
                    }
                }
            } else {
                null
            }
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = ExecutionPath.SERVER_FIRST,
                outcome = RequestOutcome.OK,
                modelId = modelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = firstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = completed?.diagnostics ?: readNativeDiagnosticsSafe(),
                fallbackPromptTotal = turnMetrics?.promptTokensTotal ?: 0,
                fallbackCachedTokens = turnMetrics?.cachedTokens ?: 0,
                fallbackEvalTokens = turnMetrics?.prefillTokens ?: 0,
                fallbackPrefillMs = turnMetrics?.prefillMs ?: 0.0,
                fallbackDecodeTokens = turnMetrics?.decodeTokens ?: 0,
                fallbackDecodeMs = turnMetrics?.decodeMs ?: 0.0,
                fallbackVisionMs = turnMetrics?.visionEncodeMs ?: 0.0,
                truncationReason = turnMetrics?.truncationReason ?: TruncationReason.NONE,
            )
            serverFirstBridge.commitTurn(
                userMessage = userMessage,
                assistantContent = formatter.accumulatedContent(),
                toolCalls = completed?.toolCalls.orEmpty(),
                reasoningContent = formatter.accumulatedReasoning(),
            )
            setNativeHistorySyncedWithBridge(false)
            setState(LlamaState.ModelReady)
            completion?.record(completed, formatter)
        } catch (e: CancellationException) {
            Log.i(TAG, "Loopback SSE generation cancelled.")
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = ExecutionPath.SERVER_FIRST,
                outcome = RequestOutcome.CANCELLED,
                modelId = modelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = firstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = completedRef.get()?.diagnostics,
            )
            if (builtUserMessage != null) {
                serverFirstBridge.commitTurn(
                    userMessage = builtUserMessage,
                    assistantContent = formatter.accumulatedContent(),
                )
            } else {
                serverFirstBridge.clearPendingImages()
            }
            setNativeHistorySyncedWithBridge(false)
            setState(LlamaState.ModelReady)
            throw e
        } catch (e: Exception) {
            if (builtUserMessage == null) {
                serverFirstBridge.clearPendingImages()
            }
            val isOverflow = ServerFirstChatBridge.isContextOverflowError(e)
            val overflowDetails = if (isOverflow) ServerFirstChatBridge.parseContextOverflowDetails(e) else null
            if (!overflowAlreadyCalibrated && overflowDetails != null && overflowDetails.promptTokens > 0) {
                serverFirstBridge.recordActualPromptTokens(overflowDetails.promptTokens)
            }
            val nativeOverflowDiag = if (isOverflow) {
                readNativeDiagnosticsSafe()?.takeIf { it.kvOverflow == "exceed_context_error" }
            } else {
                null
            }
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = ExecutionPath.SERVER_FIRST,
                outcome = if (isOverflow) RequestOutcome.CONTEXT_OVERFLOW else RequestOutcome.ERROR,
                modelId = modelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = firstTokenNs,
                contextLimit = overflowDetails?.contextLimit ?: activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = nativeOverflowDiag,
                fallbackPromptTotal = overflowDetails?.promptTokens ?: 0,
            )
            if (ServerFirstChatBridge.isRecoverableClientError(e)) {
                val status = (e as? LocalServerChatClient.LocalServerHttpException)?.statusCode ?: 400
                Log.w(TAG, "Recoverable loopback error (HTTP $status); keeping model ready: ${e.message}")
                setState(LlamaState.ModelReady)
            } else {
                Log.e(TAG, "Error during loopback SSE generation!", e)
                CriticalLog.log("llama", "loopback generation failed (model=$modelId): ${e.message}")
                setState(LlamaState.Error(e))
            }
            throw e
        } finally {
            consumeDeferredVideoSliceRestore()
            adpfHint.endInference()
            setPrefillProgress(null)
            onInferenceFinished()
            localApiCoordinator.consumePendingSilentLoopbackDowngradeLocked()
        }
    }

    private suspend fun streamServerFirstToolFollowUpTurn(
        collector: FlowCollector<String>,
        completion: ReplyCompletion?,
        port: Int,
        token: String,
        results: List<ToolExecutionResult>,
        forceFinalSynthesis: Boolean,
        effectivePredictLength: Int,
        activeContextSize: Int,
        hasAnyImages: Boolean,
        reqSeq: Long,
        reqStartNs: Long,
        lifecycleDelta: com.mobiinfer.demo.diagnostics.LifecycleDelta,
        modelId: String,
        diagBackend: String,
        kvSnapEnabledPref: Boolean,
    ) {
        setContextFoldStats(null)
        val foldingPolicy = if (isContextFoldingEnabled()) {
            ContextCompressionPolicy.DEFAULT
        } else {
            ContextCompressionPolicy.DISABLED
        }
        pendingNativeImages.clear()
        val formatter = ServerFirstChatBridge.StreamChunkFormatter()
        val completedRef = AtomicReference<LocalServerChatClient.StreamEvent.Completed?>(null)
        var firstTokenNs = 0L
        var builtToolMessages: List<LocalServerChatClient.ChatMessage.Tool>? = null
        var overflowAlreadyCalibrated = false
        try {
            onInferenceStarted()
            adpfHint.beginInference()
            clearCancelRequested()
            setPrefillProgress(null)
            clearReadyForSystemPrompt()
            setLastServerTurnMetrics(null)
            setState(LlamaState.Generating)

            val resolvedToolMessages = serverFirstBridge.resolveToolFollowUpMessages(
                results = results,
                forceFinalSynthesis = forceFinalSynthesis,
            )
            builtToolMessages = resolvedToolMessages
            var precomputedSummary: String? = null
            var precomputedTurnCount = 0
            if (foldingPolicy.enabled) {
                val plan = serverFirstBridge.planToolFollowUpLandmarkCompaction(
                    toolMessages = resolvedToolMessages,
                    contextSize = activeContextSize,
                    foldingPolicy = foldingPolicy,
                )
                if (plan.needsLandmarkCompaction && plan.turnsToSummarize.isNotEmpty()) {
                    setContextFoldStats(
                        ContextFolder.FoldStats(
                            didFold = true,
                            originalEstTokens = plan.estimatedPromptTokens,
                            foldedEstTokens = plan.estimatedPromptTokens,
                            contextSize = activeContextSize,
                            triggerTokens = plan.triggerTokens,
                            inProgress = true,
                        ),
                    )
                    Log.i(
                        TAG,
                        "Running local-LLM landmark compaction before tool follow-up on ${plan.turnsToSummarize.size} turn(s) " +
                            "(estTokens=${plan.estimatedPromptTokens}, trigger=${plan.triggerTokens}, n_ctx=$activeContextSize)",
                    )
                    precomputedSummary = LocalLlmContextSummarizer.summarizeViaLocalServer(
                        port = port,
                        token = token,
                        modelId = modelId,
                        turns = plan.turnsToSummarize,
                        maxSummaryChars = plan.maxSummaryChars,
                        contextSize = activeContextSize,
                        isCancelRequested = isCancelRequested,
                        activeServerStreamJob = activeServerStreamJob,
                        tokenScaleFactor = serverFirstBridge.tokenCalibrationScale,
                    )
                    precomputedTurnCount = plan.turnsToSummarize.size
                }
            }

            val summarizerHook = precomputedSummary?.let { summary ->
                ContextFolder.TurnSummarizer { requestedTurns, _ ->
                    if (requestedTurns.size == precomputedTurnCount) summary else null
                }
            }
            var (request, toolMessages) = serverFirstBridge.buildToolFollowUpRequest(
                modelId = modelId,
                results = results,
                forceFinalSynthesis = forceFinalSynthesis,
                maxTokens = effectivePredictLength,
                enableThinking = isThinkingEnabled(),
                temperature = samplingTemperature(),
                contextSize = activeContextSize,
                foldingPolicy = foldingPolicy,
                turnSummarizer = summarizerHook,
                existingToolMessages = resolvedToolMessages,
            )
            builtToolMessages = toolMessages

            fun publishFoldStats(stats: ContextFolder.FoldStats, label: String) {
                if (stats.didFold) {
                    setContextFoldStats(stats)
                    val mode = if (stats.summaryUsedAbstractiveHook) "llm-landmark" else if (stats.landmarkCreated) "det-landmark" else "micro-compact"
                    val foldSummary = "mode=$mode, foldedTurns=${stats.foldedTurns}, foldedTools=${stats.foldedToolMessages}, " +
                        "estTokens=${stats.originalEstTokens}->${stats.foldedEstTokens} " +
                        "(saved=${stats.savedEstTokens}, scale=${String.format(java.util.Locale.US, "%.2f", serverFirstBridge.tokenCalibrationScale)}, n_ctx=$activeContextSize)"
                    Log.i(TAG, "$label: $foldSummary")
                    RuntimeLogBuffer.log("context-fold", foldSummary)
                } else {
                    setContextFoldStats(null)
                }
            }

            publishFoldStats(serverFirstBridge.lastFoldStats, "Tool follow-up context folding applied")
            Log.i(
                TAG,
                "Streaming native role=\"tool\" follow-up (${toolMessages.size} tool msg(s), tool_choice=${request.toolChoice ?: "auto"}) via 127.0.0.1:$port",
            )

            suspend fun runStreamOnce(activeReq: LocalServerChatClient.ChatCompletionRequest) {
                generateViaLocalServer(port, token, activeReq, formatter, completedRef).collect { chunk ->
                    if (hasAnyImages && !isVisionLoadedOnServer()) {
                        setVisionLoadedOnServer(true)
                    }
                    adpfHint.onInferenceProgress()
                    if (isCancelRequested()) {
                        throw CancellationException("Generation cancelled")
                    }
                    if (firstTokenNs == 0L && chunk.isNotEmpty()) {
                        firstTokenNs = System.nanoTime()
                    }
                    collector.emit(chunk)
                }
            }

            try {
                runStreamOnce(request)
            } catch (e: Exception) {
                if (foldingPolicy.enabled &&
                    firstTokenNs == 0L &&
                    !isCancelRequested() &&
                    ServerFirstChatBridge.isContextOverflowError(e)
                ) {
                    val details = ServerFirstChatBridge.parseContextOverflowDetails(e)
                    if (details != null && details.promptTokens > 0) {
                        serverFirstBridge.recordActualPromptTokens(details.promptTokens)
                        overflowAlreadyCalibrated = true
                    }
                    val (retryReq, _) = serverFirstBridge.buildToolFollowUpRequest(
                        modelId = modelId,
                        results = results,
                        forceFinalSynthesis = forceFinalSynthesis,
                        maxTokens = effectivePredictLength,
                        enableThinking = isThinkingEnabled(),
                        temperature = samplingTemperature(),
                        contextSize = activeContextSize,
                        foldingPolicy = foldingPolicy,
                        turnSummarizer = null,
                        forceCompact = true,
                        existingToolMessages = toolMessages,
                    )
                    if (serverFirstBridge.lastFoldStats.didFold && retryReq.messages != request.messages) {
                        Log.w(
                            TAG,
                            "Retrying tool follow-up once after HTTP 400 context overflow with emergency compaction " +
                                "(serverPrompt=${details?.promptTokens ?: -1}, n_ctx=$activeContextSize)",
                        )
                        request = retryReq
                        completedRef.set(null)
                        overflowAlreadyCalibrated = false
                        publishFoldStats(serverFirstBridge.lastFoldStats, "Emergency tool follow-up compaction applied")
                        runStreamOnce(request)
                    } else {
                        throw e
                    }
                } else {
                    throw e
                }
            }

            if (isCancelRequested()) {
                throw CancellationException("Generation cancelled")
            }

            if (hasAnyImages) {
                setVisionLoadedOnServer(true)
            }
            val completed = completedRef.get()
            val turnMetrics = if (completed != null) {
                ServerFirstChatBridge.toPerformanceMetrics(
                    completed = completed,
                    requestedMaxTokens = effectivePredictLength,
                    contextLimit = activeContextSize,
                ).also {
                    setLastServerTurnMetrics(it)
                    if (it.promptTokensTotal > 0) {
                        serverFirstBridge.recordActualPromptTokens(it.promptTokensTotal)
                    }
                }
            } else {
                null
            }
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = ExecutionPath.SERVER_FIRST,
                outcome = RequestOutcome.OK,
                modelId = modelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = firstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = completed?.diagnostics ?: readNativeDiagnosticsSafe(),
                fallbackPromptTotal = turnMetrics?.promptTokensTotal ?: 0,
                fallbackCachedTokens = turnMetrics?.cachedTokens ?: 0,
                fallbackEvalTokens = turnMetrics?.prefillTokens ?: 0,
                fallbackPrefillMs = turnMetrics?.prefillMs ?: 0.0,
                fallbackDecodeTokens = turnMetrics?.decodeTokens ?: 0,
                fallbackDecodeMs = turnMetrics?.decodeMs ?: 0.0,
                fallbackVisionMs = turnMetrics?.visionEncodeMs ?: 0.0,
                truncationReason = turnMetrics?.truncationReason ?: TruncationReason.NONE,
            )
            serverFirstBridge.commitToolFollowUpTurn(
                toolMessages = toolMessages,
                assistantContent = formatter.accumulatedContent(),
                toolCalls = completed?.toolCalls.orEmpty(),
                reasoningContent = formatter.accumulatedReasoning(),
            )
            setNativeHistorySyncedWithBridge(false)
            setState(LlamaState.ModelReady)
            completion?.record(completed, formatter)
        } catch (e: CancellationException) {
            Log.i(TAG, "Loopback SSE tool follow-up cancelled.")
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = ExecutionPath.SERVER_FIRST,
                outcome = RequestOutcome.CANCELLED,
                modelId = modelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = firstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = completedRef.get()?.diagnostics,
            )
            serverFirstBridge.recoverToolFollowUp(
                toolMessages = builtToolMessages.orEmpty(),
                assistantContent = formatter.accumulatedContent(),
            )
            setNativeHistorySyncedWithBridge(false)
            setState(LlamaState.ModelReady)
            throw e
        } catch (e: Exception) {
            val isOverflow = ServerFirstChatBridge.isContextOverflowError(e)
            val overflowDetails = if (isOverflow) ServerFirstChatBridge.parseContextOverflowDetails(e) else null
            if (!overflowAlreadyCalibrated && overflowDetails != null && overflowDetails.promptTokens > 0) {
                serverFirstBridge.recordActualPromptTokens(overflowDetails.promptTokens)
            }
            val nativeOverflowDiag = if (isOverflow) {
                readNativeDiagnosticsSafe()?.takeIf { it.kvOverflow == "exceed_context_error" }
            } else {
                null
            }
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = ExecutionPath.SERVER_FIRST,
                outcome = if (isOverflow) RequestOutcome.CONTEXT_OVERFLOW else RequestOutcome.ERROR,
                modelId = modelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = firstTokenNs,
                contextLimit = overflowDetails?.contextLimit ?: activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = nativeOverflowDiag,
                fallbackPromptTotal = overflowDetails?.promptTokens ?: 0,
            )
            if (ServerFirstChatBridge.isRecoverableClientError(e)) {
                val status = (e as? LocalServerChatClient.LocalServerHttpException)?.statusCode ?: 400
                serverFirstBridge.recoverToolFollowUp(
                    toolMessages = builtToolMessages.orEmpty(),
                    assistantContent = formatter.accumulatedContent(),
                )
                setNativeHistorySyncedWithBridge(false)
                Log.w(TAG, "Recoverable loopback error on tool follow-up (HTTP $status); keeping model ready: ${e.message}")
                setState(LlamaState.ModelReady)
            } else {
                Log.e(TAG, "Error during loopback SSE tool follow-up!", e)
                CriticalLog.log("llama", "loopback tool follow-up failed (model=$modelId): ${e.message}")
                setState(LlamaState.Error(e))
            }
            throw e
        } finally {
            consumeDeferredVideoSliceRestore()
            adpfHint.endInference()
            setPrefillProgress(null)
            onInferenceFinished()
            localApiCoordinator.consumePendingSilentLoopbackDowngradeLocked()
        }
    }

    private suspend fun streamLegacyJniTurn(
        collector: FlowCollector<String>,
        completion: ReplyCompletion?,
        message: String,
        effectivePredictLength: Int,
        activeContextSize: Int,
        hasAnyImages: Boolean,
        usesEmbeddedServer: Boolean,
        reqSeq: Long,
        reqStartNs: Long,
        lifecycleDelta: com.mobiinfer.demo.diagnostics.LifecycleDelta,
        diagModelId: String,
        diagBackend: String,
        kvSnapEnabledPref: Boolean,
    ) {
        val jniExecPath = resolveExecutionPath(
            useServerFirst = false,
            usesEmbeddedServer = usesEmbeddedServer,
        )
        val needsVisionReloadRestore = shouldRestoreVisionListenerAfterJniTurn(
            hasAnyImages = hasAnyImages,
            pendingVideoPrefill = hasPendingNativeVideoPrefill(),
            visionLoadedOnServer = isVisionLoadedOnServer(),
            usesEmbeddedServer = usesEmbeddedServer,
        )
        val (_, jniUserMessage) = serverFirstBridge.buildTurnRequest(
            modelId = diagModelId,
            userText = message,
            maxTokens = effectivePredictLength,
            enableThinking = isThinkingEnabled(),
            temperature = samplingTemperature(),
            consumePendingImages = true,
        )
        val jniReplyBuf = StringBuilder()
        var jniFirstTokenNs = 0L
        var enteredNativePrompt = false
        try {
            onInferenceStarted()
            adpfHint.beginInference()
            clearCancelRequested()
            setPrefillProgress(null)
            setContextFoldStats(null)
            setLastServerTurnMetrics(null)
            Log.i(TAG, "Sending user prompt...")
            clearReadyForSystemPrompt()
            setState(LlamaState.ProcessingUserPrompt)

            if (usesEmbeddedServer && !isNativeHistorySyncedWithBridge() && serverFirstBridge.hasCommittedTurns()) {
                syncBridgeHistoryToNativeLocked()
                for (imgBytes in pendingNativeImages) {
                    val imgRc = prefillNativeImage(imgBytes)
                    if (imgRc != 0) {
                        throw IllegalStateException(
                            "Failed to replay pending image after history sync (code: $imgRc)${nativeErrorSuffix()}"
                        )
                    }
                }
            }
            pendingNativeImages.clear()
            enteredNativePrompt = true
            when (val result = processUserPromptNative(message, effectivePredictLength)) {
                0 -> Unit
                PROMPT_CONTEXT_OVERFLOW, PROMPT_CONTEXT_OVERFLOW_RELOAD_REQUIRED -> {
                    setPendingNativeVideoPrefill(false)
                    throw NativeContextOverflowException(
                        contextLimit = activeContextSize,
                        requiresReload = result == PROMPT_CONTEXT_OVERFLOW_RELOAD_REQUIRED,
                    )
                }
                else -> {
                    val detail = nativeErrorSuffix()
                    Log.e(TAG, "Failed to process user prompt: $result$detail")
                    throw IllegalStateException("Failed to process user prompt (code: $result)$detail")
                }
            }
            setPendingNativeVideoPrefill(false)

            Log.i(TAG, "User prompt processed. Generating assistant prompt...")
            setState(LlamaState.Generating)
            while (!isCancelRequested()) {
                generateNextTokenNative()?.let { utf8token ->
                    adpfHint.onInferenceProgress()
                    if (utf8token.isNotEmpty()) {
                        if (hasPrefillProgress()) {
                            setPrefillProgress(null)
                        }
                        if (jniFirstTokenNs == 0L) {
                            jniFirstTokenNs = System.nanoTime()
                        }
                        jniReplyBuf.append(utf8token)
                        collector.emit(utf8token)
                    }
                } ?: break
            }
            if (isCancelRequested()) {
                Log.i(TAG, "Assistant generation aborted per requested.")
                throw CancellationException("Generation cancelled")
            } else {
                Log.i(TAG, "Assistant generation complete. Awaiting user prompt...")
            }
            val nativePerf = extractNativePerfFallback(
                runCatchingNonCancellation { readPerformanceStatsNative() }.getOrNull()
            )
            val nativeTruncated = runCatchingNonCancellation { wasContextTruncatedNative() }.getOrDefault(false)
            val nativeDiagnostics = readNativeDiagnosticsSafe()
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = jniExecPath,
                outcome = RequestOutcome.OK,
                modelId = diagModelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = jniFirstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = nativeDiagnostics,
                fallbackEvalTokens = nativePerf.evalTokens,
                fallbackPrefillMs = nativePerf.prefillMs,
                fallbackDecodeTokens = nativePerf.decodeTokens,
                fallbackDecodeMs = nativePerf.decodeMs,
                fallbackVisionMs = nativePerf.visionMs,
                truncationReason = if (nativeTruncated) TruncationReason.CONTEXT_LIMIT else TruncationReason.NONE,
            )
            serverFirstBridge.commitTurn(jniUserMessage, jniReplyBuf.toString())
            setNativeHistorySyncedWithBridge(true)
            setState(LlamaState.ModelReady)
            if (needsVisionReloadRestore) {
                setVisionLoadedOnServer(true)
                lifecycleTracker.recordSessionRecreated("vision_reload")
                localApiCoordinator.restoreListenerAfterVisionReloadLocked()
            }
            currentCoroutineContext().ensureActive()
            if (!isCancelRequested() && jniReplyBuf.isNotBlank()) {
                completion?.recordNative(jniExecPath, nativeDiagnostics, nativeTruncated)
            }
        } catch (e: CancellationException) {
            Log.i(TAG, "Assistant generation's flow collection cancelled.")
            cancelGenerationNative()
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = jniExecPath,
                outcome = RequestOutcome.CANCELLED,
                modelId = diagModelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = jniFirstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = if (enteredNativePrompt) readNativeDiagnosticsSafe() else null,
            )
            serverFirstBridge.commitTurn(jniUserMessage, jniReplyBuf.toString())
            setNativeHistorySyncedWithBridge(true)
            setState(LlamaState.ModelReady)
            if (needsVisionReloadRestore) {
                setVisionLoadedOnServer(true)
                lifecycleTracker.recordSessionRecreated("vision_reload")
                localApiCoordinator.restoreListenerAfterVisionReloadLocked()
            }
            throw e
        } catch (e: Exception) {
            val isOverflow = ServerFirstChatBridge.isContextOverflowError(e)
            if (e is NativeContextOverflowException) {
                Log.w(TAG, "User prompt exceeds the active context window (${e.contextLimit} tokens)")
            } else {
                Log.e(TAG, "Error during generation!", e)
                CriticalLog.log("llama", "generation failed (model=$diagModelId): ${e.message}")
            }
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = jniExecPath,
                outcome = if (isOverflow) RequestOutcome.CONTEXT_OVERFLOW else RequestOutcome.ERROR,
                modelId = diagModelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = jniFirstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = if (enteredNativePrompt) readNativeDiagnosticsSafe() else null,
            )
            if (e is NativeContextOverflowException && ServerFirstChatBridge.isRecoverableClientError(e)) {
                setState(LlamaState.ModelReady)
            } else {
                try {
                    cancelGenerationNative()
                } catch (ce: CancellationException) {
                    throw ce
                } catch (_: Throwable) {
                }
                setState(LlamaState.Error(e))
            }
            throw e
        } finally {
            consumeDeferredVideoSliceRestore()
            adpfHint.endInference()
            setPrefillProgress(null)
            onInferenceFinished()
            localApiCoordinator.consumePendingSilentLoopbackDowngradeLocked()
        }
    }
}
