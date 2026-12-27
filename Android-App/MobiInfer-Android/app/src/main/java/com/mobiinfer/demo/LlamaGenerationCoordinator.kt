package com.mobiinfer.demo

import android.util.Log
import com.mobiinfer.demo.diagnostics.ExecutionPath
import com.mobiinfer.demo.diagnostics.RequestOutcome
import com.mobiinfer.demo.diagnostics.ServerRequestDiagnostics
import com.mobiinfer.demo.diagnostics.SessionLifecycleTracker
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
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
    private val nativeHistorySyncState: ServerFirstChatBridge.NativeHistorySyncState,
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
    private val isCancelRequested: () -> Boolean,
    private val clearCancelRequested: () -> Unit,
    private val clearReadyForSystemPrompt: () -> Unit,
    private val setState: (LlamaState) -> Unit,
    private val setPrefillProgress: (PrefillProgress?) -> Unit,
    private val hasPrefillProgress: () -> Boolean,
    private val setLastServerTurnMetrics: (ServerFirstChatBridge.TurnPerformanceMetrics?) -> Unit,
    private val readNativeDiagnosticsSafe: () -> ServerRequestDiagnostics?,
    private val syncVisionTokenLimitsIfNeeded: suspend () -> Unit,
    private val syncBridgeHistoryToNativeLocked: (Boolean) -> Boolean,
    private val prefillNativeImage: (ByteArray) -> Int,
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

    suspend fun streamTurn(
        collector: FlowCollector<String>,
        message: String,
        predictLength: Int,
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
        val useServerFirst = ServerFirstChatBridge.shouldUseServerFirst(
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

        val reqSeq = requestDiagnosticsStore.nextSequence()
        val reqStartNs = System.nanoTime()
        val lifecycleDelta = lifecycleTracker.consumeForRequest()
        val diagModelId = activeModelId()
        val diagBackend = activeBackendName()
        val kvSnapEnabledPref = isKvSnapshotEnabled()

        if (useServerFirst) {
            streamServerFirstTurn(
                collector = collector,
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

    private suspend fun streamServerFirstTurn(
        collector: FlowCollector<String>,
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
        val (request, userMessage) = serverFirstBridge.buildTurnRequest(
            modelId = modelId,
            userText = message,
            maxTokens = effectivePredictLength,
            enableThinking = isThinkingEnabled(),
            temperature = samplingTemperature(),
            consumePendingImages = true,
        )
        pendingNativeImages.clear()
        val formatter = ServerFirstChatBridge.StreamChunkFormatter()
        val completedRef = AtomicReference<LocalServerChatClient.StreamEvent.Completed?>(null)
        var firstTokenNs = 0L
        try {
            onInferenceStarted()
            adpfHint.beginInference()
            clearCancelRequested()
            setPrefillProgress(null)
            clearReadyForSystemPrompt()
            setLastServerTurnMetrics(null)
            setState(LlamaState.Generating)
            Log.i(TAG, "Streaming user prompt via loopback LocalServerChatClient (127.0.0.1:$port)")

            generateViaLocalServer(port, token, request, formatter, completedRef).collect { chunk ->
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
                ).also { setLastServerTurnMetrics(it) }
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
            )
            setNativeHistorySyncedWithBridge(false)
            nativeHistorySyncState.onServerFirstTurnCommitted()
            setState(LlamaState.ModelReady)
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
            serverFirstBridge.commitTurn(
                userMessage = userMessage,
                assistantContent = formatter.accumulatedContent(),
            )
            setNativeHistorySyncedWithBridge(false)
            nativeHistorySyncState.onServerFirstTurnCommitted()
            setState(LlamaState.ModelReady)
            throw e
        } catch (e: Exception) {
            val isOverflow = ServerFirstChatBridge.isContextOverflowError(e)
            val overflowDetails = if (isOverflow) ServerFirstChatBridge.parseContextOverflowDetails(e) else null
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
            adpfHint.endInference()
            setPrefillProgress(null)
            onInferenceFinished()
            localApiCoordinator.consumePendingSilentLoopbackDowngradeLocked()
        }
    }

    suspend fun streamToolResultTurn(
        collector: FlowCollector<String>,
        toolResults: List<ServerFirstChatBridge.ToolResultEntry>,
        forceFinalSynthesis: Boolean,
        predictLength: Int,
    ) {
        val activeContextSize = activeContextSize()
        val effectivePredictLength = ServerFirstChatBridge.resolveChatMaxTokens(
            contextSize = activeContextSize,
            explicitPredictLength = predictLength.takeIf { it > 0 },
        )
        val modelId = activeModelId()
        val prepared = serverFirstBridge.buildToolResultTurnRequest(
            modelId = modelId,
            toolResults = toolResults,
            maxTokens = effectivePredictLength,
            enableThinking = isThinkingEnabled(),
            temperature = samplingTemperature(),
            forceFinalSynthesis = forceFinalSynthesis,
        )
        val reqSeq = requestDiagnosticsStore.nextSequence()
        val reqStartNs = System.nanoTime()
        val lifecycleDelta = lifecycleTracker.consumeForRequest()
        val kvSnapEnabledPref = isKvSnapshotEnabled()
        val formatter = ServerFirstChatBridge.StreamChunkFormatter()
        val completedRef = AtomicReference<LocalServerChatClient.StreamEvent.Completed?>(null)
        var firstTokenNs = 0L
        try {
            onInferenceStarted()
            adpfHint.beginInference()
            clearCancelRequested()
            setPrefillProgress(null)
            clearReadyForSystemPrompt()
            setLastServerTurnMetrics(null)
            setState(LlamaState.Generating)
            Log.i(TAG, "Streaming structured tool result turn (${toolResults.size} result(s), forceFinal=$forceFinalSynthesis)")

            generateViaLocalServer(
                port = localApiCoordinator.internalLoopbackPort,
                token = localApiCoordinator.internalLoopbackToken,
                request = prepared.request,
                formatter = formatter,
                completedOut = completedRef,
            ).collect { chunk ->
                if (serverFirstBridge.hasAnyImagesInConversation() && !isVisionLoadedOnServer()) {
                    setVisionLoadedOnServer(true)
                }
                adpfHint.onInferenceProgress()
                if (isCancelRequested()) throw CancellationException("Generation cancelled")
                if (firstTokenNs == 0L && chunk.isNotEmpty()) firstTokenNs = System.nanoTime()
                collector.emit(chunk)
            }
            if (isCancelRequested()) throw CancellationException("Generation cancelled")

            val completed = completedRef.get()
            val metrics = completed?.let {
                ServerFirstChatBridge.toPerformanceMetrics(
                    completed = it,
                    requestedMaxTokens = effectivePredictLength,
                    contextLimit = activeContextSize,
                ).also { parsed -> setLastServerTurnMetrics(parsed) }
            }
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = ExecutionPath.SERVER_FIRST,
                outcome = RequestOutcome.OK,
                modelId = modelId,
                backend = activeBackendName(),
                reqStartNs = reqStartNs,
                firstTokenNs = firstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = completed?.diagnostics ?: readNativeDiagnosticsSafe(),
                fallbackPromptTotal = metrics?.promptTokensTotal ?: 0,
                fallbackCachedTokens = metrics?.cachedTokens ?: 0,
                fallbackEvalTokens = metrics?.prefillTokens ?: 0,
                fallbackPrefillMs = metrics?.prefillMs ?: 0.0,
                fallbackDecodeTokens = metrics?.decodeTokens ?: 0,
                fallbackDecodeMs = metrics?.decodeMs ?: 0.0,
                fallbackVisionMs = metrics?.visionEncodeMs ?: 0.0,
                truncationReason = metrics?.truncationReason ?: TruncationReason.NONE,
            )
            serverFirstBridge.commitToolResultTurn(
                prepared = prepared,
                assistantContent = formatter.accumulatedContent(),
                toolCalls = completed?.toolCalls.orEmpty(),
            )
            setNativeHistorySyncedWithBridge(false)
            nativeHistorySyncState.onServerFirstTurnCommitted()
            setState(LlamaState.ModelReady)
        } catch (e: CancellationException) {
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = ExecutionPath.SERVER_FIRST,
                outcome = RequestOutcome.CANCELLED,
                modelId = modelId,
                backend = activeBackendName(),
                reqStartNs = reqStartNs,
                firstTokenNs = firstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = completedRef.get()?.diagnostics,
            )
            serverFirstBridge.commitToolResultTurn(
                prepared = prepared,
                assistantContent = formatter.accumulatedContent(),
            )
            setNativeHistorySyncedWithBridge(false)
            nativeHistorySyncState.onServerFirstTurnCommitted()
            setState(LlamaState.ModelReady)
            throw e
        } catch (e: Exception) {
            val isOverflow = ServerFirstChatBridge.isContextOverflowError(e)
            val overflowDetails = if (isOverflow) ServerFirstChatBridge.parseContextOverflowDetails(e) else null
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = ExecutionPath.SERVER_FIRST,
                outcome = if (isOverflow) RequestOutcome.CONTEXT_OVERFLOW else RequestOutcome.ERROR,
                modelId = modelId,
                backend = activeBackendName(),
                reqStartNs = reqStartNs,
                firstTokenNs = firstTokenNs,
                contextLimit = overflowDetails?.contextLimit ?: activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = readNativeDiagnosticsSafe(),
                fallbackPromptTotal = overflowDetails?.promptTokens ?: 0,
            )
            if (ServerFirstChatBridge.isRecoverableClientError(e)) {
                setState(LlamaState.ModelReady)
            } else {
                setState(LlamaState.Error(e))
            }
            throw e
        } finally {
            adpfHint.endInference()
            setPrefillProgress(null)
            onInferenceFinished()
            localApiCoordinator.consumePendingSilentLoopbackDowngradeLocked()
        }
    }

    private suspend fun streamLegacyJniTurn(
        collector: FlowCollector<String>,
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
            setLastServerTurnMetrics(null)
            Log.i(TAG, "Sending user prompt...")
            clearReadyForSystemPrompt()
            setState(LlamaState.ProcessingUserPrompt)

            val shouldSyncHistory = nativeHistorySyncState.pendingToolLoopReconcile ||
                (usesEmbeddedServer && !isNativeHistorySyncedWithBridge() && serverFirstBridge.hasCommittedTurns())
            if (shouldSyncHistory) {
                syncBridgeHistoryToNativeLocked(nativeHistorySyncState.pendingToolLoopReconcile)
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
            setPendingNativeVideoPrefill(false)

            enteredNativePrompt = true
            processUserPromptNative(message, effectivePredictLength).let { result ->
                if (result != 0) {
                    val detail = nativeErrorSuffix()
                    Log.e(TAG, "Failed to process user prompt: $result$detail")
                    throw IllegalStateException("Failed to process user prompt (code: $result)$detail")
                }
            }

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
                serverDiag = readNativeDiagnosticsSafe(),
                fallbackEvalTokens = nativePerf.evalTokens,
                fallbackPrefillMs = nativePerf.prefillMs,
                fallbackDecodeTokens = nativePerf.decodeTokens,
                fallbackDecodeMs = nativePerf.decodeMs,
                fallbackVisionMs = nativePerf.visionMs,
                truncationReason = if (nativeTruncated) TruncationReason.CONTEXT_LIMIT else TruncationReason.NONE,
            )
            serverFirstBridge.commitTurn(jniUserMessage, jniReplyBuf.toString())
            setNativeHistorySyncedWithBridge(true)
            nativeHistorySyncState.onLegacyJniTurnCommitted()
            setState(LlamaState.ModelReady)
            if (needsVisionReloadRestore) {
                setVisionLoadedOnServer(true)
                lifecycleTracker.recordSessionRecreated("vision_reload")
                localApiCoordinator.restoreListenerAfterVisionReloadLocked()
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
            nativeHistorySyncState.onLegacyJniTurnCommitted()
            setState(LlamaState.ModelReady)
            if (needsVisionReloadRestore) {
                setVisionLoadedOnServer(true)
                lifecycleTracker.recordSessionRecreated("vision_reload")
                localApiCoordinator.restoreListenerAfterVisionReloadLocked()
            }
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Error during generation!", e)
            CriticalLog.log("llama", "generation failed (model=$diagModelId): ${e.message}")
            val isOverflow = ServerFirstChatBridge.isContextOverflowError(e)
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
            try {
                cancelGenerationNative()
            } catch (ce: CancellationException) {
                throw ce
            } catch (_: Throwable) {
            }
            setState(LlamaState.Error(e))
            throw e
        } finally {
            adpfHint.endInference()
            setPrefillProgress(null)
            onInferenceFinished()
            localApiCoordinator.consumePendingSilentLoopbackDowngradeLocked()
        }
    }
}
