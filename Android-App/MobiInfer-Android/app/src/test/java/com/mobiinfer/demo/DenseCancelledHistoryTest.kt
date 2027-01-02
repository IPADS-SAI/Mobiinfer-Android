package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.ExecutionPath
import com.mobiinfer.demo.diagnostics.RequestOutcome
import com.mobiinfer.demo.diagnostics.SessionLifecycleTracker
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.atomic.AtomicReference

class DenseCancelledHistoryTest {
    @Test fun unansweredDenseStopRequiresReplayOnUiExclusion() = runBlocking {
        val h = CancelledHistoryHarness()
        h.cancelTurn()
        assertEquals(1, h.promptCalls)
        assertEquals(ExecutionPath.DENSE_JNI, h.diagnostics.lastDiagnostics()?.path)
        assertEquals(RequestOutcome.CANCELLED, h.diagnostics.lastDiagnostics()?.outcome)
        assertFalse(h.bridge.hasCommittedTurns())
        assertTrue(h.coordinator.needsDenseHistoryRestore)
    }

    @Test fun reasoningOnlyDenseStopRequiresReplayOnUiExclusion() = runBlocking {
        val reply = "<think>unfinished reasoning"
        val h = CancelledHistoryHarness(reply = reply)
        h.cancelTurn()
        // The bridge may keep reasoning-only turns (dev 197b27d5); the UI still
        // excludes this unanswered user turn, so dense KV must be replayed.
        assertTrue(ChatPromptExecutionCoordinator.shouldExcludeUserOnCancel(reply))
        assertTrue(h.coordinator.needsDenseHistoryRestore)
    }

    @Test fun uiExclusionDuringNativePrefillSchedulesReplay() = runBlocking {
        val h = CancelledHistoryHarness()
        val rows = mutableListOf<ChatMessage>(ChatMessage.UserMessage(id = 1L, text = "Discarded prompt"))
        val pending = PendingRestoreState()
        h.duringPrompt = {
            ChatPromptExecutionCoordinator.excludeReplyUserFromHistory(
                rows, 1L, { h.coordinator.needsDenseHistoryRestore }, { pending.markPending() },
            )
            assertTrue(pending.isPending)
        }
        h.cancelTurn()
        assertTrue(pending.isPending)
    }

    @Test fun visiblePartialAnswerStaysCommitted() = runBlocking {
        val h = CancelledHistoryHarness(reply = "Partial answer")
        var visible = ""
        h.cancelTurn { visible += it }
        assertEquals("Partial answer", visible)
        assertFalse(ChatPromptExecutionCoordinator.shouldExcludeUserOnCancel(visible))
        assertTrue(h.nativeSynced)
        assertTrue(h.bridge.hasCommittedTurns())
    }

    @Test fun stopBeforeEnteringNativeDoesNotDirtyDenseHistory() = runBlocking {
        val h = CancelledHistoryHarness(cancelBeforePrompt = true)
        h.cancelTurn()
        assertEquals(0, h.promptCalls)
        assertTrue(h.nativeSynced)
    }

    @Test fun embeddedJniCancellationKeepsCommittedHistoryAuthoritative() = runBlocking {
        for (moe in listOf(false, true)) {
            val h = CancelledHistoryHarness(moe = moe, denseEmbedded = !moe)
            h.cancelTurn()
            assertEquals(ExecutionPath.LEGACY_MOE_JNI, h.diagnostics.lastDiagnostics()?.path)
            assertTrue(h.nativeSynced)
            assertFalse(h.bridge.hasCommittedTurns())
        }
    }
}

/** Uses the same injected native/listener boundaries as LlamaLocalApiCoordinatorTest. */
internal class CancelledHistoryHarness(
    val moe: Boolean = false,
    val denseEmbedded: Boolean = false,
    val serverFirst: Boolean = false,
    val reply: String = "",
    val cancelBeforePrompt: Boolean = false,
    val cancelAfterReply: Boolean = true,
) {
    val bridge = ServerFirstChatBridge()
    val diagnostics = LlamaRequestDiagnosticsStore(sink = { _, _, _, _ -> })
    var nativeSynced = true
    var promptCalls = 0
    var duringPrompt: () -> Unit = {}
    private var cancelRequested = false
    private var emittedReply = false
    private var state: LlamaState = LlamaState.ModelReady

    private val localApi = LlamaLocalApiCoordinator(
        isNativeLoaded = { true },
        isNativeCallTimedOut = { false },
        isEngineReady = { state is LlamaState.ModelReady },
        currentState = { state },
        loadedModelId = { "test-model" },
        selectedModelId = { "test-model" },
        resolveActiveModel = { ModelInfo.DEFAULT_MODEL },
        loadedModelIsMoe = { moe },
        isLoadedHexagonNpu = { true },
        isDenseUsingEmbeddedServer = { denseEmbedded },
        preferredLocalApiPort = { 8080 },
        onExposureTransition = { it() },
        rebindLocalApiNative = { _, port, _ -> port },
        localApiPortNative = { 8080 },
        localApiBindHostNative = { "127.0.0.1" },
        localApiInternalTokenNative = { "test-token" },
        stopLocalApiNative = {},
        getLocalApiTelemetryJsonNative = { "{}" },
        resetLocalApiTelemetryNative = {},
        isForegroundServiceActive = { false },
        startForegroundService = {},
        stopForegroundService = {},
        logInfo = {},
        logWarn = { _, _ -> },
        logRuntime = {},
        runtimeCapabilitiesProvider = { null },
        isBackendProbed = { true },
        quarantine = RuntimeBackendQuarantine(),
        readActiveStacks = { EngineCapabilityArbitrator.ActiveStacksSnapshot() },
    )

    val coordinator = LlamaGenerationCoordinator(
        serverFirstBridge = bridge,
        activeServerStreamJob = AtomicReference<Job?>(null),
        pendingNativeImages = mutableListOf(),
        lifecycleTracker = SessionLifecycleTracker(),
        requestDiagnosticsStore = diagnostics,
        adpfHint = AdpfPerformanceHint(
            sdkIntProvider = { 0 }, backendFactory = { null }, tidProvider = { intArrayOf() },
        ),
        localApiCoordinator = localApi,
        onInferenceStarted = {
            // Exercise the actual Server-First cancellation handler without opening sockets.
            if (serverFirst || cancelBeforePrompt) throw CancellationException("Stop")
        },
        onInferenceFinished = {},
        isServerFirstEnabled = { serverFirst },
        isDenseServerFirstEnabled = { denseEmbedded },
        isLoadedModelMoe = { moe },
        isLoadedDenseUsingEmbeddedServer = { denseEmbedded },
        isLoadedHexagonNpu = { true },
        hasBenchmarkRuntimeOverride = { false },
        isVisionLoadedOnServer = { true },
        setVisionLoadedOnServer = {},
        hasDeferredVisionOnServer = { false },
        hasPendingNativeVideoPrefill = { false },
        setPendingNativeVideoPrefill = {},
        isNativeHistorySyncedWithBridge = { nativeSynced },
        setNativeHistorySyncedWithBridge = { nativeSynced = it },
        activeContextSize = { 4096 },
        activeModelId = { "test-model" },
        activeBackendName = { "CPU" },
        isThinkingEnabled = { false },
        samplingTemperature = { 0f },
        isKvSnapshotEnabled = { false },
        isContextFoldingEnabled = { false },
        isCancelRequested = { cancelRequested },
        clearCancelRequested = { cancelRequested = false },
        clearReadyForSystemPrompt = {},
        setState = { state = it },
        setPrefillProgress = {},
        hasPrefillProgress = { false },
        setLastServerTurnMetrics = {},
        readNativeDiagnosticsSafe = { null },
        syncVisionTokenLimitsIfNeeded = {},
        syncBridgeHistoryToNativeLocked = { error("Unexpected native history sync") },
        prefillNativeImage = { error("Unexpected image prefill") },
        processUserPromptNative = { _, _ ->
            promptCalls++
            duringPrompt()
            if (reply.isEmpty()) cancelRequested = true
            0
        },
        generateNextTokenNative = {
            if (emittedReply) {
                check(!cancelAfterReply) { "Expected cancellation after the partial reply" }
                null
            } else {
                emittedReply = true
                cancelRequested = cancelAfterReply
                reply
            }
        },
        cancelGenerationNative = {},
        readPerformanceStatsNative = { doubleArrayOf() },
        wasContextTruncatedNative = { false },
        nativeErrorSuffix = { "" },
        logInfo = {},
    )

    suspend fun cancelTurn(onToken: suspend (String) -> Unit = {}) {
        if (serverFirst) {
            check(localApi.ensureSilentLoopbackListenerLocked() == 8080)
            check(coordinator.isServerFirstActive())
        }
        try {
            flow { coordinator.streamTurn(this, "Discarded prompt", 64, ReplyCompletion()) }.collect { onToken(it) }
            error("Expected cancellation")
        } catch (_: CancellationException) {
            // Expected Stop outcome; every other exception fails the test.
        }
    }
}
