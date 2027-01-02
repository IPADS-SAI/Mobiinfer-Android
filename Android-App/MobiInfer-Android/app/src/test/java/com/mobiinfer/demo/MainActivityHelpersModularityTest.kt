package com.mobiinfer.demo

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MainActivityHelpersModularityTest {

    @Test
    fun classifyStreamErrorCoversDualStackPrefillOverflowAndGeneric() {
        val busyApi = ChatStreamErrorFormatter.classifyStreamError(
            error = DualStackBusyException(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, "busy"),
            imageApiBusy = true,
            loadedContextSize = 4096,
        )
        assertEquals(ChatStreamErrorFormatter.StreamErrorKind.DualStackBusy(true), busyApi)

        val busyUi = ChatStreamErrorFormatter.classifyStreamError(
            error = DualStackBusyException(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, "busy"),
            imageApiBusy = false,
            loadedContextSize = 4096,
        )
        assertEquals(ChatStreamErrorFormatter.StreamErrorKind.DualStackBusy(false), busyUi)

        val overflow = ChatStreamErrorFormatter.classifyStreamError(
            error = LocalServerChatClient.LocalServerHttpException(
                statusCode = 400,
                errorBody = """{"error":{"type":"exceed_context_size_error","n_prompt_tokens":5120,"n_ctx":4096}}""",
            ),
            imageApiBusy = false,
            loadedContextSize = 8192,
        )
        assertEquals(
            ChatStreamErrorFormatter.StreamErrorKind.ContextOverflow(promptTokens = 5120, effectiveLimit = 4096),
            overflow,
        )

        val generic = ChatStreamErrorFormatter.classifyStreamError(
            error = IllegalStateException("unexpected failure"),
            imageApiBusy = false,
            loadedContextSize = null,
        )
        assertEquals(
            ChatStreamErrorFormatter.StreamErrorKind.Generic("unexpected failure"),
            generic,
        )

        val blankGeneric = ChatStreamErrorFormatter.classifyStreamError(
            error = IllegalStateException("   "),
            imageApiBusy = false,
            loadedContextSize = null,
        )
        assertEquals(ChatStreamErrorFormatter.StreamErrorKind.Generic(null), blankGeneric)
    }

    @Test
    fun classifyTruncationHandlesAllStates() {
        assertEquals(
            ChatStreamErrorFormatter.TruncationDisplay.None,
            ChatStreamErrorFormatter.classifyTruncation(ContextTruncationInfo(TruncationReason.NONE)),
        )
        assertEquals(
            ChatStreamErrorFormatter.TruncationDisplay.OutputTokenLimit,
            ChatStreamErrorFormatter.classifyTruncation(ContextTruncationInfo(TruncationReason.OUTPUT_TOKEN_LIMIT)),
        )
        assertEquals(
            ChatStreamErrorFormatter.TruncationDisplay.ContextLimitWithUsage(3900, 4096),
            ChatStreamErrorFormatter.classifyTruncation(
                ContextTruncationInfo(TruncationReason.CONTEXT_LIMIT, usedTokens = 3900, contextLimit = 4096)
            ),
        )
        assertEquals(
            ChatStreamErrorFormatter.TruncationDisplay.ContextLimitWithLimit(4096),
            ChatStreamErrorFormatter.classifyTruncation(
                ContextTruncationInfo(TruncationReason.CONTEXT_LIMIT, usedTokens = 0, contextLimit = 4096)
            ),
        )
        assertEquals(
            ChatStreamErrorFormatter.TruncationDisplay.ContextLimitGeneric,
            ChatStreamErrorFormatter.classifyTruncation(
                ContextTruncationInfo(TruncationReason.CONTEXT_LIMIT, usedTokens = 0, contextLimit = 0)
            ),
        )
    }

    @Test
    fun missingModelPromptMessageResSelectsExpectedStrings() {
        assertEquals(
            R.string.download_prompt_all_missing,
            ChatStreamErrorFormatter.missingModelPromptMessageRes(ggufMissing = true, mmprojMissing = true),
        )
        assertEquals(
            R.string.download_prompt_mmproj_missing,
            ChatStreamErrorFormatter.missingModelPromptMessageRes(ggufMissing = false, mmprojMissing = true),
        )
        assertEquals(
            R.string.download_prompt_incomplete,
            ChatStreamErrorFormatter.missingModelPromptMessageRes(ggufMissing = true, mmprojMissing = false),
        )
    }

    @Test
    fun composerFocusDoesNotForceChatToBottom() {
        val pkg = "src/main/java/com/mobiinfer/demo"
        val sourceDir = listOf(File(pkg), File("app/$pkg")).first { it.isDirectory }
        val activity = File(sourceDir, "MainActivity.kt").readText()
        val focusCallback = activity.substringAfter("onInputFocusChanged = {", "")
            .substringBefore("\n                },", "")

        assertTrue("Expected the composer focus callback", focusCallback.isNotBlank())
        assertFalse(
            "Focusing the composer must preserve the chat scroll position",
            focusCallback.contains("scrollToBottom"),
        )
    }

    @Test
    fun scrollAnchorComputeLastItemSpanFallsBackToViewHeightWhenUndecorated() {
        assertEquals(140, ChatScrollAnchorController.computeLastItemSpan(120, 80, 20))
        assertEquals(100, ChatScrollAnchorController.computeLastItemSpan(0, 80, 20))
        assertEquals(90, ChatScrollAnchorController.computeLastItemSpan(-5, 80, 10))
    }

    @Test
    fun scrollAutoFollowStateMachineRespectsTouchAndUpwardDragDuringStreaming() {
        val sm = ChatScrollAnchorController.AutoFollowStateMachine()
        assertTrue(sm.autoFollow)
        assertTrue(sm.canAutoPin(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_IDLE))

        // Touch-down freezes auto-pin immediately before touch slop enters DRAGGING.
        sm.onTouchDown()
        assertFalse(sm.canAutoPin(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_IDLE))

        // User starts dragging upward while still near bottom (atBottom=true initially).
        sm.onScrollStateChanged(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_DRAGGING, atBottom = true)
        assertFalse(sm.autoFollow)
        // Synthetic dy=0 during drag must NOT re-enable auto-follow.
        sm.onScrolled(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_DRAGGING, dy = 0, atBottom = true)
        assertFalse(sm.autoFollow)
        // Upward drag (dy < 0) locks auto-follow off even if momentarily atBottom=true.
        sm.onScrolled(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_DRAGGING, dy = -24, atBottom = true)
        assertFalse(sm.autoFollow)
        sm.onTouchUpOrCancel()
        // Settling to IDLE after upward drag must NOT snap back to bottom even if atBottom=true.
        sm.onScrollStateChanged(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_IDLE, atBottom = true)
        assertFalse(sm.autoFollow)

        // Synthetic IDLE layout growth onScrolled(0, 0) must NEVER re-enable auto-follow.
        sm.onScrolled(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_IDLE, dy = 0, atBottom = true)
        assertFalse(sm.autoFollow)

        // User actively scrolls downward (dy > 0) back to bottom -> re-enables auto-follow.
        sm.onScrollStateChanged(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_DRAGGING, atBottom = false)
        sm.onScrolled(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_DRAGGING, dy = 40, atBottom = false)
        assertFalse(sm.autoFollow)
        sm.onScrolled(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_DRAGGING, dy = 60, atBottom = true)
        assertTrue(sm.autoFollow)
        sm.onScrollStateChanged(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_IDLE, atBottom = true)
        assertTrue(sm.canAutoPin(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_IDLE))

        // Starting a new outgoing turn always restores auto-follow cleanly.
        sm.onScrollStateChanged(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_DRAGGING, atBottom = false)
        sm.onScrolled(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_DRAGGING, dy = -50, atBottom = false)
        assertFalse(sm.autoFollow)
        sm.resetForNewOutgoingTurn()
        assertTrue(sm.canAutoPin(androidx.recyclerview.widget.RecyclerView.SCROLL_STATE_IDLE))
    }

    @Test
    fun legacySnapdragonChipMappingCoversEveryEnumEntry() {
        for (chip in ModelPrefsStore.LegacySnapdragonChip.entries) {
            assertTrue(DeviceCompatibilityNoticeController.legacySnapdragonChipNameRes(chip) != 0)
        }
    }

    @Test
    fun diagnosticsAndBenchmarkHelpersResolveStatesAndHeaders() {
        assertTrue(ModelDiagnosticsAndBenchmarkCoordinator.isEngineBusyForBenchmark(LlamaState.Generating))
        assertTrue(ModelDiagnosticsAndBenchmarkCoordinator.isEngineBusyForBenchmark(LlamaState.LoadingModel))
        assertTrue(ModelDiagnosticsAndBenchmarkCoordinator.isEngineBusyForBenchmark(LlamaState.UnloadingModel))
        assertFalse(ModelDiagnosticsAndBenchmarkCoordinator.isEngineBusyForBenchmark(LlamaState.ModelReady))
        assertFalse(ModelDiagnosticsAndBenchmarkCoordinator.isEngineBusyForBenchmark(LlamaState.Initialized))

        assertEquals(
            "HTP v85",
            ModelDiagnosticsAndBenchmarkCoordinator.resolveBackendDescription("HTP v85", "Vulkan", "CPU"),
        )
        assertEquals(
            "Vulkan",
            ModelDiagnosticsAndBenchmarkCoordinator.resolveBackendDescription("  ", "Vulkan", "CPU"),
        )
        assertEquals(
            "CPU",
            ModelDiagnosticsAndBenchmarkCoordinator.resolveBackendDescription("", "", "CPU"),
        )

        val selected = ModelInfo.ALL_KNOWN_MODELS.first()
        assertEquals(
            selected,
            ModelDiagnosticsAndBenchmarkCoordinator.resolveActiveDiagnosticModel(
                loadedModelId = null,
                selectedModel = selected,
                activeBackend = RuntimeBackend.CPU,
            ),
        )
        assertEquals(
            selected,
            ModelDiagnosticsAndBenchmarkCoordinator.resolveActiveDiagnosticModel(
                loadedModelId = "nonexistent-model-id",
                selectedModel = selected,
                activeBackend = RuntimeBackend.CPU,
            ),
        )

        val runningHeader = ModelDiagnosticsAndBenchmarkCoordinator.formatRuntimeLogHeader(
            manufacturer = "Acme",
            model = "PhoneX",
            sdkInt = 35,
            backendDesc = "Hexagon NPU",
            modelId = "qwen35",
            localApiRunning = true,
            localApiBindHost = "0.0.0.0",
            localApiPort = 8080,
        )
        assertTrue(runningHeader.contains("device=Acme PhoneX (SDK 35)"))
        assertTrue(runningHeader.contains("local_api=0.0.0.0:8080"))

        val stoppedHeader = ModelDiagnosticsAndBenchmarkCoordinator.formatRuntimeLogHeader(
            manufacturer = "Acme",
            model = "PhoneX",
            sdkInt = 35,
            backendDesc = "CPU",
            modelId = "qwen35",
            localApiRunning = false,
            localApiBindHost = "127.0.0.1",
            localApiPort = 8080,
        )
        assertTrue(stoppedHeader.contains("local_api=stopped"))
    }
}
