package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.ExecutionPath
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class AndroidMonolithCoordinatorsTest {

    @Test
    fun generationCoordinatorResolvesExecutionPathAndVisionReloadRestore() {
        assertEquals(
            ExecutionPath.SERVER_FIRST,
            LlamaGenerationCoordinator.resolveExecutionPath(useServerFirst = true, usesEmbeddedServer = true),
        )
        assertEquals(
            ExecutionPath.LEGACY_MOE_JNI,
            LlamaGenerationCoordinator.resolveExecutionPath(useServerFirst = false, usesEmbeddedServer = true),
        )
        assertEquals(
            ExecutionPath.DENSE_JNI,
            LlamaGenerationCoordinator.resolveExecutionPath(useServerFirst = false, usesEmbeddedServer = false),
        )

        assertTrue(
            LlamaGenerationCoordinator.shouldRestoreVisionListenerAfterJniTurn(
                hasAnyImages = true,
                pendingVideoPrefill = false,
                visionLoadedOnServer = false,
                usesEmbeddedServer = true,
            )
        )
        assertTrue(
            LlamaGenerationCoordinator.shouldRestoreVisionListenerAfterJniTurn(
                hasAnyImages = false,
                pendingVideoPrefill = true,
                visionLoadedOnServer = false,
                usesEmbeddedServer = true,
            )
        )
        assertFalse(
            LlamaGenerationCoordinator.shouldRestoreVisionListenerAfterJniTurn(
                hasAnyImages = true,
                pendingVideoPrefill = false,
                visionLoadedOnServer = true,
                usesEmbeddedServer = true,
            )
        )
        assertFalse(
            LlamaGenerationCoordinator.shouldRestoreVisionListenerAfterJniTurn(
                hasAnyImages = true,
                pendingVideoPrefill = true,
                visionLoadedOnServer = false,
                usesEmbeddedServer = false,
            )
        )
    }

    @Test
    fun generationCoordinatorSanitizesNativePerfFallbackArray() {
        val empty = LlamaGenerationCoordinator.extractNativePerfFallback(null)
        assertEquals(LlamaGenerationCoordinator.NativePerfFallback(), empty)

        val sanitized = LlamaGenerationCoordinator.extractNativePerfFallback(
            doubleArrayOf(Double.NaN, -3.0, 125.5, 48.0, -1.0)
        )
        assertEquals(0.0, sanitized.prefillMs, 1e-6)
        assertEquals(0, sanitized.evalTokens)
        assertEquals(125.5, sanitized.decodeMs, 1e-6)
        assertEquals(48, sanitized.decodeTokens)
        assertEquals(0.0, sanitized.visionMs, 1e-6)

        val withVision = LlamaGenerationCoordinator.extractNativePerfFallback(
            doubleArrayOf(42.0, 100.0, 200.0, 64.0, 315.25)
        )
        assertEquals(42.0, withVision.prefillMs, 1e-6)
        assertEquals(100, withVision.evalTokens)
        assertEquals(200.0, withVision.decodeMs, 1e-6)
        assertEquals(64, withVision.decodeTokens)
        assertEquals(315.25, withVision.visionMs, 1e-6)
    }

    @Test
    fun visionPrefillCoordinatorEnforcesDirectRgbPreconditions() {
        val validRgb = ByteArray(4 * 3 * 3)
        assertTrue(
            LlamaVisionPrefillCoordinator.canUseDirectRgbPrefill(
                skipNativePrefill = false,
                loadedModelIsMoe = false,
                loadedDenseUsingEmbeddedServer = false,
                rawRgbBytes = validRgb,
                rawRgbWidth = 4,
                rawRgbHeight = 3,
            )
        )
        assertFalse(
            LlamaVisionPrefillCoordinator.canUseDirectRgbPrefill(
                skipNativePrefill = true,
                loadedModelIsMoe = false,
                loadedDenseUsingEmbeddedServer = false,
                rawRgbBytes = validRgb,
                rawRgbWidth = 4,
                rawRgbHeight = 3,
            )
        )
        assertFalse(
            LlamaVisionPrefillCoordinator.canUseDirectRgbPrefill(
                skipNativePrefill = false,
                loadedModelIsMoe = true,
                loadedDenseUsingEmbeddedServer = false,
                rawRgbBytes = validRgb,
                rawRgbWidth = 4,
                rawRgbHeight = 3,
            )
        )
        assertFalse(
            LlamaVisionPrefillCoordinator.canUseDirectRgbPrefill(
                skipNativePrefill = false,
                loadedModelIsMoe = false,
                loadedDenseUsingEmbeddedServer = true,
                rawRgbBytes = validRgb,
                rawRgbWidth = 4,
                rawRgbHeight = 3,
            )
        )
        assertFalse(
            LlamaVisionPrefillCoordinator.canUseDirectRgbPrefill(
                skipNativePrefill = false,
                loadedModelIsMoe = false,
                loadedDenseUsingEmbeddedServer = false,
                rawRgbBytes = ByteArray(4 * 3 * 3 - 1),
                rawRgbWidth = 4,
                rawRgbHeight = 3,
            )
        )
        assertFalse(
            LlamaVisionPrefillCoordinator.canUseDirectRgbPrefill(
                skipNativePrefill = false,
                loadedModelIsMoe = false,
                loadedDenseUsingEmbeddedServer = false,
                rawRgbBytes = validRgb,
                rawRgbWidth = 0,
                rawRgbHeight = 3,
            )
        )
    }

    @Test
    fun sessionCoordinatorResolvesToolSchemasOnlyForToolCapableTemplates() {
        val toolTemplate = "{%- if tools %}<tools>{{ tools }}</tools>{%- endif %}"
        val plainTemplate = "{{ messages[0].content }}"

        assertNull(
            LlamaSessionCoordinator.resolveToolSchemasForTemplate(
                template = plainTemplate,
                toolEnabled = true,
                toolSchemasOverride = """[{"type":"function"}]""",
            )
        )
        assertEquals(
            """[{"type":"function"}]""",
            LlamaSessionCoordinator.resolveToolSchemasForTemplate(
                template = toolTemplate,
                toolEnabled = true,
                toolSchemasOverride = """[{"type":"function"}]""",
            )
        )
        assertNotNull(
            LlamaSessionCoordinator.resolveToolSchemasForTemplate(
                template = toolTemplate,
                toolEnabled = true,
                toolSchemasOverride = null,
            )
        )
    }

    @Test
    fun promptExecutionCoordinatorHandlesTextMergeAndHistoryExclusion() {
        assertEquals("hello", ChatPromptExecutionCoordinator.mergeAppendedAiText("   ", "hello"))
        assertEquals(
            "part 1\n\npart 2",
            ChatPromptExecutionCoordinator.mergeAppendedAiText("part 1  \n", "part 2"),
        )

        assertTrue(ChatPromptExecutionCoordinator.shouldExcludeUserOnCancel(""))
        assertTrue(ChatPromptExecutionCoordinator.shouldExcludeUserOnCancel("<think>reasoning only</think>"))
        assertFalse(ChatPromptExecutionCoordinator.shouldExcludeUserOnCancel("Final answer"))

        assertTrue(
            ChatPromptExecutionCoordinator.shouldExcludeUserOnError(
                responseEmpty = true,
                error = IllegalStateException("boom"),
            )
        )
        assertFalse(
            ChatPromptExecutionCoordinator.shouldExcludeUserOnError(
                responseEmpty = false,
                error = IllegalStateException("boom"),
            )
        )
        assertTrue(
            ChatPromptExecutionCoordinator.shouldExcludeUserOnError(
                responseEmpty = false,
                error = LocalServerChatClient.LocalServerHttpException(
                    statusCode = 400,
                    errorBody = """{"error":{"type":"exceed_context_size_error","n_prompt_tokens":5000,"n_ctx":4096}}""",
                ),
            )
        )
    }

    @Test
    fun promptExecutionCoordinatorSurfacesFollowUpErrorStatusInsteadOfSilentEmptyBubble() {
        val overflowErr = LocalServerChatClient.LocalServerHttpException(
            statusCode = 400,
            errorBody = """{"error":{"type":"exceed_context_size_error","n_prompt_tokens":4500,"n_ctx":4096}}""",
        )
        // Round 2 fails with empty visible output -> status MUST be non-null error string (never silent hang).
        val emptyFailure = ChatPromptExecutionCoordinator.resolveFollowUpFinalization(
            existingStatus = null,
            finalTruncationStatus = null,
            followUpErrorStatus = "Context limit exceeded (4500 / 4096)",
            followUpError = overflowErr,
            finalVisibleText = "",
        )
        assertEquals("Context limit exceeded (4500 / 4096)", emptyFailure.status)
        assertTrue(emptyFailure.excludeUserFromHistory)

        // Round 2 fails mid-stream after emitting partial visible text with non-overflow error ->
        // surfaces error status while keeping partial text in history.
        val partialTransportFailure = ChatPromptExecutionCoordinator.resolveFollowUpFinalization(
            existingStatus = null,
            finalTruncationStatus = null,
            followUpErrorStatus = "Connection reset",
            followUpError = IllegalStateException("Connection reset"),
            finalVisibleText = "Here are the top headlines so far...",
        )
        assertEquals("Connection reset", partialTransportFailure.status)
        assertFalse(partialTransportFailure.excludeUserFromHistory)

        // Round 2 succeeds and hits context truncation -> surfaces final truncation status.
        val truncatedSuccess = ChatPromptExecutionCoordinator.resolveFollowUpFinalization(
            existingStatus = null,
            finalTruncationStatus = "Reached context limit (4096 / 4096)",
            followUpErrorStatus = null,
            followUpError = null,
            finalVisibleText = "Complete news summary.",
        )
        assertEquals("Reached context limit (4096 / 4096)", truncatedSuccess.status)
        assertFalse(truncatedSuccess.excludeUserFromHistory)

        // Round 2 succeeds cleanly with no errors or truncation -> status stays null.
        val cleanSuccess = ChatPromptExecutionCoordinator.resolveFollowUpFinalization(
            existingStatus = null,
            finalTruncationStatus = null,
            followUpErrorStatus = null,
            followUpError = null,
            finalVisibleText = "Complete news summary.",
        )
        assertNull(cleanSuccess.status)
        assertFalse(cleanSuccess.excludeUserFromHistory)
    }

    @Test
    fun modelSessionCoordinatorDetectsToolPromptStaleness() {
        assertFalse(
            ChatModelSessionCoordinator.isToolPromptStale(
                includeToolPromptCheck = false,
                appliedImageTool = false,
                currentImageTool = true,
                appliedAgentFingerprint = "a",
                currentAgentFingerprint = "b",
            )
        )
        assertFalse(
            ChatModelSessionCoordinator.isToolPromptStale(
                includeToolPromptCheck = true,
                appliedImageTool = null,
                currentImageTool = true,
                appliedAgentFingerprint = null,
                currentAgentFingerprint = "abc",
            )
        )
        assertFalse(
            ChatModelSessionCoordinator.isToolPromptStale(
                includeToolPromptCheck = true,
                appliedImageTool = true,
                currentImageTool = true,
                appliedAgentFingerprint = "fp1",
                currentAgentFingerprint = "fp1",
            )
        )
        assertTrue(
            ChatModelSessionCoordinator.isToolPromptStale(
                includeToolPromptCheck = true,
                appliedImageTool = false,
                currentImageTool = true,
                appliedAgentFingerprint = "fp1",
                currentAgentFingerprint = "fp1",
            )
        )
        assertTrue(
            ChatModelSessionCoordinator.isToolPromptStale(
                includeToolPromptCheck = true,
                appliedImageTool = true,
                currentImageTool = true,
                appliedAgentFingerprint = "fp1",
                currentAgentFingerprint = "fp2",
            )
        )
    }
}
