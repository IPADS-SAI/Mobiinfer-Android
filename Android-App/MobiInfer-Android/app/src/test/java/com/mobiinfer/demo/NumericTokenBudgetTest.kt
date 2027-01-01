package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class NumericTokenBudgetTest {
    @Test
    fun qwenDigitRunsUseOneTokenPerDigit() {
        // Both shipped Qwen BPE pre-tokenizers split ASCII digits individually.
        val digits = "1234567890".repeat(300)
        assertEquals(digits.length, DocumentTextExtractor.estimateTokens(digits))
    }

    @Test
    fun numericDocumentIsFittedBeforeFirstChatRequest() {
        val csv = "20261231,1767225600000,12345678901234567890,42.123456,0.000123\n".repeat(300)
        val doc = (DocumentTextExtractor.extractFromBytes(
            bytes = csv.toByteArray(),
            fileName = "measurements.csv",
        ) as DocumentTextExtractor.ExtractionResult.Success).document
        val budget = DocumentTextExtractor.documentTokenBudget(ModelPrefsStore.DEFAULT_CONTEXT_SIZE)
        assertTrue("Numeric document needs truncation at the default context", doc.wasTruncated)
        assertTrue("Each digit alone consumes a Qwen token", doc.text.count { it in '0'..'9' } <= budget)
        assertTrue(doc.estimatedTokens <= budget)
        val refitted = doc.refitToContext(4096)
        assertTrue(refitted.text.count { it in '0'..'9' } <= DocumentTextExtractor.documentTokenBudget(4096))
        assertTrue(refitted.estimatedTokens <= DocumentTextExtractor.documentTokenBudget(4096))
    }

    @Test
    fun restoredNumericHistoryTriggersFolding() {
        val history = (1..4).flatMap {
            listOf(LocalServerChatClient.ChatMessage.User("1234567890".repeat(400)),
                LocalServerChatClient.ChatMessage.Assistant("Saved."))
        }
        val result = ContextFolder.fold(
            systemPrompt = null,
            history = history,
            currentUserMessage = LocalServerChatClient.ChatMessage.User("Continue."),
            contextSize = ModelPrefsStore.DEFAULT_CONTEXT_SIZE,
        )
        assertTrue("16K digits must not be treated as a 4.5K-token history", result.stats.didFold)
        assertTrue(result.stats.foldedTurns > 0)
    }
}
