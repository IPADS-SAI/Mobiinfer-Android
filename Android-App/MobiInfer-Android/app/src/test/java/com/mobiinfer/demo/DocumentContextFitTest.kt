package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class DocumentContextFitTest {

    private fun fakeDoc(
        originalTokens: Int,
        truncated: Boolean
    ): DocumentTextExtractor.ExtractedDocument = DocumentTextExtractor.ExtractedDocument(
        fileName = "paper.pdf",
        format = DocumentTextExtractor.DocumentFormat.PDF,
        rawBytes = 1024L * 1024L,
        fullText = "sample",
        text = "sample",
        originalCharCount = originalTokens * 4,
        extractedCharCount = if (truncated) 8_000 else originalTokens * 4,
        estimatedOriginalTokens = originalTokens,
        estimatedTokens = if (truncated) 2_000 else originalTokens,
        pageCount = 24,
        wasTruncated = truncated,
        recommendedContextSize = null
    )

    @Test
    fun returnsNullWhenDocumentIsNotTruncatedOrAlreadyFits() {
        assertNull(
            DocumentContextFit.suggestContextFit(
                doc = fakeDoc(originalTokens = 2_000, truncated = false),
                currentContextSize = 4096,
                maxModelContextSize = 131_072
            )
        )
        assertNull(
            DocumentContextFit.suggestContextFitForTokens(
                estimatedDocTokens = 0,
                currentContextSize = 4096,
                maxModelContextSize = 131_072
            )
        )
        assertNull(
            DocumentContextFit.suggestContextFitForTokens(
                estimatedDocTokens = 15_000,
                currentContextSize = 0,
                maxModelContextSize = 131_072
            )
        )
    }

    @Test
    fun recommendsSmallestSafePresetThatFitsDocument() {
        // 15K-token PDF at 4K context: 16K budget is 13,824 (<15K), so 32K (28,672 budget) fits fully.
        val s15k = DocumentContextFit.suggestContextFit(
            doc = fakeDoc(originalTokens = 15_000, truncated = true),
            currentContextSize = 4096,
            maxModelContextSize = 131_072
        )
        assertNotNull(s15k)
        assertEquals(32_768, s15k!!.targetContextTokens)
        assertEquals("32K", s15k.targetLabel)
        assertTrue(s15k.fitsFully)

        // 50K-token PDF at 4K context -> 64K (58,368 budget) fits fully.
        val s50k = DocumentContextFit.suggestContextFit(
            doc = fakeDoc(originalTokens = 50_000, truncated = true),
            currentContextSize = 4096,
            maxModelContextSize = 131_072
        )
        assertNotNull(s50k)
        assertEquals(65_536, s50k!!.targetContextTokens)
        assertEquals("64K", s50k.targetLabel)
        assertTrue(s50k.fitsFully)

        // 90K-token PDF at 16K context -> 128K (120,000 budget) fits fully.
        val s90k = DocumentContextFit.suggestContextFit(
            doc = fakeDoc(originalTokens = 90_000, truncated = true),
            currentContextSize = 16_384,
            maxModelContextSize = 131_072
        )
        assertNotNull(s90k)
        assertEquals(131_072, s90k!!.targetContextTokens)
        assertEquals("128K", s90k.targetLabel)
        assertTrue(s90k.fitsFully)
    }

    @Test
    fun neverAutoJumpsIntoExperimental1MPresetEvenWhenDeviceSupports1M() {
        val oneMillion = 1_048_576
        val huge = DocumentContextFit.suggestContextFit(
            doc = fakeDoc(originalTokens = 250_000, truncated = true),
            currentContextSize = 4096,
            maxModelContextSize = oneMillion
        )
        assertNotNull(huge)
        assertEquals(DocumentContextFit.MAX_AUTO_FIT_CONTEXT_TOKENS, huge!!.targetContextTokens)
        assertEquals("128K", huge.targetLabel)
        assertFalse(huge.fitsFully)

        // Once already at 128K, never offer an automatic jump to 256K / 512K / 1M.
        assertNull(
            DocumentContextFit.suggestContextFit(
                doc = fakeDoc(originalTokens = 250_000, truncated = true),
                currentContextSize = 131_072,
                maxModelContextSize = oneMillion
            )
        )
    }

    @Test
    fun respectsDeviceSafeCapOnLowerRamDevices() {
        // 8 GB device capped at 32K: 50K PDF at 4K suggests 32K (partial fit).
        val capped = DocumentContextFit.suggestContextFit(
            doc = fakeDoc(originalTokens = 50_000, truncated = true),
            currentContextSize = 4096,
            maxModelContextSize = 32_768
        )
        assertNotNull(capped)
        assertEquals(32_768, capped!!.targetContextTokens)
        assertEquals("32K", capped.targetLabel)
        assertFalse(capped.fitsFully)

        // Already at device cap -> null.
        assertNull(
            DocumentContextFit.suggestContextFit(
                doc = fakeDoc(originalTokens = 50_000, truncated = true),
                currentContextSize = 32_768,
                maxModelContextSize = 32_768
            )
        )
    }
}
