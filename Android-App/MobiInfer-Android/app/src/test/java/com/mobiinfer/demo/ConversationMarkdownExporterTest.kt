package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ConversationMarkdownExporterTest {

    @Test
    fun returnsNullForEmptyOrNonDialogueConversations() {
        assertNull(
            ConversationMarkdownExporter.export(
                turns = emptyList(),
                modelName = "Qwen4-35B-A3B",
                exportedAt = "2026-12-17 10:00"
            )
        )

        val nonDialogue = listOf(
            ChatMessage.WelcomeCard(),
            ChatMessage.ModelDownloadPrompt(id = 1L, modelName = "Qwen4"),
            ChatMessage.AiMessage(id = 2L, text = "loading...", isLoadingPlaceholder = true),
            ChatMessage.AiMessage(id = 3L, text = "   ")
        )
        assertTrue(ConversationMarkdownExporter.fromChatMessages(nonDialogue).isEmpty())
    }

    @Test
    fun exportsMultiTurnChatWithCollapsedThinkingAndSanitizedAttachmentsWithoutLeakingPaths() {
        val messages = listOf(
            ChatMessage.WelcomeCard(),
            ChatMessage.UserMessage(
                id = 1L,
                text = "Summarize this quarterly report.",
                documentName = "/data/user/0/com.mobiinfer.demo/cache/quarterly_report.pdf",
                documentMeta = "PDF · 12 pages · 4.2K tokens",
                imageUri = "content://com.android.providers.media.documents/document/image%3A999",
                imageInfo = "640x480"
            ),
            ChatMessage.AiMessage(
                id = 2L,
                text = "<think>Check Q4 numbers.\nWatch out for </details> literal tag.</think>\nRevenue rose **18%**.\n\n```python\nprint('ok')\n```"
            ),
            ChatMessage.ImageResult(
                id = 3L,
                prompt = "A red lantern at dusk",
                pngPath = "/data/user/0/com.mobiinfer.demo/files/generated_images/img_42.png",
                paramsText = "512x512",
                isGenerating = false
            )
        )

        val turns = ConversationMarkdownExporter.fromChatMessages(messages)
        assertEquals(3, turns.size)

        val result = ConversationMarkdownExporter.export(
            turns = turns,
            modelName = "Qwen4-35B-A3B (Q3_K, NPU)\nInjected",
            exportedAt = "2026-12-17 10:15"
        )
        assertNotNull(result)
        val md = result!!.markdown
        assertEquals(3, result.turnCount)
        assertFalse(result.wasTruncated)
        assertTrue(result.fitsIntentShare)

        // Header contains sanitized model name and timestamp.
        assertTrue(md.contains("# Summarize this quarterly report."))
        assertTrue(md.contains("- **Model**: Qwen4-35B-A3B (Q3_K, NPU) Injected"))
        assertTrue(md.contains("- **Exported**: 2026-12-17 10:15"))

        // Document basename and media badge preserved, zero local paths or URIs leaked.
        assertTrue(md.contains("`quarterly_report.pdf`"))
        assertTrue(md.contains("PDF · 12 pages · 4.2K tokens"))
        assertTrue(md.contains("*[Image attached]*"))
        assertTrue(md.contains("*[Generated image]*: A red lantern at dusk"))
        assertFalse("Must never leak local app path", md.contains("/data/user/0"))
        assertFalse("Must never leak content URI", md.contains("content://"))
        assertFalse("Must never leak generated pngPath", md.contains("img_42.png"))

        // Thinking block collapsed into <details> with escaped inner </details>.
        assertTrue(md.contains("<details>\n<summary>Thinking</summary>"))
        assertTrue(md.contains("&lt;/details&gt;"))
        assertTrue(md.contains("Revenue rose **18%**."))
        assertTrue(md.contains("```python\nprint('ok')\n```"))
    }

    @Test
    fun handlesUnclosedThinkTagSpecialCharsAndTruncationAndIntentSizeLimit() {
        val (unclosedThink, unclosedAnswer) =
            ConversationMarkdownExporter.splitThinkingBlock("<think>partial reasoning without close")
        assertNull(unclosedThink)
        assertEquals("partial reasoning without close", unclosedAnswer)

        val turns = listOf(
            ConversationMarkdownExporter.ExportTurn(
                role = ConversationMarkdownExporter.Role.USER,
                text = "中文 & <special> `chars` | table",
                documentName = "C:\\Users\\demo\\notes`1.md"
            ),
            ConversationMarkdownExporter.ExportTurn(
                role = ConversationMarkdownExporter.Role.ASSISTANT,
                text = "A".repeat(400)
            )
        )
        val truncated = ConversationMarkdownExporter.export(
            turns = turns,
            modelName = "MiniCPM-V-4.7",
            exportedAt = "2026-12-17 10:20",
            maxChars = 300,
            maxIntentShareChars = 200
        )
        assertNotNull(truncated)
        assertTrue(truncated!!.wasTruncated)
        assertFalse(truncated.fitsIntentShare)
        assertTrue(truncated.markdown.length <= 300)
        assertTrue(truncated.markdown.contains("`notes'1.md`"))
        assertFalse(truncated.markdown.contains("C:\\Users"))
        assertTrue(truncated.markdown.contains("[Export truncated due to length limit]"))
    }
}
