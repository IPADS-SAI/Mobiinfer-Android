package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class MarkdownEscapeRegressionTest {
    private val code = "parts = text.split(\"\\n\\n\")\nprint(\"\\r\\n\".join(parts))"

    @Test fun preservesFencedSourceAndCopyCode() {
        for (fence in listOf("```", "~~~", "````")) {
            val raw = "$fence python\n$code\n$fence"
            val display = MarkdownEscape.normalizeResponseText(raw)
            assertEquals(raw, display)
            assertEquals(code, MarkdownCodeBlockExtractor.extract(display).single().code)
        }
    }

    @Test fun preservesInlineCodeSpans() {
        for (ticks in listOf("`", "``", "```")) {
            val raw = "Split paragraphs with ${ticks}text.split(\"\\n\\n\")$ticks."
            assertEquals(raw, MarkdownEscape.normalizeResponseText(raw))
        }
    }

    @Test fun preservesNestedAndIndentedCode() {
        for (raw in listOf(
            "1. Split paragraphs:\n\n    ~~~python\n${code.prependIndent("    ")}\n    ~~~",
            "1. Split paragraphs:\n\n    ```python\n${code.prependIndent("    ")}\n    ```",
            "Example:\n\n    parts = text.split(\"\\n\\n\")",
            "> ~~~python\n> parts = text.split(\"\\n\\n\")\n> ~~~",
        )) assertEquals(raw, MarkdownEscape.normalizeResponseText(raw))
    }

    @Test fun preservesUnclosedFenceAndCrlf() {
        for (raw in listOf("```python\n$code", "~~~python\r\n$code\r\n~~~")) {
            assertEquals(raw, MarkdownEscape.normalizeResponseText(raw))
        }
    }

    @Test fun replyFileMatchesOriginalCodeAndWholeConversationExport() {
        val raw = "```python\n$code\n```"
        val row = ChatMessage.AiMessage(id = 1, text = raw, replyComplete = true)
        val file = ReplyMarkdown.extract(row)
        assertEquals(raw, file)
        val conversation = ConversationMarkdownExporter.export(
            listOf(ConversationMarkdownExporter.ExportTurn(ConversationMarkdownExporter.Role.ASSISTANT, raw)),
            modelName = "Qwen", exportedAt = "2027-01-01",
        )!!
        assertTrue(conversation.markdown.contains(requireNotNull(file)))
    }

    @Test fun retainsExistingPlainProseRepair() {
        assertEquals("First\n\n## Heading\n- item", MarkdownEscape.normalizeResponseText("First\\n\\n## Heading\\n- item"))
        assertEquals("line\n## next", MarkdownEscape.normalizeResponseText("line\\r\\n## next"))
        assertEquals("Use \\n as a newline.", MarkdownEscape.normalizeResponseText("Use \\n as a newline."))
    }

    @Test fun codeAnywhereKeepsTheWholeReplyVerbatim() {
        // Deliberately conservative: with any code present, prose escapes are not guessed at.
        val mixed = "Use `pip`\\n\\n## Next\\n- install"
        assertEquals(mixed, MarkdownEscape.normalizeResponseText(mixed))
        // The trigger may be in prose while the code holds only a single escape.
        val single = "Intro\\n\\n```c\nprintf(\"a\\n\");\n```"
        assertEquals(single, MarkdownEscape.normalizeResponseText(single))
    }

    @Test fun finalizedStreamPreservesTheSameCodeAsOneShot() {
        val raw = "<think>Use a paragraph separator.</think>\n```python\n$code\n```"
        var streamed = ""
        for (ch in raw) {
            streamed += ch
            StreamingTableMarkdown.plan(MarkdownEscape.normalizeResponseText(AssistantReply.parse(streamed, true).answer), true)
        }
        val finalText = MarkdownEscape.normalizeResponseText(AssistantReply.parse(streamed, false).answer)
        assertEquals("```python\n$code\n```", StreamingTableMarkdown.plan(finalText, false).committedText)
        assertEquals(finalText, MarkdownEscape.normalizeResponseText(AssistantReply.parse(raw, false).answer))
    }
}
