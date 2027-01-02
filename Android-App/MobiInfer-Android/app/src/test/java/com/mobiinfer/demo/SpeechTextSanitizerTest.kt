package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class SpeechTextSanitizerTest {
    @Test
    fun stripsHiddenBlocksAndTags() {
        val reply = "<think>private\nreasoning</think>Hi <b>there</b>! " +
            "<tool_call>hidden\narguments</tool_call>Visible. <THINK>more</THINK>"
        assertEquals("Hi there! Visible.", SpeechTextSanitizer.sanitize(reply))
        assertEquals("Visible.", SpeechTextSanitizer.sanitize("Visible. <think>private\nunfinished"))
        assertEquals("", SpeechTextSanitizer.sanitize("<think>private"))
        assertEquals("Visible.", SpeechTextSanitizer.sanitize("Visible. <tool_call>unfinished"))
    }

    @Test
    fun turnsMarkdownIntoSpokenProseWithOneCuePerBlock() {
        val reply = """
            ### Hello **world**
            - [Read more](https://example.test/a_(b)) at *home*.
            2. Run `echo hello`.
            <https://example.test/a>
            ```html
            <think>the fence hides this tag
            ```

            | Name | Value |
            | :--- | ----: |
            | Secret | 10 |
            | Other | 20 |

            All done.
        """.trimIndent()
        assertEquals(
            "Hello world\nRead more at home.\nRun echo hello.\nCode.\nTable.\nAll done.",
            SpeechTextSanitizer.sanitize(reply, codeCue = "Code.", tableCue = "Table."),
        )
        assertEquals("Before.\nAfter.", SpeechTextSanitizer.sanitize("Before.\n~~~\nsecret\n~~~\nAfter."))
        assertEquals("Before.", SpeechTextSanitizer.sanitize("Before.\n```kotlin\nsecret"))
        assertEquals("Before.", SpeechTextSanitizer.sanitize("Before.\n```"))
    }

    @Test
    fun removesRawUrlsWithoutDroppingAdjacentChineseProse() {
        assertEquals(
            "详见。请继续阅读。",
            SpeechTextSanitizer.sanitize("详见https://example.test/path。请继续阅读。"),
        )
        assertEquals("See details.", SpeechTextSanitizer.sanitize("See details https://example.test/path."))
    }

    @Test
    fun chunksEnglishAndCjkAtSentenceBoundariesAndPreservesDecimals() {
        val input = "第一句话可以直接播报。第二句话也可以！The value is 1.25 times the baseline. This is another full sentence."
        assertEquals(
            listOf("第一句话可以直接播报。", "第二句话也可以！", "The value is 1.25 times the baseline.", "This is another full sentence."),
            SpeechTextSanitizer.sentences(input),
        )
        assertEquals(
            listOf("Hi! A longer sentence in English.", "这是另一行中文文本；", "这是最后一行的文本"),
            SpeechTextSanitizer.sentences("Hi! A longer sentence in English.\n这是另一行中文文本；这是最后一行的文本"),
        )
    }

    @Test
    fun splitsLongLinesWithoutDroppingWordsOrBreakingSurrogatePairs() {
        val words = (1..100).joinToString(" ") { "word$it" }
        val latin = SpeechTextSanitizer.sentences(words)
        assertTrue(latin.all { it.length <= 160 })
        assertEquals(words, latin.joinToString(" "))
        val ideographs = "文".repeat(79) + "😀" + "字".repeat(130)
        val cjk = SpeechTextSanitizer.sentences(ideographs)
        assertTrue(cjk.all { it.length <= 80 && !it.last().isHighSurrogate() })
        assertEquals(ideographs, cjk.joinToString(""))
    }
}
