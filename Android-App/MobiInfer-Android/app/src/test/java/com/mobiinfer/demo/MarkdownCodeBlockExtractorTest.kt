package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MarkdownCodeBlockExtractorTest {

    @Test
    fun extractsSingleBacktickCodeBlockWithLanguage() {
        val md = """
            Here is a quick script:

            ```python
            def greet(name: str) -> str:
                return f"Hello, {name}!"
            ```

            Run it with Python 3.
        """.trimIndent()

        val blocks = MarkdownCodeBlockExtractor.extract(md)
        assertEquals(1, blocks.size)
        val b = blocks[0]
        assertEquals(1, b.index)
        assertEquals("python", b.language)
        assertEquals("def greet(name: str) -> str:\n    return f\"Hello, {name}!\"", b.code)
        assertTrue(b.isClosed)
    }

    @Test
    fun extractsMultipleBlocksWithLanguagesInfoMetadataAndUntagged() {
        val md = """
            First step:
            ```python title="main.py"
            print("step 1")
            ```
            Second step:
            ```bash
            echo "done"
            ```
            Raw output:
            ```
            plain block
            ```
        """.trimIndent()

        val blocks = MarkdownCodeBlockExtractor.extract(md)
        assertEquals(3, blocks.size)

        assertEquals(1, blocks[0].index)
        assertEquals("python", blocks[0].language)
        assertEquals("print(\"step 1\")", blocks[0].code)

        assertEquals(2, blocks[1].index)
        assertEquals("bash", blocks[1].language)
        assertEquals("echo \"done\"", blocks[1].code)

        assertEquals(3, blocks[2].index)
        assertEquals("", blocks[2].language)
        assertEquals("plain block", blocks[2].code)
    }

    @Test
    fun supportsTildeFencesAndDoesNotMixFenceCharacters() {
        val md = """
            ~~~kotlin
            val fence = "```"
            println(fence)
            ~~~
        """.trimIndent()

        val blocks = MarkdownCodeBlockExtractor.extract(md)
        assertEquals(1, blocks.size)
        assertEquals("kotlin", blocks[0].language)
        assertEquals("val fence = \"```\"\nprintln(fence)", blocks[0].code)
        assertTrue(blocks[0].isClosed)
    }

    @Test
    fun supportsNestedFourBacktickFenceWithoutPrematureClose() {
        val md = """
            ````markdown
            Example:
            ```python
            x = 1
            ```
            ````
        """.trimIndent()

        val blocks = MarkdownCodeBlockExtractor.extract(md)
        assertEquals(1, blocks.size)
        assertEquals("markdown", blocks[0].language)
        assertEquals("Example:\n```python\nx = 1\n```", blocks[0].code)
        assertTrue(blocks[0].isClosed)
    }

    @Test
    fun handlesUnclosedStreamingFenceGracefully() {
        val md = "Working on it:\n```rust\nfn main() {\n    println!(\"hi\");"

        val withUnclosed = MarkdownCodeBlockExtractor.extract(md, includeUnclosed = true)
        assertEquals(1, withUnclosed.size)
        assertEquals("rust", withUnclosed[0].language)
        assertEquals("fn main() {\n    println!(\"hi\");", withUnclosed[0].code)
        assertFalse(withUnclosed[0].isClosed)

        val closedOnly = MarkdownCodeBlockExtractor.extract(md, includeUnclosed = false)
        assertTrue(closedOnly.isEmpty())
    }

    @Test
    fun ignoresInlineBackticksEmptyMessagesPlainTextAndBlankFences() {
        assertTrue(MarkdownCodeBlockExtractor.extract("").isEmpty())
        assertTrue(MarkdownCodeBlockExtractor.extract("Just plain prose with `inline` code.").isEmpty())
        assertTrue(MarkdownCodeBlockExtractor.extract("Inline triple ```foo``` on one line.").isEmpty())
        assertTrue(MarkdownCodeBlockExtractor.extract("```python\n   \n```").isEmpty())
        assertTrue(MarkdownCodeBlockExtractor.extract("    ```python\n    not a fence (4 spaces)\n    ```").isEmpty())
    }

    @Test
    fun normalizesCrlfAndStripsCommonMarkOpeningIndent() {
        val md = "  ```c++\r\n  int main() {\r\n      return 0;\r\n  }\r\n  ```\r\n"

        val blocks = MarkdownCodeBlockExtractor.extract(md)
        assertEquals(1, blocks.size)
        assertEquals("c++", blocks[0].language)
        assertEquals("int main() {\n    return 0;\n}", blocks[0].code)
        assertTrue(blocks[0].isClosed)
    }

    @Test
    fun formatsBlockLabelsAndFirstLinePreviewsCleanly() {
        val py = MarkdownCodeBlockExtractor.CodeBlock(1, "python", "\n\n  def solve(x):\n    return x\n", true)
        val raw = MarkdownCodeBlockExtractor.CodeBlock(2, "", "a".repeat(60), true)

        assertEquals("python (#1)", MarkdownCodeBlockExtractor.formatBlockLabel(py, "Code"))
        assertEquals("Code (#2)", MarkdownCodeBlockExtractor.formatBlockLabel(raw, "Code"))
        assertEquals("def solve(x):", MarkdownCodeBlockExtractor.firstLinePreview(py.code))
        val truncated = MarkdownCodeBlockExtractor.firstLinePreview(raw.code, maxChars = 10)
        assertEquals(10, truncated.length)
        assertTrue(truncated.endsWith("…"))
    }

    @Test
    fun extractsFencesNestedInListItemsThatMarkwonRendersAsCode() {
        // Markwon renders both fences as code blocks; they sit past column 3
        // only because they belong to (nested) list items.
        val md = "1. Install the package:\n" +
            "   - On Linux:\n" +
            "     ```bash\n" +
            "     pip install foo\n" +
            "     ```\n" +
            "2. Run it:\n" +
            "    ```python\n" +
            "    import foo\n" +
            "    ```\n"

        val blocks = MarkdownCodeBlockExtractor.extract(md)
        assertEquals(listOf("bash", "python"), blocks.map { it.language })
        assertEquals(listOf("pip install foo", "import foo"), blocks.map { it.code })
        assertTrue(blocks.all { it.isClosed })
    }

    @Test
    fun unclosedFenceInsideListItemOrQuoteIsReportedUnclosed() {
        val inList = "1. step\n   ```py\n   print(1)"
        assertEquals(listOf(false), MarkdownCodeBlockExtractor.extract(inList).map { it.isClosed })
        assertTrue(MarkdownCodeBlockExtractor.extract(inList, includeUnclosed = false).isEmpty())

        val inQuote = "> ```py\n> print(1)"
        assertEquals(listOf(false), MarkdownCodeBlockExtractor.extract(inQuote).map { it.isClosed })
        assertTrue(MarkdownCodeBlockExtractor.extract(inQuote, includeUnclosed = false).isEmpty())

        val closedInQuote = "> ```py\n> print(1)\n> ```\n  \n"
        assertEquals(listOf(true), MarkdownCodeBlockExtractor.extract(closedInQuote).map { it.isClosed })
        val closedThenText = "```py\nx\n```\nafter"
        assertEquals(listOf(true), MarkdownCodeBlockExtractor.extract(closedThenText).map { it.isClosed })
    }
}
