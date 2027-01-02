package com.mobiinfer.demo

import org.commonmark.node.AbstractVisitor
import org.commonmark.node.BlockQuote
import org.commonmark.node.FencedCodeBlock
import org.commonmark.node.ListBlock
import org.commonmark.node.ListItem
import org.commonmark.node.Node
import org.commonmark.parser.Parser

/**
 * Pure-Kotlin CommonMark-compatible extractor for fenced code blocks
 * (``` and ~~~) in assistant Markdown responses.
 *
 * Uses the CommonMark parser Markwon renders with, so every fence the user sees
 * (including ones nested in list items) is copyable. Handles nested fences of
 * differing lengths/markers, ignores inline backtick spans, strips opening/closing
 * fence lines, normalizes CRLF, and gracefully handles unclosed fences (e.g., when
 * generation is stopped mid-block or hits max tokens).
 */
object MarkdownCodeBlockExtractor {

    private val parser by lazy { Parser.builder().build() }

    data class CodeBlock(
        val index: Int,
        val language: String,
        val code: String,
        val isClosed: Boolean,
    )

    private const val MAX_FENCE_INDENT = 3
    private const val MIN_FENCE_LEN = 3

    /**
     * Extracts non-blank fenced code blocks from [markdown].
     *
     * @param includeUnclosed When true (default), a fenced block that reaches EOF
     *   without a closing fence is still emitted with [CodeBlock.isClosed] == false
     *   (useful when a completed response was stopped or truncated mid-code-block).
     *   When false, only cleanly closed fenced blocks are returned.
     */
    fun extract(markdown: String, includeUnclosed: Boolean = true): List<CodeBlock> {
        if (markdown.isEmpty()) return emptyList()
        if (!markdown.contains('`') && !markdown.contains('~')) return emptyList()

        // Parse with the same CommonMark engine Markwon renders with, so fences
        // nested in list items or block quotes (indented past column 3) are found.
        val normalized = markdown.replace("\r\n", "\n").replace('\r', '\n')
        val document = parser.parse(normalized)
        // Only the document's last block can still be open at EOF, including when it
        // sits inside a list item or block quote; it is open unless the input ends
        // with its closing fence.
        var last: Node? = document.lastChild
        while ((last is ListBlock || last is ListItem || last is BlockQuote) && last.lastChild != null) {
            last = last.lastChild
        }
        val result = mutableListOf<CodeBlock>()
        document.accept(object : AbstractVisitor() {
            override fun visit(fencedCodeBlock: FencedCodeBlock) {
                val isClosed = fencedCodeBlock !== last ||
                    endsWithClosingFence(normalized, fencedCodeBlock.fenceChar, fencedCodeBlock.fenceLength)
                val code = fencedCodeBlock.literal.orEmpty().removeSuffix("\n")
                if (code.isBlank() || (!isClosed && !includeUnclosed)) return
                result += CodeBlock(
                    index = result.size + 1,
                    language = fencedCodeBlock.info.orEmpty().trim().takeWhile { !it.isWhitespace() },
                    code = code,
                    isClosed = isClosed,
                )
            }
        })
        return result
    }

    private fun endsWithClosingFence(text: String, fenceChar: Char, fenceLength: Int): Boolean {
        var line = text.trimEnd().substringAfterLast('\n')
        // Drop block-quote markers and list/container indentation.
        while (true) {
            val stripped = line.trimStart(' ', '\t')
            line = if (stripped.startsWith('>')) stripped.substring(1) else stripped
            if (!stripped.startsWith('>')) break
        }
        return isClosingFence(line, fenceChar, fenceLength)
    }

    /** Formats a concise label such as `"python (#1)"` or `"Code (#2)"`. */
    fun formatBlockLabel(block: CodeBlock, fallbackLabel: String): String {
        val tag = block.language.ifBlank { fallbackLabel }
        return "$tag (#${block.index})"
    }

    /** Returns a compact single-line preview of the first non-blank code line. */
    fun firstLinePreview(code: String, maxChars: Int = 44): String {
        val first = code.lineSequence()
            .map { it.trim() }
            .firstOrNull { it.isNotEmpty() }
            ?: return ""
        if (first.length <= maxChars) return first
        return first.substring(0, (maxChars - 1).coerceAtLeast(1)) + "…"
    }

    internal data class FenceOpener(
        val char: Char,
        val length: Int,
        val indent: Int,
        val language: String,
    )

    internal fun parseOpeningFence(line: String): FenceOpener? {
        val indent = countLeadingSpaces(line)
        if (indent > MAX_FENCE_INDENT || indent >= line.length) return null

        val marker = line[indent]
        if (marker != '`' && marker != '~') return null

        var pos = indent
        while (pos < line.length && line[pos] == marker) {
            pos++
        }
        val len = pos - indent
        if (len < MIN_FENCE_LEN) return null

        val info = line.substring(pos).trim()
        // CommonMark §4.5: backtick fence info strings cannot contain backticks
        // (prevents inline code spans like ```foo``` on a single line from opening a fence).
        if (marker == '`' && info.indexOf('`') >= 0) return null

        val lang = info.takeWhile { !it.isWhitespace() }
        return FenceOpener(char = marker, length = len, indent = indent, language = lang)
    }

    internal fun isClosingFence(line: String, fenceChar: Char, minLen: Int): Boolean {
        val indent = countLeadingSpaces(line)
        if (indent > MAX_FENCE_INDENT || indent >= line.length) return false
        if (line[indent] != fenceChar) return false

        var pos = indent
        while (pos < line.length && line[pos] == fenceChar) {
            pos++
        }
        if (pos - indent < minLen) return false

        while (pos < line.length) {
            val c = line[pos]
            if (c != ' ' && c != '\t') return false
            pos++
        }
        return true
    }

    private fun countLeadingSpaces(line: String): Int {
        var i = 0
        while (i < line.length && line[i] == ' ') {
            i++
        }
        return i
    }
}
