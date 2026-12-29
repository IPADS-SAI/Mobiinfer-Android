package com.mobiinfer.demo

/**
 * Pure-Kotlin CommonMark-compatible extractor for fenced code blocks
 * (``` and ~~~) in assistant Markdown responses.
 *
 * Uses a single O(N) line pass with zero regex backtracking, handles nested
 * fences of differing lengths/markers, ignores inline backtick spans, strips
 * opening/closing fence lines, normalizes CRLF, and gracefully handles unclosed
 * fences (e.g., when generation is stopped mid-block or hits max tokens).
 */
object MarkdownCodeBlockExtractor {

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

        val normalized = markdown.replace("\r\n", "\n").replace('\r', '\n')
        val lines = normalized.split('\n')

        val result = mutableListOf<CodeBlock>()
        var inFence = false
        var fenceChar = '`'
        var fenceLen = 0
        var openIndent = 0
        var language = ""
        val currentLines = mutableListOf<String>()

        for (line in lines) {
            if (!inFence) {
                val opener = parseOpeningFence(line)
                if (opener != null) {
                    inFence = true
                    fenceChar = opener.char
                    fenceLen = opener.length
                    openIndent = opener.indent
                    language = opener.language
                    currentLines.clear()
                }
            } else {
                if (isClosingFence(line, fenceChar, fenceLen)) {
                    val code = currentLines.joinToString("\n")
                    if (code.isNotBlank()) {
                        result += CodeBlock(
                            index = result.size + 1,
                            language = language,
                            code = code,
                            isClosed = true,
                        )
                    }
                    inFence = false
                    currentLines.clear()
                } else {
                    currentLines += stripLeadingSpaces(line, openIndent)
                }
            }
        }

        if (inFence && includeUnclosed) {
            val code = currentLines.joinToString("\n")
            if (code.isNotBlank()) {
                result += CodeBlock(
                    index = result.size + 1,
                    language = language,
                    code = code,
                    isClosed = false,
                )
            }
        }

        return result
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

    private fun stripLeadingSpaces(line: String, maxSpaces: Int): String {
        if (maxSpaces <= 0 || line.isEmpty()) return line
        var remove = 0
        while (remove < maxSpaces && remove < line.length && line[remove] == ' ') {
            remove++
        }
        return if (remove == 0) line else line.substring(remove)
    }
}
