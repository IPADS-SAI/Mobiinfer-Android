package com.mobiinfer.demo.math

/**
 * Extracts LaTeX math segments from Markdown BEFORE CommonMark parsing so that
 * Markdown emphasis (`_`, `*`), line-break/escape rules (`\\`, `\[`, `\]`, `\(`,
 * `\)`, `\{`, `\}`), and tables do not corrupt LaTeX syntax.
 *
 * Supported delimiters (outside fenced code blocks and inline code spans):
 * - Display math: `$$...$$` and `\[...\]` (single-line or multi-line)
 * - Inline math:  `\(...\)` and currency-safe `$...$`
 */
internal object MarkdownMathExtractor {

    private const val SENTINEL_OPEN = '\uE000'
    private const val SENTINEL_CLOSE = '\uE001'
    private const val BASE_TAG = "MBM"

    internal data class MathSegment(
        val id: Int,
        val latex: String,
        val rawSource: String,
        val isDisplay: Boolean,
        val standaloneParagraph: Boolean,
        val inTable: Boolean = false,
    )

    internal data class ExtractedMarkdown(
        val markdown: String,
        val segments: List<MathSegment>,
        val tokenPrefix: String,
    ) {
        val hasMath: Boolean get() = segments.isNotEmpty()
    }

    internal fun buildToken(tokenPrefix: String, id: Int): String =
        "$tokenPrefix$id$SENTINEL_CLOSE"

    internal fun extract(markdown: String): ExtractedMarkdown {
        if (markdown.isEmpty() || (!markdown.contains('$') && !markdown.contains('\\'))) {
            return ExtractedMarkdown(markdown, emptyList(), "")
        }

        val tokenPrefix = chooseCollisionFreePrefix(markdown)
        val segments = ArrayList<MathSegment>()
        val out = StringBuilder(markdown.length + 32)

        val n = markdown.length
        var i = 0
        var atLineStart = true
        var inFencedCode = false
        var fenceChar = '\u0000'
        var fenceLen = 0

        while (i < n) {
            if (atLineStart) {
                val fence = matchFenceAtLineStart(markdown, i)
                if (fence != null) {
                    val lineEnd = findLineEnd(markdown, i)
                    if (!inFencedCode) {
                        inFencedCode = true
                        fenceChar = fence.first
                        fenceLen = fence.second
                    } else if (fence.first == fenceChar && fence.second >= fenceLen &&
                        isBlankRange(markdown, i + fence.third, lineEnd)
                    ) {
                        inFencedCode = false
                        fenceChar = '\u0000'
                        fenceLen = 0
                    }
                    out.append(markdown, i, lineEnd)
                    i = lineEnd
                    if (i < n && markdown[i] == '\n') {
                        out.append('\n')
                        i++
                    }
                    atLineStart = true
                    continue
                }
            }

            if (inFencedCode) {
                val lineEnd = findLineEnd(markdown, i)
                out.append(markdown, i, lineEnd)
                i = lineEnd
                if (i < n && markdown[i] == '\n') {
                    out.append('\n')
                    i++
                    atLineStart = true
                } else {
                    atLineStart = false
                }
                continue
            }

            val ch = markdown[i]

            if (ch == '\n') {
                out.append('\n')
                i++
                atLineStart = true
                continue
            }

            // Inline code span (`...`): copy verbatim so `$x$` inside backticks is untouched.
            if (ch == '`') {
                val tickEnd = skipSameChar(markdown, i, '`')
                val tickCount = tickEnd - i
                val closeEnd = findInlineCodeClose(markdown, tickEnd, tickCount)
                if (closeEnd > 0) {
                    out.append(markdown, i, closeEnd)
                    i = closeEnd
                    atLineStart = false
                    continue
                }
                // Unclosed backticks: emit literally.
                out.append(markdown, i, tickEnd)
                i = tickEnd
                atLineStart = false
                continue
            }

            // Escaped dollar or backslash escapes (`\$`, `\\`, `\[`, `\(`)
            if (ch == '\\' && i + 1 < n) {
                val next = markdown[i + 1]
                when (next) {
                    '\\' -> {
                        // Two backslashes: preserve both so `\\[` is not treated as `\[` math.
                        out.append("\\\\")
                        i += 2
                        atLineStart = false
                        continue
                    }
                    '$' -> {
                        // Escaped currency dollar `\$`: leave for CommonMark to unescape.
                        out.append("\\$")
                        i += 2
                        atLineStart = false
                        continue
                    }
                    '[' -> {
                        val closeIdx = findEscapedClose(markdown, i + 2, ']')
                        if (closeIdx >= 0) {
                            val latex = markdown.substring(i + 2, closeIdx).trim()
                            if (latex.isNotEmpty()) {
                                val raw = markdown.substring(i, closeIdx + 2)
                                val inTable = isTableRowLine(markdown, i)
                                val inContainer = inTable || isInsideMarkdownContainerLine(markdown, i)
                                emitPlaceholder(out, segments, tokenPrefix, latex, raw, isDisplay = true, standaloneParagraph = !inContainer, inTable = inTable)
                                i = closeIdx + 2
                                atLineStart = false
                                continue
                            }
                        }
                    }
                    '(' -> {
                        val closeIdx = findEscapedClose(markdown, i + 2, ')', abortOnBlankLine = true)
                        if (closeIdx >= 0) {
                            val latex = markdown.substring(i + 2, closeIdx).trim()
                            if (latex.isNotEmpty()) {
                                val raw = markdown.substring(i, closeIdx + 2)
                                val inTable = isTableRowLine(markdown, i)
                                emitPlaceholder(out, segments, tokenPrefix, latex, raw, isDisplay = false, standaloneParagraph = false, inTable = inTable)
                                i = closeIdx + 2
                                atLineStart = false
                                continue
                            }
                        }
                    }
                }
            }

            // Display math `$$...$$`
            if (ch == '$' && i + 1 < n && markdown[i + 1] == '$') {
                val closeIdx = findDoubleDollarClose(markdown, i + 2)
                if (closeIdx >= 0) {
                    val latex = markdown.substring(i + 2, closeIdx).trim()
                    if (latex.isNotEmpty()) {
                        val raw = markdown.substring(i, closeIdx + 2)
                        val inTable = isTableRowLine(markdown, i)
                        val inContainer = inTable || isInsideMarkdownContainerLine(markdown, i)
                        emitPlaceholder(out, segments, tokenPrefix, latex, raw, isDisplay = true, standaloneParagraph = !inContainer, inTable = inTable)
                        i = closeIdx + 2
                        atLineStart = false
                        continue
                    }
                }
                // Empty `$$` or unclosed `$$`: emit literally.
                out.append("$$")
                i += 2
                atLineStart = false
                continue
            }

            // Currency-safe inline math `$...$`
            if (ch == '$') {
                val closeIdx = findSingleDollarClose(markdown, i + 1)
                if (closeIdx >= 0) {
                    val latex = markdown.substring(i + 1, closeIdx)
                    if (latex.isNotBlank()) {
                        val raw = markdown.substring(i, closeIdx + 1)
                        val inTable = isTableRowLine(markdown, i)
                        emitPlaceholder(out, segments, tokenPrefix, latex, raw, isDisplay = false, standaloneParagraph = false, inTable = inTable)
                        i = closeIdx + 1
                        atLineStart = false
                        continue
                    }
                }
            }

            out.append(ch)
            i++
            atLineStart = false
        }

        if (segments.isEmpty()) {
            return ExtractedMarkdown(markdown, emptyList(), "")
        }
        return ExtractedMarkdown(out.toString(), segments, tokenPrefix)
    }

    private fun emitPlaceholder(
        out: StringBuilder,
        segments: MutableList<MathSegment>,
        tokenPrefix: String,
        latex: String,
        rawSource: String,
        isDisplay: Boolean,
        standaloneParagraph: Boolean,
        inTable: Boolean,
    ) {
        val id = segments.size
        segments.add(
            MathSegment(
                id = id,
                latex = latex,
                rawSource = rawSource,
                isDisplay = isDisplay,
                standaloneParagraph = standaloneParagraph,
                inTable = inTable,
            )
        )
        val token = buildToken(tokenPrefix, id)
        if (standaloneParagraph) {
            ensureParagraphBreakBefore(out)
            out.append(token)
            out.append("\n\n")
        } else {
            out.append(token)
        }
    }

    private fun ensureParagraphBreakBefore(out: StringBuilder) {
        if (out.isEmpty()) return
        var trailingNewlines = 0
        var idx = out.length - 1
        while (idx >= 0 && (out[idx] == '\n' || out[idx] == '\r')) {
            if (out[idx] == '\n') trailingNewlines++
            idx--
        }
        if (trailingNewlines == 0) {
            out.append("\n\n")
        } else if (trailingNewlines == 1) {
            out.append('\n')
        }
    }

    private fun chooseCollisionFreePrefix(markdown: String): String {
        var prefix = "$SENTINEL_OPEN$BASE_TAG:"
        var nonce = 0
        while (markdown.contains(prefix)) {
            nonce++
            prefix = "$SENTINEL_OPEN${BASE_TAG}${nonce}:"
        }
        return prefix
    }

    /**
     * Matches up to 3 leading spaces followed by >= 3 backticks or tildes.
     * Returns Triple(fenceChar, fenceLen, offsetAfterFence) or null.
     */
    private fun matchFenceAtLineStart(s: String, lineStart: Int): Triple<Char, Int, Int>? {
        val n = s.length
        var p = lineStart
        var spaces = 0
        while (p < n && s[p] == ' ' && spaces < 3) {
            spaces++
            p++
        }
        if (p >= n) return null
        val fc = s[p]
        if (fc != '`' && fc != '~') return null
        val end = skipSameChar(s, p, fc)
        val len = end - p
        if (len < 3) return null
        // Backtick info string cannot itself contain backticks (CommonMark §4.5).
        if (fc == '`') {
            val lineEnd = findLineEnd(s, end)
            for (k in end until lineEnd) {
                if (s[k] == '`') return null
            }
        }
        return Triple(fc, len, end - lineStart)
    }

    private fun skipSameChar(s: String, start: Int, target: Char): Int {
        var p = start
        while (p < s.length && s[p] == target) p++
        return p
    }

    private fun findLineEnd(s: String, start: Int): Int {
        var p = start
        while (p < s.length && s[p] != '\n') p++
        return p
    }

    private fun isBlankRange(s: String, start: Int, end: Int): Boolean {
        for (k in start until end) {
            val c = s[k]
            if (c != ' ' && c != '\t' && c != '\r') return false
        }
        return true
    }

    private fun isBlankLineAt(s: String, p: Int): Boolean {
        if (s[p] != '\n') return false
        val n = s.length
        var q = p + 1
        while (q < n && (s[q] == ' ' || s[q] == '\t' || s[q] == '\r')) q++
        return q < n && s[q] == '\n'
    }

    private fun findInlineCodeClose(s: String, start: Int, tickCount: Int): Int {
        val n = s.length
        var p = start
        while (p < n) {
            if (isBlankLineAt(s, p)) {
                return -1
            }
            if (s[p] == '`') {
                val end = skipSameChar(s, p, '`')
                if (end - p == tickCount) {
                    return end
                }
                p = end
                continue
            }
            p++
        }
        return -1
    }

    private fun findDoubleDollarClose(s: String, start: Int): Int {
        val n = s.length
        var p = start
        while (p + 1 < n) {
            if (s[p] == '\\') {
                p += 2
                continue
            }
            if (s[p] == '$' && s[p + 1] == '$') {
                return p
            }
            p++
        }
        return -1
    }

    private fun findEscapedClose(
        s: String,
        start: Int,
        closeChar: Char,
        abortOnBlankLine: Boolean = false,
    ): Int {
        val n = s.length
        var p = start
        while (p + 1 < n) {
            if (abortOnBlankLine && isBlankLineAt(s, p)) {
                return -1
            }
            if (s[p] == '\\') {
                if (s[p + 1] == closeChar) {
                    return p
                }
                p += 2
                continue
            }
            p++
        }
        return -1
    }

    /**
     * Currency-safe single-line `$...$` matcher:
     * - Opening `$` cannot be followed by whitespace or `$`.
     * - Closing `$` cannot be preceded by whitespace or unescaped `\`.
     * - An unescaped `$` preceded by whitespace aborts the candidate immediately
     *   (so `"$5 when $x > 0$"` rejects `$5` and still matches `$x > 0$`).
     * - Closing `$` cannot be immediately followed by an ASCII digit (`$5 and $10`).
     * - Does not span newlines (prevents stray `$5` from pairing across lines).
     */
    private fun findSingleDollarClose(s: String, start: Int): Int {
        val n = s.length
        if (start >= n) return -1
        val first = s[start]
        if (first == ' ' || first == '\t' || first == '\n' || first == '\r' || first == '$') {
            return -1
        }
        var p = start
        while (p < n) {
            val c = s[p]
            if (c == '\n' || c == '\r') return -1
            if (c == '\\') {
                p += 2
                continue
            }
            if (c == '$') {
                // Reject `$$` inside inline scan
                if (p + 1 < n && s[p + 1] == '$') return -1
                val prev = s[p - 1]
                if (prev == ' ' || prev == '\t') {
                    return -1
                }
                if (p + 1 < n && s[p + 1] in '0'..'9') {
                    return -1
                }
                return p
            }
            p++
        }
        return -1
    }

    private fun isTableRowLine(s: String, index: Int): Boolean {
        var lineStart = index
        while (lineStart > 0 && s[lineStart - 1] != '\n') lineStart--
        var lineEnd = index
        while (lineEnd < s.length && s[lineEnd] != '\n') lineEnd++
        var p = lineStart
        while (p < lineEnd && (s[p] == ' ' || s[p] == '\t')) p++
        if (p >= lineEnd) return false
        if (s[p] == '|') return true
        var pipes = 0
        for (k in p until lineEnd) {
            if (s[k] == '|' && (k == p || s[k - 1] != '\\')) {
                pipes++
                if (pipes >= 2) return true
            }
        }
        return false
    }

    /**
     * Returns true when `index` lies inside a Markdown container line (blockquote,
     * heading, or list item) where injecting `\n\n` around display math would break
     * the enclosing Markdown block structure.
     */
    private fun isInsideMarkdownContainerLine(s: String, index: Int): Boolean {
        var lineStart = index
        while (lineStart > 0 && s[lineStart - 1] != '\n') lineStart--
        var lineEnd = index
        while (lineEnd < s.length && s[lineEnd] != '\n') lineEnd++
        var p = lineStart
        while (p < lineEnd && (s[p] == ' ' || s[p] == '\t')) p++
        if (p >= lineEnd) return false

        val first = s[p]
        if (first == '>' || first == '#') return true
        if ((first == '-' || first == '*' || first == '+') && p + 1 < lineEnd && (s[p + 1] == ' ' || s[p + 1] == '\t')) {
            return true
        }
        if (first in '0'..'9') {
            var q = p
            while (q < lineEnd && s[q] in '0'..'9') q++
            if (q < lineEnd && (s[q] == '.' || s[q] == ')') && q + 1 < lineEnd && (s[q + 1] == ' ' || s[q + 1] == '\t')) {
                return true
            }
        }
        return false
    }
}
