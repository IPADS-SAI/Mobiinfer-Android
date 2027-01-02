package com.mobiinfer.demo.math

import org.commonmark.node.AbstractVisitor
import org.commonmark.node.Code
import org.commonmark.node.FencedCodeBlock
import org.commonmark.node.IndentedCodeBlock
import org.commonmark.parser.Parser
import java.util.BitSet

/**
 * Extracts LaTeX math segments from Markdown BEFORE CommonMark parsing so that
 * Markdown emphasis (`_`, `*`), line-break/escape rules (`\\`, `\[`, `\]`, `\(`,
 * `\)`, `\{`, `\}`), and tables do not corrupt LaTeX syntax.
 *
 * Supported delimiters (outside code blocks and inline code spans):
 * - Display math: `$$...$$` and `\[...\]` (single-line or multi-line)
 * - Inline math:  `\(...\)` and currency-safe `$...$`
 */
internal object MarkdownMathExtractor {

    private const val SENTINEL_OPEN = '\uE000'
    private const val SENTINEL_CLOSE = '\uE001'
    private const val BASE_TAG = "MBM"
    private val codeParser by lazy { Parser.builder().build() }
    private val mathDelimiter = Regex("""\$|\\[()\[\]]""")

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
        val codeDelimiters = findCodeDelimiters(markdown, tokenPrefix)
        val segments = ArrayList<MathSegment>()
        val out = StringBuilder(markdown.length + 32)

        val n = markdown.length
        var i = 0
        fun closesOutsideCode(close: Int): Boolean {
            if (close < 0) return false
            val nextCode = codeDelimiters.nextSetBit(i)
            return nextCode < 0 || nextCode > close
        }
        while (i < n) {
            val ch = markdown[i]
            if (codeDelimiters[i]) {
                out.append(ch)
                i++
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
                        continue
                    }
                    '$' -> {
                        // Escaped currency dollar `\$`: leave for CommonMark to unescape.
                        out.append("\\$")
                        i += 2
                        continue
                    }
                    '[' -> {
                        val closeIdx = findEscapedClose(markdown, i + 2, ']')
                        if (closesOutsideCode(closeIdx)) {
                            val latex = markdown.substring(i + 2, closeIdx).trim()
                            if (latex.isNotEmpty()) {
                                val raw = markdown.substring(i, closeIdx + 2)
                                val inTable = isTableRowLine(markdown, i, i + raw.length)
                                val inContainer = inTable || isInsideMarkdownContainerLine(markdown, i)
                                emitPlaceholder(out, segments, tokenPrefix, latex, raw, isDisplay = true, standaloneParagraph = !inContainer, inTable = inTable)
                                i = closeIdx + 2
                                continue
                            }
                        }
                    }
                    '(' -> {
                        val closeIdx = findEscapedClose(markdown, i + 2, ')', abortOnBlankLine = true)
                        if (closesOutsideCode(closeIdx)) {
                            val latex = markdown.substring(i + 2, closeIdx).trim()
                            if (latex.isNotEmpty()) {
                                val raw = markdown.substring(i, closeIdx + 2)
                                val inTable = isTableRowLine(markdown, i, i + raw.length)
                                emitPlaceholder(out, segments, tokenPrefix, latex, raw, isDisplay = false, standaloneParagraph = false, inTable = inTable)
                                i = closeIdx + 2
                                continue
                            }
                        }
                    }
                }
            }

            // Display math `$$...$$`
            if (ch == '$' && i + 1 < n && markdown[i + 1] == '$') {
                val closeIdx = findDoubleDollarClose(markdown, i + 2)
                if (closesOutsideCode(closeIdx)) {
                    val latex = markdown.substring(i + 2, closeIdx).trim()
                    if (latex.isNotEmpty()) {
                        val raw = markdown.substring(i, closeIdx + 2)
                        val inTable = isTableRowLine(markdown, i, i + raw.length)
                        val inContainer = inTable || isInsideMarkdownContainerLine(markdown, i)
                        emitPlaceholder(out, segments, tokenPrefix, latex, raw, isDisplay = true, standaloneParagraph = !inContainer, inTable = inTable)
                        i = closeIdx + 2
                        continue
                    }
                }
                // Empty `$$` or unclosed `$$`: emit literally.
                out.append("$$")
                i += 2
                continue
            }

            // Currency-safe inline math `$...$`
            if (ch == '$') {
                val closeIdx = findSingleDollarClose(markdown, i + 1)
                if (closesOutsideCode(closeIdx)) {
                    val latex = markdown.substring(i + 1, closeIdx)
                    if (latex.isNotBlank()) {
                        val raw = markdown.substring(i, closeIdx + 1)
                        val inTable = isTableRowLine(markdown, i, i + raw.length)
                        emitPlaceholder(out, segments, tokenPrefix, latex, raw, isDisplay = false, standaloneParagraph = false, inTable = inTable)
                        i = closeIdx + 1
                        continue
                    }
                }
            }

            out.append(ch)
            i++
        }

        if (segments.isEmpty()) {
            return ExtractedMarkdown(markdown, emptyList(), "")
        }
        return ExtractedMarkdown(out.toString(), segments, tokenPrefix)
    }

    /**
     * CommonMark 0.13 has no source spans. Tag possible math delimiters in a
     * temporary parse and recover their original offsets from code literals.
     * Tags follow the delimiter, so code fences, indentation and backtick runs
     * stay intact. Only the original source is used for output and LaTeX.
     */
    private fun findCodeDelimiters(markdown: String, prefix: String): BitSet {
        val offsets = BitSet()
        if (!markdown.contains('`') && !markdown.contains("~~~") &&
            !markdown.contains("    ") && !markdown.contains('\t')
        ) return offsets
        if (!mathDelimiter.containsMatchIn(markdown)) return offsets

        val tagged = mathDelimiter.replace(markdown) {
            it.value + buildToken(prefix, it.range.first)
        }
        val marker = Regex(Regex.escape(prefix) + "([0-9]+)" + SENTINEL_CLOSE)
        fun collect(literal: String) {
            for (match in marker.findAll(literal)) {
                val offset = match.groupValues[1].toIntOrNull() ?: continue
                if (offset in markdown.indices) offsets.set(offset)
            }
        }
        codeParser.parse(tagged).accept(object : AbstractVisitor() {
            override fun visit(code: Code) { collect(code.literal) }
            override fun visit(code: IndentedCodeBlock) { collect(code.literal) }
            override fun visit(code: FencedCodeBlock) {
                collect(code.info)
                collect(code.literal)
            }
        })
        return offsets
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

    private fun isBlankLineAt(s: String, p: Int): Boolean {
        if (s[p] != '\n') return false
        val n = s.length
        var q = p + 1
        while (q < n && (s[q] == ' ' || s[q] == '\t' || s[q] == '\r')) q++
        return q < n && s[q] == '\n'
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

    /** Pipes inside the candidate math span `[mathStart, mathEnd)` (e.g. `|x|`, `P(A|B)`) are not cell separators. */
    private fun isTableRowLine(s: String, index: Int, mathEnd: Int): Boolean {
        var lineStart = index
        while (lineStart > 0 && s[lineStart - 1] != '\n') lineStart--
        var lineEnd = index
        while (lineEnd < s.length && s[lineEnd] != '\n') lineEnd++
        var p = lineStart
        while (p < lineEnd && (s[p] == ' ' || s[p] == '\t')) p++
        if (p >= lineEnd) return false
        if (s[p] == '|') return true
        // A GFM table (header, delimiter row, body rows) splits on every pipe, math or not.
        if (isInGfmTableBlock(s, lineStart, lineEnd)) return true
        var pipes = 0
        for (k in p until lineEnd) {
            if (k in index until mathEnd) continue
            if (s[k] == '|' && (k == p || s[k - 1] != '\\')) {
                pipes++
                if (pipes >= 2) return true
            }
        }
        return false
    }

    private val gfmDelimiterRow = Regex("""^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$|^\s*\|\s*:?-+:?\s*\|\s*$""")

    /** True when the line belongs to a run of pipe lines that contains a GFM delimiter row. */
    private fun isInGfmTableBlock(s: String, lineStart: Int, lineEnd: Int): Boolean {
        fun isDelimiter(a: Int, b: Int) = gfmDelimiterRow.matches(s.substring(a, b))
        if (isDelimiter(lineStart, lineEnd)) return true
        // Walk up through the contiguous lines that contain a pipe.
        var end = lineStart - 1
        while (end > 0) {
            var start = end
            while (start > 0 && s[start - 1] != '\n') start--
            if (s.indexOf('|', start).let { it < 0 || it >= end }) break
            if (isDelimiter(start, end)) return true
            end = start - 1
        }
        // The header row sits directly above its delimiter row.
        if (lineEnd < s.length) {
            val nextStart = lineEnd + 1
            var nextEnd = nextStart
            while (nextEnd < s.length && s[nextEnd] != '\n') nextEnd++
            if (isDelimiter(nextStart, nextEnd)) return true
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
