package com.mobiinfer.demo

/**
 * Decides how to render streaming assistant Markdown when GFM tables appear so
 * tables render progressively row-by-row on every committed newline (`\n`)
 * without mid-row column-width twitching.
 *
 * Pure Kotlin (no Android framework dependencies) for direct JVM unit testing.
 */
object StreamingTableMarkdown {

    data class RenderPlan(
        val renderText: String,
        val useTablePlugin: Boolean,
    )

    // Zero-width space prefixed to a detached pending line after a blank line
    // so CommonMark/Markwon always parses it as plain paragraph text rather
    // than a table row, thematic break (`---`), setext heading, list, or
    // blockquote until `\n` commits the line.
    internal const val PENDING_LINE_GUARD = "\u200B"

    /**
     * Computes the Markdown text and renderer selection for [normalizedText].
     *
     * - When [isGenerating] is `false`, always returns the full [normalizedText]
     *   with `useTablePlugin = true` so completed or cancelled messages never
     *   drop trailing characters or leave preview guards behind.
     * - While [isGenerating] is `true`:
     *   1. Ignores pipe characters inside fenced code blocks (`` ``` `` / `~~~`).
     *   2. Keeps `useTablePlugin = false` until at least one complete GFM table
     *      header + matching delimiter row is committed by `\n`.
     *   3. Once a committed table exists, enables `useTablePlugin = true`. If
     *      the active trailing non-blank line is still mid-row inside a table
     *      (or a partial delimiter line of a subsequent table) without a
     *      terminating `\n`, keeps the committed table(s) up to the last `\n`
     *      intact and appends the live trailing line after a blank line with a
     *      [PENDING_LINE_GUARD] prefix. Every character streams visibly as
     *      plain text right below the table without mid-row column twitching or
     *      swallowing text, and snaps into the rendered table the instant `\n`
     *      arrives. Once the table closes (e.g., blank line + trailing prose),
     *      full [normalizedText] streams live while the rendered table stays
     *      intact above it.
     */
    fun plan(normalizedText: String, isGenerating: Boolean): RenderPlan {
        if (!isGenerating) {
            return RenderPlan(renderText = normalizedText, useTablePlugin = true)
        }
        val lastNewline = normalizedText.lastIndexOf('\n')
        if (lastNewline < 0) {
            return RenderPlan(renderText = normalizedText, useTablePlugin = false)
        }

        var hasCommittedTable = false
        var inTable = false
        var prevHeaderCols = 0

        var inFence = false
        var fenceChar = '\u0000'
        var fenceLen = 0

        var lineStart = 0
        while (lineStart <= lastNewline) {
            val nl = normalizedText.indexOf('\n', lineStart)
            if (nl < 0 || nl > lastNewline) break
            val lineEnd = if (nl > lineStart && normalizedText[nl - 1] == '\r') nl - 1 else nl
            val line = normalizedText.substring(lineStart, lineEnd)
            lineStart = nl + 1

            if (inFence) {
                if (isClosingFence(line, fenceChar, fenceLen)) {
                    inFence = false
                    fenceChar = '\u0000'
                    fenceLen = 0
                }
                inTable = false
                prevHeaderCols = 0
                continue
            }

            val opener = parseOpeningFence(line)
            if (opener != null) {
                inFence = true
                fenceChar = opener.first
                fenceLen = opener.second
                inTable = false
                prevHeaderCols = 0
                continue
            }

            val trimmed = line.trim()
            if (trimmed.isEmpty()) {
                inTable = false
                prevHeaderCols = 0
                continue
            }

            if (inTable) {
                if (isBlockInterruptingLine(trimmed) || !containsUnescapedPipe(trimmed)) {
                    inTable = false
                    prevHeaderCols = candidateHeaderColumns(trimmed)
                } else {
                    prevHeaderCols = 0
                }
                continue
            }

            if (prevHeaderCols > 0) {
                val delimCols = parseGfmDelimiterColumns(trimmed)
                if (delimCols > 0 && delimCols == prevHeaderCols) {
                    hasCommittedTable = true
                    inTable = true
                    prevHeaderCols = 0
                    continue
                }
            }

            prevHeaderCols = candidateHeaderColumns(trimmed)
        }

        if (!hasCommittedTable) {
            return RenderPlan(renderText = normalizedText, useTablePlugin = false)
        }

        val hasTrailingPartial = lastNewline < normalizedText.length - 1
        if (!hasTrailingPartial) {
            return RenderPlan(renderText = normalizedText, useTablePlugin = true)
        }

        val trailing = normalizedText.substring(lastNewline + 1)
        if (trailing.isBlank()) {
            return RenderPlan(renderText = normalizedText, useTablePlugin = true)
        }

        val shouldDetachPendingLine =
            (!inFence && inTable) ||
                (!inFence && prevHeaderCols > 0 && isPotentialDelimiterPrefix(trailing))

        return if (shouldDetachPendingLine) {
            val prefix = normalizedText.substring(0, lastNewline + 1)
            RenderPlan(
                renderText = "$prefix\n$PENDING_LINE_GUARD$trailing",
                useTablePlugin = true,
            )
        } else {
            RenderPlan(renderText = normalizedText, useTablePlugin = true)
        }
    }

    private fun parseOpeningFence(line: String): Pair<Char, Int>? {
        var i = 0
        while (i < line.length && i < 3 && line[i] == ' ') i++
        if (i >= line.length) return null
        val ch = line[i]
        if (ch != '`' && ch != '~') return null
        var count = 0
        while (i + count < line.length && line[i + count] == ch) count++
        if (count < 3) return null
        // CommonMark: backtick fence info string cannot contain backticks.
        if (ch == '`') {
            for (j in (i + count) until line.length) {
                if (line[j] == '`') return null
            }
        }
        return ch to count
    }

    private fun isClosingFence(line: String, fenceChar: Char, fenceLen: Int): Boolean {
        var i = 0
        while (i < line.length && i < 3 && line[i] == ' ') i++
        var count = 0
        while (i + count < line.length && line[i + count] == fenceChar) count++
        if (count < fenceLen) return false
        for (j in (i + count) until line.length) {
            if (line[j] != ' ' && line[j] != '\t') return false
        }
        return true
    }

    private fun isBlockInterruptingLine(trimmed: String): Boolean {
        if (trimmed.isEmpty()) return true
        val c = trimmed[0]
        if (c == '>') return true
        if (c == '#') {
            var hashes = 0
            while (hashes < trimmed.length && hashes < 6 && trimmed[hashes] == '#') hashes++
            if (hashes == trimmed.length || trimmed[hashes] == ' ' || trimmed[hashes] == '\t') {
                return true
            }
        }
        if ((c == '-' || c == '*' || c == '+') && trimmed.length >= 2 &&
            (trimmed[1] == ' ' || trimmed[1] == '\t')
        ) {
            return true
        }
        if (c.isDigit()) {
            var d = 0
            while (d < trimmed.length && d < 9 && trimmed[d].isDigit()) d++
            if (d < trimmed.length - 1 &&
                (trimmed[d] == '.' || trimmed[d] == ')') &&
                (trimmed[d + 1] == ' ' || trimmed[d + 1] == '\t')
            ) {
                return true
            }
        }
        return false
    }

    private fun containsUnescapedPipe(s: String): Boolean {
        var escaped = false
        for (i in 0 until s.length) {
            val ch = s[i]
            if (escaped) {
                escaped = false
            } else if (ch == '\\') {
                escaped = true
            } else if (ch == '|') {
                return true
            }
        }
        return false
    }

    /**
     * Returns the column count if [trimmed] is a valid GFM table header
     * candidate (contains at least one unescaped pipe and is not a block
     * container opener), or `0` otherwise.
     */
    internal fun candidateHeaderColumns(trimmed: String): Int {
        if (trimmed.isEmpty() || isBlockInterruptingLine(trimmed)) return 0
        if (!containsUnescapedPipe(trimmed)) return 0
        return countUnescapedPipeCells(trimmed)
    }

    /**
     * Returns the column count if [trimmed] is a valid GFM table delimiter row
     * (e.g. `|---|---|`, `--- | :---: | ---:`), or `0` otherwise.
     */
    internal fun parseGfmDelimiterColumns(trimmed: String): Int {
        if (trimmed.isEmpty() || !trimmed.contains('|') || !trimmed.contains('-')) return 0
        var start = 0
        var end = trimmed.length
        if (trimmed[start] == '|') start++
        if (end > start && trimmed[end - 1] == '|') end--
        if (start >= end) return 0

        var cols = 0
        var cellStart = start
        while (cellStart <= end) {
            val sep = trimmed.indexOf('|', cellStart)
            val cellEnd = if (sep < 0 || sep > end) end else sep
            if (!isValidDelimiterCell(trimmed, cellStart, cellEnd)) return 0
            cols++
            if (sep < 0 || sep >= end) break
            cellStart = sep + 1
        }
        return cols
    }

    private fun isValidDelimiterCell(s: String, start: Int, end: Int): Boolean {
        var i = start
        var j = end
        while (i < j && (s[i] == ' ' || s[i] == '\t')) i++
        while (j > i && (s[j - 1] == ' ' || s[j - 1] == '\t')) j--
        if (i >= j) return false
        if (s[i] == ':') i++
        if (j > i && s[j - 1] == ':') j--
        if (i >= j) return false
        for (k in i until j) {
            if (s[k] != '-') return false
        }
        return true
    }

    private fun countUnescapedPipeCells(trimmed: String): Int {
        var start = 0
        var end = trimmed.length
        if (trimmed[start] == '|') start++
        if (end > start && trimmed[end - 1] == '|' && !isCharEscaped(trimmed, end - 1)) {
            end--
        }
        if (start >= end) return 0
        var cols = 1
        var escaped = false
        for (i in start until end) {
            val ch = trimmed[i]
            if (escaped) {
                escaped = false
            } else if (ch == '\\') {
                escaped = true
            } else if (ch == '|') {
                cols++
            }
        }
        return cols
    }

    private fun isCharEscaped(s: String, index: Int): Boolean {
        var backslashes = 0
        var i = index - 1
        while (i >= 0 && s[i] == '\\') {
            backslashes++
            i--
        }
        return (backslashes and 1) == 1
    }

    private fun isPotentialDelimiterPrefix(trailing: String): Boolean {
        val trimmed = trailing.trim()
        if (trimmed.isEmpty()) return false
        for (i in 0 until trimmed.length) {
            val ch = trimmed[i]
            if (ch != '|' && ch != '-' && ch != ':' && ch != ' ' && ch != '\t') {
                return false
            }
        }
        return true
    }
}
