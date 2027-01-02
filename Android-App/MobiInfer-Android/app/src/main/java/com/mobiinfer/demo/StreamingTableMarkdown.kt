package com.mobiinfer.demo

/**
 * Decides how to render streaming assistant Markdown when GFM tables appear so
 * committed table rows stay completely steady in the Markwon `TablePlugin`
 * view while unfinished lines stream live in a separate plain `TextView`.
 *
 * Pure Kotlin (no Android framework dependencies) for direct JVM unit testing.
 */
object StreamingTableMarkdown {

    data class RenderPlan(
        val committedText: String,
        val pendingTailText: String?,
        val useTablePlugin: Boolean,
    )

    /**
     * Computes the Markdown text split and renderer selection for [normalizedText].
     *
     * - When [isGenerating] is `false`, always returns `committedText = normalizedText`,
     *   `pendingTailText = null`, and `useTablePlugin = true` so completed or
     *   cancelled messages render completely in a single view.
     * - While [isGenerating] is `true`:
     *   1. Ignores pipe characters inside fenced code blocks (`` ``` `` / `~~~`).
     *   2. Keeps `useTablePlugin = false` and `pendingTailText = null` until at
     *      least one complete GFM table header + matching delimiter row is
     *      committed by `\n`.
     *   3. Once a committed table exists, enables `useTablePlugin = true` and
     *      splits at the last `\n`:
     *      - `committedText` holds all completed lines up to the last `\n`
     *        (trimmed of trailing `\r`/`\n`), remaining strictly invariant
     *        while tokens stream mid-line so Markwon's `TablePlugin` only
     *        re-renders once per newline (eliminating mid-line table twitching).
     *      - `pendingTailText` holds the non-blank unfinished line after the
     *        last `\n` so every token displays live in a sibling plain
     *        `TextView` with zero swallowed characters and snaps into
     *        `committedText` the instant `\n` arrives.
     */
    fun plan(normalizedText: String, isGenerating: Boolean): RenderPlan {
        if (!isGenerating) {
            return RenderPlan(
                committedText = normalizedText,
                pendingTailText = null,
                useTablePlugin = true,
            )
        }
        val lastNewline = normalizedText.lastIndexOf('\n')
        if (lastNewline < 0) {
            return RenderPlan(
                committedText = normalizedText,
                pendingTailText = null,
                useTablePlugin = false,
            )
        }
        if ('|' !in normalizedText) {
            // A GFM table candidate needs at least one unescaped pipe. Plain prose
            // and code are the common case; avoid the line-by-line table scan.
            return RenderPlan(
                committedText = normalizedText,
                pendingTailText = null,
                useTablePlugin = false,
            )
        }

        var hasCommittedTable = false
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
                prevHeaderCols = 0
                continue
            }

            val opener = parseOpeningFence(line)
            if (opener != null) {
                inFence = true
                fenceChar = opener.first
                fenceLen = opener.second
                prevHeaderCols = 0
                continue
            }

            val trimmed = line.trim()
            if (trimmed.isEmpty()) {
                prevHeaderCols = 0
                continue
            }

            if (prevHeaderCols > 0) {
                val delimCols = parseGfmDelimiterColumns(trimmed)
                if (delimCols > 0 && delimCols == prevHeaderCols) {
                    hasCommittedTable = true
                    break
                }
            }

            prevHeaderCols = candidateHeaderColumns(trimmed)
        }

        if (!hasCommittedTable) {
            return RenderPlan(
                committedText = normalizedText,
                pendingTailText = null,
                useTablePlugin = false,
            )
        }

        val committed = normalizedText.substring(0, lastNewline + 1).trimEnd('\r', '\n')
        val tail = normalizedText.substring(lastNewline + 1)
        return RenderPlan(
            committedText = committed,
            pendingTailText = tail.takeIf { it.isNotBlank() },
            useTablePlugin = true,
        )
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
}
