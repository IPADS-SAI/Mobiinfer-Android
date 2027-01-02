package com.mobiinfer.demo.tools

/**
 * Pure-Kotlin HTML-to-readable-text extractor designed for offline-safe,
 * zero-dependency on-device web reading.
 *
 * Properties:
 * - Strictly O(N) linear single-pass scanner (zero regex backtracking).
 * - Extracts the first document `<title>` outside ignored containers (`<svg>`,
 *   `<script>`, `<style>`, `<noscript>`, `<iframe>`, comments).
 * - Strips `<script>`, `<style>`, `<noscript>`, `<svg>`, `<iframe>`, and
 *   `<!-- ... -->` comment blocks cleanly, including nested `<svg>`/`<noscript>`/
 *   `<iframe>` and malformed unclosed blocks.
 * - Converts block-level HTML tags (`p`, `br`, `div`, `li`, `h1..h6`, `tr`,
 *   etc.) into clean newlines, collapses excessive whitespace, and decodes
 *   standard named, decimal, and hexadecimal HTML entities with Unicode scalar
 *   and control-character validation.
 * - Enforces bounded input and output character caps cleanly without splitting
 *   UTF-16 surrogate pairs.
 */
object HtmlReadabilityExtractor {

    const val DEFAULT_MAX_INPUT_CHARS: Int = 2 * 1024 * 1024
    const val DEFAULT_MAX_OUTPUT_CHARS: Int = 8_000
    const val MIN_PRIMARY_CONTENT_CHARS: Int = 200

    private const val MAX_ENTITY_SCAN_LEN: Int = 12
    private const val MAX_TITLE_CHARS: Int = 512

    // Raw-text containers whose bodies are skipped verbatim until matching </tag>.
    private val RAW_SKIP_TAGS: Set<String> = setOf("script", "style")

    // Nestable containers whose entire subtrees are always ignored.
    private val NESTABLE_SKIP_TAGS: Set<String> = setOf("noscript", "svg", "iframe", "template")

    // Non-main boilerplate containers ignored when outside <main> and <article>.
    private val BOILERPLATE_SKIP_TAGS: Set<String> = setOf("nav", "footer", "aside")

    // Block-level tags that produce newline boundaries.
    private val BLOCK_TAGS: Set<String> = setOf(
        "address", "article", "aside", "blockquote", "br", "caption", "dd",
        "details", "dialog", "div", "dl", "dt", "fieldset", "figcaption",
        "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6",
        "header", "hr", "li", "main", "nav", "ol", "p", "pre", "section",
        "summary", "table", "tbody", "tfoot", "thead", "tr", "ul",
    )

    // Inline table cell boundaries that warrant a single space separator.
    private val CELL_TAGS: Set<String> = setOf("td", "th")

    private val NAMED_ENTITIES: Map<String, String> = mapOf(
        "amp" to "&",
        "lt" to "<",
        "gt" to ">",
        "quot" to "\"",
        "apos" to "'",
        "nbsp" to " ",
        "ndash" to "\u2013",
        "mdash" to "\u2014",
        "hellip" to "\u2026",
        "lsquo" to "\u2018",
        "rsquo" to "\u2019",
        "ldquo" to "\u201C",
        "rdquo" to "\u201D",
        "copy" to "\u00A9",
        "reg" to "\u00AE",
        "trade" to "\u2122",
        "bull" to "\u2022",
        "middot" to "\u00B7",
    )

    data class ExtractedHtml(
        val title: String?,
        val text: String,
        val wasTruncated: Boolean,
    ) {
        /**
         * Formats [title] (when present) and [text] into a single readable string
         * capped at [maxChars].
         */
        fun toReadableText(maxChars: Int = DEFAULT_MAX_OUTPUT_CHARS): String {
            require(maxChars >= 0) { "maxChars must be non-negative, got $maxChars" }
            if (maxChars == 0) return ""
            val combined = when {
                title.isNullOrBlank() -> text
                text.isBlank() -> title
                else -> "$title\n\n$text"
            }
            return truncateSurrogateSafe(combined, maxChars)
        }
    }

    /**
     * Extracts readable plain text and optional `<title>` from [html].
     */
    fun extract(
        html: String,
        maxInputChars: Int = DEFAULT_MAX_INPUT_CHARS,
        maxOutputChars: Int = DEFAULT_MAX_OUTPUT_CHARS,
    ): ExtractedHtml {
        require(maxInputChars >= 0) { "maxInputChars must be non-negative, got $maxInputChars" }
        require(maxOutputChars >= 0) { "maxOutputChars must be non-negative, got $maxOutputChars" }

        if (html.isEmpty()) {
            return ExtractedHtml(title = null, text = "", wasTruncated = false)
        }

        val inputClipped = html.length > maxInputChars
        val limit = minOf(html.length, maxInputChars)
        val fullOut = OutputAccumulator(maxOutputChars)
        val mainOut = OutputAccumulator(maxOutputChars)
        val articleOut = OutputAccumulator(maxOutputChars)
        val titleAcc = TitleAccumulator()
        var titleCaptured = false
        var inTitle = false
        var nestableSkipTag: String? = null
        var nestableSkipDepth = 0
        var boilerplateSkipTag: String? = null
        var boilerplateSkipDepth = 0
        var mainDepth = 0
        var articleDepth = 0
        var preDepth = 0

        fun appendVisibleChar(ch: Char) {
            val pre = preDepth > 0
            fullOut.appendChar(ch, pre)
            if (mainDepth > 0) mainOut.appendChar(ch, pre)
            if (articleDepth > 0) articleOut.appendChar(ch, pre)
        }

        fun appendVisibleText(text: String) {
            for (ch in text) appendVisibleChar(ch)
        }

        fun appendVisibleNewlineBoundary() {
            fullOut.appendNewlineBoundary()
            if (mainDepth > 0) mainOut.appendNewlineBoundary()
            if (articleDepth > 0) articleOut.appendNewlineBoundary()
        }

        fun appendVisibleSpaceBoundary() {
            fullOut.appendSpaceBoundary()
            if (mainDepth > 0) mainOut.appendSpaceBoundary()
            if (articleDepth > 0) articleOut.appendSpaceBoundary()
        }

        var i = 0
        while (i < limit) {
            if (articleOut.isTruncated && (titleCaptured || !inTitle)) {
                break
            }

            val ch = html[i]
            if (ch == '<') {
                // HTML comment: <!-- ... -->
                if (startsWithAt(html, i, limit, "<!--")) {
                    val endIdx = findSubstring(html, i + 4, limit, "-->")
                    i = if (endIdx >= 0) endIdx + 3 else limit
                    continue
                }

                // CDATA section: <![CDATA[ ... ]]>
                if (startsWithAtIgnoreCase(html, i, limit, "<![cdata[")) {
                    val endIdx = findSubstring(html, i + 9, limit, "]]>")
                    i = if (endIdx >= 0) endIdx + 3 else limit
                    continue
                }

                // Processing instruction / DOCTYPE: <!...> or <?...>
                if (i + 1 < limit && (html[i + 1] == '!' || html[i + 1] == '?')) {
                    val closeIdx = findChar(html, i + 2, limit, '>')
                    i = if (closeIdx >= 0) closeIdx + 1 else limit
                    continue
                }

                // Check whether '<' starts a real HTML tag (<name or </name).
                val tag = parseTagHeader(html, i, limit)
                if (tag == null) {
                    // Literal '<' in text (e.g. "1 < 2").
                    if (nestableSkipDepth == 0 && boilerplateSkipDepth == 0) {
                        if (inTitle) {
                            titleAcc.appendChar('<')
                        } else {
                            appendVisibleChar('<')
                        }
                    }
                    i++
                    continue
                }

                // Advance past the entire tag token (O(1) per char, no backtracking).
                val nextIndex = tag.nextIndex
                val tagName = tag.nameLower

                // Raw-text skip blocks (<script>, <style>) — scan directly for </tagName>
                // even inside skipped containers so JS strings cannot close outer tags.
                if (!tag.isClosing && !tag.isSelfClosing && tagName in RAW_SKIP_TAGS) {
                    i = skipUntilClosingRawTag(html, nextIndex, limit, tagName)
                    continue
                }

                // Inside a nestable skipped container (<svg>, <noscript>, <iframe>, <template>).
                if (nestableSkipDepth > 0) {
                    if (tagName == nestableSkipTag) {
                        if (tag.isClosing) {
                            nestableSkipDepth--
                            if (nestableSkipDepth == 0) {
                                nestableSkipTag = null
                            }
                        } else if (!tag.isSelfClosing) {
                            nestableSkipDepth++
                        }
                    }
                    i = nextIndex
                    continue
                }

                // Enter a nestable skip container (<noscript>, <svg>, <iframe>, <template>).
                if (!tag.isClosing && !tag.isSelfClosing && tagName in NESTABLE_SKIP_TAGS) {
                    nestableSkipTag = tagName
                    nestableSkipDepth = 1
                    i = nextIndex
                    continue
                }

                // Capture first document <title>...</title> even if inside boilerplate header.
                if (tagName == "title") {
                    if (!tag.isClosing && !tag.isSelfClosing && !titleCaptured) {
                        inTitle = true
                    } else if (tag.isClosing && inTitle) {
                        inTitle = false
                        titleCaptured = true
                    }
                    i = nextIndex
                    continue
                }

                // If another tag appears while unclosed <title> was active (malformed HTML),
                // close title capture cleanly on block/head/body transitions.
                if (inTitle && (tagName == "head" || tagName == "body" || tagName in BLOCK_TAGS)) {
                    inTitle = false
                    titleCaptured = true
                }

                // If <main> or <article> opens while malformed unclosed non-main boilerplate
                // (<nav>/<footer>/<aside>) was active, terminate boilerplate skip cleanly.
                if (!tag.isClosing && !tag.isSelfClosing && (tagName == "main" || tagName == "article")) {
                    boilerplateSkipDepth = 0
                    boilerplateSkipTag = null
                }

                // Inside non-main boilerplate (<nav>, <footer>, <aside> outside <main>/<article>).
                if (boilerplateSkipDepth > 0) {
                    if (tagName == boilerplateSkipTag) {
                        if (tag.isClosing) {
                            boilerplateSkipDepth--
                            if (boilerplateSkipDepth == 0) {
                                boilerplateSkipTag = null
                            }
                        } else if (!tag.isSelfClosing) {
                            boilerplateSkipDepth++
                        }
                    }
                    i = nextIndex
                    continue
                }

                if (!tag.isClosing && !tag.isSelfClosing &&
                    mainDepth == 0 && articleDepth == 0 &&
                    tagName in BOILERPLATE_SKIP_TAGS
                ) {
                    boilerplateSkipTag = tagName
                    boilerplateSkipDepth = 1
                    i = nextIndex
                    continue
                }

                if (tagName == "main") {
                    mainOut.appendNewlineBoundary()
                    fullOut.appendNewlineBoundary()
                    if (articleDepth > 0) articleOut.appendNewlineBoundary()
                    if (tag.isClosing) {
                        if (mainDepth > 0) mainDepth--
                    } else if (!tag.isSelfClosing) {
                        mainDepth++
                    }
                    i = nextIndex
                    continue
                }

                if (tagName == "article") {
                    articleOut.appendNewlineBoundary()
                    fullOut.appendNewlineBoundary()
                    if (mainDepth > 0) mainOut.appendNewlineBoundary()
                    if (tag.isClosing) {
                        if (articleDepth > 0) articleDepth--
                    } else if (!tag.isSelfClosing) {
                        articleDepth++
                    }
                    i = nextIndex
                    continue
                }

                if (tagName == "pre") {
                    if (tag.isClosing) {
                        if (preDepth > 0) preDepth--
                    } else if (!tag.isSelfClosing) {
                        preDepth++
                    }
                }

                if (!inTitle) {
                    if (tagName in BLOCK_TAGS) {
                        appendVisibleNewlineBoundary()
                    } else if (tagName in CELL_TAGS) {
                        appendVisibleSpaceBoundary()
                    }
                }

                i = nextIndex
                continue
            }

            if (nestableSkipDepth > 0 || boilerplateSkipDepth > 0) {
                i++
                continue
            }

            if (ch == '&') {
                val decoded = decodeEntityAt(html, i, limit)
                if (decoded != null) {
                    if (inTitle) {
                        titleAcc.appendText(decoded.text)
                    } else {
                        appendVisibleText(decoded.text)
                    }
                    i = decoded.nextIndex
                    continue
                }
            }

            if (inTitle) {
                titleAcc.appendChar(ch)
            } else {
                appendVisibleChar(ch)
            }
            i++
        }

        val cleanTitle = titleAcc.build()
        val articleText = articleOut.build()
        val mainText = mainOut.build()
        val primaryThreshold = if (maxOutputChars > 0) {
            minOf(MIN_PRIMARY_CONTENT_CHARS, maxOutputChars)
        } else {
            Int.MAX_VALUE
        }

        val (finalText, selectedTruncated) = when {
            articleText.length >= primaryThreshold -> articleText to articleOut.isTruncated
            mainText.length >= primaryThreshold -> mainText to mainOut.isTruncated
            else -> fullOut.build() to fullOut.isTruncated
        }

        return ExtractedHtml(
            title = cleanTitle,
            text = finalText,
            wasTruncated = inputClipped || selectedTruncated,
        )
    }

    private data class ParsedTag(
        val nameLower: String,
        val isClosing: Boolean,
        val isSelfClosing: Boolean,
        val nextIndex: Int,
    )

    private data class DecodedEntity(
        val text: String,
        val nextIndex: Int,
    )

    /**
     * Parses a tag starting at `html[start] == '<'`, returning `null` if it is
     * not syntactically a tag name (`<a...` or `</a...`). Always advances
     * strictly forward without backtracking.
     */
    private fun parseTagHeader(html: String, start: Int, limit: Int): ParsedTag? {
        var pos = start + 1
        if (pos >= limit) return null

        val isClosing = html[pos] == '/'
        if (isClosing) {
            pos++
            if (pos >= limit) return null
        }

        val first = html[pos]
        if (!isAsciiLetter(first)) return null

        val nameStart = pos
        pos++
        while (pos < limit) {
            val c = html[pos]
            if (isAsciiLetter(c) || c in '0'..'9' || c == '-' || c == '_' || c == ':') {
                pos++
            } else {
                break
            }
        }
        val nameLower = asciiLowercase(html, nameStart, pos)

        // Scan forward to matching '>' respecting quoted attribute values.
        var quote: Char = '\u0000'
        var lastNonSpaceChar: Char = '\u0000'
        while (pos < limit) {
            val c = html[pos]
            if (quote != '\u0000') {
                if (c == quote) {
                    quote = '\u0000'
                }
                pos++
                continue
            }
            if (c == '"' || c == '\'') {
                quote = c
                lastNonSpaceChar = c
                pos++
                continue
            }
            if (c == '>') {
                val isSelfClosing = !isClosing && lastNonSpaceChar == '/'
                return ParsedTag(
                    nameLower = nameLower,
                    isClosing = isClosing,
                    isSelfClosing = isSelfClosing,
                    nextIndex = pos + 1,
                )
            }
            if (!isAsciiWhitespace(c)) {
                lastNonSpaceChar = c
            }
            pos++
        }

        // Unclosed tag reaching EOF: consume to limit cleanly.
        return ParsedTag(
            nameLower = nameLower,
            isClosing = isClosing,
            isSelfClosing = false,
            nextIndex = limit,
        )
    }

    /**
     * Scans forward in O(N) from [start] to the end of `</tagName ...>`, or
     * returns [limit] if unclosed.
     */
    private fun skipUntilClosingRawTag(
        html: String,
        start: Int,
        limit: Int,
        tagName: String,
    ): Int {
        var i = start
        val tagLen = tagName.length
        while (i < limit) {
            val lt = findChar(html, i, limit, '<')
            if (lt < 0 || lt + 2 + tagLen > limit) return limit
            if (html[lt + 1] == '/' &&
                regionMatchesAsciiIgnoreCase(html, lt + 2, tagName)
            ) {
                val afterName = lt + 2 + tagLen
                if (afterName >= limit) return limit
                val boundary = html[afterName]
                if (boundary == '>' || boundary == '/' || isAsciiWhitespace(boundary)) {
                    val closeGt = findChar(html, afterName, limit, '>')
                    return if (closeGt >= 0) closeGt + 1 else limit
                }
            }
            i = lt + 1
        }
        return limit
    }

    /**
     * Decodes an HTML entity starting at `html[start] == '&'`. Returns `null`
     * when the sequence is not a recognized or numeric entity (leaving `&`
     * intact as literal text).
     */
    private fun decodeEntityAt(html: String, start: Int, limit: Int): DecodedEntity? {
        val scanEnd = minOf(limit, start + MAX_ENTITY_SCAN_LEN)
        var semi = -1
        for (j in start + 1 until scanEnd) {
            val c = html[j]
            if (c == ';') {
                semi = j
                break
            }
            if (c == '&' || c == '<' || isAsciiWhitespace(c)) {
                return null
            }
        }
        if (semi <= start + 1) return null

        val body = html.substring(start + 1, semi)
        val nextIndex = semi + 1

        if (body[0] == '#') {
            if (body.length < 2) return null
            val isHex = body[1] == 'x' || body[1] == 'X'
            val digits = if (isHex) body.substring(2) else body.substring(1)
            if (digits.isEmpty() || digits.length > 7) {
                return DecodedEntity("\uFFFD", nextIndex)
            }
            val codePoint = parsePositiveInt(digits, if (isHex) 16 else 10)
                ?: return null
            return DecodedEntity(decodeUnicodeScalar(codePoint), nextIndex)
        }

        val named = NAMED_ENTITIES[body.lowercase()] ?: return null
        return DecodedEntity(named, nextIndex)
    }

    private fun decodeUnicodeScalar(codePoint: Int): String {
        if (codePoint < 0 || codePoint > 0x10FFFF || codePoint in 0xD800..0xDFFF) {
            return "\uFFFD"
        }
        // Drop dangerous non-whitespace ASCII control chars and BiDi overrides.
        if (codePoint <= 0xFFFF && UntrustedContentEnvelope.isDangerousControlOrBidi(codePoint.toChar())) {
            return ""
        }
        return String(Character.toChars(codePoint))
    }

    private fun parsePositiveInt(digits: String, radix: Int): Int? {
        var value = 0
        for (c in digits) {
            val d = when {
                c in '0'..'9' -> c - '0'
                radix == 16 && c in 'a'..'f' -> c - 'a' + 10
                radix == 16 && c in 'A'..'F' -> c - 'A' + 10
                else -> return null
            }
            if (d >= radix) return null
            value = value * radix + d
            if (value > 0x10FFFF) {
                // Exceeds max Unicode code point; return sentinel for replacement char.
                return 0x110000
            }
        }
        return value
    }

    private class TitleAccumulator {
        private val buf = StringBuilder()
        private var isFull = false

        fun appendText(text: String) {
            for (ch in text) {
                if (isFull) return
                appendChar(ch)
            }
        }

        fun appendChar(ch: Char) {
            if (isFull) return
            if (UntrustedContentEnvelope.isDangerousControlOrBidi(ch)) return
            if (buf.length >= MAX_TITLE_CHARS) {
                isFull = true
                return
            }
            if (Character.isHighSurrogate(ch) && buf.length + 1 >= MAX_TITLE_CHARS) {
                isFull = true
                return
            }
            if (Character.isLowSurrogate(ch) &&
                (buf.isEmpty() || !Character.isHighSurrogate(buf[buf.length - 1]))
            ) {
                return
            }
            buf.append(ch)
        }

        fun build(): String? = normalizeTitle(buf.toString())
    }

    private fun normalizeTitle(raw: String): String? {
        if (raw.isEmpty()) return null
        val sb = StringBuilder(raw.length)
        var pendingSpace = false
        for (ch in raw) {
            if (ch == '\u00A0' || ch.isWhitespace()) {
                if (sb.isNotEmpty()) pendingSpace = true
            } else {
                if (pendingSpace) {
                    sb.append(' ')
                    pendingSpace = false
                }
                sb.append(ch)
            }
        }
        var trimmed = sb.toString().trim()
        if (trimmed.isNotEmpty() && Character.isHighSurrogate(trimmed[trimmed.length - 1])) {
            trimmed = trimmed.substring(0, trimmed.length - 1).trim()
        }
        return trimmed.ifEmpty { null }
    }

    /**
     * Streaming whitespace-normalizing accumulator with exact output budget
     * enforcement so large HTML documents stop scanning early.
     */
    private class OutputAccumulator(
        private val maxChars: Int,
    ) {
        private val sb = StringBuilder(minOf(maxChars, 4096).coerceAtLeast(16))
        private var pendingNewlines = 0
        private var pendingSpace = false
        var isTruncated: Boolean = false
            private set

        fun appendNewlineBoundary() {
            if (sb.isEmpty()) return
            pendingSpace = false
            if (pendingNewlines < 2) {
                pendingNewlines++
            }
        }

        fun appendSpaceBoundary() {
            if (sb.isEmpty() || pendingNewlines > 0) return
            pendingSpace = true
        }

        fun appendText(text: String) {
            for (ch in text) {
                if (isTruncated) return
                appendChar(ch)
            }
        }

        fun appendChar(ch: Char, preserveWhitespace: Boolean = false) {
            if (isTruncated) return
            if (UntrustedContentEnvelope.isDangerousControlOrBidi(ch)) return

            if (preserveWhitespace) {
                // <pre>: keep source line breaks and indentation.
                if (ch == '\r') return
                if (ch == '\n') {
                    appendNewlineBoundary()
                    return
                }
                if (ch == ' ' || ch == '\t' || ch == '\u00A0') {
                    if (sb.isEmpty()) return
                    if (!flushPendingSeparator()) return
                    if (sb.length + 2 > maxChars) {
                        isTruncated = true
                        return
                    }
                    sb.append(if (ch == '\t') '\t' else ' ')
                    return
                }
            }

            if (ch == '\r' || ch == '\n') {
                // Inline source newlines act as whitespace in HTML.
                if (sb.isNotEmpty() && pendingNewlines == 0) {
                    pendingSpace = true
                }
                return
            }
            if (ch == ' ' || ch == '\t' || ch == '\u00A0') {
                if (sb.isNotEmpty() && pendingNewlines == 0) {
                    pendingSpace = true
                }
                return
            }

            if (maxChars == 0) {
                isTruncated = true
                return
            }

            // Flush pending separator before emitting the next visible character.
            if (!flushPendingSeparator()) return

            if (sb.length >= maxChars) {
                isTruncated = true
                return
            }
            // Avoid writing a lone leading high surrogate at the final budget slot.
            if (Character.isHighSurrogate(ch) && sb.length + 1 >= maxChars) {
                isTruncated = true
                return
            }
            sb.append(ch)
        }

        private fun flushPendingSeparator(): Boolean {
            if (pendingNewlines > 0) {
                val nlToWrite = pendingNewlines.coerceAtMost(2)
                if (sb.length + nlToWrite + 1 > maxChars) {
                    isTruncated = true
                    return false
                }
                repeat(nlToWrite) { sb.append('\n') }
                pendingNewlines = 0
                pendingSpace = false
            } else if (pendingSpace) {
                if (sb.length + 2 > maxChars) {
                    isTruncated = true
                    return false
                }
                sb.append(' ')
                pendingSpace = false
            }
            return true
        }

        fun build(): String {
            var end = sb.length
            while (end > 0 && (sb[end - 1] == ' ' || sb[end - 1] == '\n')) {
                end--
            }
            if (end > 0 && Character.isHighSurrogate(sb[end - 1])) {
                end--
            }
            return sb.substring(0, end)
        }
    }

    private fun truncateSurrogateSafe(text: String, maxChars: Int): String {
        if (text.length <= maxChars) return text
        var cut = maxChars
        if (cut > 0 && Character.isHighSurrogate(text[cut - 1])) {
            cut--
        }
        return text.substring(0, cut)
    }

    private fun startsWithAt(s: String, index: Int, limit: Int, prefix: String): Boolean {
        if (index + prefix.length > limit) return false
        for (k in prefix.indices) {
            if (s[index + k] != prefix[k]) return false
        }
        return true
    }

    private fun startsWithAtIgnoreCase(
        s: String,
        index: Int,
        limit: Int,
        lowerPrefix: String,
    ): Boolean {
        if (index + lowerPrefix.length > limit) return false
        for (k in lowerPrefix.indices) {
            if (asciiLowerChar(s[index + k]) != lowerPrefix[k]) return false
        }
        return true
    }

    private fun regionMatchesAsciiIgnoreCase(
        s: String,
        index: Int,
        lowerTarget: String,
    ): Boolean {
        for (k in lowerTarget.indices) {
            if (asciiLowerChar(s[index + k]) != lowerTarget[k]) return false
        }
        return true
    }

    private fun findChar(s: String, from: Int, limit: Int, target: Char): Int {
        for (i in from until limit) {
            if (s[i] == target) return i
        }
        return -1
    }

    private fun findSubstring(s: String, from: Int, limit: Int, needle: String): Int {
        val maxStart = limit - needle.length
        if (maxStart < from) return -1
        val first = needle[0]
        var i = from
        while (i <= maxStart) {
            if (s[i] == first && startsWithAt(s, i, limit, needle)) {
                return i
            }
            i++
        }
        return -1
    }

    private fun isAsciiLetter(c: Char): Boolean = (c in 'a'..'z') || (c in 'A'..'Z')

    private fun isAsciiWhitespace(c: Char): Boolean =
        c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\u000C'

    private fun asciiLowerChar(c: Char): Char =
        if (c in 'A'..'Z') (c.code + 32).toChar() else c

    private fun asciiLowercase(s: String, from: Int, to: Int): String {
        val chars = CharArray(to - from)
        for (k in chars.indices) {
            chars[k] = asciiLowerChar(s[from + k])
        }
        return String(chars)
    }
}
