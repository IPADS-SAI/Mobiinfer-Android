package com.mobiinfer.demo.tools

import java.security.SecureRandom

/**
 * Prompt-injection boundary wrapper for untrusted external text (fetched web
 * pages, search snippets, and MCP tool responses).
 *
 * Wraps sanitized external content inside a nonce-delimited envelope:
 * `<untrusted_data source="..." nonce="<128-bit hex>">...</untrusted_data>`
 *
 * Security invariants:
 * - Strips dangerous non-whitespace ASCII control characters (`0x00..0x08`,
 *   `0x0B..0x0C`, `0x0E..0x1F`, `0x7F`), zero-width/format characters
 *   (`U+061C`, `U+200B..U+200F`, `U+2060..U+2065`, `U+FEFF`), and Unicode BiDi
 *   override/isolate controls (`U+202A..U+202E`, `U+2066..U+2069`) BEFORE tag
 *   neutralization so invisible character smuggling cannot bypass tag detection.
 * - Neutralizes embedded envelope tags (`<untrusted_data>`, `</untrusted_data>`),
 *   tool-call/markup tags (`<tool_call>`, `<tool_response>`, `<function>`,
 *   `<param>`, `<parameter>`, `<tools>`, `<![CDATA[`, `]]>`), reasoning tags
 *   (`<think>`, `</think>`), and chat-template control tokens (`<|...|>` such
 *   as `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<|tool_call_start|>`,
 *   plus Gemma `<|turn>` / `<|channel>`) by escaping `<`/`>` rather than
 *   deleting tokens, preventing nested-token reassembly attacks.
 * - Sanitizes the `source` attribute to prevent attribute/tag breakout.
 * - Enforces a configurable character cap with a deterministic truncation
 *   marker without splitting UTF-16 surrogate pairs.
 */
object UntrustedContentEnvelope {

    const val DEFAULT_MAX_CHARS: Int = 8_000
    const val MAX_SOURCE_CHARS: Int = 256
    const val TRUNCATION_MARKER: String = "\n[... truncated ...]"

    private const val NONCE_BYTE_LENGTH: Int = 16
    private val HEX_CHARS: CharArray = "0123456789abcdef".toCharArray()
    private val NONCE_HEX_REGEX = Regex("^[0-9a-fA-F]{32}$")

    // Single-pass, backtracking-free patterns using possessive quantifiers (*+)
    // to guarantee O(N) linear time on adversarial inputs.
    // Matches closing/opening envelope, tool_call, tool_response, think, and
    // MiniCPM5 / Qwen4 / Qwen3.5 XML tool markup (function, parameter, param,
    // tools) plus CDATA delimiters (<![CDATA[ and ]]>), including case/whitespace/
    // attribute variants and unclosed trailing prefixes.
    private val DANGEROUS_XML_TAG_REGEX = Regex(
        pattern = """<\s*+(?:/\s*+)?(?:untrusted_data|tool_call|tool_response|think|function|parameter|param|tools)\b[^<>]*+>?|<!\s*+\[\s*+cdata\s*+\[|\]\]>""",
        option = RegexOption.IGNORE_CASE,
    )

    // Matches chat-template control tokens including arbitrary <|...|> tokens
    // (1..48 chars), Gemma <|turn> / <|channel> / <turn|> / <channel|> tokens,
    // and unclosed trailing prefixes of known special tokens.
    private val DANGEROUS_SPECIAL_TOKEN_REGEX = Regex(
        pattern = """<\|[^|<>]{1,48}\|>|<\|\s*+(?:turn|channel|thought|tool(?:_call|_response)?|im_end|im_start|endoftext|eot_id|end_of_text|tool_call_start|tool_call_end)\b[^|<>]{0,32}+[|>]?|<\s*+(?:turn|channel|thought|tool(?:_call|_response)?)\s*+\|>""",
        option = RegexOption.IGNORE_CASE,
    )

    private val defaultRandom: SecureRandom = SecureRandom()

    data class SanitizedPayload(
        val text: String,
        val wasTruncated: Boolean,
        val originalLength: Int,
    )

    data class WrappedContent(
        val wrapped: String,
        val source: String,
        val nonce: String,
        val wasTruncated: Boolean,
        val originalLength: Int,
        val payloadLength: Int,
    )

    /**
     * Generates a cryptographically random 128-bit lowercase hexadecimal nonce
     * (32 hex characters).
     */
    fun generateNonce(random: SecureRandom = defaultRandom): String {
        val bytes = ByteArray(NONCE_BYTE_LENGTH)
        random.nextBytes(bytes)
        val chars = CharArray(NONCE_BYTE_LENGTH * 2)
        for (i in bytes.indices) {
            val v = bytes[i].toInt() and 0xFF
            chars[i * 2] = HEX_CHARS[v ushr 4]
            chars[i * 2 + 1] = HEX_CHARS[v and 0x0F]
        }
        return String(chars)
    }

    /**
     * Wraps [rawContent] from [source] inside an `<untrusted_data>` envelope
     * and returns the formatted string.
     */
    fun wrap(
        source: String,
        rawContent: String,
        maxChars: Int = DEFAULT_MAX_CHARS,
        nonce: String = generateNonce(),
    ): String = wrapDetailed(
        source = source,
        rawContent = rawContent,
        maxChars = maxChars,
        nonce = nonce,
    ).wrapped

    /**
     * Wraps [rawContent] from [source] inside an `<untrusted_data>` envelope
     * and returns full metadata alongside the wrapped string.
     */
    fun wrapDetailed(
        source: String,
        rawContent: String,
        maxChars: Int = DEFAULT_MAX_CHARS,
        nonce: String = generateNonce(),
    ): WrappedContent {
        require(maxChars >= 0) { "maxChars must be non-negative, got $maxChars" }
        val normalizedNonce = nonce.lowercase()
        require(NONCE_HEX_REGEX.matches(normalizedNonce)) {
            "nonce must be a 32-character hexadecimal string"
        }

        val safeSource = sanitizeSource(source)
        val sanitized = sanitizePayload(rawContent, maxChars)
        val wrapped = buildString(sanitized.text.length + safeSource.length + 96) {
            append("<untrusted_data source=\"")
            append(safeSource)
            append("\" nonce=\"")
            append(normalizedNonce)
            append("\">")
            append(sanitized.text)
            append("</untrusted_data>")
        }
        return WrappedContent(
            wrapped = wrapped,
            source = safeSource,
            nonce = normalizedNonce,
            wasTruncated = sanitized.wasTruncated,
            originalLength = sanitized.originalLength,
            payloadLength = sanitized.text.length,
        )
    }

    /**
     * Sanitizes untrusted payload text without adding the outer envelope tags.
     */
    fun sanitizePayload(
        rawContent: String,
        maxChars: Int = DEFAULT_MAX_CHARS,
    ): SanitizedPayload {
        require(maxChars >= 0) { "maxChars must be non-negative, got $maxChars" }

        // Step 1: Strip dangerous control and BiDi override/isolate characters FIRST
        // so smuggled invisible characters cannot split closing tags or tokens.
        val stripped = stripDangerousChars(rawContent)

        // Step 2: Neutralize dangerous tags and chat-template tokens by escaping
        // angle brackets rather than deleting (prevents nested-tag reassembly).
        val neutralized = neutralizeDangerousTokens(stripped)

        // Step 3: Enforce deterministic character budget without splitting surrogates.
        if (neutralized.length <= maxChars) {
            return SanitizedPayload(
                text = neutralized,
                wasTruncated = false,
                originalLength = rawContent.length,
            )
        }

        val truncated = truncateDeterministically(neutralized, maxChars)
        return SanitizedPayload(
            text = truncated,
            wasTruncated = true,
            originalLength = rawContent.length,
        )
    }

    /**
     * Sanitizes the `source` attribute value so it cannot break out of XML
     * quotes, inject newlines, or smuggle control/BiDi characters.
     */
    fun sanitizeSource(rawSource: String): String {
        val stripped = stripDangerousChars(rawSource)
        val sb = StringBuilder(minOf(stripped.length, MAX_SOURCE_CHARS))
        var pendingSpace = false
        for (ch in stripped) {
            if (ch == '\r' || ch == '\n' || ch == '\t' || ch == ' ') {
                if (sb.isNotEmpty()) pendingSpace = true
                continue
            }
            if (pendingSpace) {
                if (sb.length < MAX_SOURCE_CHARS) sb.append(' ')
                pendingSpace = false
            }
            val replacement = when (ch) {
                '&' -> "&amp;"
                '"' -> "&quot;"
                '<' -> "&lt;"
                '>' -> "&gt;"
                else -> null
            }
            if (replacement != null) {
                if (sb.length + replacement.length > MAX_SOURCE_CHARS) break
                sb.append(replacement)
            } else {
                if (sb.length + 1 > MAX_SOURCE_CHARS) break
                sb.append(ch)
            }
        }
        val result = safeTrimTrailingHighSurrogate(sb.toString().trim()).trim()
        return if (result.isEmpty()) "unknown" else result
    }

    internal fun isDangerousControlOrBidi(ch: Char): Boolean {
        val code = ch.code
        return (code in 0x00..0x08) ||
            (code in 0x0B..0x0C) ||
            (code in 0x0E..0x1F) ||
            (code == 0x7F) ||
            (code == 0x061C) ||
            (code in 0x200B..0x200F) ||
            (code in 0x202A..0x202E) ||
            (code in 0x2060..0x2069) ||
            (code == 0xFEFF)
    }

    private fun stripDangerousChars(input: String): String {
        var firstBad = -1
        for (i in input.indices) {
            if (isDangerousControlOrBidi(input[i])) {
                firstBad = i
                break
            }
        }
        if (firstBad < 0) return input

        val sb = StringBuilder(input.length)
        sb.append(input, 0, firstBad)
        for (i in firstBad + 1 until input.length) {
            val ch = input[i]
            if (!isDangerousControlOrBidi(ch)) {
                sb.append(ch)
            }
        }
        return sb.toString()
    }

    private fun neutralizeDangerousTokens(input: String): String {
        val afterXml = DANGEROUS_XML_TAG_REGEX.replace(input) { match ->
            escapeAngleBrackets(match.value)
        }
        return DANGEROUS_SPECIAL_TOKEN_REGEX.replace(afterXml) { match ->
            escapeAngleBrackets(match.value)
        }
    }

    private fun escapeAngleBrackets(token: String): String {
        val sb = StringBuilder(token.length + 8)
        for (ch in token) {
            when (ch) {
                '<' -> sb.append("&lt;")
                '>' -> sb.append("&gt;")
                else -> sb.append(ch)
            }
        }
        return sb.toString()
    }

    private fun truncateDeterministically(text: String, maxChars: Int): String {
        if (maxChars == 0) return ""
        if (maxChars <= TRUNCATION_MARKER.length) {
            return TRUNCATION_MARKER.substring(0, maxChars)
        }
        var cut = maxChars - TRUNCATION_MARKER.length
        if (cut > 0 && cut < text.length && Character.isHighSurrogate(text[cut - 1])) {
            cut--
        }
        return text.substring(0, cut) + TRUNCATION_MARKER
    }

    private fun safeTrimTrailingHighSurrogate(s: String): String {
        if (s.isNotEmpty() && Character.isHighSurrogate(s[s.length - 1])) {
            return s.substring(0, s.length - 1)
        }
        return s
    }
}
