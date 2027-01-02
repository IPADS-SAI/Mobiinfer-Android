package com.mobiinfer.demo.tools

import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.runCatchingNonCancellation
import java.util.Locale
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers

/**
 * Headless `fetch_url` tool handler composing [SafeHttpClient],
 * [HtmlReadabilityExtractor], and [UntrustedContentEnvelope].
 *
 * Security invariants:
 * - Parses and validates arguments via pure-Kotlin [LocalServerChatClient.MinimalJson]
 *   (zero new Gradle dependencies, 100% JVM-testable).
 * - Delegates all outbound networking to [SafeHttpClient] (SSRF validation,
 *   IP-pinned TLS, manual redirect hopping, Content-Type allowlist, dual
 *   wire/decompressed byte caps, and wall-clock budget).
 * - Extracts readable text & `<title>` for HTML (`text/html`,
 *   `application/xhtml+xml`) via [HtmlReadabilityExtractor] and bounds/normalizes
 *   plain-text, Markdown, XML, and JSON payloads safely.
 * - Wraps EVERY successful payload in [UntrustedContentEnvelope.wrap] with
 *   `source = "web_fetch:<finalHost>"`, ALWAYS returns `taintsTurn = true` on
 *   success so [ToolOrchestrator] latches turn taint, and emits a
 *   [SourceCitation] carrying the final post-redirect URL, extracted title, and
 *   host.
 * - Maps all [SafeHttpClient.ErrorCode] failures into safe, non-leaking
 *   model-readable errors (never exposing internal IPs, ports, or stack traces).
 */
class WebFetchTool(
    private val httpClient: SafeHttpClient = SafeHttpClient(),
    private val config: Config = Config(),
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val nonceProvider: () -> String = { UntrustedContentEnvelope.generateNonce() },
) : ToolHandler {

    companion object {
        const val TOOL_NAME: String = ToolOrchestrator.FETCH_URL_TOOL_NAME
        const val DEFAULT_MAX_OUTPUT_CHARS: Int = 6_000
        const val MAX_ALLOWED_OUTPUT_CHARS: Int = 12_000
        const val DEFAULT_MAX_CHARS: Int = DEFAULT_MAX_OUTPUT_CHARS
        const val MAX_MAX_CHARS: Int = MAX_ALLOWED_OUTPUT_CHARS

        private const val EXTRACTION_HEADROOM_CHARS: Int = 64

        private val HTML_MEDIA_TYPES: Set<String> = setOf(
            "text/html",
            "application/xhtml+xml",
        )
    }

    data class Config(
        val defaultMaxOutputChars: Int = DEFAULT_MAX_OUTPUT_CHARS,
        val maxOutputCharsCap: Int = MAX_ALLOWED_OUTPUT_CHARS,
        val maxHtmlInputChars: Int = HtmlReadabilityExtractor.DEFAULT_MAX_INPUT_CHARS,
        /**
         * Optional per-request [SafeHttpClient.Config] override. When `null`
         * (default), [httpClient]'s own configured defaults are preserved.
         */
        val httpConfigOverride: SafeHttpClient.Config? = null,
    ) {
        init {
            require(defaultMaxOutputChars >= 1) {
                "defaultMaxOutputChars must be >= 1, got $defaultMaxOutputChars"
            }
            require(maxOutputCharsCap >= defaultMaxOutputChars) {
                "maxOutputCharsCap ($maxOutputCharsCap) must be >= defaultMaxOutputChars ($defaultMaxOutputChars)"
            }
            require(maxHtmlInputChars >= 1) {
                "maxHtmlInputChars must be >= 1, got $maxHtmlInputChars"
            }
        }
    }

    data class WebFetchRequest(
        val url: String,
        val maxOutputChars: Int = DEFAULT_MAX_OUTPUT_CHARS,
    ) {
        init {
            require(url.isNotBlank()) { "url must not be blank" }
            require(maxOutputChars >= 1) { "maxOutputChars must be >= 1, got $maxOutputChars" }
        }
    }

    sealed class FetchOutcome {
        data class Success(
            val wrappedContent: String,
            val plainText: String,
            val citation: SourceCitation,
            val contentType: String,
            val wasTruncated: Boolean,
        ) : FetchOutcome()

        data class Failure(
            val safeMessage: String,
            val errorCode: SafeHttpClient.ErrorCode? = null,
            val httpStatus: Int? = null,
        ) : FetchOutcome()
    }

    override suspend fun execute(
        request: ToolCallRequest,
        context: ToolExecutionContext,
    ): ToolExecutionResult {
        if (context.remainingBudgetMs <= 0L) {
            return ToolExecutionResult(
                callId = request.callId,
                toolName = request.toolName,
                content = mapErrorToSafeMessage(
                    SafeHttpClient.Result.Failure(
                        code = SafeHttpClient.ErrorCode.TIMEOUT,
                        message = "Turn wall-clock budget exhausted",
                    )
                ),
                isError = true,
                taintsTurn = false,
                citations = emptyList(),
            )
        }

        val parsedRequest = parseArgumentsJson(request.argumentsJson)
            ?: return ToolExecutionResult(
                callId = request.callId,
                toolName = request.toolName,
                content = "Invalid fetch_url arguments: expected a JSON object with a non-empty 'url' string.",
                isError = true,
                taintsTurn = false,
                citations = emptyList(),
            )

        // The orchestrator has authorized the initial request. Restrict redirects
        // for a non-pasted target to that host.
        val targetHost = ToolOrchestrator.extractNormalizedHostFromUrl(parsedRequest.url)
        val effectiveAllowedHosts = if (targetHost != null && targetHost !in context.allowedUserPastedHosts) {
            setOf(targetHost)
        } else {
            context.allowedUserPastedHosts
        }
        return when (
            val outcome = fetch(
                request = parsedRequest,
                remainingBudgetMs = context.remainingBudgetMs,
                nonce = context.turnNonce,
                allowedUserPastedHosts = effectiveAllowedHosts,
            )
        ) {
            is FetchOutcome.Success -> ToolExecutionResult(
                callId = request.callId,
                toolName = request.toolName,
                content = outcome.wrappedContent,
                isError = false,
                taintsTurn = true,
                citations = listOf(outcome.citation),
            )

            is FetchOutcome.Failure -> ToolExecutionResult(
                callId = request.callId,
                toolName = request.toolName,
                content = outcome.safeMessage,
                isError = true,
                taintsTurn = false,
                citations = emptyList(),
            )
        }
    }

    /**
     * Fetches [request.url] through [httpClient], extracts readable text, wraps
     * the payload in [UntrustedContentEnvelope], and produces a [SourceCitation].
     */
    suspend fun fetch(
        request: WebFetchRequest,
        remainingBudgetMs: Long? = null,
        nonce: String = nonceProvider(),
        allowedUserPastedHosts: Set<String>? = null,
    ): FetchOutcome {
        if (remainingBudgetMs != null && remainingBudgetMs <= 0L) {
            return FetchOutcome.Failure(
                safeMessage = "URL fetch failed: request timed out.",
                errorCode = SafeHttpClient.ErrorCode.TIMEOUT,
            )
        }

        val effectiveCap = minOf(config.maxOutputCharsCap, MAX_ALLOWED_OUTPUT_CHARS)
        val effectiveMaxChars = request.maxOutputChars
            .coerceIn(1, effectiveCap)

        val outcomeAttempt = runCatchingNonCancellation {
            val baseCfg = config.httpConfigOverride ?: httpClient.defaultConfig
            val effectiveBudget = if (remainingBudgetMs != null) {
                minOf(baseCfg.totalBudgetMs, remainingBudgetMs).coerceAtLeast(1L)
            } else {
                baseCfg.totalBudgetMs
            }
            val httpResult = httpClient.getSuspend(
                url = request.url,
                config = baseCfg.copy(
                    totalBudgetMs = effectiveBudget,
                    ssrfPolicy = baseCfg.ssrfPolicy.copy(
                        allowedRequestHosts = allowedUserPastedHosts?.let { incoming ->
                            baseCfg.ssrfPolicy.allowedRequestHosts?.intersect(incoming) ?: incoming.toSet()
                        } ?: baseCfg.ssrfPolicy.allowedRequestHosts,
                    ),
                ),
                dispatcher = ioDispatcher,
            )
            when (httpResult) {
                is SafeHttpClient.Result.Failure -> FetchOutcome.Failure(
                    safeMessage = mapErrorToSafeMessage(httpResult),
                    errorCode = httpResult.code,
                    httpStatus = httpResult.httpStatus,
                )

                is SafeHttpClient.Result.Success -> processResponse(
                    response = httpResult.response,
                    maxOutputChars = effectiveMaxChars,
                    nonce = nonce,
                )
            }
        }
        val unexpectedError = outcomeAttempt.exceptionOrNull()
        if (unexpectedError is Error) throw unexpectedError

        return outcomeAttempt.getOrElse {
            FetchOutcome.Failure(
                safeMessage = "URL fetch failed: unexpected client error.",
                errorCode = SafeHttpClient.ErrorCode.NETWORK_ERROR,
            )
        }
    }

    /**
     * Parses `fetch_url` JSON arguments (`{"url": "...", "max_chars": 4000}`).
     * Returns `null` when malformed or missing a non-blank `url` string.
     */
    internal fun parseArgumentsJson(argumentsJson: String): WebFetchRequest? {
        if (argumentsJson.isBlank()) return null
        val parsed = try {
            LocalServerChatClient.MinimalJson.parse(argumentsJson) as? Map<*, *>
        } catch (_: IllegalArgumentException) {
            null
        } ?: return null

        val rawUrl = (parsed["url"] as? String)?.trim()
        if (rawUrl.isNullOrEmpty()) return null

        val rawMaxChars = parsed["max_chars"] ?: parsed["maxOutputChars"]
        val maxOutputChars = when (rawMaxChars) {
            null -> config.defaultMaxOutputChars
            is Number -> parseBoundedMaxChars(rawMaxChars.toDouble()) ?: return null
            is String -> {
                val asDouble = rawMaxChars.trim().toDoubleOrNull() ?: return null
                parseBoundedMaxChars(asDouble) ?: return null
            }
            else -> return null
        }

        return WebFetchRequest(
            url = rawUrl,
            maxOutputChars = maxOutputChars,
        )
    }

    private fun parseBoundedMaxChars(asDouble: Double): Int? {
        if (!asDouble.isFinite() || asDouble < 1.0) return null
        val effectiveCap = minOf(config.maxOutputCharsCap, MAX_ALLOWED_OUTPUT_CHARS)
        return if (asDouble >= effectiveCap.toDouble()) {
            effectiveCap
        } else {
            asDouble.toInt().coerceIn(1, effectiveCap)
        }
    }

    private fun processResponse(
        response: SafeHttpClient.Response,
        maxOutputChars: Int,
        nonce: String,
    ): FetchOutcome.Success {
        val finalHost = ToolOrchestrator.extractNormalizedHostFromUrl(response.finalUrl)
            ?: "unknown"
        val mediaType = response.contentType.trim().lowercase(Locale.ROOT)
        val extractionBudget = (maxOutputChars.toLong() + EXTRACTION_HEADROOM_CHARS.toLong())
            .coerceAtMost(Int.MAX_VALUE.toLong())
            .toInt()

        val extractedTitle: String?
        val readableText: String
        val extractorTruncated: Boolean

        if (mediaType in HTML_MEDIA_TYPES) {
            val extracted = HtmlReadabilityExtractor.extract(
                html = response.body,
                maxInputChars = config.maxHtmlInputChars,
                maxOutputChars = extractionBudget,
            )
            extractedTitle = extracted.title
            readableText = extracted.toReadableText(maxChars = extractionBudget)
            extractorTruncated = extracted.wasTruncated
        } else {
            extractedTitle = null
            val normalized = normalizePlainText(response.body, extractionBudget)
            readableText = normalized.text
            extractorTruncated = normalized.wasTruncated
        }

        val wrapped = UntrustedContentEnvelope.wrapDetailed(
            source = "web_fetch:$finalHost",
            rawContent = readableText,
            maxChars = maxOutputChars,
            nonce = nonce,
        )

        val citation = SourceCitation(
            url = response.finalUrl,
            title = extractedTitle,
            host = finalHost,
        )

        return FetchOutcome.Success(
            wrappedContent = wrapped.wrapped,
            plainText = readableText,
            citation = citation,
            contentType = mediaType,
            wasTruncated = extractorTruncated || wrapped.wasTruncated,
        )
    }

    private data class NormalizedPlainText(
        val text: String,
        val wasTruncated: Boolean,
    )

    /**
     * Normalizes plain-text / Markdown / JSON / XML bodies in O(N) time:
     * normalizes CRLF/CR line endings to LF, collapses >2 consecutive blank
     * lines, strips dangerous control/BiDi chars, and caps output length
     * cleanly without splitting UTF-16 surrogate pairs.
     */
    private fun normalizePlainText(raw: String, maxChars: Int): NormalizedPlainText {
        if (raw.isEmpty() || maxChars <= 0) {
            return NormalizedPlainText(text = "", wasTruncated = raw.isNotEmpty())
        }

        val sb = StringBuilder(minOf(raw.length, maxChars).coerceAtLeast(16))
        var consecutiveNewlines = 0
        var truncated = false
        var i = 0
        while (i < raw.length) {
            val ch = raw[i]
            if (ch == '\r') {
                if (i + 1 < raw.length && raw[i + 1] == '\n') {
                    i++
                }
                if (sb.isNotEmpty() && consecutiveNewlines < 2) {
                    if (sb.length >= maxChars) {
                        truncated = true
                        break
                    }
                    sb.append('\n')
                    consecutiveNewlines++
                }
                i++
                continue
            }
            if (ch == '\n') {
                if (sb.isNotEmpty() && consecutiveNewlines < 2) {
                    if (sb.length >= maxChars) {
                        truncated = true
                        break
                    }
                    sb.append('\n')
                    consecutiveNewlines++
                }
                i++
                continue
            }
            if (UntrustedContentEnvelope.isDangerousControlOrBidi(ch)) {
                i++
                continue
            }
            if (sb.length >= maxChars) {
                truncated = true
                break
            }
            if (Character.isHighSurrogate(ch)) {
                if (sb.length + 1 >= maxChars) {
                    truncated = true
                    break
                }
                if (i + 1 < raw.length && Character.isLowSurrogate(raw[i + 1])) {
                    sb.append(ch)
                    sb.append(raw[i + 1])
                    consecutiveNewlines = 0
                    i += 2
                    continue
                }
                // Drop lone unmatched high surrogate.
                i++
                continue
            }
            if (Character.isLowSurrogate(ch)) {
                // Drop lone unmatched low surrogate.
                i++
                continue
            }
            sb.append(ch)
            consecutiveNewlines = 0
            i++
        }

        val trimmed = sb.toString().trim()
        return NormalizedPlainText(text = trimmed, wasTruncated = truncated)
    }

    /**
     * Converts [SafeHttpClient.Result.Failure] into a safe, model-readable
     * error string without leaking local IPs, internal ports, or stack traces.
     */
    internal fun mapErrorToSafeMessage(failure: SafeHttpClient.Result.Failure): String =
        when (failure.code) {
            SafeHttpClient.ErrorCode.SSRF_BLOCKED -> when (failure.ssrfCode) {
                SsrfGuard.RejectionCode.MALFORMED_URL ->
                    "URL fetch blocked: the provided URL is malformed."
                SsrfGuard.RejectionCode.DISALLOWED_SCHEME ->
                    "URL fetch blocked: only HTTPS URLs are permitted."
                SsrfGuard.RejectionCode.EMBEDDED_USERINFO ->
                    "URL fetch blocked: URLs containing embedded credentials are not permitted."
                SsrfGuard.RejectionCode.DISALLOWED_HOST ->
                    "URL fetch blocked: the target host is not permitted."
                SsrfGuard.RejectionCode.DISALLOWED_PORT,
                SsrfGuard.RejectionCode.BLOCKED_LOCAL_PORT ->
                    "URL fetch blocked: the target port is not permitted."
                SsrfGuard.RejectionCode.DNS_RESOLUTION_FAILED ->
                    "URL fetch failed: the target host could not be resolved."
                SsrfGuard.RejectionCode.UNSAFE_IP_ADDRESS ->
                    "URL fetch blocked: requests to private, local, or non-public network addresses are not permitted."
                null ->
                    "URL fetch blocked by network security policy."
            }

            SafeHttpClient.ErrorCode.TOO_MANY_REDIRECTS ->
                "URL fetch failed: too many HTTP redirects."

            SafeHttpClient.ErrorCode.INVALID_REDIRECT ->
                "URL fetch blocked: invalid or unsafe HTTP redirect."

            SafeHttpClient.ErrorCode.TIMEOUT ->
                "URL fetch failed: request timed out."

            SafeHttpClient.ErrorCode.HTTP_ERROR ->
                if (failure.httpStatus != null) {
                    "URL fetch failed: server returned HTTP ${failure.httpStatus}."
                } else {
                    "URL fetch failed: server returned an HTTP error."
                }

            SafeHttpClient.ErrorCode.DISALLOWED_CONTENT_TYPE ->
                "URL fetch rejected: response content type is not a supported text or document format."

            SafeHttpClient.ErrorCode.UNSUPPORTED_CONTENT_ENCODING ->
                "URL fetch rejected: response uses an unsupported content encoding."

            SafeHttpClient.ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED ->
                "URL fetch rejected: response exceeds maximum download size limit."

            SafeHttpClient.ErrorCode.DECOMPRESSED_SIZE_LIMIT_EXCEEDED ->
                "URL fetch rejected: decompressed response exceeds maximum size limit."

            SafeHttpClient.ErrorCode.NETWORK_ERROR ->
                "URL fetch failed: network or TLS connection error."
        }
}
