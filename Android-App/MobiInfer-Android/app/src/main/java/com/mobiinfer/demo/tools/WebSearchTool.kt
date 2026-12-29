package com.mobiinfer.demo.tools

import com.mobiinfer.demo.LocalServerChatClient
import com.mobiinfer.demo.runCatchingNonCancellation
import java.util.Locale
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers

/**
 * Supported built-in search API providers for [WebSearchTool].
 */
enum class WebSearchProviderType(
    val wireName: String,
    val defaultEndpointUrl: String?,
    val requiresApiKey: Boolean = false,
    val supportsApiKey: Boolean = true,
) {
    EXA(
        "exa",
        "https://mcp.exa.ai/mcp",
        requiresApiKey = false,
        supportsApiKey = false,
    ),
    PARALLEL(
        "parallel",
        "https://search.parallel.ai/mcp",
        requiresApiKey = false,
        supportsApiKey = false,
    ),
    TINYFISH(
        "tinyfish",
        "https://agent.tinyfish.ai/mcp",
        requiresApiKey = false,
        supportsApiKey = false,
    ),
    DEEPSEEK("deepseek", "https://api.deepseek.com/v1/tools/search", requiresApiKey = true),
    BRAVE("brave", "https://api.search.brave.com/res/v1/web/search", requiresApiKey = true),
    TAVILY("tavily", "https://api.tavily.com/search", requiresApiKey = true),
    KEENABLE("keenable", "https://api.keenable.ai/v1/search", requiresApiKey = true),
    SEARXNG("searxng", null),
    CUSTOM_JSON("custom_json", null),
}

/**
 * HTTP method option for [WebSearchProviderType.CUSTOM_JSON] endpoints.
 */
enum class CustomJsonHttpMethod(val wireMethod: String) {
    GET("GET"),
    POST("POST"),
}

/**
 * Configuration for a built-in [WebSearchProvider].
 *
 * Security invariant: [toString] redacts [apiKey] so credentials are never
 * leaked into logs or exception summaries.
 */
data class WebSearchProviderConfig(
    val type: WebSearchProviderType,
    val endpointUrl: String = type.defaultEndpointUrl.orEmpty(),
    val apiKey: String? = null,
    val customHttpMethod: CustomJsonHttpMethod = CustomJsonHttpMethod.GET,
) {
    override fun toString(): String =
        "WebSearchProviderConfig(type=$type, endpointUrl=${McpServerConfig.redactEndpointUrl(endpointUrl)}, " +
            "apiKey=${if (apiKey.isNullOrEmpty()) "null" else "<redacted>"}, " +
            "customHttpMethod=$customHttpMethod)"
}

/**
 * Prepared outbound HTTP request emitted by a [WebSearchProvider].
 *
 * [toString] redacts [headers] to prevent accidental secret logging.
 */
data class PreparedSearchRequest(
    val url: String,
    val method: String,
    val headers: Map<String, String> = emptyMap(),
    val body: ByteArray? = null,
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is PreparedSearchRequest) return false
        return url == other.url &&
            method == other.method &&
            headers == other.headers &&
            body.contentEquals(other.body)
    }

    override fun hashCode(): Int {
        var result = url.hashCode()
        result = 31 * result + method.hashCode()
        result = 31 * result + headers.hashCode()
        result = 31 * result + (body?.contentHashCode() ?: 0)
        return result
    }

    override fun toString(): String =
        "PreparedSearchRequest(url=$url, method=$method, headerCount=${headers.size}, bodyBytes=${body?.size ?: 0})"
}

/**
 * Validated, deduplicated search result item parsed from a provider response.
 */
data class WebSearchResultItem(
    val title: String?,
    val url: String,
    val host: String,
    val snippet: String,
)

/**
 * Pluggable search provider contract translating a sanitized `(query, maxResults)`
 * pair into a minimal HTTP request and parsing the JSON response into validated
 * [WebSearchResultItem]s.
 *
 * Privacy invariant: implementations MUST transmit ONLY the single sanitized
 * query string and result limit—never conversation history, system prompts, or
 * user metadata.
 */
interface WebSearchProvider {
    val providerName: String

    fun buildRequest(query: String, maxResults: Int): PreparedSearchRequest

    fun parseResponse(responseBody: String, maxResults: Int): List<WebSearchResultItem>?

    /**
     * Optional hook allowing providers to classify a non-parseable HTTP 200
     * body (such as an MCP JSON-RPC `isError: true` rate-limit payload) into a
     * specific [WebSearchTool.SearchErrorCode].
     */
    fun detectErrorCode(responseBody: String): WebSearchTool.SearchErrorCode? = null

    companion object {
        fun fromConfig(config: WebSearchProviderConfig): WebSearchProvider =
            ConfigurableWebSearchProvider(config)
    }
}

/**
 * Built-in pure-Kotlin [WebSearchProvider] supporting keyless free providers
 * (Exa, Parallel, TinyFish), keyed providers (DeepSeek Web Search, Brave,
 * Tavily, Keenable), SearXNG, and Custom JSON search endpoints over [SafeHttpClient].
 */
class ConfigurableWebSearchProvider(
    val config: WebSearchProviderConfig,
) : WebSearchProvider {

    companion object {
        internal const val MAX_TITLE_CHARS: Int = 200
        internal const val MAX_SNIPPET_CHARS: Int = 600
        private val HEX_UPPER: CharArray = "0123456789ABCDEF".toCharArray()

        /**
         * RFC 3986 UTF-8 percent-encoder safe on Android API 24+ without
         * relying on API 33 `URLEncoder.encode(String, Charset)`.
         */
        internal fun percentEncodeUtf8(raw: String): String {
            val bytes = raw.toByteArray(Charsets.UTF_8)
            val sb = StringBuilder(bytes.size * 2)
            for (b in bytes) {
                val c = b.toInt() and 0xFF
                val isUnreserved = (c in 'A'.code..'Z'.code) ||
                    (c in 'a'.code..'z'.code) ||
                    (c in '0'.code..'9'.code) ||
                    c == '-'.code || c == '.'.code || c == '_'.code || c == '~'.code
                if (isUnreserved) {
                    sb.append(c.toChar())
                } else {
                    sb.append('%')
                    sb.append(HEX_UPPER[c ushr 4])
                    sb.append(HEX_UPPER[c and 0x0F])
                }
            }
            return sb.toString()
        }

        internal fun appendQueryParams(endpointUrl: String, params: List<Pair<String, String>>): String {
            val base = endpointUrl.trim().substringBefore('#')
            if (params.isEmpty()) return base
            val sb = StringBuilder(base.length + 64)
            sb.append(base)
            var sep = when {
                !base.contains('?') -> '?'
                base.endsWith('?') || base.endsWith('&') -> '\u0000'
                else -> '&'
            }
            for ((k, v) in params) {
                if (sep != '\u0000') {
                    sb.append(sep)
                }
                sb.append(percentEncodeUtf8(k))
                sb.append('=')
                sb.append(percentEncodeUtf8(v))
                sep = '&'
            }
            return sb.toString()
        }

        internal fun buildMinimalPostJson(query: String, maxResults: Int): ByteArray {
            val sb = StringBuilder(query.length + 48)
            sb.append("{\"query\":")
            appendJsonString(sb, query)
            sb.append(",\"max_results\":")
            sb.append(maxResults)
            sb.append('}')
            return sb.toString().toByteArray(Charsets.UTF_8)
        }

        internal fun buildDeepSeekSearchJson(query: String, maxResults: Int): ByteArray {
            val sb = StringBuilder(query.length + 56)
            sb.append("{\"query\":")
            appendJsonString(sb, query)
            sb.append(",\"count\":")
            sb.append(maxResults.coerceIn(1, 50))
            sb.append(",\"need_content\":false}")
            return sb.toString().toByteArray(Charsets.UTF_8)
        }

        internal fun buildExaMcpJson(query: String, maxResults: Int): ByteArray {
            val sb = StringBuilder(query.length + 140)
            sb.append("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",")
            sb.append("\"params\":{\"name\":\"web_search_exa\",\"arguments\":{\"query\":")
            appendJsonString(sb, query)
            sb.append(",\"numResults\":")
            sb.append(maxResults.coerceIn(1, 100))
            sb.append("}}}")
            return sb.toString().toByteArray(Charsets.UTF_8)
        }

        internal fun buildParallelMcpJson(query: String, maxResults: Int): ByteArray {
            val sb = StringBuilder(query.length * 2 + 180)
            sb.append("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",")
            sb.append("\"params\":{\"name\":\"web_search\",\"arguments\":{\"objective\":")
            appendJsonString(sb, query)
            sb.append(",\"search_queries\":[")
            appendJsonString(sb, query)
            sb.append("]}}}")
            return sb.toString().toByteArray(Charsets.UTF_8)
        }

        internal fun buildTinyFishMcpJson(query: String): ByteArray {
            val sb = StringBuilder(query.length + 110)
            sb.append("{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",")
            sb.append("\"params\":{\"name\":\"search\",\"arguments\":{\"query\":")
            appendJsonString(sb, query)
            sb.append("}}}")
            return sb.toString().toByteArray(Charsets.UTF_8)
        }

        internal fun appendJsonString(sb: StringBuilder, raw: String) {
            sb.append('"')
            for (i in raw.indices) {
                val ch = raw[i]
                when (ch) {
                    '"' -> sb.append("\\\"")
                    '\\' -> sb.append("\\\\")
                    '\b' -> sb.append("\\b")
                    '\u000C' -> sb.append("\\f")
                    '\n' -> sb.append("\\n")
                    '\r' -> sb.append("\\r")
                    '\t' -> sb.append("\\t")
                    else -> if (ch.code < 0x20) {
                        sb.append(String.format(Locale.ROOT, "\\u%04x", ch.code))
                    } else {
                        sb.append(ch)
                    }
                }
            }
            sb.append('"')
        }

        internal fun normalizeFieldText(raw: String?, maxChars: Int): String {
            if (raw.isNullOrBlank() || maxChars <= 0) return ""
            val sb = StringBuilder(minOf(raw.length, maxChars))
            var pendingSpace = false
            var i = 0
            while (i < raw.length && sb.length < maxChars) {
                val ch = raw[i]
                if (UntrustedContentEnvelope.isDangerousControlOrBidi(ch)) {
                    i++
                    continue
                }
                if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                    if (sb.isNotEmpty()) pendingSpace = true
                    i++
                    continue
                }
                if (pendingSpace) {
                    if (sb.length + 1 > maxChars) break
                    sb.append(' ')
                    pendingSpace = false
                }
                if (Character.isHighSurrogate(ch)) {
                    if (sb.length + 2 > maxChars) break
                    if (i + 1 < raw.length && Character.isLowSurrogate(raw[i + 1])) {
                        sb.append(ch)
                        sb.append(raw[i + 1])
                        i += 2
                        continue
                    }
                    i++
                    continue
                }
                if (Character.isLowSurrogate(ch)) {
                    i++
                    continue
                }
                sb.append(ch)
                i++
            }
            return sb.toString().trim()
        }
    }

    override val providerName: String
        get() = config.type.wireName

    override fun buildRequest(query: String, maxResults: Int): PreparedSearchRequest {
        val endpoint = config.endpointUrl.trim()
        if (endpoint.isEmpty()) {
            throw WebSearchConfigurationException("Search provider endpoint URL is not configured.")
        }

        val apiKey = if (config.type.supportsApiKey) config.apiKey?.trim().orEmpty() else ""
        if (apiKey.isNotEmpty() && !SafeHttpClient.isValidHeaderValue(apiKey)) {
            throw WebSearchConfigurationException("Search provider API key contains invalid characters.")
        }

        val headers = LinkedHashMap<String, String>(4)
        headers["Accept"] = "application/json"

        return when (config.type) {
            WebSearchProviderType.EXA -> {
                headers["Accept"] = "application/json, text/event-stream"
                headers["Content-Type"] = "application/json; charset=utf-8"
                PreparedSearchRequest(
                    url = endpoint.substringBefore('#'),
                    method = "POST",
                    headers = headers,
                    body = buildExaMcpJson(query, maxResults),
                )
            }

            WebSearchProviderType.PARALLEL -> {
                headers["Accept"] = "application/json, text/event-stream"
                headers["Content-Type"] = "application/json; charset=utf-8"
                PreparedSearchRequest(
                    url = endpoint.substringBefore('#'),
                    method = "POST",
                    headers = headers,
                    body = buildParallelMcpJson(query, maxResults),
                )
            }

            WebSearchProviderType.TINYFISH -> {
                headers["Accept"] = "application/json, text/event-stream"
                headers["Content-Type"] = "application/json; charset=utf-8"
                headers["X-TinyFish-Access-Mode"] = "keyless"
                PreparedSearchRequest(
                    url = endpoint.substringBefore('#'),
                    method = "POST",
                    headers = headers,
                    body = buildTinyFishMcpJson(query),
                )
            }

            WebSearchProviderType.DEEPSEEK -> {
                if (apiKey.isEmpty()) {
                    throw WebSearchConfigurationException("DeepSeek web search requires an API key.")
                }
                headers["Authorization"] = "Bearer $apiKey"
                headers["Content-Type"] = "application/json; charset=utf-8"
                PreparedSearchRequest(
                    url = endpoint.substringBefore('#'),
                    method = "POST",
                    headers = headers,
                    body = buildDeepSeekSearchJson(query, maxResults),
                )
            }

            WebSearchProviderType.BRAVE -> {
                if (apiKey.isEmpty()) {
                    throw WebSearchConfigurationException("Brave search requires an API key.")
                }
                headers["X-Subscription-Token"] = apiKey
                PreparedSearchRequest(
                    url = appendQueryParams(
                        endpoint,
                        listOf("q" to query, "count" to maxResults.toString()),
                    ),
                    method = "GET",
                    headers = headers,
                    body = null,
                )
            }

            WebSearchProviderType.TAVILY -> {
                if (apiKey.isEmpty()) {
                    throw WebSearchConfigurationException("Tavily search requires an API key.")
                }
                headers["Authorization"] = "Bearer $apiKey"
                headers["Content-Type"] = "application/json; charset=utf-8"
                PreparedSearchRequest(
                    url = endpoint.substringBefore('#'),
                    method = "POST",
                    headers = headers,
                    body = buildMinimalPostJson(query, maxResults),
                )
            }

            WebSearchProviderType.KEENABLE -> {
                if (apiKey.isEmpty()) {
                    throw WebSearchConfigurationException("Keenable search requires an API key.")
                }
                headers["X-API-Key"] = apiKey
                headers["Content-Type"] = "application/json; charset=utf-8"
                PreparedSearchRequest(
                    url = endpoint.substringBefore('#'),
                    method = "POST",
                    headers = headers,
                    body = buildMinimalPostJson(query, maxResults),
                )
            }

            WebSearchProviderType.SEARXNG -> {
                if (apiKey.isNotEmpty()) {
                    headers["Authorization"] = "Bearer $apiKey"
                }
                PreparedSearchRequest(
                    url = appendQueryParams(
                        endpoint,
                        listOf("q" to query, "format" to "json"),
                    ),
                    method = "GET",
                    headers = headers,
                    body = null,
                )
            }

            WebSearchProviderType.CUSTOM_JSON -> {
                if (apiKey.isNotEmpty()) {
                    headers["Authorization"] = "Bearer $apiKey"
                }
                when (config.customHttpMethod) {
                    CustomJsonHttpMethod.GET -> PreparedSearchRequest(
                        url = appendQueryParams(
                            endpoint,
                            listOf("q" to query, "max_results" to maxResults.toString()),
                        ),
                        method = "GET",
                        headers = headers,
                        body = null,
                    )

                    CustomJsonHttpMethod.POST -> {
                        headers["Content-Type"] = "application/json; charset=utf-8"
                        PreparedSearchRequest(
                            url = endpoint.substringBefore('#'),
                            method = "POST",
                            headers = headers,
                            body = buildMinimalPostJson(query, maxResults),
                        )
                    }
                }
            }
        }
    }

    override fun parseResponse(responseBody: String, maxResults: Int): List<WebSearchResultItem>? {
        val rawResults: List<*> = when (config.type) {
            WebSearchProviderType.EXA -> parseExaResults(responseBody) ?: return null
            WebSearchProviderType.PARALLEL,
            WebSearchProviderType.TINYFISH -> parseMcpTextResults(responseBody) ?: return null

            WebSearchProviderType.DEEPSEEK -> {
                val parsed = parseJsonOrNull(responseBody) ?: return null
                val root = parsed as? Map<*, *> ?: return null
                root["results"] as? List<*> ?: return null
            }

            WebSearchProviderType.BRAVE -> {
                val parsed = parseJsonOrNull(responseBody) ?: return null
                val root = parsed as? Map<*, *> ?: return null
                val webObj = root["web"] as? Map<*, *>
                val webResults = webObj?.get("results") as? List<*>
                val topResults = root["results"] as? List<*>
                when {
                    webResults != null -> webResults
                    topResults != null -> topResults
                    webObj != null && !webObj.containsKey("results") -> emptyList<Any?>()
                    else -> return null
                }
            }

            WebSearchProviderType.TAVILY,
            WebSearchProviderType.KEENABLE,
            WebSearchProviderType.SEARXNG -> {
                val parsed = parseJsonOrNull(responseBody) ?: return null
                val root = parsed as? Map<*, *> ?: return null
                root["results"] as? List<*> ?: return null
            }

            WebSearchProviderType.CUSTOM_JSON -> {
                val parsed = parseJsonOrNull(responseBody) ?: return null
                when (parsed) {
                    is Map<*, *> -> parsed["results"] as? List<*> ?: return null
                    is List<*> -> parsed
                    else -> return null
                }
            }
        }

        val deduped = LinkedHashMap<String, WebSearchResultItem>()
        for (entry in rawResults) {
            if (deduped.size >= maxResults) break
            val item = entry as? Map<*, *> ?: continue

            val rawUrl = (item["url"] as? String)?.trim() ?: continue
            val host = ToolOrchestrator.extractNormalizedHostFromUrl(rawUrl) ?: continue

            val title = normalizeFieldText(item["title"] as? String, MAX_TITLE_CHARS)
                .takeIf { it.isNotEmpty() }

            val snippetRaw = when (config.type) {
                WebSearchProviderType.BRAVE ->
                    (item["description"] as? String)
                        ?: (item["snippet"] as? String)
                        ?: (item["content"] as? String)

                WebSearchProviderType.EXA,
                WebSearchProviderType.TINYFISH ->
                    (item["snippet"] as? String)
                        ?: (item["content"] as? String)
                        ?: (item["description"] as? String)

                WebSearchProviderType.PARALLEL -> {
                    val excerpts = item["excerpts"] as? List<*>
                    val joined = excerpts
                        ?.mapNotNull { it as? String }
                        ?.joinToString("\n")
                        ?.takeIf { it.isNotBlank() }
                    joined
                        ?: (item["snippet"] as? String)
                        ?: (item["content"] as? String)
                }

                WebSearchProviderType.DEEPSEEK ->
                    (item["summary"] as? String)
                        ?: (item["snippet"] as? String)
                        ?: (item["content"] as? String)

                WebSearchProviderType.TAVILY,
                WebSearchProviderType.SEARXNG ->
                    (item["content"] as? String)
                        ?: (item["snippet"] as? String)
                        ?: (item["description"] as? String)

                WebSearchProviderType.KEENABLE ->
                    (item["snippet"] as? String)
                        ?: (item["content"] as? String)
                        ?: (item["description"] as? String)

                WebSearchProviderType.CUSTOM_JSON ->
                    (item["snippet"] as? String)
                        ?: (item["content"] as? String)
                        ?: (item["description"] as? String)
            }
            val snippet = normalizeFieldText(snippetRaw, MAX_SNIPPET_CHARS)

            val existing = deduped[rawUrl]
            if (existing == null) {
                deduped[rawUrl] = WebSearchResultItem(
                    title = title,
                    url = rawUrl,
                    host = host,
                    snippet = snippet,
                )
            } else if (existing.title == null && title != null) {
                deduped[rawUrl] = existing.copy(title = title)
            }
        }
        return deduped.values.toList()
    }

    private fun parseJsonOrNull(raw: String): Any? =
        try {
            LocalServerChatClient.MinimalJson.parse(raw)
        } catch (_: IllegalArgumentException) {
            null
        }

    /**
     * Parses either a plain JSON body or a bounded SSE (`text/event-stream`)
     * body whose `data:` frames carry JSON-RPC payloads, returning the first
     * frame that contains a JSON-RPC `result` (falling back to the last valid
     * frame). Never throws on malformed frames.
     */
    private fun parseJsonRpcEnvelope(responseBody: String): Any? {
        val trimmed = responseBody.trim()
        if (trimmed.isEmpty()) return null
        if (trimmed.startsWith("{")) return parseJsonOrNull(trimmed)

        var fallback: Any? = null
        val data = StringBuilder()
        for (rawLine in responseBody.lineSequence()) {
            val line = rawLine.trimEnd('\r')
            if (line.startsWith("data:")) {
                val chunk = line.substring(5).trimStart()
                if (data.isNotEmpty()) data.append('\n')
                data.append(chunk)
                continue
            }
            if (line.isNotBlank()) continue
            val payload = data.toString().trim()
            data.setLength(0)
            if (payload.isEmpty() || payload == "[DONE]") continue
            val parsed = parseJsonOrNull(payload) ?: continue
            if ((parsed as? Map<*, *>)?.containsKey("result") == true) return parsed
            if (fallback == null) fallback = parsed
        }
        val tailPayload = data.toString().trim()
        if (tailPayload.isNotEmpty() && tailPayload != "[DONE]") {
            val parsed = parseJsonOrNull(tailPayload)
            if (parsed != null) {
                if ((parsed as? Map<*, *>)?.containsKey("result") == true) return parsed
                if (fallback == null) fallback = parsed
            }
        }
        return fallback
    }

    private fun mcpTextBlocks(responseBody: String): List<String>? {
        val root = parseJsonRpcEnvelope(responseBody) as? Map<*, *> ?: return null
        val result = root["result"] as? Map<*, *> ?: return null
        if (result["isError"] == true) return null
        val content = result["content"] as? List<*> ?: return null
        // One tool call can return a status message followed by several text blocks.
        return content.mapNotNull { entry ->
            val block = entry as? Map<*, *> ?: return@mapNotNull null
            // Some Parallel responses omit the type on a text block.
            if (block["type"] != null && block["type"] != "text") return@mapNotNull null
            (block["text"] as? String)?.takeIf { it.isNotBlank() }
        }.takeIf { it.isNotEmpty() }
    }

    override fun detectErrorCode(responseBody: String): WebSearchTool.SearchErrorCode? {
        val root = parseJsonRpcEnvelope(responseBody) as? Map<*, *> ?: return null

        // 1. Check MCP / Exa _meta rate-limit flags at root or result level.
        val result = root["result"] as? Map<*, *>
        val rootMeta = root["_meta"] as? Map<*, *>
        val resultMeta = result?.get("_meta") as? Map<*, *>
        if (hasRateLimitMetaFlag(rootMeta) || hasRateLimitMetaFlag(resultMeta)) {
            return WebSearchTool.SearchErrorCode.RATE_LIMITED
        }

        // 2. Check MCP result with isError == true (or non-result error prose)
        // and inspect text blocks for rate limits.
        if (result != null) {
            val texts = extractAnyMcpTextBlocks(result)
            val isExplicitError = result["isError"] == true
            val hasStructuredUrl = texts.any { t ->
                t.contains("URL:", ignoreCase = true) || t.contains("\"url\"", ignoreCase = true)
            }
            if ((isExplicitError || !hasStructuredUrl) && texts.any(::containsRateLimitSignal)) {
                return WebSearchTool.SearchErrorCode.RATE_LIMITED
            }
        }

        // 3. Check JSON-RPC error object or REST error message.
        val rpcError = root["error"]
        when (rpcError) {
            is Map<*, *> -> {
                val code = (rpcError["code"] as? Number)?.toInt()
                val msg = (rpcError["message"] as? String).orEmpty()
                if (code == 429 || code == -32029 || containsRateLimitSignal(msg)) {
                    return WebSearchTool.SearchErrorCode.RATE_LIMITED
                }
            }
            is String -> if (containsRateLimitSignal(rpcError)) {
                return WebSearchTool.SearchErrorCode.RATE_LIMITED
            }
        }
        val topMessage = (root["message"] as? String).orEmpty()
        if (containsRateLimitSignal(topMessage)) {
            return WebSearchTool.SearchErrorCode.RATE_LIMITED
        }
        return null
    }

    private fun hasRateLimitMetaFlag(meta: Map<*, *>?): Boolean {
        if (meta == null) return false
        if (meta["ai.exa/rateLimited"] == true) return true
        return meta.entries.any { (k, v) ->
            val key = k as? String ?: return@any false
            key.contains("ratelimit", ignoreCase = true) &&
                (v == true || (v as? String).equals("true", ignoreCase = true))
        }
    }

    private fun extractAnyMcpTextBlocks(result: Map<*, *>): List<String> {
        val content = result["content"] as? List<*> ?: return emptyList()
        return content.mapNotNull { entry ->
            val block = entry as? Map<*, *> ?: return@mapNotNull null
            (block["text"] as? String)?.takeIf { it.isNotBlank() }
        }
    }

    private fun containsRateLimitSignal(text: String): Boolean {
        if (text.isBlank()) return false
        val lower = text.lowercase(Locale.ROOT)
        return lower.contains("rate limit") ||
            lower.contains("rate-limit") ||
            lower.contains("ratelimit") ||
            lower.contains("too many requests") ||
            lower.contains("quota exceeded") ||
            lower.contains("limit exceeded") ||
            lower.contains("http 429") ||
            lower.contains("status 429")
    }

    private fun parseMcpTextResults(responseBody: String): List<*>? {
        val blocks = mcpTextBlocks(responseBody) ?: return null
        val batches = blocks.mapNotNull { text ->
            val payload = parseJsonOrNull(text.trim()) as? Map<*, *>
            payload?.get("results") as? List<*>
        }
        // An explicit empty results array is valid. No parseable batch is an error.
        return batches.takeIf { it.isNotEmpty() }?.flatten()
    }

    private fun parseExaResults(responseBody: String): List<*>? {
        val texts = mcpTextBlocks(responseBody) ?: return null
        val blocks = texts.asSequence().flatMap { text ->
            text.replace("\r\n", "\n").replace('\r', '\n').splitToSequence("\n\n---\n\n")
        }
        val out = ArrayList<Any?>()
        var sawNonBlankBlock = false
        for (block in blocks) {
            if (block.isBlank()) continue
            sawNonBlankBlock = true
            var title: String? = null
            var url: String? = null
            val snippetSb = StringBuilder()
            var inSnippet = false
            for (rawLine in block.lineSequence()) {
                val line = rawLine.trim()
                if (line.isEmpty()) continue
                when {
                    line.startsWith("Title:", ignoreCase = true) -> {
                        title = line.substring("Title:".length).trim()
                            .takeIf { it.isNotEmpty() && !it.equals("N/A", ignoreCase = true) }
                        inSnippet = false
                    }
                    line.startsWith("URL:", ignoreCase = true) -> {
                        url = line.substring("URL:".length).trim().takeIf { it.isNotEmpty() }
                        inSnippet = false
                    }
                    line.startsWith("Highlights:", ignoreCase = true) ||
                        line.startsWith("Text:", ignoreCase = true) ||
                        line.startsWith("Snippet:", ignoreCase = true) -> {
                        inSnippet = true
                        val rest = line.substringAfter(':').trim()
                        if (rest.isNotEmpty()) snippetSb.append(rest).append(' ')
                    }
                    line.startsWith("Published:", ignoreCase = true) ||
                        line.startsWith("Author:", ignoreCase = true) -> {
                        inSnippet = false
                    }
                    inSnippet -> snippetSb.append(line).append(' ')
                }
            }
            if (url.isNullOrEmpty()) continue
            out.add(
                mapOf(
                    "url" to url,
                    "title" to title,
                    "snippet" to snippetSb.toString().trim(),
                )
            )
        }
        if (out.isEmpty() && sawNonBlankBlock) {
            return if (isExplicitExaEmptyResult(texts)) emptyList<Any?>() else null
        }
        return out
    }

    private fun isExplicitExaEmptyResult(texts: List<String>): Boolean {
        if (texts.isEmpty() || texts.any(::containsRateLimitSignal)) return false
        return texts.all { raw ->
            val trimmed = raw.trim()
            val lower = trimmed.lowercase(Locale.ROOT).removeSuffix(".")
            lower == "no results found" ||
                lower == "no search results found" ||
                lower.startsWith("no results found for ") ||
                lower.startsWith("no search results found for ") ||
                lower == "0 results" ||
                lower == "0 results found" ||
                lower == "found 0 results" ||
                ((parseJsonOrNull(trimmed) as? Map<*, *>)?.get("results") as? List<*>)?.isEmpty() == true
        }
    }
}

/**
 * Thrown internally when a [WebSearchProvider] is missing required endpoint or
 * credential configuration; never includes raw API keys in [message].
 */
class WebSearchConfigurationException(message: String) : IllegalStateException(message)

/**
 * Headless `web_search` tool handler composing a pluggable [WebSearchProvider],
 * [SafeHttpClient], and [UntrustedContentEnvelope].
 *
 * Privacy & security invariants:
 * - Strict zero-history-leakage: accepts ONLY a single `query` string (trimmed,
 *   control/BiDi characters stripped, length capped at [MAX_QUERY_CHARS] = 256,
 *   blank queries rejected) and `maxResults` in `1..10` (default `5`). Never
 *   accepts or transmits conversation history, system prompts, or user metadata.
 * - Never logs or leaks API keys in error messages, [SourceCitation]s, or tool
 *   outputs; defaults `maxRedirects = 0` so custom auth headers such as
 *   `X-Subscription-Token` are never forwarded across HTTP redirects.
 * - Runs all network I/O inside `withContext(ioDispatcher)` wrapped in
 *   [runCatchingNonCancellation], forwarding `remainingBudgetMs` into
 *   [SafeHttpClient].
 * - Validates every returned result URL (`http`/`https` only, no userinfo or
 *   control characters), wraps combined snippets in
 *   [UntrustedContentEnvelope.wrapDetailed] (`source = "web_search:<provider>"`),
 *   ALWAYS returns `taintsTurn = true` on success, and emits deduplicated
 *   [SourceCitation]s.
 */
class WebSearchTool(
    private val provider: WebSearchProvider,
    private val httpClient: SafeHttpClient = SafeHttpClient(),
    private val config: Config = Config(),
    private val ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val nonceProvider: () -> String = { UntrustedContentEnvelope.generateNonce() },
    private val fallbackProviders: List<WebSearchProvider> = emptyList(),
    private val clockNanos: () -> Long = System::nanoTime,
) : ToolHandler {

    constructor(
        providerConfig: WebSearchProviderConfig,
        httpClient: SafeHttpClient = SafeHttpClient(),
        config: Config = Config(),
        ioDispatcher: CoroutineDispatcher = Dispatchers.IO,
        nonceProvider: () -> String = { UntrustedContentEnvelope.generateNonce() },
        fallbackProviders: List<WebSearchProvider> = defaultKeylessFallbacksFor(providerConfig),
        clockNanos: () -> Long = System::nanoTime,
    ) : this(
        provider = WebSearchProvider.fromConfig(providerConfig),
        httpClient = httpClient,
        config = config,
        ioDispatcher = ioDispatcher,
        nonceProvider = nonceProvider,
        fallbackProviders = fallbackProviders,
        clockNanos = clockNanos,
    )

    companion object {
        const val TOOL_NAME: String = "web_search"
        const val MAX_QUERY_CHARS: Int = 256
        const val MIN_MAX_RESULTS: Int = 1
        const val DEFAULT_MAX_RESULTS: Int = 5
        const val MAX_RESULTS_CAP: Int = 10
        const val DEFAULT_MAX_OUTPUT_CHARS: Int = UntrustedContentEnvelope.DEFAULT_MAX_CHARS
        const val DEFAULT_MAX_TRANSIENT_RETRIES: Int = 1

        private const val NANOS_PER_MS: Long = 1_000_000L
        private const val MIN_RETRY_BUDGET_MS: Long = 2_000L
        private const val MULTI_PROVIDER_PER_ATTEMPT_CAP_MS: Long = 10_000L

        internal val KEYLESS_FALLBACK_ORDER: List<WebSearchProviderType> = listOf(
            WebSearchProviderType.PARALLEL,
            WebSearchProviderType.TINYFISH,
            WebSearchProviderType.EXA,
        )

        /**
         * Returns the ordered remaining built-in keyless fallback providers when
         * [providerConfig] targets one of the default keyless endpoints
         * (`PARALLEL`, `TINYFISH`, `EXA`). Custom/loopback endpoints keep an
         * empty fallback list so custom deployments and loopback tests stay
         * strictly scoped to the configured endpoint.
         */
        fun defaultKeylessFallbacksFor(providerConfig: WebSearchProviderConfig): List<WebSearchProvider> {
            val type = providerConfig.type
            if (type !in KEYLESS_FALLBACK_ORDER) return emptyList()
            val defaultUrl = type.defaultEndpointUrl ?: return emptyList()
            if (!providerConfig.endpointUrl.trim().equals(defaultUrl, ignoreCase = true)) {
                return emptyList()
            }
            return KEYLESS_FALLBACK_ORDER
                .filter { it != type }
                .map { fallbackType ->
                    WebSearchProvider.fromConfig(WebSearchProviderConfig(type = fallbackType))
                }
        }

        private val JSON_CONTENT_TYPES: Set<String> = setOf("application/json", "text/event-stream")

        /**
         * Header names that are either non-secret or automatically stripped by
         * [SafeHttpClient] on cross-origin redirects. Any request carrying a
         * header outside this set (e.g. `X-Subscription-Token`, `X-Api-Key`)
         * unconditionally forces `maxRedirects = 0`.
         */
        private val REDIRECT_SAFE_OR_STRIPPED_HEADERS: Set<String> = setOf(
            "accept",
            "content-type",
            "authorization",
            "proxy-authorization",
            "cookie",
        )

        /**
         * Sanitizes a search query: replaces ASCII whitespace (`\t`, `\r`, `\n`)
         * with spaces, strips all other ASCII control and Unicode BiDi
         * override/isolate characters, collapses runs of spaces, trims, and
         * caps length to [MAX_QUERY_CHARS] (256) without splitting UTF-16
         * surrogate pairs. Returns `null` if blank after sanitization.
         */
        fun sanitizeQuery(rawQuery: String?): String? {
            if (rawQuery.isNullOrBlank()) return null
            val sb = StringBuilder(minOf(rawQuery.length, MAX_QUERY_CHARS))
            var pendingSpace = false
            var i = 0
            while (i < rawQuery.length && sb.length < MAX_QUERY_CHARS) {
                val ch = rawQuery[i]
                if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                    if (sb.isNotEmpty()) pendingSpace = true
                    i++
                    continue
                }
                if (ch.code < 0x20 || ch.code == 0x7F || UntrustedContentEnvelope.isDangerousControlOrBidi(ch)) {
                    i++
                    continue
                }
                if (pendingSpace) {
                    if (sb.length + 1 > MAX_QUERY_CHARS) break
                    sb.append(' ')
                    pendingSpace = false
                }
                if (Character.isHighSurrogate(ch)) {
                    if (sb.length + 2 > MAX_QUERY_CHARS) break
                    if (i + 1 < rawQuery.length && Character.isLowSurrogate(rawQuery[i + 1])) {
                        sb.append(ch)
                        sb.append(rawQuery[i + 1])
                        i += 2
                        continue
                    }
                    i++
                    continue
                }
                if (Character.isLowSurrogate(ch)) {
                    i++
                    continue
                }
                sb.append(ch)
                i++
            }
            val cleaned = sb.toString().trim()
            return cleaned.takeIf { it.isNotEmpty() }
        }
    }

    data class Config(
        val defaultMaxResults: Int = DEFAULT_MAX_RESULTS,
        val maxOutputChars: Int = DEFAULT_MAX_OUTPUT_CHARS,
        /**
         * Maximum HTTP redirects allowed for search API calls. Defaults to `0`
         * so provider API key headers (including `X-Subscription-Token`) are
         * never forwarded across redirects.
         */
        val maxRedirects: Int = 0,
        val httpConfigOverride: SafeHttpClient.Config? = null,
        val maxTransientRetries: Int = DEFAULT_MAX_TRANSIENT_RETRIES,
    ) {
        init {
            require(defaultMaxResults in MIN_MAX_RESULTS..MAX_RESULTS_CAP) {
                "defaultMaxResults must be in $MIN_MAX_RESULTS..$MAX_RESULTS_CAP, got $defaultMaxResults"
            }
            require(maxOutputChars >= 1) {
                "maxOutputChars must be >= 1, got $maxOutputChars"
            }
            require(maxRedirects >= 0) {
                "maxRedirects must be non-negative, got $maxRedirects"
            }
            require(maxTransientRetries >= 0) {
                "maxTransientRetries must be non-negative, got $maxTransientRetries"
            }
        }
    }

    data class WebSearchRequest(
        val query: String,
        val maxResults: Int = DEFAULT_MAX_RESULTS,
    ) {
        init {
            require(query.isNotBlank()) { "query must not be blank" }
            require(maxResults in MIN_MAX_RESULTS..MAX_RESULTS_CAP) {
                "maxResults must be in $MIN_MAX_RESULTS..$MAX_RESULTS_CAP, got $maxResults"
            }
        }
    }

    enum class SearchErrorCode {
        INVALID_QUERY,
        MISCONFIGURED,
        RATE_LIMITED,
        INVALID_RESPONSE,
        HTTP_FAILURE,
    }

    sealed class SearchOutcome {
        data class Success(
            val sanitizedQuery: String,
            val wrappedContent: String,
            val results: List<WebSearchResultItem>,
            val citations: List<SourceCitation>,
            val wasTruncated: Boolean,
        ) : SearchOutcome()

        data class Failure(
            val safeMessage: String,
            val errorCode: SearchErrorCode,
            val httpErrorCode: SafeHttpClient.ErrorCode? = null,
            val httpStatus: Int? = null,
        ) : SearchOutcome()
    }

    override suspend fun execute(
        request: ToolCallRequest,
        context: ToolExecutionContext,
    ): ToolExecutionResult {
        if (context.remainingBudgetMs <= 0L) {
            return ToolExecutionResult(
                callId = request.callId,
                toolName = request.toolName,
                content = mapHttpErrorToSafeMessage(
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
                content = "Invalid web_search arguments: expected a JSON object with a non-empty 'query' string.",
                isError = true,
                taintsTurn = false,
                citations = emptyList(),
            )

        return when (
            val outcome = search(
                request = parsedRequest,
                remainingBudgetMs = context.remainingBudgetMs,
                nonce = context.turnNonce,
            )
        ) {
            is SearchOutcome.Success -> ToolExecutionResult(
                callId = request.callId,
                toolName = request.toolName,
                content = outcome.wrappedContent,
                isError = false,
                taintsTurn = true,
                citations = outcome.citations,
            )

            is SearchOutcome.Failure -> ToolExecutionResult(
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
     * Executes a single privacy-scoped web search via [provider] (with bounded
     * transient retry and automatic failover across [fallbackProviders] for
     * built-in keyless providers) over [httpClient].
     */
    suspend fun search(
        request: WebSearchRequest,
        remainingBudgetMs: Long? = null,
        nonce: String = nonceProvider(),
    ): SearchOutcome {
        if (remainingBudgetMs != null && remainingBudgetMs <= 0L) {
            return SearchOutcome.Failure(
                safeMessage = "Web search failed: request timed out.",
                errorCode = SearchErrorCode.HTTP_FAILURE,
                httpErrorCode = SafeHttpClient.ErrorCode.TIMEOUT,
            )
        }

        val sanitizedQuery = sanitizeQuery(request.query)
            ?: return SearchOutcome.Failure(
                safeMessage = "Web search failed: query must not be blank.",
                errorCode = SearchErrorCode.INVALID_QUERY,
            )
        val effectiveMaxResults = request.maxResults.coerceIn(MIN_MAX_RESULTS, MAX_RESULTS_CAP)

        val candidates = ArrayList<WebSearchProvider>(1 + fallbackProviders.size).apply {
            add(provider)
            addAll(fallbackProviders)
        }
        val baseCfg = config.httpConfigOverride ?: httpClient.defaultConfig
        val totalBudgetMs = if (remainingBudgetMs != null) {
            minOf(baseCfg.totalBudgetMs, remainingBudgetMs).coerceAtLeast(1L)
        } else {
            baseCfg.totalBudgetMs
        }
        val deadlineNanos = clockNanos() + totalBudgetMs * NANOS_PER_MS

        var lastFailure: SearchOutcome.Failure? = null

        for ((providerIdx, activeProvider) in candidates.withIndex()) {
            val hasMoreProviders = providerIdx + 1 < candidates.size
            val prepared = try {
                activeProvider.buildRequest(sanitizedQuery, effectiveMaxResults)
            } catch (e: WebSearchConfigurationException) {
                val cfgFailure = SearchOutcome.Failure(
                    safeMessage = "Web search is not properly configured: ${e.message ?: "invalid configuration"}",
                    errorCode = SearchErrorCode.MISCONFIGURED,
                )
                if (!hasMoreProviders) return cfgFailure
                lastFailure = cfgFailure
                continue
            }

            var attempt = 0
            while (true) {
                val remainingMs = remainingBudgetFromDeadline(deadlineNanos)
                if (remainingMs <= 0L) {
                    return lastFailure ?: SearchOutcome.Failure(
                        safeMessage = "Web search failed: request timed out.",
                        errorCode = SearchErrorCode.HTTP_FAILURE,
                        httpErrorCode = SafeHttpClient.ErrorCode.TIMEOUT,
                    )
                }

                val perAttemptBudgetMs = if (hasMoreProviders) {
                    minOf(remainingMs, MULTI_PROVIDER_PER_ATTEMPT_CAP_MS).coerceAtLeast(1L)
                } else {
                    remainingMs
                }

                val outcome = executeSingleProviderAttempt(
                    activeProvider = activeProvider,
                    prepared = prepared,
                    sanitizedQuery = sanitizedQuery,
                    maxResults = effectiveMaxResults,
                    nonce = nonce,
                    baseCfg = baseCfg,
                    attemptBudgetMs = perAttemptBudgetMs,
                )
                if (outcome is SearchOutcome.Success) {
                    return outcome
                }
                val failure = outcome as SearchOutcome.Failure
                lastFailure = failure

                val remainingAfterAttemptMs = remainingBudgetFromDeadline(deadlineNanos)
                val shouldRetrySameProvider = attempt < config.maxTransientRetries &&
                    isRetryableTransientFailure(failure) &&
                    remainingAfterAttemptMs >= MIN_RETRY_BUDGET_MS
                if (shouldRetrySameProvider) {
                    attempt++
                    continue
                }

                if (hasMoreProviders && shouldFallbackToNextProvider(failure) && remainingAfterAttemptMs > 0L) {
                    break
                }
                return failure
            }
        }

        return lastFailure ?: SearchOutcome.Failure(
            safeMessage = "Web search failed: unexpected client error.",
            errorCode = SearchErrorCode.HTTP_FAILURE,
            httpErrorCode = SafeHttpClient.ErrorCode.NETWORK_ERROR,
        )
    }

    private suspend fun executeSingleProviderAttempt(
        activeProvider: WebSearchProvider,
        prepared: PreparedSearchRequest,
        sanitizedQuery: String,
        maxResults: Int,
        nonce: String,
        baseCfg: SafeHttpClient.Config,
        attemptBudgetMs: Long,
    ): SearchOutcome {
        val outcomeAttempt = runCatchingNonCancellation {
            val hasCustomRedirectUnsafeHeader = prepared.headers.keys.any { key ->
                key.lowercase(Locale.ROOT) !in REDIRECT_SAFE_OR_STRIPPED_HEADERS
            }
            val effectiveRedirects = if (hasCustomRedirectUnsafeHeader) {
                0
            } else {
                minOf(baseCfg.maxRedirects, config.maxRedirects)
            }
            val httpResult = httpClient.requestSuspend(
                url = prepared.url,
                method = prepared.method,
                headers = prepared.headers,
                requestBody = prepared.body,
                config = baseCfg.copy(
                    totalBudgetMs = attemptBudgetMs,
                    maxRedirects = effectiveRedirects,
                    allowedContentTypes = JSON_CONTENT_TYPES,
                    allowJsonSuffixMediaTypes = true,
                    allowVpnFakeIp = true,
                    useSystemProxyIfTrusted = true,
                ),
                dispatcher = ioDispatcher,
            )
            when (httpResult) {
                is SafeHttpClient.Result.Failure -> {
                    val errorCode = if (
                        httpResult.code == SafeHttpClient.ErrorCode.HTTP_ERROR &&
                        httpResult.httpStatus == 429
                    ) {
                        SearchErrorCode.RATE_LIMITED
                    } else {
                        SearchErrorCode.HTTP_FAILURE
                    }
                    SearchOutcome.Failure(
                        safeMessage = mapHttpErrorToSafeMessage(httpResult),
                        errorCode = errorCode,
                        httpErrorCode = httpResult.code,
                        httpStatus = httpResult.httpStatus,
                    )
                }

                is SafeHttpClient.Result.Success -> processSearchResponse(
                    activeProvider = activeProvider,
                    sanitizedQuery = sanitizedQuery,
                    responseBody = httpResult.response.body,
                    maxResults = maxResults,
                    nonce = nonce,
                )
            }
        }
        val unexpectedError = outcomeAttempt.exceptionOrNull()
        if (unexpectedError is Error) throw unexpectedError

        return outcomeAttempt.getOrElse {
            SearchOutcome.Failure(
                safeMessage = "Web search failed: unexpected client error.",
                errorCode = SearchErrorCode.HTTP_FAILURE,
                httpErrorCode = SafeHttpClient.ErrorCode.NETWORK_ERROR,
            )
        }
    }

    private fun remainingBudgetFromDeadline(deadlineNanos: Long): Long {
        val diff = deadlineNanos - clockNanos()
        if (diff <= 0L) return 0L
        return (diff + NANOS_PER_MS - 1L) / NANOS_PER_MS
    }

    private fun isRetryableTransientFailure(failure: SearchOutcome.Failure): Boolean {
        if (failure.errorCode != SearchErrorCode.HTTP_FAILURE) return false
        return failure.httpErrorCode == SafeHttpClient.ErrorCode.NETWORK_ERROR ||
            failure.httpErrorCode == SafeHttpClient.ErrorCode.TIMEOUT
    }

    private fun shouldFallbackToNextProvider(failure: SearchOutcome.Failure): Boolean =
        when (failure.errorCode) {
            SearchErrorCode.RATE_LIMITED,
            SearchErrorCode.INVALID_RESPONSE -> true
            SearchErrorCode.HTTP_FAILURE -> when (failure.httpErrorCode) {
                SafeHttpClient.ErrorCode.TIMEOUT,
                SafeHttpClient.ErrorCode.NETWORK_ERROR,
                SafeHttpClient.ErrorCode.DISALLOWED_CONTENT_TYPE,
                SafeHttpClient.ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED,
                SafeHttpClient.ErrorCode.DECOMPRESSED_SIZE_LIMIT_EXCEEDED -> true
                SafeHttpClient.ErrorCode.HTTP_ERROR -> {
                    val status = failure.httpStatus
                    status == 401 || status == 403 || status == 429 || (status != null && status in 500..599)
                }
                SafeHttpClient.ErrorCode.SSRF_BLOCKED ->
                    failure.safeMessage.contains("could not be resolved", ignoreCase = true)
                else -> false
            }
            SearchErrorCode.INVALID_QUERY,
            SearchErrorCode.MISCONFIGURED -> false
        }

    /**
     * Parses `web_search` JSON arguments (`{"query": "...", "max_results": 5}`).
     * Accepts common query aliases (`q`, `search_query`) and numeric strings
     * (e.g. `"5"` -> `5`) for `max_results`, while strictly ignoring extra keys
     * (never forwarding conversation history or metadata). Returns `null` when
     * malformed or missing a non-blank query.
     */
    internal fun parseArgumentsJson(argumentsJson: String): WebSearchRequest? {
        if (argumentsJson.isBlank()) return null
        val parsed = try {
            LocalServerChatClient.MinimalJson.parse(argumentsJson) as? Map<*, *>
        } catch (_: IllegalArgumentException) {
            null
        } ?: return null

        val rawQuery = (parsed["query"] as? String)
            ?: (parsed["q"] as? String)
            ?: (parsed["search_query"] as? String)
        val sanitizedQuery = sanitizeQuery(rawQuery) ?: return null

        val rawMaxResults = parsed["max_results"] ?: parsed["maxResults"]
        val maxResults = when (rawMaxResults) {
            null -> config.defaultMaxResults
            is Number -> parseBoundedInt(rawMaxResults.toDouble()) ?: return null
            is String -> {
                val asDouble = rawMaxResults.trim().toDoubleOrNull() ?: return null
                parseBoundedInt(asDouble) ?: return null
            }
            else -> return null
        }

        return WebSearchRequest(
            query = sanitizedQuery,
            maxResults = maxResults,
        )
    }

    private fun parseBoundedInt(asDouble: Double): Int? {
        if (!asDouble.isFinite() || asDouble < MIN_MAX_RESULTS.toDouble()) return null
        return if (asDouble >= MAX_RESULTS_CAP.toDouble()) {
            MAX_RESULTS_CAP
        } else {
            asDouble.toInt().coerceIn(MIN_MAX_RESULTS, MAX_RESULTS_CAP)
        }
    }

    private fun processSearchResponse(
        activeProvider: WebSearchProvider,
        sanitizedQuery: String,
        responseBody: String,
        maxResults: Int,
        nonce: String,
    ): SearchOutcome {
        val rawItems = activeProvider.parseResponse(responseBody, maxResults)
        if (rawItems == null) {
            val detected = activeProvider.detectErrorCode(responseBody)
            if (detected == SearchErrorCode.RATE_LIMITED) {
                return SearchOutcome.Failure(
                    safeMessage = "Web search failed: provider rate limit exceeded.",
                    errorCode = SearchErrorCode.RATE_LIMITED,
                )
            }
            return SearchOutcome.Failure(
                safeMessage = "Web search failed: provider returned a malformed response.",
                errorCode = SearchErrorCode.INVALID_RESPONSE,
            )
        }

        // Defense-in-depth URL, host, title, and snippet normalization + deduplication
        // for both built-in and custom WebSearchProvider implementations.
        val validItems = LinkedHashMap<String, WebSearchResultItem>()
        for (item in rawItems) {
            if (validItems.size >= maxResults) break
            val cleanUrl = item.url.trim()
            val normalizedHost = ToolOrchestrator.extractNormalizedHostFromUrl(cleanUrl) ?: continue
            val cleanTitle = ConfigurableWebSearchProvider.normalizeFieldText(
                item.title,
                ConfigurableWebSearchProvider.MAX_TITLE_CHARS,
            ).takeIf { it.isNotEmpty() }
            val cleanSnippet = ConfigurableWebSearchProvider.normalizeFieldText(
                item.snippet,
                ConfigurableWebSearchProvider.MAX_SNIPPET_CHARS,
            )
            val existing = validItems[cleanUrl]
            if (existing == null) {
                validItems[cleanUrl] = WebSearchResultItem(
                    title = cleanTitle,
                    url = cleanUrl,
                    host = normalizedHost,
                    snippet = cleanSnippet,
                )
            } else if (existing.title == null && cleanTitle != null) {
                validItems[cleanUrl] = existing.copy(title = cleanTitle)
            }
        }

        val items = validItems.values.toList()
        val formatted = formatSearchResults(items)
        val wrapped = UntrustedContentEnvelope.wrapDetailed(
            source = "web_search:${activeProvider.providerName}",
            rawContent = formatted,
            maxChars = config.maxOutputChars,
            nonce = nonce,
        )

        val citations = items.map { item ->
            SourceCitation(
                url = item.url,
                title = item.title,
                host = item.host,
            )
        }

        return SearchOutcome.Success(
            sanitizedQuery = sanitizedQuery,
            wrappedContent = wrapped.wrapped,
            results = items,
            citations = citations,
            wasTruncated = wrapped.wasTruncated,
        )
    }

    private fun formatSearchResults(items: List<WebSearchResultItem>): String {
        if (items.isEmpty()) {
            return "No search results found."
        }
        val sb = StringBuilder(items.size * 192)
        items.forEachIndexed { idx, item ->
            if (idx > 0) sb.append("\n\n")
            sb.append(idx + 1).append(". ")
            sb.append(item.title ?: item.host)
            sb.append("\nURL: ").append(item.url)
            if (item.snippet.isNotEmpty()) {
                sb.append("\nSnippet: ").append(item.snippet)
            }
        }
        return sb.toString()
    }

    internal fun mapHttpErrorToSafeMessage(failure: SafeHttpClient.Result.Failure): String =
        when (failure.code) {
            SafeHttpClient.ErrorCode.SSRF_BLOCKED -> when (failure.ssrfCode) {
                SsrfGuard.RejectionCode.MALFORMED_URL ->
                    "Web search blocked: search endpoint URL is malformed."
                SsrfGuard.RejectionCode.DISALLOWED_SCHEME ->
                    "Web search blocked: search endpoint must use HTTPS."
                SsrfGuard.RejectionCode.EMBEDDED_USERINFO ->
                    "Web search blocked: search endpoint must not contain embedded credentials."
                SsrfGuard.RejectionCode.DISALLOWED_HOST ->
                    "Web search blocked: search endpoint host is not permitted."
                SsrfGuard.RejectionCode.DISALLOWED_PORT,
                SsrfGuard.RejectionCode.BLOCKED_LOCAL_PORT ->
                    "Web search blocked: search endpoint port is not permitted."
                SsrfGuard.RejectionCode.DNS_RESOLUTION_FAILED ->
                    "Web search failed: search provider host could not be resolved."
                SsrfGuard.RejectionCode.UNSAFE_IP_ADDRESS ->
                    "Web search blocked: requests to private or non-public addresses are not permitted."
                null ->
                    "Web search blocked by network security policy."
            }

            SafeHttpClient.ErrorCode.TOO_MANY_REDIRECTS,
            SafeHttpClient.ErrorCode.INVALID_REDIRECT ->
                "Web search blocked: unexpected HTTP redirect from search provider."

            SafeHttpClient.ErrorCode.TIMEOUT ->
                "Web search failed: request timed out."

            SafeHttpClient.ErrorCode.HTTP_ERROR ->
                when (failure.httpStatus) {
                    401, 403 -> "Web search failed: provider rejected authentication (HTTP ${failure.httpStatus})."
                    429 -> "Web search failed: provider rate limit exceeded (HTTP 429)."
                    null -> "Web search failed: provider returned an HTTP error."
                    else -> "Web search failed: provider returned HTTP ${failure.httpStatus}."
                }

            SafeHttpClient.ErrorCode.DISALLOWED_CONTENT_TYPE ->
                "Web search rejected: provider did not return JSON."

            SafeHttpClient.ErrorCode.UNSUPPORTED_CONTENT_ENCODING ->
                "Web search rejected: provider used an unsupported content encoding."

            SafeHttpClient.ErrorCode.WIRE_SIZE_LIMIT_EXCEEDED ->
                "Web search rejected: provider response exceeded download size limit."

            SafeHttpClient.ErrorCode.DECOMPRESSED_SIZE_LIMIT_EXCEEDED ->
                "Web search rejected: decompressed provider response exceeded size limit."

            SafeHttpClient.ErrorCode.NETWORK_ERROR ->
                "Web search failed: network or TLS connection error."
        }
}
