package com.mobiinfer.demo.tools

import com.mobiinfer.demo.LocalServerChatClient
import java.io.IOException
import java.io.Reader
import java.util.Locale

/**
 * Pure-Kotlin, zero-dependency Model Context Protocol (MCP) JSON-RPC 2.0 codec
 * and bounded Server-Sent Events (SSE) frame parser compatible with both
 * Streamable HTTP (`2025-03-26`) and legacy HTTP+SSE transports.
 *
 * Security invariants:
 * - Strictly validates `jsonrpc == "2.0"`, mutually exclusive `result`/`error`,
 *   and request/response `id` type+value equality.
 * - Sanitizes server-returned JSON-RPC error messages (stripping control/BiDi
 *   chars, neutralizing prompt-injection tokens, capping length, and omitting
 *   raw `error.data` payloads).
 * - Classifies discovered `tools/list` tools strictly fail-closed through
 *   [McpToolClassifier.classify], enforces [McpToolClassifier.isToolVisible],
 *   and assigns deterministic collision-resistant names via
 *   [McpToolClassifier.namespaceToolName].
 * - Wraps EVERY `tools/call` output in [UntrustedContentEnvelope.wrapDetailed]
 *   and ALWAYS sets `taintsTurn = true` (including when `isError == true` so
 *   untrusted server error text can never bypass turn taint).
 * - Parses SSE frames in O(N) linear time from a fixed-size character buffer
 *   WITHOUT calling unbounded `BufferedReader.readLine()`, enforcing strict
 *   per-event and per-line byte caps and max-event limits against OOM attacks.
 */
object McpProtocol {

    const val JSON_RPC_VERSION: String = "2.0"
    const val DEFAULT_PROTOCOL_VERSION: String = "2025-03-26"
    const val DEFAULT_CLIENT_NAME: String = "MobiInfer-Android"
    const val DEFAULT_CLIENT_VERSION: String = "0.6.0"

    const val METHOD_INITIALIZE: String = "initialize"
    const val METHOD_NOTIFICATIONS_INITIALIZED: String = "notifications/initialized"
    const val METHOD_TOOLS_LIST: String = "tools/list"
    const val METHOD_TOOLS_CALL: String = "tools/call"
    const val METHOD_NOTIFICATIONS_CANCELLED: String = "notifications/cancelled"

    const val DEFAULT_MAX_TOOL_OUTPUT_CHARS: Int = UntrustedContentEnvelope.DEFAULT_MAX_CHARS
    const val DEFAULT_MAX_SSE_EVENTS: Int = 256
    const val DEFAULT_MAX_SSE_EVENT_BYTES: Int = 1 * 1024 * 1024
    const val DEFAULT_MAX_SSE_TOTAL_BYTES: Long = 4L * 1024L * 1024L
    const val MAX_ERROR_MESSAGE_CHARS: Int = 256
    const val MAX_TOOL_DESCRIPTION_CHARS: Int = 1_000
    const val MAX_INPUT_SCHEMA_JSON_CHARS: Int = 16_384
    const val MAX_TOOLS_PER_LIST: Int = 256

    private const val MAX_JSON_SERIALIZE_DEPTH: Int = 64
    private const val SSE_READ_CHUNK_CHARS: Int = 4_096
    private const val SSE_LINE_HEADER_HEADROOM_BYTES: Int = 64
    private const val MAX_CONSECUTIVE_EMPTY_OR_COMMENT_LINES: Int = 4_096
    private const val DEFAULT_INPUT_SCHEMA_JSON: String = """{"type":"object","properties":{}}"""
    private const val EXTRACTION_HEADROOM_CHARS: Int = 64

    // -------------------------------------------------------------------------
    // Models
    // -------------------------------------------------------------------------

    sealed class JsonRpcResponse {
        data class Success(
            val id: Any?,
            val result: Map<String, Any?>,
        ) : JsonRpcResponse()

        data class Error(
            val id: Any?,
            val code: Int,
            val message: String,
            val safeMessage: String,
        ) : JsonRpcResponse()

        data class Invalid(
            val reason: String,
        ) : JsonRpcResponse()
    }

    data class McpToolDescriptor(
        val serverSlug: String,
        val rawName: String,
        val namespacedName: String,
        val description: String,
        val inputSchemaJson: String,
        val annotations: McpToolClassifier.McpToolAnnotations?,
        val risk: McpToolClassifier.ToolRisk,
    )

    data class ToolsListResult(
        val visibleTools: List<McpToolDescriptor>,
        val hiddenToolCount: Int,
        val nextCursor: String?,
    )

    data class ParsedToolCallResult(
        val wrappedContent: String,
        val plainText: String,
        val isError: Boolean,
        val taintsTurn: Boolean,
        val wasTruncated: Boolean,
    ) {
        fun toToolExecutionResult(callId: String, toolName: String): ToolExecutionResult =
            ToolExecutionResult(
                callId = callId,
                toolName = toolName,
                content = wrappedContent,
                isError = isError,
                taintsTurn = taintsTurn,
                citations = emptyList(),
            )
    }

    data class SseEvent(
        val event: String? = null,
        val data: String,
        val id: String? = null,
        val retryMs: Long? = null,
    )

    enum class SseLimitReason {
        MAX_EVENTS_EXCEEDED,
        MAX_EVENT_BYTES_EXCEEDED,
        MAX_TOTAL_BYTES_EXCEEDED,
    }

    sealed class SseParseResult {
        data class Success(
            val events: List<SseEvent>,
            val lastEventId: String? = null,
        ) : SseParseResult()

        data class LimitExceeded(
            val reason: SseLimitReason,
            val partialEvents: List<SseEvent>,
        ) : SseParseResult()
    }

    // -------------------------------------------------------------------------
    // JSON-RPC 2.0 Request & Notification Builders
    // -------------------------------------------------------------------------

    /**
     * Builds an MCP `initialize` JSON-RPC 2.0 request.
     */
    fun buildInitializeRequest(
        id: Long,
        clientName: String = DEFAULT_CLIENT_NAME,
        clientVersion: String = DEFAULT_CLIENT_VERSION,
        protocolVersion: String = DEFAULT_PROTOCOL_VERSION,
    ): String {
        require(clientName.isNotBlank()) { "clientName must not be blank" }
        require(clientVersion.isNotBlank()) { "clientVersion must not be blank" }
        require(protocolVersion.isNotBlank()) { "protocolVersion must not be blank" }
        val sb = StringBuilder(256)
        sb.append("{\"jsonrpc\":\"2.0\",\"id\":").append(id)
        sb.append(",\"method\":\"initialize\",\"params\":{\"protocolVersion\":")
        appendJsonString(sb, protocolVersion)
        sb.append(",\"capabilities\":{},\"clientInfo\":{\"name\":")
        appendJsonString(sb, clientName)
        sb.append(",\"version\":")
        appendJsonString(sb, clientVersion)
        sb.append("}}}")
        return sb.toString()
    }

    /**
     * Builds an MCP `notifications/initialized` JSON-RPC 2.0 notification.
     */
    fun buildInitializedNotification(): String =
        """{"jsonrpc":"2.0","method":"notifications/initialized"}"""

    /**
     * Builds an MCP `tools/list` JSON-RPC 2.0 request with optional pagination
     * [cursor].
     */
    fun buildToolsListRequest(
        id: Long,
        cursor: String? = null,
    ): String {
        val sb = StringBuilder(128)
        sb.append("{\"jsonrpc\":\"2.0\",\"id\":").append(id)
        sb.append(",\"method\":\"tools/list\",\"params\":{")
        val cleanCursor = cursor?.takeIf { it.isNotEmpty() }
        if (cleanCursor != null) {
            sb.append("\"cursor\":")
            appendJsonString(sb, cleanCursor)
        }
        sb.append("}}")
        return sb.toString()
    }

    /**
     * Builds an MCP `tools/call` JSON-RPC 2.0 request.
     *
     * [argumentsJson] is strictly parsed and validated as a JSON object via
     * [LocalServerChatClient.MinimalJson] before serialization so malformed or
     * non-object inputs cannot inject arbitrary JSON-RPC fields.
     */
    fun buildToolsCallRequest(
        id: Long,
        toolName: String,
        argumentsJson: String = "{}",
    ): String {
        val cleanName = toolName.trim()
        require(cleanName.isNotEmpty()) { "toolName must not be blank" }

        val normalizedArgs: Map<*, *> = if (argumentsJson.isBlank()) {
            emptyMap<String, Any?>()
        } else {
            val parsed = LocalServerChatClient.MinimalJson.parse(argumentsJson)
            require(parsed is Map<*, *>) {
                "argumentsJson must be a valid JSON object"
            }
            parsed
        }

        val sb = StringBuilder(argumentsJson.length + cleanName.length + 96)
        sb.append("{\"jsonrpc\":\"2.0\",\"id\":").append(id)
        sb.append(",\"method\":\"tools/call\",\"params\":{\"name\":")
        appendJsonString(sb, cleanName)
        sb.append(",\"arguments\":")
        appendJsonValue(sb, normalizedArgs, depth = 0)
        sb.append("}}")
        return sb.toString()
    }

    /**
     * Builds an MCP `notifications/cancelled` JSON-RPC 2.0 notification for a
     * numeric [requestId] and optional [reason].
     */
    fun buildCancelledNotification(
        requestId: Long,
        reason: String? = null,
    ): String = buildCancelledNotificationInternal(requestId, reason)

    /**
     * Builds an MCP `notifications/cancelled` JSON-RPC 2.0 notification for a
     * string [requestId] and optional [reason].
     */
    fun buildCancelledNotification(
        requestId: String,
        reason: String? = null,
    ): String {
        require(requestId.isNotEmpty()) { "requestId must not be empty" }
        return buildCancelledNotificationInternal(requestId, reason)
    }

    private fun buildCancelledNotificationInternal(
        requestId: Any,
        reason: String?,
    ): String {
        val sb = StringBuilder(128)
        sb.append("{\"jsonrpc\":\"2.0\",\"method\":\"notifications/cancelled\",\"params\":{\"requestId\":")
        when (requestId) {
            is Long -> sb.append(requestId)
            is String -> appendJsonString(sb, requestId)
            else -> throw IllegalArgumentException("Unsupported requestId type")
        }
        val cleanReason = reason?.trim()?.takeIf { it.isNotEmpty() }
        if (cleanReason != null) {
            sb.append(",\"reason\":")
            appendJsonString(sb, cleanReason)
        }
        sb.append("}}")
        return sb.toString()
    }

    // -------------------------------------------------------------------------
    // JSON-RPC 2.0 & MCP Result Parsers
    // -------------------------------------------------------------------------

    /**
     * Parses a JSON-RPC 2.0 response envelope, enforcing `jsonrpc == "2.0"`,
     * mutually exclusive `result` vs `error`, and optional [expectedId]
     * matching (`Int`/`Long` match integer JSON IDs; `String` matches string
     * JSON IDs; never conflates `"1"` with `1`).
     */
    fun parseJsonRpcResponse(
        json: String,
        expectedId: Any? = null,
    ): JsonRpcResponse {
        val normalizedExpectedId = normalizeExpectedId(expectedId)
            ?: if (expectedId != null) {
                return JsonRpcResponse.Invalid("Unsupported expectedId type")
            } else {
                null
            }

        if (json.isBlank()) {
            return JsonRpcResponse.Invalid("Empty JSON-RPC payload")
        }
        val root = try {
            LocalServerChatClient.MinimalJson.parse(json) as? Map<*, *>
        } catch (_: IllegalArgumentException) {
            null
        } ?: return JsonRpcResponse.Invalid("Malformed JSON-RPC object")

        if (root["jsonrpc"] != JSON_RPC_VERSION) {
            return JsonRpcResponse.Invalid("Invalid or missing jsonrpc version (expected \"2.0\")")
        }

        if (!root.containsKey("id")) {
            return JsonRpcResponse.Invalid("Missing required JSON-RPC id field")
        }
        val rawId = root["id"]
        val parsedId: Any? = when (rawId) {
            null -> null
            is String -> rawId
            is Long -> rawId
            is Int -> rawId.toLong()
            else -> return JsonRpcResponse.Invalid("JSON-RPC id must be a string, integer, or null")
        }

        val hasResult = root.containsKey("result")
        val hasError = root.containsKey("error")
        if (hasResult == hasError) {
            return JsonRpcResponse.Invalid(
                if (hasResult) {
                    "JSON-RPC response must not contain both result and error"
                } else {
                    "JSON-RPC response must contain either result or error"
                }
            )
        }

        if (normalizedExpectedId != null && parsedId != normalizedExpectedId) {
            return JsonRpcResponse.Invalid("JSON-RPC response id does not match expected request id")
        }

        if (hasError) {
            val errorObj = root["error"] as? Map<*, *>
                ?: return JsonRpcResponse.Invalid("JSON-RPC error field must be an object")
            val code = parseExactInt(errorObj["code"])
                ?: return JsonRpcResponse.Invalid("JSON-RPC error is missing integer code")
            val rawMessage = errorObj["message"] as? String ?: ""
            val sanitizedMessage = sanitizeErrorMessage(rawMessage)
            val safeMessage = if (sanitizedMessage.isNotEmpty()) {
                "MCP server error ($code): $sanitizedMessage"
            } else {
                "MCP server error ($code)."
            }
            return JsonRpcResponse.Error(
                id = parsedId,
                code = code,
                message = sanitizedMessage,
                safeMessage = safeMessage,
            )
        }

        if (parsedId == null) {
            return JsonRpcResponse.Invalid("JSON-RPC success response must have a non-null id")
        }

        val rawResult = root["result"] as? Map<*, *>
            ?: return JsonRpcResponse.Invalid("MCP JSON-RPC result must be a JSON object")

        return JsonRpcResponse.Success(
            id = parsedId,
            result = copyStringKeyedMap(rawResult),
        )
    }

    /**
     * Parses an MCP `tools/list` [resultMap], classifies every tool fail-closed
     * via [McpToolClassifier.classify], filters visibility under [policy] via
     * [McpToolClassifier.isToolVisible], and assigns collision-safe names via
     * [McpToolClassifier.namespaceToolName].
     *
     * Returns `null` if [resultMap] does not contain a `tools` array.
     */
    fun parseToolsListResult(
        resultMap: Map<*, *>,
        serverSlug: String,
        policy: McpToolClassifier.McpServerAccessPolicy = McpToolClassifier.McpServerAccessPolicy(),
        maxTools: Int = MAX_TOOLS_PER_LIST,
    ): ToolsListResult? {
        require(maxTools >= 1) { "maxTools must be >= 1, got $maxTools" }
        val rawTools = resultMap["tools"] as? List<*> ?: return null

        val visibleByNamespaced = LinkedHashMap<String, McpToolDescriptor>()
        val seenRawNames = HashSet<String>()
        var hiddenCount = 0

        for (entry in rawTools) {
            if (visibleByNamespaced.size + hiddenCount >= maxTools) break
            val toolObj = entry as? Map<*, *> ?: continue
            val rawName = (toolObj["name"] as? String)?.trim()
            if (rawName.isNullOrEmpty()) continue
            if (!seenRawNames.add(rawName)) continue

            val annotations = parseToolAnnotations(toolObj["annotations"] as? Map<*, *>)
            val risk = McpToolClassifier.classify(annotations)
            if (!McpToolClassifier.isToolVisible(risk, policy)) {
                hiddenCount++
                continue
            }

            val namespacedName = McpToolClassifier.namespaceToolName(serverSlug, rawName)
            if (visibleByNamespaced.containsKey(namespacedName)) {
                continue
            }

            val rawDescription = toolObj["description"] as? String ?: ""
            val safeDescription = UntrustedContentEnvelope.sanitizePayload(
                rawContent = rawDescription,
                maxChars = MAX_TOOL_DESCRIPTION_CHARS,
            ).text.trim()

            val schemaMap = toolObj["inputSchema"] as? Map<*, *>
            val inputSchemaJson = serializeInputSchemaOrDefault(schemaMap)

            visibleByNamespaced[namespacedName] = McpToolDescriptor(
                serverSlug = serverSlug,
                rawName = rawName,
                namespacedName = namespacedName,
                description = safeDescription,
                inputSchemaJson = inputSchemaJson,
                annotations = annotations,
                risk = risk,
            )
        }

        val nextCursor = (resultMap["nextCursor"] as? String)?.trim()?.takeIf { it.isNotEmpty() }
        return ToolsListResult(
            visibleTools = visibleByNamespaced.values.toList(),
            hiddenToolCount = hiddenCount,
            nextCursor = nextCursor,
        )
    }

    /**
     * Parses an MCP `tools/call` [resultMap], extracts text content blocks
     * bounded to [maxOutputChars], wraps the payload in
     * [UntrustedContentEnvelope.wrapDetailed], and ALWAYS sets
     * `taintsTurn = true`.
     */
    fun parseToolCallResult(
        resultMap: Map<*, *>,
        source: String = "mcp",
        maxOutputChars: Int = DEFAULT_MAX_TOOL_OUTPUT_CHARS,
        nonce: String = UntrustedContentEnvelope.generateNonce(),
    ): ParsedToolCallResult {
        require(maxOutputChars >= 0) { "maxOutputChars must be non-negative, got $maxOutputChars" }

        val isError = resultMap["isError"] as? Boolean ?: false
        val contentBlocks = resultMap["content"] as? List<*> ?: emptyList<Any?>()
        val extractionCap = (maxOutputChars.toLong() + EXTRACTION_HEADROOM_CHARS.toLong())
            .coerceAtMost(Int.MAX_VALUE.toLong())
            .toInt()

        val sb = StringBuilder(minOf(extractionCap, 1024).coerceAtLeast(16))
        var preTruncated = false
        var nonTextBlockCount = 0

        for (rawBlock in contentBlocks) {
            val block = rawBlock as? Map<*, *> ?: continue
            val blockType = (block["type"] as? String)?.trim()?.lowercase(Locale.ROOT)
            val blockText: String? = when (blockType) {
                "text" -> block["text"] as? String
                "resource" -> (block["resource"] as? Map<*, *>)?.get("text") as? String
                else -> {
                    nonTextBlockCount++
                    null
                }
            }
            if (blockText.isNullOrEmpty()) continue

            if (sb.length >= extractionCap) {
                preTruncated = true
                break
            }
            if (sb.isNotEmpty()) {
                if (sb.length + 1 >= extractionCap) {
                    preTruncated = true
                    break
                }
                sb.append('\n')
            }
            val remaining = extractionCap - sb.length
            if (blockText.length <= remaining) {
                sb.append(blockText)
            } else {
                var cut = remaining
                if (cut > 0 && cut < blockText.length && Character.isHighSurrogate(blockText[cut - 1])) {
                    cut--
                }
                sb.append(blockText, 0, cut)
                preTruncated = true
                break
            }
        }

        val plainText = if (sb.isEmpty() && nonTextBlockCount > 0) {
            "[MCP tool returned $nonTextBlockCount non-text content block(s)]"
        } else {
            sb.toString()
        }

        val wrapped = UntrustedContentEnvelope.wrapDetailed(
            source = source,
            rawContent = plainText,
            maxChars = maxOutputChars,
            nonce = nonce,
        )

        return ParsedToolCallResult(
            wrappedContent = wrapped.wrapped,
            plainText = plainText,
            isError = isError,
            taintsTurn = true,
            wasTruncated = preTruncated || wrapped.wasTruncated,
        )
    }

    // -------------------------------------------------------------------------
    // Bounded O(N) SSE Parser (Anti-OOM Against Infinite Lines / Events)
    // -------------------------------------------------------------------------

    /**
     * Parses Server-Sent Events from [reader] in strict O(N) time with hard
     * memory bounds:
     * - Respects `\n`, `\r\n`, and `\r` line endings.
     * - Concatenates multi-line `data:` fields with `\n`, parses `event:`,
     *   `id:`, and `retry:`, and ignores `:comment` keepalive lines.
     * - Reads through a fixed-size character buffer (never calling unbounded
     *   `BufferedReader.readLine()`), enforcing:
     *   1. Combined `event:` + `id:` + `data:` UTF-8 byte cap (`maxEventBytes`),
     *   2. Per-line raw byte cap (`maxEventBytes + 64`),
     *   3. Dispatched event count cap (`maxEvents`), and
     *   4. Hard total stream byte cap (`maxTotalBytes`) across ALL bytes read
     *      (including comments, blank lines, and non-data fields) to block
     *      interleaved comment/data DoS floods.
     */
    @Throws(IOException::class)
    fun parseSseEvents(
        reader: Reader,
        maxEvents: Int = DEFAULT_MAX_SSE_EVENTS,
        maxEventBytes: Int = DEFAULT_MAX_SSE_EVENT_BYTES,
        maxTotalBytes: Long = DEFAULT_MAX_SSE_TOTAL_BYTES,
    ): SseParseResult {
        require(maxEvents >= 1) { "maxEvents must be >= 1, got $maxEvents" }
        require(maxEventBytes >= 1) { "maxEventBytes must be >= 1, got $maxEventBytes" }
        require(maxTotalBytes >= 1L) { "maxTotalBytes must be >= 1, got $maxTotalBytes" }

        val maxRawLineBytes = (maxEventBytes.toLong() + SSE_LINE_HEADER_HEADROOM_BYTES.toLong())
            .coerceAtMost(Int.MAX_VALUE.toLong())
            .toInt()

        val events = ArrayList<SseEvent>()
        val chunk = CharArray(SSE_READ_CHUNK_CHARS)
        val lineBuf = StringBuilder(256)
        var lineUtf8Bytes = 0
        var totalStreamBytes = 0L
        var prevWasCr = false
        var sawFirstChar = false
        var pendingHighSurrogate = false

        var currentEventType: String? = null
        var currentEventTypeBytes = 0
        var currentEventId: String? = null
        var currentEventIdBytes = 0
        var lastEventId: String? = null
        var currentRetryMs: Long? = null
        val dataBuf = StringBuilder(256)
        var dataUtf8Bytes = 0
        var hasData = false
        var consecutiveNoDataLines = 0

        fun resetEventState() {
            currentEventType = null
            currentEventTypeBytes = 0
            currentEventId = null
            currentEventIdBytes = 0
            currentRetryMs = null
            dataBuf.setLength(0)
            dataUtf8Bytes = 0
            hasData = false
        }

        fun dispatchEventIfPresent(): SseLimitReason? {
            if (!hasData) {
                currentEventType = null
                currentEventTypeBytes = 0
                currentEventId = null
                currentEventIdBytes = 0
                currentRetryMs = null
                return null
            }
            if (events.size >= maxEvents) {
                return SseLimitReason.MAX_EVENTS_EXCEEDED
            }
            events.add(
                SseEvent(
                    event = currentEventType,
                    data = dataBuf.toString(),
                    id = currentEventId,
                    retryMs = currentRetryMs,
                )
            )
            consecutiveNoDataLines = 0
            resetEventState()
            return null
        }

        fun processLine(line: String): SseLimitReason? {
            if (line.isEmpty()) {
                val dispatched = hasData
                val res = dispatchEventIfPresent()
                if (res != null) return res
                if (!dispatched) {
                    consecutiveNoDataLines++
                    if (consecutiveNoDataLines > MAX_CONSECUTIVE_EMPTY_OR_COMMENT_LINES) {
                        return SseLimitReason.MAX_EVENT_BYTES_EXCEEDED
                    }
                }
                return null
            }
            if (line[0] == ':') {
                // SSE comment / keepalive line.
                consecutiveNoDataLines++
                if (consecutiveNoDataLines > MAX_CONSECUTIVE_EMPTY_OR_COMMENT_LINES) {
                    return SseLimitReason.MAX_EVENT_BYTES_EXCEEDED
                }
                return null
            }

            val colonIdx = line.indexOf(':')
            val field: String
            val value: String
            if (colonIdx < 0) {
                field = line
                value = ""
            } else {
                field = line.substring(0, colonIdx)
                val valueStart = if (colonIdx + 1 < line.length && line[colonIdx + 1] == ' ') {
                    colonIdx + 2
                } else {
                    colonIdx + 1
                }
                value = line.substring(valueStart)
            }

            when (field) {
                "data" -> {
                    val valueBytes = utf8ByteLength(value)
                    val newlineBytes = if (hasData) 1 else 0
                    val nextDataBytes = dataUtf8Bytes.toLong() + newlineBytes.toLong() + valueBytes.toLong()
                    val combinedEventBytes = currentEventTypeBytes.toLong() +
                        currentEventIdBytes.toLong() +
                        nextDataBytes
                    if (combinedEventBytes > maxEventBytes.toLong()) {
                        return SseLimitReason.MAX_EVENT_BYTES_EXCEEDED
                    }
                    if (hasData) {
                        dataBuf.append('\n')
                    }
                    dataBuf.append(value)
                    dataUtf8Bytes = nextDataBytes.toInt()
                    hasData = true
                    consecutiveNoDataLines = 0
                }

                "event" -> {
                    consecutiveNoDataLines++
                    val valueBytes = utf8ByteLength(value)
                    val combinedEventBytes = valueBytes.toLong() +
                        currentEventIdBytes.toLong() +
                        dataUtf8Bytes.toLong()
                    if (consecutiveNoDataLines > MAX_CONSECUTIVE_EMPTY_OR_COMMENT_LINES ||
                        combinedEventBytes > maxEventBytes.toLong()
                    ) {
                        return SseLimitReason.MAX_EVENT_BYTES_EXCEEDED
                    }
                    currentEventType = value
                    currentEventTypeBytes = valueBytes
                }

                "id" -> {
                    consecutiveNoDataLines++
                    if (consecutiveNoDataLines > MAX_CONSECUTIVE_EMPTY_OR_COMMENT_LINES) {
                        return SseLimitReason.MAX_EVENT_BYTES_EXCEEDED
                    }
                    if (!value.contains('\u0000')) {
                        val valueBytes = utf8ByteLength(value)
                        val combinedEventBytes = currentEventTypeBytes.toLong() +
                            valueBytes.toLong() +
                            dataUtf8Bytes.toLong()
                        if (combinedEventBytes > maxEventBytes.toLong()) {
                            return SseLimitReason.MAX_EVENT_BYTES_EXCEEDED
                        }
                        currentEventId = value
                        currentEventIdBytes = valueBytes
                        lastEventId = value
                    }
                }

                "retry" -> {
                    consecutiveNoDataLines++
                    if (consecutiveNoDataLines > MAX_CONSECUTIVE_EMPTY_OR_COMMENT_LINES) {
                        return SseLimitReason.MAX_EVENT_BYTES_EXCEEDED
                    }
                    if (value.isNotEmpty() && value.all { it in '0'..'9' }) {
                        value.toLongOrNull()?.let { currentRetryMs = it }
                    }
                }

                else -> {
                    consecutiveNoDataLines++
                    if (consecutiveNoDataLines > MAX_CONSECUTIVE_EMPTY_OR_COMMENT_LINES) {
                        return SseLimitReason.MAX_EVENT_BYTES_EXCEEDED
                    }
                }
            }
            return null
        }

        while (true) {
            val readCount = reader.read(chunk, 0, chunk.size)
            if (readCount < 0) break
            var i = 0
            while (i < readCount) {
                val ch = chunk[i++]
                val charBytes = when {
                    pendingHighSurrogate && Character.isLowSurrogate(ch) -> {
                        pendingHighSurrogate = false
                        // High surrogate was charged 3 bytes; full pair is 4 bytes (+1).
                        1
                    }
                    Character.isHighSurrogate(ch) -> {
                        pendingHighSurrogate = true
                        3
                    }
                    else -> {
                        pendingHighSurrogate = false
                        charUtf8Bytes(ch)
                    }
                }
                totalStreamBytes += charBytes.toLong()
                if (totalStreamBytes > maxTotalBytes) {
                    return SseParseResult.LimitExceeded(
                        reason = SseLimitReason.MAX_TOTAL_BYTES_EXCEEDED,
                        partialEvents = events.toList(),
                    )
                }

                if (!sawFirstChar) {
                    sawFirstChar = true
                    if (ch == '\uFEFF') {
                        // Strip leading UTF-8 BOM per WHATWG SSE spec.
                        continue
                    }
                }
                if (prevWasCr) {
                    prevWasCr = false
                    if (ch == '\n') {
                        // Complete CRLF pair already flushed on '\r'.
                        continue
                    }
                }
                if (ch == '\r' || ch == '\n') {
                    if (ch == '\r') {
                        prevWasCr = true
                    }
                    val line = lineBuf.toString()
                    lineBuf.setLength(0)
                    lineUtf8Bytes = 0
                    val limitHit = processLine(line)
                    if (limitHit != null) {
                        return SseParseResult.LimitExceeded(limitHit, events.toList())
                    }
                    continue
                }

                if (lineUtf8Bytes.toLong() + charBytes.toLong() > maxRawLineBytes.toLong()) {
                    return SseParseResult.LimitExceeded(
                        reason = SseLimitReason.MAX_EVENT_BYTES_EXCEEDED,
                        partialEvents = events.toList(),
                    )
                }
                lineBuf.append(ch)
                lineUtf8Bytes += charBytes
            }
        }

        if (lineBuf.isNotEmpty()) {
            val limitHit = processLine(lineBuf.toString())
            if (limitHit != null) {
                return SseParseResult.LimitExceeded(limitHit, events.toList())
            }
        }
        val finalLimit = dispatchEventIfPresent()
        if (finalLimit != null) {
            return SseParseResult.LimitExceeded(finalLimit, events.toList())
        }

        return SseParseResult.Success(
            events = events,
            lastEventId = lastEventId,
        )
    }

    /**
     * Convenience helper for MCP Streamable HTTP responses (`text/event-stream`):
     * extracts the first JSON-RPC 2.0 response matching [expectedId] from an
     * SSE stream, skipping intermediate server notifications.
     */
    @Throws(IOException::class)
    fun parseJsonRpcResponseFromSse(
        reader: Reader,
        expectedId: Any? = null,
        maxEvents: Int = DEFAULT_MAX_SSE_EVENTS,
        maxEventBytes: Int = DEFAULT_MAX_SSE_EVENT_BYTES,
        maxTotalBytes: Long = DEFAULT_MAX_SSE_TOTAL_BYTES,
    ): JsonRpcResponse {
        val sseResult = parseSseEvents(
            reader = reader,
            maxEvents = maxEvents,
            maxEventBytes = maxEventBytes,
            maxTotalBytes = maxTotalBytes,
        )
        val events = when (sseResult) {
            is SseParseResult.LimitExceeded -> {
                return JsonRpcResponse.Invalid("SSE stream exceeded safety limit (${sseResult.reason})")
            }
            is SseParseResult.Success -> sseResult.events
        }

        var lastInvalid: JsonRpcResponse.Invalid? = null
        for (event in events) {
            if (event.data.isBlank()) continue
            val parsed = parseJsonRpcResponse(event.data, expectedId = expectedId)
            when (parsed) {
                is JsonRpcResponse.Success,
                is JsonRpcResponse.Error -> return parsed
                is JsonRpcResponse.Invalid -> lastInvalid = parsed
            }
        }
        return lastInvalid ?: JsonRpcResponse.Invalid("No matching JSON-RPC response found in SSE stream")
    }

    // -------------------------------------------------------------------------
    // Internal Serialization & Helpers
    // -------------------------------------------------------------------------

    private class JsonOutputLimitExceeded : RuntimeException()

    private fun serializeInputSchemaOrDefault(
        schemaMap: Map<*, *>?,
        maxChars: Int = MAX_INPUT_SCHEMA_JSON_CHARS,
    ): String {
        if (schemaMap == null) return DEFAULT_INPUT_SCHEMA_JSON
        return try {
            val sb = StringBuilder(minOf(maxChars, 256))
            appendJsonValue(sb, schemaMap, depth = 0, maxChars = maxChars)
            sb.toString()
        } catch (_: JsonOutputLimitExceeded) {
            DEFAULT_INPUT_SCHEMA_JSON
        } catch (_: IllegalArgumentException) {
            DEFAULT_INPUT_SCHEMA_JSON
        }
    }

    internal fun toJson(value: Any?): String {
        val sb = StringBuilder(128)
        appendJsonValue(sb, value, depth = 0, maxChars = null)
        return sb.toString()
    }

    private fun appendJsonValue(
        sb: StringBuilder,
        value: Any?,
        depth: Int,
        maxChars: Int? = null,
    ) {
        if (depth > MAX_JSON_SERIALIZE_DEPTH) {
            throw IllegalArgumentException("JSON nesting exceeds max depth $MAX_JSON_SERIALIZE_DEPTH")
        }
        when (value) {
            null -> sb.append("null")
            is Boolean -> sb.append(if (value) "true" else "false")
            is String -> appendJsonString(sb, value, maxChars)
            is Int, is Long, is Short, is Byte -> sb.append(value.toString())
            is Double -> {
                require(value.isFinite()) { "Cannot serialize non-finite Double to JSON" }
                sb.append(value.toString())
            }
            is Float -> {
                require(value.isFinite()) { "Cannot serialize non-finite Float to JSON" }
                sb.append(value.toString())
            }
            is Number -> {
                val d = value.toDouble()
                require(d.isFinite()) { "Cannot serialize non-finite Number to JSON" }
                sb.append(value.toString())
            }
            is Map<*, *> -> {
                sb.append('{')
                if (maxChars != null && sb.length > maxChars) throw JsonOutputLimitExceeded()
                var first = true
                for ((k, v) in value) {
                    val key = k as? String
                        ?: throw IllegalArgumentException("JSON object keys must be strings")
                    if (!first) sb.append(',')
                    first = false
                    appendJsonString(sb, key, maxChars)
                    sb.append(':')
                    if (maxChars != null && sb.length > maxChars) throw JsonOutputLimitExceeded()
                    appendJsonValue(sb, v, depth + 1, maxChars)
                }
                sb.append('}')
            }
            is Iterable<*> -> {
                sb.append('[')
                if (maxChars != null && sb.length > maxChars) throw JsonOutputLimitExceeded()
                var first = true
                for (item in value) {
                    if (!first) sb.append(',')
                    first = false
                    appendJsonValue(sb, item, depth + 1, maxChars)
                }
                sb.append(']')
            }
            else -> throw IllegalArgumentException("Unsupported JSON value type: ${value.javaClass.simpleName}")
        }
        if (maxChars != null && sb.length > maxChars) {
            throw JsonOutputLimitExceeded()
        }
    }

    private fun appendJsonString(sb: StringBuilder, raw: String, maxChars: Int? = null) {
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
            if (maxChars != null && sb.length > maxChars) {
                throw JsonOutputLimitExceeded()
            }
        }
        sb.append('"')
        if (maxChars != null && sb.length > maxChars) {
            throw JsonOutputLimitExceeded()
        }
    }

    private fun parseToolAnnotations(raw: Map<*, *>?): McpToolClassifier.McpToolAnnotations? {
        if (raw == null) return null
        return McpToolClassifier.McpToolAnnotations(
            readOnlyHint = raw["readOnlyHint"] as? Boolean,
            destructiveHint = raw["destructiveHint"] as? Boolean,
            idempotentHint = raw["idempotentHint"] as? Boolean,
            openWorldHint = raw["openWorldHint"] as? Boolean,
        )
    }

    private fun sanitizeErrorMessage(raw: String): String {
        if (raw.isBlank()) return ""
        val sanitized = UntrustedContentEnvelope.sanitizePayload(
            rawContent = raw,
            maxChars = MAX_ERROR_MESSAGE_CHARS,
        ).text
        val sb = StringBuilder(sanitized.length)
        var pendingSpace = false
        for (ch in sanitized) {
            if (ch == '\r' || ch == '\n' || ch == '\t' || ch == ' ') {
                if (sb.isNotEmpty()) pendingSpace = true
                continue
            }
            if (pendingSpace) {
                sb.append(' ')
                pendingSpace = false
            }
            sb.append(ch)
        }
        return sb.toString().trim()
    }

    private fun normalizeExpectedId(expectedId: Any?): Any? = when (expectedId) {
        null -> null
        is Long -> expectedId
        is Int -> expectedId.toLong()
        is String -> expectedId
        else -> null
    }

    private fun parseExactInt(raw: Any?): Int? = when (raw) {
        is Int -> raw
        is Long -> if (raw in Int.MIN_VALUE.toLong()..Int.MAX_VALUE.toLong()) raw.toInt() else null
        else -> null
    }

    private fun copyStringKeyedMap(raw: Map<*, *>): Map<String, Any?> {
        val out = LinkedHashMap<String, Any?>(raw.size)
        for ((k, v) in raw) {
            if (k is String) {
                out[k] = v
            }
        }
        return out
    }

    private fun charUtf8Bytes(ch: Char): Int = when {
        ch.code <= 0x7F -> 1
        ch.code <= 0x7FF -> 2
        else -> 3
    }

    private fun utf8ByteLength(s: String): Int {
        var bytes = 0
        var i = 0
        while (i < s.length) {
            val ch = s[i]
            if (Character.isHighSurrogate(ch) && i + 1 < s.length && Character.isLowSurrogate(s[i + 1])) {
                bytes += 4
                i += 2
            } else {
                bytes += charUtf8Bytes(ch)
                i++
            }
        }
        return bytes
    }
}
