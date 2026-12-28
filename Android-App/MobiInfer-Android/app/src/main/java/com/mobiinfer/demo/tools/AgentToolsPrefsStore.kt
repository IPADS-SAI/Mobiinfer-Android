package com.mobiinfer.demo.tools

import android.content.Context
import android.content.SharedPreferences
import com.mobiinfer.demo.LocalServerChatClient
import java.net.URI
import java.net.URISyntaxException
import java.security.MessageDigest
import java.util.Locale

/**
 * Persisted configuration for a single optional Streamable HTTP MCP server.
 *
 * Security invariants:
 * - Defaults to `allowLoopback = false` (HTTPS remote only) and
 *   `allowWriteTools = false` (read-only tools visible; mutating/unknown tools
 *   hidden unless explicitly opted in, and always consent-gated).
 * - [toString] redacts [bearerToken], [customHeaders], and any credentials or
 *   query strings in [url] so secrets never leak into logs or diagnostics.
 */
data class StoredMcpServer(
    val id: String,
    val name: String,
    val url: String,
    val enabled: Boolean = true,
    val allowLoopback: Boolean = false,
    val allowWriteTools: Boolean = false,
    val bearerToken: String = "",
    val customHeaders: Map<String, String> = emptyMap(),
) {
    fun slug(): String {
        val base = name.trim().ifEmpty { id.trim() }.ifEmpty { "mcp" }
        val sb = StringBuilder(base.length)
        for (ch in base.lowercase(Locale.ROOT)) {
            when {
                ch in 'a'..'z' || ch in '0'..'9' || ch == '-' -> sb.append(ch)
                ch == '_' || ch == ' ' || ch == '.' -> {
                    if (sb.isNotEmpty() && sb[sb.length - 1] != '_') sb.append('_')
                }
            }
        }
        return sb.toString().trim('_').ifEmpty { "mcp" }.take(24)
    }

    fun toMcpServerConfig(extraBlockedLocalPorts: Set<Int> = emptySet()): McpServerConfig =
        McpServerConfig(
            serverId = id,
            slug = slug(),
            endpointUrl = url.trim(),
            allowLoopback = allowLoopback,
            allowWriteTools = allowWriteTools,
            authBearerToken = bearerToken.trim().takeIf { it.isNotEmpty() },
            customHeaders = customHeaders,
            blockedLocalPorts = extraBlockedLocalPorts,
        )

    fun redactedUrl(): String = McpServerConfig.redactEndpointUrl(url)

    override fun toString(): String =
        "StoredMcpServer(id=$id, name=$name, url=${redactedUrl()}, enabled=$enabled, " +
            "allowLoopback=$allowLoopback, allowWriteTools=$allowWriteTools, " +
            "bearerToken=${if (bearerToken.isEmpty()) "<empty>" else "<redacted>"}, " +
            "customHeaderCount=${customHeaders.size})"
}

/**
 * Immutable snapshot of all opt-in Agent Tools preferences.
 *
 * All capabilities default to OFF (`false` / empty list) so existing chat,
 * vision, and image generation flows have zero overhead and zero behavioral
 * changes until the user explicitly opts in.
 */
data class AgentToolsConfig(
    val webFetchEnabled: Boolean = false,
    val webSearchEnabled: Boolean = false,
    val webSearchProvider: WebSearchProviderType = WebSearchProviderType.PARALLEL,
    val webSearchEndpoint: String = webSearchProvider.defaultEndpointUrl.orEmpty(),
    val webSearchApiKey: String = "",
    val webSearchCustomMethod: CustomJsonHttpMethod = CustomJsonHttpMethod.GET,
    val mcpServers: List<StoredMcpServer> = emptyList(),
) {
    val enabledMcpServers: List<StoredMcpServer>
        get() = mcpServers.filter { it.enabled }

    val hasAnyEnabledTool: Boolean
        get() = webFetchEnabled || webSearchEnabled || enabledMcpServers.isNotEmpty()

    val enabledFeatureCount: Int
        get() = (if (webFetchEnabled) 1 else 0) +
            (if (webSearchEnabled) 1 else 0) +
            enabledMcpServers.size

    fun effectiveWebSearchEndpoint(): String {
        val trimmed = webSearchEndpoint.trim()
        return if (trimmed.isNotEmpty()) trimmed else webSearchProvider.defaultEndpointUrl.orEmpty()
    }

    fun toWebSearchProviderConfig(): WebSearchProviderConfig =
        WebSearchProviderConfig(
            type = webSearchProvider,
            endpointUrl = effectiveWebSearchEndpoint(),
            apiKey = webSearchApiKey.trim().takeIf { it.isNotEmpty() },
            customHttpMethod = webSearchCustomMethod,
        )

    fun enabledMcpServerConfigs(extraBlockedLocalPorts: Set<Int> = emptySet()): List<McpServerConfig> =
        enabledMcpServers.mapNotNull { server ->
            if (server.id.isBlank() || server.url.isBlank()) null
            else server.toMcpServerConfig(extraBlockedLocalPorts)
        }

    /**
     * Secret-free deterministic fingerprint for prompt-staleness detection.
     * Returns `""` when all tools are disabled (default OFF).
     */
    fun capabilityFingerprint(discoveredMcpToolNames: Collection<String> = emptyList()): String {
        if (!hasAnyEnabledTool) return ""
        val sb = StringBuilder(256)
        sb.append("wf=").append(webFetchEnabled)
        sb.append(";ws=").append(webSearchEnabled)
        if (webSearchEnabled) {
            sb.append(':').append(webSearchProvider.wireName)
        }
        sb.append(";mcp=")
        for (server in enabledMcpServers) {
            sb.append(server.id).append('|')
                .append(server.slug()).append('|')
                .append(server.allowWriteTools).append('|')
                .append(server.allowLoopback).append(',')
        }
        sb.append(";tools=")
        for (name in discoveredMcpToolNames.sorted()) {
            sb.append(name).append(',')
        }
        val digest = MessageDigest.getInstance("SHA-256")
            .digest(sb.toString().toByteArray(Charsets.UTF_8))
        val hex = StringBuilder(32)
        for (i in 0 until 16) {
            val v = digest[i].toInt() and 0xFF
            hex.append(HEX_CHARS[v ushr 4])
            hex.append(HEX_CHARS[v and 0x0F])
        }
        return hex.toString()
    }

    override fun toString(): String =
        "AgentToolsConfig(webFetchEnabled=$webFetchEnabled, webSearchEnabled=$webSearchEnabled, " +
            "webSearchProvider=$webSearchProvider, " +
            "webSearchEndpoint=${McpServerConfig.redactEndpointUrl(effectiveWebSearchEndpoint())}, " +
            "webSearchApiKey=${if (webSearchApiKey.isEmpty()) "<empty>" else "<redacted>"}, " +
            "webSearchCustomMethod=$webSearchCustomMethod, " +
            "mcpServers=$mcpServers)"

    private companion object {
        private val HEX_CHARS: CharArray = "0123456789abcdef".toCharArray()
    }
}

/**
 * Pure-Kotlin app-private [SharedPreferences] store for optional Web Fetch,
 * Web Search, and MCP server settings.
 *
 * Security invariants:
 * - Stored strictly in app-private `MODE_PRIVATE` preferences (`agent_tools_prefs`),
 *   never logged, never included in diagnostic reports or crash exports.
 * - All features default OFF.
 * - Malformed or corrupted `mcp_servers_json` fails safely to an empty list
 *   rather than crashing.
 * - Pure [SharedPreferences] overloads enable 100% offline JVM unit testing.
 */
object AgentToolsPrefsStore {

    const val PREFS_NAME: String = "agent_tools_prefs"

    const val KEY_WEB_FETCH_ENABLED: String = "web_fetch_enabled"
    const val KEY_WEB_SEARCH_ENABLED: String = "web_search_enabled"
    const val KEY_WEB_SEARCH_PROVIDER: String = "web_search_provider"
    const val KEY_WEB_SEARCH_ENDPOINT: String = "web_search_endpoint"
    const val KEY_WEB_SEARCH_API_KEY: String = "web_search_api_key"
    const val KEY_WEB_SEARCH_CUSTOM_METHOD: String = "web_search_custom_method"
    const val KEY_MCP_SERVERS_JSON: String = "mcp_servers_json"

    const val MAX_MCP_SERVERS: Int = 32
    const val MAX_CUSTOM_HEADERS_PER_SERVER: Int = 16

    enum class UrlValidationError {
        EMPTY,
        MALFORMED,
        EMBEDDED_CREDENTIALS,
        HTTPS_REQUIRED,
        LOOPBACK_REQUIRED,
        LOOPBACK_NOT_ALLOWED,
        BLOCKED_LOCAL_PORT,
        UNSAFE_PORT,
    }

    sealed class UrlValidationResult {
        data class Valid(val normalizedUrl: String, val isLoopback: Boolean) : UrlValidationResult()
        data class Invalid(val error: UrlValidationError) : UrlValidationResult()
    }

    internal fun prefs(context: Context): SharedPreferences =
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    fun load(context: Context): AgentToolsConfig = load(prefs(context))

    fun load(preferences: SharedPreferences): AgentToolsConfig {
        val provider = parseProviderType(preferences.getString(KEY_WEB_SEARCH_PROVIDER, null))
        val storedEndpoint = preferences.getString(KEY_WEB_SEARCH_ENDPOINT, null).orEmpty().trim()
        val effectiveEndpoint = storedEndpoint.ifEmpty { provider.defaultEndpointUrl.orEmpty() }
        val customMethod = parseCustomMethod(preferences.getString(KEY_WEB_SEARCH_CUSTOM_METHOD, null))
        val mcpJson = preferences.getString(KEY_MCP_SERVERS_JSON, null)

        return AgentToolsConfig(
            webFetchEnabled = preferences.getBoolean(KEY_WEB_FETCH_ENABLED, false),
            webSearchEnabled = preferences.getBoolean(KEY_WEB_SEARCH_ENABLED, false),
            webSearchProvider = provider,
            webSearchEndpoint = effectiveEndpoint,
            webSearchApiKey = preferences.getString(KEY_WEB_SEARCH_API_KEY, null).orEmpty(),
            webSearchCustomMethod = customMethod,
            mcpServers = parseMcpServersJson(mcpJson),
        )
    }

    fun save(context: Context, config: AgentToolsConfig) = save(prefs(context), config)

    fun save(preferences: SharedPreferences, config: AgentToolsConfig) {
        preferences.edit()
            .putBoolean(KEY_WEB_FETCH_ENABLED, config.webFetchEnabled)
            .putBoolean(KEY_WEB_SEARCH_ENABLED, config.webSearchEnabled)
            .putString(KEY_WEB_SEARCH_PROVIDER, config.webSearchProvider.name)
            .putString(KEY_WEB_SEARCH_ENDPOINT, config.webSearchEndpoint.trim())
            .putString(KEY_WEB_SEARCH_API_KEY, config.webSearchApiKey.trim())
            .putString(KEY_WEB_SEARCH_CUSTOM_METHOD, config.webSearchCustomMethod.name)
            .putString(KEY_MCP_SERVERS_JSON, serializeMcpServersJson(config.mcpServers))
            .apply()
    }

    fun setWebFetchEnabled(context: Context, enabled: Boolean) =
        setWebFetchEnabled(prefs(context), enabled)

    fun setWebFetchEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_WEB_FETCH_ENABLED, enabled).apply()
    }

    fun setWebSearchEnabled(context: Context, enabled: Boolean) =
        setWebSearchEnabled(prefs(context), enabled)

    fun setWebSearchEnabled(preferences: SharedPreferences, enabled: Boolean) {
        preferences.edit().putBoolean(KEY_WEB_SEARCH_ENABLED, enabled).apply()
    }

    fun updateWebSearchSettings(
        context: Context,
        provider: WebSearchProviderType,
        endpoint: String,
        apiKey: String,
        customMethod: CustomJsonHttpMethod = CustomJsonHttpMethod.GET,
    ) = updateWebSearchSettings(prefs(context), provider, endpoint, apiKey, customMethod)

    fun updateWebSearchSettings(
        preferences: SharedPreferences,
        provider: WebSearchProviderType,
        endpoint: String,
        apiKey: String,
        customMethod: CustomJsonHttpMethod = CustomJsonHttpMethod.GET,
    ) {
        preferences.edit()
            .putString(KEY_WEB_SEARCH_PROVIDER, provider.name)
            .putString(KEY_WEB_SEARCH_ENDPOINT, endpoint.trim())
            .putString(KEY_WEB_SEARCH_API_KEY, apiKey.trim())
            .putString(KEY_WEB_SEARCH_CUSTOM_METHOD, customMethod.name)
            .apply()
    }

    fun saveMcpServers(context: Context, servers: List<StoredMcpServer>) =
        saveMcpServers(prefs(context), servers)

    fun saveMcpServers(preferences: SharedPreferences, servers: List<StoredMcpServer>) {
        preferences.edit()
            .putString(KEY_MCP_SERVERS_JSON, serializeMcpServersJson(servers))
            .apply()
    }

    /**
     * Syntactic & policy pre-validation for an MCP server endpoint URL before
     * saving. Full DNS-resolution and IP-pinned SSRF checks still run on every
     * live request inside [SsrfGuard] and [SafeHttpClient].
     */
    fun validateMcpServerUrl(
        rawUrl: String,
        allowLoopback: Boolean,
        extraBlockedLocalPorts: Set<Int> = emptySet(),
    ): UrlValidationResult = validateEndpointUrl(
        rawUrl = rawUrl,
        allowLoopback = allowLoopback,
        extraBlockedLocalPorts = extraBlockedLocalPorts,
    )

    /**
     * Syntactic & policy pre-validation for a Web Search provider endpoint URL
     * (always remote HTTPS on port 443, matching [SafeHttpClient] defaults).
     */
    fun validateSearchEndpointUrl(rawUrl: String): UrlValidationResult =
        validateEndpointUrl(
            rawUrl = rawUrl,
            allowLoopback = false,
            extraBlockedLocalPorts = emptySet(),
        )

    private fun validateEndpointUrl(
        rawUrl: String,
        allowLoopback: Boolean,
        extraBlockedLocalPorts: Set<Int>,
    ): UrlValidationResult {
        val trimmed = rawUrl.trim()
        if (trimmed.isEmpty()) {
            return UrlValidationResult.Invalid(UrlValidationError.EMPTY)
        }
        for (ch in trimmed) {
            if (ch.code <= 0x20 || ch.code == 0x7F || UntrustedContentEnvelope.isDangerousControlOrBidi(ch)) {
                return UrlValidationResult.Invalid(UrlValidationError.MALFORMED)
            }
        }
        val uri = try {
            URI(trimmed)
        } catch (_: URISyntaxException) {
            return UrlValidationResult.Invalid(UrlValidationError.MALFORMED)
        }

        val scheme = uri.scheme?.lowercase(Locale.ROOT)
        if (scheme != "https" && scheme != "http") {
            return UrlValidationResult.Invalid(UrlValidationError.HTTPS_REQUIRED)
        }
        val rawAuthority = uri.rawAuthority
        if (rawAuthority.isNullOrBlank()) {
            return UrlValidationResult.Invalid(UrlValidationError.MALFORMED)
        }
        if (uri.rawUserInfo != null || uri.userInfo != null || rawAuthority.contains('@')) {
            return UrlValidationResult.Invalid(UrlValidationError.EMBEDDED_CREDENTIALS)
        }
        val host = ToolOrchestrator.normalizeHost(uri.host)
            ?: return UrlValidationResult.Invalid(UrlValidationError.MALFORMED)

        val isLiteralLoopback = host == "localhost" || host == "127.0.0.1" || host == "::1"
        val effectivePort = when {
            uri.port != -1 -> uri.port
            scheme == "https" -> 443
            else -> 80
        }
        if (effectivePort !in 1..65_535) {
            return UrlValidationResult.Invalid(UrlValidationError.UNSAFE_PORT)
        }

        if (!allowLoopback) {
            if (scheme != "https") {
                return UrlValidationResult.Invalid(UrlValidationError.HTTPS_REQUIRED)
            }
            if (isLiteralLoopback) {
                return UrlValidationResult.Invalid(UrlValidationError.LOOPBACK_NOT_ALLOWED)
            }
            if (effectivePort !in SsrfGuard.DEFAULT_REMOTE_PORTS) {
                return UrlValidationResult.Invalid(UrlValidationError.UNSAFE_PORT)
            }
            return UrlValidationResult.Valid(normalizedUrl = trimmed, isLoopback = false)
        }

        // allowLoopback == true matches SsrfGuard.Policy.explicitLoopback semantics:
        // permit ONLY explicit loopback hosts and block MobiInfer's own ports.
        // Android network_security_config.xml permits cleartext HTTP only for
        // 127.0.0.1 and localhost (not IPv6 literal ::1), so require HTTPS on ::1.
        if (!isLiteralLoopback) {
            return UrlValidationResult.Invalid(UrlValidationError.LOOPBACK_REQUIRED)
        }
        if (host == "::1" && scheme != "https") {
            return UrlValidationResult.Invalid(UrlValidationError.HTTPS_REQUIRED)
        }
        val blockedPorts = SsrfGuard.ALWAYS_BLOCKED_LOCAL_PORTS + extraBlockedLocalPorts
        if (effectivePort in blockedPorts) {
            return UrlValidationResult.Invalid(UrlValidationError.BLOCKED_LOCAL_PORT)
        }
        return UrlValidationResult.Valid(normalizedUrl = trimmed, isLoopback = true)
    }

    internal fun parseProviderType(raw: String?): WebSearchProviderType {
        if (raw.isNullOrBlank()) return WebSearchProviderType.PARALLEL
        val normalized = raw.trim().uppercase(Locale.ROOT)
        return when (normalized) {
            "EXA" -> WebSearchProviderType.EXA
            "PARALLEL" -> WebSearchProviderType.PARALLEL
            "TINYFISH" -> WebSearchProviderType.TINYFISH
            "DEEPSEEK", "DEEPSEEK_WEBSEARCH" -> WebSearchProviderType.DEEPSEEK
            "BRAVE" -> WebSearchProviderType.BRAVE
            "TAVILY" -> WebSearchProviderType.TAVILY
            "KEENABLE" -> WebSearchProviderType.KEENABLE
            "SEARXNG" -> WebSearchProviderType.SEARXNG
            "CUSTOM", "CUSTOM_JSON" -> WebSearchProviderType.CUSTOM_JSON
            else -> WebSearchProviderType.PARALLEL
        }
    }

    internal fun parseCustomMethod(raw: String?): CustomJsonHttpMethod {
        if (raw.isNullOrBlank()) return CustomJsonHttpMethod.GET
        return if (raw.trim().equals("POST", ignoreCase = true)) {
            CustomJsonHttpMethod.POST
        } else {
            CustomJsonHttpMethod.GET
        }
    }

    /**
     * Pure-Kotlin fail-safe parser for `mcp_servers_json`.
     * Never throws on malformed JSON, wrong root types, or partial entries.
     */
    fun parseMcpServersJson(rawJson: String?): List<StoredMcpServer> {
        if (rawJson.isNullOrBlank()) return emptyList()
        val parsed = try {
            LocalServerChatClient.MinimalJson.parse(rawJson)
        } catch (_: IllegalArgumentException) {
            return emptyList()
        }
        val array = parsed as? List<*> ?: return emptyList()
        val out = ArrayList<StoredMcpServer>(minOf(array.size, MAX_MCP_SERVERS))
        val seenIds = HashSet<String>()

        for (item in array) {
            if (out.size >= MAX_MCP_SERVERS) break
            val obj = item as? Map<*, *> ?: continue
            val id = (obj["id"] as? String)?.trim().orEmpty()
            val url = (obj["url"] as? String)?.trim().orEmpty()
            if (id.isEmpty() || url.isEmpty() || !seenIds.add(id)) continue

            val name = (obj["name"] as? String)?.trim().orEmpty().ifEmpty { id }
            val enabled = (obj["enabled"] as? Boolean) ?: true
            val allowLoopback = (obj["allowLoopback"] as? Boolean) ?: false
            val allowWriteTools = (obj["allowWriteTools"] as? Boolean) ?: false
            val bearerToken = (obj["bearerToken"] as? String)
                ?: (obj["bearer"] as? String)
                ?: ""

            val headers = LinkedHashMap<String, String>()
            val rawHeaders = obj["headers"] as? Map<*, *>
            if (rawHeaders != null) {
                for ((k, v) in rawHeaders) {
                    if (headers.size >= MAX_CUSTOM_HEADERS_PER_SERVER) break
                    val key = (k as? String)?.trim().orEmpty()
                    val value = (v as? String)?.trim().orEmpty()
                    if (key.isNotEmpty() && value.isNotEmpty()) {
                        headers[key] = value
                    }
                }
            }

            out.add(
                StoredMcpServer(
                    id = id,
                    name = name,
                    url = url,
                    enabled = enabled,
                    allowLoopback = allowLoopback,
                    allowWriteTools = allowWriteTools,
                    bearerToken = bearerToken,
                    customHeaders = headers,
                )
            )
        }
        return out
    }

    /**
     * Pure-Kotlin deterministic JSON serializer for [StoredMcpServer] lists.
     */
    fun serializeMcpServersJson(servers: List<StoredMcpServer>): String {
        if (servers.isEmpty()) return "[]"
        val bounded = servers.take(MAX_MCP_SERVERS)
        val sb = StringBuilder(bounded.size * 160)
        sb.append('[')
        var written = 0
        val seenIds = HashSet<String>()
        for (server in bounded) {
            val id = server.id.trim()
            val url = server.url.trim()
            if (id.isEmpty() || url.isEmpty() || !seenIds.add(id)) continue
            if (written > 0) sb.append(',')
            written++
            sb.append("{\"id\":")
            appendJsonString(sb, id)
            sb.append(",\"name\":")
            appendJsonString(sb, server.name.trim().ifEmpty { id })
            sb.append(",\"url\":")
            appendJsonString(sb, url)
            sb.append(",\"enabled\":").append(server.enabled)
            sb.append(",\"allowLoopback\":").append(server.allowLoopback)
            sb.append(",\"allowWriteTools\":").append(server.allowWriteTools)
            if (server.bearerToken.isNotEmpty()) {
                sb.append(",\"bearerToken\":")
                appendJsonString(sb, server.bearerToken)
            }
            if (server.customHeaders.isNotEmpty()) {
                sb.append(",\"headers\":{")
                var hCount = 0
                for ((k, v) in server.customHeaders) {
                    if (hCount >= MAX_CUSTOM_HEADERS_PER_SERVER) break
                    val ck = k.trim()
                    val cv = v.trim()
                    if (ck.isEmpty() || cv.isEmpty()) continue
                    if (hCount > 0) sb.append(',')
                    appendJsonString(sb, ck)
                    sb.append(':')
                    appendJsonString(sb, cv)
                    hCount++
                }
                sb.append('}')
            }
            sb.append('}')
        }
        sb.append(']')
        return sb.toString()
    }

    private fun appendJsonString(sb: StringBuilder, raw: String) {
        ConfigurableWebSearchProvider.appendJsonString(sb, raw)
    }
}
