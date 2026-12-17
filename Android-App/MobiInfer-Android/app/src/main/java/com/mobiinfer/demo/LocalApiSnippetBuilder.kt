package com.mobiinfer.demo

import java.util.Locale

/**
 * Pure-Kotlin generator for ready-to-paste coding-agent configuration snippets
 * targeting MobiInfer's embedded OpenAI-compatible Local API server.
 *
 * Security policy: when API key authentication is enabled, generated snippets
 * emit [PLACEHOLDER_API_KEY] (`YOUR_API_KEY`) by default unless the caller
 * explicitly sets [ConfigSpec.includeRealApiKey] to `true`.
 */
object LocalApiSnippetBuilder {

    const val PLACEHOLDER_API_KEY = "YOUR_API_KEY"
    const val DEFAULT_NO_AUTH_KEY = "mobiinfer-local"
    const val DEFAULT_CONTEXT_LIMIT = 8192
    const val DEFAULT_OUTPUT_LIMIT = 8192
    private const val MIN_OUTPUT_LIMIT = 1024

    enum class ClientPreset {
        OPENCODE,
        OPENAI_COMPATIBLE,
        CURL,
    }

    data class ConfigSpec(
        val baseUrl: String,
        val modelId: String,
        val modelDisplayName: String,
        val supportsThinking: Boolean,
        val contextLimit: Int,
        val authEnabled: Boolean,
        val apiKey: String? = null,
        val includeRealApiKey: Boolean = false,
    )

    fun buildSnippet(preset: ClientPreset, spec: ConfigSpec): String = when (preset) {
        ClientPreset.OPENCODE -> buildOpenCodeJson(spec)
        ClientPreset.OPENAI_COMPATIBLE -> buildOpenAiCompatibleSummary(spec)
        ClientPreset.CURL -> buildCurlCommand(spec)
    }

    /**
     * Generates an `opencode.json` configuration compatible with `@ai-sdk/openai-compatible`
     * (verified against opencode v2.4.6).
     */
    fun buildOpenCodeJson(spec: ConfigSpec): String {
        val baseUrl = normalizeBaseUrl(spec.baseUrl)
        val modelId = normalizeModelId(spec.modelId)
        val displayName = spec.modelDisplayName.trim().ifEmpty { modelId }
        val context = effectiveContextLimit(spec.contextLimit)
        val output = effectiveOutputLimit(context)
        val apiKey = resolveApiKeyForJson(spec)

        return buildString {
            appendLine("{")
            appendLine("  \"\$schema\": \"https://opencode.ai/config.json\",")
            appendLine("  \"model\": ${jsonString("mobiinfer/$modelId")},")
            appendLine("  \"provider\": {")
            appendLine("    \"mobiinfer\": {")
            appendLine("      \"name\": \"MobiInfer Local\",")
            appendLine("      \"npm\": \"@ai-sdk/openai-compatible\",")
            appendLine("      \"options\": {")
            appendLine("        \"baseURL\": ${jsonString(baseUrl)},")
            appendLine("        \"apiKey\": ${jsonString(apiKey)}")
            appendLine("      },")
            appendLine("      \"models\": {")
            appendLine("        ${jsonString(modelId)}: {")
            appendLine("          \"name\": ${jsonString(displayName)},")
            appendLine("          \"reasoning\": ${spec.supportsThinking},")
            appendLine("          \"tool_call\": true,")
            appendLine("          \"limit\": {")
            appendLine("            \"context\": $context,")
            appendLine("            \"output\": $output")
            appendLine("          }")
            appendLine("        }")
            appendLine("      }")
            appendLine("    }")
            appendLine("  }")
            append("}")
        }
    }

    /**
     * Generates a compact key-value summary ready to paste into OpenAI-compatible
     * clients such as Goose, Cline, or Cursor.
     */
    fun buildOpenAiCompatibleSummary(spec: ConfigSpec): String {
        val baseUrl = normalizeBaseUrl(spec.baseUrl)
        val modelId = normalizeModelId(spec.modelId)
        val context = effectiveContextLimit(spec.contextLimit)
        val keyLine = if (!spec.authEnabled) {
            "none (or any placeholder, e.g. $DEFAULT_NO_AUTH_KEY)"
        } else {
            resolveApiKeyWhenAuthEnabled(spec)
        }
        return buildString {
            appendLine("Base URL: $baseUrl")
            appendLine("Model ID: $modelId")
            appendLine("API Key: $keyLine")
            appendLine("Context Limit: $context")
            append("Thinking: ${if (spec.supportsThinking) "supported" else "off"}")
        }
    }

    /**
     * Generates a POSIX-shell-safe `curl` smoke-test command against
     * `<baseURL>/chat/completions`.
     */
    fun buildCurlCommand(spec: ConfigSpec): String {
        val baseUrl = normalizeBaseUrl(spec.baseUrl)
        val modelId = normalizeModelId(spec.modelId)
        val endpoint = "$baseUrl/chat/completions"
        val payload = "{\"model\":${jsonString(modelId)},\"messages\":[{\"role\":\"user\",\"content\":\"Hello from MobiInfer!\"}],\"max_tokens\":64}"

        return buildString {
            append("curl -sS -X POST ")
            append(shellSingleQuote(endpoint))
            appendLine(" \\")
            append("  -H 'Content-Type: application/json'")
            if (spec.authEnabled) {
                val token = resolveApiKeyWhenAuthEnabled(spec)
                appendLine(" \\")
                append("  -H ")
                append(shellSingleQuote("Authorization: Bearer $token"))
            }
            appendLine(" \\")
            append("  -d ")
            append(shellSingleQuote(payload))
        }
    }

    internal fun effectiveContextLimit(raw: Int): Int =
        if (raw > 0) raw else DEFAULT_CONTEXT_LIMIT

    internal fun effectiveOutputLimit(contextLimit: Int): Int =
        minOf(DEFAULT_OUTPUT_LIMIT, (contextLimit / 2).coerceAtLeast(MIN_OUTPUT_LIMIT))
            .coerceAtMost(contextLimit)

    internal fun jsonString(raw: String): String {
        val out = StringBuilder(raw.length + 2)
        out.append('"')
        for (ch in raw) {
            when (ch) {
                '"' -> out.append("\\\"")
                '\\' -> out.append("\\\\")
                '\b' -> out.append("\\b")
                '\u000C' -> out.append("\\f")
                '\n' -> out.append("\\n")
                '\r' -> out.append("\\r")
                '\t' -> out.append("\\t")
                else -> {
                    if (ch.code < 0x20) {
                        out.append("\\u%04x".format(Locale.ROOT, ch.code))
                    } else {
                        out.append(ch)
                    }
                }
            }
        }
        out.append('"')
        return out.toString()
    }

    /**
     * Quotes [raw] as a single-quoted POSIX shell literal so characters like
     * `$`, `` ` ``, `"`, `\`, `!`, spaces, and single quotes cannot trigger
     * shell expansion or injection.
     */
    internal fun shellSingleQuote(raw: String): String =
        "'" + raw.replace("'", "'\"'\"'") + "'"

    private fun sanitizeHeaderSafe(raw: String): String =
        raw.replace("\r", "").replace("\n", "").trim()

    private fun normalizeBaseUrl(raw: String): String =
        sanitizeHeaderSafe(raw).trimEnd('/').ifEmpty {
            LocalNetworkAddress.formatLoopbackEndpoint(ModelPrefsStore.DEFAULT_LOCAL_API_PORT)
        }

    private fun normalizeModelId(raw: String): String =
        raw.trim().ifEmpty { "mobiinfer-model" }

    private fun resolveApiKeyForJson(spec: ConfigSpec): String =
        if (!spec.authEnabled) {
            DEFAULT_NO_AUTH_KEY
        } else {
            resolveApiKeyWhenAuthEnabled(spec)
        }

    private fun resolveApiKeyWhenAuthEnabled(spec: ConfigSpec): String {
        val cleaned = sanitizeHeaderSafe(spec.apiKey.orEmpty())
        return if (spec.includeRealApiKey && cleaned.isNotEmpty()) {
            cleaned
        } else {
            PLACEHOLDER_API_KEY
        }
    }
}
