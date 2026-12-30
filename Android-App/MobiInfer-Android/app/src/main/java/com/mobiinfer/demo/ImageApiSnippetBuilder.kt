package com.mobiinfer.demo

/**
 * Pure-Kotlin generator for copyable client snippets targeting MobiInfer's
 * standalone Image Generation Local API (`POST /v1/images/generations`).
 *
 * Mirrors [LocalApiSnippetBuilder]'s security policy: when Bearer API key auth
 * is enabled, snippets emit [LocalApiSnippetBuilder.PLACEHOLDER_API_KEY]
 * (`YOUR_API_KEY`) unless [Spec.includeRealApiKey] is explicitly set to `true`.
 */
object ImageApiSnippetBuilder {

    const val DEFAULT_PROMPT = "A sunlit ceramic teapot on a wooden desk, natural photography"
    const val DEFAULT_SIZE = "512x512"

    data class Spec(
        val baseUrl: String,
        val modelId: String?,
        val size: String = DEFAULT_SIZE,
        val authEnabled: Boolean = false,
        val apiKey: String? = null,
        val includeRealApiKey: Boolean = false,
    )

    fun formatGenerationsUrl(baseUrl: String): String {
        val clean = normalizeBaseUrl(baseUrl)
        return if (clean.endsWith("/images/generations")) {
            clean
        } else {
            "$clean/images/generations"
        }
    }

    fun buildCurlCommand(spec: Spec): String {
        val endpoint = formatGenerationsUrl(spec.baseUrl)
        val modelId = spec.modelId?.trim().orEmpty()
        val size = ImageLocalApiServer.parseValidSize(spec.size)
            ?.let { (w, h) -> "${w}x$h" }
            ?: DEFAULT_SIZE
        val payload = buildString {
            append('{')
            if (modelId.isNotEmpty()) {
                append("\"model\":")
                append(LocalApiSnippetBuilder.jsonString(modelId))
                append(',')
            }
            append("\"prompt\":")
            append(LocalApiSnippetBuilder.jsonString(DEFAULT_PROMPT))
            append(",\"size\":")
            append(LocalApiSnippetBuilder.jsonString(size))
            append(",\"n\":1,\"response_format\":\"b64_json\"}")
        }
        return buildString {
            append("curl -sS -X POST ")
            append(LocalApiSnippetBuilder.shellSingleQuote(endpoint))
            appendLine(" \\")
            append("  -H 'Content-Type: application/json'")
            if (spec.authEnabled) {
                val token = resolveToken(spec)
                appendLine(" \\")
                append("  -H ")
                append(LocalApiSnippetBuilder.shellSingleQuote("Authorization: Bearer $token"))
            }
            appendLine(" \\")
            append("  -d ")
            append(LocalApiSnippetBuilder.shellSingleQuote(payload))
        }
    }

    private fun normalizeBaseUrl(raw: String): String =
        raw.replace("\r", "").replace("\n", "").trim().trimEnd('/').ifEmpty {
            LocalNetworkAddress.formatLoopbackEndpoint(ModelPrefsStore.DEFAULT_IMAGE_API_PORT)
        }

    private fun resolveToken(spec: Spec): String {
        val cleaned = spec.apiKey.orEmpty().replace("\r", "").replace("\n", "").trim()
        return if (spec.includeRealApiKey && cleaned.isNotEmpty()) {
            cleaned
        } else {
            LocalApiSnippetBuilder.PLACEHOLDER_API_KEY
        }
    }
}
