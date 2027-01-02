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
        val videoModelId: String? = null,
        val includeImage: Boolean = true,
    )

    fun formatGenerationsUrl(baseUrl: String): String {
        val clean = normalizeBaseUrl(baseUrl)
        return if (clean.endsWith("/images/generations")) {
            clean
        } else {
            "$clean/images/generations"
        }
    }

    fun buildCurlCommand(spec: Spec): String = listOfNotNull(
        if (spec.includeImage) buildCurlCommand(spec, video = false) else null,
        spec.videoModelId?.let { buildCurlCommand(spec, video = true) },
    ).joinToString("\n\n")

    private fun buildCurlCommand(spec: Spec, video: Boolean): String {
        val endpoint = if (video) {
            formatGenerationsUrl(spec.baseUrl).removeSuffix("/images/generations") + "/videos/generations"
        } else formatGenerationsUrl(spec.baseUrl)
        val modelId = (if (video) spec.videoModelId else spec.modelId)?.trim().orEmpty()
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
            append(LocalApiSnippetBuilder.jsonString(if (video) "A slow pan across a sunlit garden" else DEFAULT_PROMPT))
            if (video) {
                append(",\"width\":512,\"height\":288,\"frames\":56,\"fps\":24")
            } else {
                append(",\"size\":")
                append(LocalApiSnippetBuilder.jsonString(size))
                append(",\"n\":1")
            }
            append(",\"response_format\":\"b64_json\"}")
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
