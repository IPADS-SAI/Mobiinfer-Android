package com.mobiinfer.demo.tools

import java.security.MessageDigest

/**
 * Fail-closed risk classifier, access-policy gate, and collision-resistant
 * deterministic tool namespacing helper for optional MCP tools.
 *
 * Security invariants:
 * - Classification is strictly fail-closed: a tool is [ToolRisk.READ_ONLY]
 *   ONLY when `annotations != null`, `annotations.readOnlyHint == true`, AND
 *   `annotations.destructiveHint != true`. Missing annotations, null/false
 *   `readOnlyHint`, or `destructiveHint == true` ALL classify as
 *   [ToolRisk.MUTATING_OR_SENSITIVE].
 * - Default [McpServerAccessPolicy] (`allowWriteTools = false`) hides all
 *   [ToolRisk.MUTATING_OR_SENSITIVE] tools from the model completely.
 * - [requiresExplicitConsent] returns `true` for ANY
 *   [ToolRisk.MUTATING_OR_SENSITIVE] tool OR whenever the turn has been
 *   tainted by untrusted external data (`taintedByUntrustedData == true`).
 * - [namespaceToolName] deterministically produces
 *   `mcp__<sanitizedSlug>__<sanitizedTool>` strictly within `[a-z0-9_-]` and
 *   `<= 64` chars, appending a deterministic 8-hex-char SHA-256 suffix
 *   whenever truncation, character sanitization, or separator disambiguation
 *   occurs so distinct `(serverSlug, toolName)` pairs never silently collide.
 */
object McpToolClassifier {

    const val NAMESPACE_PREFIX: String = "mcp__"
    const val NAMESPACE_SEPARATOR: String = "__"
    const val MAX_NAMESPACED_TOOL_NAME_LENGTH: Int = 64

    private const val HASH_HEX_LENGTH: Int = 8
    private const val MIN_TRUNCATED_SLUG_BUDGET: Int = 16
    private const val DEFAULT_FALLBACK_SLUG: String = "server"
    private const val DEFAULT_FALLBACK_TOOL: String = "tool"
    private val HEX_CHARS: CharArray = "0123456789abcdef".toCharArray()
    private val VALID_NAMESPACED_REGEX =
        Regex("^mcp__[a-z0-9-]+(?:_[a-z0-9-]+)*__[a-z0-9-]+(?:_[a-z0-9-]+)*$")
    private val ENDS_WITH_HASH_SUFFIX_REGEX = Regex("_[0-9a-f]{8}$")

    enum class ToolRisk {
        READ_ONLY,
        MUTATING_OR_SENSITIVE,
    }

    data class McpToolAnnotations(
        val readOnlyHint: Boolean? = null,
        val destructiveHint: Boolean? = null,
        val idempotentHint: Boolean? = null,
        val openWorldHint: Boolean? = null,
    )

    data class McpServerAccessPolicy(
        val allowWriteTools: Boolean = false,
    )

    enum class ExecutionDecision {
        DENY_HIDDEN_BY_POLICY,
        REQUIRE_CONSENT,
        ALLOW_SILENT,
    }

    /**
     * Classifies an MCP tool strictly fail-closed based on its [annotations].
     */
    fun classify(annotations: McpToolAnnotations?): ToolRisk {
        if (annotations == null) return ToolRisk.MUTATING_OR_SENSITIVE
        return if (annotations.readOnlyHint == true && annotations.destructiveHint != true) {
            ToolRisk.READ_ONLY
        } else {
            ToolRisk.MUTATING_OR_SENSITIVE
        }
    }

    /**
     * Returns whether a tool with [risk] should be exposed to the model under
     * [policy]. Mutating/sensitive tools are hidden when `allowWriteTools` is
     * `false`.
     */
    fun isToolVisible(
        risk: ToolRisk,
        policy: McpServerAccessPolicy = McpServerAccessPolicy(),
    ): Boolean = when (risk) {
        ToolRisk.READ_ONLY -> true
        ToolRisk.MUTATING_OR_SENSITIVE -> policy.allowWriteTools
    }

    /**
     * Convenience overload evaluating visibility directly from [annotations].
     */
    fun isToolVisible(
        annotations: McpToolAnnotations?,
        policy: McpServerAccessPolicy = McpServerAccessPolicy(),
    ): Boolean = isToolVisible(classify(annotations), policy)

    /**
     * Returns `true` when executing a tool with [risk] MUST block on explicit
     * user confirmation (`ToolConsentDialog`).
     *
     * Always returns `true` for ANY [ToolRisk.MUTATING_OR_SENSITIVE] tool, and
     * also returns `true` whenever [taintedByUntrustedData] is `true` so
     * untrusted web/tool output cannot silently drive further MCP tool calls.
     */
    fun requiresExplicitConsent(
        risk: ToolRisk,
        taintedByUntrustedData: Boolean,
    ): Boolean = risk == ToolRisk.MUTATING_OR_SENSITIVE || taintedByUntrustedData

    /**
     * Convenience overload evaluating consent directly from [annotations].
     */
    fun requiresExplicitConsent(
        annotations: McpToolAnnotations?,
        taintedByUntrustedData: Boolean,
    ): Boolean = requiresExplicitConsent(classify(annotations), taintedByUntrustedData)

    /**
     * Evaluates the full policy + consent execution decision for a tool call.
     */
    fun evaluateCall(
        annotations: McpToolAnnotations?,
        policy: McpServerAccessPolicy = McpServerAccessPolicy(),
        taintedByUntrustedData: Boolean = false,
    ): ExecutionDecision {
        val risk = classify(annotations)
        if (!isToolVisible(risk, policy)) {
            return ExecutionDecision.DENY_HIDDEN_BY_POLICY
        }
        return if (requiresExplicitConsent(risk, taintedByUntrustedData)) {
            ExecutionDecision.REQUIRE_CONSENT
        } else {
            ExecutionDecision.ALLOW_SILENT
        }
    }

    /**
     * Produces a deterministic, collision-resistant namespaced MCP tool name:
     * `mcp__<sanitizedSlug>__<sanitizedTool>` (or with `_<8-char sha256>`
     * suffix whenever characters were modified/stripped, `serverSlug` or
     * `toolName` contained `__`, or the name exceeded 64 characters).
     */
    fun namespaceToolName(serverSlug: String, toolName: String): String {
        val slugResult = sanitizeSegment(serverSlug, DEFAULT_FALLBACK_SLUG)
        val toolResult = sanitizeSegment(toolName, DEFAULT_FALLBACK_TOOL)

        val candidate = "$NAMESPACE_PREFIX${slugResult.value}$NAMESPACE_SEPARATOR${toolResult.value}"
        val needsHash = slugResult.wasModified ||
            toolResult.wasModified ||
            ENDS_WITH_HASH_SUFFIX_REGEX.containsMatchIn(toolResult.value) ||
            candidate.length > MAX_NAMESPACED_TOOL_NAME_LENGTH

        if (!needsHash) {
            return candidate
        }

        // Length-prefixed framing guarantees injectivity across arbitrary UTF-16 inputs.
        val hashSuffix = shortSha256Hex("${serverSlug.length}:$serverSlug:${toolName.length}:$toolName")
        // Overhead: "mcp__" (5) + "__" (2) + "_" (1) + hash (8) = 16 chars => 48 chars left.
        val overhead = NAMESPACE_PREFIX.length + NAMESPACE_SEPARATOR.length + 1 + HASH_HEX_LENGTH
        val available = MAX_NAMESPACED_TOOL_NAME_LENGTH - overhead

        val slugClean = slugResult.value
        val toolClean = toolResult.value

        val (rawSlugPart, rawToolPart) = if (slugClean.length + toolClean.length <= available) {
            slugClean to toolClean
        } else {
            val maxSlugLen = minOf(
                slugClean.length,
                maxOf(MIN_TRUNCATED_SLUG_BUDGET, available - toolClean.length),
            ).coerceAtLeast(1)
            val maxToolLen = (available - maxSlugLen).coerceAtLeast(1)
            slugClean.substring(0, maxSlugLen) to
                toolClean.substring(0, minOf(toolClean.length, maxToolLen))
        }

        val slugPart = rawSlugPart.trimEnd('_').ifEmpty { DEFAULT_FALLBACK_SLUG.take(1) }
        val toolPart = rawToolPart.trimEnd('_').ifEmpty { DEFAULT_FALLBACK_TOOL.take(1) }
        return "$NAMESPACE_PREFIX$slugPart$NAMESPACE_SEPARATOR${toolPart}_$hashSuffix"
    }

    /**
     * Returns `true` iff [name] is a syntactically valid namespaced MCP tool
     * name within [MAX_NAMESPACED_TOOL_NAME_LENGTH].
     */
    fun isNamespacedMcpToolName(name: String): Boolean =
        name.length <= MAX_NAMESPACED_TOOL_NAME_LENGTH && VALID_NAMESPACED_REGEX.matches(name)

    private data class SanitizedSegment(
        val value: String,
        val wasModified: Boolean,
    )

    private fun sanitizeSegment(raw: String, fallback: String): SanitizedSegment {
        if (raw.isEmpty()) {
            return SanitizedSegment(value = fallback, wasModified = true)
        }
        val sb = StringBuilder(raw.length)
        var modified = false
        for (ch in raw) {
            when {
                ch in 'a'..'z' || ch in '0'..'9' || ch == '-' -> sb.append(ch)
                ch == '_' -> {
                    if (sb.isNotEmpty() && sb[sb.length - 1] == '_') {
                        // Collapse "__" inside segments so namespace separators remain unambiguous.
                        modified = true
                    } else {
                        sb.append('_')
                    }
                }
                ch in 'A'..'Z' -> {
                    sb.append((ch.code + 32).toChar())
                    modified = true
                }
                else -> {
                    modified = true
                    if (sb.isNotEmpty() && sb[sb.length - 1] != '_') {
                        sb.append('_')
                    }
                }
            }
        }
        var cleaned = sb.toString().trim('_')
        if (cleaned.isEmpty()) {
            cleaned = fallback
            modified = true
        } else if (cleaned.length != sb.length) {
            modified = true
        }
        return SanitizedSegment(value = cleaned, wasModified = modified)
    }

    private fun shortSha256Hex(input: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
        val out = CharArray(HASH_HEX_LENGTH)
        val byteCount = HASH_HEX_LENGTH / 2
        for (i in 0 until byteCount) {
            val v = digest[i].toInt() and 0xFF
            out[i * 2] = HEX_CHARS[v ushr 4]
            out[i * 2 + 1] = HEX_CHARS[v and 0x0F]
        }
        return String(out)
    }
}
