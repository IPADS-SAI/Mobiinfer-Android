package com.mobiinfer.demo

/**
 * Pure-Kotlin Markdown exporter for active chat conversations.
 *
 * Privacy & safety guarantees:
 * - Emits only conversation text, model display name, export timestamp, and
 *   sanitized attachment metadata (basenames only). Never emits local filesystem
 *   paths, `content://` URIs, `file://` URIs, or native runtime paths.
 * - Parses `<think>...</think>` blocks into collapsible Markdown `<details>`
 *   sections (escaping literal `</details>` inside thinking text so structure
 *   stays valid).
 * - Bounds total output length ([MAX_EXPORT_CHARS]) and signals whether the
 *   exported Markdown fits safely within Android's Binder `Intent.EXTRA_TEXT`
 *   limit ([MAX_INTENT_SHARE_CHARS]) so callers can cleanly fall back to clipboard.
 */
object ConversationMarkdownExporter {

    const val MAX_EXPORT_CHARS: Int = 500_000
    const val MAX_INTENT_SHARE_CHARS: Int = 180_000

    enum class Role {
        USER,
        ASSISTANT
    }

    data class ExportTurn(
        val role: Role,
        val text: String,
        val documentName: String? = null,
        val documentMeta: String? = null,
        val hasImage: Boolean = false,
        val isVideo: Boolean = false,
        val imagePrompt: String? = null,
        val generatedImageError: String? = null
    )

    data class ExportLabels(
        val defaultTitle: String = "MobiInfer Chat Export",
        val modelLabel: String = "Model",
        val exportedAtLabel: String = "Exported",
        val userLabel: String = "User",
        val assistantLabel: String = "Assistant",
        val thinkingSummaryLabel: String = "Thinking",
        val documentAttachmentLabel: String = "Document",
        val imageAttachmentLabel: String = "Image attached",
        val videoAttachmentLabel: String = "Video attached",
        val generatedImageLabel: String = "Generated image",
        val truncatedNotice: String = "... [Export truncated due to length limit]"
    )

    data class ExportResult(
        val markdown: String,
        val title: String,
        val turnCount: Int,
        val wasTruncated: Boolean,
        val fitsIntentShare: Boolean
    )

    /**
     * Converts live UI [ChatMessage] entries into sanitized [ExportTurn] records,
     * omitting non-dialogue cards (`WelcomeCard`, `ModelDownloadPrompt`), loading
     * placeholders, and any local image paths / URIs.
     */
    fun fromChatMessages(messages: List<ChatMessage>): List<ExportTurn> {
        val turns = mutableListOf<ExportTurn>()
        for (msg in messages) {
            when (msg) {
                is ChatMessage.UserMessage -> {
                    val hasAttachment = !msg.documentName.isNullOrBlank() ||
                        msg.imageBitmap != null ||
                        !msg.imageInfo.isNullOrBlank() ||
                        !msg.imageUri.isNullOrBlank()
                    if (msg.text.isBlank() && !hasAttachment) continue
                    turns += ExportTurn(
                        role = Role.USER,
                        text = msg.text,
                        documentName = msg.documentName,
                        documentMeta = msg.documentMeta,
                        hasImage = msg.imageBitmap != null || !msg.imageInfo.isNullOrBlank() || !msg.imageUri.isNullOrBlank(),
                        isVideo = msg.isVideo
                    )
                }
                is ChatMessage.AiMessage -> {
                    if (msg.isLoadingPlaceholder) continue
                    if (msg.text.isBlank()) continue
                    turns += ExportTurn(
                        role = Role.ASSISTANT,
                        text = msg.text
                    )
                }
                is ChatMessage.ImageResult -> {
                    if (msg.isGenerating) continue
                    turns += ExportTurn(
                        role = Role.ASSISTANT,
                        text = "",
                        imagePrompt = msg.prompt,
                        generatedImageError = msg.error
                    )
                }
                is ChatMessage.WelcomeCard,
                is ChatMessage.ModelDownloadPrompt -> Unit
            }
        }
        return turns
    }

    /**
     * Formats [turns] into a standalone Markdown document, or returns `null` if
     * [turns] contains no exportable content.
     */
    fun export(
        turns: List<ExportTurn>,
        modelName: String,
        exportedAt: String,
        conversationTitle: String? = null,
        labels: ExportLabels = ExportLabels(),
        maxChars: Int = MAX_EXPORT_CHARS,
        maxIntentShareChars: Int = MAX_INTENT_SHARE_CHARS
    ): ExportResult? {
        if (turns.isEmpty()) return null

        val safeTitle = sanitizeHeaderLine(conversationTitle).ifEmpty {
            deriveTitleFromTurns(turns) ?: sanitizeHeaderLine(labels.defaultTitle).ifEmpty { "Chat Export" }
        }
        val safeModel = sanitizeHeaderLine(modelName).ifEmpty { "Unknown" }
        val safeTimestamp = sanitizeHeaderLine(exportedAt)

        val sb = StringBuilder(4096)
        sb.append("# ").append(safeTitle).append("\n\n")
        sb.append("- **").append(sanitizeHeaderLine(labels.modelLabel)).append("**: ")
            .append(safeModel).append('\n')
        if (safeTimestamp.isNotEmpty()) {
            sb.append("- **").append(sanitizeHeaderLine(labels.exportedAtLabel)).append("**: ")
                .append(safeTimestamp).append('\n')
        }
        sb.append("\n---\n")

        var exportedTurns = 0
        for (turn in turns) {
            val section = formatTurn(turn, labels) ?: continue
            sb.append('\n').append(section).append('\n')
            exportedTurns++
        }
        if (exportedTurns == 0) return null

        val limit = maxChars.coerceAtLeast(128)
        val raw = sb.toString().trimEnd() + "\n"
        val (finalMarkdown, truncated) = truncateWithNotice(
            text = raw,
            maxChars = limit,
            truncatedNotice = labels.truncatedNotice
        )

        return ExportResult(
            markdown = finalMarkdown,
            title = safeTitle,
            turnCount = exportedTurns,
            wasTruncated = truncated,
            fitsIntentShare = finalMarkdown.length <= maxIntentShareChars.coerceAtLeast(1)
        )
    }

    /**
     * Clamps [markdown] to a Binder-safe length ([maxChars], default [MAX_INTENT_SHARE_CHARS])
     * without splitting a UTF-16 surrogate pair, appending [truncatedNotice] if truncated.
     * Used before calling `ClipboardManager.setPrimaryClip` so huge exports never trigger
     * Android's 1 MiB Binder `TransactionTooLargeException`.
     */
    fun clampForBinderClipboard(
        markdown: String,
        maxChars: Int = MAX_INTENT_SHARE_CHARS,
        truncatedNotice: String = ExportLabels().truncatedNotice
    ): Pair<String, Boolean> = truncateWithNotice(
        text = markdown,
        maxChars = maxChars.coerceAtLeast(64),
        truncatedNotice = truncatedNotice
    )

    /**
     * Generates a safe ASCII filename for temporary `FileProvider` `.md` export files.
     */
    fun buildSafeExportFileName(timestamp: String): String {
        val digits = timestamp.filter { it.isDigit() }.take(14)
        val suffix = digits.ifEmpty { "export" }
        return "mobiinfer-chat-$suffix.md"
    }

    internal fun truncateWithNotice(
        text: String,
        maxChars: Int,
        truncatedNotice: String
    ): Pair<String, Boolean> {
        val limit = maxChars.coerceAtLeast(1)
        if (text.length <= limit) return text to false
        val notice = "\n\n" + truncatedNotice.trim() + "\n"
        if (notice.length >= limit) {
            return truncateSurrogateSafe(text, limit) to true
        }
        val keep = (limit - notice.length).coerceAtLeast(1)
        val prefix = truncateSurrogateSafe(text, keep).trimEnd()
        return (prefix + notice) to true
    }

    private fun truncateSurrogateSafe(text: String, maxLen: Int): String {
        if (maxLen <= 0) return ""
        if (text.length <= maxLen) return text
        var end = maxLen
        if (end > 0 && Character.isHighSurrogate(text[end - 1])) {
            end -= 1
        }
        return text.substring(0, end)
    }

    private fun formatTurn(turn: ExportTurn, labels: ExportLabels): String? {
        val body = StringBuilder()
        when (turn.role) {
            Role.USER -> {
                val safeDocName = sanitizeFileBasename(turn.documentName)
                if (safeDocName != null) {
                    val safeMeta = sanitizeSingleLine(turn.documentMeta)
                    body.append("> **").append(sanitizeHeaderLine(labels.documentAttachmentLabel))
                        .append("**: `").append(safeDocName.replace("`", "'")).append('`')
                    if (safeMeta.isNotEmpty()) {
                        body.append(" (").append(safeMeta).append(')')
                    }
                    body.append('\n')
                }
                if (turn.hasImage) {
                    val mediaLabel = if (turn.isVideo) labels.videoAttachmentLabel else labels.imageAttachmentLabel
                    body.append("> *[").append(sanitizeHeaderLine(mediaLabel)).append("]*\n")
                }
                val cleanText = turn.text.trim()
                if (cleanText.isNotEmpty()) {
                    if (body.isNotEmpty()) body.append('\n')
                    body.append(cleanText)
                }
                if (body.isEmpty()) return null
                return "## ${sanitizeHeaderLine(labels.userLabel)}\n\n${body.toString().trimEnd()}"
            }

            Role.ASSISTANT -> {
                if (turn.imagePrompt != null || turn.generatedImageError != null) {
                    val prompt = sanitizeSingleLine(turn.imagePrompt)
                    val err = sanitizeSingleLine(turn.generatedImageError)
                    body.append("> *[").append(sanitizeHeaderLine(labels.generatedImageLabel)).append("]*")
                    if (prompt.isNotEmpty()) {
                        body.append(": ").append(prompt)
                    }
                    if (err.isNotEmpty()) {
                        body.append(" (Error: ").append(err).append(')')
                    }
                    return "## ${sanitizeHeaderLine(labels.assistantLabel)}\n\n${body}"
                }

                val (thinking, answer) = splitThinkingBlock(turn.text)
                if (!thinking.isNullOrBlank()) {
                    val safeThinking = escapeDetailsTag(thinking.trim())
                    body.append("<details>\n<summary>")
                        .append(escapeHtmlInline(labels.thinkingSummaryLabel))
                        .append("</summary>\n\n")
                        .append(safeThinking)
                        .append("\n\n</details>")
                }
                val cleanAnswer = answer.trim()
                if (cleanAnswer.isNotEmpty()) {
                    if (body.isNotEmpty()) body.append("\n\n")
                    body.append(cleanAnswer)
                }
                if (body.isEmpty()) return null
                return "## ${sanitizeHeaderLine(labels.assistantLabel)}\n\n${body.toString().trimEnd()}"
            }
        }
    }

    internal fun splitThinkingBlock(text: String): Pair<String?, String> {
        val openTag = "<think>"
        val closeTag = "</think>"
        val start = text.indexOf(openTag)
        if (start < 0) return null to text
        val prefix = text.substring(0, start)
        val afterOpen = text.substring(start + openTag.length)
        val end = afterOpen.indexOf(closeTag)
        if (end < 0) {
            // Unclosed think tag in a finished message: treat content as answer text
            // (matching ChatAdapter.parseThinkingBlock).
            val combined = if (prefix.isBlank()) afterOpen.trimStart() else "$prefix\n${afterOpen.trimStart()}"
            return null to combined
        }
        val thinking = afterOpen.substring(0, end).trim()
        val suffix = afterOpen.substring(end + closeTag.length).trimStart()
        val answer = listOf(prefix.trimEnd(), suffix).filter { it.isNotEmpty() }.joinToString("\n\n")
        return thinking.ifEmpty { null } to answer
    }

    private fun deriveTitleFromTurns(turns: List<ExportTurn>): String? {
        val firstUser = turns.firstOrNull { it.role == Role.USER } ?: return null
        val candidate = sanitizeHeaderLine(firstUser.text).ifEmpty {
            sanitizeFileBasename(firstUser.documentName).orEmpty()
        }
        if (candidate.isEmpty()) return null
        return if (candidate.length > 60) candidate.substring(0, 59).trimEnd() + "…" else candidate
    }

    private fun sanitizeFileBasename(raw: String?): String? {
        if (raw.isNullOrBlank()) return null
        val stripped = raw.trim()
            .substringAfterLast('/')
            .substringAfterLast('\\')
        val clean = sanitizeHeaderLine(stripped)
        return clean.ifEmpty { null }
    }

    private fun sanitizeHeaderLine(raw: String?): String {
        if (raw.isNullOrBlank()) return ""
        return raw
            .replace('\r', ' ')
            .replace('\n', ' ')
            .replace('\t', ' ')
            .filter { it.code >= 0x20 && it.code != 0x7F }
            .replace(Regex(" {2,}"), " ")
            .trim()
    }

    private fun sanitizeSingleLine(raw: String?): String = sanitizeHeaderLine(raw)

    private fun escapeDetailsTag(text: String): String =
        text.replace(Regex("(?i)</details\\s*>"), "&lt;/details&gt;")

    private fun escapeHtmlInline(text: String): String =
        sanitizeHeaderLine(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
}
