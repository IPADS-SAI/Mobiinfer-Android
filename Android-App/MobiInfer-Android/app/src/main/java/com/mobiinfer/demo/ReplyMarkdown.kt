package com.mobiinfer.demo

import com.mobiinfer.demo.diagnostics.ExecutionPath
import com.mobiinfer.demo.diagnostics.ServerRequestDiagnostics

/**
 * One signal per collected reply, including each tool follow-up. The legacy
 * JNI done flag also covers token limits and decode errors. A bare SSE EOF
 * likewise cannot establish success, so both leave this signal unset.
 */
internal class ReplyCompletion {
    @Volatile var confirmed = false
        private set

    fun record(
        event: LocalServerChatClient.StreamEvent.Completed?,
        formatter: ServerFirstChatBridge.StreamChunkFormatter,
    ) {
        confirmed = event?.finishReason == "stop" && event.toolCalls.isEmpty() && !formatter.hasReasoningAfterContent
    }

    fun recordNative(path: ExecutionPath, diagnostics: ServerRequestDiagnostics?, truncated: Boolean) {
        confirmed = path == ExecutionPath.DENSE_JNI && diagnostics?.denseEog == true &&
            !truncated && diagnostics.kvOverflow != "context_limit_truncated"
    }
}

/** A missing completion flag is deliberately different from a completed answer. */
internal fun ChatMessage.AiMessage.hasCompletedReply(): Boolean =
    replyComplete && !isGenerating && !isLoadingPlaceholder && !waitingForImage && status.isNullOrBlank() &&
        text.isNotBlank()

/** Menu actions belong to one binding and one conversation load, even when ids are reused. */
internal class ReplyFileTarget(
    val row: ChatMessage.AiMessage,
    private val conversation: String?,
    private val loadToken: Long,
    private val markdown: String,
) {
    fun snapshot(current: String?, token: Long, messages: List<ChatMessage>): String? {
        if (token != loadToken || current != conversation || messages.none { it === row }) return null
        return markdown
    }
}

/** Only export the visible answer. Never infer completion from metrics or a hidden spinner. */
internal object ReplyMarkdown {
    private val control = Regex(
        """(?i)</?(?:think|tool_(?:call|response|result)|function|param|untrusted_data)(?=[\s/>]|$)|<\|tool_call_|"tool_calls"\s*:""",
    )

    fun extract(row: ChatMessage.AiMessage, normalizedAnswer: String? = null): String? {
        if (!row.hasCompletedReply()) return null
        val answer = normalizedAnswer ?: MarkdownEscape.normalizeResponseText(AssistantReply.parse(row.text).answer)
        return answer.takeIf { it.isNotBlank() && safeToExport(row.text, it) }
    }

    private fun safeToExport(raw: String, answer: String): Boolean {
        // The display parser can fall back to a prefix for an unfinished thought,
        // or for a template-supplied opener followed only by a closing tag.
        if (raw != answer) {
            val open = raw.indexOf("<think>")
            val close = raw.indexOf("</think>")
            // The display parser takes the first close. Nested reasoning could
            // otherwise leave private continuation text in the apparent answer.
            if (open >= 0 && close > open && raw.indexOf("<think>", open + "<think>".length) in 0 until close) {
                return false
            }
            if (open >= 0 && close < open &&
                MarkdownEscape.normalizeResponseText(raw.substringBefore("<think>")).trimEnd() == answer.trimEnd()
            ) return false
            if (open < 0 && close >= 0 && raw.substring(close + "</think>".length).isBlank()) return false
        }
        if (!answer.contains('<') && !answer.contains('"')) return true
        // Preserve examples in fenced code and matching inline backtick spans.
        // Unrecognized or repeated control markup in the answer is not safe to share.
        var sawName = false
        var sawArguments = false
        fun hasControl(text: String): Boolean {
            sawName = sawName || "\"name\"" in text
            sawArguments = sawArguments || "\"arguments\"" in text
            return control.containsMatchIn(text) || (sawName && sawArguments)
        }
        var fence: MarkdownCodeBlockExtractor.FenceOpener? = null
        for (line in answer.lineSequence()) {
            val active = fence
            if (active != null) {
                if (MarkdownCodeBlockExtractor.isClosingFence(line, active.char, active.length)) fence = null
                continue
            }
            fence = MarkdownCodeBlockExtractor.parseOpeningFence(line)
            if (fence != null) continue
            if (hasControlOutsideCode(line, ::hasControl)) return false
        }
        // Only balanced fences can establish that control tags were examples.
        return fence == null
    }

    private inline fun hasControlOutsideCode(line: String, hasControl: (String) -> Boolean): Boolean {
        if (!line.contains('<') && !line.contains('"')) return false
        if ('`' !in line) return hasControl(line)
        var start = 0
        var opening = 0
        var offset = 0
        while (offset < line.length) {
            val tick = line.indexOf('`', offset)
            if (tick == -1) break
            offset = tick + 1
            while (offset < line.length && line[offset] == '`') offset++
            val length = offset - tick
            if (opening == 0) {
                if (hasControl(line.substring(start, tick))) return true
                opening = length
                start = offset
            } else if (opening == length) {
                opening = 0
                start = offset
            }
        }
        // An unmatched delimiter cannot hide a wire tag.
        return hasControl(line.substring(start))
    }
}
