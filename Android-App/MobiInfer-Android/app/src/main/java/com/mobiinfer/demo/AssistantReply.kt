package com.mobiinfer.demo

/** Display and export view of the model's optional thinking block. */
internal data class AssistantReply(
    val thinking: String?,
    val answer: String,
    val isThinking: Boolean = false,
) {
    companion object {
        private const val OPEN = "<think>"
        private const val CLOSE = "</think>"

        fun parse(text: String, isGenerating: Boolean = false): AssistantReply {
            if ('<' !in text) return AssistantReply(null, text)
            val start = text.indexOf(OPEN)
            if (start < 0) {
                return withoutOpeningTag(text, isGenerating)
            }
            if (text.hasCodeBefore(start)) return AssistantReply(null, text)

            val prefix = text.substring(0, start).trimEnd()
            val body = text.substring(start + OPEN.length)
            val end = body.indexOf(CLOSE)
            if (end < 0) {
                val reasoning = body.withoutPartialTag(CLOSE).trim()
                return AssistantReply(reasoning.takeIf { it.isNotEmpty() || isGenerating }, prefix, isGenerating)
            }

            val reasoning = body.substring(0, end).trim().ifEmpty { null }
            val suffix = body.substring(end + CLOSE.length).trimStart('\r', '\n')
            val answer = if (prefix.isEmpty() || suffix.isEmpty()) prefix + suffix else "$prefix\n\n$suffix"
            return AssistantReply(reasoning, answer)
        }

        // Some Qwen templates supply the opening tag in the prompt. Only accept an
        // isolated closing line so a literal tag in prose or code stays visible.
        private fun withoutOpeningTag(text: String, isGenerating: Boolean): AssistantReply {
            val end = text.indexOf(CLOSE)
            if (end < 0) {
                if (!isGenerating) return AssistantReply(null, text)
                val partial = text.lastIndexOf("</")
                if (partial >= 0 && text.length - partial < CLOSE.length &&
                    text.startsLine(partial) && CLOSE.startsWith(text.substring(partial)) &&
                    !text.hasCodeBefore(partial)
                ) {
                    return AssistantReply(null, text.substring(0, partial).trimEnd('\r', '\n'))
                }
                return AssistantReply(null, text.withoutPartialTag(OPEN))
            }
            val after = end + CLOSE.length
            if (!text.startsLine(end) || (after < text.length && text[after] != '\n' && text[after] != '\r') ||
                text.hasCodeBefore(end)
            ) {
                return AssistantReply(null, text)
            }

            val prefix = text.substring(0, end).trimEnd('\r', '\n')
            val answer = text.substring(after).trimStart('\r', '\n')
            if (answer.isBlank()) return AssistantReply(null, prefix)
            val reasoning = prefix.trim().takeIf { it.isNotEmpty() && it != answer.trim() }
            return AssistantReply(reasoning, answer)
        }

        private fun String.startsLine(index: Int) = index == 0 || this[index - 1] == '\n'

        private fun String.hasCodeBefore(index: Int): Boolean {
            if (lastIndexOf('`', index) >= 0 || lastIndexOf("~~~", index) >= 0) return true
            // Markdown also allows indented code, without a fence or backticks.
            // Count columns so tabs and mixed space/tab indentation work too.
            var indent = 0
            for (i in lastIndexOf('\n', index - 1) + 1 until index) {
                indent = when (this[i]) {
                    ' ' -> indent + 1
                    '\t' -> (indent / 4 + 1) * 4
                    else -> break
                }
            }
            return indent >= 4
        }

        private fun String.withoutPartialTag(tag: String): String {
            val index = lastIndexOf('<')
            return if (index >= 0 && length - index < tag.length && tag.startsWith(substring(index)) &&
                (tag != OPEN || !hasCodeBefore(index))
            ) {
                substring(0, index)
            } else this
        }
    }
}
