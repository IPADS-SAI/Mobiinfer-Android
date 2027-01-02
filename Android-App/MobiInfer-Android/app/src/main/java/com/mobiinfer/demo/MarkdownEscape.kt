package com.mobiinfer.demo

import org.commonmark.node.AbstractVisitor
import org.commonmark.node.Code
import org.commonmark.node.FencedCodeBlock
import org.commonmark.node.IndentedCodeBlock
import org.commonmark.parser.Parser

// Display-only normalization for assistant text that contains literal `\n`
// (two-character escape sequence, not real newlines).
//
// Background: MiniCPM-V 4.6 occasionally emits Markdown-shaped output where
// paragraph / heading / list separators are written as the *literal* two
// characters `\` + `n` instead of actual U+000A. With the literal form the
// Markdown renderer treats everything as one line and Markdown structure
// collapses into a wall of text. Based on v46/app.py `normalize_response_text`.
//
// Trigger heuristic (shared with v46/app.py):
//   * `\n\n` (paragraph break), OR
//   * `\n` followed by optional whitespace and a Markdown block opener:
//       `#..######` + space     (ATX heading)
//       `-` / `*` / `+` + space  (unordered bullet)
//       digits + `.`/`)` + space (ordered bullet)
//       `>`                      (blockquote)
// When neither pattern is present we leave the text untouched.
// This repair is deliberately conservative: if CommonMark recognizes code in
// the response, keep the source verbatim. Literal escapes in code are meaningful
// (for example, Python's text.split("\n\n")), including in copied code/replies.
//
// Scope: this is invoked for display and reply-file text. The raw
// assistant text in `ChatMessage.AiMessage.text` and the `StringBuilder`
// passed back to `LlamaEngine`/native side stays unchanged - keeping
// multi-turn faithfulness as required by the on-device demo's principle of
// "don't rewrite what gets fed back to the conversation context".
object MarkdownEscape {

    private val ESCAPED_MARKDOWN_BREAK = Regex("""\\n\s*(#{1,6}\s|[-*+]\s|\d+[.)]\s|>)""")
    private val codeParser by lazy { Parser.builder().build() }

    fun normalizeResponseText(text: String): String {
        if (!text.contains("\\n")) return text
        val hasBreak = text.contains("\\n\\n") || ESCAPED_MARKDOWN_BREAK.containsMatchIn(text)
        if (!hasBreak) return text
        if (containsCode(text)) return text
        return text
            .replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\r", "\n")
    }

    private fun containsCode(text: String): Boolean {
        var found = false
        codeParser.parse(text).accept(object : AbstractVisitor() {
            override fun visit(code: Code) { found = true }
            override fun visit(code: FencedCodeBlock) { found = true }
            override fun visit(code: IndentedCodeBlock) { found = true }
        })
        return found
    }
}
