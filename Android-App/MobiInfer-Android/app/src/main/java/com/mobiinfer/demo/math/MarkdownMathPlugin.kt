package com.mobiinfer.demo.math

import android.text.Layout
import android.text.Spanned
import android.text.style.AlignmentSpan
import io.noties.markwon.AbstractMarkwonPlugin
import io.noties.markwon.MarkwonPlugin
import io.noties.markwon.MarkwonVisitor
import io.noties.markwon.core.CorePlugin
import org.commonmark.node.Node

/**
 * Zero-dependency Markwon plugin that renders inline and display LaTeX math
 * (`$...$`, `$$...$$`, `\(...\)`, `\[...\]`) into 2D Canvas [LatexMathSpan]s.
 *
 * Pipeline:
 * 1. [processMarkdown] extracts LaTeX segments outside code blocks/inline code
 *    into collision-free PUA placeholders before CommonMark parses emphasis/escapes.
 * 2. [CorePlugin.OnTextAddedListener] intercepts placeholders across paragraphs,
 *    headings, lists, blockquotes, AND table cells, restoring the original raw LaTeX
 *    as selectable backing text and attaching [LatexMathSpan] (plus centered
 *    [AlignmentSpan.Standard] for standalone display equations).
 * 3. [afterRender] clears the per-thread extraction table so zero state leaks.
 */
class MarkdownMathPlugin private constructor() : AbstractMarkwonPlugin() {

    private val currentExtraction = ThreadLocal<MarkdownMathExtractor.ExtractedMarkdown?>()

    override fun configure(registry: MarkwonPlugin.Registry) {
        registry.require(CorePlugin::class.java) { corePlugin ->
            corePlugin.addOnTextAddedListener { visitor, text, start ->
                replaceMathTokens(visitor, text, start)
            }
        }
    }

    override fun processMarkdown(markdown: String): String {
        val extracted = MarkdownMathExtractor.extract(markdown)
        if (extracted.hasMath) {
            currentExtraction.set(extracted)
        } else {
            currentExtraction.remove()
        }
        return extracted.markdown
    }

    override fun afterRender(node: Node, visitor: MarkwonVisitor) {
        currentExtraction.remove()
    }

    private fun replaceMathTokens(visitor: MarkwonVisitor, text: String, start: Int) {
        val extracted = currentExtraction.get() ?: return
        val prefix = extracted.tokenPrefix
        if (prefix.isEmpty() || !text.contains(prefix)) return

        val builder = visitor.builder()
        // CorePlugin has just appended `text` starting at `start`; verify end alignment
        // before slicing so unexpected listener orderings can never corrupt indices.
        if (builder.length != start + text.length) return

        builder.removeFromEnd(start)

        var cursor = 0
        val n = text.length
        while (cursor < n) {
            val matchStart = text.indexOf(prefix, cursor)
            if (matchStart < 0) {
                builder.append(text, cursor, n)
                break
            }
            if (matchStart > cursor) {
                builder.append(text, cursor, matchStart)
            }
            val idStart = matchStart + prefix.length
            val tokenEnd = text.indexOf('\uE001', idStart)
            if (tokenEnd < 0) {
                builder.append(text, matchStart, n)
                break
            }
            val id = text.substring(idStart, tokenEnd).toIntOrNull()
            val segment = if (id != null && id in extracted.segments.indices) {
                extracted.segments[id]
            } else {
                null
            }
            if (segment != null) {
                val spanStart = builder.length
                // Keep original delimited LaTeX as the backing text so manual
                // selection/copy and TalkBack read the real formula instead of PUA sentinels.
                builder.append(segment.rawSource)
                val spanEnd = builder.length
                val ast = LatexMathParser.parse(segment.latex)
                val span = LatexMathSpan(
                    latex = segment.latex,
                    node = ast,
                    isDisplay = segment.isDisplay,
                )
                builder.setSpan(span, spanStart, spanEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                val isSoleParagraphLine = segment.standaloneParagraph &&
                    tokenEnd + 1 == n &&
                    (spanStart == 0 || builder[spanStart - 1] == '\n')
                if (isSoleParagraphLine) {
                    builder.setSpan(
                        AlignmentSpan.Standard(Layout.Alignment.ALIGN_CENTER),
                        spanStart,
                        spanEnd,
                        Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                    )
                }
            } else {
                builder.append(text, matchStart, tokenEnd + 1)
            }
            cursor = tokenEnd + 1
        }
    }

    companion object {
        @JvmStatic
        fun create(): MarkdownMathPlugin = MarkdownMathPlugin()
    }
}
