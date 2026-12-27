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

        val widthHintPx = renderMaxWidthPx.get() ?: 0
        builder.removeFromEnd(start)

        emitReplacedTokens(
            text = text,
            extracted = extracted,
            appendPlain = { s, from, to -> builder.append(s, from, to) },
            appendMath = { segment, isEndOfText ->
                val spanStart = builder.length
                // Keep original delimited LaTeX as single-line backing text (strictly no \n/\r:
                // Android StaticLayout splits paragraphs at every \n and would draw a ReplacementSpan
                // once per embedded newline).
                builder.append(sanitizeBackingText(segment.rawSource))
                val spanEnd = builder.length
                val ast = LatexMathParser.parse(segment.latex)
                val span = LatexMathSpan(
                    latex = segment.latex,
                    node = ast,
                    isDisplay = segment.isDisplay,
                )
                if (widthHintPx > 0) {
                    val effectiveMax = if (segment.inTable) {
                        (widthHintPx * TABLE_CELL_WIDTH_RATIO).toInt().coerceAtLeast(MIN_TABLE_MATH_WIDTH_PX)
                    } else {
                        widthHintPx
                    }
                    span.setMaxWidthPx(effectiveMax)
                }
                builder.setSpan(span, spanStart, spanEnd, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
                val isSoleParagraphLine = segment.standaloneParagraph &&
                    isEndOfText &&
                    (spanStart == 0 || builder[spanStart - 1] == '\n')
                if (isSoleParagraphLine) {
                    builder.setSpan(
                        AlignmentSpan.Standard(Layout.Alignment.ALIGN_CENTER),
                        spanStart,
                        spanEnd,
                        Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                    )
                }
            },
        )
    }

    companion object {
        private const val TABLE_CELL_WIDTH_RATIO = 0.55f
        private const val MIN_TABLE_MATH_WIDTH_PX = 96
        private val NEWLINE_RUN_REGEX = Regex("[\\r\\n]+")
        private val renderMaxWidthPx = ThreadLocal<Int?>()

        @JvmStatic
        fun create(): MarkdownMathPlugin = MarkdownMathPlugin()

        /**
         * Collapses embedded line breaks into single spaces so [LatexMathSpan]
         * backing ranges never cross Android `StaticLayout` paragraph boundaries.
         */
        internal fun sanitizeBackingText(rawSource: String): String =
            NEWLINE_RUN_REGEX.replace(rawSource, " ")

        /**
         * Scopes a max-width hint (in pixels) for the duration of a single
         * `markwon.toMarkdown()` call so both top-level equations and table-cell
         * equations are bounded even on initial ViewHolder bind (`textView.width == 0`).
         */
        internal fun <T> withRenderMaxWidth(maxWidthPx: Int, block: () -> T): T {
            val prev = renderMaxWidthPx.get()
            if (maxWidthPx > 0) {
                renderMaxWidthPx.set(maxWidthPx)
            } else {
                renderMaxWidthPx.remove()
            }
            return try {
                block()
            } finally {
                if (prev != null) {
                    renderMaxWidthPx.set(prev)
                } else {
                    renderMaxWidthPx.remove()
                }
            }
        }

        internal fun emitReplacedTokens(
            text: String,
            extracted: MarkdownMathExtractor.ExtractedMarkdown,
            appendPlain: (String, Int, Int) -> Unit,
            appendMath: (MarkdownMathExtractor.MathSegment, Boolean) -> Unit,
        ) {
            val prefix = extracted.tokenPrefix
            var cursor = 0
            val n = text.length
            while (cursor < n) {
                val matchStart = text.indexOf(prefix, cursor)
                if (matchStart < 0) {
                    appendPlain(text, cursor, n)
                    break
                }
                if (matchStart > cursor) {
                    appendPlain(text, cursor, matchStart)
                }
                val idStart = matchStart + prefix.length
                val tokenEnd = text.indexOf('\uE001', idStart)
                if (tokenEnd < 0) {
                    appendPlain(text, matchStart, n)
                    break
                }
                val id = text.substring(idStart, tokenEnd).toIntOrNull()
                val segment = if (id != null && id in extracted.segments.indices) {
                    extracted.segments[id]
                } else {
                    null
                }
                if (segment != null) {
                    appendMath(segment, tokenEnd + 1 == n)
                } else {
                    appendPlain(text, matchStart, tokenEnd + 1)
                }
                cursor = tokenEnd + 1
            }
        }
    }
}
