package com.mobiinfer.demo

/**
 * Pure-Kotlin helper that computes a safe 1-tap context-window expansion target
 * when an imported document (PDF / DOCX / TXT / MD / code) is truncated by the
 * currently configured context window.
 *
 * Explicitly caps automatic 1-tap expansion at [MAX_AUTO_FIT_CONTEXT_TOKENS]
 * (`128K`) so importing a very large document never auto-jumps into experimental
 * `256K`–`1M` streaming-KV presets.
 */
object DocumentContextFit {

    /** Maximum context window offered by 1-tap document auto-fit (128K). */
    const val MAX_AUTO_FIT_CONTEXT_TOKENS: Int = 131_072

    data class ContextFitSuggestion(
        val targetContextTokens: Int,
        val targetLabel: String,
        val fitsFully: Boolean
    )

    /**
     * Returns a [ContextFitSuggestion] when [doc] was truncated and a larger safe
     * preset (`<= min(maxModelContextSize, maxAutoFitContext)`) is available above
     * [currentContextSize], or `null` when no safe upgrade is needed or possible.
     */
    fun suggestContextFit(
        doc: DocumentTextExtractor.ExtractedDocument,
        currentContextSize: Int,
        maxModelContextSize: Int,
        maxAutoFitContext: Int = MAX_AUTO_FIT_CONTEXT_TOKENS
    ): ContextFitSuggestion? {
        if (!doc.wasTruncated) return null
        return suggestContextFitForTokens(
            estimatedDocTokens = doc.estimatedOriginalTokens,
            currentContextSize = currentContextSize,
            maxModelContextSize = maxModelContextSize,
            maxAutoFitContext = maxAutoFitContext
        )
    }

    /**
     * Pure token-threshold variant of [suggestContextFit].
     */
    fun suggestContextFitForTokens(
        estimatedDocTokens: Int,
        currentContextSize: Int,
        maxModelContextSize: Int,
        maxAutoFitContext: Int = MAX_AUTO_FIT_CONTEXT_TOKENS
    ): ContextFitSuggestion? {
        if (estimatedDocTokens <= 0 || currentContextSize <= 0) return null
        val safeCap = minOf(maxModelContextSize, maxAutoFitContext)
        if (safeCap <= currentContextSize) return null
        if (DocumentTextExtractor.documentTokenBudget(currentContextSize) >= estimatedDocTokens) {
            return null
        }
        val target = DocumentTextExtractor.recommendContextSize(
            estimatedDocTokens = estimatedDocTokens,
            currentContextSize = currentContextSize,
            maxModelContextSize = safeCap
        ) ?: return null
        if (target <= currentContextSize || target > safeCap) return null
        val fitsFully = DocumentTextExtractor.documentTokenBudget(target) >= estimatedDocTokens
        return ContextFitSuggestion(
            targetContextTokens = target,
            targetLabel = DocumentTextExtractor.formatContextPreset(target),
            fitsFully = fitsFully
        )
    }
}
