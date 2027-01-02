package com.mobiinfer.demo

import io.noties.prism4j.GrammarLocator
import io.noties.prism4j.Prism4j
import io.noties.prism4j.Prism4j.Grammar
import io.noties.prism4j.Prism4j.Node

/** Reuses unchanged code blocks while the rest of a Markdown reply streams. */
internal class CachingPrism4j(locator: GrammarLocator) : Prism4j(locator) {
    private data class Key(val text: String, val grammar: Grammar)

    // MarkdownRenderer's grammars are fixed, and its syntax visitor only reads
    // these trees. Keep the cache per renderer, independent of themed spans.
    private val cache = LinkedHashMap<Key, List<Node>>(16, 0.75f, true)
    private var cachedChars = 0
    private var tokenizing = false

    @Synchronized
    override fun tokenize(text: String, grammar: Grammar): List<Node> {
        // Nested grammars belong to the enclosing tree, not separate blocks.
        if (tokenizing) return super.tokenize(text, grammar)
        val key = Key(text, grammar)
        cache[key]?.let { return it }
        tokenizing = true
        val nodes = try {
            super.tokenize(text, grammar)
        } finally {
            tokenizing = false
        }
        if (text.length <= 32 * 1024) {
            cache[key] = nodes
            cachedChars += text.length
            val entries = cache.entries.iterator()
            while (cache.size > 16 || cachedChars > 32 * 1024) {
                cachedChars -= entries.next().key.text.length
                entries.remove()
            }
        }
        return nodes
    }
}
