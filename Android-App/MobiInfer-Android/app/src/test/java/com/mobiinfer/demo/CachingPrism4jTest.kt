package com.mobiinfer.demo

import android.content.Context
import android.content.ContextWrapper
import android.content.res.Configuration
import android.content.res.Resources
import io.noties.markwon.syntax.SyntaxHighlightPlugin
import io.noties.prism4j.Prism4j
import java.util.IdentityHashMap
import java.util.regex.Pattern
import org.commonmark.node.AbstractVisitor
import org.commonmark.node.FencedCodeBlock
import org.commonmark.parser.Parser
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import sun.misc.Unsafe

class CachingPrism4jTest {
    @Test
    fun completedPythonBlockIsTokenizedOnceWhileExplanationStreams() {
        val prism = MarkdownSyntaxTestSupport.tokenizer()
        val python = requireNotNull(prism.grammar("python"))
        var grammarVisits = 0
        val grammar = object : Prism4j.Grammar {
            override fun name(): String = python.name()
            override fun tokens(): List<Prism4j.Token> {
                grammarVisits++
                return python.tokens()
            }
        }
        val code = "def average(values):\n    return sum(values) / len(values)\n"
        val reply = "```python\n$code```\n\n" + "The mean uses every value exactly once. ".repeat(220)
        val parser = Parser.builder().build()
        val trees = IdentityHashMap<List<Prism4j.Node>, Boolean>()
        var visits = 0
        var completedBlockParses = 0
        for (end in 1..reply.length step 4) {
            parser.parse(reply.substring(0, end)).accept(object : AbstractVisitor() {
                override fun visit(block: FencedCodeBlock) {
                    if (block.info == "python" && block.literal.isNotEmpty()) {
                        val before = grammarVisits
                        val nodes = prism.tokenize(block.literal, grammar)
                        if (block.literal == code) {
                            trees[nodes] = true
                            completedBlockParses += grammarVisits - before
                            visits++
                        }
                    }
                }
            })
        }
        assertTrue(visits > 2_000)
        assertEquals("Unchanged code must not create a tree at every rendered prefix", 1, trees.size)
        assertEquals("The completed block's grammar must only be traversed once", 1, completedBlockParses)
    }

    @Test
    fun allIntermediateTokensMatchPrismIncludingIncompleteCode() {
        val actual = MarkdownSyntaxTestSupport.tokenizer()
        val expected = Prism4j(PythonGrammarLocator())
        val actualGrammar = requireNotNull(actual.grammar("python"))
        val expectedGrammar = requireNotNull(expected.grammar("python"))
        val samples = listOf(
            "# comment\ndef f(x):\n    return x ** 2 if x >= 0 else -x\n",
            "class Sample:\n    text = \"quoted \\\" value\"\n    message = '''multi\nline'''\n",
            "values = [1, 2.5, 0xff, True, None]\nprint(f'result: {values[0]}')\n",
            "# 中文 😀\nlabel = '数学'\nprint(label)\n",
        )
        for (sample in samples) {
            for (end in 1..sample.length) {
                val text = sample.substring(0, end)
                val expectedTree = MarkdownSyntaxTestSupport.snapshot(expected.tokenize(text, expectedGrammar))
                repeat(2) {
                    assertEquals(expectedTree, MarkdownSyntaxTestSupport.snapshot(actual.tokenize(text, actualGrammar)))
                }
            }
        }
    }

    @Test
    fun sourceAndGrammarBothIdentifyACachedTree() {
        val prism = MarkdownSyntaxTestSupport.tokenizer()
        val firstGrammar = Prism4j.grammar("same-name", Prism4j.token("first", Prism4j.pattern(Pattern.compile("a"))))
        val otherGrammar = Prism4j.grammar("same-name", Prism4j.token("other", Prism4j.pattern(Pattern.compile("a"))))
        val first = prism.tokenize("a", firstGrammar)
        assertSame(first, prism.tokenize(String(charArrayOf('a')), firstGrammar))
        assertNotSame(first, prism.tokenize("a", otherGrammar))
        assertNotSame(first, prism.tokenize("b", firstGrammar))
        assertSame(first, prism.tokenize("a", firstGrammar))
        assertEquals("first", (first.single() as Prism4j.Syntax).type())
        assertEquals("other", (prism.tokenize("a", otherGrammar).single() as Prism4j.Syntax).type())
    }

    @Test
    fun cacheIsBoundedAndKeepsRecentlyUsedBlocks() {
        val prism = MarkdownSyntaxTestSupport.tokenizer()
        val grammar = requireNotNull(prism.grammar("python"))
        val oldest = prism.tokenize("# oldest", grammar)
        val active = prism.tokenize("# active", grammar)
        repeat(32) {
            prism.tokenize("# other $it", grammar)
            assertSame(active, prism.tokenize("# active", grammar))
        }
        assertNotSame(oldest, prism.tokenize("# oldest", grammar))

        val beforeLargeBlocks = prism.tokenize("# before large blocks", grammar)
        repeat(4) { prism.tokenize("# $it ${"x".repeat(9_000)}", grammar) }
        assertNotSame(beforeLargeBlocks, prism.tokenize("# before large blocks", grammar))

        val retained = prism.tokenize("# retained", grammar)
        val oversized = "# ${"x".repeat(40_000)}"
        assertNotSame(prism.tokenize(oversized, grammar), prism.tokenize(oversized, grammar))
        assertSame(retained, prism.tokenize("# retained", grammar))
    }

    @Test
    fun tokenizerFailureDoesNotLeaveItInNestedGrammarMode() {
        val prism = MarkdownSyntaxTestSupport.tokenizer()
        val grammar = requireNotNull(prism.grammar("python"))
        // Prism4j rejects empty input; Markwon normally filters it out first.
        try {
            prism.tokenize("", grammar)
        } catch (_: RuntimeException) {
        }
        val first = prism.tokenize("value = 42", grammar)
        assertSame(first, prism.tokenize("value = 42", grammar))
    }
}

/** Exercise the real default factory without invoking Android drawing APIs. */
internal object MarkdownSyntaxTestSupport {
    private class TestContext : ContextWrapper(null) {
        lateinit var suppliedResources: Resources
        override fun getResources(): Resources = suppliedResources
    }

    @Suppress("DEPRECATION")
    private class TestResources : Resources(null, null, null) {
        lateinit var suppliedConfiguration: Configuration
        override fun getConfiguration(): Configuration = suppliedConfiguration
    }

    fun tokenizer(rendererClass: Class<*> = MarkdownRenderer::class.java): Prism4j {
        val unsafe = Unsafe::class.java.getDeclaredField("theUnsafe").apply { isAccessible = true }.get(null) as Unsafe
        val configuration = unsafe.allocateInstance(Configuration::class.java) as Configuration
        configuration.uiMode = Configuration.UI_MODE_NIGHT_NO
        val resources = (unsafe.allocateInstance(TestResources::class.java) as TestResources).apply {
            suppliedConfiguration = configuration
        }
        val context = (unsafe.allocateInstance(TestContext::class.java) as TestContext).apply {
            suppliedResources = resources
        }
        val plugin = rendererClass.getDeclaredMethod("syntaxPlugin", Context::class.java)
            .apply { isAccessible = true }.invoke(null, context)
        return SyntaxHighlightPlugin::class.java.getDeclaredField("prism4j")
            .apply { isAccessible = true }.get(plugin) as Prism4j
    }

    data class Token(
        val text: String,
        val length: Int,
        val type: String? = null,
        val alias: String? = null,
        val greedy: Boolean = false,
        val tokenized: Boolean = false,
        val children: List<Token> = emptyList(),
    )

    fun snapshot(nodes: List<Prism4j.Node>): List<Token> = nodes.map { node ->
        if (node is Prism4j.Text) Token(node.literal(), node.textLength()) else {
            val syntax = node as Prism4j.Syntax
            Token(syntax.matchedString(), syntax.textLength(), syntax.type(), syntax.alias(),
                syntax.greedy(), syntax.tokenized(), snapshot(syntax.children()))
        }
    }
}
