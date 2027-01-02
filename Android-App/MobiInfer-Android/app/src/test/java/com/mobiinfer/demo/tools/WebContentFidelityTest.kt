package com.mobiinfer.demo.tools

import org.junit.Assert.assertTrue
import org.junit.Test

class WebContentFidelityTest {

    @Test
    fun preBlockKeepsLineBreaksAndIndentation() {
        val html = """
            <html><body><article>
            <h1>Install</h1>
            <p>Run the following steps in order to build the project from source on Linux.</p>
            <pre><code>git clone https://example.com/repo.git
            cd repo
            if [ -f x ]; then
                make -j8
            fi</code></pre>
            <p>That is all you need to do; the binary is written to the build directory.</p>
            </article></body></html>
        """.trimIndent()
        val text = HtmlReadabilityExtractor.extract(html).text
        assertTrue(text, text.contains("git clone https://example.com/repo.git\ncd repo\n"))
        assertTrue(text, text.contains("then\n    make -j8\nfi"))
        // Whitespace outside <pre> is still collapsed.
        assertTrue(text, text.contains("Run the following steps in order"))
    }
}
