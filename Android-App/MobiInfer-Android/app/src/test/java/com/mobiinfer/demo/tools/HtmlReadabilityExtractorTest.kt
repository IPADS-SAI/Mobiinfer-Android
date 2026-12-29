package com.mobiinfer.demo.tools

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class HtmlReadabilityExtractorTest {

    @Test
    fun extract_capturesDocumentTitleAndIgnoresSvgAndScriptTitles() {
        val html = """
            <!DOCTYPE html>
            <html>
            <head>
              <script>var t = "<title>Wrong Script Title</title>";</script>
              <title>  MobiInfer &amp; On-Device   AI  </title>
            </head>
            <body>
              <svg><title>Icon Tooltip</title><path d="M0 0"/></svg>
              <h1>Welcome</h1>
              <p>Fast local inference.</p>
            </body>
            </html>
        """.trimIndent()

        val result = HtmlReadabilityExtractor.extract(html)
        assertEquals("MobiInfer & On-Device AI", result.title)
        assertEquals("Welcome\n\nFast local inference.", result.text)
        assertFalse(result.wasTruncated)
        assertEquals("MobiInfer & On-Device AI\n\nWelcome\n\nFast local inference.", result.toReadableText())
    }

    @Test
    fun extract_stripsScriptStyleNoscriptSvgIframeAndComments() {
        val html = """
            <html><body>
              <!-- secret comment with <p>ignored</p> -->
              <style>.hidden { display: none; }</style>
              <script type="text/javascript">
                if (a < b && c > d) { alert("xss"); }
              </script>
              <noscript>Enable JavaScript to view this page.</noscript>
              <svg viewBox="0 0 10 10"><svg><text>nested svg</text></svg>outer svg</svg>
              <iframe src="https://ads.example/">fallback iframe text</iframe>
              <p>Visible paragraph.</p>
            </body></html>
        """.trimIndent()

        val result = HtmlReadabilityExtractor.extract(html)
        assertNull(result.title)
        assertEquals("Visible paragraph.", result.text)
        assertFalse(result.wasTruncated)
    }

    @Test
    fun extract_convertsBlockTagsToCleanNewlinesAndCollapsesWhitespace() {
        val html = """
            <div>
              <h2>  Section   One </h2>
              <p>First   paragraph<br/>with   a   line   break.</p>
              <ul>
                <li>Alpha</li>
                <li>Beta</li>
              </ul>
              <table>
                <tr><th>Col1</th><th>Col2</th></tr>
                <tr><td>Val1</td><td>Val2</td></tr>
              </table>
            </div>
        """.trimIndent()

        val result = HtmlReadabilityExtractor.extract(html)
        assertEquals(
            "Section One\n\nFirst paragraph\nwith a line break.\n\nAlpha\n\nBeta\n\nCol1 Col2\n\nVal1 Val2",
            result.text,
        )
    }

    @Test
    fun extract_decodesNamedDecimalAndHexEntitiesWithUnicodeScalarChecks() {
        val html = """
            <p>
              &amp; &lt;tag&gt; &quot;quoted&quot; &#39;single&#39; &apos;apos&apos;
              a&nbsp;&nbsp;b &#65; &#x42; &#128512; &#x1F600; &mdash; &hellip;
            </p>
            <p>
              Null:&#0;End
              Bidi:&#x202E;Hidden
              Surrogate:&#xD800;
              Overflow:&#99999999;
              Literal: AT&T &foo; &unknownEntity;
            </p>
        """.trimIndent()

        val result = HtmlReadabilityExtractor.extract(html)
        val lines = result.text.split("\n\n")
        assertEquals(2, lines.size)
        assertEquals(
            "& <tag> \"quoted\" 'single' 'apos' a b A B \uD83D\uDE00 \uD83D\uDE00 \u2014 \u2026",
            lines[0],
        )
        assertEquals(
            "Null:End Bidi:Hidden Surrogate:\uFFFD Overflow:\uFFFD Literal: AT&T &foo; &unknownEntity;",
            lines[1],
        )
    }

    @Test
    fun extract_handlesMalformedHtmlUnclosedTagsAndQuotedAngleBrackets() {
        // Quoted '>' inside attribute must not terminate tag prematurely
        val quotedAttr = """<div data-cond="a > b">Kept text</div>"""
        assertEquals("Kept text", HtmlReadabilityExtractor.extract(quotedAttr).text)

        // Literal '<' and '>' in plain text preserved
        val math = "<p>Check: 1 < 2 and 3 > 2</p>"
        assertEquals("Check: 1 < 2 and 3 > 2", HtmlReadabilityExtractor.extract(math).text)

        // Unclosed <script> never leaks JS body
        val unclosedScript = "<p>Before</p><script>const secret = 1;"
        assertEquals("Before", HtmlReadabilityExtractor.extract(unclosedScript).text)

        // Unclosed comment never leaks comment text
        val unclosedComment = "<p>Before</p><!-- hidden forever"
        assertEquals("Before", HtmlReadabilityExtractor.extract(unclosedComment).text)

        // Unclosed tag at EOF does not crash
        val unclosedTag = "<p>Before</p><div attr=\"unterminated"
        assertEquals("Before", HtmlReadabilityExtractor.extract(unclosedTag).text)

        // Unclosed <title> transitions cleanly at <body>
        val unclosedTitle = "<head><title>Broken Title<body><p>Body text</p></body>"
        val res = HtmlReadabilityExtractor.extract(unclosedTitle)
        assertEquals("Broken Title", res.title)
        assertEquals("Body text", res.text)
    }

    @Test
    fun extract_enforcesInputAndOutputCapsSafely() {
        val html = "<p>" + "x".repeat(500) + "</p>"

        val outCapped = HtmlReadabilityExtractor.extract(html, maxOutputChars = 40)
        assertTrue(outCapped.wasTruncated)
        assertEquals(40, outCapped.text.length)

        val inCapped = HtmlReadabilityExtractor.extract(html, maxInputChars = 20, maxOutputChars = 1000)
        assertTrue(inCapped.wasTruncated)
        assertEquals(17, inCapped.text.length) // "<p>" (3 chars) + 17 'x'

        // Surrogate pair right at maxOutputChars boundary must not leave lone high surrogate
        val emojiHtml = "<p>ab\uD83D\uDE00cd</p>"
        val emojiCapped = HtmlReadabilityExtractor.extract(emojiHtml, maxOutputChars = 3)
        assertTrue(emojiCapped.wasTruncated)
        assertEquals("ab", emojiCapped.text)
        assertFalse(Character.isHighSurrogate(emojiCapped.text.last()))

        // Empty input & zero output cap
        val empty = HtmlReadabilityExtractor.extract("")
        assertNull(empty.title)
        assertEquals("", empty.text)
        assertFalse(empty.wasTruncated)

        val zeroCap = HtmlReadabilityExtractor.extract("<p>Hello</p>", maxOutputChars = 0)
        assertTrue(zeroCap.wasTruncated)
        assertEquals("", zeroCap.text)

        // Title surrogate-pair safety at MAX_TITLE_CHARS (512) boundary
        val titleEmojiAtCap = "<head><title>" + "a".repeat(511) + "\uD83D\uDE00tail</title></head><p>ok</p>"
        val titleCapRes = HtmlReadabilityExtractor.extract(titleEmojiAtCap)
        assertEquals("a".repeat(511), titleCapRes.title)
        assertFalse(Character.isSurrogate(titleCapRes.title!!.last()))

        // Title containing only a lone high surrogate normalizes to null
        val loneHighTitle = HtmlReadabilityExtractor.extract("<head><title>\uD83D</title></head><p>ok</p>")
        assertNull(loneHighTitle.title)
    }

    @Test
    fun extract_remainsLinearTimeOnAdversarialInputs() {
        val manyLt = "<".repeat(100_000)
        val resLt = HtmlReadabilityExtractor.extract(manyLt, maxOutputChars = 50)
        assertTrue(resLt.wasTruncated)
        assertEquals(50, resLt.text.length)

        val manyUnclosedAttrs = "<div a=\"".repeat(25_000) + ">after"
        val resAttr = HtmlReadabilityExtractor.extract(manyUnclosedAttrs)
        assertFalse(resAttr.wasTruncated)

        val deepNested = "<div>".repeat(5_000) + "leaf" + "</div>".repeat(5_000)
        val resDeep = HtmlReadabilityExtractor.extract(deepNested)
        assertEquals("leaf", resDeep.text)
    }

    @Test
    fun extract_skipsTemplateAndNonMainBoilerplateAndPrefersMeaningfulArticleOrMainWithFallback() {
        val articleBody = "On-device Mixture-of-Experts inference achieves high decode throughput by combining " +
            "Hexagon HTP quantization kernels with asynchronous UFS expert prefetching, lossless LRFU caching, " +
            "and speculative verification across mobile SoC tiers."
        assertTrue(articleBody.length >= HtmlReadabilityExtractor.MIN_PRIMARY_CONTENT_CHARS)

        // 1) Meaningful <article> (>= 200 chars) preferred over header/banner clutter, while skipping
        //    <template> and non-main <nav>/<footer>/<aside>, and preserving in-article <aside> callout.
        val fullPageWithArticle = """
            <html>
              <head><title>MoE Architecture</title></head>
              <body>
                <template><p>Hidden client template</p><script>var t = "</template>";</script></template>
                <nav><a href="/">Home</a> | <a href="/pricing">Pricing</a></nav>
                <header><div class="promo">Subscribe to our newsletter banner clutter!</div></header>
                <aside class="sidebar">Related promo links sidebar</aside>
                <main>
                  <div class="breadcrumbs">Docs &gt; Runtime &gt; Architecture</div>
                  <article>
                    <h1>MoE Runtime</h1>
                    <p>$articleBody</p>
                    <aside class="callout">Important note inside article preserved.</aside>
                  </article>
                </main>
                <footer>Copyright 2026 All Rights Reserved</footer>
              </body>
            </html>
        """.trimIndent()

        val articleRes = HtmlReadabilityExtractor.extract(fullPageWithArticle)
        assertEquals("MoE Architecture", articleRes.title)
        assertTrue(articleRes.text.contains("MoE Runtime"))
        assertTrue(articleRes.text.contains(articleBody))
        assertTrue(articleRes.text.contains("Important note inside article preserved."))
        assertFalse(articleRes.text.contains("Hidden client template"))
        assertFalse(articleRes.text.contains("Pricing"))
        assertFalse(articleRes.text.contains("newsletter banner clutter"))
        assertFalse(articleRes.text.contains("Related promo links sidebar"))
        assertFalse(articleRes.text.contains("Breadcrumbs", ignoreCase = true))
        assertFalse(articleRes.text.contains("All Rights Reserved"))

        // 2) Meaningful <main> (>= 200 chars) without <article> is preferred over header clutter.
        val fullPageWithMain = """
            <html><body>
              <div class="cookie-banner">We use cookies on this website for analytics.</div>
              <nav>Top navigation menu</nav>
              <main><p>$articleBody</p></main>
              <footer>Site footer links</footer>
            </body></html>
        """.trimIndent()
        val mainRes = HtmlReadabilityExtractor.extract(fullPageWithMain)
        assertEquals(articleBody, mainRes.text)
        assertFalse(mainRes.text.contains("cookies"))

        // 3) Tiny <main> (< 200 chars) falls back cleanly to full-page extraction while still
        //    skipping <template> and non-main <nav>/<footer>/<aside>.
        val tinyMainFallback = """
            <html><body>
              <nav>Skip top nav</nav>
              <template>Skip template text</template>
              <div class="hero">Real body content lives outside the tiny main placeholder.</div>
              <main>Stub</main>
              <aside>Skip outer sidebar</aside>
              <footer>Skip bottom footer</footer>
            </body></html>
        """.trimIndent()
        val fallbackRes = HtmlReadabilityExtractor.extract(tinyMainFallback)
        assertEquals("Real body content lives outside the tiny main placeholder.\n\nStub", fallbackRes.text)
    }
}
