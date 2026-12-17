package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalApiSnippetBuilderTest {

    /**
     * Minimal strict RFC-8259 JSON parser for pure JVM unit tests (Android's
     * stubbed org.json.JSONObject is not available without Robolectric).
     */
    private class StrictJsonParser(private val src: String) {
        private var pos = 0

        fun parse(): Any? {
            skipWs()
            val value = parseValue()
            skipWs()
            require(pos == src.length) { "Trailing content at $pos" }
            return value
        }

        private fun skipWs() {
            while (pos < src.length && src[pos] in " \t\r\n") pos++
        }

        private fun parseValue(): Any? {
            skipWs()
            require(pos < src.length) { "Unexpected EOF" }
            return when (src[pos]) {
                '{' -> parseObject()
                '[' -> parseArray()
                '"' -> parseString()
                't' -> expectLiteral("true", true)
                'f' -> expectLiteral("false", false)
                'n' -> expectLiteral("null", null)
                '-', in '0'..'9' -> parseNumber()
                else -> error("Unexpected char '${src[pos]}' at $pos")
            }
        }

        private fun expectLiteral(lit: String, value: Any?): Any? {
            require(src.startsWith(lit, pos)) { "Expected $lit at $pos" }
            pos += lit.length
            return value
        }

        private fun parseObject(): Map<String, Any?> {
            pos++ // '{'
            skipWs()
            val map = LinkedHashMap<String, Any?>()
            if (pos < src.length && src[pos] == '}') {
                pos++
                return map
            }
            while (true) {
                skipWs()
                require(pos < src.length && src[pos] == '"') { "Expected string key at $pos" }
                val key = parseString()
                skipWs()
                require(pos < src.length && src[pos] == ':') { "Expected ':' at $pos" }
                pos++
                val value = parseValue()
                map[key] = value
                skipWs()
                require(pos < src.length) { "Unterminated object" }
                when (src[pos]) {
                    ',' -> pos++
                    '}' -> {
                        pos++
                        return map
                    }
                    else -> error("Expected ',' or '}' at $pos")
                }
            }
        }

        private fun parseArray(): List<Any?> {
            pos++ // '['
            skipWs()
            val list = mutableListOf<Any?>()
            if (pos < src.length && src[pos] == ']') {
                pos++
                return list
            }
            while (true) {
                list += parseValue()
                skipWs()
                require(pos < src.length) { "Unterminated array" }
                when (src[pos]) {
                    ',' -> pos++
                    ']' -> {
                        pos++
                        return list
                    }
                    else -> error("Expected ',' or ']' at $pos")
                }
            }
        }

        private fun parseString(): String {
            pos++ // '"'
            val sb = StringBuilder()
            while (pos < src.length) {
                val ch = src[pos++]
                when {
                    ch == '"' -> return sb.toString()
                    ch == '\\' -> {
                        require(pos < src.length) { "Dangling escape" }
                        when (val esc = src[pos++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000C')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                require(pos + 4 <= src.length) { "Truncated unicode escape" }
                                val code = src.substring(pos, pos + 4).toInt(16)
                                sb.append(code.toChar())
                                pos += 4
                            }
                            else -> error("Invalid escape \\$esc")
                        }
                    }
                    ch.code < 0x20 -> error("Unescaped control char ${ch.code}")
                    else -> sb.append(ch)
                }
            }
            error("Unterminated string")
        }

        private fun parseNumber(): Long {
            val start = pos
            if (src[pos] == '-') pos++
            while (pos < src.length && src[pos] in '0'..'9') pos++
            return src.substring(start, pos).toLong()
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun parseJsonObject(json: String): Map<String, Any?> =
        StrictJsonParser(json).parse() as Map<String, Any?>

    @Test
    @Suppress("UNCHECKED_CAST")
    fun openCodeJsonMatchesExpectedSchemaAndReasoningParity() {
        val spec = LocalApiSnippetBuilder.ConfigSpec(
            baseUrl = "http://192.0.2.10:8080/v1/",
            modelId = "qwen3.5-35b-a3b",
            modelDisplayName = "Qwen3.5 35B \"NPU\" \\ Fast",
            supportsThinking = true,
            contextLimit = 32768,
            authEnabled = false,
        )

        val json = LocalApiSnippetBuilder.buildSnippet(LocalApiSnippetBuilder.ClientPreset.OPENCODE, spec)
        val root = parseJsonObject(json)

        assertEquals("https://opencode.ai/config.json", root["\$schema"])
        assertEquals("mobiinfer/qwen3.5-35b-a3b", root["model"])

        val provider = (root["provider"] as Map<String, Any?>)["mobiinfer"] as Map<String, Any?>
        assertEquals("MobiInfer Local", provider["name"])
        assertEquals("@ai-sdk/openai-compatible", provider["npm"])

        val options = provider["options"] as Map<String, Any?>
        assertEquals("http://192.0.2.10:8080/v1", options["baseURL"])
        assertEquals(LocalApiSnippetBuilder.DEFAULT_NO_AUTH_KEY, options["apiKey"])

        val models = provider["models"] as Map<String, Any?>
        val modelObj = models["qwen3.5-35b-a3b"] as Map<String, Any?>
        assertEquals("Qwen3.5 35B \"NPU\" \\ Fast", modelObj["name"])
        assertEquals(true, modelObj["reasoning"])
        assertEquals(true, modelObj["tool_call"])

        val limit = modelObj["limit"] as Map<String, Any?>
        assertEquals(32768L, limit["context"])
        assertEquals(8192L, limit["output"])

        // When thinking is disabled and context is smaller, reasoning=false and output <= context/2.
        val noThinkSpec = spec.copy(supportsThinking = false, contextLimit = 4096)
        val root2 = parseJsonObject(LocalApiSnippetBuilder.buildOpenCodeJson(noThinkSpec))
        val modelObj2 = (((root2["provider"] as Map<String, Any?>)["mobiinfer"] as Map<String, Any?>)["models"] as Map<String, Any?>)["qwen3.5-35b-a3b"] as Map<String, Any?>
        assertEquals(false, modelObj2["reasoning"])
        val limit2 = modelObj2["limit"] as Map<String, Any?>
        assertEquals(4096L, limit2["context"])
        assertEquals(2048L, limit2["output"])
    }

    @Test
    @Suppress("UNCHECKED_CAST")
    fun redactsAuthKeyByDefaultAndIncludesOnlyWhenExplicitlyRequested() {
        val sampleToken = listOf("demo", "tok'\$val\"\\1").joinToString("-")
        val baseSpec = LocalApiSnippetBuilder.ConfigSpec(
            baseUrl = "http://127.0.0.1:8080/v1",
            modelId = "minicpm47-npu",
            modelDisplayName = "MiniCPM-4.7",
            supportsThinking = true,
            contextLimit = 16384,
            authEnabled = true,
            apiKey = sampleToken,
            includeRealApiKey = false,
        )

        // Default: placeholder used everywhere, real key never leaked.
        val redactedJson = LocalApiSnippetBuilder.buildOpenCodeJson(baseSpec)
        val redactedOpts = ((parseJsonObject(redactedJson)["provider"] as Map<String, Any?>)["mobiinfer"] as Map<String, Any?>)["options"] as Map<String, Any?>
        assertEquals(LocalApiSnippetBuilder.PLACEHOLDER_API_KEY, redactedOpts["apiKey"])
        assertFalse(redactedJson.contains("demo-tok"))

        val redactedSummary = LocalApiSnippetBuilder.buildOpenAiCompatibleSummary(baseSpec)
        assertTrue(redactedSummary.contains("API Key: ${LocalApiSnippetBuilder.PLACEHOLDER_API_KEY}"))
        assertFalse(redactedSummary.contains("demo-tok"))

        val redactedCurl = LocalApiSnippetBuilder.buildCurlCommand(baseSpec)
        assertTrue(redactedCurl.contains("Authorization: Bearer ${LocalApiSnippetBuilder.PLACEHOLDER_API_KEY}"))
        assertFalse(redactedCurl.contains("demo-tok"))

        // Opt-in: real key included and safely escaped for both JSON and POSIX shell.
        val realSpec = baseSpec.copy(includeRealApiKey = true)
        val realJson = LocalApiSnippetBuilder.buildOpenCodeJson(realSpec)
        val realOpts = ((parseJsonObject(realJson)["provider"] as Map<String, Any?>)["mobiinfer"] as Map<String, Any?>)["options"] as Map<String, Any?>
        assertEquals(sampleToken, realOpts["apiKey"])

        val realSummary = LocalApiSnippetBuilder.buildOpenAiCompatibleSummary(realSpec)
        assertTrue(realSummary.contains("API Key: $sampleToken"))

        val realCurl = LocalApiSnippetBuilder.buildCurlCommand(realSpec)
        assertTrue(realCurl.contains("'Authorization: Bearer demo-tok'\"'\"'\$val\"\\1'"))
    }

    @Test
    fun curlCommandOmitsAuthWhenDisabledAndEscapesShellMetacharacters() {
        val spec = LocalApiSnippetBuilder.ConfigSpec(
            baseUrl = "http://198.51.100.7:8080/v1",
            modelId = "model'$(whoami)`id`",
            modelDisplayName = "Test",
            supportsThinking = false,
            contextLimit = 8192,
            authEnabled = false,
        )

        val curl = LocalApiSnippetBuilder.buildCurlCommand(spec)
        assertTrue(curl.startsWith("curl -sS -X POST 'http://198.51.100.7:8080/v1/chat/completions'"))
        assertFalse(curl.contains("Authorization:"))
        // Single quote inside modelId is escaped using POSIX '\'' idiom; payload stays inside single quotes.
        assertTrue(curl.contains("'\"'\"'\$(whoami)`id`"))
    }

    @Test
    @Suppress("UNCHECKED_CAST")
    fun stripsCrLfFromBaseUrlAndApiKeyAndEscapesControlCharsInJson() {
        val rawToken = listOf("tok1", "X-Injected: yes").joinToString("\r\n")
        val spec = LocalApiSnippetBuilder.ConfigSpec(
            baseUrl = "http://192.0.2.10:8080/v1\r\nX-Bad: 1",
            modelId = "m1",
            modelDisplayName = "Model\u0007Bell",
            supportsThinking = false,
            contextLimit = 8192,
            authEnabled = true,
            apiKey = rawToken,
            includeRealApiKey = true,
        )

        val curl = LocalApiSnippetBuilder.buildCurlCommand(spec)
        assertFalse(curl.contains("\r"))
        assertTrue(curl.contains("'Authorization: Bearer tok1X-Injected: yes'"))
        assertTrue(curl.contains("POST 'http://192.0.2.10:8080/v1X-Bad: 1/chat/completions'"))

        val json = LocalApiSnippetBuilder.buildOpenCodeJson(spec)
        assertTrue(json.contains("\\u0007"))
        val parsed = parseJsonObject(json)
        val modelObj = (((parsed["provider"] as Map<String, Any?>)["mobiinfer"] as Map<String, Any?>)["models"] as Map<String, Any?>)["m1"] as Map<String, Any?>
        assertEquals("Model\u0007Bell", modelObj["name"])
    }
}
