package com.mobiinfer.demo

import android.graphics.Bitmap
import android.graphics.Color
import android.util.Base64
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.Random
import java.util.UUID

/** #574. Use a dedicated test install with a selected, complete vision MoE bundle. */
class LocalApiVisionTest {
    @Test
    fun firstImageAndReuseAfterText() = withApi(VisionResolutionPreset.HIGH_RES) { api ->
        assertTrue(api.chat().content.contains("4"))
        val red = api.chat(colors = listOf(Color.RED))
        assertTrue("First image: $red", red.content.contains("red", ignoreCase = true))
        val blue = api.chat(colors = listOf(Color.BLUE))
        assertTrue("Second image: $blue", blue.content.contains("blue", ignoreCase = true))
        assertTrue(api.chat().content.contains("4"))
    }

    @Test
    fun rejectedMediaAndOverlongPromptLeaveChatUsable() {
        assumeTrue("Use --vision-recovery-only", InstrumentationRegistry.getArguments().getString("visionRecovery") == "true")
        withApi(VisionResolutionPreset.FAST, requestedContextSize = 16_384) { api ->
            val contextSize = api.contextSize
            // A file can have a valid data URL but unreadable image bytes.
            val broken = "data:image/png;base64," +
                Base64.encodeToString("not a PNG".toByteArray(), Base64.NO_WRAP)
            fun rejectImages(vararg urls: String) {
                val error = api.request(urls = urls.toList(), expectedCode = 400).getJSONObject("error")
                assertEquals("invalid_request_error", error.getString("type"))
            }
            rejectImages(broken)
            assertTrue(api.chat().content.contains("4"))

            // Reject the whole turn if only the second image is unreadable.
            rejectImages(imageDataUrl(Color.RED), broken)
            val blue = api.chat(colors = listOf(Color.BLUE))
            assertTrue("Stale media after rejection: $blue", blue.content.contains("blue", ignoreCase = true))

            val oversized = api.request(prefix = " tree".repeat(contextSize + 256), expectedCode = 400)
                .getJSONObject("error")
            assertEquals("exceed_context_size_error", oversized.getString("type"))
            assertEquals(contextSize, oversized.getInt("n_ctx"))
            assertTrue(oversized.getInt("n_prompt_tokens") > contextSize)
            val red = api.chat(colors = listOf(Color.RED))
            assertTrue("Failed to recover after context rejection: $red", red.content.contains("red", ignoreCase = true))
            api.fourImages()
            assertTrue(api.chat().content.contains("4"))
        }
    }

    @Test
    fun longTextThenFourImages() {
        // A full 82K prefill takes minutes. Keep this out of unfiltered device runs.
        assumeTrue("Use --vision-long-only", InstrumentationRegistry.getArguments().getString("longVision") == "true")
        withApi(VisionResolutionPreset.FAST, requestedContextSize = 262144) { api ->
            // Identical, non-periodic prefix across requests. No user history or screenshots.
            val words = (
                "tree water school house light book song paper dog plan table city road music care " +
                    "shop wood sea time line moon fish train play sun horse good work desk hand letter " +
                    "king river day picture night town child list team today news story near high east " +
                    "hill test old idea office system order new home"
                ).split(' ')
            val random = Random(574)
            val history = buildString {
                append("Read this list of words. Answer only the final question.\n")
                repeat(82_000) {
                    append(' ')
                    append(words[random.nextInt(words.size)])
                }
                append('\n')
            }
            val text = api.chat(history)
            assertTrue("History truncated: $text", text.promptTokens >= 80_000)
            val four = api.fourImages(history)
            // At the reported aspect ratio each frame consumes nearly the whole FAST budget.
            val perImage = VisionResolutionPreset.FAST.maxTokens
            assertTrue("Missing image tokens: $four", four.promptTokens > text.promptTokens + 3 * perImage)
            // Re-enter prefill with the projector warm, then return to a short text request.
            val blue = api.chat(history, listOf(Color.BLUE))
            assertTrue("Missing image tokens: $blue", blue.promptTokens > text.promptTokens + perImage / 2)
            assertTrue("Image after long history: $blue", blue.content.contains("blue", ignoreCase = true))
            assertTrue(api.chat().content.contains("4"))
        }
    }

    private fun withApi(
        resolution: VisionResolutionPreset,
        requestedContextSize: Int? = null,
        exercise: (Api) -> Unit,
    ) = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val engine = LlamaEngine.getInstance(context)
        withTimeout(30_000L) {
            LlamaEngine.awaitBackendProbed()
            engine.state.first { it !is LlamaState.Uninitialized && it !is LlamaState.Initializing }
        }
        val model = LlamaEngine.getSelectedModel(context)
        assumeTrue("Select an installed Hexagon vision MoE bundle with mmproj",
            LlamaEngine.getActiveBackend().isHexagonNpu && model.expertsDirectory != null &&
                LlamaEngine.modelsExist(context, model) &&
                LlamaEngine.resolveEffectiveMmprojPath(context, model) != null)
        // MiniCPM-V 4.7 is capped at 4096. Exercise its actual boundary in the
        // recovery case and keep the 82K test strict about its required context.
        val contextSize = requestedContextSize?.coerceAtMost(LlamaEngine.getMaxContextSize(context))
        if (requestedContextSize == 262144) {
            assumeTrue("Select the Q4_0 bundle with 256K support",
                model.id == "qwen4-35b-a3b-q40" && contextSize == requestedContextSize)
        }
        assertTrue("Run in a fresh process", engine.state.value is LlamaState.Initialized)
        val preset = LlamaEngine.getVisionResolutionPreset(context)
        val originalContext = LlamaEngine.getContextSize(context)
        val key = UUID.randomUUID().toString()
        val isolated = IsolatedLocalApiKey()
        try {
            if (contextSize != null) {
                LlamaEngine.setContextSize(context, contextSize)
                assertEquals(contextSize, LlamaEngine.getContextSize(context))
            }
            LlamaEngine.setVisionResolutionPreset(context, resolution)
            engine.prepareLocalApiModel(model)
            val credential = isolated.store().prepareForStart(key, useSavedKey = false)
            val port = engine.startLocalApi(19574, credential, lanEnabled = false)
            assertTrue("Local API failed to bind: $port", port > 0)
            exercise(Api(port, key, model.id, LlamaEngine.getContextSize(context)))
        } finally {
            try {
                try {
                    engine.stopLocalApi()
                } finally {
                    engine.unloadModel()
                }
            } finally {
                isolated.close()
                LlamaEngine.setVisionResolutionPreset(context, preset)
                if (contextSize != null) LlamaEngine.setContextSize(context, originalContext)
            }
        }
    }

    private fun imageDataUrl(color: Int): String {
        // Match the reported screenshot dimensions without using private image data.
        val bmp = Bitmap.createBitmap(2559, 1512, Bitmap.Config.ARGB_8888)
        val png = ByteArrayOutputStream()
        try {
            bmp.eraseColor(color)
            check(bmp.compress(Bitmap.CompressFormat.PNG, 100, png))
        } finally {
            bmp.recycle()
        }
        return "data:image/png;base64," + Base64.encodeToString(png.toByteArray(), Base64.NO_WRAP)
    }

    private data class Reply(val content: String, val promptTokens: Int)

    private inner class Api(val port: Int, val key: String, val model: String, val contextSize: Int) {
        fun fourImages(prefix: String = ""): Reply {
            val reply = chat(prefix, listOf(Color.RED, Color.BLUE, Color.GREEN, Color.YELLOW))
            // An answer can mention each color twice, e.g. once in the explanation and once in a list.
            val colors = Regex("""\b(red|blue|green|yellow)\b""", RegexOption.IGNORE_CASE)
                .findAll(reply.content).map { it.value.lowercase() }.distinct().toList()
            assertEquals("Four images in order: $reply", listOf("red", "blue", "green", "yellow"), colors)
            return reply
        }

        fun chat(prefix: String = "", colors: List<Int> = emptyList()): Reply {
            val json = request(prefix, colors.map { imageDataUrl(it) })
            val usage = json.getJSONObject("usage")
            Log.i("LocalApiVisionTest", "images=${colors.size} usage=$usage")
            val content = json.getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content")
            assertTrue("Empty completion", content.isNotBlank())
            return Reply(content, usage.getInt("prompt_tokens"))
        }

        fun request(prefix: String = "", urls: List<String> = emptyList(), expectedCode: Int = 200): JSONObject {
            val question = when (urls.size) {
                0 -> "What is 2 + 2? Answer with one digit."
                1 -> "What is the dominant color in this image? Answer with one English word."
                else -> "Name the dominant color in each image in order. Just list the colors in English."
            }
            val parts = JSONArray().put(JSONObject().put("type", "text").put("text", prefix + question))
            for (dataUrl in urls) {
                val url = JSONObject().put("url", dataUrl)
                parts.put(JSONObject().put("type", "image_url").put("image_url", url))
            }
            val body = JSONObject().put("model", model).put("temperature", 0).put("max_tokens", if (urls.size > 1) 160 else 64)
                .put("chat_template_kwargs", JSONObject().put("enable_thinking", false))
                .put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", parts)))
            val conn = URL("http://127.0.0.1:$port/v1/chat/completions").openConnection() as HttpURLConnection
            try {
                conn.connectTimeout = 10_000
                conn.readTimeout = if (prefix.isNotEmpty() && expectedCode == 200) 3_600_000 else 240_000
                conn.doOutput = true
                conn.setRequestProperty("Authorization", "Bearer $key")
                conn.setRequestProperty("Content-Type", "application/json")
                conn.outputStream.use { it.write(body.toString().toByteArray()) }
                val status = conn.responseCode
                val stream = if (status == 200) conn.inputStream else conn.errorStream
                val response = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
                Log.i("LocalApiVisionTest", "images=${urls.size} status=$status")
                assertEquals("images=${urls.size} ${response.take(1024)}", expectedCode, status)
                return JSONObject(response)
            } finally {
                conn.disconnect()
            }
        }
    }
}
