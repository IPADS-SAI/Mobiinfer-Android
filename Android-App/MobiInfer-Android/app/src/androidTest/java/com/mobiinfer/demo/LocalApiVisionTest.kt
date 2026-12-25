package com.mobiinfer.demo

import android.graphics.Bitmap
import android.graphics.Color
import android.util.Base64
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
import java.util.UUID

/** #574. Use a dedicated test install with a selected, complete vision MoE bundle. */
class LocalApiVisionTest {
    @Test
    fun firstImageAndReuseAfterText() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val engine = LlamaEngine.getInstance(context)
        LlamaEngine.awaitBackendProbed()
        withTimeout(30_000L) {
            engine.state.first { it !is LlamaState.Uninitialized && it !is LlamaState.Initializing }
        }
        val model = LlamaEngine.getSelectedModel(context)
        assumeTrue("Select an installed Hexagon vision MoE bundle with mmproj",
            LlamaEngine.getActiveBackend().isHexagonNpu && model.expertsDirectory != null &&
                LlamaEngine.modelsExist(context, model) &&
                LlamaEngine.resolveEffectiveMmprojPath(context, model) != null)
        assertTrue("Run in a fresh process", engine.state.value is LlamaState.Initialized)
        val preset = LlamaEngine.getVisionResolutionPreset(context)
        val key = UUID.randomUUID().toString()
        try {
            LlamaEngine.setVisionResolutionPreset(context, VisionResolutionPreset.HIGH_RES)
            engine.prepareLocalApiModel(model)
            val port = engine.startLocalApi(19574, key, lanEnabled = false)
            assertTrue("Local API failed to bind: $port", port > 0)
            fun chat(color: Int? = null): String {
                val prompt = if (color == null) "What is 2 + 2? Answer with one digit."
                    else "What is the dominant color in this image? Answer with one English word."
                val parts = JSONArray().put(JSONObject().put("type", "text").put("text", prompt))
                if (color != null) {
                    val data = imageDataUrl(color)
                    parts.put(JSONObject().put("type", "image_url").put("image_url", JSONObject().put("url", data)))
                }
                val body = JSONObject().put("model", model.id).put("temperature", 0).put("max_tokens", 64)
                    .put("chat_template_kwargs", JSONObject().put("enable_thinking", false))
                    .put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", parts)))
                return completion(port, key, body)
            }
            assertTrue(chat().contains("4"))
            val red = chat(Color.RED)
            assertTrue("First image: $red", red.contains("red", ignoreCase = true))
            val blue = chat(Color.BLUE)
            assertTrue("Second image: $blue", blue.contains("blue", ignoreCase = true))
            assertTrue(chat().contains("4"))
        } finally {
            try {
                engine.stopLocalApi()
                engine.unloadModel()
            } finally {
                LlamaEngine.setVisionResolutionPreset(context, preset)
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

    private fun completion(port: Int, key: String, body: JSONObject): String {
        val conn = URL("http://127.0.0.1:$port/v1/chat/completions").openConnection() as HttpURLConnection
        try {
            conn.connectTimeout = 10_000
            conn.readTimeout = 240_000
            conn.doOutput = true
            conn.setRequestProperty("Authorization", "Bearer $key")
            conn.setRequestProperty("Content-Type", "application/json")
            conn.outputStream.use { it.write(body.toString().toByteArray()) }
            val status = conn.responseCode
            val stream = if (status == 200) conn.inputStream else conn.errorStream
            val response = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            assertEquals(response.take(1024), 200, status)
            return JSONObject(response).getJSONArray("choices").getJSONObject(0)
                .getJSONObject("message").getString("content")
        } finally {
            conn.disconnect()
        }
    }
}
