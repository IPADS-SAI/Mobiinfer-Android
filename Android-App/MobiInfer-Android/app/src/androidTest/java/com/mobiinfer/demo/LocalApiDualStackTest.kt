package com.mobiinfer.demo

import android.graphics.BitmapFactory
import android.util.Base64
import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.net.HttpURLConnection
import java.net.URL
import java.util.UUID

/** #583. Run explicitly on a dedicated install with Hexagon MoE and MOSS Q4. */
class LocalApiDualStackTest {
    private val key = UUID.randomUUID().toString()
    private val imageModel = "sd-moss-image-q4"

    @Test
    fun busyAndIdleHandoffs() = runBlocking {
        assumeTrue(InstrumentationRegistry.getArguments().getString("dualStack") == "true")
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val engine = LlamaEngine.getInstance(context)
        withTimeout(30_000) { LlamaEngine.awaitBackendProbed() }
        withTimeout(30_000) {
            engine.state.first { it !is LlamaState.Uninitialized && it !is LlamaState.Initializing }
        }
        val model = LlamaEngine.getSelectedModel(context)
        assertTrue("Select an installed Hexagon MoE model", model.expertsDirectory != null &&
            LlamaEngine.modelsExist(context, model))
        assertTrue("Install MOSS Q4", ImageLocalApiController.installedImageModels(context).any { it.id == imageModel })
        assertTrue("Run in a fresh process", engine.state.value is LlamaState.Initialized)
        assertFalse(ImageLocalApiController.isRunning)
        val started = ImageLocalApiController.start(context, 19583, key, lanEnabled = false)
        assertTrue("Image API did not start", started is ImageLocalApiController.StartResult.Started)
        val imagePort = (started as ImageLocalApiController.StartResult.Started).info.port
        val isolated = IsolatedLocalApiKey()
        try {
            val credential = isolated.store().prepareForStart(key, useSavedKey = false)
            engine.prepareLocalApiModel(model)
            assertTrue(engine.isLoadedModelHexagonMoe)
            val port = engine.startLocalApi(19584, credential, lanEnabled = false)
            assertTrue(port > 0)
            val chat = async(Dispatchers.IO) { sendChat(port, " tree".repeat(1536)) }
            withTimeout(60_000) {
                while (!engine.hasActiveExternalLocalApiRequests()) {
                    check(!chat.isCompleted) { "Missed the active text request" }
                    delay(20)
                }
            }
            sendImage(imagePort).expectBusy("llm_busy")
            assertTrue(ImageEngine.getInstanceOrNull()?.state?.value is ImageState.Initialized)
            chat.await()
            assertTrue(engine.isLoadedModelHexagonMoe)
            withTimeout(15_000) {
                while (engine.isActivelyBusyForImageArbitration()) delay(50)
            }

            // Idle chat can be released. While the image lease is held,
            // neither a new chat load nor a second image may enter HTP.
            val drawing = async(Dispatchers.IO) { sendImage(imagePort) }
            withTimeout(60_000) {
                while (!DualStackArbitrator.isImageActive) {
                    if (drawing.isCompleted) {
                        val result = drawing.await()
                        throw AssertionError("No image lease, status=${result.code}, ${result.body.take(220)}")
                    }
                    delay(20)
                }
            }
            try {
                engine.prepareLocalApiModel(model)
                throw AssertionError("Chat model entered during image generation")
            } catch (busy: DualStackBusyException) {
                assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, busy.reason)
                Log.i(TAG, "Chat admission rejected during image lease, reason=${busy.reason}")
            }
            sendImage(imagePort).expectBusy("engine_busy")
            val response = drawing.await()
            assertEquals("Image request failed, ${response.body.take(200)}", 200, response.code)
            val b64 = JSONObject(response.body).getJSONArray("data").getJSONObject(0).getString("b64_json")
            val bytes = Base64.decode(b64, Base64.DEFAULT)
            val signature = byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 13, 10, 26, 10)
            assertTrue("Invalid PNG header", bytes.take(signature.size) == signature.toList())
            val bitmap = checkNotNull(BitmapFactory.decodeByteArray(bytes, 0, bytes.size))
            try {
                assertEquals(256, bitmap.width)
                assertEquals(256, bitmap.height)
                val first = bitmap.getPixel(0, 0)
                assertTrue("Image is a single solid color", (0 until bitmap.height step 8).any { y ->
                    (0 until bitmap.width step 8).any { x -> bitmap.getPixel(x, y) != first }
                })
            } finally {
                bitmap.recycle()
            }
            assertFalse(engine.isLoadedForImageArbitration())
            assertFalse(engine.isLocalApiUserExposed)
            assertFalse(DualStackArbitrator.isImageActive)

            engine.prepareLocalApiModel(model)
            assertTrue(engine.isLoadedModelHexagonMoe)
            assertFalse(DualStackArbitrator.isProcessImageLoaded())
            val rebound = engine.startLocalApi(19584, credential, lanEnabled = false)
            assertTrue(rebound > 0)
            sendChat(rebound, "")
        } finally {
            try {
                ImageLocalApiController.stop(context)
            } finally {
                try {
                    engine.stopLocalApi()
                } finally {
                    isolated.close()
                    engine.unloadModel()
                }
            }
        }
    }

    private data class Reply(val code: Int, val body: String, val retry: String?) {
        fun expectBusy(reason: String) {
            assertEquals("Expected busy, got ${body.take(200)}", 503, code)
            assertEquals(reason, JSONObject(body).getJSONObject("error").getString("code"))
            assertTrue("Missing Retry-After", (retry?.toIntOrNull() ?: 0) > 0)
        }
    }

    private suspend fun sendChat(port: Int, prefix: String) {
        val message = JSONObject().put("role", "user")
            .put("content", "$prefix\nWhat is 2 + 2? Answer with one digit.")
        val response = post(port, "chat/completions", JSONObject()
            .put("messages", JSONArray().put(message))
            .put("max_tokens", 64).put("temperature", 0)
            .put("chat_template_kwargs", JSONObject().put("enable_thinking", false)))
        assertEquals("Chat request failed, ${response.body.take(200)}", 200, response.code)
        val text = JSONObject(response.body).getJSONArray("choices").getJSONObject(0)
            .getJSONObject("message").getString("content")
        assertTrue("Unexpected short answer: $text", text.contains("4"))
    }

    private suspend fun sendImage(port: Int) = post(port, "images/generations", JSONObject()
        .put("model", imageModel).put("prompt", "A red ceramic cup on a wooden table")
        .put("size", "256x256").put("steps", 2).put("seed", 42))

    private suspend fun post(port: Int, route: String, body: JSONObject): Reply = withContext(Dispatchers.IO) {
        val connection = URL("http://127.0.0.1:$port/v1/$route").openConnection() as HttpURLConnection
        val start = System.nanoTime()
        try {
            connection.doOutput = true
            connection.connectTimeout = 10_000
            connection.readTimeout = 240_000
            connection.setRequestProperty("Authorization", "Bearer $key")
            connection.setRequestProperty("Content-Type", "application/json")
            connection.outputStream.use { it.write(body.toString().toByteArray(Charsets.UTF_8)) }
            val code = connection.responseCode
            val stream = if (code == 200) connection.inputStream else connection.errorStream
            val text = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            val detail = if (code == 200) "" else text.take(220)
            Log.i(TAG, "$route status=$code ms=${(System.nanoTime() - start) / 1_000_000} $detail")
            Reply(code, text, connection.getHeaderField("Retry-After"))
        } finally {
            connection.disconnect()
        }
    }

    private companion object {
        const val TAG = "LocalApiDualStackTest"
    }
}
