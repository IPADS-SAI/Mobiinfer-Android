package com.mobiinfer.demo

import android.content.ComponentCallbacks2
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeFalse
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.ByteArrayOutputStream
import java.io.File
import java.lang.reflect.Method
import java.util.concurrent.CopyOnWriteArrayList

/**
 * T0027 / B06 / C14, C17.
 *
 * Device coverage for the deferred-mmproj path in moe_runtime.cpp:
 *   text -> first image -> text.
 *
 * The device case requires:
 *  - Hexagon NPU backend and installed vision MoE bundle (main + experts + mmproj);
 *  - deferred projector preload (runtime.json absent, or eager_mmproj=false) and
 *    no runtime.json cache_slots/prefetch override, so submit() must apply the
 *    vision memory plan;
 *  - public app APIs only, plus read-only inspection of the existing native
 *    observability methods through reflection (no production file is changed).
 *
 * Model weights are never written or modified by this test. If weights or a
 * suitable device setup are absent, the device case is explicitly skipped via
 * JUnit assumptions. The pure pressure-owner cases still run without weights.
 */
@RunWith(AndroidJUnit4::class)
class VisionFirstImageTest {

    companion object {
        private const val TAG = "VisionFirstImageTest"
        private const val PRESSURE_TIMEOUT_MS = 5_000L
        private const val PRESSURE_POLL_MS = 20L
    }

    private data class MoeStats(
        val ready: Boolean,
        val width: Int,
        val windowBytes: Long,
        val fullBytes: Long,
        val poolBytes: Long,
        val generation: Long,
        val slotsMax: Int,
        val kvPagedActive: Boolean,
    )

    private class RecordingOwner : MoeMemoryPressure.Owner {
        val requests = CopyOnWriteArrayList<MoePressureRequest>()

        override fun onPressureRequested(request: MoePressureRequest) {
            requests.add(request)
        }
    }

    private suspend fun awaitEngine(engine: LlamaEngine) {
        LlamaEngine.awaitBackendProbed()
        withTimeout(30_000L) {
            engine.state.first { it !is LlamaState.Uninitialized && it !is LlamaState.Initializing }
        }
    }

    private fun readMoeStats(engine: LlamaEngine): MoeStats {
        val method: Method = LlamaEngine::class.java.getDeclaredMethod("nativeMoeStats")
        method.isAccessible = true
        val json = method.invoke(engine) as String
        val obj = JSONObject(json)
        return MoeStats(
            ready = obj.optBoolean("ready", false),
            width = obj.optInt("width", 0),
            windowBytes = obj.optLong("window_bytes", 0L),
            fullBytes = obj.optLong("full_bytes", 0L),
            poolBytes = obj.getLong("pool_bytes"),
            generation = obj.optLong("generation", 0L),
            slotsMax = obj.optInt("moe_window_slots_max", 0),
            kvPagedActive = obj.optBoolean("kv_paged_active", false),
        )
    }

    private fun readPressureHandledAtMs(engine: LlamaEngine): Long {
        val method: Method = LlamaEngine::class.java.getDeclaredMethod("nativePressureHandledAtMs")
        method.isAccessible = true
        return (method.invoke(engine) as Number).toLong()
    }

    private suspend fun awaitCondition(timeoutMs: Long, condition: () -> Boolean) {
        withTimeout(timeoutMs) {
            while (!condition()) {
                delay(PRESSURE_POLL_MS)
            }
        }
    }

    private suspend fun collectPrompt(engine: LlamaEngine, prompt: String, maxTokens: Int): String =
        engine.sendUserPrompt(prompt, maxTokens).toList().joinToString("")

    private fun findInstalledVisionMoeModel(context: Context, backend: RuntimeBackend): ModelInfo? {
        val ordered = buildList {
            add(LlamaEngine.getSelectedModel(context))
            addAll(ModelInfo.availableModelsFor(backend))
        }.distinctBy { it.id }
        return ordered.firstOrNull { model ->
            !model.isImage && !model.isTts && !model.isTextOnly &&
                model.expertsDirectory != null && model.mmprojFileName != null &&
                LlamaEngine.modelsExist(context, model)
        }
    }

    /**
     * Checks only the external configuration premise: the runtime must take the
     * deferred-mmproj submit() path and must not have a custom cache/prefetch
     * override (which makes apply_vision_memory_budget() a no-op).
     */
    private fun requireDeferredBudgetPreconditions(context: Context, model: ModelInfo) {
        val configFile = File(LlamaEngine.modelPath(context, model)).parentFile?.resolve("runtime.json")
        if (configFile == null || !configFile.isFile) return
        val config = JSONObject(configFile.readText())
        assumeFalse(
            "T0027 requires deferred mmproj preload (runtime.json eager_mmproj must be false)",
            config.optBoolean("eager_mmproj", false),
        )
        assumeFalse(
            "T0027 requires the default cache plan (runtime.json cache_slots override present)",
            config.has("cache_slots"),
        )
        assumeFalse(
            "T0027 requires the default cache plan (runtime.json prefetch override present)",
            config.has("prefetch"),
        )
    }

    private fun redImagePng(size: Int = 256): ByteArray {
        val bitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        Canvas(bitmap).drawColor(Color.RED)
        val out = ByteArrayOutputStream()
        check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) { "Failed to encode PNG" }
        bitmap.recycle()
        return out.toByteArray()
    }

    /**
     * Negative/fallback boundary at the Kotlin owner: once a new lifecycle owns
     * the pressure queue, the old owner must not be notified, old-epoch pending
     * requests must be dropped, and only the new epoch can consume new pressure.
     */
    @Test
    fun pressureOwnerRebindDropsOldOwnerAndStaleRequests() {
        val oldOwner = RecordingOwner()
        val newOwner = RecordingOwner()
        var activeOwner: MoeMemoryPressure.Owner? = oldOwner
        val epoch1 = MoeMemoryPressure.attach(oldOwner)
        try {
            MoeMemoryPressure.onTrimMemory(ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW)
            assertEquals(1, oldOwner.requests.size)
            val stale = MoeMemoryPressure.takeIfCurrent(epoch1)
            assertNotNull("current epoch request should be consumable", stale)
            assertEquals(MoePressureReason.RUNNING_LOW, stale!!.reason)
            MoeMemoryPressure.requeue(stale)
            assertNotNull("requeued request should remain pending for the old owner", MoeMemoryPressure.snapshot().pending)

            activeOwner = newOwner
            val epoch2 = MoeMemoryPressure.attach(newOwner)
            assertTrue("new owner must advance lifecycle epoch", epoch2 > epoch1)
            assertNull("attach must clear old-epoch pending requests", MoeMemoryPressure.snapshot().pending)
            assertNull("stale epoch must not be consumed after rebind", MoeMemoryPressure.takeIfCurrent(epoch1))

            val oldCountAfterRebind = oldOwner.requests.size
            MoeMemoryPressure.onLowMemory()
            assertEquals("old owner must not receive post-rebind pressure", oldCountAfterRebind, oldOwner.requests.size)
            assertEquals("new owner must receive pressure after rebind", 1, newOwner.requests.size)
            assertEquals(MoePressureReason.ON_LOW_MEMORY, newOwner.requests.single().reason)

            val fresh = MoeMemoryPressure.takeIfCurrent(epoch2)
            assertNotNull("new owner request should be consumeable on the new epoch", fresh)
            assertEquals(epoch2, fresh!!.epoch)
        } finally {
            activeOwner?.let { MoeMemoryPressure.detach(it) }
        }
    }

    /**
     * Negative case: before a vision runtime is loaded, prefillImage() must
     * reject the image cleanly and leave the engine initialized (no fake
     * success and no dirty state for a later text load).
     */
    @Test
    fun prefillImageBeforeVisionLoadFailsCleanly() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val engine = LlamaEngine.getInstance(context)
        awaitEngine(engine)
        if (engine.state.value is LlamaState.ModelReady || engine.state.value is LlamaState.Error) {
            engine.unloadModel()
        }
        assertTrue(
            "Engine should be initialized before the negative prefill check, state=${engine.state.value}",
            engine.state.value is LlamaState.Initialized,
        )
        assertFalse("Fresh/initialized engine must not claim vision support", engine.isVisionSupported)

        var rejected = false
        try {
            engine.prefillImage(byteArrayOf(1, 2, 3))
        } catch (e: IllegalStateException) {
            rejected = true
            assertTrue(
                "prefillImage rejection should explain missing vision runtime, got: ${e.message}",
                e.message?.contains("Vision model not loaded") == true,
            )
        }
        assertTrue("prefillImage must reject an image before vision runtime is loaded", rejected)
        assertTrue(
            "Rejected image must leave engine ready for a later clean text/vision load, state=${engine.state.value}",
            engine.state.value is LlamaState.Initialized,
        )
    }

    /**
     * Device scenario: deferred mmproj, text turn -> first image -> text turn.
     * Asserts one necessary vision reload/budget reduction on the first image,
     * a real red-image answer, preserved follow-up text generation, and a
     * pressure request completed by the rebound new runtime worker.
     */
    @Test
    fun firstImageReloadsVisionRuntimeOnceAndRebindsPressure() = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val engine = LlamaEngine.getInstance(context)
        awaitEngine(engine)
        assertTrue(
            "Native engine must initialize before the device case, state=${engine.state.value}",
            engine.state.value is LlamaState.Initialized,
        )
        assumeTrue(
            "MoE vision reload requires Hexagon NPU backend (active=${LlamaEngine.getActiveBackend()})",
            LlamaEngine.getActiveBackend().isHexagonNpu,
        )

        val candidate = findInstalledVisionMoeModel(context, LlamaEngine.getActiveBackend())
        assumeTrue("Installed vision MoE model weights not found; skipping device case", candidate != null)
        val model = candidate!!
        requireDeferredBudgetPreconditions(context, model)

        val modelPath = LlamaEngine.modelPath(context, model)
        val mmprojPath = ModelStorage.mmprojPath(context, model)
        assumeTrue("Model GGUF missing: $modelPath", File(modelPath).isFile)
        assumeTrue("mmproj missing: $mmprojPath", mmprojPath != null && File(mmprojPath).isFile)

        val originalSelectedId = LlamaEngine.getSelectedModel(context).id
        val originalElastic = LlamaEngine.isElasticResizeEnabled(context)
        try {
            LlamaEngine.setSelectedModel(context, model.id)
            // Enable elastic resize so the new native worker must rebind the
            // pressure owner callback for an observable pressure step.
            LlamaEngine.setElasticResizeEnabled(context, true)

            engine.loadModel(modelPath, mmprojPath)
            engine.setSystemPrompt("You are a concise assistant. Answer in English.")
            val statsAfterLoad = readMoeStats(engine)
            Log.i(TAG, "T0027 after load model=${model.id}: $statsAfterLoad")
            assertTrue("MoE runtime must be ready after load", statsAfterLoad.ready)
            assertTrue("Deferred load must report a positive decode window", statsAfterLoad.width > 0)

            val beforeText = collectPrompt(engine, "Reply with the single word ready.", 24)
            Log.i(TAG, "T0027 text-before-image output=${beforeText.take(120)}")
            assertTrue("Pre-image text output must not be empty", beforeText.isNotBlank())
            val statsBeforeImage = readMoeStats(engine)
            Log.i(TAG, "T0027 stats before image: $statsBeforeImage")
            assertTrue("MoE runtime must stay ready after text turn", statsBeforeImage.ready)

            engine.resetPerformanceStats()
            engine.prefillImage(redImagePng())
            val imageOutput = collectPrompt(
                engine,
                "What is the dominant color of this image? Reply with one word.",
                32,
            )
            Log.i(TAG, "T0027 first-image output=${imageOutput.take(160)}")
            assertTrue("First-image output must not be empty", imageOutput.isNotBlank())
            val colorWords = listOf("red", "crimson", "scarlet", "红")
            assertTrue(
                "First-image response must identify the red image, got: $imageOutput",
                colorWords.any { imageOutput.contains(it, ignoreCase = true) },
            )

            val statsAfterImage = readMoeStats(engine)
            Log.i(TAG, "T0027 stats after first image: $statsAfterImage")
            assertTrue("Vision reload must leave the MoE runtime ready", statsAfterImage.ready)
            assertTrue(
                "Vision reload must keep a positive decode window, before=${statsBeforeImage.width} after=${statsAfterImage.width}",
                statsAfterImage.width > 0,
            )
            assertTrue(
                "Vision reload must not grow the decode window, before=${statsBeforeImage.width} after=${statsAfterImage.width}",
                statsAfterImage.width <= statsBeforeImage.width,
            )
            if (statsBeforeImage.width > 8) {
                assertTrue(
                    "Vision budget must reduce the decode window below the deferred baseline " +
                        "(before=${statsBeforeImage.width}, after=${statsAfterImage.width}, " +
                        "window_bytes=${statsAfterImage.windowBytes}, full_bytes=${statsAfterImage.fullBytes})",
                    statsAfterImage.width < statsBeforeImage.width,
                )
            }
            assertTrue(
                "Vision reload must report actual mapped window bytes, stats=$statsAfterImage",
                statsAfterImage.windowBytes > 0L,
            )
            // A standard window can own all its bytes directly. pool_bytes
            // counts only global chunks or fallback slabs.
            assertTrue("Invalid pool size: $statsAfterImage", statsAfterImage.poolBytes >= 0L)
            if (statsAfterImage.width < statsBeforeImage.width) {
                assertTrue(
                    "A narrower vision window must release bytes: $statsBeforeImage -> $statsAfterImage",
                    statsAfterImage.windowBytes < statsBeforeImage.windowBytes,
                )
            }

            val followUpText = collectPrompt(engine, "What is 2 + 2? Reply with one digit.", 16)
            Log.i(TAG, "T0027 text-after-image output=${followUpText.take(120)}")
            assertTrue("Post-image text output must not be empty", followUpText.isNotBlank())
            assertTrue("Post-image text generation must still answer 2+2=4, got: $followUpText", followUpText.contains("4"))
            val statsAfterText = readMoeStats(engine)
            Log.i(TAG, "T0027 stats after follow-up text: $statsAfterText")
            assertTrue("MoE runtime must stay ready after post-image text", statsAfterText.ready)

            // Wait until the pressure controller clock advances past any prior
            // handled timestamp, then issue one request that must reach the new
            // server worker. A missing rebind would time out (busy) and requeue.
            val handledBefore = readPressureHandledAtMs(engine)
            awaitCondition(PRESSURE_TIMEOUT_MS) {
                System.nanoTime() / 1_000_000L > handledBefore
            }
            val pressureBefore = MoeMemoryPressure.snapshot()
            MoeMemoryPressure.onLowMemory()
            awaitCondition(PRESSURE_TIMEOUT_MS) {
                val snap = MoeMemoryPressure.snapshot()
                snap.consumed > pressureBefore.consumed && snap.pending == null
            }
            // takeIfCurrent() increments consumed before the synchronous JNI
            // call. Queue a read on the same single-threaded owner so a busy
            // result cannot requeue the request after these assertions.
            withTimeout(PRESSURE_TIMEOUT_MS) { engine.readVisionEncodingMs() }
            val pressureAfter = MoeMemoryPressure.snapshot()
            assertEquals("Pressure owner changed during request", pressureBefore.epoch, pressureAfter.epoch)
            assertNull("Unexpected pending pressure request", pressureAfter.pending)
            Log.i(TAG, "T0027 pressure after rebind: $pressureAfter")
            assertEquals(
                "Pressure request must be consumed by the rebound worker without requeue",
                pressureBefore.requeued,
                pressureAfter.requeued,
            )
        } finally {
            runCatching { engine.unloadModel() }
                .onFailure { Log.w(TAG, "T0027 cleanup unload failed", it) }
            LlamaEngine.setElasticResizeEnabled(context, originalElastic)
            LlamaEngine.setSelectedModel(context, originalSelectedId)
        }
    }
}
