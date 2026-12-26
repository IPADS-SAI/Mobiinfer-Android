package com.mobiinfer.demo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicInteger

/**
 * T0045 / C14 + C17 device check for the first-image MoE vision reload path.
 *
 * Cancel between native milestones for the JNI reload or the server's
 * on-demand projector load. Retry a different image without unloading. It fails
 * if cancellation is observed only after normal completion or after output
 * callbacks, and fails unless the retry yields non-empty text.
 *
 * Requires a device with Hexagon NPU and an installed vision MoE bundle. When
 * the weights or accelerator are absent the test skips explicitly; it never
 * downloads or writes model weights.
 */
@RunWith(AndroidJUnit4::class)
class VisionReloadCancelTest {

    private data class VisionFixture(
        val model: ModelInfo,
        val modelPath: String,
        val mmprojPath: String,
    )

    private sealed class AttemptOutcome {
        data class Completed(val tokens: List<String>) : AttemptOutcome()
        data class Cancelled(
            val tokens: List<String>,
            val error: CancellationException,
        ) : AttemptOutcome()
        data class Failed(
            val tokens: List<String>,
            val error: Throwable,
        ) : AttemptOutcome()
    }

    private lateinit var context: Context
    private var engine: LlamaEngine? = null
    private var originalSelectedModelId: String? = null
    private var selectionChanged = false

    @Before
    fun setUp() {
        context = InstrumentationRegistry.getInstrumentation().targetContext
        originalSelectedModelId = LlamaEngine.getSelectedModel(context).id
    }

    @After
    fun tearDown() {
        val current = engine
        if (current != null) {
            runBlocking {
                runCatching { current.cancelGeneration() }
                runCatching { current.unloadModel() }
            }
        }
        if (selectionChanged) {
            originalSelectedModelId?.let { LlamaEngine.setSelectedModel(context, it) }
            selectionChanged = false
        }
    }

    @Test
    fun firstImageReloadCancelThenSameProcessRetryProducesOutput() = exerciseCancel(serverFirst = false)

    @Test
    fun cancelDuringLazyProjectorLoadThenRetryInSameProcess() = exerciseCancel(serverFirst = true)

    private fun exerciseCancel(serverFirst: Boolean) = runVisionChatCase(serverFirst) {
        val startMarker = if (serverFirst) LAZY_LOAD_START else RELOAD_START_MARKER
        val endMarker = if (serverFirst) LAZY_LOAD_READY else MMPROJ_LOAD_MARKER
        val e = LlamaEngine.getInstance(context)
        engine = e
        val initialState = withTimeout(ENGINE_INIT_TIMEOUT_MS) {
            e.state.first { it is LlamaState.Initialized || it is LlamaState.Error }
        }
        assertTrue(
            "Native engine failed to initialize: " +
                (initialState as? LlamaState.Error)?.exception?.message,
            initialState is LlamaState.Initialized,
        )
        LlamaEngine.awaitBackendProbed()
        val backend = LlamaEngine.getActiveBackend()
        assumeTrue(
            "Requires Hexagon NPU for the vision MoE reload path; active backend=$backend",
            backend == RuntimeBackend.NPU_HEXAGON,
        )

        // Prefer the selected model, then fall back to any installed vision MoE bundle.
        val fixture = findInstalledVisionFixture(backend)
        assumeTrue(
            "No installed Hexagon vision MoE weights found (selected=" +
                "${originalSelectedModelId}); skipping instead of downloading weights",
            fixture != null,
        )
        val f = fixture!!
        val runtimeConfig = File(f.modelPath).parentFile?.resolve("runtime.json")
        if (runtimeConfig != null && runtimeConfig.isFile) {
            assumeTrue(
                "T0045 requires deferred mmproj loading (runtime.json eager_mmproj=false)",
                !JSONObject(runtimeConfig.readText()).optBoolean("eager_mmproj", false),
            )
        }
        if (f.model.id != originalSelectedModelId) {
            LlamaEngine.setSelectedModel(context, f.model.id)
            selectionChanged = true
        }

        if (e.state.value is LlamaState.ModelReady) {
            withTimeout(UNLOAD_TIMEOUT_MS) { e.unloadModel() }
        }
        withTimeout(LOAD_TIMEOUT_MS) {
            e.loadModel(f.modelPath, f.mmprojPath)
        }
        assertTrue("Model load must leave the engine ready", e.state.value is LlamaState.ModelReady)
        assertTrue("Vision projector must be advertised after load", e.isVisionSupported)

        e.setSystemPrompt("You are a concise vision assistant. Reply in one short sentence.")
        assertTrue("Engine must be ready after system prompt", e.state.value is LlamaState.ModelReady)

        val observedStates = CopyOnWriteArrayList<String>()
        val progressUpdates = AtomicInteger(0)
        val stateObserver = launch(Dispatchers.Default, start = CoroutineStart.UNDISPATCHED) {
            e.state.collect { state -> observedStates += state.javaClass.simpleName }
        }
        val progressObserver = launch(Dispatchers.Default, start = CoroutineStart.UNDISPATCHED) {
            e.prefillProgress.collect { progress ->
                if (progress != null) progressUpdates.incrementAndGet()
            }
        }

        var firstTokens: List<String> = emptyList()
        var retryTokens: List<String> = emptyList()
        var retryText = ""
        var cancelBefore: LlamaState? = null
        var cancelAfter: LlamaState? = null
        var pressureBefore = MoeMemoryPressure.snapshot()
        var pressureAfterCancel = pressureBefore
        val attemptId = UUID.randomUUID().toString()
        val armMarker = "T0045 native reload observation armed $attemptId"
        val cancelMarker = "T0045 cancellation issued $attemptId"
        val reloadEvidence = CopyOnWriteArrayList<String>()
        val logReady = CompletableDeferred<Unit>()
        val cancelStates = CompletableDeferred<Pair<LlamaState, LlamaState>>()
        // Read only this app process. A unique marker gates capture, preserving
        // the system log buffer and excluding earlier model loads and test runs.
        val logcat = ProcessBuilder(
            "logcat", "-b", "main", "--pid", android.os.Process.myPid().toString(),
            "-v", "raw", "-T", "1", "minicpm-v:I", "$TAG:I", "*:S",
        ).redirectErrorStream(true).start()
        val logReader = launch(Dispatchers.IO) {
            var armed = false
            try {
                logcat.inputStream.bufferedReader().useLines { lines ->
                    lines.forEach { line ->
                        if (line == armMarker) {
                            armed = true
                            logReady.complete(Unit)
                        } else if (armed && line.contains(startMarker)) {
                            reloadEvidence += line
                            // Record cancellation in the same log stream to
                            // distinguish it from a late post-load callback.
                            if (!cancelStates.isCompleted) {
                                val before = e.state.value
                                e.cancelGeneration()
                                val after = e.state.value
                                Log.i(TAG, cancelMarker)
                                cancelStates.complete(before to after)
                            }
                        } else if (armed &&
                            (line == cancelMarker || line.contains(endMarker))) {
                            reloadEvidence += line
                        }
                    }
                }
            } catch (error: IOException) {
                if (isActive) throw error
            }
        }
        try {
            // Attach the image. Native vision work starts with the next prompt.
            e.prefillImage(makePngBytes(32, 32, Color.RED))
            assertTrue(
                "Engine must be ready after first image prefill",
                e.state.value is LlamaState.ModelReady,
            )

            withTimeout(LOG_OBSERVATION_TIMEOUT_MS) {
                // Repeating only this test marker covers logcat startup races.
                while (!logReady.isCompleted) {
                    Log.i(TAG, armMarker)
                    delay(25L)
                }
                logReady.await()
            }

            pressureBefore = MoeMemoryPressure.snapshot()
            val firstDeferred = async(Dispatchers.IO) {
                collectAttempt(e, "Describe the image briefly.", predictLength = 8)
            }
            val firstOutcome = withTimeout(FIRST_ATTEMPT_TIMEOUT_MS) { firstDeferred.await() }

            if (!cancelStates.isCompleted) {
                fail("First attempt ended without observing native reload and cancellation: $firstOutcome")
            }
            val (before, after) = cancelStates.await()
            withTimeout(LOG_OBSERVATION_TIMEOUT_MS) {
                while (!reloadEvidence.contains(cancelMarker) ||
                    reloadEvidence.none { it.contains(endMarker) }) {
                    delay(10L)
                }
            }
            val startIndex = reloadEvidence.indexOfFirst { it.contains(startMarker) }
            val cancelIndex = reloadEvidence.indexOf(cancelMarker)
            val loadIndex = reloadEvidence.indexOfFirst { it.contains(endMarker) }
            assertTrue(
                "Cancellation must fall between $startMarker and $endMarker. Observed $reloadEvidence",
                startIndex >= 0 && cancelIndex > startIndex && loadIndex > cancelIndex &&
                    reloadEvidence.count { it.contains(startMarker) } == 1,
            )
            cancelBefore = before
            cancelAfter = after
            pressureAfterCancel = MoeMemoryPressure.snapshot()

            val expectedState = if (serverFirst) LlamaState.Generating else LlamaState.ProcessingUserPrompt
            assertTrue(
                "Cancel requested outside the expected phase ($before instead of $expectedState)",
                before === expectedState,
            )
            // The server's stream job may already have unwound by the time cancelGeneration returns.
            assertTrue(
                "Unexpected state after cancellation: $after",
                after === expectedState || (serverFirst && after is LlamaState.ModelReady),
            )

            when (val outcome = firstOutcome) {
                is AttemptOutcome.Completed -> fail(
                    "First attempt completed normally with ${outcome.tokens.size} token " +
                        "callbacks; normal completion must not be counted as cancellation",
                )
                is AttemptOutcome.Failed -> throw AssertionError(
                    "First attempt failed instead of cancelling: ${outcome.error}",
                    outcome.error,
                )
                is AttemptOutcome.Cancelled -> {
                    firstTokens = outcome.tokens
                    assertTrue(
                        "Cancelled attempt emitted ${outcome.tokens.size} token callbacks " +
                            "before cleanup; expected cancel during the reload, before decode",
                        outcome.tokens.isEmpty(),
                    )
                }
            }
            assertTrue(
                "Engine must return to ModelReady immediately after cancellation cleanup " +
                    "(state=${e.state.value.javaClass.simpleName})",
                e.state.value is LlamaState.ModelReady,
            )

            val cancelSummary =
                "T0045 cancel milestone: model=${f.model.id} " +
                    "cancelState=${cancelBefore?.javaClass?.simpleName}->" +
                    "${cancelAfter?.javaClass?.simpleName} " +
                    "observedStates=$observedStates " +
                    "firstTokenCallbacks=${firstTokens.size} " +
                    "pressureBefore=$pressureBefore pressureAfterCancel=$pressureAfterCancel " +
                    "progressUpdates=${progressUpdates.get()} nativeReloadEvidence=$reloadEvidence"
            Log.i(TAG, cancelSummary)
            CriticalLog.log("test", cancelSummary)

            // Same process, same loaded engine/context: send another image without
            // unloading. The cancelled attempt must not poison the next request.
            e.prefillImage(makePngBytes(32, 32, Color.BLUE))
            val retryOutcome = withTimeout(RETRY_TIMEOUT_MS) {
                collectAttempt(e, "What color is this image? Reply with one word.", predictLength = 16)
            }
            when (val outcome = retryOutcome) {
                is AttemptOutcome.Cancelled -> fail(
                    "Retry was cancelled instead of completing: ${outcome.error}",
                )
                is AttemptOutcome.Failed -> throw AssertionError(
                    "Retry failed after cancellation: ${outcome.error}",
                    outcome.error,
                )
                is AttemptOutcome.Completed -> {
                    retryTokens = outcome.tokens
                    retryText = outcome.tokens.joinToString("").trim()
                    assertTrue(
                        "Retry token callbacks must be non-empty",
                        outcome.tokens.isNotEmpty(),
                    )
                    assertTrue(
                        "Retry must describe the new blue image, got: $retryText",
                        retryText.contains("blue", ignoreCase = true) || retryText.contains("蓝"),
                    )
                }
            }
            assertVisionChatRoute(e, serverFirst)
            assertTrue(
                "Engine must be ModelReady after successful retry",
                e.state.value is LlamaState.ModelReady,
            )
            assertTrue(
                "Retry must not leave the engine in ProcessingUserPrompt",
                e.state.value !is LlamaState.ProcessingUserPrompt,
            )

            val successSummary =
                "T0045 retry success: model=${f.model.id} " +
                    "observedStates=$observedStates progressUpdates=${progressUpdates.get()} " +
                    "firstTokenCallbacks=${firstTokens.size} retryTokenCallbacks=${retryTokens.size} " +
                    "retryChars=${retryText.length} retryText=" +
                    retryText.take(120).replace('\n', ' ') +
                    " pressureAfterCancel=$pressureAfterCancel " +
                    "pressureAfterRetry=${MoeMemoryPressure.snapshot()}"
            Log.i(TAG, successSummary)
            CriticalLog.log("test", successSummary)
        } finally {
            logReader.cancel()
            logcat.destroy()
            if (!logcat.waitFor(LOG_STOP_TIMEOUT_MS, TimeUnit.MILLISECONDS)) {
                logcat.destroyForcibly()
            }
            runCatching { logcat.inputStream.close() }
            stateObserver.cancel()
            progressObserver.cancel()
        }
    }

    private suspend fun collectAttempt(
        engine: LlamaEngine,
        prompt: String,
        predictLength: Int,
    ): AttemptOutcome {
        val tokens = ArrayList<String>()
        return try {
            engine.sendUserPrompt(prompt, predictLength).collect { token ->
                tokens.add(token)
            }
            AttemptOutcome.Completed(tokens.toList())
        } catch (e: CancellationException) {
            AttemptOutcome.Cancelled(tokens.toList(), e)
        } catch (e: Exception) {
            AttemptOutcome.Failed(tokens.toList(), e)
        }
    }

    private fun findInstalledVisionFixture(backend: RuntimeBackend): VisionFixture? {
        val selected = LlamaEngine.getSelectedModel(context)
        val ordered = buildList {
            add(selected)
            ModelInfo.AVAILABLE_MODELS.forEach { if (it.id != selected.id) add(it) }
        }
        return ordered.asSequence()
            .filter { model ->
                !model.isImage &&
                    !model.isTextOnly &&
                    model.mmprojFileName != null &&
                    model.expertsDirectory != null &&
                    model.isSupportedOn(backend)
            }
            .mapNotNull { model ->
                if (!LlamaEngine.modelsExist(context, model)) return@mapNotNull null
                val modelPath = LlamaEngine.modelPath(context, model)
                val mmprojPath = ModelStorage.mmprojPath(context, model) ?: return@mapNotNull null
                if (!File(modelPath).isFile || File(modelPath).length() <= 0L) return@mapNotNull null
                if (!File(mmprojPath).isFile || File(mmprojPath).length() <= 0L) return@mapNotNull null
                VisionFixture(model, modelPath, mmprojPath)
            }
            .firstOrNull()
    }

    private fun makePngBytes(width: Int, height: Int, color: Int): ByteArray {
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        try {
            bitmap.eraseColor(color)
            val out = ByteArrayOutputStream()
            check(bitmap.compress(Bitmap.CompressFormat.PNG, 100, out)) {
                "Could not encode in-memory test PNG"
            }
            return out.toByteArray()
        } finally {
            bitmap.recycle()
        }
    }

    private companion object {
        const val TAG = "VisionReloadCancelTest"
        const val ENGINE_INIT_TIMEOUT_MS = 60_000L
        const val LOAD_TIMEOUT_MS = 300_000L
        const val UNLOAD_TIMEOUT_MS = 120_000L
        const val FIRST_ATTEMPT_TIMEOUT_MS = 300_000L
        const val RETRY_TIMEOUT_MS = 300_000L
        const val LOG_OBSERVATION_TIMEOUT_MS = 10_000L
        const val LOG_STOP_TIMEOUT_MS = 3_000L
        const val LAZY_LOAD_START = "clip_model_loader: has vision encoder"
        const val LAZY_LOAD_READY = "MoE runtime: lazy mmproj ready on demand"
        const val RELOAD_START_MARKER =
            "MoE runtime: first image: switching to vision runtime; preserving chat history"
        const val MMPROJ_LOAD_MARKER = "MoE runtime: mmproj: loading"
    }
}
