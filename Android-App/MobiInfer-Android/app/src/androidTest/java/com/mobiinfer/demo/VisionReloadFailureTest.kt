// T0028 · B06 · recovery after a missing vision resource (C14/C17).
//
// Standalone instrumentation command from the Android app module root
// (Android-App/MobiInfer-Android):
//   ./gradlew :app:connectedDebugAndroidTest \
//     -Pandroid.testInstrumentationRunnerArguments.class=com.mobiinfer.demo.VisionReloadFailureTest
//
// The test uses the production LlamaEngine/MoeRuntime/JNI path. It skips via
// JUnit Assume when no installed vision model (GGUF + mmproj and required
// expert files) is available with the Hexagon backend. It never writes to the shared
// model directory; isolated preferences/cache live in a test namespace and
// are cleared after the run.

package com.mobiinfer.demo

import android.content.Context
import android.content.ContextWrapper
import android.content.SharedPreferences
import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList

@RunWith(AndroidJUnit4::class)
class VisionReloadFailureTest {
    companion object {
        private const val TAG = "VisionReloadFailureTest"
        private const val TEST_PREFS_NAME = "t0028_vision_reload_prefs"
        private const val TEST_CACHE_DIR_NAME = "t0028_vision_reload"
        private const val INIT_TIMEOUT_MS = 60_000L
        private const val LOAD_TIMEOUT_MS = 360_000L
        private const val GENERATE_TIMEOUT_MS = 180_000L
        private const val CALLBACK_TIMEOUT_MS = 5_000L
        private const val CLEANUP_TIMEOUT_MS = 30_000L
    }

    /**
     * Isolates preference reads/writes and LlamaEngine's native cache directory
     * while keeping filesDir pointed at the app's shared model storage so the
     * test can read installed weights without copying or modifying them.
     */
    private class IsolatedTestContext(
        base: Context,
        private val testPrefsName: String,
        private val testCacheDir: File,
    ) : ContextWrapper(base) {
        // LlamaEngine stores the application context. Preserve the isolated
        // preferences and cache when the singleton normalizes its argument.
        override fun getApplicationContext(): Context = this

        override fun getSharedPreferences(name: String?, mode: Int): SharedPreferences {
            val mapped = if (name == ModelPrefsStore.PREFS_NAME) testPrefsName else name
            return super.getSharedPreferences(mapped, mode)
        }

        override fun getCacheDir(): File = testCacheDir
    }

    private lateinit var targetContext: Context
    private lateinit var isolatedContext: Context
    private lateinit var testCacheDir: File
    private lateinit var testPrefsName: String
    private lateinit var engine: LlamaEngine
    private lateinit var collectorScope: CoroutineScope
    private val observedStates = CopyOnWriteArrayList<LlamaState>()
    private val failureStateSeen = CompletableDeferred<Unit>()
    private val modelReadySeen = CompletableDeferred<Unit>()

    @Before
    fun setUp() {
        targetContext = InstrumentationRegistry.getInstrumentation().targetContext
        val runId = System.nanoTime().toString()
        testPrefsName = "${TEST_PREFS_NAME}_$runId"
        testCacheDir = File(targetContext.cacheDir, "${TEST_CACHE_DIR_NAME}_$runId").apply {
            check(mkdirs()) { "Cannot create isolated cache directory: $absolutePath" }
        }
        isolatedContext = IsolatedTestContext(targetContext, testPrefsName, testCacheDir)
    }

    @After
    fun tearDown() {
        val cleanupFailure = runCatching {
            if (::engine.isInitialized) {
                // Only acquireIsolatedEngine assigns this field. A skipped test
                // never takes ownership of another test's or the app's engine.
                try {
                    if (engine.state.value is LlamaState.ModelReady ||
                        engine.state.value is LlamaState.Error
                    ) {
                        runBlocking {
                            withTimeout(CLEANUP_TIMEOUT_MS) { engine.unloadModel() }
                        }
                    }
                } finally {
                    engine.destroy()
                    // destroy() queues native teardown on the shared dispatcher.
                    runBlocking {
                        withTimeout(CLEANUP_TIMEOUT_MS) {
                            engine.state.first { it is LlamaState.Uninitialized }
                        }
                    }
                }
            }
        }.exceptionOrNull()
        if (::collectorScope.isInitialized) collectorScope.cancel()
        // A native timeout requires an app restart. Keep its private test files
        // available if cleanup failed instead of removing files still in use.
        if (cleanupFailure == null) {
            if (::targetContext.isInitialized && ::testPrefsName.isInitialized) {
                assertTrue(
                    "Cannot remove isolated test preferences",
                    targetContext.deleteSharedPreferences(testPrefsName),
                )
            }
            if (::testCacheDir.isInitialized) {
                assertTrue("Cannot remove isolated cache directory", testCacheDir.deleteRecursively())
            }
        } else {
            throw AssertionError("Failed to clean up the isolated vision test engine", cleanupFailure)
        }
    }

    private fun acquireIsolatedEngine() {
        // Production deliberately has one engine per process. Reading its
        // private singleton in this instrumentation test avoids constructing a
        // second native engine or silently reusing a different Context.
        val instanceField = LlamaEngine::class.java.getDeclaredField("instance").apply {
            isAccessible = true
        }
        val existing = synchronized(LlamaEngine.Companion) {
            instanceField.get(null) as? LlamaEngine
        }
        if (existing != null) {
            assumeTrue(
                "Requires an unloaded, initialized engine; preserving the existing session " +
                    "in state ${existing.state.value.javaClass.simpleName}",
                existing.state.value is LlamaState.Initialized && LlamaEngine.loadedModelId == null,
            )
            // Release the singleton outside its monitor. Native teardown runs
            // on the same dispatcher as initialization of the next engine.
            existing.destroy()
        }
        synchronized(LlamaEngine.Companion) {
            assumeTrue(
                "Another engine was acquired while preparing this isolated test",
                instanceField.get(null) == null,
            )
            engine = LlamaEngine.getInstance(isolatedContext)
        }
        val contextField = LlamaEngine::class.java.getDeclaredField("context").apply {
            isAccessible = true
        }
        assertSame("Engine must retain the isolated test Context", isolatedContext, contextField.get(engine))
    }

    private fun installedVisionCandidates(backend: RuntimeBackend): List<ModelInfo> =
        ModelInfo.availableModelsFor(backend)
            .filter { it.mmprojFileName != null && it.expertsDirectory != null && !it.isImage && !it.isTts }
            .filter { model ->
                if (!ModelStorage.modelsExist(targetContext, model)) {
                    return@filter false
                }
                val gguf = File(ModelStorage.modelPath(targetContext, model))
                val mmproj = ModelStorage.mmprojPath(targetContext, model)?.let(::File)
                gguf.isFile && gguf.canRead() && gguf.length() > 0L &&
                    mmproj != null && mmproj.isFile && mmproj.canRead() && mmproj.length() > 0L
            }

    private suspend fun awaitInitialized() {
        val state = withTimeout(INIT_TIMEOUT_MS) {
            engine.state.first { it is LlamaState.Initialized || it is LlamaState.Error }
        }
        if (state is LlamaState.Error) {
            throw AssertionError(
                "Native engine initialization failed before the test: ${state.exception.message}",
                state.exception,
            )
        }
        assertTrue(
            "Engine must reach Initialized, got ${state.javaClass.simpleName}",
            state is LlamaState.Initialized,
        )
    }

    private fun stateLabel(state: LlamaState): String = when (state) {
        is LlamaState.Error -> "Error(${state.exception.message.orEmpty().take(120)})"
        else -> state.javaClass.simpleName
    }

    private fun createTestPng(): ByteArray {
        val bitmap = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        try {
            bitmap.eraseColor(Color.rgb(32, 128, 224))
            val out = ByteArrayOutputStream()
            assertTrue(
                "Failed to encode test PNG",
                bitmap.compress(Bitmap.CompressFormat.PNG, 100, out),
            )
            return out.toByteArray()
        } finally {
            bitmap.recycle()
        }
    }

    @Test
    fun missingVisionResourceFailsThenSameProcessRetryGeneratesImageAndText() {
        // Skip before native init when no vision weights are installed anywhere.
        val preinstalled = installedVisionCandidates(RuntimeBackend.NPU_HEXAGON)
        assumeTrue(
            "Requires installed vision MoE weights (GGUF + mmproj + experts) in app storage; none found",
            preinstalled.isNotEmpty(),
        )

        acquireIsolatedEngine()
        collectorScope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        collectorScope.launch {
            engine.state.collect { state ->
                observedStates += state
                if (state is LlamaState.Error) failureStateSeen.complete(Unit)
                if (state is LlamaState.ModelReady) modelReadySeen.complete(Unit)
            }
        }
        runBlocking { awaitInitialized() }

        val activeBackend = LlamaEngine.getActiveBackend()
        assumeTrue(
            "Requires Hexagon NPU for the vision MoE recovery path; active backend=$activeBackend",
            activeBackend.isHexagonNpu,
        )
        val compatible = installedVisionCandidates(activeBackend)
        assumeTrue(
            "Requires installed vision weights compatible with active backend $activeBackend",
            compatible.isNotEmpty(),
        )
        val candidate = compatible.first()

        // Configure only the isolated test preferences: selected vision model,
        // smallest slice cap for a fast deterministic first image.
        LlamaEngine.setSelectedModel(isolatedContext, candidate.id)
        LlamaEngine.setImageMaxSliceNumsPref(isolatedContext, 1)
        val selected = LlamaEngine.getSelectedModel(isolatedContext)
        assertEquals(
            "Isolated preference selection must resolve to the candidate model",
            candidate.id,
            selected.id,
        )
        val ggufPath = ModelStorage.modelPath(targetContext, selected)
        val mmprojPath = ModelStorage.mmprojPath(targetContext, selected)
        assertNotNull("Selected vision model must have an mmproj path", mmprojPath)
        assertTrue("Installed GGUF disappeared before load: $ggufPath", File(ggufPath).canRead())
        assertTrue("Installed mmproj disappeared before load: $mmprojPath", File(mmprojPath!!).canRead())

        // Missing vision resource lives in the isolated cache and never exists.
        val missingMmproj = File(isolatedContext.cacheDir, "missing-mmproj.gguf")
        if (missingMmproj.exists()) missingMmproj.delete()
        assertFalse("Missing-path fixture must not exist", missingMmproj.exists())

        val beforeLoadSnapshot = MoeMemoryPressure.snapshot()
        val loadFailure = runCatchingNonCancellation {
            runBlocking {
                withTimeout(LOAD_TIMEOUT_MS) {
                    engine.loadModel(ggufPath, missingMmproj.absolutePath)
                }
            }
        }.exceptionOrNull()
        assertNotNull("Load with a missing vision resource must fail", loadFailure)
        val failureMessage = loadFailure?.message.orEmpty()
        assertTrue(
            "Failure must identify missing vision weights, got: $failureMessage",
            failureMessage.contains("vision", ignoreCase = true) ||
                failureMessage.contains("mmproj", ignoreCase = true),
        )
        runBlocking {
            withTimeout(CALLBACK_TIMEOUT_MS) { failureStateSeen.await() }
        }

        // Record error state and resources released by LlamaEngine's catch path.
        val failedState = engine.state.value
        assertTrue(
            "Engine must enter Error after failed load, got ${stateLabel(failedState)}",
            failedState is LlamaState.Error,
        )
        val stateMessage = (failedState as LlamaState.Error).exception.message.orEmpty()
        assertTrue(
            "Error state must keep the vision failure message, got: $stateMessage",
            stateMessage.contains("vision", ignoreCase = true) ||
                stateMessage.contains("mmproj", ignoreCase = true),
        )
        assertNull("Failed load must clear loadedModelId", LlamaEngine.loadedModelId)
        assertFalse("Failed load must clear vision support flag", engine.isVisionSupported)
        assertFalse("Failed load must not leave the engine ready", engine.isReady)

        // LlamaEngine detaches the MemoryPressureController on failure: the
        // owner epoch advances and a pressure callback offered afterwards stays
        // queued (not consumed) until the next successful attach clears it.
        val afterFailureSnapshot = MoeMemoryPressure.snapshot()
        assertTrue(
            "Failed load must detach pressure owner and advance epoch",
            afterFailureSnapshot.epoch > beforeLoadSnapshot.epoch,
        )
        MoeMemoryPressure.onLowMemory()
        val staleCallbackSnapshot = MoeMemoryPressure.snapshot()
        assertNotNull(
            "Detached pressure owner must not consume a stale callback",
            staleCallbackSnapshot.pending,
        )
        assertEquals(
            "Detached pressure callback must still be counted as offered",
            afterFailureSnapshot.offered + 1L,
            staleCallbackSnapshot.offered,
        )
        assertEquals(
            "Detached pressure owner must not consume queued callbacks",
            afterFailureSnapshot.consumed,
            staleCallbackSnapshot.consumed,
        )
        Log.i(
            TAG,
            "failure_trigger=missing_mmproj error=${failureMessage.take(240)} " +
                "released_resources: isReady=${engine.isReady} " +
                "isVisionSupported=${engine.isVisionSupported} loadedModelId=${LlamaEngine.loadedModelId} " +
                "pressure_epoch=${beforeLoadSnapshot.epoch}->${afterFailureSnapshot.epoch} " +
                "offered=${beforeLoadSnapshot.offered}->${staleCallbackSnapshot.offered} " +
                "consumed=${beforeLoadSnapshot.consumed}->${staleCallbackSnapshot.consumed}",
        )

        // Negative generation checks: no stale vision context or text path may
        // run while the failed load left the engine in Error.
        val testPng = createTestPng()
        val prefillFailure = runCatching {
            runBlocking {
                withTimeout(GENERATE_TIMEOUT_MS) { engine.prefillImage(testPng) }
            }
        }.exceptionOrNull()
        assertNotNull("prefillImage must be rejected after failed vision load", prefillFailure)
        val promptFailure = runCatching {
            runBlocking {
                withTimeout(GENERATE_TIMEOUT_MS) {
                    engine.sendUserPrompt("Must not generate after failed load.", predictLength = 4)
                        .collect { }
                }
            }
        }.exceptionOrNull()
        assertNotNull("sendUserPrompt must be rejected while engine is in Error", promptFailure)
        assertTrue("Negative attempts must not change Error state", engine.state.value is LlamaState.Error)

        // Restore the valid vision path and retry in the same process/engine.
        runBlocking {
            withTimeout(LOAD_TIMEOUT_MS) {
                engine.loadModel(ggufPath, mmprojPath)
            }
        }
        assertTrue("Retry with valid mmproj must reach ModelReady", engine.isReady)
        assertTrue("Retry with valid mmproj must enable vision support", engine.isVisionSupported)
        assertEquals("Retry must populate loadedModelId", selected.id, LlamaEngine.loadedModelId)
        runBlocking {
            withTimeout(CALLBACK_TIMEOUT_MS) { modelReadySeen.await() }
        }

        val afterRecoverySnapshot = MoeMemoryPressure.snapshot()
        assertNull(
            "Successful retry must discard stale pending pressure callback",
            afterRecoverySnapshot.pending,
        )
        assertTrue(
            "Successful retry must advance pressure epoch again",
            afterRecoverySnapshot.epoch > staleCallbackSnapshot.epoch,
        )
        assertTrue(
            "Successful retry attach must count the cleared stale callback",
            afterRecoverySnapshot.clearedDuringLifecycle >
                staleCallbackSnapshot.clearedDuringLifecycle,
        )

        // Callback/state serialization must show the failed load was observed
        // before a second LoadingModel and final ModelReady.
        val errorIndex = observedStates.indexOfFirst { it is LlamaState.Error }
        val retryLoadingIndex = observedStates.indexOfLast { it is LlamaState.LoadingModel }
        val readyIndex = observedStates.indexOfLast { it is LlamaState.ModelReady }
        assertTrue("State callback list must contain Error", errorIndex >= 0)
        assertTrue("Second LoadingModel must follow Error", retryLoadingIndex > errorIndex)
        assertTrue("ModelReady must follow retry LoadingModel", readyIndex > retryLoadingIndex)
        assertTrue(
            "State callbacks must show both failed and retried loads",
            observedStates.count { it is LlamaState.LoadingModel } >= 2,
        )

        // First image turn: prefill the image and generate the following text.
        val firstTurnText = runBlocking {
            withTimeout(GENERATE_TIMEOUT_MS) {
                engine.prefillImage(testPng)
                assertTrue(
                    "Engine must remain vision-supported after first image prefill",
                    engine.isVisionSupported,
                )
                val out = StringBuilder()
                engine.sendUserPrompt("Describe this image in one short sentence.", predictLength = 24)
                    .collect { chunk -> out.append(chunk) }
                out.toString()
            }
        }
        assertTrue(
            "First image turn must generate non-empty text, got='$firstTurnText'",
            firstTurnText.trim().isNotEmpty(),
        )
        assertTrue("Engine must be ModelReady after first image turn", engine.isReady)
        assertEquals("First image turn must keep the model loaded", selected.id, LlamaEngine.loadedModelId)

        // Subsequent text-only turn in the same process/session.
        val followUpText = runBlocking {
            withTimeout(GENERATE_TIMEOUT_MS) {
                val out = StringBuilder()
                engine.sendUserPrompt("Now answer with one short sentence.", predictLength = 24)
                    .collect { chunk -> out.append(chunk) }
                out.toString()
            }
        }
        assertTrue(
            "Subsequent text turn must generate non-empty text, got='$followUpText'",
            followUpText.trim().isNotEmpty(),
        )
        assertTrue("Engine must remain ModelReady after text turn", engine.isReady)
        assertTrue("Vision support must remain loaded after text turn", engine.isVisionSupported)
        assertEquals("Text turn must keep the model loaded", selected.id, LlamaEngine.loadedModelId)

        Log.i(
            TAG,
            "state_callbacks=${observedStates.joinToString(" -> ") { stateLabel(it) }} " +
                "pressure_after_recovery=${afterRecoverySnapshot} " +
                "first_image_text_len=${firstTurnText.length} follow_up_text_len=${followUpText.length}",
        )
    }
}
