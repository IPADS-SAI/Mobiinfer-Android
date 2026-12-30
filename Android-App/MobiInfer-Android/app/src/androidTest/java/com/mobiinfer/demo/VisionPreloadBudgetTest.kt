package com.mobiinfer.demo

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.system.Os
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.ByteArrayOutputStream
import java.io.File
import java.lang.reflect.InvocationTargetException
import java.lang.reflect.Method

/**
 * T0026 / B06 (C14, C16): vision preload budget under setVisionPath.
 *
 * Runs only on a real device with the Hexagon NPU backend and a complete
 * multimodal MoE bundle installed by the app's normal download path. The test
 * never writes into the shared model directory: it stages symlinks and a test
 * runtime.json under the app's own cacheDir, and lets the existing LlamaEngine
 * / JNI / MoeRuntime code read the real experts directory read-only.
 *
 * The fast plan probes call the existing private JNI wrappers on LlamaEngine
 * (load / loadMmproj / unload) by reflection. This exercises the real
 * MoeRuntime constructor, moe_plan_memory(), setVisionPath(),
 * apply_vision_memory_budget(), apply_planned_window_envs() and ScopedEnvGuard
 * without mapping the multi-GB model. One full LlamaEngine load then verifies
 * the first image request and resource release through the public API.
 */
@RunWith(AndroidJUnit4::class)
class VisionPreloadBudgetTest {

    private lateinit var context: Context
    private lateinit var engine: LlamaEngine

    private data class ModelFixture(
        val model: ModelInfo,
        val realModelFile: File,
        val realMmprojFile: File,
        val expertsDir: File,
    )

    private data class StagedModel(
        val root: File,
        val modelFile: File,
        val mmprojFile: File,
        val expertsDir: File,
    )

    private data class PlanSnapshot(
        val decodeWindow: Int,
        val prefetch: String?,
        val prefetchDepth: Int,
        val refresh: String?,
        val layerWindows: String?,
        val chunkPaging: String?,
        val chunkSlots: String?,
        val k8Backings: String?,
    )

    private data class PlanProbe(val initial: PlanSnapshot, val final: PlanSnapshot)

    private data class SavedPrefs(
        val hasModelId: Boolean,
        val modelId: String?,
        val hasDefaultApplied: Boolean,
        val defaultApplied: String?,
        val hasBudgetMb: Boolean,
        val budgetMb: Int,
        val hasContextSize: Boolean,
        val contextSize: Int,
        val hasElastic: Boolean,
        val elastic: Boolean,
        val hasReloadPending: Boolean,
        val reloadPending: Boolean,
    )

    private companion object {
        const val TAG = "VisionPreloadBudgetTest"
        const val PROBE_CONTEXT_SIZE = 4096
        const val MIN_BUDGET_MB = 5200
        const val BUDGET_STEP_MB = 100

        val ENV_KEYS = listOf(
            "LLAMA_MOE_DECODE_WINDOW",
            "LLAMA_MOE_LOOKAHEAD_PREFETCH",
            "LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH",
            "LLAMA_MOE_PREFETCH_REFRESH",
            "LLAMA_MOE_LAYER_WINDOWS",
            "LLAMA_MOE_CHUNK_PAGING",
            "LLAMA_MOE_CHUNK_SLOTS",
            "LLAMA_MOE_K8_BACKINGS",
            "LLAMA_MOE_CHUNK_BUDGET_CHUNKS",
        )
    }

    // ------------------------------------------------------------------
    // Fixture and environment helpers
    // ------------------------------------------------------------------

    private fun requireFixture(): ModelFixture {
        context = InstrumentationRegistry.getInstrumentation().targetContext
        engine = LlamaEngine.getInstance(context)
        runBlocking {
            withTimeout(60_000L) { LlamaEngine.awaitBackendProbed() }
        }
        assumeTrue(
            "T0026 requires Hexagon NPU backend (active=${LlamaEngine.getActiveBackend()})",
            LlamaEngine.getActiveBackend() == RuntimeBackend.NPU_HEXAGON,
        )

        val requestedId = InstrumentationRegistry.getArguments()
            .getString("mobiinfer.test.modelId")
            ?.takeIf { it.isNotBlank() }
        val candidates = ModelInfo.AVAILABLE_MODELS.filter { m ->
            m.expertsDirectory != null &&
                m.mmprojFileName != null &&
                !m.isImage &&
                !m.isTextOnly &&
                (requestedId == null || m.id == requestedId)
        }
        val model = candidates.firstOrNull { ModelStorage.modelsExist(context, it) }
        assumeTrue(
            "No complete multimodal MoE test weights installed on device " +
                "(modelId=${requestedId ?: "auto"}); install/select real weights or pass " +
                "mobiinfer.test.modelId, otherwise this test is skipped",
            model != null,
        )
        val chosen = model!!
        val modelDir = File(LlamaEngine.modelDirFor(context, chosen))
        val realModel = File(modelDir, chosen.ggufFileName)
        val realMmproj = File(modelDir, chosen.mmprojFileName!!)
        val expertsDir = File(modelDir, chosen.expertsDirectory!!)
        assertTrue("model weights missing: ${realModel.name}", realModel.isFile && realModel.canRead())
        assertTrue("mmproj weights missing: ${realMmproj.name}", realMmproj.isFile && realMmproj.canRead())
        assertNotNull("experts dir missing: ${expertsDir.name}", expertsDir.takeIf { it.isDirectory })
        return ModelFixture(chosen, realModel, realMmproj, expertsDir)
    }

    private fun stageModel(fixture: ModelFixture, config: JSONObject, tag: String): StagedModel {
        val cacheRoot = File(context.cacheDir, "vision_preload_budget_test")
        val stageRoot = File(cacheRoot, "${tag}_${System.nanoTime()}")
        val canonicalCache = cacheRoot.canonicalFile
        val canonicalStage = stageRoot.canonicalFile
        assertTrue(
            "staging directory escaped app cache",
            canonicalStage.path.startsWith(canonicalCache.path + File.separator),
        )
        val modelDir = File(stageRoot, "model")
        assertTrue("cannot create staging model dir", modelDir.mkdirs())

        // Mirror only sibling GGUF symlinks (main model + optional draft) so
        // MoeRuntime's directory scan sees the same basenames as the real
        // bundle without copying or modifying the shared weights.
        val realParent = fixture.realModelFile.parentFile
            ?: throw AssertionError("model file has no parent: ${fixture.realModelFile}")
        realParent.listFiles()
            ?.filter { it.isFile && it.name.endsWith(".gguf") }
            ?.forEach { source ->
                symlink(source, File(modelDir, source.name))
            }
        val stagedModel = File(modelDir, fixture.realModelFile.name)
        assertTrue("staged model symlink missing", stagedModel.isFile && stagedModel.canRead())

        val stagedMmproj = File(stageRoot, fixture.realMmprojFile.name)
        if (!stagedMmproj.exists()) {
            symlink(fixture.realMmprojFile, stagedMmproj)
        }
        assertTrue("staged mmproj symlink missing", stagedMmproj.isFile && stagedMmproj.canRead())

        writeRuntimeConfig(modelDir, config)
        return StagedModel(stageRoot, stagedModel, stagedMmproj, fixture.expertsDir)
    }

    private fun writeRuntimeConfig(modelDir: File, config: JSONObject) {
        val configFile = File(modelDir, "runtime.json")
        configFile.writeText(config.toString())
    }

    private fun baseConfig(): JSONObject = JSONObject()
        .put("eager_mmproj", true)
        .put("refresh", 1)
        .put("ready", 1)
        .put("kvsnap", false)

    private fun cleanupStage(staged: StagedModel?) {
        if (staged == null) return
        val cacheRoot = File(context.cacheDir, "vision_preload_budget_test").canonicalFile
        val root = staged.root.canonicalFile
        if (root.path.startsWith(cacheRoot.path + File.separator)) {
            root.deleteRecursively()
        }
    }

    private fun symlink(target: File, link: File) {
        if (link.exists()) link.delete()
        try {
            Os.symlink(target.canonicalPath, link.absolutePath)
        } catch (e: Throwable) {
            throw AssertionError("Cannot symlink ${target.name} into staging dir: ${e.message}", e)
        }
    }

    private fun prefs() = context.getSharedPreferences(ModelPrefsStore.PREFS_NAME, Context.MODE_PRIVATE)

    private fun savePrefs(): SavedPrefs {
        val p = prefs()
        return SavedPrefs(
            hasModelId = p.contains(ModelPrefsStore.KEY_SELECTED_MODEL),
            modelId = p.getString(ModelPrefsStore.KEY_SELECTED_MODEL, null),
            hasDefaultApplied = p.contains(ModelPrefsStore.KEY_DEFAULT_MODEL_APPLIED),
            defaultApplied = p.getString(ModelPrefsStore.KEY_DEFAULT_MODEL_APPLIED, null),
            hasBudgetMb = p.contains(ModelPrefsStore.KEY_MEMORY_BUDGET_MB),
            budgetMb = p.getInt(ModelPrefsStore.KEY_MEMORY_BUDGET_MB, LlamaEngine.DEFAULT_MEMORY_BUDGET_MB),
            hasContextSize = p.contains(ModelPrefsStore.KEY_CONTEXT_SIZE),
            contextSize = p.getInt(ModelPrefsStore.KEY_CONTEXT_SIZE, LlamaEngine.DEFAULT_CONTEXT_SIZE),
            hasElastic = p.contains(ModelPrefsStore.KEY_ELASTIC_RESIZE),
            elastic = p.getBoolean(ModelPrefsStore.KEY_ELASTIC_RESIZE, false),
            hasReloadPending = p.contains(ModelPrefsStore.KEY_RUNTIME_RELOAD),
            reloadPending = p.getBoolean(ModelPrefsStore.KEY_RUNTIME_RELOAD, false),
        )
    }

    private fun restorePrefs(saved: SavedPrefs) {
        val editor = prefs().edit()
        if (saved.hasModelId) editor.putString(ModelPrefsStore.KEY_SELECTED_MODEL, saved.modelId)
        else editor.remove(ModelPrefsStore.KEY_SELECTED_MODEL)
        if (saved.hasDefaultApplied) {
            editor.putString(ModelPrefsStore.KEY_DEFAULT_MODEL_APPLIED, saved.defaultApplied)
        } else {
            editor.remove(ModelPrefsStore.KEY_DEFAULT_MODEL_APPLIED)
        }
        if (saved.hasBudgetMb) editor.putInt(ModelPrefsStore.KEY_MEMORY_BUDGET_MB, saved.budgetMb)
        else editor.remove(ModelPrefsStore.KEY_MEMORY_BUDGET_MB)
        if (saved.hasContextSize) editor.putInt(ModelPrefsStore.KEY_CONTEXT_SIZE, saved.contextSize)
        else editor.remove(ModelPrefsStore.KEY_CONTEXT_SIZE)
        if (saved.hasElastic) editor.putBoolean(ModelPrefsStore.KEY_ELASTIC_RESIZE, saved.elastic)
        else editor.remove(ModelPrefsStore.KEY_ELASTIC_RESIZE)
        if (saved.hasReloadPending) editor.putBoolean(ModelPrefsStore.KEY_RUNTIME_RELOAD, saved.reloadPending)
        else editor.remove(ModelPrefsStore.KEY_RUNTIME_RELOAD)
        editor.apply()
    }

    private fun env(name: String): String? = try {
        Os.getenv(name)
    } catch (_: Throwable) {
        null
    }

    private fun envInt(name: String): Int = env(name)?.trim()?.toIntOrNull() ?: -1

    private fun setOsEnv(name: String, value: String) {
        try {
            Os.setenv(name, value, true)
        } catch (e: Throwable) {
            throw AssertionError("Os.setenv($name) failed: ${e.message}", e)
        }
    }

    private fun unsetOsEnv(name: String) {
        try {
            Os.unsetenv(name)
        } catch (e: Throwable) {
            throw AssertionError("Os.unsetenv($name) failed: ${e.message}", e)
        }
    }

    private fun captureEnv(): Map<String, String?> =
        ENV_KEYS.associateWith { env(it) }

    private fun restoreEnv(baseline: Map<String, String?>) {
        baseline.forEach { (name, value) ->
            if (value == null) unsetOsEnv(name) else setOsEnv(name, value)
        }
    }

    private fun assertEnvRestored(
        baseline: Map<String, String?>,
        message: String,
    ) {
        val current = captureEnv()
        assertEquals(message, baseline, current)
    }

    private fun capturePlan(): PlanSnapshot = PlanSnapshot(
        decodeWindow = envInt("LLAMA_MOE_DECODE_WINDOW"),
        prefetch = env("LLAMA_MOE_LOOKAHEAD_PREFETCH"),
        prefetchDepth = envInt("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"),
        refresh = env("LLAMA_MOE_PREFETCH_REFRESH"),
        layerWindows = env("LLAMA_MOE_LAYER_WINDOWS"),
        chunkPaging = env("LLAMA_MOE_CHUNK_PAGING"),
        chunkSlots = env("LLAMA_MOE_CHUNK_SLOTS"),
        k8Backings = env("LLAMA_MOE_K8_BACKINGS"),
    )

    // ------------------------------------------------------------------
    // Existing private JNI wrappers on LlamaEngine (no production changes)
    // ------------------------------------------------------------------

    private fun findNativeMethod(name: String, vararg paramTypes: Class<*>): Method {
        val method = LlamaEngine::class.java.declaredMethods.firstOrNull { m ->
            m.name == name && m.parameterTypes.contentEquals(paramTypes)
        } ?: throw AssertionError(
            "LlamaEngine native method '$name' with ${paramTypes.contentToString()} was not found",
        )
        method.isAccessible = true
        return method
    }

    private fun invokeNativeInt(name: String, vararg args: Any?): Int {
        val paramTypes = args.map { arg ->
            when (arg) {
                is Int -> Int::class.javaPrimitiveType!!
                is String -> String::class.java
                null -> String::class.java
                else -> arg.javaClass
            }
        }.toTypedArray()
        val method = findNativeMethod(name, *paramTypes)
        try {
            val value = method.invoke(engine, *args)
            return (value as? Int) ?: throw AssertionError("$name returned $value")
        } catch (e: InvocationTargetException) {
            throw AssertionError("$name threw ${e.targetException}", e.targetException)
        } catch (e: Throwable) {
            throw AssertionError("$name invoke failed: ${e.message}", e)
        }
    }

    private fun nativeUnload() {
        val method = findNativeMethod("unload", java.lang.Boolean.TYPE)
        val released = try {
            method.invoke(engine, false)
        } catch (e: InvocationTargetException) {
            throw AssertionError("unload threw ${e.targetException}", e.targetException)
        } catch (e: Throwable) {
            throw AssertionError("unload invoke failed: ${e.message}", e)
        }
        check(released == true) { "Native teardown failed or deferred" }
    }

    private fun lastErrorNative(): String = try {
        val method = findNativeMethod("lastErrorNative")
        method.invoke(engine) as? String ?: ""
    } catch (_: Throwable) {
        ""
    }

    private fun nativeMoeStatsJson(): String {
        val method = findNativeMethod("nativeMoeStats")
        return try {
            method.invoke(engine) as? String ?: ""
        } catch (e: InvocationTargetException) {
            throw AssertionError("nativeMoeStats threw ${e.targetException}", e.targetException)
        }
    }

    private fun nativeLoad(staged: StagedModel, budgetMb: Int, contextSize: Int): Int =
        invokeNativeInt(
            "load",
            staged.modelFile.absolutePath,
            staged.expertsDir.absolutePath,
            budgetMb,
            contextSize,
            RuntimeBackend.NPU_HEXAGON.nativeLoadCode,
        )

    private fun nativeLoadMmproj(path: String): Int = invokeNativeInt("loadMmproj", path, 9)

    // ------------------------------------------------------------------
    // Plan probes (fast: MoeRuntime ctor + setVisionPath, without start())
    // ------------------------------------------------------------------

    private fun probeInitialDepth(staged: StagedModel, budgetMb: Int, contextSize: Int): Int {
        var loaded = false
        try {
            val rc = nativeLoad(staged, budgetMb, contextSize)
            if (rc != 0) {
                throw AssertionError("native load failed rc=$rc: ${lastErrorNative()}")
            }
            loaded = true
            return capturePlan().prefetchDepth
        } finally {
            if (loaded) nativeUnload()
        }
    }

    private fun probePlans(
        staged: StagedModel,
        budgetMb: Int,
        contextSize: Int,
        mmprojPath: String = staged.mmprojFile.absolutePath,
    ): PlanProbe {
        var loaded = false
        try {
            val rc = nativeLoad(staged, budgetMb, contextSize)
            if (rc != 0) {
                throw AssertionError("native load failed rc=$rc: ${lastErrorNative()}")
            }
            loaded = true
            val initial = capturePlan()
            val rc2 = nativeLoadMmproj(mmprojPath)
            if (rc2 != 0) {
                throw AssertionError("native loadMmproj failed rc=$rc2: ${lastErrorNative()}")
            }
            val final = capturePlan()
            return PlanProbe(initial, final)
        } finally {
            if (loaded) nativeUnload()
        }
    }

    private fun maxBudgetMb(): Int {
        val max = (LlamaEngine.getMaxMemoryBudgetMb(context) / BUDGET_STEP_MB) * BUDGET_STEP_MB
        assertTrue("Device max memory budget $max MB is below minimum $MIN_BUDGET_MB MB", max >= MIN_BUDGET_MB)
        return max
    }

    /**
     * Find a 100-MB-budget where the text plan starts with prefetch > 0 and
     * the setVisionPath replan (with eager_mmproj + real mmproj size) crosses
     * into prefetch == 0, disables refresh, and shrinks the decode window.
     */
    private fun findCrossingBudget(
        staged: StagedModel,
        maxBudget: Int,
        contextSize: Int,
    ): Int {
        val maxWidthDepth = probeInitialDepth(staged, maxBudget, contextSize)
        assertTrue(
            "Expected initial text plan to keep prefetch enabled at max budget " +
                "$maxBudget MB, got depth=$maxWidthDepth; cannot verify drop-to-zero on this bundle",
            maxWidthDepth > 0,
        )

        var lo = MIN_BUDGET_MB / BUDGET_STEP_MB
        var hi = maxBudget / BUDGET_STEP_MB
        while (lo < hi) {
            val mid = (lo + hi) / 2
            val depth = probeInitialDepth(staged, mid * BUDGET_STEP_MB, contextSize)
            if (depth > 0) hi = mid else lo = mid + 1
        }
        val threshold = lo * BUDGET_STEP_MB
        for (i in 0..31) {
            val budget = threshold + i * BUDGET_STEP_MB
            if (budget > maxBudget) break
            val probe = probePlans(staged, budget, contextSize)
            val initialTotalWindow = probe.initial.decodeWindow + probe.initial.prefetchDepth
            val finalTotalWindow = probe.final.decodeWindow + probe.final.prefetchDepth
            if (probe.initial.prefetchDepth > 0 &&
                probe.final.prefetchDepth == 0 &&
                probe.final.prefetch == "0" &&
                probe.final.refresh == "0" &&
                probe.final.decodeWindow > 0 &&
                finalTotalWindow < initialTotalWindow
            ) {
                return budget
            }
        }
        throw AssertionError(
            "No budget between $threshold and $maxBudget MB produced " +
                "prefetch>0 -> prefetch=0 + refresh=0 + smaller window after setVisionPath",
        )
    }

    private fun makeTestPng(): ByteArray {
        val bitmap = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        try {
            bitmap.eraseColor(Color.rgb(32, 128, 192))
            val out = ByteArrayOutputStream()
            assertTrue("PNG encode failed", bitmap.compress(Bitmap.CompressFormat.PNG, 100, out))
            return out.toByteArray()
        } finally {
            bitmap.recycle()
        }
    }

    // ------------------------------------------------------------------
    // Tests
    // ------------------------------------------------------------------

    @Test
    fun visionPreloadConstrainedBudgetDropsPrefetchDisablesRefreshAndServesFirstImage() {
        val fixture = requireFixture()
        val baseline = captureEnv()
        val savedPrefs = savePrefs()
        var staged: StagedModel? = null
        var modelLoaded = false
        try {
            val config = baseConfig()
            staged = stageModel(fixture, config, "restricted_budget")
            val maxBudget = maxBudgetMb()
            val budget = findCrossingBudget(staged, maxBudget, PROBE_CONTEXT_SIZE)
            val expectedProbe = probePlans(staged, budget, PROBE_CONTEXT_SIZE)
            val initial = expectedProbe.initial
            val expectedFinal = expectedProbe.final
            assertTrue(
                "budget=$budget initial plan must keep prefetch enabled",
                initial.prefetchDepth > 0 && initial.refresh == "1",
            )
            assertEquals("vision plan must drop prefetch to zero", 0, expectedFinal.prefetchDepth)
            assertEquals("vision plan must disable lookahead prefetch", "0", expectedFinal.prefetch)
            assertEquals("vision plan must disable prefetch refresh", "0", expectedFinal.refresh)
            val initialTotalWindow = initial.decodeWindow + initial.prefetchDepth
            val finalTotalWindow = expectedFinal.decodeWindow + expectedFinal.prefetchDepth
            assertTrue(
                "vision plan must shrink total window ($initialTotalWindow -> $finalTotalWindow)",
                expectedFinal.decodeWindow > 0 && finalTotalWindow < initialTotalWindow,
            )
            assertTrue(
                "non-custom layer windows must be cleared by vision replan, got ${expectedFinal.layerWindows}",
                expectedFinal.layerWindows.isNullOrEmpty(),
            )
            assertEnvRestored(baseline, "plan probe must restore environment on unload")

            // Now load through the real public path with the same custom
            // isolated model directory and runtime.json, then serve one image.
            LlamaEngine.setSelectedModel(context, fixture.model.id)
            LlamaEngine.setMemoryBudgetMb(context, budget)
            LlamaEngine.setContextSize(context, PROBE_CONTEXT_SIZE)
            LlamaEngine.setElasticResizeEnabled(context, false)

            runBlocking {
                withTimeout(300_000L) {
                    engine.loadModel(staged.modelFile.absolutePath, staged.mmprojFile.absolutePath)
                }
            }
            modelLoaded = true
            assertTrue("engine must be ModelReady after loadModel", engine.isModelLoaded)
            assertTrue("engine must report vision support after loadMmproj", engine.isVisionSupported)

            assertEquals(
                "actual loaded runtime must keep lookahead prefetch depth at 0",
                "0",
                env("LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH"),
            )
            assertEquals("actual loaded runtime must disable lookahead prefetch", "0", env("LLAMA_MOE_LOOKAHEAD_PREFETCH"))
            assertEquals("actual loaded runtime must disable prefetch refresh", "0", env("LLAMA_MOE_PREFETCH_REFRESH"))
            assertEquals(
                "actual decode window must match the vision moe_plan_memory result",
                expectedFinal.decodeWindow.toString(),
                env("LLAMA_MOE_DECODE_WINDOW"),
            )
            assertTrue(
                "non-custom layer windows must stay cleared in the loaded runtime",
                env("LLAMA_MOE_LAYER_WINDOWS").isNullOrEmpty(),
            )

            val stats = JSONObject(nativeMoeStatsJson())
            assertTrue("native stats must report ready after load: $stats", stats.optBoolean("ready", false))
            assertEquals(
                "native layer window width must equal the vision plan decode window",
                expectedFinal.decodeWindow,
                stats.optInt("width", -1),
            )

            val imageBytes = makeTestPng()
            val output = StringBuilder()
            runBlocking {
                withTimeout(300_000L) {
                    engine.prefillImage(imageBytes)
                    engine.sendUserPrompt("What is in this image? Answer briefly.", 4)
                        .collect { chunk -> output.append(chunk) }
                }
            }
            assertTrue("first image request must produce output", output.isNotBlank())
            Log.i(
                TAG,
                "T0026 main budget=$budget initial=${initial.decodeWindow}/p${initial.prefetchDepth} " +
                    "final=${expectedFinal.decodeWindow}/p${expectedFinal.prefetchDepth} " +
                    "actualWidth=${stats.optInt("width", -1)} responseChars=${output.length}",
            )

            runBlocking { withTimeout(120_000L) { engine.unloadModel() } }
            modelLoaded = false
            assertFalse("engine must be unloaded", engine.isModelLoaded)
            assertFalse("vision support flag must be cleared on unload", engine.isVisionSupported)
            val statsAfter = JSONObject(nativeMoeStatsJson())
            assertFalse("native MoE runtime must be gone after unload: $statsAfter", statsAfter.optBoolean("ready", true))
            assertEquals("no_moe_runtime", statsAfter.optString("reason"))
            assertEnvRestored(baseline, "unload must release and restore all MoE environment variables")
        } finally {
            if (modelLoaded) {
                runCatching { runBlocking { withTimeout(120_000L) { engine.unloadModel() } } }
            }
            runCatching { nativeUnload() }
            if (::context.isInitialized) {
                restorePrefs(savedPrefs)
                cleanupStage(staged)
                restoreEnv(baseline)
            }
        }
    }

    @Test
    fun customCacheOverrideSkipsVisionBudgetReplan() {
        val fixture = requireFixture()
        val baseline = captureEnv()
        var staged: StagedModel? = null
        try {
            val customCacheSlots = 32
            val config = baseConfig().put("cache_slots", customCacheSlots)
            staged = stageModel(fixture, config, "custom_cache_override")
            val probe = probePlans(staged, maxBudgetMb(), PROBE_CONTEXT_SIZE)
            assertTrue(
                "setup needs prefetch enabled so the override check is meaningful",
                probe.initial.prefetchDepth > 0 && probe.initial.refresh == "1",
            )
            assertEquals(
                "custom cache_slots must be honored in the text plan",
                customCacheSlots,
                probe.initial.decodeWindow,
            )
            assertEquals(
                "setVisionPath must not replan when custom cache/prefetch override is set",
                probe.initial,
                probe.final,
            )
            Log.i(
                TAG,
                "T0026 custom_cache_override W=${probe.initial.decodeWindow} " +
                    "p=${probe.initial.prefetchDepth} refresh=${probe.initial.refresh} preserved=true",
            )
            assertEnvRestored(baseline, "custom cache override unload must restore environment")
        } finally {
            runCatching { nativeUnload() }
            if (::context.isInitialized) {
                cleanupStage(staged)
                restoreEnv(baseline)
            }
        }
    }

    @Test
    fun explicitLayerWindowsAreRetainedAcrossVisionReplan() {
        val fixture = requireFixture()
        val baseline = captureEnv()
        var staged: StagedModel? = null
        try {
            val customWindows = "0:16,1:16,2:16,3:16"
            val config = baseConfig().put("layer_windows", customWindows)
            staged = stageModel(fixture, config, "explicit_layer_windows")
            val maxBudget = maxBudgetMb()
            val budget = findCrossingBudget(staged, maxBudget, PROBE_CONTEXT_SIZE)
            val probe = probePlans(staged, budget, PROBE_CONTEXT_SIZE)
            assertTrue(
                "initial plan must keep prefetch enabled",
                probe.initial.prefetchDepth > 0 && probe.initial.refresh == "1",
            )
            assertEquals("vision plan must drop prefetch to zero", 0, probe.final.prefetchDepth)
            assertEquals("vision plan must disable refresh", "0", probe.final.refresh)
            val initialTotalWindow = probe.initial.decodeWindow + probe.initial.prefetchDepth
            val finalTotalWindow = probe.final.decodeWindow + probe.final.prefetchDepth
            assertTrue(
                "vision plan must shrink total window ($initialTotalWindow -> $finalTotalWindow)",
                probe.final.decodeWindow > 0 && finalTotalWindow < initialTotalWindow,
            )
            assertEquals(
                "explicit layer_windows must be retained across vision budget replan",
                customWindows,
                probe.final.layerWindows,
            )
            Log.i(
                TAG,
                "T0026 explicit_layer_windows budget=$budget W=${probe.initial.decodeWindow}->" +
                    "${probe.final.decodeWindow} windows=${probe.final.layerWindows}",
            )
            assertEnvRestored(baseline, "explicit layer windows unload must restore environment")
        } finally {
            runCatching { nativeUnload() }
            if (::context.isInitialized) {
                cleanupStage(staged)
                restoreEnv(baseline)
            }
        }
    }

    @Test
    fun oversizedChunkLayoutFallsBackToStandardWindow() {
        val fixture = requireFixture()
        val baseline = captureEnv()
        var staged: StagedModel? = null
        val savedChunkSlots = env("LLAMA_MOE_CHUNK_SLOTS")
        val savedK8 = env("LLAMA_MOE_K8_BACKINGS")
        try {
            // First locate a constrained budget where the normal vision replan
            // would drop prefetch to zero.
            val plainConfig = baseConfig()
            val plainStage = stageModel(fixture, plainConfig, "chunk_budget_probe")
            val maxBudget = maxBudgetMb()
            val budget = try {
                findCrossingBudget(plainStage, maxBudget, PROBE_CONTEXT_SIZE)
            } finally {
                cleanupStage(plainStage)
            }

            val config = baseConfig().put("chunk_paging", true)
            staged = stageModel(fixture, config, "oversized_chunk_fallback")
            setOsEnv("LLAMA_MOE_CHUNK_SLOTS", "64")
            setOsEnv("LLAMA_MOE_K8_BACKINGS", "8")
            val loadBaseline = captureEnv()

            var loaded = false
            try {
                val rc = nativeLoad(staged, budget, PROBE_CONTEXT_SIZE)
                if (rc != 0) {
                    throw AssertionError("native load failed rc=$rc: ${lastErrorNative()}")
                }
                loaded = true
                val before = capturePlan()
                // Dual HTP splits the experts across two buffer types. The
                // runtime must reject paging at load, before the vision replan.
                val dualHtp = env("GGML_HEXAGON_DEVICES") == "2"
                if (dualHtp) {
                    assertEquals("dual HTP must disable chunk paging at load", "0", before.chunkPaging)
                    assertEquals("dual HTP must clear chunk slots", null, before.chunkSlots)
                    assertEquals("dual HTP must clear K8 backings", null, before.k8Backings)
                } else {
                    assertEquals("chunk_paging should start enabled", "1", before.chunkPaging)
                    assertEquals("explicit chunk slots should be visible before vision replan", "64", before.chunkSlots)
                    assertEquals("explicit k8 backings should be visible before vision replan", "8", before.k8Backings)
                }

                val rc2 = nativeLoadMmproj(staged.mmprojFile.absolutePath)
                if (rc2 != 0) {
                    throw AssertionError("native loadMmproj failed rc=$rc2: ${lastErrorNative()}")
                }
                val after = capturePlan()
                assertEquals(
                    "oversized explicit chunk layout must disable chunk_paging",
                    if (dualHtp) "0" else null,
                    after.chunkPaging,
                )
                assertEquals("oversized chunk layout must clear CHUNK_SLOTS", null, after.chunkSlots)
                assertEquals("oversized chunk layout must clear K8_BACKINGS", null, after.k8Backings)
                assertEquals("fallback must still drop prefetch to zero", 0, after.prefetchDepth)
                assertEquals("fallback must disable refresh", "0", after.refresh)
                assertTrue(
                    "fallback decode window must remain valid (before=${before.decodeWindow}, after=${after.decodeWindow})",
                    after.decodeWindow > 0,
                )
                Log.i(
                    TAG,
                    "T0026 chunk_fallback dualHtp=$dualHtp budget=$budget W=${before.decodeWindow}->" +
                        "${after.decodeWindow} chunk_paging=${after.chunkPaging}",
                )
            } finally {
                if (loaded) nativeUnload()
            }
            assertEnvRestored(loadBaseline, "chunk fallback unload must restore its input environment")
        } finally {
            runCatching { nativeUnload() }
            if (::context.isInitialized) {
                cleanupStage(staged)
                if (savedChunkSlots == null) unsetOsEnv("LLAMA_MOE_CHUNK_SLOTS") else setOsEnv("LLAMA_MOE_CHUNK_SLOTS", savedChunkSlots)
                if (savedK8 == null) unsetOsEnv("LLAMA_MOE_K8_BACKINGS") else setOsEnv("LLAMA_MOE_K8_BACKINGS", savedK8)
                restoreEnv(baseline)
            }
        }
    }

    @Test
    fun missingMmprojDoesNotApplyVisionBudgetReplan() {
        val fixture = requireFixture()
        val baseline = captureEnv()
        var staged: StagedModel? = null
        try {
            val config = baseConfig()
            staged = stageModel(fixture, config, "missing_mmproj_negative")
            val maxBudget = maxBudgetMb()
            val budget = findCrossingBudget(staged, maxBudget, PROBE_CONTEXT_SIZE)
            val missingPath = File(staged.root, "missing-mmproj.gguf").absolutePath
            val probe = probePlans(staged, budget, PROBE_CONTEXT_SIZE, mmprojPath = missingPath)
            assertTrue(
                "initial plan must keep prefetch enabled so the negative check is meaningful",
                probe.initial.prefetchDepth > 0 && probe.initial.refresh == "1",
            )
            assertEquals(
                "missing mmproj must not alter the text budget plan",
                probe.initial,
                probe.final,
            )
            Log.i(
                TAG,
                "T0026 missing_mmproj_negative budget=$budget W=${probe.final.decodeWindow} " +
                    "p=${probe.final.prefetchDepth} refresh=${probe.final.refresh} unchanged=true",
            )
            assertEnvRestored(baseline, "missing mmproj unload must restore environment")
        } finally {
            runCatching { nativeUnload() }
            if (::context.isInitialized) {
                cleanupStage(staged)
                restoreEnv(baseline)
            }
        }
    }
}
