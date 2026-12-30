package com.mobiinfer.demo

import android.app.KeyguardManager
import android.content.SharedPreferences
import android.os.Build
import android.os.PowerManager
import android.util.Log
import android.view.WindowManager
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.capability.CapabilityBackend
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith

/** Opt in with expectModelId (real load) or expectStandardOnly (routing simulation). */
@RunWith(AndroidJUnit4::class)
class InstalledWeightRoutingTest {
    private val runner = InstrumentationRegistry.getInstrumentation()
    private val args = InstrumentationRegistry.getArguments()
    private val context get() = runner.targetContext

    @Test
    fun loadSelectedWeights() {
        assumeTrue("Requires an idle test install with selected weights", args.containsKey("expectModelId"))
        check(context.getSystemService(PowerManager::class.java)?.isInteractive == true &&
            context.getSystemService(KeyguardManager::class.java)?.isDeviceLocked == false)
        ActivityScenario.launch(DebugLogActivity::class.java).use { activity ->
            activity.onActivity { it.window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
            runBlocking { withTimeout(600_000L) { verifySelection() } }
        }
    }

    /** Simulate only disk presence. The device probe, planner and compatibility checks are real. */
    @Test
    fun routeStandardOnlyOnHexagon() {
        assumeTrue("Pass expectStandardOnly=GPU_VULKAN or CPU", args.containsKey("expectStandardOnly"))
        val expected = RuntimeBackend.valueOf(requireNotNull(args.getString("expectStandardOnly")))
        require(expected == RuntimeBackend.GPU_VULKAN || expected == RuntimeBackend.CPU)
        runBlocking { withTimeout(120_000L) { idleEngine() } }
        val live = requireNotNull(LlamaEngine.runtimeCapabilities)
        val probe = LlamaEngine.getActiveBackend()
        assertEquals(RuntimeBackend.NPU_HEXAGON, probe)
        assertEquals(probe, live.activeBackend)
        val primary = ModelInfo.DEFAULT_MODEL
        assertEquals("qwen4-35b-a3b-iq2-nl-g16", primary.id)
        val standard = primary.resolvedForBackend(RuntimeBackend.CPU)
        val originalRoute = LlamaEngine.backendFor(primary.id)
        val originalSelection = LlamaEngine.getSelectedModel(context)
        val routed = live.withInstalledWeights { RuntimeModelCompatibility.sameWeights(it, standard) }

        // Exercise the fresh-install default without changing the operator's saved selection.
        val empty = object : SharedPreferences by ModelPrefsStore.prefs(context) {
            override fun getString(key: String?, defValue: String?) = defValue
            override fun edit(): SharedPreferences.Editor = error("Routing must not write preferences")
        }
        fun checkRoute(runtime: RuntimeCapabilities, backend: RuntimeBackend) {
            assertEquals(probe, runtime.activeBackend)
            assertEquals(probe, runtime.backendFor(ModelInfo.DEFAULT_IMAGE_MODEL_ID))
            assertEquals(backend, runtime.backendFor(primary.id))
            val model = ModelPrefsStore.getSelectedModel(empty, probe, runtime)
            assertEquals(primary.resolvedForBackend(backend), model)
            val verdict = RuntimeModelCompatibility.evaluate(
                model, runtime, true, Build.VERSION.SDK_INT, Build.SUPPORTED_ABIS.firstOrNull().orEmpty(),
            )
            assertEquals(CapabilityBackend.fromWire(backend.name), verdict.selectedBackend)
        }
        checkRoute(routed, expected)
        val noVulkan = routed.copy(enabledMask = routed.enabledMask and CapabilityProbePolicy.VULKAN.inv())
        checkRoute(noVulkan, RuntimeBackend.CPU)
        val quarantine = RuntimeBackendQuarantine()
        quarantine.quarantine(RuntimeBackendQuarantine.Backend.VULKAN, "test")
        assertEquals(RuntimeBackend.CPU, routed.backendFor(primary.id, quarantine))
        assertEquals(live, LlamaEngine.runtimeCapabilities)
        assertEquals(probe, LlamaEngine.getActiveBackend())
        assertEquals(originalRoute, LlamaEngine.backendFor(primary.id))
        assertEquals(originalSelection, LlamaEngine.getSelectedModel(context))
        Log.i("WeightRouting", "simulatedStandardOnly=${primary.id} probe=$probe mask=${live.enabledMask} " +
            "planned=$expected masked=CPU quarantined=CPU original=$originalRoute")
    }

    private suspend fun idleEngine(): LlamaEngine {
        val engine = LlamaEngine.getInstance(context)
        LlamaEngine.awaitBackendProbed()
        val state = engine.state.first { it !is LlamaState.Initializing && it !is LlamaState.Uninitialized }
        if (state is LlamaState.Error) throw state.exception
        check(state is LlamaState.Initialized && !engine.isLocalApiUserExposed)
        return engine
    }

    private suspend fun verifySelection() {
        val engine = idleEngine()
        val probe = LlamaEngine.getActiveBackend()
        val model = LlamaEngine.getSelectedModel(context)
        val planned = model.requireActivation(context)
        assertEquals(args.getString("expectModelId"), model.id)
        assertEquals(args.getString("expectProbe"), probe.name)
        assertEquals(args.getString("expectPlanned"), planned.name)
        assertTrue(!model.isImage && !model.isTts && LlamaEngine.modelsExist(context, model))
        val projector = if (model.mmprojOptionalForInference) null else
            LlamaEngine.resolveEffectiveMmprojPath(context, model)
        try {
            engine.loadModel(LlamaEngine.modelPath(context, model), projector)
            val loaded = LlamaEngine.getLoadedBackend()
            Log.i("WeightRouting", "model=${model.effectiveDirName} probe=$probe planned=$planned loaded=$loaded")
            assertEquals(args.getString("expectLoaded") ?: planned.name, loaded?.name)
            assertTrue(LlamaEngine.hasLoadedWeights(model))
            assertEquals(model.expertsDirectory != null, engine.isLoadedModelHexagonMoe)
            val tokens = args.getString("tokens", "16").toInt().also { require(it in 2..4096) }
            val prompt = args.getString("prompt", "Explain cache prefetching in three sentences.")
            engine.setSystemPrompt("You are a helpful assistant.")
            var hasText = false
            engine.sendUserPrompt(prompt, tokens).collect { if (it.isNotBlank()) hasText = true }
            val decoded = engine.readPerformanceStatsSnapshot().decodeTokens
            Log.i("WeightRouting", "model=${model.id} decoded=$decoded requested=$tokens")
            assertTrue("Expected response text", hasText)
            val minimum = args.getString("minDecode", "1").toInt().also { require(it in 1..tokens) }
            assertTrue("Decoded $decoded tokens", decoded >= minimum)
        } finally {
            engine.unloadModel()
        }
        assertEquals(probe, LlamaEngine.getActiveBackend())
    }
}
