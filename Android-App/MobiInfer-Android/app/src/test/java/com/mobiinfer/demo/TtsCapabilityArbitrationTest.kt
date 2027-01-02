package com.mobiinfer.demo

import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class TtsCapabilityArbitrationTest {

    private val gib = 1024L * 1024L * 1024L

    private fun readyRuntime(
        ramBytes: Long = 16_000_000_000L,
        hyperOs: Boolean = false,
    ): RuntimeCapabilities {
        val hex = BackendCapability(
            status = CapabilityStatus.READY,
            rawArch = 81,
            selectedSkel = 81,
            nHvx = 6,
            nHmx = 1,
            smokeOps = listOf("ADD_F32_64x64"),
        )
        val vk = BackendCapability(
            status = CapabilityStatus.READY,
            apiVersion = 1L,
            smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
        )
        val profile = DeviceCapabilityProfile(
            cacheFingerprint = "tts-test-fp",
            sdkInt = 35,
            abi = "arm64-v8a",
            socModel = "SM8850",
            ramBytes = ramBytes,
            shippedSkels = listOf(79, 81),
        ).withBackends(mapOf(ProbeBackend.HEXAGON to hex, ProbeBackend.VULKAN to vk))
        return RuntimeCapabilities(
            profile = profile,
            enabledMask = CapabilityProbePolicy.readyMask(profile),
            activeBackend = RuntimeBackend.NPU_HEXAGON,
            temporaryFallback = false,
            retryHtpOnRestart = false,
            imageSkels = setOf(81),
            hyperOsDmaBufCapped = hyperOs,
        )
    }

    @Test
    fun healthyLoadSucceedsIsIdempotentAndClearsPriorFaults() = runBlocking {
        val faults = EngineCapabilityArbitrator.SessionFaultTracker()
        faults.record(EngineCapabilityArbitrator.EngineKind.TTS, "previous_transient_fault")
        var initCalls = 0
        var generateCalls = 0
        val engine = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime() },
            sessionFaults = faults,
            initOmni = { _, _ ->
                initCalls++
                true
            },
            generate = { _, _, _, _, _ ->
                generateCalls++
                true
            },
        )
        try {
            assertTrue(engine.loadModel())
            assertEquals(1, initCalls)
            assertTrue(engine.isLoaded)
            assertEquals(TtsState.Ready, engine.state.value)
            assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT, engine.lastArbitrationDecision?.status)
            assertTrue(faults.isEmpty())

            // Second loadModel while Ready is idempotent and never leaks a second native init.
            assertTrue(engine.loadModel())
            assertEquals(1, initCalls)

            assertTrue(engine.generate(text = "hello", outputPath = "/virtual/out.wav"))
            assertEquals(1, generateCalls)
            assertEquals(TtsState.Ready, engine.state.value)
        } finally {
            engine.destroy()
        }
    }

    @Test
    fun generationFailureLeavesLoadedModelAvailableForRetry() = runBlocking {
        var calls = 0
        val engine = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime() },
            generate = { _, _, _, _, _ -> ++calls > 1 },
        )
        try {
            assertTrue(engine.loadModel())
            assertFalse(engine.generate(text = "hello", outputPath = "out.wav"))
            assertTrue(engine.isLoaded)
            assertTrue(engine.state.value is TtsState.Error)
            assertTrue(engine.generate(text = "hello", outputPath = "out.wav"))
            assertEquals(2, calls)
            assertEquals(TtsState.Ready, engine.state.value)
        } finally {
            engine.destroy()
        }
    }

    @Test
    fun generationCancellationSignalsNativeAndRestoresReady() = runBlocking {
        var cancelCalls = 0
        lateinit var engine: TtsEngine
        lateinit var generation: Job
        engine = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime() },
            generate = { _, _, _, _, _ ->
                assertEquals(TtsState.Generating, engine.state.value)
                generation.cancel()
                engine.cancel()
                false
            },
            cancel = { cancelCalls++ },
        )
        try {
            assertTrue(engine.loadModel())
            generation = launch(start = CoroutineStart.LAZY) {
                engine.generate(text = "hello", outputPath = "out.wav")
            }
            generation.join()
            assertTrue(generation.isCancelled)
            assertEquals(TtsState.Ready, engine.state.value)
            engine.cancel()
            assertEquals(1, cancelCalls)
        } finally {
            engine.destroy()
        }
    }

    @Test
    fun hardAbiSdkAndLowRamTierBlockBeforeNativeInit() = runBlocking {
        val q = RuntimeBackendQuarantine()
        val faults = EngineCapabilityArbitrator.SessionFaultTracker()
        var initCalls = 0

        val badAbi = TtsEngine.createForTest(
            abi = { "x86_64" },
            quarantine = q,
            sessionFaults = faults,
            initOmni = { _, _ -> initCalls++; true },
        )
        try {
            assertFalse(badAbi.loadModel())
            assertEquals(0, initCalls)
            assertFalse(badAbi.isLoaded)
            val err = badAbi.state.value as TtsState.Error
            assertTrue(err.exception is TtsArbitrationException)
            assertEquals(
                R.string.model_activation_unsupported,
                TtsActivity.resolveArbitrationFeedbackRes((err.exception as TtsArbitrationException).decision),
            )
            // TTS rejection must never pollute Hexagon/Vulkan quarantine.
            assertTrue(q.isEmpty())
            assertNotNull(faults.activeFault(EngineCapabilityArbitrator.EngineKind.TTS))
        } finally {
            badAbi.destroy()
        }

        val lowRam = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime(ramBytes = 6_000_000_000L) },
            quarantine = q,
            sessionFaults = faults,
            initOmni = { _, _ -> initCalls++; true },
        )
        try {
            assertFalse(lowRam.loadModel())
            assertEquals(0, initCalls)
            assertFalse(lowRam.isLoaded)
            assertEquals(
                EngineCapabilityArbitrator.ArbitrationReason.RAM_TIER_TOO_LOW,
                lowRam.lastArbitrationDecision?.primaryReason,
            )
            assertEquals(
                R.string.model_activation_large_weights,
                TtsActivity.resolveArbitrationFeedbackRes(lowRam.lastArbitrationDecision),
            )
        } finally {
            lowRam.destroy()
        }
    }

    @Test
    fun evictsIdlePeerStackBeforeLoadAndRevalidatesLiveMemory() = runBlocking {
        val evictedBatches = mutableListOf<Set<EngineCapabilityArbitrator.PeerStack>>()
        var stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true, imageLoaded = true)
        var memory = EngineCapabilityArbitrator.LiveMemorySignal(availableRamBytes = 1L * gib, lowMemory = true)
        var initCalls = 0

        val engine = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime(ramBytes = 12_000_000_000L, hyperOs = true) },
            memorySignal = { memory },
            activeStacks = { stacks },
            evictIdlePeers = { targets ->
                evictedBatches += targets
                stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot()
                memory = EngineCapabilityArbitrator.LiveMemorySignal(availableRamBytes = 4L * gib, lowMemory = false)
                true
            },
            initOmni = { _, _ -> initCalls++; true },
        )
        try {
            assertTrue(engine.loadModel())
            assertEquals(
                listOf(setOf(EngineCapabilityArbitrator.PeerStack.LLM, EngineCapabilityArbitrator.PeerStack.IMAGE)),
                evictedBatches,
            )
            assertEquals(1, initCalls)
            assertTrue(engine.isLoaded)
            assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED, engine.lastArbitrationDecision?.status)
            assertEquals(
                R.string.model_activation_large_weights,
                TtsActivity.resolveArbitrationFeedbackRes(engine.lastArbitrationDecision),
            )
        } finally {
            engine.destroy()
        }
    }

    @Test
    fun failedEvictionOrStillLowMemoryAfterEvictionBlocksNativeInit() = runBlocking {
        var initCalls = 0
        val failedEvict = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime(ramBytes = 12_000_000_000L) },
            activeStacks = { EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true) },
            evictIdlePeers = { false },
            initOmni = { _, _ -> initCalls++; true },
        )
        try {
            assertFalse(failedEvict.loadModel())
            assertEquals(0, initCalls)
            assertFalse(failedEvict.isLoaded)
            assertTrue((failedEvict.state.value as TtsState.Error).exception is TtsArbitrationException)
        } finally {
            failedEvict.destroy()
        }

        // Eviction succeeds, but OS lowMemory stays true -> post-eviction gate still blocks nativeInitOmni.
        var stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true)
        val stillLowMem = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime(ramBytes = 12_000_000_000L) },
            memorySignal = { EngineCapabilityArbitrator.LiveMemorySignal(availableRamBytes = 512L * 1024L * 1024L, lowMemory = true) },
            activeStacks = { stacks },
            evictIdlePeers = {
                stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot()
                true
            },
            initOmni = { _, _ -> initCalls++; true },
        )
        try {
            assertFalse(stillLowMem.loadModel())
            assertEquals(0, initCalls)
            assertFalse(stillLowMem.isLoaded)
            assertEquals(
                EngineCapabilityArbitrator.ArbitrationReason.OS_LOW_MEMORY,
                stillLowMem.lastArbitrationDecision?.primaryReason,
            )
        } finally {
            stillLowMem.destroy()
        }
    }

    @Test
    fun busyPeerRejectsWithoutEvictionOrNativeLoad() = runBlocking {
        var evictCalls = 0
        var initCalls = 0
        val busyImage = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime() },
            activeStacks = { EngineCapabilityArbitrator.ActiveStacksSnapshot(imageLoaded = true, imageBusy = true) },
            evictIdlePeers = { evictCalls++; true },
            initOmni = { _, _ -> initCalls++; true },
        )
        try {
            assertFalse(busyImage.loadModel())
            assertEquals(0, evictCalls)
            assertEquals(0, initCalls)
            assertEquals(
                EngineCapabilityArbitrator.ArbitrationReason.PEER_IMAGE_BUSY,
                busyImage.lastArbitrationDecision?.primaryReason,
            )
            assertEquals(
                R.string.image_api_busy_interactive_conflict,
                TtsActivity.resolveArbitrationFeedbackRes(busyImage.lastArbitrationDecision),
            )
        } finally {
            busyImage.destroy()
        }
    }

    @Test
    fun nativeInitFailuresRecordSanitizedSessionFaultsAndRecoverOnRetry() = runBlocking {
        val q = RuntimeBackendQuarantine()
        val faults = EngineCapabilityArbitrator.SessionFaultTracker()
        var mode = 0

        val engine = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime() },
            quarantine = q,
            sessionFaults = faults,
            initOmni = { _, _ ->
                when (mode) {
                    0 -> false
                    1 -> throw OutOfMemoryError("native alloc failed")
                    2 -> throw UnsatisfiedLinkError("missing symbol")
                    3 -> throw RuntimeException("failed /data/user/0/com.mobiinfer.demo/files/vox.gguf Bearer secret-token")
                    else -> true
                }
            },
        )
        try {
            // 1. nativeInitOmni returns false.
            assertFalse(engine.loadModel())
            assertFalse(engine.isLoaded)
            assertEquals("tts_native_init_failed", faults.activeFault(EngineCapabilityArbitrator.EngineKind.TTS)?.reasonCode)

            // 2. OutOfMemoryError wrapped cleanly without crashing caller or tainting NPU quarantine.
            mode = 1
            assertFalse(engine.loadModel())
            assertFalse(engine.isLoaded)
            assertEquals("tts_oom", faults.activeFault(EngineCapabilityArbitrator.EngineKind.TTS)?.reasonCode)

            // 3. LinkageError wrapped cleanly.
            mode = 2
            assertFalse(engine.loadModel())
            assertEquals("tts_native_link_error", faults.activeFault(EngineCapabilityArbitrator.EngineKind.TTS)?.reasonCode)

            // 4. Generic exception with sensitive path/secret is sanitized.
            mode = 3
            assertFalse(engine.loadModel())
            val reason = faults.activeFault(EngineCapabilityArbitrator.EngineKind.TTS)?.reasonCode.orEmpty()
            assertFalse(reason.contains("/data/user/0"))
            assertFalse(reason.contains("secret-token"))
            assertTrue(q.isEmpty())

            // 5. Clean recovery on retry clears TTS session fault and transitions to Ready.
            mode = 4
            assertTrue(engine.loadModel())
            assertTrue(engine.isLoaded)
            assertEquals(TtsState.Ready, engine.state.value)
            assertTrue(faults.isEmpty())
        } finally {
            engine.destroy()
        }
    }

    @Test
    fun cancellationDuringEvictionOrInitIsRethrownNeverSwallowed() = runBlocking {
        val engine = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime(ramBytes = 12_000_000_000L) },
            activeStacks = { EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true) },
            evictIdlePeers = { throw CancellationException("cancelled-evict") },
        )
        try {
            var caughtCancel = false
            try {
                engine.loadModel()
            } catch (_: CancellationException) {
                caughtCancel = true
            }
            assertTrue("CancellationException must be rethrown", caughtCancel)
            assertFalse(engine.isLoaded)
        } finally {
            engine.destroy()
        }
    }

    @Test
    fun unloadIfIdleReleasesNativeContextAndAllowsCleanReload() = runBlocking {
        var freeCalls = 0
        var initCalls = 0
        val engine = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime() },
            initOmni = { _, _ -> initCalls++; true },
            freeOmni = { freeCalls++ },
        )
        try {
            assertTrue(engine.loadModel())
            assertTrue(engine.isLoaded)
            assertEquals(1, initCalls)

            assertTrue(engine.unloadIfIdle())
            assertEquals(1, freeCalls)
            assertFalse(engine.isLoaded)
            assertEquals(TtsState.Initializing, engine.state.value)

            // Subsequent reload succeeds cleanly.
            assertTrue(engine.loadModel())
            assertEquals(2, initCalls)
            assertTrue(engine.isLoaded)
            assertEquals(TtsState.Ready, engine.state.value)
        } finally {
            engine.destroy()
        }
    }

    @Test
    fun ttsActivityFeedbackMappingCoversAllKeyReasonsWithoutNewStrings() {
        assertNull(TtsActivity.resolveArbitrationFeedbackRes(null))
        val pending = EngineCapabilityArbitrator.evaluateTts(
            runtime = null,
            probed = false,
            sdkInt = 35,
            abi = "arm64-v8a",
            totalRamBytes = 16_000_000_000L,
            memory = EngineCapabilityArbitrator.LiveMemorySignal(6L * gib, false),
        )
        assertEquals(R.string.model_activation_checking, TtsActivity.resolveArbitrationFeedbackRes(pending))

        val llmBusy = EngineCapabilityArbitrator.evaluateTts(
            runtime = readyRuntime(),
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            memory = EngineCapabilityArbitrator.LiveMemorySignal(6L * gib, false),
            stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true, llmBusy = true),
        )
        assertEquals(R.string.model_activation_temporary, TtsActivity.resolveArbitrationFeedbackRes(llmBusy))
    }

    private fun testTtsModel(): ModelInfo = localModelInfo(
        id = "voxcpm2",
        displayName = "VoxCPM2 (Q8_0, Local)",
        ggufFileName = "VoxCPM2-BaseLM-Q8_0.gguf",
        localRelativePath = "speech/VoxCPM2-BaseLM-Q8_0.gguf",
        ggufBytes = 512L * 1024L * 1024L,
        totalBytes = 1024L * 1024L * 1024L,
        quant = "Q8_0",
        architecture = "minicpm4",
        acousticFileName = "VoxCPM2-Acoustic-F16.gguf",
    )

    @Test
    fun readAloudSkipsPeerEvictionWithoutRecordingSessionFault() = runBlocking {
        val ttsModel = testTtsModel()
        val faults = EngineCapabilityArbitrator.SessionFaultTracker()
        var evictCalls = 0
        var initCalls = 0
        val engine = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime(ramBytes = 12_000_000_000L) },
            sessionFaults = faults,
            activeStacks = { EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true) },
            evictIdlePeers = { evictCalls++; true },
            initOmni = { _, _ -> initCalls++; true },
        )
        try {
            assertFalse(engine.loadReadAloudModel(ttsModel))
            assertEquals(0, evictCalls)
            assertEquals(0, initCalls)
            assertFalse(engine.isLoaded)
            assertEquals(
                EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST,
                engine.lastArbitrationDecision?.status,
            )
            assertTrue("Declining peer eviction for read-aloud must not record a TTS fault", faults.isEmpty())
            assertFalse("Declining peer eviction should not enter Error state", engine.state.value is TtsState.Error)
        } finally {
            engine.destroy()
        }
    }

    @Test
    fun readAloudLoadsAndUnloadsWithoutDisplacingDedicatedTtsSession() = runBlocking {
        val ttsModel = testTtsModel()
        var initCalls = 0
        var freeCalls = 0
        val engine = TtsEngine.createForTest(
            runtimeCapabilities = { readyRuntime() },
            modelPaths = {
                TtsEngine.ModelPaths(
                    modelId = ttsModel.id,
                    baseLmPath = "/virtual/baselm.gguf",
                    acousticPath = "/virtual/acoustic.gguf",
                )
            },
            initOmni = { _, _ -> initCalls++; true },
            freeOmni = { freeCalls++ },
        )
        try {
            assertTrue(engine.loadReadAloudModel(ttsModel))
            assertEquals(1, initCalls)
            assertTrue(engine.isLoaded)
            engine.unloadReadAloudModel(ttsModel.id)
            assertEquals(1, freeCalls)
            assertFalse(engine.isLoaded)

            // Dedicated screen owns the loaded model; unloadReadAloudModel must not release it.
            assertTrue(engine.loadModel())
            assertEquals(2, initCalls)
            engine.unloadReadAloudModel(ttsModel.id)
            assertEquals(1, freeCalls)
            assertTrue(engine.isLoaded)
        } finally {
            engine.destroy()
        }
    }
}
