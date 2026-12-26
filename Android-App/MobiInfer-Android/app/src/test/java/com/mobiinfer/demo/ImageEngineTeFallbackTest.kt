package com.mobiinfer.demo

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class ImageEngineTeFallbackTest {

    private val mossSession = ImageModelSession(
        modelId = "sd-moss-image-q4",
        diffusionModelPath = "/models/sd-moss-image-q4/moss-turbo8-q4km-f16t.gguf",
        llmPath = "/models/sd-moss-image-q4/qwen3.5-9b-q4km.gguf",
        vaePath = "/models/sd-moss-image-q4/flux2-vae.safetensors",
        backend = ImageEngine.DEFAULT_BACKEND,
    )

    @Test
    fun rewriteBackendTeToCpuOnlyRewritesHtpTextEncoder() {
        assertEquals(
            "diffusion=HTP0,te=CPU,vae=HTP0",
            ImageEngine.rewriteBackendTeToCpu("diffusion=HTP0,te=HTP0,vae=HTP0"),
        )
        assertEquals(
            "diffusion=HTP0,te=CPU,vae=HTP0",
            ImageEngine.rewriteBackendTeToCpu("diffusion=HTP0, te = htp1 , vae=HTP0"),
        )
        assertNull(ImageEngine.rewriteBackendTeToCpu("diffusion=HTP0,te=CPU,vae=HTP0"))
        assertNull(ImageEngine.rewriteBackendTeToCpu("diffusion=CPU,te=CPU,vae=CPU"))
        assertNull(ImageEngine.rewriteBackendTeToCpu("diffusion=HTP0,vae=HTP0"))
        assertNull(ImageEngine.rewriteBackendTeToCpu(""))
    }

    @Test
    fun shouldAttemptTeCpuFallbackMatchesOnlyPreSamplingHtpMappingErrors() {
        val mmapErr = "generate_image failed (steps seen=0, previews=0, ggml-hex: HTP0 buffer mapping failed : domain_id 3 size 523550720 fd 142 flags 2 error 0x00000001)"
        assertTrue(
            ImageEngine.shouldAttemptTeCpuFallback(
                activeBackend = ImageEngine.DEFAULT_BACKEND,
                llmPath = mossSession.llmPath,
                samplingStarted = false,
                errorMsg = mmapErr,
                cancelled = false,
                alreadyTriedFallback = false,
            ),
        )
        assertTrue(
            ImageEngine.shouldAttemptTeCpuFallback(
                activeBackend = ImageEngine.DEFAULT_BACKEND,
                llmPath = mossSession.llmPath,
                samplingStarted = false,
                errorMsg = "generate_image failed (steps seen=0, previews=0, ggml-hex: HTP0 graph-compute failed: ggml-hex: fastrpc_mmap failed)",
                cancelled = false,
                alreadyTriedFallback = false,
            ),
        )

        // Must NOT trigger after sampling started (DiT/VAE failure)
        assertFalse(
            ImageEngine.shouldAttemptTeCpuFallback(
                activeBackend = ImageEngine.DEFAULT_BACKEND,
                llmPath = mossSession.llmPath,
                samplingStarted = true,
                errorMsg = mmapErr,
                cancelled = false,
                alreadyTriedFallback = false,
            ),
        )
        // Must NOT trigger on cancellation
        assertFalse(
            ImageEngine.shouldAttemptTeCpuFallback(
                activeBackend = ImageEngine.DEFAULT_BACKEND,
                llmPath = mossSession.llmPath,
                samplingStarted = false,
                errorMsg = mmapErr,
                cancelled = true,
                alreadyTriedFallback = false,
            ),
        )
        assertFalse(
            ImageEngine.shouldAttemptTeCpuFallback(
                activeBackend = ImageEngine.DEFAULT_BACKEND,
                llmPath = mossSession.llmPath,
                samplingStarted = false,
                errorMsg = "cancelled",
                cancelled = false,
                alreadyTriedFallback = false,
            ),
        )
        // Must NOT trigger if already tried, already on CPU TE, or no LLM TE
        assertFalse(
            ImageEngine.shouldAttemptTeCpuFallback(
                activeBackend = ImageEngine.DEFAULT_BACKEND,
                llmPath = mossSession.llmPath,
                samplingStarted = false,
                errorMsg = mmapErr,
                cancelled = false,
                alreadyTriedFallback = true,
            ),
        )
        assertFalse(
            ImageEngine.shouldAttemptTeCpuFallback(
                activeBackend = "diffusion=HTP0,te=CPU,vae=HTP0",
                llmPath = mossSession.llmPath,
                samplingStarted = false,
                errorMsg = mmapErr,
                cancelled = false,
                alreadyTriedFallback = false,
            ),
        )
        assertFalse(
            ImageEngine.shouldAttemptTeCpuFallback(
                activeBackend = ImageEngine.DEFAULT_BACKEND,
                llmPath = null,
                samplingStarted = false,
                errorMsg = mmapErr,
                cancelled = false,
                alreadyTriedFallback = false,
            ),
        )
        // Must NOT trigger on unrelated errors
        assertFalse(
            ImageEngine.shouldAttemptTeCpuFallback(
                activeBackend = ImageEngine.DEFAULT_BACKEND,
                llmPath = mossSession.llmPath,
                samplingStarted = false,
                errorMsg = "failed to write PNG",
                cancelled = false,
                alreadyTriedFallback = false,
            ),
        )
    }

    @Test
    fun primaryHtpEncodeMmapFailureTriggersSingleShotTeCpuFallbackWithContinuousGeneratingState() = runBlocking {
        val events = Collections.synchronizedList(mutableListOf<String>())
        val statesDuringFallback = Collections.synchronizedList(mutableListOf<ImageState>())
        val genCalls = AtomicInteger(0)
        var lastNativeErr = ""
        lateinit var engine: ImageEngine

        engine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = mossSession,
            onNativeFree = {
                assertTrue("isGenerating must remain true during fallback teardown", engine.isGenerating)
                statesDuringFallback.add(engine.state.value)
                events.add("free")
            },
            onNativeInit = { _, backend ->
                assertTrue("isGenerating must remain true during fallback re-init", engine.isGenerating)
                statesDuringFallback.add(engine.state.value)
                assertTrue(
                    "Fallback re-init must run in LoadingModel without transient Uninitialized",
                    engine.state.value is ImageState.LoadingModel,
                )
                events.add("init:$backend")
                true
            },
            onNativeGenerate = { _, _, _, _, _, _, _, _ ->
                val n = genCalls.incrementAndGet()
                events.add("gen:$n")
                // Mirror real imagegen.cpp sequence: STAGE_ENCODING announced at draw start.
                engine.onNativeStep(ImageEngine.STAGE_ENCODING, 0, 0.0)
                if (n == 1) {
                    // On failure, imagegen.cpp MUST NOT announce STAGE_DECODING.
                    lastNativeErr = "generate_image failed (steps seen=0, previews=0, ggml-hex: HTP0 buffer mapping failed : error 0x00000001)"
                    -1L
                } else {
                    engine.onNativeStep(ImageEngine.STAGE_SAMPLING, 1, 120.0)
                    engine.onNativeStep(ImageEngine.STAGE_DECODING, 0, 0.0)
                    42L + n
                }
            },
            onNativeLastError = { lastNativeErr },
            onNativeModelVersion = { "MOSS-Image" },
        )

        val seed1 = engine.generate(prompt = "a cat on mars", outputPath = "/tmp/out1.png")
        assertEquals(44L, seed1)
        assertFalse("isGenerating must be false after generate() returns", engine.isGenerating)
        assertTrue(engine.state.value is ImageState.Ready)
        assertTrue(engine.teCpuFallbackActive)
        assertEquals("diffusion=HTP0,te=CPU,vae=HTP0", engine.activeBackend)
        assertFalse(
            "Fallback must never expose transient ImageState.Uninitialized",
            statesDuringFallback.any { it is ImageState.Uninitialized },
        )
        assertTrue(
            "Caller's requested session must remain reusable after te=CPU fallback",
            engine.canReuse(mossSession),
        )
        assertEquals(
            listOf("gen:1", "free", "init:diffusion=HTP0,te=CPU,vae=HTP0", "gen:2"),
            events.toList(),
        )

        // Second draw reuses the healthy te=CPU context with zero extra free/init calls.
        val seed2 = engine.generate(prompt = "another cat", outputPath = "/tmp/out2.png")
        assertEquals(45L, seed2)
        assertEquals(
            listOf("gen:1", "free", "init:diffusion=HTP0,te=CPU,vae=HTP0", "gen:2", "gen:3"),
            events.toList(),
        )
    }

    @Test
    fun destroyIfLoadedDuringFallbackReinitWaitsForGenerateCompletion() = runBlocking {
        val events = Collections.synchronizedList(mutableListOf<String>())
        val reinitEntered = CountDownLatch(1)
        val allowReinitFinish = CountDownLatch(1)
        val genCalls = AtomicInteger(0)
        var lastNativeErr = ""
        lateinit var engine: ImageEngine

        engine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = mossSession,
            onNativeFree = { events.add("free") },
            onNativeInit = { _, backend ->
                events.add("init-start:$backend")
                assertTrue(engine.isGenerating)
                reinitEntered.countDown()
                assertTrue(allowReinitFinish.await(5, TimeUnit.SECONDS))
                events.add("init-end:$backend")
                true
            },
            onNativeGenerate = { _, _, _, _, _, _, _, _ ->
                val n = genCalls.incrementAndGet()
                events.add("gen:$n")
                engine.onNativeStep(ImageEngine.STAGE_ENCODING, 0, 0.0)
                if (n == 1) {
                    lastNativeErr = "generate_image failed (steps seen=0, previews=0, ggml-hex: fastrpc_mmap failed)"
                    -1L
                } else {
                    100L
                }
            },
            onNativeLastError = { lastNativeErr },
            onNativeModelVersion = { "MOSS-Image" },
        )

        val genJob = async(Dispatchers.Default) { engine.generate(prompt = "mountain", outputPath = "/tmp/m.png") }
        try {
            assertTrue(reinitEntered.await(5, TimeUnit.SECONDS))
            // During fallback re-init, isLoaded is transiently false, but isGenerating is true,
            // so destroyIfLoaded() MUST wait on imageDispatcher until generate() finishes.
            val destroyJob = async(Dispatchers.Default) { engine.destroyIfLoaded() }
            Thread.sleep(50)
            assertFalse("destroyIfLoaded() must not return early while fallback re-init is active", destroyJob.isCompleted)
            allowReinitFinish.countDown()

            assertEquals(100L, genJob.await())
            destroyJob.await()
        } finally {
            allowReinitFinish.countDown()
        }
        assertFalse(engine.isLoaded)
        assertEquals(
            listOf(
                "gen:1",
                "free",
                "init-start:diffusion=HTP0,te=CPU,vae=HTP0",
                "init-end:diffusion=HTP0,te=CPU,vae=HTP0",
                "gen:2",
                "free",
            ),
            events.toList(),
        )
    }

    @Test
    fun retryFailureAfterTeCpuFallbackStopsWithoutLooping() = runBlocking {
        val events = mutableListOf<String>()
        val genCalls = AtomicInteger(0)
        var lastNativeErr = ""
        lateinit var engine: ImageEngine

        engine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = mossSession,
            onNativeFree = { events.add("free") },
            onNativeInit = { _, backend ->
                events.add("init:$backend")
                true
            },
            onNativeGenerate = { _, _, _, _, _, _, _, _ ->
                val n = genCalls.incrementAndGet()
                events.add("gen:$n")
                engine.onNativeStep(ImageEngine.STAGE_ENCODING, 0, 0.0)
                lastNativeErr = "generate_image failed (steps seen=0, previews=0, ggml-hex: fastrpc_mmap failed)"
                -1L
            },
            onNativeLastError = { lastNativeErr },
            onNativeModelVersion = { "MOSS-Image" },
        )

        val seed = engine.generate(prompt = "a lighthouse", outputPath = "/tmp/out.png")
        assertNull(seed)
        assertFalse(engine.isGenerating)
        assertTrue(engine.state.value is ImageState.Error)
        assertNotNull(engine.lastError)
        assertTrue(engine.lastError!!.contains("after te=CPU fallback"))
        assertEquals(2, genCalls.get())
        assertEquals(
            listOf("gen:1", "free", "init:diffusion=HTP0,te=CPU,vae=HTP0", "gen:2"),
            events,
        )
    }

    @Test
    fun samplingOrDecodingStageFailureDoesNotTriggerTeCpuFallback() = runBlocking {
        for (stage in listOf(ImageEngine.STAGE_SAMPLING, ImageEngine.STAGE_DECODING)) {
            val events = mutableListOf<String>()
            lateinit var engine: ImageEngine
            engine = ImageEngine.createForTest(
                initiallyLoaded = true,
                session = mossSession,
                onNativeFree = { events.add("free") },
                onNativeInit = { _, backend ->
                    events.add("init:$backend")
                    true
                },
                onNativeGenerate = { _, _, _, _, _, _, _, _ ->
                    events.add("gen")
                    engine.onNativeStep(ImageEngine.STAGE_ENCODING, 0, 0.0)
                    engine.onNativeStep(stage, 1, 150.0)
                    -1L
                },
                onNativeLastError = { "generate_image failed (steps seen=1, previews=1, ggml-hex: fastrpc_mmap failed)" },
            )

            val seed = engine.generate(prompt = "sunset", outputPath = "/tmp/out.png")
            assertNull("Expected null seed for failure in stage $stage", seed)
            assertTrue(engine.state.value is ImageState.Error)
            assertFalse(engine.teCpuFallbackActive)
            assertEquals(listOf("gen"), events)
        }
    }

    @Test
    fun fallbackReinitFailureReportsErrorWithoutSecondGenerate() = runBlocking {
        val events = mutableListOf<String>()
        var lastErr = ""
        lateinit var engine: ImageEngine

        engine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = mossSession,
            onNativeFree = { events.add("free") },
            onNativeInit = { _, backend ->
                events.add("init:$backend")
                lastErr = "new_sd_ctx failed"
                false
            },
            onNativeGenerate = { _, _, _, _, _, _, _, _ ->
                events.add("gen")
                engine.onNativeStep(ImageEngine.STAGE_ENCODING, 0, 0.0)
                lastErr = "generate_image failed (steps seen=0, previews=0, ggml-hex: fastrpc_mmap failed)"
                -1L
            },
            onNativeLastError = { lastErr },
        )

        val seed = engine.generate(prompt = "forest", outputPath = "/tmp/out.png")
        assertNull(seed)
        assertFalse(engine.isGenerating)
        assertTrue(engine.state.value is ImageState.Error)
        assertTrue(engine.lastError.orEmpty().contains("te=CPU fallback init failed"))
        assertEquals(listOf("gen", "free", "init:diffusion=HTP0,te=CPU,vae=HTP0"), events)
    }
}
