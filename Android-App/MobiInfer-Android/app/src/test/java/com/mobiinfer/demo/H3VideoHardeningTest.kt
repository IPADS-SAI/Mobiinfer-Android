package com.mobiinfer.demo

import com.mobiinfer.demo.capability.CapabilityBackend
import com.mobiinfer.demo.capability.CompatibilityStatus
import com.mobiinfer.demo.capability.CompatibilityVerdict
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.Collections
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class H3VideoHardeningTest {

    private val h3Model = ModelInfo.AVAILABLE_MODELS.first { it.isH3Video }

    private val htpReady = BackendCapability(
        status = CapabilityStatus.READY,
        rawArch = 79,
        selectedSkel = 79,
        nHvx = 2,
        smokeOps = listOf("ADD_F32_64x64"),
    )

    private val gpuReady = BackendCapability(
        status = CapabilityStatus.READY,
        apiVersion = 1,
        smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
    )

    private fun runtime(
        backend: RuntimeBackend = RuntimeBackend.NPU_HEXAGON,
        hex: BackendCapability = htpReady,
        vk: BackendCapability = gpuReady,
        gb: Long = 16,
        sdk: Int = 35,
        imageSkels: Set<Int> = setOf(79),
    ): RuntimeCapabilities {
        val device = DeviceCapabilityProfile(
            cacheFingerprint = "h3-test",
            sdkInt = sdk,
            abi = "arm64-v8a",
            socModel = "SM8750",
            ramBytes = gb * 1_000_000_000L,
            shippedSkels = listOf(73, 75, 79, 81),
        ).withBackends(mapOf(ProbeBackend.HEXAGON to hex, ProbeBackend.VULKAN to vk))
        val temporary = CapabilityProbePolicy.temporaryFallback(device, backend)
        val retry = temporary && hex.reasonCode != "hexagon_policy_disabled"
        return RuntimeCapabilities(device, CapabilityProbePolicy.ALL, backend, temporary, retry, imageSkels, false)
    }

    private fun h3Session(id: String = h3Model.id) = ImageModelSession(
        modelId = id,
        diffusionModelPath = "/models/h3/dit.gguf",
        paramsBackend = "diffusion=disk,te=cpu,vae=disk",
        maxVram = "4",
        disablePrefetch = true,
        h3Video = true,
        backend = "diffusion=HTP0,te=cpu,vae=HTP0",
    )

    private fun validVideoNativePayload(
        width: Int = 4,
        height: Int = 2,
        frames: Int = 2,
        fps: Int = 24,
        seed: Long = 42L,
    ): Array<Any> {
        val rgb = ByteArray(width * height * 3 * frames) { ((it * 31) and 0xFF).toByte() }
        val pcm = floatArrayOf(0.25f, -0.25f, 0.5f, -0.5f)
        val meta = longArrayOf(
            width.toLong(), height.toLong(), frames.toLong(), fps.toLong(),
            32_000L, 2L, 2L, seed,
        )
        return arrayOf(rgb, pcm, meta)
    }

    @After
    fun tearDown() {
        ImageEngine.resetSingletonForTest()
        DualStackArbitrator.resetForTest()
        ImageIdleReleaseController.resetForTest()
        RuntimeBackendQuarantine.shared.clearAll()
    }

    @Test
    fun storagePolicy_evictsOldestByFileCountAndByteQuotaWhilePreservingProtectedAndNonMp4() {
        val dir = Files.createTempDirectory("h3_videos_quota_test").toFile()
        try {
            fun makeClip(name: String, sizeBytes: Int, mtimeMs: Long): File =
                File(dir, name).apply {
                    writeBytes(ByteArray(sizeBytes) { 0x5A })
                    setLastModified(mtimeMs)
                }

            val emptyStale = makeClip("h3_0001_seed1.mp4", 0, 1_000L)
            val oldest = makeClip("h3_1000_seed1.mp4", 400, 2_000L)
            val second = makeClip("h3_2000_seed2.mp4", 400, 3_000L)
            val tieA = makeClip("h3_3000_seed3.mp4", 400, 4_000L)
            val tieB = makeClip("h3_4000_seed4.mp4", 400, 4_000L)
            val newestProtected = makeClip("h3_5000_seed5.mp4", 400, 5_000L)
            val foreignNote = File(dir, "keep.txt").apply { writeText("do-not-delete") }
            val subDir = File(dir, "nested.mp4").apply { mkdirs() }

            // 1. Prune by file count (maxFiles = 3): deletes 0-byte file, oldest, and second.
            val countRes = H3VideoStoragePolicy.prune(
                dir = dir,
                protectedFile = newestProtected,
                maxFiles = 3,
                maxTotalBytes = 10_000L,
            )
            assertEquals(3, countRes.deletedFiles)
            assertEquals(800L, countRes.deletedBytes)
            assertEquals(3, countRes.remainingFiles)
            assertEquals(1200L, countRes.remainingBytes)
            assertFalse(emptyStale.exists())
            assertFalse(oldest.exists())
            assertFalse(second.exists())
            assertTrue(tieA.exists())
            assertTrue(tieB.exists())
            assertTrue(newestProtected.exists())
            assertTrue("Non-mp4 files must stay untouched", foreignNote.exists())
            assertTrue("Subdirectories must stay untouched", subDir.isDirectory)

            // 2. Prune by byte cap (maxTotalBytes = 800): tie-break evicts tieA before tieB.
            val byteRes = H3VideoStoragePolicy.prune(
                dir = dir,
                protectedFile = newestProtected,
                maxFiles = 10,
                maxTotalBytes = 800L,
            )
            assertEquals(1, byteRes.deletedFiles)
            assertEquals(400L, byteRes.deletedBytes)
            assertEquals(2, byteRes.remainingFiles)
            assertEquals(800L, byteRes.remainingBytes)
            assertFalse(tieA.exists())
            assertTrue(tieB.exists())
            assertTrue(newestProtected.exists())

            // 3. Protected file survives even if it alone exceeds byte cap and maxFiles = 0.
            val tinyCapRes = H3VideoStoragePolicy.prune(
                dir = dir,
                protectedFile = newestProtected,
                maxFiles = 0,
                maxTotalBytes = 100L,
            )
            assertEquals(1, tinyCapRes.deletedFiles)
            assertEquals(1, tinyCapRes.remainingFiles)
            assertEquals(400L, tinyCapRes.remainingBytes)
            assertFalse(tieB.exists())
            assertTrue("Protected active output must never be evicted", newestProtected.exists())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun storagePolicy_missingDirectoryReturnsZeroResult() {
        val missing = File(System.getProperty("java.io.tmpdir"), "nonexistent_h3_videos_${System.nanoTime()}")
        val res = H3VideoStoragePolicy.prune(missing)
        assertEquals(H3VideoStoragePolicy.PruneResult(0, 0L, 0, 0L), res)
    }

    @Test
    fun startGate_blocksWhenImageApiRunningOrBusyOrCapabilityUnavailable() {
        val quarantine = RuntimeBackendQuarantine()
        val readyRuntime = runtime()
        val readyVerdict = RuntimeModelCompatibility.evaluate(h3Model, readyRuntime, true, 35, "arm64-v8a", quarantine)
        assertEquals(CapabilityBackend.HEXAGON, readyVerdict.selectedBackend)

        // Running (even idle) :8081 API must block H3 from tearing down shared ImageEngine.
        val runningApi = H3VideoSessionGuard.evaluateStartGate(
            imageApiRunning = true,
            imageApiBusy = false,
            interactiveImageBusy = false,
            imageLeaseActive = false,
            llmExternalApiBusy = false,
            hasImagePolicy = true,
            compatibilityVerdict = readyVerdict,
        )
        assertEquals(
            H3VideoSessionGuard.StartDecision.Blocked(
                H3VideoSessionGuard.BlockReason.IMAGE_API_RUNNING_OR_BUSY,
                R.string.image_api_busy_interactive_conflict,
            ),
            runningApi,
        )

        // Busy :8081 API also blocks.
        val busyApi = H3VideoSessionGuard.evaluateStartGate(
            imageApiRunning = false,
            imageApiBusy = true,
            interactiveImageBusy = false,
            imageLeaseActive = false,
            llmExternalApiBusy = false,
            hasImagePolicy = true,
            compatibilityVerdict = readyVerdict,
        )
        assertEquals(
            H3VideoSessionGuard.StartDecision.Blocked(
                H3VideoSessionGuard.BlockReason.IMAGE_API_RUNNING_OR_BUSY,
                R.string.image_api_busy_interactive_conflict,
            ),
            busyApi,
        )

        // External :8080 LLM API busy blocks cleanly.
        val llmBusy = H3VideoSessionGuard.evaluateStartGate(
            imageApiRunning = false,
            imageApiBusy = false,
            interactiveImageBusy = false,
            imageLeaseActive = false,
            llmExternalApiBusy = true,
            hasImagePolicy = true,
            compatibilityVerdict = readyVerdict,
        )
        assertEquals(
            H3VideoSessionGuard.StartDecision.Blocked(
                H3VideoSessionGuard.BlockReason.LLM_EXTERNAL_API_BUSY,
                R.string.image_llm_busy_conflict,
            ),
            llmBusy,
        )

        // Capability gates via real RuntimeModelCompatibility against H3 model.
        val unprobed = RuntimeModelCompatibility.evaluate(h3Model, null, probed = false, 35, "arm64-v8a", quarantine)
        assertEquals(
            H3VideoSessionGuard.StartDecision.Blocked(
                H3VideoSessionGuard.BlockReason.CAPABILITY_UNAVAILABLE,
                R.string.model_activation_checking,
            ),
            H3VideoSessionGuard.evaluateStartGate(false, false, false, false, false, false, unprobed),
        )

        val lowRam = RuntimeModelCompatibility.evaluate(h3Model, runtime(gb = 6), true, 35, "arm64-v8a", quarantine)
        assertEquals(
            H3VideoSessionGuard.StartDecision.Blocked(
                H3VideoSessionGuard.BlockReason.CAPABILITY_UNAVAILABLE,
                R.string.model_activation_memory,
            ),
            H3VideoSessionGuard.evaluateStartGate(false, false, false, false, false, false, lowRam),
        )

        val missingSkel = RuntimeModelCompatibility.evaluate(
            h3Model, runtime(imageSkels = emptySet()), true, 35, "arm64-v8a", quarantine,
        )
        assertEquals(
            H3VideoSessionGuard.StartDecision.Blocked(
                H3VideoSessionGuard.BlockReason.CAPABILITY_UNAVAILABLE,
                R.string.model_activation_image_library,
            ),
            H3VideoSessionGuard.evaluateStartGate(false, false, false, false, false, false, missingSkel),
        )

        quarantine.recordImageInitFailure("image_htp_init_failed")
        val quarantined = RuntimeModelCompatibility.evaluate(h3Model, readyRuntime, true, 35, "arm64-v8a", quarantine)
        assertEquals(CompatibilityStatus.PENDING, quarantined.status)
        assertEquals(
            H3VideoSessionGuard.StartDecision.Blocked(
                H3VideoSessionGuard.BlockReason.CAPABILITY_UNAVAILABLE,
                R.string.model_activation_temporary,
            ),
            H3VideoSessionGuard.evaluateStartGate(false, false, false, false, false, false, quarantined),
        )

        // All gates clear -> Allow.
        assertEquals(
            H3VideoSessionGuard.StartDecision.Allow,
            H3VideoSessionGuard.evaluateStartGate(false, false, false, false, false, true, readyVerdict),
        )
    }

    @Test
    fun destroyDecision_protectsConfigRecreationIdleSingletonAndImageApiWhileDeferringBusyRelease() {
        // Config changes never tear down or defer-release the shared engine.
        assertEquals(
            H3VideoSessionGuard.DestroyAction.NONE,
            H3VideoSessionGuard.decideDestroyAction(
                isChangingConfigurations = true,
                isGenerating = false,
                ownedVideoSession = true,
                imageApiRunning = false,
                imageApiBusy = false,
            ),
        )
        assertEquals(
            H3VideoSessionGuard.DestroyAction.NONE,
            H3VideoSessionGuard.decideDestroyAction(
                isChangingConfigurations = true,
                isGenerating = true,
                ownedVideoSession = true,
                imageApiRunning = false,
                imageApiBusy = false,
            ),
        )

        // Idle exit without an owned H3 video session must NOT kill MainActivity/:8081 singleton.
        assertEquals(
            H3VideoSessionGuard.DestroyAction.NONE,
            H3VideoSessionGuard.decideDestroyAction(
                isChangingConfigurations = false,
                isGenerating = false,
                ownedVideoSession = false,
                imageApiRunning = false,
                imageApiBusy = false,
            ),
        )

        // Idle exit with :8081 running/busy must NOT touch ImageEngine.
        assertEquals(
            H3VideoSessionGuard.DestroyAction.NONE,
            H3VideoSessionGuard.decideDestroyAction(
                isChangingConfigurations = false,
                isGenerating = false,
                ownedVideoSession = true,
                imageApiRunning = true,
                imageApiBusy = false,
            ),
        )
        assertEquals(
            H3VideoSessionGuard.DestroyAction.NONE,
            H3VideoSessionGuard.decideDestroyAction(
                isChangingConfigurations = false,
                isGenerating = false,
                ownedVideoSession = true,
                imageApiRunning = false,
                imageApiBusy = true,
            ),
        )

        // Idle exit after owning an H3 video session with no :8081 releases only the H3 context.
        assertEquals(
            H3VideoSessionGuard.DestroyAction.RELEASE_IDLE_VIDEO_CONTEXT,
            H3VideoSessionGuard.decideDestroyAction(
                isChangingConfigurations = false,
                isGenerating = false,
                ownedVideoSession = true,
                imageApiRunning = false,
                imageApiBusy = false,
            ),
        )

        // Busy exit defers release until the in-flight task finishes cleanly.
        assertEquals(
            H3VideoSessionGuard.DestroyAction.DEFER_RELEASE_UNTIL_IDLE,
            H3VideoSessionGuard.decideDestroyAction(
                isChangingConfigurations = false,
                isGenerating = true,
                ownedVideoSession = true,
                imageApiRunning = false,
                imageApiBusy = false,
            ),
        )
    }

    @Test
    fun generateVideo_acquiresDualStackLeaseProtectsHtpDefenseAndReleasesOnCompletionAndError() = runBlocking {
        val nativeEntered = CountDownLatch(1)
        val allowNativeExit = CountDownLatch(1)
        val payload = validVideoNativePayload(width = 4, height = 2, frames = 2, fps = 24, seed = 77L)
        val expectedRgb = (payload[0] as ByteArray).copyOf()

        val engine = ImageEngine.getOrCreateInstance {
            ImageEngine.createForTest(
                initiallyLoaded = true,
                session = h3Session(),
                onNativeGenerateVideo = {
                    nativeEntered.countDown()
                    assertTrue(allowNativeExit.await(5, TimeUnit.SECONDS))
                    payload
                },
            )
        }

        // Wire a real HtpLifecycleDefenseController observing DualStackArbitrator.isProcessImageBusy().
        var scheduledUnloadCount = 0
        var taskRemovedTeardownCount = 0
        val defense = HtpLifecycleDefenseController(
            idleTimeoutMs = 60_000L,
            scheduler = object : HtpLifecycleDefenseController.DefenseScheduler {
                override fun schedule(delayMs: Long, task: () -> Unit): HtpLifecycleDefenseController.TimerHandle {
                    scheduledUnloadCount++
                    return object : HtpLifecycleDefenseController.TimerHandle {
                        override fun cancel() = Unit
                    }
                }
            },
            isLocalApiServiceActive = { false },
            isImageApiServiceActive = { false },
            isImageGenerationActive = { DualStackArbitrator.isProcessImageBusy() },
            isEngineLoaded = { DualStackArbitrator.isProcessImageLoaded() },
            cancelActiveGeneration = {},
            unloadAsync = { _, _ -> fail("Must not unload HTP while video lease is active") },
            tearDownBounded = { taskRemovedTeardownCount++ },
            startGuardService = { true },
            stopGuardService = {},
        )
        defense.onActivityStarted()
        defense.onEngineLoaded()

        val videoDeferred = async(Dispatchers.Default) {
            engine.generateVideo(prompt = "a lighthouse in the rain", width = 4, height = 2, frames = 2)
        }
        assertTrue(nativeEntered.await(5, TimeUnit.SECONDS))

        // While generateVideo() is active, DualStackArbitrator and HtpLifecycleDefense must see busy.
        assertTrue(DualStackArbitrator.isImageActive)
        assertTrue(DualStackArbitrator.isProcessImageBusy())
        assertEquals(DualStackArbitrator.ActiveStack.IMAGE, DualStackArbitrator.activeStackFlow.value)

        // Background transition during video run must NOT arm the 60s HTP unload timer or tear down.
        defense.onActivityStopped(isChangingConfigurations = false)
        assertEquals("Background during active H3 video must not schedule 60s HTP unload", 0, scheduledUnloadCount)
        assertFalse("onTaskRemoved must skip teardown while H3 video holds IMAGE lease", defense.onTaskRemoved())
        assertEquals(0, taskRemovedTeardownCount)

        // Concurrent LLM request must fail fast with IMAGE_GENERATION_ACTIVE.
        try {
            DualStackArbitrator.withLlmLease(
                isTargetLlmMoe = true,
                memAvailableBytes = { 16L * 1024 * 1024 * 1024 },
            ) {
                fail("LLM must not run while video holds IMAGE lease")
            }
            fail("Expected DualStackBusyException")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, e.reason)
        }

        // Complete video generation -> content matches and lease returns to IDLE.
        allowNativeExit.countDown()
        val out = videoDeferred.await()
        assertNotNull(out)
        assertEquals(4, out!!.width)
        assertEquals(2, out.height)
        assertEquals(2, out.frames)
        assertEquals(24, out.fps)
        assertEquals(77L, out.seed)
        assertArrayEquals(expectedRgb, out.rgb)
        assertEquals(2L, out.sampleCount)
        assertEquals(ImageState.Ready, engine.state.value)
        assertFalse(DualStackArbitrator.isImageActive)
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, DualStackArbitrator.activeStackFlow.value)
    }

    @Test
    fun generateVideo_releasesLeaseOnExceptionShortPayloadAndRejectsWithoutPoisoningStateWhenLlmBusy() = runBlocking {
        // 1. Exception from native path releases lease cleanly and records error.
        val throwingEngine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = h3Session(),
            onNativeGenerateVideo = { throw IllegalStateException("htp video crash") },
        )
        assertNull(throwingEngine.generateVideo(prompt = "boom", width = 4, height = 2, frames = 2))
        assertEquals("htp video crash", throwingEngine.lastError)
        assertTrue(throwingEngine.state.value is ImageState.Error)
        assertFalse(DualStackArbitrator.isImageActive)
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, DualStackArbitrator.activeStackFlow.value)

        // 2. Short RGB response is rejected before returning to caller and releases lease.
        val shortRgbEngine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = h3Session(),
            onNativeGenerateVideo = {
                arrayOf(
                    ByteArray(12), // expected 4*2*3*2 = 48 bytes
                    FloatArray(0),
                    longArrayOf(4L, 2L, 2L, 24L, 0L, 0L, 0L, 1L),
                )
            },
        )
        assertNull(shortRgbEngine.generateVideo(prompt = "short", width = 4, height = 2, frames = 2))
        assertTrue(shortRgbEngine.state.value is ImageState.Error)
        assertFalse(DualStackArbitrator.isImageActive)
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, DualStackArbitrator.activeStackFlow.value)

        // 3. Active LLM lease causes generateVideo to reject cleanly without poisoning Ready state.
        val readyEngine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = h3Session(),
            onNativeGenerateVideo = { throw AssertionError("Native video must not execute while LLM holds lease") },
        )
        val llmEntered = CompletableDeferred<Unit>()
        val allowLlmExit = CompletableDeferred<Unit>()
        val llmJob = launch(Dispatchers.Default) {
            DualStackArbitrator.withLlmLease(
                isTargetLlmMoe = false,
                memAvailableBytes = { 16L * 1024 * 1024 * 1024 },
            ) {
                llmEntered.complete(Unit)
                allowLlmExit.await()
            }
        }
        llmEntered.await()
        assertNull(readyEngine.generateVideo(prompt = "blocked", width = 4, height = 2, frames = 2))
        assertEquals("Healthy Ready engine must not be poisoned into Error on pre-exec busy rejection", ImageState.Ready, readyEngine.state.value)
        assertTrue(readyEngine.lastError.orEmpty().contains("LLM_GENERATION_ACTIVE"))
        allowLlmExit.complete(Unit)
        llmJob.join()
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, DualStackArbitrator.activeStackFlow.value)
    }

    @Test
    fun deferredVideoRelease_freesContextAfterBusyExitAndCancellationWithoutDestroyingSingleton() = runBlocking {
        val events = Collections.synchronizedList(mutableListOf<String>())
        val freeCount = AtomicInteger(0)
        val genEntered = CountDownLatch(1)
        val allowGenExit = CountDownLatch(1)

        val engine = ImageEngine.getOrCreateInstance {
            ImageEngine.createForTest(
                initiallyLoaded = true,
                session = h3Session(),
                onNativeFree = {
                    freeCount.incrementAndGet()
                    events.add("native-free")
                },
                onNativeGenerateVideo = {
                    events.add("gen-start")
                    genEntered.countDown()
                    assertTrue(allowGenExit.await(5, TimeUnit.SECONDS))
                    events.add("gen-end")
                    validVideoNativePayload()
                },
            )
        }

        // Simulate H3VideoActivity busy exit: requestDeferredVideoRelease(token) + job.cancel().
        val token = engine.allocateVideoSessionToken()
        val job = launch(Dispatchers.Default) {
            engine.withVideoLease(
                sessionToken = token,
                evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.PROCEED },
                unloadLlm = { true },
                onBusy = { throw AssertionError("unexpected busy: $it") },
                onUnloadFailed = { throw AssertionError("unexpected unload fail") },
            ) {
                engine.generateVideo(prompt = "ocean waves", width = 4, height = 2, frames = 2)
            }
        }

        assertTrue(genEntered.await(5, TimeUnit.SECONDS))
        events.add("deferred-requested")
        assertTrue(
            "Busy video op must defer release instead of freeing mid-flight",
            engine.requestDeferredVideoRelease(token),
        )
        assertEquals("Must not free native context while generateVideo is running (UAF guard)", 0, freeCount.get())
        assertFalse("Singleton must not be destroyed by deferred release", engine.isDestroyed)
        assertSame(engine, ImageEngine.getInstanceOrNull())

        job.cancel()
        allowGenExit.countDown()
        job.join()

        assertEquals(listOf("gen-start", "deferred-requested", "gen-end", "native-free"), events.toList())
        assertEquals("Deferred H3 context must be freed exactly once on task exit", 1, freeCount.get())
        assertFalse(engine.isLoaded)
        assertNull(engine.loadedSession)
        assertFalse("Singleton must remain alive and reusable", engine.isDestroyed)
        assertSame(engine, ImageEngine.getInstanceOrNull())
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, DualStackArbitrator.activeStackFlow.value)
    }

    @Test
    fun deferredVideoRelease_preStartTokenAbortsAndIdleReleaseSkipsStillImageModels() = runBlocking {
        // 1. Pre-start deferred release token aborts before touching DualStackArbitrator or unloading chat.
        val engine = ImageEngine.createForTest(initiallyLoaded = true, session = h3Session())
        val staleToken = engine.allocateVideoSessionToken()
        assertFalse(engine.requestDeferredVideoRelease(staleToken))
        var staleExecuted = false
        var admissionEvaluated = false
        try {
            engine.withVideoLease(
                sessionToken = staleToken,
                evaluateAdmission = {
                    admissionEvaluated = true
                    DualStackArbitrator.ImageAdmissionAction.PROCEED
                },
                unloadLlm = { true },
                onBusy = { throw AssertionError("unexpected busy: $it") },
                onUnloadFailed = { throw AssertionError("unexpected unload fail") },
            ) {
                staleExecuted = true
            }
            fail("Expected CancellationException for pre-cancelled session token")
        } catch (_: CancellationException) {
            // Expected.
        }
        assertFalse(staleExecuted)
        assertFalse("Pre-cancelled video token must abort before admission/chat unload", admissionEvaluated)
        // Drain the async idle release triggered by staleToken before starting a fresh session.
        withContext(ImageEngine.nativeDispatcher) { Unit }
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, DualStackArbitrator.activeStackFlow.value)

        val freshToken = engine.allocateVideoSessionToken()
        var freshExecuted = false
        engine.withVideoLease(
            sessionToken = freshToken,
            evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.PROCEED },
            unloadLlm = { true },
            onBusy = { throw AssertionError("unexpected busy: $it") },
            onUnloadFailed = { throw AssertionError("unexpected unload fail") },
        ) {
            freshExecuted = true
        }
        assertTrue(freshExecuted)
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, DualStackArbitrator.activeStackFlow.value)

        // 2. Idle deferred release never touches a non-H3 still-image model loaded for :8081 or MainActivity.
        val stillFreeCount = AtomicInteger(0)
        val stillSession = ImageModelSession(
            modelId = ModelInfo.DEFAULT_IMAGE_MODEL_ID,
            diffusionModelPath = "/models/moss/dit.gguf",
            h3Video = false,
        )
        val stillEngine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = stillSession,
            onNativeFree = { stillFreeCount.incrementAndGet() },
        )
        assertFalse(stillEngine.requestDeferredVideoRelease())
        withContext(ImageEngine.nativeDispatcher) { Unit }
        assertEquals("Still-image session must never be freed by video deferred release", 0, stillFreeCount.get())
        assertTrue(stillEngine.isLoaded)

        // 3. Idle deferred release frees an owned H3 video session cleanly without destroying singleton.
        val h3FreeCount = AtomicInteger(0)
        val idleH3Engine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = h3Session(),
            onNativeFree = { h3FreeCount.incrementAndGet() },
        )
        assertFalse(idleH3Engine.requestDeferredVideoRelease())
        withContext(ImageEngine.nativeDispatcher) { Unit }
        assertEquals(1, h3FreeCount.get())
        assertFalse(idleH3Engine.isLoaded)
        assertFalse(idleH3Engine.isDestroyed)
    }

    @Test
    fun deferredVideoRelease_duringEvictionTransitionAndCancellationNeverLeaksContext() = runBlocking {
        // Reproduces K1 (cancel during EVICTING_LLM_FOR_IMAGE transition) AND
        // K1b (admission proceeds into abortedBeforeStart while holding IMAGE lease).
        for (cancelBeforeProceed in listOf(true, false)) {
            DualStackArbitrator.resetForTest()
            val freeCount = AtomicInteger(0)
            val engine = ImageEngine.createForTest(
                initiallyLoaded = true,
                session = h3Session(),
                onNativeFree = { freeCount.incrementAndGet() },
            )
            val entered = CompletableDeferred<Unit>()
            val gate = CompletableDeferred<Unit>()
            val token = engine.allocateVideoSessionToken()
            var bodyExecuted = false

            val job = launch(Dispatchers.Default) {
                engine.withVideoLease(
                    sessionToken = token,
                    evaluateAdmission = {
                        entered.complete(Unit)
                        gate.await()
                        DualStackArbitrator.ImageAdmissionAction.PROCEED
                    },
                    unloadLlm = { true },
                    onBusy = { throw AssertionError("unexpected busy: $it") },
                    onUnloadFailed = { throw AssertionError("unexpected unload fail") },
                ) {
                    bodyExecuted = true
                }
            }

            entered.await()
            assertEquals(DualStackArbitrator.ActiveStack.TRANSITIONING, DualStackArbitrator.activeStackFlow.value)
            val deferred = engine.requestDeferredVideoRelease(token)
            assertTrue("Release during lease transition must register as deferred", deferred)
            withContext(ImageEngine.nativeDispatcher) { Unit }

            if (cancelBeforeProceed) {
                job.cancel()
                gate.complete(Unit)
            } else {
                gate.complete(Unit)
            }
            job.join()
            withContext(ImageEngine.nativeDispatcher) { Unit }

            assertFalse("Aborted video session must not execute body", bodyExecuted)
            assertEquals("Resident H3 context must be freed exactly once (cancelBeforeProceed=$cancelBeforeProceed)", 1, freeCount.get())
            assertFalse("H3 engine must not remain loaded after transition exit", engine.isLoaded)
            assertFalse("Shared ImageEngine singleton must not be destroyed", engine.isDestroyed)
            assertEquals(DualStackArbitrator.ActiveStack.IDLE, DualStackArbitrator.activeStackFlow.value)
        }
    }

    @Test
    fun deferredVideoRelease_duringActiveLlmLeaseRetriesUntilIdleAndYieldsToNewerSession() = runBlocking {
        // K2: warm H3 engine receives deferred release while dense LLM briefly holds LLM lease.
        val freeCount = AtomicInteger(0)
        val freeDone = CountDownLatch(1)
        val engine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = h3Session(),
            onNativeFree = {
                freeCount.incrementAndGet()
                freeDone.countDown()
            },
        )
        val llmEntered = CompletableDeferred<Unit>()
        val allowLlmExit = CompletableDeferred<Unit>()
        val llmJob = launch(Dispatchers.Default) {
            DualStackArbitrator.withLlmLease(
                isTargetLlmMoe = false,
                memAvailableBytes = { 16L * 1024 * 1024 * 1024 },
            ) {
                llmEntered.complete(Unit)
                allowLlmExit.await()
            }
        }
        llmEntered.await()

        val token = engine.allocateVideoSessionToken()
        assertFalse(engine.requestDeferredVideoRelease(token))
        // Must not free while LLM lease is active.
        assertEquals(0, freeCount.get())
        assertTrue(engine.isLoaded)

        // Release LLM lease -> event-driven retry must wake immediately and free H3 context.
        allowLlmExit.complete(Unit)
        llmJob.join()
        assertTrue("Expected deferred idle H3 release to complete promptly after LLM lease exited", freeDone.await(5, TimeUnit.SECONDS))
        withTimeout(5_000L) {
            DualStackArbitrator.activeStackFlow.first { it == DualStackArbitrator.ActiveStack.IDLE }
        }
        assertEquals(1, freeCount.get())
        assertFalse(engine.isLoaded)
        assertFalse(engine.isDestroyed)
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, DualStackArbitrator.activeStackFlow.value)

        // K2b: if a newer video session token is allocated while retrying, stale retry must yield.
        val supersededFreeCount = AtomicInteger(0)
        val engine2 = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = h3Session(),
            onNativeFree = { supersededFreeCount.incrementAndGet() },
        )
        val llm2Entered = CompletableDeferred<Unit>()
        val allowLlm2Exit = CompletableDeferred<Unit>()
        val llm2Job = launch(Dispatchers.Default) {
            DualStackArbitrator.withLlmLease(
                isTargetLlmMoe = false,
                memAvailableBytes = { 16L * 1024 * 1024 * 1024 },
            ) {
                llm2Entered.complete(Unit)
                allowLlm2Exit.await()
            }
        }
        llm2Entered.await()

        val oldToken = engine2.allocateVideoSessionToken()
        assertFalse(engine2.requestDeferredVideoRelease(oldToken))
        val newerToken = engine2.allocateVideoSessionToken()
        assertTrue(newerToken > oldToken)
        allowLlm2Exit.complete(Unit)
        llm2Job.join()
        withContext(ImageEngine.nativeDispatcher) { Unit }
        assertEquals("Superseded deferred release must not evict newer video session", 0, supersededFreeCount.get())
        assertTrue(engine2.isLoaded)
    }

    @Test
    fun generateVideo_rejectsUnsignedWraparoundSampleRateFpsAndChannels() = runBlocking {
        val baseRgb = ByteArray(4 * 2 * 3 * 2) { 0x22 }
        val basePcm = floatArrayOf(0.1f, -0.1f, 0.2f, -0.2f)

        val badMetas = listOf(
            // sampleRate = 0x8000_0000L would wrap to Int.MIN_VALUE (-2147483648).
            longArrayOf(4L, 2L, 2L, 24L, 0x8000_0000L, 2L, 2L, 1L),
            // sampleRate = 0x8000_0000L even when sampleCount == 0 must still be rejected.
            longArrayOf(4L, 2L, 2L, 24L, 0x8000_0000L, 0L, 0L, 1L),
            // fps = 0x8000_0000L would wrap to Int.MIN_VALUE.
            longArrayOf(4L, 2L, 2L, 0x8000_0000L, 0L, 0L, 0L, 1L),
            // fps > 240 exceeds kMaxVideoFps.
            longArrayOf(4L, 2L, 2L, 241L, 0L, 0L, 0L, 1L),
            // channels = 0x8000_0000L would wrap to Int.MIN_VALUE.
            longArrayOf(4L, 2L, 2L, 24L, 32_000L, 0x8000_0000L, 0L, 1L),
            // negative sampleRate.
            longArrayOf(4L, 2L, 2L, 24L, -32_000L, 2L, 2L, 1L),
        )

        for (meta in badMetas) {
            val engine = ImageEngine.createForTest(
                initiallyLoaded = true,
                session = h3Session(),
                onNativeGenerateVideo = { arrayOf(baseRgb, basePcm, meta) },
            )
            val result = engine.generateVideo(prompt = "wraparound test", width = 4, height = 2, frames = 2)
            assertNull("Metadata with out-of-range fields must be rejected: ${meta.contentToString()}", result)
            assertTrue(engine.state.value is ImageState.Error)
            assertEquals(DualStackArbitrator.ActiveStack.IDLE, DualStackArbitrator.activeStackFlow.value)
        }
    }

    @Test
    fun idleReleasePairingAndConfigRecreationPreserveCleanupOnFailureCancellationAndReload() = runBlocking {
        // 1. After config recreation (isChangingConfigurations=true -> recreated Activity with ownedVideoSession=false),
        // exiting permanently with a resident H3 video session must still release the H3 context, while still-image stays untouched.
        assertEquals(
            H3VideoSessionGuard.DestroyAction.RELEASE_IDLE_VIDEO_CONTEXT,
            H3VideoSessionGuard.decideDestroyAction(
                isChangingConfigurations = false,
                isGenerating = false,
                ownedVideoSession = false,
                imageApiRunning = false,
                imageApiBusy = false,
                hasLoadedH3VideoSession = true,
            ),
        )
        assertEquals(
            H3VideoSessionGuard.DestroyAction.NONE,
            H3VideoSessionGuard.decideDestroyAction(
                isChangingConfigurations = false,
                isGenerating = false,
                ownedVideoSession = false,
                imageApiRunning = true,
                imageApiBusy = false,
                hasLoadedH3VideoSession = true,
            ),
        )

        // 2. Pairing onDrawStarted() with finalizeIdleReleaseAfterLease() in finally drains pending
        // onLowMemory() release even when generateVideo() fails (returns null) or is cancelled.
        val releaseDone = CompletableDeferred<Unit>()
        val releasedReasons = Collections.synchronizedList(mutableListOf<String>())
        val engine = ImageEngine.createForTest(
            initiallyLoaded = true,
            session = h3Session(),
            onNativeGenerateVideo = { null }, // simulate post-load generation failure
        )
        val controllerScope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val controller = ImageIdleReleaseController.Controller(
                scope = controllerScope,
                idleTtlMs = 60_000L,
                backgroundDelayMs = 5_000L,
                retryDelayMs = 50L,
                isImageApiRunning = { false },
                isImageBusy = { DualStackArbitrator.isProcessImageBusy() },
                isImageLoaded = { engine.isLoaded && !engine.isDestroyed },
                releaseIdleImage = { reason ->
                    releasedReasons.add(reason)
                    engine.destroyIfLoaded()
                    releaseDone.complete(Unit)
                    true
                },
                log = {},
            )

            var idleDrawStarted = false
            val token = engine.allocateVideoSessionToken()
            val failedResult = try {
                engine.withVideoLease(
                    sessionToken = token,
                    evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.PROCEED },
                    unloadLlm = { true },
                    onBusy = { throw AssertionError("unexpected busy: $it") },
                    onUnloadFailed = { throw AssertionError("unexpected unload fail") },
                ) {
                    controller.onDrawStarted()
                    idleDrawStarted = true
                    // Low-memory arrives mid-draw while IMAGE lease is held: must be deferred until finish.
                    controller.onLowMemory()
                    assertTrue(controller.isPendingImmediateAfterDraw)
                    engine.generateVideo(prompt = "fails after load", width = 4, height = 2, frames = 2)
                }
            } finally {
                assertTrue(
                    H3VideoSessionGuard.finalizeIdleReleaseAfterLease(
                        drawStarted = idleDrawStarted,
                        engineLoaded = engine.isLoaded,
                        engineDestroyed = engine.isDestroyed,
                        onStandaloneDrawFinished = { controller.onStandaloneDrawFinished() },
                    ),
                )
            }

            assertNull(failedResult)
            withTimeout(5_000L) { releaseDone.await() }
            assertEquals(listOf("on_low_memory"), releasedReasons.toList())
            assertFalse(engine.isLoaded)
        } finally {
            controllerScope.cancel()
        }

        // 3. Cancellation after onDrawStarted() also pairs onStandaloneDrawFinished() and arms IDLE_TTL.
        val engine2 = ImageEngine.createForTest(initiallyLoaded = true, session = h3Session())
        var finishedCalls = 0
        var started2 = false
        try {
            try {
                engine2.withVideoLease(
                    sessionToken = engine2.allocateVideoSessionToken(),
                    evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.PROCEED },
                    unloadLlm = { true },
                    onBusy = { throw AssertionError("unexpected busy: $it") },
                    onUnloadFailed = { throw AssertionError("unexpected unload fail") },
                ) {
                    started2 = true
                    throw CancellationException("config change recreated activity")
                }
            } finally {
                H3VideoSessionGuard.finalizeIdleReleaseAfterLease(
                    drawStarted = started2,
                    engineLoaded = engine2.isLoaded,
                    engineDestroyed = engine2.isDestroyed,
                    onStandaloneDrawFinished = { finishedCalls++ },
                )
            }
            fail("Expected CancellationException")
        } catch (_: CancellationException) {
            // Expected.
        }
        assertEquals("Cancellation while context remains loaded must still pair onStandaloneDrawFinished", 1, finishedCalls)
    }
}
