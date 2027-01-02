package com.mobiinfer.demo

import com.mobiinfer.demo.imagegen.MemoryBudget
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.async
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.util.Collections
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import javax.xml.parsers.DocumentBuilderFactory

class DualStackArbitratorTest {

    private val gib = 1024L * 1024L * 1024L
    private val mib = 1024L * 1024L

    @After
    fun tearDown() {
        DualStackArbitrator.resetForTest()
    }

    @Test
    fun memoryBudgetAccountsForRuntimeVaeComputeAndForbidsMoeCoexistence() {
        // 512x512 hits the 1.0 GiB runtime compute floor; 1024x1024 matches measured 2.80 GiB VAE compute.
        assertEquals(1024L * mib, MemoryBudget.estimatedImageRuntimeComputeBytes(512, 512))
        assertEquals(2867L * mib, MemoryBudget.estimatedImageRuntimeComputeBytes(1024, 1024))
        assertEquals(4096L * mib, MemoryBudget.estimatedImageRuntimeComputeBytes(2048, 2048))
        assertEquals(1024L * mib, MemoryBudget.estimatedImageRuntimeComputeBytes(0, -1))

        // MOSS-Image Q4 (~9.64 GB on disk) at 1024x1024 needs weights + 2.80 GiB VAE + 1.50 GiB reserve (~13.3 GiB).
        val mossQ4Footprint = 9_637_392_649L
        val coldNeed1024 = MemoryBudget.requiredBytesForImage(mossQ4Footprint, 1024, 1024)
        assertEquals(mossQ4Footprint + 2867L * mib + 1536L * mib, coldNeed1024)

        // Flagship 16 GB device with dense chat loaded (~11 GiB free): previously misclassified KEEP under +512 MiB.
        assertFalse(
            "11 GiB free must NOT keep dense chat alongside cold 1024x1024 MOSS-Q4 load",
            MemoryBudget.fitsAlongsideLanguageModel(
                availableBytes = 11L * gib,
                imageFootprintBytes = mossQ4Footprint,
                width = 1024,
                height = 1024,
                isLoadedLanguageModelMoe = false,
            ),
        )

        // 24 GB device with small dense chat loaded (~16 GiB free): fits cleanly.
        assertTrue(
            MemoryBudget.fitsAlongsideLanguageModel(
                availableBytes = 16L * gib,
                imageFootprintBytes = mossQ4Footprint,
                width = 1024,
                height = 1024,
                isLoadedLanguageModelMoe = false,
            ),
        )

        // Warm ImageEngine reuse does not double-charge weight files already excluded from MemAvailable.
        val warmNeed1024 = MemoryBudget.requiredBytesForWarmImageDraw(1024, 1024)
        assertEquals(2867L * mib + 1536L * mib, warmNeed1024)
        assertTrue(
            MemoryBudget.fitsAlongsideLanguageModel(
                availableBytes = 6L * gib,
                imageFootprintBytes = mossQ4Footprint,
                width = 1024,
                height = 1024,
                isLoadedLanguageModelMoe = false,
                imageAlreadyWarm = true,
            ),
        )

        // Hexagon NPU MoE (e.g. Qwen4-35B) MUST NEVER coexist regardless of MemAvailable or warm state.
        assertFalse(
            MemoryBudget.fitsAlongsideLanguageModel(
                availableBytes = 24L * gib,
                imageFootprintBytes = mossQ4Footprint,
                width = 512,
                height = 512,
                isLoadedLanguageModelMoe = true,
                imageAlreadyWarm = false,
            ),
        )
        assertFalse(
            MemoryBudget.fitsAlongsideLanguageModel(
                availableBytes = 24L * gib,
                imageFootprintBytes = mossQ4Footprint,
                width = 512,
                height = 512,
                isLoadedLanguageModelMoe = true,
                imageAlreadyWarm = true,
            ),
        )

        // Externally exposed LLM Local API (:8080) MUST NEVER stay open during image draws.
        assertFalse(
            MemoryBudget.fitsAlongsideLanguageModel(
                availableBytes = 24L * gib,
                imageFootprintBytes = mossQ4Footprint,
                width = 512,
                height = 512,
                isLoadedLanguageModelMoe = false,
                isLlmExternalApiExposed = true,
            ),
        )

        // Overflow-safe saturating addition.
        assertEquals(Long.MAX_VALUE, MemoryBudget.requiredBytesForImage(Long.MAX_VALUE - 10L, 1024, 1024))
    }

    @Test
    fun imageMemoryBudgetRequiresDenseHexagonAndImportedGgufReleaseEvenWhenWarm() {
        val residentModels = listOf(
            RuntimeBackend.NPU_HEXAGON to false,
            RuntimeBackend.GPU_VULKAN to true,
            RuntimeBackend.CPU to true,
        )
        for ((backend, imported) in residentModels) {
            for (warm in listOf(false, true)) {
                assertFalse(
                    "backend=$backend imported=$imported warm=$warm",
                    MemoryBudget.fitsAlongsideLanguageModel(
                        availableBytes = 24L * gib,
                        imageFootprintBytes = 9L * gib,
                        imageAlreadyWarm = warm,
                        loadedBackend = backend,
                        isLoadedLanguageModelImported = imported,
                    ),
                )
            }
        }
    }

    @Test
    fun llmAdmissionEnforcesImageMutualExclusionMoeReleaseAndAsyncTeardownDrain() {
        // Active image draw always rejects LLM regardless of model type or RAM.
        assertEquals(
            DualStackArbitrator.LlmAdmissionAction.REJECT_IMAGE_BUSY,
            DualStackArbitrator.decideLlmAdmission(
                imageActive = true,
                imageLoaded = true,
                pendingImageTeardown = false,
                isTargetLlmMoe = false,
                exposingExternalApi = false,
                memAvailableBytes = 24L * gib,
            ),
        )

        // Queued async ImageEngine.destroy() must always drain before LLM touches HTP0.
        assertEquals(
            DualStackArbitrator.LlmAdmissionAction.RELEASE_IMAGE_FIRST,
            DualStackArbitrator.decideLlmAdmission(
                imageActive = false,
                imageLoaded = false,
                pendingImageTeardown = true,
                isTargetLlmMoe = false,
                exposingExternalApi = false,
                memAvailableBytes = 24L * gib,
            ),
        )

        // Hexagon MoE (Qwen4-35B) ALWAYS releases warm ImageEngine even with 24 GiB free.
        assertEquals(
            DualStackArbitrator.LlmAdmissionAction.RELEASE_IMAGE_FIRST,
            DualStackArbitrator.decideLlmAdmission(
                imageActive = false,
                imageLoaded = true,
                pendingImageTeardown = false,
                isTargetLlmMoe = true,
                exposingExternalApi = false,
                memAvailableBytes = 24L * gib,
            ),
        )

        // Exposing external :8080 Local API always releases warm ImageEngine.
        assertEquals(
            DualStackArbitrator.LlmAdmissionAction.RELEASE_IMAGE_FIRST,
            DualStackArbitrator.decideLlmAdmission(
                imageActive = false,
                imageLoaded = true,
                pendingImageTeardown = false,
                isTargetLlmMoe = false,
                exposingExternalApi = true,
                memAvailableBytes = 24L * gib,
            ),
        )

        // Dense model under 4 GiB or unreadable MemAvailable releases warm ImageEngine.
        assertEquals(
            DualStackArbitrator.LlmAdmissionAction.RELEASE_IMAGE_FIRST,
            DualStackArbitrator.decideLlmAdmission(
                imageActive = false,
                imageLoaded = true,
                pendingImageTeardown = false,
                isTargetLlmMoe = false,
                exposingExternalApi = false,
                memAvailableBytes = MemoryBudget.MIN_FREE_FOR_DENSE_LLM_WITH_WARM_IMAGE_BYTES - 1L,
            ),
        )
        assertEquals(
            DualStackArbitrator.LlmAdmissionAction.RELEASE_IMAGE_FIRST,
            DualStackArbitrator.decideLlmAdmission(
                imageActive = false,
                imageLoaded = true,
                pendingImageTeardown = false,
                isTargetLlmMoe = false,
                exposingExternalApi = false,
                memAvailableBytes = 0L,
            ),
        )

        // Dense model with >= 4 GiB available and no external API may proceed while holding LLM lease.
        assertEquals(
            DualStackArbitrator.LlmAdmissionAction.PROCEED,
            DualStackArbitrator.decideLlmAdmission(
                imageActive = false,
                imageLoaded = true,
                pendingImageTeardown = false,
                isTargetLlmMoe = false,
                exposingExternalApi = false,
                memAvailableBytes = MemoryBudget.MIN_FREE_FOR_DENSE_LLM_WITH_WARM_IMAGE_BYTES,
            ),
        )
    }

    @Test
    fun activeImageLeaseRejectsConcurrentMoeLlmThenReleasesIdleImageBeforeLlmRuns() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        val imageEntered = CompletableDeferred<Unit>()
        val allowImageFinish = CompletableDeferred<Unit>()
        val imageLoaded = AtomicBoolean(true)
        val events = Collections.synchronizedList(mutableListOf<String>())

        // 1. Simulate active MOSS-Image VAE decode holding the IMAGE lease.
        val imageJob = launch(Dispatchers.Default) {
            lease.withImageLease(
                evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.PROCEED },
                unloadLlm = { true },
                onBusy = { reason -> throw AssertionError("Unexpected busy: $reason") },
                onUnloadFailed = { throw AssertionError("Unexpected unload failure") },
            ) {
                events.add("image-start")
                imageEntered.complete(Unit)
                allowImageFinish.await()
                events.add("image-end")
            }
        }
        imageEntered.await()
        assertEquals(DualStackArbitrator.ActiveStack.IMAGE, lease.activeStackFlow.value)

        // 2. Concurrent Qwen4-35B chat turn MUST fail fast with DualStackBusyException (no HTP0 overlap).
        try {
            lease.withLlmLease(
                isTargetLlmMoe = true,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { imageLoaded.get() },
                releaseIdleImage = { events.add("unexpected-release") },
                drainImageTeardown = { events.add("unexpected-drain") },
            ) {
                events.add("unexpected-llm")
            }
            fail("Expected DualStackBusyException while image draw holds IMAGE lease")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, e.reason)
        }

        // 2b. Concurrent second image draw MUST fail fast with IMAGE_GENERATION_ACTIVE (distinct from LLM_GENERATION_ACTIVE).
        var imageBusyReason: DualStackBusyException.Reason? = null
        try {
            lease.withImageLease(
                evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.PROCEED },
                unloadLlm = { true },
                onBusy = { reason ->
                    imageBusyReason = reason
                    throw DualStackBusyException(reason, "busy")
                },
                onUnloadFailed = { throw AssertionError("Unexpected unload failure") },
            ) {
                events.add("unexpected-second-image")
            }
            fail("Expected concurrent image draw to be rejected")
        } catch (_: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, imageBusyReason)
        }

        // 3. Finish image draw -> IMAGE lease releases cleanly, ImageEngine remains warm & idle.
        allowImageFinish.complete(Unit)
        imageJob.join()
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)

        // 4. Subsequent Qwen4-35B MoE turn MUST synchronously release idle ImageEngine + drain barrier before running.
        lease.withLlmLease(
            isTargetLlmMoe = true,
            memAvailableBytes = { 16L * gib },
            isExternalImageBusy = { false },
            isImageLoaded = { imageLoaded.get() },
            releaseIdleImage = {
                assertEquals(DualStackArbitrator.ActiveStack.TRANSITIONING, lease.activeStackFlow.value)
                events.add("release-idle-image")
                imageLoaded.set(false)
            },
            drainImageTeardown = { events.add("drain-image-barrier") },
        ) {
            assertEquals(DualStackArbitrator.ActiveStack.LLM, lease.activeStackFlow.value)
            events.add("llm-moe-run")
        }

        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
        assertFalse(imageLoaded.get())
        assertEquals(
            listOf("image-start", "image-end", "release-idle-image", "drain-image-barrier", "llm-moe-run"),
            events.toList(),
        )
    }

    @Test
    fun zeroToctouWindowDuringLlmUnloadBlocksIncomingLlmTurnsAndRecoversOnFailure() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        val unloadStarted = CompletableDeferred<Unit>()
        val allowUnloadFinish = CompletableDeferred<Unit>()
        val events = Collections.synchronizedList(mutableListOf<String>())

        // 1. Image API enters EVICTING_LLM_FOR_IMAGE and starts unloading idle MoE LLM.
        val imageJob = async(Dispatchers.Default) {
            lease.withImageLease(
                evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST },
                unloadLlm = {
                    events.add("unload-start")
                    unloadStarted.complete(Unit)
                    allowUnloadFinish.await()
                    events.add("unload-done")
                    true
                },
                onLlmUnloaded = { events.add("on-unloaded") },
                onBusy = { reason -> error("unexpected busy: $reason") },
                onUnloadFailed = { error("unexpected unload fail") },
            ) {
                events.add("image-exec")
                "ok"
            }
        }
        unloadStarted.await()
        assertEquals(DualStackArbitrator.ActiveStack.TRANSITIONING, lease.activeStackFlow.value)

        // 2. While LLM unload is in flight, a racing LLM turn MUST be rejected (zero TOCTOU gap).
        try {
            lease.withLlmLease(
                isTargetLlmMoe = true,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { false },
                releaseIdleImage = {},
                drainImageTeardown = {},
            ) {
                events.add("racing-llm-must-not-run")
            }
            fail("Expected DualStackBusyException while image is evicting LLM")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, e.reason)
        }

        // 3. Complete unload -> image promotes atomically to IMAGE lease and finishes.
        allowUnloadFinish.complete(Unit)
        assertEquals("ok", imageJob.await())
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
        assertEquals(listOf("unload-start", "unload-done", "on-unloaded", "image-exec"), events.toList())

        // 4. Failed LLM unload must roll back transition cleanly so subsequent operations are never wedged.
        try {
            lease.withImageLease(
                evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST },
                unloadLlm = { false },
                onLlmUnloaded = { fail("onLlmUnloaded must not run on failed unload") },
                onBusy = { reason -> throw AssertionError("unexpected busy: $reason") },
                onUnloadFailed = { throw IllegalStateException("unload-failed") },
            ) {
                fail("block must not run on failed unload")
            }
        } catch (e: IllegalStateException) {
            assertEquals("unload-failed", e.message)
        }
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
        assertFalse(lease.isImageActive)
        assertFalse(lease.isLlmActive)
    }

    @Test
    fun cancellationDuringEvictionAndFailedImageReleaseNeverLeaveStuckTransition() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()

        // Cancellation during image->LLM eviction must propagate and reset transition.
        try {
            lease.withImageLease(
                evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST },
                unloadLlm = { throw CancellationException("caller cancelled") },
                onBusy = { reason -> throw AssertionError("unexpected busy: $reason") },
                onUnloadFailed = { throw AssertionError("unexpected unload fail") },
            ) {
                fail("block must not run")
            }
            fail("CancellationException must propagate")
        } catch (_: CancellationException) {
            // Expected.
        }
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)

        // If releaseIdleImage leaves ImageEngine still loaded, LLM must refuse to run alongside it.
        try {
            lease.withLlmLease(
                isTargetLlmMoe = true,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { true },
                releaseIdleImage = { /* simulates silent no-op release */ },
                drainImageTeardown = {},
            ) {
                fail("LLM must not run when idle ImageEngine failed to release")
            }
            fail("Expected DualStackBusyException")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, e.reason)
        }
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
    }

    @Test
    fun exclusiveLlmLeaseRejectsNormalAndExclusiveOverlapAndReleasesOnFailure() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        suspend fun withLease(exclusive: Boolean, block: suspend () -> Unit) =
            lease.withLlmLease(
                isTargetLlmMoe = true,
                memAvailableBytes = { 0L },
                isExternalImageBusy = { false },
                isImageLoaded = { false },
                releaseIdleImage = {},
                drainImageTeardown = {},
                exclusive = exclusive,
                block = block,
            )

        suspend fun assertBusy(exclusive: Boolean) {
            try {
                withLease(exclusive) { fail("Competing LLM acquired a lease") }
                fail("Expected the competing LLM to be rejected")
            } catch (error: DualStackBusyException) {
                assertEquals(DualStackBusyException.Reason.LLM_GENERATION_ACTIVE, error.reason)
            }
        }

        withLease(false) { assertBusy(true) }
        try {
            withLease(true) {
                assertBusy(false)
                assertBusy(true)
                throw CancellationException("Stop Omni")
            }
            fail("Expected cancellation to propagate")
        } catch (error: CancellationException) {
            assertEquals("Stop Omni", error.message)
        }
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
        withLease(false) { assertEquals(1, lease.snapshot().llmLeases) }
    }

    @Test
    fun reentrantLlmLeaseAndQueuedAsyncTeardownDrainAndFlowCollectorWorkCleanly() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        val drains = AtomicInteger(0)
        val events = Collections.synchronizedList(mutableListOf<String>())

        // Queue async ImageEngine.destroy() teardown -> first LLM call drains barrier once, second does not.
        lease.destroyImageEngineAsync { events.add("enqueue-destroy") }
        assertTrue(lease.hasPendingImageTeardown())

        lease.withLlmLease(
            isTargetLlmMoe = false,
            memAvailableBytes = { 16L * gib },
            isExternalImageBusy = { false },
            isImageLoaded = { false },
            releaseIdleImage = {},
            drainImageTeardown = {
                drains.incrementAndGet()
                events.add("drain")
            },
        ) {
            events.add("outer-llm")
            // Nested LLM lease (models prepareLocalApiModel -> loadModel after image was already released/drained).
            lease.withLlmLease(
                isTargetLlmMoe = true,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { false },
                releaseIdleImage = {},
                drainImageTeardown = { drains.incrementAndGet() },
            ) {
                events.add("inner-llm")
                assertEquals(2, lease.snapshot().llmLeases)
            }
            assertEquals(1, lease.snapshot().llmLeases)
            assertEquals(DualStackArbitrator.ActiveStack.LLM, lease.activeStackFlow.value)
        }
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
        assertFalse(lease.hasPendingImageTeardown())
        assertEquals(1, drains.get())
        assertEquals(listOf("enqueue-destroy", "drain", "outer-llm", "inner-llm"), events.toList())

        // Verify FlowCollector.emit inside withLlmLease + flowOn(singleThreadDispatcher) preserves coroutine context.
        val executor = Executors.newSingleThreadExecutor()
        try {
            val dispatcher = executor.asCoroutineDispatcher()
            val tokens = flow {
                lease.withLlmLease(
                    isTargetLlmMoe = true,
                    memAvailableBytes = { 16L * gib },
                    isExternalImageBusy = { false },
                    isImageLoaded = { false },
                    releaseIdleImage = {},
                    drainImageTeardown = {},
                ) {
                    emit("hello")
                    emit(" world")
                }
            }.flowOn(dispatcher).toList()
            assertEquals(listOf("hello", " world"), tokens)
            assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
        } finally {
            executor.shutdownNow()
        }
    }

    @Test
    fun awaitLlmIdleUnblocksWhenUnwindingChatTurnReleasesLeaseAndTimesOutWhenBusy() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        val llmEntered = CompletableDeferred<Unit>()
        val releaseLlm = CompletableDeferred<Unit>()

        val llmJob = launch(Dispatchers.Default) {
            lease.withLlmLease(
                isTargetLlmMoe = true,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { false },
                releaseIdleImage = {},
                drainImageTeardown = {},
            ) {
                llmEntered.complete(Unit)
                releaseLlm.await()
            }
        }
        llmEntered.await()

        // Short timeout expires while LLM stays busy.
        assertFalse(lease.awaitLlmIdle(timeoutMs = 30L, pollIntervalMs = 5L))

        // Releasing LLM lets awaitLlmIdle succeed promptly.
        val waiter = async(Dispatchers.Default) {
            lease.awaitLlmIdle(timeoutMs = 2_000L, pollIntervalMs = 5L)
        }
        releaseLlm.complete(Unit)
        llmJob.join()
        assertTrue(waiter.await())
    }

    @Test
    fun concurrentLlmEscalationCannotBypassImageReleaseOrTeardownDrain() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        val denseEntered = CompletableDeferred<Unit>()
        val allowDenseFinish = CompletableDeferred<Unit>()
        val imageLoaded = AtomicBoolean(true)

        // 1. Dense chat holds llmLeases=1 while warm ImageEngine remains resident (>= 4 GiB free).
        val denseJob = launch(Dispatchers.Default) {
            lease.withLlmLease(
                isTargetLlmMoe = false,
                exposingExternalApi = false,
                memAvailableBytes = { 8L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { imageLoaded.get() },
                releaseIdleImage = { throw AssertionError("Dense chat with 8 GiB must not release image") },
                drainImageTeardown = {},
            ) {
                denseEntered.complete(Unit)
                allowDenseFinish.await()
            }
        }
        denseEntered.await()
        assertEquals(1, lease.snapshot().llmLeases)

        // 2. Concurrent MoE loadModel MUST NOT bypass image release via llmLeases > 0 fast path.
        try {
            lease.withLlmLease(
                isTargetLlmMoe = true,
                exposingExternalApi = false,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { imageLoaded.get() },
                releaseIdleImage = { throw AssertionError("Must not evict while another LLM lease is active") },
                drainImageTeardown = {},
            ) {
                fail("MoE load must not bypass warm ImageEngine release while dense turn holds llmLeases=1")
            }
            fail("Expected DualStackBusyException")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.LLM_GENERATION_ACTIVE, e.reason)
        }

        // 3. Concurrent :8080 startLocalApi MUST NOT bypass image release either.
        try {
            lease.withLlmLease(
                isTargetLlmMoe = false,
                exposingExternalApi = true,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { imageLoaded.get() },
                releaseIdleImage = { throw AssertionError("Must not evict while another LLM lease is active") },
                drainImageTeardown = {},
            ) {
                fail("External API bind must not bypass warm ImageEngine release")
            }
            fail("Expected DualStackBusyException")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.LLM_GENERATION_ACTIVE, e.reason)
        }

        // 4. Queuing an async ImageEngine.destroy() while llmLeases=1 prevents new LLM entries from bypassing drain.
        lease.destroyImageEngineAsync { imageLoaded.set(false) }
        try {
            lease.withLlmLease(
                isTargetLlmMoe = false,
                exposingExternalApi = false,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { false },
                releaseIdleImage = {},
                drainImageTeardown = { throw AssertionError("Must not enter transition while llmLeases > 0") },
            ) {
                fail("Pending async teardown must not be bypassed while llmLeases=1")
            }
            fail("Expected DualStackBusyException")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.LLM_GENERATION_ACTIVE, e.reason)
        }

        allowDenseFinish.complete(Unit)
        denseJob.join()
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
        assertTrue(lease.hasPendingImageTeardown())
    }

    @Test
    fun opportunisticPrewarmHoldsLlmLeaseAndNeverEvictsWarmImage() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        val releaseCalls = AtomicInteger(0)

        // With allowImageEviction=false and warm ImageEngine loaded -> skips without evicting image.
        try {
            lease.withLlmLease(
                isTargetLlmMoe = true,
                allowImageEviction = false,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { true },
                releaseIdleImage = { releaseCalls.incrementAndGet() },
                drainImageTeardown = {},
            ) {
                fail("Opportunistic prewarm must not run alongside warm ImageEngine")
            }
            fail("Expected DualStackBusyException")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, e.reason)
        }
        assertEquals(0, releaseCalls.get())

        // When no image is loaded, prewarm acquires LLM lease and blocks concurrent :8081 Image API draws.
        val prewarmEntered = CompletableDeferred<Unit>()
        val allowPrewarmFinish = CompletableDeferred<Unit>()
        val prewarmJob = launch(Dispatchers.Default) {
            lease.withLlmLease(
                isTargetLlmMoe = true,
                allowImageEviction = false,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { false },
                releaseIdleImage = {},
                drainImageTeardown = {},
            ) {
                prewarmEntered.complete(Unit)
                allowPrewarmFinish.await()
            }
        }
        prewarmEntered.await()
        assertTrue(lease.isLlmActive)

        var busyReason: DualStackBusyException.Reason? = null
        try {
            lease.withImageLease(
                evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.PROCEED },
                unloadLlm = { true },
                onBusy = { reason ->
                    busyReason = reason
                    throw DualStackBusyException(reason, "busy")
                },
                onUnloadFailed = { throw AssertionError("unexpected") },
            ) {
                fail("Image API must not overlap active vision mmproj prewarm")
            }
            fail("Expected DualStackBusyException")
        } catch (_: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.LLM_GENERATION_ACTIVE, busyReason)
        }

        allowPrewarmFinish.complete(Unit)
        prewarmJob.join()
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
    }

    @Test
    fun teardownQueuedAfterDrainBlocksAdmissionUntilRetry() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        lease.destroyImageEngineAsync {}
        var drains = 0
        var runs = 0
        suspend fun attempt() {
            lease.withLlmLease(
                isTargetLlmMoe = true,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { false },
                releaseIdleImage = {},
                drainImageTeardown = {
                    drains++
                    // Another destroy is queued immediately after the FIFO barrier.
                    if (drains == 1) lease.destroyImageEngineAsync {}
                },
            ) { runs++ }
        }
        try {
            attempt()
            throw AssertionError("LLM started while a newer teardown was pending")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, e.reason)
        }
        assertEquals(0, runs)
        assertTrue(lease.hasPendingImageTeardown())
        assertEquals(DualStackArbitrator.Transition.NONE, lease.snapshot().transition)
        attempt()
        assertEquals(2, drains)
        assertEquals(1, runs)
        assertFalse(lease.hasPendingImageTeardown())
    }

    @Test
    fun teardownStillBeingEnqueuedAtLeaseCommitPreventsLlmStart() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        val started = CompletableDeferred<Unit>()
        val finish = CompletableDeferred<Unit>()
        lease.destroyImageEngineAsync {}
        val destroy = launch(Dispatchers.Default, start = kotlinx.coroutines.CoroutineStart.LAZY) {
            lease.destroyImageEngineAsync {
                started.complete(Unit)
                runBlocking { finish.await() }
            }
        }
        try {
            lease.withLlmLease(
                isTargetLlmMoe = true,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { false },
                releaseIdleImage = {},
                drainImageTeardown = {
                    destroy.start()
                    kotlinx.coroutines.withTimeout(5000) { started.await() }
                },
            ) { fail("LLM must not start while destroy is enqueuing") }
            fail("expected busy")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, e.reason)
        } finally {
            finish.complete(Unit)
            destroy.join()
        }
        assertEquals(0, lease.snapshot().llmLeases)
        assertEquals(DualStackArbitrator.Transition.NONE, lease.snapshot().transition)
        assertTrue(lease.hasPendingImageTeardown())
    }

    @Test
    fun destroyImageEngineAsyncClosesBidirectionalEnqueueRaceAndReleaseIfUnownedGuardsActiveImage() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        val destroyEntered = CompletableDeferred<Unit>()
        val allowDestroyEnqueueFinish = CompletableDeferred<Unit>()
        val events = Collections.synchronizedList(mutableListOf<String>())

        // 1. Thread A is mid-way through destroyImageEngineAsync (before freeNative() is enqueued).
        val destroyJob = launch(Dispatchers.Default) {
            lease.destroyImageEngineAsync {
                events.add("destroy-begin")
                destroyEntered.complete(Unit)
                runBlocking { allowDestroyEnqueueFinish.await() }
                events.add("destroy-enqueued")
            }
        }
        destroyEntered.await()
        assertTrue("Active destroy enqueue must mark image active", lease.isImageActive)
        assertEquals(DualStackArbitrator.ActiveStack.TRANSITIONING, lease.activeStackFlow.value)

        // 2. Concurrent LLM cannot slip past drainImageTeardown before destroy() finishes enqueuing.
        try {
            lease.withLlmLease(
                isTargetLlmMoe = true,
                memAvailableBytes = { 16L * gib },
                isExternalImageBusy = { false },
                isImageLoaded = { false },
                releaseIdleImage = {},
                drainImageTeardown = { events.add("premature-drain") },
            ) {
                events.add("premature-llm")
            }
            fail("Expected DualStackBusyException while destroyImageEngineAsync is enqueuing")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, e.reason)
        }

        // 3. Once destroy() returns, pendingTeardown is atomically visible and next LLM drains after enqueue.
        allowDestroyEnqueueFinish.complete(Unit)
        destroyJob.join()
        assertFalse(lease.isImageActive)
        assertTrue(lease.hasPendingImageTeardown())

        lease.withLlmLease(
            isTargetLlmMoe = true,
            memAvailableBytes = { 16L * gib },
            isExternalImageBusy = { false },
            isImageLoaded = { false },
            releaseIdleImage = {},
            drainImageTeardown = { events.add("post-enqueue-drain") },
        ) {
            events.add("llm-run")
        }
        assertEquals(
            listOf("destroy-begin", "destroy-enqueued", "post-enqueue-drain", "llm-run"),
            events.toList(),
        )

        // 4. releaseIdleImageIfUnowned MUST skip while an IMAGE lease is active (protects :8081 draw).
        val imageEntered = CompletableDeferred<Unit>()
        val allowImageDone = CompletableDeferred<Unit>()
        val imageJob = launch(Dispatchers.Default) {
            lease.withImageLease(
                evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.PROCEED },
                unloadLlm = { true },
                onBusy = { throw AssertionError("unexpected busy") },
                onUnloadFailed = { throw AssertionError("unexpected fail") },
            ) {
                imageEntered.complete(Unit)
                allowImageDone.await()
            }
        }
        imageEntered.await()
        val releasedWhileBusy = lease.releaseIdleImageIfUnowned(
            isExternalImageBusy = { false },
            release = { throw AssertionError("Must not free ImageEngine while IMAGE lease is active") },
        )
        assertFalse(releasedWhileBusy)
        allowImageDone.complete(Unit)
        imageJob.join()

        // 5. Once unowned, releaseIdleImageIfUnowned executes under TRANSITIONING (blocking concurrent image API).
        val relEntered = CompletableDeferred<Unit>()
        val allowRelFinish = CompletableDeferred<Unit>()
        val relJob = async(Dispatchers.Default) {
            lease.releaseIdleImageIfUnowned(
                isExternalImageBusy = { false },
                release = {
                    relEntered.complete(Unit)
                    allowRelFinish.await()
                },
            )
        }
        relEntered.await()
        assertEquals(DualStackArbitrator.ActiveStack.TRANSITIONING, lease.activeStackFlow.value)
        try {
            lease.withImageLease(
                evaluateAdmission = { DualStackArbitrator.ImageAdmissionAction.PROCEED },
                unloadLlm = { true },
                onBusy = { reason -> throw DualStackBusyException(reason, "busy") },
                onUnloadFailed = { throw AssertionError("unexpected") },
            ) {
                fail("Image API must not slip in during releaseIdleImageIfUnowned")
            }
            fail("Expected DualStackBusyException")
        } catch (_: DualStackBusyException) {
            // Expected.
        }
        allowRelFinish.complete(Unit)
        assertTrue(relJob.await())
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, lease.activeStackFlow.value)
    }

    @Test
    fun memAvailableProbeRunsOutsideArbitratorLock() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        val probeEntered = CompletableDeferred<Unit>()
        val allowProbeFinish = CompletableDeferred<Unit>()

        val llmJob = launch(Dispatchers.Default) {
            lease.withLlmLease(
                isTargetLlmMoe = false,
                memAvailableBytes = {
                    probeEntered.complete(Unit)
                    runBlocking { allowProbeFinish.await() }
                    8L * gib
                },
                isExternalImageBusy = { false },
                isImageLoaded = { true },
                releaseIdleImage = {},
                drainImageTeardown = {},
            ) {
                Unit
            }
        }
        probeEntered.await()
        // If `memAvailableBytes()` held `lock`, calling `lease.snapshot()` from another thread would deadlock here.
        val snap = async(Dispatchers.IO) { lease.snapshot() }.await()
        assertEquals(DualStackArbitrator.ActiveStack.IDLE, snap.activeStack)
        allowProbeFinish.complete(Unit)
        llmJob.join()
    }

    @Test
    fun imageMemoryResourcesHaveFourLocaleKeyParityAndNoCjkLeaks() {
        val mainDir = listOf(File("src/main"), File("app/src/main"))
            .firstOrNull { File(it, "res/values/image_memory.xml").isFile }
            ?: error("Unable to locate app/src/main from ${File(".").absolutePath}")
        val resDir = File(mainDir, "res")
        val buckets = listOf(
            "values/image_memory.xml",
            "values-zh/image_memory.xml",
            "values-b+zh+Hant/image_memory.xml",
            "values-de/image_memory.xml",
        )
        val cjkRegex = Regex("[\u4E00-\u9FFF]")
        val factory = DocumentBuilderFactory.newInstance()
        val parsed = LinkedHashMap<String, LinkedHashMap<String, String>>()
        for (rel in buckets) {
            val file = File(resDir, rel)
            assertTrue("Missing $rel", file.isFile)
            val doc = factory.newDocumentBuilder().parse(file)
            val nodes = doc.getElementsByTagName("string")
            val map = LinkedHashMap<String, String>()
            for (i in 0 until nodes.length) {
                val elem = nodes.item(i) as org.w3c.dom.Element
                map[elem.getAttribute("name")] = elem.textContent ?: ""
            }
            parsed[rel] = map
        }

        val enKeys = parsed.getValue("values/image_memory.xml").keys
        assertTrue(enKeys.contains("image_llm_busy_conflict"))
        assertTrue(enKeys.contains("chat_image_busy_conflict"))
        for ((rel, map) in parsed) {
            assertEquals("$rel keys must match values/image_memory.xml", enKeys, map.keys)
            if (rel == "values/image_memory.xml" || rel == "values-de/image_memory.xml") {
                for ((k, v) in map) {
                    assertFalse("Unexpected CJK in $rel:$k", cjkRegex.containsMatchIn(v))
                }
            }
        }
    }
}
