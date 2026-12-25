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
    fun reentrantLlmLeaseAndQueuedAsyncTeardownDrainAndFlowCollectorWorkCleanly() = runBlocking {
        val lease = DualStackArbitrator.LeaseEngine()
        val drains = AtomicInteger(0)
        val events = Collections.synchronizedList(mutableListOf<String>())

        // Queue async ImageEngine.destroy() teardown -> first LLM call drains barrier once, second does not.
        lease.markImageTeardownQueued()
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
            // Nested LLM lease (models prepareLocalApiModel -> loadModel).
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
        assertEquals(listOf("drain", "outer-llm", "inner-llm"), events.toList())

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
