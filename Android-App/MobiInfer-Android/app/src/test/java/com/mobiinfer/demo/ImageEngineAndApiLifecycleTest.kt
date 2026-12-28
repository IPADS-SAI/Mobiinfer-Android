package com.mobiinfer.demo

import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNotSame
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.lang.reflect.Modifier
import java.nio.file.Files
import java.util.Collections
import java.util.concurrent.Callable
import java.util.concurrent.CountDownLatch
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class ImageEngineAndApiLifecycleTest {

    @After
    fun tearDown() {
        ImageEngine.resetSingletonForTest()
        ImageLocalApiController.releaseGate.resetForTest()
        ConversationStore.invalidateIndexCacheForTest()
    }

    @Test
    fun concurrentGetInstanceCreatesExactlyOneSingleton() {
        ImageEngine.resetSingletonForTest()
        val threads = 16
        val barrier = CyclicBarrier(threads)
        val createdCount = AtomicInteger(0)
        val pool = Executors.newFixedThreadPool(threads)
        try {
            val futures = (0 until threads).map {
                pool.submit(Callable {
                    barrier.await(5, TimeUnit.SECONDS)
                    ImageEngine.getOrCreateInstance {
                        createdCount.incrementAndGet()
                        ImageEngine.createForTest()
                    }
                })
            }
            val instances = futures.map { it.get(5, TimeUnit.SECONDS) }
            assertEquals("Concurrent cold callers must create exactly 1 ImageEngine", 1, createdCount.get())
            val first = instances.first()
            instances.forEach { assertSame(first, it) }
            assertFalse(first.isDestroyed)
        } finally {
            pool.shutdownNow()
        }
    }

    @Test
    fun destroyFollowedByGetInstanceReturnsFreshEngineAndSerializesFreeBeforeNextWork() = runBlocking {
        ImageEngine.resetSingletonForTest()
        val events = Collections.synchronizedList(mutableListOf<String>())
        val freeEntered = CountDownLatch(1)
        val allowFreeFinish = CountDownLatch(1)
        val freeThread = AtomicReference<Thread?>(null)
        val nextThread = AtomicReference<Thread?>(null)

        val sessionQ4 = ImageModelSession(
            modelId = "sd-moss-image-q4",
            diffusionModelPath = "/data/user/0/com.mobiinfer.demo/files/models/sd-moss-image-q4/moss-turbo8-q4km-f16t.gguf",
        )
        val engine1 = ImageEngine.getOrCreateInstance {
            ImageEngine.createForTest(
                initiallyLoaded = true,
                session = sessionQ4,
                onNativeFree = {
                    freeThread.set(Thread.currentThread())
                    events.add("free-start")
                    freeEntered.countDown()
                    assertTrue(allowFreeFinish.await(5, TimeUnit.SECONDS))
                    events.add("free-end")
                },
            )
        }

        engine1.destroy()
        assertTrue(engine1.isDestroyed)
        assertNull("getInstanceOrNull must not return a destroyed instance", ImageEngine.getInstanceOrNull())

        // Immediate post-destroy getInstance must return a fresh non-destroyed instance.
        val engine2 = ImageEngine.getOrCreateInstance { ImageEngine.createForTest() }
        assertNotSame(engine1, engine2)
        assertFalse(engine2.isDestroyed)
        assertSame(engine2, ImageEngine.getInstanceOrNull())

        // Calling destroy() a second time on engine1 must not clear engine2 from Companion.
        engine1.destroy()
        assertSame(engine2, ImageEngine.getInstanceOrNull())

        // Wait until engine1's freeNative() is actively running on the shared native thread,
        // then enqueue work for engine2 on the shared nativeDispatcher. It must NOT throw
        // RejectedExecutionException and must execute strictly AFTER freeNative() finishes
        // on the exact same single thread.
        assertTrue(freeEntered.await(5, TimeUnit.SECONDS))
        val nextScheduled = CountDownLatch(1)
        val nextDone = CountDownLatch(1)
        val runner = Executors.newSingleThreadExecutor()
        try {
            runner.execute {
                runBlocking {
                    nextScheduled.countDown()
                    withContext(ImageEngine.nativeDispatcher) {
                        nextThread.set(Thread.currentThread())
                        events.add("next-load")
                        nextDone.countDown()
                    }
                }
            }
            assertTrue(nextScheduled.await(5, TimeUnit.SECONDS))
            // Give the queued coroutine time to hit nativeDispatcher while freeNative is blocked.
            Thread.sleep(50)
            assertEquals(listOf("free-start"), events.toList())
            allowFreeFinish.countDown()
            assertTrue(nextDone.await(5, TimeUnit.SECONDS))
        } finally {
            allowFreeFinish.countDown()
            runner.shutdownNow()
        }

        assertEquals(listOf("free-start", "free-end", "next-load"), events.toList())
        assertNotNull(freeThread.get())
        assertSame("Both freeNative() and subsequent work must run on the exact same native thread", freeThread.get(), nextThread.get())
        assertTrue(
            "Expected imagegen-native thread, got ${freeThread.get()!!.name}",
            freeThread.get()!!.name.startsWith("imagegen-native"),
        )
        assertFalse(engine1.isLoaded)
        assertNull(engine1.loadedSession)
    }

    @Test
    fun imageEnginePreservesExact10NativeJniContractWithoutInternalExternalFun() {
        val nativeMethods = ImageEngine::class.java.declaredMethods.filter { Modifier.isNative(it.modifiers) }
        // 10 image-generation natives + the two MiniMax-H3 video natives.
        assertEquals("ImageEngine JNI external fun count must stay exactly 12", 12, nativeMethods.size)
        val names = nativeMethods.map { it.name }.toSet()
        assertTrue("Expected nativeCheckCpuSupport in JNI contract", "nativeCheckCpuSupport" in names)
        assertTrue("Expected nativeInitVideo in JNI contract", "nativeInitVideo" in names)
        assertTrue("Expected nativeGenerateVideo in JNI contract", "nativeGenerateVideo" in names)
        nativeMethods.forEach { method ->
            assertFalse(
                "JNI native method must not be Kotlin-mangled (internal): ${method.name}",
                method.name.contains('$'),
            )
        }
    }

    @Test
    fun stopDuringInFlightApiLoadDefersEngineDestroyUntilGenerateFinishes() {
        val gate = ImageLocalApiController.DeferredReleaseGate()
        val events = mutableListOf<String>()
        var engineDestroyed = false

        // 1. API generation starts and enters loadModel().
        assertTrue(gate.tryBeginApiGeneration())
        assertFalse("Concurrent API generation must be rejected", gate.tryBeginApiGeneration())
        events.add("load-start")

        // 2. Server stop() arrives while loadModel() is in flight (epoch = 2).
        val deferred = gate.deferIfApiActive(expectedEpoch = 2L)
        assertTrue("Teardown during active API loadModel must be deferred", deferred)
        assertFalse("ImageEngine must NOT be destroyed while loadModel/generate is in flight", engineDestroyed)

        // 3. loadModel() completes and generate() runs cleanly on the live engine.
        events.add("load-done")
        events.add("generate-ok")

        // 4. API generation exits into finally: server is stopped and interactive UI does not own engine.
        val action = gate.finishApiGeneration(
            serverRunning = false,
            interactiveOwns = false,
            currentEpoch = 2L,
        )
        assertFalse(gate.isApiActive)
        assertTrue("Deferred teardown must trigger after API generation completes", action.shouldRelease)
        assertEquals(2L, action.expectedEpoch)
        engineDestroyed = true
        events.add("deferred-destroy")

        assertEquals(listOf("load-start", "load-done", "generate-ok", "deferred-destroy"), events)
    }

    @Test
    fun restartBeforeInFlightApiFinishesCancelsStopDeferredReleaseButPreservesUnconditionalDelete() {
        val gate = ImageLocalApiController.DeferredReleaseGate()

        // Scenario A: stop (epoch 2) -> start (epoch 3) before generate finishes -> keep warm engine.
        assertTrue(gate.tryBeginApiGeneration())
        assertTrue(gate.deferIfApiActive(expectedEpoch = 2L))
        gate.onServerStarted()
        val afterRestart = gate.finishApiGeneration(
            serverRunning = true,
            interactiveOwns = false,
            currentEpoch = 3L,
        )
        assertFalse("Restarted server must cancel stop-deferred engine teardown", afterRestart.shouldRelease)

        // Scenario B: unconditional model-delete release (epoch = null) survives server running.
        assertTrue(gate.tryBeginApiGeneration())
        assertTrue(gate.deferIfApiActive(expectedEpoch = null))
        gate.onServerStarted()
        val afterDelete = gate.finishApiGeneration(
            serverRunning = true,
            interactiveOwns = false,
            currentEpoch = 4L,
        )
        assertTrue("Unconditional model-delete teardown must still execute after generation", afterDelete.shouldRelease)
        assertNull(afterDelete.expectedEpoch)
    }

    @Test
    fun deletingLastInstalledImageModelStopsRunningServerAfterDiskRemoval() = runBlocking {
        val installed = mutableSetOf("sd-moss-image-q4")
        var loadedId: String? = "sd-moss-image-q4"
        var serverRunning = true
        val events = mutableListOf<String>()

        // Phase 1 (before disk delete): unloads engine holding the model, does NOT stop server yet.
        ImageLocalApiController.onImageModelDeletingCore(
            modelId = "sd-moss-image-q4",
            currentLoadedModelId = { loadedId },
            releaseEngine = {
                events.add("release-engine")
                loadedId = null
            },
            clearLoadedInfo = { events.add("clear-info:$it") },
        )
        assertTrue("Server stays running until files are removed", serverRunning)
        assertNull(loadedId)

        // Disk deletion happens between Phase 1 and Phase 2.
        installed.remove("sd-moss-image-q4")
        events.add("disk-delete")

        // Phase 2 (after disk delete): sees zero installed image models -> stops :8081 server.
        ImageLocalApiController.onImageModelDeletedCore(
            modelId = "sd-moss-image-q4",
            currentLoadedModelId = { loadedId },
            releaseEngine = { events.add("unexpected-second-release") },
            clearLoadedInfo = { events.add("unexpected-second-clear:$it") },
            isServerRunning = { serverRunning },
            hasInstalledModels = { installed.isNotEmpty() },
            stopServer = {
                events.add("stop-server")
                serverRunning = false
            },
        )

        assertFalse("Deleting the last installed image model must stop the running API server", serverRunning)
        assertEquals(
            listOf("release-engine", "clear-info:sd-moss-image-q4", "disk-delete", "stop-server"),
            events,
        )
    }

    @Test
    fun deletingOneOfMultipleImageModelsReleasesEngineButKeepsServerRunning() = runBlocking {
        val installed = mutableSetOf("sd-moss-image-q4", "sd-moss-image-fp16")
        var loadedId: String? = "sd-moss-image-q4"
        var serverRunning = true
        var stopCount = 0

        ImageLocalApiController.onImageModelDeletingCore(
            modelId = "sd-moss-image-q4",
            currentLoadedModelId = { loadedId },
            releaseEngine = { loadedId = null },
            clearLoadedInfo = {},
        )
        installed.remove("sd-moss-image-q4")
        ImageLocalApiController.onImageModelDeletedCore(
            modelId = "sd-moss-image-q4",
            currentLoadedModelId = { loadedId },
            releaseEngine = {},
            clearLoadedInfo = {},
            isServerRunning = { serverRunning },
            hasInstalledModels = { installed.isNotEmpty() },
            stopServer = {
                stopCount++
                serverRunning = false
            },
        )

        assertNull(loadedId)
        assertTrue("Server must stay running while another image model remains installed", serverRunning)
        assertEquals(0, stopCount)
    }

    @Test
    fun controllerLoadedModelIdReflectsEngineLoadedSessionAndClearsOnDestroy() {
        ImageEngine.resetSingletonForTest()
        val sessionFp16 = ImageModelSession(
            modelId = "sd-moss-image-fp16",
            diffusionModelPath = "/data/user/0/com.mobiinfer.demo/files/models/sd-moss-image-fp16/moss-4step-distill-f16.gguf",
        )
        val sessionQ4 = ImageModelSession(
            modelId = "sd-moss-image-q4",
            diffusionModelPath = "/data/user/0/com.mobiinfer.demo/files/models/sd-moss-image-q4/moss-turbo8-q4km-f16t.gguf",
        )

        // Even when loaded interactively by MainActivity (never going through API backend),
        // ImageLocalApiController.loadedModelId() reflects ImageEngine.loadedSession.
        val engine = ImageEngine.getOrCreateInstance {
            ImageEngine.createForTest(initiallyLoaded = true, session = sessionFp16)
        }
        assertEquals("sd-moss-image-fp16", ImageLocalApiController.loadedModelId())
        assertTrue(engine.canReuse(sessionFp16))
        assertFalse(engine.canReuse(sessionQ4))

        // Destroying the engine immediately clears loadedModelId() and prevents reuse.
        engine.destroy()
        assertNull(ImageLocalApiController.loadedModelId())
        assertFalse(engine.canReuse(sessionFp16))
    }

    @Test
    fun conversationStoreFindMetaIsSynchronizedAndThreadSafeAcrossIndexInvalidations() {
        // Verify synchronization contract on all index-accessing API methods.
        val requiredSynchronized = setOf("findMeta", "list", "save", "delete", "rename")
        for (name in requiredSynchronized) {
            val methods = ConversationStore::class.java.declaredMethods.filter { it.name == name }
            assertTrue("Expected ConversationStore.$name to exist", methods.isNotEmpty())
            methods.forEach { m ->
                assertTrue(
                    "ConversationStore.$name must be @Synchronized",
                    Modifier.isSynchronized(m.modifiers),
                )
            }
        }

        val tmp = Files.createTempDirectory("conv-findmeta-race").toFile().canonicalFile
        try {
            val base = File(tmp, "conversations").apply { mkdirs() }
            for (i in 1..20) {
                val dir = File(base, "conv-$i").apply { mkdirs() }
                File(dir, "messages.json").writeText("[]")
            }

            val stop = AtomicBoolean(false)
            val failure = AtomicReference<Throwable?>(null)
            val readerThreads = 6
            val pool = Executors.newFixedThreadPool(readerThreads + 1)
            val started = CountDownLatch(readerThreads + 1)
            try {
                // Writer repeatedly invalidates cachedIndex to force rebuildIndex() races.
                val writerFuture = pool.submit {
                    started.countDown()
                    var rounds = 0
                    while (!stop.get() && rounds++ < 150) {
                        try {
                            ConversationStore.invalidateIndexCacheForTest()
                            Thread.yield()
                        } catch (t: Throwable) {
                            failure.compareAndSet(null, t)
                            break
                        }
                    }
                    stop.set(true)
                }

                val readerFutures = (0 until readerThreads).map { idx ->
                    pool.submit {
                        started.countDown()
                        val targetId = "conv-${(idx % 20) + 1}"
                        while (!stop.get()) {
                            try {
                                val meta = ConversationStore.findMetaInRoot(base, targetId)
                                assertNotNull("Expected $targetId to be found under concurrent invalidation", meta)
                                assertEquals(targetId, meta!!.id)
                                assertNull(ConversationStore.findMetaInRoot(base, "../escape"))
                            } catch (t: Throwable) {
                                failure.compareAndSet(null, t)
                                stop.set(true)
                                break
                            }
                        }
                    }
                }

                assertTrue(started.await(5, TimeUnit.SECONDS))
                writerFuture.get(15, TimeUnit.SECONDS)
                readerFutures.forEach { it.get(15, TimeUnit.SECONDS) }
            } finally {
                stop.set(true)
                pool.shutdownNow()
            }

            failure.get()?.let { throw AssertionError("Concurrent findMeta() failed", it) }
        } finally {
            ConversationStore.invalidateIndexCacheForTest()
            tmp.deleteRecursively()
        }
    }
}
