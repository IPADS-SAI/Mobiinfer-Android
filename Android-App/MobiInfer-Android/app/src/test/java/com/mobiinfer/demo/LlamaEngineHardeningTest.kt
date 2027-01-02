package com.mobiinfer.demo

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.InputStream
import java.lang.reflect.Modifier
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

class LlamaEngineHardeningTest {

    @Test
    fun readBoundedStreamBytes_acceptsEmptyAndExactLimit() {
        val empty = LlamaEngine.readBoundedStreamBytes(ByteArrayInputStream(ByteArray(0)), maxBytes = 0)
        assertNotNull(empty)
        assertEquals(0, empty!!.size)

        val payload = ByteArray(1024) { (it % 251).toByte() }
        val exact = LlamaEngine.readBoundedStreamBytes(ByteArrayInputStream(payload), maxBytes = 1024)
        assertNotNull(exact)
        assertArrayEquals(payload, exact)
    }

    @Test
    fun readBoundedStreamBytes_rejectsOneByteOverLimit() {
        val payload = ByteArray(1025) { 0x5A }
        val result = LlamaEngine.readBoundedStreamBytes(ByteArrayInputStream(payload), maxBytes = 1024)
        assertNull("Stream 1 byte over limit must return null", result)
    }

    @Test
    fun readBoundedStreamBytes_rejectsOversizedStreamWithoutOomOrFullRead() {
        val totalServed = AtomicLong(0L)
        val oneGiB = 1024L * 1024L * 1024L
        val giantStream = object : InputStream() {
            override fun read(): Int {
                if (totalServed.get() >= oneGiB) return -1
                totalServed.incrementAndGet()
                return 0x42
            }

            override fun read(b: ByteArray, off: Int, len: Int): Int {
                val rem = oneGiB - totalServed.get()
                if (rem <= 0L) return -1
                val n = minOf(len.toLong(), rem).toInt()
                java.util.Arrays.fill(b, off, off + n, 0x42.toByte())
                totalServed.addAndGet(n.toLong())
                return n
            }
        }

        val cap = 64 * 1024
        val result = LlamaEngine.readBoundedStreamBytes(giantStream, maxBytes = cap)
        assertNull("Giant stream must be rejected cleanly", result)
        assertTrue(
            "Reader must stop immediately upon crossing cap (read=${totalServed.get()})",
            totalServed.get() <= cap + 32 * 1024L
        )
    }

    @Test
    fun dispatchCleanUpGuarded_neverBlocksMainThreadWhenDispatcherBusy() {
        val executor = Executors.newSingleThreadExecutor()
        val dispatcher = executor.asCoroutineDispatcher()
        val scope = CoroutineScope(dispatcher + SupervisorJob())
        val releaseBlocker = CountDownLatch(1)
        val blockerStarted = CountDownLatch(1)
        val cleanUpRan = CountDownLatch(1)
        val asyncReason = AtomicReference<String?>(null)
        val throwFlagSeen = AtomicReference<Boolean?>(null)
        try {
            scope.launch {
                blockerStarted.countDown()
                releaseBlocker.await(5, TimeUnit.SECONDS)
            }
            assertTrue(blockerStarted.await(2, TimeUnit.SECONDS))

            val startNs = System.nanoTime()
            val ranSync = LlamaEngine.dispatchCleanUpGuarded(
                isMainThread = true,
                timeoutMs = 5_000L,
                dispatcher = dispatcher,
                scope = scope,
                onAsyncDispatch = { asyncReason.set(it) },
                performCleanUp = { throwOnInvalid ->
                    throwFlagSeen.set(throwOnInvalid)
                    cleanUpRan.countDown()
                },
            )
            val elapsedMs = (System.nanoTime() - startNs) / 1_000_000L

            assertFalse("Main thread cleanup must dispatch asynchronously", ranSync)
            assertEquals("main thread", asyncReason.get())
            assertTrue("Main thread dispatch must return promptly (took ${elapsedMs}ms)", elapsedMs < 500L)

            releaseBlocker.countDown()
            assertTrue("Async cleanup must execute once dispatcher frees", cleanUpRan.await(2, TimeUnit.SECONDS))
            assertEquals(false, throwFlagSeen.get())
        } finally {
            releaseBlocker.countDown()
            scope.cancel()
            dispatcher.close()
            executor.shutdownNow()
        }
    }

    @Test
    fun dispatchCleanUpGuarded_runsSyncOnBackgroundAndFallsBackOnTimeout() {
        val executor = Executors.newSingleThreadExecutor()
        val dispatcher = executor.asCoroutineDispatcher()
        val scope = CoroutineScope(dispatcher + SupervisorJob())
        val releaseBlocker = CountDownLatch(1)
        try {
            // 1. Background thread with free dispatcher completes synchronously.
            val syncCalls = AtomicInteger(0)
            val ranSync = LlamaEngine.dispatchCleanUpGuarded(
                isMainThread = false,
                timeoutMs = 2_000L,
                dispatcher = dispatcher,
                scope = scope,
                onAsyncDispatch = { throw AssertionError("Should not fall back when free: $it") },
                performCleanUp = { throwOnInvalid ->
                    assertTrue(throwOnInvalid)
                    syncCalls.incrementAndGet()
                },
            )
            assertTrue(ranSync)
            assertEquals(1, syncCalls.get())

            // 2. Background thread with blocked dispatcher times out and enqueues async fallback.
            val blockerStarted = CountDownLatch(1)
            val fallbackDone = CountDownLatch(1)
            val fallbackReason = AtomicReference<String?>(null)
            scope.launch {
                blockerStarted.countDown()
                releaseBlocker.await(5, TimeUnit.SECONDS)
            }
            assertTrue(blockerStarted.await(2, TimeUnit.SECONDS))

            val ranSyncTimedOut = LlamaEngine.dispatchCleanUpGuarded(
                isMainThread = false,
                timeoutMs = 80L,
                dispatcher = dispatcher,
                scope = scope,
                onAsyncDispatch = { fallbackReason.set(it) },
                performCleanUp = { throwOnInvalid ->
                    assertFalse(throwOnInvalid)
                    fallbackDone.countDown()
                },
            )
            assertFalse(ranSyncTimedOut)
            assertTrue(fallbackReason.get()?.startsWith("timeout") == true)

            releaseBlocker.countDown()
            assertTrue(fallbackDone.await(2, TimeUnit.SECONDS))
        } finally {
            releaseBlocker.countDown()
            scope.cancel()
            dispatcher.close()
            executor.shutdownNow()
        }
    }

    @Test
    fun dispatchCleanUpGuarded_doesNotDuplicateCleanUpWhenAlreadyEnteredPastTimeout() {
        val executor = Executors.newSingleThreadExecutor()
        val dispatcher = executor.asCoroutineDispatcher()
        // Use a scope backed by a separate default dispatcher to also verify
        // dispatchCleanUpGuarded honors the explicit `dispatcher` parameter.
        val scope = CoroutineScope(SupervisorJob())
        val calls = AtomicInteger(0)
        val asyncDispatched = AtomicInteger(0)
        val threadNames = java.util.Collections.synchronizedList(mutableListOf<String>())
        try {
            val ranSync = LlamaEngine.dispatchCleanUpGuarded(
                isMainThread = false,
                timeoutMs = 30L,
                dispatcher = dispatcher,
                scope = scope,
                onAsyncDispatch = { asyncDispatched.incrementAndGet() },
                performCleanUp = { throwOnInvalid ->
                    assertTrue("In-flight sync cleanup must receive throwOnInvalidState=true", throwOnInvalid)
                    threadNames.add(Thread.currentThread().name)
                    calls.incrementAndGet()
                    // Exceed timeoutMs while already inside performCleanUp(true).
                    Thread.sleep(100L)
                },
            )
            // Wait briefly for any erroneously launched async job to settle.
            val drainLatch = CountDownLatch(1)
            executor.execute { drainLatch.countDown() }
            assertTrue(drainLatch.await(2, TimeUnit.SECONDS))

            assertTrue("Already-entered cleanup must report synchronous completion", ranSync)
            assertEquals("Must not enqueue duplicate async cleanup after timeout", 0, asyncDispatched.get())
            assertEquals("performCleanUp must run exactly once", 1, calls.get())
            assertEquals(1, threadNames.size)
        } finally {
            scope.cancel()
            dispatcher.close()
            executor.shutdownNow()
        }
    }

    @Test
    fun loadedCoordinatorStateUpdateNeverResurrectsDestroyedOrUnloadedEngine() {
        assertFalse(
            LlamaEngineRuntimeHelpers.shouldApplyLoadedCoordinatorState(
                destroyed = true,
                nativeLoaded = true,
                currentState = LlamaState.Generating,
            )
        )
        assertFalse(
            LlamaEngineRuntimeHelpers.shouldApplyLoadedCoordinatorState(
                destroyed = false,
                nativeLoaded = false,
                currentState = LlamaState.Generating,
            )
        )
        for (nonLoaded in listOf(
            LlamaState.Uninitialized,
            LlamaState.Initializing,
            LlamaState.Initialized,
            LlamaState.UnloadingModel,
        )) {
            assertFalse(
                "Must not overwrite $nonLoaded from a coordinator unwind",
                LlamaEngineRuntimeHelpers.shouldApplyLoadedCoordinatorState(
                    destroyed = false,
                    nativeLoaded = true,
                    currentState = nonLoaded,
                )
            )
        }
        for (active in listOf(
            LlamaState.ModelReady,
            LlamaState.Generating,
            LlamaState.PrefillingImage,
            LlamaState.ProcessingSystemPrompt,
            LlamaState.Error(RuntimeException("boom")),
        )) {
            assertTrue(
                "Active loaded state $active must allow coordinator transition",
                LlamaEngineRuntimeHelpers.shouldApplyLoadedCoordinatorState(
                    destroyed = false,
                    nativeLoaded = true,
                    currentState = active,
                )
            )
        }
    }

    @Test
    fun llamaEnginePreservesExact57NativeJniContract() {
        val nativeCount = LlamaEngine::class.java.declaredMethods.count { Modifier.isNative(it.modifiers) }
        assertEquals("LlamaEngine JNI external fun count must stay exactly 57", 57, nativeCount)
    }
}
