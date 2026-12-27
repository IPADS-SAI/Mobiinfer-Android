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
    fun dispatchNativeRuntimeToggle_serializesOnSingleThreadAndSkipsWhenNotReady() {
        val executor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "llama-engine-test-dispatcher")
        }
        val dispatcher = executor.asCoroutineDispatcher()
        val scope = CoroutineScope(dispatcher + SupervisorJob())
        val releaseBlocker = CountDownLatch(1)
        val blockerEntered = CountDownLatch(1)
        val appliedLatch = CountDownLatch(1)
        val appliedThreads = java.util.Collections.synchronizedList(mutableListOf<String>())
        val appliedCount = AtomicInteger(0)
        var nativeReady = false
        try {
            // 1. Not ready (unloaded / timed out / destroyed) -> never dispatches or invokes native.
            assertFalse(
                LlamaEngine.dispatchNativeRuntimeToggle(
                    scope = scope,
                    isNativeReady = { nativeReady },
                    applyNative = { appliedCount.incrementAndGet() },
                )
            )
            assertEquals(0, appliedCount.get())

            // 2. Ready -> serializes strictly after in-flight dispatcher work on the dispatcher thread.
            nativeReady = true
            scope.launch {
                blockerEntered.countDown()
                releaseBlocker.await(5, TimeUnit.SECONDS)
            }
            assertTrue(blockerEntered.await(2, TimeUnit.SECONDS))

            assertTrue(
                LlamaEngine.dispatchNativeRuntimeToggle(
                    scope = scope,
                    isNativeReady = { nativeReady },
                    applyNative = {
                        appliedThreads.add(Thread.currentThread().name)
                        appliedCount.incrementAndGet()
                        appliedLatch.countDown()
                    },
                )
            )
            // Must not run off-dispatcher before the blocker finishes.
            assertEquals(0, appliedCount.get())

            // 3. A second toggle queued while ready, but invalidated before running, is skipped safely.
            val staleApplied = AtomicInteger(0)
            var secondReady = true
            val secondQueued = LlamaEngine.dispatchNativeRuntimeToggle(
                scope = scope,
                isNativeReady = { secondReady },
                applyNative = { staleApplied.incrementAndGet() },
            )
            assertTrue(secondQueued)
            secondReady = false

            releaseBlocker.countDown()
            assertTrue(appliedLatch.await(2, TimeUnit.SECONDS))
            val drainLatch = CountDownLatch(1)
            executor.execute { drainLatch.countDown() }
            assertTrue(drainLatch.await(2, TimeUnit.SECONDS))

            assertEquals(1, appliedCount.get())
            assertEquals(1, appliedThreads.size)
            assertTrue(
                "Expected toggle to execute on dispatcher thread, got ${appliedThreads.single()}",
                appliedThreads.single().startsWith("llama-engine-test-dispatcher"),
            )
            assertEquals("Stale queued toggle must re-check readiness before invoking native", 0, staleApplied.get())
        } finally {
            releaseBlocker.countDown()
            scope.cancel()
            dispatcher.close()
            executor.shutdownNow()
        }
    }

    @Test
    fun shouldCommitCancelledNativeTurn_requiresVisibleAssistantOutput() {
        assertFalse(
            "Aborted prefill must NOT commit an empty turn to ServerFirstChatBridge",
            LlamaEngine.shouldCommitCancelledNativeTurn(assistantContent = ""),
        )
        assertTrue(
            "Cancellation after a visible answer must commit the partial turn to bridge",
            LlamaEngine.shouldCommitCancelledNativeTurn(assistantContent = "partial"),
        )

        val bridge = ServerFirstChatBridge()
        val (_, prefillCancelledMsg) = bridge.buildTurnRequest(
            modelId = "test-model",
            userText = "aborted during prefill",
            maxTokens = 64,
            enableThinking = false,
            temperature = 0.0f,
            consumePendingImages = true,
        )
        if (LlamaEngine.shouldCommitCancelledNativeTurn(assistantContent = "")) {
            bridge.commitTurn(prefillCancelledMsg, "")
        }
        assertFalse("Bridge must remain empty when prefill was aborted", bridge.hasCommittedTurns())

        val (_, decodeCancelledMsg) = bridge.buildTurnRequest(
            modelId = "test-model",
            userText = "cancelled during decode",
            maxTokens = 64,
            enableThinking = false,
            temperature = 0.0f,
            consumePendingImages = true,
        )
        if (LlamaEngine.shouldCommitCancelledNativeTurn(assistantContent = "partial")) {
            bridge.commitTurn(decodeCancelledMsg, "partial")
        }
        assertTrue("Bridge must retain turn once a partial answer was visible", bridge.hasCommittedTurns())
    }

    @Test
    fun llamaEnginePreservesExact58NativeJniContract() {
        val nativeCount = LlamaEngine::class.java.declaredMethods.count { Modifier.isNative(it.modifiers) }
        assertEquals("LlamaEngine JNI external fun count must stay exactly 58", 58, nativeCount)
    }
}
