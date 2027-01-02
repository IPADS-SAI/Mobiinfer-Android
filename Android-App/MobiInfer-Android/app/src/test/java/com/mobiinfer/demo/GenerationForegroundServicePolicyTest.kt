package com.mobiinfer.demo

import com.mobiinfer.demo.GenerationForegroundServicePolicy.Task
import kotlinx.coroutines.CancellationException
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

class GenerationForegroundServicePolicyTest {

    private class FakeWakeLockHandle(
        var throwOnAcquire: Throwable? = null,
        var throwOnRelease: Throwable? = null,
    ) : WakeLockHandle {
        override var isHeld: Boolean = false
            private set
        val acquireTimeouts = mutableListOf<Long>()
        var releaseCount = 0

        override fun acquire(timeoutMs: Long) {
            throwOnAcquire?.let { throw it }
            acquireTimeouts += timeoutMs
            isHeld = true
        }

        override fun release() {
            throwOnRelease?.let { throw it }
            releaseCount++
            isHeld = false
        }

        fun simulateTimeoutExpiry() {
            isHeld = false
        }
    }

    @Test
    fun concurrentWorkKeepsServiceRequestedUntilLastTokenDrains() {
        val policy = GenerationForegroundServicePolicy()
        val firstChat = policy.acquire(Task.CHAT) {}
        val secondChat = policy.acquire(Task.CHAT) {}
        val image = policy.acquire(Task.IMAGE) {}
        val video = policy.acquire(Task.VIDEO) {}
        var starts = 0

        assertTrue(policy.requestForeground { starts++ }.getOrThrow())
        assertFalse(policy.requestForeground { starts++ }.getOrThrow())
        assertEquals(1, starts)
        assertFalse(policy.release(firstChat))
        assertFalse(policy.release(firstChat))
        assertFalse(policy.release(image))
        assertFalse(policy.release(video))
        assertTrue(policy.isActive())
        assertTrue(policy.release(secondChat))
        assertFalse(policy.release(secondChat))
        assertFalse(policy.isActive())

        policy.foregroundStopped()
        assertFalse(policy.requestForeground { error("Must not start when idle") }.getOrThrow())
        val next = policy.acquire(Task.CHAT) {}
        assertTrue(policy.requestForeground {}.getOrThrow())
        assertTrue(policy.release(next))
    }

    @Test
    fun stopActionCallsEachTaskOnceAndWaitsForUnwind() {
        val policy = GenerationForegroundServicePolicy()
        val calls = mutableListOf<Task>()
        val tasks = Task.entries
        val tokens = tasks.map { task -> policy.acquire(task) { calls.add(task) } }

        assertTrue(policy.hasUncancelledWork())
        policy.requestStop { throw AssertionError(it) }
        policy.requestStop { throw AssertionError(it) }
        assertEquals(tasks, calls)
        assertTrue(policy.isActive())
        assertFalse(policy.hasUncancelledWork())
        // Starting a fresh task while cancelled ones unwind restores uncancelled work.
        val fresh = policy.acquire(Task.CHAT) {}
        assertTrue(policy.hasUncancelledWork())
        tokens.forEach { policy.release(it) }
        assertTrue(policy.isActive())
        assertTrue(policy.hasUncancelledWork())
        assertTrue(policy.release(fresh))
        assertFalse(policy.isActive())
        assertFalse(policy.hasUncancelledWork())
    }

    @Test
    fun deniedStartLeavesWorkTrackedAndAllowsForegroundRetry() {
        val policy = GenerationForegroundServicePolicy()
        val token = policy.acquire(Task.CHAT) {}
        val denied = IllegalStateException("Foreground start denied")
        assertEquals(denied, policy.requestForeground { throw denied }.exceptionOrNull())
        assertTrue(policy.isActive())
        assertTrue(policy.requestForeground {}.getOrThrow())
        assertFalse(policy.requestForeground { error("Already promoted") }.getOrThrow())
        policy.foregroundStopped()
        assertTrue(policy.requestForeground {}.getOrThrow())
        assertTrue(policy.release(token))
    }

    @Test
    fun wakeLockControllerAcquiresRefreshesAndReleasesIdempotently() {
        val handles = mutableListOf<FakeWakeLockHandle>()
        val controller = GenerationWakeLockController(
            timeoutMs = GenerationForegroundService.WAKE_LOCK_TIMEOUT_MS,
            factory = { FakeWakeLockHandle().also(handles::add) },
        )

        assertFalse(controller.isHeld())
        assertFalse(controller.release())

        // Initial acquire creates one handle and acquires with the bounded timeout.
        assertTrue(controller.acquireOrRefresh())
        assertEquals(1, handles.size)
        assertTrue(controller.isHeld())
        assertEquals(listOf(GenerationForegroundService.WAKE_LOCK_TIMEOUT_MS), handles[0].acquireTimeouts)

        // Re-entry refreshes the existing handle instead of allocating a second wake lock.
        assertTrue(controller.acquireOrRefresh())
        assertEquals(1, handles.size)
        assertEquals(2, handles[0].acquireTimeouts.size)
        assertTrue(controller.isHeld())

        // Even after a simulated timeout expiry, re-entry re-acquires cleanly.
        handles[0].simulateTimeoutExpiry()
        assertFalse(controller.isHeld())
        assertTrue(controller.acquireOrRefresh())
        assertTrue(controller.isHeld())
        assertEquals(3, handles[0].acquireTimeouts.size)

        // Release drops the lock once; repeated releases are safe no-ops.
        assertTrue(controller.release())
        assertFalse(controller.isHeld())
        assertEquals(1, handles[0].releaseCount)
        assertFalse(controller.release())
        assertEquals(1, handles[0].releaseCount)

        // Re-acquiring after release allocates a fresh handle cleanly.
        assertTrue(controller.acquireOrRefresh())
        assertEquals(2, handles.size)
        assertTrue(controller.isHeld())
        assertTrue(controller.release())
        assertFalse(controller.isHeld())
    }

    @Test
    fun wakeLockControllerSwallowsPlatformFailuresWithoutLeakingOrCrashing() {
        val errors = mutableListOf<String>()
        val failingFactory = GenerationWakeLockController(
            timeoutMs = 1_000L,
            factory = { throw SecurityException("WAKE_LOCK denied") },
            onError = { msg, _ -> errors += msg },
        )
        assertFalse(failingFactory.acquireOrRefresh())
        assertFalse(failingFactory.isHeld())
        assertEquals(1, errors.size)

        val handle = FakeWakeLockHandle(throwOnAcquire = IllegalStateException("OEM quirk"))
        val failingAcquire = GenerationWakeLockController(
            timeoutMs = 1_000L,
            factory = { handle },
            onError = { msg, _ -> errors += msg },
        )
        assertFalse(failingAcquire.acquireOrRefresh())
        assertFalse(failingAcquire.isHeld())
        assertFalse(failingAcquire.release())

        // Release failure clears the reference so future acquires aren't stuck on a broken handle.
        val releaseErrorHandle = FakeWakeLockHandle()
        val failingRelease = GenerationWakeLockController(
            timeoutMs = 1_000L,
            factory = { releaseErrorHandle },
            onError = { msg, _ -> errors += msg },
        )
        assertTrue(failingRelease.acquireOrRefresh())
        releaseErrorHandle.throwOnRelease = RuntimeException("WakeLock under-locked")
        assertFalse(failingRelease.release())
        assertFalse(failingRelease.isHeld())
    }

    @Test
    fun wakeLockControllerRethrowsCancellationException() {
        val controller = GenerationWakeLockController(
            timeoutMs = 1_000L,
            factory = { throw CancellationException("cancelled") },
        )
        try {
            controller.acquireOrRefresh()
            fail("Expected CancellationException to propagate")
        } catch (_: CancellationException) {
            // Expected
        }
    }

    @Test
    fun generationForegroundServiceContractConstantsAndTimeoutOverride() {
        assertEquals("MobiInfer:GenerationWakeLock", GenerationForegroundService.WAKE_LOCK_TAG)
        assertEquals(30L * 60 * 1000L, GenerationForegroundService.WAKE_LOCK_TIMEOUT_MS)
        val method = GenerationForegroundService::class.java.getDeclaredMethod(
            "onTimeout",
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
        )
        assertEquals(GenerationForegroundService::class.java, method.declaringClass)
    }
}
