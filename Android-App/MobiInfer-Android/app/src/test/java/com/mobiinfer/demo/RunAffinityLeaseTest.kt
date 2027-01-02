package com.mobiinfer.demo

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Collections
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * JVM tests for the default-off run-affinity keep-warm lease and its
 * ImageIdleReleaseController TTL hook. No Android framework is needed.
 */
class RunAffinityLeaseTest {

    @After
    fun tearDown() {
        RunAffinityLease.resetForTest()
        ImageIdleReleaseController.resetForTest()
    }

    private fun awaitCondition(timeoutMs: Long = 3_000L, predicate: () -> Boolean): Boolean {
        val deadline = System.nanoTime() + timeoutMs * 1_000_000L
        while (System.nanoTime() < deadline) {
            if (predicate()) return true
            Thread.sleep(10L)
        }
        return predicate()
    }

    @Test
    fun leaseIsDisabledByDefaultSoArmIsANoOp() {
        assertFalse(RunAffinityLease.isEnabled)
        assertEquals(Long.MIN_VALUE, RunAffinityLease.keepWarmUntilNs(RunStackKind.IMAGE))
        RunAffinityLease.arm(RunStackKind.IMAGE, nowNs = 1_000L, windowNs = 10_000L)
        assertEquals(Long.MIN_VALUE, RunAffinityLease.keepWarmUntilNs(RunStackKind.IMAGE))
        assertFalse(RunAffinityLease.isLeaseActive(RunStackKind.IMAGE, 2_000L))
    }

    @Test
    fun armIsMonotonicPerStackKindAndExpiresAtDeadline() {
        RunAffinityLease.setEnabledForTest(true)
        RunAffinityLease.arm(RunStackKind.IMAGE, nowNs = 1_000L, windowNs = 5_000L)
        assertEquals(6_000L, RunAffinityLease.keepWarmUntilNs(RunStackKind.IMAGE))
        // A shorter later window never shortens the existing lease.
        RunAffinityLease.arm(RunStackKind.IMAGE, nowNs = 2_000L, windowNs = 1_000L)
        assertEquals(6_000L, RunAffinityLease.keepWarmUntilNs(RunStackKind.IMAGE))
        // Stack kinds are independent (an LLM lease does not keep the image stack).
        assertEquals(Long.MIN_VALUE, RunAffinityLease.keepWarmUntilNs(RunStackKind.LLM))
        assertTrue(RunAffinityLease.isLeaseActive(RunStackKind.IMAGE, 5_999L))
        assertFalse(RunAffinityLease.isLeaseActive(RunStackKind.IMAGE, 6_000L))
        RunAffinityLease.clear(RunStackKind.IMAGE)
        assertEquals(Long.MIN_VALUE, RunAffinityLease.keepWarmUntilNs(RunStackKind.IMAGE))
    }

    @Test
    fun idleTtlReleaseIsDeferredUntilLeaseExpiryThenFires() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val leaseUntil = AtomicLong(Long.MIN_VALUE)
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 120L,
                backgroundDelayMs = 80L,
                retryDelayMs = 40L,
                isImageApiRunning = { false },
                isImageBusy = { false },
                isImageLoaded = { loaded.get() },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    true
                },
                log = {},
                nowNs = { System.nanoTime() },
                keepWarmUntilNs = { leaseUntil.get() },
            )

            leaseUntil.set(System.nanoTime() + 350_000_000L)
            controller.onDrawStarted()
            controller.onStandaloneDrawFinished()
            assertEquals(ImageIdleReleaseController.ScheduleKind.IDLE_TTL, controller.activeScheduleKind)

            // Past the base 120 ms TTL, but inside the keep-warm lease: still warm.
            delay(180L)
            assertTrue("Keep-warm lease must defer the idle-TTL release", loaded.get())
            assertTrue(reasons.isEmpty())

            assertTrue(
                "Engine must unload after the lease and TTL elapse",
                awaitCondition(3_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("idle_ttl"), reasons.toList())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun leaseArmedAfterTheTimerStartsDefersAtFireTime() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val leaseUntil = AtomicLong(Long.MIN_VALUE)
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 120L,
                backgroundDelayMs = 80L,
                retryDelayMs = 40L,
                isImageApiRunning = { false },
                isImageBusy = { false },
                isImageLoaded = { loaded.get() },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    true
                },
                log = {},
                nowNs = { System.nanoTime() },
                keepWarmUntilNs = { leaseUntil.get() },
            )

            // Timer armed with no lease (normal baseline path).
            controller.onDrawStarted()
            controller.onStandaloneDrawFinished()
            assertEquals(ImageIdleReleaseController.ScheduleKind.IDLE_TTL, controller.activeScheduleKind)
            // A producer queues another image run before the timer fires.
            leaseUntil.set(System.nanoTime() + 400_000_000L)

            delay(200L) // past base TTL, inside the lease
            assertTrue("Timer must re-arm to the lease end, not unload", loaded.get())
            assertTrue(reasons.isEmpty())

            assertTrue(
                "Engine must unload after the re-armed lease expires",
                awaitCondition(3_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("idle_ttl"), reasons.toList())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun disabledLeaseKeepsTheExistingIdleTtlBehavior() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 120L,
                backgroundDelayMs = 80L,
                retryDelayMs = 40L,
                isImageApiRunning = { false },
                isImageBusy = { false },
                isImageLoaded = { loaded.get() },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    true
                },
                log = {},
                nowNs = { System.nanoTime() },
                keepWarmUntilNs = { RunAffinityLease.keepWarmUntilNs(RunStackKind.IMAGE) },
            )
            // Default gate is off; arm must be a no-op.
            RunAffinityLease.arm(RunStackKind.IMAGE, System.nanoTime(), 10_000_000_000L)
            controller.onDrawStarted()
            controller.onStandaloneDrawFinished()
            assertTrue(
                "With the feature disabled the normal 120 ms idle TTL must fire",
                awaitCondition(2_000L) { !loaded.get() && reasons.size == 1 },
            )
            assertEquals(listOf("idle_ttl"), reasons.toList())
        } finally {
            scope.cancel()
        }
    }

    @Test
    fun nearMaxLongLeaseDeadlineDoesNotOverflowToImmediateRelease() = runBlocking {
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        try {
            val loaded = AtomicBoolean(true)
            val reasons = Collections.synchronizedList(mutableListOf<String>())
            val logs = Collections.synchronizedList(mutableListOf<String>())
            val controller = ImageIdleReleaseController.Controller(
                scope = scope,
                idleTtlMs = 80L,
                backgroundDelayMs = 80L,
                retryDelayMs = 40L,
                isImageApiRunning = { false },
                isImageBusy = { false },
                isImageLoaded = { loaded.get() },
                releaseIdleImage = { reason ->
                    reasons.add(reason)
                    loaded.set(false)
                    true
                },
                log = { logs.add(it) },
                nowNs = { 0L },
                keepWarmUntilNs = { Long.MAX_VALUE },
            )

            controller.onDrawStarted()
            controller.onStandaloneDrawFinished()
            delay(160L)
            assertTrue("Near-Long.MAX_VALUE lease must not overflow to a 1ms release", loaded.get())
            assertTrue(reasons.isEmpty())
            assertTrue(
                "Scheduled delay should remain large rather than collapsing to idleTtlMs",
                logs.any { it.contains("scheduled IDLE_TTL release in 9223372036855ms") },
            )
            controller.onExplicitRelease()
        } finally {
            scope.cancel()
        }
    }
}
