package com.mobiinfer.demo

import com.mobiinfer.demo.GenerationForegroundServicePolicy.Task
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class GenerationForegroundServicePolicyTest {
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

        policy.requestStop { throw AssertionError(it) }
        policy.requestStop { throw AssertionError(it) }
        assertEquals(tasks, calls)
        assertTrue(policy.isActive())
        tokens.forEach { policy.release(it) }
        assertFalse(policy.isActive())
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
}
