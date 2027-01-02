package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/** JVM unit tests for RunAffinityScheduler. */
class RunAffinitySchedulerTest {
    private val llm = RunStackKey.Llm(modelId = "qwen4-q2k", backend = "NPU_HEXAGON", mmproj = true)
    private val image = RunStackKey.Image(modelId = "sd-moss-q4")

    @Test
    fun affinityGroupsReadySameStackRuns() {
        val s = RunAffinityScheduler(maxDelayNs = 1_000_000_000L)
        s.submit(RunRequest("L0", llm, enqueuedAtNs = 0))
        s.submit(RunRequest("I0", image, enqueuedAtNs = 1))
        s.submit(RunRequest("L1", llm, enqueuedAtNs = 2))
        s.submit(RunRequest("I1", image, enqueuedAtNs = 3))

        fun runFirst(now: Long): String {
            val r = s.nextReady(now)!!
            s.onRunStarted(r)
            s.onRunFinished(r)
            return r.id
        }
        assertEquals("L0", runFirst(0))
        // Affinity picks L1 ahead of the earlier enqueued I0: same warm stack.
        assertEquals("L1", runFirst(0))
        assertEquals("I0", runFirst(0))
        assertEquals("I1", runFirst(0))
        assertNull(s.nextReady(1_000))
    }

    @Test
    fun dependenciesAreNeverReorderedAcross() {
        val s = RunAffinityScheduler(maxDelayNs = 1_000_000_000L)
        s.submit(RunRequest("L0", llm, enqueuedAtNs = 0))
        s.submit(RunRequest("I0", image, dependencies = setOf("L0"), enqueuedAtNs = 1))
        s.submit(RunRequest("L1", llm, dependencies = setOf("I0"), enqueuedAtNs = 2))
        // The images of the LLM→image→LLM dependent loop cannot move before L0.
        assertEquals("L0", s.nextReady(0)!!.id)
        assertTrue(s.nextReady(0)!!.id == "L0")
        val l0 = s.nextReady(0)!!
        s.onRunStarted(l0); s.onRunFinished(l0)
        assertTrue(s.nextReady(0)!!.let { it.id == "I0" && it.stack == image })
    }

    @Test
    fun delayBudgetLetsAnAgedOtherStackRunWin() {
        val s = RunAffinityScheduler(maxDelayNs = 100L)
        s.submit(RunRequest("L0", llm, enqueuedAtNs = 0))
        s.submit(RunRequest("I0", image, enqueuedAtNs = 1))
        s.submit(RunRequest("L1", llm, enqueuedAtNs = 2))
        s.submit(RunRequest("I1", image, enqueuedAtNs = 3))
        val l0 = s.nextReady(0)!!
        s.onRunStarted(l0); s.onRunFinished(l0)
        // t=0..50: affinity would pick L1 (same stack) while I0/I1 wait.
        assertEquals("L1", s.nextReady(0)!!.id)
        // t=100: a ready image run has now waited the full budget → it wins.
        assertEquals("I0", s.nextReady(100)!!.id)
    }

    @Test
    fun lifecycleHintSeesAQueuedSameStackRun() {
        val s = RunAffinityScheduler()
        s.submit(RunRequest("L0", llm, enqueuedAtNs = 0))
        s.submit(RunRequest("I0", image, enqueuedAtNs = 1))
        assertTrue(s.hasReadySameStack(llm))
        assertTrue(s.hasQueuedSameStack(llm))
        val l0 = s.nextReady(0)!!
        s.onRunStarted(l0); s.onRunFinished(l0)
        // Only the image run remains: no same-LLM run is queued to keep warm for.
        assertTrue(!s.hasQueuedSameStack(llm))
        assertTrue(s.hasReadySameStack(image))
    }

    @Test
    fun duplicatePendingSubmitThrowsWithoutOverwritingOriginal() {
        val s = RunAffinityScheduler()
        val original = RunRequest("L0", llm, priority = 1, enqueuedAtNs = 10)
        val duplicate = RunRequest("L0", image, priority = 99, enqueuedAtNs = 20)
        s.submit(original)

        try {
            s.submit(duplicate)
            fail("Expected IllegalArgumentException for duplicate pending run id")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message.orEmpty().contains("duplicate run id L0"))
        }

        assertEquals(1, s.pendingCount)
        assertEquals(original, s.nextReady(100))
    }

    @Test
    fun resubmittingCompletedRunIdThrowsWithoutReinsertingIntoPending() {
        val s = RunAffinityScheduler()
        val first = RunRequest("L0", llm, enqueuedAtNs = 0)
        s.submit(first)
        val ready = s.nextReady(0)!!
        s.onRunStarted(ready)
        s.onRunFinished(ready)
        assertEquals(0, s.pendingCount)
        assertEquals(1, s.completedCount)

        try {
            s.submit(RunRequest("L0", image, enqueuedAtNs = 50))
            fail("Expected IllegalArgumentException for already-completed run id")
        } catch (e: IllegalArgumentException) {
            assertTrue(e.message.orEmpty().contains("already completed"))
        }

        assertEquals(0, s.pendingCount)
        assertEquals(1, s.completedCount)
        assertNull(s.nextReady(100))
    }
}
