package com.mobiinfer.demo

import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelDownloadControllerTest {
    private val ids = mutableListOf<String>()

    private fun modelId(): String = "controller-test-${UUID.randomUUID()}".also { ids.add(it) }

    @After
    fun cleanUp() {
        ids.forEach { id ->
            if (ModelDownloadController.isRunning(id)) {
                ModelDownloadController.markCancelled(id)
            }
            ModelDownloadController.clearTerminal(id)
        }
    }

    @Test
    fun rejectedServiceSubmissionDoesNotPublishRunningOrConsumeTheResumePoint() {
        val id = modelId()
        val other = modelId()
        val resume = LlamaEngine.Companion.DownloadProgress("partial", 11L, 25L)
        ModelDownloadController.markPaused(id, resume)
        val calls = mutableListOf<String>()
        assertTrue(ModelDownloadController.reserveStart(other) { calls.add(other) })
        assertThrows(SecurityException::class.java) {
            ModelDownloadController.reserveStart(id) {
                calls.add(id)
                assertFalse(ModelDownloadController.isRunning(id))
                assertTrue(ModelDownloadController.isChangingModelFiles(id))
                assertFalse(ModelDownloadController.reserveDelete(id))
                assertFalse(ModelDownloadController.reserveDiscard(id, "discard"))
                assertFalse(ModelDownloadController.reserveStart(id))
                throw SecurityException("service denied")
            }
        }
        ModelDownloadController.rejectStart(id, "service denied")
        assertEquals(ModelDownloadController.Status.Paused(id, resume), ModelDownloadController.statusFor(id))
        assertTrue(ModelDownloadController.isRunning(other))
        assertTrue(ModelDownloadController.reserveStart(id) { calls.add(id) })
        assertFalse(ModelDownloadController.reserveStart(id) { calls.add("duplicate") })
        assertEquals(listOf(other, id, id), calls)
    }

    @Test
    fun failedPromotionRestoresOnlyThePendingResumeAndReleasesItsReservation() {
        val id = modelId()
        val resume = LlamaEngine.Companion.DownloadProgress("partial", 11L, 25L)
        ModelDownloadController.markPaused(id, resume)
        assertTrue(ModelDownloadController.reserveStart(id))
        assertFalse(ModelDownloadController.reserveDelete(id))
        ModelDownloadController.rejectStart(id, "promotion denied")
        assertEquals(
            ModelDownloadController.Status.Paused(id, resume, resumeRejected = true),
            ModelDownloadController.statusFor(id),
        )
        assertFalse(ModelDownloadController.isChangingModelFiles(id))
        assertTrue(ModelDownloadController.reserveStart(id))
        ModelDownloadController.markStarted(id)
        assertEquals(ModelDownloadController.Status.Running(id, "", 0f), ModelDownloadController.statusFor(id))
        ModelDownloadController.markFailed(id, "network")
        assertEquals(ModelDownloadController.Status.Failed(id, "network"), ModelDownloadController.statusFor(id))
    }

    @Test
    fun startupFailuresAreReportedDirectlyAndAllowRetry() {
        val id = modelId()
        repeat(2) {
            ModelDownloadController.rejectStart(id, "service unavailable")
            assertEquals(
                ModelDownloadController.Status.Failed(id, "service unavailable", alreadyReported = true),
                ModelDownloadController.statusFor(id),
            )
        }
        assertTrue(ModelDownloadController.reserveStart(id))
    }

    @Test
    fun multipleModelsRetainIndependentProgressAndTerminalStates() {
        val first = modelId()
        val second = modelId()
        ModelDownloadController.markStarted(first)
        ModelDownloadController.markStarted(second)

        ModelDownloadController.publishProgress(first, "first file", 0.25f)
        ModelDownloadController.publishProgress(second, "second file", 0.75f)

        assertEquals(
            ModelDownloadController.Status.Running(first, "first file", 0.25f),
            ModelDownloadController.statusFor(first),
        )
        assertEquals(
            ModelDownloadController.Status.Running(second, "second file", 0.75f),
            ModelDownloadController.statusFor(second),
        )
        assertTrue(ModelDownloadController.isRunning)
        assertTrue(ModelDownloadController.isRunning(first))
        assertTrue(ModelDownloadController.isRunning(second))

        ModelDownloadController.markCompleted(first)
        assertEquals(ModelDownloadController.Status.Completed(first), ModelDownloadController.statusFor(first))
        assertFalse(ModelDownloadController.isRunning(first))
        assertTrue(ModelDownloadController.isRunning(second))
        assertTrue(ModelDownloadController.isRunning)
        assertEquals(setOf(first, second), ModelDownloadController.statuses.value.keys.intersect(ids.toSet()))

        ModelDownloadController.markFailed(second, "network")
        assertEquals(ModelDownloadController.Status.Failed(second, "network"), ModelDownloadController.statusFor(second))
        assertFalse(ModelDownloadController.isRunning)
        assertEquals(ModelDownloadController.Status.Completed(first), ModelDownloadController.statusFor(first))
    }

    @Test
    fun clearTerminalIsScopedIdempotentAndDoesNotClearRunningModel() {
        val running = modelId()
        val completed = modelId()
        val paused = modelId()
        ModelDownloadController.markStarted(running)
        ModelDownloadController.markStarted(completed)
        ModelDownloadController.markStarted(paused)
        ModelDownloadController.markCompleted(completed)
        val progress = LlamaEngine.Companion.DownloadProgress("paused", 50L, 100L)
        ModelDownloadController.markPaused(paused, progress)

        ModelDownloadController.clearTerminal(running)
        assertTrue(ModelDownloadController.isRunning(running))

        ModelDownloadController.clearTerminal(completed)
        ModelDownloadController.clearTerminal(completed)
        assertEquals(ModelDownloadController.Status.Idle, ModelDownloadController.statusFor(completed))
        assertEquals(ModelDownloadController.Status.Paused(paused, progress), ModelDownloadController.statusFor(paused))
        assertTrue(ModelDownloadController.isRunning(running))

        ModelDownloadController.publishProgress(completed, "late update", 0.9f)
        assertEquals(ModelDownloadController.Status.Idle, ModelDownloadController.statusFor(completed))
        ModelDownloadController.clearTerminal(paused)
        assertEquals(ModelDownloadController.Status.Idle, ModelDownloadController.statusFor(paused))
        assertTrue(ModelDownloadController.isRunning(running))
    }

    @Test
    fun aReservedStartRejectsOnlyDuplicatesForTheSameModel() {
        val first = modelId()
        val second = modelId()
        assertTrue(ModelDownloadController.reserveStart(first))
        assertFalse(ModelDownloadController.reserveStart(first))
        assertTrue(ModelDownloadController.reserveStart(second))

        ModelDownloadController.markCompleted(first)
        assertTrue(ModelDownloadController.reserveStart(first))
        assertTrue(ModelDownloadController.isRunning(first))
        assertTrue(ModelDownloadController.isRunning(second))
    }

    @Test
    fun deletingAModelBlocksOnlyItsOwnDownload() {
        val deleting = modelId()
        val other = modelId()
        assertTrue(ModelDownloadController.reserveDelete(deleting))
        try {
            assertFalse(ModelDownloadController.reserveStart(deleting))
            assertTrue(ModelDownloadController.reserveStart(other))
            assertFalse(ModelDownloadController.reserveDelete(other))
        } finally {
            ModelDownloadController.releaseDelete(deleting)
        }
        assertTrue(ModelDownloadController.reserveStart(deleting))
    }

    @Test
    fun discardingPausedDownloadBlocksOnlyItsModelUntilFinished() {
        val discarded = modelId()
        val other = modelId()
        val paused = LlamaEngine.Companion.DownloadProgress("paused", 40L, 100L)
        ModelDownloadController.markPaused(discarded, paused)
        assertTrue(ModelDownloadController.reserveStart(other))
        ModelDownloadController.publishProgress(other, "other model", 0.4f)

        assertTrue(ModelDownloadController.reserveDiscard(discarded, "cleaning"))
        assertEquals(
            ModelDownloadController.Status.Running(discarded, "cleaning", 0f, canStop = false),
            ModelDownloadController.statusFor(discarded),
        )
        assertFalse(ModelDownloadController.reserveDiscard(discarded, "cleaning"))
        assertFalse(ModelDownloadController.reserveStart(discarded))
        assertFalse(ModelDownloadController.reserveDelete(discarded))
        assertEquals(
            ModelDownloadController.Status.Running(other, "other model", 0.4f),
            ModelDownloadController.statusFor(other),
        )

        ModelDownloadController.markCancelled(discarded)
        assertTrue(ModelDownloadController.reserveStart(discarded))
        assertTrue(ModelDownloadController.isRunning(other))
    }

    @Test
    fun discardDoesNotStartWhileTheSameModelIsDownloadingOrBeingDeleted() {
        val downloading = modelId()
        val deleting = modelId()
        assertTrue(ModelDownloadController.reserveStart(downloading))
        assertTrue(ModelDownloadController.reserveDelete(deleting))
        try {
            assertFalse(ModelDownloadController.reserveDiscard(downloading, "cleaning"))
            assertFalse(ModelDownloadController.reserveDiscard(deleting, "cleaning"))
            assertTrue(ModelDownloadController.isRunning(downloading))
            assertEquals(ModelDownloadController.Status.Idle, ModelDownloadController.statusFor(deleting))
        } finally {
            ModelDownloadController.releaseDelete(deleting)
        }
        assertTrue(ModelDownloadController.reserveDiscard(deleting, "cleaning"))
        ModelDownloadController.markFailed(deleting, "disk error")
        assertTrue(ModelDownloadController.reserveStart(deleting))
        assertTrue(ModelDownloadController.isRunning(downloading))
    }

    @Test
    fun concurrentStartsAndProgressPreserveEveryModel() {
        val models = List(12) { modelId() }
        val ready = CountDownLatch(models.size)
        val start = CountDownLatch(1)
        val threads = models.mapIndexed { index, id ->
            Thread {
                ready.countDown()
                if (start.await(5, TimeUnit.SECONDS)) {
                    ModelDownloadController.markStarted(id)
                    ModelDownloadController.publishProgress(id, "file $index", index / 12f)
                }
            }.apply { start() }
        }
        try {
            assertTrue(ready.await(5, TimeUnit.SECONDS))
        } finally {
            start.countDown()
        }
        threads.forEach { it.join(5000) }
        assertTrue(threads.none { it.isAlive })
        models.forEachIndexed { index, id ->
            assertEquals(
                ModelDownloadController.Status.Running(id, "file $index", index / 12f),
                ModelDownloadController.statusFor(id),
            )
        }
    }

    @Test
    fun duplicatePausesIgnoreLateProgressAndAllowAResume() {
        val id = modelId()
        val paused = LlamaEngine.Companion.DownloadProgress("paused", 40L, 100L)
        assertTrue(ModelDownloadController.reserveStart(id))
        ModelDownloadController.publishProgress(id, "downloading", 0.4f)
        repeat(2) {
            ModelDownloadController.markFinalizing(id, "pausing")
            ModelDownloadController.publishProgress(id, "late", 0.9f)
            assertEquals(
                ModelDownloadController.Status.Running(id, "pausing", 0.4f, canStop = false),
                ModelDownloadController.statusFor(id),
            )
        }
        repeat(2) { ModelDownloadController.markPaused(id, paused) }
        ModelDownloadController.publishProgress(id, "late", 1f)
        assertEquals(ModelDownloadController.Status.Paused(id, paused), ModelDownloadController.statusFor(id))
        assertTrue(ModelDownloadController.reserveStart(id))
        assertFalse(ModelDownloadController.reserveStart(id))
    }

    @Test
    fun concurrentStartDeleteAndDiscardForOneModelHaveOneOwner() {
        val id = modelId()
        val winners = AtomicInteger()
        val start = CountDownLatch(1)
        val threads = List(12) { i ->
            Thread {
                start.await()
                val reserved = when (i % 3) {
                    0 -> ModelDownloadController.reserveStart(id)
                    1 -> ModelDownloadController.reserveDelete(id)
                    else -> ModelDownloadController.reserveDiscard(id, "cleaning")
                }
                if (reserved) winners.incrementAndGet()
            }.apply { start() }
        }
        try {
            start.countDown()
            threads.forEach { it.join(5000) }
            assertTrue(threads.none { it.isAlive })
            assertEquals(1, winners.get())
        } finally {
            ModelDownloadController.releaseDelete(id)
        }
    }
}
