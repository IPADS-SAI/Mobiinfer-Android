package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ImageStackLifecycleCoordinatorTest {

    @Test
    fun isEngineContextReusableRequiresMatchingHealthyLoadedContext() {
        assertTrue(
            ImageStackLifecycleCoordinator.isEngineContextReusable(
                isLoadedFlag = true,
                loadedModelId = "img-q4",
                requestedModelId = "img-q4",
                engineIsLoaded = true,
                isInErrorState = false,
            ),
        )
        assertFalse(
            ImageStackLifecycleCoordinator.isEngineContextReusable(
                isLoadedFlag = false,
                loadedModelId = "img-q4",
                requestedModelId = "img-q4",
                engineIsLoaded = true,
                isInErrorState = false,
            ),
        )
        assertFalse(
            ImageStackLifecycleCoordinator.isEngineContextReusable(
                isLoadedFlag = true,
                loadedModelId = "img-q4",
                requestedModelId = "img-q8",
                engineIsLoaded = true,
                isInErrorState = false,
            ),
        )
        assertFalse(
            ImageStackLifecycleCoordinator.isEngineContextReusable(
                isLoadedFlag = true,
                loadedModelId = "img-q4",
                requestedModelId = "img-q4",
                engineIsLoaded = false,
                isInErrorState = false,
            ),
        )
        assertFalse(
            ImageStackLifecycleCoordinator.isEngineContextReusable(
                isLoadedFlag = true,
                loadedModelId = "img-q4",
                requestedModelId = "img-q4",
                engineIsLoaded = true,
                isInErrorState = true,
            ),
        )
    }

    @Test
    fun computeImageStackBytesPrefersMeasuredOnDiskSizeAndClampsFloor() {
        assertEquals(
            8_000_000_000L,
            ImageStackLifecycleCoordinator.computeImageStackBytes(
                onDiskBytes = 8_000_000_000L,
                fallbackInstalledBytes = 9_500_000_000L,
            ),
        )
        assertEquals(
            9_500_000_000L,
            ImageStackLifecycleCoordinator.computeImageStackBytes(
                onDiskBytes = 0L,
                fallbackInstalledBytes = 9_500_000_000L,
            ),
        )
        assertEquals(
            1L,
            ImageStackLifecycleCoordinator.computeImageStackBytes(
                onDiskBytes = 0L,
                fallbackInstalledBytes = 0L,
            ),
        )
        assertEquals(
            1L,
            ImageStackLifecycleCoordinator.computeImageStackBytes(
                onDiskBytes = -10L,
                fallbackInstalledBytes = -5L,
            ),
        )
    }

    @Test
    fun statusModelIdExtractsModelIdAcrossAllDownloadStates() {
        val pausedProgress = LlamaEngine.Companion.DownloadProgress("paused", 40L, 200L)
        assertNull(ImageStackLifecycleCoordinator.statusModelId(ModelDownloadController.Status.Idle))
        assertEquals(
            "m1",
            ImageStackLifecycleCoordinator.statusModelId(
                ModelDownloadController.Status.Running("m1", "Downloading", 0.5f),
            ),
        )
        assertEquals(
            "m2",
            ImageStackLifecycleCoordinator.statusModelId(
                ModelDownloadController.Status.Paused("m2", pausedProgress),
            ),
        )
        assertEquals(
            "m3",
            ImageStackLifecycleCoordinator.statusModelId(
                ModelDownloadController.Status.Completed("m3"),
            ),
        )
        assertEquals(
            "m4",
            ImageStackLifecycleCoordinator.statusModelId(
                ModelDownloadController.Status.Cancelled("m4"),
            ),
        )
        assertEquals(
            "m5",
            ImageStackLifecycleCoordinator.statusModelId(
                ModelDownloadController.Status.Failed("m5", "network"),
            ),
        )
        assertEquals(
            "m6",
            ImageStackLifecycleCoordinator.statusModelId(
                ModelDownloadController.Status.Busy("m6", "m1"),
            ),
        )
    }

    @Test
    fun classifyDownloadStatusDistinguishesTerminalPausedAndProgress() {
        val pausedProgress = LlamaEngine.Companion.DownloadProgress("paused", 40L, 100L)
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Done,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(
                ModelDownloadController.Status.Completed("m1"),
            ),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Aborted,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(
                ModelDownloadController.Status.Failed("m1", "timeout"),
            ),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Aborted,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(
                ModelDownloadController.Status.Cancelled("m1"),
            ),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Paused,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(
                ModelDownloadController.Status.Paused("m1", pausedProgress),
            ),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Progress,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(
                ModelDownloadController.Status.Running("m1", "Downloading", 0.4f),
            ),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Progress,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(ModelDownloadController.Status.Idle),
        )
        assertEquals(
            ImageStackLifecycleCoordinator.DownloadOutcome.Progress,
            ImageStackLifecycleCoordinator.classifyDownloadStatus(ModelDownloadController.Status.Busy("m1", "m0")),
        )
    }

    @Test
    fun selectDistinctSeedSkipsUsedSeedAndBoundsRetries() {
        val candidates = ArrayDeque(listOf(42L, 42L, 99L))
        val picked = ImageStackLifecycleCoordinator.selectDistinctSeed(used = 42L) {
            candidates.removeFirst()
        }
        assertEquals(99L, picked)
        assertNotEquals(42L, picked)

        var calls = 0
        val exhausted = ImageStackLifecycleCoordinator.selectDistinctSeed(used = 7L) {
            calls++
            7L
        }
        assertEquals(7L, exhausted)
        assertEquals("Loop must stop after initial draw + 8 retries", 9, calls)

        assertEquals(
            123L,
            ImageStackLifecycleCoordinator.selectDistinctSeed(used = null) { 123L },
        )
    }
}
