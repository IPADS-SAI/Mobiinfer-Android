package com.mobiinfer.demo

import java.io.IOException
import java.util.concurrent.CyclicBarrier
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class StoragePreflightTest {

    private val mib = 1024L * 1024L
    private val gib = 1024L * 1024L * 1024L

    @Test
    fun bundleReconciliationChargesFailedReuseAndReleasesVerifiedReuse() {
        val reservations = StoragePreflight.Reservations()
        val free = 50L * gib
        val bundle = requireNotNull(reservations.reserve("volume", 20L * gib) { free })
        val other = requireNotNull(reservations.reserve("volume", 25L * gib) { free })

        assertFalse(reservations.reconcile(bundle, 26L * gib) { free })
        assertEquals(20L * gib, bundle.remaining)
        other.close()
        assertTrue(reservations.reconcile(bundle, 26L * gib) { free })
        assertFalse(reservations.coverWrite(bundle, 50L * gib) { free })
        assertTrue(reservations.reconcile(bundle, 8L * gib) { free })
        assertEquals(42L * gib, reservations.availableFor("volume", { free }))
        bundle.close()
    }

    @Test
    fun simultaneousHqDownloadsCannotBothReserveTheSameFreeBytes() {
        val reservations = StoragePreflight.Reservations()
        val start = CyclicBarrier(2)
        val workers = Executors.newFixedThreadPool(2)
        try {
            val jobs = listOf(25L, 29L).map { size ->
                workers.submit<StoragePreflight.Reservation?> {
                    start.await(3, TimeUnit.SECONDS)
                    reservations.reserve("same volume", size * gib) { 40L * gib }
                }
            }
            val admitted = jobs.mapNotNull { it.get(3, TimeUnit.SECONDS) }
            assertEquals(1, admitted.size)
            admitted.single().close()
            reservations.reserve("same volume", 29L * gib) { 40L * gib }.use { assertNotNull(it) }
        } finally {
            workers.shutdownNow()
        }
    }

    @Test
    fun queuedReservationsAndWrittenPrefixesShareTheVolumeBudget() {
        val reservations = StoragePreflight.Reservations()
        val free = 60L * gib
        val active = requireNotNull(reservations.reserve("volume", 25L * gib) { free })
        val queued = requireNotNull(reservations.reserve("volume", 29L * gib) { free })
        active.onDiskDelta(10L * gib)
        assertEquals(6L * gib, reservations.availableFor("volume", { free - 10L * gib }))
        assertNull(reservations.reserve("volume", 7L * gib) { free - 10L * gib })
        reservations.reserve("other volume", 29L * gib) { free }.use { assertNotNull(it) }

        active.onDiskDelta(-10L * gib)
        assertEquals(6L * gib, reservations.availableFor("volume", { free }))
        queued.close()
        assertEquals(35L * gib, reservations.availableFor("volume", { free }))
        active.close()
        active.close()
        assertEquals(free, reservations.availableFor("volume", { free }))
    }

    @Test
    fun reservationsReleaseOnFailureAndCancellation() = runBlocking {
        val reservations = StoragePreflight.Reservations()
        val free = 40L * gib
        assertThrows(IOException::class.java) {
            requireNotNull(reservations.reserve("volume", 25L * gib) { free }).use {
                throw IOException("Download failed")
            }
        }
        val held = CompletableDeferred<Unit>()
        val download = launch {
            requireNotNull(reservations.reserve("volume", 25L * gib) { free }).use {
                held.complete(Unit)
                kotlinx.coroutines.awaitCancellation()
            }
        }
        held.await()
        assertNull(reservations.reserve("volume", 29L * gib) { free })
        download.cancelAndJoin()
        assertEquals(free, reservations.availableFor("volume", { free }))
    }

    @Test
    fun freshDownloadAllowsWhenAvailableMeetsRequiredPlusMarginAndBlocksWhenShort() {
        val margin = StoragePreflight.DEFAULT_SAFETY_MARGIN_BYTES
        assertEquals(256L * mib, margin)

        val required = 12L * gib
        val exactEnough = StoragePreflight.decideDownloadSpace(
            requiredBytes = required,
            availableBytes = required + margin
        )
        assertTrue(exactEnough.hasEnoughSpace)
        assertEquals(required, exactEnough.remainingDownloadBytes)
        assertEquals(required + margin, exactEnough.requiredBytesWithMargin)
        assertEquals(0L, exactEnough.deficitBytes)

        val oneByteShort = StoragePreflight.decideDownloadSpace(
            requiredBytes = required,
            availableBytes = required + margin - 1L
        )
        assertFalse(oneByteShort.hasEnoughSpace)
        assertEquals(1L, oneByteShort.deficitBytes)

        val realLowSpace = StoragePreflight.decideDownloadSpace(
            requiredBytes = 19L * gib,
            availableBytes = 10L * gib
        )
        assertFalse(realLowSpace.hasEnoughSpace)
        assertEquals(19L * gib + margin, realLowSpace.requiredBytesWithMargin)
        assertEquals(9L * gib + margin, realLowSpace.deficitBytes)
    }

    @Test
    fun resumeSubtractsExistingAndPartBytesSoItNeverFalseBlocks() {
        val total = 19L * gib
        val alreadyOnDisk = 12L * gib // completed layers + .part file
        val remaining = StoragePreflight.computeRemainingDownloadBytes(total, alreadyOnDisk)
        assertEquals(7L * gib, remaining)

        // Only 8 GiB free on phone: full 19 GiB check would falsely block,
        // but remaining 7 GiB + 256 MiB margin passes cleanly.
        val decision = StoragePreflight.decideDownloadSpace(
            requiredBytes = remaining,
            availableBytes = 8L * gib
        )
        assertTrue(decision.hasEnoughSpace)
        assertEquals(7L * gib, decision.remainingDownloadBytes)
        assertEquals(0L, decision.deficitBytes)

        // When on-disk files already equal or exceed total, remaining clamps to 0.
        assertEquals(0L, StoragePreflight.computeRemainingDownloadBytes(total, total + 100L * mib))
        assertEquals(total, StoragePreflight.computeRemainingDownloadBytes(total, -500L))
    }

    @Test
    fun updateSpaceUsesStagedBytesInsteadOfInstalledModelBytes() {
        val total = 20L * gib
        val oldInstalledBytes = 18L * gib
        val stagedBytes = 3L * gib

        assertEquals(
            17L * gib,
            StoragePreflight.remainingModelDownloadBytes(
                totalToFetch = total,
                stagedBytes = stagedBytes,
                legacyPartialBytes = oldInstalledBytes,
                hasInstalledModel = true,
            ),
        )
        assertEquals(
            20L * gib,
            StoragePreflight.remainingModelDownloadBytes(
                totalToFetch = total,
                stagedBytes = 0L,
                legacyPartialBytes = oldInstalledBytes,
                hasInstalledModel = true,
            ),
        )
    }

    @Test
    fun freshDownloadResumeCountsLegacyOrStagingWithoutDoubleCounting() {
        val total = 20L * gib

        assertEquals(
            8L * gib,
            StoragePreflight.remainingModelDownloadBytes(
                totalToFetch = total,
                stagedBytes = 8L * gib,
                legacyPartialBytes = 12L * gib,
                hasInstalledModel = false,
            ),
        )
        assertEquals(
            8L * gib,
            StoragePreflight.remainingModelDownloadBytes(
                totalToFetch = total,
                stagedBytes = 12L * gib,
                legacyPartialBytes = 8L * gib,
                hasInstalledModel = false,
            ),
        )
        assertEquals(
            0L,
            StoragePreflight.remainingModelDownloadBytes(
                totalToFetch = total,
                stagedBytes = 25L * gib,
                legacyPartialBytes = -1L,
                hasInstalledModel = false,
            ),
        )
    }

    @Test
    fun handlesZeroNegativeUnknownAndOverflowSafely() {
        // Unknown or zero download size never blocks.
        assertEquals(0L, StoragePreflight.computeRemainingDownloadBytes(0L, 100L))
        assertEquals(0L, StoragePreflight.computeRemainingDownloadBytes(-1024L, 100L))
        val zeroReq = StoragePreflight.decideDownloadSpace(requiredBytes = 0L, availableBytes = 0L)
        assertTrue(zeroReq.hasEnoughSpace)
        assertEquals(0L, zeroReq.requiredBytesWithMargin)

        val negativeReq = StoragePreflight.decideDownloadSpace(requiredBytes = -5L, availableBytes = 0L)
        assertTrue(negativeReq.hasEnoughSpace)

        // Real 0 available bytes with positive requirement MUST block.
        val diskFull = StoragePreflight.decideDownloadSpace(requiredBytes = 100L * mib, availableBytes = 0L)
        assertFalse(diskFull.hasEnoughSpace)
        assertEquals(100L * mib + StoragePreflight.DEFAULT_SAFETY_MARGIN_BYTES, diskFull.deficitBytes)

        // Negative availableBytes means StatFs failed: fail open rather than permanently locking out.
        val statFsError = StoragePreflight.decideDownloadSpace(requiredBytes = 5L * gib, availableBytes = -1L)
        assertTrue(statFsError.hasEnoughSpace)
        assertEquals(0L, statFsError.deficitBytes)

        // Negative margin clamps to 0; Long.MAX_VALUE addition does not overflow.
        val negMargin = StoragePreflight.decideDownloadSpace(
            requiredBytes = 1L * gib,
            availableBytes = 1L * gib,
            safetyMarginBytes = -100L
        )
        assertTrue(negMargin.hasEnoughSpace)
        assertEquals(1L * gib, negMargin.requiredBytesWithMargin)

        val overflow = StoragePreflight.decideDownloadSpace(
            requiredBytes = Long.MAX_VALUE - 10L,
            availableBytes = 100L * gib,
            safetyMarginBytes = 256L * mib
        )
        assertFalse(overflow.hasEnoughSpace)
        assertEquals(Long.MAX_VALUE, overflow.requiredBytesWithMargin)
    }

    @Test
    fun formatsStorageSizesDeterministically() {
        assertEquals("0 MB", StoragePreflight.formatStorageSize(0L))
        assertEquals("0 MB", StoragePreflight.formatStorageSize(-42L))
        assertEquals("<1 MB", StoragePreflight.formatStorageSize(512L * 1024L))
        assertEquals("256 MB", StoragePreflight.formatStorageSize(256L * mib))
        assertEquals("1.0 GB", StoragePreflight.formatStorageSize(1L * gib))
        assertEquals("12.5 GB", StoragePreflight.formatStorageSize(12L * gib + 512L * mib))
    }

    @Test
    fun clampsCorruptedOversizedTmpExtraFileSoSiblingMissingBytesAreNotMasked() {
        val expectedFileA = 1L * gib
        val expectedFileB = 2L * gib
        // Corrupted .tmp for file A is 5 GiB (> 1 GiB expected): must clamp to 1 GiB.
        val countedA = StoragePreflight.clampPartialExtraBytes(
            partBytes = 0L,
            tmpBytes = 5L * gib,
            expectedFileBytes = expectedFileA
        )
        assertEquals(expectedFileA, countedA)

        // Total needed for A + B is 3 GiB; only 1 GiB of A is credited, leaving 2 GiB for B.
        val remaining = StoragePreflight.computeRemainingDownloadBytes(
            totalDownloadBytes = expectedFileA + expectedFileB,
            alreadyOnDiskBytes = countedA
        )
        assertEquals(expectedFileB, remaining)

        // When expected size is unknown/null, sums non-negative .part + .tmp without overflow.
        assertEquals(
            300L * mib,
            StoragePreflight.clampPartialExtraBytes(100L * mib, 200L * mib, null)
        )
        assertEquals(
            0L,
            StoragePreflight.clampPartialExtraBytes(-10L, -20L, expectedFileA)
        )
        assertEquals(
            Long.MAX_VALUE,
            StoragePreflight.clampPartialExtraBytes(Long.MAX_VALUE - 5L, 100L, null)
        )
    }
}
