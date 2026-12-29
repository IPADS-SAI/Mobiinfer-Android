package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class HexagonQuarantineGateTest {

    @get:Rule
    val tempDir = TemporaryFolder()

    @Test
    fun cleanNativeSnapshotAllowsReload() {
        val snap = HexagonQuarantineGate.decodeNativeSnapshot(longArrayOf(0L, 0L, 0L))
        assertEquals(HexagonQuarantineGate.Snapshot.CLEAN, snap)

        val decision = HexagonQuarantineGate.evaluateReloadAdmission(snap)
        assertTrue(decision.allowed)
        assertFalse(decision.blocked)

        val checked = HexagonQuarantineGate.requireReloadAllowed(
            settleQuiescentFatal = true,
            snapshotProvider = { snap },
        )
        assertTrue(checked.allowed)
    }

    @Test
    fun prevalidatesNullShortAndCorruptedNativeArraysBeforeDecision() {
        assertEquals(
            HexagonQuarantineGate.Snapshot.CLEAN,
            HexagonQuarantineGate.decodeNativeSnapshot(null),
        )
        assertEquals(
            HexagonQuarantineGate.Snapshot.CLEAN,
            HexagonQuarantineGate.decodeNativeSnapshot(longArrayOf()),
        )
        assertEquals(
            HexagonQuarantineGate.Snapshot.CLEAN,
            HexagonQuarantineGate.decodeNativeSnapshot(longArrayOf(128L * 1024L * 1024L, 2L)),
        )
        // Corrupted negative readings with unrecoverable == 0 sanitize to CLEAN.
        assertEquals(
            HexagonQuarantineGate.Snapshot.CLEAN,
            HexagonQuarantineGate.decodeNativeSnapshot(longArrayOf(-4096L, -1L, 0L)),
        )

        // Corrupted negative bytes paired with unrecoverable == 1 must fail closed (never bypass gate).
        val corruptedFatal = HexagonQuarantineGate.decodeNativeSnapshot(longArrayOf(-1L, 3L, 1L))
        assertTrue(corruptedFatal.unrecoverable)
        assertTrue(corruptedFatal.bytesUnknown)
        assertEquals(0L, corruptedFatal.quarantinedBytes)
        assertTrue(HexagonQuarantineGate.evaluateReloadAdmission(corruptedFatal).blocked)

        // Partial ABI: unrecoverable == 1 without byte/count telemetry must fail closed.
        val partialAbi = HexagonQuarantineGate.decodeNativeSnapshot(longArrayOf(0L, 0L, 1L))
        assertTrue(partialAbi.unrecoverable)
        assertTrue(partialAbi.bytesUnknown)
        assertTrue(HexagonQuarantineGate.evaluateReloadAdmission(partialAbi).blocked)

        // Positive bytes with stale unrecoverable == 0 still latches unrecoverable and blocks >= threshold.
        val positiveOnly = HexagonQuarantineGate.decodeNativeSnapshot(
            longArrayOf(HexagonQuarantineGate.DEFAULT_BLOCK_THRESHOLD_BYTES, 1L, 0L),
        )
        assertTrue(positiveOnly.unrecoverable)
        assertTrue(HexagonQuarantineGate.evaluateReloadAdmission(positiveOnly).blocked)
    }

    @Test
    fun enforcesThresholdBoundariesAndClampsNonPositiveThresholds() {
        val threshold = HexagonQuarantineGate.DEFAULT_BLOCK_THRESHOLD_BYTES
        assertEquals(64L * 1024L * 1024L, threshold)

        val below = HexagonQuarantineGate.decodeNativeSnapshot(longArrayOf(threshold - 1L, 1L, 1L))
        assertTrue(HexagonQuarantineGate.evaluateReloadAdmission(below, threshold).allowed)

        val atThreshold = HexagonQuarantineGate.decodeNativeSnapshot(longArrayOf(threshold, 2L, 1L))
        assertTrue(HexagonQuarantineGate.evaluateReloadAdmission(atThreshold, threshold).blocked)

        val multiGiB = HexagonQuarantineGate.decodeNativeSnapshot(
            longArrayOf(4L * 1024L * 1024L * 1024L, 18L, 1L),
        )
        assertTrue(HexagonQuarantineGate.evaluateReloadAdmission(multiGiB, threshold).blocked)

        val saturated = HexagonQuarantineGate.decodeNativeSnapshot(
            longArrayOf(Long.MAX_VALUE, Long.MAX_VALUE, 1L),
        )
        assertTrue(HexagonQuarantineGate.evaluateReloadAdmission(saturated, threshold).blocked)

        // Non-positive threshold clamps safely to 1 byte without blocking CLEAN state.
        val cleanDecision = HexagonQuarantineGate.evaluateReloadAdmission(
            HexagonQuarantineGate.Snapshot.CLEAN,
            thresholdBytes = 0L,
        )
        assertTrue(cleanDecision.allowed)
        assertEquals(1L, cleanDecision.thresholdBytes)

        val oneByte = HexagonQuarantineGate.decodeNativeSnapshot(longArrayOf(1L, 1L, 1L))
        assertTrue(HexagonQuarantineGate.evaluateReloadAdmission(oneByte, thresholdBytes = -10L).blocked)
    }

    @Test
    fun requireReloadAllowedForwardsSettleFlagAndEmitsActionableRestartGuidance() {
        var capturedSettle: Boolean? = null
        val leakBytes = (3L * 1024L * 1024L * 1024L) + (512L * 1024L * 1024L) // 3.50 GiB
        val snap = HexagonQuarantineGate.Snapshot(
            quarantinedBytes = leakBytes,
            quarantinedCount = 14L,
            unrecoverable = true,
        )

        try {
            HexagonQuarantineGate.requireReloadAllowed(
                settleQuiescentFatal = true,
                snapshotProvider = { settle ->
                    capturedSettle = settle
                    snap
                },
            )
            fail("Expected ReloadBlockedException when quarantined bytes exceed threshold")
        } catch (e: HexagonQuarantineGate.ReloadBlockedException) {
            assertEquals(true, capturedSettle)
            assertEquals(leakBytes, e.snapshot.quarantinedBytes)
            assertEquals(14L, e.snapshot.quarantinedCount)

            val detail = e.formatDetail()
            assertTrue("Detail must include GiB amount: $detail", detail.contains("3.50 GiB"))
            assertTrue("Detail must include block count: $detail", detail.contains("14 block(s)"))
            assertTrue("Detail must warn about out-of-memory kill: $detail", detail.contains("out-of-memory"))
            assertTrue("Detail must instruct restart: $detail", detail.contains("Restart the app"))
        }

        // Unknown-size fail-closed exception omits "0.0 MiB" while preserving restart guidance.
        val unknownEx = HexagonQuarantineGate.ReloadBlockedException(
            snapshot = HexagonQuarantineGate.Snapshot(0L, 0L, unrecoverable = true, bytesUnknown = true),
            thresholdBytes = HexagonQuarantineGate.DEFAULT_BLOCK_THRESHOLD_BYTES,
        )
        val unknownDetail = unknownEx.formatDetail()
        assertFalse("Unknown-size detail must not show 0.0 MiB: $unknownDetail", unknownDetail.contains("0.0 MiB"))
        assertTrue("Unknown-size detail must instruct restart: $unknownDetail", unknownDetail.contains("Restart the app"))
    }

    @Test
    fun resolveBlockedExceptionMatchesDirectAndNativeBackstopOnlyWhenGateIsBlocked() {
        val blockedSnap = HexagonQuarantineGate.Snapshot(
            quarantinedBytes = 256L * 1024L * 1024L,
            quarantinedCount = 4L,
            unrecoverable = true,
        )
        val direct = HexagonQuarantineGate.ReloadBlockedException(
            blockedSnap,
            HexagonQuarantineGate.DEFAULT_BLOCK_THRESHOLD_BYTES,
        )
        assertEquals(direct, HexagonQuarantineGate.resolveBlockedException(direct))

        // Native backstop error (MODEL stage, code 5) resolves when quarantine is active
        // and queries strictly in read-only mode (settle=false).
        val nativeCode5 = NativeLoadException(
            AppError.LoadStage.MODEL,
            HexagonQuarantineGate.NATIVE_LOAD_CODE_QUARANTINE_BLOCKED,
            "Failed to load model (code: 5)",
        )
        var resolveSettleArg: Boolean? = null
        val resolved = HexagonQuarantineGate.resolveBlockedException(
            error = nativeCode5,
            snapshotProvider = { settle ->
                resolveSettleArg = settle
                blockedSnap
            },
        )
        assertNotNull(resolved)
        assertEquals(false, resolveSettleArg)
        assertEquals(blockedSnap, resolved?.snapshot)

        // Same native code 5 must NOT be misclassified if quarantine snapshot is clean.
        assertNull(
            HexagonQuarantineGate.resolveBlockedException(
                error = nativeCode5,
                snapshotProvider = { HexagonQuarantineGate.Snapshot.CLEAN },
            ),
        )

        // Unrelated stage or error code never resolves as quarantine block even if active.
        val otherCode = NativeLoadException(AppError.LoadStage.MODEL, 1, "Failed to load model (code: 1)")
        val visionStage = NativeLoadException(AppError.LoadStage.VISION, 5, "Vision failed (code: 5)")
        assertNull(HexagonQuarantineGate.resolveBlockedException(otherCode) { blockedSnap })
        assertNull(HexagonQuarantineGate.resolveBlockedException(visionStage) { blockedSnap })
    }

    @Test
    fun missingNativeLibraryFallsBackCleanlyOnHostJvm() {
        // Pure JVM test environment has no libmobiinfer.so loaded; native query must not crash.
        assertEquals(
            HexagonQuarantineGate.Snapshot.CLEAN,
            HexagonQuarantineGate.queryNativeSnapshot(settleQuiescentFatal = false),
        )
    }

    @Test
    fun processScopedInvariantNeverTouchesPersistentCapabilityCacheFiles() {
        val capDir = File(tempDir.root, "no_backup/capability").apply { mkdirs() }
        val tier0 = File(capDir, "tier0.json").apply {
            writeText("""{"schema_version":1,"source":"STATIC"}""")
        }
        val tier1 = File(capDir, "tier1.json").apply {
            writeText("""{"schema_version":1,"source":"PROBED","status":"READY"}""")
        }
        val tier0Before = tier0.readText()
        val tier1Before = tier1.readText()

        val blocked = HexagonQuarantineGate.Snapshot(
            quarantinedBytes = 2L * 1024L * 1024L * 1024L,
            quarantinedCount = 6L,
            unrecoverable = true,
        )
        assertTrue(HexagonQuarantineGate.evaluateReloadAdmission(blocked).blocked)

        assertEquals(tier0Before, tier0.readText())
        assertEquals(tier1Before, tier1.readText())

        // Structural contract: HexagonQuarantineGate.kt has zero filesystem/prefs/Context code.
        val source = locateRepoFile(
            "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/HexagonQuarantineGate.kt",
        ).readText(Charsets.UTF_8)
        val codeOnly = source
            .replace(Regex("/\\*[\\s\\S]*?\\*/"), "")
            .lineSequence()
            .filterNot { it.trimStart().startsWith("//") }
            .joinToString("\n")
        assertFalse("Gate must never import java.io.File", codeOnly.contains("java.io.File"))
        assertFalse("Gate must never reference SharedPreferences", codeOnly.contains("SharedPreferences"))
        assertFalse("Gate must never reference android.content.Context", codeOnly.contains("android.content.Context"))
        assertFalse("Gate must never write files", codeOnly.contains("writeText"))
        assertFalse("Gate must never open FileOutputStream", codeOnly.contains("FileOutputStream"))
    }

    private fun locateRepoFile(relativePath: String): File {
        var dir: File? = File(System.getProperty("user.dir") ?: ".").canonicalFile
        while (dir != null) {
            val candidate = File(dir, relativePath)
            if (candidate.exists()) return candidate
            dir = dir.parentFile
        }
        error("Could not locate $relativePath from ${System.getProperty("user.dir")}")
    }
}
