package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class HtpProbeLogTest {
    @get:Rule val dir = TemporaryFolder()

    @Test fun freshLaunchAllowsHtpAndProvidesPendingProbePath() {
        val log = HtpProbeLog(dir.root)
        assertFalse(log.hasInterruptedProbe())
        assertFalse(log.shouldDefer(mediaTek = false))
        assertTrue(log.report().isEmpty())

        val decision = log.resolveInitDecision(mediaTek = false)
        assertTrue(decision.allowHtp)
        assertEquals(log.pending.absolutePath, decision.probePath)
        assertFalse(decision.crashedFallback)

        val mtkDecision = log.resolveInitDecision(mediaTek = true)
        assertFalse(mtkDecision.allowHtp)
        assertEquals("", mtkDecision.probePath)
        assertFalse(mtkDecision.crashedFallback)
    }

    @Test fun interruptedProbeTriggersSafeFallbackAndPreservesMarkerAcrossRestarts() {
        val log = HtpProbeLog(dir.root)
        val trace = "HTP0 probe begin sessions=1\n" +
            "htp-probe open absolute rc=0x1\n" +
            "htp-probe open env domain=3 arch=v81 begin\n"
        log.pending.writeText(trace)

        repeat(3) {
            val restart = HtpProbeLog(dir.root)
            assertTrue(restart.hasInterruptedProbe())
            assertTrue(restart.shouldDefer(mediaTek = false))
            assertFalse(restart.shouldDefer(mediaTek = true))

            val decision = restart.resolveInitDecision(mediaTek = false)
            assertFalse("Fallback launch must disable HTP to break crash-loop", decision.allowHtp)
            assertEquals("Fallback launch must pass empty probePath so marker stays untouched", "", decision.probePath)
            assertTrue(decision.crashedFallback)

            // Marker must remain intact on disk after resolving fallback decision and building report.
            assertTrue(restart.pending.isFile)
            val report = restart.report()
            assertTrue(report.contains("pending or interrupted"))
            assertTrue(report.contains("absolute rc=0x1"))
            assertTrue(report.contains("open env"))
        }

        // MediaTek devices still bypass HTP without setting crashedFallback.
        val mtkDecision = HtpProbeLog(dir.root).resolveInitDecision(mediaTek = true)
        assertFalse(mtkDecision.allowHtp)
        assertEquals("", mtkDecision.probePath)
        assertFalse(mtkDecision.crashedFallback)
    }

    @Test fun completedProbeAllowsHtpAndReportsCompletedTrace() {
        val log = HtpProbeLog(dir.root)
        log.pending.writeText("HTP0 probe begin sessions=1\nHTP0 usable=1\n")
        assertTrue(log.pending.renameTo(File(dir.root, "htp-probe.pending.done")))

        val restart = HtpProbeLog(dir.root)
        assertFalse(restart.hasInterruptedProbe())
        assertFalse(restart.shouldDefer(mediaTek = false))

        val decision = restart.resolveInitDecision(mediaTek = false)
        assertTrue(decision.allowHtp)
        assertEquals(restart.pending.absolutePath, decision.probePath)
        assertFalse(decision.crashedFallback)

        val report = restart.report()
        assertTrue(report.contains("completed"))
        assertTrue(report.contains("usable=1"))
    }

    @Test fun clearInterruptedMarkerReEnablesHtpProbeExplicitly() {
        val log = HtpProbeLog(dir.root)
        assertFalse(log.clearInterruptedMarker())

        log.pending.writeText("htp-probe drv-init begin\n")
        assertTrue(log.shouldDefer(mediaTek = false))
        assertTrue(log.clearInterruptedMarker())
        assertFalse(log.pending.exists())
        assertFalse(log.hasInterruptedProbe())
        assertFalse(log.shouldDefer(mediaTek = false))

        val decision = log.resolveInitDecision(mediaTek = false)
        assertTrue(decision.allowHtp)
        assertEquals(log.pending.absolutePath, decision.probePath)
        assertFalse(decision.crashedFallback)
        assertFalse(log.clearInterruptedMarker())
    }

    @Test fun emptyMarkerTakesPriorityOverPreviousSuccessAndBoundsReportLength() {
        val log = HtpProbeLog(dir.root)
        File(dir.root, "htp-probe.pending.done").writeText("HTP0 usable=1")
        assertTrue(log.pending.createNewFile())
        assertTrue(log.shouldDefer(mediaTek = false))
        assertFalse(log.report().contains("usable=1"))

        log.pending.writeText("x".repeat(100_000))
        assertTrue(log.report().length < 9000)
    }
}
