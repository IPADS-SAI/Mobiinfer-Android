package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

class RuntimeBackendQuarantineTest {

    @get:Rule
    val tempDir = TemporaryFolder()

    @Test
    fun recordsQueriesExpiresAndClearsQuarantineEntries() {
        val now = AtomicLong(1_000L)
        val q = RuntimeBackendQuarantine(clockMs = { now.get() })

        assertTrue(q.isEmpty())
        assertEquals("none", q.formatSanitizedSummary())
        assertEquals(VmemTier.FLAG_NONE, q.toImageGenCapabilityFlags())

        // Session-long Hexagon quarantine (e.g. DSP 0xc fatal timeout).
        val hex1 = q.quarantine(
            RuntimeBackendQuarantine.Backend.HEXAGON,
            RuntimeBackendQuarantine.ReasonCodes.DSP_FATAL_TIMEOUT_0XC,
        )
        assertEquals(1, hex1.occurrenceCount)
        assertEquals(1_000L, hex1.recordedAtMs)
        assertNull(hex1.expiresAtMs)
        assertTrue(q.isQuarantined(RuntimeBackendQuarantine.Backend.HEXAGON))
        assertFalse(q.isQuarantined(RuntimeBackendQuarantine.Backend.VULKAN))
        assertEquals(VmemTier.FLAG_HEXAGON_QUARANTINED, q.toImageGenCapabilityFlags())

        // Repeated fault increments occurrence count.
        now.set(2_000L)
        val hex2 = q.quarantine(
            RuntimeBackendQuarantine.Backend.HEXAGON,
            RuntimeBackendQuarantine.ReasonCodes.DMABUF_OOM,
        )
        assertEquals(2, hex2.occurrenceCount)
        assertEquals("dmabuf_oom", hex2.reasonCode)

        // Timed Vulkan quarantine (e.g. DEVICE_LOST for 5s).
        val vk = q.quarantine(
            RuntimeBackendQuarantine.Backend.VULKAN,
            RuntimeBackendQuarantine.ReasonCodes.VULKAN_DEVICE_LOST,
            durationMs = 5_000L,
        )
        assertEquals(7_000L, vk.expiresAtMs)
        assertEquals(
            VmemTier.FLAG_HEXAGON_QUARANTINED or VmemTier.FLAG_VULKAN_QUARANTINED,
            q.toImageGenCapabilityFlags(),
        )
        val summaryBeforeExpiry = q.formatSanitizedSummary()
        assertTrue(summaryBeforeExpiry.contains("HEXAGON(dmabuf_oom,hits=2,ttl=session)"))
        assertTrue(summaryBeforeExpiry.contains("VULKAN(vulkan_device_lost,hits=1,ttl=5s)"))

        // Advance past Vulkan TTL: Vulkan auto-recovers while session-long Hexagon stays quarantined.
        now.set(7_000L)
        assertFalse(q.isQuarantined(RuntimeBackendQuarantine.Backend.VULKAN))
        assertNull(q.activeRecord(RuntimeBackendQuarantine.Backend.VULKAN))
        assertTrue(q.isQuarantined(RuntimeBackendQuarantine.Backend.HEXAGON))
        assertEquals(VmemTier.FLAG_HEXAGON_QUARANTINED, q.toImageGenCapabilityFlags())

        // Manual clear recovers Hexagon cleanly.
        assertTrue(q.clear(RuntimeBackendQuarantine.Backend.HEXAGON))
        assertFalse(q.clear(RuntimeBackendQuarantine.Backend.HEXAGON))
        assertTrue(q.isEmpty())
        assertEquals("none", q.formatSanitizedSummary())
    }

    @Test
    fun sanitizesHostileReasonCodesAndNeverLeaksPathsOrSecrets() {
        val q = RuntimeBackendQuarantine(clockMs = { 5_000L })
        val rec = q.quarantine(
            RuntimeBackendQuarantine.Backend.HEXAGON,
            "DSP /data/user/0/com.mobiinfer.demo/files/model.gguf Bearer secret-token-123 sk-abcdefgh9999",
        )
        val summary = q.formatSanitizedSummary()

        assertFalse(rec.reasonCode.contains("/data/user/0"))
        assertFalse(rec.reasonCode.contains("secret-token-123"))
        assertFalse(rec.reasonCode.contains("sk-abcdefgh9999"))
        assertFalse(summary.contains("/data/user/0"))
        assertFalse(summary.contains("secret-token-123"))
        assertTrue(rec.reasonCode.length <= 64)
        assertTrue(rec.reasonCode.matches(Regex("^[a-z0-9_.-]+$")))

        // Blank reason falls back safely.
        val blank = q.quarantine(RuntimeBackendQuarantine.Backend.VULKAN, "   ")
        assertEquals("unknown_runtime_fault", blank.reasonCode)
    }

    @Test
    fun isThreadSafeUnderConcurrentUpdatesReadsAndClears() {
        val q = RuntimeBackendQuarantine()
        val threads = 8
        val iterations = 500
        val pool = Executors.newFixedThreadPool(threads)
        val start = CountDownLatch(1)
        val done = CountDownLatch(threads)
        val failure = AtomicReference<Throwable?>(null)

        for (t in 0 until threads) {
            pool.submit {
                try {
                    start.await(5, TimeUnit.SECONDS)
                    for (i in 0 until iterations) {
                        val backend = if ((t + i) % 2 == 0) {
                            RuntimeBackendQuarantine.Backend.HEXAGON
                        } else {
                            RuntimeBackendQuarantine.Backend.VULKAN
                        }
                        when (i % 4) {
                            0 -> q.quarantine(backend, "fault_$i", durationMs = 60_000L)
                            1 -> q.isQuarantined(backend)
                            2 -> q.formatSanitizedSummary()
                            else -> q.clear(backend)
                        }
                    }
                } catch (e: Throwable) {
                    failure.compareAndSet(null, e)
                } finally {
                    done.countDown()
                }
            }
        }
        start.countDown()
        assertTrue("Concurrent stress workers timed out", done.await(15, TimeUnit.SECONDS))
        pool.shutdownNow()
        assertNull("Unexpected concurrency error: ${failure.get()}", failure.get())

        q.clearAll()
        assertTrue(q.isEmpty())
    }

    @Test
    fun sessionOnlyInvariantNeverTouchesPersistentCapabilityCache() {
        // Behavioral check: persistent no_backup/capability/{tier0,tier1}.json remain untouched.
        val capDir = File(tempDir.root, "no_backup/capability").apply { mkdirs() }
        val tier0 = File(capDir, "tier0.json").apply { writeText("""{"schema_version":1,"source":"STATIC"}""") }
        val tier1 = File(capDir, "tier1.json").apply { writeText("""{"schema_version":1,"source":"PROBED","status":"READY"}""") }
        val tier0Before = tier0.readText()
        val tier1Before = tier1.readText()

        val q = RuntimeBackendQuarantine()
        q.quarantine(RuntimeBackendQuarantine.Backend.HEXAGON, RuntimeBackendQuarantine.ReasonCodes.DSP_FATAL_TIMEOUT_0XC)
        q.quarantine(RuntimeBackendQuarantine.Backend.VULKAN, RuntimeBackendQuarantine.ReasonCodes.VULKAN_DEVICE_LOST)
        q.formatSanitizedSummary()
        q.clearAll()

        assertEquals(tier0Before, tier0.readText())
        assertEquals(tier1Before, tier1.readText())

        // Structural contract check: RuntimeBackendQuarantine.kt has zero filesystem/prefs/Context code or imports.
        val source = locateRepoFile(
            "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/RuntimeBackendQuarantine.kt"
        ).readText(Charsets.UTF_8)
        val codeOnly = source
            .replace(Regex("/\\*[\\s\\S]*?\\*/"), "")
            .lineSequence()
            .filterNot { it.trimStart().startsWith("//") }
            .joinToString("\n")
        assertFalse("Quarantine must never import java.io.File", codeOnly.contains("java.io.File"))
        assertFalse("Quarantine must never reference SharedPreferences", codeOnly.contains("SharedPreferences"))
        assertFalse("Quarantine must never reference Context", codeOnly.contains("android.content.Context"))
        assertFalse("Quarantine must never write files", codeOnly.contains("writeText"))
        assertFalse("Quarantine must never open FileOutputStream", codeOnly.contains("FileOutputStream"))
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
