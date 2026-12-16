package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

class RuntimeLogBufferTest {

    @Test
    fun evictsOldestEntriesByMaxLines() {
        val buf = LogRingBuffer(maxLines = 3, maxBytes = 4096, clockMs = { 0L })
        for (i in 1..5) {
            buf.append("model", "event-$i")
        }
        val lines = buf.snapshotLines()
        assertEquals(3, lines.size)
        assertTrue(lines[0].endsWith("[model] event-3"))
        assertTrue(lines[1].endsWith("[model] event-4"))
        assertTrue(lines[2].endsWith("[model] event-5"))
    }

    @Test
    fun evictsOldestEntriesByMaxBytesAndTruncatesOversizedSingleLine() {
        val buf = LogRingBuffer(maxLines = 100, maxBytes = 80, clockMs = { 0L })
        buf.append("backend", "first-message-payload")
        buf.append("backend", "second-message-payload")
        buf.append("backend", "third-message-payload")

        assertTrue("total bytes must stay <= maxBytes", buf.totalBytes() <= 80)
        val lines = buf.snapshotLines()
        assertTrue(lines.isNotEmpty())
        assertTrue(lines.last().endsWith("third-message-payload"))

        buf.append("huge", "x".repeat(500))
        assertTrue("oversized single entry must be truncated within maxBytes", buf.totalBytes() <= 80)
        assertEquals(1, buf.size())
        assertTrue(buf.snapshotLines().single().endsWith("…[truncated]"))
    }

    @Test
    fun redactsBearerApiKeyAndSkTokensAcrossFormats() {
        val syntheticSkToken = listOf("sk", "demo", "AbCdEf12345678").joinToString("-")
        val input = listOf(
            "Authorization: Bearer super-secret-token-12345",
            "header bearer another_secret.jwt.token",
            "X-Api-Key: my-local-key-999",
            "url=/v1/models?api_key=query_secret_777&other=ok",
            """json={"api_key":"json_secret_888","model":"qwen"}""",
            "token $syntheticSkToken",
        ).joinToString("\n")

        val redacted = RuntimeLogBuffer.redactSensitive(input)
        assertFalse(redacted.contains("super-secret-token-12345"))
        assertFalse(redacted.contains("another_secret.jwt.token"))
        assertFalse(redacted.contains("my-local-key-999"))
        assertFalse(redacted.contains("query_secret_777"))
        assertFalse(redacted.contains("json_secret_888"))
        assertFalse(redacted.contains("AbCdEf12345678"))

        assertTrue(redacted.contains("Authorization: Bearer [REDACTED]"))
        assertTrue(redacted.contains("bearer [REDACTED]"))
        assertTrue(redacted.contains("X-Api-Key: [REDACTED]"))
        assertTrue(redacted.contains("api_key=[REDACTED]&other=ok"))
        assertTrue(redacted.contains(""""api_key":"[REDACTED]""""))
        assertTrue(redacted.contains("sk-[REDACTED]"))
    }

    @Test
    fun redactsSensitiveValuesOnRingAppend() {
        val buf = LogRingBuffer(maxLines = 10, maxBytes = 4096, clockMs = { 0L })
        buf.append("local-api", "req Authorization: Bearer secret-xyz\nX-Api-Key: key-abc")
        val line = buf.snapshotLines().single()
        assertFalse(line.contains("secret-xyz"))
        assertFalse(line.contains("key-abc"))
        assertFalse("newlines in messages should be flattened", line.contains('\n'))
        assertTrue(line.contains("Bearer [REDACTED]"))
        assertTrue(line.contains("X-Api-Key: [REDACTED]"))
    }

    @Test
    fun handlesConcurrentAppendsSafelyWithinBounds() {
        val buf = LogRingBuffer(maxLines = 50, maxBytes = 8 * 1024)
        val threads = 8
        val perThread = 100
        val pool = Executors.newFixedThreadPool(threads)
        val startLatch = CountDownLatch(1)
        val doneLatch = CountDownLatch(threads)

        try {
            for (t in 0 until threads) {
                pool.execute {
                    startLatch.await(5, TimeUnit.SECONDS)
                    for (i in 0 until perThread) {
                        buf.append("worker-$t", "step=$i Bearer tok-$t-$i")
                    }
                    doneLatch.countDown()
                }
            }
            startLatch.countDown()
            assertTrue(doneLatch.await(10, TimeUnit.SECONDS))
        } finally {
            pool.shutdownNow()
        }

        val lines = buf.snapshotLines()
        assertEquals(50, lines.size)
        assertTrue(buf.totalBytes() <= 8 * 1024)
        assertTrue(lines.none { it.contains("tok-") })
    }

    @Test
    fun filtersNoisyLogcatLinesRedactsAndFormatsSnapshot() {
        val rawLogcat = sequenceOf(
            "--------- beginning of main",
            "12-16 23:00:00.001 I/adsprpc (1234): noisy fastrpc frame",
            "12-16 23:00:00.002 I/LlamaEngine(1234): [kv-snapshot] HIT restored 8192 tokens in 320 ms",
            "12-16 23:00:00.003 W/LocalApi(1234): Authorization: Bearer leak-me-not",
            "12-16 23:00:00.004 D/OpenGLRenderer(1234): render frame",
        )

        val filtered = RuntimeLogBuffer.filterAndRedactLogcatLines(rawLogcat, maxLines = 10)
        assertEquals(2, filtered.size)
        assertTrue(filtered[0].contains("[kv-snapshot] HIT restored 8192 tokens"))
        assertTrue(filtered[1].contains("Authorization: Bearer [REDACTED]"))
        assertFalse(filtered[1].contains("leak-me-not"))

        val snapshot = RuntimeLogBuffer.formatSnapshot(
            milestoneLines = listOf("00:00:00.000 [backend] Probed HTP"),
            logcatLines = filtered,
            header = "backend=HTP | X-Api-Key: header-secret",
        )
        assertFalse(snapshot.contains("header-secret"))
        assertTrue(snapshot.contains("X-Api-Key: [REDACTED]"))
        assertTrue(snapshot.contains("=== Runtime Milestones (1) ==="))
        assertTrue(snapshot.contains("=== Process Logcat (2) ==="))
    }
}
