package com.mobiinfer.demo

import android.os.Build
import java.io.ByteArrayOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.TimeUnit

/**
 * Thread-safe, memory-bounded in-memory ring buffer for runtime milestones
 * (works in both debug and release builds with zero disk I/O), paired with
 * an optional bounded, redacted snapshot of the app's own `logcat` output.
 */
class LogRingBuffer(
    val maxLines: Int = RuntimeLogBuffer.DEFAULT_MAX_LINES,
    val maxBytes: Int = RuntimeLogBuffer.DEFAULT_MAX_BYTES,
    private val clockMs: () -> Long = { System.currentTimeMillis() },
) {
    init {
        require(maxLines > 0) { "maxLines must be positive" }
        require(maxBytes >= 32) { "maxBytes must be at least 32" }
    }

    private data class Entry(val line: String, val byteCount: Int)

    private val lock = Any()
    private val entries = ArrayDeque<Entry>()
    private var totalBytes = 0
    private val timeFormat = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)

    fun append(tag: String, message: String) {
        val cleanTag = tag.trim().ifEmpty { "runtime" }
        val redacted = RuntimeLogBuffer.redactSensitive(message)
            .replace("\r\n", " ")
            .replace('\n', ' ')
            .replace('\r', ' ')
            .trim()
        synchronized(lock) {
            val timestamp = timeFormat.format(Date(clockMs()))
            val rawLine = "$timestamp [$cleanTag] $redacted"
            val boundedLine = truncateUtf8(rawLine, maxBytes)
            val byteCount = boundedLine.toByteArray(Charsets.UTF_8).size
            entries.addLast(Entry(boundedLine, byteCount))
            totalBytes += byteCount
            evictLocked()
        }
    }

    fun snapshotLines(): List<String> = synchronized(lock) {
        entries.map { it.line }
    }

    fun totalBytes(): Int = synchronized(lock) { totalBytes }

    fun size(): Int = synchronized(lock) { entries.size }

    fun clear() = synchronized(lock) {
        entries.clear()
        totalBytes = 0
    }

    private fun evictLocked() {
        while (entries.size > maxLines || (totalBytes > maxBytes && entries.size > 1)) {
            val removed = entries.removeFirst()
            totalBytes -= removed.byteCount
        }
    }

    private fun truncateUtf8(text: String, limitBytes: Int): String {
        val raw = text.toByteArray(Charsets.UTF_8)
        if (raw.size <= limitBytes) return text
        val suffix = "…[truncated]"
        val suffixBytes = suffix.toByteArray(Charsets.UTF_8).size
        val budget = (limitBytes - suffixBytes).coerceAtLeast(0)
        if (budget == 0) {
            return String(raw, 0, limitBytes, Charsets.UTF_8)
        }
        val sb = StringBuilder(budget)
        var used = 0
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            val charCount = Character.charCount(cp)
            val cpBytes = when {
                cp <= 0x7F -> 1
                cp <= 0x7FF -> 2
                cp <= 0xFFFF -> 3
                else -> 4
            }
            if (used + cpBytes > budget) break
            sb.appendCodePoint(cp)
            used += cpBytes
            i += charCount
        }
        sb.append(suffix)
        return sb.toString()
    }
}

object RuntimeLogBuffer {
    const val DEFAULT_MAX_LINES = 400
    const val DEFAULT_MAX_BYTES = 128 * 1024
    const val LOGCAT_MAX_LINES = 250
    const val LOGCAT_MAX_BYTES = 128 * 1024
    const val LOGCAT_TIMEOUT_MS = 2_000L

    private val legacyParserError = Regex("""Failed to parse input at pos [0-9]+:""")

    // Legacy exceptions appended arbitrary multiline output. No later line boundary is trusted.
    internal fun redactParserTail(input: String): String {
        val marker = legacyParserError.find(input) ?: return input
        return input.substring(0, marker.range.last) + " [REDACTED]"
    }

    private val AUTH_HEADER_REGEX = Regex(
        """(?i)(Authorization\s*:\s*(?:Bearer|Basic|Token)\s+)([^\s,"';\r\n]+)"""
    )
    private val STANDALONE_BEARER_REGEX = Regex(
        """(?i)\b(Bearer\s+)([A-Za-z0-9._~+/=-]{4,})"""
    )
    private val API_KEY_HEADER_REGEX = Regex(
        """(?i)(X-Api-Key\s*:\s*)([^\s,"';\r\n]+)"""
    )
    private val API_KEY_PARAM_REGEX = Regex(
        """(?i)([?&"']?(?:api[_-]?key|access[_-]?token)["']?\s*[:=]\s*["']?)([^\s,"'&;}\r\n]+)"""
    )
    private val SK_TOKEN_REGEX = Regex(
        """\b(sk-[A-Za-z0-9_-]{8,})\b"""
    )

    private val NOISY_LOGCAT_MARKERS = listOf(
        "adsprpc",
        "FastRPC",
        "libEGL",
        "OpenGLRenderer",
        "Choreographer",
        "InsetsController",
        "ViewRootImpl",
    )

    private val ring = LogRingBuffer()

    fun log(tag: String, message: String) {
        ring.append(tag, message)
    }

    fun snapshotLines(): List<String> = ring.snapshotLines()

    fun clear() = ring.clear()

    /**
     * Redacts Authorization / Bearer / X-Api-Key / api_key / sk- tokens so users
     * can safely copy and attach runtime logs to bug reports.
     */
    fun redactSensitive(input: String): String {
        if (input.isEmpty()) return input
        var out = AUTH_HEADER_REGEX.replace(redactParserTail(input)) { "${it.groupValues[1]}[REDACTED]" }
        out = STANDALONE_BEARER_REGEX.replace(out) { "${it.groupValues[1]}[REDACTED]" }
        out = API_KEY_HEADER_REGEX.replace(out) { "${it.groupValues[1]}[REDACTED]" }
        out = API_KEY_PARAM_REGEX.replace(out) { "${it.groupValues[1]}[REDACTED]" }
        out = SK_TOKEN_REGEX.replace(out, "sk-[REDACTED]")
        return out
    }

    /**
     * Formats an in-memory milestone section and optional redacted logcat tail
     * into a single clipboard-ready diagnostic snapshot.
     */
    fun formatSnapshot(
        milestoneLines: List<String>,
        logcatLines: List<String>,
        header: String? = null,
    ): String {
        val sb = StringBuilder()
        if (!header.isNullOrBlank()) {
            sb.append(redactSensitive(header.trim())).append("\n\n")
        }
        sb.append("=== Runtime Milestones (").append(milestoneLines.size).append(") ===\n")
        if (milestoneLines.isEmpty()) {
            sb.append("(none yet)\n")
        } else {
            for (line in milestoneLines) {
                sb.append(line).append('\n')
            }
        }
        if (logcatLines.isNotEmpty()) {
            sb.append("\n=== Process Logcat (").append(logcatLines.size).append(") ===\n")
            for (line in logcatLines) {
                sb.append(line).append('\n')
            }
        }
        return sb.toString().trimEnd()
    }

    /**
     * Collects both the in-memory runtime milestones and (optionally) a bounded,
     * redacted tail of this app's own `logcat` output. Must be called off the UI thread.
     */
    fun collectSnapshot(
        includeLogcat: Boolean = true,
        header: String? = null,
    ): String {
        val milestones = snapshotLines()
        val logcat = if (includeLogcat) readFilteredLogcat() else emptyList()
        return formatSnapshot(milestones, logcat, header)
    }

    /**
     * Reads up to [LOGCAT_MAX_LINES] lines / [LOGCAT_MAX_BYTES] from `logcat -d`
     * scoped to this app's own PID, bounded by [LOGCAT_TIMEOUT_MS] in a way that
     * is safe on minSdk 24+ (without relying on API 26+ Process.waitFor(timeout)).
     * Returns an empty list if `logcat` is unavailable or times out.
     */
    fun readFilteredLogcat(
        pid: Int = currentPid(),
        maxLines: Int = LOGCAT_MAX_LINES,
        maxBytes: Int = LOGCAT_MAX_BYTES,
        timeoutMs: Long = LOGCAT_TIMEOUT_MS,
    ): List<String> {
        if (pid <= 0) return emptyList()
        val process = try {
            ProcessBuilder(
                "logcat",
                "-d",
                "-v",
                "time",
                "-t",
                maxLines.toString(),
                "--pid=$pid"
            ).redirectErrorStream(true).start()
        } catch (_: Throwable) {
            return emptyList()
        }

        val captured = ByteArrayOutputStream(minOf(maxBytes, 16 * 1024))
        var readBytes = 0
        val reader = Thread({
            try {
                process.inputStream.use { input ->
                    val buf = ByteArray(4096)
                    while (readBytes < maxBytes) {
                        val toRead = minOf(buf.size, maxBytes - readBytes)
                        val n = input.read(buf, 0, toRead)
                        if (n <= 0) break
                        synchronized(captured) {
                            captured.write(buf, 0, n)
                        }
                        readBytes += n
                    }
                }
            } catch (_: Throwable) {
                // Process destroyed on timeout or stream closed; return partial capture.
            }
        }, "mobiinfer-logcat-reader").apply { isDaemon = true }

        try {
            reader.start()
            reader.join(timeoutMs)
            if (reader.isAlive) {
                destroyProcessSafe(process)
                reader.interrupt()
                reader.join(200L)
            } else {
                waitProcessBriefly(process)
            }
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            destroyProcessSafe(process)
            return emptyList()
        } catch (_: Throwable) {
            destroyProcessSafe(process)
            return emptyList()
        } finally {
            destroyProcessSafe(process)
        }

        val rawText = try {
            synchronized(captured) {
                captured.toString(Charsets.UTF_8.name())
            }
        } catch (_: Throwable) {
            return emptyList()
        }
        if (rawText.isBlank()) return emptyList()
        return filterAndRedactLogcatLines(rawText.lineSequence(), maxLines)
    }

    internal fun filterAndRedactLogcatLines(lines: Sequence<String>, maxLines: Int): List<String> {
        // Stop before filtering or taking the tail could discard the marker alone.
        val all = lines
            .takeWhile { !legacyParserError.containsMatchIn(it) }
            .map { it.trimEnd('\r') }
            .filter { it.isNotBlank() && !it.startsWith("--------- beginning of") }
            .toList()
        if (all.isEmpty()) return emptyList()
        val filtered = all.filterNot { line ->
            NOISY_LOGCAT_MARKERS.any { marker -> line.contains(marker) }
        }
        val selected = if (filtered.isNotEmpty()) filtered else all
        return selected.takeLast(maxLines).map { redactSensitive(it) }
    }

    private fun currentPid(): Int =
        try {
            android.os.Process.myPid()
        } catch (_: Throwable) {
            0
        }

    private fun waitProcessBriefly(process: Process) {
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                process.waitFor(200L, TimeUnit.MILLISECONDS)
            } else {
                // On API 24-25, reader already reached EOF; avoid blocking indefinitely.
                try {
                    process.exitValue()
                } catch (_: IllegalThreadStateException) {
                    process.destroy()
                }
            }
        } catch (_: Throwable) {
            // Ignore; finally block calls destroyProcessSafe.
        }
    }

    private fun destroyProcessSafe(process: Process) {
        try {
            process.outputStream.close()
        } catch (_: Throwable) {
            // Ignore cleanup errors.
        }
        try {
            process.destroy()
        } catch (_: Throwable) {
            // Ignore cleanup errors.
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            try {
                if (process.isAlive) {
                    process.destroyForcibly()
                }
            } catch (_: Throwable) {
                // Ignore cleanup errors.
            }
        }
    }
}
