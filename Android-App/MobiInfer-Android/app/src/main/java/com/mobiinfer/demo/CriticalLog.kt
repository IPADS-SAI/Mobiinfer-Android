package com.mobiinfer.demo

import android.content.Context
import android.util.Log
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit

/**
 * Last-resort diagnostic trail for the text-to-image pipeline.
 *
 * logcat is useless there: the Qualcomm DSP driver prints hundreds of lines a
 * second while a model runs, so whatever we log is rotated away before the
 * failure can be read back. [DebugLogBridge] has the same problem only in
 * release builds; it needs the debug source set, and this file must work in
 * every build type. Each line is therefore appended asynchronously to a small
 * file in the app directory that survives a process death.
 *
 * Never performs synchronous disk I/O or cross-thread lock waits on the caller
 * thread (frequently the Android Main thread).
 */
object CriticalLog {

    private const val TAG = "CriticalLog"
    private const val FILE_NAME = "pipeline.log"
    internal const val MAX_BYTES = 256 * 1024L
    internal const val KEEP_LINES = 2000
    private const val MAX_QUEUED_WRITES = 512

    // SimpleDateFormat is not thread-safe; keep one formatter per thread.
    private val timestampFormat: ThreadLocal<SimpleDateFormat> =
        ThreadLocal.withInitial { SimpleDateFormat("MM-dd HH:mm:ss.SSS", Locale.US) }

    // Single-thread daemon writer with a bounded queue and non-blocking drop
    // policy: disk writes stay serialized in order without ever blocking the
    // main thread or risking unbounded memory growth under log floods.
    private val writer = ThreadPoolExecutor(
        1,
        1,
        0L,
        TimeUnit.MILLISECONDS,
        ArrayBlockingQueue(MAX_QUEUED_WRITES),
        { r -> Thread(r, "critical-log-writer").apply { isDaemon = true } },
        ThreadPoolExecutor.DiscardPolicy()
    )

    @Volatile
    private var context: Context? = null

    fun install(context: Context) {
        this.context = context.applicationContext
    }

    internal fun formatTimestamp(nowMillis: Long = System.currentTimeMillis()): String =
        (timestampFormat.get() ?: SimpleDateFormat("MM-dd HH:mm:ss.SSS", Locale.US))
            .format(Date(nowMillis))

    internal fun appendLineToFile(
        file: File,
        line: String,
        maxBytes: Long = MAX_BYTES,
        keepLines: Int = KEEP_LINES
    ) {
        file.parentFile?.mkdirs()
        if (file.exists() && file.length() > maxBytes) {
            val keep = RuntimeLogBuffer.redactParserTail(file.readText()).reader().readLines().takeLast(keepLines)
            file.writeText(
                if (keep.isEmpty()) "" else keep.joinToString("\n", postfix = "\n")
            )
        }
        file.appendText(line + "\n")
    }

    fun log(component: String, message: String) {
        val stackTop = Throwable().stackTrace
            .firstOrNull { it.className != CriticalLog::class.java.name }
            ?.let { "${it.fileName}:${it.lineNumber}" } ?: "?"
        val line = "${formatTimestamp()} ${android.os.Process.myPid()} [$component] ${RuntimeLogBuffer.redactParserTail(message)} @$stackTop"
        Log.i(TAG, line)
        val ctx = context ?: return
        val file = File(ctx.filesDir, FILE_NAME)
        writer.execute {
            try {
                appendLineToFile(file, line)
            } catch (_: Exception) {
                // Diagnostics must never break the feature.
            }
        }
    }

    fun text(context: Context): String =
        File(context.filesDir, FILE_NAME).takeIf { it.exists() }?.readText().orEmpty()
}
