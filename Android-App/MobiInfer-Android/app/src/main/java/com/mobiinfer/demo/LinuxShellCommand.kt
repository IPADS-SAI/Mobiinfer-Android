package com.mobiinfer.demo

import androidx.annotation.RequiresApi
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.async
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.supervisorScope
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.CharBuffer
import java.nio.charset.CodingErrorAction
import java.util.concurrent.TimeUnit

/** One non-interactive invocation. The runtime owns the process tree and merges stderr into stdout. */
internal object LinuxShellCommand {
    const val MAX_COMMAND_BYTES = 16 * 1024
    const val MAX_OUTPUT_BYTES = 64 * 1024
    const val TIMEOUT_SECONDS = 60

    data class Output(val text: String = "", val truncated: Boolean = false)
    data class Result(val exitCode: Int?, val output: Output)

    fun isValid(command: String): Boolean =
        command.isNotBlank() && '\u0000' !in command &&
            command.length <= MAX_COMMAND_BYTES && command.toByteArray().size <= MAX_COMMAND_BYTES

    @RequiresApi(26)
    suspend fun run(
        command: String,
        start: (String) -> Process,
        timeoutMs: Long = TIMEOUT_SECONDS * 1000L,
        onOutput: (Output) -> Unit = {},
    ): Result = withContext(Dispatchers.IO) {
        require(isValid(command))
        supervisorScope {
            val capture = Capture()
            val process = start(command)
            try {
                process.outputStream.close()
                // Keep the blocking read in a sibling of the timed wait. Cancellation must reach
                // destroy() before waiting for a reader blocked on a silent command's pipe.
                val drain = async { capture.read(process.inputStream) }
                val code = withTimeoutOrNull(timeoutMs) {
                    // Sample independently of reads so the last bytes before a long pause
                    // always reach the screen, without posting a UI update for every write.
                    runInterruptible {
                        var shown = 0
                        while (!process.waitFor(80, TimeUnit.MILLISECONDS)) {
                            val progress = capture.progress
                            if (shown != progress) {
                                shown = progress
                                onOutput(capture.snapshot())
                            }
                        }
                    }
                    drain.await()
                    process.exitValue()
                }
                Result(code, capture.snapshot(complete = code != null))
            } finally {
                withContext(NonCancellable) {
                    if (process.isAlive) {
                        process.destroy()
                        if (!process.waitFor(1, TimeUnit.SECONDS)) {
                            process.destroyForcibly()
                            process.waitFor(1, TimeUnit.SECONDS)
                        }
                    }
                    process.inputStream.close()
                    process.errorStream.close()
                }
            }
        }
    }

    /** Retain a bounded UTF-8 prefix, even for an unbroken line. Always keep draining the pipe. */
    private class Capture {
        private val bytes = ByteArray(MAX_OUTPUT_BYTES)
        @Volatile private var size = 0
        @Volatile private var truncated = false
        val progress get() = if (truncated) bytes.size + 1 else size

        fun snapshot(complete: Boolean = false): Output {
            // A live read or the byte limit may land in the middle of a multibyte code point.
            val input = ByteBuffer.wrap(bytes, 0, size)
            val chars = CharBuffer.allocate(input.remaining())
            Charsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPLACE)
                .decode(input, chars, complete && !truncated)
            return Output(String(chars.array(), 0, chars.position()), truncated)
        }

        fun read(stream: InputStream) {
            val buffer = ByteArray(8192)
            while (true) {
                val count = stream.read(buffer)
                if (count < 0) return
                if (truncated) continue
                val keep = minOf(count, bytes.size - size)
                buffer.copyInto(bytes, size, 0, keep)
                size += keep
                truncated = keep < count
            }
        }
    }
}
