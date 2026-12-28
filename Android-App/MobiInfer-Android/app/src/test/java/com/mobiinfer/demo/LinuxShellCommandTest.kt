package com.mobiinfer.demo

import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

class LinuxShellCommandTest {
    @Test
    fun validatesBytesBeforeStartingAndNeverSilentlyShortensACommand() {
        val limit = LinuxShellCommand.MAX_COMMAND_BYTES
        assertTrue(LinuxShellCommand.isValid("x".repeat(limit)))
        assertTrue(LinuxShellCommand.isValid("界".repeat(limit / 3)))
        for (command in listOf(" \n", "abc\u0000def", "x".repeat(limit + 1), "界".repeat(limit / 3 + 1))) {
            val failure = runCatching {
                runBlocking { LinuxShellCommand.run(command, { error("unexpected launch") }) }
            }.exceptionOrNull()
            assertTrue(failure is IllegalArgumentException)
        }
    }

    @Test
    fun preservesTheCommandAndExitCodeAndClosesStdin() = runBlocking {
        val command = "  printf 'hello world' | wc -w\nexit 7"
        val process = TestProcess("hello\n".toByteArray(), code = 7)
        val result = LinuxShellCommand.run(command, { assertEquals(command, it); process })
        assertTrue(process.stdinClosed)
        assertEquals(7, result.exitCode)
        assertEquals(LinuxShellCommand.Output("hello\n"), result.output)
    }

    @Test
    fun drainsAnUnbrokenLinePastTheByteLimitWithoutSplittingUtf8() = runBlocking {
        val prefix = "x".repeat(LinuxShellCommand.MAX_OUTPUT_BYTES - 1)
        val process = TestProcess((prefix + "界" + "y".repeat(200_000)).toByteArray())
        val result = LinuxShellCommand.run("print", { process })
        assertEquals(LinuxShellCommand.Output(prefix, truncated = true), result.output)
        assertEquals(0, process.source.available())
    }

    @Test
    fun exactLimitIsNotTruncated() = runBlocking {
        val text = "💡".repeat(LinuxShellCommand.MAX_OUTPUT_BYTES / 4)
        val result = LinuxShellCommand.run("print", { TestProcess(text.toByteArray()) })
        assertEquals(LinuxShellCommand.Output(text), result.output)
    }

    @Test(timeout = 5_000)
    fun timeoutDestroysSilentProcessEvenWhileItsOutputPipeIsBlocked() = runBlocking {
        val process = TestProcess(running = true)
        val result = LinuxShellCommand.run("wait", { process }, timeoutMs = 100)
        assertNull(result.exitCode)
        assertFalse(process.isAlive)
    }

    @Test(timeout = 5_000)
    fun outputArrivesBeforeExitAndStopReapsTheProcess() = runBlocking {
        val process = TestProcess("started".toByteArray(), running = true)
        val firstOutput = CompletableDeferred<String>()
        val task = launch {
            LinuxShellCommand.run("wait", { process }) { firstOutput.complete(it.text) }
        }
        assertEquals("started", withTimeout(2_000) { firstOutput.await() })
        assertTrue(process.isAlive)
        task.cancelAndJoin()
        assertFalse(process.isAlive)
    }

    @Test(timeout = 5_000)
    fun cancellationDuringStartStillReapsTheReturnedProcess() = runBlocking {
        val process = TestProcess(running = true)
        val starting = CompletableDeferred<Unit>()
        val release = CountDownLatch(1)
        val task = launch {
            LinuxShellCommand.run("wait", {
                starting.complete(Unit)
                check(release.await(2, TimeUnit.SECONDS))
                process
            })
        }
        starting.await()
        task.cancel()
        release.countDown()
        task.join()
        assertFalse(process.isAlive)
    }

    @Test(timeout = 5_000)
    fun timeoutReapsProcessBeforeReturningPartialSnapshot() = runBlocking {
        val process = TestProcess("partial-output".toByteArray(), running = true)
        val result = LinuxShellCommand.run("wait", { process }, timeoutMs = 150)
        assertNull(result.exitCode)
        assertFalse(process.isAlive)
        assertEquals("partial-output", result.output.text)
    }

    @Test
    fun processSpawnerUsesSingleDedicatedLongLivedDaemonThread() {
        val threadNames = mutableListOf<String>()
        val threads = mutableListOf<Thread>()
        val daemonFlags = mutableListOf<Boolean>()
        repeat(3) {
            LinuxShellRuntime.spawnProcess {
                val t = Thread.currentThread()
                threadNames.add(t.name)
                threads.add(t)
                daemonFlags.add(t.isDaemon)
                TestProcess()
            }
        }
        assertEquals(listOf("linux-shell-spawner", "linux-shell-spawner", "linux-shell-spawner"), threadNames)
        assertEquals(1, threads.toSet().size)
        assertTrue(daemonFlags.all { it })
    }

    /** Reproduce a child that keeps its pipe open until the launcher receives termination. */
    private class TestProcess(
        bytes: ByteArray = byteArrayOf(),
        private val code: Int = 0,
        running: Boolean = false,
    ) : Process() {
        private val done = CountDownLatch(if (running) 1 else 0)
        val source = ByteArrayInputStream(bytes)
        var stdinClosed = false
        private val input = object : InputStream() {
            override fun read(): Int = source.read()
            override fun read(buffer: ByteArray, offset: Int, length: Int): Int {
                if (source.available() == 0) done.await()
                return source.read(buffer, offset, length)
            }
        }
        override fun getInputStream() = input
        override fun getErrorStream() = ByteArrayInputStream(byteArrayOf())
        override fun getOutputStream() = object : ByteArrayOutputStream() {
            override fun close() { stdinClosed = true }
        }
        override fun waitFor(): Int {
            done.await()
            return code
        }
        override fun exitValue(): Int {
            if (done.count > 0) throw IllegalThreadStateException()
            return code
        }
        override fun destroy() = done.countDown()
    }
}
