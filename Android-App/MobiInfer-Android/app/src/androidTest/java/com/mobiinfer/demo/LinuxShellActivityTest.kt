package com.mobiinfer.demo

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.os.SystemClock
import android.view.View
import android.widget.EditText
import android.widget.TextView
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import androidx.test.espresso.Espresso.onView
import androidx.test.espresso.UiController
import androidx.test.espresso.ViewAction
import androidx.test.espresso.matcher.RootMatchers.isDialog
import androidx.test.espresso.matcher.ViewMatchers.isDisplayed
import androidx.test.espresso.matcher.ViewMatchers.withId
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.filters.SdkSuppress
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import java.util.UUID

@RunWith(AndroidJUnit4::class)
@SdkSuppress(minSdkVersion = 26)
class LinuxShellActivityTest {
    private val context get() = ApplicationProvider.getApplicationContext<Context>()

    private var wasEnabled = false

    @Before
    fun prepareOfflineFixture() = runBlocking {
        wasEnabled = LinuxShellRuntime.enabled(context)
        val assets = InstrumentationRegistry.getInstrumentation().context.assets
        assets.open("test-alpine.bin").use { LinuxShellRuntime.prepare(context, fixture = it) }
        LinuxShellRuntime.setEnabled(context, true)
    }

    @After
    fun restoreSwitch() {
        LinuxShellRuntime.setEnabled(context, wasEnabled)
    }

    private suspend fun runCommand(
        command: String,
        timeoutMs: Long = 10_000,
        onOutput: (LinuxShellCommand.Output) -> Unit = {},
    ) = LinuxShellCommand.run(command, { LinuxShellRuntime.start(context, it) }, timeoutMs, onOutput)

    @Test
    fun realAlpinePipelinesAndWorkspacePersistAcrossInvocations() = runBlocking {
        val file = ".mobi-test-" + UUID.randomUUID()
        try {
            val first = runCommand(
                "test -f /etc/alpine-release && test \"\$(pwd)\" = /workspace && " +
                    "test \"\$HOME\" = /workspace && printf 'one\\ntwo\\n' | /bin/busybox grep two > $file",
            )
            assertEquals(first.output.text, 0, first.exitCode)
            val next = runCommand("cat $file && exit 7")
            assertEquals(next.output.text, 7, next.exitCode)
            assertTrue(next.output.text.lines().contains("two"))
        } finally {
            runCommand("rm -f $file")
        }
    }

    @Test
    fun oversizedOutputDoesNotBlockGuestExit() = runBlocking {
        val result = runCommand("/bin/busybox head -c 262144 /dev/zero && exit 5")
        assertEquals(5, result.exitCode)
        assertTrue(result.output.truncated)
        assertEquals(LinuxShellCommand.MAX_OUTPUT_BYTES, result.output.text.length)
    }

    // Write a unique marker twice from a child, not the parent shell. The first write
    // proves the child really ran. The second must never happen after termination.
    private fun writer(marker: String) =
        "(printf ready > $marker && printf started && sleep 4 && printf late > $marker) & wait"

    @Test
    fun cancellationAndTimeoutStopGuestChildrenBeforeTheyCanWriteAgain() = runBlocking {
        val stem = ".mobi-cleanup-" + UUID.randomUUID()
        try {
            val ready = CompletableDeferred<Unit>()
            val manual = launch {
                runCommand(writer("$stem-stop")) {
                    if ("started" in it.text) ready.complete(Unit)
                }
            }
            withTimeout(5_000) { ready.await() }
            manual.cancelAndJoin()
            val timed = runCommand(writer("$stem-timeout"), timeoutMs = 2_000)
            assertNull(timed.exitCode)
            assertTrue("started" in timed.output.text)
            delay(4_200)
            val verify = runCommand("cat $stem-stop $stem-timeout")
            assertEquals(0, verify.exitCode)
            assertEquals("readyready", verify.output.text)
        } finally {
            runCommand("rm -f $stem-stop $stem-timeout")
        }
    }

    @Test
    fun turningTheTerminalOffKeepsTheInstalledImageAndRequiresAnExplicitRestart() {
        LinuxShellRuntime.setEnabled(context, false)
        withShellScreen { scenario ->
            scenario.awaitStatus(R.string.linux_shell_disabled)
            scenario.onActivity {
                assertFalse(it.findViewById<View>(R.id.shell_action).isEnabled)
                assertFalse(it.findViewById<EditText>(R.id.shell_input).isEnabled)
                it.findViewById<View>(R.id.shell_enable).performClick()
            }
            scenario.awaitStatus(R.string.linux_shell_ready)
            assertTrue(LinuxShellRuntime.enabled(context))
            scenario.onActivity { it.findViewById<View>(R.id.shell_enable).performClick() }
            scenario.awaitStatus(R.string.linux_shell_disabled)
            assertFalse(LinuxShellRuntime.enabled(context))
            assertTrue(LinuxShellRuntime.installed(context))
        }
    }

    @Test
    fun stopButtonAndLeavingTheScreenCancelRunningJobs() = runBlocking<Unit> {
        val marker = ".mobi-leave-" + UUID.randomUUID()
        try {
            withShellScreen { scenario ->
                scenario.awaitStatus(R.string.linux_shell_ready)
                scenario.onActivity {
                    it.findViewById<EditText>(R.id.shell_input).setText("sleep 20")
                    it.findViewById<View>(R.id.shell_action).performClick()
                }
                pressDialogButton(android.R.id.button1)
                scenario.awaitStatus(R.string.linux_shell_running)
                scenario.onActivity { it.findViewById<View>(R.id.shell_action).performClick() }
                scenario.awaitStatus(R.string.linux_shell_stopped)
                scenario.onActivity {
                    it.findViewById<EditText>(R.id.shell_input).setText(writer(marker))
                    it.findViewById<View>(R.id.shell_action).performClick()
                }
                // Finish the actual terminal while its child is running.
                val deadline = SystemClock.elapsedRealtime() + 5_000
                var started = false
                do {
                    scenario.onActivity {
                        started = "started" in it.findViewById<TextView>(R.id.shell_output).text
                    }
                    if (!started) SystemClock.sleep(40)
                } while (!started && SystemClock.elapsedRealtime() < deadline)
                assertTrue(started)
            }
            delay(4_200)
            val verify = runCommand("cat $marker")
            assertEquals(0, verify.exitCode)
            assertEquals("ready", verify.output.text)
        } finally {
            runCommand("rm -f $marker")
        }
    }

    @Test
    fun privateScreenIgnoresIntentAndRequiresManualApproval() {
        val component = ComponentName(context, LinuxShellActivity::class.java)
        assertFalse(context.packageManager.getActivityInfo(component, 0).exported)
        val intent = Intent().setComponent(component).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            .putExtra("command", "printf unexpected")
            .putExtra(Intent.EXTRA_TEXT, "printf unexpected")
        withShellScreen(intent) { scenario ->
            scenario.awaitStatus(R.string.linux_shell_ready)
            val command = "printf manual"
            scenario.onActivity {
                assertEquals("", it.findViewById<EditText>(R.id.shell_input).text.toString())
                assertEquals("", it.findViewById<TextView>(R.id.shell_output).text.toString())
                val action = it.findViewById<View>(R.id.shell_action)
                assertFalse(action.isEnabled)
                it.findViewById<EditText>(R.id.shell_input).setText(command)
                action.performClick()
            }
            pressDialogButton(android.R.id.button2)
            scenario.onActivity {
                assertEquals("", it.findViewById<TextView>(R.id.shell_output).text.toString())
                it.findViewById<View>(R.id.shell_action).performClick()
            }
            pressDialogButton(android.R.id.button1)
            scenario.awaitStatus(R.string.linux_shell_exit, 0)
            scenario.recreate()
            scenario.awaitStatus(R.string.linux_shell_exit, 0)
            scenario.onActivity {
                assertEquals(command, it.findViewById<EditText>(R.id.shell_input).text.toString())
                assertTrue(it.findViewById<TextView>(R.id.shell_output).text.contains("manual"))
                it.findViewById<View>(R.id.shell_clear).performClick()
            }
            scenario.awaitStatus(R.string.linux_shell_ready)
            scenario.onActivity {
                assertEquals("", it.findViewById<TextView>(R.id.shell_output).text.toString())
            }
        }
    }

    private fun pressDialogButton(id: Int) {
        onView(withId(id)).inRoot(isDialog()).perform(object : ViewAction {
            override fun getConstraints() = isDisplayed()
            override fun getDescription() = "Press the visible dialog button"
            override fun perform(controller: UiController, view: View) {
                assertTrue(view.isEnabled && view.performClick())
                controller.loopMainThreadUntilIdle()
            }
        })
    }

    private fun withShellScreen(
        intent: Intent = Intent(context, LinuxShellActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
        block: (ActivityScenario<LinuxShellActivity>) -> Unit,
    ) {
        ActivityScenario.launch<LinuxShellActivity>(intent).use { scenario ->
            try {
                block(scenario)
            } finally {
                // Close the target from its own window before the test harness returns to the launcher.
                if (scenario.state == Lifecycle.State.RESUMED) {
                    scenario.onActivity { it.finish() }
                    val deadline = SystemClock.elapsedRealtime() + 3_000
                    while (scenario.state != Lifecycle.State.DESTROYED && SystemClock.elapsedRealtime() < deadline) {
                        SystemClock.sleep(30)
                    }
                }
            }
        }
    }

    private fun ActivityScenario<LinuxShellActivity>.awaitStatus(id: Int, vararg args: Any) {
        val deadline = SystemClock.elapsedRealtime() + 15_000
        var actual = ""
        var expected = ""
        do {
            onActivity {
                actual = it.findViewById<TextView>(R.id.shell_status).text.toString()
                expected = it.getString(id, *args)
            }
            if (actual == expected) return
            SystemClock.sleep(50)
        } while (SystemClock.elapsedRealtime() < deadline)
        assertEquals(expected, actual)
    }
}
