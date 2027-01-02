package com.mobiinfer.demo

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.os.SystemClock
import android.view.View
import android.view.accessibility.AccessibilityNodeInfo
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import androidx.test.espresso.Espresso.onView
import androidx.test.espresso.UiController
import androidx.test.espresso.ViewAction
import androidx.test.espresso.assertion.ViewAssertions.matches
import androidx.test.espresso.matcher.RootMatchers.isDialog
import androidx.test.espresso.matcher.ViewMatchers.isDisplayed
import androidx.test.espresso.matcher.ViewMatchers.withId
import androidx.test.espresso.matcher.ViewMatchers.withText
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.filters.SdkSuppress
import androidx.test.platform.app.InstrumentationRegistry
import com.mobiinfer.demo.tools.AgentToolsCoordinator
import com.mobiinfer.demo.tools.AgentToolsEngine
import com.mobiinfer.demo.tools.AgentToolsPrefsStore
import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.ConsentDecision
import com.mobiinfer.demo.tools.LinuxShellTool
import com.mobiinfer.demo.tools.ToolConsentPrompter
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.async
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
    private val ui = HomeAccessibility()

    private var wasEnabled = false
    private var agentWasEnabled = false

    @Before
    fun prepareOfflineFixture() = runBlocking {
        wasEnabled = LinuxShellRuntime.enabled(context)
        agentWasEnabled = LinuxShellTool.active(context) != null
        LinuxShellRuntime.setAgentEnabled(context, false)
        val assets = InstrumentationRegistry.getInstrumentation().context.assets
        assets.open("test-alpine.bin").use { LinuxShellRuntime.prepare(context, fixture = it) }
        LinuxShellRuntime.setEnabled(context, true)
    }

    @After
    fun restoreSwitch() {
        LinuxShellRuntime.setAgentEnabled(context, agentWasEnabled)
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
            assertFalse(ui.node("shell_action") { !it.isEnabled }.isEnabled)
            assertFalse(ui.node("shell_input") { !it.isEnabled }.isEnabled)
            ui.click("shell_enable")
            awaitNodeChecked("shell_enable", checked = true)
            scenario.awaitStatus(R.string.linux_shell_ready)
            awaitCondition("terminal enabled") { LinuxShellRuntime.enabled(context) }
            ui.click("shell_enable")
            awaitNodeChecked("shell_enable", checked = false)
            scenario.awaitStatus(R.string.linux_shell_disabled)
            awaitCondition("terminal disabled") { !LinuxShellRuntime.enabled(context) }
            assertTrue(LinuxShellRuntime.installed(context))
        }
    }

    @Test
    fun stopButtonAndLeavingTheScreenCancelRunningJobs() = runBlocking<Unit> {
        val marker = ".mobi-leave-" + UUID.randomUUID()
        try {
            withShellScreen { scenario ->
                scenario.awaitStatus(R.string.linux_shell_ready)
                setInput("sleep 20")
                ui.click("shell_action")
                pressDialogButton(android.R.id.button1)
                scenario.awaitStatus(R.string.linux_shell_running)
                ui.click("shell_action")
                scenario.awaitStatus(R.string.linux_shell_stopped)
                setInput(writer(marker))
                ui.click("shell_action")
                // Finish the actual terminal while its child is running.
                awaitOutput { "started" in it }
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
            assertEquals("", nodeText("shell_input"))
            assertEquals("", nodeText("shell_output"))
            awaitNodeEnabled("shell_action", enabled = false)
            setInput(command)
            ui.click("shell_action")
            pressDialogButton(android.R.id.button2)
            assertEquals("", nodeText("shell_output"))
            ui.click("shell_action")
            pressDialogButton(android.R.id.button1)
            scenario.awaitStatus(R.string.linux_shell_exit, 0)
            scenario.recreate()
            scenario.awaitStatus(R.string.linux_shell_exit, 0)
            awaitNodeText("shell_input", command)
            awaitOutput { it.contains("manual") }
            ui.click("shell_clear")
            scenario.awaitStatus(R.string.linux_shell_ready)
            awaitNodeText("shell_output", "")
        }
    }

    @Test
    fun agentSwitchesRequireExplicitApprovalAndRevokeTogether() {
        withShellScreen { scenario ->
            scenario.awaitStatus(R.string.linux_shell_ready)
            fun click(id: String) = ui.click(id)
            awaitNodeChecked("shell_agent", checked = false)
            awaitNodeEnabled("shell_automatic", enabled = false)
            click("shell_agent")
            awaitNodeChecked("shell_agent", checked = true)
            awaitCondition("agent access granted") { LinuxShellTool.active(context)?.automatic == false }
            click("shell_automatic")
            pressDialogButton(android.R.id.button2)
            awaitNodeChecked("shell_automatic", checked = false)
            assertEquals(false, LinuxShellTool.active(context)?.automatic)
            click("shell_automatic")
            pressDialogButton(android.R.id.button1)
            awaitNodeChecked("shell_automatic", checked = true)
            awaitCondition("automatic access granted") {
                LinuxShellTool.active(context)?.automatic == true
            }
            // Toggling the switch revokes automatic approval just like a thumb drag.
            click("shell_automatic")
            awaitNodeChecked("shell_automatic", checked = false)
            awaitCondition("automatic access revoked") {
                LinuxShellTool.active(context)?.automatic == false
            }
            click("shell_agent")
            awaitNodeChecked("shell_agent", checked = false)
            awaitCondition("agent access revoked") { LinuxShellTool.active(context) == null }
            click("shell_agent")
            awaitNodeChecked("shell_agent", checked = true)
            awaitNodeEnabled("shell_automatic", enabled = true)
            click("shell_automatic")
            pressDialogButton(android.R.id.button1)
            awaitNodeChecked("shell_automatic", checked = true)
            awaitCondition("automatic access granted again") {
                LinuxShellTool.active(context)?.automatic == true
            }
            click("shell_enable")
            awaitNodeChecked("shell_enable", checked = false)
            scenario.awaitStatus(R.string.linux_shell_disabled)
            assertNull(LinuxShellTool.active(context))
            awaitNodeEnabled("shell_agent", enabled = false)
            click("shell_enable")
            awaitNodeChecked("shell_enable", checked = true)
            scenario.awaitStatus(R.string.linux_shell_ready)
            assertNull(LinuxShellTool.active(context))
        }
    }

    @Test
    fun chatAgentUsesRealDialogAndSharesManualWorkspace() {
        LinuxShellRuntime.setAgentEnabled(context, true)
        withShellScreen { scenario ->
            scenario.awaitStatus(R.string.linux_shell_ready)
            lateinit var chat: AgentToolsCoordinator
            scenario.onActivity { chat = AgentToolsCoordinator(it) { null } }
            val file = ".mobi-agent-" + UUID.randomUUID()
            val script = "printf approved > $file && cat $file"
            fun turn(command: String, button: Int? = null): String {
                lateinit var task: Deferred<AgentToolsEngine.LoopOutcome>
                var followUp = ""
                scenario.onActivity { activity ->
                    task = activity.lifecycleScope.async(start = CoroutineStart.UNDISPATCHED) {
                        chat.runToolLoop(
                            rawUserMessage = "Test the Linux terminal",
                            initialModelOutput = """<tool_call>{"name":"linux_shell","arguments":{"command":"$command"}}</tool_call>""",
                            onStatusUpdate = {},
                            onTraceUpdated = { _, _ -> },
                        ) { followUp = it; "done" }
                    }
                }
                if (button != null) {
                    val message = context.getString(R.string.linux_shell_agent_confirm, command)
                    onView(withText(message)).inRoot(isDialog()).check(matches(isDisplayed()))
                    pressDialogButton(button)
                }
                runBlocking { withTimeout(10_000) { assertTrue(task.await() is AgentToolsEngine.LoopOutcome.Completed) } }
                return followUp
            }
            try {
                assertTrue(turn(script, android.R.id.button2).contains("Tool call denied"))
                assertEquals(0, runBlocking { runCommand("test ! -e $file") }.exitCode)
                assertTrue(turn(script, android.R.id.button1).contains("approved</untrusted_data>"))
                assertEquals("approved", runBlocking { runCommand("cat $file") }.output.text)
                LinuxShellRuntime.setAutomatic(context, true)
                val result = turn("cat $file && printf automatic")
                assertTrue(result.contains("exit_code=0") && result.contains("approvedautomatic</untrusted_data>"))
            } finally {
                scenario.onActivity { chat.onDestroy() }
                runBlocking { runCommand("rm -f $file") }
            }
        }
    }

    @Test
    fun revocationStopsLiveAgentAndInvalidatesStaleApprovals() = runBlocking<Unit> {
        LinuxShellRuntime.setAgentEnabled(context, true)
        val engine = AgentToolsEngine(
            prefsProvider = { AgentToolsPrefsStore.prefs(context) },
            linuxShellProvider = { LinuxShellTool.active(context) },
        )
        val marker = ".mobi-agent-" + UUID.randomUUID()
        val path = context.noBackupFilesDir.resolve("linux-shell/work/$marker")
        val script = "printf ready > $marker && sleep 2 && printf late >> $marker"
        val call = """<tool_call>{"name":"linux_shell","arguments":{"command":"$script"}}</tool_call>"""
        try {
            val stale = engine.runToolLoop("test", call, ToolConsentPrompter { _, _ ->
                LinuxShellRuntime.setAgentEnabled(context, false)
                LinuxShellRuntime.setAgentEnabled(context, true)
                ConsentDecision.ALLOW_ONCE
            }) { "done" } as AgentToolsEngine.LoopOutcome.Completed
            assertEquals(AgentToolsProtocol.TraceStatus.ERROR, stale.traces.single().status)
            assertFalse(path.exists())
            LinuxShellRuntime.setAutomatic(context, true)
            val running = launch {
                engine.runToolLoop("test", call, ToolConsentPrompter { _, _ -> ConsentDecision.DENY }) { "done" }
            }
            withTimeout(5_000) { while (!path.exists() || path.length() == 0L) delay(20) }
            assertNull(LinuxShellRuntime.execute(context, "pwd"))
            LinuxShellRuntime.setAutomatic(context, false)
            withTimeout(1_500) { running.join() }
            assertTrue(running.isCancelled)
            delay(2_100)
            assertEquals("ready", path.readText())
        } finally {
            path.delete()
        }
    }

    private fun nodeText(id: String): String = ui.find(id)?.text?.toString().orEmpty()

    private fun awaitNodeText(id: String, expected: String, timeoutMs: Long = 5_000) {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        var actual = ""
        do {
            actual = nodeText(id)
            if (actual == expected) return
            SystemClock.sleep(50)
        } while (SystemClock.elapsedRealtime() < deadline)
        assertEquals(expected, actual)
    }

    private fun awaitNodeEnabled(id: String, enabled: Boolean, timeoutMs: Long = 5_000) {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        var actual = !enabled
        do {
            ui.find(id)?.let { actual = it.isEnabled }
            if (actual == enabled) return
            SystemClock.sleep(50)
        } while (SystemClock.elapsedRealtime() < deadline)
        assertEquals(enabled, actual)
    }

    @Suppress("DEPRECATION")
    private fun awaitNodeChecked(id: String, checked: Boolean, timeoutMs: Long = 5_000) {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        var actual = !checked
        do {
            ui.find(id)?.let { actual = it.isChecked }
            if (actual == checked) return
            SystemClock.sleep(50)
        } while (SystemClock.elapsedRealtime() < deadline)
        assertEquals(checked, actual)
    }

    private fun awaitOutput(timeoutMs: Long = 5_000, predicate: (String) -> Boolean) {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        var text = ""
        do {
            text = nodeText("shell_output")
            if (predicate(text)) return
            SystemClock.sleep(40)
        } while (SystemClock.elapsedRealtime() < deadline)
        assertTrue("Unexpected shell output: $text", predicate(text))
    }

    private fun awaitCondition(
        description: String,
        timeoutMs: Long = 5_000,
        condition: () -> Boolean,
    ) {
        val deadline = SystemClock.elapsedRealtime() + timeoutMs
        while (!condition()) {
            if (SystemClock.elapsedRealtime() >= deadline) {
                throw AssertionError("Timed out waiting for $description")
            }
            SystemClock.sleep(40)
        }
    }

    private fun setInput(text: String) {
        val input = ui.node("shell_input") { it.isEnabled && it.isEditable }
        val arguments = Bundle().apply {
            putString(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text)
        }
        assertTrue("Shell input did not accept text", input.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, arguments))
        awaitNodeText("shell_input", text)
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
        val expected = context.getString(id, *args)
        val deadline = SystemClock.elapsedRealtime() + 15_000
        var actual = ""
        do {
            actual = nodeText("shell_status")
            if (actual == expected) return
            SystemClock.sleep(50)
        } while (SystemClock.elapsedRealtime() < deadline)
        assertEquals(expected, actual)
    }
}
