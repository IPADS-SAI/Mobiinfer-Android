package com.mobiinfer.demo

import android.app.Application
import android.content.res.Configuration
import android.graphics.Color
import android.graphics.drawable.ColorDrawable
import android.os.Build
import android.os.Bundle
import android.view.View
import androidx.activity.viewModels
import androidx.annotation.RequiresApi
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.ComposeView
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.lifecycle.viewModelScope
import com.mobiinfer.demo.ui.linuxshell.LinuxShellScreen
import com.mobiinfer.demo.ui.linuxshell.LinuxShellSwitches
import com.mobiinfer.demo.ui.theme.MobiColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** Manual input and agent permission settings. Never take commands from an Intent. */
@RequiresApi(26)
class LinuxShellActivity : AppCompatActivity() {
    private val shell: LinuxShellViewModel by viewModels()
    private var warning: AlertDialog? = null
    private var shellState by mutableStateOf(ShellState(ShellPhase.CHECKING))
    private var switches by mutableStateOf(
        LinuxShellSwitches(
            enableEnabled = false,
            enableChecked = false,
            agentEnabled = false,
            agentChecked = false,
            automaticEnabled = false,
            automaticChecked = false,
            hintRes = R.string.linux_shell_agent_off,
            automatic = false,
        ),
    )
    private var draft by mutableStateOf("")
    private var inputError by mutableStateOf<String?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        configureSystemBars()
        draft = shell.draft
        inputError = null
        switches = readSwitches(shell.state.value)
        setContentView(ComposeView(this).apply {
            filterTouchesWhenObscured = true
            importantForAutofill = View.IMPORTANT_FOR_AUTOFILL_NO_EXCLUDE_DESCENDANTS
            setContent {
                LinuxShellScreen(
                    state = shellState,
                    switches = switches,
                    draft = draft,
                    inputError = inputError,
                    onDraftChange = ::onDraftChanged,
                    onBack = ::finish,
                    onClear = { shell.clear() },
                    onEnableChange = ::onEnableChanged,
                    onAgentChange = ::onAgentChanged,
                    onAutomaticChange = ::onAutomaticChanged,
                    onAction = ::onAction,
                )
            }
        })
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                shell.state.collect(::render)
            }
        }
    }

    @Suppress("DEPRECATION")
    private fun configureSystemBars() {
        val dark = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        window.statusBarColor = Color.TRANSPARENT
        window.navigationBarColor = Color.TRANSPARENT
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            window.isNavigationBarContrastEnforced = false
        }
        val background = if (dark) MobiColors.Dark.background else MobiColors.Light.background
        window.setBackgroundDrawable(ColorDrawable(background.toArgb()))
        WindowInsetsControllerCompat(window, window.decorView).apply {
            isAppearanceLightStatusBars = !dark
            isAppearanceLightNavigationBars = !dark
        }
    }

    private fun onDraftChanged(value: String) {
        draft = value
        shell.draft = value
        inputError = null
    }

    private fun onEnableChanged(enabled: Boolean) {
        if (enabled) shell.enable() else shell.disable()
    }

    private fun onAgentChanged(enabled: Boolean) {
        LinuxShellRuntime.setAgentEnabled(this, enabled)
        refreshSwitches()
    }

    private fun onAutomaticChanged(enabled: Boolean) {
        if (!enabled) LinuxShellRuntime.setAutomatic(this, false)
        refreshSwitches()
        if (enabled) requestAutomatic()
    }

    private fun onAction() {
        when (shell.state.value.phase) {
            ShellPhase.RUNNING -> shell.stop()
            ShellPhase.UNAVAILABLE -> shell.enable()
            ShellPhase.READY, ShellPhase.FINISHED, ShellPhase.FAILED,
            ShellPhase.STOPPED, ShellPhase.TIMED_OUT -> requestRun()
            else -> Unit
        }
    }

    private fun readSwitches(state: ShellState): LinuxShellSwitches {
        val ready = state.enabled && state.phase != ShellPhase.PREPARING
        val tool = if (ready) LinuxShellRuntime.agentTool(this) else null
        return LinuxShellSwitches(
            enableEnabled = state.phase != ShellPhase.CHECKING && state.phase != ShellPhase.DISABLING,
            enableChecked = state.enabled,
            agentEnabled = ready,
            agentChecked = tool != null,
            automaticEnabled = tool != null,
            automaticChecked = tool?.automatic == true,
            hintRes = when {
                tool == null -> R.string.linux_shell_agent_off
                tool.automatic -> R.string.linux_shell_automatic_on
                else -> R.string.linux_shell_agent_on
            },
            automatic = tool?.automatic == true,
        )
    }

    private fun refreshSwitches() {
        switches = readSwitches(shell.state.value)
    }

    private fun requestAutomatic() {
        if (warning?.isShowing == true) return
        val current = LinuxShellRuntime.agentTool(this) ?: return
        warning = AlertDialog.Builder(this)
            .setTitle(R.string.linux_shell_automatic_title)
            .setMessage(R.string.linux_shell_automatic_warning)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(R.string.linux_shell_allow_all) { _, _ ->
                if (lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED) &&
                    LinuxShellRuntime.agentTool(this) === current
                ) {
                    LinuxShellRuntime.setAutomatic(this, true)
                    refreshSwitches()
                }
            }.show()
        warning?.getButton(AlertDialog.BUTTON_POSITIVE)?.filterTouchesWhenObscured = true
    }

    private fun requestRun() {
        if (warning?.isShowing == true) return
        val command = shell.draft
        if (!LinuxShellCommand.isValid(command)) {
            inputError = getString(R.string.linux_shell_invalid)
            return
        }
        WindowCompat.getInsetsController(window, window.decorView).hide(WindowInsetsCompat.Type.ime())
        if (shell.acknowledged) {
            shell.run(command)
            return
        }
        warning = AlertDialog.Builder(this)
            .setTitle(R.string.linux_shell_warning_title)
            .setMessage(R.string.linux_shell_warning)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(R.string.linux_shell_run) { _, _ ->
                if (lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) {
                    shell.acknowledged = true
                    shell.run(command)
                }
            }.show()
        warning?.getButton(AlertDialog.BUTTON_POSITIVE)?.filterTouchesWhenObscured = true
    }

    private fun render(state: ShellState) {
        shellState = state
        switches = readSwitches(state)
    }

    override fun onStop() {
        warning?.dismiss()
        warning = null
        if (!isChangingConfigurations) {
            shell.acknowledged = false
            if (shell.state.value.phase == ShellPhase.PREPARING) shell.disable() else shell.stop()
        }
        super.onStop()
    }
}

internal enum class ShellPhase {
    CHECKING, DISABLED, DISABLING, PREPARING, UNAVAILABLE, READY,
    RUNNING, STOPPING, STOPPED, TIMED_OUT, FINISHED, FAILED
}

@RequiresApi(26)
internal data class ShellState(
    val phase: ShellPhase,
    val output: LinuxShellCommand.Output = LinuxShellCommand.Output(),
    val exitCode: Int? = null,
    val installed: Boolean = false,
    val percent: Int? = null,
) {
    val enabled get() = when (phase) {
        ShellPhase.CHECKING, ShellPhase.DISABLED, ShellPhase.DISABLING, ShellPhase.UNAVAILABLE -> false
        else -> true
    }

    val busy get() = when (phase) {
        ShellPhase.CHECKING, ShellPhase.DISABLING, ShellPhase.PREPARING, ShellPhase.RUNNING, ShellPhase.STOPPING -> true
        else -> false
    }
}

/** Kept across configuration changes only. Do not persist commands, approval, or output. */
@RequiresApi(26)
internal class LinuxShellViewModel(private val app: Application) : AndroidViewModel(app) {
    val state = MutableStateFlow(ShellState(ShellPhase.CHECKING))
    var draft = ""
    var acknowledged = false
    private var task: Job? = null

    init {
        task = viewModelScope.launch {
            val cached = withContext(Dispatchers.IO) { LinuxShellRuntime.installed(app) }
            state.value = if (cached && LinuxShellRuntime.enabled(app)) ShellState(ShellPhase.READY)
            else ShellState(ShellPhase.DISABLED, installed = cached)
        }
    }

    /** Only a manual switch or retry may download an image, including after an app update. */
    fun enable() {
        if (task?.isActive == true) return
        state.value = ShellState(ShellPhase.PREPARING)
        task = viewModelScope.launch {
            val result = runCatchingNonCancellation {
                LinuxShellRuntime.prepare(app) { percent ->
                    state.update { if (it.phase == ShellPhase.PREPARING) it.copy(percent = percent) else it }
                }
            }
            LinuxShellRuntime.setEnabled(app, result.isSuccess)
            state.value = ShellState(if (result.isSuccess) ShellPhase.READY else ShellPhase.UNAVAILABLE)
        }
    }

    fun disable() {
        acknowledged = false
        LinuxShellRuntime.setEnabled(app, false)
        state.value = ShellState(ShellPhase.DISABLING)
        val previous = task
        previous?.cancel()
        task = viewModelScope.launch {
            previous?.join()
            val cached = withContext(Dispatchers.IO) { LinuxShellRuntime.installed(app) }
            state.value = ShellState(ShellPhase.DISABLED, installed = cached)
        }
    }

    fun run(command: String) {
        if (!acknowledged || !state.value.enabled || state.value.busy) return
        state.value = ShellState(ShellPhase.RUNNING)
        task = viewModelScope.launch {
            try {
                val result = LinuxShellRuntime.execute(app, command) { output ->
                    state.update { it.copy(output = output) }
                } ?: error(app.getString(R.string.linux_shell_busy))
                val phase = if (result.exitCode == null) ShellPhase.TIMED_OUT else ShellPhase.FINISHED
                state.value = ShellState(phase, result.output, result.exitCode)
            } catch (cancelled: CancellationException) {
                state.update { if (it.enabled) it.copy(phase = ShellPhase.STOPPED) else it }
                throw cancelled
            } catch (error: Exception) {
                state.value = failure(ShellPhase.FAILED, error)
            }
        }
    }

    fun stop() {
        if (state.value.phase == ShellPhase.RUNNING) {
            state.update { it.copy(phase = ShellPhase.STOPPING) }
            task?.cancel()
        }
    }

    fun clear() {
        if (state.value.enabled && !state.value.busy) {
            state.value = ShellState(ShellPhase.READY)
        }
    }

    private fun failure(phase: ShellPhase, error: Throwable) =
        ShellState(phase, LinuxShellCommand.Output(error.message?.take(512) ?: error.javaClass.simpleName))
}
