package com.mobiinfer.demo

import android.app.Application
import android.os.Bundle
import androidx.activity.viewModels
import androidx.annotation.RequiresApi
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import androidx.core.view.updatePadding
import androidx.core.widget.doAfterTextChanged
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.lifecycle.viewModelScope
import com.google.android.material.color.MaterialColors
import com.mobiinfer.demo.databinding.ActivityLinuxShellBinding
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
    private lateinit var binding: ActivityLinuxShellBinding
    private var warning: AlertDialog? = null
    private var syncingSwitches = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.setBackgroundDrawableResource(R.color.settings_canvas)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        binding = ActivityLinuxShellBinding.inflate(layoutInflater)
        binding.root.maxWidthDp = 800
        setContentView(binding.root)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(android.R.id.content)) { view, insets ->
            val safe = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout() or
                    WindowInsetsCompat.Type.ime(),
            )
            view.updatePadding(left = safe.left, top = safe.top, right = safe.right, bottom = safe.bottom)
            insets
        }
        // A landscape IME or a short split window can leave less than 250 dp of usable height.
        binding.root.addOnLayoutChangeListener { _, _, top, _, bottom, _, _, _, _ ->
            val heightDp = (bottom - top) / resources.displayMetrics.density
            binding.toolbar.isVisible = heightDp >= 260
            val ime = ViewCompat.getRootWindowInsets(binding.root)?.isVisible(WindowInsetsCompat.Type.ime()) == true
            binding.shellAgentControls.isVisible = !ime || heightDp >= 480
            val lines = when {
                heightDp < 260 -> 1
                heightDp < 360 -> 2
                else -> 4
            }
            // TextView requests another layout even when the line count does not change.
            if (binding.shellInput.maxLines != lines) binding.shellInput.maxLines = lines
        }

        binding.toolbar.setNavigationOnClickListener { finish() }
        binding.shellClear.setOnClickListener { shell.clear() }
        binding.shellInput.setText(shell.draft)
        binding.shellInput.setSelection(shell.draft.length)
        binding.shellInput.doAfterTextChanged {
            shell.draft = it?.toString().orEmpty()
            binding.shellInputLayout.error = null
            updateAction(shell.state.value.phase)
        }
        // A thumb drag can toggle a MaterialSwitch without dispatching a click.
        binding.shellEnable.setOnCheckedChangeListener { _, enabled ->
            if (syncingSwitches) return@setOnCheckedChangeListener
            if (enabled) shell.enable() else shell.disable()
        }
        binding.shellAgent.setOnCheckedChangeListener { _, enabled ->
            if (syncingSwitches) return@setOnCheckedChangeListener
            LinuxShellRuntime.setAgentEnabled(this, enabled)
            renderSwitches()
        }
        binding.shellAutomatic.setOnCheckedChangeListener { _, enabled ->
            if (syncingSwitches) return@setOnCheckedChangeListener
            if (!enabled) LinuxShellRuntime.setAutomatic(this, false)
            renderSwitches()
            if (enabled) requestAutomatic()
        }
        binding.shellAction.setOnClickListener {
            when (shell.state.value.phase) {
                ShellPhase.RUNNING -> shell.stop()
                ShellPhase.UNAVAILABLE -> shell.enable()
                ShellPhase.READY, ShellPhase.FINISHED, ShellPhase.FAILED,
                ShellPhase.STOPPED, ShellPhase.TIMED_OUT -> requestRun()
                else -> Unit
            }
        }
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                shell.state.collect(::render)
            }
        }
    }

    private fun renderSwitches(state: ShellState = shell.state.value) = with(binding) {
        val ready = state.enabled && state.phase != ShellPhase.PREPARING
        val tool = if (ready) LinuxShellRuntime.agentTool(this@LinuxShellActivity) else null
        shellEnable.isEnabled = state.phase != ShellPhase.CHECKING && state.phase != ShellPhase.DISABLING
        shellAgent.isEnabled = ready
        shellAutomatic.isEnabled = tool != null
        syncingSwitches = true
        try {
            shellEnable.isChecked = state.enabled
            shellAgent.isChecked = tool != null
            shellAutomatic.isChecked = tool?.automatic == true
        } finally {
            syncingSwitches = false
        }
        shellAgentHint.setText(when {
            tool == null -> R.string.linux_shell_agent_off
            tool.automatic -> R.string.linux_shell_automatic_on
            else -> R.string.linux_shell_agent_on
        })
        shellAgentHint.setTextColor(
            if (tool?.automatic == true) MaterialColors.getColor(shellAgentHint, com.google.android.material.R.attr.colorError)
            else getColor(R.color.settings_text_secondary),
        )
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
                    renderSwitches()
                }
            }.show()
        warning?.getButton(AlertDialog.BUTTON_POSITIVE)?.filterTouchesWhenObscured = true
    }

    private fun requestRun() {
        if (warning?.isShowing == true) return
        val command = shell.draft
        if (!LinuxShellCommand.isValid(command)) {
            binding.shellInputLayout.error = getString(R.string.linux_shell_invalid)
            return
        }
        WindowCompat.getInsetsController(window, binding.root).hide(WindowInsetsCompat.Type.ime())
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

    private fun updateAction(phase: ShellPhase) = with(binding) {
        shellAction.setText(when (phase) {
            ShellPhase.RUNNING, ShellPhase.STOPPING -> R.string.linux_shell_stop
            ShellPhase.UNAVAILABLE -> R.string.linux_shell_retry
            else -> R.string.linux_shell_run
        })
        shellAction.isEnabled = when (phase) {
            ShellPhase.CHECKING, ShellPhase.DISABLED, ShellPhase.DISABLING,
            ShellPhase.PREPARING, ShellPhase.STOPPING -> false
            ShellPhase.RUNNING, ShellPhase.UNAVAILABLE -> true
            else -> !shellInput.text.isNullOrBlank()
        }
    }

    private fun render(state: ShellState) = with(binding) {
        updateAction(state.phase)
        renderSwitches(state)
        shellInput.isEnabled = state.enabled && !state.busy
        shellClear.isVisible = state.enabled && state.phase != ShellPhase.PREPARING
        shellClear.isEnabled = !state.busy && state.phase != ShellPhase.READY
        shellProgress.isVisible = state.busy
        shellStatus.text = when (state.phase) {
            ShellPhase.CHECKING -> getString(R.string.linux_shell_checking)
            ShellPhase.DISABLED -> getString(R.string.linux_shell_disabled)
            ShellPhase.DISABLING -> getString(R.string.linux_shell_stopping)
            ShellPhase.PREPARING -> when (state.percent) {
                null -> getString(R.string.linux_shell_preparing)
                100 -> getString(R.string.linux_shell_installing)
                else -> getString(R.string.linux_shell_downloading, state.percent)
            }
            ShellPhase.UNAVAILABLE -> getString(R.string.linux_shell_unavailable)
            ShellPhase.READY -> getString(R.string.linux_shell_ready)
            ShellPhase.RUNNING -> getString(R.string.linux_shell_running)
            ShellPhase.STOPPING -> getString(R.string.linux_shell_stopping)
            ShellPhase.STOPPED -> getString(R.string.linux_shell_stopped)
            ShellPhase.TIMED_OUT -> getString(R.string.linux_shell_timed_out, LinuxShellCommand.TIMEOUT_SECONDS)
            ShellPhase.FINISHED -> getString(R.string.linux_shell_exit, state.exitCode)
            ShellPhase.FAILED -> getString(R.string.linux_shell_failed)
        }
        shellTruncated.isVisible = state.output.truncated
        shellOutput.hint = when (state.phase) {
            ShellPhase.READY -> getString(R.string.linux_shell_hint)
            ShellPhase.DISABLED -> getString(
                if (state.installed) R.string.linux_shell_cached else R.string.linux_shell_download_hint,
            )
            ShellPhase.PREPARING -> getString(R.string.linux_shell_cancel_hint)
            ShellPhase.UNAVAILABLE -> getString(R.string.linux_shell_retry_hint)
            else -> null
        }
        if (shellOutput.text.toString() != state.output.text) {
            val follow = !shellScroll.canScrollVertically(1)
            shellOutput.text = state.output.text
            if (follow) shellScroll.post { shellScroll.scrollTo(0, shellOutput.height) }
        }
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
