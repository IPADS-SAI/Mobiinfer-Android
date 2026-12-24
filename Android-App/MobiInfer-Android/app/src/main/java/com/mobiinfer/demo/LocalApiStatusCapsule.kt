package com.mobiinfer.demo

import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.res.ColorStateList
import android.os.Build
import android.os.PersistableBundle
import android.util.Log
import android.view.View
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Compact collapsible Local API status capsule displayed below the top bar in
 * [MainActivity] ONLY while the embedded Local API listener is active.
 *
 * Pure formatting and state-mapping helpers live in the companion object so
 * they are covered directly by JVM unit tests.
 */
internal class LocalApiStatusCapsule(
    private val activity: AppCompatActivity,
    private val container: View,
    private val triggerView: View,
    private val dotView: View,
    private val workingProgress: View,
    private val labelView: TextView,
    private val copyButton: View,
    private val stopButton: View,
    private val engineProvider: () -> LlamaEngine?,
) {
    private var currentInfo: LlamaEngine.LocalApiRunningInfo = LlamaEngine.LocalApiRunningInfo()
    private var latestSnapshot: LocalApiTelemetrySnapshot? = null
    private var activityResumed = false
    private var activeDialog: AlertDialog? = null
    private var pollJob: Job? = null
    private var stopping = false

    private val monitorSheet = LocalApiMonitorSheet(
        activity = activity,
        engineProvider = engineProvider,
        runningInfoProvider = { currentInfo },
        onCopyConfig = { showCopyConfigPicker() },
        onStopServer = { stopLocalApiKeepModel() },
        onSnapshotUpdated = { snapshot ->
            latestSnapshot = snapshot
            applyLiveSummary(buildUiState(currentInfo), snapshot)
        },
        onDismissed = { syncPolling() },
    )

    init {
        triggerView.setOnClickListener {
            if (currentInfo.shouldShowCapsule) {
                monitorSheet.show(latestSnapshot)
                // BottomSheet polls at 1000ms and feeds onSnapshotUpdated; pause duplicate capsule poll.
                if (monitorSheet.isShowing) {
                    stopPolling()
                }
            }
        }
        copyButton.setOnClickListener { showCopyConfigPicker() }
        stopButton.setOnClickListener { stopLocalApiKeepModel() }
    }

    fun setActivityResumed(resumed: Boolean) {
        activityResumed = resumed
        monitorSheet.setHostResumed(resumed)
        if (resumed) {
            if (currentInfo.shouldShowCapsule) {
                applyLiveSummary(buildUiState(currentInfo), latestSnapshot)
            }
            syncPolling()
        } else {
            stopPolling()
            stopWorkingAnimation()
        }
    }

    fun render(info: LlamaEngine.LocalApiRunningInfo) {
        currentInfo = info
        val uiState = buildUiState(info)
        if (!uiState.visible) {
            latestSnapshot = null
            stopPolling()
            stopWorkingAnimation()
            dismissDialogs()
            container.visibility = View.GONE
            stopping = false
            return
        }
        container.visibility = View.VISIBLE
        applyLiveSummary(uiState, latestSnapshot)
        stopButton.isEnabled = !stopping
        copyButton.isEnabled = !stopping
        syncPolling()
    }

    fun dismissDialogs() {
        stopPolling()
        stopWorkingAnimation()
        monitorSheet.dismiss()
        activeDialog?.dismiss()
        activeDialog = null
    }

    private fun syncPolling() {
        if (!activityResumed ||
            !currentInfo.shouldShowCapsule ||
            monitorSheet.isShowing ||
            activity.isDestroyed ||
            activity.isFinishing
        ) {
            stopPolling()
            return
        }
        if (pollJob?.isActive == true) return
        pollJob = activity.lifecycleScope.launch {
            while (isActive) {
                if (!activityResumed ||
                    !currentInfo.shouldShowCapsule ||
                    monitorSheet.isShowing ||
                    activity.isDestroyed ||
                    activity.isFinishing
                ) {
                    break
                }
                val engine = engineProvider()
                if (engine != null) {
                    val snapshot = try {
                        engine.getLocalApiTelemetry()
                    } catch (e: CancellationException) {
                        throw e
                    } catch (_: Exception) {
                        null
                    }
                    if (snapshot != null && !activity.isDestroyed && !activity.isFinishing && currentInfo.shouldShowCapsule) {
                        latestSnapshot = snapshot
                        applyLiveSummary(buildUiState(currentInfo), snapshot)
                    }
                }
                delay(CAPSULE_POLL_INTERVAL_MS)
            }
        }
    }

    private fun stopPolling() {
        pollJob?.cancel()
        pollJob = null
    }

    private fun applyLiveSummary(
        uiState: CapsuleUiState,
        snapshot: LocalApiTelemetrySnapshot?,
    ) {
        if (!uiState.visible) return
        val templates = LocalApiTelemetry.CapsuleFormatTemplates(
            idle = { ep -> activity.getString(R.string.local_api_capsule_idle, ep) },
            idleWithCount = { ep, count -> activity.getString(R.string.local_api_capsule_idle_count, ep, count) },
            serving = { active -> activity.getString(R.string.local_api_capsule_serving, active) },
            servingWithSpeed = { active, speed ->
                activity.getString(R.string.local_api_capsule_serving_speed, active, speed)
            },
            recentError = { ep, code -> activity.getString(R.string.local_api_capsule_recent_error, ep, code) },
        )
        labelView.text = LocalApiTelemetry.formatCapsuleSummary(uiState.compactEndpoint, snapshot, templates)

        val dotState = LocalApiTelemetry.resolveDotState(snapshot)
        val dotColorRes = when (dotState) {
            LocalApiTelemetry.CapsuleDotState.SERVING -> R.color.monitor_dot_serving
            LocalApiTelemetry.CapsuleDotState.ERROR -> R.color.monitor_dot_error
            LocalApiTelemetry.CapsuleDotState.IDLE -> R.color.monitor_dot_idle
        }
        ViewCompat.setBackgroundTintList(
            dotView,
            ColorStateList.valueOf(ContextCompat.getColor(activity, dotColorRes)),
        )
        if (dotState == LocalApiTelemetry.CapsuleDotState.SERVING && activityResumed) {
            dotView.visibility = View.GONE
            workingProgress.visibility = View.VISIBLE
            ViewCompat.setBackgroundTintList(
                container,
                ColorStateList.valueOf(ContextCompat.getColor(activity, R.color.primary_container)),
            )
        } else {
            stopWorkingAnimation()
        }
    }

    private fun stopWorkingAnimation() {
        workingProgress.visibility = View.GONE
        dotView.visibility = View.VISIBLE
        ViewCompat.setBackgroundTintList(container, null)
    }

    private fun showCopyConfigPicker() {
        if (activity.isDestroyed || activity.isFinishing) return
        val engine = engineProvider() ?: return
        val uiState = buildUiState(currentInfo)
        if (!uiState.visible || uiState.baseUrl.isEmpty()) return

        val presets = listOf(
            LocalApiSnippetBuilder.ClientPreset.OPENCODE to activity.getString(R.string.local_api_preset_opencode),
            LocalApiSnippetBuilder.ClientPreset.OPENAI_COMPATIBLE to activity.getString(R.string.local_api_preset_openai_compat),
            LocalApiSnippetBuilder.ClientPreset.CURL to activity.getString(R.string.local_api_preset_curl),
        )

        activeDialog?.dismiss()
        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.local_api_copy_config_title)
            .setItems(presets.map { it.second }.toTypedArray()) { d, which ->
                d.dismiss()
                val (preset, label) = presets[which]
                if (engine.hasActiveLocalApiKey()) {
                    showKeyIncludeDialog(engine, preset, label, uiState.baseUrl)
                } else {
                    copySnippet(engine, preset, label, uiState.baseUrl, includeRealApiKey = false)
                }
            }
            .setNegativeButton(R.string.cancel, null)
            .create()
        dialog.setOnDismissListener {
            if (activeDialog === dialog) activeDialog = null
        }
        activeDialog = dialog
        dialog.show()
    }

    private fun showKeyIncludeDialog(
        engine: LlamaEngine,
        preset: LocalApiSnippetBuilder.ClientPreset,
        presetLabel: String,
        baseUrl: String,
    ) {
        if (activity.isDestroyed || activity.isFinishing) return
        activeDialog?.dismiss()
        val dialog = AlertDialog.Builder(activity)
            .setTitle(R.string.local_api_copy_key_confirm_title)
            .setMessage(R.string.local_api_copy_key_confirm_message)
            .setPositiveButton(R.string.local_api_copy_with_placeholder) { _, _ ->
                copySnippet(engine, preset, presetLabel, baseUrl, includeRealApiKey = false)
            }
            .setNeutralButton(R.string.local_api_copy_with_real_key) { _, _ ->
                copySnippet(engine, preset, presetLabel, baseUrl, includeRealApiKey = true)
            }
            .setNegativeButton(R.string.cancel, null)
            .create()
        dialog.setOnDismissListener {
            if (activeDialog === dialog) activeDialog = null
        }
        activeDialog = dialog
        dialog.show()
    }

    private fun copySnippet(
        engine: LlamaEngine,
        preset: LocalApiSnippetBuilder.ClientPreset,
        presetLabel: String,
        baseUrl: String,
        includeRealApiKey: Boolean,
    ) {
        if (activity.isDestroyed || activity.isFinishing) return
        val appCtx = activity.applicationContext
        val model = LlamaEngine.resolveLoadedOrSelectedModel(appCtx)
        val modelId = LlamaEngine.loadedModelId ?: model.id
        val authEnabled = engine.hasActiveLocalApiKey()
        val apiKey = if (includeRealApiKey && authEnabled) engine.activeLocalApiKey() else null
        val spec = LocalApiSnippetBuilder.ConfigSpec(
            baseUrl = baseUrl,
            modelId = modelId,
            modelDisplayName = model.displayName,
            supportsThinking = model.supportsThinking && LlamaEngine.getEnableThinking(appCtx),
            contextLimit = LlamaEngine.getContextSize(appCtx),
            authEnabled = authEnabled,
            apiKey = apiKey,
            includeRealApiKey = includeRealApiKey,
        )
        val snippet = LocalApiSnippetBuilder.buildSnippet(preset, spec)
        val copied = copyTextToClipboard(
            label = "MobiInfer $presetLabel",
            content = snippet,
            sensitive = includeRealApiKey && authEnabled,
        )
        Toast.makeText(
            activity,
            if (copied) activity.getString(R.string.local_api_config_copied, presetLabel)
            else activity.getString(R.string.local_api_config_copy_failed),
            Toast.LENGTH_SHORT,
        ).show()
    }

    private fun copyTextToClipboard(
        label: String,
        content: String,
        sensitive: Boolean,
    ): Boolean {
        val clipboard = activity.getSystemService(ClipboardManager::class.java) ?: return false
        val (safeText, _) = ConversationMarkdownExporter.clampForBinderClipboard(
            markdown = content,
            truncatedNotice = activity.getString(R.string.export_chat_truncated_notice),
        )
        return try {
            val clip = ClipData.newPlainText(label, safeText)
            if (sensitive && Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                clip.description.extras = PersistableBundle().apply {
                    putBoolean(ClipDescription.EXTRA_IS_SENSITIVE, true)
                }
            }
            clipboard.setPrimaryClip(clip)
            true
        } catch (e: RuntimeException) {
            Log.w(TAG, "Clipboard copy failed for Local API status capsule", e)
            false
        }
    }

    private fun stopLocalApiKeepModel() {
        if (stopping) return
        val engine = engineProvider() ?: return
        stopping = true
        stopButton.isEnabled = false
        copyButton.isEnabled = false
        activity.lifecycleScope.launch {
            try {
                engine.stopLocalApi()
                if (!activity.isDestroyed && !activity.isFinishing) {
                    Toast.makeText(
                        activity,
                        R.string.local_api_capsule_stopped_toast,
                        Toast.LENGTH_SHORT,
                    ).show()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Failed to stop Local API from status capsule", e)
            } finally {
                stopping = false
                if (!activity.isDestroyed && !activity.isFinishing) {
                    render(engine.localApiRunningInfoFlow.value)
                }
            }
        }
    }

    internal data class CapsuleUiState(
        val visible: Boolean,
        val compactEndpoint: String,
        val baseUrl: String,
        val lanEnabled: Boolean,
    )

    companion object {
        private const val TAG = "LocalApiStatusCapsule"
        private const val CAPSULE_POLL_INTERVAL_MS = 1200L

        internal fun formatCompactEndpoint(
            displayUrl: String,
            bindHost: String,
            port: Int,
        ): String {
            if (port <= 0) return ""
            val trimmed = displayUrl.trim()
            if (trimmed.isNotEmpty()) {
                val withoutScheme = trimmed
                    .removePrefix("https://")
                    .removePrefix("http://")
                val slash = withoutScheme.indexOf('/')
                val authority = if (slash >= 0) withoutScheme.substring(0, slash) else withoutScheme
                if (authority.isNotEmpty()) return authority
            }
            val host = if (bindHost == ModelPrefsStore.LOCAL_API_BIND_LAN) {
                ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
            } else {
                bindHost.ifBlank { ModelPrefsStore.LOCAL_API_BIND_LOOPBACK }
            }
            return "$host:$port"
        }

        internal fun buildUiState(info: LlamaEngine.LocalApiRunningInfo): CapsuleUiState {
            if (!info.shouldShowCapsule) {
                return CapsuleUiState(
                    visible = false,
                    compactEndpoint = "",
                    baseUrl = "",
                    lanEnabled = false,
                )
            }
            val baseUrl = info.displayUrl.trim().ifEmpty {
                LocalNetworkAddress.formatLoopbackEndpoint(info.port)
            }
            return CapsuleUiState(
                visible = true,
                compactEndpoint = formatCompactEndpoint(baseUrl, info.bindHost, info.port),
                baseUrl = baseUrl,
                lanEnabled = info.lanEnabled,
            )
        }
    }
}
