package com.mobiinfer.demo

import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Context
import android.content.res.ColorStateList
import android.os.Build
import android.os.PersistableBundle
import android.util.Log
import android.view.View
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.annotation.StringRes
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.google.android.material.button.MaterialButton
import com.google.android.material.color.MaterialColors
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.textfield.TextInputLayout
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * UI and lifecycle controller for the Chat Local API settings card inside
 * [ModelManagerActivity].
 */
internal class LocalApiSettingsController(
    private val activity: AppCompatActivity,
    private val engine: LlamaEngine,
    private val onShowRuntimeLogs: () -> Unit,
    private val onRefreshKvSnapshotStats: () -> Unit,
    private val onRequestNotificationPermission: () -> Unit,
) {
    var port: Int = 0
        private set
    var bindHost: String = LlamaEngine.LOCAL_API_BIND_LOOPBACK
        private set
    var isBusy: Boolean = false
        private set

    val isRunning: Boolean
        get() = port > 0

    private var localApiLanEndpoints: List<LocalNetworkAddress.LanEndpoint> = emptyList()
    private var localApiStarting = false
    private var startingWithKey = false
    private val keyStore = LocalApiKeyStore(activity.applicationContext)
    private var useSavedKey = false
    private var keyBusy = false
    private var keyError: Int? = null
    private var updatingLocalApiLanSwitch = false
    private var updatingLocalApiThinkingSwitch = false
    private var localApiConfigDialog: AlertDialog? = null

    fun setup() {
        val panel = activity.findViewById<View>(R.id.settings_local_api_panel)
        val details = activity.findViewById<View>(R.id.local_api_connect_details)
        val portField = activity.findViewById<EditText>(R.id.local_api_port)
        val keyField = activity.findViewById<EditText>(R.id.local_api_key)
        val lanSwitch = activity.findViewById<MaterialSwitch>(R.id.local_api_lan_switch)
        val thinkingSwitch = activity.findViewById<MaterialSwitch>(R.id.local_api_thinking_switch)
        portField.setText(LlamaEngine.getLocalApiPort(activity).toString())
        keyField.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: android.text.Editable?) {
                keyError = null
                renderKeyControls()
            }
        })
        activity.findViewById<TextInputLayout>(R.id.local_api_key_container).setEndIconOnClickListener {
            if (isRunning || isBusy || keyBusy) return@setEndIconOnClickListener
            if (keyField.text.isNotEmpty()) keyField.text.clear()
            else if (useSavedKey) updateSavedKey(clear = true)
        }
        updateSavedKey(clear = false)
        updatingLocalApiLanSwitch = true
        lanSwitch.isChecked = LlamaEngine.isLocalApiLanEnabled(activity)
        updatingLocalApiLanSwitch = false
        lanSwitch.setOnCheckedChangeListener { _, enabled ->
            if (!updatingLocalApiLanSwitch) {
                onLocalApiLanToggled(enabled)
            }
        }
        updatingLocalApiThinkingSwitch = true
        thinkingSwitch.isChecked = LlamaEngine.getEnableThinking(activity)
        updatingLocalApiThinkingSwitch = false
        thinkingSwitch.setOnCheckedChangeListener { _, enabled ->
            if (!updatingLocalApiThinkingSwitch) {
                engine.setEnableThinking(enabled)
                RuntimeLogBuffer.log("local-api", "Thinking mode set to $enabled")
            }
        }

        activity.findViewById<View>(R.id.settings_local_api).setOnClickListener {
            panel.isVisible = !panel.isVisible
            activity.findViewById<View>(R.id.settings_local_api_arrow).rotation = if (panel.isVisible) 180f else 0f
            if (panel.isVisible) {
                refresh()
            } else {
                onRefreshKvSnapshotStats()
            }
        }
        activity.findViewById<View>(R.id.local_api_connect_computer).setOnClickListener {
            details.isVisible = !details.isVisible
        }
        activity.findViewById<View>(R.id.local_api_copy_address).setOnClickListener {
            val address = primaryLocalApiAddress(
                port,
                bindHost,
                localApiLanEndpoints.firstOrNull()?.host,
            )
            if (address.isNotEmpty()) {
                val copied = copyLocalApiTextToClipboard(
                    context = activity,
                    label = "Base URL",
                    content = address,
                    sensitive = false,
                )
                Toast.makeText(
                    activity,
                    if (copied) R.string.local_api_address_copied else R.string.local_api_config_copy_failed,
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
        activity.findViewById<View>(R.id.local_api_copy_config).setOnClickListener {
            showLocalApiConfigCopyDialog()
        }
        activity.findViewById<View>(R.id.local_api_action).setOnClickListener { toggleLocalApi() }
        activity.findViewById<View>(R.id.local_api_view_logs).setOnClickListener { onShowRuntimeLogs() }

        activity.lifecycleScope.launch {
            activity.repeatOnLifecycle(Lifecycle.State.STARTED) {
                engine.state.collect { refresh() }
            }
        }
        activity.lifecycleScope.launch {
            activity.repeatOnLifecycle(Lifecycle.State.STARTED) {
                combine(engine.localApiPortFlow, engine.localApiBindHostFlow) { nextPort, host ->
                    nextPort to host
                }.collect { (nextPort, host) ->
                    if (!isBusy) {
                        val lanEndpoints = discoverLanEndpointsIfNeeded(nextPort, host)
                        if (!isBusy) renderLocalApi(nextPort, bindHost = host, lanEndpoints = lanEndpoints)
                    }
                }
            }
        }
    }

    fun refresh() {
        if (isBusy) return
        activity.lifecycleScope.launch {
            val nextPort = engine.localApiPort()
            val nextBindHost = engine.localApiBindHostFlow.value
            val lanEndpoints = discoverLanEndpointsIfNeeded(nextPort, nextBindHost)
            if (!isBusy) renderLocalApi(nextPort, bindHost = nextBindHost, lanEndpoints = lanEndpoints)
        }
    }

    fun dismissDialogs() {
        localApiConfigDialog?.dismiss()
        localApiConfigDialog = null
    }

    private fun updateSavedKey(clear: Boolean) {
        keyBusy = true
        keyError = null
        renderKeyControls()
        activity.lifecycleScope.launch {
            try {
                useSavedKey = withContext(Dispatchers.IO) {
                    if (clear) keyStore.forget()
                    keyStore.hasSavedKey()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                // An unreadable or partially deleted record still requires authentication.
                useSavedKey = true
                keyError = if (clear) R.string.local_api_key_forget_failed else R.string.local_api_key_read_failed
            }
            keyBusy = false
            renderKeyControls()
        }
    }

    private fun renderKeyControls() {
        val stopped = !isRunning && !localApiStarting
        activity.findViewById<TextInputLayout>(R.id.local_api_key_container).apply {
            isVisible = stopped
            isEnabled = stopped && !isBusy && !keyBusy
            val hasInput = !editText?.text.isNullOrEmpty()
            hint = activity.getString(if (useSavedKey) R.string.local_api_saved_key else R.string.local_api_key_optional)
            error = keyError?.let { activity.getString(it) }
            isEndIconVisible = hasInput || useSavedKey
            setEndIconContentDescription(if (hasInput) R.string.local_api_clear_input else R.string.local_api_forget_key)
        }
        activity.findViewById<View>(R.id.local_api_action).isEnabled = !isBusy && (isRunning || !keyBusy)
        updateLocalApiLanWarningHint()
    }

    // Keep the draft in this short operation only. Model loading and rebinds use the encrypted record.
    private suspend fun prepareCredential(field: EditText): LocalApiKeyStore.Selection? {
        val draft = field.text.toString()
        val saved = useSavedKey
        return try {
            val credential = withContext(Dispatchers.IO) { keyStore.prepareForStart(draft, saved) }
            useSavedKey = credential.requiresKey
            field.text.clear()
            credential
        } catch (e: CancellationException) {
            throw e
        } catch (_: LocalApiKeyStore.InvalidInput) {
            keyError = R.string.local_api_key_invalid
            null
        } catch (_: Exception) {
            keyError = if (draft.isNotEmpty()) R.string.local_api_key_save_failed else R.string.local_api_key_read_failed
            null
        }
    }

    private suspend fun discoverLanEndpointsIfNeeded(
        port: Int,
        bindHost: String,
    ): List<LocalNetworkAddress.LanEndpoint> =
        if (port > 0 && bindHost == LlamaEngine.LOCAL_API_BIND_LAN) {
            withContext(Dispatchers.IO) { LocalNetworkAddress.findAllLanEndpoints(port) }
        } else {
            emptyList()
        }

    private fun primaryLocalApiAddress(port: Int, bindHost: String, lanIp: String?): String {
        if (port <= 0) return ""
        return if (bindHost == LlamaEngine.LOCAL_API_BIND_LAN && !lanIp.isNullOrBlank()) {
            LocalNetworkAddress.formatLanEndpoint(lanIp, port)
        } else {
            LocalNetworkAddress.formatLoopbackEndpoint(port)
        }
    }

    private fun showLocalApiConfigCopyDialog() {
        if (activity.isDestroyed || activity.isFinishing || port <= 0) return
        val baseUrl = primaryLocalApiAddress(
            port,
            bindHost,
            localApiLanEndpoints.firstOrNull()?.host,
        )
        if (baseUrl.isEmpty()) return

        val presets = listOf(
            LocalApiSnippetBuilder.ClientPreset.OPENCODE to activity.getString(R.string.local_api_preset_opencode),
            LocalApiSnippetBuilder.ClientPreset.OPENAI_COMPATIBLE to activity.getString(R.string.local_api_preset_openai_compat),
            LocalApiSnippetBuilder.ClientPreset.CURL to activity.getString(R.string.local_api_preset_curl),
        )

        localApiConfigDialog?.dismiss()
        val pickerDialog = AlertDialog.Builder(activity)
            .setTitle(R.string.local_api_copy_config_title)
            .setItems(presets.map { it.second }.toTypedArray()) { dialog, which ->
                dialog.dismiss()
                val (preset, label) = presets[which]
                if (engine.hasActiveLocalApiKey()) {
                    showLocalApiKeyIncludeDialog(preset, label, baseUrl)
                } else {
                    copyLocalApiSnippet(activity, engine, preset, label, baseUrl, includeRealApiKey = false)
                }
            }
            .setNegativeButton(R.string.cancel, null)
            .create()
        pickerDialog.setOnDismissListener {
            if (localApiConfigDialog === pickerDialog) localApiConfigDialog = null
        }
        localApiConfigDialog = pickerDialog
        pickerDialog.show()
    }

    private fun showLocalApiKeyIncludeDialog(
        preset: LocalApiSnippetBuilder.ClientPreset,
        presetLabel: String,
        baseUrl: String,
    ) {
        if (activity.isDestroyed || activity.isFinishing) return
        localApiConfigDialog?.dismiss()
        val confirmDialog = AlertDialog.Builder(activity)
            .setTitle(R.string.local_api_copy_key_confirm_title)
            .setMessage(R.string.local_api_copy_key_confirm_message)
            .setPositiveButton(R.string.local_api_copy_with_placeholder) { _, _ ->
                copyLocalApiSnippet(activity, engine, preset, presetLabel, baseUrl, includeRealApiKey = false)
            }
            .setNeutralButton(R.string.local_api_copy_with_real_key) { _, _ ->
                copyLocalApiSnippet(activity, engine, preset, presetLabel, baseUrl, includeRealApiKey = true)
            }
            .setNegativeButton(R.string.cancel, null)
            .create()
        confirmDialog.setOnDismissListener {
            if (localApiConfigDialog === confirmDialog) localApiConfigDialog = null
        }
        localApiConfigDialog = confirmDialog
        confirmDialog.show()
    }

    private fun onLocalApiLanToggled(enabled: Boolean) {
        if (isBusy) return
        LlamaEngine.setLocalApiLanEnabled(activity, enabled)
        if (port <= 0) {
            renderLocalApi(0, bindHost = LlamaEngine.localApiBindHost(enabled), lanEndpoints = emptyList())
            return
        }
        isBusy = true
        startingWithKey = engine.hasActiveLocalApiKey()
        activity.findViewById<View>(R.id.local_api_action).isEnabled = false
        activity.findViewById<EditText>(R.id.local_api_port).isEnabled = false
        activity.findViewById<EditText>(R.id.local_api_key).isEnabled = false
        activity.findViewById<MaterialSwitch>(R.id.local_api_lan_switch).isEnabled = false
        activity.findViewById<MaterialSwitch>(R.id.local_api_thinking_switch).isEnabled = false
        val previousPort = port
        activity.lifecycleScope.launch {
            var nextPort = 0
            var nextBindHost = LlamaEngine.localApiBindHost(enabled)
            var lanEndpoints: List<LocalNetworkAddress.LanEndpoint> = emptyList()
            var message: String? = null
            try {
                renderLocalApi(0, starting = true, bindHost = nextBindHost, lanEndpoints = emptyList())
                nextPort = engine.restartLocalApiForLanChange(enabled)
                nextBindHost = engine.localApiBindHostFlow.value
                if (nextPort > 0) {
                    lanEndpoints = discoverLanEndpointsIfNeeded(nextPort, nextBindHost)
                } else if (nextPort == LlamaEngine.LOCAL_API_ERR_KEY_UNAVAILABLE) {
                    keyError = R.string.local_api_key_read_failed
                    nextPort = 0
                } else {
                    val mappedRes = resolveLocalApiErrorRes(nextPort)
                    message = if (mappedRes != null) {
                        activity.getString(mappedRes)
                    } else {
                        activity.getString(R.string.local_api_start_failed, previousPort)
                    }
                    if (nextPort < 0) nextPort = 0
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: DualStackBusyException) {
                Log.w(TAG, "Local API LAN restart deferred while image stack is busy: ${e.message}")
                message = activity.getString(
                    if (ImageLocalApiController.isBusy) {
                        R.string.image_api_busy_interactive_conflict
                    } else {
                        R.string.chat_image_busy_conflict
                    }
                )
                val liveInfo = engine.localApiRunningInfoFlow.value
                if (liveInfo.exposed && liveInfo.port > 0) {
                    nextPort = liveInfo.port
                    nextBindHost = liveInfo.bindHost
                    lanEndpoints = discoverLanEndpointsIfNeeded(nextPort, nextBindHost)
                } else {
                    nextPort = 0
                }
            } catch (e: Exception) {
                Log.e(TAG, "Failed to restart local API after LAN toggle", e)
                message = activity.getString(R.string.local_api_start_failed, previousPort)
                nextPort = 0
            } finally {
                isBusy = false
                startingWithKey = false
                if (!activity.isDestroyed && !activity.isFinishing) {
                    renderLocalApi(nextPort, message, bindHost = nextBindHost, lanEndpoints = lanEndpoints)
                    if (nextPort == 0) {
                        onRefreshKvSnapshotStats()
                    }
                }
            }
        }
    }

    private fun renderLocalApi(
        port: Int,
        message: String? = null,
        starting: Boolean = false,
        bindHost: String = this.bindHost,
        lanEndpoints: List<LocalNetworkAddress.LanEndpoint> = localApiLanEndpoints,
    ) {
        this.port = port
        localApiStarting = starting
        this.bindHost = bindHost
        localApiLanEndpoints = lanEndpoints
        val lanIp = lanEndpoints.firstOrNull()?.host
        val running = port > 0
        val lanBound = running && bindHost == LlamaEngine.LOCAL_API_BIND_LAN
        val model = LlamaEngine.getSelectedModel(activity)
        activity.findViewById<TextView>(R.id.local_api_model).text = model.displayName
        activity.findViewById<View>(R.id.local_api_thinking_row).isVisible = model.supportsThinking
        activity.findViewById<MaterialSwitch>(R.id.local_api_thinking_switch).apply {
            val persistedThinking = LlamaEngine.getEnableThinking(activity)
            if (isChecked != persistedThinking) {
                updatingLocalApiThinkingSwitch = true
                isChecked = persistedThinking
                updatingLocalApiThinkingSwitch = false
            }
            isEnabled = !isBusy
        }
        activity.findViewById<MaterialSwitch>(R.id.local_api_lan_switch).apply {
            val persistedLan = LlamaEngine.isLocalApiLanEnabled(activity)
            if (isChecked != persistedLan) {
                updatingLocalApiLanSwitch = true
                isChecked = persistedLan
                updatingLocalApiLanSwitch = false
            }
            isEnabled = !isBusy
        }
        activity.findViewById<View>(R.id.settings_local_api_dot)?.let { dot ->
            val dotColor = when {
                running -> activity.getColor(R.color.welcome_chipset_supported)
                starting -> activity.getColor(R.color.primary)
                else -> activity.getColor(R.color.settings_dot_inactive)
            }
            ViewCompat.setBackgroundTintList(dot, ColorStateList.valueOf(dotColor))
        }
        activity.findViewById<TextView>(R.id.settings_local_api_state).apply {
            setText(
                when {
                    starting -> R.string.local_api_starting
                    running -> R.string.local_api_running
                    else -> R.string.local_api_stopped
                }
            )
            val color = if (running) {
                activity.getColor(R.color.welcome_chipset_supported)
            } else {
                MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurfaceVariant)
            }
            setTextColor(color)
        }
        activity.findViewById<TextView>(R.id.local_api_status).apply {
            val error = if (starting) null else message
            // Keep the reserved status slot in the layout so starting/stopping the
            // server does not move the controls below it.
            visibility = if (error != null || running) View.VISIBLE else View.INVISIBLE
            if (isVisible) {
                text = when {
                    error != null -> error
                    lanBound && !lanIp.isNullOrBlank() -> activity.getString(R.string.local_api_scope_lan)
                    lanBound -> activity.getString(R.string.local_api_scope_lan_no_ip)
                    else -> activity.getString(R.string.local_api_scope)
                }
            }
            val color = when {
                error != null -> MaterialColors.getColor(this, com.google.android.material.R.attr.colorError)
                lanBound -> activity.getColor(R.color.local_api_lan_warning)
                else -> MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurfaceVariant)
            }
            setTextColor(color)
        }
        activity.findViewById<TextView>(R.id.local_api_address).apply {
            text = when {
                !running -> ""
                lanBound && lanEndpoints.isNotEmpty() -> {
                    val lines = lanEndpoints.map { it.labeledUrl } +
                        "${activity.getString(R.string.local_api_loopback_label)}: ${LocalNetworkAddress.formatLoopbackEndpoint(port)}"
                    lines.joinToString("\n")
                }
                else -> LocalNetworkAddress.formatLoopbackEndpoint(port)
            }
            isVisible = running
        }
        activity.findViewById<TextView>(R.id.local_api_connect_details).apply {
            if (running) {
                val portStr = port.toString()
                text = if (lanBound && !lanIp.isNullOrBlank()) {
                    activity.getString(R.string.local_api_connect_details_lan, lanIp, portStr)
                } else {
                    activity.getString(R.string.local_api_connect_details, portStr)
                }
            } else {
                isVisible = false
            }
        }
        val fieldsEditable = !running && !starting && !isBusy
        activity.findViewById<View>(R.id.local_api_port_container).isVisible = !running
        activity.findViewById<EditText>(R.id.local_api_port).isEnabled = fieldsEditable
        activity.findViewById<View>(R.id.local_api_connect_computer).isVisible = running
        activity.findViewById<View>(R.id.local_api_copy_address).isVisible = running
        activity.findViewById<View>(R.id.local_api_copy_config).isVisible = running
        activity.findViewById<MaterialButton>(R.id.local_api_action).apply {
            setText(if (running) R.string.local_api_stop else R.string.local_api_start)
        }
        renderKeyControls()
    }

    private fun updateLocalApiLanWarningHint() {
        val warningView = activity.findViewById<TextView?>(R.id.local_api_lan_warning) ?: return
        val configured = when {
            localApiStarting -> startingWithKey
            isRunning -> engine.hasActiveLocalApiKey()
            else -> useSavedKey
        }
        val draft = if (!localApiStarting && !isRunning) {
            activity.findViewById<EditText>(R.id.local_api_key).text
        } else null
        val hint = SettingsHintPolicy.resolveLocalApiLanWarning(draft, configured)
        warningView.setText(SettingsHintPolicy.stringRes(hint))
    }

    private fun toggleLocalApi() {
        if (isBusy || (keyBusy && !isRunning)) return
        val stopping = isRunning
        isBusy = true
        val portField = activity.findViewById<EditText>(R.id.local_api_port)
        val keyField = activity.findViewById<EditText>(R.id.local_api_key)
        val portInput = portField.text.toString()
        keyError = null
        ViewCompat.getWindowInsetsController(keyField)?.hide(WindowInsetsCompat.Type.ime())
        portField.isEnabled = false
        renderKeyControls()
        activity.findViewById<MaterialSwitch>(R.id.local_api_lan_switch).isEnabled = false
        activity.findViewById<MaterialSwitch>(R.id.local_api_thinking_switch).isEnabled = false
        activity.lifecycleScope.launch {
            var nextPort = port
            var nextBindHost = bindHost
            var lanEndpoints = localApiLanEndpoints
            var message: String? = null
            var requestedPort = LlamaEngine.getLocalApiPort(activity)
            try {
                nextPort = engine.localApiPort()
                // A concurrent stop (e.g. via notification) must not turn a Stop tap into a start.
                if (stopping != (nextPort > 0)) return@launch
                if (stopping) {
                    engine.stopLocalApi()
                    nextPort = 0
                    nextBindHost = LlamaEngine.LOCAL_API_BIND_LOOPBACK
                    lanEndpoints = emptyList()
                    return@launch
                }
                val parsedPort = LlamaEngine.parseValidLocalApiPort(portInput)
                if (parsedPort == null) {
                    message = activity.getString(R.string.local_api_invalid_port)
                    return@launch
                }
                val runningImageInfo = ImageLocalApiController.runningInfoFlow.value
                val runningImagePort = if (runningImageInfo.running) runningImageInfo.port else 0
                val configuredImagePort = ModelPrefsStore.getImageApiPort(activity)
                val conflictPort = ModelPrefsStore.llmPortConflictsWithImageApi(
                    candidateLlmPort = parsedPort,
                    configuredImagePort = configuredImagePort,
                    runningImagePort = runningImagePort,
                )
                if (conflictPort != null) {
                    message = activity.getString(R.string.local_api_port_collision, conflictPort)
                    return@launch
                }
                val (probed, runtime) = EngineCapabilityArbitrator.awaitRuntimeCapabilities(activity)
                if (!probed) {
                    message = activity.getString(R.string.model_activation_checking)
                    return@launch
                }
                val model = LlamaEngine.getSelectedModel(activity)
                model.requireActivation(activity)
                val isHexagonBackend = LlamaEngine.getActiveBackend().isHexagonNpu
                val isTargetMoe = model.expertsDirectory != null
                val denseEmbedded = !isTargetMoe && !model.isImage && !model.isTts &&
                    (LlamaEngine.denseServerFirstEnabled || engine.isDenseUsingEmbeddedServer)
                val localApiEligible = (isTargetMoe && isHexagonBackend) || denseEmbedded
                if (!localApiEligible) {
                    message = activity.getString(R.string.local_api_unsupported)
                    return@launch
                }
                val lanEnabled = LlamaEngine.isLocalApiLanEnabled(activity)
                var arbDecision = withContext(Dispatchers.IO) {
                    EngineCapabilityArbitrator.evaluateLocalServer(
                        runtime = runtime,
                        probed = probed,
                        isLoadedHexagonNpu = isHexagonBackend,
                        loadedModelIsMoe = isTargetMoe,
                        denseUsingEmbeddedServer = denseEmbedded,
                        exposingExternal = true,
                        lanEnabled = lanEnabled,
                        memory = EngineCapabilityArbitrator.sampleLiveMemory(activity),
                        stacks = EngineCapabilityArbitrator.snapshotActiveStacks(),
                    )
                }
                if (arbDecision.status == EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST &&
                    EngineCapabilityArbitrator.PeerStack.TTS in arbDecision.evictTargets
                ) {
                    val ttsReleased = TtsEngine.releaseIdleIfUnowned()
                    if (!ttsReleased) {
                        message = activity.getString(R.string.model_activation_temporary)
                        return@launch
                    }
                    arbDecision = withContext(Dispatchers.IO) {
                        EngineCapabilityArbitrator.evaluateLocalServer(
                            runtime = runtime,
                            probed = probed,
                            isLoadedHexagonNpu = isHexagonBackend,
                            loadedModelIsMoe = isTargetMoe,
                            denseUsingEmbeddedServer = denseEmbedded,
                            exposingExternal = true,
                            lanEnabled = lanEnabled,
                            memory = EngineCapabilityArbitrator.sampleLiveMemory(activity),
                            stacks = EngineCapabilityArbitrator.snapshotActiveStacks(),
                        )
                    }
                }
                // Idle ImageEngine eviction is owned atomically by DualStackArbitrator.withLlmLease
                // inside prepareLocalApiModel/startLocalApi; block every other non-permitted outcome here.
                val onlyIdleImagePending =
                    arbDecision.status == EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST &&
                        arbDecision.evictTargets == setOf(EngineCapabilityArbitrator.PeerStack.IMAGE)
                if (!arbDecision.isPermitted ||
                    (arbDecision.status == EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST && !onlyIdleImagePending)
                ) {
                    RuntimeLogBuffer.log("local-api", "Start gated by capability arbitrator: ${arbDecision.formatDiagnosticSummary()}")
                    val errRes = resolveArbitrationErrorRes(arbDecision) ?: R.string.local_api_unsupported
                    message = activity.getString(errRes)
                    return@launch
                }
                if (arbDecision.status == EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED) {
                    RuntimeLogBuffer.log("local-api", "Start admitted with constrained window: ${arbDecision.formatDiagnosticSummary()}")
                }

                val credential = prepareCredential(keyField) ?: return@launch
                startingWithKey = credential.requiresKey
                requestedPort = parsedPort
                LlamaEngine.setLocalApiPort(activity, requestedPort)
                portField.setText(requestedPort.toString())

                if (!withContext(Dispatchers.IO) { LlamaEngine.modelsExist(activity.applicationContext, model) }) {
                    message = activity.getString(
                        if (model.isLocal) R.string.local_import_unavailable else R.string.local_api_model_missing,
                    )
                    return@launch
                }
                nextBindHost = LlamaEngine.localApiBindHost(lanEnabled)
                renderLocalApi(0, starting = true, bindHost = nextBindHost, lanEndpoints = emptyList())
                message = activity.getString(R.string.local_api_load_failed)
                engine.prepareLocalApiModel(model)
                message = activity.getString(R.string.local_api_start_failed, requestedPort)
                nextPort = engine.startLocalApi(requestedPort, credential, lanEnabled = lanEnabled)
                nextBindHost = engine.localApiBindHostFlow.value
                lanEndpoints = discoverLanEndpointsIfNeeded(nextPort, nextBindHost)
                if (nextPort > 0 && !activity.isDestroyed && !activity.isFinishing) {
                    onRequestNotificationPermission()
                }
                message = when {
                    nextPort > 0 -> null
                    nextPort == LlamaEngine.LOCAL_API_ERR_KEY_UNAVAILABLE -> {
                        keyError = R.string.local_api_key_read_failed
                        null
                    }
                    nextPort == LlamaEngine.LOCAL_API_ERR_INVALID_PORT -> activity.getString(R.string.local_api_invalid_port)
                    nextPort == LlamaEngine.LOCAL_API_ERR_UNSUPPORTED -> activity.getString(R.string.local_api_unsupported)
                    else -> resolveLocalApiErrorRes(nextPort)?.let { activity.getString(it) }
                        ?: activity.getString(R.string.local_api_start_failed, requestedPort)
                }
                if (nextPort < 0) nextPort = 0
            } catch (e: CancellationException) {
                throw e
            } catch (e: ModelActivationException) {
                message = e.message
            } catch (e: DualStackBusyException) {
                Log.w(TAG, "Local API start deferred while image stack is busy: ${e.message}")
                message = activity.getString(
                    if (ImageLocalApiController.isBusy) {
                        R.string.image_api_busy_interactive_conflict
                    } else {
                        R.string.chat_image_busy_conflict
                    }
                )
                if (nextPort < 0) nextPort = 0
            } catch (e: Exception) {
                Log.e(TAG, "Local API settings operation failed", e)
                if (message == null) message = activity.getString(R.string.local_api_start_failed, requestedPort)
                if (nextPort < 0) nextPort = 0
            } finally {
                isBusy = false
                startingWithKey = false
                if (!activity.isDestroyed && !activity.isFinishing) {
                    renderLocalApi(nextPort, message, bindHost = nextBindHost, lanEndpoints = lanEndpoints)
                    if (nextPort == 0) {
                        onRefreshKvSnapshotStats()
                    }
                }
            }
        }
    }

    internal companion object {
        private const val TAG = "ModelManagerActivity"

        @StringRes
        internal fun resolveLocalApiErrorRes(errorCode: Int): Int? = when (errorCode) {
            LlamaLocalApiCoordinator.LOCAL_API_ERR_CAPABILITY_PENDING -> R.string.model_activation_checking
            LlamaLocalApiCoordinator.LOCAL_API_ERR_BACKEND_QUARANTINED -> R.string.model_activation_temporary
            LlamaLocalApiCoordinator.LOCAL_API_ERR_MEMORY_CONSTRAINED -> R.string.model_activation_large_weights
            LlamaLocalApiCoordinator.LOCAL_API_ERR_PEER_STACK_BUSY ->
                if (ImageLocalApiController.isBusy) {
                    R.string.image_api_busy_interactive_conflict
                } else {
                    R.string.chat_image_busy_conflict
                }
            LlamaEngine.LOCAL_API_ERR_INVALID_PORT -> R.string.local_api_invalid_port
            LlamaEngine.LOCAL_API_ERR_UNSUPPORTED -> R.string.local_api_unsupported
            else -> null
        }

        @StringRes
        internal fun resolveArbitrationErrorRes(
            decision: EngineCapabilityArbitrator.ArbitrationDecision,
        ): Int? = when {
            decision.status == EngineCapabilityArbitrator.DecisionStatus.PENDING ->
                R.string.model_activation_checking
            EngineCapabilityArbitrator.ArbitrationReason.BACKEND_QUARANTINED in decision.reasons ||
                EngineCapabilityArbitrator.ArbitrationReason.PEER_TTS_BUSY in decision.reasons ->
                R.string.model_activation_temporary
            EngineCapabilityArbitrator.ArbitrationReason.PEER_IMAGE_BUSY in decision.reasons ->
                if (ImageLocalApiController.isBusy) {
                    R.string.image_api_busy_interactive_conflict
                } else {
                    R.string.chat_image_busy_conflict
                }
            EngineCapabilityArbitrator.ArbitrationReason.OS_LOW_MEMORY in decision.reasons ||
                EngineCapabilityArbitrator.ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW in decision.reasons ||
                EngineCapabilityArbitrator.ArbitrationReason.VMEM_TIER_NONE in decision.reasons ||
                EngineCapabilityArbitrator.ArbitrationReason.RAM_TIER_TOO_LOW in decision.reasons ->
                R.string.model_activation_large_weights
            EngineCapabilityArbitrator.ArbitrationReason.BACKEND_NOT_ADMITTED in decision.reasons ->
                R.string.local_api_unsupported
            else -> null
        }
    }
}

internal fun copyLocalApiSnippet(
    activity: AppCompatActivity,
    engine: LlamaEngine,
    preset: LocalApiSnippetBuilder.ClientPreset,
    presetLabel: String,
    baseUrl: String,
    includeRealApiKey: Boolean,
) {
    if (activity.isDestroyed || activity.isFinishing) return
    activity.lifecycleScope.launch {
        val apiKey = if (includeRealApiKey) engine.readLocalApiKeyForCopy() else null
        if (activity.isDestroyed || activity.isFinishing) return@launch
        if (includeRealApiKey && apiKey.isNullOrEmpty()) {
            Toast.makeText(activity, R.string.local_api_key_read_failed, Toast.LENGTH_SHORT).show()
            return@launch
        }
        val model = LlamaEngine.resolveLoadedOrSelectedModel(activity)
        val modelId = LlamaEngine.loadedModelId ?: model.id
        val authEnabled = engine.hasActiveLocalApiKey()
        val spec = LocalApiSnippetBuilder.ConfigSpec(
            baseUrl = baseUrl,
            modelId = modelId,
            modelDisplayName = model.displayName,
            supportsThinking = model.supportsThinking && LlamaEngine.getEnableThinking(activity),
            contextLimit = LlamaEngine.getContextSize(activity.applicationContext),
            authEnabled = authEnabled,
            apiKey = apiKey,
            includeRealApiKey = includeRealApiKey,
        )
        val snippet = LocalApiSnippetBuilder.buildSnippet(preset, spec)
        val copied = copyLocalApiTextToClipboard(
            context = activity,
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
}

internal fun copyLocalApiTextToClipboard(
    context: Context,
    label: String,
    content: String,
    sensitive: Boolean,
): Boolean {
    val clipboard = context.getSystemService(ClipboardManager::class.java) ?: return false
    val (safeText, _) = ConversationMarkdownExporter.clampForBinderClipboard(
        markdown = content,
        truncatedNotice = context.getString(R.string.export_chat_truncated_notice),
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
        Log.w("ModelManagerActivity", "Clipboard copy failed for Local API snippet", e)
        false
    }
}
