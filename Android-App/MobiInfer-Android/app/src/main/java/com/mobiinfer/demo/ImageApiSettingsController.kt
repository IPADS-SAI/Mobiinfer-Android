package com.mobiinfer.demo

import android.content.res.ColorStateList
import android.util.Log
import android.view.View
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import com.google.android.material.color.MaterialColors
import com.google.android.material.materialswitch.MaterialSwitch
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/**
 * UI and lifecycle controller for the Image Local API settings card inside
 * [ModelManagerActivity].
 */
internal class ImageApiSettingsController(
    private val activity: AppCompatActivity,
    private val engine: LlamaEngine,
    private val onShowRuntimeLogs: () -> Unit,
    private val onRequestNotificationPermission: () -> Unit,
) {
    private var imageApiInfo: ImageLocalApiController.RunningInfo = ImageLocalApiController.RunningInfo()
    private var imageApiLanEndpoints: List<LocalNetworkAddress.LanEndpoint> = emptyList()
    private var imageApiInstalledModels: List<ModelInfo> = emptyList()
    private var imageApiBusy = false
    private var updatingImageApiSwitch = false
    private var updatingImageApiLanSwitch = false
    private var imageApiKeyDialog: AlertDialog? = null

    fun setup() {
        val panel = activity.findViewById<View>(R.id.settings_image_api_panel)
        val arrow = activity.findViewById<View>(R.id.settings_image_api_arrow)
        val details = activity.findViewById<View>(R.id.image_api_connect_details)
        val portField = activity.findViewById<EditText>(R.id.image_api_port)
        val keyField = activity.findViewById<EditText>(R.id.image_api_key)
        val apiSwitch = activity.findViewById<MaterialSwitch>(R.id.switch_image_api)
        val lanSwitch = activity.findViewById<MaterialSwitch>(R.id.image_api_lan_switch)

        arrow.rotation = if (panel.isVisible) 180f else 0f
        portField.setText(ModelPrefsStore.getImageApiPort(activity).toString())

        updatingImageApiLanSwitch = true
        lanSwitch.isChecked = ModelPrefsStore.isImageApiLanEnabled(activity)
        updatingImageApiLanSwitch = false
        lanSwitch.setOnCheckedChangeListener { _, enabled ->
            if (!updatingImageApiLanSwitch) {
                onImageApiLanToggled(enabled)
            }
        }

        apiSwitch.setOnCheckedChangeListener { _, enabled ->
            if (!updatingImageApiSwitch) {
                onImageApiSwitchToggled(enabled)
            }
        }

        activity.findViewById<View>(R.id.settings_image_api).setOnClickListener {
            panel.isVisible = !panel.isVisible
            arrow.rotation = if (panel.isVisible) 180f else 0f
            if (panel.isVisible) {
                refresh()
            }
        }

        activity.findViewById<View>(R.id.image_api_generate_key).setOnClickListener {
            val generated = ImageLocalApiServer.generateSecureApiKey()
            keyField.setText(generated)
            keyField.setSelection(generated.length)
            Toast.makeText(activity, R.string.image_api_key_generated, Toast.LENGTH_SHORT).show()
        }

        activity.findViewById<View>(R.id.image_api_connect_computer).setOnClickListener {
            details.isVisible = !details.isVisible
        }

        activity.findViewById<View>(R.id.image_api_copy_address).setOnClickListener {
            val baseUrl = primaryImageApiBaseUrl(imageApiInfo, imageApiLanEndpoints.firstOrNull()?.host)
            if (baseUrl.isNotEmpty()) {
                val fullUrl = ImageApiSnippetBuilder.formatGenerationsUrl(baseUrl)
                val copied = copyLocalApiTextToClipboard(
                    context = activity,
                    label = "Image API URL",
                    content = fullUrl,
                    sensitive = false,
                )
                Toast.makeText(
                    activity,
                    if (copied) R.string.local_api_address_copied else R.string.local_api_config_copy_failed,
                    Toast.LENGTH_SHORT,
                ).show()
            }
        }

        activity.findViewById<View>(R.id.image_api_copy_curl).setOnClickListener {
            onCopyImageApiCurlClicked()
        }

        activity.findViewById<View>(R.id.image_api_view_logs).setOnClickListener {
            onShowRuntimeLogs()
        }

        activity.lifecycleScope.launch {
            activity.repeatOnLifecycle(Lifecycle.State.STARTED) {
                ImageLocalApiController.runningInfoFlow.collect { info ->
                    if (!imageApiBusy) {
                        val endpoints = if (info.running && info.lanEnabled) {
                            withContext(Dispatchers.IO) { LocalNetworkAddress.findAllLanEndpoints(info.port) }
                        } else {
                            emptyList()
                        }
                        val installed = withContext(Dispatchers.IO) {
                            ImageLocalApiController.installedMediaModels(activity.applicationContext)
                        }
                        if (!imageApiBusy && !activity.isDestroyed && !activity.isFinishing) {
                            renderImageApi(info, lanEndpoints = endpoints, installedModels = installed)
                        }
                    }
                }
            }
        }
    }

    fun refresh() {
        if (imageApiBusy) return
        activity.lifecycleScope.launch {
            val info = ImageLocalApiController.runningInfoFlow.value
            val (endpoints, installed) = withContext(Dispatchers.IO) {
                val lan = if (info.running && info.lanEnabled) {
                    LocalNetworkAddress.findAllLanEndpoints(info.port)
                } else {
                    emptyList()
                }
                lan to ImageLocalApiController.installedMediaModels(activity.applicationContext)
            }
            if (!imageApiBusy && !activity.isDestroyed && !activity.isFinishing) {
                renderImageApi(info, lanEndpoints = endpoints, installedModels = installed)
            }
        }
    }

    fun dismissDialogs() {
        imageApiKeyDialog?.dismiss()
        imageApiKeyDialog = null
    }

    private fun primaryImageApiBaseUrl(
        info: ImageLocalApiController.RunningInfo,
        lanIp: String?,
    ): String {
        if (!info.running || info.port <= 0) return ""
        return if (info.lanEnabled && !lanIp.isNullOrBlank()) {
            LocalNetworkAddress.formatLanEndpoint(lanIp, info.port)
        } else {
            info.displayUrl.ifBlank { LocalNetworkAddress.formatLoopbackEndpoint(info.port) }
        }
    }

    private fun onCopyImageApiCurlClicked() {
        if (activity.isDestroyed || activity.isFinishing || !imageApiInfo.running) return
        val baseUrl = primaryImageApiBaseUrl(imageApiInfo, imageApiLanEndpoints.firstOrNull()?.host)
        if (baseUrl.isEmpty()) return
        if (ImageLocalApiController.hasActiveApiKey()) {
            imageApiKeyDialog?.dismiss()
            val dialog = AlertDialog.Builder(activity)
                .setTitle(R.string.local_api_copy_key_confirm_title)
                .setMessage(R.string.local_api_copy_key_confirm_message)
                .setPositiveButton(R.string.local_api_copy_with_placeholder) { _, _ ->
                    copyImageApiCurl(baseUrl, includeRealApiKey = false)
                }
                .setNeutralButton(R.string.local_api_copy_with_real_key) { _, _ ->
                    copyImageApiCurl(baseUrl, includeRealApiKey = true)
                }
                .setNegativeButton(R.string.cancel, null)
                .create()
            dialog.setOnDismissListener { if (imageApiKeyDialog === dialog) imageApiKeyDialog = null }
            imageApiKeyDialog = dialog
            dialog.show()
        } else {
            copyImageApiCurl(baseUrl, includeRealApiKey = false)
        }
    }

    private fun copyImageApiCurl(baseUrl: String, includeRealApiKey: Boolean) {
        if (activity.isDestroyed || activity.isFinishing) return
        val stills = imageApiInstalledModels.filterNot { it.isH3Video }
        val modelId = stills.firstOrNull { it.id == imageApiInfo.loadedModelId }?.id
            ?: ImageLocalApiController.resolveDefaultImageModelFrom(activity.applicationContext, stills)?.id
        val authEnabled = ImageLocalApiController.hasActiveApiKey()
        val apiKey = if (includeRealApiKey && authEnabled) ImageLocalApiController.activeApiKey() else null
        val snippet = ImageApiSnippetBuilder.buildCurlCommand(
            ImageApiSnippetBuilder.Spec(
                baseUrl = baseUrl,
                modelId = modelId,
                authEnabled = authEnabled,
                apiKey = apiKey,
                includeRealApiKey = includeRealApiKey,
                videoModelId = imageApiInstalledModels.firstOrNull { it.isH3Video }?.id,
                includeImage = stills.isNotEmpty(),
            )
        )
        val copied = copyLocalApiTextToClipboard(
            context = activity,
            label = "Image API curl",
            content = snippet,
            sensitive = includeRealApiKey && authEnabled,
        )
        Toast.makeText(
            activity,
            if (copied) R.string.image_api_curl_copied else R.string.local_api_config_copy_failed,
            Toast.LENGTH_SHORT,
        ).show()
    }

    private fun onImageApiLanToggled(enabled: Boolean) {
        if (imageApiBusy) return
        ModelPrefsStore.setImageApiLanEnabled(activity, enabled)
        if (!imageApiInfo.running) {
            renderImageApi(imageApiInfo, lanEndpoints = emptyList(), installedModels = imageApiInstalledModels)
            return
        }
        imageApiBusy = true
        activity.findViewById<MaterialSwitch>(R.id.switch_image_api).isEnabled = false
        activity.findViewById<MaterialSwitch>(R.id.image_api_lan_switch).isEnabled = false
        val previousPort = imageApiInfo.port
        activity.lifecycleScope.launch {
            var nextInfo = ImageLocalApiController.runningInfoFlow.value
            var endpoints: List<LocalNetworkAddress.LanEndpoint> = emptyList()
            var message: String? = null
            try {
                renderImageApi(
                    ImageLocalApiController.RunningInfo(),
                    starting = true,
                    lanEndpoints = emptyList(),
                    installedModels = imageApiInstalledModels,
                )
                when (val result = ImageLocalApiController.restartForLanChange(activity.applicationContext, enabled)) {
                    is ImageLocalApiController.StartResult.Started -> {
                        nextInfo = result.info
                        if (nextInfo.lanEnabled) {
                            endpoints = withContext(Dispatchers.IO) {
                                LocalNetworkAddress.findAllLanEndpoints(nextInfo.port)
                            }
                        }
                    }
                    is ImageLocalApiController.StartResult.Failed -> {
                        nextInfo = ImageLocalApiController.runningInfoFlow.value
                        if (nextInfo.running && nextInfo.lanEnabled) {
                            endpoints = withContext(Dispatchers.IO) {
                                LocalNetworkAddress.findAllLanEndpoints(nextInfo.port)
                            }
                        }
                        message = when (result.reason) {
                            ImageLocalApiController.FailureReason.PORT_COLLISION ->
                                activity.getString(R.string.image_api_port_collision, previousPort)
                            ImageLocalApiController.FailureReason.NO_INSTALLED_MODEL ->
                                activity.getString(R.string.image_api_model_missing)
                            else -> activity.getString(R.string.image_api_start_failed, previousPort)
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to restart Image API after LAN toggle", e)
                nextInfo = ImageLocalApiController.runningInfoFlow.value
                message = activity.getString(R.string.image_api_start_failed, previousPort)
            } finally {
                imageApiBusy = false
                if (!activity.isDestroyed && !activity.isFinishing) {
                    renderImageApi(nextInfo, message = message, lanEndpoints = endpoints, installedModels = imageApiInstalledModels)
                }
            }
        }
    }

    private fun onImageApiSwitchToggled(enabled: Boolean) {
        if (imageApiBusy) return
        if (!enabled) {
            imageApiBusy = true
            activity.findViewById<MaterialSwitch>(R.id.switch_image_api).isEnabled = false
            activity.findViewById<MaterialSwitch>(R.id.image_api_lan_switch).isEnabled = false
            activity.lifecycleScope.launch {
                try {
                    withContext(Dispatchers.IO) {
                        ImageLocalApiController.stop(activity.applicationContext, releaseEngine = true)
                    }
                    if (!activity.isDestroyed && !activity.isFinishing) {
                        Toast.makeText(activity, R.string.image_api_stopped_toast, Toast.LENGTH_SHORT).show()
                    }
                } finally {
                    imageApiBusy = false
                    if (!activity.isDestroyed && !activity.isFinishing) {
                        renderImageApi(
                            ImageLocalApiController.runningInfoFlow.value,
                            lanEndpoints = emptyList(),
                            installedModels = imageApiInstalledModels,
                        )
                    }
                }
            }
            return
        }

        // Expand panel so user immediately sees status / URL / error feedback.
        val panel = activity.findViewById<View>(R.id.settings_image_api_panel)
        if (!panel.isVisible) {
            panel.isVisible = true
            activity.findViewById<View>(R.id.settings_image_api_arrow).rotation = 180f
        }

        imageApiBusy = true
        val portField = activity.findViewById<EditText>(R.id.image_api_port)
        val keyField = activity.findViewById<EditText>(R.id.image_api_key)
        val portInput = portField.text.toString()
        val key = keyField.text.toString()
        ViewCompat.getWindowInsetsController(keyField)?.hide(WindowInsetsCompat.Type.ime())
        activity.findViewById<MaterialSwitch>(R.id.switch_image_api).isEnabled = false
        activity.findViewById<MaterialSwitch>(R.id.image_api_lan_switch).isEnabled = false

        activity.lifecycleScope.launch {
            var nextInfo = ImageLocalApiController.runningInfoFlow.value
            var endpoints: List<LocalNetworkAddress.LanEndpoint> = emptyList()
            var installed = imageApiInstalledModels
            var message: String? = null
            var requestedPort = ModelPrefsStore.getImageApiPort(activity)
            try {
                val configuredLlmPort = ModelPrefsStore.getLocalApiPort(activity)
                val runningLlmPort = engine.localApiPortFlow.value
                val checkConfigured = ModelPrefsStore.validateImageApiPort(portInput, configuredLlmPort)
                when (checkConfigured.status) {
                    ModelPrefsStore.ImageApiPortValidation.INVALID_RANGE -> {
                        message = activity.getString(R.string.local_api_invalid_port)
                        return@launch
                    }
                    ModelPrefsStore.ImageApiPortValidation.COLLIDES_WITH_LLM -> {
                        message = activity.getString(R.string.image_api_port_collision, configuredLlmPort)
                        return@launch
                    }
                    ModelPrefsStore.ImageApiPortValidation.VALID -> {
                        val candidate = checkConfigured.port!!
                        if (runningLlmPort > 0 && candidate == runningLlmPort) {
                            message = activity.getString(R.string.image_api_port_collision, runningLlmPort)
                            return@launch
                        }
                        requestedPort = candidate
                    }
                }

                ModelPrefsStore.setImageApiPort(activity, requestedPort, runningLlmPort)
                portField.setText(requestedPort.toString())

                installed = withContext(Dispatchers.IO) {
                    ImageLocalApiController.installedMediaModels(activity.applicationContext)
                }
                if (installed.isEmpty()) {
                    message = activity.getString(R.string.image_api_model_missing)
                    return@launch
                }

                val lanEnabled = ModelPrefsStore.isImageApiLanEnabled(activity)
                renderImageApi(
                    ImageLocalApiController.RunningInfo(),
                    starting = true,
                    lanEndpoints = emptyList(),
                    installedModels = installed,
                )
                when (
                    val result = ImageLocalApiController.start(
                        context = activity.applicationContext,
                        port = requestedPort,
                        apiKey = key,
                        lanEnabled = lanEnabled,
                    )
                ) {
                    is ImageLocalApiController.StartResult.Started -> {
                        nextInfo = result.info
                        if (nextInfo.lanEnabled) {
                            endpoints = withContext(Dispatchers.IO) {
                                LocalNetworkAddress.findAllLanEndpoints(nextInfo.port)
                            }
                        }
                        if (!activity.isDestroyed && !activity.isFinishing) {
                            onRequestNotificationPermission()
                        }
                    }
                    is ImageLocalApiController.StartResult.Failed -> {
                        nextInfo = ImageLocalApiController.RunningInfo()
                        message = when (result.reason) {
                            ImageLocalApiController.FailureReason.INVALID_PORT ->
                                activity.getString(R.string.local_api_invalid_port)
                            ImageLocalApiController.FailureReason.PORT_COLLISION ->
                                activity.getString(
                                    R.string.image_api_port_collision,
                                    if (runningLlmPort > 0) runningLlmPort else configuredLlmPort,
                                )
                            ImageLocalApiController.FailureReason.NO_INSTALLED_MODEL ->
                                activity.getString(R.string.image_api_model_missing)
                            ImageLocalApiController.FailureReason.BIND_FAILED ->
                                activity.getString(R.string.image_api_start_failed, requestedPort)
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Image API start failed", e)
                nextInfo = ImageLocalApiController.RunningInfo()
                message = activity.getString(R.string.image_api_start_failed, requestedPort)
            } finally {
                imageApiBusy = false
                if (!activity.isDestroyed && !activity.isFinishing) {
                    renderImageApi(nextInfo, message = message, lanEndpoints = endpoints, installedModels = installed)
                }
            }
        }
    }

    private fun renderImageApi(
        info: ImageLocalApiController.RunningInfo,
        message: String? = null,
        starting: Boolean = false,
        lanEndpoints: List<LocalNetworkAddress.LanEndpoint> = imageApiLanEndpoints,
        installedModels: List<ModelInfo> = imageApiInstalledModels,
    ) {
        imageApiInfo = info
        imageApiLanEndpoints = lanEndpoints
        imageApiInstalledModels = installedModels

        val running = info.running && info.port > 0
        val lanBound = running && info.lanEnabled
        val lanIp = lanEndpoints.firstOrNull()?.host

        activity.findViewById<TextView>(R.id.image_api_model).text = when {
            installedModels.isEmpty() -> activity.getString(R.string.image_api_model_missing)
            !info.loadedModelId.isNullOrBlank() -> {
                val loadedName = installedModels.firstOrNull { it.id == info.loadedModelId }?.displayName
                    ?: info.loadedModelId
                activity.getString(R.string.image_api_model_loaded, loadedName, installedModels.size)
            }
            else -> {
                val defaultModel = ImageLocalApiController.resolveDefaultImageModelFrom(
                    activity.applicationContext,
                    installedModels,
                ) ?: installedModels.first()
                activity.getString(R.string.image_api_model_ready, defaultModel.displayName, installedModels.size)
            }
        }

        activity.findViewById<MaterialSwitch>(R.id.switch_image_api).apply {
            val checked = running || starting
            if (isChecked != checked) {
                updatingImageApiSwitch = true
                isChecked = checked
                updatingImageApiSwitch = false
            }
            isEnabled = !imageApiBusy
        }

        activity.findViewById<MaterialSwitch>(R.id.image_api_lan_switch).apply {
            val persistedLan = ModelPrefsStore.isImageApiLanEnabled(activity)
            if (isChecked != persistedLan) {
                updatingImageApiLanSwitch = true
                isChecked = persistedLan
                updatingImageApiLanSwitch = false
            }
            isEnabled = !imageApiBusy
        }

        activity.findViewById<View>(R.id.settings_image_api_dot)?.let { dot ->
            val dotColor = when {
                info.busy || starting -> activity.getColor(R.color.primary)
                running -> activity.getColor(R.color.welcome_chipset_supported)
                else -> activity.getColor(R.color.settings_dot_inactive)
            }
            ViewCompat.setBackgroundTintList(dot, ColorStateList.valueOf(dotColor))
        }

        activity.findViewById<TextView>(R.id.settings_image_api_state).apply {
            setText(
                when {
                    starting -> R.string.local_api_starting
                    info.busy -> R.string.image_api_busy
                    running -> R.string.local_api_running
                    else -> R.string.local_api_stopped
                }
            )
            val color = when {
                info.busy -> activity.getColor(R.color.primary)
                running -> activity.getColor(R.color.welcome_chipset_supported)
                else -> MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurfaceVariant)
            }
            setTextColor(color)
        }

        activity.findViewById<TextView>(R.id.image_api_status).apply {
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

        activity.findViewById<TextView>(R.id.image_api_address).apply {
            text = when {
                !running -> ""
                lanBound && lanEndpoints.isNotEmpty() -> {
                    val lines = lanEndpoints.map { ep ->
                        "${ep.kind.shortLabel}: ${ImageApiSnippetBuilder.formatGenerationsUrl(ep.url)}"
                    } + "${activity.getString(R.string.local_api_loopback_label)}: ${
                        ImageApiSnippetBuilder.formatGenerationsUrl(LocalNetworkAddress.formatLoopbackEndpoint(info.port))
                    }"
                    lines.joinToString("\n")
                }
                else -> ImageApiSnippetBuilder.formatGenerationsUrl(
                    LocalNetworkAddress.formatLoopbackEndpoint(info.port)
                )
            }
            isVisible = running
        }

        activity.findViewById<TextView>(R.id.image_api_connect_details).apply {
            if (running) {
                val portStr = info.port.toString()
                text = if (lanBound && !lanIp.isNullOrBlank()) {
                    activity.getString(R.string.image_api_connect_details_lan, lanIp, portStr)
                } else {
                    activity.getString(R.string.local_api_connect_details, portStr)
                }
            } else {
                isVisible = false
            }
        }

        activity.findViewById<View>(R.id.image_api_port_container).isVisible = !running
        activity.findViewById<View>(R.id.image_api_key_row).isVisible = !running
        activity.findViewById<View>(R.id.image_api_copy_address).isVisible = running
        activity.findViewById<View>(R.id.image_api_copy_curl).isVisible = running
        activity.findViewById<View>(R.id.image_api_connect_computer).isVisible = running
    }

    private companion object {
        private const val TAG = "ModelManagerActivity"
    }
}
