package com.mobiinfer.demo

import android.Manifest
import android.app.ActivityManager
import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.os.PersistableBundle
import android.util.Log
import android.view.View
import android.view.WindowManager
import android.widget.EditText
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.Toolbar
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.content.pm.PackageInfoCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import androidx.core.view.updatePadding
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import androidx.recyclerview.widget.SimpleItemAnimator
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.color.MaterialColors
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.slider.Slider
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Configuration page for both model families.
 *
 * A segmented switch at the top selects the family:
 *  - "Language": chat/VLM checkpoints plus their runtime settings (context
 *    size, memory budget, image scale, debug logs);
 *  - "Image": text-to-image checkpoints plus the generation parameters
 *    (size, steps, CFG, negative prompt) that used to live on a dedicated
 *    screen.
 *
 * Selection is shared with the home page. Models load on the first chat request
 * or when the user starts the local API.
 */
class ModelManagerActivity : AppCompatActivity() {

    private lateinit var recyclerModels: RecyclerView
    private lateinit var sliderImageScale: Slider
    private lateinit var tvImageScaleValue: TextView

    private lateinit var engine: LlamaEngine
    private lateinit var modelAdapter: ModelAdapter

    private var lastRunningModelId: String? = null
    private var pendingDownloadModelId: String? = null
    private var downloadPreflightInProgress = false
    private var diagnosticsExportInProgress = false
    private var refreshStatesJob: Job? = null
    private var localApiPort = 0
    private var localApiBindHost = LlamaEngine.LOCAL_API_BIND_LOOPBACK
    private var localApiLanEndpoints: List<LocalNetworkAddress.LanEndpoint> = emptyList()
    private var localApiBusy = false
    private var localApiStarting = false
    private var localApiStartingKey: String? = null
    private var updatingLocalApiLanSwitch = false
    private var updatingLocalApiThinkingSwitch = false
    private var imageApiInfo: ImageLocalApiController.RunningInfo = ImageLocalApiController.RunningInfo()
    private var imageApiLanEndpoints: List<LocalNetworkAddress.LanEndpoint> = emptyList()
    private var imageApiInstalledModels: List<ModelInfo> = emptyList()
    private var imageApiBusy = false
    private var updatingImageApiSwitch = false
    private var updatingImageApiLanSwitch = false
    private var imageApiKeyDialog: AlertDialog? = null
    private val residualAdapterJobs = HashMap<String, Job>()
    private val residualAdapterStates = HashMap<String, ResidualAdapterFamilyUi>()
    private var benchmarkJob: Job? = null
    private var benchmarkDialog: AlertDialog? = null
    private var logViewerDialog: AlertDialog? = null
    private var orphanedStorageDialog: AlertDialog? = null
    private var localApiConfigDialog: AlertDialog? = null
    private var latestOrphanedDirs: List<ModelStorage.OrphanedModelDir> = emptyList()
    private var orphanedCleanupInProgress = false

    // Which family the page is showing. Persisted so a return visit lands on
    // the same tab the user left.
    private var imageMode = false
    private var restoredStoredImageMode = false
    private var userToggledMode = false
    private var sliderImageWidth: Slider? = null
    private var sliderImageHeight: Slider? = null

    private val downloadNotificationPrompt = DownloadNotificationPrompt(this) { proceed ->
        val modelId = pendingDownloadModelId
        pendingDownloadModelId = null
        if (proceed) modelId?.let { startDownloadForModel(it) }
    }

    private var localApiNotificationPrompted = false
    private val localApiNotificationPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                if (::engine.isInitialized) {
                    engine.refreshLocalApiForegroundService(force = true)
                }
                ImageLocalApiController.refreshForegroundService(applicationContext)
            }
        }

    private val localeSync = LocaleSyncDelegate()

    override fun onConfigurationChanged(newConfig: android.content.res.Configuration) {
        super.onConfigurationChanged(newConfig)
        if (localeSync.onConfigurationChanged(this)) return
        updateWindowOrientation(newConfig)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        localeSync.onCreate(this)
        pendingDownloadModelId = savedInstanceState?.getString(KEY_PENDING_DOWNLOAD_MODEL_ID)
        setContentView(R.layout.activity_model_manager)
        updateWindowOrientation(resources.configuration)
        findViewById<AdaptiveColumnLayout>(R.id.model_manager_column).maxWidthDp = 720
        WindowCompat.setDecorFitsSystemWindows(window, false)
        @Suppress("DEPRECATION")
        run {
            val canvasColor = getColor(R.color.settings_canvas)
            window.statusBarColor = canvasColor
            window.navigationBarColor = canvasColor
        }
        val rootContent = findViewById<View>(android.R.id.content)
        ViewCompat.setOnApplyWindowInsetsListener(rootContent) { view, insets ->
            val systemBars = insets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout()
            )
            view.updatePadding(
                left = systemBars.left,
                top = systemBars.top,
                right = systemBars.right,
                bottom = systemBars.bottom
            )
            insets
        }

        val toolbar = findViewById<Toolbar>(R.id.toolbar)
        toolbar.setNavigationOnClickListener { finish() }
        updateBackendSubtitle(toolbar)

        val toggle = findViewById<MaterialButtonToggleGroup>(R.id.toggle_config_mode)
        // Stored preference + backend probe are authoritative; prevent View state
        // restoration from replaying a stale pre-probe LLM check on recreation.
        toggle.isSaveEnabled = false
        findViewById<View>(R.id.btn_mode_llm).isSaveEnabled = false
        findViewById<View>(R.id.btn_mode_image).isSaveEnabled = false
        toggle.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            val target = checkedId == R.id.btn_mode_image
            val probed = LlamaEngine.isBackendProbed()
            val npuSupported = probed && LlamaEngine.getActiveBackend().isHexagonNpu
            if (target && !npuSupported) {
                toggle.check(R.id.btn_mode_llm)
                if (probed) {
                    Toast.makeText(
                        this,
                        SettingsHintPolicy.stringRes(SettingsHintPolicy.resolveImageToolHint(false)),
                        Toast.LENGTH_SHORT,
                    ).show()
                }
                return@addOnButtonCheckedListener
            }
            if (target != imageMode) {
                userToggledMode = true
                imageMode = target
                applyMode(persist = true)
            }
        }

        recyclerModels = findViewById(R.id.recycler_models)
        sliderImageScale = findViewById(R.id.slider_image_scale)
        tvImageScaleValue = findViewById(R.id.tv_image_scale_value)

        engine = LlamaEngine.getInstance(applicationContext)

        setupLocalApiSettings()
        setupModelList()
        setupOrphanedModelStorage()
        setupVisionResolution()
        setupImageScale()
        setupMemoryBudget()
        setupElasticResize()
        setupDmaPacing()
        setupContextSize()
        setupSamplingTemperature()
        setupKvSnapshots()
        setupImageParameters()
        setupImageApiSettings()
        setupAdvancedAccordion()
        setupRuntimeLogs()
        setupDebugLogs()

        val probed = LlamaEngine.isBackendProbed()
        val npuSupported = probed && LlamaEngine.getActiveBackend().isHexagonNpu
        val forceImageTab = intent.getBooleanExtra(EXTRA_OPEN_IMAGE_TAB, false)
        imageMode = npuSupported && (forceImageTab || readStoredMode())
        restoredStoredImageMode = probed
        findViewById<View>(R.id.container_config_mode).visibility = if (probed) View.VISIBLE else View.GONE
        toggle.visibility = if (probed) View.VISIBLE else View.GONE
        findViewById<View>(R.id.btn_mode_image).alpha = if (npuSupported) 1f else 0.45f
        toggle.check(if (imageMode) R.id.btn_mode_image else R.id.btn_mode_llm)
        updateModeToggleStyles(imageMode)
        applyMode(persist = false)
        refreshImageToolSwitch()
        observeDownloads()
        observeBackendChanges(toolbar)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (intent.getBooleanExtra(EXTRA_OPEN_IMAGE_TAB, false) &&
            LlamaEngine.isBackendProbed() &&
            LlamaEngine.getActiveBackend().isHexagonNpu &&
            !imageMode
        ) {
            userToggledMode = true
            imageMode = true
            findViewById<MaterialButtonToggleGroup>(R.id.toggle_config_mode).check(R.id.btn_mode_image)
            applyMode(persist = true)
        }
    }

    private fun setupImageApiSettings() {
        val panel = findViewById<View>(R.id.settings_image_api_panel)
        val arrow = findViewById<View>(R.id.settings_image_api_arrow)
        val details = findViewById<View>(R.id.image_api_connect_details)
        val portField = findViewById<EditText>(R.id.image_api_port)
        val keyField = findViewById<EditText>(R.id.image_api_key)
        val apiSwitch = findViewById<MaterialSwitch>(R.id.switch_image_api)
        val lanSwitch = findViewById<MaterialSwitch>(R.id.image_api_lan_switch)

        arrow.rotation = if (panel.isVisible) 180f else 0f
        portField.setText(ModelPrefsStore.getImageApiPort(this).toString())

        updatingImageApiLanSwitch = true
        lanSwitch.isChecked = ModelPrefsStore.isImageApiLanEnabled(this)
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

        findViewById<View>(R.id.settings_image_api).setOnClickListener {
            panel.isVisible = !panel.isVisible
            arrow.rotation = if (panel.isVisible) 180f else 0f
            if (panel.isVisible) {
                refreshImageApi()
            }
        }

        findViewById<View>(R.id.image_api_generate_key).setOnClickListener {
            val generated = ImageLocalApiServer.generateSecureApiKey()
            keyField.setText(generated)
            keyField.setSelection(generated.length)
            Toast.makeText(this, R.string.image_api_key_generated, Toast.LENGTH_SHORT).show()
        }

        findViewById<View>(R.id.image_api_connect_computer).setOnClickListener {
            details.isVisible = !details.isVisible
        }

        findViewById<View>(R.id.image_api_copy_address).setOnClickListener {
            val baseUrl = primaryImageApiBaseUrl(imageApiInfo, imageApiLanEndpoints.firstOrNull()?.host)
            if (baseUrl.isNotEmpty()) {
                val fullUrl = ImageApiSnippetBuilder.formatGenerationsUrl(baseUrl)
                val copied = copyLocalApiTextToClipboard(
                    label = "Image API URL",
                    content = fullUrl,
                    sensitive = false,
                )
                Toast.makeText(
                    this,
                    if (copied) R.string.local_api_address_copied else R.string.local_api_config_copy_failed,
                    Toast.LENGTH_SHORT,
                ).show()
            }
        }

        findViewById<View>(R.id.image_api_copy_curl).setOnClickListener {
            onCopyImageApiCurlClicked()
        }

        findViewById<View>(R.id.image_api_view_logs).setOnClickListener {
            showRuntimeLogViewerDialog()
        }

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                ImageLocalApiController.runningInfoFlow.collect { info ->
                    if (!imageApiBusy) {
                        val endpoints = if (info.running && info.lanEnabled) {
                            withContext(Dispatchers.IO) { LocalNetworkAddress.findAllLanEndpoints(info.port) }
                        } else {
                            emptyList()
                        }
                        val installed = withContext(Dispatchers.IO) {
                            ImageLocalApiController.installedImageModels(applicationContext)
                        }
                        if (!imageApiBusy && !isDestroyed && !isFinishing) {
                            renderImageApi(info, lanEndpoints = endpoints, installedModels = installed)
                        }
                    }
                }
            }
        }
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

    private fun refreshImageApi() {
        if (imageApiBusy) return
        lifecycleScope.launch {
            val info = ImageLocalApiController.runningInfoFlow.value
            val (endpoints, installed) = withContext(Dispatchers.IO) {
                val lan = if (info.running && info.lanEnabled) {
                    LocalNetworkAddress.findAllLanEndpoints(info.port)
                } else {
                    emptyList()
                }
                lan to ImageLocalApiController.installedImageModels(applicationContext)
            }
            if (!imageApiBusy && !isDestroyed && !isFinishing) {
                renderImageApi(info, lanEndpoints = endpoints, installedModels = installed)
            }
        }
    }

    private fun onCopyImageApiCurlClicked() {
        if (isDestroyed || isFinishing || !imageApiInfo.running) return
        val baseUrl = primaryImageApiBaseUrl(imageApiInfo, imageApiLanEndpoints.firstOrNull()?.host)
        if (baseUrl.isEmpty()) return
        if (ImageLocalApiController.hasActiveApiKey()) {
            imageApiKeyDialog?.dismiss()
            val dialog = AlertDialog.Builder(this)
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
        if (isDestroyed || isFinishing) return
        val modelId = imageApiInfo.loadedModelId
            ?: ImageLocalApiController.resolveDefaultImageModelFrom(applicationContext, imageApiInstalledModels)?.id
            ?: ModelInfo.DEFAULT_IMAGE_MODEL_ID
        val authEnabled = ImageLocalApiController.hasActiveApiKey()
        val apiKey = if (includeRealApiKey && authEnabled) ImageLocalApiController.activeApiKey() else null
        val snippet = ImageApiSnippetBuilder.buildCurlCommand(
            ImageApiSnippetBuilder.Spec(
                baseUrl = baseUrl,
                modelId = modelId,
                authEnabled = authEnabled,
                apiKey = apiKey,
                includeRealApiKey = includeRealApiKey,
            )
        )
        val copied = copyLocalApiTextToClipboard(
            label = "Image API curl",
            content = snippet,
            sensitive = includeRealApiKey && authEnabled,
        )
        Toast.makeText(
            this,
            if (copied) R.string.image_api_curl_copied else R.string.local_api_config_copy_failed,
            Toast.LENGTH_SHORT,
        ).show()
    }

    private fun onImageApiLanToggled(enabled: Boolean) {
        if (imageApiBusy) return
        ModelPrefsStore.setImageApiLanEnabled(this, enabled)
        if (!imageApiInfo.running) {
            renderImageApi(imageApiInfo, lanEndpoints = emptyList(), installedModels = imageApiInstalledModels)
            return
        }
        imageApiBusy = true
        findViewById<MaterialSwitch>(R.id.switch_image_api).isEnabled = false
        findViewById<MaterialSwitch>(R.id.image_api_lan_switch).isEnabled = false
        val previousPort = imageApiInfo.port
        lifecycleScope.launch {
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
                when (val result = ImageLocalApiController.restartForLanChange(applicationContext, enabled)) {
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
                                getString(R.string.image_api_port_collision, previousPort)
                            ImageLocalApiController.FailureReason.NO_INSTALLED_MODEL ->
                                getString(R.string.image_api_model_missing)
                            else -> getString(R.string.image_api_start_failed, previousPort)
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to restart Image API after LAN toggle", e)
                nextInfo = ImageLocalApiController.runningInfoFlow.value
                message = getString(R.string.image_api_start_failed, previousPort)
            } finally {
                imageApiBusy = false
                if (!isDestroyed && !isFinishing) {
                    renderImageApi(nextInfo, message = message, lanEndpoints = endpoints, installedModels = imageApiInstalledModels)
                }
            }
        }
    }

    private fun onImageApiSwitchToggled(enabled: Boolean) {
        if (imageApiBusy) return
        if (!enabled) {
            imageApiBusy = true
            findViewById<MaterialSwitch>(R.id.switch_image_api).isEnabled = false
            findViewById<MaterialSwitch>(R.id.image_api_lan_switch).isEnabled = false
            lifecycleScope.launch {
                try {
                    withContext(Dispatchers.IO) {
                        ImageLocalApiController.stop(applicationContext, releaseEngine = true)
                    }
                    if (!isDestroyed && !isFinishing) {
                        Toast.makeText(this@ModelManagerActivity, R.string.image_api_stopped_toast, Toast.LENGTH_SHORT).show()
                    }
                } finally {
                    imageApiBusy = false
                    if (!isDestroyed && !isFinishing) {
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
        val panel = findViewById<View>(R.id.settings_image_api_panel)
        if (!panel.isVisible) {
            panel.isVisible = true
            findViewById<View>(R.id.settings_image_api_arrow).rotation = 180f
        }

        imageApiBusy = true
        val portField = findViewById<EditText>(R.id.image_api_port)
        val keyField = findViewById<EditText>(R.id.image_api_key)
        val portInput = portField.text.toString()
        val key = keyField.text.toString()
        ViewCompat.getWindowInsetsController(keyField)?.hide(WindowInsetsCompat.Type.ime())
        findViewById<MaterialSwitch>(R.id.switch_image_api).isEnabled = false
        findViewById<MaterialSwitch>(R.id.image_api_lan_switch).isEnabled = false

        lifecycleScope.launch {
            var nextInfo = ImageLocalApiController.runningInfoFlow.value
            var endpoints: List<LocalNetworkAddress.LanEndpoint> = emptyList()
            var installed = imageApiInstalledModels
            var message: String? = null
            var requestedPort = ModelPrefsStore.getImageApiPort(this@ModelManagerActivity)
            try {
                val configuredLlmPort = ModelPrefsStore.getLocalApiPort(this@ModelManagerActivity)
                val runningLlmPort = engine.localApiPortFlow.value
                val checkConfigured = ModelPrefsStore.validateImageApiPort(portInput, configuredLlmPort)
                when (checkConfigured.status) {
                    ModelPrefsStore.ImageApiPortValidation.INVALID_RANGE -> {
                        message = getString(R.string.local_api_invalid_port)
                        return@launch
                    }
                    ModelPrefsStore.ImageApiPortValidation.COLLIDES_WITH_LLM -> {
                        message = getString(R.string.image_api_port_collision, configuredLlmPort)
                        return@launch
                    }
                    ModelPrefsStore.ImageApiPortValidation.VALID -> {
                        val candidate = checkConfigured.port!!
                        if (runningLlmPort > 0 && candidate == runningLlmPort) {
                            message = getString(R.string.image_api_port_collision, runningLlmPort)
                            return@launch
                        }
                        requestedPort = candidate
                    }
                }

                ModelPrefsStore.setImageApiPort(this@ModelManagerActivity, requestedPort, runningLlmPort)
                portField.setText(requestedPort.toString())

                installed = withContext(Dispatchers.IO) {
                    ImageLocalApiController.installedImageModels(applicationContext)
                }
                if (installed.isEmpty()) {
                    message = getString(R.string.image_api_model_missing)
                    return@launch
                }

                val lanEnabled = ModelPrefsStore.isImageApiLanEnabled(this@ModelManagerActivity)
                renderImageApi(
                    ImageLocalApiController.RunningInfo(),
                    starting = true,
                    lanEndpoints = emptyList(),
                    installedModels = installed,
                )
                when (
                    val result = ImageLocalApiController.start(
                        context = applicationContext,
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
                        if (!isDestroyed && !isFinishing) {
                            maybeRequestLocalApiNotificationPermission()
                        }
                    }
                    is ImageLocalApiController.StartResult.Failed -> {
                        nextInfo = ImageLocalApiController.RunningInfo()
                        message = when (result.reason) {
                            ImageLocalApiController.FailureReason.INVALID_PORT ->
                                getString(R.string.local_api_invalid_port)
                            ImageLocalApiController.FailureReason.PORT_COLLISION ->
                                getString(
                                    R.string.image_api_port_collision,
                                    if (runningLlmPort > 0) runningLlmPort else configuredLlmPort,
                                )
                            ImageLocalApiController.FailureReason.NO_INSTALLED_MODEL ->
                                getString(R.string.image_api_model_missing)
                            ImageLocalApiController.FailureReason.BIND_FAILED ->
                                getString(R.string.image_api_start_failed, requestedPort)
                        }
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Image API start failed", e)
                nextInfo = ImageLocalApiController.RunningInfo()
                message = getString(R.string.image_api_start_failed, requestedPort)
            } finally {
                imageApiBusy = false
                if (!isDestroyed && !isFinishing) {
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

        findViewById<TextView>(R.id.image_api_model).text = when {
            installedModels.isEmpty() -> getString(R.string.image_api_model_missing)
            !info.loadedModelId.isNullOrBlank() -> {
                val loadedName = installedModels.firstOrNull { it.id == info.loadedModelId }?.displayName
                    ?: info.loadedModelId
                getString(R.string.image_api_model_loaded, loadedName, installedModels.size)
            }
            else -> {
                val defaultModel = ImageLocalApiController.resolveDefaultImageModelFrom(
                    applicationContext,
                    installedModels,
                ) ?: installedModels.first()
                getString(R.string.image_api_model_ready, defaultModel.displayName, installedModels.size)
            }
        }

        findViewById<MaterialSwitch>(R.id.switch_image_api).apply {
            val checked = running || starting
            if (isChecked != checked) {
                updatingImageApiSwitch = true
                isChecked = checked
                updatingImageApiSwitch = false
            }
            isEnabled = !imageApiBusy
        }

        findViewById<MaterialSwitch>(R.id.image_api_lan_switch).apply {
            val persistedLan = ModelPrefsStore.isImageApiLanEnabled(this@ModelManagerActivity)
            if (isChecked != persistedLan) {
                updatingImageApiLanSwitch = true
                isChecked = persistedLan
                updatingImageApiLanSwitch = false
            }
            isEnabled = !imageApiBusy
        }

        findViewById<View>(R.id.settings_image_api_dot)?.let { dot ->
            val dotColor = when {
                info.busy || starting -> getColor(R.color.primary)
                running -> getColor(R.color.welcome_chipset_supported)
                else -> getColor(R.color.settings_dot_inactive)
            }
            ViewCompat.setBackgroundTintList(dot, ColorStateList.valueOf(dotColor))
        }

        findViewById<TextView>(R.id.settings_image_api_state).apply {
            setText(
                when {
                    starting -> R.string.local_api_starting
                    info.busy -> R.string.image_api_busy
                    running -> R.string.local_api_running
                    else -> R.string.local_api_stopped
                }
            )
            val color = when {
                info.busy -> getColor(R.color.primary)
                running -> getColor(R.color.welcome_chipset_supported)
                else -> MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurfaceVariant)
            }
            setTextColor(color)
        }

        findViewById<TextView>(R.id.image_api_status).apply {
            val error = if (starting) null else message
            isVisible = error != null || running
            if (isVisible) {
                text = when {
                    error != null -> error
                    lanBound && !lanIp.isNullOrBlank() -> getString(R.string.local_api_scope_lan)
                    lanBound -> getString(R.string.local_api_scope_lan_no_ip)
                    else -> getString(R.string.local_api_scope)
                }
            }
            val color = when {
                error != null -> MaterialColors.getColor(this, com.google.android.material.R.attr.colorError)
                lanBound -> getColor(R.color.local_api_lan_warning)
                else -> MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurfaceVariant)
            }
            setTextColor(color)
        }

        findViewById<TextView>(R.id.image_api_address).apply {
            text = when {
                !running -> ""
                lanBound && lanEndpoints.isNotEmpty() -> {
                    val lines = lanEndpoints.map { ep ->
                        "${ep.kind.shortLabel}: ${ImageApiSnippetBuilder.formatGenerationsUrl(ep.url)}"
                    } + "${getString(R.string.local_api_loopback_label)}: ${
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

        findViewById<TextView>(R.id.image_api_connect_details).apply {
            if (running) {
                val portStr = info.port.toString()
                text = if (lanBound && !lanIp.isNullOrBlank()) {
                    getString(R.string.image_api_connect_details_lan, lanIp, portStr)
                } else {
                    getString(R.string.local_api_connect_details, portStr)
                }
            } else {
                isVisible = false
            }
        }

        findViewById<View>(R.id.image_api_port_container).isVisible = !running
        findViewById<View>(R.id.image_api_key_row).isVisible = !running
        findViewById<View>(R.id.image_api_copy_address).isVisible = running
        findViewById<View>(R.id.image_api_copy_curl).isVisible = running
        findViewById<View>(R.id.image_api_connect_computer).isVisible = running
    }

    private fun setupLocalApiSettings() {
        val panel = findViewById<View>(R.id.settings_local_api_panel)
        val details = findViewById<View>(R.id.local_api_connect_details)
        val portField = findViewById<EditText>(R.id.local_api_port)
        val keyField = findViewById<EditText>(R.id.local_api_key)
        val lanSwitch = findViewById<MaterialSwitch>(R.id.local_api_lan_switch)
        val thinkingSwitch = findViewById<MaterialSwitch>(R.id.local_api_thinking_switch)
        portField.setText(LlamaEngine.getLocalApiPort(this).toString())
        keyField.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: android.text.Editable?) {
                updateLocalApiLanWarningHint()
            }
        })
        updateLocalApiLanWarningHint()
        updatingLocalApiLanSwitch = true
        lanSwitch.isChecked = LlamaEngine.isLocalApiLanEnabled(this)
        updatingLocalApiLanSwitch = false
        lanSwitch.setOnCheckedChangeListener { _, enabled ->
            if (!updatingLocalApiLanSwitch) {
                onLocalApiLanToggled(enabled)
            }
        }
        updatingLocalApiThinkingSwitch = true
        thinkingSwitch.isChecked = LlamaEngine.getEnableThinking(this)
        updatingLocalApiThinkingSwitch = false
        thinkingSwitch.setOnCheckedChangeListener { _, enabled ->
            if (!updatingLocalApiThinkingSwitch) {
                engine.setEnableThinking(enabled)
                RuntimeLogBuffer.log("local-api", "Thinking mode set to $enabled")
            }
        }

        findViewById<View>(R.id.settings_local_api).setOnClickListener {
            panel.isVisible = !panel.isVisible
            findViewById<View>(R.id.settings_local_api_arrow).rotation = if (panel.isVisible) 180f else 0f
            if (panel.isVisible) {
                refreshLocalApi()
            } else {
                refreshKvSnapshotStats()
            }
        }
        findViewById<View>(R.id.local_api_connect_computer).setOnClickListener {
            details.isVisible = !details.isVisible
        }
        findViewById<View>(R.id.local_api_copy_address).setOnClickListener {
            val address = primaryLocalApiAddress(
                localApiPort,
                localApiBindHost,
                localApiLanEndpoints.firstOrNull()?.host,
            )
            if (address.isNotEmpty()) {
                val copied = copyLocalApiTextToClipboard(label = "Base URL", content = address, sensitive = false)
                Toast.makeText(
                    this,
                    if (copied) R.string.local_api_address_copied else R.string.local_api_config_copy_failed,
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
        findViewById<View>(R.id.local_api_copy_config).setOnClickListener {
            showLocalApiConfigCopyDialog()
        }
        findViewById<View>(R.id.local_api_action).setOnClickListener { toggleLocalApi() }
        findViewById<View>(R.id.local_api_view_logs).setOnClickListener { showRuntimeLogViewerDialog() }

        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                engine.state.collect { refreshLocalApi() }
            }
        }
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                combine(engine.localApiPortFlow, engine.localApiBindHostFlow) { port, host ->
                    port to host
                }.collect { (port, host) ->
                    if (!localApiBusy) {
                        val lanEndpoints = discoverLanEndpointsIfNeeded(port, host)
                        if (!localApiBusy) renderLocalApi(port, bindHost = host, lanEndpoints = lanEndpoints)
                    }
                }
            }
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
        if (isDestroyed || isFinishing || localApiPort <= 0) return
        val baseUrl = primaryLocalApiAddress(
            localApiPort,
            localApiBindHost,
            localApiLanEndpoints.firstOrNull()?.host,
        )
        if (baseUrl.isEmpty()) return

        val presets = listOf(
            LocalApiSnippetBuilder.ClientPreset.OPENCODE to getString(R.string.local_api_preset_opencode),
            LocalApiSnippetBuilder.ClientPreset.OPENAI_COMPATIBLE to getString(R.string.local_api_preset_openai_compat),
            LocalApiSnippetBuilder.ClientPreset.CURL to getString(R.string.local_api_preset_curl),
        )

        localApiConfigDialog?.dismiss()
        val pickerDialog = AlertDialog.Builder(this)
            .setTitle(R.string.local_api_copy_config_title)
            .setItems(presets.map { it.second }.toTypedArray()) { dialog, which ->
                dialog.dismiss()
                val (preset, label) = presets[which]
                if (engine.hasActiveLocalApiKey()) {
                    showLocalApiKeyIncludeDialog(preset, label, baseUrl)
                } else {
                    copyLocalApiSnippet(preset, label, baseUrl, includeRealApiKey = false)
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
        if (isDestroyed || isFinishing) return
        localApiConfigDialog?.dismiss()
        val confirmDialog = AlertDialog.Builder(this)
            .setTitle(R.string.local_api_copy_key_confirm_title)
            .setMessage(R.string.local_api_copy_key_confirm_message)
            .setPositiveButton(R.string.local_api_copy_with_placeholder) { _, _ ->
                copyLocalApiSnippet(preset, presetLabel, baseUrl, includeRealApiKey = false)
            }
            .setNeutralButton(R.string.local_api_copy_with_real_key) { _, _ ->
                copyLocalApiSnippet(preset, presetLabel, baseUrl, includeRealApiKey = true)
            }
            .setNegativeButton(R.string.cancel, null)
            .create()
        confirmDialog.setOnDismissListener {
            if (localApiConfigDialog === confirmDialog) localApiConfigDialog = null
        }
        localApiConfigDialog = confirmDialog
        confirmDialog.show()
    }

    private fun copyLocalApiSnippet(
        preset: LocalApiSnippetBuilder.ClientPreset,
        presetLabel: String,
        baseUrl: String,
        includeRealApiKey: Boolean,
    ) {
        if (isDestroyed || isFinishing) return
        val model = LlamaEngine.resolveLoadedOrSelectedModel(this)
        val modelId = LlamaEngine.loadedModelId ?: model.id
        val authEnabled = engine.hasActiveLocalApiKey()
        val apiKey = if (includeRealApiKey && authEnabled) engine.activeLocalApiKey() else null
        val spec = LocalApiSnippetBuilder.ConfigSpec(
            baseUrl = baseUrl,
            modelId = modelId,
            modelDisplayName = model.displayName,
            supportsThinking = model.supportsThinking && LlamaEngine.getEnableThinking(this),
            contextLimit = LlamaEngine.getContextSize(applicationContext),
            authEnabled = authEnabled,
            apiKey = apiKey,
            includeRealApiKey = includeRealApiKey,
        )
        val snippet = LocalApiSnippetBuilder.buildSnippet(preset, spec)
        val copied = copyLocalApiTextToClipboard(
            label = "MobiInfer $presetLabel",
            content = snippet,
            sensitive = includeRealApiKey && authEnabled,
        )
        Toast.makeText(
            this,
            if (copied) getString(R.string.local_api_config_copied, presetLabel)
            else getString(R.string.local_api_config_copy_failed),
            Toast.LENGTH_SHORT,
        ).show()
    }

    private fun copyLocalApiTextToClipboard(
        label: String,
        content: String,
        sensitive: Boolean,
    ): Boolean {
        val clipboard = getSystemService(ClipboardManager::class.java) ?: return false
        val (safeText, _) = ConversationMarkdownExporter.clampForBinderClipboard(
            markdown = content,
            truncatedNotice = getString(R.string.export_chat_truncated_notice),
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
            Log.w(TAG, "Clipboard copy failed for Local API snippet", e)
            false
        }
    }

    private fun refreshLocalApi() {
        if (localApiBusy) return
        lifecycleScope.launch {
            val port = engine.localApiPort()
            val bindHost = engine.localApiBindHostFlow.value
            val lanEndpoints = discoverLanEndpointsIfNeeded(port, bindHost)
            if (!localApiBusy) renderLocalApi(port, bindHost = bindHost, lanEndpoints = lanEndpoints)
        }
    }

    private fun onLocalApiLanToggled(enabled: Boolean) {
        if (localApiBusy) return
        LlamaEngine.setLocalApiLanEnabled(this, enabled)
        if (localApiPort <= 0) {
            renderLocalApi(0, bindHost = LlamaEngine.localApiBindHost(enabled), lanEndpoints = emptyList())
            return
        }
        localApiBusy = true
        localApiStartingKey = if (engine.hasActiveLocalApiKey()) "set" else null
        findViewById<View>(R.id.local_api_action).isEnabled = false
        findViewById<EditText>(R.id.local_api_port).isEnabled = false
        findViewById<EditText>(R.id.local_api_key).isEnabled = false
        findViewById<MaterialSwitch>(R.id.local_api_lan_switch).isEnabled = false
        findViewById<MaterialSwitch>(R.id.local_api_thinking_switch).isEnabled = false
        val previousPort = localApiPort
        lifecycleScope.launch {
            var port = 0
            var bindHost = LlamaEngine.localApiBindHost(enabled)
            var lanEndpoints: List<LocalNetworkAddress.LanEndpoint> = emptyList()
            var message: String? = null
            try {
                renderLocalApi(0, starting = true, bindHost = bindHost, lanEndpoints = emptyList())
                port = engine.restartLocalApiForLanChange(enabled)
                bindHost = engine.localApiBindHostFlow.value
                if (port > 0) {
                    lanEndpoints = discoverLanEndpointsIfNeeded(port, bindHost)
                } else {
                    message = getString(R.string.local_api_start_failed, previousPort)
                    if (port < 0) port = 0
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to restart local API after LAN toggle", e)
                message = getString(R.string.local_api_start_failed, previousPort)
                port = 0
            } finally {
                localApiBusy = false
                localApiStartingKey = null
                if (!isDestroyed && !isFinishing) {
                    renderLocalApi(port, message, bindHost = bindHost, lanEndpoints = lanEndpoints)
                    if (port == 0) {
                        refreshKvSnapshotStats()
                    }
                }
            }
        }
    }

    private fun renderLocalApi(
        port: Int,
        message: String? = null,
        starting: Boolean = false,
        bindHost: String = localApiBindHost,
        lanEndpoints: List<LocalNetworkAddress.LanEndpoint> = localApiLanEndpoints,
    ) {
        localApiPort = port
        localApiStarting = starting
        localApiBindHost = bindHost
        localApiLanEndpoints = lanEndpoints
        val lanIp = lanEndpoints.firstOrNull()?.host
        val running = port > 0
        val lanBound = running && bindHost == LlamaEngine.LOCAL_API_BIND_LAN
        val model = LlamaEngine.getSelectedModel(this)
        findViewById<TextView>(R.id.local_api_model).text = model.displayName
        findViewById<View>(R.id.local_api_thinking_row).isVisible = model.supportsThinking
        findViewById<MaterialSwitch>(R.id.local_api_thinking_switch).apply {
            val persistedThinking = LlamaEngine.getEnableThinking(this@ModelManagerActivity)
            if (isChecked != persistedThinking) {
                updatingLocalApiThinkingSwitch = true
                isChecked = persistedThinking
                updatingLocalApiThinkingSwitch = false
            }
            isEnabled = !localApiBusy
        }
        findViewById<MaterialSwitch>(R.id.local_api_lan_switch).apply {
            val persistedLan = LlamaEngine.isLocalApiLanEnabled(this@ModelManagerActivity)
            if (isChecked != persistedLan) {
                updatingLocalApiLanSwitch = true
                isChecked = persistedLan
                updatingLocalApiLanSwitch = false
            }
            isEnabled = !localApiBusy
        }
        findViewById<View>(R.id.settings_local_api_dot)?.let { dot ->
            val dotColor = when {
                running -> getColor(R.color.welcome_chipset_supported)
                starting -> getColor(R.color.primary)
                else -> getColor(R.color.settings_dot_inactive)
            }
            ViewCompat.setBackgroundTintList(dot, ColorStateList.valueOf(dotColor))
        }
        findViewById<TextView>(R.id.settings_local_api_state).apply {
            setText(
                when {
                    starting -> R.string.local_api_starting
                    running -> R.string.local_api_running
                    else -> R.string.local_api_stopped
                }
            )
            val color = if (running) {
                getColor(R.color.welcome_chipset_supported)
            } else {
                MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurfaceVariant)
            }
            setTextColor(color)
        }
        findViewById<TextView>(R.id.local_api_status).apply {
            val error = if (starting) null else message
            isVisible = error != null || running
            if (isVisible) {
                text = when {
                    error != null -> error
                    lanBound && !lanIp.isNullOrBlank() -> getString(R.string.local_api_scope_lan)
                    lanBound -> getString(R.string.local_api_scope_lan_no_ip)
                    else -> getString(R.string.local_api_scope)
                }
            }
            val color = when {
                error != null -> MaterialColors.getColor(this, com.google.android.material.R.attr.colorError)
                lanBound -> getColor(R.color.local_api_lan_warning)
                else -> MaterialColors.getColor(this, com.google.android.material.R.attr.colorOnSurfaceVariant)
            }
            setTextColor(color)
        }
        findViewById<TextView>(R.id.local_api_address).apply {
            text = when {
                !running -> ""
                lanBound && lanEndpoints.isNotEmpty() -> {
                    val lines = lanEndpoints.map { it.labeledUrl } +
                        "${getString(R.string.local_api_loopback_label)}: ${LocalNetworkAddress.formatLoopbackEndpoint(port)}"
                    lines.joinToString("\n")
                }
                else -> LocalNetworkAddress.formatLoopbackEndpoint(port)
            }
            isVisible = running
        }
        findViewById<TextView>(R.id.local_api_connect_details).apply {
            if (running) {
                val portStr = port.toString()
                text = if (lanBound && !lanIp.isNullOrBlank()) {
                    getString(R.string.local_api_connect_details_lan, lanIp, portStr)
                } else {
                    getString(R.string.local_api_connect_details, portStr)
                }
            } else {
                isVisible = false
            }
        }
        val fieldsEditable = !running && !starting && !localApiBusy
        findViewById<View>(R.id.local_api_port_container).isVisible = !running
        findViewById<View>(R.id.local_api_key_container).isVisible = !running
        findViewById<EditText>(R.id.local_api_port).isEnabled = fieldsEditable
        findViewById<EditText>(R.id.local_api_key).isEnabled = fieldsEditable
        findViewById<View>(R.id.local_api_connect_computer).isVisible = running
        findViewById<View>(R.id.local_api_copy_address).isVisible = running
        findViewById<View>(R.id.local_api_copy_config).isVisible = running
        findViewById<MaterialButton>(R.id.local_api_action).apply {
            setText(if (running) R.string.local_api_stop else R.string.local_api_start)
            isEnabled = !localApiBusy
        }
        updateLocalApiLanWarningHint(running = running, starting = starting)
    }

    private fun updateLocalApiLanWarningHint(
        running: Boolean = localApiPort > 0,
        starting: Boolean = localApiStarting,
    ) {
        val warningView = findViewById<TextView?>(R.id.local_api_lan_warning) ?: return
        val activeKey = when {
            starting -> localApiStartingKey
            running -> if (engine.hasActiveLocalApiKey()) "set" else null
            else -> findViewById<EditText?>(R.id.local_api_key)?.text?.toString()
        }
        val hint = SettingsHintPolicy.resolveLocalApiLanWarning(activeKey)
        warningView.setText(SettingsHintPolicy.stringRes(hint))
    }

    private fun toggleLocalApi() {
        if (localApiBusy) return
        localApiBusy = true
        val portField = findViewById<EditText>(R.id.local_api_port)
        val keyField = findViewById<EditText>(R.id.local_api_key)
        val portInput = portField.text.toString()
        val key = keyField.text.toString()
        localApiStartingKey = key.trim().takeIf { it.isNotEmpty() }
        ViewCompat.getWindowInsetsController(keyField)?.hide(WindowInsetsCompat.Type.ime())
        portField.isEnabled = false
        keyField.isEnabled = false
        findViewById<View>(R.id.local_api_action).isEnabled = false
        findViewById<MaterialSwitch>(R.id.local_api_lan_switch).isEnabled = false
        findViewById<MaterialSwitch>(R.id.local_api_thinking_switch).isEnabled = false
        lifecycleScope.launch {
            var port = localApiPort
            var bindHost = localApiBindHost
            var lanEndpoints = localApiLanEndpoints
            var message: String? = null
            var requestedPort = LlamaEngine.getLocalApiPort(this@ModelManagerActivity)
            try {
                port = engine.localApiPort()
                if (port > 0) {
                    engine.stopLocalApi()
                    port = 0
                    bindHost = LlamaEngine.LOCAL_API_BIND_LOOPBACK
                    lanEndpoints = emptyList()
                    return@launch
                }
                val parsedPort = LlamaEngine.parseValidLocalApiPort(portInput)
                if (parsedPort == null) {
                    message = getString(R.string.local_api_invalid_port)
                    return@launch
                }
                val runningImageInfo = ImageLocalApiController.runningInfoFlow.value
                val runningImagePort = if (runningImageInfo.running) runningImageInfo.port else 0
                val configuredImagePort = ModelPrefsStore.getImageApiPort(this@ModelManagerActivity)
                val conflictPort = ModelPrefsStore.llmPortConflictsWithImageApi(
                    candidateLlmPort = parsedPort,
                    configuredImagePort = configuredImagePort,
                    runningImagePort = runningImagePort,
                )
                if (conflictPort != null) {
                    message = getString(R.string.local_api_port_collision, conflictPort)
                    return@launch
                }
                requestedPort = parsedPort
                LlamaEngine.setLocalApiPort(this@ModelManagerActivity, requestedPort)
                portField.setText(requestedPort.toString())

                LlamaEngine.awaitBackendProbed()
                val model = LlamaEngine.getSelectedModel(this@ModelManagerActivity)
                if (model.expertsDirectory == null || !LlamaEngine.getActiveBackend().isHexagonNpu) {
                    message = getString(R.string.local_api_unsupported)
                    return@launch
                }
                if (!withContext(Dispatchers.IO) { LlamaEngine.modelsExist(applicationContext, model) }) {
                    message = getString(R.string.local_api_model_missing)
                    return@launch
                }
                val lanEnabled = LlamaEngine.isLocalApiLanEnabled(this@ModelManagerActivity)
                bindHost = LlamaEngine.localApiBindHost(lanEnabled)
                renderLocalApi(0, starting = true, bindHost = bindHost, lanEndpoints = emptyList())
                message = getString(R.string.local_api_load_failed)
                engine.prepareLocalApiModel(model)
                message = getString(R.string.local_api_start_failed, requestedPort)
                port = engine.startLocalApi(requestedPort, key, lanEnabled = lanEnabled)
                bindHost = engine.localApiBindHostFlow.value
                lanEndpoints = discoverLanEndpointsIfNeeded(port, bindHost)
                if (port > 0 && !isDestroyed && !isFinishing) {
                    maybeRequestLocalApiNotificationPermission()
                }
                message = when {
                    port > 0 -> null
                    port == LlamaEngine.LOCAL_API_ERR_INVALID_PORT -> getString(R.string.local_api_invalid_port)
                    port == LlamaEngine.LOCAL_API_ERR_UNSUPPORTED -> getString(R.string.local_api_unsupported)
                    else -> getString(R.string.local_api_start_failed, requestedPort)
                }
                if (port < 0) port = 0
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Local API settings operation failed", e)
                if (message == null) message = getString(R.string.local_api_start_failed, requestedPort)
                if (port < 0) port = 0
            } finally {
                localApiBusy = false
                localApiStartingKey = null
                if (!isDestroyed && !isFinishing) {
                    renderLocalApi(port, message, bindHost = bindHost, lanEndpoints = lanEndpoints)
                    if (port == 0) {
                        refreshKvSnapshotStats()
                    }
                }
            }
        }
    }

    private fun maybeRequestLocalApiNotificationPermission() {
        val granted = Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU ||
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) ==
                PackageManager.PERMISSION_GRANTED
        if (!LocalApiForegroundPolicy.shouldRequestNotificationPermission(
                sdkInt = Build.VERSION.SDK_INT,
                alreadyGranted = granted,
                alreadyPromptedThisSession = localApiNotificationPrompted,
            )
        ) {
            return
        }
        localApiNotificationPrompted = true
        try {
            localApiNotificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
        } catch (e: Exception) {
            Log.w(TAG, "Unable to request POST_NOTIFICATIONS for Local API: ${e.message}")
        }
    }

    private fun updateBackendSubtitle(toolbar: Toolbar) {
        val desc = if (LlamaEngine.loadedModelId != null) {
            LlamaEngine.getLoadedBackendDescription()
        } else {
            LlamaEngine.getActiveBackendDescription()
        }
        if (desc.isNotBlank()) {
            toolbar.subtitle = desc
        }
    }

    private fun refreshImageToolSwitch() {
        val toolSwitch = findViewById<MaterialSwitch?>(R.id.switch_image_tool) ?: return
        val npuSupported = LlamaEngine.isBackendProbed() && LlamaEngine.getActiveBackend().isHexagonNpu
        toolSwitch.isEnabled = npuSupported
        toolSwitch.isChecked = LlamaEngine.isImageToolEnabled(this)
        findViewById<TextView?>(R.id.tv_image_tool_description)?.setText(
            SettingsHintPolicy.stringRes(SettingsHintPolicy.resolveImageToolHint(npuSupported))
        )
    }

    private fun updateImageModeAvailability() {
        val probed = LlamaEngine.isBackendProbed()
        val npuSupported = probed && LlamaEngine.getActiveBackend().isHexagonNpu
        val toggle = findViewById<MaterialButtonToggleGroup>(R.id.toggle_config_mode)
        findViewById<View>(R.id.container_config_mode).visibility = if (probed) View.VISIBLE else View.GONE
        toggle.visibility = if (probed) View.VISIBLE else View.GONE
        findViewById<View>(R.id.btn_mode_image).alpha = if (npuSupported) 1f else 0.45f
        if (probed && !restoredStoredImageMode) {
            restoredStoredImageMode = true
            val wantImageTab = intent.getBooleanExtra(EXTRA_OPEN_IMAGE_TAB, false) || readStoredMode()
            if (npuSupported && !userToggledMode && wantImageTab && !imageMode) {
                imageMode = true
                toggle.check(R.id.btn_mode_image)
                applyMode(persist = false)
            }
        }
        if (!npuSupported && imageMode) {
            imageMode = false
            toggle.check(R.id.btn_mode_llm)
            applyMode(persist = probed)
        }
        updateModeToggleStyles(imageMode)
        refreshImageToolSwitch()
    }

    private fun observeBackendChanges(toolbar: Toolbar) {
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                LlamaEngine.activeBackendFlow.collect {
                    updateBackendSubtitle(toolbar)
                    updateImageModeAvailability()
                    setupModelList()
                    updateMemoryBudgetVisibility()
                    refreshStates()
                }
            }
        }
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                LlamaEngine.backendProbedFlow.collect {
                    updateBackendSubtitle(toolbar)
                    updateImageModeAvailability()
                    setupModelList()
                    updateMemoryBudgetVisibility()
                    refreshStates()
                }
            }
        }
    }

    private fun setupRuntimeLogs() {
        findViewById<MaterialButton>(R.id.btn_view_runtime_logs).setOnClickListener {
            showRuntimeLogViewerDialog()
        }
        findViewById<MaterialButton>(R.id.btn_run_benchmark).setOnClickListener {
            onRunBenchmarkClicked()
        }
        findViewById<MaterialButton>(R.id.btn_export_diagnostics).setOnClickListener {
            exportDiagnosticsReport()
        }
        findViewById<MaterialButton>(R.id.btn_clean_incomplete_downloads).setOnClickListener {
            onCleanIncompleteDownloadsClicked()
        }
    }

    private fun onCleanIncompleteDownloadsClicked() {
        if (isDestroyed || isFinishing) return
        if (ModelStorage.isAnyDownloadActive()) {
            Toast.makeText(this, R.string.clean_incomplete_downloads_busy, Toast.LENGTH_SHORT).show()
            return
        }
        val btn = findViewById<MaterialButton>(R.id.btn_clean_incomplete_downloads)
        btn.isEnabled = false
        lifecycleScope.launch {
            val stats = try {
                withContext(Dispatchers.IO) {
                    ModelStorage.scanIncompleteDownloads(applicationContext)
                }
            } finally {
                if (!isDestroyed && !isFinishing) {
                    btn.isEnabled = true
                }
            }
            if (isDestroyed || isFinishing) return@launch
            if (!stats.hasFiles) {
                Toast.makeText(this@ModelManagerActivity, R.string.clean_incomplete_downloads_empty, Toast.LENGTH_SHORT).show()
                return@launch
            }
            AlertDialog.Builder(this@ModelManagerActivity)
                .setTitle(R.string.clean_incomplete_downloads_confirm_title)
                .setMessage(
                    getString(
                        R.string.clean_incomplete_downloads_confirm_message,
                        stats.fileCount,
                        StoragePreflight.formatStorageSize(stats.totalBytes)
                    )
                )
                .setPositiveButton(R.string.confirm) { _, _ ->
                    if (ModelStorage.isAnyDownloadActive()) {
                        Toast.makeText(
                            this@ModelManagerActivity,
                            R.string.clean_incomplete_downloads_busy,
                            Toast.LENGTH_SHORT
                        ).show()
                        return@setPositiveButton
                    }
                    btn.isEnabled = false
                    lifecycleScope.launch {
                        val result = try {
                            withContext(Dispatchers.IO) {
                                ModelStorage.cleanIncompleteDownloads(
                                    applicationContext,
                                    isDownloadActive = ModelStorage.isAnyDownloadActive()
                                )
                            }
                        } finally {
                            if (!isDestroyed && !isFinishing) {
                                btn.isEnabled = true
                            }
                        }
                        if (isDestroyed || isFinishing) return@launch
                        when (result) {
                            DownloadCleanupHelper.CleanupResult.BlockedDownloadActive -> {
                                Toast.makeText(
                                    this@ModelManagerActivity,
                                    R.string.clean_incomplete_downloads_busy,
                                    Toast.LENGTH_SHORT
                                ).show()
                            }
                            is DownloadCleanupHelper.CleanupResult.Cleaned -> {
                                if (ModelDownloadController.status.value is ModelDownloadController.Status.Paused) {
                                    ModelDownloadController.acknowledge()
                                }
                                refreshStates()
                                Toast.makeText(
                                    this@ModelManagerActivity,
                                    getString(
                                        R.string.clean_incomplete_downloads_done,
                                        result.deletedFiles,
                                        StoragePreflight.formatStorageSize(result.reclaimedBytes)
                                    ),
                                    Toast.LENGTH_SHORT
                                ).show()
                            }
                        }
                    }
                }
                .setNegativeButton(R.string.cancel, null)
                .show()
        }
    }

    private fun exportDiagnosticsReport() {
        if (isDestroyed || isFinishing || diagnosticsExportInProgress) return
        diagnosticsExportInProgress = true
        val btnExport = findViewById<MaterialButton>(R.id.btn_export_diagnostics)
        btnExport.isEnabled = false
        lifecycleScope.launch {
            try {
                val timestamp = SimpleDateFormat("yyyy-MM-dd HH:mm", Locale.US).format(Date())
                val apiRunning = localApiPort > 0
                val (report, uri) = withContext(Dispatchers.IO) {
                    val snapshot = collectDiagnosticSnapshot(timestamp, apiRunning)
                    val logs = RuntimeLogBuffer.collectSnapshot(includeLogcat = true, header = "")
                    val probe = HtpProbeLog(noBackupFilesDir).report()
                    val exit = if (Build.VERSION.SDK_INT >= 30) {
                        try {
                            getSystemService(ActivityManager::class.java)
                                ?.getHistoricalProcessExitReasons(packageName, 0, 10)
                                ?.firstOrNull { it.processName == applicationInfo.processName }
                                ?.let { "Last exit: reason=${it.reason} status=${it.status} timestampMs=${it.timestamp}\n" }
                        } catch (e: CancellationException) {
                            throw e
                        } catch (_: Exception) {
                            null
                        }
                    } else {
                        null
                    }
                    val device = "Firmware=${Build.DISPLAY} kernel=${System.getProperty("os.version")}\n"
                    val built = DiagnosticReportBuilder.buildReport(snapshot, device + exit.orEmpty() + probe + logs)
                    val stagedUri = try {
                        val exportDir = File(cacheDir, "chat_exports").apply { mkdirs() }
                        exportDir.listFiles()?.forEach { old ->
                            if (old.isFile && old.name.startsWith("mobiinfer-diagnostics-")) {
                                old.delete()
                            }
                        }
                        val fileName = DiagnosticReportBuilder.buildSafeDiagnosticFileName(timestamp)
                        val target = File(exportDir, fileName)
                        target.writeText(built, Charsets.UTF_8)
                        FileProvider.getUriForFile(
                            applicationContext,
                            "${packageName}.fileprovider",
                            target
                        )
                    } catch (e: Exception) {
                        Log.w(TAG, "Failed to stage diagnostic report file", e)
                        null
                    }
                    built to stagedUri
                }
                if (isDestroyed || isFinishing) return@launch
                if (uri == null) {
                    copyDiagnosticsToClipboard(report)
                    return@launch
                }
                val shareIntent = Intent(Intent.ACTION_SEND).apply {
                    type = "text/plain"
                    putExtra(Intent.EXTRA_SUBJECT, getString(R.string.diagnostics_export_subject))
                    putExtra(Intent.EXTRA_STREAM, uri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                try {
                    startActivity(
                        Intent.createChooser(
                            shareIntent,
                            getString(R.string.diagnostics_export_chooser_title)
                        )
                    )
                } catch (_: ActivityNotFoundException) {
                    copyDiagnosticsToClipboard(report)
                } catch (_: RuntimeException) {
                    copyDiagnosticsToClipboard(report)
                }
            } finally {
                diagnosticsExportInProgress = false
                if (!isDestroyed && !isFinishing) {
                    btnExport.isEnabled = true
                }
            }
        }
    }

    private fun collectDiagnosticSnapshot(
        generatedAt: String,
        localApiRunning: Boolean
    ): DiagnosticReportBuilder.DiagnosticSnapshot {
        val appCtx = applicationContext
        val (versionName, versionCode) = try {
            val info = packageManager.getPackageInfo(packageName, 0)
            (info.versionName ?: "unknown") to PackageInfoCompat.getLongVersionCode(info)
        } catch (_: Exception) {
            "unknown" to 0L
        }
        val memInfo = ActivityManager.MemoryInfo()
        val hasMem = try {
            getSystemService(ActivityManager::class.java)?.getMemoryInfo(memInfo)
            memInfo.totalMem > 0L
        } catch (_: Exception) {
            false
        }
        val selected = LlamaEngine.getSelectedModel(appCtx)
        val loadedId = LlamaEngine.loadedModelId
        val activeModel = loadedId?.let { id ->
            ModelInfo.findModelFor(id, LlamaEngine.getActiveBackend(), includeRetired = true)
                ?: ModelInfo.ALL_KNOWN_MODELS.firstOrNull { it.id == id }
        } ?: selected
        val backendDesc = LlamaEngine.getLoadedBackendDescription()
            .ifBlank { LlamaEngine.getActiveBackendDescription() }
            .ifBlank { LlamaEngine.getActiveBackend().name }
        val kvStats = engine.readKvSnapshotStats()
        val socName = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL
        } else {
            Build.HARDWARE
        }
        val primaryAbi = Build.SUPPORTED_ABIS.firstOrNull().orEmpty().ifBlank { "unknown" }
        return DiagnosticReportBuilder.DiagnosticSnapshot(
            appVersionName = versionName,
            appVersionCode = versionCode,
            androidRelease = Build.VERSION.RELEASE ?: "unknown",
            sdkInt = Build.VERSION.SDK_INT,
            deviceManufacturer = Build.MANUFACTURER ?: "unknown",
            deviceModel = Build.MODEL ?: "unknown",
            socName = socName,
            primaryAbi = primaryAbi,
            totalRamBytes = if (hasMem) memInfo.totalMem else 0L,
            availRamBytes = if (hasMem) memInfo.availMem else -1L,
            runtimeBackend = backendDesc,
            activeModelId = activeModel.id,
            activeModelName = activeModel.displayName,
            modelLoaded = engine.isModelLoaded,
            contextSizeTokens = LlamaEngine.getContextSize(appCtx),
            maxContextSizeTokens = LlamaEngine.getMaxContextSize(appCtx),
            speculativeMode = BenchmarkRunner.resolveSpeculativeLabel(appCtx, activeModel),
            elasticResizeEnabled = LlamaEngine.isElasticResizeEnabled(appCtx),
            kvSnapshotEnabled = LlamaEngine.isKvSnapshotEnabled(appCtx),
            kvSnapshotEntryCount = kvStats.entryCount,
            kvSnapshotTotalBytes = kvStats.totalBytes,
            kvSnapshotMaxBytes = kvStats.maxBytes,
            thermalStatus = BenchmarkRunner.readThermalStatusLabel(appCtx),
            localApiRunning = localApiRunning,
            localApiLanEnabled = LlamaEngine.isLocalApiLanEnabled(appCtx),
            generatedAt = generatedAt
        )
    }

    private fun copyDiagnosticsToClipboard(report: String) {
        if (isDestroyed || isFinishing) return
        val clipboard = getSystemService(ClipboardManager::class.java)
        if (clipboard == null) {
            Toast.makeText(this, R.string.diagnostics_export_failed_toast, Toast.LENGTH_SHORT).show()
            return
        }
        val (safeText, _) = ConversationMarkdownExporter.clampForBinderClipboard(
            markdown = report,
            truncatedNotice = getString(R.string.export_chat_truncated_notice)
        )
        val copied = try {
            clipboard.setPrimaryClip(ClipData.newPlainText("MobiInfer Diagnostics", safeText))
            true
        } catch (e: RuntimeException) {
            Log.w(TAG, "Clipboard copy failed for diagnostic report", e)
            false
        }
        Toast.makeText(
            this,
            if (copied) R.string.diagnostics_copied_fallback_toast else R.string.diagnostics_export_failed_toast,
            Toast.LENGTH_SHORT
        ).show()
    }

    private fun onRunBenchmarkClicked() {
        if (isDestroyed || isFinishing) return
        if (benchmarkJob?.isActive == true || localApiBusy) {
            Toast.makeText(this, R.string.benchmark_engine_busy, Toast.LENGTH_SHORT).show()
            return
        }
        val state = engine.state.value
        val isBusy = state is LlamaState.Generating ||
            state is LlamaState.ProcessingUserPrompt ||
            state is LlamaState.ProcessingSystemPrompt ||
            state is LlamaState.LoadingModel ||
            state is LlamaState.UnloadingModel
        if (isBusy) {
            Toast.makeText(this, R.string.benchmark_engine_busy, Toast.LENGTH_SHORT).show()
            return
        }
        if (!engine.isModelLoaded) {
            Toast.makeText(this, R.string.benchmark_model_not_loaded, Toast.LENGTH_SHORT).show()
            return
        }
        showBenchmarkDialog()
    }

    private fun showBenchmarkDialog() {
        if (isDestroyed || isFinishing) return
        val dp = resources.displayMetrics.density
        val padH = (16 * dp).roundToInt()
        val padV = (12 * dp).roundToInt()

        val tvReport = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 12f
            setTextIsSelectable(true)
            setText(R.string.benchmark_status_preparing)
            setPaddingRelative(padH, padV, padH, padV)
        }
        val scrollView = ScrollView(this).apply {
            addView(tvReport)
        }

        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.benchmark_title)
            .setView(scrollView)
            .setPositiveButton(R.string.benchmark_copy_report, null)
            .setNeutralButton(R.string.benchmark_rerun, null)
            .setNegativeButton(R.string.benchmark_stop, null)
            .create()
        benchmarkDialog = dialog

        var latestReport: BenchmarkReport? = null
        val displayLabels = BenchmarkReport.DisplayLabels(
            model = getString(R.string.benchmark_label_model),
            backend = getString(R.string.benchmark_label_backend),
            device = getString(R.string.benchmark_label_device),
            config = getString(R.string.benchmark_label_config),
            prefill = getString(R.string.benchmark_label_prefill),
            ttft = getString(R.string.benchmark_label_ttft),
            decode = getString(R.string.benchmark_label_decode),
            tokens = getString(R.string.benchmark_label_tokens),
            totalTime = getString(R.string.benchmark_label_total_time),
            unavailable = getString(R.string.benchmark_unavailable),
            peakRam = getString(R.string.benchmark_label_peak_ram),
            thermal = getString(R.string.benchmark_label_thermal),
        )

        fun setRunningUi(running: Boolean) {
            if (isDestroyed || isFinishing || !dialog.isShowing) return
            dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = !running && latestReport != null
            dialog.getButton(AlertDialog.BUTTON_NEUTRAL)?.isEnabled = !running
            dialog.getButton(AlertDialog.BUTTON_NEGATIVE)?.setText(
                if (running) R.string.benchmark_stop else R.string.benchmark_close
            )
        }

        fun startRun() {
            if (isDestroyed || isFinishing || !dialog.isShowing) return
            if (!engine.isModelLoaded) {
                Toast.makeText(this, R.string.benchmark_model_not_loaded, Toast.LENGTH_SHORT).show()
                return
            }
            latestReport = null
            tvReport.setText(R.string.benchmark_status_preparing)
            setRunningUi(true)
            window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

            benchmarkJob?.cancel()
            benchmarkJob = lifecycleScope.launch {
                try {
                    val report = BenchmarkRunner.run(applicationContext, engine) { progress ->
                        runOnUiThread {
                            if (isDestroyed || isFinishing || !dialog.isShowing) return@runOnUiThread
                            tvReport.text = when (progress) {
                                BenchmarkRunner.Progress.Preparing ->
                                    getString(R.string.benchmark_status_preparing)
                                BenchmarkRunner.Progress.Prefilling ->
                                    getString(R.string.benchmark_status_prefilling)
                                is BenchmarkRunner.Progress.Decoding ->
                                    getString(
                                        R.string.benchmark_status_decoding,
                                        progress.emittedChunks,
                                        progress.targetTokens,
                                        progress.ttftMs
                                    )
                            }
                        }
                    }
                    latestReport = report
                    if (!isDestroyed && !isFinishing && dialog.isShowing) {
                        tvReport.text = report.toDisplayText(displayLabels)
                    }
                } catch (e: CancellationException) {
                    if (!isDestroyed && !isFinishing && dialog.isShowing) {
                        tvReport.setText(R.string.benchmark_cancelled)
                    }
                    throw e
                } catch (e: Exception) {
                    Log.e(TAG, "In-app benchmark failed", e)
                    if (!isDestroyed && !isFinishing && dialog.isShowing) {
                        tvReport.text = getString(
                            R.string.benchmark_failed,
                            e.message ?: e.javaClass.simpleName
                        )
                    }
                } finally {
                    if (!isDestroyed && !isFinishing) {
                        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                    }
                    setRunningUi(false)
                }
            }
        }

        dialog.setOnDismissListener {
            if (benchmarkJob?.isActive == true) {
                engine.cancelGeneration()
                benchmarkJob?.cancel()
            }
            benchmarkJob = null
            if (!isDestroyed && !isFinishing) {
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
            if (benchmarkDialog === dialog) {
                benchmarkDialog = null
            }
        }

        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.setOnClickListener {
            val report = latestReport ?: return@setOnClickListener
            getSystemService(ClipboardManager::class.java)
                ?.setPrimaryClip(ClipData.newPlainText("MobiInfer Benchmark", report.toMarkdownReport()))
            if (!isDestroyed && !isFinishing) {
                Toast.makeText(this, R.string.benchmark_report_copied, Toast.LENGTH_SHORT).show()
            }
        }
        dialog.getButton(AlertDialog.BUTTON_NEUTRAL)?.setOnClickListener {
            startRun()
        }
        dialog.getButton(AlertDialog.BUTTON_NEGATIVE)?.setOnClickListener {
            if (benchmarkJob?.isActive == true) {
                engine.cancelGeneration()
                benchmarkJob?.cancel()
            } else {
                dialog.dismiss()
            }
        }
        startRun()
    }

    private fun showRuntimeLogViewerDialog() {
        if (isDestroyed || isFinishing) return
        val dp = resources.displayMetrics.density
        val padH = (16 * dp).roundToInt()
        val padV = (12 * dp).roundToInt()

        val tvLogs = TextView(this).apply {
            typeface = Typeface.MONOSPACE
            textSize = 11f
            setTextIsSelectable(true)
            setText(R.string.runtime_logs_loading)
            setPaddingRelative(padH, padV, padH, padV)
        }
        val scrollView = ScrollView(this).apply {
            addView(tvLogs)
        }

        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.runtime_logs_title)
            .setView(scrollView)
            .setPositiveButton(R.string.runtime_logs_copy, null)
            .setNeutralButton(R.string.runtime_logs_refresh, null)
            .setNegativeButton(R.string.runtime_logs_close, null)
            .create()

        var latestSnapshot: String? = null
        var loadJob: Job? = null

        fun reloadLogs() {
            loadJob?.cancel()
            latestSnapshot = null
            tvLogs.setText(R.string.runtime_logs_loading)
            val backendDesc = LlamaEngine.getLoadedBackendDescription()
                .ifBlank { LlamaEngine.getActiveBackendDescription() }
                .ifBlank { LlamaEngine.getActiveBackend().name }
            val modelId = LlamaEngine.loadedModelId ?: LlamaEngine.getSelectedModel(this).id
            val apiInfo = if (localApiPort > 0) "$localApiBindHost:$localApiPort" else "stopped"
            val header = "device=${Build.MANUFACTURER} ${Build.MODEL} (SDK ${Build.VERSION.SDK_INT})\n" +
                "backend=$backendDesc | model=$modelId | local_api=$apiInfo"
            loadJob = lifecycleScope.launch {
                val snapshot = withContext(Dispatchers.IO) {
                    RuntimeLogBuffer.collectSnapshot(includeLogcat = true, header = header)
                }
                if (isDestroyed || isFinishing || !dialog.isShowing) return@launch
                latestSnapshot = snapshot
                tvLogs.text = snapshot
                scrollView.post {
                    if (!isDestroyed && !isFinishing && dialog.isShowing) {
                        scrollView.fullScroll(View.FOCUS_DOWN)
                    }
                }
            }
        }

        dialog.setOnDismissListener {
            loadJob?.cancel()
            loadJob = null
            if (logViewerDialog === dialog) {
                logViewerDialog = null
            }
        }

        logViewerDialog?.dismiss()
        logViewerDialog = dialog
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_NEUTRAL)?.setOnClickListener {
            reloadLogs()
        }
        dialog.getButton(AlertDialog.BUTTON_POSITIVE)?.setOnClickListener {
            val content = latestSnapshot ?: return@setOnClickListener
            val clipboard = getSystemService(ClipboardManager::class.java)
            val (safeLogs, _) = ConversationMarkdownExporter.clampForBinderClipboard(
                markdown = content,
                truncatedNotice = getString(R.string.export_chat_truncated_notice)
            )
            val copied = if (clipboard != null) {
                try {
                    clipboard.setPrimaryClip(ClipData.newPlainText("MobiInfer Runtime Logs", safeLogs))
                    true
                } catch (_: RuntimeException) {
                    false
                }
            } else {
                false
            }
            if (!isDestroyed && !isFinishing) {
                Toast.makeText(
                    this,
                    if (copied) R.string.runtime_logs_copied else R.string.diagnostics_export_failed_toast,
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
        reloadLogs()
    }

    private fun setupDebugLogs() {
        val card = findViewById<View>(R.id.card_debug_logs)
        val divider = findViewById<View>(R.id.div_debug_logs)
        if (!DebugLogBridge.isAvailable()) {
            card.visibility = View.GONE
            divider.visibility = View.GONE
            return
        }

        card.visibility = View.VISIBLE
        divider.visibility = View.VISIBLE
        val toggle = findViewById<MaterialSwitch>(R.id.switch_debug_logs)
        toggle.isChecked = DebugLogBridge.isEnabled(this)
        toggle.setOnCheckedChangeListener { _, enabled ->
            DebugLogBridge.setEnabled(this, enabled)
            Toast.makeText(
                this,
                if (enabled) R.string.debug_logging_enabled else R.string.debug_logging_disabled,
                Toast.LENGTH_SHORT
            ).show()
        }

        findViewById<MaterialButton>(R.id.btn_open_debug_logs).setOnClickListener {
            if (!DebugLogBridge.open(this)) {
                Toast.makeText(this, R.string.debug_logs_unavailable, Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun setupVisionResolution() {
        val valueView = findViewById<TextView>(R.id.tv_vision_res_value)
        val hintView = findViewById<TextView>(R.id.tv_vision_res_hint)
        val presetButtons: List<Pair<VisionResolutionPreset, MaterialButton>> = listOf(
            VisionResolutionPreset.FAST to findViewById(R.id.btn_vision_res_256),
            VisionResolutionPreset.BALANCED to findViewById(R.id.btn_vision_res_512),
            VisionResolutionPreset.HIGH_RES to findViewById(R.id.btn_vision_res_1024),
        )

        fun renderPreset(activePreset: VisionResolutionPreset) {
            valueView.text = VisionResolutionPreset.formatValueLabel(this, activePreset)
            hintView.setText(VisionResolutionPreset.hintResId(activePreset))
            for ((preset, button) in presetButtons) {
                styleContextPresetButton(button, preset == activePreset)
            }
        }

        renderPreset(LlamaEngine.getVisionResolutionPreset(this))
        for ((preset, button) in presetButtons) {
            button.setOnClickListener {
                val applied = LlamaEngine.setVisionResolutionPreset(this, preset)
                renderPreset(applied)
            }
        }
    }

    private fun setupImageScale() {
        refreshImageScale()
        sliderImageScale.addOnChangeListener { _, value, fromUser ->
            tvImageScaleValue.text = getString(R.string.image_scale_value, value)
            if (fromUser) {
                LlamaEngine.setImageScaleFactorPref(this, value)
            }
        }
    }

    private fun refreshImageScale() {
        val factor = LlamaEngine.getImageScaleFactor(this)
        sliderImageScale.value = factor
        tvImageScaleValue.text = getString(R.string.image_scale_value, factor)
    }

    private fun setupMemoryBudget() {
        val slider = findViewById<Slider>(R.id.slider_memory_budget)
        val valueView = findViewById<TextView>(R.id.tv_memory_budget_value)
        val maxButton = findViewById<MaterialButton>(R.id.btn_memory_budget_max)
        val maxMb = LlamaEngine.getMaxMemoryBudgetMb(this)
        val budget = LlamaEngine.getMemoryBudgetMb(this)
        val spec = ModelPrefsStore.computeMemoryBudgetSliderSpec(maxMb, budget)
        slider.stepSize = spec.stepSizeGb
        slider.valueFrom = spec.valueFromGb
        slider.valueTo = spec.valueToGb
        slider.value = spec.valueGb
        slider.addOnChangeListener { _, value, fromUser ->
            if (!spec.enabled || LlamaEngine.isElasticResizeEnabled(this)) return@addOnChangeListener
            val mb = ModelPrefsStore.alignMemoryBudgetMb(
                (value * 10).roundToInt() * 100,
                spec.maxBudgetMb
            )
            valueView.text = getString(R.string.memory_budget_value, mb / 1000f)
            if (fromUser) LlamaEngine.setMemoryBudgetMb(this, mb)
        }
        maxButton.setOnClickListener {
            if (!spec.enabled || LlamaEngine.isElasticResizeEnabled(this)) return@setOnClickListener
            // Programmatic slider changes have fromUser=false.
            LlamaEngine.setMemoryBudgetMb(this, spec.maxBudgetMb)
            slider.value = spec.maxBudgetMb / 1000f
            valueView.text = getString(R.string.memory_budget_value, spec.maxBudgetMb / 1000f)
        }
        refreshMemoryBudgetUi()
        updateMemoryBudgetVisibility()
    }

    private fun refreshMemoryBudgetUi() {
        val slider = findViewById<Slider>(R.id.slider_memory_budget)
        val valueView = findViewById<TextView>(R.id.tv_memory_budget_value)
        val descView = findViewById<TextView>(R.id.tv_memory_budget_description)
        val maxButton = findViewById<MaterialButton>(R.id.btn_memory_budget_max)
        val elasticOn = LlamaEngine.isElasticResizeEnabled(this)
        val spec = ModelPrefsStore.computeMemoryBudgetSliderSpec(
            LlamaEngine.getMaxMemoryBudgetMb(this),
            LlamaEngine.getMemoryBudgetMb(this)
        )
        if (elasticOn) {
            slider.isEnabled = false
            slider.alpha = 0.45f
            maxButton.isEnabled = false
            maxButton.visibility = View.GONE
            valueView.setText(R.string.memory_budget_auto_elastic)
            descView.setText(R.string.memory_budget_description_auto_elastic)
        } else {
            slider.isEnabled = spec.enabled
            slider.alpha = 1.0f
            slider.value = spec.valueGb
            maxButton.isEnabled = spec.enabled
            maxButton.visibility = if (spec.enabled) View.VISIBLE else View.GONE
            valueView.text = getString(R.string.memory_budget_value, spec.displayBudgetMb / 1000f)
            descView.setText(R.string.memory_budget_description)
        }
    }

    private fun contextPresetButtons(): List<Pair<Int, MaterialButton>> = listOf(
        4096 to findViewById(R.id.btn_ctx_4k),
        8192 to findViewById(R.id.btn_ctx_8k),
        16384 to findViewById(R.id.btn_ctx_16k),
        32768 to findViewById(R.id.btn_ctx_32k),
        65536 to findViewById(R.id.btn_ctx_64k),
        131072 to findViewById(R.id.btn_ctx_128k),
        262144 to findViewById(R.id.btn_ctx_256k),
        524288 to findViewById(R.id.btn_ctx_512k),
        1048576 to findViewById(R.id.btn_ctx_1m)
    )

    private fun updateContextHintView(kvHintView: TextView, tokens: Int) {
        if (LlamaEngine.isLowVmemDevice()) {
            val maxSize = LlamaEngine.getMaxContextSize(this)
            val maxLabel = if (maxSize >= 1024 && maxSize % 1024 == 0) "${maxSize / 1024}K" else "$maxSize"
            kvHintView.text = getString(R.string.context_size_low_vmem_hint, maxLabel)
            kvHintView.setTextColor(getColor(R.color.welcome_chipset_standard))
            kvHintView.visibility = View.VISIBLE
            return
        }
        when {
            PrefillProgress.usesStreamingKvOffload(tokens) -> {
                kvHintView.setText(R.string.context_size_streaming_experimental_hint)
                kvHintView.setTextColor(getColor(R.color.welcome_chipset_standard))
                kvHintView.visibility = View.VISIBLE
            }
            PrefillProgress.isUltraLongContext(tokens) -> {
                val modelId = LlamaEngine.getSelectedModel(this).id
                val peakGb = PrefillProgress.estimatedUltraLongPeakKvMb(tokens, modelId) / 1024.0
                kvHintView.text = getString(R.string.context_size_ultra_long_hint, peakGb)
                kvHintView.setTextColor(getColor(R.color.primary))
                kvHintView.visibility = View.VISIBLE
            }
            PrefillProgress.usesQ8KvCache(tokens) -> {
                kvHintView.setText(R.string.context_size_kv_q8_hint)
                kvHintView.setTextColor(getColor(R.color.primary))
                kvHintView.visibility = View.VISIBLE
            }
            else -> {
                kvHintView.visibility = View.GONE
            }
        }
    }

    private fun styleContextPresetButton(button: MaterialButton, active: Boolean) {
        button.isSelected = active
        button.alpha = 1f
        if (active) {
            button.backgroundTintList = ColorStateList.valueOf(getColor(R.color.primary))
            button.setTextColor(getColor(R.color.on_primary))
            button.setTypeface(null, Typeface.BOLD)
        } else {
            button.backgroundTintList = ColorStateList.valueOf(getColor(R.color.settings_pill_bg))
            button.setTextColor(getColor(R.color.settings_text_secondary))
            button.setTypeface(null, Typeface.NORMAL)
        }
    }

    private fun setupContextSize() {
        val slider = findViewById<Slider>(R.id.slider_context_size)
        val valueView = findViewById<TextView>(R.id.tv_context_size_value)
        val kvHintView = findViewById<TextView>(R.id.tv_context_size_kv_hint)
        val presetButtons = contextPresetButtons()
        fun showValue(tokens: Int) {
            valueView.text = getString(R.string.context_size_value, tokens)
            updateContextHintView(kvHintView, tokens)
            for ((preset, button) in presetButtons) {
                styleContextPresetButton(button, tokens == preset)
            }
        }
        val maxSize = LlamaEngine.getMaxContextSize(this)
        val size = LlamaEngine.getContextSize(this)
        syncContextSlider(slider, maxSize, size)
        showValue(size)
        slider.addOnChangeListener { _, value, fromUser ->
            val tokens = PrefillProgress.alignContextSize(
                value.roundToInt(),
                LlamaEngine.MIN_CONTEXT_SIZE,
                LlamaEngine.getMaxContextSize(this),
                LlamaEngine.CONTEXT_SIZE_STEP
            )
            showValue(tokens)
            if (fromUser) LlamaEngine.setContextSize(this, tokens)
        }
        for ((preset, button) in presetButtons) {
            button.setOnClickListener {
                val allowedMax = LlamaEngine.getMaxContextSize(this)
                if (preset <= allowedMax) {
                    LlamaEngine.setContextSize(this, preset)
                    syncContextSlider(slider, allowedMax, preset)
                    showValue(preset)
                }
            }
        }
        refreshContextPresets()
    }

    private fun syncContextSlider(slider: Slider, maxSize: Int, currentSize: Int) {
        val alignedMax = PrefillProgress.alignContextSize(
            maxSize, LlamaEngine.MIN_CONTEXT_SIZE, maxSize, LlamaEngine.CONTEXT_SIZE_STEP
        )
        val alignedValue = PrefillProgress.alignContextSize(
            currentSize, LlamaEngine.MIN_CONTEXT_SIZE, alignedMax, LlamaEngine.CONTEXT_SIZE_STEP
        )
        slider.valueFrom = LlamaEngine.MIN_CONTEXT_SIZE.toFloat()
        slider.stepSize = LlamaEngine.CONTEXT_SIZE_STEP.toFloat()
        if (slider.value > alignedMax.toFloat()) {
            slider.value = alignedMax.toFloat()
        }
        slider.valueTo = alignedMax.toFloat()
        slider.value = alignedValue.toFloat()
    }

    private fun refreshContextPresets() {
        val maxSize = LlamaEngine.getMaxContextSize(this)
        val currentSize = LlamaEngine.getContextSize(this)
        syncContextSlider(findViewById(R.id.slider_context_size), maxSize, currentSize)
        val presetButtons = contextPresetButtons()
        var hasStreamingPreset = false
        for ((preset, button) in presetButtons) {
            val supported = preset <= maxSize
            if (supported && PrefillProgress.usesStreamingKvOffload(preset)) {
                hasStreamingPreset = true
            }
            button.visibility = if (supported) View.VISIBLE else View.GONE
            styleContextPresetButton(button, currentSize == preset)
        }
        findViewById<View>(R.id.layout_context_presets_streaming).visibility =
            if (hasStreamingPreset) View.VISIBLE else View.GONE
        findViewById<TextView>(R.id.tv_context_size_value).text =
            getString(R.string.context_size_value, currentSize)
        updateContextHintView(findViewById(R.id.tv_context_size_kv_hint), currentSize)
    }

    private fun setupSamplingTemperature() {
        val slider = findViewById<Slider>(R.id.slider_sampling_temp)
        val valueView = findViewById<TextView>(R.id.tv_sampling_temp_value)
        val resetButton = findViewById<MaterialButton>(R.id.btn_sampling_temp_reset)

        fun showTemp(temp: Float) {
            val clean = SamplingTemperature.sanitize(temp)
            valueView.text = SamplingTemperature.formatLabel(this, clean)
            resetButton.visibility = if (SamplingTemperature.isDefault(clean)) View.GONE else View.VISIBLE
        }

        val initialTemp = SamplingTemperature.sanitize(LlamaEngine.getSamplingTemperature(this))
        slider.valueFrom = LlamaEngine.MIN_SAMPLING_TEMPERATURE
        slider.valueTo = LlamaEngine.MAX_SAMPLING_TEMPERATURE
        slider.stepSize = LlamaEngine.SAMPLING_TEMPERATURE_STEP
        slider.value = initialTemp
        slider.setLabelFormatter { value -> SamplingTemperature.formatValue(value) }
        showTemp(initialTemp)

        slider.addOnChangeListener { _, value, fromUser ->
            val sanitized = SamplingTemperature.sanitize(value)
            showTemp(sanitized)
            if (fromUser) {
                LlamaEngine.setSamplingTemperature(this, sanitized)
            }
        }
        resetButton.setOnClickListener {
            val defaultTemp = LlamaEngine.DEFAULT_SAMPLING_TEMPERATURE
            LlamaEngine.setSamplingTemperature(this, defaultTemp)
            slider.value = defaultTemp
            showTemp(defaultTemp)
        }
    }

    private fun updateModeToggleStyles(isImage: Boolean) {
        val btnLlm = findViewById<MaterialButton>(R.id.btn_mode_llm)
        val btnImage = findViewById<MaterialButton>(R.id.btn_mode_image)
        val density = resources.displayMetrics.density
        val activeBg = ColorStateList.valueOf(getColor(R.color.settings_card_surface))
        val activeStroke = ColorStateList.valueOf(getColor(R.color.settings_card_stroke))
        val activeText = getColor(R.color.primary)
        val inactiveBg = ColorStateList.valueOf(Color.TRANSPARENT)
        val inactiveText = getColor(R.color.settings_text_secondary)

        fun style(btn: MaterialButton, active: Boolean) {
            if (active) {
                btn.backgroundTintList = activeBg
                btn.strokeColor = activeStroke
                btn.strokeWidth = (1f * density).toInt().coerceAtLeast(1)
                btn.setTextColor(activeText)
                btn.setTypeface(null, Typeface.BOLD)
            } else {
                btn.backgroundTintList = inactiveBg
                btn.strokeWidth = 0
                btn.setTextColor(inactiveText)
                btn.setTypeface(null, Typeface.NORMAL)
            }
        }
        style(btnLlm, !isImage)
        style(btnImage, isImage)
    }

    private fun setupAdvancedAccordion() {
        val header = findViewById<View>(R.id.row_advanced_header)
        val panel = findViewById<View>(R.id.panel_advanced_diagnostics)
        val arrow = findViewById<View>(R.id.iv_advanced_arrow)
        panel.visibility = View.GONE
        arrow.rotation = 0f
        header.setOnClickListener {
            val expand = !panel.isVisible
            panel.isVisible = expand
            arrow.animate().rotation(if (expand) 180f else 0f).setDuration(180L).start()
        }
    }

    private fun onToggleModelUncensored(model: ModelInfo, enable: Boolean) {
        val spec = ResidualAdapterManager.adapterForModelId(model.id) ?: return
        val familyKey = spec.key
        if (residualAdapterJobs[familyKey]?.isActive == true) return

        val previousEnabled = residualAdapterStates[familyKey]?.enabled ?: !enable
        val busyUi = ResidualAdapterFamilyUi(enabled = previousEnabled, busy = true)
        residualAdapterStates[familyKey] = busyUi
        modelAdapter.updateResidualAdapterFamilyState(familyKey, busyUi)

        val job = lifecycleScope.launch(start = CoroutineStart.LAZY) {
            val currentJob = coroutineContext[Job]
            try {
                if (enable) {
                    val file = ResidualAdapterManager.ensureDownloaded(applicationContext, model.id)
                    val applied = withContext(NonCancellable) {
                        val ok = engine.applyResidualAdapterLive(
                            targetModelId = model.id,
                            enabled = true,
                            verifiedPath = file.absolutePath,
                        )
                        if (ok) {
                            LlamaEngine.setResidualAdapterEnabledPref(applicationContext, model.id, true)
                        }
                        ok
                    }
                    if (applied) {
                        val onUi = ResidualAdapterFamilyUi(enabled = true, busy = false)
                        residualAdapterStates[familyKey] = onUi
                        if (!isDestroyed && !isFinishing) {
                            modelAdapter.updateResidualAdapterFamilyState(familyKey, onUi)
                            Toast.makeText(
                                this@ModelManagerActivity,
                                R.string.model_uncensored_enabled_toast,
                                Toast.LENGTH_SHORT
                            ).show()
                        }
                    } else {
                        LlamaEngine.setResidualAdapterEnabledPref(applicationContext, model.id, false)
                        val offUi = ResidualAdapterFamilyUi(enabled = false, busy = false)
                        residualAdapterStates[familyKey] = offUi
                        if (!isDestroyed && !isFinishing) {
                            modelAdapter.updateResidualAdapterFamilyState(familyKey, offUi)
                            Toast.makeText(
                                this@ModelManagerActivity,
                                R.string.model_uncensored_failed_toast,
                                Toast.LENGTH_SHORT
                            ).show()
                        }
                    }
                } else {
                    withContext(NonCancellable) {
                        LlamaEngine.setResidualAdapterEnabledPref(applicationContext, model.id, false)
                        engine.applyResidualAdapterLive(
                            targetModelId = model.id,
                            enabled = false,
                            verifiedPath = null,
                        )
                    }
                    val offUi = ResidualAdapterFamilyUi(enabled = false, busy = false)
                    residualAdapterStates[familyKey] = offUi
                    if (!isDestroyed && !isFinishing) {
                        modelAdapter.updateResidualAdapterFamilyState(familyKey, offUi)
                        Toast.makeText(
                            this@ModelManagerActivity,
                            R.string.model_uncensored_disabled_toast,
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                LlamaEngine.setResidualAdapterEnabledPref(applicationContext, model.id, false)
                val offUi = ResidualAdapterFamilyUi(enabled = false, busy = false)
                residualAdapterStates[familyKey] = offUi
                if (!isDestroyed && !isFinishing) {
                    modelAdapter.updateResidualAdapterFamilyState(familyKey, offUi)
                    Toast.makeText(
                        this@ModelManagerActivity,
                        R.string.model_uncensored_failed_toast,
                        Toast.LENGTH_SHORT
                    ).show()
                }
            } finally {
                if (residualAdapterJobs[familyKey] === currentJob) {
                    residualAdapterJobs.remove(familyKey)
                    val cur = residualAdapterStates[familyKey]
                    if (cur != null && cur.busy) {
                        val settled = cur.copy(busy = false)
                        residualAdapterStates[familyKey] = settled
                        if (!isDestroyed && !isFinishing) {
                            modelAdapter.updateResidualAdapterFamilyState(familyKey, settled)
                        }
                    }
                }
            }
        }
        residualAdapterJobs[familyKey] = job
        job.start()
    }

    private fun setupElasticResize() {
        val toggle = findViewById<MaterialSwitch>(R.id.switch_elastic_resize)
        toggle.isChecked = LlamaEngine.isElasticResizeEnabled(this)
        toggle.setOnCheckedChangeListener { _, enabled ->
            LlamaEngine.setElasticResizeEnabled(this, enabled)
            updateMemoryBudgetVisibility()
            Toast.makeText(
                this,
                if (enabled) R.string.elastic_resize_enabled_toast else R.string.elastic_resize_disabled_toast,
                Toast.LENGTH_SHORT
            ).show()
        }
        updateMemoryBudgetVisibility()
    }

    private fun setupDmaPacing() {
        val toggle = findViewById<MaterialSwitch>(R.id.switch_dma_pacing)
        toggle.isChecked = LlamaEngine.isForegroundDmaPacingEnabled(this)
        toggle.setOnCheckedChangeListener { _, enabled ->
            LlamaEngine.setForegroundDmaPacingEnabled(this, enabled)
            val multiWindow = Build.VERSION.SDK_INT >= Build.VERSION_CODES.N && isInMultiWindowMode
            engine.setDmaPaceMode(
                if (enabled || multiWindow) LlamaEngine.DMA_PACE_MODE_HYBRID else LlamaEngine.DMA_PACE_MODE_OFF
            )
            Toast.makeText(
                this,
                if (enabled) R.string.dma_pacing_enabled_toast else R.string.dma_pacing_disabled_toast,
                Toast.LENGTH_SHORT
            ).show()
        }
    }

    private var latestKvSnapshotStats = ModelPrefsStore.KvSnapshotStats(
        totalBytes = 0L,
        maxBytes = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES,
        entryCount = 0,
        maxEntries = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_ENTRIES
    )

    private fun setupKvSnapshots() {
        val toggle = findViewById<MaterialSwitch>(R.id.switch_kv_snapshot)
        toggle.isChecked = LlamaEngine.isKvSnapshotEnabled(this)
        toggle.setOnCheckedChangeListener { _, enabled ->
            LlamaEngine.setKvSnapshotEnabled(this, enabled)
            lifecycleScope.launch(Dispatchers.IO) {
                engine.setKvSnapshotEnabledLive(enabled)
            }
            if (!isDestroyed && !isFinishing) {
                Toast.makeText(
                    this,
                    if (enabled) R.string.kv_snapshot_enabled_toast else R.string.kv_snapshot_disabled_toast,
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
        val btnClear = findViewById<MaterialButton>(R.id.btn_clear_kv_snapshots)
        btnClear.setOnClickListener {
            btnClear.isEnabled = false
            lifecycleScope.launch {
                val (stats, shouldPrompt) = try {
                    withContext(Dispatchers.IO) {
                        resolveFreshKvSnapshotClearDecision { engine.readKvSnapshotStats() }
                    }
                } finally {
                    if (!isDestroyed && !isFinishing) {
                        btnClear.isEnabled = true
                    }
                }
                if (isDestroyed || isFinishing) return@launch
                renderKvSnapshotStats(stats)
                if (!shouldPrompt) {
                    Toast.makeText(
                        this@ModelManagerActivity,
                        R.string.kv_snapshot_empty_toast,
                        Toast.LENGTH_SHORT
                    ).show()
                    return@launch
                }
                AlertDialog.Builder(this@ModelManagerActivity)
                    .setTitle(R.string.kv_snapshot_clear_confirm_title)
                    .setMessage(
                        getString(
                            R.string.kv_snapshot_clear_confirm_message,
                            stats.entryCount,
                            ModelPrefsStore.formatKvSnapshotBytes(stats.totalBytes)
                        )
                    )
                    .setPositiveButton(R.string.confirm) { _, _ ->
                        btnClear.isEnabled = false
                        lifecycleScope.launch {
                            val updated = try {
                                withContext(Dispatchers.IO) {
                                    engine.clearKvSnapshots()
                                    engine.readKvSnapshotStats()
                                }
                            } finally {
                                if (!isDestroyed && !isFinishing) {
                                    btnClear.isEnabled = true
                                }
                            }
                            if (isDestroyed || isFinishing) return@launch
                            renderKvSnapshotStats(updated)
                            Toast.makeText(
                                this@ModelManagerActivity,
                                R.string.kv_snapshot_cleared_toast,
                                Toast.LENGTH_SHORT
                            ).show()
                        }
                    }
                    .setNegativeButton(R.string.cancel, null)
                    .show()
            }
        }
        renderKvSnapshotStats(latestKvSnapshotStats)
        refreshKvSnapshotStats()
    }

    private fun refreshKvSnapshotStats() {
        lifecycleScope.launch(Dispatchers.IO) {
            val stats = engine.readKvSnapshotStats()
            withContext(Dispatchers.Main) {
                if (!isDestroyed && !isFinishing) {
                    renderKvSnapshotStats(stats)
                }
            }
        }
    }

    private fun renderKvSnapshotStats(stats: ModelPrefsStore.KvSnapshotStats) {
        latestKvSnapshotStats = stats
        findViewById<TextView>(R.id.tv_kv_snapshot_usage).text = getString(
            R.string.kv_snapshot_usage,
            ModelPrefsStore.formatKvSnapshotBytes(stats.totalBytes),
            ModelPrefsStore.formatKvSnapshotBytes(stats.maxBytes),
            stats.entryCount
        )
        updateMemoryBudgetVisibility()
    }

    private fun updateMemoryBudgetVisibility() {
        val isHexagonNpu = LlamaEngine.isBackendProbed() &&
            LlamaEngine.getActiveBackend().isHexagonNpu
        val selectedModel = LlamaEngine.getSelectedModel(this)
        val isMoe = isHexagonNpu &&
            selectedModel.expertsDirectory != null
        val elasticOn = LlamaEngine.isElasticResizeEnabled(this)

        val elasticVisibility = if (isMoe) View.VISIBLE else View.GONE
        findViewById<View>(R.id.card_elastic_resize).visibility = elasticVisibility
        findViewById<View>(R.id.div_elastic_resize).visibility = elasticVisibility

        // Collapse manual memory budget completely when Elastic Memory Resize is ON.
        val budgetVisibility = if (isMoe && !elasticOn) View.VISIBLE else View.GONE
        findViewById<View>(R.id.card_memory_budget).visibility = budgetVisibility
        findViewById<View>(R.id.div_memory_budget).visibility = budgetVisibility
        refreshMemoryBudgetUi()

        val dmaVisibility = if (isHexagonNpu) View.VISIBLE else View.GONE
        findViewById<View>(R.id.card_dma_pacing).visibility = dmaVisibility
        findViewById<View>(R.id.div_dma_pacing).visibility = dmaVisibility

        val kvVisibility = if (isMoe || latestKvSnapshotStats.totalBytes > 0L || latestKvSnapshotStats.entryCount > 0) {
            View.VISIBLE
        } else {
            View.GONE
        }
        findViewById<View>(R.id.card_kv_snapshot).visibility = kvVisibility
        findViewById<View>(R.id.div_kv_snapshot).visibility = kvVisibility
        refreshContextPresets()
    }

    /** Models belonging to the family currently shown for the active backend. */
    private fun modelsForMode(): List<ModelInfo> {
        if (!LlamaEngine.isBackendProbed()) return emptyList()
        return ModelInfo.availableModelsFor(LlamaEngine.getActiveBackend()).filter { it.isImage == imageMode }
    }

    /** Selected model of the currently shown family, if any. */
    private fun selectedModelForMode(): ModelInfo? {
        val selected = LlamaEngine.getSelectedModel(this)
        return if (selected.isImage == imageMode) selected else null
    }

    private fun selectModel(model: ModelInfo) {
        val previous = LlamaEngine.getSelectedModel(this)
        if (localApiBusy || benchmarkJob?.isActive == true) {
            modelAdapter.updateSelection(previous.id)
            Toast.makeText(this, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
            return
        }
        if (model.retired && modelAdapter.stateOf(model.id) != ModelRowState.READY) {
            modelAdapter.updateSelection(previous.id)
            Toast.makeText(this, R.string.model_retired_incomplete_toast, Toast.LENGTH_SHORT).show()
            return
        }
        if (model.id != previous.id) {
            LlamaEngine.setSelectedModel(this, model.id)
            lifecycleScope.launch {
                engine.stopLocalApi()
                refreshLocalApi()
            }
        }
        updateMemoryBudgetVisibility()
        refreshImageScale()
        refreshImageParameters()
        val notice = if (modelAdapter.stateOf(model.id) == ModelRowState.READY ||
            modelAdapter.stateOf(model.id) == ModelRowState.UPDATE_AVAILABLE
        ) {
            getString(R.string.model_switched_lazy, ModelFamilyGroup.localizedDisplayName(this, model))
        } else {
            getString(R.string.model_not_downloaded_hint)
        }
        Toast.makeText(this, notice, Toast.LENGTH_SHORT).show()
    }

    private fun setupOrphanedModelStorage() {
        findViewById<MaterialButton>(R.id.btn_clean_orphaned_models).setOnClickListener {
            confirmCleanOrphanedModelStorage()
        }
    }

    private fun renderOrphanedModelStorage(orphans: List<ModelStorage.OrphanedModelDir>) {
        latestOrphanedDirs = orphans
        val card = findViewById<View>(R.id.card_orphaned_model_storage)
        if (orphans.isEmpty()) {
            card.visibility = View.GONE
            return
        }
        val totalBytes = orphans.sumOf { it.sizeBytes }
        val namesPreview = orphans.take(3).joinToString(", ") { it.dirName } +
            if (orphans.size > 3) "…" else ""
        findViewById<TextView>(R.id.tv_orphaned_models_title).text = getString(
            R.string.orphaned_models_title,
            StoragePreflight.formatStorageSize(totalBytes)
        )
        findViewById<TextView>(R.id.tv_orphaned_models_subtitle).text = getString(
            R.string.orphaned_models_subtitle,
            orphans.size,
            namesPreview
        )
        findViewById<MaterialButton>(R.id.btn_clean_orphaned_models).isEnabled = !orphanedCleanupInProgress
        card.visibility = View.VISIBLE
    }

    private fun confirmCleanOrphanedModelStorage() {
        if (isDestroyed || isFinishing || orphanedCleanupInProgress) return
        if (ModelStorage.isAnyDownloadActive()) {
            Toast.makeText(this, R.string.clean_incomplete_downloads_busy, Toast.LENGTH_SHORT).show()
            return
        }
        val btn = findViewById<MaterialButton>(R.id.btn_clean_orphaned_models)
        btn.isEnabled = false
        lifecycleScope.launch {
            val activeBackend = if (LlamaEngine.isBackendProbed()) LlamaEngine.getActiveBackend() else null
            val orphans = try {
                withContext(Dispatchers.IO) {
                    ModelStorage.findOrphanedModelDirs(applicationContext, activeBackend)
                }
            } finally {
                if (!isDestroyed && !isFinishing && !orphanedCleanupInProgress) {
                    btn.isEnabled = true
                }
            }
            if (isDestroyed || isFinishing) return@launch
            renderOrphanedModelStorage(orphans)
            if (orphans.isEmpty()) {
                Toast.makeText(this@ModelManagerActivity, R.string.orphaned_models_clean_empty, Toast.LENGTH_SHORT).show()
                return@launch
            }
            val totalBytes = orphans.sumOf { it.sizeBytes }
            val details = orphans.joinToString("\n") { dir ->
                "• ${dir.dirName} (${StoragePreflight.formatStorageSize(dir.sizeBytes)})"
            }
            orphanedStorageDialog?.dismiss()
            val dialog = AlertDialog.Builder(this@ModelManagerActivity)
                .setTitle(R.string.orphaned_models_confirm_title)
                .setMessage(
                    getString(
                        R.string.orphaned_models_confirm_message,
                        orphans.size,
                        StoragePreflight.formatStorageSize(totalBytes),
                        details
                    )
                )
                .setPositiveButton(R.string.delete) { _, _ ->
                    executeCleanOrphanedModelStorage(activeBackend)
                }
                .setNegativeButton(R.string.cancel, null)
                .create()
            dialog.setOnDismissListener {
                if (orphanedStorageDialog === dialog) {
                    orphanedStorageDialog = null
                }
            }
            orphanedStorageDialog = dialog
            dialog.show()
        }
    }

    private fun executeCleanOrphanedModelStorage(activeBackend: RuntimeBackend?) {
        if (isDestroyed || isFinishing || orphanedCleanupInProgress) return
        if (ModelStorage.isAnyDownloadActive()) {
            Toast.makeText(this, R.string.clean_incomplete_downloads_busy, Toast.LENGTH_SHORT).show()
            return
        }
        orphanedCleanupInProgress = true
        val btn = findViewById<MaterialButton>(R.id.btn_clean_orphaned_models)
        btn.isEnabled = false
        lifecycleScope.launch {
            val (deletedCount, reclaimedBytes) = try {
                withContext(Dispatchers.IO) {
                    ModelStorage.deleteAllOrphanedModelDirs(
                        context = applicationContext,
                        activeBackend = activeBackend,
                        isDownloadActiveProvider = ModelStorage::isAnyDownloadActive
                    )
                }
            } finally {
                orphanedCleanupInProgress = false
                if (!isDestroyed && !isFinishing) {
                    btn.isEnabled = true
                }
            }
            if (isDestroyed || isFinishing) return@launch
            if (deletedCount < 0) {
                Toast.makeText(this@ModelManagerActivity, R.string.clean_incomplete_downloads_busy, Toast.LENGTH_SHORT).show()
                return@launch
            }
            refreshStates()
            Toast.makeText(
                this@ModelManagerActivity,
                getString(
                    R.string.orphaned_models_clean_done,
                    deletedCount,
                    StoragePreflight.formatStorageSize(reclaimedBytes)
                ),
                Toast.LENGTH_SHORT
            ).show()
        }
    }

    private fun setupModelList() {
        modelAdapter = ModelAdapter(
            models = modelsForMode(),
            selectedModelId = selectedModelForMode()?.id ?: "",
            onModelSelected = ::selectModel,
            onDownload = { model -> requestDownload(model) },
            onPause = { ModelDownloadService.pause(this) },
            onResume = { model -> requestDownload(model) },
            onDelete = { model -> confirmDelete(model) },
            onToggleUncensored = ::onToggleModelUncensored,
        )
        modelAdapter.setActiveBackend(if (LlamaEngine.isBackendProbed()) LlamaEngine.getActiveBackend() else null)
        modelAdapter.setResidualAdapterStates(residualAdapterStates)

        // ExpandedRecyclerView measures every model card inside the outer ScrollView
        // (plain wrap_content RecyclerView clips at one viewport height). Disable
        // internal vertical scrolling so the outer ScrollView owns all scroll gestures.
        recyclerModels.layoutManager = object : LinearLayoutManager(this) {
            override fun canScrollVertically(): Boolean = false
        }
        recyclerModels.adapter = modelAdapter
        (recyclerModels.itemAnimator as? SimpleItemAnimator)?.supportsChangeAnimations = false
        recyclerModels.isNestedScrollingEnabled = false
        recyclerModels.overScrollMode = View.OVER_SCROLL_NEVER
        recyclerModels.setHasFixedSize(false)
        modelAdapter.setProgressTarget(ModelDownloadController.runningModelId())
    }

    /** Swap the list content when the language/image switch changes. */
    private fun rebuildModelList() {
        modelAdapter = ModelAdapter(
            models = modelsForMode(),
            selectedModelId = selectedModelForMode()?.id ?: "",
            onModelSelected = ::selectModel,
            onDownload = { model -> requestDownload(model) },
            onPause = { ModelDownloadService.pause(this) },
            onResume = { model -> requestDownload(model) },
            onDelete = { model -> confirmDelete(model) },
            onToggleUncensored = ::onToggleModelUncensored,
        )
        modelAdapter.setActiveBackend(if (LlamaEngine.isBackendProbed()) LlamaEngine.getActiveBackend() else null)
        modelAdapter.setResidualAdapterStates(residualAdapterStates)
        recyclerModels.adapter = modelAdapter
        // The running id may belong to the other family.
        modelAdapter.setProgressTarget(ModelDownloadController.runningModelId())
        refreshStates()
    }

    // ------------------------------------------------------------------
    // Language / image switch
    // ------------------------------------------------------------------

    private fun modePrefs() = getSharedPreferences("config_page_prefs", MODE_PRIVATE)

    private fun readStoredMode(): Boolean = modePrefs().getBoolean(KEY_CONFIG_MODE_IMAGE, false)

    /** Shows the groups and list rows that belong to the selected family. */
    private fun applyMode(persist: Boolean = true) {
        if (persist && LlamaEngine.isBackendProbed()) {
            modePrefs().edit().putBoolean(KEY_CONFIG_MODE_IMAGE, imageMode).apply()
        }
        findViewById<View>(R.id.group_llm_settings).visibility =
            if (imageMode) View.GONE else View.VISIBLE
        findViewById<View>(R.id.group_image_settings).visibility =
            if (imageMode) View.VISIBLE else View.GONE
        updateModeToggleStyles(imageMode)
        rebuildModelList()
        refreshImageParameters()
        if (!imageMode) {
            refreshKvSnapshotStats()
        } else {
            refreshImageApi()
        }
    }

    // ------------------------------------------------------------------
    // Text-to-image generation parameters
    // ------------------------------------------------------------------

    private fun setupImageParameters() {
        val width = findViewById<Slider>(R.id.slider_image_width)
        val height = findViewById<Slider>(R.id.slider_image_height)
        sliderImageWidth = width
        sliderImageHeight = height

        width.valueFrom = LlamaEngine.MIN_IMAGE_GEN_SIDE.toFloat()
        width.valueTo = LlamaEngine.MAX_IMAGE_GEN_SIDE.toFloat()
        width.stepSize = LlamaEngine.IMAGE_GEN_SIDE_STEP.toFloat()
        height.valueFrom = LlamaEngine.MIN_IMAGE_GEN_SIDE.toFloat()
        height.valueTo = LlamaEngine.MAX_IMAGE_GEN_SIDE.toFloat()
        height.stepSize = LlamaEngine.IMAGE_GEN_SIDE_STEP.toFloat()
        refreshImageParameters()

        width.addOnChangeListener { _, value, fromUser ->
            // Keep the callback budget: the value is snapped to the 64 px
            // grid before it is persisted, otherwise two sliders can be off
            // by an unsupported odd size.
            if (!fromUser) return@addOnChangeListener
            val px = snapSide(value)
            LlamaEngine.setImageGenWidth(this, px)
            updateImageSizeLabel()
        }
        height.addOnChangeListener { _, value, fromUser ->
            if (!fromUser) return@addOnChangeListener
            val px = snapSide(value)
            LlamaEngine.setImageGenHeight(this, px)
            updateImageSizeLabel()
        }

        val steps = findViewById<Slider>(R.id.slider_image_steps)
        val stepsLabel = findViewById<TextView>(R.id.tv_image_steps_value)
        steps.valueFrom = LlamaEngine.MIN_IMAGE_GEN_STEPS.toFloat()
        steps.valueTo = LlamaEngine.MAX_IMAGE_GEN_STEPS.toFloat()
        steps.stepSize = 1f
        steps.value = LlamaEngine.getImageGenSteps(this).toFloat()
        stepsLabel.text = LlamaEngine.getImageGenSteps(this).toString()
        steps.addOnChangeListener { _, value, fromUser ->
            val n = value.roundToInt()
            stepsLabel.text = n.toString()
            if (fromUser) LlamaEngine.setImageGenSteps(this, n)
        }

        val cfg = findViewById<Slider>(R.id.slider_image_cfg)
        val cfgLabel = findViewById<TextView>(R.id.tv_image_cfg_value)
        cfg.valueFrom = 1.0f
        cfg.valueTo = 10.0f
        cfg.stepSize = 0.1f
        val initialCfg = LlamaEngine.getImageGenCfg(this)
        cfg.value = initialCfg
        cfgLabel.text = formatCfg(initialCfg)
        updateNegativePromptHint(initialCfg)
        cfg.addOnChangeListener { _, value, fromUser ->
            cfgLabel.text = formatCfg(value)
            updateNegativePromptHint(value)
            if (fromUser) LlamaEngine.setImageGenCfg(this, value)
        }

        val negative = findViewById<TextInputEditText>(R.id.et_image_negative)
        negative.setText(LlamaEngine.getImageNegativePrompt(this))
        negative.setSelection(negative.text?.length ?: 0)
        negative.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: android.text.Editable?) {
                LlamaEngine.setImageNegativePrompt(this@ModelManagerActivity, s?.toString().orEmpty())
            }
        })

        // Seed: empty field means "random every time" (-1). A number pins the
        // sampler so the same prompt reproduces the same picture.
        val seed = findViewById<TextInputEditText>(R.id.et_image_seed)
        // Four digits: the input filter keeps stray characters out and the
        // range check stops a value that would not fit the field.
        seed.filters = arrayOf(
            android.text.InputFilter.LengthFilter(4),
            android.text.method.DigitsKeyListener.getInstance("0123456789")
        )
        seed.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: android.text.Editable?) {
                val text = s?.toString()?.trim().orEmpty()
                if (text.isEmpty()) {
                    LlamaEngine.setImageGenSeed(this@ModelManagerActivity, LlamaEngine.RANDOM_IMAGE_SEED)
                } else {
                    text.toLongOrNull()?.let { LlamaEngine.setImageGenSeed(this@ModelManagerActivity, it) }
                }
                updateSeedHint()
            }
        })
        findViewById<MaterialButton>(R.id.btn_image_seed_random).setOnClickListener {
            // Rolls a fresh four-digit seed instead of clearing the field: an
            // empty field looked like "no seed" rather than "a random one".
            val next = LlamaEngine.randomImageSeed()
            seed.setText(next.toString())
            seed.setSelection(seed.text?.length ?: 0)
            LlamaEngine.setImageGenSeed(this, next)
            updateSeedHint()
        }
        findViewById<MaterialButton>(R.id.btn_image_seed_last).setOnClickListener {
            val last = LlamaEngine.getLastImageSeed(this)
            if (last >= 0) {
                val shown = last % (LlamaEngine.IMAGE_SEED_MAX + 1)
                seed.setText(shown.toString())
                seed.setSelection(seed.text?.length ?: 0)
                LlamaEngine.setImageGenSeed(this, shown)
                updateSeedHint()
            }
        }

        // generate_image tool toggle: takes effect when the chat model reloads
        // (see MainActivity.onResume). Disabled on non-Hexagon backends where
        // MOSS-Image checkpoints are unavailable.
        val toolSwitch = findViewById<MaterialSwitch>(R.id.switch_image_tool)
        val npuSupported = LlamaEngine.getActiveBackend().isHexagonNpu
        toolSwitch.isEnabled = npuSupported
        toolSwitch.isChecked = LlamaEngine.isImageToolEnabled(this)
        findViewById<TextView?>(R.id.tv_image_tool_description)?.setText(
            SettingsHintPolicy.stringRes(SettingsHintPolicy.resolveImageToolHint(npuSupported))
        )
        toolSwitch.setOnCheckedChangeListener { _, enabled ->
            LlamaEngine.setImageToolEnabled(this, enabled)
        }

        findViewById<MaterialButton>(R.id.btn_image_reset).setOnClickListener {
            LlamaEngine.setImageGenWidth(this, LlamaEngine.DEFAULT_IMAGE_GEN_SIDE)
            LlamaEngine.setImageGenHeight(this, LlamaEngine.DEFAULT_IMAGE_GEN_SIDE)
            // Reset clears per-model steps & CFG overrides so each checkpoint
            // returns to its own trained defaults (e.g. 4 steps / CFG 1.0 for
            // MOSS FP16, 8 steps / CFG 1.0 for MOSS Q4, 28 steps / CFG 4.0 for
            // Krea 2 Raw).
            LlamaEngine.resetImageGenSteps(this)
            LlamaEngine.setImageNegativePrompt(this, "")
            LlamaEngine.setImageGenSeed(this, LlamaEngine.RANDOM_IMAGE_SEED)
            refreshImageParameters()
            Toast.makeText(this, R.string.image_param_saved, Toast.LENGTH_SHORT).show()
        }
    }

    /** Explains what the seed field currently does, and offers the last one. */
    private fun updateSeedHint() {
        val fixed = LlamaEngine.getImageGenSeed(this) != LlamaEngine.RANDOM_IMAGE_SEED
        val last = LlamaEngine.getLastImageSeed(this)
        // "Use the previous seed" only makes sense while a seed is pinned;
        // it used to disappear exactly then, which is the opposite of useful.
        findViewById<MaterialButton>(R.id.btn_image_seed_last).visibility =
            if (fixed && last >= 0) View.VISIBLE else View.GONE
        // The syntax is already in the helperText; this line only says what the
        // field currently does, and the buttons carry the rest.
        findViewById<TextView>(R.id.tv_image_seed_hint).text =
            if (fixed) getString(R.string.image_param_seed_fixed) else ""
        val useLast = findViewById<MaterialButton>(R.id.btn_image_seed_last)
        useLast.text = getString(R.string.image_param_seed_use_last, last)
    }

    private fun refreshImageParameters() {
        val w = LlamaEngine.getImageGenWidth(this)
        val h = LlamaEngine.getImageGenHeight(this)
        sliderImageWidth?.value = w.toFloat()
        sliderImageHeight?.value = h.toFloat()
        findViewById<TextView>(R.id.tv_image_steps_value).text =
            LlamaEngine.getImageGenSteps(this).toString()
        val cfg = LlamaEngine.getImageGenCfg(this)
        findViewById<TextView>(R.id.tv_image_cfg_value).text = formatCfg(cfg)
        findViewById<Slider>(R.id.slider_image_steps).value = LlamaEngine.getImageGenSteps(this).toFloat()
        findViewById<Slider>(R.id.slider_image_cfg).value = cfg
        updateNegativePromptHint(cfg)
        // Only rewrite the field when it would actually change, so refreshing
        // (e.g. after a reset) does not jump the caret around.
        val seedValue = LlamaEngine.getImageGenSeed(this)
        val seedField = findViewById<TextInputEditText>(R.id.et_image_seed)
        val seedText = if (seedValue == LlamaEngine.RANDOM_IMAGE_SEED) "" else seedValue.toString()
        if (seedField.text?.toString() != seedText) seedField.setText(seedText)
        updateSeedHint()
        val negativeField = findViewById<TextInputEditText>(R.id.et_image_negative)
        val negativeValue = LlamaEngine.getImageNegativePrompt(this)
        if (negativeField.text?.toString() != negativeValue) {
            negativeField.setText(negativeValue)
        }
        updateImageSizeLabel()
    }

    private fun updateNegativePromptHint(cfg: Float) {
        val hintView = findViewById<TextView?>(R.id.tv_image_negative_hint) ?: return
        hintView.setText(SettingsHintPolicy.stringRes(SettingsHintPolicy.resolveNegativePromptHint(cfg)))
    }

    private fun updateImageSizeLabel() {
        val w = sliderImageWidth?.value?.let { snapSide(it) } ?: LlamaEngine.getImageGenWidth(this)
        val h = sliderImageHeight?.value?.let { snapSide(it) } ?: LlamaEngine.getImageGenHeight(this)
        findViewById<TextView>(R.id.tv_image_size_value).text =
            getString(R.string.image_param_size_value, w, h)
        findViewById<TextView>(R.id.tv_image_width_value).text = w.toString()
        findViewById<TextView>(R.id.tv_image_height_value).text = h.toString()
        findViewById<TextView?>(R.id.tv_image_size_hint)?.setText(
            SettingsHintPolicy.stringRes(SettingsHintPolicy.resolveImageCanvasHint(w, h))
        )
    }

    private fun snapSide(value: Float): Int {
        val step = LlamaEngine.IMAGE_GEN_SIDE_STEP
        val snapped = (value / step).roundToInt() * step
        return snapped.coerceIn(LlamaEngine.MIN_IMAGE_GEN_SIDE, LlamaEngine.MAX_IMAGE_GEN_SIDE)
    }

    private fun formatCfg(value: Float): String =
        String.format(java.util.Locale.getDefault(), "%.1f", value)

    private fun refreshStates() {
        val runningId = ModelDownloadController.runningModelId()
        val status = ModelDownloadController.status.value
        val running = status as? ModelDownloadController.Status.Running
        val paused = status as? ModelDownloadController.Status.Paused
        val probed = LlamaEngine.isBackendProbed()
        val activeBackend = LlamaEngine.getActiveBackend()
        val currentImageMode = imageMode
        val loadedId = LlamaEngine.loadedModelId
        refreshStatesJob?.cancel()
        refreshStatesJob = lifecycleScope.launch {
            // Phase 1: fast stat-only scan (< 5 ms, ZERO SHA-256 hashing) so the
            // list renders Downloaded / Not Downloaded states instantaneously.
            data class FastRefreshResult(
                val models: List<ModelInfo>,
                val selectedId: String,
                val states: Map<String, ModelRowUi>,
            )
            val fast = withContext(Dispatchers.IO) {
                val resolvedModels = if (!probed) {
                    emptyList()
                } else {
                    ModelInfo.availableModelsFor(
                        backend = activeBackend,
                        includeInstalledRetired = { retiredModel ->
                            ModelStorage.hasAnyLocalFiles(applicationContext, retiredModel)
                        }
                    ).filter { it.isImage == currentImageMode }
                }
                val initialStates = resolvedModels.associate { model ->
                    val ui = if (model.retired) {
                        if (LlamaEngine.modelsExist(applicationContext, model)) {
                            ModelRowUi(ModelRowState.READY)
                        } else {
                            ModelRowUi(ModelRowState.PAUSED)
                        }
                    } else {
                        when {
                            runningId == model.id ->
                                ModelRowUi(ModelRowState.DOWNLOADING, running?.fraction ?: 0f, running?.message)
                            LlamaEngine.modelsExist(applicationContext, model) ->
                                ModelRowUi(ModelRowState.READY)
                            else -> {
                                val progress = LlamaEngine.partialDownloadProgress(applicationContext, model)
                                    ?: paused?.takeIf { it.modelId == model.id }?.progress
                                if (progress != null) {
                                    ModelRowUi(ModelRowState.PAUSED, progress.fraction, progress.message)
                                } else {
                                    ModelRowUi(ModelRowState.NOT_DOWNLOADED)
                                }
                            }
                        }
                    }.copy(running = loadedId == model.id)
                    model.id to ui
                }
                val selected = LlamaEngine.getSelectedModel(applicationContext)
                val resolvedSelectedId = if (selected.isImage == currentImageMode) selected.id else ""
                FastRefreshResult(resolvedModels, resolvedSelectedId, initialStates)
            }
            coroutineContext.ensureActive()
            if (isDestroyed || isFinishing) return@launch
            modelAdapter.setActiveBackend(if (probed) activeBackend else null)
            modelAdapter.updateModelsAndStates(
                newModels = fast.models,
                selectedId = fast.selectedId,
                newStates = fast.states
            )

            // Phase 2: async bundle-update digest check (backed by persistent
            // SHA-256 fingerprint cache), per-family residual adapter verification,
            // and orphaned model directory scan.
            data class DeepRefreshResult(
                val updateAvailableIds: Set<String>,
                val verifiedResidualByFamily: Map<String, Boolean>,
                val orphans: List<ModelStorage.OrphanedModelDir>,
            )
            val deep = withContext(Dispatchers.IO) {
                ModelStorage.ensureDigestCacheLoaded(applicationContext)
                val updateIds = LinkedHashSet<String>()
                for (model in fast.models) {
                    coroutineContext.ensureActive()
                    if (model.retired) continue
                    val currentUi = fast.states[model.id] ?: continue
                    if (currentUi.state != ModelRowState.READY) continue
                    if (LlamaEngine.hasBundleUpdate(applicationContext, model)) {
                        updateIds.add(model.id)
                    }
                }
                val verifiedResidual = LinkedHashMap<String, Boolean>()
                if (probed && activeBackend.isHexagonNpu && !currentImageMode) {
                    val filesDir = applicationContext.filesDir
                    val seenFamilies = HashSet<String>()
                    for (model in fast.models) {
                        coroutineContext.ensureActive()
                        val spec = ResidualAdapterManager.adapterForModelId(model.id) ?: continue
                        if (!seenFamilies.add(spec.key)) continue
                        val prefEnabled = LlamaEngine.isResidualAdapterEnabled(applicationContext, model.id)
                        verifiedResidual[spec.key] = ResidualAdapterManager.isEffectiveUiSwitchChecked(
                            filesDir = filesDir,
                            modelId = model.id,
                            prefEnabled = prefEnabled,
                        )
                    }
                }
                coroutineContext.ensureActive()
                val resolvedOrphans = if (probed) {
                    ModelStorage.findOrphanedModelDirs(applicationContext, activeBackend)
                } else {
                    emptyList()
                }
                DeepRefreshResult(updateIds, verifiedResidual, resolvedOrphans)
            }
            coroutineContext.ensureActive()
            if (isDestroyed || isFinishing) return@launch
            for (id in deep.updateAvailableIds) {
                if (modelAdapter.stateOf(id) == ModelRowState.READY) {
                    modelAdapter.updateRow(
                        id,
                        ModelRowUi(
                            state = ModelRowState.UPDATE_AVAILABLE,
                            running = LlamaEngine.loadedModelId == id
                        )
                    )
                }
            }
            val activeBusy = residualAdapterJobs.entries
                .filter { it.value.isActive }
                .mapTo(HashSet()) { it.key }
            val mergedResidual = ModelCardUncensoredState.mergeVerifiedStates(
                verifiedByFamily = deep.verifiedResidualByFamily,
                activeBusyFamilies = activeBusy,
                previousStates = residualAdapterStates,
            )
            residualAdapterStates.clear()
            residualAdapterStates.putAll(mergedResidual)
            modelAdapter.setResidualAdapterStates(residualAdapterStates)
            renderOrphanedModelStorage(deep.orphans)
        }
    }

    private fun observeDownloads() {
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                ModelDownloadController.status.collect { status ->
                    when (status) {
                        is ModelDownloadController.Status.Idle -> {
                            lastRunningModelId = null
                            modelAdapter.setProgressTarget(null)
                            refreshStates()
                        }
                        is ModelDownloadController.Status.Running -> {
                            if (lastRunningModelId != status.modelId) {
                                lastRunningModelId = status.modelId
                                modelAdapter.setProgressTarget(status.modelId)
                                refreshStates()
                            }
                            modelAdapter.updateProgress(status.modelId, status.fraction, status.message)
                        }
                        is ModelDownloadController.Status.Paused -> {
                            lastRunningModelId = null
                            modelAdapter.setProgressTarget(null)
                            refreshStates()
                        }
                        is ModelDownloadController.Status.Completed -> {
                            lastRunningModelId = null
                            modelAdapter.setProgressTarget(null)
                            refreshStates()
                            Toast.makeText(this@ModelManagerActivity, R.string.download_complete_toast, Toast.LENGTH_SHORT).show()
                            ModelDownloadController.acknowledge()
                        }
                        is ModelDownloadController.Status.Cancelled -> {
                            lastRunningModelId = null
                            modelAdapter.setProgressTarget(null)
                            refreshStates()
                            ModelDownloadController.acknowledge()
                        }
                        is ModelDownloadController.Status.Failed -> {
                            lastRunningModelId = null
                            modelAdapter.setProgressTarget(null)
                            refreshStates()
                            Toast.makeText(
                                this@ModelManagerActivity,
                                AppErrorFormatter.formatDownloadFailure(
                                    context = this@ModelManagerActivity,
                                    error = status.error,
                                    fallbackMessage = status.message,
                                ),
                                Toast.LENGTH_LONG
                            ).show()
                            ModelDownloadController.acknowledge()
                        }
                        // Delivered on busyEvents instead; nothing to render here.
                        is ModelDownloadController.Status.Busy -> Unit
                    }
                }
            }
        }
        // "That tap did nothing because another model is downloading." Comes on
        // its own channel so it never replaces the live Running state.
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                ModelDownloadController.busyEvents.collect { busy ->
                    val running = ModelInfo.findModelFor(busy.runningModelId, LlamaEngine.getActiveBackend(), includeRetired = true)
                        ?: ModelInfo.ALL_KNOWN_MODELS.firstOrNull { it.id == busy.runningModelId }
                    Toast.makeText(
                        this@ModelManagerActivity,
                        getString(
                            R.string.download_busy_other_model,
                            running?.displayName ?: busy.runningModelId
                        ),
                        Toast.LENGTH_SHORT
                    ).show()
                }
            }
        }
    }

    private fun requestDownload(model: ModelInfo) {
        if (model.retired) {
            Toast.makeText(this, R.string.model_retired_download_disabled, Toast.LENGTH_SHORT).show()
            return
        }
        if (ModelDownloadController.isRunning) {
            Toast.makeText(this, R.string.toast_downloading, Toast.LENGTH_SHORT).show()
            return
        }
        if (downloadPreflightInProgress) return
        downloadPreflightInProgress = true
        lifecycleScope.launch {
            try {
                // Wait until native backend probing finishes so a non-Snapdragon phone
                // never starts downloading an HTP-tiled bundle before switching to the
                // standard GGUF repository.
                LlamaEngine.awaitBackendProbed()
                val resolved = ModelInfo.findModelFor(model.id, LlamaEngine.getActiveBackend())
                    ?: return@launch
                val (exists, hasUpdate) = withContext(Dispatchers.IO) {
                    LlamaEngine.modelsExist(this@ModelManagerActivity, resolved) to
                        LlamaEngine.hasBundleUpdate(this@ModelManagerActivity, resolved)
                }
                if (isDestroyed || isFinishing) return@launch
                if (exists && !hasUpdate) {
                    Toast.makeText(this@ModelManagerActivity, R.string.toast_already_downloaded, Toast.LENGTH_SHORT).show()
                    return@launch
                }

                val spaceDecision = withContext(Dispatchers.IO) {
                    StoragePreflight.checkModelDownloadSpace(applicationContext, resolved)
                }
                if (isDestroyed || isFinishing) return@launch
                if (!spaceDecision.hasEnoughSpace) {
                    showInsufficientStorageDialog(resolved.displayName, spaceDecision)
                    return@launch
                }

                if (pendingDownloadModelId == null) {
                    pendingDownloadModelId = resolved.id
                    downloadNotificationPrompt.request()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Download preflight failed for ${model.id}", e)
                if (!isDestroyed && !isFinishing) {
                    val msg = AppErrorFormatter.formatThrowable(
                        context = this@ModelManagerActivity,
                        throwable = e,
                        fallbackRes = R.string.error_backend_preflight_failed,
                        includeDetail = false,
                    )
                    Toast.makeText(this@ModelManagerActivity, msg, Toast.LENGTH_LONG).show()
                }
            } finally {
                downloadPreflightInProgress = false
            }
        }
    }

    private fun showInsufficientStorageDialog(
        modelName: String,
        decision: StoragePreflight.SpaceDecision
    ) {
        if (isDestroyed || isFinishing) return
        AlertDialog.Builder(this)
            .setTitle(R.string.storage_preflight_title)
            .setMessage(
                getString(
                    R.string.storage_preflight_message,
                    modelName,
                    StoragePreflight.formatStorageSize(decision.requiredBytesWithMargin),
                    StoragePreflight.formatStorageSize(decision.availableBytes),
                    StoragePreflight.formatStorageSize(decision.deficitBytes)
                )
            )
            .setPositiveButton(R.string.storage_preflight_ok, null)
            .show()
    }

    private fun startDownloadForModel(modelId: String, knownHasUpdate: Boolean? = null) {
        lifecycleScope.launch {
            try {
                LlamaEngine.awaitBackendProbed()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Download start preflight failed for $modelId", e)
                if (!isDestroyed && !isFinishing) {
                    val msg = AppErrorFormatter.formatThrowable(
                        context = this@ModelManagerActivity,
                        throwable = e,
                        fallbackRes = R.string.error_backend_preflight_failed,
                        includeDetail = false,
                    )
                    Toast.makeText(this@ModelManagerActivity, msg, Toast.LENGTH_LONG).show()
                }
                return@launch
            }
            val model = ModelInfo.findModelFor(modelId, LlamaEngine.getActiveBackend())
                ?: return@launch
            val hasUpdate = knownHasUpdate ?: withContext(Dispatchers.IO) {
                LlamaEngine.hasBundleUpdate(this@ModelManagerActivity, model)
            }
            val shouldUnload = hasUpdate &&
                LlamaEngine.loadedModelId == model.id &&
                engine.state.value is LlamaState.ModelReady
            if (shouldUnload) {
                withContext(Dispatchers.IO) {
                    runCatchingNonCancellation { engine.unloadModel() }
                }
            }
            ModelDownloadService.start(this@ModelManagerActivity, modelId)
        }
    }

    private fun confirmDelete(model: ModelInfo) {
        if (benchmarkJob?.isActive == true) {
            Toast.makeText(this, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
            return
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.delete_dialog_title)
            .setMessage(getString(R.string.delete_dialog_message, model.displayName, model.ggufFileName))
            .setPositiveButton(R.string.delete) { _, _ -> deleteModelFiles(model) }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    private fun deleteModelFiles(model: ModelInfo) {
        lifecycleScope.launch(Dispatchers.IO) {
            // Stop an in-flight download for this model; keep the partial files
            // only if the user cancels deletion (they can't, we already asked).
            if (ModelDownloadController.runningModelId() == model.id) {
                ModelDownloadService.pause(applicationContext)
                kotlinx.coroutines.delay(300)
            }
            // Unload if this is the model currently held by the engine
            // (check loadedModelId, not selectedModelId, because the user may
            // have lazily switched selection before deleting the loaded model).
            if (LlamaEngine.loadedModelId == model.id && engine.state.value is LlamaState.ModelReady) {
                runCatchingNonCancellation { engine.unloadModel() }
            }
            if (model.isImage) {
                try {
                    ImageLocalApiController.onImageModelDeleting(applicationContext, model.id)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.w(TAG, "Image API pre-delete cleanup failed: ${e.message}")
                }
            }
            val dir = File(LlamaEngine.modelDirFor(applicationContext, model))
            // Two independent steps, never short-circuited: the ownership
            // records in shared/ must be released even when the model's own
            // directory still exists (or was deleted partially). With `||`,
            // deleting a fully downloaded model left its shared-file claims
            // behind, and the last 6 GB claim could then never be released.
            val deletedDir = dir.exists() && dir.deleteRecursively()
            ModelStorage.invalidateDigestCacheUnder(applicationContext, dir)
            val releasedExtras = releaseOwnedExtras(model)
            val deleted = deletedDir || releasedExtras
            if (model.isImage) {
                try {
                    ImageLocalApiController.onImageModelDeleted(applicationContext, model.id)
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.w(TAG, "Image API post-delete cleanup failed: ${e.message}")
                }
            }
            val stillPresent = ModelStorage.hasAnyLocalFiles(applicationContext, model)
            if (model.retired && !stillPresent) {
                val storedId = ModelPrefsStore.prefs(applicationContext)
                    .getString(ModelPrefsStore.KEY_SELECTED_MODEL, null)
                if (storedId == model.id) {
                    val fallback = ModelInfo.defaultModelFor(LlamaEngine.getActiveBackend())
                    LlamaEngine.setSelectedModel(applicationContext, fallback.id)
                    LlamaEngine.markModelSwitched(applicationContext)
                }
            }
            withContext(Dispatchers.Main) {
                if (isDestroyed || isFinishing) return@withContext
                val paused = ModelDownloadController.status.value as? ModelDownloadController.Status.Paused
                if (paused?.modelId == model.id) ModelDownloadController.acknowledge()
                updateMemoryBudgetVisibility()
                refreshLocalApi()
                refreshImageApi()
                refreshStates()
                val messageRes = if (deleted) R.string.model_files_deleted else R.string.toast_no_files_to_delete
                Toast.makeText(this@ModelManagerActivity, messageRes, Toast.LENGTH_SHORT).show()
            }
        }
    }

    /**
     * Removes the shared accessory files whose last user is [model].
     * Deleting one model while the other still needs the text encoder / VAE /
     * tokenizer keeps them in place, so switching back never re-downloads
     * ~6 GB. Returns true when at least one file was removed.
     */
    private fun releaseOwnedExtras(model: ModelInfo): Boolean =
        LlamaEngine.releaseExtraFiles(applicationContext, model)

    override fun onResume() {
        super.onResume()
        if (localeSync.syncOnResume(this)) return
        // Keep the loaded model on standalone thresholds while Model Manager is
        // foregrounded in full-screen, or co-resident when in split/multi-window.
        val multiWindow = Build.VERSION.SDK_INT >= Build.VERSION_CODES.N && isInMultiWindowMode
        engine.updateElasticCoResidency(multiWindow)
        engine.refreshLocalApiForegroundService(force = false)
        ImageLocalApiController.refreshForegroundService(applicationContext)
        // Selection may have changed on the home page.
        modelAdapter.updateSelection(selectedModelForMode()?.id ?: "")
        updateMemoryBudgetVisibility()
        refreshImageScale()
        refreshImageParameters()
        refreshKvSnapshotStats()
        if (findViewById<View>(R.id.settings_local_api_panel).isVisible || localApiPort > 0) {
            refreshLocalApi()
        }
        refreshImageApi()
        refreshStates()
    }

    override fun onStop() {
        super.onStop()
        // If the user leaves the app directly from Model Manager (Home / recent
        // apps / another app), MainActivity is already paused and will not get
        // another pause callback; arm co-resident mode here so elastic shrink runs.
        if (!isChangingConfigurations && !isFinishing) {
            engine.updateElasticCoResidency(true)
        }
    }

    override fun onDestroy() {
        for (job in residualAdapterJobs.values) {
            job.cancel()
        }
        residualAdapterJobs.clear()
        if (benchmarkJob?.isActive == true) {
            engine.cancelGeneration()
            benchmarkJob?.cancel()
        }
        benchmarkJob = null
        benchmarkDialog?.dismiss()
        benchmarkDialog = null
        logViewerDialog?.dismiss()
        logViewerDialog = null
        orphanedStorageDialog?.dismiss()
        orphanedStorageDialog = null
        localApiConfigDialog?.dismiss()
        localApiConfigDialog = null
        imageApiKeyDialog?.dismiss()
        imageApiKeyDialog = null
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        super.onDestroy()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        if (downloadNotificationPrompt.awaitingSystemResult) {
            pendingDownloadModelId?.let { outState.putString(KEY_PENDING_DOWNLOAD_MODEL_ID, it) }
        }
    }

    companion object {
        internal fun resolveFreshKvSnapshotClearDecision(
            readFresh: () -> ModelPrefsStore.KvSnapshotStats,
        ): Pair<ModelPrefsStore.KvSnapshotStats, Boolean> {
            val fresh = readFresh()
            return fresh to fresh.hasCachedSnapshots
        }
        private val TAG = ModelManagerActivity::class.java.simpleName
        const val EXTRA_OPEN_IMAGE_TAB = "open_image_tab"
        private const val KEY_CONFIG_MODE_IMAGE = "config_mode_image"
        private const val KEY_PENDING_DOWNLOAD_MODEL_ID = "pending_download_model_id"
    }
}
