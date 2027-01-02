package com.mobiinfer.demo

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.os.Build
import android.os.Bundle
import android.util.Log
import android.view.View
import android.view.WindowManager
import android.widget.EditText
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.Toolbar
import androidx.core.content.ContextCompat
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
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.slider.Slider
import com.mobiinfer.demo.capability.CompatibilityVerdict
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import kotlin.math.roundToInt

/** Model catalog and runtime settings shared with the home page. */
class ModelManagerActivity : AppCompatActivity() {

    private lateinit var recyclerModels: RecyclerView
    private lateinit var sliderImageScale: Slider
    private lateinit var tvImageScaleValue: TextView

    private lateinit var engine: LlamaEngine
    private lateinit var modelAdapter: ModelAdapter
    private lateinit var localApiController: LocalApiSettingsController
    private lateinit var imageApiController: ImageApiSettingsController
    private lateinit var agentToolsController: AgentToolsSettingsController

    private val pendingDownloads = linkedMapOf<String, RuntimeBackend>()
    private val pendingDownloadWarnings = mutableMapOf<String, CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm>()
    private val downloadPreflightInProgress = hashSetOf<String>()
    private var refreshStatesJob: Job? = null
    private val residualAdapterJobs = HashMap<String, Job>()
    private val residualAdapterStates = HashMap<String, ResidualAdapterFamilyUi>()
    private val diagnosticsAndBenchmarkCoordinator: ModelDiagnosticsAndBenchmarkCoordinator by lazy {
        ModelDiagnosticsAndBenchmarkCoordinator(
            activity = this,
            engineProvider = { engine },
            localApiControllerProvider = { localApiController },
        )
    }
    private var orphanedStorageDialog: AlertDialog? = null
    private var downloadStopDialog: AlertDialog? = null
    private var compatibilityDialog: AlertDialog? = null
    private var latestOrphanedDirs: List<ModelStorage.OrphanedModelDir> = emptyList()
    private var orphanedCleanupInProgress = false
    private val reprobeController = CapabilityCardBinder.ReprobeController()
    private var reprobeJob: Job? = null
    private var backendSwitchJob: Job? = null
    private var staticCapabilityFallback: DeviceCapabilityProfile? = null
    private var capabilityDetailsExpanded = false

    private var selectedTab = ModelManagerTab.LLM
    private var sliderImageWidth: Slider? = null
    private var sliderImageHeight: Slider? = null

    private val downloadNotificationPrompt = DownloadNotificationPrompt(this) { proceed ->
        val downloads = pendingDownloads.toList()
        val acceptedWarnings = pendingDownloadWarnings.toMap()
        pendingDownloads.clear()
        pendingDownloadWarnings.clear()
        if (proceed) downloads.forEach { (id, backend) ->
            startAuthorizedDownload(id, backend, acceptedWarnings[id])
        }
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

    private val modelStoragePicker = ModelStoragePicker(this)
    private lateinit var readAloudSettings: ReadAloudSettingsController

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        localeSync.onCreate(this)
        savedInstanceState?.getBundle(KEY_PENDING_DOWNLOADS)?.let { saved ->
            for (id in saved.keySet()) {
                RuntimeBackend.entries.firstOrNull { it.name == saved.getString(id) }?.let { pendingDownloads[id] = it }
            }
        }
        setContentView(R.layout.activity_model_manager)
        modelStoragePicker.restore {
            refreshModelStorageDescription()
            refreshStates()
        }
        findViewById<View>(R.id.btn_model_storage_path).setOnClickListener {
            modelStoragePicker.openSettings()
        }
        refreshModelStorageDescription()
        findViewById<View>(R.id.settings_battery_optimization).setOnClickListener {
            BatteryOptimizationHelper.openBatteryOptimizationSettings(this)
        }
        refreshBatteryOptimizationStatus()
        readAloudSettings = ReadAloudSettingsController(this)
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

        selectedTab = ModelManagerTab.fromPreference(savedInstanceState?.getString(KEY_CONFIG_TAB))
            ?: if (intent.getBooleanExtra(EXTRA_OPEN_IMAGE_TAB, false)) ModelManagerTab.IMAGE else readStoredTab()

        recyclerModels = findViewById(R.id.recycler_models)
        sliderImageScale = findViewById(R.id.slider_image_scale)
        tvImageScaleValue = findViewById(R.id.tv_image_scale_value)

        engine = LlamaEngine.getInstance(applicationContext)
        localApiController = LocalApiSettingsController(
            activity = this,
            engine = engine,
            onShowRuntimeLogs = { diagnosticsAndBenchmarkCoordinator.showRuntimeLogViewerDialog() },
            onRefreshKvSnapshotStats = ::refreshKvSnapshotStats,
            onRequestNotificationPermission = ::maybeRequestLocalApiNotificationPermission,
        )
        imageApiController = ImageApiSettingsController(
            activity = this,
            engine = engine,
            onShowRuntimeLogs = { diagnosticsAndBenchmarkCoordinator.showRuntimeLogViewerDialog() },
            onRequestNotificationPermission = ::maybeRequestLocalApiNotificationPermission,
        )
        agentToolsController = AgentToolsSettingsController(
            activity = this,
            engine = engine,
        )

        localApiController.setup()
        agentToolsController.setup()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            findViewById<View>(R.id.div_linux_shell).isVisible = true
            findViewById<View>(R.id.settings_linux_shell).apply {
                isVisible = true
                setOnClickListener {
                    startActivity(Intent(this@ModelManagerActivity, LinuxShellActivity::class.java))
                }
            }
        }
        setupDeviceCapabilityCard()
        setupInferenceBackend()
        setupModelList()
        ModelImportController(this, ::refreshStates)
        setupOrphanedModelStorage()
        setupHfMirrorSetting()
        setupVisionResolution()
        setupImageScale()
        setupMemoryBudget()
        setupElasticResize()
        setupDmaPacing()
        setupContextSize()
        setupSamplingTemperature()
        setupKvSnapshots()
        setupContextFolding()
        setupKvCachePrecision()
        setupImageParameters()
        imageApiController.setup()
        setupAdvancedAccordion()
        setupDuplexSettings()
        setupAdvancedInferenceAccordion()
        setupRuntimeLogs()
        setupDebugLogs()

        setupTabSelector()
        renderTabContent()
        refreshImageToolSwitch()
        observeDownloads()
        observeBackendChanges(toolbar)
        handleDownloadStopIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (intent.getBooleanExtra(EXTRA_OPEN_IMAGE_TAB, false)) {
            findViewById<MaterialButtonToggleGroup>(R.id.toggle_config_mode).check(R.id.btn_mode_image)
        }
        handleDownloadStopIntent(intent)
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
        val activation = LlamaEngine.imageActivation()
        // The switch reflects the user's choice. A transient fallback or a
        // programmatic refresh must never persist an automatic uncheck.
        toolSwitch.setOnCheckedChangeListener(null)
        toolSwitch.isEnabled = activation == ImageActivation.READY
        toolSwitch.isChecked = ModelPrefsStore.imageToolRequested(ModelPrefsStore.prefs(this))
        toolSwitch.setOnCheckedChangeListener { _, enabled -> LlamaEngine.setImageToolEnabled(this, enabled) }
        val hint = when {
            activation == ImageActivation.CHECKING -> R.string.toast_please_wait_model
            activation == ImageActivation.UNAVAILABLE && LlamaEngine.getActiveBackend().isHexagonNpu ->
                R.string.imagegen_backend_unavailable
            else -> SettingsHintPolicy.stringRes(
                SettingsHintPolicy.resolveImageToolHint(LlamaEngine.getActiveBackend().isHexagonNpu),
            )
        }
        findViewById<TextView?>(R.id.tv_image_tool_description)?.setText(hint)
    }

    private fun observeBackendChanges(toolbar: Toolbar) {
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                combine(LlamaEngine.activeBackendFlow, LlamaEngine.backendProbedFlow) { _, _ -> Unit }
                    .collect {
                        updateBackendSubtitle(toolbar)
                        renderTabContent()
                        refreshImageToolSwitch()
                        renderDeviceCapabilityCard()
                        refreshInferenceBackendUi()
                        updateMemoryBudgetVisibility()
                        refreshContextPresets()
                        if (selectedTab == ModelManagerTab.IMAGE) {
                            refreshImageParameters()
                            imageApiController.refresh()
                        }
                        refreshStates()
                    }
            }
        }
    }

    private fun effectiveRuntimeCapabilities(): RuntimeCapabilities? =
        CapabilityCardBinder.effectiveRuntime(
            baseRuntime = LlamaEngine.runtimeCapabilities,
            latestProfile = reprobeController.latestProfile ?: CapabilityProbeCoordinator.cachedProfile(),
        )

    private fun evaluateModelCompatibility(model: ModelInfo): CompatibilityVerdict =
        RuntimeModelCompatibility.evaluate(
            model = model,
            runtime = effectiveRuntimeCapabilities(),
            probed = LlamaEngine.isBackendProbed(),
            sdkInt = Build.VERSION.SDK_INT,
            abi = Build.SUPPORTED_ABIS.firstOrNull().orEmpty(),
        )

    private fun setupDeviceCapabilityCard() {
        val header = findViewById<View>(R.id.row_capability_header)
        val panel = findViewById<View>(R.id.panel_capability_details)
        val arrow = findViewById<View>(R.id.iv_capability_expand_arrow)
        val toggleButton = findViewById<MaterialButton>(R.id.btn_capability_toggle_details)
        val reprobeButton = findViewById<MaterialButton>(R.id.btn_capability_reprobe)

        fun applyExpanded(animated: Boolean) {
            panel.isVisible = capabilityDetailsExpanded
            toggleButton.setText(
                if (capabilityDetailsExpanded) R.string.capability_card_hide_details
                else R.string.capability_card_show_details
            )
            val targetRotation = if (capabilityDetailsExpanded) 180f else 0f
            if (animated) {
                arrow.animate().rotation(targetRotation).setDuration(180L).start()
            } else {
                arrow.rotation = targetRotation
            }
        }

        val toggleDetails = View.OnClickListener {
            capabilityDetailsExpanded = !capabilityDetailsExpanded
            applyExpanded(animated = true)
        }
        header.setOnClickListener(toggleDetails)
        toggleButton.setOnClickListener(toggleDetails)
        reprobeButton.setOnClickListener { onReprobeCapabilitiesClicked() }

        applyExpanded(animated = false)
        renderDeviceCapabilityCard()

        if (LlamaEngine.runtimeCapabilities?.profile == null &&
            CapabilityProbeCoordinator.cachedProfile() == null
        ) {
            lifecycleScope.launch {
                val fallback = runCatchingNonCancellation {
                    withContext(Dispatchers.IO) { DeviceCapabilityProfile.staticFor(applicationContext) }
                }.getOrNull()
                if (fallback != null && !isDestroyed && !isFinishing) {
                    staticCapabilityFallback = fallback
                    renderDeviceCapabilityCard()
                }
            }
        }
    }

    private fun renderDeviceCapabilityCard() {
        if (isDestroyed || isFinishing) return
        val ui = CapabilityCardBinder.buildCardModel(
            probed = LlamaEngine.isBackendProbed(),
            runtime = effectiveRuntimeCapabilities(),
            latestProfile = reprobeController.latestProfile ?: CapabilityProbeCoordinator.cachedProfile(),
            staticFallback = staticCapabilityFallback,
            quarantine = RuntimeBackendQuarantine.shared,
            reprobeState = reprobeController.state,
        )

        val ramLabel = getString(CapabilityCardBinder.ramTierLabelRes(ui.ramTier))
        val vmemLabel = getString(CapabilityCardBinder.vmemTierLabelRes(ui.vmemTier))
        val hexShort = formatHexagonShortSummary(ui.hexagon)
        val vkShort = getString(CapabilityCardBinder.backendStatusLabelRes(ui.vulkan.status))

        findViewById<TextView>(R.id.tv_capability_summary).text = getString(
            R.string.capability_card_summary_format,
            ramLabel,
            vmemLabel,
            hexShort,
            vkShort,
        )

        val badge = findViewById<TextView>(R.id.tv_capability_status_badge)
        badge.setText(ui.badgeRes)
        val (badgeBgRes, badgeTextRes) = when (ui.overallTone) {
            CapabilityCardBinder.CardTone.READY ->
                R.color.state_success_container to R.color.on_state_success_container
            CapabilityCardBinder.CardTone.PROBING ->
                R.color.primary_container to R.color.on_primary_container
            CapabilityCardBinder.CardTone.LIMITED ->
                R.color.secondary_container to R.color.on_secondary_container
            CapabilityCardBinder.CardTone.WARNING ->
                R.color.state_warning_container to R.color.on_state_warning_container
            CapabilityCardBinder.CardTone.ERROR ->
                R.color.error_container to R.color.on_error_container
        }
        ViewCompat.setBackgroundTintList(badge, ColorStateList.valueOf(getColor(badgeBgRes)))
        badge.setTextColor(getColor(badgeTextRes))

        findViewById<View>(R.id.banner_capability_hyperos).isVisible = ui.hyperOsDmaBufCapped
        val unverifiedNpuBanner = findViewById<View?>(R.id.banner_capability_unverified_npu)
        unverifiedNpuBanner?.isVisible = ui.unverifiedNpuHardware
        if (ui.unverifiedNpuHardware) {
            val noticeRes = if (LlamaEngine.getActiveBackend().isHexagonNpu) {
                R.string.home_chipset_unverified_npu_manual
            } else {
                R.string.home_chipset_unverified_npu_vulkan
            }
            findViewById<TextView?>(R.id.tv_capability_unverified_npu_notice)?.setText(noticeRes)
        }

        val quarantineBanner = findViewById<View>(R.id.banner_capability_quarantine)
        quarantineBanner.isVisible = ui.hasSessionQuarantine
        if (ui.hasSessionQuarantine) {
            val formattedEntries = ui.quarantinedBackends.joinToString(", ") { entry ->
                val backendName = getString(CapabilityCardBinder.quarantineBackendLabelRes(entry.backend))
                "$backendName (${entry.reasonCode})"
            }
            findViewById<TextView>(R.id.tv_capability_quarantine_notice).text = getString(
                R.string.capability_quarantine_notice,
                formattedEntries,
            )
        }

        val reprobeStatusView = findViewById<TextView>(R.id.tv_capability_reprobe_status)
        when (val reprobe = ui.reprobeState) {
            CapabilityCardBinder.ReprobeState.Idle -> {
                reprobeStatusView.isVisible = false
            }
            CapabilityCardBinder.ReprobeState.Probing -> {
                reprobeStatusView.isVisible = true
                reprobeStatusView.setTextColor(getColor(R.color.primary))
                reprobeStatusView.setText(R.string.capability_reprobe_in_progress)
            }
            is CapabilityCardBinder.ReprobeState.Succeeded -> {
                reprobeStatusView.isVisible = true
                if (reprobe.restartRequired) {
                    reprobeStatusView.setTextColor(getColor(R.color.primary))
                    reprobeStatusView.setText(R.string.capability_reprobe_done_restart)
                } else {
                    reprobeStatusView.setTextColor(getColor(R.color.state_success))
                    reprobeStatusView.text = if (reprobe.durationMs > 0L) {
                        getString(R.string.capability_reprobe_done_ms, reprobe.durationMs)
                    } else {
                        getString(R.string.capability_reprobe_done)
                    }
                }
            }
            is CapabilityCardBinder.ReprobeState.ConservativeFallback -> {
                reprobeStatusView.isVisible = true
                reprobeStatusView.setTextColor(getColor(R.color.state_warning))
                reprobeStatusView.setText(
                    if (reprobe.hasTimeout && !reprobe.hasFailure) R.string.capability_reprobe_timeout_fallback
                    else R.string.capability_reprobe_partial_fallback
                )
            }
            CapabilityCardBinder.ReprobeState.Failed -> {
                reprobeStatusView.isVisible = true
                reprobeStatusView.setTextColor(getColor(R.color.error))
                reprobeStatusView.setText(R.string.capability_reprobe_failed_fallback)
            }
        }

        findViewById<TextView>(R.id.tv_capability_memory_detail).text = getString(
            R.string.capability_detail_memory_format,
            ramLabel,
            vmemLabel,
        )
        findViewById<TextView>(R.id.tv_capability_hexagon_detail).text =
            formatHexagonDetail(ui.hexagon)
        findViewById<TextView>(R.id.tv_capability_vulkan_detail).text =
            formatVulkanDetail(ui.vulkan)

        val reprobeBtn = findViewById<MaterialButton>(R.id.btn_capability_reprobe)
        reprobeBtn.isEnabled = ui.reprobeButtonEnabled
        reprobeBtn.setText(
            if (ui.reprobeButtonBusy) R.string.capability_reprobe_busy_action
            else R.string.capability_reprobe_action
        )
        findViewById<ProgressBar>(R.id.progress_capability_reprobe).isVisible = ui.reprobeButtonBusy
    }

    private fun formatHexagonShortSummary(hex: CapabilityCardBinder.HexagonSummary): String {
        val statusLabel = getString(CapabilityCardBinder.backendStatusLabelRes(hex.status))
        val archTag = CapabilityCardBinder.formatHexagonArchTag(hex)
        return if (archTag != null) "$statusLabel ($archTag)" else statusLabel
    }

    private fun formatHexagonDetail(hex: CapabilityCardBinder.HexagonSummary): String {
        val parts = ArrayList<String>(4)
        parts.add(getString(CapabilityCardBinder.backendStatusLabelRes(hex.status)))
        CapabilityCardBinder.formatHexagonArchTag(hex)?.let { tag ->
            parts.add(getString(R.string.capability_detail_skel_format, tag))
        }
        formatSmokeSummary(hex.smokeOps, hex.failedOps, hex.reasonCode)?.let(parts::add)
        return parts.joinToString(" · ")
    }

    private fun formatVulkanDetail(vk: CapabilityCardBinder.VulkanSummary): String {
        val parts = ArrayList<String>(3)
        parts.add(getString(CapabilityCardBinder.backendStatusLabelRes(vk.status)))
        formatSmokeSummary(vk.smokeOps, vk.failedOps, vk.reasonCode)?.let(parts::add)
        return parts.joinToString(" · ")
    }

    private fun formatSmokeSummary(
        smokeOps: List<String>,
        failedOps: List<String>,
        reasonCode: String,
    ): String? {
        val segments = ArrayList<String>(3)
        if (smokeOps.isNotEmpty()) {
            segments.add(getString(R.string.capability_detail_smoke_passed, smokeOps.joinToString(", ")))
        }
        if (failedOps.isNotEmpty()) {
            segments.add(getString(R.string.capability_detail_smoke_failed, failedOps.joinToString(", ")))
        }
        if (reasonCode.isNotEmpty()) {
            segments.add(getString(R.string.capability_detail_reason_code, reasonCode))
        }
        return if (segments.isEmpty()) null else segments.joinToString(" · ")
    }

    private fun onReprobeCapabilitiesClicked() {
        if (isDestroyed || isFinishing) return
        if (reprobeJob?.isActive == true) return
        val isMediaTek = LlamaEngine.isMediaTekDevice()
        val allowedMask = CapabilityCardBinder.manualReprobeAllowedMask(isMediaTek)
        val quarantine = RuntimeBackendQuarantine.shared
        val quarantineAtStart = quarantine.activeRecords()
        reprobeJob = lifecycleScope.launch {
            reprobeController.runManualReprobe(
                allowedMask = allowedMask,
                baseRuntimeProvider = { LlamaEngine.runtimeCapabilities },
                clearPersistentCache = {
                    withContext(Dispatchers.IO) {
                        CapabilityCardBinder.clearPersistentProbeCache(applicationContext.noBackupFilesDir)
                    }
                },
                onBackendRevalidated = { backend ->
                    val runtimeBackend = when (backend) {
                        ProbeBackend.HEXAGON -> RuntimeBackendQuarantine.Backend.HEXAGON
                        ProbeBackend.VULKAN -> RuntimeBackendQuarantine.Backend.VULKAN
                    }
                    quarantineAtStart[runtimeBackend]?.let(quarantine::clearIfUnchanged)
                },
                runProbe = { mask ->
                    CapabilityProbeCoordinator.ensureProfile(
                        context = applicationContext,
                        allowed = mask,
                        force = true,
                        hexagonUnsupportedByPolicy = isMediaTek,
                    )
                },
                preferenceProvider = {
                    LlamaEngine.getInferenceBackendPreference(this@ModelManagerActivity)
                },
                onStateUpdated = { state, _ ->
                    if (!isDestroyed && !isFinishing) {
                        renderDeviceCapabilityCard()
                        refreshInferenceBackendUi()
                        if (state !is CapabilityCardBinder.ReprobeState.Probing) {
                            if (selectedTab == ModelManagerTab.OMNI) renderTabContent()
                            refreshImageToolSwitch()
                            if (::modelAdapter.isInitialized) {
                                modelAdapter.refreshCompatibility()
                            }
                            refreshStates()
                        }
                    }
                },
            )
        }
    }

    private fun setupInferenceBackend() {
        val options: List<Pair<InferenceBackendPreference, MaterialButton>> = listOf(
            InferenceBackendPreference.AUTO to findViewById(R.id.btn_backend_auto),
            InferenceBackendPreference.NPU to findViewById(R.id.btn_backend_npu),
            InferenceBackendPreference.VULKAN to findViewById(R.id.btn_backend_vulkan),
        )
        for ((pref, btn) in options) {
            btn.setOnClickListener { onInferenceBackendSelected(pref) }
        }
        refreshInferenceBackendUi()
    }

    private fun inferenceBackendOptionLabelRes(preference: InferenceBackendPreference): Int = when (preference) {
        InferenceBackendPreference.AUTO -> R.string.inference_backend_option_auto
        InferenceBackendPreference.NPU -> R.string.inference_backend_option_npu
        InferenceBackendPreference.VULKAN -> R.string.inference_backend_option_vulkan
    }

    private fun refreshInferenceBackendUi() {
        if (isDestroyed || isFinishing) return
        val valueView = findViewById<TextView?>(R.id.tv_inference_backend_value) ?: return
        val statusView = findViewById<TextView?>(R.id.tv_inference_backend_status) ?: return
        val btnAuto = findViewById<MaterialButton?>(R.id.btn_backend_auto) ?: return
        val btnNpu = findViewById<MaterialButton?>(R.id.btn_backend_npu) ?: return
        val btnVulkan = findViewById<MaterialButton?>(R.id.btn_backend_vulkan) ?: return

        val probed = LlamaEngine.isBackendProbed()
        val activeBackend = LlamaEngine.getActiveBackend()
        val selectedPref = LlamaEngine.getInferenceBackendPreference(this)
        val profile = reprobeController.latestProfile
            ?: effectiveRuntimeCapabilities()?.profile
            ?: CapabilityProbeCoordinator.cachedProfile()
        val socModel = LlamaEngine.deviceSocModel
        val mediaTek = LlamaEngine.isMediaTekDevice()
        val npuAvailable = !probed || InferenceBackendPolicy.canSelectNpu(
            profile = profile,
            socModel = socModel,
            mediaTek = mediaTek,
            activeBackend = activeBackend,
        )
        val vulkanAvailable = !probed || InferenceBackendPolicy.canSelectVulkan(
            profile = profile,
            activeBackend = activeBackend,
        )
        val switching = backendSwitchJob?.isActive == true

        styleContextPresetButton(btnAuto, selectedPref == InferenceBackendPreference.AUTO)
        styleContextPresetButton(btnNpu, selectedPref == InferenceBackendPreference.NPU)
        styleContextPresetButton(btnVulkan, selectedPref == InferenceBackendPreference.VULKAN)

        btnAuto.isEnabled = !switching
        btnNpu.isEnabled = !switching
        btnVulkan.isEnabled = !switching
        btnNpu.alpha = if (npuAvailable) 1f else 0.45f
        btnVulkan.alpha = if (vulkanAvailable) 1f else 0.45f

        val activeShortLabel = when {
            !probed -> getString(R.string.home_chipset_checking)
            activeBackend.isHexagonNpu -> getString(R.string.inference_backend_option_npu)
            activeBackend == RuntimeBackend.GPU_VULKAN -> getString(R.string.inference_backend_option_vulkan)
            else -> activeBackend.badge
        }
        valueView.text = activeShortLabel

        val unverifiedNpu = probed && InferenceBackendPolicy.hasUnverifiedNpuHardware(profile, socModel)
        when {
            switching -> {
                statusView.setTextColor(getColor(R.color.primary))
                statusView.setText(R.string.inference_backend_status_switching)
            }
            !probed -> {
                statusView.setTextColor(getColor(R.color.settings_text_secondary))
                statusView.setText(R.string.home_chipset_checking)
            }
            unverifiedNpu && activeBackend == RuntimeBackend.GPU_VULKAN &&
                selectedPref == InferenceBackendPreference.AUTO -> {
                statusView.setTextColor(getColor(R.color.welcome_chipset_standard))
                statusView.setText(R.string.home_chipset_unverified_npu_vulkan)
            }
            unverifiedNpu && activeBackend.isHexagonNpu -> {
                statusView.setTextColor(getColor(R.color.welcome_chipset_standard))
                statusView.setText(R.string.home_chipset_unverified_npu_manual)
            }
            else -> {
                val activeDesc = LlamaEngine.getActiveBackendDescription().ifBlank { activeShortLabel }
                statusView.setTextColor(getColor(R.color.settings_text_secondary))
                statusView.text = getString(R.string.inference_backend_status_active, activeDesc)
            }
        }
    }

    private fun onInferenceBackendSelected(preference: InferenceBackendPreference) {
        if (isDestroyed || isFinishing) return
        if (backendSwitchJob?.isActive == true) return
        val current = LlamaEngine.getInferenceBackendPreference(this)
        if (current == preference) return

        val probed = LlamaEngine.isBackendProbed()
        val profile = reprobeController.latestProfile
            ?: effectiveRuntimeCapabilities()?.profile
            ?: CapabilityProbeCoordinator.cachedProfile()
        val socModel = LlamaEngine.deviceSocModel
        val mediaTek = LlamaEngine.isMediaTekDevice()
        val activeBackend = LlamaEngine.getActiveBackend()

        if (probed && preference == InferenceBackendPreference.NPU &&
            !InferenceBackendPolicy.canSelectNpu(profile, socModel, mediaTek, activeBackend)
        ) {
            Toast.makeText(this, R.string.inference_backend_npu_unavailable, Toast.LENGTH_SHORT).show()
            return
        }
        if (probed && preference == InferenceBackendPreference.VULKAN &&
            !InferenceBackendPolicy.canSelectVulkan(profile, activeBackend)
        ) {
            Toast.makeText(this, R.string.inference_backend_vulkan_unavailable, Toast.LENGTH_SHORT).show()
            return
        }

        backendSwitchJob = lifecycleScope.launch {
            refreshInferenceBackendUi()
            val result = try {
                engine.switchInferenceBackend(preference)
            } finally {
                backendSwitchJob = null
                if (!isDestroyed && !isFinishing) {
                    refreshInferenceBackendUi()
                }
            }
            if (isDestroyed || isFinishing) return@launch
            if (result.busyRejected) {
                Toast.makeText(
                    this@ModelManagerActivity,
                    R.string.inference_backend_busy_toast,
                    Toast.LENGTH_SHORT,
                ).show()
                return@launch
            }
            findViewById<Toolbar?>(R.id.toolbar)?.let(::updateBackendSubtitle)
            renderTabContent()
            refreshImageToolSwitch()
            renderDeviceCapabilityCard()
            refreshInferenceBackendUi()
            updateMemoryBudgetVisibility()
            refreshContextPresets()
            refreshStates()
            val label = getString(inferenceBackendOptionLabelRes(preference))
            val message = if (result.restartRequired) {
                getString(R.string.inference_backend_restart_required_toast, label)
            } else {
                val activeLabel = result.description.ifBlank { label }
                getString(R.string.inference_backend_switched_toast, activeLabel)
            }
            Toast.makeText(this@ModelManagerActivity, message, Toast.LENGTH_SHORT).show()
        }
    }

    private fun setupRuntimeLogs() {
        findViewById<MaterialButton>(R.id.btn_view_runtime_logs).setOnClickListener {
            diagnosticsAndBenchmarkCoordinator.showRuntimeLogViewerDialog()
        }
        findViewById<MaterialButton>(R.id.btn_run_benchmark).setOnClickListener {
            diagnosticsAndBenchmarkCoordinator.onRunBenchmarkClicked()
        }
        val btnExport = findViewById<MaterialButton>(R.id.btn_export_diagnostics)
        btnExport.setOnClickListener {
            diagnosticsAndBenchmarkCoordinator.exportDiagnosticsReport(btnExport)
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
            if (stats.entryCount == 0) {
                Toast.makeText(this@ModelManagerActivity, R.string.clean_incomplete_downloads_empty, Toast.LENGTH_SHORT).show()
                return@launch
            }
            AlertDialog.Builder(this@ModelManagerActivity)
                .setTitle(R.string.clean_incomplete_downloads_confirm_title)
                .setMessage(
                    getString(
                        R.string.clean_incomplete_downloads_confirm_message,
                        stats.entryCount,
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
                                ModelStorage.cleanIncompleteDownloads(applicationContext)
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
                                refreshStates()
                                Toast.makeText(
                                    this@ModelManagerActivity,
                                    getString(
                                        R.string.clean_incomplete_downloads_done,
                                        result.deletedEntries,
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
            if (!slider.isEnabled || !fromUser) return@addOnChangeListener
            val tokens = PrefillProgress.alignContextSize(
                value.roundToInt(),
                LlamaEngine.MIN_CONTEXT_SIZE,
                LlamaEngine.getMaxContextSize(this),
                LlamaEngine.CONTEXT_SIZE_STEP
            )
            showValue(tokens)
            LlamaEngine.setContextSize(this, tokens)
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
        val spec = ModelPrefsStore.computeContextSliderSpec(maxSize, currentSize)
        slider.isEnabled = spec.enabled
        slider.valueFrom = spec.valueFrom
        slider.stepSize = spec.stepSize
        // Move the thumb inside the new range before shrinking it.
        if (slider.value > spec.valueTo) {
            slider.value = spec.value
        }
        slider.valueTo = spec.valueTo
        slider.value = spec.value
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

    private fun updateTabToggleStyles() {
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
        for ((tab, id) in TAB_BUTTON_IDS) {
            style(findViewById(id), tab == selectedTab)
        }
    }

    private fun setupAdvancedInferenceAccordion() {
        val header = findViewById<com.google.android.material.button.MaterialButton>(R.id.btn_advanced_inference)
        val body = findViewById<View>(R.id.panel_advanced_inference)
        findViewById<TextView>(R.id.tv_kv_cache_precision_experimental_hint).text =
            getString(R.string.kv_cache_precision_tq4_hint, *emptyArray<Any>())
        ViewCompat.setStateDescription(header, getString(R.string.advanced_inference_collapsed))
        header.setOnClickListener {
            body.isVisible = !body.isVisible
            header.icon = ContextCompat.getDrawable(this, R.drawable.ic_chevron_right)?.let {
                if (body.isVisible) android.graphics.drawable.RotateDrawable().apply {
                    drawable = it
                    fromDegrees = 90f
                    toDegrees = 90f
                    level = 10_000
                } else it
            }
            ViewCompat.setStateDescription(header, getString(
                if (body.isVisible) R.string.advanced_inference_expanded else R.string.advanced_inference_collapsed,
            ))
        }
    }

    private fun setupDuplexSettings() {
        val reader = findViewById<android.widget.CompoundButton>(R.id.switch_omni_screen_reader)
        val setup = findViewById<View>(R.id.btn_omni_screen_reader_setup)
        fun guide() {
            OmniAccessibilitySetupHelper.showGuidedSetupDialog(this, onOpenSettings = {}) { ready ->
                setup.isVisible = reader.isChecked && !ready
            }
        }
        reader.isChecked = OmniAccessibilityService.isOptInEnabled(this)
        setup.isVisible = reader.isChecked && !OmniAccessibilitySetupHelper.isReady(this)
        setup.setOnClickListener { guide() }
        reader.setOnCheckedChangeListener { _, enabled ->
            OmniAccessibilityService.setOptInEnabled(this, enabled)
            setup.isVisible = enabled && !OmniAccessibilitySetupHelper.isReady(this)
            if (setup.isVisible) guide()
        }
        findViewById<View>(R.id.btn_omni_voice_preset).setOnClickListener {
            lifecycleScope.launch {
                val options = withContext(Dispatchers.IO) {
                    ModelStorage.ensureDigestCacheLoaded(applicationContext)
                    OmniVoicePresetRegistry.discoverInstalledOptions(
                        models = ModelInfo.availableModelsFor(
                            backend = RuntimeBackend.NPU_HEXAGON,
                            includeInstalledRetired = { it.supportsDuplex },
                        ),
                        isInstalled = { ModelStorage.modelsExist(applicationContext, it) },
                        token2wavDir = { ModelStorage.token2wavDirPath(applicationContext, it)?.let(::File) },
                        activeModelId = LlamaEngine.getSelectedModel(applicationContext).id,
                        nt2Requested = { OmniEngine.requestsNt2PromptCache() },
                    )
                }
                if (isFinishing || isDestroyed) return@launch
                OmniVoicePresetRegistry.showVoicePresetPickerDialog(
                    this@ModelManagerActivity, options, ModelPrefsStore.prefs(this@ModelManagerActivity),
                )
            }
        }
        findViewById<View>(R.id.btn_omni_overlay_permission).setOnClickListener {
            startActivity(OmniFloatingOverlayController.buildOverlayPermissionIntent(this))
        }
        val mediaAudioSwitch = findViewById<MaterialSwitch>(R.id.switch_omni_duplex_media_audio)
        mediaAudioSwitch.isChecked = ModelPrefsStore.getDuplexMediaAudioEnabled(this)
        mediaAudioSwitch.setOnCheckedChangeListener { _, enabled ->
            ModelPrefsStore.setDuplexMediaAudioEnabled(this, enabled)
        }
        val bargeInButtons: List<Pair<DuplexBargeInSensitivity, MaterialButton>> = listOf(
            DuplexBargeInSensitivity.HIGH to findViewById(R.id.btn_omni_barge_in_high),
            DuplexBargeInSensitivity.BALANCED to findViewById(R.id.btn_omni_barge_in_balanced),
            DuplexBargeInSensitivity.LOW to findViewById(R.id.btn_omni_barge_in_low),
        )
        fun renderBargeInSensitivity(selected: DuplexBargeInSensitivity) {
            for ((level, button) in bargeInButtons) {
                styleContextPresetButton(button, level == selected)
            }
        }
        renderBargeInSensitivity(ModelPrefsStore.getDuplexBargeInSensitivity(this))
        for ((level, button) in bargeInButtons) {
            button.setOnClickListener {
                ModelPrefsStore.setDuplexBargeInSensitivity(this, level)
                renderBargeInSensitivity(level)
            }
        }
        val debugHudSwitch = findViewById<MaterialSwitch>(R.id.switch_omni_duplex_debug_hud)
        debugHudSwitch.isChecked = ModelPrefsStore.getDuplexDebugHudEnabled(this)
        debugHudSwitch.setOnCheckedChangeListener { _, enabled ->
            ModelPrefsStore.setDuplexDebugHudEnabled(this, enabled)
        }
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
                val path = if (enable) {
                    if (!ModelPrefsStore.isModelStorageConfirmed(this@ModelManagerActivity)) {
                        val installed = withContext(Dispatchers.IO) {
                            ResidualAdapterManager.verifiedPathOrNull(applicationContext, spec) != null
                        }
                        if (!installed && !modelStoragePicker.ensureConfirmed()) return@launch
                    }
                    ResidualAdapterManager.ensureDownloaded(applicationContext, model.id).absolutePath
                } else {
                    null
                }
                val toastRes = if (ModelPrefsStore.isXiaomiDevice()) {
                    ModelPrefsStore.setResidualAdapterEnabled(applicationContext, model.id, enable)
                    val deferred = engine.residualAdapterAction(model.id) ==
                        ResidualAdapterManager.LoadedModelAction.DEFERRED_RELOAD
                    when {
                        deferred && enable -> R.string.model_uncensored_enabled_reload_toast
                        deferred -> R.string.model_uncensored_disabled_reload_toast
                        enable -> R.string.model_uncensored_enabled_toast
                        else -> R.string.model_uncensored_disabled_toast
                    }
                } else {
                    val applied = engine.applyResidualAdapterLive(model.id, enable, path)
                    when {
                        enable && applied -> R.string.model_uncensored_enabled_toast
                        applied -> R.string.model_uncensored_disabled_toast
                        else -> R.string.model_uncensored_failed_toast
                    }
                }
                val enabled = ModelPrefsStore.isResidualAdapterEnabled(applicationContext, model.id)
                val ui = ResidualAdapterFamilyUi(enabled = enabled, busy = false)
                residualAdapterStates[familyKey] = ui
                if (!isDestroyed && !isFinishing) {
                    modelAdapter.updateResidualAdapterFamilyState(familyKey, ui)
                    Toast.makeText(this@ModelManagerActivity, toastRes, Toast.LENGTH_SHORT).show()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                val ui = ResidualAdapterFamilyUi(enabled = previousEnabled, busy = false)
                residualAdapterStates[familyKey] = ui
                if (!isDestroyed && !isFinishing) {
                    modelAdapter.updateResidualAdapterFamilyState(familyKey, ui)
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
        toggle.isChecked = ModelPrefsStore.isElasticResizeEnabled(this)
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

    private fun setupContextFolding() {
        val toggle = findViewById<MaterialSwitch>(R.id.switch_context_folding)
        toggle.isChecked = ModelPrefsStore.isContextFoldingEnabled(this)
        toggle.setOnCheckedChangeListener { _, enabled ->
            ModelPrefsStore.setContextFoldingEnabled(this, enabled)
            RuntimeLogBuffer.log("context-fold", "Enabled=$enabled")
            if (!isDestroyed && !isFinishing) {
                Toast.makeText(
                    this,
                    if (enabled) R.string.context_folding_enabled_toast else R.string.context_folding_disabled_toast,
                    Toast.LENGTH_SHORT
                ).show()
            }
        }
    }

    private fun setupKvCachePrecision() {
        val valueView = findViewById<TextView>(R.id.tv_kv_cache_precision_value)
        val experimentalHint = findViewById<TextView>(R.id.tv_kv_cache_precision_experimental_hint)
        val options: List<Pair<String, MaterialButton>> = listOf(
            ModelPrefsStore.KV_PRECISION_AUTO to findViewById(R.id.btn_kv_auto),
            ModelPrefsStore.KV_PRECISION_F16 to findViewById(R.id.btn_kv_f16),
            ModelPrefsStore.KV_PRECISION_Q8_0 to findViewById(R.id.btn_kv_q8),
            ModelPrefsStore.KV_PRECISION_TQ4_0 to findViewById(R.id.btn_kv_tq4),
        )

        fun labelResFor(mode: String): Int = when (mode) {
            ModelPrefsStore.KV_PRECISION_F16 -> R.string.kv_cache_precision_f16
            ModelPrefsStore.KV_PRECISION_Q8_0 -> R.string.kv_cache_precision_q8
            ModelPrefsStore.KV_PRECISION_TQ4_0 -> R.string.kv_cache_precision_tq4_full
            else -> R.string.kv_cache_precision_auto
        }

        fun render(selected: String) {
            valueView.setText(labelResFor(selected))
            experimentalHint.visibility = if (selected == ModelPrefsStore.KV_PRECISION_TQ4_0) {
                View.VISIBLE
            } else {
                View.GONE
            }
            for ((mode, btn) in options) {
                styleContextPresetButton(btn, mode == selected)
            }
        }

        render(ModelPrefsStore.getKvCachePrecision(this))
        for ((mode, btn) in options) {
            btn.setOnClickListener {
                val previous = ModelPrefsStore.getKvCachePrecision(this)
                if (previous == mode) return@setOnClickListener
                ModelPrefsStore.setKvCachePrecision(this, mode)
                render(mode)
                RuntimeLogBuffer.log("kv-cache", "Precision=$mode")
                if (!isDestroyed && !isFinishing) {
                    Toast.makeText(
                        this,
                        getString(R.string.kv_cache_precision_changed_toast, getString(labelResFor(mode))),
                        Toast.LENGTH_SHORT
                    ).show()
                }
            }
        }
    }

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

        val elasticVisibility = if (isMoe && !selectedModel.hasFixedExpertWindow) View.VISIBLE else View.GONE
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

    private fun selectedModelForTab(): ModelInfo? =
        LlamaEngine.getSelectedModel(this).takeIf { ModelManagerTab.forModel(it) == selectedTab }

    private fun selectModel(model: ModelInfo) {
        val previous = LlamaEngine.getSelectedModel(this)
        if (localApiController.isBusy || diagnosticsAndBenchmarkCoordinator.isBenchmarkRunning) {
            modelAdapter.updateSelection(previous.id)
            Toast.makeText(this, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
            return
        }
        if ((model.isLocal || (!model.hasRemoteSources && !model.hasDirectUrls)) &&
            modelAdapter.stateOf(model.id) != ModelRowState.READY
        ) {
            modelAdapter.updateSelection(previous.id)
            Toast.makeText(this, R.string.local_import_unavailable, Toast.LENGTH_LONG).show()
            return
        }
        if (model.retired && modelAdapter.stateOf(model.id) != ModelRowState.READY) {
            modelAdapter.updateSelection(previous.id)
            Toast.makeText(this, R.string.model_retired_incomplete_toast, Toast.LENGTH_SHORT).show()
            return
        }
        val verdict = evaluateModelCompatibility(model)
        when (val gate = CapabilityCardBinder.evaluateActionGate(verdict)) {
            is CapabilityCardBinder.ActionGateDecision.HardBlock -> {
                modelAdapter.updateSelection(previous.id)
                showCompatibilityBlockedDialog(model, gate.reasonResIds)
                return
            }
            is CapabilityCardBinder.ActionGateDecision.PendingBlock -> {
                modelAdapter.updateSelection(previous.id)
                Toast.makeText(this, gate.reasonResIds.first(), Toast.LENGTH_LONG).show()
                return
            }
            is CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm -> {
                modelAdapter.updateSelection(previous.id)
                showCompatibilityWarningDialog(
                    model = model,
                    action = CapabilityCardBinder.ActionType.ACTIVATE,
                    severity = gate.severity,
                    reasonResIds = gate.reasonResIds,
                ) {
                    if (isDestroyed || isFinishing) return@showCompatibilityWarningDialog
                    if (localApiController.isBusy || diagnosticsAndBenchmarkCoordinator.isBenchmarkRunning) {
                        Toast.makeText(this, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
                        return@showCompatibilityWarningDialog
                    }
                    when (val rechecked = CapabilityCardBinder.evaluateActionGate(evaluateModelCompatibility(model))) {
                        is CapabilityCardBinder.ActionGateDecision.HardBlock -> {
                            showCompatibilityBlockedDialog(model, rechecked.reasonResIds)
                            return@showCompatibilityWarningDialog
                        }
                        is CapabilityCardBinder.ActionGateDecision.PendingBlock -> {
                            Toast.makeText(this, rechecked.reasonResIds.first(), Toast.LENGTH_LONG).show()
                            return@showCompatibilityWarningDialog
                        }
                        else -> Unit
                    }
                    val currentPrevious = LlamaEngine.getSelectedModel(this)
                    commitModelSelection(model, currentPrevious)
                }
                return
            }
            CapabilityCardBinder.ActionGateDecision.Allow -> {
                commitModelSelection(model, previous)
            }
        }
    }

    private fun commitModelSelection(model: ModelInfo, previous: ModelInfo): Boolean {
        val state = modelAdapter.stateOf(model.id)
        if (model.isOmni && model.supportsDuplex && !model.isLocal &&
            state != ModelRowState.READY && state != ModelRowState.UPDATE_AVAILABLE
        ) {
            modelAdapter.updateSelection(previous.id)
            Toast.makeText(this, R.string.toast_model_not_found, Toast.LENGTH_SHORT).show()
            return false
        }
        if (model.id != previous.id) {
            LlamaEngine.setSelectedModel(this, model.id)
            ImageIdleReleaseController.onModelSelectionChanged(model.id)
            lifecycleScope.launch {
                engine.stopLocalApi()
                localApiController.refresh()
            }
        } else if (!LlamaEngine.confirmFallbackSelection(this, model.id) && !model.isOmni) {
            return false
        }
        updateMemoryBudgetVisibility()
        refreshImageScale()
        refreshImageParameters()
        val notice = if (state == ModelRowState.READY || state == ModelRowState.UPDATE_AVAILABLE) {
            getString(R.string.model_switched_lazy, ModelFamilyGroup.localizedDisplayName(this, model))
        } else {
            getString(R.string.model_not_downloaded_hint)
        }
        Toast.makeText(this, notice, Toast.LENGTH_SHORT).show()
        if (model.isOmni) {
            startActivity(Intent(this, MainActivity::class.java))
            finish()
        } else {
            // Only update selection state here so the clicked row stays in
            // place; selected-first ordering is applied on the next refresh.
            modelAdapter.updateSelection(model.id)
        }
        return true
    }

    private fun formatCompatibilityReasons(reasonResIds: List<Int>): String =
        reasonResIds.joinToString("\n") { resId -> "• ${getString(resId)}" }

    private fun showCompatibilityBlockedDialog(model: ModelInfo, reasonResIds: List<Int>) {
        if (isDestroyed || isFinishing) return
        val modelName = ModelFamilyGroup.localizedDisplayName(this, model)
        compatibilityDialog?.dismiss()
        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.compat_dialog_blocked_title)
            .setMessage(
                getString(
                    R.string.compat_dialog_blocked_message,
                    modelName,
                    formatCompatibilityReasons(reasonResIds),
                )
            )
            .setPositiveButton(android.R.string.ok, null)
            .create()
        dialog.setOnDismissListener {
            if (compatibilityDialog === dialog) compatibilityDialog = null
        }
        compatibilityDialog = dialog
        dialog.show()
    }

    private fun showCompatibilityWarningDialog(
        model: ModelInfo,
        action: CapabilityCardBinder.ActionType,
        severity: CapabilityCardBinder.WarningSeverity,
        reasonResIds: List<Int>,
        onConfirm: () -> Unit,
    ) {
        if (isDestroyed || isFinishing) return
        val modelName = ModelFamilyGroup.localizedDisplayName(this, model)
        compatibilityDialog?.dismiss()
        val dialog = AlertDialog.Builder(this)
            .setTitle(CapabilityCardBinder.softWarningTitleRes(severity))
            .setMessage(
                getString(
                    R.string.compat_dialog_warning_message,
                    modelName,
                    formatCompatibilityReasons(reasonResIds),
                )
            )
            .setPositiveButton(CapabilityCardBinder.softWarningConfirmButtonRes(action)) { _, _ ->
                onConfirm()
            }
            .setNegativeButton(R.string.cancel, null)
            .create()
        dialog.setOnDismissListener {
            if (compatibilityDialog === dialog) compatibilityDialog = null
        }
        compatibilityDialog = dialog
        dialog.show()
    }

    private fun setupOrphanedModelStorage() {
        findViewById<MaterialButton>(R.id.btn_clean_orphaned_models).setOnClickListener {
            confirmCleanOrphanedModelStorage()
        }
    }

    private fun setupHfMirrorSetting() {
        findViewById<View>(R.id.card_hf_mirror).setOnClickListener {
            showHfMirrorDialog()
        }
        updateHfMirrorUi()
    }

    private fun updateHfMirrorUi() {
        val mirror = ModelPrefsStore.getHfMirrorUrl(this)
        val endpoint = mirror.ifEmpty { ModelDownloadMirrors.OFFICIAL_HF_BASE_URL }
        findViewById<TextView>(R.id.tv_hf_mirror_current).text =
            getString(R.string.hf_mirror_current_format, endpoint)
    }

    private fun showHfMirrorDialog() {
        val current = ModelPrefsStore.getHfMirrorUrl(this)
        val options = arrayOf(
            getString(R.string.hf_mirror_option_official),
            ModelDownloadMirrors.HF_MIRROR_PRESET_URL,
            getString(R.string.hf_mirror_option_custom),
        )
        val checkedIndex = when {
            current.isEmpty() -> 0
            current == ModelDownloadMirrors.HF_MIRROR_PRESET_URL -> 1
            else -> 2
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.hf_mirror_title)
            .setSingleChoiceItems(options, checkedIndex) { dialog, which ->
                when (which) {
                    0 -> {
                        applyHfMirrorSelection("")
                        dialog.dismiss()
                    }
                    1 -> {
                        applyHfMirrorSelection(ModelDownloadMirrors.HF_MIRROR_PRESET_URL)
                        dialog.dismiss()
                    }
                    2 -> {
                        dialog.dismiss()
                        showCustomHfMirrorDialog(current)
                    }
                }
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    private fun showCustomHfMirrorDialog(currentMirror: String) {
        val editText = EditText(this).apply {
            inputType = android.text.InputType.TYPE_CLASS_TEXT or
                android.text.InputType.TYPE_TEXT_VARIATION_URI
            hint = ModelDownloadMirrors.HF_MIRROR_PRESET_URL
            setText(currentMirror)
            setSelection(text.length)
            maxLines = 1
        }
        val horizontalPadding = (24 * resources.displayMetrics.density).toInt()
        val verticalPadding = (8 * resources.displayMetrics.density).toInt()
        val container = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding(horizontalPadding, verticalPadding, horizontalPadding, 0)
            addView(editText)
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle(R.string.hf_mirror_custom_dialog_title)
            .setView(container)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(android.R.string.ok, null)
            .create()
        dialog.show()
        dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
            val normalized = ModelDownloadMirrors.normalizeCustomHfBaseUrl(editText.text?.toString())
            if (normalized == null) {
                editText.error = getString(R.string.hf_mirror_invalid_url)
                Toast.makeText(this, R.string.hf_mirror_invalid_url, Toast.LENGTH_SHORT).show()
            } else {
                applyHfMirrorSelection(normalized)
                dialog.dismiss()
            }
        }
    }

    private fun applyHfMirrorSelection(mirrorUrl: String) {
        ModelPrefsStore.setHfMirrorUrl(this, mirrorUrl)
        updateHfMirrorUi()
        val effective = ModelPrefsStore.getHfMirrorUrl(this)
            .ifEmpty { ModelDownloadMirrors.OFFICIAL_HF_BASE_URL }
        RuntimeLogBuffer.log("hf-mirror", "Endpoint=$effective")
        Toast.makeText(this, R.string.hf_mirror_updated_toast, Toast.LENGTH_SHORT).show()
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
            val activeBackend = LlamaEngine.orphanCleanupBackend()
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
                        // A backend change after confirmation must never expand the deletion set.
                        activeBackend = activeBackend?.takeIf { it == LlamaEngine.orphanCleanupBackend() },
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
            models = emptyList(),
            selectedModelId = "",
            onModelSelected = ::selectModel,
            onDownload = { model -> requestDownload(model) },
            onPauseDownload = ::pauseDownload,
            onCancelDownload = { model -> confirmDownloadDiscard(model) },
            onResume = { model -> requestDownload(model) },
            onDelete = { model -> confirmDelete(model) },
            onToggleUncensored = ::onToggleModelUncensored,
            compatibilityProvider = ::evaluateModelCompatibility,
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
        // ExpandedRecyclerView sits inside an outer ScrollView and renders a static
        // catalog list; disabling item animations avoids residual move/change jitter.
        recyclerModels.itemAnimator = null
        recyclerModels.isNestedScrollingEnabled = false
        recyclerModels.overScrollMode = View.OVER_SCROLL_NEVER
        recyclerModels.setHasFixedSize(false)
    }

    private fun tabPrefs() = getSharedPreferences("config_page_prefs", MODE_PRIVATE)

    private fun readStoredTab(): ModelManagerTab {
        val prefs = tabPrefs()
        return ModelManagerTab.fromPreference(prefs.getString(KEY_CONFIG_TAB, null))
            ?: if (prefs.getBoolean(KEY_CONFIG_MODE_IMAGE, false)) ModelManagerTab.IMAGE else ModelManagerTab.LLM
    }

    private fun setupTabSelector() {
        val toggle = findViewById<MaterialButtonToggleGroup>(R.id.toggle_config_mode)
        // The saved tab and incoming intent determine the checked button.
        toggle.isSaveEnabled = false
        for (id in TAB_BUTTON_IDS.values) {
            findViewById<View>(id).isSaveEnabled = false
        }
        toggle.check(TAB_BUTTON_IDS.getValue(selectedTab))
        toggle.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            val tab = TAB_BUTTON_IDS.entries.firstOrNull { it.value == checkedId }?.key
                ?: return@addOnButtonCheckedListener
            if (tab == selectedTab) return@addOnButtonCheckedListener

            selectedTab = tab
            tabPrefs().edit().putString(KEY_CONFIG_TAB, tab.name).apply()
            modelAdapter.updateModelsAndStates(emptyList(), "", emptyMap())
            findViewById<View>(R.id.btn_h3_video).isEnabled = false
            renderTabContent()
            if (tab.showsLanguageSettings) refreshKvSnapshotStats()
            if (tab == ModelManagerTab.IMAGE) {
                refreshImageParameters()
                imageApiController.refresh()
            }
            refreshStates()
        }
    }

    private fun renderTabContent() {
        val probed = LlamaEngine.isBackendProbed()
        val npuSupported = probed && LlamaEngine.getActiveBackend().isHexagonNpu
        val showNpuContent = selectedTab.requiresNpu && npuSupported
        val duplexCapability = if (selectedTab == ModelManagerTab.OMNI) {
            DuplexCapability.resolve(probed, effectiveRuntimeCapabilities())
        } else null
        val showDuplexContent = duplexCapability == DuplexCapability.ELIGIBLE ||
            duplexCapability == DuplexCapability.CROWN_WARNING
        findViewById<View>(R.id.btn_import_model).isVisible = selectedTab.showsLanguageSettings
        findViewById<View>(R.id.group_omni_settings).isVisible = showDuplexContent
        findViewById<View>(R.id.tv_duplex_chat_settings_hint).isVisible = showDuplexContent
        findViewById<View>(R.id.group_llm_settings).isVisible =
            selectedTab == ModelManagerTab.LLM || showDuplexContent
        findViewById<View>(R.id.group_image_settings).isVisible =
            selectedTab == ModelManagerTab.IMAGE && showNpuContent
        findViewById<View>(R.id.btn_h3_video).isVisible =
            selectedTab == ModelManagerTab.VIDEO && showNpuContent
        recyclerModels.isVisible = when {
            duplexCapability != null -> showDuplexContent
            selectedTab.requiresNpu -> showNpuContent
            else -> true
        }
        val availabilityText = when (duplexCapability) {
            DuplexCapability.CHECKING -> R.string.config_checking_backend
            DuplexCapability.UNSUPPORTED -> R.string.config_duplex_requires_npu
            DuplexCapability.CROWN_WARNING -> R.string.config_duplex_crown_warning
            DuplexCapability.ELIGIBLE -> null
            null -> when {
                !selectedTab.requiresNpu || npuSupported -> null
                !probed -> R.string.config_checking_backend
                else -> R.string.config_generation_requires_npu
            }
        }
        findViewById<TextView>(R.id.tv_generation_availability).apply {
            isVisible = availabilityText != null
            availabilityText?.let { setText(it) }
        }
        updateTabToggleStyles()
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
        steps.addOnChangeListener { _, value, fromUser ->
            val n = value.roundToInt()
            stepsLabel.text = n.toString()
            if (fromUser) LlamaEngine.setImageGenSteps(this, n)
        }

        val cfg = findViewById<Slider>(R.id.slider_image_cfg)
        val cfgLabel = findViewById<TextView>(R.id.tv_image_cfg_value)
        cfg.valueFrom = ModelPrefsStore.MIN_IMAGE_GEN_CFG
        cfg.valueTo = ModelPrefsStore.MAX_IMAGE_GEN_CFG
        cfg.stepSize = 0.1f
        refreshImageParameters()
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
        // Validate the whole edit. A length filter can silently pin a truncated paste.
        seed.filters = arrayOf(android.text.InputFilter { source, start, end, dest, from, to ->
            val value = dest.toString().replaceRange(from, to, source.subSequence(start, end))
            if (value.isEmpty() || (value.length <= 10 && value.all { it in '0'..'9' } &&
                    value.toLong() <= LlamaEngine.IMAGE_SEED_MAX)) {
                null
            } else {
                dest.subSequence(from, to)
            }
        })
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
            // Rolls a fresh seed instead of clearing the field: an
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
                seed.setText(last.toString())
                seed.setSelection(seed.text?.length ?: 0)
                LlamaEngine.setImageGenSeed(this, last)
                updateSeedHint()
            }
        }

        refreshImageToolSwitch()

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
        findViewById<MaterialButton>(R.id.btn_image_seed_last).visibility =
            if (last >= 0) View.VISIBLE else View.GONE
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

    private fun updateVideoLaunch(downloadedModels: List<ModelInfo>) {
        val button = findViewById<MaterialButton>(R.id.btn_h3_video)
        button.isEnabled = downloadedModels.isNotEmpty()
        button.setOnClickListener {
            if (selectedTab != ModelManagerTab.VIDEO || !LlamaEngine.isBackendProbed() ||
                !LlamaEngine.getActiveBackend().isHexagonNpu
            ) return@setOnClickListener
            val selected = selectedModelForTab()
            val model = downloadedModels.firstOrNull { it.id == selected?.id }
                ?: downloadedModels.firstOrNull()
                ?: return@setOnClickListener
            startActivity(
                Intent(this, H3VideoActivity::class.java)
                    .putExtra(H3VideoActivity.EXTRA_MODEL_ID, model.id)
            )
        }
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

    private fun snapSide(value: Float): Int = ModelPrefsStore.normalizeImageSide(value.roundToInt())

    private fun formatCfg(value: Float): String =
        String.format(java.util.Locale.getDefault(), "%.1f", value)

    private fun refreshStates() {
        val probed = LlamaEngine.isBackendProbed()
        val activeBackend = LlamaEngine.getActiveBackend()
        val tab = selectedTab
        val tabAvailable = probed && when (tab) {
            ModelManagerTab.OMNI -> DuplexCapability.resolve(probed, effectiveRuntimeCapabilities()) !=
                DuplexCapability.UNSUPPORTED
            else -> !tab.requiresNpu || activeBackend.isHexagonNpu
        }
        val loadedId = LlamaEngine.loadedModelId
        refreshStatesJob?.cancel()
        refreshStatesJob = lifecycleScope.launch {
            // Read local metadata off the UI thread. Leave catalog hashes for phase 2.
            data class FastRefreshResult(
                val models: List<ModelInfo>,
                val selectedId: String,
                val states: Map<String, ModelRowUi>,
            )
            val fast = withContext(Dispatchers.IO) {
                if (tab.showsLanguageSettings) ScannedModelRegistry.refresh(applicationContext)
                val resolvedModels = if (!tabAvailable) {
                    emptyList()
                } else {
                    ModelInfo.availableModelsFor(
                        backend = activeBackend,
                        includeInstalledRetired = { retiredModel ->
                            ModelStorage.hasAnyLocalFiles(applicationContext, retiredModel)
                        }
                    ).filter { model ->
                        ModelManagerTab.forModel(model) == tab &&
                            (!ModelStorage.supportsSharedOmniSidecars(model) || ModelAdapter.canRemoteDownload(model) ||
                                ModelStorage.modelsExist(applicationContext, model))
                    }
                }
                val initialStates = resolvedModels.associate { model ->
                    val ui = if (model.retired || model.isLocal) {
                        if (LlamaEngine.modelsExist(applicationContext, model)) {
                            ModelRowUi(ModelRowState.READY)
                        } else {
                            ModelRowUi(ModelRowState.PAUSED)
                        }
                    } else {
                        val status = ModelDownloadController.statusFor(model.id)
                        val staged = if (status is ModelDownloadController.Status.Running) {
                            null
                        } else {
                            ModelStorage.stagedDownloadProgress(applicationContext, model)
                        }
                        when {
                            status is ModelDownloadController.Status.Running ->
                                ModelRowUi(
                                    ModelRowState.DOWNLOADING, status.fraction, status.message, canStop = status.canStop
                                )
                            staged != null ->
                                ModelRowUi(
                                    ModelRowState.PAUSED, staged.fraction, staged.message, hasStagedDownload = true
                                )
                            LlamaEngine.modelsExist(applicationContext, model) ->
                                ModelRowUi(ModelRowState.READY)
                            else -> {
                                val progress = ModelStorage.legacyPartialDownloadProgress(applicationContext, model)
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
                val selectedId = selected.id.takeIf { ModelManagerTab.forModel(selected) == tab }.orEmpty()
                // Sort family cards by their best status while preserving catalog tier order.
                val prioritizedModels = resolvedModels.groupBy { ModelFamilyGroup.familyIdFor(it) }
                    .values.sortedBy { family ->
                        family.minOf { model ->
                            val ui = initialStates.getValue(model.id)
                            when {
                                model.id == selectedId -> 0
                                ui.running -> 1
                                ui.state == ModelRowState.READY -> 2
                                ui.state == ModelRowState.DOWNLOADING -> 3
                                ui.state == ModelRowState.PAUSED -> 4
                                else -> 5
                            }
                        }
                    }.flatten()
                FastRefreshResult(prioritizedModels, selectedId, initialStates)
            }
            coroutineContext.ensureActive()
            if (isDestroyed || isFinishing) return@launch
            modelAdapter.setActiveBackend(if (probed) activeBackend else null)
            modelAdapter.updateModelsAndStates(
                newModels = fast.models,
                selectedId = fast.selectedId,
                newStates = fast.states
            )

            if (tab == ModelManagerTab.VIDEO) {
                updateVideoLaunch(fast.models.filter { fast.states[it.id]?.state == ModelRowState.READY })
            }
            applyDownloadProgress(ModelDownloadController.statuses.value)

            // Phase 2: async bundle-update digest check (backed by persistent
            // SHA-256 fingerprint cache), per-family residual adapter verification,
            // and orphaned model directory scan.
            data class DeepRefreshResult(
                val updatesByModelId: Map<String, ModelStorage.BundleUpdateInfo>,
                val verifiedResidualByFamily: Map<String, Boolean>,
                val orphans: List<ModelStorage.OrphanedModelDir>,
            )
            val deep = withContext(Dispatchers.IO) {
                ModelStorage.ensureDigestCacheLoaded(applicationContext)
                val updates = LinkedHashMap<String, ModelStorage.BundleUpdateInfo>()
                for (model in fast.models) {
                    coroutineContext.ensureActive()
                    if (model.retired || model.isLocal || (!model.hasRemoteSources && !model.hasDirectUrls)) continue
                    val currentUi = fast.states[model.id] ?: continue
                    if (currentUi.state != ModelRowState.READY) continue
                    val info = LlamaEngine.inspectBundleUpdate(applicationContext, model)
                    if (info.hasAnyUpdate) {
                        updates[model.id] = info
                    }
                }
                val verifiedResidual = LinkedHashMap<String, Boolean>()
                if (probed && activeBackend.isHexagonNpu && tab.showsLanguageSettings) {
                    val seenFamilies = HashSet<String>()
                    for (model in fast.models) {
                        coroutineContext.ensureActive()
                        val spec = ResidualAdapterManager.adapterForModelId(model.id) ?: continue
                        if (!seenFamilies.add(spec.key)) continue
                        val prefEnabled = LlamaEngine.isResidualAdapterEnabled(applicationContext, model.id)
                        verifiedResidual[spec.key] = prefEnabled &&
                            ResidualAdapterManager.verifiedPathOrNull(applicationContext, spec) != null
                    }
                }
                coroutineContext.ensureActive()
                val resolvedOrphans = if (probed) {
                    ModelStorage.findOrphanedModelDirs(applicationContext, LlamaEngine.orphanCleanupBackend())
                } else {
                    emptyList()
                }
                DeepRefreshResult(updates, verifiedResidual, resolvedOrphans)
            }
            coroutineContext.ensureActive()
            if (isDestroyed || isFinishing) return@launch
            for ((id, info) in deep.updatesByModelId) {
                if (modelAdapter.stateOf(id) == ModelRowState.READY) {
                    modelAdapter.updateRow(
                        id,
                        ModelRowUi(
                            state = ModelRowState.UPDATE_AVAILABLE,
                            running = LlamaEngine.loadedModelId == id,
                            updateInfo = info,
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

    private fun applyDownloadProgress(statuses: Map<String, ModelDownloadController.Status>) {
        for ((id, status) in statuses) {
            if (status is ModelDownloadController.Status.Running) {
                modelAdapter.updateProgress(id, status.fraction, status.message.ifEmpty { null }, status.canStop)
            }
        }
    }

    private fun observeDownloads() {
        lifecycleScope.launch {
            var previous = ModelDownloadController.statuses.value
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                ModelDownloadController.statuses.collect { statuses ->
                    applyDownloadProgress(statuses)
                    val changed = (previous.keys + statuses.keys).filter { id ->
                        previous[id]?.javaClass != statuses[id]?.javaClass
                    }
                    previous = statuses
                    if (changed.isNotEmpty()) refreshStates()
                    for (id in changed) {
                        when (val status = statuses[id]) {
                            is ModelDownloadController.Status.Completed ->
                                Toast.makeText(
                                    this@ModelManagerActivity, R.string.download_complete_toast, Toast.LENGTH_SHORT
                                ).show()
                            is ModelDownloadController.Status.Cancelled ->
                                Toast.makeText(
                                    this@ModelManagerActivity,
                                    if (status.discardedFiles) R.string.model_download_discarded else R.string.toast_no_files_to_delete,
                                    Toast.LENGTH_SHORT,
                                ).show()
                            is ModelDownloadController.Status.Failed -> {
                                if (status.alreadyReported) continue
                                Toast.makeText(
                                    this@ModelManagerActivity,
                                    AppErrorFormatter.formatDownloadFailure(
                                        context = this@ModelManagerActivity,
                                        error = status.error,
                                        fallbackMessage = status.message,
                                    ),
                                    Toast.LENGTH_LONG
                                ).show()
                            }
                            else -> Unit
                        }
                    }
                }
            }
        }
    }

    private fun handleDownloadStopIntent(intent: Intent) {
        val modelId = intent.getStringExtra(ModelDownloadService.EXTRA_STOP_MODEL_ID) ?: return
        val notificationId = intent.getIntExtra(ModelDownloadService.EXTRA_NOTIFICATION_ID, 0)
        intent.removeExtra(ModelDownloadService.EXTRA_STOP_MODEL_ID)
        intent.removeExtra(ModelDownloadService.EXTRA_NOTIFICATION_ID)
        val status = ModelDownloadController.statusFor(modelId) as? ModelDownloadController.Status.Running
        if (notificationId == 0 || status?.canStop != true) return
        val model = ModelInfo.findModelFor(modelId, LlamaEngine.getActiveBackend())
            ?: ModelInfo.ALL_KNOWN_MODELS.firstOrNull { it.id == modelId }
            ?: return
        confirmDownloadDiscard(model, notificationId)
    }

    private fun pauseDownload(model: ModelInfo) {
        val status = ModelDownloadController.statusFor(model.id) as? ModelDownloadController.Status.Running
        if (status?.canStop == true) ModelDownloadService.pause(this, model.id)
    }

    private fun confirmDownloadDiscard(model: ModelInfo, expectedNotificationId: Int = 0) {
        val status = ModelDownloadController.statusFor(model.id) as? ModelDownloadController.Status.Running
        if (status?.canStop == false) return
        val backend = LlamaEngine.getActiveBackend()
        downloadStopDialog?.dismiss()
        downloadStopDialog = DownloadStopDialog.confirmDiscard(
            activity = this,
            modelName = ModelFamilyGroup.localizedDisplayName(this, model),
            onDiscard = { ModelDownloadService.discard(this, model.id, expectedNotificationId, backend) },
        )
    }

    private fun requestDownload(model: ModelInfo) {
        if (model.isLocal) return
        if (model.retired) {
            Toast.makeText(this, R.string.model_retired_download_disabled, Toast.LENGTH_SHORT).show()
            return
        }
        if (!model.hasRemoteSources && !model.hasDirectUrls) {
            Toast.makeText(this, R.string.local_import_unavailable, Toast.LENGTH_SHORT).show()
            return
        }
        if (ModelDownloadController.isRunning(model.id) ||
            model.id in pendingDownloads || !downloadPreflightInProgress.add(model.id)
        ) return
        lifecycleScope.launch {
            try {
                // Wait until native backend probing finishes so a non-Snapdragon phone
                // never starts downloading an HTP-tiled bundle before switching to the
                // standard GGUF repository.
                LlamaEngine.awaitBackendProbed()
                val backend = LlamaEngine.getActiveBackend()
                val resolved = ModelInfo.findModelFor(model.id, backend) ?: return@launch
                if (isDestroyed || isFinishing) return@launch
                if (!ModelAdapter.canRemoteDownload(resolved)) {
                    Toast.makeText(this@ModelManagerActivity, R.string.local_import_unavailable, Toast.LENGTH_SHORT).show()
                    return@launch
                }

                when (val gate = CapabilityCardBinder.evaluateActionGate(evaluateModelCompatibility(resolved))) {
                    is CapabilityCardBinder.ActionGateDecision.HardBlock -> {
                        showCompatibilityBlockedDialog(resolved, gate.reasonResIds)
                        return@launch
                    }
                    is CapabilityCardBinder.ActionGateDecision.PendingBlock -> {
                        Toast.makeText(this@ModelManagerActivity, gate.reasonResIds.first(), Toast.LENGTH_LONG).show()
                        return@launch
                    }
                    is CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm -> {
                        showCompatibilityWarningDialog(
                            model = resolved,
                            action = CapabilityCardBinder.ActionType.DOWNLOAD,
                            severity = gate.severity,
                            reasonResIds = gate.reasonResIds,
                        ) {
                            proceedDownloadAfterConfirmation(resolved, backend, gate)
                        }
                        return@launch
                    }
                    CapabilityCardBinder.ActionGateDecision.Allow -> Unit
                }

                enqueueDownloadAfterSpaceCheck(resolved, backend)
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
                downloadPreflightInProgress.remove(model.id)
            }
        }
    }

    private fun proceedDownloadAfterConfirmation(
        resolved: ModelInfo,
        expectedBackend: RuntimeBackend,
        acceptedWarning: CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm,
    ) {
        if (isDestroyed || isFinishing) return
        if (ModelDownloadController.isRunning(resolved.id) ||
            resolved.id in pendingDownloads ||
            !downloadPreflightInProgress.add(resolved.id)
        ) return
        lifecycleScope.launch {
            try {
                val activeBackend = LlamaEngine.getActiveBackend()
                if (activeBackend != expectedBackend) {
                    Toast.makeText(this@ModelManagerActivity, R.string.model_activation_variant, Toast.LENGTH_LONG).show()
                    return@launch
                }
                when (val rechecked = CapabilityCardBinder.evaluateActionGate(evaluateModelCompatibility(resolved))) {
                    is CapabilityCardBinder.ActionGateDecision.HardBlock -> {
                        showCompatibilityBlockedDialog(resolved, rechecked.reasonResIds)
                        return@launch
                    }
                    is CapabilityCardBinder.ActionGateDecision.PendingBlock -> {
                        Toast.makeText(this@ModelManagerActivity, rechecked.reasonResIds.first(), Toast.LENGTH_LONG).show()
                        return@launch
                    }
                    else -> Unit
                }
                enqueueDownloadAfterSpaceCheck(resolved, expectedBackend, acceptedWarning)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Confirmed download preflight failed for ${resolved.id}", e)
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
                downloadPreflightInProgress.remove(resolved.id)
            }
        }
    }

    private suspend fun enqueueDownloadAfterSpaceCheck(
        resolved: ModelInfo,
        backend: RuntimeBackend,
        acceptedWarning: CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm? = null,
    ) {
        val (exists, hasUpdate) = withContext(Dispatchers.IO) {
            LlamaEngine.modelsExist(this@ModelManagerActivity, resolved) to
                LlamaEngine.hasBundleUpdate(this@ModelManagerActivity, resolved)
        }
        if (isDestroyed || isFinishing) return
        if (exists && !hasUpdate) {
            Toast.makeText(this@ModelManagerActivity, R.string.toast_already_downloaded, Toast.LENGTH_SHORT).show()
            return
        }

        if (!modelStoragePicker.ensureConfirmed()) return
        val spaceDecision = withContext(Dispatchers.IO) {
            StoragePreflight.checkModelDownloadSpace(applicationContext, resolved)
        }
        if (isDestroyed || isFinishing) return
        if (!spaceDecision.hasEnoughSpace) {
            showInsufficientStorageDialog(resolved.displayName, spaceDecision)
            return
        }

        val requestPermission = pendingDownloads.isEmpty()
        pendingDownloads[resolved.id] = backend
        if (acceptedWarning != null) pendingDownloadWarnings[resolved.id] = acceptedWarning
        if (requestPermission) downloadNotificationPrompt.request()
    }

    private fun startAuthorizedDownload(
        id: String,
        expectedBackend: RuntimeBackend,
        acceptedWarning: CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm?,
    ) {
        if (isDestroyed || isFinishing || ModelDownloadController.isRunning(id)) return
        val backend = LlamaEngine.getActiveBackend()
        if (backend != expectedBackend) {
            Toast.makeText(this, R.string.model_activation_variant, Toast.LENGTH_LONG).show()
            return
        }
        val current = ModelInfo.findModelFor(id, backend) ?: return
        if (!ModelAdapter.canRemoteDownload(current)) return
        when (val gate = CapabilityCardBinder.evaluateActionGate(evaluateModelCompatibility(current))) {
            is CapabilityCardBinder.ActionGateDecision.HardBlock ->
                showCompatibilityBlockedDialog(current, gate.reasonResIds)
            is CapabilityCardBinder.ActionGateDecision.PendingBlock ->
                Toast.makeText(this, gate.reasonResIds.first(), Toast.LENGTH_LONG).show()
            is CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm -> {
                if (gate == acceptedWarning) {
                    ModelDownloadService.start(this, id, backend)
                } else {
                    showCompatibilityWarningDialog(
                        model = current,
                        action = CapabilityCardBinder.ActionType.DOWNLOAD,
                        severity = gate.severity,
                        reasonResIds = gate.reasonResIds,
                    ) { startAuthorizedDownload(id, expectedBackend, gate) }
                }
            }
            CapabilityCardBinder.ActionGateDecision.Allow -> ModelDownloadService.start(this, id, backend)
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

    private fun confirmDelete(model: ModelInfo) {
        if (diagnosticsAndBenchmarkCoordinator.isBenchmarkRunning ||
            ModelDownloadController.isRunning(model.id) ||
            model.id in downloadPreflightInProgress || model.id in pendingDownloads
        ) {
            Toast.makeText(this, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
            return
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.delete_dialog_title)
            .setMessage(when {
                model.localSourcePath != null -> getString(R.string.local_import_remove, model.displayName)
                model.isLocal -> getString(R.string.local_import_delete, model.displayName)
                else -> getString(R.string.delete_dialog_message, model.displayName, model.ggufFileName)
            })
            .setPositiveButton(R.string.delete) { _, _ -> deleteModelFiles(model) }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }

    private suspend fun deleteCatalogFiles(model: ModelInfo): Boolean {
        require(!model.isLocal)
        // Recover an interrupted publication and dispose of pending bytes
        // before resolving and removing the installed model directory.
        ModelDownloader.discardDownload(applicationContext, model)
        if (model.isImage) {
            try {
                ImageLocalApiController.onImageModelDeleting(applicationContext, model.id)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Image API pre-delete cleanup failed: ${e.message}")
            }
        }
        val legacy = ModelStorage.defaultRoot(applicationContext).canonicalFile
        val packageFiles = listOfNotNull(
            model.ggufFileName, model.mmprojFileName, model.draftFileName, model.acousticFileName,
            model.audioFileName, model.ttsFileName, model.projectorFileName,
            model.expertsDirectory?.let { "$it/manifest.json" },
        )
        val directories = ModelDownloader.catalogDirectories(applicationContext, model).filter { dir ->
            dir.parentFile == legacy || packageFiles.any { ModelStorage.resolveLocalScannedFile(dir, it)?.isFile == true }
        }
        // Two independent steps, never short-circuited: the ownership
        // records in shared/ must be released even when the model's own
        // directory still exists (or was deleted partially). With `||`,
        // deleting a fully downloaded model left its shared-file claims
        // behind, and the last 6 GB claim could then never be released.
        if (model.isOmni) OmniWarmSessions.evictAndAwait()
        val removedDirectory = directories.map { dir ->
            val removed = ModelStorage.deleteCatalogDirectory(dir, model)
            ModelStorage.invalidateDigestCacheUnder(applicationContext, dir)
            removed
        }.all { it }
        val deletedDir = directories.isNotEmpty() && removedDirectory
        val releasedExtras = releaseOwnedExtras(model)
        val deleted = deletedDir || releasedExtras
        check(removedDirectory) { getString(R.string.model_delete_residual_files) }
        if (model.isImage) {
            try {
                ImageLocalApiController.onImageModelDeleted(applicationContext, model.id)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Image API post-delete cleanup failed: ${e.message}")
            }
        }
        return deleted
    }

    private fun deleteModelFiles(model: ModelInfo) {
        if (ModelDownloadController.isRunning(model.id) || model.extraFiles.any(ModelStorage::isLiveSharedDownload)) {
            Toast.makeText(this, R.string.toast_downloading, Toast.LENGTH_SHORT).show()
            return
        }
        lifecycleScope.launch(Dispatchers.IO) {
            if (!ModelDownloadController.reserveDelete(model.id)) {
                withContext(Dispatchers.Main) {
                    Toast.makeText(this@ModelManagerActivity, R.string.toast_please_wait_model, Toast.LENGTH_SHORT).show()
                }
                return@launch
            }
            try {
                engine.releaseModelForDownload(model.id)
                val deleted = if (model.isLocal) {
                    val source = model.localSourcePath
                    if (source != null) {
                        ScannedModelRegistry.setReference(applicationContext, File(source), false)
                    } else {
                        check(LocalModelImport.removeCopy(ModelStorage.importRoot(applicationContext), model)) {
                            getString(R.string.model_delete_residual_files)
                        }
                    }
                    ScannedModelRegistry.refresh(applicationContext)
                    true
                } else {
                    deleteCatalogFiles(model)
                }
                val stillPresent = !model.isLocal && ModelStorage.hasAnyLocalFiles(applicationContext, model)
                if ((model.retired || model.isLocal) && !stillPresent) {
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
                    ModelDownloadController.clearTerminal(model.id)
                    updateMemoryBudgetVisibility()
                    localApiController.refresh()
                    imageApiController.refresh()
                    refreshStates()
                    val messageRes = when {
                        model.isLocal -> R.string.local_import_removed
                        deleted -> R.string.model_files_deleted
                        else -> R.string.toast_no_files_to_delete
                    }
                    Toast.makeText(this@ModelManagerActivity, messageRes, Toast.LENGTH_SHORT).show()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Could not fully delete model ${model.id}", e)
                withContext(Dispatchers.Main) {
                    if (isDestroyed || isFinishing) return@withContext
                    refreshStates()
                    val detail = e.localizedMessage ?: getString(R.string.model_delete_residual_files)
                    Toast.makeText(
                        this@ModelManagerActivity, getString(R.string.toast_delete_failed, detail), Toast.LENGTH_LONG
                    ).show()
                }
            } finally {
                ModelDownloadController.releaseDelete(model.id)
            }
        }
    }

    /**
     * Removes the shared accessory files whose last user is [model].
     * Deleting one model while the other still needs the text encoder / VAE /
     * tokenizer keeps them in place, so switching back never re-downloads
     * ~6 GB. Returns true when at least one file was removed.
     */
    private suspend fun releaseOwnedExtras(model: ModelInfo): Boolean =
        LlamaEngine.releaseExtraFiles(applicationContext, model)

    private fun refreshModelStorageDescription() {
        lifecycleScope.launch {
            val description = withContext(Dispatchers.IO) { modelStoragePicker.activeDescription() }
            findViewById<TextView>(R.id.tv_model_storage_path).text = description
        }
    }

    private fun refreshBatteryOptimizationStatus() {
        val unrestricted = BatteryOptimizationHelper.isIgnoringBatteryOptimizations(this)
        findViewById<TextView?>(R.id.tv_battery_optimization_status)?.apply {
            setText(BatteryOptimizationHelper.statusTextRes(unrestricted))
            setTextColor(
                getColor(
                    if (unrestricted) R.color.welcome_chipset_supported
                    else R.color.settings_text_secondary
                )
            )
        }
        findViewById<View?>(R.id.settings_battery_optimization_dot)?.let { dot ->
            val dotColor = getColor(
                if (unrestricted) R.color.welcome_chipset_supported
                else R.color.settings_dot_inactive
            )
            ViewCompat.setBackgroundTintList(dot, ColorStateList.valueOf(dotColor))
        }
    }

    override fun onResume() {
        super.onResume()
        refreshModelStorageDescription()
        refreshBatteryOptimizationStatus()
        if (localeSync.syncOnResume(this)) return
        readAloudSettings.refreshAvailability()
        // Keep the loaded model on standalone thresholds while Model Manager is
        // foregrounded in full-screen, or co-resident when in split/multi-window.
        val multiWindow = Build.VERSION.SDK_INT >= Build.VERSION_CODES.N && isInMultiWindowMode
        engine.updateElasticCoResidency(multiWindow)
        engine.refreshLocalApiForegroundService(force = false)
        ImageLocalApiController.refreshForegroundService(applicationContext)
        // Selection may have changed on the home page.
        modelAdapter.updateSelection(selectedModelForTab()?.id ?: "")
        renderDeviceCapabilityCard()
        refreshInferenceBackendUi()
        updateMemoryBudgetVisibility()
        refreshImageScale()
        refreshImageParameters()
        refreshKvSnapshotStats()
        if (findViewById<View>(R.id.settings_local_api_panel).isVisible || localApiController.isRunning) {
            localApiController.refresh()
        }
        imageApiController.refresh()
        agentToolsController.refresh()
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
        reprobeJob?.cancel()
        reprobeJob = null
        for (job in residualAdapterJobs.values) {
            job.cancel()
        }
        residualAdapterJobs.clear()
        diagnosticsAndBenchmarkCoordinator.onDestroy()
        orphanedStorageDialog?.dismiss()
        orphanedStorageDialog = null
        downloadStopDialog?.dismiss()
        downloadStopDialog = null
        compatibilityDialog?.dismiss()
        compatibilityDialog = null
        if (::localApiController.isInitialized) {
            localApiController.dismissDialogs()
        }
        if (::imageApiController.isInitialized) {
            imageApiController.dismissDialogs()
        }
        if (::agentToolsController.isInitialized) {
            agentToolsController.dismissDialogs()
        }
        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        super.onDestroy()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(KEY_CONFIG_TAB, selectedTab.name)
        if (downloadNotificationPrompt.awaitingSystemResult) {
            outState.putBundle(KEY_PENDING_DOWNLOADS, Bundle().apply {
                pendingDownloads.forEach { (id, backend) -> putString(id, backend.name) }
            })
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
        private val TAB_BUTTON_IDS = mapOf(
            ModelManagerTab.LLM to R.id.btn_mode_llm,
            ModelManagerTab.OMNI to R.id.btn_mode_omni,
            ModelManagerTab.IMAGE to R.id.btn_mode_image,
            ModelManagerTab.VIDEO to R.id.btn_mode_video,
        )
        private const val KEY_CONFIG_TAB = "config_tab"
        private const val KEY_CONFIG_MODE_IMAGE = "config_mode_image"
        private const val KEY_PENDING_DOWNLOADS = "pending_downloads"
    }
}
