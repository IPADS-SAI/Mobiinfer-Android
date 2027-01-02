package com.mobiinfer.demo

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.mobiinfer.demo.imagegen.MemoryBudget
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import java.util.UUID
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

// The epoch participates in RunningInfo equality, so even a same-port restart invalidates
// an in-flight compare-and-set. Worker callbacks must never wait for lifecycleLock during close.
internal fun MutableStateFlow<ImageLocalApiController.RunningInfo>.updateForImageApiEpoch(
    epoch: Long,
    transform: (ImageLocalApiController.RunningInfo) -> ImageLocalApiController.RunningInfo,
) {
    update { cur -> if (cur.running && cur.epoch == epoch) transform(cur) else cur }
}

// Closing workers may block. A replacement server can take ownership of the service meanwhile.
internal fun finishImageApiStop(
    lifecycleLock: Any,
    closePrevious: () -> Unit,
    hasServer: () -> Boolean,
    stopForeground: () -> Unit,
) {
    runCatching { closePrevious() }
    synchronized(lifecycleLock) {
        if (!hasServer()) stopForeground()
    }
}

/**
 * Process-wide coordinator for the standalone Image Generation Local API
 * server (`POST /v1/images/generations`, `GET /v1/models`, `GET /health`).
 *
 * Operates independently of `MoeRuntime` / LLM loading:
 *  - Starts and serves even when NO chat model is loaded.
 *  - Keeps [ImageEngine] warm across consecutive requests to avoid reload overhead.
 *  - Guards against OOM/CDSP SSR via [ImageApiMemoryGuard]: if a chat LLM is
 *    loaded and `MemAvailable < 5.5 GiB`, either returns 503 (if chat is busy)
 *    or gracefully unloads the idle chat LLM before loading [ImageEngine].
 *  - Cleanly releases [ImageEngine] when the Image API server is stopped.
 */
object ImageLocalApiController {
    private const val TAG = "ImageLocalApi"
    private const val TMP_SUBDIR = "image_api_tmp"

    data class RunningInfo(
        val running: Boolean = false,
        val port: Int = 0,
        val bindHost: String = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK,
        val lanEnabled: Boolean = false,
        val displayUrl: String = "",
        val loadedModelId: String? = null,
        val busy: Boolean = false,
        val authEnabled: Boolean = false,
        val totalRequests: Long = 0L,
        val totalErrors: Long = 0L,
        val lastStatusCode: Int = 0,
        internal val epoch: Long = 0L,
    )

    sealed class StartResult {
        data class Started(val info: RunningInfo) : StartResult()
        data class Failed(val reason: FailureReason, val detail: String? = null) : StartResult()
    }

    enum class FailureReason {
        INVALID_PORT,
        PORT_COLLISION,
        NO_INSTALLED_MODEL,
        BIND_FAILED,
    }

    /**
     * Coordinates engine teardown against in-flight API load/generate execution.
     * Prevents `stop()` or model deletion from destroying [ImageEngine] behind
     * an active `loadModel()` before `generate()` runs, while guaranteeing zero
     * lost teardowns once the API generation exits.
     */
    internal class DeferredReleaseGate {
        private val lock = Any()
        private var apiActive = false
        private var deferredRequested = false
        private var deferredUnconditional = false
        private var deferredEpoch: Long? = null

        val isApiActive: Boolean
            get() = synchronized(lock) { apiActive }

        fun tryBeginApiGeneration(): Boolean = synchronized(lock) {
            if (apiActive) return false
            apiActive = true
            true
        }

        fun onServerStarted() = synchronized(lock) {
            if (!deferredUnconditional) {
                deferredRequested = false
                deferredEpoch = null
            }
        }

        fun deferIfApiActive(expectedEpoch: Long?): Boolean = synchronized(lock) {
            if (!apiActive) return false
            deferredRequested = true
            if (expectedEpoch == null) {
                deferredUnconditional = true
                deferredEpoch = null
            } else if (!deferredUnconditional) {
                deferredEpoch = expectedEpoch
            }
            true
        }

        data class PostGenerationAction(
            val shouldRelease: Boolean,
            val expectedEpoch: Long?,
        )

        fun finishApiGeneration(
            serverRunning: Boolean,
            interactiveOwns: Boolean,
            currentEpoch: Long,
        ): PostGenerationAction = synchronized(lock) {
            apiActive = false
            val needRelease = deferredRequested || (!serverRunning && !interactiveOwns)
            val epoch = when {
                deferredUnconditional -> null
                deferredRequested -> deferredEpoch
                else -> currentEpoch
            }
            deferredRequested = false
            deferredUnconditional = false
            deferredEpoch = null
            PostGenerationAction(shouldRelease = needRelease, expectedEpoch = epoch)
        }

        internal fun resetForTest() = synchronized(lock) {
            apiActive = false
            deferredRequested = false
            deferredUnconditional = false
            deferredEpoch = null
        }
    }

    private val lifecycleLock = Any()
    private val engineReleaseMutex = Mutex()
    private val controllerScope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    // Negative tokens never collide with MainActivity's positive generation tokens.
    private val nextListenerToken = AtomicLong(-1000L)
    // Monotonically incremented on every start/stop to cancel stale async engine releases.
    private val serverEpoch = AtomicLong(0L)
    // Ref-counted interactive UI image load/draw sessions owning the shared ImageEngine singleton.
    private val interactiveEngineDepth = AtomicInteger(0)
    // Coordinates API load/draw execution with stop()/delete-triggered engine teardown.
    internal val releaseGate = DeferredReleaseGate()

    private val _runningInfo = MutableStateFlow(RunningInfo())
    val runningInfoFlow: StateFlow<RunningInfo> = _runningInfo.asStateFlow()

    @Volatile
    private var server: ImageLocalApiServer? = null

    @Volatile
    private var activeApiKey: String = ""

    val isRunning: Boolean
        get() = _runningInfo.value.running

    val isBusy: Boolean
        get() = releaseGate.isApiActive || (server?.isApiGenerating == true)

    fun beginInteractiveEngineSession() {
        interactiveEngineDepth.incrementAndGet()
    }

    fun endInteractiveEngineSession() {
        interactiveEngineDepth.updateAndGet { cur -> if (cur > 0) cur - 1 else 0 }
    }

    fun isInteractiveEngineActive(): Boolean = interactiveEngineDepth.get() > 0

    fun hasActiveApiKey(): Boolean = activeApiKey.isNotEmpty()

    fun activeApiKey(): String = activeApiKey

    fun loadedModelId(): String? {
        val engine = ImageEngine.getInstanceOrNull()
        return if (engine != null && engine.isLoaded && !engine.isDestroyed) engine.loadedSession?.modelId else null
    }

    /**
     * Keeps [runningInfoFlow]'s warm model label synchronized with the actual
     * [ImageEngine.loadedSession] when interactive UI or API code loads/unloads
     * a checkpoint, scoped to the active server epoch.
     */
    fun syncLoadedModelState() {
        val cur = _runningInfo.value
        if (!cur.running) return
        val actual = loadedModelId()
        _runningInfo.updateForImageApiEpoch(cur.epoch) { latest ->
            if (latest.loadedModelId == actual) latest else latest.copy(loadedModelId = actual)
        }
    }

    /** Returns installed local text-to-image models on disk. */
    fun installedImageModels(context: Context): List<ModelInfo> {
        val appCtx = context.applicationContext
        return ModelInfo.AVAILABLE_MODELS.filter { model ->
            model.isImage && !model.isH3Video && ModelStorage.modelsExist(appCtx, model)
        }
    }

    /** Picks a default from installed still-image checkpoints for the Local API. */
    fun resolveDefaultImageModel(context: Context): ModelInfo? {
        val appCtx = context.applicationContext
        val installed = installedImageModels(appCtx)
        return resolveDefaultImageModelFrom(appCtx, installed)
    }

    /** Resolves the default image model from a pre-scanned list without extra disk I/O. */
    fun resolveDefaultImageModelFrom(context: Context, installed: List<ModelInfo>): ModelInfo? {
        val storedId = ModelPrefsStore.prefs(context.applicationContext)
            .getString(ModelPrefsStore.KEY_SELECTED_MODEL, null)
        return resolveInstalledDefaultImageModel(storedId, installed) {
            it.currentCompatibility().selectedBackend != null
        }
    }

    internal fun resolveInstalledDefaultImageModel(
        selectedId: String?,
        installed: List<ModelInfo>,
        isCompatible: (ModelInfo) -> Boolean,
    ): ModelInfo? {
        val model = ImageStackLifecycleCoordinator.resolveImageModelForTool(
            selected = installed.firstOrNull { it.id == selectedId },
            installed = { installed },
            isCompatible = isCompatible,
        )
        // The API only serves checkpoints that are already installed.
        return model.takeIf { it in installed }
    }

    fun computeDisplayUrl(port: Int, bindHost: String): String {
        if (port <= 0) return ""
        return if (bindHost == ModelPrefsStore.LOCAL_API_BIND_LAN) {
            val lanIp = LocalNetworkAddress.findLanIpv4Address()
            if (!lanIp.isNullOrBlank()) {
                LocalNetworkAddress.formatLanEndpoint(lanIp, port)
            } else {
                LocalNetworkAddress.formatLoopbackEndpoint(port)
            }
        } else {
            LocalNetworkAddress.formatLoopbackEndpoint(port)
        }
    }

    suspend fun start(
        context: Context,
        port: Int,
        apiKey: String = "",
        lanEnabled: Boolean = false,
    ): StartResult = withContext(Dispatchers.IO) {
        val appCtx = context.applicationContext
        val configuredLlmPort = ModelPrefsStore.getLocalApiPort(appCtx)
        val runningLlmPort = LlamaEngine.getInstanceOrNull()?.localApiPortFlow?.value ?: 0
        if (!ModelPrefsStore.isValidLocalApiPort(port)) {
            return@withContext StartResult.Failed(FailureReason.INVALID_PORT)
        }
        if (port == configuredLlmPort || (runningLlmPort > 0 && port == runningLlmPort)) {
            return@withContext StartResult.Failed(FailureReason.PORT_COLLISION)
        }
        val installed = installedImageModels(appCtx)
        if (installed.isEmpty()) {
            return@withContext StartResult.Failed(FailureReason.NO_INSTALLED_MODEL)
        }

        val bindHost = ModelPrefsStore.localApiBindHost(lanEnabled)
        val cleanKey = apiKey.trim()

        synchronized(lifecycleLock) {
            val epoch = serverEpoch.incrementAndGet()
            // Cleanly stop any prior server socket before rebinding (e.g. LAN toggle).
            val hadPrevious = server != null || _runningInfo.value.running
            try {
                server?.close()
            } catch (_: Exception) {
            }
            server = null

            val backend = AndroidImageApiBackend(appCtx, epoch)
            val newServer = ImageLocalApiServer(
                bindHost = bindHost,
                requestedPort = port,
                apiKey = cleanKey,
                backend = backend,
                onStatsChanged = { stats ->
                    _runningInfo.updateForImageApiEpoch(epoch) { cur ->
                        cur.copy(
                            busy = stats.busy,
                            loadedModelId = stats.loadedModelId,
                            totalRequests = stats.totalRequests,
                            totalErrors = stats.totalErrors,
                            lastStatusCode = stats.lastStatusCode,
                        )
                    }
                },
            )
            val boundPort = try {
                newServer.start()
            } catch (e: IOException) {
                Log.w(TAG, "Failed to bind Image Local API on $bindHost:$port: ${e.message}")
                try {
                    newServer.close()
                } catch (_: Exception) {
                }
                if (hadPrevious) {
                    activeApiKey = ""
                    _runningInfo.value = RunningInfo()
                    ImageApiForegroundService.stop(appCtx)
                    val failedEpoch = serverEpoch.incrementAndGet()
                    releaseLoadedImageEngineAsync(appCtx, expectedEpoch = failedEpoch)
                }
                return@withContext StartResult.Failed(FailureReason.BIND_FAILED, e.message)
            }

            server = newServer
            activeApiKey = cleanKey
            releaseGate.onServerStarted()
            val displayUrl = computeDisplayUrl(boundPort, bindHost)
            val defaultModel = resolveDefaultImageModelFrom(appCtx, installed)
            val info = RunningInfo(
                epoch = epoch,
                running = true,
                port = boundPort,
                bindHost = bindHost,
                lanEnabled = lanEnabled,
                displayUrl = displayUrl,
                loadedModelId = loadedModelId(),
                busy = newServer.isApiGenerating,
                authEnabled = cleanKey.isNotEmpty(),
                totalRequests = 0L,
                totalErrors = 0L,
                lastStatusCode = 0,
            )
            _runningInfo.value = info
            ImageApiForegroundService.start(
                context = appCtx,
                port = boundPort,
                endpoint = displayUrl,
                modelName = defaultModel?.displayName ?: appCtx.getString(R.string.image_api_model_missing),
                lanEnabled = lanEnabled,
            )
            RuntimeLogBuffer.log(
                "image-api",
                "Started Image Local API on $bindHost:$boundPort (lan=$lanEnabled, auth=${cleanKey.isNotEmpty()})",
            )
            CriticalLog.log("image-api", "Started on $bindHost:$boundPort (display=$displayUrl)")
            StartResult.Started(info)
        }
    }

    suspend fun restartForLanChange(context: Context, lanEnabled: Boolean): StartResult {
        val cur = _runningInfo.value
        if (!cur.running || cur.port <= 0) {
            return StartResult.Failed(FailureReason.BIND_FAILED, "Server not running")
        }
        val key = activeApiKey
        return start(context, cur.port, key, lanEnabled)
    }

    fun stop(context: Context, releaseEngine: Boolean = true) {
        val appCtx = context.applicationContext
        val oldServer: ImageLocalApiServer?
        val stopEpoch: Long
        synchronized(lifecycleLock) {
            stopEpoch = serverEpoch.incrementAndGet()
            oldServer = server
            server = null
            activeApiKey = ""
            _runningInfo.value = RunningInfo()
        }
        finishImageApiStop(
            lifecycleLock,
            closePrevious = { oldServer?.close() },
            hasServer = { server != null },
            stopForeground = { ImageApiForegroundService.stop(appCtx) },
        )
        RuntimeLogBuffer.log("image-api", "Stopped Image Local API")
        CriticalLog.log("image-api", "Stopped Image Local API (releaseEngine=$releaseEngine)")

        if (releaseEngine) {
            releaseLoadedImageEngineAsync(appCtx, expectedEpoch = stopEpoch)
        }
    }

    /**
     * Non-blocking fire-and-forget stop safe to invoke from Main-thread callbacks
     * (e.g. `Service.onTimeout` or notification action) without risking ANR from
     * `ServerSocket.close()` / worker pool shutdown.
     */
    fun stopInBackground(context: Context, releaseEngine: Boolean = true) {
        val appCtx = context.applicationContext
        controllerScope.launch(NonCancellable) {
            stop(appCtx, releaseEngine = releaseEngine)
        }
    }

    fun refreshForegroundService(context: Context) {
        syncLoadedModelState()
        val info = _runningInfo.value
        if (!info.running || info.port <= 0) return
        val appCtx = context.applicationContext
        val modelName = info.loadedModelId?.let { id ->
            ModelInfo.AVAILABLE_MODELS.firstOrNull { it.id == id }?.displayName ?: id
        } ?: resolveDefaultImageModel(appCtx)?.displayName ?: appCtx.getString(R.string.image_api_model_missing)
        ImageApiForegroundService.start(
            context = appCtx,
            port = info.port,
            endpoint = info.displayUrl,
            modelName = modelName,
            lanEnabled = info.lanEnabled,
        )
    }

    internal suspend fun onImageModelDeletingCore(
        modelId: String,
        currentLoadedModelId: () -> String?,
        releaseEngine: suspend () -> Unit,
        clearLoadedInfo: (String) -> Unit,
    ) {
        if (currentLoadedModelId() == modelId) {
            releaseEngine()
            clearLoadedInfo(modelId)
        }
    }

    internal suspend fun onImageModelDeletedCore(
        modelId: String,
        currentLoadedModelId: () -> String?,
        releaseEngine: suspend () -> Unit,
        clearLoadedInfo: (String) -> Unit,
        isServerRunning: () -> Boolean,
        hasInstalledModels: () -> Boolean,
        stopServer: () -> Unit,
    ) {
        if (currentLoadedModelId() == modelId) {
            releaseEngine()
            clearLoadedInfo(modelId)
        }
        if (isServerRunning() && !hasInstalledModels()) {
            stopServer()
        }
    }

    /**
     * Phase 1 (BEFORE deleting files on disk): unloads and releases the native
     * [ImageEngine] if it currently holds [modelId] so mmap/file handles are
     * closed prior to disk removal.
     */
    suspend fun onImageModelDeleting(context: Context, modelId: String) {
        val epoch = _runningInfo.value.epoch
        onImageModelDeletingCore(
            modelId = modelId,
            currentLoadedModelId = { loadedModelId() },
            releaseEngine = { releaseLoadedImageEngineNow(expectedEpoch = null) },
            clearLoadedInfo = { deletedId ->
                _runningInfo.updateForImageApiEpoch(epoch) { cur ->
                    if (cur.loadedModelId == deletedId) cur.copy(loadedModelId = null) else cur
                }
            },
        )
    }

    /**
     * Phase 2 (AFTER deleting files on disk): stops `:8081` (server + FGS +
     * WakeLock + status capsule) when no installed image models remain.
     */
    suspend fun onImageModelDeleted(context: Context, modelId: String) {
        val appCtx = context.applicationContext
        val epoch = _runningInfo.value.epoch
        onImageModelDeletedCore(
            modelId = modelId,
            currentLoadedModelId = { loadedModelId() },
            releaseEngine = { releaseLoadedImageEngineNow(expectedEpoch = null) },
            clearLoadedInfo = { deletedId ->
                _runningInfo.updateForImageApiEpoch(epoch) { cur ->
                    if (cur.loadedModelId == deletedId) cur.copy(loadedModelId = null) else cur
                }
            },
            isServerRunning = { _runningInfo.value.running },
            hasInstalledModels = { installedImageModels(appCtx).isNotEmpty() },
            stopServer = { stop(appCtx, releaseEngine = true) },
        )
    }

    private fun releaseLoadedImageEngineAsync(context: Context, expectedEpoch: Long?) {
        controllerScope.launch(NonCancellable) {
            releaseLoadedImageEngineNow(expectedEpoch = expectedEpoch)
            if (!isRunning && (expectedEpoch == null || serverEpoch.get() == expectedEpoch)) {
                cleanupTempDir(context)
            }
        }
    }

    private suspend fun releaseLoadedImageEngineNow(expectedEpoch: Long?) {
        engineReleaseMutex.withLock {
            if (expectedEpoch != null && serverEpoch.get() != expectedEpoch) {
                CriticalLog.log("image-api", "Skipping stale ImageEngine release (epoch=$expectedEpoch != ${serverEpoch.get()})")
                return
            }
            if (releaseGate.deferIfApiActive(expectedEpoch)) {
                CriticalLog.log("image-api", "Deferring ImageEngine release until in-flight API generation finishes")
                return
            }
            val engine = ImageEngine.getInstanceOrNull()
            if (engine == null) {
                syncLoadedModelState()
                return
            }
            val interactiveOwns = isInteractiveEngineActive() ||
                DualStackArbitrator.isImageActive ||
                engine.isGenerating ||
                engine.state.value is ImageState.LoadingModel
            if (interactiveOwns) {
                CriticalLog.log("image-api", "Skipping ImageEngine release: interactive UI draw/load owns the engine")
                return
            }
            try {
                ImageIdleReleaseController.onExplicitRelease()
                if (engine.isLoaded) {
                    engine.destroyIfLoaded()
                }
                if (expectedEpoch != null && serverEpoch.get() != expectedEpoch) {
                    return
                }
                if (!engine.isDestroyed && !isInteractiveEngineActive() && !DualStackArbitrator.isImageActive) {
                    DualStackArbitrator.destroyImageEngineAsync(engine)
                }
                syncLoadedModelState()
                CriticalLog.log("image-api", "Released warm ImageEngine")
            } catch (e: Exception) {
                Log.w(TAG, "Failed to release ImageEngine on stop: ${e.message}")
            }
        }
    }

    private fun cleanupTempDir(context: Context) {
        val dir = File(context.cacheDir, TMP_SUBDIR)
        if (dir.isDirectory) {
            dir.listFiles()?.forEach { runCatching { it.delete() } }
        }
    }

    internal fun resolveColdCapabilityHttpError(
        decision: EngineCapabilityArbitrator.ArbitrationDecision,
        unavailableMessage: String,
    ): ImageLocalApiServer.HttpError? {
        if (decision.isPermitted) return null
        val reasons = decision.reasons
        return when {
            decision.status == EngineCapabilityArbitrator.DecisionStatus.PENDING ||
                EngineCapabilityArbitrator.ArbitrationReason.PROBE_PENDING in reasons ->
                ImageLocalApiServer.HttpError(
                    statusCode = 503,
                    errorType = "server_error",
                    errorCode = "capability_probe_pending",
                    message = "Device capability probing is still completing. Please retry shortly.",
                    retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                )
            EngineCapabilityArbitrator.ArbitrationReason.BACKEND_QUARANTINED in reasons ->
                ImageLocalApiServer.HttpError(
                    statusCode = 503,
                    errorType = "server_error",
                    errorCode = "image_backend_quarantined",
                    message = unavailableMessage,
                    retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                )
            EngineCapabilityArbitrator.ArbitrationReason.PEER_LLM_BUSY in reasons ->
                ImageLocalApiServer.HttpError(
                    statusCode = 503,
                    errorType = "server_error",
                    errorCode = "llm_busy",
                    message = "Chat model is actively generating. Please retry shortly.",
                    retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                )
            EngineCapabilityArbitrator.ArbitrationReason.PEER_TTS_BUSY in reasons ->
                ImageLocalApiServer.HttpError(
                    statusCode = 503,
                    errorType = "server_error",
                    errorCode = "tts_busy",
                    message = "TTS model is actively generating. Please retry shortly.",
                    retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                )
            EngineCapabilityArbitrator.ArbitrationReason.OS_LOW_MEMORY in reasons ||
                EngineCapabilityArbitrator.ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW in reasons ->
                ImageLocalApiServer.HttpError(
                    statusCode = 503,
                    errorType = "server_error",
                    errorCode = "image_memory_constrained",
                    message = "Available memory is below the safe image generation window. Please retry shortly.",
                    retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                )
            else ->
                ImageLocalApiServer.HttpError(
                    statusCode = 503,
                    errorType = "server_error",
                    errorCode = "image_backend_unavailable",
                    message = unavailableMessage,
                )
        }
    }

    internal fun resolveCoexistenceAction(
        runtime: RuntimeCapabilities?,
        memory: EngineCapabilityArbitrator.LiveMemorySignal,
        llamaLoaded: Boolean,
        llamaBusy: Boolean,
        llamaIsMoe: Boolean,
        llmExternalApiExposed: Boolean,
        requiredBytes: Long,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
        loadedBackend: RuntimeBackend? = null,
        llamaIsImported: Boolean = false,
    ): DualStackArbitrator.ImageAdmissionAction =
        EngineCapabilityArbitrator.evaluateImageCoexistenceWithLlm(
            runtime = runtime,
            memory = memory,
            llamaLoaded = llamaLoaded,
            llamaBusy = llamaBusy,
            llamaIsMoe = llamaIsMoe,
            loadedBackend = loadedBackend,
            llamaIsImported = llamaIsImported,
            llmExternalApiExposed = llmExternalApiExposed,
            requiredBytes = requiredBytes,
            quarantine = quarantine,
        )

    private fun readMemAvailableBytes(context: Context): Long {
        val fromProc = runCatching {
            val file = File("/proc/meminfo")
            if (file.isFile && file.canRead()) {
                ImageApiMemoryGuard.parseProcMemAvailableBytes(file.readText(Charsets.UTF_8))
            } else {
                null
            }
        }.getOrNull()
        return fromProc ?: MemoryBudget.availableBytes(context)
    }

    private class AndroidImageApiBackend(
        private val appContext: Context,
        private val epoch: Long,
    ) : ImageLocalApiServer.Backend {

        override fun listInstalledModels(): List<ImageLocalApiServer.InstalledImageModel> =
            installedImageModels(appContext).map { model ->
                ImageLocalApiServer.InstalledImageModel(
                    id = model.id,
                    displayName = model.displayName,
                    defaultSteps = model.defaultSteps ?: ModelPrefsStore.DEFAULT_IMAGE_GEN_STEPS,
                    defaultCfg = model.defaultCfg ?: ModelPrefsStore.DEFAULT_IMAGE_GEN_CFG,
                )
            }

        override fun defaultModelId(): String? = resolveDefaultImageModel(appContext)?.id

        override fun loadedModelId(): String? = ImageLocalApiController.loadedModelId()

        override fun isExternallyBusy(): Boolean {
            if (isInteractiveEngineActive()) return true
            val engine = ImageEngine.getInstanceOrNull() ?: return false
            val st = engine.state.value
            return engine.isGenerating || st is ImageState.LoadingModel || st is ImageState.Initializing
        }

        override fun generate(request: ImageLocalApiServer.GenerationRequest): ImageLocalApiServer.GenerationResult {
            val model = installedImageModels(appContext).firstOrNull { it.id == request.modelId }
                ?: throw ImageLocalApiServer.HttpError(
                    statusCode = 404,
                    errorType = "invalid_request_error",
                    errorCode = "model_not_found",
                    message = "Requested image model is not installed.",
                    param = "model",
                )

            return runBlocking(Dispatchers.IO) {
                if (!releaseGate.tryBeginApiGeneration()) {
                    throw ImageLocalApiServer.HttpError(
                        statusCode = 503,
                        errorType = "server_error",
                        errorCode = "engine_busy",
                        message = "Image generation is already in progress. Please retry shortly.",
                        retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                    )
                }
                try {
                    executeGeneration(model, request)
                } finally {
                    val action = releaseGate.finishApiGeneration(
                        serverRunning = isRunning,
                        interactiveOwns = isInteractiveEngineActive(),
                        currentEpoch = serverEpoch.get(),
                    )
                    if (action.shouldRelease) {
                        releaseLoadedImageEngineAsync(appContext, expectedEpoch = action.expectedEpoch)
                    } else {
                        ImageIdleReleaseController.onNonStandaloneDrawFinished()
                    }
                }
            }
        }

        private suspend fun executeGeneration(
            model: ModelInfo,
            request: ImageLocalApiServer.GenerationRequest,
        ): ImageLocalApiServer.GenerationResult {
            val totalStartMs = SystemClock.elapsedRealtime()
            val session = ImageModelSession.forModel(appContext, model)

            // Wait for any in-flight stop()-triggered engine release to finish before acquiring ImageEngine.
            engineReleaseMutex.withLock { /* barrier */ }

            if (isInteractiveEngineActive()) {
                throw ImageLocalApiServer.HttpError(
                    statusCode = 503,
                    errorType = "server_error",
                    errorCode = "engine_busy",
                    message = "Image generation is already in progress. Please retry shortly.",
                    retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                )
            }

            val (probed, runtime) = EngineCapabilityArbitrator.awaitRuntimeCapabilities(appContext)
            val initialMemSignal = EngineCapabilityArbitrator.LiveMemorySignal(
                availableRamBytes = readMemAvailableBytes(appContext),
                lowMemory = RuntimeCapabilities.lowMemory(appContext),
            )
            val existingEngine = ImageEngine.getInstanceOrNull()
            val imageAlreadyWarm = existingEngine?.canReuse(session) == true
            val requiredBytes = if (imageAlreadyWarm) {
                MemoryBudget.requiredBytesForWarmImageDraw(request.width, request.height)
            } else {
                MemoryBudget.requiredBytesForImage(imageStackBytes(model), request.width, request.height)
            }
            val unavailableMessage = appContext.getString(R.string.imagegen_backend_unavailable)
            var arbDecision = EngineCapabilityArbitrator.evaluateImageGen(
                runtime = runtime,
                probed = probed,
                memory = initialMemSignal,
                stacks = EngineCapabilityArbitrator.snapshotActiveStacks(),
                imageAlreadyWarm = imageAlreadyWarm,
                requiredBytes = requiredBytes,
            )
            resolveColdCapabilityHttpError(arbDecision, unavailableMessage)?.let { err ->
                RuntimeLogBuffer.log("image-api", "Cold request rejected: ${arbDecision.formatDiagnosticSummary()}")
                throw err
            }
            if (EngineCapabilityArbitrator.PeerStack.TTS in arbDecision.evictTargets) {
                if (!TtsEngine.releaseIdleIfUnowned()) {
                    throw ImageLocalApiServer.HttpError(
                        statusCode = 503,
                        errorType = "server_error",
                        errorCode = "tts_busy",
                        message = "TTS model is actively generating. Please retry shortly.",
                        retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                    )
                }
                arbDecision = EngineCapabilityArbitrator.evaluateImageGen(
                    runtime = runtime,
                    probed = probed,
                    memory = EngineCapabilityArbitrator.LiveMemorySignal(
                        availableRamBytes = readMemAvailableBytes(appContext),
                        lowMemory = RuntimeCapabilities.lowMemory(appContext),
                    ),
                    stacks = EngineCapabilityArbitrator.snapshotActiveStacks(),
                    imageAlreadyWarm = imageAlreadyWarm,
                    requiredBytes = requiredBytes,
                )
                resolveColdCapabilityHttpError(arbDecision, unavailableMessage)?.let { err ->
                    RuntimeLogBuffer.log("image-api", "Post-TTS eviction rejected: ${arbDecision.formatDiagnosticSummary()}")
                    throw err
                }
            }
            if (model.currentCompatibility().selectedBackend == null) {
                throw ImageLocalApiServer.HttpError(
                    statusCode = 503,
                    errorType = "server_error",
                    errorCode = "image_backend_unavailable",
                    message = unavailableMessage,
                )
            }
            if (arbDecision.status == EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED) {
                RuntimeLogBuffer.log("image-api", "Admitted with constrained window: ${arbDecision.formatDiagnosticSummary()}")
            }
            val engine = ImageEngine.getInstance(appContext)
            // Reject an unavailable build before memory arbitration can evict chat.
            if (!engine.awaitInitialized()) {
                throw ImageLocalApiServer.HttpError(
                    statusCode = 503,
                    errorType = "server_error",
                    errorCode = "image_engine_unavailable",
                    message = appContext.getString(R.string.imagegen_native_unavailable),
                )
            }
            val currentState = engine.state.value
            if (engine.isGenerating || currentState is ImageState.LoadingModel) {
                throw ImageLocalApiServer.HttpError(
                    statusCode = 503,
                    errorType = "server_error",
                    errorCode = "engine_busy",
                    message = "Image generation is already in progress. Please retry shortly.",
                    retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                )
            }

            return DualStackArbitrator.withImageLease(
                evaluateAdmission = {
                    evaluateMemoryCoexistenceDecision(
                        model = model,
                        width = request.width,
                        height = request.height,
                        imageAlreadyWarm = engine.canReuse(session),
                    )
                },
                unloadLlm = {
                    val llama = LlamaEngine.getInstanceOrNull()
                    if (llama == null) {
                        true
                    } else {
                        Log.i(TAG, "Unloading idle chat LLM before ImageEngine execution")
                        RuntimeLogBuffer.log("image-api", "Unloading idle chat LLM before image generation")
                        CriticalLog.log("image-api", "Unloading idle chat LLM before ImageEngine execution")
                        ChatModelRelease.forImage(llama, cancelGenerationFirst = false)
                    }
                },
                onLlmUnloaded = {
                    try {
                        System.gc()
                        Runtime.getRuntime().gc()
                    } catch (_: Exception) {
                    }
                },
                onBusy = { reason ->
                    if (reason == DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE) {
                        CriticalLog.log("image-api", "Rejecting image request (503): another image draw is active")
                        throw ImageLocalApiServer.HttpError(
                            statusCode = 503,
                            errorType = "server_error",
                            errorCode = "engine_busy",
                            message = "Image generation is already in progress. Please retry shortly.",
                            retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                        )
                    }
                    CriticalLog.log("image-api", "Rejecting image request (503): chat LLM is actively busy ($reason)")
                    throw ImageLocalApiServer.HttpError(
                        statusCode = 503,
                        errorType = "server_error",
                        errorCode = "llm_busy",
                        message = "Chat model is actively generating. Please retry shortly.",
                        retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                    )
                },
                onUnloadFailed = {
                    ImageApiMemoryGuard.requireReleased(false)
                    error("unreachable")
                },
            ) {
                ImageIdleReleaseController.onDrawStarted()
                // Re-verify live memory & quarantine after any LLM unload inside the lease
                // so a still-OOM or newly quarantined device fails cleanly before native load.
                val postLeaseDecision = EngineCapabilityArbitrator.evaluateImageGen(
                    runtime = LlamaEngine.runtimeCapabilities,
                    probed = LlamaEngine.isBackendProbed(),
                    memory = EngineCapabilityArbitrator.LiveMemorySignal(
                        availableRamBytes = readMemAvailableBytes(appContext),
                        lowMemory = RuntimeCapabilities.lowMemory(appContext),
                    ),
                    stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(
                        ttsLoaded = TtsEngine.isLoadedProcessWide(),
                        ttsBusy = TtsEngine.isBusyProcessWide(),
                    ),
                    imageAlreadyWarm = engine.canReuse(session),
                    requiredBytes = requiredBytes,
                )
                resolveColdCapabilityHttpError(postLeaseDecision, unavailableMessage)?.let { err ->
                    RuntimeLogBuffer.log("image-api", "Post-lease gate rejected: ${postLeaseDecision.formatDiagnosticSummary()}")
                    throw err
                }
                var loadMs = 0L
                if (!engine.canReuse(session)) {
                    if (engine.isLoaded) {
                        engine.destroyIfLoaded()
                        _runningInfo.updateForImageApiEpoch(epoch) { it.copy(loadedModelId = null) }
                    }

                    val loadStartMs = SystemClock.elapsedRealtime()
                    val ok = engine.loadModel(session)
                    loadMs = SystemClock.elapsedRealtime() - loadStartMs
                    if (!ok) {
                        RuntimeLogBuffer.log("image-api", "Model load failed (${model.id})")
                        throw ImageLocalApiServer.HttpError(
                            statusCode = 500,
                            errorType = "server_error",
                            errorCode = "model_load_failed",
                            message = "Failed to load the image model.",
                        )
                    }
                    RuntimeLogBuffer.log("image-api", "Loaded ${model.id} in $loadMs ms")
                }
                _runningInfo.updateForImageApiEpoch(epoch) { it.copy(loadedModelId = model.id) }

                val tmpDir = File(appContext.cacheDir, TMP_SUBDIR).apply { mkdirs() }
                val outFile = File(tmpDir, "gen_${UUID.randomUUID()}.png")
                val listenerToken = nextListenerToken.decrementAndGet()
                var samplingStartMs = 0L
                var decodeStartMs = 0L
                val stepTimesMs = ArrayList<Double>(request.steps)

                val timingListener = object : ImageEngine.ProgressListener {
                    override fun onStep(
                        samplePass: Int,
                        stage: Int,
                        step: Int,
                        steps: Int,
                        elapsedMs: Double,
                    ): Boolean {
                        val now = SystemClock.elapsedRealtime()
                        when (stage) {
                            ImageEngine.STAGE_SAMPLING -> {
                                if (samplingStartMs == 0L) samplingStartMs = now
                                if (step > 0 && elapsedMs > 0.0) {
                                    synchronized(stepTimesMs) { stepTimesMs.add(elapsedMs) }
                                }
                            }
                            ImageEngine.STAGE_DECODING -> {
                                if (decodeStartMs == 0L) decodeStartMs = now
                            }
                        }
                        return true
                    }

                    override fun onPreview(
                        samplePass: Int,
                        step: Int,
                        width: Int,
                        height: Int,
                        rgb: ByteArray,
                    ) = Unit
                }

                engine.setProgressListener(listenerToken, timingListener)
                try {
                    val usedSeed = try {
                        engine.generate(
                            prompt = request.prompt,
                            negativePrompt = request.negativePrompt,
                            width = request.width,
                            height = request.height,
                            steps = request.steps,
                            cfg = request.cfgScale,
                            seed = request.seed,
                            outputPath = outFile.absolutePath,
                        )
                    } finally {
                        engine.setProgressListener(listenerToken, null)
                    }

                    if (usedSeed == null || !outFile.isFile || outFile.length() <= 0L) {
                        RuntimeLogBuffer.log("image-api", "Generation failed (${model.id})")
                        throw ImageLocalApiServer.HttpError(
                            statusCode = 500,
                            errorType = "server_error",
                            errorCode = "generation_failed",
                            message = "Image generation failed.",
                        )
                    }

                    val pngBytes = outFile.readBytes()
                    val now = SystemClock.elapsedRealtime()
                    val totalMs = now - totalStartMs
                    val encodeMs = engine.encodeMs.takeIf { it > 0L }
                    val decodeMs = engine.decodeMs.takeIf { it > 0L }
                        ?: decodeStartMs.takeIf { it > 0L }?.let { (now - it).coerceAtLeast(1L) }
                    val capturedSteps = synchronized(stepTimesMs) { stepTimesMs.toList() }
                    val diffusionTotalMs = when {
                        samplingStartMs > 0L && decodeStartMs > samplingStartMs ->
                            decodeStartMs - samplingStartMs
                        capturedSteps.isNotEmpty() -> capturedSteps.sum().toLong()
                        else -> null
                    }
                    val msPerStep = if (diffusionTotalMs != null && request.steps > 0) {
                        diffusionTotalMs.toDouble() / request.steps
                    } else {
                        null
                    }
                    val steadyMsPerStep = when {
                        capturedSteps.size >= 2 -> capturedSteps.drop(1).average()
                        capturedSteps.size == 1 -> capturedSteps[0]
                        else -> null
                    }

                    RuntimeLogBuffer.log(
                        "image-api",
                        "Generated ${request.width}x${request.height} (${model.id}, steps=${request.steps}, seed=$usedSeed) in $totalMs ms (${pngBytes.size / 1024} KiB)",
                    )

                    ImageLocalApiServer.GenerationResult(
                        pngBytes = pngBytes,
                        seedUsed = usedSeed,
                        modelId = model.id,
                        width = request.width,
                        height = request.height,
                        timings = ImageLocalApiServer.GenerationTimings(
                            loadMs = loadMs,
                            textEncodeMs = encodeMs,
                            diffusionTotalMs = diffusionTotalMs,
                            steps = request.steps,
                            diffusionMsPerStep = msPerStep,
                            diffusionSteadyMsPerStep = steadyMsPerStep,
                            vaeDecodeMs = decodeMs,
                            totalMs = totalMs,
                        ),
                    )
                } finally {
                    runCatchingNonCancellation { outFile.delete() }
                }
            }
        }

        private fun imageStackBytes(model: ModelInfo): Long {
            val onDisk = File(ModelStorage.modelDirFor(appContext, model), model.ggufFileName).length() +
                model.extraFiles.sumOf { ModelStorage.extraFilePath(appContext, it).length() }
            return ImageStackLifecycleCoordinator.computeImageStackBytes(onDisk, model.installedBytes)
        }

        private suspend fun evaluateMemoryCoexistenceDecision(
            model: ModelInfo,
            width: Int,
            height: Int,
            imageAlreadyWarm: Boolean,
        ): DualStackArbitrator.ImageAdmissionAction {
            val llama = LlamaEngine.getInstanceOrNull() ?: return DualStackArbitrator.ImageAdmissionAction.PROCEED
            val llamaLoaded = llama.isLoadedForImageArbitration()
            val llamaBusy = llama.isActivelyBusyForImageArbitration()
            if (!llamaLoaded && !llamaBusy) return DualStackArbitrator.ImageAdmissionAction.PROCEED

            val llamaIsMoe = llama.isLoadedModelHexagonMoe
            val loadedBackend = LlamaEngine.getLoadedBackend()
            val llamaIsImported = llama.isLoadedModelImported
            val llmApiExposed = llama.isLocalApiUserExposed
            val memAvailBytes = readMemAvailableBytes(appContext)
            val lowMemory = RuntimeCapabilities.lowMemory(appContext)
            val runtime = LlamaEngine.runtimeCapabilities
            val memAvailMb = memAvailBytes / (1024L * 1024L)
            val requiredBytes = if (imageAlreadyWarm) {
                MemoryBudget.requiredBytesForWarmImageDraw(width, height)
            } else {
                MemoryBudget.requiredBytesForImage(imageStackBytes(model), width, height)
            }
            val requiredMb = maxOf(ImageApiMemoryGuard.MIN_MEM_AVAILABLE_WITH_LLM_BYTES, requiredBytes) / (1024L * 1024L)
            return when (
                resolveCoexistenceAction(
                    runtime = runtime,
                    memory = EngineCapabilityArbitrator.LiveMemorySignal(
                        availableRamBytes = memAvailBytes,
                        lowMemory = lowMemory,
                    ),
                    llamaLoaded = llamaLoaded,
                    llamaBusy = llamaBusy,
                    llamaIsMoe = llamaIsMoe,
                    loadedBackend = loadedBackend,
                    llamaIsImported = llamaIsImported,
                    llmExternalApiExposed = llmApiExposed,
                    requiredBytes = requiredBytes,
                )
            ) {
                DualStackArbitrator.ImageAdmissionAction.PROCEED -> {
                    CriticalLog.log(
                        "image-api",
                        "MemAvailable=${memAvailMb} MB >= ${requiredMb} MB (warm=$imageAlreadyWarm, moe=$llamaIsMoe, hyperos=${runtime?.hyperOsDmaBufCapped == true}); keeping dense chat LLM loaded",
                    )
                    DualStackArbitrator.ImageAdmissionAction.PROCEED
                }
                DualStackArbitrator.ImageAdmissionAction.REJECT_LLM_BUSY -> {
                    CriticalLog.log(
                        "image-api",
                        "Rejecting image request (503): chat LLM busy (MemAvailable=${memAvailMb} MB, moe=$llamaIsMoe)",
                    )
                    DualStackArbitrator.ImageAdmissionAction.REJECT_LLM_BUSY
                }
                DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST -> {
                    CriticalLog.log(
                        "image-api",
                        "Requiring idle chat LLM unload before image execution " +
                            "(MemAvailable=${memAvailMb} MB, need=${requiredMb} MB, warm=$imageAlreadyWarm, moe=$llamaIsMoe, backend=$loadedBackend, imported=$llamaIsImported, llmApi=$llmApiExposed, hyperos=${runtime?.hyperOsDmaBufCapped == true}, lowMem=$lowMemory)",
                    )
                    DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST
                }
            }
        }
    }
}
