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
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException
import java.util.UUID
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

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
    private const val IMAGE_API_BACKEND = "diffusion=HTP0,te=HTP0,vae=HTP0"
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

    private val lifecycleLock = Any()
    private val engineReleaseMutex = Mutex()
    private val controllerScope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    // Negative tokens never collide with MainActivity's positive generation tokens.
    private val nextListenerToken = AtomicLong(-1000L)
    // Monotonically incremented on every start/stop to cancel stale async engine releases.
    private val serverEpoch = AtomicLong(0L)
    // Ref-counted interactive UI image load/draw sessions owning the shared ImageEngine singleton.
    private val interactiveEngineDepth = AtomicInteger(0)
    // True while this controller is actively executing an API load/draw on ImageEngine.
    private val apiGenerationActive = AtomicBoolean(false)

    private val _runningInfo = MutableStateFlow(RunningInfo())
    val runningInfoFlow: StateFlow<RunningInfo> = _runningInfo.asStateFlow()

    @Volatile
    private var server: ImageLocalApiServer? = null

    @Volatile
    private var activeApiKey: String = ""

    @Volatile
    private var loadedModelIdCache: String? = null

    val isRunning: Boolean
        get() = _runningInfo.value.running

    val isBusy: Boolean
        get() = apiGenerationActive.get() || (server?.isApiGenerating == true)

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
        if (engine == null || !engine.isLoaded || engine.isDestroyed) {
            loadedModelIdCache = null
            return null
        }
        return loadedModelIdCache
    }

    /** Returns installed local text-to-image models on disk. */
    fun installedImageModels(context: Context): List<ModelInfo> {
        val appCtx = context.applicationContext
        return ModelInfo.AVAILABLE_MODELS.filter { model ->
            model.isImage && ModelStorage.modelsExist(appCtx, model)
        }
    }

    /** Picks the active selected image model if installed, else default Q4, else first installed. */
    fun resolveDefaultImageModel(context: Context): ModelInfo? {
        val appCtx = context.applicationContext
        val installed = installedImageModels(appCtx)
        return resolveDefaultImageModelFrom(appCtx, installed)
    }

    /** Resolves the default image model from a pre-scanned list without extra disk I/O. */
    fun resolveDefaultImageModelFrom(context: Context, installed: List<ModelInfo>): ModelInfo? {
        if (installed.isEmpty()) return null
        val storedId = ModelPrefsStore.prefs(context.applicationContext)
            .getString(ModelPrefsStore.KEY_SELECTED_MODEL, null)
        return installed.firstOrNull { it.id == storedId }
            ?: installed.firstOrNull { it.id == ModelInfo.DEFAULT_IMAGE_MODEL_ID }
            ?: installed.first()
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

            val backend = AndroidImageApiBackend(appCtx)
            val newServer = ImageLocalApiServer(
                bindHost = bindHost,
                requestedPort = port,
                apiKey = cleanKey,
                backend = backend,
                onStatsChanged = { stats ->
                    val cur = _runningInfo.value
                    if (cur.running && serverEpoch.get() == epoch) {
                        _runningInfo.value = cur.copy(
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
            val displayUrl = computeDisplayUrl(boundPort, bindHost)
            val defaultModel = resolveDefaultImageModel(appCtx)
            val info = RunningInfo(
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
                modelName = defaultModel?.displayName ?: ModelInfo.DEFAULT_IMAGE_MODEL_ID,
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
        runCatching { oldServer?.close() }
        ImageApiForegroundService.stop(appCtx)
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
        val info = _runningInfo.value
        if (!info.running || info.port <= 0) return
        val appCtx = context.applicationContext
        val modelName = info.loadedModelId?.let { id ->
            ModelInfo.AVAILABLE_MODELS.firstOrNull { it.id == id }?.displayName ?: id
        } ?: resolveDefaultImageModel(appCtx)?.displayName ?: ModelInfo.DEFAULT_IMAGE_MODEL_ID
        ImageApiForegroundService.start(
            context = appCtx,
            port = info.port,
            endpoint = info.displayUrl,
            modelName = modelName,
            lanEnabled = info.lanEnabled,
        )
    }

    /** Called when an image model is deleted from storage so stale handles are released cleanly. */
    suspend fun onImageModelDeleted(context: Context, modelId: String) {
        if (loadedModelId() == modelId) {
            releaseLoadedImageEngineNow(expectedEpoch = null)
            val cur = _runningInfo.value
            if (cur.running && cur.loadedModelId == modelId) {
                _runningInfo.value = cur.copy(loadedModelId = null)
            }
        }
        val cur = _runningInfo.value
        if (cur.running && installedImageModels(context).isEmpty()) {
            stop(context, releaseEngine = true)
        }
    }

    private fun releaseLoadedImageEngineAsync(context: Context, expectedEpoch: Long) {
        controllerScope.launch(NonCancellable) {
            releaseLoadedImageEngineNow(expectedEpoch = expectedEpoch)
            if (serverEpoch.get() == expectedEpoch) {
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
            val engine = ImageEngine.getInstanceOrNull()
            if (engine == null) {
                loadedModelIdCache = null
                return
            }
            val interactiveOwns = isInteractiveEngineActive() ||
                (!apiGenerationActive.get() && (engine.isGenerating || engine.state.value is ImageState.LoadingModel))
            if (interactiveOwns) {
                CriticalLog.log("image-api", "Skipping ImageEngine release: interactive UI draw/load owns the engine")
                return
            }
            loadedModelIdCache = null
            try {
                if (engine.isLoaded) {
                    engine.destroyIfLoaded()
                }
                if (expectedEpoch != null && serverEpoch.get() != expectedEpoch) {
                    return
                }
                if (!engine.isDestroyed && !isInteractiveEngineActive()) {
                    engine.destroy()
                }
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
                    message = "Image model '${request.modelId}' is not installed.",
                    param = "model",
                )

            return runBlocking(Dispatchers.IO) {
                if (!apiGenerationActive.compareAndSet(false, true)) {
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
                    apiGenerationActive.set(false)
                }
            }
        }

        private suspend fun executeGeneration(
            model: ModelInfo,
            request: ImageLocalApiServer.GenerationRequest,
        ): ImageLocalApiServer.GenerationResult {
            val totalStartMs = SystemClock.elapsedRealtime()
            val diffusionPath = ModelStorage.modelPath(appContext, model)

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

            val engine = ImageEngine.getInstance(appContext).let { current ->
                if (current.isDestroyed) ImageEngine.getInstance(appContext) else current
            }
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

            val isAlreadyWarm = engine.isLoaded &&
                !engine.isDestroyed &&
                engine.state.value is ImageState.Ready &&
                engine.loadedDiffusionModelPath == diffusionPath

            var loadMs = 0L
            if (!isAlreadyWarm) {
                enforceMemoryCoexistenceGuard()

                if (engine.isLoaded) {
                    engine.destroyIfLoaded()
                }
                loadedModelIdCache = null

                val loadStartMs = SystemClock.elapsedRealtime()
                val ok = engine.loadModel(
                    diffusionModelPath = diffusionPath,
                    llmPath = ModelStorage.imageTextEncoderPath(appContext, model),
                    vaePath = ModelStorage.imageVaePath(appContext, model),
                    tokenizerPath = ModelStorage.imageTokenizerPath(appContext, model),
                    nThreads = 0,
                    backend = IMAGE_API_BACKEND,
                    connectorsPath = ModelStorage.imageConnectorsPath(appContext, model),
                    moeManifestPath = ModelStorage.imageMoeManifestPath(appContext, model),
                    moeMode = ImageEngine.MOE_MODE_OFF,
                    moeBackend = "cpu",
                )
                loadMs = SystemClock.elapsedRealtime() - loadStartMs
                if (!ok) {
                    val detail = engine.lastError ?: "Failed to load image model '${model.id}'"
                    RuntimeLogBuffer.log("image-api", "Model load failed (${model.id}): $detail")
                    throw ImageLocalApiServer.HttpError(
                        statusCode = 500,
                        errorType = "server_error",
                        errorCode = "model_load_failed",
                        message = detail,
                    )
                }
                loadedModelIdCache = model.id
                updateLoadedModelInfo(model.id)
                RuntimeLogBuffer.log("image-api", "Loaded ${model.id} in $loadMs ms")
            } else if (loadedModelIdCache != model.id) {
                loadedModelIdCache = model.id
                updateLoadedModelInfo(model.id)
            }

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
                    val detail = engine.lastError ?: "Image generation failed"
                    RuntimeLogBuffer.log("image-api", "Generation failed (${model.id}): $detail")
                    throw ImageLocalApiServer.HttpError(
                        statusCode = 500,
                        errorType = "server_error",
                        errorCode = "generation_failed",
                        message = detail,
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

                return ImageLocalApiServer.GenerationResult(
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
                runCatching { outFile.delete() }
            }
        }

        private suspend fun enforceMemoryCoexistenceGuard() {
            val llama = LlamaEngine.getInstanceOrNull() ?: return
            val state = llama.state.value
            val llamaLoaded = LlamaEngine.loadedModelId != null ||
                state is LlamaState.ModelReady ||
                state is LlamaState.LoadingModel ||
                state is LlamaState.ProcessingSystemPrompt ||
                state is LlamaState.PrefillingImage ||
                state is LlamaState.ProcessingUserPrompt ||
                state is LlamaState.Generating ||
                state is LlamaState.UnloadingModel
            if (!llamaLoaded) return

            val llamaBusy = state is LlamaState.LoadingModel ||
                state is LlamaState.ProcessingSystemPrompt ||
                state is LlamaState.PrefillingImage ||
                state is LlamaState.ProcessingUserPrompt ||
                state is LlamaState.Generating ||
                state is LlamaState.UnloadingModel ||
                llama.localApiRunningInfoFlow.value.externalBusy

            val memAvailBytes = readMemAvailableBytes(appContext)
            val memAvailMb = memAvailBytes / (1024L * 1024L)
            when (ImageApiMemoryGuard.decide(memAvailBytes, llamaLoaded = true, llamaBusy = llamaBusy)) {
                ImageApiMemoryGuard.Action.PROCEED -> {
                    CriticalLog.log("image-api", "MemAvailable=${memAvailMb} MB >= 5.5 GiB; keeping chat LLM loaded")
                }
                ImageApiMemoryGuard.Action.REJECT_LLM_BUSY -> {
                    CriticalLog.log("image-api", "Rejecting image load (503): chat LLM busy and MemAvailable=${memAvailMb} MB < 5.5 GiB")
                    throw ImageLocalApiServer.HttpError(
                        statusCode = 503,
                        errorType = "server_error",
                        errorCode = "llm_busy",
                        message = "Chat model is actively generating and available memory is below 5.5 GiB. Please retry shortly.",
                        retryAfterSeconds = ImageLocalApiServer.RETRY_AFTER_SECONDS,
                    )
                }
                ImageApiMemoryGuard.Action.UNLOAD_LLM_FIRST -> {
                    Log.i(TAG, "MemAvailable=${memAvailMb} MB < 5.5 GiB; unloading idle chat LLM before loading ImageEngine")
                    RuntimeLogBuffer.log("image-api", "Unloading idle chat LLM (MemAvailable=${memAvailMb} MB < 5.5 GiB)")
                    CriticalLog.log("image-api", "Unloading idle chat LLM before ImageEngine load (MemAvailable=${memAvailMb} MB)")
                    try {
                        llama.unloadModel()
                    } catch (e: Exception) {
                        Log.w(TAG, "Failed to unload chat LLM before ImageEngine load: ${e.message}")
                    }
                    runCatching {
                        System.gc()
                        Runtime.getRuntime().gc()
                    }
                }
            }
        }

        private fun updateLoadedModelInfo(modelId: String) {
            val cur = _runningInfo.value
            if (cur.running) {
                _runningInfo.value = cur.copy(loadedModelId = modelId)
            }
        }
    }
}
