package com.mobiinfer.demo

import android.content.Context
import android.os.Build
import android.util.Log
import androidx.annotation.Keep
import com.mobiinfer.demo.diagnostics.ExecutionPath
import com.mobiinfer.demo.diagnostics.RequestDiagnostics
import com.mobiinfer.demo.diagnostics.RequestDiagnosticsFormatter
import com.mobiinfer.demo.diagnostics.RequestOutcome
import com.mobiinfer.demo.diagnostics.ServerRequestDiagnostics
import com.mobiinfer.demo.diagnostics.SessionLifecycleTracker
import com.mobiinfer.demo.imagegen.MemoryBudget
import com.mobiinfer.demo.imagegen.SystemPrompts
import com.mobiinfer.demo.tools.AgentToolsProtocol
import com.mobiinfer.demo.tools.ToolExecutionResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.InputStream
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference

private external fun nativeSetFilesDir(filesDir: String)

sealed class LlamaState {
    object Uninitialized : LlamaState()
    object Initializing : LlamaState()
    object Initialized : LlamaState()
    object LoadingModel : LlamaState()
    object ModelReady : LlamaState()
    object ProcessingSystemPrompt : LlamaState()
    object PrefillingImage : LlamaState()
    object ProcessingUserPrompt : LlamaState()
    object Generating : LlamaState()
    object UnloadingModel : LlamaState()
    data class Error(val exception: Exception) : LlamaState()
}

class LlamaEngine private constructor(
    private val context: Context,
    private val nativeLibDir: String
) : MoeMemoryPressure.Owner {

    internal enum class VideoFramePrefillPath {
        DIRECT_RGB,
        REENCODE_RGB_TO_JPEG,
        ENCODED_BYTES,
    }

    companion object {
        private val TAG = LlamaEngine::class.java.simpleName

        @Volatile
        private var instance: LlamaEngine? = null

        /** Id of the model currently loaded in the engine (null when none). */
        @Volatile
        var loadedModelId: String? = null
            private set

        private val _activeBackend = MutableStateFlow(RuntimeBackend.CPU)
        val activeBackendFlow: StateFlow<RuntimeBackend> = _activeBackend.asStateFlow()

        private val _backendProbed = MutableStateFlow(false)
        val backendProbedFlow: StateFlow<Boolean> = _backendProbed.asStateFlow()

        private val _htpLoadRejected = MutableStateFlow(false)
        internal val htpLoadRejectedFlow: StateFlow<Boolean> = _htpLoadRejected.asStateFlow()

        private val _htpProbeCrashedFallback = MutableStateFlow(false)
        val htpProbeCrashedFallbackFlow: StateFlow<Boolean> = _htpProbeCrashedFallback.asStateFlow()

        @Volatile
        private var backendInitError: Throwable? = null

        internal const val MAX_URI_READ_BYTES = 32 * 1024 * 1024 // 32 MiB cap for content:// image reads
        internal const val CLEANUP_TIMEOUT_MS = 10_000L

        /**
         * True when the active singleton [LlamaEngine] currently has vision
         * loaded and routes frames directly through native `prefillImageRgb`
         * (dense non-embedded-server path), avoiding JPEG round-trips on video.
         */
        internal fun prefersDirectRgbImagePrefillCurrent(): Boolean {
            val eng = instance ?: return false
            return eng.isVisionSupported && eng.prefersDirectRgbImagePrefill()
        }

        internal fun resolveVideoFramePrefillPath(
            frame: ByteArray,
            directRgbAllowed: Boolean,
        ): VideoFramePrefillPath {
            val rawRgb = VideoFrameExtractor.decodeRawRgbFrame(frame)
            return when {
                rawRgb != null && directRgbAllowed -> VideoFramePrefillPath.DIRECT_RGB
                rawRgb != null -> VideoFramePrefillPath.REENCODE_RGB_TO_JPEG
                else -> VideoFramePrefillPath.ENCODED_BYTES
            }
        }

        internal fun readBoundedStreamBytes(
            input: InputStream,
            maxBytes: Int = MAX_URI_READ_BYTES,
        ): ByteArray? = LlamaEngineRuntimeHelpers.readBoundedStreamBytes(input, maxBytes)

        internal fun isMainThreadSafe(): Boolean = try {
            val mainLooper = android.os.Looper.getMainLooper()
            mainLooper != null && android.os.Looper.myLooper() === mainLooper
        } catch (_: Throwable) {
            false
        }

        internal fun dispatchCleanUpGuarded(
            isMainThread: Boolean,
            timeoutMs: Long,
            dispatcher: kotlinx.coroutines.CoroutineDispatcher,
            scope: CoroutineScope,
            onAsyncDispatch: (reason: String) -> Unit,
            performCleanUp: (throwOnInvalidState: Boolean) -> Unit,
        ): Boolean = LlamaEngineRuntimeHelpers.dispatchCleanUpGuarded(
            isMainThread = isMainThread,
            timeoutMs = timeoutMs,
            dispatcher = dispatcher,
            scope = scope,
            onAsyncDispatch = onAsyncDispatch,
            performCleanUp = performCleanUp,
        )

        @Volatile
        private var activeBackendDescription: String = ""

        @Volatile
        private var activeLowVmem: Boolean = false

        @Volatile
        private var loadedBackend: RuntimeBackend? = null

        @Volatile
        private var loadedBackendDescription: String = ""

        internal val deviceSocModel: String
            get() = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL else ""

        internal fun isMediaTekDevice(): Boolean =
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                (Build.SOC_MANUFACTURER.equals("MediaTek", ignoreCase = true) ||
                    (deviceSocModel.startsWith("MT", ignoreCase = true) &&
                        deviceSocModel.getOrNull(2)?.isDigit() == true))

        fun getActiveBackend(): RuntimeBackend = _activeBackend.value

        fun getActiveBackendDescription(): String = activeBackendDescription

        /** True on Hexagon v73/v75 devices constrained by the 32-bit HAP_mmap window. */
        fun isLowVmemDevice(): Boolean = activeLowVmem

        /** Actual backend executing the currently loaded model (may differ from probed after CPU fallback). */
        fun getLoadedBackend(): RuntimeBackend? = loadedBackend

        fun getLoadedBackendDescription(): String =
            loadedBackendDescription.ifBlank { activeBackendDescription }

        fun isBackendProbed(): Boolean = _backendProbed.value

        /** Suspends until native backend probing completes so downloads never capture the wrong repo. */
        suspend fun awaitBackendProbed() {
            if (!_backendProbed.value) {
                _backendProbed.first { it }
            }
            backendInitError?.let { throw IllegalStateException("Backend initialization failed: ${it.message}", it) }
        }

        internal fun setActiveBackendForTests(
            backend: RuntimeBackend,
            description: String = "",
            lowVmem: Boolean = false,
        ) {
            backendInitError = null
            _activeBackend.value = backend
            activeBackendDescription = description
            activeLowVmem = lowVmem && backend.isHexagonNpu
            _backendProbed.value = true
        }

        // Per-turn token budget. iOS demo (MTMDParams.swift) uses 100 because
        // ANE makes generation fast enough that the cap is rarely hit; on
        // Android with CPU-only inference users complained about replies
        // getting truncated mid-sentence, so we raise it to a safer ceiling.
        // 512 tokens is roughly 250-350 Chinese characters per turn, which
        // covers the vast majority of single-turn answers; the n_ctx=4096
        // buffer plus shift_context() in llama_jni.cpp still keeps multi-turn
        // chats stable.
        const val DEFAULT_PREDICT_LENGTH = 1024
        const val AUTO_PREDICT_LENGTH = -1

        const val MODEL_SUBDIR = ModelStorage.MODEL_SUBDIR

        const val MIN_MEMORY_BUDGET_MB = ModelPrefsStore.MIN_MEMORY_BUDGET_MB
        const val DEFAULT_MEMORY_BUDGET_MB = ModelPrefsStore.DEFAULT_MEMORY_BUDGET_MB

        // Hard deadlines for the blocking native load path. Mapping the ~19 GB
        // bundle over slow UFS plus DSP setup is normally well under a minute;
        // these only trip when the backend hangs on a rejected layout.
        const val LOAD_TIMEOUT_SECONDS = 180L
        const val PREPARE_TIMEOUT_SECONDS = 120L

        const val MIN_CONTEXT_SIZE = ModelPrefsStore.MIN_CONTEXT_SIZE
        const val DEFAULT_CONTEXT_SIZE = ModelPrefsStore.DEFAULT_CONTEXT_SIZE
        const val MAX_CONTEXT_SIZE = ModelPrefsStore.MAX_CONTEXT_SIZE
        const val MAX_LONG_CONTEXT_SIZE = ModelPrefsStore.MAX_LONG_CONTEXT_SIZE
        const val MAX_ULTRA_LONG_CONTEXT_SIZE = ModelPrefsStore.MAX_ULTRA_LONG_CONTEXT_SIZE
        const val CONTEXT_SIZE_STEP = ModelPrefsStore.CONTEXT_SIZE_STEP

        const val DEFAULT_SAMPLING_TEMPERATURE = ModelPrefsStore.DEFAULT_SAMPLING_TEMPERATURE
        const val MIN_SAMPLING_TEMPERATURE = ModelPrefsStore.MIN_SAMPLING_TEMPERATURE
        const val MAX_SAMPLING_TEMPERATURE = ModelPrefsStore.MAX_SAMPLING_TEMPERATURE
        const val SAMPLING_TEMPERATURE_STEP = ModelPrefsStore.SAMPLING_TEMPERATURE_STEP

        /**
         * Reversible feature flag for Issue #292 Server-First Phase 1b: routes NPU MoE
         * in-app chat turns through the embedded loopback `127.0.0.1` OpenAI server via
         * [LocalServerChatClient], with automatic fallback to the legacy JNI path.
         */
        @Volatile
        var serverFirstChatEnabled: Boolean = true

        /**
         * Opt-in gate allowing Dense models (no `expertsDirectory`) to run on
         * the embedded `MoeRuntime` (`server_context` + silent loopback +
         * Local API `:8080` + deferred `mmproj`). Strictly `false` by default
         * until real-device soak completes (#292 PR-C); can also be toggled via
         * `debug.mobiinfer.dense_server_first=1`.
         */
        @Volatile
        var denseServerFirstEnabled: Boolean = false

        // Adaptive DMA transfer pacing modes (P1-I.1):
        //   0 = off (foreground active chat, zero overhead)
        //   1 = host vddrbw sysfs + AP DSP slack
        //   2 = pure DSP autonomous (zero sysfs)
        //   3 = hybrid (host vddrbw + DSP autonomous fallback)
        const val DMA_PACE_MODE_OFF = 0
        const val DMA_PACE_MODE_HOST = 1
        const val DMA_PACE_MODE_DSP_AUTO = 2
        const val DMA_PACE_MODE_HYBRID = 3

        // MoE memory pressure thresholds (MB / ms); overridable via
        // `adb shell setprop debug.mobiinfer.pressure_*` or
        // `LLAMA_MOE_CHUNK_SHRINK_LOW_MB` / `LLAMA_MOE_CHUNK_GROW_HIGH_MB`.
        const val PRESSURE_LOW_MB = 1000
        const val PRESSURE_HIGH_MB = 2200
        const val PRESSURE_CO_RESIDENT_LOW_MB = 750
        const val PRESSURE_CO_RESIDENT_HIGH_MB = 1350
        const val PRESSURE_STANDALONE_LOW_MB = 350
        const val PRESSURE_STANDALONE_HIGH_MB = 480
        const val PRESSURE_NEED_MB = 400
        const val PRESSURE_STANDALONE_NEED_MB = 70
        const val PRESSURE_POST_LOAD_CHECK_MB = 1600
        const val PRESSURE_COOLDOWN_MS = 500
        // Sentinel thresholds instructing nativePressureStep() to run Tier 1+2
        // background idle KV Flash offload ONLY (strictly zero MoE slot shrink).
        const val PRESSURE_BG_IDLE_KV_OFFLOAD_LOW_MB = -1
        const val PRESSURE_BG_IDLE_KV_OFFLOAD_HIGH_MB = -1

        const val MIN_IMAGE_GEN_SIDE = ModelPrefsStore.MIN_IMAGE_GEN_SIDE
        const val MAX_IMAGE_GEN_SIDE = ModelPrefsStore.MAX_IMAGE_GEN_SIDE
        const val IMAGE_GEN_SIDE_STEP = ModelPrefsStore.IMAGE_GEN_SIDE_STEP
        const val MIN_IMAGE_GEN_STEPS = ModelPrefsStore.MIN_IMAGE_GEN_STEPS
        const val MAX_IMAGE_GEN_STEPS = ModelPrefsStore.MAX_IMAGE_GEN_STEPS
        const val DEFAULT_IMAGE_GEN_SIDE = ModelPrefsStore.DEFAULT_IMAGE_GEN_SIDE
        const val DEFAULT_IMAGE_GEN_STEPS = ModelPrefsStore.DEFAULT_IMAGE_GEN_STEPS
        const val DEFAULT_IMAGE_GEN_CFG = ModelPrefsStore.DEFAULT_IMAGE_GEN_CFG
        const val RANDOM_IMAGE_SEED = ModelPrefsStore.RANDOM_IMAGE_SEED
        const val IMAGE_SEED_MAX = ModelPrefsStore.IMAGE_SEED_MAX

        const val MIN_IMAGE_SLICE = ModelPrefsStore.MIN_IMAGE_SLICE
        const val MAX_IMAGE_SLICE = ModelPrefsStore.MAX_IMAGE_SLICE
        const val DEFAULT_IMAGE_SLICE = ModelPrefsStore.DEFAULT_IMAGE_SLICE
        const val MIN_IMAGE_SCALE_FACTOR = ModelPrefsStore.MIN_IMAGE_SCALE_FACTOR
        const val MAX_IMAGE_SCALE_FACTOR = ModelPrefsStore.MAX_IMAGE_SCALE_FACTOR
        const val DEFAULT_IMAGE_SCALE_FACTOR = ModelPrefsStore.DEFAULT_IMAGE_SCALE_FACTOR

        const val MIN_LOCAL_API_PORT = ModelPrefsStore.MIN_LOCAL_API_PORT
        const val MAX_LOCAL_API_PORT = ModelPrefsStore.MAX_LOCAL_API_PORT
        const val DEFAULT_LOCAL_API_PORT = ModelPrefsStore.DEFAULT_LOCAL_API_PORT
        const val LOCAL_API_ERR_UNSUPPORTED = -1
        const val LOCAL_API_ERR_INVALID_PORT = -2
        const val LOCAL_API_ERR_INVALID_HOST = -3
        const val LOCAL_API_BIND_LOOPBACK = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        const val LOCAL_API_BIND_LAN = ModelPrefsStore.LOCAL_API_BIND_LAN

        fun randomImageSeed(): Long = java.util.Random().nextInt().toLong() and IMAGE_SEED_MAX

        /**
         * Milliseconds the last draw spent in each phase, used to predict the
         * remaining time of the next one. Zero means "never measured", and the
         * caller falls back to its own defaults.
         */
        data class ImageTiming(
            val encodeMs: Long,
            val perStepMs: Long,
            val decodeMs: Long,
            val steps: Int = 0,
            val width: Int = 0,
            val height: Int = 0,
            val cfg: Float = 0f,
            val promptChars: Int = 0,
            val modelId: String = ""
        )

        // Preferences delegating facade (backed by ModelPrefsStore).
        fun getMaxMemoryBudgetMb(context: Context): Int = ModelPrefsStore.getMaxMemoryBudgetMb(context)
        fun getMemoryBudgetMb(context: Context): Int = ModelPrefsStore.getMemoryBudgetMb(context)
        fun getEffectiveMemoryBudgetMb(context: Context): Int =
            ModelPrefsStore.getEffectiveMemoryBudgetMb(context, getSelectedModel(context))
        fun setMemoryBudgetMb(context: Context, value: Int) = ModelPrefsStore.setMemoryBudgetMb(context, value)

        fun getMaxContextSize(context: Context): Int =
            ModelPrefsStore.getMaxContextSize(context, getActiveBackend(), isLowVmemDevice())
        fun getContextSize(context: Context): Int =
            ModelPrefsStore.getContextSize(context, getActiveBackend(), isLowVmemDevice())
        fun setContextSize(context: Context, value: Int) =
            ModelPrefsStore.setContextSize(context, getActiveBackend(), value, isLowVmemDevice())

        fun isElasticResizeEnabled(context: Context): Boolean =
            ModelPrefsStore.isElasticResizeEnabled(context, getSelectedModel(context))
        fun setElasticResizeEnabled(context: Context, enabled: Boolean) = ModelPrefsStore.setElasticResizeEnabled(context, enabled)

        fun isForegroundDmaPacingEnabled(context: Context): Boolean = ModelPrefsStore.isForegroundDmaPacingEnabled(context)
        fun setForegroundDmaPacingEnabled(context: Context, enabled: Boolean) = ModelPrefsStore.setForegroundDmaPacingEnabled(context, enabled)

        fun isKvSnapshotEnabled(context: Context): Boolean = ModelPrefsStore.isKvSnapshotEnabled(context)
        fun setKvSnapshotEnabled(context: Context, enabled: Boolean) = ModelPrefsStore.setKvSnapshotEnabled(context, enabled)
        fun kvSnapshotDir(context: Context): File = File(context.filesDir, "kv_snapshots").apply { mkdirs() }

        fun consumeRuntimeReloadPending(context: Context): Boolean = ModelPrefsStore.consumeRuntimeReloadPending(context)

        fun getImageGenWidth(context: Context): Int = ModelPrefsStore.getImageGenWidth(context)
        fun setImageGenWidth(context: Context, width: Int) = ModelPrefsStore.setImageGenWidth(context, width)
        fun getImageGenHeight(context: Context): Int = ModelPrefsStore.getImageGenHeight(context)
        fun setImageGenHeight(context: Context, height: Int) = ModelPrefsStore.setImageGenHeight(context, height)
        fun getImageGenSteps(context: Context): Int = ModelPrefsStore.getImageGenSteps(context, getSelectedModel(context))
        fun getImageGenSteps(context: Context, model: ModelInfo): Int = ModelPrefsStore.getImageGenSteps(context, model)
        fun setImageGenSteps(context: Context, steps: Int) = ModelPrefsStore.setImageGenSteps(context, getSelectedModel(context), steps)
        fun setImageGenSteps(context: Context, model: ModelInfo, steps: Int) = ModelPrefsStore.setImageGenSteps(context, model, steps)
        fun resetImageGenSteps(context: Context) = ModelPrefsStore.resetImageGenSteps(context, getSelectedModel(context))
        fun getImageGenCfg(context: Context): Float = ModelPrefsStore.getImageGenCfg(context, getSelectedModel(context))
        fun getImageGenCfg(context: Context, model: ModelInfo): Float = ModelPrefsStore.getImageGenCfg(context, model)
        fun setImageGenCfg(context: Context, cfg: Float) = ModelPrefsStore.setImageGenCfg(context, getSelectedModel(context), cfg)
        fun setImageGenCfg(context: Context, model: ModelInfo, cfg: Float) = ModelPrefsStore.setImageGenCfg(context, model, cfg)
        fun getLastImageSeed(context: Context): Long = ModelPrefsStore.getLastImageSeed(context)
        fun setLastImageSeed(context: Context, seed: Long) = ModelPrefsStore.setLastImageSeed(context, seed)
        fun getImageTiming(context: Context): ImageTiming = ModelPrefsStore.getImageTiming(context)
        fun setImageTiming(context: Context, timing: ImageTiming) = ModelPrefsStore.setImageTiming(context, timing)
        fun getImageGenSeed(context: Context): Long = ModelPrefsStore.getImageGenSeed(context)
        fun setImageGenSeed(context: Context, seed: Long) = ModelPrefsStore.setImageGenSeed(context, seed)
        fun isImageToolEnabled(context: Context): Boolean = ModelPrefsStore.isImageToolEnabled(context, getActiveBackend())
        fun setImageToolEnabled(context: Context, enabled: Boolean) = ModelPrefsStore.setImageToolEnabled(context, enabled)
        fun getImageNegativePrompt(context: Context): String = ModelPrefsStore.getImageNegativePrompt(context)
        fun setImageNegativePrompt(context: Context, prompt: String) = ModelPrefsStore.setImageNegativePrompt(context, prompt)
        fun imageOutputDir(context: Context): File = ModelPrefsStore.imageOutputDir(context)

        // Single-thread dispatcher shared across LlamaEngine lifetimes so an
        // async destroy() teardown finishes native unload()/shutdown() strictly
        // before any newly created instance initializes the global C++ runtime.
        @OptIn(ExperimentalCoroutinesApi::class)
        private val nativeDispatcher = Dispatchers.IO.limitedParallelism(1)

        fun getInstance(context: Context): LlamaEngine =
            instance ?: synchronized(this) {
                instance?.let { return@synchronized it }
                val appContext = context.applicationContext
                val nativeLibDir = appContext.applicationInfo.nativeLibraryDir
                require(nativeLibDir.isNotBlank()) { "Expected a valid native library path!" }
                LlamaEngine(appContext, nativeLibDir).also { instance = it }
            }

        /** Returns the live [LlamaEngine] singleton if already initialized, without triggering cold init. */
        fun getInstanceOrNull(): LlamaEngine? = synchronized(this) { instance }

        /**
         * Resolves the currently loaded model (including retired weights) if one is
         * active in native memory, falling back to the user's selected model.
         */
        fun resolveLoadedOrSelectedModel(context: Context): ModelInfo {
            val id = loadedModelId
            if (!id.isNullOrBlank()) {
                val resolved = ModelInfo.findModelFor(id, getActiveBackend(), includeRetired = true)
                    ?: ModelInfo.ALL_KNOWN_MODELS.firstOrNull { it.id == id }
                if (resolved != null) return resolved
            }
            return getSelectedModel(context)
        }

        fun getSelectedModel(context: Context): ModelInfo = ModelPrefsStore.getSelectedModel(context, getActiveBackend())
        fun setSelectedModel(context: Context, modelId: String) = ModelPrefsStore.setSelectedModel(context, modelId)
        fun applyDefaultModelIfNeeded(context: Context) = ModelPrefsStore.applyDefaultModelIfNeeded(
            context,
            backendProbed = _backendProbed.value,
            activeBackend = getActiveBackend(),
            modelsExistCheck = { model -> modelsExist(context, model) }
        )
        fun markModelSwitched(context: Context) = ModelPrefsStore.markModelSwitched(context)
        fun consumeModelSwitched(context: Context): Boolean = ModelPrefsStore.consumeModelSwitched(context)
        fun getImageMaxSliceNums(context: Context): Int = ModelPrefsStore.getImageMaxSliceNums(context)
        fun setImageMaxSliceNumsPref(context: Context, n: Int) = ModelPrefsStore.setImageMaxSliceNumsPref(context, n)
        fun getImageScaleFactor(context: Context): Float = ModelPrefsStore.getImageScaleFactor(context, getActiveBackend())
        fun setImageScaleFactorPref(context: Context, factor: Float) = ModelPrefsStore.setImageScaleFactorPref(context, factor)
        fun getVisionResolutionPreset(context: Context): VisionResolutionPreset =
            ModelPrefsStore.getVisionResolutionPreset(context)

        /**
         * Persists the user's Vision Resolution preset (`256 / 512 / 1024`) and pushes
         * updated token limits live to the active native runtime without reloading.
         */
        fun setVisionResolutionPreset(
            context: Context,
            preset: VisionResolutionPreset,
        ): VisionResolutionPreset {
            val saved = ModelPrefsStore.setVisionResolutionPreset(context, preset)
            getInstanceOrNull()?.applyVisionResolutionLive(saved)
            return saved
        }
        fun getEnableThinking(context: Context): Boolean = ModelPrefsStore.getEnableThinking(context)
        fun setEnableThinkingPref(context: Context, enable: Boolean) = ModelPrefsStore.setEnableThinkingPref(context, enable)
        fun getSamplingTemperature(context: Context): Float = ModelPrefsStore.getSamplingTemperature(context)

        /**
         * Persists the user's sampling temperature (`0.0..1.5`, step `0.1`) and pushes
         * it live to the native runtime without triggering any model reload.
         */
        fun setSamplingTemperature(context: Context, temp: Float): Float {
            val sanitized = ModelPrefsStore.setSamplingTemperature(context, temp)
            getInstanceOrNull()?.applySamplingTemperatureLive(sanitized)
            return sanitized
        }

        fun isResidualAdapterEnabled(context: Context): Boolean =
            ModelPrefsStore.isResidualAdapterEnabled(context)

        fun isResidualAdapterEnabled(context: Context, modelId: String?): Boolean =
            ModelPrefsStore.isResidualAdapterEnabled(context, modelId)

        fun setResidualAdapterEnabledPref(context: Context, enabled: Boolean) =
            ModelPrefsStore.setResidualAdapterEnabled(context, enabled)

        fun setResidualAdapterEnabledPref(context: Context, modelId: String?, enabled: Boolean) =
            ModelPrefsStore.setResidualAdapterEnabled(context, modelId, enabled)

        fun isResidualAdapterApplicable(model: ModelInfo?, backend: RuntimeBackend? = null): Boolean =
            ResidualAdapterManager.isApplicableModel(model, backend)
        fun isValidLocalApiPort(port: Int): Boolean = ModelPrefsStore.isValidLocalApiPort(port)
        fun parseValidLocalApiPort(raw: String): Int? = ModelPrefsStore.parseValidLocalApiPort(raw)
        fun getLocalApiPort(context: Context): Int = ModelPrefsStore.getLocalApiPort(context)
        fun setLocalApiPort(context: Context, port: Int): Boolean = ModelPrefsStore.setLocalApiPort(context, port)
        fun isLocalApiLanEnabled(context: Context): Boolean = ModelPrefsStore.isLocalApiLanEnabled(context)
        fun setLocalApiLanEnabled(context: Context, enabled: Boolean) = ModelPrefsStore.setLocalApiLanEnabled(context, enabled)
        fun localApiBindHost(lanEnabled: Boolean): String = ModelPrefsStore.localApiBindHost(lanEnabled)

        // Storage & integrity delegating facade (backed by ModelStorage).
        fun modelDir(context: Context): String = ModelStorage.modelDir(context)
        fun modelDirFor(context: Context, model: ModelInfo): String = ModelStorage.modelDirFor(context, model)
        fun modelPath(context: Context): String = ModelStorage.modelPath(context, getSelectedModel(context))
        fun modelPath(context: Context, model: ModelInfo): String = ModelStorage.modelPath(context, model)
        fun mmprojPath(context: Context): String? = ModelStorage.mmprojPath(context, getSelectedModel(context))
        fun resolveEffectiveMmprojPath(context: Context, model: ModelInfo = getSelectedModel(context)): String? =
            ModelStorage.resolveEffectiveMmprojPath(context, model)
        fun hasVisionSupport(context: Context, model: ModelInfo = getSelectedModel(context)): Boolean =
            ModelStorage.hasVisionSupport(context, model)
        fun acousticPath(context: Context): String? = ModelStorage.acousticPath(context, getSelectedModel(context))
        fun imageTextEncoderPath(context: Context): String? = ModelStorage.imageTextEncoderPath(context, getSelectedModel(context))
        fun imageVaePath(context: Context): String? = ModelStorage.imageVaePath(context, getSelectedModel(context))
        fun imageTokenizerPath(context: Context): String? = ModelStorage.imageTokenizerPath(context, getSelectedModel(context))
        fun imageTextEncoderPath(context: Context, model: ModelInfo): String? = ModelStorage.imageTextEncoderPath(context, model)
        fun imageVaePath(context: Context, model: ModelInfo): String? = ModelStorage.imageVaePath(context, model)
        fun imageTokenizerPath(context: Context, model: ModelInfo): String? = ModelStorage.imageTokenizerPath(context, model)
        fun extraFilePath(context: Context, name: String): File = ModelStorage.extraFilePath(context, name)
        fun hasExtraFile(context: Context, name: String): Boolean = ModelStorage.hasExtraFile(context, name)
        fun hasExtraFile(context: Context, model: ModelInfo, name: String): Boolean = ModelStorage.hasExtraFile(context, model, name)
        fun sharedExtraBytes(context: Context, model: ModelInfo): Long = ModelStorage.sharedExtraBytes(context, model)
        fun downloadBytes(context: Context, model: ModelInfo): Long = ModelStorage.downloadBytes(context, model)
        fun ownNeededBytes(context: Context, model: ModelInfo): Long = ModelStorage.ownNeededBytes(model)
        fun releaseExtraFiles(context: Context, model: ModelInfo): Boolean = ModelStorage.releaseExtraFiles(context, model)
        fun modelsExist(context: Context): Boolean = ModelStorage.modelsExist(context, getSelectedModel(context))
        fun modelsExist(context: Context, model: ModelInfo): Boolean = ModelStorage.modelsExist(context, model)
        fun ownDownloadedBytes(context: Context, model: ModelInfo): Long = ModelStorage.ownDownloadedBytes(context, model)
        fun partialDownloadProgress(context: Context, model: ModelInfo): DownloadProgress? = ModelStorage.partialDownloadProgress(context, model)
        fun pausedDownloadProgress(context: Context, bytes: Long, totalBytes: Long): DownloadProgress = ModelStorage.pausedDownloadProgress(context, bytes, totalBytes)
        fun hasExpertsManifestUpdate(context: Context, model: ModelInfo): Boolean = ModelStorage.hasExpertsManifestUpdate(context, model)
        fun hasDraftUpdate(context: Context, model: ModelInfo): Boolean = ModelStorage.hasDraftUpdate(context, model)
        fun hasMmprojUpdate(context: Context, model: ModelInfo): Boolean = ModelStorage.hasMmprojUpdate(context, model)
        fun hasBundleUpdate(context: Context, model: ModelInfo): Boolean = ModelStorage.hasBundleUpdate(context, model)
        fun migrateLegacyLayoutIfNeeded(context: Context) = ModelStorage.migrateLegacyLayoutIfNeeded(context)
        fun inferMinicpmvVersion(model: ModelInfo): Int = ModelStorage.inferMinicpmvVersion(model)

        /**
         * One tick of download progress. [fraction] is the *overall* share of
         * [ModelInfo.totalBytes] fetched so far (across every file), so the
         * UI can drive a single determinate bar instead of a per-file one.
         */
        data class DownloadProgress(
            val message: String,
            val downloadedBytes: Long,
            val totalBytes: Long,
        ) {
            val fraction: Float
                get() = if (totalBytes > 0L) {
                    (downloadedBytes.toDouble() / totalBytes.toDouble()).toFloat().coerceIn(0f, 1f)
                } else 0f
        }

        /** Clears the pause marker of [modelId]; call on an explicit user start. */
        fun resumeRequested(modelId: String) = ModelDownloader.resumeRequested(modelId)

        /**
         * Records that [modelId] was paused/cancelled by the user. The
         * download loop notices the marker between files (and during the body
         * copy) and stops instead of resuming on its own.
         */
        fun flagDownloadStop(modelId: String) = ModelDownloader.flagDownloadStop(modelId)

        suspend fun downloadModels(
            context: Context,
            onProgress: (DownloadProgress) -> Unit
        ) = ModelDownloader.downloadModels(context, getSelectedModel(context), onProgress)

        suspend fun downloadModels(
            context: Context,
            modelId: String,
            onProgress: (DownloadProgress) -> Unit
        ) {
            awaitBackendProbed()
            val backend = getActiveBackend()
            val model = ModelInfo.findModelFor(modelId, backend)
                ?: throw IllegalStateException("Model '$modelId' is not supported on backend $backend")
            ModelDownloader.downloadModels(context, model, onProgress)
        }

        suspend fun downloadModels(
            context: Context,
            model: ModelInfo,
            onProgress: (DownloadProgress) -> Unit
        ) = ModelDownloader.downloadModels(context, model, onProgress)
    }

    @Volatile
    private var _mmprojLoaded = false

    @Volatile
    private var _nativeCallTimedOut = false

    private val llamaDispatcher = nativeDispatcher
    private val llamaScope = CoroutineScope(llamaDispatcher + SupervisorJob())
    private val visionPrewarmCoordinator: LlamaVisionPrewarmCoordinator by lazy {
        LlamaVisionPrewarmCoordinator(
            context = context,
            isDestroyed = { destroyed.get() },
            isNativeLoaded = { nativeLoaded },
            isNativeCallTimedOut = { _nativeCallTimedOut },
            isHexagonNpuMoe = { loadedModelIsMoe && getLoadedBackend()?.isHexagonNpu == true },
            isLoadedModelMoe = { loadedModelIsMoe },
            isLocalApiUserExposed = { localApiCoordinator.isUserExposed },
            hasDeferredVisionOnServer = { deferredVisionRegisteredOnServer },
            isVisionLoadedOnServer = { visionLoadedOnServer },
            markVisionLoadedOnServer = { visionLoadedOnServer = true },
            isEngineReady = { _state.value is LlamaState.ModelReady },
            loadedModelId = { loadedModelId },
            loopbackPort = { localApiCoordinator.internalLoopbackPort },
            loopbackToken = { localApiCoordinator.internalLoopbackToken },
            withLlmLease = { isTargetMoe, exposingExternalApi, block ->
                withDualStackLlmLease(
                    isTargetMoe = isTargetMoe,
                    exposingExternalApi = exposingExternalApi,
                    allowImageEviction = false,
                    block = block,
                )
            },
            syncVisionTokenLimits = ::syncVisionTokenLimitsIfNeeded,
        )
    }
    @Volatile
    private var appliedImageMinTokens: Int = Int.MIN_VALUE
    @Volatile
    private var appliedImageMaxTokens: Int = Int.MIN_VALUE
    private val destroyed = AtomicBoolean(false)

    @Volatile
    private var loadedElasticResize = false
    @Volatile
    private var loadedMemoryBudgetMb = 0
    @Volatile
    private var loadedKvPaged = false
    @Volatile
    private var loadedDraftFamily: String? = null
    @Volatile
    private var loadedContextSize = 0
    @Volatile
    private var loadedRequestedContextSize = 0

    private val pressureController: MemoryPressureController by lazy {
        MemoryPressureController(
            ownerDispatcher = llamaDispatcher,
            ownerScope = llamaScope,
            isNativeLoaded = { nativeLoaded },
            isModelReadyState = { _state.value is LlamaState.ModelReady },
            isElasticResizeEnabled = { loadedElasticResize },
            isKvPagedActive = { loadedKvPaged },
            loadedContextSize = { loadedContextSize },
            nativePressureStep = { lowMb, highMb, needMb, cooldownMs, requestedAtMs ->
                nativePressureStep(lowMb, highMb, needMb, cooldownMs, requestedAtMs).also { raw ->
                    lifecycleTracker.observePressureStep(
                        lowMb = lowMb,
                        highMb = highMb,
                        raw = raw,
                        bgIdleLowSentinel = PRESSURE_BG_IDLE_KV_OFFLOAD_LOW_MB,
                        bgIdleHighSentinel = PRESSURE_BG_IDLE_KV_OFFLOAD_HIGH_MB,
                    )
                }
            },
            nativePressureNotify = ::nativePressureNotify,
            nativeSetElasticCoResident = ::nativeSetElasticCoResident,
            nativePressureHandledAtMs = ::nativePressureHandledAtMs,
            nativePressureCancel = ::nativePressureCancel,
            nativeMoeStats = ::nativeMoeStats,
            pressureOwner = this,
        )
    }

    private val adpfHint: AdpfPerformanceHint = AdpfPerformanceHint.create(context)

    private fun <T> withNativeTimeout(
        what: String,
        timeoutSeconds: Long,
        block: () -> T,
    ): T = LlamaEngineRuntimeHelpers.withNativeTimeout(
        what = what,
        timeoutSeconds = timeoutSeconds,
        onTimedOut = { _nativeCallTimedOut = true },
        block = block,
    )

    private val _state = MutableStateFlow<LlamaState>(LlamaState.Uninitialized)
    val state: StateFlow<LlamaState> = _state.asStateFlow()

    private val _prefillProgress = MutableStateFlow<PrefillProgress?>(null)
    val prefillProgress: StateFlow<PrefillProgress?> = _prefillProgress.asStateFlow()

    /** Invoked from native JNI on the inference thread between prompt batches. */
    @Keep
    @Suppress("unused")
    private fun onPrefillProgressFromNative(
        processed: Int,
        total: Int,
        cached: Int,
        elapsedMs: Long
    ) {
        adpfHint.onInferenceProgress()
        _prefillProgress.value = if (total > 0) {
            PrefillProgress(
                processed = processed,
                total = total,
                cached = cached,
                elapsedMs = elapsedMs
            )
        } else {
            null
        }
    }

    /**
     * True when the model is loaded, readable without a round trip through the
     * StateFlow. loadModel() sets ModelReady on the llama dispatcher while its
     * caller is still on that dispatcher, so anything that checked
     * `state.value` right after loading raced the main-thread collector and
     * failed - it is why replaying the history after a reload silently did
     * nothing and the model lost the conversation (and the tool instructions).
     */
    val isReady: Boolean get() = _state.value is LlamaState.ModelReady

    @Volatile
    private var _cancelGeneration = false

    @Volatile
    private var _readyForSystemPrompt = false

    @Volatile
    private var settingsChatSetupPending = false

    data class LocalApiRunningInfo(
        val port: Int = 0,
        val bindHost: String = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK,
        val lanEnabled: Boolean = false,
        val displayUrl: String = "",
        val exposed: Boolean = true,
        val externalBusy: Boolean = false,
    ) {
        val isRunning: Boolean
            get() = port > 0 && exposed

        val shouldShowCapsule: Boolean
            get() = port > 0 && (exposed || externalBusy)
    }

    private val localApiCoordinator: LlamaLocalApiCoordinator by lazy {
        LlamaLocalApiCoordinator(
            isNativeLoaded = { nativeLoaded },
            isNativeCallTimedOut = { _nativeCallTimedOut },
            isEngineReady = { isReady },
            currentState = { _state.value },
            loadedModelId = { loadedModelId },
            selectedModelId = { getSelectedModel(context).id },
            resolveActiveModel = { resolveLoadedOrSelectedModel(context) },
            loadedModelIsMoe = { loadedModelIsMoe },
            isLoadedHexagonNpu = { getLoadedBackend()?.isHexagonNpu == true },
            isDenseUsingEmbeddedServer = { loadedDenseUsingEmbeddedServer },
            preferredLocalApiPort = { getLocalApiPort(context) },
            onExposureTransition = { applyChange ->
                synchronized(dmaPaceLock) {
                    if (applyChange() && nativeLoaded && !_nativeCallTimedOut) {
                        applyDmaPaceModeLocked()
                    }
                }
            },
            rebindLocalApiNative = ::rebindLocalApiNative,
            localApiPortNative = ::localApiPortNative,
            localApiBindHostNative = ::localApiBindHostNative,
            localApiInternalTokenNative = ::localApiInternalTokenNative,
            stopLocalApiNative = ::stopLocalApiNative,
            getLocalApiTelemetryJsonNative = ::getLocalApiTelemetryJsonNative,
            resetLocalApiTelemetryNative = ::resetLocalApiTelemetryNative,
            isForegroundServiceActive = { LocalApiForegroundService.isForegroundActive },
            startForegroundService = { transition ->
                LocalApiForegroundService.start(
                    context = context,
                    port = transition.port,
                    endpoint = transition.endpoint,
                    modelId = transition.modelId,
                    modelName = transition.modelName,
                    lanEnabled = transition.lanEnabled,
                )
            },
            stopForegroundService = { LocalApiForegroundService.stop(context) },
        )
    }

    val localApiPortFlow: StateFlow<Int>
        get() = localApiCoordinator.localApiPortFlow

    val localApiBindHostFlow: StateFlow<String>
        get() = localApiCoordinator.localApiBindHostFlow

    val localApiRunningInfoFlow: StateFlow<LocalApiRunningInfo>
        get() = localApiCoordinator.localApiRunningInfoFlow

    // Server-First Phase 1b state (owned by llamaDispatcher; volatiles read for fast checks).
    private val serverFirstBridge = ServerFirstChatBridge()
    private val thinkingModeState = ServerFirstChatBridge.ThinkingModeState()
    private val nativeHistorySyncState = ServerFirstChatBridge.NativeHistorySyncState()
    private val activeServerStreamJob = AtomicReference<Job?>(null)
    private val pendingNativeImages = mutableListOf<ByteArray>()
    @Volatile
    private var skippedNativePendingImages: Boolean = false
    @Volatile
    private var loadedModelIsMoe: Boolean = false
    @Volatile
    private var loadedDenseUsingEmbeddedServer: Boolean = false
    @Volatile
    private var visionLoadedOnServer: Boolean = false
    @Volatile
    private var deferredVisionRegisteredOnServer: Boolean = false
    @Volatile
    private var hasBenchmarkRuntimeOverride: Boolean = false
    @Volatile
    private var pendingNativeVideoPrefill: Boolean = false
    @Volatile
    private var lastServerTurnMetrics: ServerFirstChatBridge.TurnPerformanceMetrics? = null

    private val lifecycleTracker = SessionLifecycleTracker()
    private val requestDiagnosticsStore = LlamaRequestDiagnosticsStore()

    fun lastRequestDiagnostics(): RequestDiagnostics? = requestDiagnosticsStore.lastDiagnostics()

    fun recentRequestDiagnosticsSnapshot(): List<String> = requestDiagnosticsStore.recentSnapshot()

    private fun readNativeDiagnosticsSafe(): ServerRequestDiagnostics? {
        if (!nativeLoaded || _nativeCallTimedOut) return null
        val raw = try {
            nativeReadLastRequestDiagnostics()
        } catch (e: CancellationException) {
            throw e
        } catch (_: Throwable) {
            return null
        }
        return RequestDiagnosticsFormatter.parseNativeDiagnosticsJson(raw)
    }

    fun hasActiveLocalApiKey(): Boolean = localApiCoordinator.hasActiveLocalApiKey()

    fun activeLocalApiKey(): String = localApiCoordinator.activeLocalApiKey()

    @Volatile
    var appliedSystemPrompt: String? = null
        private set

    private val dmaPaceLock = Any()
    @Volatile
    private var nativeLoaded = false
    private var pendingDmaPaceMode = DMA_PACE_MODE_OFF

    fun setDmaPaceMode(mode: Int) {
        val clamped = mode.coerceIn(DMA_PACE_MODE_OFF, DMA_PACE_MODE_HYBRID)
        synchronized(dmaPaceLock) {
            pendingDmaPaceMode = clamped
            if (nativeLoaded) applyDmaPaceModeLocked()
        }
    }

    private fun applyDmaPaceModeLocked() {
        val effective = LocalApiLifecyclePolicy.resolveDmaPaceMode(
            pendingDmaPaceMode, localApiCoordinator.isUserExposed, loadedModelIsMoe
        )
        try {
            setDmaPaceModeNative(effective)
        } catch (e: UnsatisfiedLinkError) {
            Log.w(TAG, "setDmaPaceModeNative unavailable", e)
        }
    }

    fun getDmaPaceMode(): Int {
        synchronized(dmaPaceLock) {
            if (!nativeLoaded) return pendingDmaPaceMode
            return try {
                getDmaPaceModeNative()
            } catch (e: UnsatisfiedLinkError) {
                pendingDmaPaceMode
            }
        }
    }

    private external fun init(nativeLibDir: String, allowHtp: Boolean, probePath: String)
    private external fun nativeGetActiveBackend(): String
    private external fun nativeGetBackendDescription(): String
    private external fun nativeIsLowVmem(): Boolean
    private external fun setDmaPaceModeNative(mode: Int)
    private external fun getDmaPaceModeNative(): Int
    private external fun load(modelPath: String, expertsPath: String?, memoryBudgetMb: Int, contextSize: Int): Int
    private external fun setImageTokenLimitsNative(minTokens: Int, maxTokens: Int)
    private external fun setElasticResizeEnabledNative(enabled: Boolean)
    // image_max_slice_nums: 1..9 (or -1 for model default).  See JNI for
    // the semantics; the upper layer should pass MIN_IMAGE_SLICE..MAX_IMAGE_SLICE.
    private external fun loadMmproj(mmprojPath: String, imageMaxSliceNums: Int): Int
    // Native counterpart of [setImageMaxSliceNums].  Renamed in JNI as
    // setImageMaxSliceNumsNative to avoid the name collision with the
    // public suspend wrapper above.
    private external fun setImageMaxSliceNumsNative(n: Int)
    // Pushes the MiniCPM-V family version (5 / 46 / 100045 / ...) down to
    // native so prepare()'s n_ctx selection and the assistant-turn prefix
    // logic see the right value.  Required since upstream master mtmd
    // dropped mtmd_get_minicpmv_version().  See LlamaEngine.loadModel.
    private external fun setMinicpmvVersionNative(version: Int)
    // MiniCPM5 / V-4.6 thinking toggle. Default off.
    private external fun setEnableThinkingNative(enable: Boolean)
    private external fun setSamplingTemperatureNative(temp: Float)
    private external fun setResidualProjectionNative(path: String, scale: Float): Int
    // 0 if no mmproj is loaded.  46 / 460 / 461 = MiniCPM-V-4.6 family.
    // Used by [isVideoUnderstandingSupported] to gate the video path.
    private external fun getMinicpmvVersionNative(): Int
    private external fun prepare(): Int
    private external fun lastErrorNative(): String
    private external fun systemInfo(): String
    // The active chat template (Jinja or built-in), or null when the model
    // ships none. Used to expose the generate_image tool in a shape the
    // model's own template understands (tools schema vs. system text).
    private external fun chatTemplateNative(): String?
    // OpenAI-compatible tool schema array for the next system prompt; pass
    // "[]" (or null) to clear. Only tool-aware templates render it.
    private external fun setToolSchemasNative(toolSchemasJson: String?)
    // Appends a finished text-to-image turn (assistant tool call + tool
    // result) to the template history used by tool-aware prompts.
    private external fun recordImageToolTurnNative(prompt: String, fileName: String)
    // Process the system prompt without dropping an existing short-term
    // state. Unlike the single-shot variant used at load time, this can be
    // called mid-conversation so a new system prompt never wipes history.
    private external fun processSystemPromptKeepStateNative(systemPrompt: String): Int
    private external fun processSystemPrompt(systemPrompt: String): Int
    private external fun processUserPrompt(userPrompt: String, predictLength: Int): Int
    private external fun generateNextToken(): String?
    private external fun prefillImage(imageData: ByteArray, imageSize: Int): Int
    private external fun prefillImageRgb(rgbData: ByteArray, width: Int, height: Int): Int
    private external fun restoreHistory(
        roles: Array<String>,
        texts: Array<String>,
        imageCounts: IntArray,
        images: Array<ByteArray>
    ): Int
    private external fun resetPerformanceStatsNative()
    private external fun startLocalApiNative(port: Int, key: String): Int
    private external fun startLocalApiWithHostNative(host: String, port: Int, key: String): Int
    private external fun rebindLocalApiNative(host: String, port: Int, key: String): Int
    private external fun localApiPortNative(): Int
    private external fun localApiBindHostNative(): String
    private external fun localApiInternalTokenNative(): String
    private external fun stopLocalApiNative()
    private external fun getLocalApiTelemetryJsonNative(): String
    private external fun resetLocalApiTelemetryNative()
    private external fun readPerformanceStatsNative(): DoubleArray
    private external fun nativeReadLastRequestDiagnostics(): String
    private external fun wasContextTruncatedNative(): Boolean
    private external fun fullReset()
    private external fun nativeCancelGeneration()
    private external fun unload()
    private external fun shutdown()
    private external fun nativePressureStep(
        lowMb: Int,
        highMb: Int,
        needMb: Int,
        cooldownMs: Int,
        requestedAtMs: Long
    ): LongArray
    private external fun nativePressureNotify(requestedAtMs: Long)
    private external fun nativeSetElasticCoResident(coResident: Boolean)
    private external fun nativePressureHandledAtMs(): Long
    private external fun nativePressureCancel()
    private external fun nativeMoeStats(): String
    private external fun nativeSetCacheDir(cacheDir: String)
    private external fun nativeConfigureKvSnapshots(snapshotDir: String, enabled: Boolean, maxBytes: Long)
    private external fun nativeGetKvSnapshotStats(): LongArray
    private external fun nativeClearKvSnapshots(): Boolean

    fun setKvSnapshotEnabledLive(enabled: Boolean) {
        RuntimeLogBuffer.log("kv-snapshot", "Enabled=$enabled")
        if (!nativeLoaded) return
        try {
            nativeConfigureKvSnapshots(
                kvSnapshotDir(context).absolutePath,
                enabled,
                ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES
            )
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            Log.w(TAG, "Failed to update live KV snapshot toggle", e)
        }
    }

    fun readKvSnapshotStats(): ModelPrefsStore.KvSnapshotStats {
        val raw = if (nativeLoaded) {
            runCatchingNonCancellation { nativeGetKvSnapshotStats() }.getOrNull()
        } else {
            null
        }
        return LlamaPerformanceStatsParser.parseKvSnapshotStats(raw)
    }

    fun clearKvSnapshots(): Boolean {
        if (nativeLoaded) {
            val cleared = runCatchingNonCancellation { nativeClearKvSnapshots() }.getOrDefault(false)
            if (cleared) {
                RuntimeLogBuffer.log("kv-snapshot", "Cleared snapshots (native)")
                return true
            }
        }
        val cleared = LlamaEngineRuntimeHelpers.clearKvSnapshotsFallback(context.filesDir, context.cacheDir)
        if (cleared) {
            RuntimeLogBuffer.log("kv-snapshot", "Cleared snapshots (fallback)")
        } else {
            Log.w(TAG, "Failed to clear KV snapshots (fallback)")
        }
        return cleared
    }

    private fun nativeErrorSuffix(): String {
        if (!nativeLoaded) return ""
        val detail = runCatchingNonCancellation { lastErrorNative() }.getOrNull()
        return LlamaEngineRuntimeHelpers.formatNativeErrorSuffix(detail)
    }

    private val probeLog by lazy { HtpProbeLog(context.noBackupFilesDir) }

    private fun formatBackendDescription(probedDesc: String, probeCrashedFallback: Boolean): String =
        LlamaPerformanceStatsParser.formatBackendDescription(
            probedDesc = probedDesc,
            probeCrashedFallback = probeCrashedFallback,
            fallbackNote = if (probeCrashedFallback) context.getString(R.string.htp_probe_crashed_fallback) else "",
        )

    init {
        llamaScope.launch {
            try {
                check(_state.value is LlamaState.Uninitialized) {
                    "Cannot load native library in ${_state.value.javaClass.simpleName}!"
                }
                _state.value = LlamaState.Initializing
                Log.i(TAG, "Loading native library...")
                Log.i(TAG, CpuFeatures.summary())
                CpuFeatures.preloadBestGgmlCpu()

                System.loadLibrary("mobiinfer")
                runCatchingNonCancellation { nativeSetFilesDir(context.filesDir.absolutePath) }
                    .onFailure { Log.w(TAG, "Failed to register native files dir", it) }
                runCatchingNonCancellation { nativeSetCacheDir(context.cacheDir.absolutePath) }
                    .onFailure { Log.w(TAG, "Failed to register native cache dir", it) }

                val initDecision = probeLog.resolveInitDecision(isMediaTekDevice())
                if (initDecision.crashedFallback) {
                    Log.w(
                        TAG,
                        "Previous HTP probe interrupted (${probeLog.pending.name} present); " +
                            "skipping HTP and falling back to GPU/CPU to break crash loop"
                    )
                    RuntimeLogBuffer.log(
                        "backend",
                        "Previous HTP probe interrupted; skipping HTP and falling back to GPU/CPU"
                    )
                    CriticalLog.log("llama", "htp probe crash guard active; falling back to GPU/CPU")
                }
                init(
                    nativeLibDir,
                    allowHtp = initDecision.allowHtp,
                    probePath = initDecision.probePath,
                )
                try {
                    nativeConfigureKvSnapshots(
                        kvSnapshotDir(context).absolutePath,
                        isKvSnapshotEnabled(context),
                        ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES
                    )
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Throwable) {
                    Log.w(TAG, "Failed to initialize KV snapshot store", e)
                }
                val probedBackend = runCatchingNonCancellation { RuntimeBackend.fromNativeCode(nativeGetActiveBackend()) }
                    .getOrDefault(RuntimeBackend.CPU)
                val probedDesc = runCatchingNonCancellation { nativeGetBackendDescription() }.getOrDefault("")
                val probedLowVmem = if (probedBackend.isHexagonNpu) {
                    try {
                        nativeIsLowVmem()
                    } catch (e: CancellationException) {
                        throw e
                    } catch (_: Throwable) {
                        false
                    }
                } else {
                    false
                }
                val fallbackActive = initDecision.crashedFallback && !probedBackend.isHexagonNpu
                val formattedDesc = formatBackendDescription(probedDesc, fallbackActive)
                backendInitError = null
                _htpProbeCrashedFallback.value = fallbackActive
                activeBackendDescription = formattedDesc
                activeLowVmem = probedLowVmem
                _htpLoadRejected.value = consumeHtpLoadRejection() && !probedBackend.isHexagonNpu
                _activeBackend.value = probedBackend
                _backendProbed.value = true
                applyDefaultModelIfNeeded(context)
                Log.i(TAG, "Probed runtime backend: $probedBackend ($formattedDesc, low_vmem=$probedLowVmem)")
                RuntimeLogBuffer.log("backend", "Probed $probedBackend ($formattedDesc, low_vmem=$probedLowVmem)")
                DebugLogBridge.dump("backend", "init: backend=$probedBackend desc=$formattedDesc low_vmem=$probedLowVmem")
                synchronized(dmaPaceLock) {
                    nativeLoaded = true
                    setDmaPaceModeNative(pendingDmaPaceMode)
                }
                _state.value = LlamaState.Initialized
                CriticalLog.log("llama", "native init ok (sdk=${android.os.Build.VERSION.SDK_INT})")
                Log.i(TAG, "Native library loaded! System info: \n${systemInfo()}")
            } catch (e: LinkageError) {
                Log.e(TAG, "Native library is incompatible with this device", e)
                RuntimeLogBuffer.log("backend", "Native init LinkageError: ${e.message}")
                CriticalLog.log("llama", "native init LinkageError: ${e.message}")
                val wrapped = AppErrorException(AppError.NativeLibraryIncompatible, e)
                backendInitError = wrapped
                activeLowVmem = false
                _activeBackend.value = RuntimeBackend.CPU
                _backendProbed.value = true
                _state.value = LlamaState.Error(wrapped)
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load native library", e)
                RuntimeLogBuffer.log("backend", "Native init failed: ${e.javaClass.simpleName}: ${e.message}")
                CriticalLog.log("llama", "native init failed: ${e.javaClass.simpleName}: ${e.message}")
                backendInitError = e
                activeLowVmem = false
                _activeBackend.value = RuntimeBackend.CPU
                _backendProbed.value = true
                _state.value = LlamaState.Error(e)
            }
        }
    }

    internal class HtpLoadException(stage: AppError.LoadStage, code: Int, message: String) :
        NativeLoadException(stage, code, message)

    private external fun consumeHtpLoadRejection(): Boolean

    private fun modelLoadFailure(stage: AppError.LoadStage, code: Int, message: String): RuntimeException {
        if (consumeHtpLoadRejection()) {
            _htpLoadRejected.value = true
            return HtpLoadException(stage, code, message)
        }
        return NativeLoadException(stage, code, message)
    }

    suspend fun loadModel(pathToModel: String, pathToMmproj: String? = null, fromApiSettings: Boolean = false) {
        val targetModelInfo = MainActivityLifecycleGuard.resolveModelForPath(
            pathToModel = pathToModel,
            selectedModel = getSelectedModel(context),
            candidates = ModelInfo.ALL_KNOWN_MODELS,
            modelPathFor = { modelPath(context, it) },
        )
        val isTargetMoe = targetModelInfo.expertsDirectory != null && getActiveBackend().isHexagonNpu
        withDualStackLlmLease(
            isTargetMoe = isTargetMoe,
            exposingExternalApi = fromApiSettings,
        ) {
            loadModelOnDispatcher(pathToModel, pathToMmproj, fromApiSettings)
        }
    }

    private suspend fun loadModelOnDispatcher(
        pathToModel: String,
        pathToMmproj: String? = null,
        fromApiSettings: Boolean = false,
    ) =
        withContext(llamaDispatcher) {
            if (destroyed.get()) {
                throw CancellationException("LlamaEngine has been destroyed")
            }
            check(!_nativeCallTimedOut) {
                "A previous native call timed out. Restart the app before loading a model."
            }
            if (_state.value is LlamaState.Error && nativeLoaded) {
                // Recover from a previous load or generation failure by tearing down
                // any leftover native context/runtime before starting a fresh load.
                Log.w(TAG, "Recovering from previous Error state before loading model")
                CriticalLog.log("llama", "recovering from Error state before loadModel")
                unloadModelInner()
            }
            if (!nativeLoaded) {
                (_state.value as? LlamaState.Error)?.exception?.let { throw it }
            }
            check(_state.value is LlamaState.Initialized) {
                "Cannot load model in ${_state.value.javaClass.simpleName}!"
            }
            val modelInfo = MainActivityLifecycleGuard.resolveModelForPath(
                pathToModel = pathToModel,
                selectedModel = getSelectedModel(context),
                candidates = ModelInfo.ALL_KNOWN_MODELS,
                modelPathFor = { modelPath(context, it) },
            )
            try {
                Log.i(TAG, "Checking access to model file... \n$pathToModel")
                File(pathToModel).let {
                    require(it.exists()) { "File not found: $pathToModel" }
                    require(it.isFile) { "Not a valid file: $pathToModel" }
                    require(it.canRead()) { "Cannot read file: $pathToModel" }
                }

                Log.i(TAG, "Loading model... \n$pathToModel")
                _readyForSystemPrompt = false
                settingsChatSetupPending = false
                appliedSystemPrompt = null
                _state.value = LlamaState.LoadingModel
                val missingExpert = ModelStorage.missingExpertFile(context, modelInfo)
                require(missingExpert == null) { "Missing or unreadable expert file: $missingExpert" }
                // Experts live under the per-model root (not necessarily next to
                // the GGUF, which may be in a `models/` subdirectory), and only
                // vision models require an mmproj; text-only MoE bundles (e.g.
                // Qwen3.5) must not be forced to have one.
                val expertsPath = modelInfo.expertsDirectory?.let {
                    File(modelDirFor(context, modelInfo), it).absolutePath
                } ?: if (denseServerFirstEnabled) "" else null
                if (modelInfo.mmprojFileName != null && !modelInfo.mmprojOptionalForInference) {
                    require(pathToMmproj != null && File(pathToMmproj).canRead()) {
                        "${modelInfo.displayName} vision weights are missing or unreadable"
                    }
                }
                // The caller may still be loading the previous selection.
                // Size the actual bundle resolved from pathToModel.
                val elasticEnabled = ModelPrefsStore.isElasticResizeEnabled(context, modelInfo)
                val effectiveBudgetMb = ModelPrefsStore.getEffectiveMemoryBudgetMb(context, modelInfo)
                val requestedContextSize = getContextSize(context)
                RuntimeLogBuffer.log(
                    "model",
                    "Loading ${modelInfo.id} (ctx=$requestedContextSize, budget=${effectiveBudgetMb}MB, elastic=$elasticEnabled)"
                )
                loadedElasticResize = elasticEnabled
                loadedMemoryBudgetMb = effectiveBudgetMb
                loadedRequestedContextSize = requestedContextSize
                loadedContextSize = requestedContextSize
                loadedKvPaged = PrefillProgress.usesPagedKvCache(requestedContextSize, isLowVmemDevice())
                val visionPreset = getVisionResolutionPreset(context)
                val (imageMinTok, imageMaxTok) = VisionResolutionPreset.resolveTokenLimits(
                    model = modelInfo,
                    preset = visionPreset,
                    lowVmem = isLowVmemDevice(),
                )
                setImageTokenLimitsNative(imageMinTok, imageMaxTok)
                appliedImageMinTokens = imageMinTok
                appliedImageMaxTokens = imageMaxTok
                setElasticResizeEnabledNative(elasticEnabled)
                thinkingModeState.resetTransient()
                setEnableThinkingNative(effectiveEnableThinking())
                setSamplingTemperatureNative(getSamplingTemperature(context))
                syncResidualProjectionForModelLocked(modelInfo)
                withNativeTimeout("load model", LOAD_TIMEOUT_SECONDS) {
                    load(pathToModel, expertsPath, effectiveBudgetMb, requestedContextSize)
                }.let {
                    if (it != 0) throw modelLoadFailure(AppError.LoadStage.MODEL, it, "Failed to load model (code: $it)${nativeErrorSuffix()}")
                }

                if (pathToMmproj != null) {
                    Log.i(TAG, "Checking access to mmproj file... \n$pathToMmproj")
                    File(pathToMmproj).let {
                        require(it.exists()) { "mmproj file not found: $pathToMmproj" }
                        require(it.isFile) { "Not a valid mmproj file: $pathToMmproj" }
                        require(it.canRead()) { "Cannot read mmproj file: $pathToMmproj" }
                    }

                    val sliceCap = getImageMaxSliceNums(context)
                    Log.i(TAG, "Loading mmproj (image_max_slice_nums=$sliceCap)... \n$pathToMmproj")
                    if (modelInfo.mmprojFileName == null) {
                        RuntimeLogBuffer.log(
                            "vision",
                            "Loading sideloaded mmproj: ${File(pathToMmproj).name} (image_tokens=${modelInfo.imageMinTokens}..${modelInfo.imageMaxTokens})"
                        )
                    }
                    withNativeTimeout("load mmproj", LOAD_TIMEOUT_SECONDS) {
                        loadMmproj(pathToMmproj, sliceCap)
                    }.let {
                        if (it != 0) {
                            if (modelInfo.mmprojFileName != null && !modelInfo.mmprojOptionalForInference) {
                                throw NativeLoadException(AppError.LoadStage.VISION, it, "Failed to load ${modelInfo.displayName} vision weights (code: $it)${nativeErrorSuffix()}")
                            }
                            Log.w(TAG, "Failed to load mmproj (code: $it)${nativeErrorSuffix()}, continuing without vision support")
                        } else {
                            _mmprojLoaded = true
                            // Upstream master mtmd dropped mtmd_get_minicpmv_version, so the
                            // native side can no longer auto-detect which MiniCPM-V family
                            // an mmproj belongs to.  Push the version down from Kotlin based
                            // on the selected ModelInfo id; native uses this to (a) flip
                            // n_ctx to V46_CONTEXT_SIZE on prepare() and (b) pick the right
                            // assistant-turn prefix.  Mirrors iOS opt-r1, which routes the
                            // same hint through the MBMtmd bridge / MTMDParams.
                            val mv = inferMinicpmvVersion(modelInfo)
                            setMinicpmvVersionNative(mv)
                            Log.i(TAG, "mmproj loaded successfully! minicpmv_version=$mv")
                        }
                    }
                }

                withNativeTimeout("prepare resources", PREPARE_TIMEOUT_SECONDS) { prepare() }.let {
                    if (it != 0) throw modelLoadFailure(AppError.LoadStage.PREPARE, it, "Failed to prepare resources (code: $it)${nativeErrorSuffix()}")
                }
                val statsJson = runCatchingNonCancellation { nativeMoeStats() }.getOrNull()
                val authoritativeContextSize = MemoryPressureController.parseContextSizeFromStats(
                    statsJson = statsJson,
                    fallback = requestedContextSize,
                )
                if (authoritativeContextSize != loadedContextSize) {
                    Log.i(
                        TAG,
                        "Authoritative native context_size=$authoritativeContextSize " +
                            "(requested=$requestedContextSize)"
                    )
                    RuntimeLogBuffer.log(
                        "model",
                        "Effective context_size=$authoritativeContextSize (requested=$requestedContextSize)"
                    )
                }
                loadedContextSize = authoritativeContextSize
                val authoritativeKvPaged = MemoryPressureController.parseKvPagedActiveFromStats(
                    statsJson = statsJson,
                    fallback = PrefillProgress.usesPagedKvCache(authoritativeContextSize, isLowVmemDevice()),
                )
                if (authoritativeKvPaged != loadedKvPaged) {
                    Log.i(
                        TAG,
                        "Authoritative native kv_paged_active=$authoritativeKvPaged " +
                            "(overriding ctx=$authoritativeContextSize heuristic=$loadedKvPaged)"
                    )
                }
                loadedKvPaged = authoritativeKvPaged
                loadedDraftFamily = MemoryPressureController.parseActiveDraftFamily(statsJson)
                val actualBackend = runCatchingNonCancellation { RuntimeBackend.fromNativeCode(nativeGetActiveBackend()) }
                    .getOrDefault(getActiveBackend())
                val rawActualDesc = runCatchingNonCancellation { nativeGetBackendDescription() }
                    .getOrDefault(getActiveBackendDescription())
                val actualDesc = formatBackendDescription(
                    rawActualDesc,
                    _htpProbeCrashedFallback.value && !actualBackend.isHexagonNpu,
                )
                loadedBackend = actualBackend
                loadedBackendDescription = actualDesc
                if (actualBackend.isHexagonNpu) {
                    _htpLoadRejected.value = false
                    _htpProbeCrashedFallback.value = false
                }
                Log.i(TAG, "Model loaded on $actualBackend ($actualDesc)!")
                RuntimeLogBuffer.log(
                    "model",
                    "Ready: ${modelInfo.id} on $actualBackend ($actualDesc), ctx=$loadedContextSize, kv_paged=$loadedKvPaged"
                )
                CriticalLog.log("llama", "model ready: ${modelInfo.id} ($actualBackend)")
                DebugLogBridge.dump(
                    "backend",
                    "loaded: model=${modelInfo.id} probed=${getActiveBackend()} actual=$actualBackend ($actualDesc) repo=${modelInfo.msRepo ?: modelInfo.hfRepo ?: "local"} path=$pathToModel"
                )
                loadedModelId = modelInfo.id
                loadedModelIsMoe = (modelInfo.expertsDirectory != null && actualBackend.isHexagonNpu)
                val nativeHasEmbeddedServer = runCatchingNonCancellation {
                    localApiInternalTokenNative().trim().isNotEmpty()
                }.getOrDefault(false)
                loadedDenseUsingEmbeddedServer = !loadedModelIsMoe && nativeHasEmbeddedServer
                val usesEmbeddedServer = loadedModelIsMoe || loadedDenseUsingEmbeddedServer
                visionLoadedOnServer = false
                deferredVisionRegisteredOnServer = usesEmbeddedServer &&
                    _mmprojLoaded &&
                    pathToMmproj != null &&
                    File(pathToMmproj).let { it.isFile && it.length() > 0L && it.canRead() }
                hasBenchmarkRuntimeOverride = LlamaPerformanceStatsParser.hasBenchmarkRuntimeJson(pathToModel)
                pendingNativeVideoPrefill = false
                serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = true)
                pendingNativeImages.clear()
                skippedNativePendingImages = false
                lastServerTurnMetrics = null
                nativeHistorySyncState.markClean()
                _readyForSystemPrompt = true
                settingsChatSetupPending = fromApiSettings
                _cancelGeneration = false
                setEnableThinkingNative(effectiveEnableThinking())
                setSamplingTemperatureNative(getSamplingTemperature(context))
                lifecycleTracker.recordModelLoaded(modelInfo.id, "load_model")
                _state.value = LlamaState.ModelReady
                attachPressureOwner()
                if (usesEmbeddedServer) {
                    localApiCoordinator.ensureSilentLoopbackListenerLocked()
                }
            } catch (e: Exception) {
                Log.e(TAG, (e.message ?: "Error loading model") + "\n" + pathToModel, e)
                RuntimeLogBuffer.log("model", "Load failed (${modelInfo.id}): ${e.message}")
                CriticalLog.log("llama", "loadModel failed (${modelInfo.id}): ${e.message}")
                detachPressureOwner()
                if (e !is LlamaEngineRuntimeHelpers.NativeCallTimeoutException && nativeLoaded) {
                    runCatchingNonCancellation { unload() }
                        .onFailure { Log.w(TAG, "unload after loadModel failure failed", it) }
                }
                loadedModelId = null
                loadedBackend = null
                loadedBackendDescription = ""
                loadedContextSize = 0
                loadedRequestedContextSize = 0
                loadedMemoryBudgetMb = 0
                loadedKvPaged = false
                loadedDraftFamily = null
                _mmprojLoaded = false
                loadedModelIsMoe = false
                loadedDenseUsingEmbeddedServer = false
                deferredVisionRegisteredOnServer = false
                _state.value = LlamaState.Error(e)
                throw e
            }
        }

    val isVisionSupported: Boolean get() = _mmprojLoaded

    /** True when the currently loaded model runs Hexagon NPU MoE (shared prefill delta pool). */
    val isLoadedModelHexagonMoe: Boolean get() = loadedModelIsMoe

    /** True when the user-facing Local API (`:8080`) is currently exposed to external clients. */
    val isLocalApiUserExposed: Boolean get() = localApiCoordinator.isUserExposed

    /** True when the currently loaded dense model is hosted on the embedded `MoeRuntime` server. */
    val isDenseUsingEmbeddedServer: Boolean get() = loadedDenseUsingEmbeddedServer

    /** True when a native LLM context is resident or actively transitioning (for dual-stack arbitration). */
    internal fun isLoadedForImageArbitration(): Boolean {
        val state = _state.value
        return loadedModelId != null ||
            state is LlamaState.ModelReady ||
            state is LlamaState.LoadingModel ||
            state is LlamaState.ProcessingSystemPrompt ||
            state is LlamaState.PrefillingImage ||
            state is LlamaState.ProcessingUserPrompt ||
            state is LlamaState.Generating ||
            state is LlamaState.UnloadingModel
    }

    /** Lock-free native telemetry check for any in-flight HTTP request (external `:8080` or internal loopback). */
    internal suspend fun hasActiveLocalApiRequests(): Boolean {
        if (!nativeLoaded || _nativeCallTimedOut || (!loadedModelIsMoe && !loadedDenseUsingEmbeddedServer)) {
            return false
        }
        val telemetry = getLocalApiTelemetry()
        return telemetry.activeExternal > 0 || telemetry.activeApp > 0
    }

    /** Lock-free native telemetry check specifically for in-flight external `:8080` HTTP clients. */
    internal suspend fun hasActiveExternalLocalApiRequests(): Boolean {
        if (!nativeLoaded || _nativeCallTimedOut || !localApiCoordinator.isUserExposed) {
            return false
        }
        return getLocalApiTelemetry().activeExternal > 0
    }

    /**
     * Authoritative busy check consulted by [ImageStackLifecycleCoordinator] and
     * [ImageLocalApiController] before acquiring HTP0 / memory for image generation.
     */
    internal suspend fun isActivelyBusyForImageArbitration(): Boolean {
        val state = _state.value
        if (LocalApiLifecyclePolicy.isModelBusy(state) ||
            state is LlamaState.LoadingModel ||
            state is LlamaState.UnloadingModel ||
            localApiCoordinator.localApiRunningInfoFlow.value.externalBusy ||
            DualStackArbitrator.isLlmActive
        ) {
            return true
        }
        return hasActiveLocalApiRequests()
    }

    private suspend fun <T> withDualStackLlmLease(
        isTargetMoe: Boolean,
        exposingExternalApi: Boolean = false,
        allowImageEviction: Boolean = true,
        block: suspend () -> T,
    ): T = DualStackArbitrator.withLlmLease(
        isTargetLlmMoe = isTargetMoe,
        exposingExternalApi = exposingExternalApi,
        allowImageEviction = allowImageEviction,
        memAvailableBytes = { MemoryBudget.availableBytes(context) },
        block = block,
    )

    // Live update of the per-image slice cap.  Persists the new value to
    // SharedPreferences so the next mmproj reload picks it up too, and
    // (if mmproj is currently loaded) immediately patches the in-memory
    // clip context so the *next* image picked uses the new cap without
    // needing a model reload.  Cheap (no allocation, no warmup) - safe to
    // wire to a continuous slider.
    suspend fun setImageMaxSliceNums(n: Int) = withContext(llamaDispatcher) {
        val clamped = n.coerceIn(MIN_IMAGE_SLICE, MAX_IMAGE_SLICE)
        setImageMaxSliceNumsPref(context, clamped)
        if (_mmprojLoaded) {
            Log.i(TAG, "Live-updating image_max_slice_nums = $clamped")
            setImageMaxSliceNumsNative(clamped)
        } else {
            Log.i(TAG, "image_max_slice_nums = $clamped persisted; will apply on next mmproj load")
        }
    }

    /**
     * Authoritative effective thinking flag shared by BOTH Server-First HTTP
     * requests and native JNI execution. Honors any active transient override
     * (such as [BenchmarkRunner] disabling thinking during a self-test) and
     * falls back to persisted SharedPreferences otherwise.
     */
    internal fun effectiveEnableThinking(): Boolean =
        thinkingModeState.effective(getEnableThinking(context))

    fun setEnableThinking(enable: Boolean) {
        val effective = thinkingModeState.onPersistedChanged(enable)
        setEnableThinkingPref(context, effective)
        if (nativeLoaded && !_nativeCallTimedOut) {
            setEnableThinkingNative(effective)
        }
        Log.i(TAG, "enable_thinking=$effective")
    }

    internal fun applySamplingTemperatureLive(temp: Float) {
        val sanitized = SamplingTemperature.sanitize(temp)
        if (nativeLoaded) {
            setSamplingTemperatureNative(sanitized)
        }
        Log.i(TAG, "sampling_temperature=$sanitized")
    }

    fun setSamplingTemperature(temp: Float): Float =
        setSamplingTemperature(context, temp)

    internal fun applyVisionResolutionLive(preset: VisionResolutionPreset = getVisionResolutionPreset(context)) {
        if (!nativeLoaded || _nativeCallTimedOut || destroyed.get()) {
            return
        }
        llamaScope.launch {
            applyVisionTokenLimitsLocked(preset)
        }
    }

    private fun applyVisionTokenLimitsLocked(preset: VisionResolutionPreset) {
        if (!nativeLoaded || _nativeCallTimedOut) return
        val model = resolveLoadedOrSelectedModel(context)
        val (desiredMin, desiredMax) = VisionResolutionPreset.resolveTokenLimits(
            model = model,
            preset = preset,
            lowVmem = isLowVmemDevice(),
        )
        if (appliedImageMinTokens == desiredMin && appliedImageMaxTokens == desiredMax) {
            return
        }
        setImageTokenLimitsNative(desiredMin, desiredMax)
        appliedImageMinTokens = desiredMin
        appliedImageMaxTokens = desiredMax
        Log.i(TAG, "Vision resolution applied live: preset=$preset tokens=$desiredMin..$desiredMax")
        RuntimeLogBuffer.log("vision", "Resolution preset=$preset (tokens=$desiredMin..$desiredMax)")
    }

    private suspend fun syncVisionTokenLimitsIfNeeded() {
        if (!nativeLoaded || _nativeCallTimedOut) return
        val preset = getVisionResolutionPreset(context)
        val model = resolveLoadedOrSelectedModel(context)
        val (desiredMin, desiredMax) = VisionResolutionPreset.resolveTokenLimits(
            model = model,
            preset = preset,
            lowVmem = isLowVmemDevice(),
        )
        if (appliedImageMinTokens == desiredMin && appliedImageMaxTokens == desiredMax) {
            return
        }
        withContext(llamaDispatcher) {
            applyVisionTokenLimitsLocked(preset)
        }
    }

    /**
     * Triggers an asynchronous, non-blocking `mmproj` prewarm (lazy projector load +
     * compute meta warmup) over the internal loopback server when the user opens the
     * image picker or stages an image attachment.
     *
     * Safe & idempotent:
     * - Enforces [VisionPrewarmPolicy] (NPU MoE + deferred vision + idle + MemAvailable >= 1024 MiB).
     * - Deduplicated via [visionPrewarmInFlight] so repeated triggers are no-ops.
     * - Runs on [visionPrewarmScope] (`Dispatchers.IO`), never blocking Main or [llamaDispatcher].
     * - Serialized natively by `SERVER_TASK_TYPE_ENSURE_MMPROJ`: if the user taps Send while
     *   prewarm is in-flight, Send cleanly awaits the same load with zero double-loading.
     */
    fun prewarmVisionAsync(
        reason: String,
        isCallerBusy: Boolean = false,
        isImageMode: Boolean = false,
    ) = visionPrewarmCoordinator.prewarmAsync(
        reason = reason,
        isCallerBusy = isCallerBusy,
        isImageMode = isImageMode,
    )

    private fun cancelVisionPrewarm() {
        visionPrewarmCoordinator.cancel()
    }

    /**
     * Applies or disables the optional residual projection adapter for [targetModelId]
     * live on [llamaDispatcher] with zero model reload when the currently loaded model
     * belongs to the same adapter family. When no model is loaded or a different model
     * family is loaded, leaves the loaded runtime untouched and returns `true` so the
     * caller can persist [targetModelId]'s per-family preference for its next load.
     */
    suspend fun applyResidualAdapterLive(
        targetModelId: String,
        enabled: Boolean,
        verifiedPath: String?,
    ): Boolean =
        withContext(llamaDispatcher) {
            val targetSpec = ResidualAdapterManager.adapterForModelId(targetModelId)
                ?: return@withContext !enabled
            if (enabled && verifiedPath.isNullOrEmpty()) {
                return@withContext false
            }
            if (!nativeLoaded || _nativeCallTimedOut) {
                return@withContext true
            }
            val currentId = loadedModelId
            if (ResidualAdapterManager.shouldApplyLiveToLoadedModel(
                    targetModelId = targetModelId,
                    loadedModelId = currentId,
                    loadedBackend = getLoadedBackend(),
                    loadedIsMoe = loadedModelIsMoe,
                )
            ) {
                if (enabled) {
                    val path = verifiedPath!!
                    val rc = setResidualProjectionNative(path, targetSpec.defaultScale)
                    Log.i(
                        TAG,
                        "residual_adapter live enable (target=$targetModelId, loaded=$currentId, family=${targetSpec.key}, scale=${targetSpec.defaultScale}, rc=$rc)"
                    )
                    return@withContext rc == 0
                } else {
                    val rc = setResidualProjectionNative("", ResidualAdapterManager.DISABLED_SCALE)
                    Log.i(
                        TAG,
                        "residual_adapter live disable (target=$targetModelId, loaded=$currentId, family=${targetSpec.key}, rc=$rc)"
                    )
                    return@withContext rc == 0
                }
            }
            if (currentId != null) {
                Log.i(
                    TAG,
                    "residual_adapter deferred (target=$targetModelId, family=${targetSpec.key}, loaded=$currentId, enabled=$enabled)"
                )
            }
            true
        }

    private fun syncResidualProjectionForModelLocked(modelInfo: ModelInfo) {
        if (!nativeLoaded || _nativeCallTimedOut) return
        val spec = ResidualAdapterManager.adapterForModelId(modelInfo.id)
        val applicable = spec != null &&
            ResidualAdapterManager.isApplicableModel(modelInfo, getActiveBackend())
        if (!applicable || !isResidualAdapterEnabled(context, modelInfo.id)) {
            setResidualProjectionNative("", ResidualAdapterManager.DISABLED_SCALE)
            return
        }
        val verifiedPath = ResidualAdapterManager.verifiedPathOrNull(context.filesDir, spec!!)
        if (verifiedPath != null) {
            val rc = setResidualProjectionNative(verifiedPath, spec.defaultScale)
            Log.i(TAG, "residual_adapter armed for ${modelInfo.id} (scale=${spec.defaultScale}, rc=$rc)")
        } else {
            Log.w(TAG, "residual_adapter enabled in prefs but verified file missing; loading stock ${modelInfo.id}")
            setResidualProjectionNative("", ResidualAdapterManager.DISABLED_SCALE)
        }
    }

    /**
     * Updates thinking mode transiently for BOTH Server-First and native JNI
     * paths without mutating persisted SharedPreferences.
     */
    suspend fun setEnableThinkingTransient(enable: Boolean) = withContext(llamaDispatcher) {
        val effective = thinkingModeState.setTransient(enable)
        if (nativeLoaded && !_nativeCallTimedOut) {
            setEnableThinkingNative(effective)
        }
    }

    /**
     * Clears any transient thinking override and restores both Server-First and
     * native JNI paths to the persisted SharedPreferences value.
     */
    suspend fun clearEnableThinkingTransient() = withContext(llamaDispatcher) {
        val persisted = thinkingModeState.clearTransient(getEnableThinking(context))
        if (nativeLoaded && !_nativeCallTimedOut) {
            setEnableThinkingNative(persisted)
        }
    }

    /**
     * Declares the tools the model may call. Has to run right before the
     * system prompt is processed: the prompt it applies to is the only one
     * that sees them.
     */
    suspend fun setToolSchemas(schemasJson: String?) = withContext(llamaDispatcher) {
        serverFirstBridge.setToolSchemas(schemasJson)
        try {
            setToolSchemasNative(schemasJson)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "setToolSchemas failed", e)
        }
    }

    /** Records a generated picture as a generate_image tool turn. */
    suspend fun recordImageToolTurn(prompt: String, fileName: String) = withContext(llamaDispatcher) {
        serverFirstBridge.recordImageToolTurn(prompt, fileName)
        try {
            recordImageToolTurnNative(prompt, fileName)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "recordImageToolTurn failed", e)
        }
    }

    /** The model's chat template source, or null when it has none. */
    suspend fun chatTemplate(): String? = withContext(llamaDispatcher) {
        runCatchingNonCancellation { chatTemplateNative() }.getOrNull()?.takeIf { it.isNotBlank() }
    }

    /**
     * Applies a system prompt mid-conversation without resetting the context.
     * The KV prefix is recomputed from the system prompt on the next request;
     * the restored history is replayed afterwards by the caller.
     */
    suspend fun reapplySystemPrompt(prompt: String) =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            reapplySystemPromptOnDispatcher(prompt)
        }

    private suspend fun reapplySystemPromptOnDispatcher(prompt: String) = withContext(llamaDispatcher) {
        require(prompt.isNotBlank()) { "Cannot process empty system prompt!" }
        val state = _state.value
        if (state is LlamaState.ModelReady) {
            _state.value = LlamaState.ProcessingSystemPrompt
        }
        try {
            processSystemPromptKeepStateNative(prompt).let { result ->
                if (result != 0) throw RuntimeException("Failed to apply system prompt: $result${nativeErrorSuffix()}")
            }
            appliedSystemPrompt = prompt
            serverFirstBridge.setSystemPrompt(prompt)
        } finally {
            if (state is LlamaState.ModelReady) _state.value = LlamaState.ModelReady
        }
        Log.i(TAG, "System prompt re-applied mid-conversation")
    }

    suspend fun setSystemPrompt(prompt: String) =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            setSystemPromptOnDispatcher(prompt)
        }

    private suspend fun setSystemPromptOnDispatcher(prompt: String) =
        withContext(llamaDispatcher) {
            check(_readyForSystemPrompt) { "System prompt must be set RIGHT AFTER model loaded!" }
            check(_state.value is LlamaState.ModelReady) {
                "Cannot process system prompt in ${_state.value.javaClass.simpleName}!"
            }

            Log.i(TAG, "Sending system prompt...")
            _readyForSystemPrompt = false
            _state.value = LlamaState.ProcessingSystemPrompt
            if (prompt.isNotBlank()) processSystemPrompt(prompt).let { result ->
                if (result != 0) {
                    RuntimeException("Failed to process system prompt: $result${nativeErrorSuffix()}").also {
                        _state.value = LlamaState.Error(it)
                        throw it
                    }
                }
            }
            appliedSystemPrompt = prompt
            serverFirstBridge.setSystemPrompt(prompt)
            Log.i(TAG, "System prompt processed! Awaiting user prompt...")
            _state.value = LlamaState.ModelReady
            consumePendingPressure()
        }

    internal fun prefersDirectRgbImagePrefill(): Boolean =
        !loadedModelIsMoe && !loadedDenseUsingEmbeddedServer

    /**
     * Legacy JNI prompt submission only accepts a new user turn. Agent tool
     * follow-ups therefore require the Server-First request path, which can
     * render role:"tool" and set tool_choice:"none" for final synthesis.
     */
    internal fun supportsStructuredAgentToolFollowUp(): Boolean {
        return shouldUseServerFirstForCurrentTurn(serverFirstBridge.hasAnyImagesInConversation())
    }

    private fun shouldUseServerFirstForCurrentTurn(hasAnyImages: Boolean): Boolean =
        ServerFirstChatBridge.shouldUseServerFirst(
            flagEnabled = serverFirstChatEnabled,
            isHexagonNpuMoe = loadedModelIsMoe && getLoadedBackend()?.isHexagonNpu == true,
            loopbackPort = localApiCoordinator.internalLoopbackPort,
            internalToken = localApiCoordinator.internalLoopbackToken,
            hasBenchmarkRuntimeOverride = hasBenchmarkRuntimeOverride,
            hasPendingOrHistoryImages = hasAnyImages,
            visionLoadedOnServer = visionLoadedOnServer,
            hasDeferredVisionOnServer = deferredVisionRegisteredOnServer,
            hasPendingVideoPrefill = pendingNativeVideoPrefill,
            denseServerFirstEnabled = denseServerFirstEnabled || loadedDenseUsingEmbeddedServer,
            isDenseUsingEmbeddedServer = loadedDenseUsingEmbeddedServer,
        )

    suspend fun prefillImage(
        imageData: ByteArray,
        rawRgbBytes: ByteArray? = null,
        rawRgbWidth: Int = 0,
        rawRgbHeight: Int = 0,
        replayableImageData: ByteArray? = null,
    ) =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            withContext(llamaDispatcher) {
                check(_mmprojLoaded) { "Vision model not loaded!" }
                check(_state.value is LlamaState.ModelReady) {
                    "Cannot prefill image in ${_state.value.javaClass.simpleName}!"
                }

                val skipNativePrefill = ServerFirstChatBridge.shouldUseServerFirst(
                    flagEnabled = serverFirstChatEnabled,
                    isHexagonNpuMoe = loadedModelIsMoe && getLoadedBackend()?.isHexagonNpu == true,
                    loopbackPort = localApiCoordinator.internalLoopbackPort,
                    internalToken = localApiCoordinator.internalLoopbackToken,
                    hasBenchmarkRuntimeOverride = hasBenchmarkRuntimeOverride,
                    hasPendingOrHistoryImages = true,
                    visionLoadedOnServer = visionLoadedOnServer,
                    hasDeferredVisionOnServer = deferredVisionRegisteredOnServer,
                    hasPendingVideoPrefill = pendingNativeVideoPrefill,
                    denseServerFirstEnabled = denseServerFirstEnabled || loadedDenseUsingEmbeddedServer,
                    isDenseUsingEmbeddedServer = loadedDenseUsingEmbeddedServer,
                )
                val useDirectRgb = !skipNativePrefill &&
                    !loadedModelIsMoe &&
                    !loadedDenseUsingEmbeddedServer &&
                    rawRgbBytes != null &&
                    rawRgbWidth > 0 &&
                    rawRgbHeight > 0 &&
                    rawRgbBytes.size.toLong() == rawRgbWidth.toLong() * rawRgbHeight.toLong() * 3L

                if (!useDirectRgb) {
                    require(imageData.isNotEmpty()) { "Encoded image bytes required for non-direct prefill path" }
                }

                Log.i(TAG, "Prefilling image...")
                _state.value = LlamaState.PrefillingImage

                if (!skipNativePrefill &&
                    !loadedModelIsMoe &&
                    !loadedDenseUsingEmbeddedServer &&
                    nativeHistorySyncState.pendingToolLoopReconcile &&
                    nativeLoaded &&
                    !_nativeCallTimedOut
                ) {
                    syncBridgeHistoryToNativeLocked(forceEmptySync = true)
                }

                if (useDirectRgb) {
                    val replayBytes = replayableImageData?.takeIf { it.isNotEmpty() }
                        ?: imageData.takeIf { it.isNotEmpty() }
                    if (replayBytes != null) {
                        serverFirstBridge.addPendingImage(replayBytes)
                    }
                    val result = prefillImageRgb(rawRgbBytes!!, rawRgbWidth, rawRgbHeight)
                    if (result != 0) {
                        serverFirstBridge.clearPendingImages()
                        pendingNativeImages.clear()
                        skippedNativePendingImages = false
                        _state.value = LlamaState.ModelReady
                        throw RuntimeException("Failed to prefill RGB image (code: $result)${nativeErrorSuffix()}")
                    }
                } else {
                    serverFirstBridge.addPendingImage(imageData)
                    if (skipNativePrefill) {
                        skippedNativePendingImages = true
                    } else {
                        if (loadedModelIsMoe || loadedDenseUsingEmbeddedServer) {
                            pendingNativeImages.add(imageData)
                        }
                        val result = prefillImage(imageData, imageData.size)
                        if (result != 0) {
                            serverFirstBridge.clearPendingImages()
                            pendingNativeImages.clear()
                            skippedNativePendingImages = false
                            _state.value = LlamaState.ModelReady
                            throw RuntimeException("Failed to prefill image (code: $result)${nativeErrorSuffix()}")
                        }
                    }
                }
                Log.i(TAG, "Image prefilled!")
                _state.value = LlamaState.ModelReady
                consumePendingPressure()
            }
        }

    suspend fun resetPerformanceStats() = withContext(llamaDispatcher) {
        lastServerTurnMetrics = null
        resetPerformanceStatsNative()
    }

    suspend fun readVisionEncodingMs(): Long? = withContext(llamaDispatcher) {
        val server = lastServerTurnMetrics
        val native = if (server == null) readPerformanceStatsNative() else null
        LlamaPerformanceStatsParser.parseVisionEncodingMs(server, native)
    }

    data class NativePerformanceStats(
        val prefillMs: Double,
        val prefillTokens: Int,
        val decodeMs: Double,
        val decodeTokens: Int,
    )

    suspend fun readPerformanceStatsSnapshot(): NativePerformanceStats = withContext(llamaDispatcher) {
        val server = lastServerTurnMetrics
        val native = if (server == null) readPerformanceStatsNative() else null
        LlamaPerformanceStatsParser.parseNativeStats(server, native)
    }

    suspend fun readPerformanceRates(): Pair<Double?, Double?> = withContext(llamaDispatcher) {
        val server = lastServerTurnMetrics
        val native = if (server == null) readPerformanceStatsNative() else null
        LlamaPerformanceStatsParser.parsePerformanceRates(server, native)
    }

    /** Detailed truncation reason plus actual token usage and active effective context limit. */
    suspend fun lastGenerationTruncationInfo(): ContextTruncationInfo =
        withContext(llamaDispatcher) {
            val server = lastServerTurnMetrics
            if (server != null) {
                return@withContext LlamaPerformanceStatsParser.buildTruncationInfo(
                    serverMetrics = server,
                    wasNativeTruncated = false,
                    nativeStats = null,
                    loadedContextSize = loadedContextSize,
                )
            }
            val wasTruncated = wasContextTruncatedNative()
            val stats = if (wasTruncated) {
                runCatchingNonCancellation { readPerformanceStatsNative() }.getOrNull()
            } else {
                null
            }
            LlamaPerformanceStatsParser.buildTruncationInfo(
                serverMetrics = null,
                wasNativeTruncated = wasTruncated,
                nativeStats = stats,
                loadedContextSize = loadedContextSize,
            )
        }

    /** Exact reason the last completed generation stopped early, if any. */
    suspend fun lastGenerationTruncationReason(): TruncationReason =
        lastGenerationTruncationInfo().reason

    /** True when the last completed request hit the context limit. */
    suspend fun wasLastGenerationTruncated(): Boolean =
        lastGenerationTruncationReason() == TruncationReason.CONTEXT_LIMIT

    /**
     * True iff the currently loaded mmproj advertises a MiniCPM-V-4.6
     * family clip (46 / 460 / 461).
     */
    val isVideoUnderstandingSupported: Boolean
        get() {
            if (!_mmprojLoaded) return false
            val v = try { getMinicpmvVersionNative() } catch (_: Throwable) { 0 }
            return LlamaPerformanceStatsParser.isVideoUnderstandingVersion(v)
        }

    /**
     * Prefills a sequence of video frames into the model.  Iterates over
     * [frames] and feeds each one through the same native path as
     * [prefillImage] (which is exactly what iOS does via repeated
     * `mtmd_ios_prefill_frame`: the C++ implementation of `prefill_frame`
     * and `prefill_image` in `mtmd-ios.cpp` are byte-for-byte identical
     * apart from the error-log prefix).
     *
     * Side effects to match iOS [MBHomeViewController+CaptureVideo]:
     *  - Slice cap is temporarily forced to 1 for the duration of the
     *    video so the per-frame ViT cost stays manageable; the user's
     *    chat-page slider value is restored on exit (also on failure).
     *    The persisted SharedPreference is NOT touched - the slider
     *    keeps showing the user's chosen value.
     *  - State is parked in [LlamaState.PrefillingImage] across all
     *    frames so the UI shows a single "prefilling" badge rather
     *    than flickering between frames.
     *
     * @param onProgress invoked on this engine's serial dispatcher
     * after each successfully-prefilled frame.  Caller should
     * `withContext(Dispatchers.Main)` before touching UI.
     */
    suspend fun prefillVideoFrames(
        frames: List<ByteArray>,
        onProgress: suspend (current: Int, total: Int) -> Unit = { _, _ -> }
    ) = withDualStackLlmLease(
        isTargetMoe = loadedModelIsMoe,
        exposingExternalApi = localApiCoordinator.isUserExposed,
    ) {
        withContext(llamaDispatcher) {
            check(_mmprojLoaded) { "Vision model not loaded!" }
            check(isVideoUnderstandingSupported) {
                "Video understanding only supported on MiniCPM-V-4.6 (current version=" +
                    "${getMinicpmvVersionNative()})"
            }
            check(_state.value is LlamaState.ModelReady) {
                "Cannot prefill video in ${_state.value.javaClass.simpleName}!"
            }
            require(frames.isNotEmpty()) { "No frames to prefill" }

            val savedSliceCap = getImageMaxSliceNums(context)
            val needSliceOverride = savedSliceCap > 1

            Log.i(TAG, "Prefilling ${frames.size} video frames (savedSlice=$savedSliceCap, override=$needSliceOverride)")
            _state.value = LlamaState.PrefillingImage
            try {
                // Sync any prior Server-First turns or reconciled tool-loop history
                // back to native BEFORE prefilling video frames so the following JNI
                // prompt will not invoke restoreHistory() and wipe pending media.
                val usesEmbeddedServer = loadedModelIsMoe || loadedDenseUsingEmbeddedServer
                if (nativeHistorySyncState.needsSyncBeforeVideoPrefill(
                        usesEmbeddedServer = usesEmbeddedServer,
                        hasCommittedTurns = serverFirstBridge.hasCommittedTurns(),
                    )
                ) {
                    syncBridgeHistoryToNativeLocked(
                        forceEmptySync = nativeHistorySyncState.pendingToolLoopReconcile,
                    )
                }
                if (needSliceOverride) {
                    Log.i(TAG, "Temporarily forcing image_max_slice_nums=1 for video frames")
                    setImageMaxSliceNumsNative(1)
                }
                val directRgbAllowed = prefersDirectRgbImagePrefill()
                for ((idx, frame) in frames.withIndex()) {
                    val rawRgb = VideoFrameExtractor.decodeRawRgbFrame(frame)
                    val rc = if (rawRgb != null) {
                        if (directRgbAllowed) {
                            prefillImageRgb(rawRgb.rgbBytes, rawRgb.width, rawRgb.height)
                        } else {
                            val jpegBytes = VideoFrameExtractor.encodeRawRgbToJpeg(rawRgb)
                            prefillImage(jpegBytes, jpegBytes.size)
                        }
                    } else {
                        prefillImage(frame, frame.size)
                    }
                    if (rc != 0) {
                        throw RuntimeException(
                            "Failed to prefill video frame ${idx + 1}/${frames.size} (code: $rc)"
                        )
                    }
                    onProgress(idx + 1, frames.size)
                }
                pendingNativeVideoPrefill = true
                Log.i(TAG, "Video frames prefilled successfully")
            } finally {
                if (needSliceOverride) {
                    Log.i(TAG, "Restoring image_max_slice_nums=$savedSliceCap after video")
                    setImageMaxSliceNumsNative(savedSliceCap)
                }
                _state.value = LlamaState.ModelReady
                runCatchingNonCancellation { consumePendingPressure() }
                try {
                    localApiCoordinator.consumePendingSilentLoopbackDowngradeLocked()
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.w(TAG, "Deferred silent loopback downgrade after video prefill failed", e)
                }
            }
        }
    }

    suspend fun clearContext() =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            clearContextOnDispatcher()
        }

    private suspend fun clearContextOnDispatcher() =
        withContext(llamaDispatcher) {
            check(isReady) {
                "Cannot clear context in ${_state.value.javaClass.simpleName}"
            }
            try {
                fullReset()
            } catch (e: Exception) {
                // Native reset failed (e.g. context re-allocation failed). Mark
                // the engine as Error so no prompt is sent into a half-freed
                // native context.
                Log.e(TAG, "fullReset failed", e)
                _state.value = LlamaState.Error(e)
                throw e
            }
            appliedSystemPrompt = null
            lifecycleTracker.recordContextReset("clear_context")
            serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = false)
            pendingNativeImages.clear()
            skippedNativePendingImages = false
            pendingNativeVideoPrefill = false
            lastServerTurnMetrics = null
            nativeHistorySyncState.markClean()
            _readyForSystemPrompt = true
            Log.i(TAG, "Context fully reset - context recreated, ready for new conversation")
            consumePendingPressure()
        }

    /**
     * Atomically resets the active conversation context, refreshes tool schemas,
     * and applies [prompt] inside a single [llamaDispatcher] critical section so
     * no concurrent send/image/restore call can interleave between reset and prompt.
     */
    /**
     * Resets both native and server-first contexts and installs tool schemas
     * and [prompt] while holding [llamaDispatcher].
     */
    private fun applySystemPromptLocked(
        prompt: String,
        toolEnabled: Boolean,
        toolSchemasOverride: String? = null,
    ) {
        fullReset()
        lifecycleTracker.recordContextReset("reset_with_system_prompt")
        appliedSystemPrompt = null
        serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = true)
        pendingNativeImages.clear()
        skippedNativePendingImages = false
        pendingNativeVideoPrefill = false
        lastServerTurnMetrics = null
        nativeHistorySyncState.markClean()
        val template = try {
            chatTemplateNative()?.takeIf { it.isNotBlank() }
        } catch (_: Exception) {
            null
        }
        val schemasJson = if (SystemPrompts.templateSupportsTools(template)) {
            toolSchemasOverride ?: SystemPrompts.toolSchemasJson(toolEnabled)
        } else {
            null
        }
        serverFirstBridge.setToolSchemas(schemasJson)
        try {
            setToolSchemasNative(schemasJson)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.w(TAG, "setToolSchemas failed", e)
        }
        if (prompt.isNotBlank()) processSystemPrompt(prompt).let { result ->
            if (result != 0) {
                throw RuntimeException("Failed to process system prompt: $result")
            }
        }
        appliedSystemPrompt = prompt
        serverFirstBridge.setSystemPrompt(prompt)
    }

    suspend fun resetContextWithSystemPrompt(
        prompt: String,
        toolEnabled: Boolean,
        toolSchemasOverride: String? = null,
    ) =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            resetContextWithSystemPromptOnDispatcher(prompt, toolEnabled, toolSchemasOverride)
        }

    private suspend fun resetContextWithSystemPromptOnDispatcher(
        prompt: String,
        toolEnabled: Boolean,
        toolSchemasOverride: String?,
    ) =
        withContext(llamaDispatcher) {
            check(isReady) {
                "Cannot reset context in ${_state.value.javaClass.simpleName}"
            }
            _readyForSystemPrompt = false
            _state.value = LlamaState.ProcessingSystemPrompt
            try {
                applySystemPromptLocked(prompt, toolEnabled, toolSchemasOverride)
                _state.value = LlamaState.ModelReady
                Log.i(TAG, "Context reset and system prompt applied")
            } catch (e: Exception) {
                Log.e(TAG, "resetContextWithSystemPrompt failed", e)
                appliedSystemPrompt = null
                _state.value = LlamaState.Error(e)
                throw e
            }
            consumePendingPressure()
        }

    /**
     * Atomically resets the context, optionally installs the active localized
     * [systemPrompt] and tool schemas, and restores [turns] inside a single
     * [llamaDispatcher] critical section so no concurrent prompt/image/reset
     * can interleave and restored turns always see the active system prompt.
     */
    suspend fun resetAndRestoreConversation(
        turns: List<ChatHistoryTurn>,
        systemPrompt: String? = null,
        toolEnabled: Boolean = false,
        toolSchemasOverride: String? = null,
    ) =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            resetAndRestoreConversationOnDispatcher(turns, systemPrompt, toolEnabled, toolSchemasOverride)
        }

    private suspend fun resetAndRestoreConversationOnDispatcher(
        turns: List<ChatHistoryTurn>,
        systemPrompt: String?,
        toolEnabled: Boolean,
        toolSchemasOverride: String?,
    ) =
        withContext(llamaDispatcher) {
            check(isReady) {
                "Cannot restore conversation in ${_state.value.javaClass.simpleName}"
            }
            _readyForSystemPrompt = false
            _state.value = LlamaState.ProcessingSystemPrompt
            try {
                if (systemPrompt != null) {
                    applySystemPromptLocked(systemPrompt, toolEnabled, toolSchemasOverride)
                } else {
                    fullReset()
                    lifecycleTracker.recordContextReset("reset_and_restore")
                    appliedSystemPrompt = null
                }
                // MoeRuntime::restore() clears impl->messages before replaying
                // turns, so prepend the active system message when non-blank to
                // keep native fallback history in sync with ServerFirstChatBridge.
                val turnsToRestore = LlamaEngineRuntimeHelpers.prependSystemPromptTurnIfNeeded(turns, systemPrompt)
                restoreTurnsLocked(turnsToRestore)
                _state.value = LlamaState.ModelReady
            } catch (e: Exception) {
                Log.e(TAG, "resetAndRestoreConversation failed", e)
                appliedSystemPrompt = null
                _state.value = LlamaState.Error(e)
                throw e
            }
            consumePendingPressure()
        }

    /**
     * Re-seeds the engine with a previously saved conversation so the user can
     * keep chatting with context intact. Images are read back from their
     * persisted content-URI references; a URI that can no longer be opened is
     * skipped (that image turn is then replayed without the picture, which is
     * the graceful degradation we agreed on for reference-only storage).
     */
    suspend fun restoreConversation(turns: List<ChatHistoryTurn>) =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            restoreConversationOnDispatcher(turns)
        }

    private suspend fun restoreConversationOnDispatcher(turns: List<ChatHistoryTurn>) = withContext(llamaDispatcher) {
        check(isReady) {
            "Cannot restore conversation in ${_state.value.javaClass.simpleName}"
        }
        restoreTurnsLocked(turns)
        consumePendingPressure()
    }

    private fun restoreTurnsLocked(turns: List<ChatHistoryTurn>) {
        val payload = LlamaEngineRuntimeHelpers.prepareHistoryRestorePayload(
            turns = turns,
            readUriBytes = ::readUriBytes,
            onMissingUri = { uriString ->
                Log.w(TAG, "restoreConversation: image URI no longer readable, skipping: $uriString")
            },
        )
        val result = restoreHistory(
            payload.roles,
            payload.texts,
            payload.imageCounts,
            payload.images,
        )
        if (result != 0) {
            throw IllegalStateException("Failed to restore conversation (code: $result)")
        }
        serverFirstBridge.restoreTurns(payload.bridgeRestore)
        lifecycleTracker.recordSessionRecreated("restore_conversation")
        pendingNativeImages.clear()
        skippedNativePendingImages = false
        pendingNativeVideoPrefill = false
        lastServerTurnMetrics = null
        nativeHistorySyncState.markClean()
        Log.i(TAG, "Restored conversation: ${turns.size} turns, ${payload.images.size} images")
    }

    // ------------------------------------------------------------------
    // MoE memory pressure controller (delegated to MemoryPressureController).
    // ------------------------------------------------------------------
    override fun onPressureRequested(request: MoePressureRequest) =
        pressureController.onPressureRequested(request)

    private suspend fun consumePendingPressure() =
        pressureController.consumePendingPressure()

    fun onForeground() {
        pressureController.onForeground()
        refreshLocalApiForegroundService(force = false)
    }

    fun updateElasticCoResidency(coResident: Boolean) =
        pressureController.updateElasticCoResidency(coResident)

    private fun attachPressureOwner() =
        pressureController.attach()

    private fun detachPressureOwner() {
        pressureController.detach()
        loadedElasticResize = false
        loadedMemoryBudgetMb = 0
        loadedKvPaged = false
        loadedDraftFamily = null
        loadedContextSize = 0
        loadedRequestedContextSize = 0
    }

    private fun readUriBytes(uriString: String): ByteArray? = try {
        context.contentResolver.openInputStream(android.net.Uri.parse(uriString))?.use { stream ->
            readBoundedStreamBytes(stream, MAX_URI_READ_BYTES).also { bytes ->
                if (bytes == null) {
                    Log.w(
                        TAG,
                        "Image URI exceeds ${MAX_URI_READ_BYTES / (1024 * 1024)} MiB limit, skipping: $uriString"
                    )
                }
            }
        }
    } catch (e: Exception) {
        Log.w(TAG, "Failed to read image URI: $uriString", e)
        null
    }

    private fun syncBridgeHistoryToNativeLocked(forceEmptySync: Boolean = false): Boolean {
        val snapshot = serverFirstBridge.snapshotTurnsForNativeSync()
        if (snapshot.roles.isEmpty() && !forceEmptySync) {
            nativeHistorySyncState.onNativeSyncSucceeded()
            return false
        }
        if (snapshot.skippedImageCount > 0) {
            Log.w(
                TAG,
                "syncBridgeHistoryToNativeLocked: skipped ${snapshot.skippedImageCount} image(s) due to decode/budget bounds"
            )
        }
        val rc = try {
            restoreHistory(snapshot.roles, snapshot.texts, snapshot.imageCounts, snapshot.images)
        } catch (e: OutOfMemoryError) {
            Log.e(
                TAG,
                "syncBridgeHistoryToNativeLocked: OOM syncing ${snapshot.images.size} image(s); retrying text-only fallback",
                e
            )
            if (snapshot.images.isNotEmpty()) {
                try {
                    restoreHistory(
                        snapshot.roles,
                        snapshot.texts,
                        IntArray(snapshot.roles.size) { 0 },
                        emptyArray()
                    )
                } catch (fallbackErr: RuntimeException) {
                    Log.e(TAG, "syncBridgeHistoryToNativeLocked: text-only fallback also failed", fallbackErr)
                    -1
                } catch (fallbackOom: OutOfMemoryError) {
                    Log.e(TAG, "syncBridgeHistoryToNativeLocked: text-only fallback OOM", fallbackOom)
                    -1
                }
            } else {
                -1
            }
        } catch (e: RuntimeException) {
            Log.w(TAG, "syncBridgeHistoryToNativeLocked: restoreHistory threw", e)
            -1
        }
        if (rc != 0) {
            Log.w(
                TAG,
                "Failed to sync bridge history back to native (code=$rc, turns=${snapshot.roles.size}, images=${snapshot.images.size})"
            )
            return false
        }
        nativeHistorySyncState.onNativeSyncSucceeded()
        return true
    }

    /**
     * Streams a turn over the embedded loopback `127.0.0.1` OpenAI server via
     * [LocalServerChatClient] using [channelFlow] so socket I/O stays on
     * [Dispatchers.IO] without violating Kotlin Flow's context invariant.
     */
    private fun generateViaLocalServer(
        port: Int,
        token: String,
        request: LocalServerChatClient.ChatCompletionRequest,
        formatter: ServerFirstChatBridge.StreamChunkFormatter,
        completedOut: AtomicReference<LocalServerChatClient.StreamEvent.Completed?>,
    ): Flow<String> = channelFlow {
        val streamJob = currentCoroutineContext()[Job]
        activeServerStreamJob.set(streamJob)
        try {
            val completed = LocalServerChatClient.streamChatCompletion(
                port = port,
                internalToken = token,
                request = request,
                ioDispatcher = Dispatchers.IO,
            ) { ev ->
                when (ev) {
                    is LocalServerChatClient.StreamEvent.PrefillProgress -> {
                        adpfHint.onInferenceProgress()
                        if (ev.total > 0) {
                            _prefillProgress.value = PrefillProgress(
                                processed = ev.processed,
                                total = ev.total,
                                cached = ev.cache,
                                elapsedMs = ev.timeMs,
                            )
                        }
                    }
                    is LocalServerChatClient.StreamEvent.ReasoningDelta -> {
                        val chunk = formatter.onReasoningDelta(ev.text)
                        if (chunk.isNotEmpty()) {
                            if (_prefillProgress.value != null) _prefillProgress.value = null
                            send(chunk)
                        }
                    }
                    is LocalServerChatClient.StreamEvent.ContentDelta -> {
                        val chunk = formatter.onContentDelta(ev.text)
                        if (chunk.isNotEmpty()) {
                            if (_prefillProgress.value != null) _prefillProgress.value = null
                            send(chunk)
                        }
                    }
                    is LocalServerChatClient.StreamEvent.ToolCallDelta -> {
                        // Accumulated into Completed.toolCalls and emitted cleanly at turn end.
                    }
                    is LocalServerChatClient.StreamEvent.Completed -> {
                        completedOut.set(ev)
                        val tail = formatter.onCompleted(ev.toolCalls)
                        if (tail.isNotEmpty()) {
                            if (_prefillProgress.value != null) _prefillProgress.value = null
                            send(tail)
                        }
                    }
                }
            }
            completedOut.compareAndSet(null, completed)
        } finally {
            activeServerStreamJob.compareAndSet(streamJob, null)
        }
    }

    private sealed class TurnSubmission {
        data class UserPrompt(val message: String) : TurnSubmission()
        data class ToolResult(
            val toolResults: List<ServerFirstChatBridge.ToolResultEntry>,
            val forceFinalSynthesis: Boolean,
        ) : TurnSubmission()
    }

    internal fun currentHistoryGeneration(): Long = serverFirstBridge.currentHistoryGeneration()

    fun sendUserPrompt(
        message: String,
        predictLength: Int = AUTO_PREDICT_LENGTH
    ): Flow<String> = flow {
        require(message.isNotEmpty()) { "User prompt must not be empty!" }
        check(_state.value is LlamaState.ModelReady) {
            "User prompt discarded due to: ${_state.value.javaClass.simpleName}"
        }
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            executeTurnUnderLease(TurnSubmission.UserPrompt(message), predictLength)
        }
    }.flowOn(llamaDispatcher)

    /**
     * Streams a follow-up synthesis turn for one round of executed v0.6 agent
     * tool calls. On Server-First, tool outputs are injected strictly as
     * `role: "tool"` messages (never `role: "user"`) and `tool_choice: "none"`
     * is sent whenever [forceFinalSynthesis] is `true`.
     */
    internal fun sendToolResultTurn(
        toolResults: List<ServerFirstChatBridge.ToolResultEntry>,
        forceFinalSynthesis: Boolean,
        predictLength: Int = AUTO_PREDICT_LENGTH,
    ): Flow<String> = flow {
        require(toolResults.isNotEmpty()) { "Tool results must not be empty!" }
        check(_state.value is LlamaState.ModelReady) {
            "Tool result turn discarded due to: ${_state.value.javaClass.simpleName}"
        }
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            executeTurnUnderLease(
                TurnSubmission.ToolResult(toolResults, forceFinalSynthesis),
                predictLength,
            )
        }
    }.flowOn(llamaDispatcher)

    private suspend fun kotlinx.coroutines.flow.FlowCollector<String>.executeTurnUnderLease(
        submission: TurnSubmission,
        predictLength: Int,
    ) {
        val activeContextSize = loadedContextSize.takeIf { it > 0 } ?: getContextSize(context)
        val effectivePredictLength = ServerFirstChatBridge.resolveChatMaxTokens(
            contextSize = activeContextSize,
            explicitPredictLength = predictLength.takeIf { it > 0 },
        )

        val hasAnyImages = serverFirstBridge.hasAnyImagesInConversation()
        if (hasAnyImages) {
            syncVisionTokenLimitsIfNeeded()
        }
        val useServerFirst = shouldUseServerFirstForCurrentTurn(hasAnyImages)
        val usesEmbeddedServer = loadedModelIsMoe || loadedDenseUsingEmbeddedServer

        if (submission is TurnSubmission.ToolResult && !useServerFirst) {
            val backend = if (usesEmbeddedServer) "legacy MoE JNI" else "Dense JNI"
            throw UnsupportedOperationException(
                "Structured agent tool follow-up is unavailable on $backend. " +
                    "The backend cannot render role:tool or enforce tool_choice=none."
            )
        }

        val reqSeq = requestDiagnosticsStore.nextSequence()
        val reqStartNs = System.nanoTime()
        val lifecycleDelta = lifecycleTracker.consumeForRequest()
        val diagModelId = loadedModelId ?: getSelectedModel(context).id
        val diagBackend = (getLoadedBackend() ?: getActiveBackend()).name
        val kvSnapEnabledPref = isKvSnapshotEnabled(context)

        val request: LocalServerChatClient.ChatCompletionRequest
        val userPendingImageUris: List<String>
        val commitTurnToBridge: (String, List<LocalServerChatClient.ToolCall>) -> Unit
        val isUserPrompt = submission is TurnSubmission.UserPrompt
        when (submission) {
            is TurnSubmission.UserPrompt -> {
                val (builtRequest, userMessage) = serverFirstBridge.buildTurnRequest(
                    modelId = diagModelId,
                    userText = submission.message,
                    maxTokens = effectivePredictLength,
                    enableThinking = effectiveEnableThinking(),
                    temperature = getSamplingTemperature(context),
                    consumePendingImages = true,
                )
                request = builtRequest
                userPendingImageUris = userMessage.imageDataUris
                commitTurnToBridge = { content, toolCalls ->
                    serverFirstBridge.commitTurn(
                        userMessage = userMessage,
                        assistantContent = content,
                        toolCalls = toolCalls,
                    )
                }
            }
            is TurnSubmission.ToolResult -> {
                val prepared = serverFirstBridge.buildToolResultTurnRequest(
                    modelId = diagModelId,
                    toolResults = submission.toolResults,
                    maxTokens = effectivePredictLength,
                    enableThinking = effectiveEnableThinking(),
                    temperature = getSamplingTemperature(context),
                    forceFinalSynthesis = submission.forceFinalSynthesis,
                )
                request = prepared.request
                userPendingImageUris = emptyList()
                commitTurnToBridge = { content, toolCalls ->
                    serverFirstBridge.commitToolResultTurn(
                        prepared = prepared,
                        assistantContent = content,
                        toolCalls = toolCalls,
                    )
                }
            }
        }

        if (useServerFirst) {
            if (isUserPrompt) {
                pendingNativeImages.clear()
                skippedNativePendingImages = false
            }
            val port = localApiCoordinator.internalLoopbackPort
            val token = localApiCoordinator.internalLoopbackToken
            val formatter = ServerFirstChatBridge.StreamChunkFormatter()
            val completedRef = AtomicReference<LocalServerChatClient.StreamEvent.Completed?>(null)
            var firstTokenNs = 0L
            try {
                pressureController.onInferenceStarted()
                adpfHint.beginInference()
                _cancelGeneration = false
                _prefillProgress.value = null
                _readyForSystemPrompt = false
                lastServerTurnMetrics = null
                _state.value = LlamaState.Generating
                if (submission is TurnSubmission.ToolResult) {
                    Log.i(
                        TAG,
                        "Streaming tool result turn (${submission.toolResults.size} result(s), forceFinal=${submission.forceFinalSynthesis}) via loopback LocalServerChatClient (127.0.0.1:$port)"
                    )
                } else {
                    Log.i(TAG, "Streaming user prompt via loopback LocalServerChatClient (127.0.0.1:$port)")
                }

                generateViaLocalServer(port, token, request, formatter, completedRef).collect { chunk ->
                    if (hasAnyImages && !visionLoadedOnServer) {
                        visionLoadedOnServer = true
                    }
                    adpfHint.onInferenceProgress()
                    if (_cancelGeneration) {
                        throw CancellationException("Generation cancelled")
                    }
                    if (firstTokenNs == 0L && chunk.isNotEmpty()) {
                        firstTokenNs = System.nanoTime()
                    }
                    emit(chunk)
                }

                if (_cancelGeneration) {
                    throw CancellationException("Generation cancelled")
                }

                if (hasAnyImages) {
                    visionLoadedOnServer = true
                }
                val completed = completedRef.get()
                val turnMetrics = if (completed != null) {
                    ServerFirstChatBridge.toPerformanceMetrics(
                        completed = completed,
                        requestedMaxTokens = effectivePredictLength,
                        contextLimit = activeContextSize,
                    ).also { lastServerTurnMetrics = it }
                } else {
                    null
                }
                requestDiagnosticsStore.recordTurn(
                    requestSeq = reqSeq,
                    path = ExecutionPath.SERVER_FIRST,
                    outcome = RequestOutcome.OK,
                    modelId = diagModelId,
                    backend = diagBackend,
                    reqStartNs = reqStartNs,
                    firstTokenNs = firstTokenNs,
                    contextLimit = activeContextSize,
                    kvSnapshotEnabledFallback = kvSnapEnabledPref,
                    lifecycle = lifecycleDelta,
                    serverDiag = completed?.diagnostics ?: readNativeDiagnosticsSafe(),
                    fallbackPromptTotal = turnMetrics?.promptTokensTotal ?: 0,
                    fallbackCachedTokens = turnMetrics?.cachedTokens ?: 0,
                    fallbackEvalTokens = turnMetrics?.prefillTokens ?: 0,
                    fallbackPrefillMs = turnMetrics?.prefillMs ?: 0.0,
                    fallbackDecodeTokens = turnMetrics?.decodeTokens ?: 0,
                    fallbackDecodeMs = turnMetrics?.decodeMs ?: 0.0,
                    fallbackVisionMs = turnMetrics?.visionEncodeMs ?: 0.0,
                    truncationReason = turnMetrics?.truncationReason ?: TruncationReason.NONE,
                )
                commitTurnToBridge(formatter.accumulatedContent(), completed?.toolCalls.orEmpty())
                nativeHistorySyncState.onServerFirstTurnCommitted()
                _state.value = LlamaState.ModelReady
            } catch (e: CancellationException) {
                Log.i(TAG, "Loopback SSE generation cancelled.")
                requestDiagnosticsStore.recordTurn(
                    requestSeq = reqSeq,
                    path = ExecutionPath.SERVER_FIRST,
                    outcome = RequestOutcome.CANCELLED,
                    modelId = diagModelId,
                    backend = diagBackend,
                    reqStartNs = reqStartNs,
                    firstTokenNs = firstTokenNs,
                    contextLimit = activeContextSize,
                    kvSnapshotEnabledFallback = kvSnapEnabledPref,
                    lifecycle = lifecycleDelta,
                    serverDiag = completedRef.get()?.diagnostics,
                )
                commitTurnToBridge(formatter.accumulatedContent(), emptyList())
                nativeHistorySyncState.onServerFirstTurnCommitted()
                _state.value = LlamaState.ModelReady
                throw e
            } catch (e: Exception) {
                val isOverflow = ServerFirstChatBridge.isContextOverflowError(e)
                val overflowDetails = if (isOverflow) ServerFirstChatBridge.parseContextOverflowDetails(e) else null
                val nativeOverflowDiag = if (isOverflow) {
                    readNativeDiagnosticsSafe()?.takeIf { it.kvOverflow == "exceed_context_error" }
                } else {
                    null
                }
                requestDiagnosticsStore.recordTurn(
                    requestSeq = reqSeq,
                    path = ExecutionPath.SERVER_FIRST,
                    outcome = if (isOverflow) RequestOutcome.CONTEXT_OVERFLOW else RequestOutcome.ERROR,
                    modelId = diagModelId,
                    backend = diagBackend,
                    reqStartNs = reqStartNs,
                    firstTokenNs = firstTokenNs,
                    contextLimit = overflowDetails?.contextLimit ?: activeContextSize,
                    kvSnapshotEnabledFallback = kvSnapEnabledPref,
                    lifecycle = lifecycleDelta,
                    serverDiag = nativeOverflowDiag,
                    fallbackPromptTotal = overflowDetails?.promptTokens ?: 0,
                )
                if (ServerFirstChatBridge.isRecoverableClientError(e)) {
                    val status = (e as? LocalServerChatClient.LocalServerHttpException)?.statusCode ?: 400
                    Log.w(TAG, "Recoverable loopback error (HTTP $status); keeping model ready: ${e.message}")
                    _state.value = LlamaState.ModelReady
                } else {
                    Log.e(TAG, "Error during loopback SSE generation!", e)
                    CriticalLog.log("llama", "loopback generation failed (model=$loadedModelId): ${e.message}")
                    _state.value = LlamaState.Error(e)
                }
                throw e
            } finally {
                adpfHint.endInference()
                _prefillProgress.value = null
                pressureController.onInferenceFinished()
                localApiCoordinator.consumePendingSilentLoopbackDowngradeLocked()
            }
            return
        }

        // Legacy JNI path (non-NPU Vulkan/CPU, video, benchmark runtime.json, or fallback vision reload).
        val jniExecPath = if (usesEmbeddedServer) ExecutionPath.LEGACY_MOE_JNI else ExecutionPath.DENSE_JNI
        val needsVisionReloadRestore = (hasAnyImages || pendingNativeVideoPrefill) && !visionLoadedOnServer
        val jniPrompt = when (submission) {
            is TurnSubmission.UserPrompt -> submission.message
            is TurnSubmission.ToolResult -> AgentToolsProtocol.formatToolResultsPrompt(
                results = submission.toolResults.map { entry ->
                    ToolExecutionResult(
                        callId = entry.callId,
                        toolName = entry.toolName,
                        content = entry.content,
                        isError = entry.isError,
                    )
                },
                forceFinalSynthesis = submission.forceFinalSynthesis,
            )
        }
        val jniReplyBuf = StringBuilder()
        var jniFirstTokenNs = 0L
        var enteredNativePrompt = false
        try {
            pressureController.onInferenceStarted()
            adpfHint.beginInference()
            _cancelGeneration = false
            _prefillProgress.value = null
            lastServerTurnMetrics = null
            Log.i(TAG, if (isUserPrompt) "Sending user prompt..." else "Sending tool result turn...")
            _readyForSystemPrompt = false
            _state.value = LlamaState.ProcessingUserPrompt

            val shouldSyncBeforeJni = if (isUserPrompt) {
                nativeHistorySyncState.needsSyncBeforeJniUserTurn(
                    usesEmbeddedServer = usesEmbeddedServer,
                    hasCommittedTurns = serverFirstBridge.hasCommittedTurns(),
                )
            } else {
                nativeHistorySyncState.needsSyncBeforeJniToolTurn(
                    usesEmbeddedServer = usesEmbeddedServer,
                    hasCommittedTurns = serverFirstBridge.hasCommittedTurns(),
                )
            }
            val syncedBridgeToNative = if (shouldSyncBeforeJni && nativeLoaded && !_nativeCallTimedOut) {
                syncBridgeHistoryToNativeLocked(
                    forceEmptySync = nativeHistorySyncState.pendingToolLoopReconcile,
                )
            } else {
                false
            }
            if (isUserPrompt) {
                if (skippedNativePendingImages &&
                    userPendingImageUris.isNotEmpty() &&
                    (syncedBridgeToNative || pendingNativeImages.isEmpty())
                ) {
                    for (uri in userPendingImageUris) {
                        val imgBytes = ServerFirstChatBridge.decodeImageDataUri(uri) ?: continue
                        val imgRc = prefillImage(imgBytes, imgBytes.size)
                        if (imgRc != 0) {
                            throw IllegalStateException("Failed to prefill deferred image on JNI fallback (code: $imgRc)")
                        }
                    }
                } else if (syncedBridgeToNative) {
                    for (imgBytes in pendingNativeImages) {
                        val imgRc = prefillImage(imgBytes, imgBytes.size)
                        if (imgRc != 0) {
                            throw IllegalStateException("Failed to replay pending image after history sync (code: $imgRc)")
                        }
                    }
                }
                pendingNativeImages.clear()
                skippedNativePendingImages = false
                pendingNativeVideoPrefill = false
            }

            enteredNativePrompt = true
            processUserPrompt(jniPrompt, effectivePredictLength).let { result ->
                if (result != 0) {
                    val detail = nativeErrorSuffix()
                    Log.e(TAG, "Failed to process user prompt: $result$detail")
                    throw IllegalStateException("Failed to process user prompt (code: $result)$detail")
                }
            }

            Log.i(TAG, "Prompt processed. Generating assistant reply...")
            _state.value = LlamaState.Generating
            while (!_cancelGeneration) {
                generateNextToken()?.let { utf8token ->
                    adpfHint.onInferenceProgress()
                    if (utf8token.isNotEmpty()) {
                        if (_prefillProgress.value != null) {
                            _prefillProgress.value = null
                        }
                        if (jniFirstTokenNs == 0L) {
                            jniFirstTokenNs = System.nanoTime()
                        }
                        jniReplyBuf.append(utf8token)
                        emit(utf8token)
                    }
                } ?: break
            }
            if (_cancelGeneration) {
                Log.i(TAG, "Assistant generation aborted per requested.")
                throw CancellationException("Generation cancelled")
            } else {
                Log.i(TAG, "Assistant generation complete. Awaiting user prompt...")
            }
            val nativePerf = runCatchingNonCancellation { readPerformanceStatsNative() }.getOrNull()
            val nativeTruncated = runCatchingNonCancellation { wasContextTruncatedNative() }.getOrDefault(false)
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = jniExecPath,
                outcome = RequestOutcome.OK,
                modelId = diagModelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = jniFirstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = readNativeDiagnosticsSafe(),
                fallbackEvalTokens = nativePerf?.getOrNull(1)?.takeIf { it.isFinite() && it >= 0.0 }?.toInt() ?: 0,
                fallbackPrefillMs = nativePerf?.getOrNull(0)?.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
                fallbackDecodeTokens = nativePerf?.getOrNull(3)?.takeIf { it.isFinite() && it >= 0.0 }?.toInt() ?: 0,
                fallbackDecodeMs = nativePerf?.getOrNull(2)?.takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
                fallbackVisionMs = nativePerf?.getOrNull(4)?.takeIf { it.isFinite() && it > 0.0 } ?: 0.0,
                truncationReason = if (nativeTruncated) TruncationReason.CONTEXT_LIMIT else TruncationReason.NONE,
            )
            commitTurnToBridge(jniReplyBuf.toString(), emptyList())
            nativeHistorySyncState.onLegacyJniTurnCommitted()
            _state.value = LlamaState.ModelReady
            if (needsVisionReloadRestore && usesEmbeddedServer) {
                visionLoadedOnServer = true
                lifecycleTracker.recordSessionRecreated("vision_reload")
                localApiCoordinator.restoreListenerAfterVisionReloadLocked()
            }
        } catch (e: CancellationException) {
            Log.i(TAG, "Assistant generation's flow collection cancelled.")
            nativeCancelGeneration()
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = jniExecPath,
                outcome = RequestOutcome.CANCELLED,
                modelId = diagModelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = jniFirstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = if (enteredNativePrompt) readNativeDiagnosticsSafe() else null,
            )
            commitTurnToBridge(jniReplyBuf.toString(), emptyList())
            nativeHistorySyncState.onLegacyJniTurnCommitted()
            _state.value = LlamaState.ModelReady
            if (needsVisionReloadRestore && usesEmbeddedServer) {
                visionLoadedOnServer = true
                lifecycleTracker.recordSessionRecreated("vision_reload")
                localApiCoordinator.restoreListenerAfterVisionReloadLocked()
            }
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Error during generation!", e)
            CriticalLog.log("llama", "generation failed (model=$loadedModelId): ${e.message}")
            val isOverflow = ServerFirstChatBridge.isContextOverflowError(e)
            requestDiagnosticsStore.recordTurn(
                requestSeq = reqSeq,
                path = jniExecPath,
                outcome = if (isOverflow) RequestOutcome.CONTEXT_OVERFLOW else RequestOutcome.ERROR,
                modelId = diagModelId,
                backend = diagBackend,
                reqStartNs = reqStartNs,
                firstTokenNs = jniFirstTokenNs,
                contextLimit = activeContextSize,
                kvSnapshotEnabledFallback = kvSnapEnabledPref,
                lifecycle = lifecycleDelta,
                serverDiag = if (enteredNativePrompt) readNativeDiagnosticsSafe() else null,
            )
            runCatchingNonCancellation { nativeCancelGeneration() }
            _state.value = LlamaState.Error(e)
            throw e
        } finally {
            if (isUserPrompt) {
                pendingNativeImages.clear()
                skippedNativePendingImages = false
            }
            adpfHint.endInference()
            _prefillProgress.value = null
            pressureController.onInferenceFinished()
            localApiCoordinator.consumePendingSilentLoopbackDowngradeLocked()
        }
    }

    /**
     * Reconciles in-memory chat history after an agent tool loop exits so
     * [serverFirstBridge] matches the final visible reply persisted by
     * [ConversationStore], with zero lingering transient `tool` / `tool_calls`
     * entries or untrusted payloads. Marks native history for cleanup before
     * the next user turn on both embedded-server and Dense JNI paths.
     */
    internal suspend fun finalizeToolLoopTurn(
        finalAssistantText: String?,
        expectedGeneration: Long? = null,
    ) = withContext(llamaDispatcher) {
        if (destroyed.get()) return@withContext
        val reconciled = serverFirstBridge.finalizeToolLoopTurn(
            finalAssistantText = finalAssistantText,
            expectedGeneration = expectedGeneration,
        )
        nativeHistorySyncState.onToolLoopFinalized(reconciled)
    }

    fun cancelGeneration() {
        _cancelGeneration = true
        activeServerStreamJob.get()?.cancel()
    }

    /** True while a model is resident in memory (loading/generating excluded). */
    val isModelLoaded: Boolean
        get() = _state.value is LlamaState.ModelReady

    val currentLoadedContextSize: Int
        get() = loadedContextSize

    internal fun activeDraftFamilyFor(modelId: String): String? =
        loadedDraftFamily.takeIf { loadedModelId == modelId }

    fun getLoadedContextSize(): Int? = loadedContextSize.takeIf { it > 0 }
    fun getLoadedRequestedContextSize(): Int? = loadedRequestedContextSize.takeIf { it > 0 }
    fun getLoadedElasticResize(): Boolean? = if (loadedMemoryBudgetMb > 0) loadedElasticResize else null
    fun getLoadedMemoryBudgetMb(): Int? = loadedMemoryBudgetMb.takeIf { it > 0 }

    /** Signals MainActivity to re-apply system prompt and restore chat history on return. */
    fun markSettingsChatSetupPending() {
        settingsChatSetupPending = true
    }

    /** True when a model loaded from Settings still awaits initial system-prompt setup. */
    val hasPendingSettingsChatSetup: Boolean
        get() = settingsChatSetupPending

    fun claimSettingsChatSetup(): Boolean {
        if (!settingsChatSetupPending || !isReady || loadedModelId != getSelectedModel(context).id) return false
        settingsChatSetupPending = false
        return true
    }

    suspend fun prepareLocalApiModel(model: ModelInfo) {
        val isTargetMoe = model.expertsDirectory != null && getActiveBackend().isHexagonNpu
        withDualStackLlmLease(
            isTargetMoe = isTargetMoe,
            exposingExternalApi = true,
        ) {
            withContext(llamaDispatcher) {
                check(getSelectedModel(context).id == model.id)
                val reloadPending = consumeRuntimeReloadPending(context)
                val configStale = ServerFirstChatBridge.needsRuntimeConfigReload(
                    isModelReady = isReady,
                    loadedContextSize = getLoadedContextSize(),
                    desiredContextSize = getContextSize(context),
                    loadedElasticResize = getLoadedElasticResize(),
                    desiredElasticResize = ModelPrefsStore.isElasticResizeEnabled(context, model),
                    loadedMemoryBudgetMb = getLoadedMemoryBudgetMb(),
                    desiredMemoryBudgetMb = ModelPrefsStore.getEffectiveMemoryBudgetMb(context, model),
                    loadedRequestedContextSize = getLoadedRequestedContextSize(),
                )
                if (isReady && loadedModelId == model.id && !reloadPending && !configStale) return@withContext
                if (isReady || _state.value is LlamaState.Error) unloadModelInner()
                val mmproj = resolveEffectiveMmprojPath(context, model)
                loadModel(modelPath(context), mmproj, fromApiSettings = true)
            }
        }
    }

    suspend fun startLocalApi(
        port: Int = DEFAULT_LOCAL_API_PORT,
        key: String = "",
        lanEnabled: Boolean = false
    ): Int =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = true,
        ) {
            withContext(llamaDispatcher) {
                localApiCoordinator.startLocalApiOnDispatcher(port = port, key = key, lanEnabled = lanEnabled)
            }
        }

    /**
     * Zero-reload listener rebind: stops only the HTTP socket and re-binds
     * ([lanEnabled], [port], [key]) while keeping the loaded model, MoE
     * weights, and KV cache untouched in RAM.
     */
    suspend fun rebindLocalApi(
        lanEnabled: Boolean,
        port: Int = localApiCoordinator.currentExposedPort().takeIf { it > 0 } ?: DEFAULT_LOCAL_API_PORT,
        key: String = localApiCoordinator.activeLocalApiKey(),
    ): Int =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = true,
        ) {
            withContext(llamaDispatcher) {
                localApiCoordinator.rebindLocalApiOnDispatcher(lanEnabled = lanEnabled, port = port, key = key)
            }
        }

    suspend fun restartLocalApiForLanChange(lanEnabled: Boolean): Int =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = true,
        ) {
            withContext(llamaDispatcher) {
                localApiCoordinator.restartLocalApiForLanChangeOnDispatcher(lanEnabled)
            }
        }

    suspend fun localApiInternalToken(): String = withContext(llamaDispatcher) {
        localApiCoordinator.localApiInternalTokenOnDispatcher()
    }

    /**
     * Reads a lightweight atomic/ring-buffer telemetry snapshot from native C++
     * on [Dispatchers.IO] without touching [llamaDispatcher] or inference locks.
     */
    suspend fun getLocalApiTelemetry(): LocalApiTelemetrySnapshot = withContext(Dispatchers.IO) {
        localApiCoordinator.getLocalApiTelemetry()
    }

    /**
     * Clears cumulative Local API telemetry counters and the 16-entry in-memory
     * request history without interrupting active requests or server uptime.
     */
    suspend fun resetLocalApiTelemetry() = withContext(Dispatchers.IO) {
        localApiCoordinator.resetLocalApiTelemetry()
    }

    /**
     * Re-asserts [LocalApiForegroundService] from the UI/main thread if the
     * user-facing Local API is currently exposed. Never starts the service for
     * silent internal loopback listeners.
     */
    fun refreshLocalApiForegroundService(force: Boolean = true) =
        localApiCoordinator.refreshForegroundService(force = force)

    /**
     * Non-blocking snapshot of active loopback/exposed local API TCP ports so
     * outbound SSRF guards can block MobiInfer from calling its own servers.
     */
    fun activeLocalServerPorts(): Set<Int> = localApiCoordinator.activeLocalServerPorts()

    suspend fun localApiPort(): Int = withContext(llamaDispatcher) {
        localApiCoordinator.localApiPortOnDispatcher()
    }

    suspend fun localApiBindHost(): String = withContext(llamaDispatcher) {
        localApiCoordinator.localApiBindHostOnDispatcher()
    }

    suspend fun stopLocalApi() = withContext(NonCancellable + llamaDispatcher) {
        localApiCoordinator.stopLocalApiOnDispatcher()
    }

    /**
     * Frees the model. Runs on a dispatcher that is NOT tied to the caller's
     * job on purpose: it is routinely called from inside a generation coroutine
     * that is being cancelled (generate_image frees the chat model before the
     * image stack loads), and withContext(llamaDispatcher) would abort with
     * that job's CancellationException before the unload even starts.
     */
    suspend fun unloadModel() {
        // withContext(NonCancellable) keeps the unload running when the caller
        // happens to be a coroutine that is being cancelled; the explicit
        // dispatcher keeps it serialised with every other native call.
        withContext(NonCancellable + llamaDispatcher) { unloadModelInner() }
    }

    private fun resetServerFirstStateLocked() {
        cancelVisionPrewarm()
        adpfHint.endInference()
        localApiCoordinator.clearPendingSilentLoopbackDowngrade()
        loadedModelIsMoe = false
        loadedDenseUsingEmbeddedServer = false
        visionLoadedOnServer = false
        deferredVisionRegisteredOnServer = false
        hasBenchmarkRuntimeOverride = false
        pendingNativeVideoPrefill = false
        appliedImageMinTokens = Int.MIN_VALUE
        appliedImageMaxTokens = Int.MIN_VALUE
        serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = true)
        thinkingModeState.resetTransient()
        pendingNativeImages.clear()
        skippedNativePendingImages = false
        lastServerTurnMetrics = null
        nativeHistorySyncState.markClean()
    }

    private suspend fun unloadModelInner() {
        if (_nativeCallTimedOut) {
            Log.w(TAG, "Skipping unload after native timeout; restart the app")
            return
        }
        if (!nativeLoaded) {
            Log.w(TAG, "Skipping unload because native library is not loaded")
            return
        }
        if (_state.value is LlamaState.ModelReady || _state.value is LlamaState.Error) {
            detachPressureOwner()
            Log.i(TAG, "Unloading model...")
            _readyForSystemPrompt = false
            settingsChatSetupPending = false
            appliedSystemPrompt = null
            _mmprojLoaded = false
            resetServerFirstStateLocked()
            loadedModelId = null
            _state.value = LlamaState.UnloadingModel
            stopLocalApiNative()
            localApiCoordinator.resetState(stopService = true)
            unload()
            lifecycleTracker.recordModelUnloaded("unload_model")
            loadedBackend = null
            loadedBackendDescription = ""
            _state.value = LlamaState.Initialized
            RuntimeLogBuffer.log("model", "Unloaded model")
            Log.i(TAG, "Model unloaded")
        }
    }

    fun resetToInitialized() {
        detachPressureOwner()
        loadedModelId = null
        loadedBackend = null
        loadedBackendDescription = ""
        _mmprojLoaded = false
        resetServerFirstStateLocked()
        _readyForSystemPrompt = false
        settingsChatSetupPending = false
        appliedSystemPrompt = null
        localApiCoordinator.resetState(stopService = true)
        _cancelGeneration = false
        activeServerStreamJob.get()?.cancel()
        _state.value = when {
            _nativeCallTimedOut -> LlamaState.Error(AppErrorException(AppError.NativeCallTimedOut))
            !nativeLoaded -> LlamaState.Error(
                AppErrorException(AppError.NativeLibraryIncompatible, backendInitError)
            )
            else -> LlamaState.Initialized
        }
    }

    private fun performCleanUpLocked(throwOnInvalidState: Boolean) {
        when (val state = _state.value) {
            is LlamaState.ModelReady -> {
                detachPressureOwner()
                Log.i(TAG, "Unloading model and free resources...")
                _readyForSystemPrompt = false
                settingsChatSetupPending = false
                appliedSystemPrompt = null
                _mmprojLoaded = false
                resetServerFirstStateLocked()
                loadedModelId = null
                _state.value = LlamaState.UnloadingModel
                stopLocalApiNative()
                localApiCoordinator.resetState(stopService = true)
                unload()
                loadedBackend = null
                loadedBackendDescription = ""
                _state.value = LlamaState.Initialized
                Log.i(TAG, "Model unloaded!")
            }
            is LlamaState.Error -> {
                detachPressureOwner()
                Log.i(TAG, "Resetting error states...")
                _readyForSystemPrompt = false
                settingsChatSetupPending = false
                appliedSystemPrompt = null
                resetServerFirstStateLocked()
                if (nativeLoaded) {
                    stopLocalApiNative()
                    localApiCoordinator.resetState(stopService = true)
                    unload()
                    _state.value = LlamaState.Initialized
                }
                loadedModelId = null
                loadedBackend = null
                loadedBackendDescription = ""
                _mmprojLoaded = false
            }
            else -> {
                if (throwOnInvalidState) {
                    throw IllegalStateException("Cannot unload model in ${state.javaClass.simpleName}")
                }
                Log.i(TAG, "Skipping async cleanUp in ${state.javaClass.simpleName}")
            }
        }
    }

    fun cleanUp() {
        _cancelGeneration = true
        activeServerStreamJob.get()?.cancel()
        if (_nativeCallTimedOut) {
            Log.w(TAG, "Skipping native cleanup after timeout; restart the app")
            return
        }
        dispatchCleanUpGuarded(
            isMainThread = isMainThreadSafe(),
            timeoutMs = CLEANUP_TIMEOUT_MS,
            dispatcher = llamaDispatcher,
            scope = llamaScope,
            onAsyncDispatch = { reason ->
                Log.w(TAG, "cleanUp() dispatching async unload ($reason) to avoid blocking")
            },
            performCleanUp = ::performCleanUpLocked,
        )
    }

    fun destroy() {
        if (!destroyed.compareAndSet(false, true)) return
        _cancelGeneration = true
        visionPrewarmCoordinator.shutdown()
        activeServerStreamJob.get()?.cancel()
        loadedModelId = null
        synchronized(Companion) {
            LocalApiForegroundService.stop(context)
            if (_nativeCallTimedOut) {
                Log.w(TAG, "Skipping native destroy after timeout; restart the app")
                adpfHint.close()
                pressureController.shutdown()
                llamaScope.cancel()
                _state.value = LlamaState.Uninitialized
            } else {
                // Enqueue native teardown onto Companion.nativeDispatcher BEFORE
                // clearing Companion.instance so any subsequent getInstance()
                // queues its init strictly behind this unload()/shutdown().
                llamaScope.launch(NonCancellable) {
                    try {
                        adpfHint.close()
                        pressureController.shutdown()
                        loadedElasticResize = false
                        loadedMemoryBudgetMb = 0
                        loadedKvPaged = false
                        loadedDraftFamily = null
                        loadedContextSize = 0
                        loadedRequestedContextSize = 0
                        _readyForSystemPrompt = false
                        settingsChatSetupPending = false
                        appliedSystemPrompt = null
                        _mmprojLoaded = false
                        resetServerFirstStateLocked()
                        localApiCoordinator.resetState(stopService = false)
                        if (nativeLoaded) {
                            stopLocalApiNative()
                            when (_state.value) {
                                is LlamaState.Uninitialized -> {}
                                is LlamaState.Initialized -> shutdown()
                                else -> { unload(); shutdown() }
                            }
                            synchronized(dmaPaceLock) {
                                nativeLoaded = false
                            }
                        }
                    } catch (e: Throwable) {
                        Log.w(TAG, "Native teardown failed during destroy()", e)
                    } finally {
                        loadedModelId = null
                        _state.value = LlamaState.Uninitialized
                        llamaScope.cancel()
                    }
                }
            }
            if (instance === this) instance = null
        }
    }

}
