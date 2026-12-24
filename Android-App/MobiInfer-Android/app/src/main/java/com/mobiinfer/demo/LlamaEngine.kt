package com.mobiinfer.demo

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.util.Log
import androidx.annotation.Keep
import com.mobiinfer.demo.imagegen.SystemPrompts
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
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
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.nio.channels.FileLock
import java.util.TimeZone
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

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
         * Reads up to [maxBytes] from [input] in fixed chunks without allocating
         * unbounded memory. Returns `null` as soon as the stream exceeds [maxBytes].
         */
        internal fun readBoundedStreamBytes(
            input: InputStream,
            maxBytes: Int = MAX_URI_READ_BYTES,
        ): ByteArray? {
            if (maxBytes < 0) return null
            val out = ByteArrayOutputStream(minOf(maxBytes, 64 * 1024))
            val buffer = ByteArray(16 * 1024)
            var total = 0
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                if (n == 0) continue
                if (total > maxBytes - n) {
                    return null
                }
                out.write(buffer, 0, n)
                total += n
            }
            return out.toByteArray()
        }

        internal fun isMainThreadSafe(): Boolean = try {
            val mainLooper = android.os.Looper.getMainLooper()
            mainLooper != null && android.os.Looper.myLooper() === mainLooper
        } catch (_: Throwable) {
            false
        }

        /**
         * Executes [performCleanUp] without blocking Android's Main thread (preventing ANR)
         * and with a bounded wait on background threads so callers cannot hang indefinitely
         * if a native inference call is still draining on [dispatcher].
         *
         * Returns `true` if cleanup completed synchronously on the calling thread, or `false`
         * if it was dispatched asynchronously onto [scope].
         */
        internal fun dispatchCleanUpGuarded(
            isMainThread: Boolean,
            timeoutMs: Long,
            dispatcher: kotlinx.coroutines.CoroutineDispatcher,
            scope: CoroutineScope,
            onAsyncDispatch: (reason: String) -> Unit,
            performCleanUp: (throwOnInvalidState: Boolean) -> Unit,
        ): Boolean {
            if (isMainThread) {
                onAsyncDispatch("main thread")
                scope.launch(NonCancellable + dispatcher) {
                    performCleanUp(false)
                }
                return false
            }
            val cleanupClaimed = AtomicBoolean(false)
            val completed = runBlocking {
                withTimeoutOrNull(timeoutMs) {
                    withContext(dispatcher) {
                        if (cleanupClaimed.compareAndSet(false, true)) {
                            performCleanUp(true)
                        }
                        true
                    }
                }
            }
            if (completed == null) {
                if (cleanupClaimed.get()) {
                    // performCleanUp(true) already entered and ran to completion
                    // before withContext returned; never enqueue a duplicate cleanup.
                    return true
                }
                onAsyncDispatch("timeout (${timeoutMs} ms)")
                scope.launch(NonCancellable + dispatcher) {
                    if (cleanupClaimed.compareAndSet(false, true)) {
                        performCleanUp(false)
                    }
                }
                return false
            }
            return true
        }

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

        fun randomImageSeed(): Long = java.util.Random().nextInt(10_000).toLong()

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
        fun getEffectiveMemoryBudgetMb(context: Context): Int = ModelPrefsStore.getEffectiveMemoryBudgetMb(context)
        fun setMemoryBudgetMb(context: Context, value: Int) = ModelPrefsStore.setMemoryBudgetMb(context, value)

        fun getMaxContextSize(context: Context): Int =
            ModelPrefsStore.getMaxContextSize(context, getActiveBackend(), isLowVmemDevice())
        fun getContextSize(context: Context): Int =
            ModelPrefsStore.getContextSize(context, getActiveBackend(), isLowVmemDevice())
        fun setContextSize(context: Context, value: Int) =
            ModelPrefsStore.setContextSize(context, getActiveBackend(), value, isLowVmemDevice())

        fun isElasticResizeEnabled(context: Context): Boolean = ModelPrefsStore.isElasticResizeEnabled(context)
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

        // Per-file source descriptor used by [downloadFileMultiSource] / racing.
        private data class FileSource(val label: String, val url: URL)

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

        /**
         * Accumulates byte counts across the files of one download so each
         * tick reports a single overall fraction: [completedBytes] holds the
         * finalized files, and [overall] adds the bytes read so far in the
         * file currently streaming.
         */
        private class ProgressSink(
            private val context: Context,
            private val grandTotal: Long,
            private val job: kotlinx.coroutines.Job?,
            private val emit: (DownloadProgress) -> Unit,
        ) {
            fun checkCancelled() {
                if (job?.isActive == false) throw CancellationException("Download cancelled")
            }

            private var completedBytes = 0L
            private var lastSampleTime = 0L
            private var lastSampleBytes = 0L
            private var smoothedBytesPerSec = 0.0

            /**
             * Seeds the bar with bytes that are already on disk for this model.
             * It does not touch the speed sampler, so reused bytes never look
             * like a burst of throughput.
             */
            fun preset(doneBytes: Long) {
                if (doneBytes <= 0L) return
                completedBytes += doneBytes
                lastSampleTime = 0L
                overall(0L)
            }

            /** Emit an informational message at the current overall offset. */
            fun message(text: String) = emit(DownloadProgress(text, completedBytes, grandTotal))

            /** A file was already complete on disk: add it to progress, not to network speed. */
            fun fileSkipped(bytes: Long) {
                completedBytes += bytes
                lastSampleTime = 0L
                overall(0L)
            }

            /** We are resuming an on-disk `.tmp`: exclude its prefix from network speed. */
            fun resuming(resumeFrom: Long) {
                lastSampleTime = 0L
                overall(resumeFrom)
            }

            /** Emit ongoing progress: [downloadedInFile] bytes into the current file. */
            fun overall(downloadedInFile: Long) {
                val done = completedBytes + downloadedInFile
                val now = System.currentTimeMillis()
                if (lastSampleTime > 0L) {
                    val dtMs = now - lastSampleTime
                    if (dtMs > 0L) {
                        val inst = (done - lastSampleBytes).toDouble() * 1000.0 / dtMs
                        if (inst >= 0.0) {
                            smoothedBytesPerSec =
                                if (smoothedBytesPerSec <= 0.0) inst else smoothedBytesPerSec * 0.7 + inst * 0.3
                        }
                    }
                }
                lastSampleTime = now
                lastSampleBytes = done

                val pct = if (grandTotal > 0L) {
                    ((done * 100L) / grandTotal).toInt().coerceIn(0, 100)
                } else 0
                val mbPerSec = smoothedBytesPerSec / (1024.0 * 1024.0)
                val remaining = (grandTotal - done).coerceAtLeast(0L)
                val etaText = if (smoothedBytesPerSec > 1024.0) {
                    formatEta((remaining / smoothedBytesPerSec).toLong())
                } else {
                    context.getString(R.string.eta_unknown)
                }
                emit(DownloadProgress(
                    context.getString(R.string.download_overall_progress, pct, mbPerSec, etaText),
                    done,
                    grandTotal
                ))
            }

            private fun formatEta(totalSec: Long): String {
                val h = totalSec / 3600
                val m = (totalSec % 3600) / 60
                val sec = totalSec % 60
                return when {
                    h > 0 -> context.getString(R.string.eta_hours_minutes, h, m)
                    m > 0 -> context.getString(R.string.eta_minutes_seconds, m, sec)
                    else -> context.getString(R.string.eta_seconds, sec)
                }
            }

            /** Record a file that finished (or was already present) on disk. */
            fun fileFinished(actualBytes: Long) {
                completedBytes += actualBytes
                // Re-baseline the speed sampler so a skipped/completed file's
                // instantaneous byte jump isn't read as a burst of throughput.
                lastSampleTime = 0L
                overall(0L)
            }
        }

        // Racing winner state passed from header-probe goroutines to the
        // body-streaming logic. [conn] is the still-open HttpURLConnection
        // whose response headers we accepted; the loser connections are
        // disconnected before [body] is reached.
        private data class RaceWinner(
            val index: Int,
            val source: String,
            val conn: HttpURLConnection,
            val responseCode: Int,
            val contentLength: Long,
        )

        // Models the user paused/cancelled. A background download loop that
        // outlived its service (see flagDownloadStop) must never restart by
        // itself; only an explicit user "resume/start" of *that* model clears
        // its entry via resumeRequested(modelId).
        //
        // It is a set, not a single id: pausing model A and immediately
        // starting model B must not erase A's marker, otherwise A's loop keeps
        // running and the pause looks ignored.
        private val stopRequestedModels = java.util.Collections.synchronizedSet(mutableSetOf<String>())

        /** Clears the pause marker of [modelId]; call on an explicit user start. */
        fun resumeRequested(modelId: String) {
            stopRequestedModels.remove(modelId)
        }

        /**
         * Records that [modelId] was paused/cancelled by the user. The
         * download loop notices the marker between files (and during the body
         * copy) and stops instead of resuming on its own.
         */
        fun flagDownloadStop(modelId: String) {
            stopRequestedModels.add(modelId)
        }

        private fun stopRequested(modelId: String): Boolean = stopRequestedModels.contains(modelId)

        private class DownloadStoppedException(val modelId: String) :
            CancellationException("Download of $modelId stopped by the user")

        private class DownloadInterruptedException(val fileName: String) :
            java.io.InterruptedIOException("Download of $fileName interrupted by the user")

        suspend fun downloadModels(
            context: Context,
            onProgress: (DownloadProgress) -> Unit
        ) = downloadModels(context, getSelectedModel(context), onProgress)

        suspend fun downloadModels(
            context: Context,
            modelId: String,
            onProgress: (DownloadProgress) -> Unit
        ) {
            awaitBackendProbed()
            val backend = getActiveBackend()
            val model = ModelInfo.findModelFor(modelId, backend)
                ?: throw IllegalStateException("Model '$modelId' is not supported on backend $backend")
            downloadModels(context, model, onProgress)
        }

        suspend fun downloadModels(
            context: Context,
            model: ModelInfo,
            onProgress: (DownloadProgress) -> Unit
        ) = withContext(Dispatchers.IO) {
            if (model.retired) {
                throw IllegalStateException("Retired model '${model.id}' cannot be downloaded")
            }
            try {
                downloadModelsInner(context, model, onProgress)
            } catch (e: DownloadInterruptedException) {
                // The session was cancelled (paused / model deleted). Swallow
                // it so the loop unwinds as a plain "paused" instead of an
                // error; the `.tmp` files are kept so a resume continues from
                // where it stopped.
                Log.i(TAG, "Download intercepted ${e.message}; leaving .tmp for resume")
                throw CancellationException("Download of ${e.fileName} interrupted")
            }
        }

        private suspend fun downloadModelsInner(
            context: Context,
            model: ModelInfo,
            onProgress: (DownloadProgress) -> Unit
        ) = withContext(Dispatchers.IO) {
            val dir = File(modelDirFor(context, model))
            if (!dir.exists()) dir.mkdirs()
            val sharedExtra = sharedExtraBytes(context, model)
            // The denominator has to cover the bytes the bar is seeded with.
            // downloadBytes(sharedExtra) already removes the shared encoder/VAE/
            // tokenizer because they are not fetched again, but preset() puts
            // those very bytes back on the numerator - so for a second
            // checkpoint that reuses them the ratio started above 100% and the
            // bar sat at full while the model was still downloading. Count the
            // reused bytes on both sides.
            val reused = ModelStorage.installedReusedBytes(context, model, sharedExtra)
            val sink = ProgressSink(
                context, model.downloadBytes(sharedExtra) + reused,
                coroutineContext[kotlinx.coroutines.Job], onProgress
            )
            // Reused files contribute to both the numerator and denominator.
            sink.preset(reused)
            sink.checkCancelled()

            // Cross-process guard: two app processes (e.g. after the service is
            // restarted while a background download is still running) must never
            // write the same per-model directory concurrently - they would each
            // delete the other's `.tmp` and corrupt/reset the download. An OS
            // file lock on `<dir>/.download.lock` makes that exclusive.
            //
            // Within this process an abandoned-but-not-yet-unwound session
            // (paused mid socket read) holds the in-process session lock, so a
            // resume waits for it to drain instead of failing on the FileLock.
            val sessionLock = dirSessionLock(dir)
            sessionLock.lockInterruptibly()
            try {
            val lock = acquireDownloadLock(dir)
            if (lock == null) {
                Log.w(TAG, "Download already in progress for ${model.id} in another process; refusing to start")
                throw AppErrorException(AppError.DownloadLockedByOtherProcess)
            }
            try {

            val preferGlobalMirrors = ModelDownloadMirrors.shouldPreferGlobal(
                languageTag = LocaleManager.currentLanguage(context).tag,
                timeZoneId = TimeZone.getDefault().id,
            )

            // Bundle models (e.g. the 4.7 / Qwen4 Hexagon packages) are more than
            // a single gguf/mmproj pair: a hosted checksum manifest enumerates
            // every payload file. Supports ModelScope-only, HuggingFace-only, or
            // dual-source (HF + ModelScope raced via downloadFileMultiSource).
            val bundleManifest = model.bundleManifestFile
            if (bundleManifest != null) {
                val manifestSources = ModelDownloadMirrors.buildModelFileSources(
                    model = model,
                    relativePath = bundleManifest,
                    preferGlobal = preferGlobalMirrors,
                )
                if (manifestSources.isEmpty()) {
                    throw RuntimeException("Model ${model.id} has no remote repo for its bundle manifest")
                }
                val manifestRelativePath = model.expertsDirectory?.let { "$it/manifest.json" }
                val clearingLegacyManifest = hasExpertsManifestUpdate(context, model)
                downloadBundle(
                    context, dir, model, bundleManifest, preferGlobalMirrors, sink,
                    deferManifestPath = manifestRelativePath,
                    clearLegacyManifest = clearingLegacyManifest,
                )
                model.supplementalDraftSha256?.let { checksum ->
                    val draftRelPath = requireNotNull(model.draftFileName)
                    val draft = File(dir, draftRelPath)
                    val parent = requireNotNull(draft.parentFile)
                    parent.mkdirs()
                    val draftSources = ModelDownloadMirrors.buildModelFileSources(
                        model = model,
                        relativePath = draftRelPath,
                        preferGlobal = preferGlobalMirrors,
                    ).map { FileSource(it.label, URL(it.url)) }
                    if (draftSources.isEmpty()) {
                        throw RuntimeException("Model ${model.id} has no remote repo for draft $draftRelPath")
                    }
                    sink.message(draft.name)
                    downloadFileMultiSource(context, parent, draft.name, draftSources, null, sink, checksum)
                }
                sink.message(context.getString(R.string.download_all_complete))
                return@withContext
            }

            // Per file, build the *full* candidate-source list. HF + MS run
            // in parallel; directGgufUrl/directMmprojUrl, if present, are
            // registered as a third candidate. The first source to deliver
            // valid response headers wins, the others get disconnected.
            // Mirrors iOS opt-r1's MBModelDownloadHelperV2.downloadV2.
            data class FileSpec(
                val name: String,
                val sources: List<FileSource>,
                val md5: String?,
                val bytes: Long?,
                /** Save into `<models>/shared/` instead of the per-model directory. */
                val shared: Boolean = false,
            )

            val ggufSources = mutableListOf<FileSource>()
            val mmprojSources = mutableListOf<FileSource>()
            val acousticSources = mutableListOf<FileSource>()

            if (model.hasRemoteSources) {
                // HF and MS are registered independently so a model can be
                // served by just one of them (e.g. Qwen3-VL is ModelScope-only).
                // A single source is passed to downloadFileMultiSource, which
                // bypasses the race plumbing and streams directly.
                fun addRemoteSources(target: MutableList<FileSource>, remotePath: String) {
                    ModelDownloadMirrors.buildModelFileSources(
                        model = model,
                        relativePath = remotePath,
                        preferGlobal = preferGlobalMirrors,
                    ).forEach { target.add(FileSource(it.label, URL(it.url))) }
                }

                addRemoteSources(ggufSources, model.ggufRemotePath)
                if (model.isTts) {
                    model.acousticRemotePath?.let { addRemoteSources(acousticSources, it) }
                } else if (!model.isTextOnly) {
                    model.mmprojRemotePath?.let { addRemoteSources(mmprojSources, it) }
                }
            }
            if (!model.directGgufUrl.isNullOrBlank()) {
                ggufSources.add(FileSource(context.getString(R.string.source_direct), URL(model.directGgufUrl)))
            }
            if (model.isTts && !model.directAcousticUrl.isNullOrBlank()) {
                acousticSources.add(FileSource(context.getString(R.string.source_direct), URL(model.directAcousticUrl)))
            }
            if (!model.isTextOnly && !model.isTts && !model.directMmprojUrl.isNullOrBlank()) {
                mmprojSources.add(FileSource(context.getString(R.string.source_direct), URL(model.directMmprojUrl)))
            }

            if (ggufSources.isEmpty()) {
                throw RuntimeException("Model ${model.id} has no GGUF download source configured")
            }
            if (model.isTts && acousticSources.isEmpty()) {
                throw RuntimeException("Model ${model.id} has no acoustic GGUF download source configured")
            }
            if (!model.isTextOnly && !model.isTts && mmprojSources.isEmpty()) {
                throw RuntimeException("Model ${model.id} has no mmproj download source configured")
            }

            val files = mutableListOf(
                FileSpec(model.ggufFileName, ggufSources, model.ggufMd5, model.ggufBytes),
            )
            if (model.isTts && model.acousticFileName != null) {
                files.add(FileSpec(model.acousticFileName, acousticSources, model.acousticMd5, model.acousticBytes))
            }
            if (!model.isTextOnly && !model.isTts && model.mmprojFileName != null) {
                files.add(FileSpec(model.mmprojFileName, mmprojSources, model.mmprojMd5, model.mmprojBytes))
            }
            // Extra accessory files (e.g. MOSS-Image TE / VAE / tokenizer),
            // fetched across all configured remote repos (HF + ModelScope raced
            // when both exist, or single-repo fallback otherwise). They are
            // identical across checkpoints of the same family, so they go to
            // `<models>/shared/` and are fetched once: a file already installed
            // by any model is skipped here, and one left in this model's own
            // directory by an older build is adopted instead of downloaded again.
            //
            // Deferred to the end of [files]: the DiT is what the user is
            // actually waiting for, so it goes first instead of sitting behind
            // a 6 GB text encoder.
            if (model.extraFiles.isNotEmpty()) {
                for (name in model.extraFiles) {
                    if (hasExtraFile(context, name)) {
                        ModelPrefsStore.claimExtraFile(context, model, name)
                        // Already on disk: it is part of grandTotal minus
                        // sharedExtraBytes, so it adds nothing to the bar; only
                        // say so, or the user wonders where the 6 GB went.
                        sink.message(context.getString(R.string.download_file_ready, name))
                        Log.i(TAG, "$name already installed in shared/, skipping download")
                        continue
                    }
                    if (ModelStorage.adoptLegacyExtraFile(context, model, name)) {
                        sink.message(context.getString(R.string.download_file_ready, name))
                        continue
                    }
                    val srcOverride = model.extraFileSources[name]
                    val extraSources = if (srcOverride != null) {
                        ModelDownloadMirrors.buildFileSources(
                            msRepo = srcOverride.msRepo,
                            msBranch = srcOverride.msBranch,
                            hfRepo = srcOverride.hfRepo,
                            hfBranch = srcOverride.hfBranch,
                            relativePath = srcOverride.remotePath,
                            preferGlobal = preferGlobalMirrors,
                        )
                    } else {
                        ModelDownloadMirrors.buildModelFileSources(
                            model = model,
                            relativePath = name,
                            preferGlobal = preferGlobalMirrors,
                        )
                    }.map { FileSource(it.label, URL(it.url)) }
                    if (extraSources.isEmpty()) {
                        throw RuntimeException("Model ${model.id} has extraFile $name but no valid remote repo")
                    }
                    files.add(
                        FileSpec(
                            name,
                            extraSources,
                            null,
                            model.extraFileBytes[name],
                            shared = true,
                        )
                    )
                }
            }

            // Files that have to come over the wire, DiT first.
            files.sortByDescending { it.shared }

            val racedLabel = files.first().sources.joinToString("+") { it.label }
            sink.message(context.getString(R.string.download_race_start, racedLabel))

            for (file in files) {
                // Between files is the cheapest place to honour a pause: the
                // current file is finished, the rest is left untouched.
                sink.checkCancelled()
                if (stopRequested(model.id)) throw DownloadStoppedException(model.id)
                if (!file.shared) {
                    downloadFileMultiSource(
                        context, dir, file.name, file.sources, file.md5, sink, expectedBytes = file.bytes,
                    )
                    continue
                }
                ModelStorage.liveSharedDownloads.add(file.name)
                try {
                    downloadFileMultiSource(
                        context, ModelStorage.sharedExtraDir(context), file.name, file.sources, file.md5, sink,
                        expectedBytes = file.bytes,
                    )
                    ModelPrefsStore.claimExtraFile(context, model, file.name)
                } finally {
                    ModelStorage.liveSharedDownloads.remove(file.name)
                }
            }

            sink.message(context.getString(R.string.download_all_complete))
            } finally {
                releaseDownloadLock(lock)
            }
            } finally {
                // The directory lock file survives a FileLock release, so hand
                // the in-process monitor back once no session wants it.
                sessionLock.unlock()
                if (!sessionLock.hasQueuedThreads() && !sessionLock.isLocked) {
                    dirSessionLocks.remove(dir.absolutePath, sessionLock)
                }
            }
        }

        // Cross-process download lock, keyed on the per-model directory.
        // A held lock keeps its RandomAccessFile open; we store it by path so
        // release can both drop the FileLock and close the RAF (closing alone
        // would release the OS lock, but we close explicitly for tidiness).
        private val downloadLocks = ConcurrentHashMap<String, RandomAccessFile>()

        // Per-directory lock held for the lifetime of one download session.
        //
        // java.nio FileLock is per *process*: a second FileLock on the same
        // file from this process fails (OverlappingFileLockException) instead
        // of blocking, and it was caught and reported as "another process is
        // downloading". That is wrong for a session the user just paused: the
        // old loop may still be sitting in a socket read for a moment while a
        // resume starts, and the resume must wait for it rather than fail.
        // This monitor serialises sessions of this process; the file lock
        // still guards against a genuinely different process.
        private val dirSessionLocks = ConcurrentHashMap<String, java.util.concurrent.locks.ReentrantLock>()

        private fun dirSessionLock(dir: File): java.util.concurrent.locks.ReentrantLock =
            dirSessionLocks.getOrPut(dir.absolutePath) { java.util.concurrent.locks.ReentrantLock() }

        private fun acquireDownloadLock(dir: File): FileLock? {
            val key = dir.absolutePath
            val raf = try {
                RandomAccessFile(File(dir, ".download.lock"), "rw")
            } catch (e: Exception) {
                Log.w(TAG, "acquireDownloadLock: cannot open lock file: ${e.message}")
                return null
            }
            return try {
                val l = raf.channel.tryLock()
                if (l == null) {
                    raf.close()
                    null
                } else {
                    downloadLocks[key] = raf
                    l
                }
            } catch (e: Exception) {
                Log.w(TAG, "acquireDownloadLock: tryLock failed: ${e.message}")
                try { raf.close() } catch (_: Exception) {}
                null
            }
        }

        private fun releaseDownloadLock(lock: FileLock) {
            try { if (lock.isValid) lock.release() } catch (_: Exception) {}
            // Close and forget every RAF whose channel no longer holds a lock.
            val it = downloadLocks.entries.iterator()
            while (it.hasNext()) {
                val (_, raf) = it.next()
                try {
                    val held = raf.channel.tryLock()
                    if (held != null) {
                        held.release()
                        raf.close()
                        it.remove()
                    }
                } catch (_: Exception) {
                    try { raf.close() } catch (_: Exception) {}
                    it.remove()
                }
            }
        }

        /**
         * Multi-source racing download.
         *
         * Launches one HttpURLConnection GET per [sources] entry in parallel.
         * The first connection whose response headers indicate success
         * (HTTP 200/206 with positive Content-Length, or 416 with a valid
         * Content-Range matching the local `.tmp`) wins; the others are
         * disconnected immediately. The winner's body is streamed to disk
         * exactly the same way [downloadFile] does it for the single-source
         * path, including resume semantics, MD5 verification, and progress
         * reporting tagged with the winning source label.
         *
         * If every source fails before any of them produces headers, the
         * race surfaces a single combined RuntimeException to the caller.
         *
         * Mirrors iOS opt-r1's MBModelDownloadHelperV2.downloadV2 (race the
         * URLSessionDownloadTask `didReceiveResponse` callbacks). Implementing
         * this on Android uses `HttpURLConnection.responseCode` as the
         * synchronous header gate — it blocks the worker dispatcher thread
         * until the server sends the first byte of the status line, which is
         * the exact moment we want to compare for a winner.
         */
        private suspend fun downloadFileMultiSource(
            context: Context,
            dir: File,
            fileName: String,
            sources: List<FileSource>,
            expectedMd5: String?,
            sink: ProgressSink,
            expectedSha256: String? = null,
            expectedBytes: Long? = null,
        ) {
            require(sources.isNotEmpty()) { "downloadFileMultiSource: empty sources" }

            // Single source -> bypass race plumbing entirely.
            if (sources.size == 1) {
                val (label, url) = sources.first()
                downloadFile(context, dir, fileName, url, label, expectedMd5, sink, expectedSha256, expectedBytes)
                return
            }

            val targetFile = File(dir, fileName)
            val tmpFile = File(dir, "$fileName.tmp")

            // Fast path: same as downloadFile - if target already exists and
            // matches its expectation, treat as done.
            if (targetFile.exists() &&
                (expectedMd5 != null || expectedSha256 != null || expectedBytes != null)
            ) {
                sink.message(context.getString(R.string.download_verifying_existing, fileName))
                if (matchesExpectation(context, targetFile, expectedMd5, expectedSha256, expectedBytes)) {
                    sink.fileSkipped(targetFile.length())
                    sink.message(context.getString(R.string.download_file_ready, fileName))
                    Log.i(TAG, "$fileName already present and matches expectation, skipping download")
                    if (tmpFile.exists()) tmpFile.delete()
                    return
                }
                Log.w(TAG, "$fileName already present but does not match expectation; re-downloading")
                targetFile.delete()
                if (tmpFile.exists()) tmpFile.delete()
            }

            if (tmpFile.exists() &&
                DownloadCleanupHelper.shouldResetStaleTmpBeforeResume(tmpFile.length(), expectedBytes)
            ) {
                Log.w(TAG, "$fileName: stale .tmp (${tmpFile.length()} > expected $expectedBytes); resetting before resume")
                tmpFile.delete()
            }
            val resumeFrom = if (tmpFile.exists()) tmpFile.length() else 0L
            if (resumeFrom > 0) {
                sink.message(context.getString(R.string.download_resuming, fileName, (resumeFrom / (1024 * 1024)).toInt()))
                Log.i(TAG, "Resuming $fileName from $resumeFrom bytes via ${sources.size}-way race")
            } else {
                sink.message(context.getString(R.string.download_race_fetching, sources.joinToString("+") { it.label }, fileName))
                Log.i(TAG, "Race-downloading $fileName from ${sources.size} sources")
            }

            coroutineScope {
                val winnerSlot = CompletableDeferred<RaceWinner>()
                val failedCount = AtomicInteger(0)
                val saw416Reset = AtomicBoolean(false)
                val totalSources = sources.size
                val openConns = ConcurrentHashMap<Int, HttpURLConnection>()

                val jobs = sources.mapIndexed { idx, src ->
                    launch(Dispatchers.IO) {
                        var conn: HttpURLConnection? = null
                        try {
                            conn = (src.url.openConnection() as HttpURLConnection).apply {
                                connectTimeout = 10_000
                                readTimeout = 120_000
                                requestMethod = "GET"
                                instanceFollowRedirects = true
                                setRequestProperty("User-Agent", "MiniCPMV-demo/1.0")
                                if (resumeFrom > 0) {
                                    setRequestProperty("Range", "bytes=$resumeFrom-")
                                }
                            }
                            openConns[idx] = conn
                            Log.i(TAG, "race[$idx] ${src.label} -> ${src.url} start")

                            val code = conn.responseCode

                            // 416 == server thinks we already have everything.
                            // Treat as a valid winner with len=-1 so the body
                            // loop short-circuits and just finalises .tmp; otherwise
                            // delete stale/oversized .tmp so retries recover cleanly.
                            if (code == 416) {
                                val totalLen = parseContentRangeTotal(conn.getHeaderField("Content-Range"))
                                when (DownloadCleanupHelper.decideHttp416Action(tmpFile.length(), totalLen, expectedBytes)) {
                                    DownloadCleanupHelper.Range416Action.COMPLETE_AS_IS -> {
                                        if (winnerSlot.complete(RaceWinner(idx, src.label, conn!!, 416, -1L))) return@launch
                                        conn.disconnect()
                                        return@launch
                                    }
                                    DownloadCleanupHelper.Range416Action.RESET_AND_RETRY -> {
                                        val localLen = tmpFile.length()
                                        Log.w(TAG, "race[$idx] ${src.label}: HTTP 416 mismatch (local=$localLen server=$totalLen)")
                                        saw416Reset.set(true)
                                        throw RuntimeException("${src.label}: HTTP 416 mismatch (local=$localLen != server=$totalLen)")
                                    }
                                }
                            }

                            if (code !in 200..206) {
                                throw RuntimeException("${src.label}: HTTP $code")
                            }
                            val contentLen = conn.contentLengthLong
                            if (contentLen <= 0L) {
                                // Some mirrors return chunked-encoded responses
                                // without Content-Length. Still acceptable, the
                                // streaming loop just won't show a percentage.
                                Log.w(TAG, "race[$idx] ${src.label}: headers OK but no Content-Length")
                            }
                            Log.i(TAG, "race[$idx] ${src.label} headers OK: code=$code len=$contentLen")

                            if (!winnerSlot.complete(RaceWinner(idx, src.label, conn!!, code, contentLen))) {
                                // Lost the race - drop the connection so the
                                // server-side socket is closed promptly.
                                conn.disconnect()
                            }
                        } catch (e: CancellationException) {
                            conn?.disconnect()
                            throw e
                        } catch (e: Throwable) {
                            try { conn?.disconnect() } catch (_: Throwable) {}
                            val fc = failedCount.incrementAndGet()
                            Log.w(TAG, "race[$idx] ${src.label} failed (${fc}/${totalSources}): ${e.message}")
                            if (fc >= totalSources && !winnerSlot.isCompleted) {
                                winnerSlot.completeExceptionally(
                                    RuntimeException("$fileName: all $totalSources sources failed")
                                )
                            }
                        }
                    }
                }

                val winner = try {
                    winnerSlot.await()
                } catch (e: Throwable) {
                    jobs.forEach { it.cancel() }
                    openConns.values.forEach { runCatchingNonCancellation { it.disconnect() } }
                    if (e !is CancellationException && saw416Reset.get()) {
                        withContext(NonCancellable) {
                            jobs.forEach { it.join() }
                        }
                        Log.w(TAG, "$fileName: all sources failed with HTTP 416 mismatch; resetting stale .tmp")
                        tmpFile.delete()
                    }
                    throw e
                }
                sink.message(context.getString(R.string.download_race_winner, winner.source, fileName))
                Log.i(TAG, "race winner for $fileName: idx=${winner.index} source=${winner.source} code=${winner.responseCode}")

                // Cancel everyone else first so their sockets stop pulling
                // bytes before we start streaming the winner.
                jobs.forEachIndexed { idx, job ->
                    if (idx != winner.index) {
                        openConns[idx]?.disconnect()
                        job.cancel()
                    }
                }

                streamWinnerToDisk(context, winner, tmpFile, targetFile, fileName, expectedMd5, resumeFrom, sink, expectedSha256)
            }
        }

        /**
         * Streams a successful [winner] connection body into [tmpFile], then
         * promotes to [targetFile] and verifies MD5. Carries the resume
         * semantics from [downloadFile] (206 -> append, 200 -> truncate, 416
         * -> finalise as-is) so race winners are observationally equivalent
         * to single-source downloads.
         */
        private fun streamWinnerToDisk(
            context: Context,
            winner: RaceWinner,
            tmpFile: File,
            targetFile: File,
            fileName: String,
            expectedMd5: String?,
            resumeFrom: Long,
            sink: ProgressSink,
            expectedSha256: String? = null,
        ) {
            val source = winner.source
            val conn = winner.conn
            try {                if (winner.responseCode == 416) {
                    Log.i(TAG, "$fileName: server reports complete (HTTP 416 via race)")
                } else {
                    val acceptedResume = winner.responseCode == HttpURLConnection.HTTP_PARTIAL // 206
                    val effectiveStart = if (acceptedResume) resumeFrom else 0L
                    val totalSize = if (winner.contentLength > 0) winner.contentLength + effectiveStart else -1L

                    if (winner.responseCode == HttpURLConnection.HTTP_OK && resumeFrom > 0) {
                        Log.w(TAG, "$fileName: server returned 200 instead of 206; restarting from 0")
                        if (tmpFile.exists()) tmpFile.delete()
                    }
                    sink.resuming(effectiveStart)

                    conn.inputStream.use { input ->
                        FileOutputStream(tmpFile, acceptedResume && resumeFrom > 0).use { output ->
                            val buffer = ByteArray(64 * 1024)
                            var totalRead = effectiveStart
                            var lastProgressTime = 0L
                            while (true) {
                                sink.checkCancelled()
                                val read = input.read(buffer)
                                if (read == -1) break
                                sink.checkCancelled()
                                output.write(buffer, 0, read)
                                totalRead += read
                                val now = System.currentTimeMillis()
                                if (now - lastProgressTime > 500) {
                                    lastProgressTime = now
                                    if (totalSize > 0) {
                                        Log.i(TAG, "$fileName: ${totalRead * 100 / totalSize}% ($source)")
                                    }
                                    sink.overall(totalRead)
                                }
                            }
                            output.flush()
                            try {
                                output.fd.sync()
                            } catch (e: Throwable) {
                                Log.w(TAG, "fsync failed for $fileName (continuing): ${e.message}")
                            }
                        }
                    }
                }

                sink.checkCancelled()
                if (targetFile.exists()) targetFile.delete()
                if (!tmpFile.renameTo(targetFile)) {
                    tmpFile.copyTo(targetFile, overwrite = true)
                    tmpFile.delete()
                }

                verifyOrThrow(context, targetFile, source, expectedMd5, expectedSha256, sink, tmpFile)

                sink.fileFinished(targetFile.length())
                sink.message(context.getString(R.string.download_file_complete, fileName, (targetFile.length() / (1024 * 1024)).toInt()))
                Log.i(TAG, "$fileName saved to ${targetFile.absolutePath} (winner=$source)")
            } catch (e: CancellationException) {
                // Paused while copying: .tmp keeps the bytes, but the session is
                // over - surface an interrupt so the loop stops instead of
                // claiming the file is complete.
                throw DownloadInterruptedException(fileName)
            } finally {
                try { conn.disconnect() } catch (_: Throwable) {}
            }
        }

        // Downloads a single file with HTTP Range-based resume. The on-disk
        // staging file is `<fileName>.tmp`; if it already exists from a prior
        // (interrupted) attempt we re-issue the request with `Range: bytes=N-`
        // so the server only sends the missing tail. The .tmp file is
        // deliberately preserved across cancellations / process death so the
        // user can resume seamlessly the next time `downloadModels` runs.
        //
        // Server response handling:
        //   - 200 OK  : server ignored Range (or .tmp was empty) -> overwrite from 0
        //   - 206 Partial Content : append missing tail to existing .tmp
        //   - 416 Range Not Satisfiable : .tmp is already the full file -> finalize
        private fun downloadFile(
            context: Context,
            dir: File,
            fileName: String,
            url: URL,
            source: String,
            expectedMd5: String?,
            sink: ProgressSink,
            expectedSha256: String? = null,
            expectedBytes: Long? = null,
        ) {
            val targetFile = File(dir, fileName)
            val tmpFile = File(dir, "$fileName.tmp")

            // Fast path: if the file is already on disk and matches its
            // expectation (hash preferred, size otherwise), skip re-downloading.
            // Saves 500MB-1GB on app reinstall / dev iteration, and prevents a
            // partial re-download from re-fetching files that are already
            // complete (e.g. Qwen3-VL has no pinned hash, only a size).
            if (targetFile.exists() &&
                (expectedMd5 != null || expectedSha256 != null || expectedBytes != null)
            ) {
                sink.message(context.getString(R.string.download_verifying_existing_src, source, fileName))
                if (matchesExpectation(context, targetFile, expectedMd5, expectedSha256, expectedBytes)) {
                    sink.fileSkipped(targetFile.length())
                    sink.message(context.getString(R.string.download_file_ready, fileName))
                    Log.i(TAG, "$fileName already present and matches expectation, skipping download")
                    // Stale .tmp from an even older interrupted attempt - drop it.
                    if (tmpFile.exists()) tmpFile.delete()
                    return
                }
                Log.w(TAG, "$fileName already present but does not match expectation; re-downloading")
                targetFile.delete()
                // The cached .tmp (if any) belonged to a previous, mismatching
                // version; better to start clean.
                if (tmpFile.exists()) tmpFile.delete()
            }

            if (tmpFile.exists() &&
                DownloadCleanupHelper.shouldResetStaleTmpBeforeResume(tmpFile.length(), expectedBytes)
            ) {
                Log.w(TAG, "$fileName: stale .tmp (${tmpFile.length()} > expected $expectedBytes); resetting before resume")
                tmpFile.delete()
            }
            val resumeFrom = if (tmpFile.exists()) tmpFile.length() else 0L
            Log.i(TAG, "$fileName: start, tmpExists=${tmpFile.exists()} resumeFrom=$resumeFrom targetExists=${targetFile.exists()}")
            if (resumeFrom > 0) {
                val mb = resumeFrom / (1024 * 1024)
                sink.message(context.getString(R.string.download_resuming_src, source, fileName, mb.toInt()))
                Log.i(TAG, "Resuming $fileName from $resumeFrom bytes ($source: $url)")
            } else {
                sink.message(context.getString(R.string.download_fetching_file, source, fileName))
                Log.i(TAG, "Downloading $fileName from $source: $url")
            }

            val conn = (url.openConnection() as HttpURLConnection).apply {
                connectTimeout = 10000
                readTimeout = 120000
                requestMethod = "GET"
                instanceFollowRedirects = true
                setRequestProperty("User-Agent", "MiniCPMV-demo/1.0")
                if (resumeFrom > 0) {
                    setRequestProperty("Range", "bytes=$resumeFrom-")
                }
            }

            try {
                val responseCode = conn.responseCode

                // 416: server thinks we already have everything. Verify size
                // matches Content-Range total before treating .tmp as complete.
                if (responseCode == 416 /* RANGE_NOT_SATISFIABLE */) {
                    val totalLen = parseContentRangeTotal(conn.getHeaderField("Content-Range"))
                    if (DownloadCleanupHelper.decideHttp416Action(tmpFile.length(), totalLen, expectedBytes) ==
                        DownloadCleanupHelper.Range416Action.COMPLETE_AS_IS
                    ) {
                        Log.i(TAG, "$fileName: server reports complete (HTTP 416, size=$totalLen)")
                    } else {
                        // .tmp is somehow larger than server's file (different
                        // mirror? truncated download earlier?). Reset.
                        Log.w(TAG, "$fileName: HTTP 416 but local size ${tmpFile.length()} != server $totalLen; restarting")
                        tmpFile.delete()
                        throw RuntimeException(context.getString(R.string.download_416_mismatch, source))
                    }
                } else {
                    val acceptedResume = responseCode == HttpURLConnection.HTTP_PARTIAL // 206
                    val isOk = responseCode == HttpURLConnection.HTTP_OK // 200
                    if (!acceptedResume && !isOk) {
                        throw RuntimeException("$source returned $responseCode for $fileName")
                    }

                    // 200 means the server didn't honor Range - either we asked
                    // for bytes=0- (then 200/206 are equivalent), or the server
                    // doesn't support ranges. Either way, restart from 0.
                    if (isOk && resumeFrom > 0) {
                        Log.w(TAG, "$fileName: server returned 200 instead of 206; restarting from 0")
                        if (tmpFile.exists()) tmpFile.delete()
                    }

                    val effectiveStart = if (acceptedResume) resumeFrom else 0L
                    sink.resuming(effectiveStart)
                    val remaining = conn.contentLengthLong // -1 if unknown
                    val totalSize = if (remaining > 0) remaining + effectiveStart else -1L

                    conn.inputStream.use { input ->
                        // append=true only when we actually got 206 and are
                        // continuing the existing .tmp; otherwise truncate.
                        FileOutputStream(tmpFile, acceptedResume && resumeFrom > 0).use { output ->
                            val buffer = ByteArray(64 * 1024)
                            var totalRead = effectiveStart
                            var lastProgressTime = 0L

                            while (true) {
                                sink.checkCancelled()
                                val read = input.read(buffer)
                                if (read == -1) break
                                sink.checkCancelled()
                                output.write(buffer, 0, read)
                                totalRead += read

                                val now = System.currentTimeMillis()
                                if (now - lastProgressTime > 500) {
                                    lastProgressTime = now
                                    if (totalSize > 0) {
                                        Log.i(TAG, "$fileName: ${totalRead * 100 / totalSize}%")
                                    }
                                    sink.overall(totalRead)
                                }
                            }
                            output.flush()
                            // fd.sync() ensures bytes hit the storage device
                            // before we trust the .tmp size for the next
                            // resume attempt. It's cheap relative to a 1GB
                            // download but, on some Android devices/FS
                            // combinations, can throw SyncFailedException -
                            // wrap it so a fsync hiccup doesn't fail an
                            // otherwise-fine download.
                            try {
                                output.fd.sync()
                            } catch (e: Throwable) {
                                Log.w(TAG, "fsync failed for $fileName (continuing): ${e.message}")
                            }
                        }
                    }
                }

                // Promote .tmp -> final. Be defensive: another process, an OS
                // cleanup, or a 200-restart may have removed the .tmp between
                // the write and here. Never let a missing .tmp throw
                // NoSuchFileException - fall back to an already-complete target
                // if one exists, else fail with a clear message.
                sink.checkCancelled()
                if (targetFile.exists()) targetFile.delete()
                if (tmpFile.exists()) {
                    if (!tmpFile.renameTo(targetFile)) {
                        tmpFile.copyTo(targetFile, overwrite = true)
                        tmpFile.delete()
                    }
                } else if (!targetFile.exists()) {
                    // Neither .tmp nor final is present. If the server told us
                    // this was already complete (416) we cannot recover here;
                    // otherwise it's a genuine failure.
                    Log.e(TAG, "$fileName: .tmp vanished before finalize (and no final file)")
                    throw java.io.IOException("$fileName: temporary file disappeared before it could be finalized; will retry from scratch")
                } else {
                    Log.w(TAG, "$fileName: .tmp missing but final file already present; using it")
                }

                verifyOrThrow(context, targetFile, source, expectedMd5, expectedSha256, sink, tmpFile)

                sink.fileFinished(targetFile.length())
                sink.message(context.getString(R.string.download_file_complete, fileName, (targetFile.length() / (1024 * 1024)).toInt()))
                Log.i(TAG, "$fileName saved to ${targetFile.absolutePath}")
            } catch (e: CancellationException) {
                // Paused mid-file: keep the `.tmp` for a Range resume, but end
                // this session so the loop cannot promote a truncated file or
                // move on to the next one.
                throw DownloadInterruptedException(fileName)
            } finally {
                conn.disconnect()
                // Note: we deliberately do NOT delete tmpFile in catch-all -
                // a transient network error / process kill should leave the
                // partial bytes on disk so the next call can resume.
            }
        }

        // Parse the "*/<total>" suffix out of a Content-Range header.
        // Returns null if header is missing or malformed.
        private fun parseContentRangeTotal(header: String?): Long? {
            if (header.isNullOrEmpty()) return null
            val slash = header.lastIndexOf('/')
            if (slash < 0 || slash == header.length - 1) return null
            return header.substring(slash + 1).trim().toLongOrNull()
        }

        // Whether [file] matches the first non-null expectation. Callers only
        // invoke this with at least one expectation set. Hash beats size:
        // SHA-256 > MD5 > exact byte length.
        private fun matchesExpectation(
            context: Context,
            file: File,
            expectedMd5: String?,
            expectedSha256: String?,
            expectedBytes: Long?,
        ): Boolean = when {
            expectedSha256 != null -> {
                val actual = ModelStorage.computeDigest(file, "SHA-256")
                val ok = actual.equals(expectedSha256, ignoreCase = true)
                if (ok) ModelStorage.recordVerifiedSha256(context, file, actual)
                ok
            }
            expectedMd5 != null -> ModelStorage.computeMd5(file).equals(expectedMd5, ignoreCase = true)
            expectedBytes != null -> file.length() == expectedBytes
            else -> true
        }

        // Verifies [file] against whichever hash is pinned (SHA-256 preferred,
        // MD5 fallback). Deletes the file and throws on mismatch. A no-op when
        // neither hash is set.
        private fun verifyOrThrow(
            context: Context,
            file: File,
            source: String,
            expectedMd5: String?,
            expectedSha256: String?,
            sink: ProgressSink,
            tmpFile: File? = null,
        ) {
            when {
                expectedSha256 != null -> {
                    sink.message(context.getString(R.string.download_verifying_sha256, source, file.name))
                    val actual = ModelStorage.computeDigest(file, "SHA-256")
                    if (!actual.equals(expectedSha256, ignoreCase = true)) {
                        Log.e(TAG, "${file.name} SHA-256 mismatch: expected $expectedSha256, got $actual")
                        file.delete()
                        tmpFile?.let { if (it.exists()) it.delete() }
                        throw RuntimeException(
                            context.getString(R.string.download_sha256_failed, file.name, expectedSha256, actual)
                        )
                    }
                    ModelStorage.recordVerifiedSha256(context, file, actual)
                    Log.i(TAG, "${file.name} SHA-256 OK ($actual)")
                }
                expectedMd5 != null -> {
                    sink.message(context.getString(R.string.download_verifying_md5, source, file.name))
                    val actual = ModelStorage.computeMd5(file)
                    if (!actual.equals(expectedMd5, ignoreCase = true)) {
                        Log.e(TAG, "${file.name} MD5 mismatch: expected $expectedMd5, got $actual")
                        file.delete()
                        tmpFile?.let { if (it.exists()) it.delete() }
                        throw RuntimeException(
                            context.getString(R.string.download_md5_failed, file.name, expectedMd5, actual)
                        )
                    }
                    Log.i(TAG, "${file.name} MD5 OK ($actual)")
                }
            }
        }

        // Downloads every file listed by a `sha256  <relative-path>` manifest
        // Fetches a checksum manifest across configured remote repos (with
        // failover) and downloads every entry into the model directory via
        // multi-source racing, verifying each SHA-256. Used for multi-file
        // bundles (see [ModelInfo.bundleManifestFile]).
        private suspend fun downloadBundle(
            context: Context,
            dir: File,
            model: ModelInfo,
            manifestName: String,
            preferGlobalMirrors: Boolean,
            sink: ProgressSink,
            deferManifestPath: String? = null,
            clearLegacyManifest: Boolean = false,
        ) {
            val manifestSources = ModelDownloadMirrors.buildModelFileSources(
                model = model,
                relativePath = manifestName,
                preferGlobal = preferGlobalMirrors,
            )
            if (manifestSources.isEmpty()) {
                throw RuntimeException("Model ${model.id} has no remote repo for bundle manifest $manifestName")
            }
            val (winningSource, rawEntries) = ModelDownloadMirrors.fetchWithFailover(
                sources = manifestSources,
                fetcher = { source ->
                    sink.checkCancelled()
                    if (stopRequested(model.id)) throw DownloadStoppedException(model.id)
                    Log.i(TAG, "Fetching bundle manifest [${source.label}]: ${source.url}")
                    fetchChecksumManifest(URL(source.url))
                },
                onMirrorFailure = { source, err ->
                    Log.w(TAG, "Bundle manifest mirror ${source.label} failed (${err.javaClass.simpleName}): ${err.message}")
                },
            )
            Log.i(TAG, "Loaded bundle manifest (${rawEntries.size} entries) from ${winningSource.label}")
            // Always commit `<expertsDir>/manifest.json` last so a paused
            // mid-update download never leaves a mixed expert directory marked
            // ready. Delete the legacy manifest only after the remote manifest
            // fetch succeeded, so an offline Update tap preserves a runnable
            // legacy bundle.
            val entries = if (deferManifestPath != null) {
                rawEntries.filterNot { it.second == deferManifestPath } +
                    rawEntries.filter { it.second == deferManifestPath }
            } else {
                rawEntries
            }
            if (clearLegacyManifest && deferManifestPath != null) {
                val oldManifest = File(dir, deferManifestPath)
                if (oldManifest.exists() && oldManifest.delete()) {
                    ModelStorage.invalidateDigestCacheUnder(context, oldManifest)
                    Log.i(TAG, "Cleared legacy $deferManifestPath before in-place bundle update")
                }
            }
            sink.message(context.getString(R.string.download_bundle_start, entries.size, manifestName))
            entries.forEachIndexed { index, (sha256, relativePath) ->
                sink.checkCancelled()
                if (stopRequested(model.id)) throw DownloadStoppedException(model.id)
                val target = File(dir, relativePath)
                require(target.canonicalPath.startsWith(dir.canonicalPath + File.separator)) {
                    "Invalid bundle path: $relativePath"
                }
                target.parentFile?.let { if (!it.exists()) it.mkdirs() }
                val entrySources = ModelDownloadMirrors.buildModelFileSources(
                    model = model,
                    relativePath = relativePath,
                    preferGlobal = preferGlobalMirrors,
                ).map { FileSource(it.label, URL(it.url)) }
                if (entrySources.isEmpty()) {
                    throw RuntimeException("Invalid or unresolvable bundle entry path: $relativePath")
                }
                sink.message(context.getString(R.string.download_bundle_progress, index + 1, entries.size, relativePath))
                downloadFileMultiSource(
                    context,
                    target.parentFile ?: dir,
                    target.name,
                    entrySources,
                    null,
                    sink,
                    sha256,
                )
            }
        }

        // Fetches and parses a `sha256  <path>` checksum manifest. Blank lines
        // are skipped; the hash field must be 64 hex chars so a path containing
        // spaces is preserved. Returns (lowercased-hash, path) pairs.
        private fun fetchChecksumManifest(url: URL): List<Pair<String, String>> {
            val conn = (url.openConnection() as HttpURLConnection).apply {
                connectTimeout = 10_000
                readTimeout = 30_000
                requestMethod = "GET"
                instanceFollowRedirects = true
                setRequestProperty("User-Agent", "MiniCPMV-demo/1.0")
            }
            try {
                val code = conn.responseCode
                if (code != HttpURLConnection.HTTP_OK) {
                    throw RuntimeException("Checksum manifest HTTP $code: $url")
                }
                val entries = mutableListOf<Pair<String, String>>()
                conn.inputStream.bufferedReader().useLines { lines ->
                    lines.forEach { raw ->
                        val line = raw.trim()
                        if (line.isEmpty()) return@forEach
                        val parts = line.split(Regex("""\s+"""), limit = 2)
                        require(parts.size == 2 && parts[0].matches(Regex("[0-9a-fA-F]{64}"))) {
                            "Invalid checksum manifest entry"
                        }
                        val relativePath = parts[1].removePrefix("*")
                        require(relativePath.isNotBlank() && !File(relativePath).isAbsolute) {
                            "Invalid bundle path: $relativePath"
                        }
                        entries.add(parts[0].lowercase() to relativePath)
                    }
                }
                return entries
            } finally {
                conn.disconnect()
            }
        }
    }

    @Volatile
    private var _mmprojLoaded = false

    @Volatile
    private var _nativeCallTimedOut = false

    private val llamaDispatcher = nativeDispatcher
    private val llamaScope = CoroutineScope(llamaDispatcher + SupervisorJob())
    private val visionPrewarmScope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private val visionPrewarmJob = AtomicReference<Job?>(null)
    private val visionPrewarmInFlight = AtomicBoolean(false)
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
            nativePressureStep = ::nativePressureStep,
            nativePressureNotify = ::nativePressureNotify,
            nativeSetElasticCoResident = ::nativeSetElasticCoResident,
            nativePressureHandledAtMs = ::nativePressureHandledAtMs,
            nativePressureCancel = ::nativePressureCancel,
            nativeMoeStats = ::nativeMoeStats,
            pressureOwner = this,
        )
    }

    private val adpfHint: AdpfPerformanceHint = AdpfPerformanceHint.create(context)

    private class NativeCallTimeoutException(
        message: String,
        cause: Throwable,
    ) : RuntimeException(message, cause)

    /**
     * Run a blocking native call with a hard wall-clock deadline.
     *
     * The Hexagon backend can hang forever inside sched_reserve()/fastrpc_mmap
     * when the DSP rejects the memory layout (e.g. on Hexagon v73 where a
     * single mapping exceeds the 32-bit window). Without a deadline the UI
     * stays on "loading model" with no way out. A stuck FastRPC ioctl cannot
     * be cancelled, so on timeout the worker thread is left behind and the app
     * is marked unusable for inference until restarted — but the user at least
     * gets an error instead of an endless spinner.
     */
    private fun <T> withNativeTimeout(
        what: String,
        timeoutSeconds: Long,
        block: () -> T,
    ): T {
        val worker = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
            Thread(r, "native-$what").apply { isDaemon = true }
        }
        return try {
            val future = worker.submit<T> { block() }
            try {
                future.get(timeoutSeconds, java.util.concurrent.TimeUnit.SECONDS)
            } catch (e: java.util.concurrent.TimeoutException) {
                future.cancel(true)
                // The native call may still be running and cannot be interrupted.
                // Poison the engine so no later load/unload races with that worker.
                _nativeCallTimedOut = true
                throw NativeCallTimeoutException(
                    "$what timed out after ${timeoutSeconds}s. The Hexagon DSP likely " +
                    "rejected the memory layout (device may need a smaller memory budget " +
                    "or is unsupported). Please restart the app.", e)
            } catch (e: java.util.concurrent.ExecutionException) {
                throw (e.cause as? Exception) ?: e
            }
        } finally {
            worker.shutdown()
        }
    }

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

    private val _localApiPort = MutableStateFlow(0)
    val localApiPortFlow: StateFlow<Int> = _localApiPort.asStateFlow()

    private val _localApiBindHost = MutableStateFlow(ModelPrefsStore.LOCAL_API_BIND_LOOPBACK)
    val localApiBindHostFlow: StateFlow<String> = _localApiBindHost.asStateFlow()

    private val _localApiRunningInfo = MutableStateFlow(LocalApiRunningInfo())
    val localApiRunningInfoFlow: StateFlow<LocalApiRunningInfo> = _localApiRunningInfo.asStateFlow()

    // Kept strictly in memory (never persisted to SharedPreferences) so toggling
    // LAN access while the API is running preserves the session's active API key.
    @Volatile
    private var activeLocalApiKey: String = ""

    // Server-First Phase 1b state (owned by llamaDispatcher; volatiles read for fast checks).
    private val serverFirstBridge = ServerFirstChatBridge()
    private val activeServerStreamJob = AtomicReference<Job?>(null)
    private val pendingNativeImages = mutableListOf<ByteArray>()
    @Volatile
    private var internalLoopbackPort: Int = 0
    @Volatile
    private var internalLoopbackToken: String = ""
    @Volatile
    private var localApiUserExposed: Boolean = false
    @Volatile
    private var pendingSilentLoopbackDowngrade: Boolean = false
    @Volatile
    private var loadedModelIsMoe: Boolean = false
    @Volatile
    private var visionLoadedOnServer: Boolean = false
    @Volatile
    private var deferredVisionRegisteredOnServer: Boolean = false
    @Volatile
    private var hasBenchmarkRuntimeOverride: Boolean = false
    @Volatile
    private var nativeHistorySyncedWithBridge: Boolean = true
    @Volatile
    private var lastServerTurnMetrics: ServerFirstChatBridge.TurnPerformanceMetrics? = null

    fun hasActiveLocalApiKey(): Boolean = activeLocalApiKey.isNotEmpty()

    fun activeLocalApiKey(): String = activeLocalApiKey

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
            if (nativeLoaded) {
                try {
                    setDmaPaceModeNative(clamped)
                } catch (e: UnsatisfiedLinkError) {
                    Log.w(TAG, "setDmaPaceModeNative unavailable", e)
                }
            }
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
        if (nativeLoaded) {
            val raw = runCatching { nativeGetKvSnapshotStats() }.getOrNull()
            if (raw != null && raw.size >= 4) {
                return ModelPrefsStore.KvSnapshotStats(
                    totalBytes = raw[0].coerceAtLeast(0L),
                    maxBytes = raw[1].coerceAtLeast(1L),
                    entryCount = raw[2].coerceAtLeast(0L).toInt(),
                    maxEntries = raw[3].coerceAtLeast(1L).toInt()
                )
            }
        }
        return ModelPrefsStore.KvSnapshotStats(
            totalBytes = 0L,
            maxBytes = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_BYTES,
            entryCount = 0,
            maxEntries = ModelPrefsStore.DEFAULT_KV_SNAPSHOT_MAX_ENTRIES
        )
    }

    fun clearKvSnapshots(): Boolean {
        if (nativeLoaded) {
            val cleared = runCatching { nativeClearKvSnapshots() }.getOrDefault(false)
            if (cleared) {
                RuntimeLogBuffer.log("kv-snapshot", "Cleared snapshots (native)")
                return true
            }
        }
        val dir = File(context.filesDir, "kv_snapshots")
        val sysDir = File(context.cacheDir, "kvsnap")
        if (!dir.exists() && !sysDir.exists()) return true
        return runCatching {
            if (dir.exists()) {
                dir.listFiles()?.forEach { child ->
                    if (child.isFile && (child.name == "index.bin" || child.name.endsWith(".bin") || child.name.endsWith(".tmp"))) {
                        child.delete()
                    }
                }
            }
            if (sysDir.exists()) {
                sysDir.listFiles()?.forEach { child ->
                    if (child.isFile && (
                            child.name.endsWith(".kvsnap") ||
                            child.name.endsWith(".kvsnap.dft") ||
                            child.name.endsWith(".meta") ||
                            child.name.contains(".tmp")
                        )
                    ) {
                        child.delete()
                    }
                }
            }
            RuntimeLogBuffer.log("kv-snapshot", "Cleared snapshots (fallback)")
            true
        }.onFailure { Log.w(TAG, "Failed to clear KV snapshots (fallback)", it) }
            .getOrDefault(false)
    }

    private fun nativeErrorSuffix(): String {
        if (!nativeLoaded) return ""
        val detail = runCatching { lastErrorNative() }.getOrNull()?.trim().orEmpty()
        return if (detail.isNotEmpty()) ": $detail" else ""
    }

    private val probeLog by lazy { HtpProbeLog(context.noBackupFilesDir) }

    private fun formatBackendDescription(probedDesc: String, probeCrashedFallback: Boolean): String {
        if (!probeCrashedFallback) return probedDesc
        val fallbackNote = context.getString(R.string.htp_probe_crashed_fallback)
        return if (probedDesc.isNotBlank()) "$fallbackNote ($probedDesc)" else fallbackNote
    }

    init {
        llamaScope.launch {
            try {
                check(_state.value is LlamaState.Uninitialized) {
                    "Cannot load native library in ${_state.value.javaClass.simpleName}!"
                }
                _state.value = LlamaState.Initializing
                Log.i(TAG, "Loading native library...")
                Log.i(TAG, CpuFeatures.summary())

                val variant = CpuFeatures.bestGgmlCpuVariant()
                if (variant != null) {
                    try {
                        Log.i(TAG, "Pre-loading optimised ggml-cpu ($variant)")
                        System.loadLibrary("ggml-cpu-$variant")
                        Log.i(TAG, "Optimised ggml-cpu ($variant) loaded successfully")
                    } catch (e: UnsatisfiedLinkError) {
                        Log.w(TAG, "Optimised ggml-cpu-$variant not available, using baseline", e)
                    }
                }

                System.loadLibrary("mobiinfer")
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

    suspend fun loadModel(pathToModel: String, pathToMmproj: String? = null, fromApiSettings: Boolean = false) =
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
                }
                if (modelInfo.mmprojFileName != null && !modelInfo.mmprojOptionalForInference) {
                    require(pathToMmproj != null && File(pathToMmproj).canRead()) {
                        "${modelInfo.displayName} vision weights are missing or unreadable"
                    }
                }
                val elasticEnabled = isElasticResizeEnabled(context)
                val effectiveBudgetMb = getEffectiveMemoryBudgetMb(context)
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
                setEnableThinkingNative(getEnableThinking(context))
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
                visionLoadedOnServer = false
                deferredVisionRegisteredOnServer = loadedModelIsMoe &&
                    _mmprojLoaded &&
                    pathToMmproj != null &&
                    File(pathToMmproj).let { it.isFile && it.length() > 0L && it.canRead() }
                hasBenchmarkRuntimeOverride = hasBenchmarkRuntimeJson(pathToModel)
                serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = true)
                pendingNativeImages.clear()
                lastServerTurnMetrics = null
                nativeHistorySyncedWithBridge = true
                _readyForSystemPrompt = true
                settingsChatSetupPending = fromApiSettings
                _cancelGeneration = false
                setEnableThinkingNative(getEnableThinking(context))
                setSamplingTemperatureNative(getSamplingTemperature(context))
                _state.value = LlamaState.ModelReady
                attachPressureOwner()
                if (loadedModelIsMoe) {
                    ensureSilentLoopbackListenerLocked()
                }
            } catch (e: Exception) {
                Log.e(TAG, (e.message ?: "Error loading model") + "\n" + pathToModel, e)
                RuntimeLogBuffer.log("model", "Load failed (${modelInfo.id}): ${e.message}")
                CriticalLog.log("llama", "loadModel failed (${modelInfo.id}): ${e.message}")
                detachPressureOwner()
                if (e !is NativeCallTimeoutException && nativeLoaded) {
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
                _mmprojLoaded = false
                deferredVisionRegisteredOnServer = false
                _state.value = LlamaState.Error(e)
                throw e
            }
        }

    val isVisionSupported: Boolean get() = _mmprojLoaded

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

    fun setEnableThinking(enable: Boolean) {
        setEnableThinkingPref(context, enable)
        if (nativeLoaded) {
            setEnableThinkingNative(enable)
        }
        Log.i(TAG, "enable_thinking=$enable")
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
    ) {
        if (destroyed.get() || !nativeLoaded || _nativeCallTimedOut) return
        val memInfo = ActivityManager.MemoryInfo()
        val hasMemInfo = try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            if (am != null) {
                am.getMemoryInfo(memInfo)
                true
            } else {
                false
            }
        } catch (_: Throwable) {
            false
        }
        val port = internalLoopbackPort
        val token = internalLoopbackToken
        val decision = VisionPrewarmPolicy.evaluate(
            isHexagonNpuMoe = loadedModelIsMoe && getLoadedBackend()?.isHexagonNpu == true,
            hasDeferredVision = deferredVisionRegisteredOnServer,
            visionAlreadyLoaded = visionLoadedOnServer,
            inFlight = visionPrewarmInFlight.get(),
            engineReady = _state.value is LlamaState.ModelReady,
            isCallerBusy = isCallerBusy,
            isImageMode = isImageMode,
            loopbackPort = port,
            internalToken = token,
            availMemBytes = if (hasMemInfo) memInfo.availMem else -1L,
            lowMemory = hasMemInfo && memInfo.lowMemory,
        )
        if (decision is VisionPrewarmPolicy.Decision.Skip) {
            Log.d(TAG, "Vision mmproj prewarm skipped ($reason): ${decision.reason}")
            return
        }
        if (!visionPrewarmInFlight.compareAndSet(false, true)) {
            Log.d(TAG, "Vision mmproj prewarm skipped ($reason): in_flight")
            return
        }
        val expectedModelId = loadedModelId
        val job = visionPrewarmScope.launch(start = CoroutineStart.LAZY) {
            val startMs = System.currentTimeMillis()
            try {
                syncVisionTokenLimitsIfNeeded()
                val result = LocalServerChatClient.prewarmVision(
                    port = port,
                    internalToken = token,
                )
                val wallMs = (System.currentTimeMillis() - startMs).coerceAtLeast(0L)
                if (result?.isReady == true && loadedModelId == expectedModelId && deferredVisionRegisteredOnServer) {
                    visionLoadedOnServer = true
                }
                val statusLabel = result?.status ?: "error"
                val reasonSuffix = result?.reason?.takeIf { it.isNotEmpty() }?.let { " reason=$it" }.orEmpty()
                Log.i(
                    TAG,
                    "Vision mmproj prewarm ($reason): status=$statusLabel prewarmed=${result?.prewarmed ?: false} " +
                        "nativeMs=${result?.elapsedMs ?: 0L} wallMs=${wallMs}$reasonSuffix"
                )
                RuntimeLogBuffer.log(
                    "vision",
                    "Prewarm ($reason): status=$statusLabel nativeMs=${result?.elapsedMs ?: 0L} wallMs=${wallMs}$reasonSuffix"
                )
            } catch (e: CancellationException) {
                Log.d(TAG, "Vision mmproj prewarm ($reason) cancelled")
                throw e
            } catch (t: Throwable) {
                Log.w(TAG, "Vision mmproj prewarm ($reason) failed cleanly", t)
            }
        }
        job.invokeOnCompletion {
            visionPrewarmJob.compareAndSet(job, null)
            visionPrewarmInFlight.set(false)
        }
        visionPrewarmJob.set(job)
        if (destroyed.get()) {
            cancelVisionPrewarm()
            return
        }
        job.start()
    }

    private fun cancelVisionPrewarm() {
        visionPrewarmJob.getAndSet(null)?.cancel()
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

    /** Updates native thinking mode without mutating persisted SharedPreferences. */
    suspend fun setEnableThinkingTransient(enable: Boolean) = withContext(llamaDispatcher) {
        if (nativeLoaded && !_nativeCallTimedOut) {
            setEnableThinkingNative(enable)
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
    suspend fun reapplySystemPrompt(prompt: String) = withContext(llamaDispatcher) {
        require(prompt.isNotBlank()) { "Cannot process empty system prompt!" }
        val state = _state.value
        if (state is LlamaState.ModelReady) {
            _state.value = LlamaState.ProcessingSystemPrompt
        }
        try {
            processSystemPromptKeepStateNative(prompt).let { result ->
                if (result != 0) throw RuntimeException("Failed to apply system prompt: $result")
            }
            appliedSystemPrompt = prompt
            serverFirstBridge.setSystemPrompt(prompt)
        } finally {
            if (state is LlamaState.ModelReady) _state.value = LlamaState.ModelReady
        }
        Log.i(TAG, "System prompt re-applied mid-conversation")
    }

    suspend fun setSystemPrompt(prompt: String) =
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
                    RuntimeException("Failed to process system prompt: $result").also {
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

    suspend fun prefillImage(imageData: ByteArray) =
        withContext(llamaDispatcher) {
            check(_mmprojLoaded) { "Vision model not loaded!" }
            check(_state.value is LlamaState.ModelReady) {
                "Cannot prefill image in ${_state.value.javaClass.simpleName}!"
            }

            Log.i(TAG, "Prefilling image...")
            _state.value = LlamaState.PrefillingImage
            serverFirstBridge.addPendingImage(imageData)
            val skipNativePrefill = ServerFirstChatBridge.shouldUseServerFirst(
                flagEnabled = serverFirstChatEnabled,
                isHexagonNpuMoe = loadedModelIsMoe && getLoadedBackend()?.isHexagonNpu == true,
                loopbackPort = internalLoopbackPort,
                internalToken = internalLoopbackToken,
                hasBenchmarkRuntimeOverride = hasBenchmarkRuntimeOverride,
                hasPendingOrHistoryImages = true,
                visionLoadedOnServer = visionLoadedOnServer,
                hasDeferredVisionOnServer = deferredVisionRegisteredOnServer,
            )
            if (!skipNativePrefill) {
                if (loadedModelIsMoe) {
                    pendingNativeImages.add(imageData)
                }
                val result = prefillImage(imageData, imageData.size)
                if (result != 0) {
                    serverFirstBridge.clearPendingImages()
                    pendingNativeImages.clear()
                    _state.value = LlamaState.ModelReady
                    throw RuntimeException("Failed to prefill image (code: $result)")
                }
            }
            Log.i(TAG, "Image prefilled!")
            _state.value = LlamaState.ModelReady
            consumePendingPressure()
        }

    suspend fun resetPerformanceStats() = withContext(llamaDispatcher) {
        lastServerTurnMetrics = null
        resetPerformanceStatsNative()
    }

    suspend fun readVisionEncodingMs(): Long? = withContext(llamaDispatcher) {
        lastServerTurnMetrics?.let { return@withContext it.visionEncodeMs?.toLong() }
        val values = readPerformanceStatsNative()
        values.getOrNull(4)?.takeIf { it.isFinite() && it >= 0.0 }?.toLong()
    }

    data class NativePerformanceStats(
        val prefillMs: Double,
        val prefillTokens: Int,
        val decodeMs: Double,
        val decodeTokens: Int,
    )

    suspend fun readPerformanceStatsSnapshot(): NativePerformanceStats = withContext(llamaDispatcher) {
        lastServerTurnMetrics?.let { m ->
            return@withContext NativePerformanceStats(
                prefillMs = m.prefillMs,
                prefillTokens = m.prefillTokens,
                decodeMs = m.decodeMs,
                decodeTokens = m.decodeTokens,
            )
        }
        val values = readPerformanceStatsNative()
        if (values.size < 4) {
            return@withContext NativePerformanceStats(0.0, 0, 0.0, 0)
        }
        NativePerformanceStats(
            prefillMs = values[0].takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            prefillTokens = values[1].takeIf { it.isFinite() && it >= 0.0 }?.toInt() ?: 0,
            decodeMs = values[2].takeIf { it.isFinite() && it >= 0.0 } ?: 0.0,
            decodeTokens = values[3].takeIf { it.isFinite() && it >= 0.0 }?.toInt() ?: 0,
        )
    }

    suspend fun readPerformanceRates(): Pair<Double?, Double?> = withContext(llamaDispatcher) {
        lastServerTurnMetrics?.let { m ->
            return@withContext m.prefillRate to m.decodeRate
        }
        val values = readPerformanceStatsNative()
        if (values.size < 4) return@withContext null to null
        val prefillMs = values[0]
        val prefillTokens = values[1]
        val decodeMs = values[2]
        val decodeTokens = values[3]
        val prefillRate = if (prefillMs > 0.0 && prefillTokens > 0.0) prefillTokens * 1000.0 / prefillMs else null
        val decodeRate = if (decodeMs > 0.0 && decodeTokens > 0.0) decodeTokens * 1000.0 / decodeMs else null
        prefillRate to decodeRate
    }

    /** Detailed truncation reason plus actual token usage and active effective context limit. */
    suspend fun lastGenerationTruncationInfo(): ContextTruncationInfo =
        withContext(llamaDispatcher) {
            lastServerTurnMetrics?.let { m ->
                return@withContext ContextTruncationInfo(
                    reason = m.truncationReason,
                    usedTokens = m.totalContextTokens,
                    contextLimit = m.contextLimit.takeIf { it > 0 } ?: loadedContextSize,
                )
            }
            if (!wasContextTruncatedNative()) {
                return@withContext ContextTruncationInfo(TruncationReason.NONE)
            }
            val stats = try {
                readPerformanceStatsNative()
            } catch (e: CancellationException) {
                throw e
            } catch (_: Throwable) {
                null
            }
            val usedTokens = if (stats != null && stats.size >= 4) {
                stats[1].toInt().coerceAtLeast(0) + stats[3].toInt().coerceAtLeast(0)
            } else {
                0
            }
            ContextTruncationInfo(
                reason = TruncationReason.CONTEXT_LIMIT,
                usedTokens = usedTokens,
                contextLimit = loadedContextSize,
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
     * family clip (46 / 460 / 461).  Earlier models share the same image
     * code path but the iOS demo also restricts video understanding to
     * V-4.6 because the perceiver token count + extended `n_ctx=8192`
     * combine to make multi-frame prefill cheap enough to be usable.
     * The Android backend mirrors that gate by reading
     * mtmd_get_minicpmv_version() back through getMinicpmvVersionNative.
     */
    val isVideoUnderstandingSupported: Boolean
        get() {
            if (!_mmprojLoaded) return false
            val v = try { getMinicpmvVersionNative() } catch (_: Throwable) { 0 }
            return v == 46 || v == 460 || v == 461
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
    ) = withContext(llamaDispatcher) {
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
            if (needSliceOverride) {
                Log.i(TAG, "Temporarily forcing image_max_slice_nums=1 for video frames")
                setImageMaxSliceNumsNative(1)
            }
            for ((idx, frame) in frames.withIndex()) {
                val rc = prefillImage(frame, frame.size)
                if (rc != 0) {
                    throw RuntimeException(
                        "Failed to prefill video frame ${idx + 1}/${frames.size} (code: $rc)"
                    )
                }
                onProgress(idx + 1, frames.size)
            }
            Log.i(TAG, "Video frames prefilled successfully")
        } finally {
            if (needSliceOverride) {
                Log.i(TAG, "Restoring image_max_slice_nums=$savedSliceCap after video")
                setImageMaxSliceNumsNative(savedSliceCap)
            }
            _state.value = LlamaState.ModelReady
            runCatchingNonCancellation { consumePendingPressure() }
            try {
                consumePendingSilentLoopbackDowngradeLocked()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Deferred silent loopback downgrade after video prefill failed", e)
            }
        }
    }

    suspend fun clearContext() =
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
            serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = false)
            pendingNativeImages.clear()
            lastServerTurnMetrics = null
            nativeHistorySyncedWithBridge = true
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
    private fun applySystemPromptLocked(prompt: String, toolEnabled: Boolean) {
        fullReset()
        appliedSystemPrompt = null
        serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = true)
        pendingNativeImages.clear()
        lastServerTurnMetrics = null
        nativeHistorySyncedWithBridge = true
        val template = try {
            chatTemplateNative()?.takeIf { it.isNotBlank() }
        } catch (_: Exception) {
            null
        }
        val schemasJson = if (SystemPrompts.templateSupportsTools(template)) {
            SystemPrompts.toolSchemasJson(toolEnabled)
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

    suspend fun resetContextWithSystemPrompt(prompt: String, toolEnabled: Boolean) =
        withContext(llamaDispatcher) {
            check(isReady) {
                "Cannot reset context in ${_state.value.javaClass.simpleName}"
            }
            _readyForSystemPrompt = false
            _state.value = LlamaState.ProcessingSystemPrompt
            try {
                applySystemPromptLocked(prompt, toolEnabled)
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
    ) =
        withContext(llamaDispatcher) {
            check(isReady) {
                "Cannot restore conversation in ${_state.value.javaClass.simpleName}"
            }
            _readyForSystemPrompt = false
            _state.value = LlamaState.ProcessingSystemPrompt
            try {
                if (systemPrompt != null) {
                    applySystemPromptLocked(systemPrompt, toolEnabled)
                } else {
                    fullReset()
                    appliedSystemPrompt = null
                }
                // MoeRuntime::restore() clears impl->messages before replaying
                // turns, so prepend the active system message when non-blank to
                // keep native fallback history in sync with ServerFirstChatBridge.
                val turnsToRestore = if (!systemPrompt.isNullOrBlank() &&
                    turns.none { it.role == "system" }
                ) {
                    listOf(ChatHistoryTurn(role = "system", text = systemPrompt)) + turns
                } else {
                    turns
                }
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
    suspend fun restoreConversation(turns: List<ChatHistoryTurn>) = withContext(llamaDispatcher) {
        check(isReady) {
            "Cannot restore conversation in ${_state.value.javaClass.simpleName}"
        }
        restoreTurnsLocked(turns)
        consumePendingPressure()
    }

    private fun restoreTurnsLocked(turns: List<ChatHistoryTurn>) {
        val roles = ArrayList<String>(turns.size)
        val texts = ArrayList<String>(turns.size)
        val counts = IntArray(turns.size)
        val images = ArrayList<ByteArray>()
        val bridgeRestore = ArrayList<Pair<ChatHistoryTurn, List<ByteArray>>>(turns.size)
        turns.forEachIndexed { index, turn ->
            roles.add(turn.role)
            texts.add(turn.text)
            val turnImages = ArrayList<ByteArray>()
            var attached = 0
            for (uriString in turn.imageUris) {
                val bytes = readUriBytes(uriString)
                if (bytes != null) {
                    images.add(bytes)
                    turnImages.add(bytes)
                    attached++
                } else {
                    Log.w(TAG, "restoreConversation: image URI no longer readable, skipping: $uriString")
                }
            }
            counts[index] = attached
            bridgeRestore.add(turn to turnImages)
        }
        val result = restoreHistory(
            roles.toTypedArray(),
            texts.toTypedArray(),
            counts,
            images.toTypedArray()
        )
        if (result != 0) {
            throw IllegalStateException("Failed to restore conversation (code: $result)")
        }
        serverFirstBridge.restoreTurns(bridgeRestore)
        pendingNativeImages.clear()
        lastServerTurnMetrics = null
        nativeHistorySyncedWithBridge = true
        Log.i(TAG, "Restored conversation: ${turns.size} turns, ${images.size} images")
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

    private fun hasBenchmarkRuntimeJson(modelPath: String): Boolean {
        val modelDir = File(modelPath).parentFile ?: return false
        val rtFile = File(modelDir, "runtime.json")
        if (!rtFile.isFile || !rtFile.canRead() || rtFile.length() > 256L * 1024L) {
            return false
        }
        return try {
            ServerFirstChatBridge.hasBenchmarkRuntimeOverrideKeys(rtFile.readText(Charsets.UTF_8))
        } catch (_: Exception) {
            false
        }
    }

    private fun ensureSilentLoopbackListenerLocked(): Int {
        if (!nativeLoaded || _nativeCallTimedOut || !loadedModelIsMoe || getLoadedBackend()?.isHexagonNpu != true) {
            return 0
        }
        val token = try {
            localApiInternalTokenNative().trim()
        } catch (e: Exception) {
            Log.w(TAG, "Failed to fetch internal loopback token", e)
            ""
        }
        if (token.isEmpty()) return 0
        internalLoopbackToken = token

        if (localApiUserExposed) {
            val existingPort = try { localApiPortNative() } catch (_: Exception) { 0 }
            if (existingPort > 0) {
                internalLoopbackPort = existingPort
                return existingPort
            }
        }

        val preferredPort = getLocalApiPort(context).takeIf { isValidLocalApiPort(it) } ?: DEFAULT_LOCAL_API_PORT
        var boundPort = try {
            rebindLocalApiNative(ModelPrefsStore.LOCAL_API_BIND_LOOPBACK, preferredPort, token)
        } catch (e: Exception) {
            Log.w(TAG, "Silent loopback bind failed on preferred port $preferredPort", e)
            0
        }
        if (boundPort <= 0) {
            boundPort = try {
                rebindLocalApiNative(ModelPrefsStore.LOCAL_API_BIND_LOOPBACK, 0, token)
            } catch (e: Exception) {
                Log.w(TAG, "Silent loopback bind failed on ephemeral port 0", e)
                0
            }
        }
        if (boundPort > 0) {
            internalLoopbackPort = boundPort
            localApiUserExposed = false
            pendingSilentLoopbackDowngrade = false
            activeLocalApiKey = ""
            _localApiPort.value = 0
            _localApiBindHost.value = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
            _localApiRunningInfo.value = LocalApiLifecyclePolicy.hiddenRunningInfo(boundPort)
            Log.i(TAG, "Silent loopback listener ready on http://127.0.0.1:$boundPort/v1 (internal-only)")
            RuntimeLogBuffer.log("local-api", "Internal loopback ready on 127.0.0.1:$boundPort (silent)")
        } else {
            internalLoopbackPort = 0
        }
        return boundPort
    }

    /**
     * Applies any deferred silent-loopback downgrade requested via [stopLocalApi]
     * while an in-app turn was actively generating. Must be called on
     * [llamaDispatcher] after `_state.value` has transitioned out of busy state.
     */
    private fun consumePendingSilentLoopbackDowngradeLocked() {
        val action = LocalApiLifecyclePolicy.resolvePostGenerationAction(
            pendingSilentLoopbackDowngrade = pendingSilentLoopbackDowngrade,
            localApiUserExposed = localApiUserExposed,
            nativeLoaded = nativeLoaded,
            nativeCallTimedOut = _nativeCallTimedOut,
            state = _state.value,
            loadedModelId = loadedModelId,
            loadedModelIsMoe = loadedModelIsMoe,
            isHexagonNpu = getLoadedBackend()?.isHexagonNpu == true,
        )
        pendingSilentLoopbackDowngrade = false
        when (action) {
            LocalApiLifecyclePolicy.PostGenerationAction.NONE -> return
            LocalApiLifecyclePolicy.PostGenerationAction.APPLY_SILENT_LOOPBACK_DOWNGRADE -> {
                val silentPort = ensureSilentLoopbackListenerLocked()
                if (silentPort > 0) {
                    RuntimeLogBuffer.log(
                        "local-api",
                        "Applied deferred silent loopback downgrade on 127.0.0.1:$silentPort"
                    )
                } else {
                    runCatching { stopLocalApiNative() }
                        .onFailure { Log.w(TAG, "Deferred stopLocalApiNative fallback failed", it) }
                    resetLocalApiState(stopService = false)
                }
            }
            LocalApiLifecyclePolicy.PostGenerationAction.TEARDOWN_LISTENER -> {
                runCatching { stopLocalApiNative() }
                    .onFailure { Log.w(TAG, "Deferred stopLocalApiNative teardown failed", it) }
                resetLocalApiState(stopService = false)
                RuntimeLogBuffer.log(
                    "local-api",
                    "Tore down deferred Local API listener after non-ready turn end"
                )
            }
        }
    }

    private fun restoreListenerAfterVisionReloadLocked() {
        if (!nativeLoaded || _nativeCallTimedOut || !loadedModelIsMoe || getLoadedBackend()?.isHexagonNpu != true) {
            return
        }
        if (localApiUserExposed) {
            val prevHost = _localApiBindHost.value
            val prevPort = _localApiPort.value.takeIf { isValidLocalApiPort(it) } ?: getLocalApiPort(context)
            val lanEnabled = prevHost == ModelPrefsStore.LOCAL_API_BIND_LAN
            // rebindLocalApiOnDispatcher() already falls back to ensureSilentLoopbackListenerLocked() on failure.
            rebindLocalApiOnDispatcher(lanEnabled, prevPort, activeLocalApiKey)
        } else {
            ensureSilentLoopbackListenerLocked()
        }
    }

    private fun syncBridgeHistoryToNativeLocked() {
        val textTurns = serverFirstBridge.snapshotTextTurnsForNativeSync()
        if (textTurns.isEmpty()) {
            nativeHistorySyncedWithBridge = true
            return
        }
        val roles = Array(textTurns.size) { textTurns[it].first }
        val texts = Array(textTurns.size) { textTurns[it].second }
        val counts = IntArray(textTurns.size) { 0 }
        val rc = restoreHistory(roles, texts, counts, emptyArray())
        if (rc != 0) {
            Log.w(TAG, "Failed to sync bridge text history back to native (code=$rc)")
        } else {
            nativeHistorySyncedWithBridge = true
        }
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

    fun sendUserPrompt(
        message: String,
        predictLength: Int = AUTO_PREDICT_LENGTH
    ): Flow<String> = flow {
        require(message.isNotEmpty()) { "User prompt must not be empty!" }
        check(_state.value is LlamaState.ModelReady) {
            "User prompt discarded due to: ${_state.value.javaClass.simpleName}"
        }

        val activeContextSize = loadedContextSize.takeIf { it > 0 } ?: getContextSize(context)
        val effectivePredictLength = ServerFirstChatBridge.resolveChatMaxTokens(
            contextSize = activeContextSize,
            explicitPredictLength = predictLength.takeIf { it > 0 },
        )

        val hasAnyImages = serverFirstBridge.hasAnyImagesInConversation()
        if (hasAnyImages) {
            syncVisionTokenLimitsIfNeeded()
        }
        val useServerFirst = ServerFirstChatBridge.shouldUseServerFirst(
            flagEnabled = serverFirstChatEnabled,
            isHexagonNpuMoe = loadedModelIsMoe && getLoadedBackend()?.isHexagonNpu == true,
            loopbackPort = internalLoopbackPort,
            internalToken = internalLoopbackToken,
            hasBenchmarkRuntimeOverride = hasBenchmarkRuntimeOverride,
            hasPendingOrHistoryImages = hasAnyImages,
            visionLoadedOnServer = visionLoadedOnServer,
            hasDeferredVisionOnServer = deferredVisionRegisteredOnServer,
        )

        if (useServerFirst) {
            val port = internalLoopbackPort
            val token = internalLoopbackToken
            val modelId = loadedModelId ?: getSelectedModel(context).id
            val (request, userMessage) = serverFirstBridge.buildTurnRequest(
                modelId = modelId,
                userText = message,
                maxTokens = effectivePredictLength,
                enableThinking = getEnableThinking(context),
                temperature = getSamplingTemperature(context),
                consumePendingImages = true,
            )
            pendingNativeImages.clear()
            val formatter = ServerFirstChatBridge.StreamChunkFormatter()
            val completedRef = AtomicReference<LocalServerChatClient.StreamEvent.Completed?>(null)
            try {
                pressureController.onInferenceStarted()
                adpfHint.beginInference()
                _cancelGeneration = false
                _prefillProgress.value = null
                _readyForSystemPrompt = false
                lastServerTurnMetrics = null
                _state.value = LlamaState.Generating
                Log.i(TAG, "Streaming user prompt via loopback LocalServerChatClient (127.0.0.1:$port)")

                generateViaLocalServer(port, token, request, formatter, completedRef).collect { chunk ->
                    if (hasAnyImages && !visionLoadedOnServer) {
                        visionLoadedOnServer = true
                    }
                    adpfHint.onInferenceProgress()
                    if (_cancelGeneration) {
                        throw CancellationException("Generation cancelled")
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
                if (completed != null) {
                    lastServerTurnMetrics = ServerFirstChatBridge.toPerformanceMetrics(
                        completed = completed,
                        requestedMaxTokens = effectivePredictLength,
                        contextLimit = activeContextSize,
                    )
                }
                serverFirstBridge.commitTurn(
                    userMessage = userMessage,
                    assistantContent = formatter.accumulatedContent(),
                    toolCalls = completed?.toolCalls.orEmpty(),
                )
                nativeHistorySyncedWithBridge = false
                _state.value = LlamaState.ModelReady
            } catch (e: CancellationException) {
                Log.i(TAG, "Loopback SSE generation cancelled.")
                serverFirstBridge.commitTurn(
                    userMessage = userMessage,
                    assistantContent = formatter.accumulatedContent(),
                )
                nativeHistorySyncedWithBridge = false
                _state.value = LlamaState.ModelReady
                throw e
            } catch (e: Exception) {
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
                consumePendingSilentLoopbackDowngradeLocked()
            }
            return@flow
        }

        // Legacy JNI path (non-NPU Vulkan/CPU, video, benchmark runtime.json, or fallback vision reload).
        val needsVisionReloadRestore = hasAnyImages && !visionLoadedOnServer
        val (_, jniUserMessage) = serverFirstBridge.buildTurnRequest(
            modelId = loadedModelId ?: getSelectedModel(context).id,
            userText = message,
            maxTokens = effectivePredictLength,
            enableThinking = getEnableThinking(context),
            temperature = getSamplingTemperature(context),
            consumePendingImages = true,
        )
        val jniReplyBuf = StringBuilder()
        try {
            pressureController.onInferenceStarted()
            adpfHint.beginInference()
            _cancelGeneration = false
            _prefillProgress.value = null
            lastServerTurnMetrics = null
            Log.i(TAG, "Sending user prompt...")
            _readyForSystemPrompt = false
            _state.value = LlamaState.ProcessingUserPrompt

            if (loadedModelIsMoe && !nativeHistorySyncedWithBridge && serverFirstBridge.hasCommittedTurns()) {
                syncBridgeHistoryToNativeLocked()
                for (imgBytes in pendingNativeImages) {
                    prefillImage(imgBytes, imgBytes.size)
                }
            }
            pendingNativeImages.clear()

            processUserPrompt(message, effectivePredictLength).let { result ->
                if (result != 0) {
                    Log.e(TAG, "Failed to process user prompt: $result")
                    throw IllegalStateException("Failed to process user prompt (code: $result)")
                }
            }

            Log.i(TAG, "User prompt processed. Generating assistant prompt...")
            _state.value = LlamaState.Generating
            while (!_cancelGeneration) {
                generateNextToken()?.let { utf8token ->
                    adpfHint.onInferenceProgress()
                    if (utf8token.isNotEmpty()) {
                        if (_prefillProgress.value != null) {
                            _prefillProgress.value = null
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
            serverFirstBridge.commitTurn(jniUserMessage, jniReplyBuf.toString())
            nativeHistorySyncedWithBridge = true
            _state.value = LlamaState.ModelReady
            if (needsVisionReloadRestore && loadedModelIsMoe) {
                visionLoadedOnServer = true
                restoreListenerAfterVisionReloadLocked()
            }
        } catch (e: CancellationException) {
            Log.i(TAG, "Assistant generation's flow collection cancelled.")
            nativeCancelGeneration()
            serverFirstBridge.commitTurn(jniUserMessage, jniReplyBuf.toString())
            nativeHistorySyncedWithBridge = true
            _state.value = LlamaState.ModelReady
            if (needsVisionReloadRestore && loadedModelIsMoe) {
                visionLoadedOnServer = true
                restoreListenerAfterVisionReloadLocked()
            }
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Error during generation!", e)
            CriticalLog.log("llama", "generation failed (model=$loadedModelId): ${e.message}")
            try {
                nativeCancelGeneration()
            } catch (_: Throwable) {
            }
            _state.value = LlamaState.Error(e)
            throw e
        } finally {
            adpfHint.endInference()
            _prefillProgress.value = null
            pressureController.onInferenceFinished()
            consumePendingSilentLoopbackDowngradeLocked()
        }
    }.flowOn(llamaDispatcher)

    fun cancelGeneration() {
        _cancelGeneration = true
        activeServerStreamJob.get()?.cancel()
    }

    /** True while a model is resident in memory (loading/generating excluded). */
    val isModelLoaded: Boolean
        get() = _state.value is LlamaState.ModelReady

    val currentLoadedContextSize: Int
        get() = loadedContextSize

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

    suspend fun prepareLocalApiModel(model: ModelInfo) = withContext(llamaDispatcher) {
        check(getSelectedModel(context).id == model.id)
        val reloadPending = consumeRuntimeReloadPending(context)
        val configStale = ServerFirstChatBridge.needsRuntimeConfigReload(
            isModelReady = isReady,
            loadedContextSize = getLoadedContextSize(),
            desiredContextSize = getContextSize(context),
            loadedElasticResize = getLoadedElasticResize(),
            desiredElasticResize = isElasticResizeEnabled(context),
            loadedMemoryBudgetMb = getLoadedMemoryBudgetMb(),
            desiredMemoryBudgetMb = getEffectiveMemoryBudgetMb(context),
            loadedRequestedContextSize = getLoadedRequestedContextSize(),
        )
        if (isReady && loadedModelId == model.id && !reloadPending && !configStale) return@withContext
        if (isReady || _state.value is LlamaState.Error) unloadModelInner()
        val mmproj = resolveEffectiveMmprojPath(context, model)
        loadModel(modelPath(context), mmproj, fromApiSettings = true)
    }

    suspend fun startLocalApi(
        port: Int = DEFAULT_LOCAL_API_PORT,
        key: String = "",
        lanEnabled: Boolean = false
    ): Int =
        withContext(llamaDispatcher) {
            if (!isValidLocalApiPort(port)) return@withContext LOCAL_API_ERR_INVALID_PORT
            check(isReady && !_nativeCallTimedOut)
            if (loadedModelId != getSelectedModel(context).id || getLoadedBackend()?.isHexagonNpu != true) {
                return@withContext LOCAL_API_ERR_UNSUPPORTED
            }
            val trimmedKey = key.trim()
            val bindHost = localApiBindHost(lanEnabled)
            // Zero-reload listener upgrade from silent internal 127.0.0.1 to user-exposed endpoint.
            val boundPort = rebindLocalApiNative(bindHost, port, trimmedKey)
            if (boundPort > 0) {
                localApiUserExposed = true
                pendingSilentLoopbackDowngrade = false
                activeLocalApiKey = trimmedKey
                internalLoopbackPort = boundPort
                internalLoopbackToken = try { localApiInternalTokenNative().trim() } catch (_: Exception) { internalLoopbackToken }
                publishLocalApiRunningState(boundPort, bindHost)
                RuntimeLogBuffer.log(
                    "local-api",
                    "Listening on http://$bindHost:$boundPort/v1 (lan=$lanEnabled, auth=${trimmedKey.isNotEmpty()})"
                )
            } else {
                localApiUserExposed = false
                resetLocalApiState(stopService = true)
                if (loadedModelIsMoe) {
                    ensureSilentLoopbackListenerLocked()
                }
                RuntimeLogBuffer.log("local-api", "Start failed on $bindHost:$port (code=$boundPort)")
            }
            boundPort
        }

    /**
     * Zero-reload listener rebind: stops only the HTTP socket and re-binds
     * ([lanEnabled], [port], [key]) while keeping the loaded model, MoE
     * weights, and KV cache untouched in RAM.
     */
    suspend fun rebindLocalApi(
        lanEnabled: Boolean,
        port: Int = _localApiPort.value.takeIf { it > 0 } ?: DEFAULT_LOCAL_API_PORT,
        key: String = activeLocalApiKey,
    ): Int =
        withContext(llamaDispatcher) {
            rebindLocalApiOnDispatcher(lanEnabled = lanEnabled, port = port, key = key)
        }

    private fun rebindLocalApiOnDispatcher(
        lanEnabled: Boolean,
        port: Int,
        key: String,
    ): Int {
        when (
            LocalApiLifecyclePolicy.resolveRebindAction(
                portValid = isValidLocalApiPort(port),
                nativeLoaded = nativeLoaded,
                nativeCallTimedOut = _nativeCallTimedOut,
                state = _state.value,
                loadedModelId = loadedModelId,
                selectedModelId = getSelectedModel(context).id,
                isHexagonNpu = getLoadedBackend()?.isHexagonNpu == true,
            )
        ) {
            LocalApiLifecyclePolicy.RebindAction.INVALID_PORT -> return LOCAL_API_ERR_INVALID_PORT
            LocalApiLifecyclePolicy.RebindAction.NOT_READY -> return 0
            LocalApiLifecyclePolicy.RebindAction.UNSUPPORTED -> return LOCAL_API_ERR_UNSUPPORTED
            LocalApiLifecyclePolicy.RebindAction.ALLOW_REBIND -> Unit
        }
        val trimmedKey = key.trim()
        val bindHost = localApiBindHost(lanEnabled)
        val boundPort = rebindLocalApiNative(bindHost, port, trimmedKey)
        if (boundPort > 0) {
            localApiUserExposed = true
            pendingSilentLoopbackDowngrade = false
            activeLocalApiKey = trimmedKey
            internalLoopbackPort = boundPort
            internalLoopbackToken = try { localApiInternalTokenNative().trim() } catch (_: Exception) { internalLoopbackToken }
            publishLocalApiRunningState(boundPort, bindHost)
            RuntimeLogBuffer.log(
                "local-api",
                "Rebound on http://$bindHost:$boundPort/v1 (lan=$lanEnabled, auth=${trimmedKey.isNotEmpty()})"
            )
        } else {
            localApiUserExposed = false
            resetLocalApiState(stopService = true)
            if (loadedModelIsMoe) {
                ensureSilentLoopbackListenerLocked()
            }
            RuntimeLogBuffer.log("local-api", "Rebind failed on $bindHost:$port (code=$boundPort)")
        }
        return boundPort
    }

    suspend fun restartLocalApiForLanChange(lanEnabled: Boolean): Int =
        withContext(llamaDispatcher) {
            if (!nativeLoaded || _nativeCallTimedOut || !localApiUserExposed) return@withContext 0
            val currentPort = localApiPortNative()
            if (currentPort <= 0) {
                localApiUserExposed = false
                resetLocalApiState(stopService = true)
                return@withContext 0
            }
            rebindLocalApiOnDispatcher(
                lanEnabled = lanEnabled,
                port = currentPort,
                key = activeLocalApiKey,
            )
        }

    suspend fun localApiInternalToken(): String = withContext(llamaDispatcher) {
        if (!nativeLoaded || _nativeCallTimedOut) "" else localApiInternalTokenNative()
    }

    /**
     * Reads a lightweight atomic/ring-buffer telemetry snapshot from native C++
     * on [Dispatchers.IO] without touching [llamaDispatcher] or inference locks.
     */
    suspend fun getLocalApiTelemetry(): LocalApiTelemetrySnapshot = withContext(Dispatchers.IO) {
        if (!nativeLoaded || _nativeCallTimedOut) {
            return@withContext LocalApiTelemetrySnapshot.EMPTY
        }
        try {
            LocalApiTelemetry.parseJson(getLocalApiTelemetryJsonNative())
        } catch (e: Exception) {
            Log.w(TAG, "Failed to read Local API telemetry: ${e.message}")
            LocalApiTelemetrySnapshot.EMPTY
        }
    }

    /**
     * Clears cumulative Local API telemetry counters and the 16-entry in-memory
     * request history without interrupting active requests or server uptime.
     */
    suspend fun resetLocalApiTelemetry() = withContext(Dispatchers.IO) {
        if (!nativeLoaded || _nativeCallTimedOut) return@withContext
        try {
            resetLocalApiTelemetryNative()
        } catch (e: Exception) {
            Log.w(TAG, "Failed to reset Local API telemetry: ${e.message}")
        }
    }

    private fun computeDisplayUrl(port: Int, bindHost: String): String {
        if (port <= 0) return ""
        val lanEnabled = bindHost == ModelPrefsStore.LOCAL_API_BIND_LAN
        return if (lanEnabled) {
            LocalNetworkAddress.findLanIpv4Address()
                ?.let { LocalNetworkAddress.formatLanEndpoint(it, port) }
                ?: LocalNetworkAddress.formatLoopbackEndpoint(port)
        } else {
            LocalNetworkAddress.formatLoopbackEndpoint(port)
        }
    }

    private fun publishLocalApiRunningState(port: Int, bindHost: String) {
        val normalizedHost = if (bindHost == ModelPrefsStore.LOCAL_API_BIND_LAN) {
            ModelPrefsStore.LOCAL_API_BIND_LAN
        } else {
            ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        }
        val lanEnabled = normalizedHost == ModelPrefsStore.LOCAL_API_BIND_LAN
        val endpoint = computeDisplayUrl(port, normalizedHost)
        _localApiBindHost.value = normalizedHost
        _localApiPort.value = port
        _localApiRunningInfo.value = LocalApiRunningInfo(
            port = port,
            bindHost = normalizedHost,
            lanEnabled = lanEnabled,
            displayUrl = endpoint,
            exposed = true,
            externalBusy = false,
        )
        syncLocalApiService(port, normalizedHost, endpoint)
    }

    private fun resetLocalApiState(stopService: Boolean) {
        activeLocalApiKey = ""
        localApiUserExposed = false
        pendingSilentLoopbackDowngrade = false
        internalLoopbackPort = 0
        internalLoopbackToken = ""
        _localApiBindHost.value = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        _localApiPort.value = 0
        _localApiRunningInfo.value = LocalApiRunningInfo()
        if (stopService) {
            LocalApiForegroundService.stop(context)
        }
    }

    /**
     * Re-asserts [LocalApiForegroundService] from the UI/main thread if the
     * user-facing Local API is currently exposed (for example, after granting
     * `POST_NOTIFICATIONS` on Android 13+ or returning to foreground after a
     * background-restricted start). Never starts the service for silent
     * internal loopback listeners.
     */
    fun refreshLocalApiForegroundService(force: Boolean = true) {
        if (!force && LocalApiForegroundService.isForegroundActive) return
        val info = _localApiRunningInfo.value
        val model = resolveLoadedOrSelectedModel(context)
        val modelId = loadedModelId ?: model.id
        val transition = LocalApiForegroundPolicy.resolveTransition(
            LocalApiForegroundPolicy.Snapshot(
                userExposed = info.exposed,
                port = info.port,
                bindHost = info.bindHost,
                endpoint = info.displayUrl,
                modelId = modelId,
                modelName = model.displayName,
            )
        )
        if (transition is LocalApiForegroundPolicy.Transition.StartOrUpdate) {
            LocalApiForegroundService.start(
                context = context,
                port = transition.port,
                endpoint = transition.endpoint,
                modelId = transition.modelId,
                modelName = transition.modelName,
                lanEnabled = transition.lanEnabled,
            )
        }
    }

    private fun syncLocalApiService(
        port: Int,
        bindHost: String,
        endpointOverride: String? = null,
    ) {
        val endpoint = endpointOverride ?: computeDisplayUrl(port, bindHost)
        val model = resolveLoadedOrSelectedModel(context)
        val modelId = loadedModelId ?: model.id
        when (
            val transition = LocalApiForegroundPolicy.resolveTransition(
                LocalApiForegroundPolicy.Snapshot(
                    userExposed = localApiUserExposed,
                    port = port,
                    bindHost = bindHost,
                    endpoint = endpoint,
                    modelId = modelId,
                    modelName = model.displayName,
                )
            )
        ) {
            is LocalApiForegroundPolicy.Transition.Stop -> {
                LocalApiForegroundService.stop(context)
            }
            is LocalApiForegroundPolicy.Transition.StartOrUpdate -> {
                LocalApiForegroundService.start(
                    context = context,
                    port = transition.port,
                    endpoint = transition.endpoint,
                    modelId = transition.modelId,
                    modelName = transition.modelName,
                    lanEnabled = transition.lanEnabled,
                )
            }
        }
    }

    suspend fun localApiPort(): Int = withContext(llamaDispatcher) {
        if (!localApiUserExposed) {
            return@withContext 0
        }
        val port = if (!nativeLoaded || _nativeCallTimedOut) 0 else localApiPortNative()
        if (port <= 0) {
            resetLocalApiState(stopService = false)
        } else {
            val host = localApiBindHostNative()
            val normalized = if (host == ModelPrefsStore.LOCAL_API_BIND_LAN) {
                ModelPrefsStore.LOCAL_API_BIND_LAN
            } else {
                ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
            }
            val lanEnabled = normalized == ModelPrefsStore.LOCAL_API_BIND_LAN
            _localApiBindHost.value = normalized
            _localApiPort.value = port
            _localApiRunningInfo.value = LocalApiRunningInfo(
                port = port,
                bindHost = normalized,
                lanEnabled = lanEnabled,
                displayUrl = computeDisplayUrl(port, normalized),
                exposed = true,
                externalBusy = false,
            )
        }
        port
    }

    suspend fun localApiBindHost(): String = withContext(llamaDispatcher) {
        if (!localApiUserExposed) {
            return@withContext ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        }
        val host = if (!nativeLoaded || _nativeCallTimedOut) "" else localApiBindHostNative()
        val normalized = if (host == ModelPrefsStore.LOCAL_API_BIND_LAN) {
            ModelPrefsStore.LOCAL_API_BIND_LAN
        } else {
            ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        }
        _localApiBindHost.value = normalized
        normalized
    }

    suspend fun stopLocalApi() = withContext(NonCancellable + llamaDispatcher) {
        val wasExposed = localApiUserExposed || _localApiPort.value > 0
        localApiUserExposed = false
        activeLocalApiKey = ""
        _localApiPort.value = 0
        _localApiBindHost.value = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        LocalApiForegroundService.stop(context)

        when (
            LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = nativeLoaded,
                nativeCallTimedOut = _nativeCallTimedOut,
                state = _state.value,
                loadedModelId = loadedModelId,
                loadedModelIsMoe = loadedModelIsMoe,
                isHexagonNpu = getLoadedBackend()?.isHexagonNpu == true,
            )
        ) {
            LocalApiLifecyclePolicy.StopAction.DOWNGRADE_TO_SILENT_LOOPBACK_NOW -> {
                pendingSilentLoopbackDowngrade = false
                _localApiRunningInfo.value = LocalApiLifecyclePolicy.hiddenRunningInfo(internalLoopbackPort)
                // Zero-reload downgrade back to silent fail-closed 127.0.0.1 so
                // external/LAN access stops immediately while in-app chat keeps working.
                val silentPort = ensureSilentLoopbackListenerLocked()
                if (silentPort <= 0) {
                    stopLocalApiNative()
                    resetLocalApiState(stopService = false)
                }
            }
            LocalApiLifecyclePolicy.StopAction.DEFER_SILENT_LOOPBACK_DOWNGRADE -> {
                // Keep the live loopback listener and internalLoopbackPort/Token
                // intact while in-app generation is streaming SSE over it;
                // sendUserPrompt()'s finally block will apply the downgrade on llamaDispatcher.
                pendingSilentLoopbackDowngrade = true
                _localApiRunningInfo.value = LocalApiLifecyclePolicy.hiddenRunningInfo(internalLoopbackPort)
                RuntimeLogBuffer.log(
                    "local-api",
                    "Deferred silent loopback downgrade until active generation completes"
                )
            }
            LocalApiLifecyclePolicy.StopAction.TEARDOWN_LISTENER -> {
                pendingSilentLoopbackDowngrade = false
                _localApiRunningInfo.value = LocalApiRunningInfo()
                if (nativeLoaded && !_nativeCallTimedOut) {
                    stopLocalApiNative()
                }
                resetLocalApiState(stopService = false)
            }
        }
        if (wasExposed) {
            RuntimeLogBuffer.log("local-api", "Stopped external Local API")
        }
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
        pendingSilentLoopbackDowngrade = false
        loadedModelIsMoe = false
        visionLoadedOnServer = false
        deferredVisionRegisteredOnServer = false
        hasBenchmarkRuntimeOverride = false
        appliedImageMinTokens = Int.MIN_VALUE
        appliedImageMaxTokens = Int.MIN_VALUE
        serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = true)
        pendingNativeImages.clear()
        lastServerTurnMetrics = null
        nativeHistorySyncedWithBridge = true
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
            resetLocalApiState(stopService = true)
            unload()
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
        resetLocalApiState(stopService = true)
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
                resetLocalApiState(stopService = true)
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
                    resetLocalApiState(stopService = true)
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
        cancelVisionPrewarm()
        visionPrewarmScope.cancel()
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
                        loadedContextSize = 0
                        loadedRequestedContextSize = 0
                        _readyForSystemPrompt = false
                        settingsChatSetupPending = false
                        appliedSystemPrompt = null
                        _mmprojLoaded = false
                        resetServerFirstStateLocked()
                        resetLocalApiState(stopService = false)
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
