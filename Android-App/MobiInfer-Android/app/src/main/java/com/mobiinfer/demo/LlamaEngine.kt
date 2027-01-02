package com.mobiinfer.demo

import android.content.Context
import android.content.SharedPreferences
import android.os.Build
import android.system.Os
import android.util.Log
import androidx.annotation.Keep
import com.mobiinfer.demo.diagnostics.MessageDiagnosticsSnapshot
import com.mobiinfer.demo.diagnostics.RequestDiagnostics
import com.mobiinfer.demo.diagnostics.RequestDiagnosticsFormatter
import com.mobiinfer.demo.diagnostics.ServerRequestDiagnostics
import com.mobiinfer.demo.diagnostics.SessionLifecycleTracker
import com.mobiinfer.demo.imagegen.MemoryBudget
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
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.InputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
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

        private val loadedBinding = LoadedModelBinding()
        val loadedModelId: String? get() = loadedBinding.model?.id
        internal val loadedModelInfo: ModelInfo? get() = loadedBinding.model

        internal fun hasLoadedWeights(model: ModelInfo): Boolean = loadedBinding.matching(model) != null

        internal fun visionPrewarmTarget(context: Context): ModelInfo? =
            loadedBinding.matching(getSelectedModel(context))?.takeIf {
                it.currentCompatibility().selectedBackend != null
            }

        internal fun canReuseLoadedWeights(context: Context, model: ModelInfo): Boolean =
            loadedBinding.canReuse(context, model)

        @Volatile internal var runtimeCapabilities: RuntimeCapabilities? = null
            private set

        @Volatile private var temporaryBackendFallback = true
        @Volatile private var retryHtpProbeOnRestart = false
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
            get() = ModelPrefsStore.currentSocModel()

        internal fun isMediaTekDevice(
            socModel: String = deviceSocModel,
            sdkInt: Int = Build.VERSION.SDK_INT,
            socManufacturer: String = if (sdkInt >= Build.VERSION_CODES.S) Build.SOC_MANUFACTURER.orEmpty() else "",
        ): Boolean =
            (sdkInt >= Build.VERSION_CODES.S && socManufacturer.equals("MediaTek", ignoreCase = true)) ||
                CapabilityProbePolicy.isMediaTekSoc(socModel)

        fun getActiveBackend(): RuntimeBackend = _activeBackend.value

        fun getActiveBackendDescription(): String = activeBackendDescription

        /** True on Hexagon v73/v75 devices constrained by the 32-bit HAP_mmap window. */
        fun isLowVmemDevice(): Boolean = activeLowVmem

        /**
         * True only when an explicit runtime capability profile opted into the
         * HyperOS DMA-BUF cap. Xiaomi/HyperOS devices are no longer hard-capped
         * automatically by brand (keeping only the first-launch notice and
         * default-off elastic resize).
         */
        internal fun isHyperOsDmaBufCapped(): Boolean =
            runtimeCapabilities?.hyperOsDmaBufCapped == true

        /**
         * Publishes [VisionResolutionPreset.HYPEROS_DMABUF_CAP_ENV] before native
         * libraries load so C++ vision runtimes default to CPU encoding and
         * post-encode `mmproj` unloading without clobbering any explicit override.
         */
        internal fun syncHyperOsDmaBufCapEnv(
            hyperOsDmaBufCapped: Boolean,
            setEnvIfAbsent: (name: String, value: String) -> Unit = { name, value ->
                Os.setenv(name, value, /*overwrite=*/ false)
            },
        ): Boolean {
            if (!hyperOsDmaBufCapped) return false
            return runCatchingNonCancellation {
                setEnvIfAbsent(VisionResolutionPreset.HYPEROS_DMABUF_CAP_ENV, "1")
                true
            }.onFailure { err ->
                runCatchingNonCancellation {
                    Log.w(TAG, "Failed to export ${VisionResolutionPreset.HYPEROS_DMABUF_CAP_ENV}", err)
                }
            }.getOrDefault(false)
        }

        /** Actual backend executing the currently loaded model (may differ from probed after CPU fallback). */
        fun getLoadedBackend(): RuntimeBackend? = loadedBackend

        fun getLoadedBackendDescription(): String =
            loadedBackendDescription.ifBlank { activeBackendDescription }

        fun isBackendProbed(): Boolean = _backendProbed.value

        fun getInferenceBackendPreference(context: Context): InferenceBackendPreference =
            ModelPrefsStore.getInferenceBackendPreference(context)

        internal fun isUnverifiedNpuHardware(): Boolean {
            val profile = runtimeCapabilities?.profile ?: CapabilityProbeCoordinator.cachedProfile()
            return InferenceBackendPolicy.hasUnverifiedNpuHardware(profile, deviceSocModel)
        }

        internal fun readForceBackendPropSafe(): String = runCatchingNonCancellation {
            val type = Class.forName("android.os.SystemProperties")
            (type.getMethod("get", String::class.java)
                .invoke(null, "debug.mobiinfer.force_backend") as? String).orEmpty().trim()
        }.getOrDefault("")

        internal fun isTemporaryBackendFallback(): Boolean = isBackendProbed() && temporaryBackendFallback

        internal fun willRetryHtpProbeOnRestart(): Boolean = isBackendProbed() && retryHtpProbeOnRestart

        internal fun orphanCleanupBackend(): RuntimeBackend? =
            CapabilityProbePolicy.orphanCleanupBackend(isBackendProbed(), temporaryBackendFallback, getActiveBackend())

        internal fun confirmFallbackSelection(context: Context, modelId: String): Boolean =
            ModelPrefsStore.confirmFallbackSelection(
                ModelPrefsStore.prefs(context), isTemporaryBackendFallback(), modelId,
            )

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
            runtimeCapabilities = null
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
        const val LOCAL_API_ERR_KEY_UNAVAILABLE = -4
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
        fun getImageTiming(context: Context, modelId: String): ImageTiming = ModelPrefsStore.getImageTiming(context, modelId)
        fun setImageTiming(context: Context, timing: ImageTiming) = ModelPrefsStore.setImageTiming(context, timing)
        fun getImageGenSeed(context: Context): Long = ModelPrefsStore.getImageGenSeed(context)
        fun setImageGenSeed(context: Context, seed: Long) = ModelPrefsStore.setImageGenSeed(context, seed)
        internal fun imageActivation(): ImageActivation =
            ImageActivation.resolve(isBackendProbed(), runtimeCapabilities)

        fun isImageToolEnabled(context: Context): Boolean =
            imageActivation() == ImageActivation.READY && ModelPrefsStore.isImageToolEnabled(context, getActiveBackend())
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

        private val lastDestroyLatch = AtomicReference<CountDownLatch?>(null)

        /**
         * Bounded synchronous teardown helper invoked from
         * [HtpLifecycleGuardService.onTaskRemoved]. Destroys any live
         * [LlamaEngine] (or waits for an already-in-flight `destroy()` started
         * by `MainActivity.onDestroy()`) so `unload()` + `shutdown()` release
         * HTP sessions and `rpcmem` DMA-BUF mappings before the OS sends
         * `SIGKILL`.
         */
        internal fun tearDownForTaskRemovalBounded(timeoutMs: Long): Boolean {
            val live = getInstanceOrNull()
            val latch = if (live != null) {
                live.destroy()
                live.destroyCompleted
            } else {
                lastDestroyLatch.get() ?: return true
            }
            return try {
                latch.await(timeoutMs.coerceAtLeast(0L), TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                Thread.currentThread().interrupt()
                false
            }
        }

        /**
         * Resolves the currently loaded model (including retired weights) if one is
         * active in native memory, falling back to the user's selected model.
         */
        fun resolveLoadedOrSelectedModel(context: Context): ModelInfo =
            loadedBinding.model ?: getSelectedModel(context)

        fun getSelectedModel(context: Context): ModelInfo = ModelPrefsStore.getSelectedModel(context, getActiveBackend())
        fun setSelectedModel(context: Context, modelId: String) = ModelPrefsStore.setSelectedModel(context, modelId)
        fun applyDefaultModelIfNeeded(context: Context) = ModelPrefsStore.applyDefaultModelIfNeeded(
            context,
            backendProbed = _backendProbed.value,
            activeBackend = getActiveBackend(),
            temporaryFallback = temporaryBackendFallback,
            modelsExistCheck = { model -> modelsExist(context, model) }
        )
        fun markModelSwitched(context: Context) = ModelPrefsStore.markModelSwitched(context)
        fun consumeModelSwitched(context: Context): Boolean = ModelPrefsStore.consumeModelSwitched(context)
        internal fun getImageMaxSliceNums(
            preferences: SharedPreferences,
            hyperOsDmaBufCapped: Boolean,
        ): Int {
            val hasStored = preferences.contains(ModelPrefsStore.KEY_IMAGE_MAX_SLICE)
            val stored = if (hasStored) {
                try {
                    preferences.getInt(
                        ModelPrefsStore.KEY_IMAGE_MAX_SLICE,
                        ModelPrefsStore.DEFAULT_IMAGE_SLICE,
                    )
                } catch (_: ClassCastException) {
                    null
                }
            } else {
                null
            }
            return VisionResolutionPreset.resolveEffectiveImageMaxSliceNums(
                hasStoredValue = hasStored,
                storedSliceNums = stored,
                hyperOsDmaBufCapped = hyperOsDmaBufCapped,
            )
        }

        fun getImageMaxSliceNums(context: Context): Int =
            getImageMaxSliceNums(ModelPrefsStore.prefs(context), isHyperOsDmaBufCapped())
        fun setImageMaxSliceNumsPref(context: Context, n: Int) = ModelPrefsStore.setImageMaxSliceNumsPref(context, n)
        fun getImageScaleFactor(context: Context): Float = ModelPrefsStore.getImageScaleFactor(context, getActiveBackend())
        fun setImageScaleFactorPref(context: Context, factor: Float) = ModelPrefsStore.setImageScaleFactorPref(context, factor)

        internal fun getVisionResolutionPreset(
            preferences: SharedPreferences,
            hyperOsDmaBufCapped: Boolean,
        ): VisionResolutionPreset {
            val hasStored = preferences.contains(ModelPrefsStore.KEY_VISION_RESOLUTION_MAX_TOKENS)
            val stored = if (hasStored) {
                try {
                    preferences.getInt(
                        ModelPrefsStore.KEY_VISION_RESOLUTION_MAX_TOKENS,
                        ModelPrefsStore.DEFAULT_VISION_RESOLUTION_MAX_TOKENS,
                    )
                } catch (_: ClassCastException) {
                    null
                }
            } else {
                null
            }
            return VisionResolutionPreset.resolveEffectivePreset(
                hasStoredValue = hasStored,
                storedMaxTokens = stored,
                hyperOsDmaBufCapped = hyperOsDmaBufCapped,
            )
        }

        fun getVisionResolutionPreset(context: Context): VisionResolutionPreset =
            getVisionResolutionPreset(ModelPrefsStore.prefs(context), isHyperOsDmaBufCapped())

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
        suspend fun releaseExtraFiles(context: Context, model: ModelInfo): Boolean =
            ModelStorage.releaseExtraFiles(context, model)
        fun modelsExist(context: Context): Boolean = ModelStorage.modelsExist(context, getSelectedModel(context))
        fun modelsExist(context: Context, model: ModelInfo): Boolean = ModelStorage.modelsExist(context, model)
        fun ownDownloadedBytes(context: Context, model: ModelInfo): Long = ModelStorage.ownDownloadedBytes(context, model)
        fun partialDownloadProgress(context: Context, model: ModelInfo): DownloadProgress? = ModelStorage.partialDownloadProgress(context, model)
        fun pausedDownloadProgress(context: Context, bytes: Long, totalBytes: Long): DownloadProgress = ModelStorage.pausedDownloadProgress(context, bytes, totalBytes)
        fun hasExpertsManifestUpdate(context: Context, model: ModelInfo): Boolean = ModelStorage.hasExpertsManifestUpdate(context, model)
        fun hasDraftUpdate(context: Context, model: ModelInfo): Boolean = ModelStorage.hasDraftUpdate(context, model)
        fun hasMmprojUpdate(context: Context, model: ModelInfo): Boolean = ModelStorage.hasMmprojUpdate(context, model)
        fun hasBundleUpdate(context: Context, model: ModelInfo): Boolean = ModelStorage.hasBundleUpdate(context, model)
        fun inspectBundleUpdate(context: Context, model: ModelInfo): ModelStorage.BundleUpdateInfo =
            ModelStorage.inspectBundleUpdate(context, model)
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
        ) = ModelDownloader.downloadModels(context, getSelectedModel(context), onProgress = onProgress)

        suspend fun downloadModels(
            context: Context,
            modelId: String,
            onProgress: (DownloadProgress) -> Unit
        ) {
            awaitBackendProbed()
            val backend = getActiveBackend()
            val model = ModelInfo.findModelFor(modelId, backend)
                ?: throw IllegalStateException("Model '$modelId' is not supported on backend $backend")
            ModelDownloader.downloadModels(context, model, onProgress = onProgress)
        }

        suspend fun downloadModels(
            context: Context,
            model: ModelInfo,
            onProgress: (DownloadProgress) -> Unit
        ) = ModelDownloader.downloadModels(context, model, onProgress = onProgress)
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
            prewarmTarget = { visionPrewarmTarget(context) },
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
            syncVisionTokenLimits = { visionPrefillCoordinator.syncVisionTokenLimitsIfNeeded() },
        )
    }
    private val visionPrefillCoordinator: LlamaVisionPrefillCoordinator by lazy {
        LlamaVisionPrefillCoordinator(
            context = context,
            llamaDispatcher = llamaDispatcher,
            serverFirstBridge = serverFirstBridge,
            pendingNativeImages = pendingNativeImages,
            localApiCoordinator = localApiCoordinator,
            isNativeLoaded = { nativeLoaded },
            isNativeCallTimedOut = { _nativeCallTimedOut },
            isMmprojLoaded = { _mmprojLoaded },
            isVideoSupported = { isVideoUnderstandingSupported },
            minicpmvVersion = ::getMinicpmvVersionNative,
            currentState = { _state.value },
            setState = ::updateLoadedCoordinatorState,
            isLoadedModelMoe = { loadedModelIsMoe },
            isLoadedDenseUsingEmbeddedServer = { loadedDenseUsingEmbeddedServer },
            isLoadedHexagonNpu = { getLoadedBackend()?.isHexagonNpu == true },
            isLowVmemDevice = { isLowVmemDevice() },
            resolveActiveModel = { resolveLoadedOrSelectedModel(context) },
            isServerFirstEnabled = { serverFirstChatEnabled },
            isDenseServerFirstEnabled = { denseServerFirstEnabled },
            hasBenchmarkRuntimeOverride = { hasBenchmarkRuntimeOverride },
            isVisionLoadedOnServer = { visionLoadedOnServer },
            hasDeferredVisionOnServer = { deferredVisionRegisteredOnServer },
            hasPendingNativeVideoPrefill = { pendingNativeVideoPrefill },
            setPendingNativeVideoPrefill = {
                pendingNativeVideoPrefill = it
                if (!it) consumeDeferredVideoSliceRestoreLocked()
            },
            isNativeHistorySyncedWithBridge = { nativeHistorySyncedWithBridge },
            syncBridgeHistoryToNativeLocked = { sessionCoordinator.syncBridgeHistoryToNativeLocked() },
            setImageTokenLimitsNative = ::setImageTokenLimitsNative,
            setImageMaxSliceNumsNative = ::setImageMaxSliceNumsNative,
            setDeferredVideoSliceRestore = { deferredVideoSliceRestore = it },
            prefillImageNative = ::prefillImage,
            prefillImageRgbNative = ::prefillImageRgb,
            nativeErrorSuffix = ::nativeErrorSuffix,
            consumePendingPressure = ::consumePendingPressure,
        )
    }
    private val sessionCoordinator: LlamaSessionCoordinator by lazy {
        LlamaSessionCoordinator(
            context = context,
            llamaDispatcher = llamaDispatcher,
            serverFirstBridge = serverFirstBridge,
            pendingNativeImages = pendingNativeImages,
            lifecycleTracker = lifecycleTracker,
            isNativeLoaded = { nativeLoaded },
            isReady = { isReady },
            currentState = { _state.value },
            setState = ::updateLoadedCoordinatorState,
            isReadyForSystemPrompt = { _readyForSystemPrompt },
            setReadyForSystemPrompt = { _readyForSystemPrompt = it },
            setAppliedSystemPrompt = { appliedSystemPrompt = it },
            setPendingNativeVideoPrefill = {
                pendingNativeVideoPrefill = it
                if (!it) consumeDeferredVideoSliceRestoreLocked()
            },
            setLastServerTurnMetrics = { lastServerTurnMetrics = it },
            setNativeHistorySyncedWithBridge = { nativeHistorySyncedWithBridge = it },
            readUriBytes = { visionPrefillCoordinator.readUriBytes(it) },
            nativeConfigureKvSnapshots = ::nativeConfigureKvSnapshots,
            nativeGetKvSnapshotStats = ::nativeGetKvSnapshotStats,
            nativeClearKvSnapshots = ::nativeClearKvSnapshots,
            chatTemplateNative = ::chatTemplateNative,
            setToolSchemasNative = ::setToolSchemasNative,
            processSystemPromptNative = ::processSystemPrompt,
            processSystemPromptKeepStateNative = ::processSystemPromptKeepStateNative,
            fullResetNative = ::fullReset,
            restoreHistoryNative = ::restoreHistory,
            nativeErrorSuffix = ::nativeErrorSuffix,
            consumePendingPressure = ::consumePendingPressure,
            nativeMoeStats = ::nativeMoeStats,
            setVisionLoadedOnServer = { visionLoadedOnServer = it },
            eagerReplayContextSize = { if (loadedModelIsMoe) 0 else currentLoadedContextSize },
        )
    }
    private val generationCoordinator: LlamaGenerationCoordinator by lazy {
        LlamaGenerationCoordinator(
            serverFirstBridge = serverFirstBridge,
            activeServerStreamJob = activeServerStreamJob,
            pendingNativeImages = pendingNativeImages,
            lifecycleTracker = lifecycleTracker,
            requestDiagnosticsStore = requestDiagnosticsStore,
            adpfHint = adpfHint,
            localApiCoordinator = localApiCoordinator,
            onInferenceStarted = { pressureController.onInferenceStarted() },
            onInferenceFinished = { pressureController.onInferenceFinished() },
            isServerFirstEnabled = { serverFirstChatEnabled },
            isDenseServerFirstEnabled = { denseServerFirstEnabled },
            isLoadedModelMoe = { loadedModelIsMoe },
            isLoadedDenseUsingEmbeddedServer = { loadedDenseUsingEmbeddedServer },
            isLoadedHexagonNpu = { getLoadedBackend()?.isHexagonNpu == true },
            hasBenchmarkRuntimeOverride = { hasBenchmarkRuntimeOverride },
            isVisionLoadedOnServer = { visionLoadedOnServer },
            setVisionLoadedOnServer = { visionLoadedOnServer = it },
            hasDeferredVisionOnServer = { deferredVisionRegisteredOnServer },
            hasPendingNativeVideoPrefill = { pendingNativeVideoPrefill },
            setPendingNativeVideoPrefill = { pendingNativeVideoPrefill = it },
            isNativeHistorySyncedWithBridge = { nativeHistorySyncedWithBridge },
            setNativeHistorySyncedWithBridge = { nativeHistorySyncedWithBridge = it },
            activeContextSize = { loadedContextSize.takeIf { it > 0 } ?: getContextSize(context) },
            activeModelId = { loadedModelId ?: getSelectedModel(context).id },
            activeBackendName = { (getLoadedBackend() ?: getActiveBackend()).name },
            isThinkingEnabled = { getEnableThinking(context) },
            samplingTemperature = { getSamplingTemperature(context) },
            isKvSnapshotEnabled = { isKvSnapshotEnabled(context) },
            isContextFoldingEnabled = { ModelPrefsStore.isContextFoldingEnabled(context) },
            isCancelRequested = { _cancelGeneration },
            clearCancelRequested = { _cancelGeneration = false },
            clearReadyForSystemPrompt = { _readyForSystemPrompt = false },
            setState = ::updateLoadedCoordinatorState,
            setPrefillProgress = { _prefillProgress.value = it },
            hasPrefillProgress = { _prefillProgress.value != null },
            setContextFoldStats = { _contextFoldStats.value = it },
            setLastServerTurnMetrics = { lastServerTurnMetrics = it },
            readNativeDiagnosticsSafe = ::readNativeDiagnosticsSafe,
            syncVisionTokenLimitsIfNeeded = { visionPrefillCoordinator.syncVisionTokenLimitsIfNeeded() },
            syncBridgeHistoryToNativeLocked = { sessionCoordinator.syncBridgeHistoryToNativeLocked() },
            prefillNativeImage = { bytes -> prefillImage(bytes, bytes.size) },
            consumeDeferredVideoSliceRestore = ::consumeDeferredVideoSliceRestoreLocked,
            processUserPromptNative = ::processUserPrompt,
            generateNextTokenNative = ::generateNextToken,
            cancelGenerationNative = ::nativeCancelGeneration,
            readPerformanceStatsNative = ::readPerformanceStatsNative,
            wasContextTruncatedNative = ::wasContextTruncatedNative,
            nativeErrorSuffix = ::nativeErrorSuffix,
        )
    }
    private val destroyed = AtomicBoolean(false)
    private val destroyCompleted = CountDownLatch(1)

    private fun updateLoadedCoordinatorState(next: LlamaState) {
        if (LlamaEngineRuntimeHelpers.shouldApplyLoadedCoordinatorState(
                destroyed = destroyed.get(),
                nativeLoaded = nativeLoaded,
                currentState = _state.value,
            )
        ) {
            _state.value = next
        }
    }

    @Volatile
    private var loadedElasticResize = false
    @Volatile
    private var loadedMemoryBudgetMb = 0
    @Volatile
    private var loadedKvPaged = false
    @Volatile
    private var loadedDiagnostics: LoadedModelDiagnostics? = null
    @Volatile
    private var loadedContextSize = 0
    @Volatile
    private var loadedRequestedContextSize = 0
    @Volatile
    private var preLoadMemAvailableMb: Int? = null
    @Volatile
    private var lastPressureTier: Int = 0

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
                    if (raw.size >= 10 && raw[0] == 1L) {
                        lastPressureTier = raw[9].toInt().coerceAtLeast(0)
                    }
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

    private val _contextFoldStats = MutableStateFlow<ContextFolder.FoldStats?>(null)
    val contextFoldStats: StateFlow<ContextFolder.FoldStats?> = _contextFoldStats.asStateFlow()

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
    private val activeServerStreamJob = AtomicReference<Job?>(null)
    private val pendingNativeImages = mutableListOf<ByteArray>()
    @Volatile
    private var loadedModelIsMoe: Boolean = false
    @Volatile
    private var residualAdapterEnabledAtLoad = false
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
    private var deferredVideoSliceRestore: Int? = null
    @Volatile
    private var nativeHistorySyncedWithBridge: Boolean = true

    private fun consumeDeferredVideoSliceRestoreLocked() {
        val sliceToRestore = deferredVideoSliceRestore ?: return
        deferredVideoSliceRestore = null
        if (nativeLoaded && !_nativeCallTimedOut) {
            Log.i(TAG, "Restoring deferred image_max_slice_nums=$sliceToRestore after video turn")
            runCatchingNonCancellation { setImageMaxSliceNumsNative(sliceToRestore) }
        }
    }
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

    internal suspend fun readLocalApiKeyForCopy(): String? = withContext(Dispatchers.IO) {
        localApiCoordinator.readKeyForExplicitCopy()
    }

    @Volatile
    var appliedSystemPrompt: String? = null
        private set

    val hasCommittedConversationTurns: Boolean
        get() = serverFirstBridge.hasCommittedTurns()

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

    fun setKvSnapshotEnabledLive(enabled: Boolean) =
        sessionCoordinator.setKvSnapshotEnabledLive(enabled)

    fun readKvSnapshotStats(): ModelPrefsStore.KvSnapshotStats =
        sessionCoordinator.readKvSnapshotStats()

    fun clearKvSnapshots(): Boolean =
        sessionCoordinator.clearKvSnapshots()

    private fun nativeErrorSuffix(): String {
        if (!nativeLoaded) return ""
        val detail = runCatchingNonCancellation { lastErrorNative() }.getOrNull()
        return LlamaEngineRuntimeHelpers.formatNativeErrorSuffix(detail)
    }

    data class BackendSwitchResult(
        val preference: InferenceBackendPreference,
        val activeBackend: RuntimeBackend,
        val description: String,
        val restartRequired: Boolean,
        val busyRejected: Boolean = false,
    )

    @Volatile
    private var processRegisteredBackendMask: Int = 0
    @Volatile
    private var initCapabilityProfile: DeviceCapabilityProfile? = null
    @Volatile
    private var initAllowHtpDecision: Boolean = false
    @Volatile
    private var initCrashedFallback: Boolean = false
    @Volatile
    private var initHyperOsDmaBufCapped: Boolean = false
    @Volatile
    private var initMediaTek: Boolean = false

    private val probeLog by lazy { HtpProbeLog(context.noBackupFilesDir) }

    private fun formatBackendDescription(probedDesc: String, probeCrashedFallback: Boolean): String =
        LlamaPerformanceStatsParser.formatBackendDescription(
            probedDesc = probedDesc,
            probeCrashedFallback = probeCrashedFallback,
            fallbackNote = if (probeCrashedFallback) context.getString(R.string.htp_probe_crashed_fallback) else "",
        )

    private fun publishActiveBackendLocked(
        probedBackend: RuntimeBackend,
        probedDesc: String,
        capabilityProfile: DeviceCapabilityProfile?,
        userPref: InferenceBackendPreference,
        socModel: String,
    ) {
        val effectiveEnabledMask = if (probedBackend.isHexagonNpu) {
            processRegisteredBackendMask or CapabilityProbePolicy.HTP
        } else {
            processRegisteredBackendMask and CapabilityProbePolicy.HTP.inv()
        }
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
        val fallbackActive = initCrashedFallback && !probedBackend.isHexagonNpu
        val formattedDesc = formatBackendDescription(probedDesc, fallbackActive)
        val forceProp = readForceBackendPropSafe()
        backendInitError = null
        _htpProbeCrashedFallback.value = fallbackActive
        activeBackendDescription = formattedDesc
        activeLowVmem = probedLowVmem
        _htpLoadRejected.value = consumeHtpLoadRejection() && !probedBackend.isHexagonNpu
        temporaryBackendFallback = !initMediaTek &&
            CapabilityProbePolicy.temporaryFallback(
                profile = capabilityProfile,
                active = probedBackend,
                preference = userPref,
                socModel = socModel,
                forceBackendProp = forceProp,
            )
        retryHtpProbeOnRestart = temporaryBackendFallback && initAllowHtpDecision &&
            capabilityProfile?.backends?.get(ProbeBackend.HEXAGON)?.reasonCode != "hexagon_policy_disabled"
        runtimeCapabilities = RuntimeCapabilities(
            profile = capabilityProfile,
            enabledMask = effectiveEnabledMask,
            activeBackend = probedBackend,
            temporaryFallback = temporaryBackendFallback,
            retryHtpOnRestart = retryHtpProbeOnRestart,
            imageSkels = RuntimeCapabilities.imageSkels(File(nativeLibDir)),
            hyperOsDmaBufCapped = initHyperOsDmaBufCapped,
        )
        if (probedBackend.isHexagonNpu) {
            ModelPrefsStore.migrateSm8750ElasticDefaultIfNeeded(
                ModelPrefsStore.prefs(context),
                HexagonArch.fromBackendDescription(probedDesc),
            )
        }
        _activeBackend.value = probedBackend
    }

    /**
     * Switches the persisted inference backend preference (`AUTO / NPU / VULKAN`),
     * unloads any active model cleanly, refreshes native backend resolution, and
     * updates [activeBackendFlow] and [runtimeCapabilities].
     */
    suspend fun switchInferenceBackend(
        preference: InferenceBackendPreference,
    ): BackendSwitchResult = withContext(NonCancellable + llamaDispatcher) {
        val socModel = deviceSocModel
        val latestProfile = CapabilityProbeCoordinator.cachedProfile() ?: initCapabilityProfile
        if (destroyed.get() || _nativeCallTimedOut || !nativeLoaded) {
            ModelPrefsStore.setInferenceBackendPreference(context, preference)
            ModelPrefsStore.markModelSwitched(context)
            return@withContext BackendSwitchResult(
                preference = preference,
                activeBackend = getActiveBackend(),
                description = activeBackendDescription,
                restartRequired = true,
            )
        }
        val imageBusy = DualStackArbitrator.isImageActive ||
            ImageEngine.getInstanceOrNull()?.isGenerating == true ||
            DualStackArbitrator.isProcessImageBusy()
        if (isActivelyBusyForImageArbitration() || imageBusy) {
            return@withContext BackendSwitchResult(
                preference = preference,
                activeBackend = getActiveBackend(),
                description = activeBackendDescription,
                restartRequired = false,
                busyRejected = true,
            )
        }

        val wasNpu = getActiveBackend().isHexagonNpu
        unloadModelInner()
        ModelPrefsStore.setInferenceBackendPreference(context, preference)
        ModelPrefsStore.markModelSwitched(context)

        val nextBackend = runCatchingNonCancellation {
            RuntimeBackend.fromNativeCode(nativeGetActiveBackend())
        }.getOrDefault(RuntimeBackend.CPU)
        if (wasNpu && !nextBackend.isHexagonNpu) {
            runCatchingNonCancellation { ImageEngine.getInstanceOrNull()?.destroyIfLoaded() }
        }
        val nextDesc = runCatchingNonCancellation { nativeGetBackendDescription() }.getOrDefault("")
        var effectiveProfile = latestProfile
        if (nextBackend.isHexagonNpu && !CapabilityProbePolicy.ready(effectiveProfile, ProbeBackend.HEXAGON)) {
            CapabilityProbePolicy.reconcileInProcessHtpProfile(
                profile = effectiveProfile,
                probedBackend = nextBackend,
                probedDesc = nextDesc,
                fallbackTier0 = { DeviceCapabilityProfile.staticFor(context) },
            )?.let { effectiveProfile = it }
        }
        initCapabilityProfile = effectiveProfile
        publishActiveBackendLocked(
            probedBackend = nextBackend,
            probedDesc = nextDesc,
            capabilityProfile = effectiveProfile,
            userPref = preference,
            socModel = socModel,
        )
        val forceActive = readForceBackendPropSafe().isNotEmpty()
        val restartRequired = !forceActive && when (preference) {
            InferenceBackendPreference.NPU ->
                !nextBackend.isHexagonNpu && CapabilityProbePolicy.ready(effectiveProfile, ProbeBackend.HEXAGON)
            InferenceBackendPreference.VULKAN ->
                nextBackend != RuntimeBackend.GPU_VULKAN && CapabilityProbePolicy.ready(effectiveProfile, ProbeBackend.VULKAN)
            InferenceBackendPreference.AUTO ->
                HexagonArch.isVerifiedNpuSoc(socModel) &&
                    !nextBackend.isHexagonNpu &&
                    CapabilityProbePolicy.ready(effectiveProfile, ProbeBackend.HEXAGON)
        }
        Log.i(
            TAG,
            "Switched inference backend preference=$preference -> active=$nextBackend ($activeBackendDescription, restartRequired=$restartRequired)",
        )
        RuntimeLogBuffer.log(
            "backend",
            "Switched preference=$preference -> $nextBackend ($activeBackendDescription, restartRequired=$restartRequired)",
        )
        BackendSwitchResult(
            preference = preference,
            activeBackend = nextBackend,
            description = activeBackendDescription,
            restartRequired = restartRequired,
        )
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
                CpuFeatures.preloadBestGgmlCpu()

                // Complete the isolated backend handshake before loading the main
                // library, whose registry construction may initialize a backend.
                val mediaTek = isMediaTekDevice()
                val initDecision = probeLog.resolveInitDecision(mediaTek)
                var capabilityProfile: DeviceCapabilityProfile? = null
                try {
                    val allowed = DeviceCapabilityProbeNative.restrictBackends(
                        if (initDecision.allowHtp) CapabilityProbePolicy.ALL else CapabilityProbePolicy.VULKAN,
                    )
                    capabilityProfile = CapabilityProbeCoordinator.ensureProfile(
                        context,
                        allowed,
                        hexagonUnsupportedByPolicy = mediaTek,
                    )
                    for ((backend, result) in capabilityProfile.backends) {
                        Log.i(TAG, "Isolated probe $backend: ${result.status} ${result.reasonCode}")
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Throwable) {
                    Log.w(TAG, "Capability probe unavailable, continuing with safe backend fallback", e)
                }
                // Do not hard-cap Xiaomi/HyperOS devices by brand (keep only the
                // first-launch NPU mmap notice and default-off elastic resize).
                val hyperOsDmaBufCapped = false
                val socModel = deviceSocModel
                val userPref = ModelPrefsStore.getInferenceBackendPreference(context)
                val attemptInProcessHtpFallback = CapabilityProbePolicy.shouldAttemptInProcessHtpFallback(
                    profile = capabilityProfile,
                    initAllowHtp = initDecision.allowHtp,
                    mediaTek = mediaTek,
                    preference = userPref,
                    socModel = socModel,
                )
                val requestedMask = CapabilityProbePolicy.readyMask(capabilityProfile) or
                    if (attemptInProcessHtpFallback) CapabilityProbePolicy.HTP else 0
                if (attemptInProcessHtpFallback) {
                    val reason = capabilityProfile?.backends?.get(ProbeBackend.HEXAGON)?.reasonCode ?: "probe_unavailable"
                    Log.w(
                        TAG,
                        "Isolated HTP probe did not reach READY ($reason); falling back to crash-guarded in-process HTP init",
                    )
                    RuntimeLogBuffer.log(
                        "backend",
                        "Isolated HTP probe transient failure ($reason); retrying HTP in-process with crash guard",
                    )
                }
                val enabled = DeviceCapabilityProbeNative.restrictBackends(requestedMask)
                ModelPrefsStore.syncInferenceBackendPrefFile(context, socModel, userPref)
                System.loadLibrary("mobiinfer")
                runCatchingNonCancellation { nativeSetFilesDir(context.filesDir.absolutePath) }
                    .onFailure { Log.w(TAG, "Failed to register native files dir", it) }
                runCatchingNonCancellation { nativeSetCacheDir(context.cacheDir.absolutePath) }
                    .onFailure { Log.w(TAG, "Failed to register native cache dir", it) }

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
                    allowHtp = initDecision.allowHtp && CapabilityProbePolicy.enabled(enabled, ProbeBackend.HEXAGON),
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
                if (probedBackend.isHexagonNpu && !CapabilityProbePolicy.ready(capabilityProfile, ProbeBackend.HEXAGON)) {
                    val reconciled = CapabilityProbePolicy.reconcileInProcessHtpProfile(
                        profile = capabilityProfile,
                        probedBackend = probedBackend,
                        probedDesc = probedDesc,
                        fallbackTier0 = { DeviceCapabilityProfile.staticFor(context) },
                    )
                    if (reconciled != null) {
                        capabilityProfile = reconciled
                        Log.i(TAG, "Reconciled in-process Hexagon NPU capability after isolated probe fallback ($probedDesc)")
                        RuntimeLogBuffer.log("backend", "Reconciled in-process Hexagon NPU after isolated probe fallback ($probedDesc)")
                    }
                }
                processRegisteredBackendMask = enabled
                initCapabilityProfile = capabilityProfile
                initAllowHtpDecision = initDecision.allowHtp
                initCrashedFallback = initDecision.crashedFallback
                initHyperOsDmaBufCapped = hyperOsDmaBufCapped
                initMediaTek = mediaTek
                publishActiveBackendLocked(
                    probedBackend = probedBackend,
                    probedDesc = probedDesc,
                    capabilityProfile = capabilityProfile,
                    userPref = userPref,
                    socModel = socModel,
                )
                _backendProbed.value = true
                applyDefaultModelIfNeeded(context)
                Log.i(TAG, "Probed runtime backend: $probedBackend ($activeBackendDescription, pref=$userPref, low_vmem=$activeLowVmem, hyperos_dmabuf_cap=$hyperOsDmaBufCapped)")
                RuntimeLogBuffer.log("backend", "Probed $probedBackend ($activeBackendDescription, pref=$userPref, low_vmem=$activeLowVmem, hyperos_dmabuf_cap=$hyperOsDmaBufCapped)")
                DebugLogBridge.dump("backend", "init: backend=$probedBackend desc=$activeBackendDescription pref=$userPref low_vmem=$activeLowVmem hyperos_dmabuf_cap=$hyperOsDmaBufCapped")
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
                runtimeCapabilities = null
                _activeBackend.value = RuntimeBackend.CPU
                _backendProbed.value = true
                _state.value = LlamaState.Error(wrapped)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load native library", e)
                RuntimeLogBuffer.log("backend", "Native init failed: ${e.javaClass.simpleName}: ${e.message}")
                CriticalLog.log("llama", "native init failed: ${e.javaClass.simpleName}: ${e.message}")
                backendInitError = e
                activeLowVmem = false
                runtimeCapabilities = null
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
        val targetModelInfo = withContext(Dispatchers.IO) {
            MainActivityLifecycleGuard.resolveModelForPath(
                pathToModel = pathToModel,
                selectedModel = getSelectedModel(context),
                candidates = ModelInfo.ALL_KNOWN_MODELS + ScannedModelRegistry.models(),
                modelPathFor = { modelPath(context, it) },
                activeBackend = getActiveBackend(),
            )
        } ?: throw ModelActivationException(context.getString(R.string.model_activation_variant))
        targetModelInfo.requireActivation(context)
        val isTargetMoe = targetModelInfo.expertsDirectory != null && getActiveBackend().isHexagonNpu
        withDualStackLlmLease(
            isTargetMoe = isTargetMoe,
            exposingExternalApi = fromApiSettings,
        ) {
            loadModelOnDispatcher(targetModelInfo, pathToModel, pathToMmproj, fromApiSettings)
        }
    }

    private suspend fun loadModelOnDispatcher(
        modelInfo: ModelInfo,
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
            modelInfo.requireActivation(context)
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
            if (modelInfo.isLocal) {
                check(modelPath(context, modelInfo) == pathToModel && modelsExist(context, modelInfo)) {
                    context.getString(R.string.local_import_unavailable)
                }
            }
            check(!ModelDownloadController.isChangingModelFiles(modelInfo.id)) {
                context.getString(R.string.toast_downloading)
            }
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
                visionPrefillCoordinator.recordAppliedTokenLimits(imageMinTok, imageMaxTok)
                setElasticResizeEnabledNative(elasticEnabled)
                setEnableThinkingNative(getEnableThinking(context))
                setSamplingTemperatureNative(getSamplingTemperature(context))
                val residualEnabled = isResidualAdapterEnabled(context, modelInfo.id)
                syncResidualProjectionForModelLocked(modelInfo, residualEnabled)
                ModelPrefsStore.syncKvCachePrecisionPrefFile(context)
                lastPressureTier = 0
                preLoadMemAvailableMb = MessageDiagnosticsSnapshot.readProcMemAvailableMb()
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
                residualAdapterEnabledAtLoad = residualEnabled
                loadedBinding.publish(modelInfo)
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
                lastServerTurnMetrics = null
                nativeHistorySyncedWithBridge = true
                _readyForSystemPrompt = true
                settingsChatSetupPending = fromApiSettings
                _cancelGeneration = false
                setEnableThinkingNative(getEnableThinking(context))
                setSamplingTemperatureNative(getSamplingTemperature(context))
                lifecycleTracker.recordModelLoaded(modelInfo.id, "load_model")
                loadedDiagnostics = LoadedModelDiagnostics(
                    model = modelInfo,
                    backendLabel = actualDesc.ifBlank { actualBackend.name },
                    contextSizeTokens = authoritativeContextSize,
                    requestedBudgetMb = effectiveBudgetMb.takeIf { loadedModelIsMoe },
                    statsJson = statsJson,
                )
                _state.value = LlamaState.ModelReady
                attachPressureOwner()
                if (usesEmbeddedServer) {
                    localApiCoordinator.ensureSilentLoopbackListenerLocked()
                }
                HtpLifecycleDefenseManager.onEngineLoaded()
            } catch (e: Exception) {
                Log.e(TAG, (e.message ?: "Error loading model") + "\n" + pathToModel, e)
                RuntimeLogBuffer.log("model", "Load failed (${modelInfo.id}): ${e.message}")
                CriticalLog.log("llama", "loadModel failed (${modelInfo.id}): ${e.message}")
                detachPressureOwner()
                if (e !is LlamaEngineRuntimeHelpers.NativeCallTimeoutException && nativeLoaded) {
                    runCatchingNonCancellation { unload() }
                        .onFailure { Log.w(TAG, "unload after loadModel failure failed", it) }
                }
                loadedBinding.clear()
                loadedBackend = null
                loadedBackendDescription = ""
                loadedContextSize = 0
                loadedRequestedContextSize = 0
                loadedMemoryBudgetMb = 0
                loadedKvPaged = false
                preLoadMemAvailableMb = null
                lastPressureTier = 0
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

    internal val isLoadedModelImported: Boolean get() = loadedModelInfo?.isLocal == true

    /** True when the user-facing Local API (`:8080`) is currently exposed to external clients. */
    val isLocalApiUserExposed: Boolean get() = localApiCoordinator.isUserExposed

    /** True when the currently loaded dense model is hosted on the embedded `MoeRuntime` server. */
    val isDenseUsingEmbeddedServer: Boolean get() = loadedDenseUsingEmbeddedServer

    internal val needsDenseHistoryRestore: Boolean
        get() = generationCoordinator.needsDenseHistoryRestore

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

    /** True while native model weights/HTP buffers are resident or actively loading/running. */
    internal fun isLoadedForLifecycleDefense(): Boolean {
        if (destroyed.get()) return false
        val state = _state.value
        return loadedModelId != null ||
            state is LlamaState.ModelReady ||
            state is LlamaState.LoadingModel ||
            state is LlamaState.ProcessingSystemPrompt ||
            state is LlamaState.PrefillingImage ||
            state is LlamaState.ProcessingUserPrompt ||
            state is LlamaState.Generating
    }

    /**
     * Thread-safe, non-blocking-on-Main HTP unload used by
     * [HtpLifecycleDefenseManager] for background idle auto-unload, severe
     * background memory trim, and thermal critical pre-emptive unload.
     *
     * Re-checks [shouldProceed] on [llamaDispatcher] immediately before native
     * teardown so a background unload that raced with a foreground return or a
     * fresh post-return `loadModel()` aborts cleanly without unloading the
     * active model.
     */
    internal suspend fun unloadForLifecycleDefense(
        reason: String,
        shouldProceed: () -> Boolean = { true },
    ): Boolean {
        if (destroyed.get() || _nativeCallTimedOut || !nativeLoaded || !shouldProceed()) return false
        cancelGeneration()
        RuntimeLogBuffer.log("htp-defense", "Unloading model ($reason)")
        CriticalLog.log("htp-defense", "LlamaEngine.unloadForLifecycleDefense($reason)")
        return withContext(NonCancellable + llamaDispatcher) {
            if (destroyed.get() || _nativeCallTimedOut || !nativeLoaded || !shouldProceed()) {
                return@withContext false
            }
            unloadModelInner()
            _state.value is LlamaState.Initialized && loadedModelId == null
        }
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
        deferredVideoSliceRestore = null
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
            visionPrefillCoordinator.applyVisionTokenLimitsLocked(preset)
        }
    }

    /**
     * Optionally loads projector weights when the picker opens or an image is staged.
     * [VisionPrewarmPolicy] checks device headroom before the loopback request. The
     * server serializes it with Send and sizes compute buffers using the first image.
     * Skipping prewarm leaves the regular on-demand load available.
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

    internal fun residualAdapterAction(targetModelId: String): ResidualAdapterManager.LoadedModelAction =
        ResidualAdapterManager.loadedModelAction(
            targetModelId = targetModelId,
            loadedModelId = loadedModelId,
            loadedBackend = getLoadedBackend(),
            loadedIsMoe = loadedModelIsMoe,
            allowLiveApply = !ModelPrefsStore.isXiaomiDevice(),
        )

    internal fun needsResidualAdapterReload(): Boolean {
        val modelId = loadedModelId ?: return false
        return residualAdapterAction(modelId) == ResidualAdapterManager.LoadedModelAction.DEFERRED_RELOAD &&
            residualAdapterEnabledAtLoad != isResidualAdapterEnabled(context, modelId)
    }

    private fun isGeneratingOrProcessingUserPrompt(state: LlamaState): Boolean =
        state is LlamaState.Generating || state is LlamaState.ProcessingUserPrompt

    /** Applies the adapter on supported resident sessions. Other families use their saved setting on load. */
    suspend fun applyResidualAdapterLive(
        targetModelId: String,
        enabled: Boolean,
        verifiedPath: String?,
    ): Boolean {
        val targetSpec = ResidualAdapterManager.adapterForModelId(targetModelId) ?: return !enabled
        if (enabled && verifiedPath.isNullOrEmpty()) return false
        if (ModelPrefsStore.isXiaomiDevice()) return true

        // Signal cancellation before queuing work on the same dispatcher that
        // generation needs to release its native slot.
        if (residualAdapterAction(targetModelId) == ResidualAdapterManager.LoadedModelAction.APPLY_LIVE &&
            isGeneratingOrProcessingUserPrompt(state.value)
        ) {
            cancelGeneration()
            state.first { !isGeneratingOrProcessingUserPrompt(it) }
        }

        return withContext(llamaDispatcher) {
            if (!nativeLoaded || _nativeCallTimedOut ||
                residualAdapterAction(targetModelId) != ResidualAdapterManager.LoadedModelAction.APPLY_LIVE
            ) {
                ModelPrefsStore.setResidualAdapterEnabled(context, targetModelId, enabled)
                return@withContext true
            }

            // A new turn may have started while the dispatcher was being acquired.
            if (!isReady) return@withContext false

            val path = if (enabled) checkNotNull(verifiedPath) else ""
            val scale = if (enabled) targetSpec.defaultScale else ResidualAdapterManager.DISABLED_SCALE
            try {
                val rc = setResidualProjectionNative(path, scale)
                // Keep the preference and native mutation together even if the UI
                // is cancelled while the synchronous native update is in flight.
                if (rc == 0 || !enabled) {
                    ModelPrefsStore.setResidualAdapterEnabled(context, targetModelId, enabled)
                }
                Log.i(TAG, "residual_adapter live update (target=$targetModelId, enabled=$enabled, rc=$rc)")
                rc == 0
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Residual adapter live update failed", e)
                false
            }
        }
    }

    private fun syncResidualProjectionForModelLocked(modelInfo: ModelInfo, enabled: Boolean) {
        if (!nativeLoaded || _nativeCallTimedOut) return
        val spec = ResidualAdapterManager.adapterForModelId(modelInfo.id)
        val applicable = spec != null &&
            ResidualAdapterManager.isApplicableModel(modelInfo, getActiveBackend())
        if (!applicable || !enabled) {
            setResidualProjectionNative("", ResidualAdapterManager.DISABLED_SCALE)
            return
        }
        val verifiedPath = ResidualAdapterManager.verifiedPathOrNull(context, spec!!)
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
    suspend fun reapplySystemPrompt(prompt: String) =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            sessionCoordinator.reapplySystemPromptOnDispatcher(prompt)
        }

    suspend fun setSystemPrompt(prompt: String) =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            sessionCoordinator.setSystemPromptOnDispatcher(prompt)
        }

    internal fun prefersDirectRgbImagePrefill(): Boolean =
        !loadedModelIsMoe && !loadedDenseUsingEmbeddedServer

    suspend fun prefillImage(
        imageData: ByteArray,
        rawRgbBytes: ByteArray? = null,
        rawRgbWidth: Int = 0,
        rawRgbHeight: Int = 0,
    ) =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            visionPrefillCoordinator.prefillImageOnDispatcher(
                imageData = imageData,
                rawRgbBytes = rawRgbBytes,
                rawRgbWidth = rawRgbWidth,
                rawRgbHeight = rawRgbHeight,
            )
        }

    fun clearContextFoldStats() {
        _contextFoldStats.value = null
    }

    suspend fun resetPerformanceStats() = withContext(llamaDispatcher) {
        _contextFoldStats.value = null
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
        val contextUsedTokens: Int = 0,
        val contextLimitTokens: Int = 0,
    )

    suspend fun readPerformanceStatsSnapshot(): NativePerformanceStats = withContext(llamaDispatcher) {
        val server = lastServerTurnMetrics
        val native = if (server == null) readPerformanceStatsNative() else null
        LlamaPerformanceStatsParser.parseNativeStats(server, native, loadedContextSize)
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
     * Video prefill is available for MiniCPM-V 4.6 family versions and MiniCPM-o 5.5.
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
        visionPrefillCoordinator.prefillVideoFramesOnDispatcher(
            frames = frames,
            directRgbAllowed = prefersDirectRgbImagePrefill(),
            onProgress = onProgress,
        )
    }

    suspend fun clearContext() =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            sessionCoordinator.clearContextOnDispatcher()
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
            _contextFoldStats.value = null
            sessionCoordinator.resetContextWithSystemPromptOnDispatcher(prompt, toolEnabled, toolSchemasOverride)
        }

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
            _contextFoldStats.value = null
            sessionCoordinator.resetAndRestoreConversationOnDispatcher(
                turns,
                systemPrompt,
                toolEnabled,
                toolSchemasOverride,
            )
        }

    suspend fun restoreConversation(turns: List<ChatHistoryTurn>) =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            sessionCoordinator.restoreConversationOnDispatcher(turns)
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
        loadedDiagnostics = null
        loadedContextSize = 0
        loadedRequestedContextSize = 0
        preLoadMemAvailableMb = null
        lastPressureTier = 0
    }

    fun sendUserPrompt(
        message: String,
        predictLength: Int = AUTO_PREDICT_LENGTH
    ): Flow<String> = streamChatPrompt(message, predictLength, completion = null)

    internal fun isServerFirstActive(): Boolean =
        isReady && generationCoordinator.isServerFirstActive()

    internal fun streamToolFollowUp(
        results: List<com.mobiinfer.demo.tools.ToolExecutionResult>,
        forceFinalSynthesis: Boolean,
        legacyFallbackPrompt: String,
        predictLength: Int = AUTO_PREDICT_LENGTH,
        completion: ReplyCompletion?,
    ): Flow<String> = flow {
        require(results.isNotEmpty()) { "Tool follow-up results must not be empty!" }
        check(_state.value is LlamaState.ModelReady) {
            "Tool follow-up discarded due to: ${_state.value.javaClass.simpleName}"
        }
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            generationCoordinator.streamToolFollowUpTurn(
                collector = this@flow,
                results = results,
                forceFinalSynthesis = forceFinalSynthesis,
                legacyFallbackPrompt = legacyFallbackPrompt,
                predictLength = predictLength,
                completion = completion,
            )
        }
    }.flowOn(llamaDispatcher)

    internal fun streamChatPrompt(
        message: String,
        predictLength: Int = AUTO_PREDICT_LENGTH,
        completion: ReplyCompletion?,
    ): Flow<String> = flow {
        require(message.isNotEmpty()) { "User prompt must not be empty!" }
        check(_state.value is LlamaState.ModelReady) {
            "User prompt discarded due to: ${_state.value.javaClass.simpleName}"
        }
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = localApiCoordinator.isUserExposed,
        ) {
            generationCoordinator.streamTurn(this@flow, message, predictLength, completion)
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

    // One immutable instance per successful load, even when reloading the same ID.
    // Keep the native startup plan separate from the request used for reload checks.
    internal class LoadedModelDiagnostics(
        val model: ModelInfo,
        val backendLabel: String,
        val contextSizeTokens: Int,
        val requestedBudgetMb: Int?,
        statsJson: String?,
    ) {
        val startupBudgetMb = requestedBudgetMb?.let { MemoryPressureController.parseStartupBudgetMb(statsJson) }
        val draftFamily = MemoryPressureController.parseActiveDraftFamily(statsJson)
    }

    internal val loadedModelDiagnostics: LoadedModelDiagnostics?
        get() = loadedDiagnostics?.takeIf { it.model === loadedBinding.model }

    internal fun activeDraftFamilyFor(modelId: String): String? =
        loadedModelDiagnostics?.takeIf { it.model.id == modelId }?.draftFamily

    fun getLoadedContextSize(): Int? = loadedContextSize.takeIf { it > 0 }
    fun getLoadedRequestedContextSize(): Int? = loadedRequestedContextSize.takeIf { it > 0 }
    fun getLoadedElasticResize(): Boolean? = if (loadedMemoryBudgetMb > 0) loadedElasticResize else null
    fun getLoadedMemoryBudgetMb(): Int? = loadedMemoryBudgetMb.takeIf { it > 0 }
    fun getPreLoadMemAvailableMb(): Int? = preLoadMemAvailableMb
    fun isLoadedKvPaged(): Boolean = loadedKvPaged
    fun getLastPressureTier(): Int = lastPressureTier
    fun getLoadedModelId(): String? = loadedModelId
    fun getLoadedBackendLabel(): String =
        loadedBackendDescription.ifBlank {
            loadedBackend?.name ?: getActiveBackendDescription().ifBlank { getActiveBackend().name }
        }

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
        model.requireCurrentSelection(context)
        val isTargetMoe = model.expertsDirectory != null && getActiveBackend().isHexagonNpu
        withDualStackLlmLease(
            isTargetMoe = isTargetMoe,
            exposingExternalApi = true,
        ) {
            withContext(llamaDispatcher) {
                model.requireCurrentSelection(context)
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
                model.requireCurrentSelection(context)
                if (isReady && !reloadPending && !configStale && canReuseLoadedWeights(context, model)) return@withContext
                if (isReady || _state.value is LlamaState.Error) unloadModelInner()
                val mmproj = resolveEffectiveMmprojPath(context, model)
                loadModel(modelPath(context, model), mmproj, fromApiSettings = true)
            }
        }
    }

    internal suspend fun startLocalApi(
        port: Int = DEFAULT_LOCAL_API_PORT,
        credential: LocalApiKeyStore.Selection,
        lanEnabled: Boolean = false
    ): Int =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = true,
        ) {
            withContext(llamaDispatcher) {
                localApiCoordinator.startLocalApiOnDispatcher(port, credential, lanEnabled)
            }
        }

    /**
     * Zero-reload listener rebind: stops only the HTTP socket and re-binds
     * ([lanEnabled], [port]) with the current credential while keeping the loaded model, MoE
     * weights, and KV cache untouched in RAM.
     */
    suspend fun rebindLocalApi(
        lanEnabled: Boolean,
        port: Int = localApiCoordinator.currentExposedPort().takeIf { it > 0 } ?: DEFAULT_LOCAL_API_PORT,
    ): Int =
        withDualStackLlmLease(
            isTargetMoe = loadedModelIsMoe,
            exposingExternalApi = true,
        ) {
            withContext(llamaDispatcher) {
                localApiCoordinator.rebindLocalApiOnDispatcher(lanEnabled, port)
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
     * Leases the already-resident [model]'s embedded C++ `MoeRuntime` (`llama_model` +
     * `llama_context`) to an in-process Omni voice/duplex session with zero model reload
     * (`45s -> <0.5s`), parking `LlamaEngine`'s loopback HTTP listener, pressure poller,
     * and idle auto-unload while [block] runs and resuming seamlessly in `finally`.
     *
     * Note: callers such as [OmniVoiceSession] already hold an outer exclusive
     * [DualStackArbitrator.withLlmLease], so this method intentionally does NOT
     * re-enter [withDualStackLlmLease].
     */
    internal suspend fun <T> withBorrowedResidentLlm(
        model: ModelInfo,
        block: suspend (canBorrow: Boolean) -> T,
    ): T {
        if (destroyed.get() || _nativeCallTimedOut || !nativeLoaded) {
            return block(false)
        }
        check(!isLocalApiUserExposed) { "Stop the Local API before starting Omni" }

        val currentId = loadedModelId
        if (currentId != null && currentId != model.id) {
            unloadModel()
            check(!isLoadedForImageArbitration() && activeLocalServerPorts().isEmpty()) {
                "The existing chat runtime did not unload"
            }
            return block(false)
        }

        cancelVisionPrewarm()
        cancelGeneration()

        var borrowed = false
        return try {
            val canBorrowOnDispatcher = withContext(llamaDispatcher) {
                if (destroyed.get() || _nativeCallTimedOut || !nativeLoaded) {
                    return@withContext false
                }
                check(!isLocalApiUserExposed) { "Stop the Local API before starting Omni" }
                val loadedId = loadedModelId
                when {
                    loadedId == null -> {
                        if (_state.value is LlamaState.Error) {
                            unloadModelInner()
                        }
                        false
                    }
                    loadedId != model.id -> {
                        unloadModelInner()
                        check(!isLoadedForImageArbitration() && activeLocalServerPorts().isEmpty()) {
                            "The existing chat runtime did not unload"
                        }
                        false
                    }
                    _state.value is LlamaState.ModelReady && (loadedModelIsMoe || loadedDenseUsingEmbeddedServer) -> {
                        cancelVisionPrewarm()
                        cancelGeneration()
                        pressureController.detach()
                        localApiCoordinator.stopLocalApiOnDispatcher()
                        stopLocalApiNative()
                        localApiCoordinator.resetState(stopService = false)
                        borrowed = true
                        _state.value = LlamaState.Generating
                        RuntimeLogBuffer.log("omni", "Leasing resident ${model.id} LLM to Omni session")
                        true
                    }
                    else -> {
                        unloadModelInner()
                        check(!isLoadedForImageArbitration() && activeLocalServerPorts().isEmpty()) {
                            "The existing chat runtime did not unload"
                        }
                        false
                    }
                }
            }
            block(canBorrowOnDispatcher)
        } finally {
            if (borrowed) withContext(NonCancellable + llamaDispatcher) {
                if (!destroyed.get() && nativeLoaded && !_nativeCallTimedOut && loadedModelId == model.id) {
                    // Slot 0 KV cache was cleared for Omni; keep ServerFirstChatBridge's
                    // conversation messages intact so the next Server-First HTTP turn
                    // replays the full history into the fresh slot, while marking legacy
                    // JNI history unsynced so any JNI fallback turn also syncs first.
                    nativeHistorySyncedWithBridge = false
                    pendingNativeVideoPrefill = false
                    consumeDeferredVideoSliceRestoreLocked()
                    lastServerTurnMetrics = null
                    val statsJson = runCatchingNonCancellation { nativeMoeStats() }.getOrNull()
                    MemoryPressureController.parseMmprojLoadedFromStats(statsJson)?.let {
                        visionLoadedOnServer = it
                    }
                    lifecycleTracker.recordContextReset("omni_borrowed_llm")
                    if (loadedModelIsMoe || loadedDenseUsingEmbeddedServer) {
                        localApiCoordinator.ensureSilentLoopbackListenerLocked()
                    }
                    if (_state.value is LlamaState.Generating) {
                        _state.value = LlamaState.ModelReady
                    }
                    pressureController.attach()
                    RuntimeLogBuffer.log("omni", "Resumed resident ${model.id} LLM after Omni session")
                }
            }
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

    internal suspend fun releaseModelForDownload(modelId: String) = withContext(llamaDispatcher) {
        if (loadedModelId != modelId) return@withContext
        check(!_nativeCallTimedOut && !isActivelyBusyForImageArbitration()) {
            context.getString(R.string.toast_please_wait_model)
        }
        unloadModelInner()
        check(loadedModelId != modelId) { context.getString(R.string.toast_please_wait_model) }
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
        deferredVideoSliceRestore = null
        visionPrefillCoordinator.resetAppliedTokenLimits()
        serverFirstBridge.reset(clearSystemPrompt = true, clearToolSchemas = true)
        pendingNativeImages.clear()
        _contextFoldStats.value = null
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
            loadedBinding.clear()
            _state.value = LlamaState.UnloadingModel
            stopLocalApiNative()
            localApiCoordinator.resetState(stopService = true)
            unload()
            lifecycleTracker.recordModelUnloaded("unload_model")
            loadedBackend = null
            loadedBackendDescription = ""
            preLoadMemAvailableMb = null
            lastPressureTier = 0
            _state.value = LlamaState.Initialized
            HtpLifecycleDefenseManager.onEngineUnloadedOrDestroyed()
            RuntimeLogBuffer.log("model", "Unloaded model")
            Log.i(TAG, "Model unloaded")
        }
    }

    fun resetToInitialized() {
        detachPressureOwner()
        loadedBinding.clear()
        loadedBackend = null
        loadedBackendDescription = ""
        preLoadMemAvailableMb = null
        lastPressureTier = 0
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
                loadedBinding.clear()
                _state.value = LlamaState.UnloadingModel
                stopLocalApiNative()
                localApiCoordinator.resetState(stopService = true)
                unload()
                loadedBackend = null
                loadedBackendDescription = ""
                preLoadMemAvailableMb = null
                lastPressureTier = 0
                _state.value = LlamaState.Initialized
                HtpLifecycleDefenseManager.onEngineUnloadedOrDestroyed()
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
                    HtpLifecycleDefenseManager.onEngineUnloadedOrDestroyed()
                }
                loadedBinding.clear()
                loadedBackend = null
                loadedBackendDescription = ""
                preLoadMemAvailableMb = null
                lastPressureTier = 0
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
        loadedDiagnostics = null
        loadedBinding.clear()
        lastDestroyLatch.set(destroyCompleted)
        synchronized(Companion) {
            LocalApiForegroundService.stop(context)
            if (_nativeCallTimedOut) {
                Log.w(TAG, "Skipping native destroy after timeout; restart the app")
                adpfHint.close()
                pressureController.shutdown()
                llamaScope.cancel()
                _state.value = LlamaState.Uninitialized
                destroyCompleted.countDown()
                HtpLifecycleDefenseManager.onEngineUnloadedOrDestroyed()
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
                        loadedDiagnostics = null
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
                        loadedBinding.clear()
                        _state.value = LlamaState.Uninitialized
                        destroyCompleted.countDown()
                        HtpLifecycleDefenseManager.onEngineUnloadedOrDestroyed()
                        llamaScope.cancel()
                    }
                }
            }
            if (instance === this) instance = null
        }
    }

}
