package com.mobiinfer.demo

import android.content.Context
import android.os.Build
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.Executors
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference
import kotlin.coroutines.CoroutineContext

// Debug APKs may intentionally omit the optional imagegen bundle. Keep
// linker diagnostics in the cause, not in the UI or API response.
internal inline fun imageNativeInitError(unavailable: () -> String, initNative: () -> Unit): ImageState.Error? =
    try {
        initNative()
        null
    } catch (e: kotlinx.coroutines.CancellationException) {
        throw e
    } catch (e: UnsatisfiedLinkError) {
        ImageState.Error(IllegalStateException(unavailable(), e))
    } catch (e: Exception) {
        ImageState.Error(e)
    }

/**
 * Runs ImageGen native initialization behind a two-stage ARM64 CPU capability gate:
 * 1. Check the standalone ARM64 probe (with a `/proc/cpuinfo` fallback)
 *    before `System.loadLibrary("imagegen")` is even attempted.
 * 2. Authoritative post-`dlopen` kernel `getauxval(AT_HWCAP)` check inside
 *    baseline-compiled `libimagegen.so` before runtime setup or `sdcpp` init.
 */
internal inline fun imageNativeInitWithCpuGate(
    unavailable: () -> String,
    preLoadCpuUnsupportedReason: () -> String?,
    loadLibrary: () -> Unit,
    nativeCpuUnsupportedReason: () -> String?,
    configureRuntime: () -> Unit,
): ImageState = imageNativeInitError(unavailable) {
    preLoadCpuUnsupportedReason()?.let { reason ->
        throw UnsupportedOperationException(reason)
    }
    loadLibrary()
    nativeCpuUnsupportedReason()?.let { reason ->
        throw UnsupportedOperationException(reason)
    }
    configureRuntime()
} ?: ImageState.Initialized

internal fun imageNativeUnsupportedDeviceReason(
    sdkInt: Int,
    socModel: String,
    backendDescription: String = "",
): String? {
    if (sdkInt < 29) {
        return "Image generation requires Android 10 (API 29) or newer"
    }
    val probedArch = HexagonArch.archVersionFromBackendDescription(backendDescription)
    // A backend may describe its selected Skel. A known legacy SoC must
    // still block loading if that description contradicts the device.
    val unsupportedArch = probedArch?.takeIf { it < HexagonArch.V73.version }
        ?: HexagonArch.knownUnsupportedSocArch(socModel)
    return unsupportedArch?.let {
        "Image generation requires Hexagon v73 or newer, but this device reports Hexagon v$it"
    }
}

internal inline fun imageNativeInitWithDeviceGate(
    sdkInt: Int,
    socModel: String,
    backendDescription: String,
    unavailable: () -> String,
    preLoadCpuUnsupportedReason: () -> String?,
    loadLibrary: () -> Unit,
    nativeCpuUnsupportedReason: () -> String?,
    configureRuntime: () -> Unit,
): ImageState = imageNativeInitWithCpuGate(
    unavailable = unavailable,
    preLoadCpuUnsupportedReason = {
        imageNativeUnsupportedDeviceReason(sdkInt, socModel, backendDescription) ?: preLoadCpuUnsupportedReason()
    },
    loadLibrary = loadLibrary,
    nativeCpuUnsupportedReason = nativeCpuUnsupportedReason,
    configureRuntime = configureRuntime,
)

/** Every input to native initialization belongs to the shared engine, not its last caller. */
internal data class ImageModelSession(
    val modelId: String,
    val diffusionModelPath: String,
    val llmPath: String? = null,
    val vaePath: String? = null,
    val tokenizerPath: String? = null,
    val nThreads: Int = 0,
    val backend: String = ImageEngine.DEFAULT_BACKEND,
    val connectorsPath: String? = null,
    val moeManifestPath: String? = null,
    val moeMode: Int = ImageEngine.MOE_MODE_OFF,
    val moeBackend: String = "cpu",
    val moeBudgetMb: Long = 0L,
    val audioVaePath: String? = null,
    val llmVisionPath: String? = null,
    val weightsOverridePath: String? = null,
    val paramsBackend: String? = null,
    val maxVram: String? = null,
    val disablePrefetch: Boolean = false,
    val h3Video: Boolean = false,
) {
    fun canReuse(loaded: ImageModelSession?, isLoaded: Boolean, state: ImageState): Boolean =
        isLoaded && state is ImageState.Ready && this == loaded

    companion object {
        fun forModel(context: Context, model: ModelInfo, maxVramOverride: String? = null) = ImageModelSession(
            modelId = model.id,
            diffusionModelPath = ModelStorage.modelPath(context, model),
            llmPath = ModelStorage.imageTextEncoderPath(context, model),
            vaePath = ModelStorage.imageVaePath(context, model),
            tokenizerPath = ModelStorage.imageTokenizerPath(context, model),
            connectorsPath = ModelStorage.imageConnectorsPath(context, model),
            moeManifestPath = ModelStorage.imageMoeManifestPath(context, model),
            audioVaePath = ModelStorage.imageAudioVaePath(context, model),
            llmVisionPath = ModelStorage.imageLlmVisionPath(context, model),
            weightsOverridePath = ModelStorage.imageWeightsOverridePath(context, model),
            paramsBackend = if (model.isH3Video) "diffusion=disk,te=cpu,vae=disk" else null,
            maxVram = maxVramOverride ?: if (model.isH3Video) "2" else null,
            disablePrefetch = model.isH3Video,
            h3Video = model.isH3Video,
            backend = if (model.isH3Video) "diffusion=HTP0,te=cpu,vae=HTP0" else ImageEngine.DEFAULT_BACKEND,
        )
    }
}

sealed class ImageState {
    object Uninitialized : ImageState()
    object Initializing : ImageState()
    /** Native runtime is idle. No diffusion model has been loaded yet. */
    object Initialized : ImageState()
    object LoadingModel : ImageState()
    object Ready : ImageState()
    object Generating : ImageState()
    data class Error(val exception: Exception) : ImageState()
}

/**
 * Text-to-image engine backed by stable-diffusion.cpp.
 *
 * stable-diffusion.cpp ships its own ggml, so it is built into a separate
 * native library ("imagegen") loaded independently of the llama "mobiinfer"
 * library. All native calls are serialised on a single-threaded dispatcher.
 */
class ImageEngine private constructor(
    private val context: Context?,
    private val autoInit: Boolean = true,
    private val onNativeFree: (() -> Unit)? = null,
    private val onNativeGenerateVideo: (() -> Array<Any>?)? = null,
) {
    private constructor(context: Context) : this(context, autoInit = true, onNativeFree = null, onNativeGenerateVideo = null)
    companion object {
        private val TAG = ImageEngine::class.java.simpleName

        // Stages reported by the native step callback (see imagegen_stage_t).
        // The step/steps pair only makes sense inside one stage.
        const val STAGE_LOADING = 0
        const val STAGE_ENCODING = 1
        const val STAGE_SAMPLING = 2
        const val STAGE_DECODING = 3
        const val STAGE_DONE = 4
        // The encoder's weights were dropped after the previous prompt (the draw
        // released them so the VAE and the diffusion model get the memory) and
        // are being faulted back in. Same phase as STAGE_ENCODING, different
        // words: the user is waiting on a reload, not on the prompt.
        const val STAGE_RELOADING = 5

        const val MOE_MODE_OFF = 0
        const val MOE_MODE_AUTO = 1
        const val MOE_MODE_REQUIRED = 2

        const val DEFAULT_BACKEND = "diffusion=HTP0,te=HTP0,vae=HTP0"

        private val VALID_MOE_BACKENDS = setOf("", "cpu", "auto", "htp", "htp0")

        internal fun normalizeMoeBackend(raw: String): String {
            val normalized = raw.trim().lowercase(java.util.Locale.ROOT)
            require(normalized in VALID_MOE_BACKENDS) {
                "Invalid moeBackend '$raw' (expected '', 'cpu', 'auto', 'htp', or 'htp0')"
            }
            return if (normalized == "htp0") "htp" else normalized
        }

        internal fun validateMoeConfig(moeMode: Int, moeBackend: String, moeManifestPath: String?): String {
            require(moeMode in MOE_MODE_OFF..MOE_MODE_REQUIRED) {
                "Invalid moeMode $moeMode (expected 0=OFF, 1=AUTO, 2=REQUIRED)"
            }
            val normalizedBackend = normalizeMoeBackend(moeBackend)
            if (moeMode == MOE_MODE_REQUIRED) {
                require(!moeManifestPath.isNullOrBlank()) {
                    "MoE mode REQUIRED requires a non-empty moeManifestPath"
                }
            }
            return normalizedBackend
        }

        private const val INIT_TIMEOUT_MS = 30_000L
        private const val MAX_VIDEO_DIMENSION = 4096L
        private const val MAX_VIDEO_FPS = 240L
        private const val IDLE_VIDEO_RELEASE_RETRY_MS = 100L

        // A text encode never finishes this fast on a phone; anything shorter is
        // a phase announcement mistaken for the end of the encode.
        private const val MIN_ENCODE_MS = 100L

        // One bridge for the whole process; rebuilt engines re-point it.
        private val sharedBridge = Bridge(null)

        private fun bridgeFor(engine: ImageEngine): Bridge = sharedBridge.also { it.engine = engine }

        @Volatile
        private var instance: ImageEngine? = null

        // Dedicated single native thread shared process-wide: libimagegen.so
        // owns a single global g_ctx, so every instance must serialize
        // dlopen/init/generate/free onto this thread without ever shutting it
        // down per instance. Keeping it off Dispatchers.IO avoids
        // limitedParallelism(1) queuing behind unrelated IO work.
        private val nativeExecutor = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "imagegen-native").apply { isDaemon = true }
        }
        internal val nativeDispatcher = nativeExecutor.asCoroutineDispatcher()

        private val nativeEnvLock = Any()
        @Volatile
        private var nativeEnvConfigured = false

        fun getInstanceOrNull(): ImageEngine? = synchronized(this) {
            instance?.takeUnless { it.isDestroyed }
        }

        fun getInstance(context: Context): ImageEngine =
            getOrCreateInstance { ImageEngine(context.applicationContext) }

        internal fun getOrCreateInstance(factory: () -> ImageEngine): ImageEngine =
            synchronized(this) {
                instance?.takeUnless { it.isDestroyed }
                    ?: factory().also { instance = it }
            }

        internal fun createForTest(
            initiallyLoaded: Boolean = false,
            session: ImageModelSession? = null,
            onNativeFree: (() -> Unit)? = null,
            onNativeGenerateVideo: (() -> Array<Any>?)? = null,
        ): ImageEngine = ImageEngine(
            context = null,
            autoInit = false,
            onNativeFree = onNativeFree,
            onNativeGenerateVideo = onNativeGenerateVideo,
        ).also { engine ->
            if (initiallyLoaded) {
                engine.isLoaded = true
                engine.loadedSession = session
                engine._state.value = ImageState.Ready
            }
        }

        internal fun resetSingletonForTest() {
            synchronized(this) {
                instance = null
                lastDestroyLatch.set(null)
            }
        }

        private val lastDestroyLatch = AtomicReference<CountDownLatch?>(null)

        /**
         * Bounded synchronous teardown of an idle [ImageEngine] (or awaiting
         * an already-in-flight `destroy()`) for `onTaskRemoved`. Never frees
         * an actively loading/initializing/generating engine to avoid native
         * UAF, and routes teardown through [DualStackArbitrator.destroyImageEngineAsync]
         * so the FIFO teardown generation fence is preserved on timeout.
         */
        internal fun tearDownIdleForTaskRemovalBounded(timeoutMs: Long): Boolean {
            val live = getInstanceOrNull()
            val latch = if (live != null) {
                if (DualStackArbitrator.isProcessImageBusy()) {
                    return false
                }
                if (!live.isLoaded) {
                    return true
                }
                DualStackArbitrator.destroyImageEngineAsync(live)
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

        private val DEFAULT_SHIPPED_IMAGE_SKELS = HexagonArch.ALL_SKEL_TAGS

        /**
         * Resolves the Hexagon DSP arch parameter to pass to the vendored
         * stable-diffusion.cpp backend (scoped to imagegen, without mutating
         * process-global `GGML_HEXAGON_ARCH`), or `null` to let the backend
         * query `htpdrv_get_arch()` directly from the DSP at runtime.
         */
        internal fun resolveHexagonArch(
            soc: String,
            availableSkels: Set<String> = DEFAULT_SHIPPED_IMAGE_SKELS,
            backendDescription: String = "",
        ): Pair<String?, String> {
            val resolvedArch = HexagonArch.resolve(backendDescription, soc)
            val mapped = resolvedArch?.skelTag
            val shippedLabel = availableSkels.sorted().joinToString(",")
            if (mapped == null) {
                return null to "unrecognised SoC '$soc'; deferring to imagegen DSP auto-detect (shipped skels: $shippedLabel)"
            }
            if (mapped in availableSkels) {
                val sourceLabel = if (HexagonArch.fromBackendDescription(backendDescription) != null) {
                    "backend '$backendDescription'"
                } else {
                    "SoC '$soc'"
                }
                return mapped to "$sourceLabel -> $mapped"
            }
            val targetNum = resolvedArch.version
            val fallback = availableSkels
                .mapNotNull { s -> s.removePrefix("v").toIntOrNull()?.let { it to s } }
                .filter { (num, _) -> num <= targetNum }
                .maxByOrNull { (num, _) -> num }
                ?.second
            return if (fallback != null) {
                fallback to "SoC '$soc' maps to $mapped, not in shipped skels ($shippedLabel); falling back to $fallback"
            } else {
                null to "SoC '$soc' maps to $mapped, no compatible skel in ($shippedLabel); deferring to imagegen DSP auto-detect"
            }
        }
    }

    // Shares the process-wide single native thread so cross-instance teardown
    // and reload strictly serialize against libimagegen's global g_ctx.
    private val imageDispatcher = nativeDispatcher
    private val imageScope = CoroutineScope(imageDispatcher + SupervisorJob())

    private val _state = MutableStateFlow<ImageState>(ImageState.Uninitialized)
    val state: StateFlow<ImageState> = _state.asStateFlow()

    @Volatile
    var isLoaded = false
        private set

    @Volatile
    internal var loadedSession: ImageModelSession? = null
        private set

    // ---- phase timings of the most recent draw -------------------------
    // Kept on the engine rather than in the UI: they describe the model and
    // the device, not one bubble. The tool flow prepares the engine minutes
    // before it draws and reloads the chat model afterwards, so a UI object
    // created at "start" has almost no elapsed time to reason from.
    // Read from the progress callback (native thread) and from the UI thread.
    @Volatile private var encodeStartedAt = 0L
    @Volatile private var samplingStartedAt = 0L
    @Volatile private var decodeStartedAt = 0L
    @Volatile private var lastEncodeMs = 0L
    @Volatile private var lastDecodeMs = 0L
    @Volatile private var lastStepMs = 0L

    /** Wall time from the draw's start to its first denoising step. */
    val encodeMs: Long get() = lastEncodeMs

    /** Wall time of the last denoising step; 0 before the first one. */
    val stepMs: Long get() = lastStepMs

    /** Wall time of the VAE decode; 0 until it has run. */
    val decodeMs: Long get() = lastDecodeMs

    /**
     * Called by the progress bridge; [elapsed] is the step's own duration.
     *
     * [step] matters: the wrapper announces every phase change as a step-less
     * event, so the first SAMPLING event is "denoising is starting", not "the
     * first step is done". Measuring the encode phase on that event produced a
     * ~1 ms encode time (the announcement lands as the encoder exits), which
     * was then saved and made every later estimate jump straight to the end of
     * the encoding band.
     */
    internal fun onNativeStep(stage: Int, step: Int, elapsedMs: Double) {
        val now = SystemClock.elapsedRealtime()
        when (stage) {
            STAGE_SAMPLING -> {
                if (samplingStartedAt == 0L) samplingStartedAt = now
                // Only a real step finishes the encode phase.
                if (step > 0 && lastEncodeMs == 0L && encodeStartedAt > 0L) {
                    val measured = now - encodeStartedAt
                    // A sub-100 ms reading cannot be a real text encode on this
                    // hardware; keep the previous value instead of poisoning the
                    // stored one.
                    if (measured >= MIN_ENCODE_MS) lastEncodeMs = measured
                }
                if (elapsedMs > 0.0) lastStepMs = elapsedMs.toLong()
            }
            STAGE_DECODING -> {
                if (decodeStartedAt == 0L) decodeStartedAt = now
            }
            STAGE_RELOADING -> Unit
        }
    }

    @Volatile
    var modelVersion: String = "Unknown"
        private set

    private external fun nativeCheckCpuSupport(): String?
    private external fun nativeConfigureRuntime(filesDir: String, adspLibDir: String)
    private external fun nativeInit(
        diffusionModelPath: String, llmPath: String, vaePath: String,
        tokenizerPath: String, nThreads: Int, backend: String,
        hexagonArch: Int, hexagonStatus: Int, ramTier: Int, vmemTier: Int, policyFlags: Int,
    ): Boolean
    private external fun nativeInitEx(
        diffusionModelPath: String, llmPath: String, vaePath: String,
        tokenizerPath: String, connectorsPath: String,
        moeManifestPath: String, moeMode: Int, moeBackend: String, moeBudgetMb: Long,
        nThreads: Int, backend: String,
        hexagonArch: Int, hexagonStatus: Int, ramTier: Int, vmemTier: Int, policyFlags: Int,
    ): Boolean
    private external fun nativeMoeReportedBytes(): Long
    private external fun nativeInitVideo(
        diffusionModelPath: String, llmPath: String, vaePath: String, connectorsPath: String,
        llmVisionPath: String, audioVaePath: String, weightsOverridePath: String,
        maxVram: String, disablePrefetch: Boolean, paramsBackend: String,
        nThreads: Int, backend: String,
        hexagonArch: Int, hexagonStatus: Int, ramTier: Int, vmemTier: Int, policyFlags: Int,
    ): Boolean
    private external fun nativeGenerateVideo(
        prompt: String, width: Int, height: Int, frames: Int, fps: Int, steps: Int,
        cfg: Float, seed: Long, sigmas: FloatArray?, vaeTileSize: Int, vaeTileHeight: Int,
        temporalTiling: Boolean
    ): Array<Any>?
    // Returns the seed the image was drawn with (>= 0), or -1 on failure.
    private external fun nativeGenerate(
        prompt: String, negative: String,
        width: Int, height: Int, steps: Int, cfg: Float,
        seed: Long, outPngPath: String
    ): Long
    private external fun nativeLastError(): String
    // Receives onStep/onPreview from the native generation thread.
    private external fun nativeSetProgressListener(listener: Any?)
    private external fun nativeModelVersion(): String
    private external fun nativeFree()

    /**
     * Live generation progress. The object is also handed to native code,
     * which calls [onStep] / [onPreview] on the generation thread; both are
     * invoked through this interface so the JNI lookup always finds them.
     */
    interface ProgressListener {
        /**
         * [stage] is one of the STAGE_* constants, and the step/steps pair only
         * means something inside that stage: loading counts tensors, sampling
         * counts denoising steps and the tiled VAE decode counts tiles.
         * [samplePass] numbers the sampling batches of one generate call.
         * Returns false to cancel the generation.
         */
        fun onStep(samplePass: Int, stage: Int, step: Int, steps: Int, elapsedMs: Double): Boolean

        /**
         * Downscaled RGB preview (width*height*3 bytes) of the current latent.
         * Only pass 1 is reported: a later pass restarts from noise and would
         * make the picture jump back to a blur.
         */
        fun onPreview(samplePass: Int, step: Int, width: Int, height: Int, rgb: ByteArray)
    }

    @Volatile
    private var progressListenerOwner: Long = -1L

    @Volatile
    var progressListener: ProgressListener? = null
        private set

    /**
     * Installs [listener] for the generation identified by [token]. A later
     * generation replaces it; only the owner may clear it again, which kept a
     * previous run's cleanup from silencing the next one.
     */
    @Synchronized
    fun setProgressListener(token: Long, listener: ProgressListener?) {
        if (listener == null) {
            if (progressListenerOwner != token) return
            progressListener = null
            progressListenerOwner = -1L
            return
        }
        progressListener = listener
        progressListenerOwner = token
    }

    // Stable JNI target: native keeps a global reference to it for the whole
    // process, so it must never be replaced by a new engine instance.
    private val bridge: Bridge = bridgeFor(this)

    /**
     * True while nativeGenerate() is on the native thread. Freeing the context
     * underneath a running generate would be a use-after-free, so destroy()
     * and destroyIfLoaded() wait for it instead.
     */
    @Volatile
    var isGenerating = false
        private set

    // Resolved once the library is loaded (or loading failed). Every native
    // entry point awaits it, so loadModel can never race the initial dlopen.
    private val initialized = CompletableDeferred<Boolean>()

    init {
        if (!autoInit) {
            initialized.complete(true)
        } else {
            val appCtx = requireNotNull(context)
            imageScope.launch {
                val soc = LlamaEngine.deviceSocModel
                val policy = RuntimeCapabilities.awaitImagePolicy(appCtx)
                val backend = LlamaEngine.getActiveBackendDescription()
                val result = imageNativeInitWithDeviceGate(
                    sdkInt = Build.VERSION.SDK_INT,
                    socModel = soc,
                    backendDescription = backend,
                    unavailable = { appCtx.getString(R.string.imagegen_native_unavailable) },
                    preLoadCpuUnsupportedReason = {
                        check(_state.value is ImageState.Uninitialized)
                        _state.value = ImageState.Initializing
                        CpuFeatures.imageGenCpuUnsupportedReason()
                            ?: if (policy == null) appCtx.getString(R.string.imagegen_backend_unavailable) else null
                    },
                    loadLibrary = {
                        // Load first: nativeCheckCpuSupport and nativeConfigureRuntime live
                        // in libimagegen.so (itself compiled as baseline armv8-a). All Hexagon
                        // and sdcpp runtime knobs (hostbuf, conv2d, parallel load, capacity
                        // margin, TE cut stride, segment profiling, mbuf) are passed explicitly
                        // via imagegen_init_v2() without mutating process-global GGML_HEXAGON_*
                        // environment variables.
                        Log.i(TAG, "Loading native library for image generation...")
                        System.loadLibrary("imagegen")
                    },
                    nativeCpuUnsupportedReason = { nativeCheckCpuSupport() },
                    configureRuntime = {
                        // Configure runtime log path and idempotently merge ADSP_LIBRARY_PATH
                        // once per process without touching GGML_HEXAGON_* env vars.
                        synchronized(nativeEnvLock) {
                            if (!nativeEnvConfigured) {
                                nativeConfigureRuntime(
                                    appCtx.filesDir.absolutePath,
                                    appCtx.applicationInfo.nativeLibraryDir,
                                )
                                nativeEnvConfigured = true
                            }
                        }
                        nativeSetProgressListener(bridge)
                        Log.i(TAG, "Imagegen native library loaded")
                    },
                )
                // A busy chat can reject the first draw after dlopen. Publish
                // idle before waking awaitInitialized(), even if loadModel()
                // never runs, so the next request can acquire either stack.
                _state.value = result
                if (result is ImageState.Error) {
                    Log.e(TAG, "Failed to load native library", result.exception)
                }
            }.also { job ->
                job.invokeOnCompletion { cause ->
                    initialized.complete(cause == null && _state.value !is ImageState.Error)
                }
            }
        }
    }

    /**
     * Static JNI target: native holds a reference to this object, not to the
     * engine, so a recreated engine does not leave a dangling listener.
     */
    internal class Bridge(@Volatile var engine: ImageEngine?) {
        @Suppress("unused")  // called from native
        fun onStep(pass: Int, stage: Int, step: Int, steps: Int, elapsedMs: Double): Boolean {
            val current = engine ?: return true
            // Timings are recorded even when no UI is listening: they belong
            // to the engine, and the listener is installed late (after a model
            // load) or removed right after a draw.
            current.onNativeStep(stage, step, elapsedMs)
            return current.progressListener?.onStep(pass, stage, step, steps, elapsedMs) ?: true
        }

        @Suppress("unused")  // called from native
        fun onPreview(pass: Int, step: Int, width: Int, height: Int, rgb: ByteArray) {
            engine?.progressListener?.onPreview(pass, step, width, height, rgb)
        }
    }

    internal suspend fun awaitInitialized(): Boolean {
        // Bounded wait with an explicit reason: a build without
        // libimagegen.so, or a dlopen that died, must not leave the caller
        // hanging on a deferred nobody will complete.
        val ok = withTimeoutOrNull(INIT_TIMEOUT_MS) { initialized.await() }
            ?: run {
                CriticalLog.log("imagegen", "native library init timed out (${INIT_TIMEOUT_MS} ms)")
                throw IllegalStateException("Imagegen native library did not finish loading")
            }
        if (ok && autoInit && LlamaEngine.runtimeCapabilities?.imagePolicy(lowMemory = false) == null) {
            lastError = requireNotNull(context).getString(R.string.imagegen_backend_unavailable)
            return false
        }
        if (!ok) {
            val error = state.value as? ImageState.Error
                ?: throw IllegalStateException("Imagegen native library failed to load")
            lastError = error.exception.message
        }
        return ok
    }

    /**
     * Frees the native context if one is loaded, and waits for it to happen on
     * the image dispatcher. Needed before loading another checkpoint: the
     * native side has a single global context, and [loadModel] must not run
     * while a previous context is still alive.
     */
    suspend fun destroyIfLoaded() {
        if (!isLoaded) return
        // Serialised on the native thread: if a generate is running there it
        // finishes first, because it occupies that same thread.
        withContext(imageDispatcher) { freeNative() }
    }

    private fun freeNative() {
        // A freed context has no meaningful error left; keeping it would show
        // a stale message on the next attempt.
        lastError = null
        if (!isLoaded) return
        try {
            onNativeFree?.invoke() ?: nativeFree()
        } catch (t: Throwable) {
            try {
                Log.w(TAG, "nativeFree failed", t)
            } catch (_: RuntimeException) {
            }
        }
        isLoaded = false
        loadedSession = null
        _state.value = ImageState.Uninitialized
        HtpLifecycleDefenseManager.onEngineUnloadedOrDestroyed()
        try {
            Log.i(TAG, "Image engine freed")
        } catch (_: RuntimeException) {
        }
    }

    /** Integer-only cross-runtime arena bytes reported by the external MoE executor (0 when off). */
    suspend fun moeReportedBytes(): Long = withContext(imageDispatcher) {
        if (isLoaded && !destroyed) {
            runCatchingNonCancellation { nativeMoeReportedBytes() }.getOrDefault(0L)
        } else {
            0L
        }
    }

    internal fun canReuse(session: ImageModelSession): Boolean =
        !isDestroyed && session.canReuse(loadedSession, isLoaded, state.value)

    internal suspend fun loadModel(session: ImageModelSession): Boolean = session.loadOnImageThread()

    private suspend fun ImageModelSession.loadOnImageThread(): Boolean = withContext(imageDispatcher) {
        CriticalLog.log("imagegen", "loadModel scheduled on the native thread")
        if (destroyed) {
            lastError = "Image engine was destroyed"
            return@withContext false
        }
        if (!awaitInitialized()) return@withContext false
        if (destroyed) {
            lastError = "Image engine was destroyed"
            return@withContext false
        }
        val appCtx = requireNotNull(context)
        val policy = LlamaEngine.runtimeCapabilities?.imagePolicy(RuntimeCapabilities.lowMemory(appCtx))
        if (policy == null) {
            lastError = appCtx.getString(R.string.imagegen_backend_unavailable)
            return@withContext false
        }
        val normalizedMoeBackend = validateMoeConfig(moeMode, moeBackend, moeManifestPath)
        require(moeBudgetMb >= 0L) { "moeBudgetMb must be non-negative: $moeBudgetMb" }
        check(File(diffusionModelPath).exists()) { "Diffusion model not found: $diffusionModelPath" }
        if (!llmPath.isNullOrBlank()) {
            check(File(llmPath).exists()) { "Text encoder not found: $llmPath" }
        }
        if (!vaePath.isNullOrBlank()) {
            check(File(vaePath).exists()) { "VAE not found: $vaePath" }
        }
        if (!tokenizerPath.isNullOrBlank()) {
            check(File(tokenizerPath).exists()) { "Tokenizer not found: $tokenizerPath" }
        }
        if (!audioVaePath.isNullOrBlank()) {
            check(File(audioVaePath).exists()) { "Audio VAE not found: $audioVaePath" }
        }
        if (!llmVisionPath.isNullOrBlank()) {
            check(File(llmVisionPath).exists()) { "LLM vision projector not found: $llmVisionPath" }
        }
        if (!weightsOverridePath.isNullOrBlank()) {
            check(File(weightsOverridePath).exists()) { "Weights override not found: $weightsOverridePath" }
        }
        if (moeMode == MOE_MODE_REQUIRED) {
            val manifest = requireNotNull(moeManifestPath)
            check(File(manifest).exists()) { "MoE manifest not found: $manifest" }
        }

        lastError = null
        // DiT + text encoder + VAE are mmapped/loaded into RAM by sdcpp; the
        // file sizes are a good enough upper bound for deciding whether the
        // language model must be unloaded first.
        estimatedFootprintBytes = listOfNotNull(
            File(diffusionModelPath), llmPath?.let { File(it) }, vaePath?.let { File(it) }, tokenizerPath?.let { File(it) }
        ).sumOf { it.length() }

        try {
            _state.value = ImageState.LoadingModel
            Log.i(TAG, "Initializing imagegen: dit=$diffusionModelPath te=${llmPath ?: "-"} vae=${vaePath ?: "-"} backend=$backend")
            CriticalLog.log("imagegen", "new_sd_ctx start (footprint ${estimatedFootprintBytes / (1024 * 1024)} MB)")
            val useExtInit = !connectorsPath.isNullOrBlank() ||
                moeMode == MOE_MODE_REQUIRED ||
                (moeMode == MOE_MODE_AUTO && !moeManifestPath.isNullOrBlank())
            val ok = if (h3Video) {
                nativeInitVideo(
                    diffusionModelPath, llmPath ?: "", vaePath ?: "", connectorsPath ?: "",
                    llmVisionPath ?: "", audioVaePath ?: "", weightsOverridePath ?: "",
                    maxVram ?: "", disablePrefetch, paramsBackend ?: "",
                    nThreads, backend,
                    policy.arch, policy.status.nativeCode, policy.ramTier.nativeCode,
                    policy.vmemTier.nativeCode, policy.flags,
                )
            } else if (useExtInit) {
                // The MoE provider can dlopen libmobiinfer.so before either chat or TTS starts.
                if (moeMode != MOE_MODE_OFF && !moeManifestPath.isNullOrEmpty()) {
                    CpuFeatures.preloadBestGgmlCpu()
                }
                nativeInitEx(
                    diffusionModelPath, llmPath ?: "", vaePath ?: "",
                    tokenizerPath ?: "", connectorsPath ?: "",
                    moeManifestPath ?: "", moeMode, normalizedMoeBackend, moeBudgetMb,
                    nThreads, backend,
                    policy.arch, policy.status.nativeCode, policy.ramTier.nativeCode,
                    policy.vmemTier.nativeCode, policy.flags,
                )
            } else {
                nativeInit(
                    diffusionModelPath, llmPath ?: "", vaePath ?: "",
                    tokenizerPath ?: "", nThreads, backend,
                    policy.arch, policy.status.nativeCode, policy.ramTier.nativeCode,
                    policy.vmemTier.nativeCode, policy.flags,
                )
            }
            if (!ok) {
                val failure = nativeLastError()
                RuntimeBackendQuarantine.shared.recordImageInitFailure(failure)
                val e = RuntimeException(
                    if (failure == RuntimeBackendQuarantine.ReasonCodes.IMAGE_HTP_INIT_FAILED) {
                        appCtx.getString(R.string.imagegen_backend_unavailable)
                    } else {
                        "Imagegen init failed: $failure"
                    },
                )
                lastError = e.message
                _state.value = ImageState.Error(e)
                return@withContext false
            }
            loadedSession = this@loadOnImageThread
            isLoaded = true
            modelVersion = runCatchingNonCancellation { nativeModelVersion() }.getOrDefault("Unknown")
            CriticalLog.log("imagegen", "new_sd_ctx done: $modelVersion")
            _state.value = ImageState.Ready
            HtpLifecycleDefenseManager.onEngineLoaded()
            Log.i(TAG, "Imagegen ready ($modelVersion)")
            return@withContext true
        } catch (e: kotlinx.coroutines.CancellationException) {
            // The caller went away mid-load. Rethrow so the cancellation
            // propagates instead of being reported as a load failure.
            CriticalLog.log("imagegen", "loadModel cancelled")
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Error loading image model", e)
            CriticalLog.log("imagegen", "loadModel failed: ${e.javaClass.simpleName}: ${e.message}")
            lastError = e.message
            _state.value = ImageState.Error(e)
            return@withContext false
        }
    }

    /** Message of the last failed [loadModel]/[generate], if any. */
    @Volatile
    var lastError: String? = null
        private set

    /**
     * Rough resident footprint of [loadModel]'s weights, derived from the
     * file sizes on disk. Used to decide whether the language model has to go
     * before the image stack is loaded (see MainActivity's image tool).
     */
    var estimatedFootprintBytes: Long = 0L
        private set

    /**
     * MiniMax-H3 video generation result. [rgb] is frames * width * height * 3
     * (frame-major RGB24); [pcm] is interleaved float samples per channel.
     */
    data class VideoGenResult(
        val width: Int,
        val height: Int,
        val frames: Int,
        val fps: Int,
        val rgb: ByteArray,
        val pcm: FloatArray,
        val sampleRate: Int,
        val channels: Int,
        val sampleCount: Long,
        val seed: Long,
    )

    // Coroutine-scoped marker installed exclusively by withVideoLease() so
    // nested generateVideo() calls do not re-enter DualStackArbitrator's
    // non-reentrant IMAGE lease while standalone calls still acquire one.
    private object VideoImageLeaseElement : CoroutineContext.Element, CoroutineContext.Key<VideoImageLeaseElement> {
        override val key: CoroutineContext.Key<*> get() = this
    }

    private val videoLifecycleLock = Any()
    private var nextVideoSessionToken: Long = 0L
    private var pendingVideoLeases: Int = 0
    private var activeVideoOps: Int = 0
    private var activeVideoSessionToken: Long = 0L
    private var deferredVideoReleaseUpToToken: Long = 0L
    private var deferredIdleReleaseJob: Job? = null

    private fun isVideoBusyLocked(): Boolean = activeVideoOps > 0 || pendingVideoLeases > 0

    internal fun allocateVideoSessionToken(): Long {
        val jobToCancel: Job?
        val token = synchronized(videoLifecycleLock) {
            jobToCancel = deferredIdleReleaseJob
            deferredIdleReleaseJob = null
            ++nextVideoSessionToken
        }
        jobToCancel?.cancel()
        return token
    }

    internal val isDeferredVideoReleasePending: Boolean
        get() = synchronized(videoLifecycleLock) {
            isVideoBusyLocked() && activeVideoSessionToken > 0L &&
                activeVideoSessionToken <= deferredVideoReleaseUpToToken
        }

    /**
     * Safely releases an owned H3 video native context without destroying the
     * shared [ImageEngine] singleton. When a video lease transition, load, or
     * generation is active, defers [freeNative] until the in-flight operation
     * exits its lease boundary (preventing both UAF and permanent HTP context
     * leaks); when idle, releases asynchronously with event-driven retry if an
     * opposite-stack lease temporarily holds HTP0, without touching still-image
     * sessions or an active `:8081` Image Local API.
     *
     * @return `true` when release was deferred until an active video lease/op exits,
     *         `false` when no video lease/op was active and idle release was scheduled.
     */
    fun requestDeferredVideoRelease(sessionToken: Long = 0L): Boolean {
        val targetToken: Long
        val busyNow: Boolean
        synchronized(videoLifecycleLock) {
            targetToken = when {
                sessionToken > 0L -> sessionToken
                activeVideoSessionToken > 0L -> activeVideoSessionToken
                else -> nextVideoSessionToken
            }
            if (targetToken > deferredVideoReleaseUpToToken) {
                deferredVideoReleaseUpToToken = targetToken
            }
            busyNow = isVideoBusyLocked()
        }
        if (busyNow) {
            try {
                CriticalLog.log("imagegen", "deferred H3 video context release until active video op exits")
            } catch (_: RuntimeException) {
            }
            return true
        }
        scheduleIdleVideoReleaseRetry(targetToken)
        return false
    }

    private fun shouldStillReleaseIdleVideo(expectedReleaseFloor: Long): Boolean {
        if (destroyed || !isLoaded || loadedSession?.h3Video != true) return false
        if (ImageLocalApiController.isRunning || ImageLocalApiController.isBusy) return false
        return synchronized(videoLifecycleLock) {
            !isVideoBusyLocked() &&
                expectedReleaseFloor <= deferredVideoReleaseUpToToken &&
                nextVideoSessionToken <= deferredVideoReleaseUpToToken
        }
    }

    private fun scheduleIdleVideoReleaseRetry(expectedReleaseFloor: Long) {
        if (!shouldStillReleaseIdleVideo(expectedReleaseFloor)) return
        synchronized(videoLifecycleLock) {
            if (deferredIdleReleaseJob?.isActive == true) return
            deferredIdleReleaseJob = imageScope.launch {
                val selfJob = currentCoroutineContext()[Job]
                try {
                    var consecutiveIdleMisses = 0
                    while (shouldStillReleaseIdleVideo(expectedReleaseFloor)) {
                        val released = try {
                            DualStackArbitrator.releaseIdleImageEngineIfUnowned(this@ImageEngine)
                        } catch (e: kotlinx.coroutines.CancellationException) {
                            throw e
                        } catch (_: Exception) {
                            false
                        }
                        if (released) {
                            ImageIdleReleaseController.onExplicitRelease()
                            break
                        }
                        if (!shouldStillReleaseIdleVideo(expectedReleaseFloor)) break
                        if (DualStackArbitrator.activeStackFlow.value != DualStackArbitrator.ActiveStack.IDLE) {
                            consecutiveIdleMisses = 0
                            withTimeoutOrNull(IDLE_VIDEO_RELEASE_RETRY_MS) {
                                DualStackArbitrator.activeStackFlow.first {
                                    it == DualStackArbitrator.ActiveStack.IDLE
                                }
                            }
                        } else if (consecutiveIdleMisses == 0 && !DualStackArbitrator.isProcessImageBusy()) {
                            // Opposite stack transitioned to IDLE right as releaseIdleImageIfUnowned returned.
                            consecutiveIdleMisses++
                        } else {
                            consecutiveIdleMisses++
                            delay(IDLE_VIDEO_RELEASE_RETRY_MS)
                        }
                    }
                } finally {
                    synchronized(videoLifecycleLock) {
                        if (deferredIdleReleaseJob === selfJob) {
                            deferredIdleReleaseJob = null
                        }
                    }
                }
            }
        }
    }

    private suspend fun tryReleaseIdleVideoOrScheduleRetry(expectedReleaseFloor: Long) {
        if (!shouldStillReleaseIdleVideo(expectedReleaseFloor)) return
        val released = try {
            DualStackArbitrator.releaseIdleImageEngineIfUnowned(this@ImageEngine)
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (_: Exception) {
            false
        }
        if (released) {
            ImageIdleReleaseController.onExplicitRelease()
        } else if (shouldStillReleaseIdleVideo(expectedReleaseFloor)) {
            scheduleIdleVideoReleaseRetry(expectedReleaseFloor)
        }
    }

    private suspend fun releaseDeferredVideoContextUnderLease() {
        withContext(NonCancellable + imageDispatcher) {
            if (!destroyed && isLoaded && loadedSession?.h3Video == true &&
                !ImageLocalApiController.isRunning && !ImageLocalApiController.isBusy
            ) {
                freeNative()
                ImageIdleReleaseController.onExplicitRelease()
                ImageLocalApiController.syncLoadedModelState()
            }
        }
    }

    internal suspend fun <T> withVideoLease(
        sessionToken: Long,
        evaluateAdmission: suspend () -> DualStackArbitrator.ImageAdmissionAction,
        unloadLlm: suspend () -> Boolean,
        onLlmUnloaded: () -> Unit = {},
        onBusy: (DualStackBusyException.Reason) -> Nothing,
        onUnloadFailed: () -> Nothing,
        block: suspend () -> T,
    ): T {
        val preCancelled = synchronized(videoLifecycleLock) {
            if (sessionToken <= deferredVideoReleaseUpToToken) {
                true
            } else {
                pendingVideoLeases++
                if (sessionToken > activeVideoSessionToken) {
                    activeVideoSessionToken = sessionToken
                }
                false
            }
        }
        if (preCancelled) {
            throw kotlinx.coroutines.CancellationException("Video session release already requested")
        }
        return try {
            DualStackArbitrator.withImageLease(
                evaluateAdmission = evaluateAdmission,
                unloadLlm = unloadLlm,
                onLlmUnloaded = onLlmUnloaded,
                onBusy = onBusy,
                onUnloadFailed = onUnloadFailed,
            ) {
                val abortedBeforeStart = synchronized(videoLifecycleLock) {
                    if (sessionToken <= deferredVideoReleaseUpToToken) {
                        true
                    } else {
                        activeVideoOps++
                        activeVideoSessionToken = sessionToken
                        false
                    }
                }
                if (abortedBeforeStart) {
                    // Already hold the exclusive IMAGE lease: release any resident H3
                    // video context synchronously before releasing the lease and aborting.
                    releaseDeferredVideoContextUnderLease()
                    throw kotlinx.coroutines.CancellationException("Video session release already requested")
                }
                try {
                    withContext(VideoImageLeaseElement) {
                        block()
                    }
                } finally {
                    val shouldReleaseNow = synchronized(videoLifecycleLock) {
                        if (activeVideoOps > 0) activeVideoOps--
                        activeVideoOps == 0 && sessionToken <= deferredVideoReleaseUpToToken
                    }
                    if (shouldReleaseNow) {
                        releaseDeferredVideoContextUnderLease()
                    }
                }
            }
        } finally {
            val needOuterRelease = synchronized(videoLifecycleLock) {
                if (pendingVideoLeases > 0) pendingVideoLeases--
                val stillBusy = isVideoBusyLocked()
                if (!stillBusy) {
                    activeVideoSessionToken = 0L
                }
                !stillBusy &&
                    sessionToken <= deferredVideoReleaseUpToToken &&
                    nextVideoSessionToken <= deferredVideoReleaseUpToToken
            }
            if (needOuterRelease) {
                withContext(NonCancellable) {
                    tryReleaseIdleVideoOrScheduleRetry(sessionToken)
                }
            }
        }
    }

    /**
     * Generates a MiniMax-H3 video + stereo audio clip under a process-wide
     * [DualStackArbitrator] IMAGE lease so [HtpLifecycleDefenseManager] and
     * concurrent LLM/API callers observe active HTP ownership throughout the
     * multi-minute run. The engine must already have an H3 model loaded with
     * [loadModel]. Returns null on failure (see [lastError]).
     */
    suspend fun generateVideo(
        prompt: String,
        width: Int = 512,
        height: Int = 288,
        frames: Int = 56,
        fps: Int = 24,
        steps: Int = 2,
        cfg: Float = 1.0f,
        seed: Long = LlamaEngine.RANDOM_IMAGE_SEED,
        sigmas: FloatArray = floatArrayOf(1.0f, 0.8571429f, 0.0f),
        vaeTileSize: Int = 256,
        vaeTileHeight: Int = 288,
        temporalTiling: Boolean = true,
    ): VideoGenResult? {
        if (currentCoroutineContext()[VideoImageLeaseElement] != null) {
            return generateVideoOnImageDispatcher(
                prompt, width, height, frames, fps, steps, cfg, seed,
                sigmas, vaeTileSize, vaeTileHeight, temporalTiling,
            )
        }
        val sessionToken = allocateVideoSessionToken()
        return try {
            withVideoLease(
                sessionToken = sessionToken,
                evaluateAdmission = {
                    val llama = LlamaEngine.getInstanceOrNull()
                    if (llama != null && llama.isActivelyBusyForImageArbitration()) {
                        DualStackArbitrator.ImageAdmissionAction.REJECT_LLM_BUSY
                    } else {
                        DualStackArbitrator.ImageAdmissionAction.PROCEED
                    }
                },
                unloadLlm = { true },
                onBusy = { reason ->
                    throw DualStackBusyException(
                        reason = reason,
                        message = "Video generation blocked by active stack ($reason)",
                    )
                },
                onUnloadFailed = {
                    throw IllegalStateException("Unable to release chat model before video generation")
                },
            ) {
                generateVideoOnImageDispatcher(
                    prompt, width, height, frames, fps, steps, cfg, seed,
                    sigmas, vaeTileSize, vaeTileHeight, temporalTiling,
                )
            }
        } catch (e: kotlinx.coroutines.CancellationException) {
            throw e
        } catch (e: DualStackBusyException) {
            lastError = e.message
            try {
                CriticalLog.log("imagegen", "generateVideo rejected before execution -> ${e.reason}")
            } catch (_: RuntimeException) {
            }
            null
        }
    }

    private suspend fun generateVideoOnImageDispatcher(
        prompt: String,
        width: Int,
        height: Int,
        frames: Int,
        fps: Int,
        steps: Int,
        cfg: Float,
        seed: Long,
        sigmas: FloatArray,
        vaeTileSize: Int,
        vaeTileHeight: Int,
        temporalTiling: Boolean,
    ): VideoGenResult? = withContext(imageDispatcher) {
        var outcome = "not started"
        try {
            check(initialized.isCompleted && initialized.getCompleted()) { "Imagegen native library is not ready" }
            check(!destroyed) { "Image engine was destroyed" }
            check(isLoaded) { "Image engine not loaded" }
            check(prompt.isNotBlank()) { "Prompt must not be empty" }
            check(_state.value is ImageState.Ready) { "Engine not ready: ${_state.value}" }
            lastError = null
            _state.value = ImageState.Generating
            isGenerating = true
            val result = try {
                if (onNativeGenerateVideo != null) {
                    onNativeGenerateVideo.invoke()
                } else {
                    nativeGenerateVideo(
                        prompt, width, height, frames, fps, steps, cfg, seed, sigmas, vaeTileSize, vaeTileHeight, temporalTiling,
                    )
                }
            } finally {
                isGenerating = false
            }
            if (result == null) {
                val detail = if (onNativeGenerateVideo != null) "native failure" else nativeLastError()
                outcome = "video native failure: $detail"
                _state.value = ImageState.Error(RuntimeException(outcome))
                lastError = outcome
                return@withContext null
            }
            val rgb = result.getOrNull(0) as? ByteArray
            val pcm = result.getOrNull(1) as? FloatArray ?: FloatArray(0)
            val meta = result.getOrNull(2) as? LongArray
            if (rgb == null || meta == null || meta.size < 8) {
                outcome = "video native result malformed"
                _state.value = ImageState.Error(RuntimeException(outcome))
                lastError = outcome
                return@withContext null
            }
            val outWidth = meta[0]
            val outHeight = meta[1]
            val outFrames = meta[2]
            val outFps = meta[3]
            val outSampleRate = meta[4]
            val outChannels = meta[5]
            val outSampleCount = meta[6]
            val expectedRgbBytes = if (outWidth in 1L..MAX_VIDEO_DIMENSION &&
                outHeight in 1L..MAX_VIDEO_DIMENSION &&
                outFrames in 1L..Int.MAX_VALUE.toLong() &&
                outFps in 1L..MAX_VIDEO_FPS
            ) {
                val frameBytes = outWidth * outHeight * 3L
                if (outFrames <= Int.MAX_VALUE.toLong() / frameBytes) frameBytes * outFrames else -1L
            } else {
                -1L
            }
            val sampleRateOutOfRange = outSampleRate < 0L || outSampleRate > Int.MAX_VALUE.toLong()
            val channelsOutOfRange = outChannels < 0L || outChannels > Int.MAX_VALUE.toLong()
            val audioInvalid = outSampleCount < 0L || sampleRateOutOfRange || channelsOutOfRange ||
                (outSampleCount > 0L && (outChannels == 0L || outSampleRate == 0L ||
                    outSampleCount > Int.MAX_VALUE.toLong() / outChannels ||
                    pcm.size.toLong() < outSampleCount * outChannels))
            if (expectedRgbBytes <= 0L || rgb.size.toLong() != expectedRgbBytes || audioInvalid) {
                outcome = "video native result dimensions or payload length invalid"
                _state.value = ImageState.Error(RuntimeException(outcome))
                lastError = outcome
                return@withContext null
            }
            val out = VideoGenResult(
                width = outWidth.toInt(), height = outHeight.toInt(), frames = outFrames.toInt(),
                fps = outFps.toInt(), rgb = rgb, pcm = pcm,
                sampleRate = outSampleRate.toInt(), channels = outChannels.toInt(),
                sampleCount = outSampleCount, seed = meta[7],
            )
            outcome = "ok seed=${out.seed}"
            _state.value = ImageState.Ready
            try {
                Log.i(TAG, "Video generated with seed ${out.seed}: ${out.width}x${out.height} ${out.frames}f @${out.fps}fps, audio=${out.sampleCount}x${out.channels} @${out.sampleRate}Hz")
            } catch (_: RuntimeException) {
            }
            return@withContext out
        } catch (e: kotlinx.coroutines.CancellationException) {
            outcome = "cancelled"
            throw e
        } catch (e: Exception) {
            outcome = "error: ${e.javaClass.simpleName}: ${e.message}"
            _state.value = ImageState.Error(e)
            lastError = e.message
            try {
                Log.e(TAG, "Error during video generation", e)
            } catch (_: RuntimeException) {
            }
            return@withContext null
        } finally {
            if (_state.value is ImageState.Generating) {
                _state.value = ImageState.Error(RuntimeException("video generation interrupted: $outcome"))
            }
            try {
                CriticalLog.log("imagegen", "generateVideo finished -> $outcome")
            } catch (_: RuntimeException) {
            }
        }
    }

    /**
     * Draws one image and returns the seed used, or null on failure (details
     * in [lastError]). A negative [seed] asks the engine to pick a random one.
     */
    suspend fun generate(
        prompt: String,
        negativePrompt: String = "",
        width: Int = LlamaEngine.DEFAULT_IMAGE_GEN_SIDE,
        height: Int = LlamaEngine.DEFAULT_IMAGE_GEN_SIDE,
        steps: Int = LlamaEngine.DEFAULT_IMAGE_GEN_STEPS,
        cfg: Float = LlamaEngine.DEFAULT_IMAGE_GEN_CFG,
        seed: Long = LlamaEngine.RANDOM_IMAGE_SEED,
        outputPath: String
    ): Long? {
        // Logged before and after entering the dispatcher: if only the first
        // line appears, the coroutine never reached the native thread, which
        // is a queue problem; if both appear and nothing follows, the
        // blocking native call itself is stuck.
        CriticalLog.log("imagegen", "generate() entered, waiting for the native thread")
        val queuedAt = SystemClock.elapsedRealtime()
        val result = withContext(imageDispatcher) {
            CriticalLog.log(
                "imagegen",
                "generate() running on the native thread after ${SystemClock.elapsedRealtime() - queuedAt} ms"
            )
            generateOnNativeThread(prompt, negativePrompt, width, height, steps, cfg, seed, outputPath)
        }
        CriticalLog.log("imagegen", "generate() returned ${result ?: "null"}")
        return result
    }

    /**
     * The actual draw, executed on the native thread. Everything critical is
     * logged from a finally block: any failure (check, exception, return)
     * leaves exactly one line that says how it ended.
     */
    private fun generateOnNativeThread(
        prompt: String,
        negativePrompt: String,
        width: Int,
        height: Int,
        steps: Int,
        cfg: Float,
        seed: Long,
        outputPath: String
    ): Long? {
        var outcome = "not started"
        try {
            if (!initialized.isCompleted) {
                outcome = "native library not initialised"
                throw IllegalStateException("Imagegen native library is not ready")
            }
            if (!initialized.getCompleted()) {
                outcome = "native library load failed"
                throw IllegalStateException("Imagegen native library failed to load")
            }
            check(!destroyed) { "Image engine was destroyed" }
            check(isLoaded) { "Image engine not loaded" }
            check(prompt.isNotBlank()) { "Prompt must not be empty" }
            check(_state.value is ImageState.Ready) { "Engine not ready: ${_state.value}" }
            lastError = null
            _state.value = ImageState.Generating

            CriticalLog.log(
                "imagegen",
                "generate(${width}x$height steps=$steps cfg=$cfg seed=$seed) -> native call"
            )
            isGenerating = true
            // The remaining-time estimate is split by phase, so each timer
            // starts at the moment its phase does. On the native thread and
            // right before the native call, otherwise the queueing time would
            // be counted as part of a phase that has not started.
            lastEncodeMs = 0L
            lastDecodeMs = 0L
            lastStepMs = 0L
            samplingStartedAt = 0L
            decodeStartedAt = 0L
            encodeStartedAt = SystemClock.elapsedRealtime()
            val usedSeed = try {
                nativeGenerate(prompt, negativePrompt, width, height, steps, cfg, seed, outputPath)
            } finally {
                isGenerating = false
            }
            if (usedSeed < 0) {
                // The context may be damaged (sampler stopped, HTP queue
                // wedged). The engine is marked Error so the next request
                // reloads instead of reusing a broken context - the second
                // picture in one conversation used to fail for that reason.
                outcome = "native failure: ${nativeLastError()}"
                _state.value = ImageState.Error(RuntimeException(outcome))
                lastError = outcome
                return null
            }
            outcome = "ok seed=$usedSeed"
            // Settle the decode timer: the draw ends inside it and is never
            // "left" the way the other phases are. Guarded, because the native
            // side only announces the decode through the listener: if that
            // listener was replaced mid-draw the start is still 0 and the
            // subtraction would report the whole run as decode time.
            if (decodeStartedAt > 0L) {
                lastDecodeMs = SystemClock.elapsedRealtime() - decodeStartedAt
            }
            _state.value = ImageState.Ready
            Log.i(TAG, "Image generated with seed $usedSeed: $outputPath (${File(outputPath).length() / 1024} KB)")
            return usedSeed
        } catch (e: Exception) {
            outcome = "error: ${e.javaClass.simpleName}: ${e.message}"
            _state.value = ImageState.Error(e)
            lastError = e.message
            Log.e(TAG, "Error during image generation", e)
            return null
        } finally {
            CriticalLog.log("imagegen", "generate finished -> $outcome")
        }
    }

    /**
     * Marks this engine destroyed, enqueues [freeNative] onto the shared
     * process-wide [nativeDispatcher], and clears [Companion.instance] under
     * `synchronized(Companion)` so any subsequent [getInstance] + [loadModel]
     * queues strictly AFTER [freeNative] on the single native thread.
     */
    @Volatile
    private var destroyed = false
    private val destroyCompleted = CountDownLatch(1)

    fun destroy() {
        synchronized(Companion) {
            if (destroyed) return
            destroyed = true
            lastDestroyLatch.set(destroyCompleted)
            imageScope.launch(NonCancellable) {
                try {
                    freeNative()
                    try {
                        Log.i(TAG, "Image engine destroyed")
                    } catch (_: RuntimeException) {
                    }
                } finally {
                    destroyCompleted.countDown()
                    HtpLifecycleDefenseManager.onEngineUnloadedOrDestroyed()
                    imageScope.cancel()
                }
            }
            if (instance === this) {
                instance = null
            }
        }
    }

    /** True once destroy() ran; such an engine can no longer be used. */
    val isDestroyed: Boolean get() = destroyed

    /** Retained as a no-op: the shared process-wide native thread is never shut down per instance. */
    fun shutdownThread() = Unit
}
