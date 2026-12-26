package com.mobiinfer.demo

import android.content.Context
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withTimeoutOrNull
import java.util.concurrent.Executors
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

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
 * 1. Pre-`dlopen` check against `/proc/cpuinfo` so unsupported CPUs fail cleanly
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
) {
    fun canReuse(loaded: ImageModelSession?, isLoaded: Boolean, state: ImageState): Boolean =
        isLoaded && state is ImageState.Ready && this == loaded

    companion object {
        fun forModel(context: Context, model: ModelInfo) = ImageModelSession(
            modelId = model.id,
            diffusionModelPath = ModelStorage.modelPath(context, model),
            llmPath = ModelStorage.imageTextEncoderPath(context, model),
            vaePath = ModelStorage.imageVaePath(context, model),
            tokenizerPath = ModelStorage.imageTokenizerPath(context, model),
            connectorsPath = ModelStorage.imageConnectorsPath(context, model),
            moeManifestPath = ModelStorage.imageMoeManifestPath(context, model),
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
    private val onNativeInit: ((ImageModelSession, String) -> Boolean)? = null,
    private val onNativeGenerate: ((String, String, Int, Int, Int, Float, Long, String) -> Long)? = null,
    private val onNativeLastError: (() -> String)? = null,
    private val onNativeModelVersion: (() -> String)? = null,
) {
    private constructor(context: Context) : this(context, autoInit = true)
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

        internal fun rewriteBackendTeToCpu(backend: String): String? {
            if (backend.isBlank()) return null
            var changed = false
            val parts = backend.split(',').map { rawPart ->
                val part = rawPart.trim()
                val eq = part.indexOf('=')
                if (eq > 0) {
                    val key = part.substring(0, eq).trim().lowercase(java.util.Locale.ROOT)
                    val value = part.substring(eq + 1).trim()
                    if (key == "te" && value.lowercase(java.util.Locale.ROOT).startsWith("htp")) {
                        changed = true
                        "te=CPU"
                    } else {
                        part
                    }
                } else {
                    part
                }
            }
            return if (changed) parts.joinToString(",") else null
        }

        private val FAILING_MODULE_REGEX = Regex("""(?<![A-Za-z0-9_])module=([A-Za-z0-9_-]+)""", RegexOption.IGNORE_CASE)

        internal fun extractFailingModule(errorMsg: String?): String? {
            if (errorMsg.isNullOrBlank()) return null
            return FAILING_MODULE_REGEX.find(errorMsg)
                ?.groupValues
                ?.getOrNull(1)
                ?.lowercase(java.util.Locale.ROOT)
        }

        internal fun isHtpMappingFailure(errorMsg: String?): Boolean {
            if (errorMsg.isNullOrBlank()) return false
            val lower = errorMsg.lowercase(java.util.Locale.ROOT)
            if (lower.contains("cancelled") || lower.contains("canceled")) return false
            return lower.contains("fastrpc_mmap") ||
                lower.contains("buffer mapping failed") ||
                lower.contains("mmap-failed") ||
                lower.contains("graph-compute failed") ||
                lower.contains("ggml_status_alloc_failed") ||
                lower.contains("session tainted") ||
                lower.contains("mmap failed") ||
                (lower.contains("synchronize failed") && (lower.contains("map") || lower.contains("tainted"))) ||
                (lower.contains("failed to allocate") && (lower.contains("htp") || lower.contains("hexagon"))) ||
                (lower.contains("ggml-hex") && (lower.contains("alloc") || lower.contains("map") || lower.contains("vmem")))
        }

        internal fun isHtpTextEncodeMappingFailure(errorMsg: String?, samplingStarted: Boolean): Boolean {
            if (samplingStarted || errorMsg.isNullOrBlank()) return false
            // Require explicit failing-module attribution from native imagegen
            // ("module=te") so a first DiT op failure before the first preview
            // ("module=dit") or a VAE failure ("module=vae") can never be
            // mistaken for a text-encoder failure.
            if (extractFailingModule(errorMsg) != "te") return false
            return isHtpMappingFailure(errorMsg)
        }

        internal fun shouldAttemptTeCpuFallback(
            activeBackend: String,
            llmPath: String?,
            samplingStarted: Boolean,
            errorMsg: String?,
            cancelled: Boolean,
            alreadyTriedFallback: Boolean,
        ): Boolean {
            if (alreadyTriedFallback || cancelled || llmPath.isNullOrBlank() || samplingStarted) {
                return false
            }
            return rewriteBackendTeToCpu(activeBackend) != null &&
                isHtpTextEncodeMappingFailure(errorMsg, samplingStarted = false)
        }

        internal fun createForTest(
            initiallyLoaded: Boolean = false,
            session: ImageModelSession? = null,
            onNativeFree: (() -> Unit)? = null,
            onNativeInit: ((ImageModelSession, String) -> Boolean)? = null,
            onNativeGenerate: ((String, String, Int, Int, Int, Float, Long, String) -> Long)? = null,
            onNativeLastError: (() -> String)? = null,
            onNativeModelVersion: (() -> String)? = null,
        ): ImageEngine = ImageEngine(
            context = null,
            autoInit = false,
            onNativeFree = onNativeFree,
            onNativeInit = onNativeInit,
            onNativeGenerate = onNativeGenerate,
            onNativeLastError = onNativeLastError,
            onNativeModelVersion = onNativeModelVersion,
        ).also { engine ->
            if (initiallyLoaded) {
                engine.isLoaded = true
                engine.loadedSession = session
                engine.activeBackend = session?.backend
                engine._state.value = ImageState.Ready
            }
        }

        internal fun resetSingletonForTest() {
            synchronized(this) {
                instance = null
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

    // Effective backend currently loaded in native g_ctx. Equals loadedSession.backend
    // initially, or the rewritten te=CPU backend after a single-shot fallback.
    @Volatile
    internal var activeBackend: String? = null
        private set

    // True once the current loaded context has already fallen back to te=CPU.
    // Prevents retry loops while allowing canReuse() to keep reusing the healthy
    // session for subsequent prompts.
    @Volatile
    internal var teCpuFallbackActive: Boolean = false
        private set

    @Volatile
    private var samplingSeenInCurrentRun: Boolean = false

    @Volatile
    private var cancelRequestedInCurrentRun: Boolean = false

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
    private fun safeElapsedRealtime(): Long =
        try {
            SystemClock.elapsedRealtime()
        } catch (_: RuntimeException) {
            System.nanoTime() / 1_000_000L
        }

    private fun safeLogInfo(msg: String) {
        try {
            Log.i(TAG, msg)
        } catch (_: RuntimeException) {
        }
    }

    private fun safeLogError(msg: String, tr: Throwable? = null) {
        try {
            if (tr != null) Log.e(TAG, msg, tr) else Log.e(TAG, msg)
        } catch (_: RuntimeException) {
        }
    }

    private fun safeCriticalLog(msg: String) {
        try {
            CriticalLog.log("imagegen", msg)
        } catch (_: RuntimeException) {
        }
    }

    internal fun onNativeStep(stage: Int, step: Int, elapsedMs: Double) {
        val now = safeElapsedRealtime()
        when (stage) {
            STAGE_SAMPLING -> {
                samplingSeenInCurrentRun = true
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
                samplingSeenInCurrentRun = true
                if (decodeStartedAt == 0L) decodeStartedAt = now
            }
            STAGE_RELOADING -> Unit
        }
    }

    @Volatile
    var modelVersion: String = "Unknown"
        private set

    @Volatile
    private var resolvedHexagonArch: String? = null

    @Volatile
    private var hexagonArchReason: String = ""

    private external fun nativeCheckCpuSupport(): String?
    private external fun nativeConfigureRuntime(filesDir: String, adspLibDir: String)
    private external fun nativeInit(
        diffusionModelPath: String, llmPath: String, vaePath: String,
        tokenizerPath: String, nThreads: Int, backend: String, hexagonArch: String
    ): Boolean
    private external fun nativeInitEx(
        diffusionModelPath: String, llmPath: String, vaePath: String,
        tokenizerPath: String, connectorsPath: String,
        moeManifestPath: String, moeMode: Int, moeBackend: String, moeBudgetMb: Long,
        nThreads: Int, backend: String, hexagonArch: String
    ): Boolean
    private external fun nativeMoeReportedBytes(): Long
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
                val result = imageNativeInitWithCpuGate(
                    unavailable = { appCtx.getString(R.string.imagegen_native_unavailable) },
                    preLoadCpuUnsupportedReason = {
                        check(_state.value is ImageState.Uninitialized)
                        _state.value = ImageState.Initializing
                        CpuFeatures.imageGenCpuUnsupportedReason()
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
                        val (hexArch, archReason) = hexagonArchForDevice()
                        resolvedHexagonArch = hexArch
                        hexagonArchReason = archReason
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
            val keepGoing = current.progressListener?.onStep(pass, stage, step, steps, elapsedMs) ?: true
            if (!keepGoing) {
                current.cancelRequestedInCurrentRun = true
            }
            return keepGoing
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
        // Also wait when a generation (including a te=CPU fallback teardown/re-init
        // window where isLoaded is transiently false) is active on imageDispatcher.
        if (!isLoaded && !isGenerating) return
        // Serialised on the native thread: if a generate is running there it
        // finishes first, because it occupies that same thread.
        withContext(imageDispatcher) { freeNative() }
    }

    private fun freeNative(nextState: ImageState = ImageState.Uninitialized) {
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
        activeBackend = null
        teCpuFallbackActive = false
        _state.value = nextState
        safeLogInfo("Image engine freed")
    }

    private fun discoverShippedImageSkels(): Set<String> {
        val dir = File(requireNotNull(context).applicationInfo.nativeLibraryDir)
        val found = dir.listFiles()
            ?.mapNotNull { file ->
                val name = file.name
                if (name.startsWith("libggml-htp-img-v") && name.endsWith(".so")) {
                    name.removePrefix("libggml-htp-img-").removeSuffix(".so")
                } else {
                    null
                }
            }
            ?.toSet()
            .orEmpty()
        return if (found.isNotEmpty()) found else DEFAULT_SHIPPED_IMAGE_SKELS
    }

    // Resolves which DSP skel imagegen's stable-diffusion.cpp backend should
    // load, or null to let it auto-detect via htpdrv_get_arch().
    private fun hexagonArchForDevice(): Pair<String?, String> {
        val soc = LlamaEngine.deviceSocModel
        val backendDesc = LlamaEngine.getActiveBackendDescription()
        val availableSkels = discoverShippedImageSkels()
        val result = resolveHexagonArch(soc, availableSkels, backendDesc)
        CriticalLog.log("imagegen", result.second)
        return result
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

    private fun initNativeSession(session: ImageModelSession, effectiveBackend: String): Boolean {
        onNativeInit?.let { return it(session, effectiveBackend) }
        val normalizedMoeBackend = validateMoeConfig(session.moeMode, session.moeBackend, session.moeManifestPath)
        val useExtInit = !session.connectorsPath.isNullOrBlank() ||
            session.moeMode == MOE_MODE_REQUIRED ||
            (session.moeMode == MOE_MODE_AUTO && !session.moeManifestPath.isNullOrBlank())
        return if (useExtInit) {
            nativeInitEx(
                session.diffusionModelPath, session.llmPath ?: "", session.vaePath ?: "",
                session.tokenizerPath ?: "", session.connectorsPath ?: "",
                session.moeManifestPath ?: "", session.moeMode, normalizedMoeBackend, session.moeBudgetMb,
                session.nThreads, effectiveBackend, resolvedHexagonArch ?: ""
            )
        } else {
            nativeInit(
                session.diffusionModelPath, session.llmPath ?: "", session.vaePath ?: "",
                session.tokenizerPath ?: "", session.nThreads, effectiveBackend, resolvedHexagonArch ?: ""
            )
        }
    }

    private fun callNativeGenerate(
        prompt: String,
        negativePrompt: String,
        width: Int,
        height: Int,
        steps: Int,
        cfg: Float,
        seed: Long,
        outputPath: String,
    ): Long = onNativeGenerate?.invoke(prompt, negativePrompt, width, height, steps, cfg, seed, outputPath)
        ?: nativeGenerate(prompt, negativePrompt, width, height, steps, cfg, seed, outputPath)

    private fun callNativeLastError(): String =
        onNativeLastError?.invoke() ?: nativeLastError()

    private fun callNativeModelVersion(): String =
        onNativeModelVersion?.invoke() ?: nativeModelVersion()

    private suspend fun ImageModelSession.loadOnImageThread(): Boolean = withContext(imageDispatcher) {
        safeCriticalLog("loadModel scheduled on the native thread")
        if (destroyed) {
            lastError = "Image engine was destroyed"
            return@withContext false
        }
        if (!awaitInitialized()) return@withContext false
        if (destroyed) {
            lastError = "Image engine was destroyed"
            return@withContext false
        }
        validateMoeConfig(moeMode, moeBackend, moeManifestPath)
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
            safeLogInfo("Initializing imagegen: dit=$diffusionModelPath te=${llmPath ?: "-"} vae=${vaePath ?: "-"} backend=$backend")
            safeCriticalLog("new_sd_ctx start (footprint ${estimatedFootprintBytes / (1024 * 1024)} MB)")
            val ok = initNativeSession(this@loadOnImageThread, backend)
            if (!ok) {
                val hint = if (resolvedHexagonArch == null && hexagonArchReason.isNotEmpty()) {
                    " ($hexagonArchReason)"
                } else {
                    ""
                }
                val e = RuntimeException("Imagegen init failed: ${callNativeLastError()}$hint")
                lastError = e.message
                _state.value = ImageState.Error(e)
                return@withContext false
            }
            loadedSession = this@loadOnImageThread
            activeBackend = backend
            teCpuFallbackActive = false
            isLoaded = true
            modelVersion = runCatchingNonCancellation { callNativeModelVersion() }.getOrDefault("Unknown")
            safeCriticalLog("new_sd_ctx done: $modelVersion")
            _state.value = ImageState.Ready
            safeLogInfo("Imagegen ready ($modelVersion)")
            return@withContext true
        } catch (e: kotlinx.coroutines.CancellationException) {
            // The caller went away mid-load. Rethrow so the cancellation
            // propagates instead of being reported as a load failure.
            safeCriticalLog("loadModel cancelled")
            throw e
        } catch (e: Exception) {
            safeLogError("Error loading image model", e)
            safeCriticalLog("loadModel failed: ${e.javaClass.simpleName}: ${e.message}")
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
        safeCriticalLog("generate() entered, waiting for the native thread")
        val queuedAt = safeElapsedRealtime()
        val result = withContext(imageDispatcher) {
            safeCriticalLog(
                "generate() running on the native thread after ${safeElapsedRealtime() - queuedAt} ms"
            )
            generateOnNativeThread(prompt, negativePrompt, width, height, steps, cfg, seed, outputPath)
        }
        safeCriticalLog("generate() returned ${result ?: "null"}")
        return result
    }

    private fun resetGenerationTimers() {
        lastEncodeMs = 0L
        lastDecodeMs = 0L
        lastStepMs = 0L
        samplingStartedAt = 0L
        decodeStartedAt = 0L
        samplingSeenInCurrentRun = false
        cancelRequestedInCurrentRun = false
        encodeStartedAt = safeElapsedRealtime()
    }

    private fun runNativeGenerateOnce(
        prompt: String,
        negativePrompt: String,
        width: Int,
        height: Int,
        steps: Int,
        cfg: Float,
        seed: Long,
        outputPath: String,
    ): Long {
        resetGenerationTimers()
        return callNativeGenerate(prompt, negativePrompt, width, height, steps, cfg, seed, outputPath)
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

            safeCriticalLog("generate(${width}x$height steps=$steps cfg=$cfg seed=$seed) -> native call")
            // Keep isGenerating == true continuously across primary execution,
            // any single-shot te=CPU fallback teardown/re-init, and retry so
            // external lifecycle callers (destroyIfLoaded / pruneUnusedImages /
            // prepareImageEngine) never observe an idle window mid-fallback.
            isGenerating = true
            try {
                var usedSeed = runNativeGenerateOnce(prompt, negativePrompt, width, height, steps, cfg, seed, outputPath)
                var usedTeFallback = false

                if (usedSeed < 0) {
                    val firstErr = callNativeLastError()
                    val session = loadedSession
                    val currentBackend = activeBackend ?: session?.backend.orEmpty()
                    val fallbackBackend = rewriteBackendTeToCpu(currentBackend)
                    if (!destroyed &&
                        session != null &&
                        fallbackBackend != null &&
                        shouldAttemptTeCpuFallback(
                            activeBackend = currentBackend,
                            llmPath = session.llmPath,
                            samplingStarted = samplingSeenInCurrentRun,
                            errorMsg = firstErr,
                            cancelled = cancelRequestedInCurrentRun,
                            alreadyTriedFallback = teCpuFallbackActive,
                        )
                    ) {
                        safeCriticalLog(
                            "HTP text-encode mapping failure ($firstErr); tearing down tainted HTP session and retrying once with backend=$fallbackBackend"
                        )
                        // Transition directly to LoadingModel without exposing a transient Uninitialized state.
                        freeNative(nextState = ImageState.LoadingModel)
                        val reinitOk = initNativeSession(session, fallbackBackend)
                        if (destroyed) {
                            if (reinitOk) {
                                isLoaded = true
                                freeNative()
                            }
                            outcome = "destroyed during te=CPU fallback"
                            return null
                        }
                        if (!reinitOk) {
                            val reinitErr = callNativeLastError()
                            outcome = "te=CPU fallback init failed: $reinitErr (original: $firstErr)"
                            _state.value = ImageState.Error(RuntimeException(outcome))
                            lastError = outcome
                            return null
                        }
                        loadedSession = session
                        activeBackend = fallbackBackend
                        teCpuFallbackActive = true
                        isLoaded = true
                        modelVersion = runCatchingNonCancellation { callNativeModelVersion() }.getOrDefault("Unknown")
                        _state.value = ImageState.Generating
                        usedSeed = runNativeGenerateOnce(prompt, negativePrompt, width, height, steps, cfg, seed, outputPath)
                        usedTeFallback = true
                        if (usedSeed < 0) {
                            outcome = "native failure after te=CPU fallback: ${callNativeLastError()}"
                            _state.value = ImageState.Error(RuntimeException(outcome))
                            lastError = outcome
                            return null
                        }
                    } else {
                        // The context may be damaged (sampler stopped, HTP queue
                        // wedged). The engine is marked Error so the next request
                        // reloads instead of reusing a broken context - the second
                        // picture in one conversation used to fail for that reason.
                        outcome = "native failure: $firstErr"
                        _state.value = ImageState.Error(RuntimeException(outcome))
                        lastError = outcome
                        return null
                    }
                }
                outcome = if (usedTeFallback) "ok seed=$usedSeed (te=CPU fallback)" else "ok seed=$usedSeed"
                // Settle the decode timer: the draw ends inside it and is never
                // "left" the way the other phases are. Guarded, because the native
                // side only announces the decode through the listener: if that
                // listener was replaced mid-draw the start is still 0 and the
                // subtraction would report the whole run as decode time.
                if (decodeStartedAt > 0L) {
                    lastDecodeMs = safeElapsedRealtime() - decodeStartedAt
                }
                _state.value = ImageState.Ready
                safeLogInfo("Image generated with seed $usedSeed: $outputPath (${File(outputPath).length() / 1024} KB)")
                return usedSeed
            } finally {
                isGenerating = false
            }
        } catch (e: Exception) {
            outcome = "error: ${e.javaClass.simpleName}: ${e.message}"
            _state.value = ImageState.Error(e)
            lastError = e.message
            safeLogError("Error during image generation", e)
            return null
        } finally {
            safeCriticalLog("generate finished -> $outcome")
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

    fun destroy() {
        synchronized(Companion) {
            if (destroyed) return
            destroyed = true
            imageScope.launch(NonCancellable) {
                try {
                    freeNative()
                    try {
                        Log.i(TAG, "Image engine destroyed")
                    } catch (_: RuntimeException) {
                    }
                } finally {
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
