package com.mobiinfer.demo

import android.content.Context
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CancellationException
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
    val llmVisionPath: String? = null,
    val vaePath: String? = null,
    val t5xxlPath: String? = null,
    val taesdPath: String? = null,
    val tokenizerPath: String? = null,
    val nThreads: Int = 0,
    val backend: String = ImageEngine.DEFAULT_BACKEND,
    val connectorsPath: String? = null,
    val moeManifestPath: String? = null,
    val moeMode: Int = ImageEngine.MOE_MODE_OFF,
    val moeBackend: String = "cpu",
    val moeBudgetMb: Long = 0L,
    val flashAttn: Int = -1,
) {
    val isVideo: Boolean get() = ModelInfo.AVAILABLE_MODELS.any { it.id == modelId && it.isVideoModel }

    fun canReuse(loaded: ImageModelSession?, isLoaded: Boolean, state: ImageState): Boolean =
        isLoaded && state is ImageState.Ready && this == loaded

    companion object {
        fun forModel(context: Context, model: ModelInfo): ImageModelSession {
            val decoder = ModelStorage.imageVaePath(context, model)
            if (model.isVideoModel) {
                val useTae = model.id == "sd-wan2.2-ti2v-5b-turbo"
                val t5 = ModelStorage.imageTextEncoderPath(context, model)
                val backend = if (useTae) "diffusion=HTP0,te=cpu,vae=cpu" else "diffusion=HTP0,te=cpu,vae=HTP0"
                return ImageModelSession(
                    modelId = model.id,
                    diffusionModelPath = ModelStorage.modelPath(context, model),
                    vaePath = if (useTae) null else decoder,
                    t5xxlPath = t5,
                    taesdPath = if (useTae) decoder else null,
                    backend = backend,
                )
            }
            return ImageModelSession(
                modelId = model.id,
                diffusionModelPath = ModelStorage.modelPath(context, model),
                llmPath = ModelStorage.imageTextEncoderPath(context, model),
                llmVisionPath = ModelStorage.imageVisionPath(context, model),
                vaePath = decoder,
                tokenizerPath = ModelStorage.imageTokenizerPath(context, model),
                connectorsPath = ModelStorage.imageConnectorsPath(context, model),
                moeManifestPath = ModelStorage.imageMoeManifestPath(context, model),
            )
        }
    }
}

/** Packed RGB8 image for img2img / reference inputs (rgb.size == width * height * 3). */
class ImageInput(val rgb: ByteArray, val width: Int, val height: Int)

/**
 * Optional inputs for edit-capable models (img2img, inpaint, reference-guided
 * editing). Defaults keep the plain text-to-image path.
 */
data class ImageGenerateOptions(
    val initImage: ImageInput? = null,
    val mask: ByteArray? = null,
    val denoiseStrength: Float = 0f,
    val references: List<ImageInput> = emptyList(),
    val referenceArgs: String? = null,
    val sampleMethod: String? = null,
    val guidance: Float = 0f,
    val vaeTileSize: Int = 0,
    val vaeTileOverlap: Float = 0f
)

/** Metadata for a generated clip; RGB frames live in [rawPath]. */
data class VideoGenerationResult(
    val seed: Long,
    val width: Int,
    val height: Int,
    val frameCount: Int,
    val fps: Int,
    val rawPath: String
)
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
) {
    private constructor(context: Context) : this(context, autoInit = true, onNativeFree = null)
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

        internal fun createForTest(
            initiallyLoaded: Boolean = false,
            session: ImageModelSession? = null,
            onNativeFree: (() -> Unit)? = null,
        ): ImageEngine = ImageEngine(
            context = null,
            autoInit = false,
            onNativeFree = onNativeFree,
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

    @Volatile
    private var resolvedHexagonArch: String? = null

    @Volatile
    private var hexagonArchReason: String = ""

    private external fun nativeCheckCpuSupport(): String?
    private external fun nativeConfigureRuntime(filesDir: String, adspLibDir: String)
    private external fun nativeInit(
        diffusionModelPath: String, llmPath: String, llmVisionPath: String, vaePath: String,
        tokenizerPath: String, t5xxlPath: String, taesdPath: String, nThreads: Int, backend: String,
        hexagonArch: String, flashAttn: Int
    ): Boolean
    private external fun nativeInitEx(
        diffusionModelPath: String, llmPath: String, llmVisionPath: String, vaePath: String,
        tokenizerPath: String, t5xxlPath: String, taesdPath: String, connectorsPath: String,
        moeManifestPath: String, moeMode: Int, moeBackend: String, moeBudgetMb: Long,
        nThreads: Int, backend: String, hexagonArch: String, flashAttn: Int
    ): Boolean
    private external fun nativeMoeReportedBytes(): Long
    // Returns the seed the image was drawn with (>= 0), or -1 on failure.
    private external fun nativeGenerate(
        prompt: String, negative: String,
        width: Int, height: Int, steps: Int, cfg: Float,
        seed: Long, outPngPath: String
    ): Long
    // Extended entry point: optional img2img / inpaint / reference-edit inputs.
    private external fun nativeGenerateEx(
        prompt: String, negative: String,
        width: Int, height: Int, steps: Int, cfg: Float,
        seed: Long, guidance: Float,
        sampleMethod: String, refArgs: String,
        denoiseStrength: Float,
        initRgb: ByteArray?, initWidth: Int, initHeight: Int,
        mask: ByteArray?, maskWidth: Int, maskHeight: Int,
        refsRgb: Array<ByteArray>?, refsWidths: IntArray?, refsHeights: IntArray?,
        vaeTileSize: Int, vaeTileOverlap: Float,
        outPngPath: String
    ): Long
    private external fun nativeSupportsVideo(): Boolean
    // Writes packed RGB24 frames to outRawPath; returns
    // [seed, width, height, frameCount, fps] or null on failure.
    private external fun nativeGenerateVideo(
        prompt: String, negative: String,
        width: Int, height: Int, frames: Int, fps: Int, steps: Int,
        cfg: Float, flowShift: Float, seed: Long,
        sampleMethod: String, vaeTiling: Boolean, outRawPath: String
    ): LongArray?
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
        try {
            Log.i(TAG, "Image engine freed")
        } catch (_: RuntimeException) {
        }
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
        val normalizedMoeBackend = validateMoeConfig(moeMode, moeBackend, moeManifestPath)
        require(moeBudgetMb >= 0L) { "moeBudgetMb must be non-negative: $moeBudgetMb" }
        var ditPath = diffusionModelPath
        runCatchingNonCancellation { DebugProps.getprop("debug.mobiinfer.dit_path") }.getOrNull()
            ?.takeIf { it.isNotBlank() }
            ?.let { p -> if (File(p).exists()) { Log.i(TAG, "dit override: $p (was $diffusionModelPath)"); ditPath = p } }
        check(File(ditPath).exists()) { "Diffusion model not found: $ditPath" }
        if (!llmPath.isNullOrBlank()) {
            check(File(llmPath).exists()) { "Text encoder not found: $llmPath" }
        }
        if (!llmVisionPath.isNullOrBlank()) {
            check(File(llmVisionPath).exists()) { "Vision encoder not found: $llmVisionPath" }
        }
        if (!vaePath.isNullOrBlank()) {
            check(File(vaePath).exists()) { "VAE not found: $vaePath" }
        }
        if (!t5xxlPath.isNullOrBlank()) {
            check(File(t5xxlPath).exists()) { "T5 text encoder not found: $t5xxlPath" }
        }
        if (!taesdPath.isNullOrBlank()) {
            check(File(taesdPath).exists()) { "TAE decoder not found: $taesdPath" }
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
            File(ditPath), llmPath?.let { File(it) }, llmVisionPath?.let { File(it) },
            vaePath?.let { File(it) }, tokenizerPath?.let { File(it) },
            t5xxlPath?.let { File(it) }, taesdPath?.let { File(it) }
        ).sumOf { it.length() }

        try {
            _state.value = ImageState.LoadingModel
            Log.i(TAG, "Initializing imagegen: dit=$ditPath te=${llmPath ?: "-"} vision=${llmVisionPath ?: "-"} t5=${t5xxlPath ?: "-"} taesd=${taesdPath ?: "-"} vae=${vaePath ?: "-"} backend=$backend flash=$flashAttn")
            CriticalLog.log("imagegen", "new_sd_ctx start (footprint ${estimatedFootprintBytes / (1024 * 1024)} MB)")
            val useExtInit = !connectorsPath.isNullOrBlank() ||
                moeMode == MOE_MODE_REQUIRED ||
                (moeMode == MOE_MODE_AUTO && !moeManifestPath.isNullOrBlank())
            val ok = if (useExtInit) {
                nativeInitEx(
                    ditPath, llmPath ?: "", llmVisionPath ?: "", vaePath ?: "",
                    tokenizerPath ?: "", t5xxlPath ?: "", taesdPath ?: "", connectorsPath ?: "",
                    moeManifestPath ?: "", moeMode, normalizedMoeBackend, moeBudgetMb,
                    nThreads, backend, resolvedHexagonArch ?: "", flashAttn
                )
            } else {
                nativeInit(
                    ditPath, llmPath ?: "", llmVisionPath ?: "", vaePath ?: "",
                    tokenizerPath ?: "", t5xxlPath ?: "", taesdPath ?: "", nThreads, backend,
                    resolvedHexagonArch ?: "", flashAttn
                )
            }
            if (!ok) {
                val hint = if (resolvedHexagonArch == null && hexagonArchReason.isNotEmpty()) {
                    " ($hexagonArchReason)"
                } else {
                    ""
                }
                val e = RuntimeException("Imagegen init failed: ${nativeLastError()}$hint")
                lastError = e.message
                _state.value = ImageState.Error(e)
                return@withContext false
            }
            loadedSession = this@loadOnImageThread
            isLoaded = true
            modelVersion = runCatchingNonCancellation { nativeModelVersion() }.getOrDefault("Unknown")
            CriticalLog.log("imagegen", "new_sd_ctx done: $modelVersion")
            _state.value = ImageState.Ready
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
        options: ImageGenerateOptions = ImageGenerateOptions(),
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
            generateOnNativeThread(prompt, negativePrompt, width, height, steps, cfg, seed, options, outputPath)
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
        options: ImageGenerateOptions,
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
            val hasExtras = options.initImage != null || options.mask != null ||
                options.references.isNotEmpty() || !options.sampleMethod.isNullOrBlank() ||
                options.referenceArgs != null || options.guidance > 0f ||
                options.vaeTileSize > 0 || options.vaeTileOverlap > 0f
            val usedSeed = try {
                if (!hasExtras) {
                    nativeGenerate(prompt, negativePrompt, width, height, steps, cfg, seed, outputPath)
                } else {
                    val init = options.initImage
                    val mask = options.mask
                    check(mask == null || init != null) { "Mask requires an init image" }
                    if (init != null) {
                        check(init.width > 0 && init.height > 0 && init.rgb.size == init.width * init.height * 3) {
                            "Init image size mismatch"
                        }
                    }
                    if (mask != null && init != null) {
                        check(mask.size == init.width * init.height) { "Mask size must match init image" }
                    }
                    for (ref in options.references) {
                        check(ref.width > 0 && ref.height > 0 && ref.rgb.size == ref.width * ref.height * 3) {
                            "Reference image size mismatch"
                        }
                    }
                    nativeGenerateEx(
                        prompt, negativePrompt, width, height, steps, cfg, seed,
                        options.guidance, options.sampleMethod ?: "", options.referenceArgs ?: "",
                        options.denoiseStrength,
                        init?.rgb, init?.width ?: 0, init?.height ?: 0,
                        mask, init?.width ?: 0, init?.height ?: 0,
                        if (options.references.isEmpty()) null else Array(options.references.size) { options.references[it].rgb },
                        if (options.references.isEmpty()) null else IntArray(options.references.size) { options.references[it].width },
                        if (options.references.isEmpty()) null else IntArray(options.references.size) { options.references[it].height },
                        options.vaeTileSize, options.vaeTileOverlap,
                        outputPath
                    )
                }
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

    /** True when the currently loaded checkpoint supports video generation. */
    fun supportsVideo(): Boolean = isLoaded && runCatching { nativeSupportsVideo() }.getOrDefault(false)

    /**
     * Generates a video clip (Wan) and writes packed RGB24 frames to [rawPath].
     * The caller encodes [rawPath] into MP4. Returns null on failure (details in [lastError]).
     */
    suspend fun generateVideo(
        prompt: String,
        negativePrompt: String = "",
        width: Int,
        height: Int,
        frameCount: Int,
        fps: Int = 16,
        steps: Int = 20,
        cfg: Float = 6.0f,
        flowShift: Float = 3.0f,
        seed: Long = -1L,
        sampleMethod: String = "euler",
        vaeTiling: Boolean = true,
        rawPath: String
    ): VideoGenerationResult? = withContext(imageDispatcher) {
        var outcome = "not started"
        try {
            check(initialized.isCompleted && initialized.getCompleted()) { "Imagegen native library is not ready" }
            check(isLoaded) { "Image engine not loaded" }
            check(prompt.isNotBlank()) { "Prompt must not be empty" }
            lastError = null
            _state.value = ImageState.Generating
            isGenerating = true
            CriticalLog.log("imagegen", "generateVideo(${width}x$height frames=$frameCount fps=$fps steps=$steps cfg=$cfg flow=$flowShift) -> native call")
            val meta = try {
                nativeGenerateVideo(
                    prompt, negativePrompt, width, height, frameCount, fps, steps,
                    cfg, flowShift, seed, sampleMethod, vaeTiling, rawPath
                )
            } finally {
                isGenerating = false
            }
            if (meta == null || meta.size < 5) {
                outcome = "native failure: ${nativeLastError()}"
                _state.value = ImageState.Error(RuntimeException(outcome))
                lastError = outcome
                return@withContext null
            }
            outcome = "ok seed=${meta[0]} frames=${meta[3]} fps=${meta[4]}"
            _state.value = ImageState.Ready
            VideoGenerationResult(
                seed = meta[0],
                width = meta[1].toInt(),
                height = meta[2].toInt(),
                frameCount = meta[3].toInt(),
                fps = meta[4].toInt(),
                rawPath = rawPath
            )
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            outcome = "error: ${e.javaClass.simpleName}: ${e.message}"
            _state.value = ImageState.Error(e)
            lastError = e.message
            Log.e(TAG, "Error during video generation", e)
            null
        } finally {
            CriticalLog.log("imagegen", "generateVideo finished -> $outcome")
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
