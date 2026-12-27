package com.mobiinfer.demo

import android.content.Context
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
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

sealed class ImageState {
    object Uninitialized : ImageState()
    object Initializing : ImageState()
    object LoadingModel : ImageState()
    object Ready : ImageState()
    object Generating : ImageState()
    data class Error(val exception: Exception) : ImageState()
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

/**
 * Text-to-image engine backed by stable-diffusion.cpp.
 *
 * stable-diffusion.cpp ships its own ggml, so it is built into a separate
 * native library ("imagegen") loaded independently of the llama "mobiinfer"
 * library. All native calls are serialised on a single-threaded dispatcher.
 */
class ImageEngine private constructor(
    private val context: Context
) {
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

        private const val INIT_TIMEOUT_MS = 30_000L

        // A text encode never finishes this fast on a phone; anything shorter is
        // a phase announcement mistaken for the end of the encode.
        private const val MIN_ENCODE_MS = 100L

        // One bridge for the whole process; rebuilt engines re-point it.
        private val sharedBridge = Bridge(null)

        private fun bridgeFor(engine: ImageEngine): Bridge = sharedBridge.also { it.engine = engine }

        @Volatile
        private var instance: ImageEngine? = null

        fun getInstance(context: Context): ImageEngine =
            instance ?: synchronized(this) {
                ImageEngine(context.applicationContext).also { instance = it }
            }

        /** Forgets a destroyed engine so the next request builds a fresh one. */
        private fun forget(engine: ImageEngine) {
            synchronized(this) {
                if (instance === engine) instance = null
            }
        }

        private val DEFAULT_SHIPPED_IMAGE_SKELS = setOf("v73", "v75", "v79", "v81", "v85")

        /**
         * Resolves the Hexagon DSP arch parameter to pass to the vendored
         * sdcpp-hexagon backend (scoped to imagegen, without mutating
         * process-global `GGML_HEXAGON_ARCH`), or `null` to let the backend
         * query `htpdrv_get_arch()` directly from the DSP at runtime.
         */
        internal fun resolveHexagonArch(
            soc: String,
            availableSkels: Set<String> = DEFAULT_SHIPPED_IMAGE_SKELS,
        ): Pair<String?, String> {
            val mapped = when {
                soc.contains("SM8975", true) -> "v85"   // Snapdragon 8 Elite Gen 6
                soc.contains("SM8850", true) -> "v81"   // 8 Elite Gen 5
                soc.contains("SM8750", true) -> "v79"   // 8 Elite
                soc.contains("SM8735", true) -> "v73"   // 8s Gen 4 (probed HTP arch on device)
                soc.contains("SM8650", true) -> "v75"   // 8 Gen 3
                soc.contains("SM8635", true) -> "v75"   // 8s Gen 3
                soc.contains("SM7675", true) -> "v75"   // 7+ Gen 3
                soc.contains("SM7550", true) -> "v75"   // 7 Gen 3
                soc.contains("SM8550", true) -> "v73"   // 8 Gen 2
                soc.contains("SM8475", true) -> "v73"   // 8+ Gen 1
                soc.contains("SM8450", true) -> "v73"   // 8 Gen 1
                else -> null
            }
            val shippedLabel = availableSkels.sorted().joinToString(",")
            if (mapped == null) {
                return null to "unrecognised SoC '$soc'; deferring to imagegen DSP auto-detect (shipped skels: $shippedLabel)"
            }
            if (mapped in availableSkels) {
                return mapped to "SoC '$soc' -> $mapped"
            }
            val targetNum = mapped.removePrefix("v").toIntOrNull()
            val fallback = if (targetNum != null) {
                availableSkels
                    .mapNotNull { s -> s.removePrefix("v").toIntOrNull()?.let { it to s } }
                    .filter { (num, _) -> num <= targetNum }
                    .maxByOrNull { (num, _) -> num }
                    ?.second
            } else {
                null
            }
            return if (fallback != null) {
                fallback to "SoC '$soc' maps to $mapped, not in shipped skels ($shippedLabel); falling back to $fallback"
            } else {
                null to "SoC '$soc' maps to $mapped, no compatible skel in ($shippedLabel); deferring to imagegen DSP auto-detect"
            }
        }
    }

    // Dedicated single thread: native work must stay serialised, but it must
    // not share Dispatchers.IO's pool. limitedParallelism(1) still queues
    // behind every IO task scheduled before it, and nativeGenerate() is a
    // blocking multi-second call - a queued compute is invisible from the
    // outside, which is exactly how "generating image…" could hang forever.
    private val imageExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "imagegen-native").apply { isDaemon = true }
    }
    private val imageDispatcher = imageExecutor.asCoroutineDispatcher()
    private val imageScope = CoroutineScope(imageDispatcher + SupervisorJob())

    private val _state = MutableStateFlow<ImageState>(ImageState.Uninitialized)
    val state: StateFlow<ImageState> = _state.asStateFlow()

    @Volatile
    var isLoaded = false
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

    private external fun nativeSetenv(key: String, value: String)
    private external fun nativeInit(
        diffusionModelPath: String, llmPath: String, llmVisionPath: String, vaePath: String,
        tokenizerPath: String, t5xxlPath: String, taesdPath: String, nThreads: Int, backend: String,
        hexagonArch: String, flashAttn: Int
    ): Boolean
    // Returns the seed the image was drawn with (>= 0), or -1 on failure.
    private external fun nativeGenerate(
        prompt: String, negative: String,
        width: Int, height: Int, steps: Int, cfg: Float,
        seed: Long, outPngPath: String
    ): Long
    // Extended entry point: optional img2img / inpaint / reference-edit inputs.
    // Returns the seed used (>= 0) or -1 on failure (see nativeLastError()).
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
    private external fun nativeLastError(): String
    private external fun nativeSupportsVideo(): Boolean
    // Writes packed RGB24 frames to outRawPath; returns
    // [seed, width, height, frameCount, fps] or null on failure.
    private external fun nativeGenerateVideo(
        prompt: String, negative: String,
        width: Int, height: Int, frames: Int, fps: Int, steps: Int,
        cfg: Float, flowShift: Float, seed: Long,
        sampleMethod: String, vaeTiling: Boolean, outRawPath: String
    ): LongArray?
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
        imageScope.launch {
            try {
                check(_state.value is ImageState.Uninitialized)
                _state.value = ImageState.Initializing
                // Load first: nativeSetenv lives in libimagegen.so. Loading the
                // .so does NOT start the backend; the HTP stack is only brought
                // up at new_sd_ctx() time, so setting env right after load is
                // still in time. HOSTBUF=1 is required for mixed-backend
                // scheduling (see sdcpp-hexagon devdocs 04-delivery §3).
                Log.i(TAG, "Loading native library for image generation...")
                System.loadLibrary("imagegen")
                nativeSetenv("GGML_HEXAGON_HOSTBUF", "1")
                // Keep Hexagon arch scoped to imagegen via nativeInit() rather
                // than process-global setenv("GGML_HEXAGON_ARCH", ...) so the
                // main llama/MoE engine's own DSP detection is never polluted.
                val (hexArch, archReason) = hexagonArchForDevice()
                resolvedHexagonArch = hexArch
                hexagonArchReason = archReason
                val archNum = hexArch?.removePrefix("v")?.toIntOrNull()
                if (archNum != null && archNum <= 73) {
                    nativeSetenv("GGML_HEXAGON_W8A8", "1")
                    nativeSetenv("GGML_HEXAGON_HMX_I8ONLY", "1")
                    Log.i(TAG, "arch v$archNum: INT8 HMX (W8A8) path enabled, fp16 HMX kernels disabled")
                }
                // Headroom on the device budget: the residency planner keeps this
                // much headroom for scratch the graph does not declare. sdcpp's
                // generic default is 512 MB, which on a 4 GiB DSP is more than
                // a whole DiT segment - the Q4 weights (12 x 294 MB + 45 MB
                // runtime) stop fitting and one segment is re-uploaded every
                // sampling step. Measured on v81: 512 MB -> ~2000 ms/step with
                // wstart ~600 ms, 64 MB -> ~520 ms/step with wstart 0.1 ms
                // (all segments resident). v73/v75/v79 DSPs are smaller, so
                // they get the tighter value too; it is a headroom, not a
                // reservation, and a failed allocation still surfaces as an
                // error rather than a crash.
                nativeSetenv("SD_CAPACITY_MARGIN_MB", "64")
                nativeSetenv("GGML_HEXAGON_CONV2D", "1")
                nativeSetenv("SD_TE_CUT_STRIDE", "24")
                nativeSetenv("SD_HEXAGON_PARALLEL_LOAD", "1")
                // The [seg] log line reports wstart (weight upload) against
                // sched (DSP work); its counters only accumulate when this is
                // set, otherwise the line prints zeros.
                nativeSetenv("SD_PROFILE_SEGMENTS", "1")
                DebugProps.applyEnvOverrides { key, value -> nativeSetenv(key, value) }
                nativeSetenv("ADSP_LIBRARY_PATH",
                    "${context.applicationInfo.nativeLibraryDir};/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp")
                nativeSetProgressListener(bridge)
                Log.i(TAG, "Imagegen native library loaded")
            } catch (e: kotlinx.coroutines.CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load native library", e)
                _state.value = ImageState.Error(e)
            }
        }.also { job ->
            job.invokeOnCompletion { cause ->
                initialized.complete(cause == null && _state.value !is ImageState.Error)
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

    private suspend fun awaitInitialized(): Boolean {
        // Bounded wait with an explicit reason: a build without
        // libimagegen.so, or a dlopen that died, must not leave the caller
        // hanging on a deferred nobody will complete.
        val ok = withTimeoutOrNull(INIT_TIMEOUT_MS) { initialized.await() }
            ?: run {
                CriticalLog.log("imagegen", "native library init timed out (${INIT_TIMEOUT_MS} ms)")
                throw IllegalStateException("Imagegen native library did not finish loading")
            }
        if (!ok) {
            throw (state.value as? ImageState.Error)?.exception
                ?: IllegalStateException("Imagegen native library failed to load")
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
        runCatching { nativeFree() }
            .onFailure { Log.w(TAG, "nativeFree failed", it) }
        isLoaded = false
        _state.value = ImageState.Uninitialized
        Log.i(TAG, "Image engine freed")
    }

    private fun discoverShippedImageSkels(): Set<String> {
        val dir = File(context.applicationInfo.nativeLibraryDir)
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

    // Resolves which DSP skel imagegen's vendored sdcpp-hexagon backend should
    // load, or null to let it auto-detect via htpdrv_get_arch().
    private fun hexagonArchForDevice(): Pair<String?, String> {
        val soc = LlamaEngine.deviceSocModel
        val availableSkels = discoverShippedImageSkels()
        val result = resolveHexagonArch(soc, availableSkels)
        CriticalLog.log("imagegen", result.second)
        return result
    }

    suspend fun loadModel(
        diffusionModelPath: String,
        llmPath: String? = null,
        vaePath: String? = null,
        tokenizerPath: String? = null,
        nThreads: Int = 0,
        backend: String = "diffusion=HTP0,te=cpu,vae=HTP0",
        llmVisionPath: String? = null,
        flashAttn: Int = -1,
        t5xxlPath: String? = null,
        taesdPath: String? = null
    ): Boolean = withContext(imageDispatcher) {
        CriticalLog.log("imagegen", "loadModel scheduled on the native thread")
        awaitInitialized()
        var ditPath = diffusionModelPath
        DebugProps.getprop("debug.mobiinfer.dit_path")?.takeIf { it.isNotBlank() }?.let { p ->
            if (File(p).exists()) {
                Log.i(TAG, "dit override: $p (was $diffusionModelPath)")
                ditPath = p
            }
        }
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

        lastError = null
        // DiT + text encoder + VAE are mmapped/loaded into RAM by sdcpp; the
        // file sizes are a good enough upper bound for deciding whether the
        // language model must be unloaded first.
        estimatedFootprintBytes = listOfNotNull(
            File(ditPath), llmPath?.let { File(it) }, llmVisionPath?.let { File(it) },
            vaePath?.let { File(it) }, tokenizerPath?.let { File(it) }, t5xxlPath?.let { File(it) },
            taesdPath?.let { File(it) }
        ).sumOf { it.length() }

        try {
            _state.value = ImageState.LoadingModel
            Log.i(TAG, "Initializing imagegen: dit=$ditPath te=${llmPath ?: "-"} vision=${llmVisionPath ?: "-"} vae=${vaePath ?: "-"} taesd=${taesdPath ?: "-"} backend=$backend")
            CriticalLog.log("imagegen", "new_sd_ctx start (footprint ${estimatedFootprintBytes / (1024 * 1024)} MB)")
            val ok = nativeInit(
                ditPath, llmPath ?: "", llmVisionPath ?: "", vaePath ?: "",
                tokenizerPath ?: "", t5xxlPath ?: "", taesdPath ?: "", nThreads, backend,
                resolvedHexagonArch ?: "", flashAttn
            )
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
            isLoaded = true
            modelVersion = runCatching { nativeModelVersion() }.getOrDefault("Unknown")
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
            generateOnNativeThread(
                prompt, negativePrompt, width, height, steps, cfg, seed, options, outputPath
            )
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
            Log.i(
                TAG,
                "Image generated with seed $usedSeed: $outputPath (${File(outputPath).length() / 1024} KB) " +
                    "timings encode=${lastEncodeMs}ms step=${lastStepMs}ms decode=${lastDecodeMs}ms steps=$steps"
            )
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
     * Generates a video clip (Wan2.1 T2V) and writes packed RGB24 frames to
     * [rawPath]. The caller encodes [rawPath] into MP4. Returns null on failure
     * (details in [lastError]).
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
     * Frees the context and then the thread. Both are queued on the native
     * thread in that order, so a draw that is still running there finishes and
     * the free cannot land on top of it. Shutting the thread down from the
     * caller (as this used to) raced the free: the context was never released
     * and the multi-GB stack leaked.
     */
    @Volatile
    private var destroyed = false

    fun destroy() {
        if (destroyed) return
        destroyed = true
        imageScope.launch {
            freeNative()
            Log.i(TAG, "Image engine destroyed")
        }.invokeOnCompletion {
            shutdownThread()
            imageScope.cancel()
            // The executor is gone: keeping this instance cached made every
            // later call queue forever on a dead thread.
            forget(this)
        }
    }

    /** True once destroy() ran; such an engine can no longer be used. */
    val isDestroyed: Boolean get() = destroyed

    /** Releases the dedicated native thread; call when the engine is replaced. */
    fun shutdownThread() {
        runCatching { imageExecutor.shutdown() }
    }
}
