package com.mobiinfer.demo

import android.util.Log
import androidx.annotation.Keep
import org.json.JSONObject
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.read
import kotlin.concurrent.write

/**
 * Result of a single MiniCPM-o Omni decode unit.
 */
data class OmniUnitResult(
    val text: String,
    val isListen: Boolean,
    val endOfTurn: Boolean,
    val audioSampleCount: Int,
    val ok: Boolean = true,
)

/**
 * Result of polling one 1 Hz MiniCPM-o full-duplex frame.
 */
data class OmniDuplexFrameResult(
    val hasFrame: Boolean,
    val ok: Boolean,
    val userSeq: Long,
    val frameId: Long,
    val isSpeak: Boolean,
    val text: String,
    val nPast: Int,
    val msEncode: Double,
    val msPrefill: Double,
    val msDecode: Double,
    val msTotal: Double,
    val inFlight: Int,
)

/**
 * Streaming callback invoked when the native Token2Wav pipeline produces a
 * 24 kHz mono float32 PCM chunk.
 */
fun interface AudioChunkListener {
    fun onAudioChunk(samples: FloatArray, sampleRate: Int, isFinal: Boolean, generation: Long)
}

/**
 * Thread-safe Kotlin bridge over `minicpmo_jni.cpp` (`tools/omni/omni.h`) for
 * MiniCPM-o 5.5 multimodal and full-duplex inference.
 *
 * Kept strictly separate from [LlamaEngine] (text/VLM) and [TtsEngine] (VoxCPM2)
 * so existing JNI contracts remain unchanged.
 */
class OmniEngine internal constructor(
    private val nativeBridge: NativeBridge?,
) : AutoCloseable {

    constructor() : this(nativeBridge = null)

    internal interface NativeBridge {
        fun init(
            modelDir: String,
            llmPath: String,
            visionPath: String,
            audioPath: String,
            ttsPath: String,
            expertsDir: String,
            useTts: Boolean,
            duplexMode: Boolean,
            nCtx: Int,
            nThreads: Int,
            cacheDir: String,
            isolateDraftSearch: Boolean,
            promptCache: String,
            hyperOsDmaBufCapped: Boolean,
        ): Long

        fun duplexBegin(
            handle: Long,
            systemPrompt: String,
            refAudioPath: String,
            forceListenCount: Int,
            lsThreshold: Float,
        ): Boolean = true

        fun duplexBargeIn(handle: Long): Long = 0L

        fun duplexEnd(handle: Long): Boolean = true

        fun requestStop(handle: Long) = Unit

        fun cancelTranscribe(handle: Long) = Unit

        fun free(handle: Long) = Unit
    }

    companion object {
        internal fun requestsNt2PromptCache(cacheOverride: String?, timesteps: String?): Boolean =
            cacheOverride == "2" || cacheOverride == "nt2" ||
                cacheOverride?.substringAfterLast('/') == "prompt_cache-nt2.gguf" ||
                (cacheOverride.isNullOrEmpty() && (timesteps == "2" || timesteps == "nt2"))

        internal fun requestsNt2PromptCache(): Boolean =
            requestsNt2PromptCache(
                android.system.Os.getenv("OMNI_T2W_PROMPT_CACHE"),
                android.system.Os.getenv("OMNI_T2W_NT"),
            )
        private const val TAG = "OmniEngine"
        const val INPUT_SAMPLE_RATE = 16000
        const val OUTPUT_SAMPLE_RATE = 24000

        private val nativeLibLoaded = AtomicBoolean(false)

        private fun ensureNativeLibraryLoaded() {
            if (nativeLibLoaded.get()) return
            synchronized(this) {
                if (nativeLibLoaded.get()) return
                CpuFeatures.preloadBestGgmlCpu()
                System.loadLibrary("mobiinfer")
                nativeLibLoaded.set(true)
            }
        }

        internal fun parseUnitResultJson(json: String): OmniUnitResult {
            if (json.isBlank()) {
                return OmniUnitResult(
                    text = "",
                    isListen = false,
                    endOfTurn = true,
                    audioSampleCount = 0,
                    ok = false,
                )
            }
            return try {
                val obj = JSONObject(json)
                OmniUnitResult(
                    text = obj.optString("text", ""),
                    isListen = obj.optBoolean("is_listen", false),
                    endOfTurn = obj.optBoolean("end_of_turn", false),
                    audioSampleCount = obj.optInt("audio_samples", 0),
                    ok = obj.optBoolean("ok", true),
                )
            } catch (_: Exception) {
                OmniUnitResult(
                    text = "",
                    isListen = false,
                    endOfTurn = true,
                    audioSampleCount = 0,
                    ok = false,
                )
            }
        }

        internal fun parseDuplexResultJson(json: String): OmniDuplexFrameResult {
            if (json.isBlank()) {
                return emptyDuplexResult()
            }
            return try {
                val obj = JSONObject(json)
                OmniDuplexFrameResult(
                    hasFrame = obj.optBoolean("has_frame", false),
                    ok = obj.optBoolean("ok", false),
                    userSeq = obj.optLong("user_seq", 0L),
                    frameId = obj.optLong("frame_id", -1L),
                    isSpeak = obj.optBoolean("is_speak", false),
                    text = obj.optString("text", ""),
                    nPast = obj.optInt("n_past", 0),
                    msEncode = obj.optDouble("ms_encode", 0.0),
                    msPrefill = obj.optDouble("ms_prefill", 0.0),
                    msDecode = obj.optDouble("ms_decode", 0.0),
                    msTotal = obj.optDouble("ms_total", 0.0),
                    inFlight = obj.optInt("in_flight", 0),
                )
            } catch (_: Exception) {
                emptyDuplexResult()
            }
        }

        private fun emptyDuplexResult() = OmniDuplexFrameResult(
            hasFrame = false,
            ok = false,
            userSeq = 0L,
            frameId = -1L,
            isSpeak = false,
            text = "",
            nPast = 0,
            msEncode = 0.0,
            msPrefill = 0.0,
            msDecode = 0.0,
            msTotal = 0.0,
            inFlight = 0,
        )
    }

    private val lock = Any()
    // Read lock permits concurrent duplex pushUnit / pollResult / bargeIn calls;
    // write lock ensures nativeFree never races an in-flight duplex JNI call.
    private val rwLock = ReentrantReadWriteLock()
    // Publish/retire the handle separately so stop can signal a running native call.
    private val handleLock = Any()

    @Volatile
    private var nativeHandle: Long = 0L
    @Volatile private var stopRequested = false

    @Volatile
    private var persistentAudioListener: AudioChunkListener? = null

    @Volatile
    private var latestDecodeListener: AudioChunkListener? = null

    private var sidecarView: File? = null

    val isInitialized: Boolean
        get() = nativeHandle != 0L

    internal val isRestartable: Boolean get() = isInitialized && !stopRequested

    fun setAudioChunkListener(listener: AudioChunkListener?) {
        persistentAudioListener = listener
    }

    /**
     * Initializes the native MiniCPM-o Omni context.
     *
     * When [expertsDir] is non-empty, Hexagon HTP LES external experts are enabled
     * (or borrowed zero-reload from a resident [LlamaEngine] 35B session).
     */
    fun init(
        modelDir: String,
        llmPath: String,
        visionPath: String = "",
        audioPath: String = "",
        ttsPath: String = "",
        expertsDir: String = "",
        useTts: Boolean = ttsPath.isNotBlank(),
        duplexMode: Boolean = false,
        nCtx: Int = 8192,
        nThreads: Int = 4,
        cacheDir: File? = null,
        promptCache: String? = null,
        sidecarView: File? = null,
        hyperOsDmaBufCapped: Boolean = LlamaEngine.isHyperOsDmaBufCapped(),
    ): Boolean {
        if (nativeBridge == null) {
            ensureNativeLibraryLoaded()
        }
        requestStop()
        synchronized(lock) {
            return rwLock.write {
                releaseLocked()
                val cacheDirPath = cacheDir?.absolutePath.orEmpty()
                val isolateDraftSearch = sidecarView != null && File(llmPath).startsWith(sidecarView)
                val explicitPromptCache = promptCache.orEmpty()
                val handle = if (nativeBridge != null) {
                    nativeBridge.init(
                        modelDir = modelDir,
                        llmPath = llmPath,
                        visionPath = visionPath,
                        audioPath = audioPath,
                        ttsPath = ttsPath,
                        expertsDir = expertsDir,
                        useTts = useTts,
                        duplexMode = duplexMode,
                        nCtx = nCtx,
                        nThreads = nThreads,
                        cacheDir = cacheDirPath,
                        isolateDraftSearch = isolateDraftSearch,
                        promptCache = explicitPromptCache,
                        hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                    )
                } else {
                    nativeInit(
                        modelDir = modelDir,
                        llmPath = llmPath,
                        visionPath = visionPath,
                        audioPath = audioPath,
                        ttsPath = ttsPath,
                        expertsDir = expertsDir,
                        useTts = useTts,
                        duplexMode = duplexMode,
                        nCtx = nCtx,
                        nThreads = nThreads,
                        cacheDir = cacheDirPath,
                        isolateDraftSearch = isolateDraftSearch,
                        promptCache = explicitPromptCache,
                        hyperOsDmaBufCapped = hyperOsDmaBufCapped,
                    )
                }
                if (handle == 0L) {
                    releaseLocked()
                    runCatching { Log.e(TAG, "OmniEngine nativeInit failed for llm=$llmPath") }
                    false
                } else {
                    this.sidecarView = sidecarView
                    synchronized(handleLock) {
                        stopRequested = false
                        nativeHandle = handle
                    }
                    true
                }
            }
        }
    }

    /** Convenience overload resolving all Omni component paths from [modelDir] and [model]. */
    fun init(
        modelDir: File,
        model: ModelInfo,
        useTts: Boolean = model.ttsFileName != null,
        duplexMode: Boolean = model.supportsDuplex,
        nCtx: Int = 8192,
        nThreads: Int = 4,
        cacheDir: File? = null,
        hyperOsDmaBufCapped: Boolean = LlamaEngine.isHyperOsDmaBufCapped(),
    ): Boolean {
        val llmPath = File(modelDir, model.ggufFileName).absolutePath
        val visionPath = if (duplexMode) ModelStorage.resolveOmniVideoPath(modelDir, model).orEmpty()
            else ModelStorage.resolveEffectiveMmprojPath(modelDir, model).orEmpty()
        val audioPath = ModelStorage.resolveEffectiveOmniAudioPath(modelDir, model)
            ?: model.audioFileName?.let { File(modelDir, it).absolutePath }.orEmpty()
        val ttsPath = ModelStorage.resolveEffectiveOmniTtsPath(modelDir, model)
            ?: model.ttsFileName?.let { File(modelDir, it).absolutePath }.orEmpty()
        val view = if (useTts && cacheDir != null && ttsPath.isNotEmpty()) {
            ModelStorage.prepareOmniSidecarView(cacheDir, modelDir, model, File(ttsPath))
        } else null
        val expertsDir = model.expertsDirectory?.let { File(modelDir, it).absolutePath }.orEmpty()
        var initialized = false
        try {
            initialized = init(
                modelDir = (view ?: modelDir).absolutePath,
                llmPath = llmPath,
                visionPath = visionPath,
                audioPath = audioPath,
                ttsPath = view?.let { File(it, "tts/${File(ttsPath).name}").absolutePath } ?: ttsPath,
                expertsDir = expertsDir,
                useTts = useTts,
                duplexMode = duplexMode,
                nCtx = nCtx,
                nThreads = nThreads,
                cacheDir = cacheDir,
                sidecarView = view,
                hyperOsDmaBufCapped = hyperOsDmaBufCapped,
            )
            return initialized
        } finally {
            if (!initialized && view != null) ModelStorage.deleteDirectoryTreeSafe(view)
        }
    }

    fun initSystemPrompt(
        systemPrompt: String = "",
        refAudioPath: String = "",
    ): Boolean = synchronized(lock) {
        rwLock.write {
            val handle = nativeHandle
            if (handle == 0L) return@write false
            latestDecodeListener = null
            nativeInitSystemPrompt(handle, systemPrompt, refAudioPath)
        }
    }

    fun prefillUnit(
        audioPcm16k: FloatArray? = null,
        imageBytes: ByteArray? = null,
        text: String = "",
        unitIndex: Int = 0,
        isEnd: Boolean = false,
    ): Boolean = synchronized(lock) {
        rwLock.write {
            val handle = nativeHandle
            if (handle == 0L) return@write false
            nativePrefillUnit(handle, audioPcm16k, imageBytes, text, unitIndex, isEnd)
        }
    }

    /**
     * Decodes one unit. The listener remains active until the next decode, reset, or release
     * because native synthesis can continue after this method returns. For a continuous
     * stream spanning several units, use [setAudioChunkListener]. Set [speak] to false
     * for text-only output, including transcription.
     */
    fun decodeUnit(
        maxTokens: Int = 256,
        listener: AudioChunkListener? = null,
        speak: Boolean = true,
    ): OmniUnitResult = synchronized(lock) {
        rwLock.write {
            val handle = nativeHandle
            if (handle == 0L) {
                return@write OmniUnitResult(
                    text = "",
                    isListen = false,
                    endOfTurn = true,
                    audioSampleCount = 0,
                    ok = false,
                )
            }
            latestDecodeListener = if (speak) listener else null
            val deliverAudio = speak && (listener != null || persistentAudioListener != null)
            try {
                val result = parseUnitResultJson(nativeDecodeUnit(handle, maxTokens, deliverAudio, speak))
                if (!result.ok) latestDecodeListener = null
                result
            } catch (error: Throwable) {
                latestDecodeListener = null
                throw error
            }
        }
    }

    /** Retains the handle while Vision loads, alongside duplex audio push and poll. */
    fun enableVision(path: String): Boolean = rwLock.read {
        val handle = nativeHandle
        handle != 0L && nativeEnableVision(handle, path)
    }

    fun duplexBegin(
        systemPrompt: String = "",
        refAudioPath: String = "",
        forceListenCount: Int = 1,
        lsThreshold: Float = 0.3f,
    ): Boolean = synchronized(lock) {
        rwLock.write {
            val handle = nativeHandle
            if (handle == 0L) return@write false
            latestDecodeListener = null
            if (nativeBridge != null) {
                nativeBridge.duplexBegin(handle, systemPrompt, refAudioPath, forceListenCount, lsThreshold)
            } else {
                nativeDuplexBegin(handle, systemPrompt, refAudioPath, forceListenCount, lsThreshold)
            }
        }
    }

    fun duplexPushUnit(
        audioPcm16k: FloatArray? = null,
        imageBytes: ByteArray? = null,
        eventText: String = "",
        maxSliceNums: Int = 1,
        userSeq: Long = 0L,
        audioSampleCount: Int = audioPcm16k?.size ?: 0,
    ): Long = rwLock.read {
        val handle = nativeHandle
        if (handle == 0L) return@read 0L
        nativeDuplexPushUnit(handle, audioPcm16k, audioSampleCount, imageBytes, eventText, maxSliceNums, userSeq)
    }

    internal fun duplexPushImageUnit(
        audioPcm16k: FloatArray?,
        image: OmniDuplexImage?,
        eventText: String,
        maxSliceNums: Int,
        userSeq: Long,
        audioSampleCount: Int = audioPcm16k?.size ?: 0,
    ): Long = when (image) {
        is OmniDuplexImage.RawRgb -> rwLock.read {
            val handle = nativeHandle
            if (handle == 0L) return@read 0L
            nativeDuplexPushRawRgb(
                handle, audioPcm16k, audioSampleCount, image.bytes, image.width, image.height, eventText, maxSliceNums, userSeq,
            )
        }
        is OmniDuplexImage.Encoded -> duplexPushUnit(audioPcm16k, image.bytes, eventText, maxSliceNums, userSeq, audioSampleCount)
        null -> duplexPushUnit(audioPcm16k, null, eventText, maxSliceNums, userSeq, audioSampleCount)
    }

    fun duplexPollResult(timeoutMs: Int = 500): OmniDuplexFrameResult = rwLock.read {
        val handle = nativeHandle
        if (handle == 0L) return@read emptyDuplexResult()
        parseDuplexResultJson(nativeDuplexPollResult(handle, timeoutMs))
    }

    fun duplexPeekLiveText(): String = rwLock.read {
        val h = nativeHandle
        if (h == 0L) "" else nativeDuplexPeekLiveText(h)
    }

    fun duplexBargeIn(): Long = rwLock.read {
        val handle = nativeHandle
        if (handle == 0L) return@read -1L
        if (nativeBridge != null) nativeBridge.duplexBargeIn(handle) else nativeDuplexBargeIn(handle)
    }

    fun duplexEnd(): Boolean {
        duplexBargeIn()
        return synchronized(lock) {
            rwLock.write {
                val handle = nativeHandle
                if (handle == 0L) return@write false
                latestDecodeListener = null
                if (nativeBridge != null) nativeBridge.duplexEnd(handle) else nativeDuplexEnd(handle)
            }
        }
    }

    fun reset(): Boolean = synchronized(lock) {
        rwLock.write {
            val handle = nativeHandle
            if (handle == 0L) return@write false
            latestDecodeListener = null
            nativeReset(handle)
        }
    }

    /**
     * Transcribes a recorded 16 kHz mono WAV file offline using the already-loaded
     * audio + LLM context without reloading weights. Restores session mode and resets
     * KV state before returning so the engine remains clean for warm reuse.
     */
    fun transcribeWav(
        wavFile: File,
        systemPrompt: String,
        maxTokens: Int = 96,
    ): String = synchronized(lock) {
        rwLock.write {
            val handle = nativeHandle
            if (handle == 0L || stopRequested || !wavFile.isFile) return@write ""
            latestDecodeListener = null
            nativeTranscribeWav(handle, wavFile.absolutePath, systemPrompt, maxTokens)
        }
    }

    /** Interrupts an in-flight [transcribeWav] without poisoning the engine for warm reuse. */
    fun cancelTranscribe() {
        synchronized(handleLock) {
            val handle = nativeHandle
            if (handle != 0L) {
                if (nativeBridge != null) nativeBridge.cancelTranscribe(handle) else nativeCancelTranscribe(handle)
            }
        }
    }

    /** Stops the current session at the next native interruption point. Call [close] to release it. */
    fun requestStop() {
        synchronized(handleLock) {
            val handle = nativeHandle
            if (handle != 0L) {
                stopRequested = true
                if (nativeBridge != null) nativeBridge.requestStop(handle) else nativeRequestStop(handle)
            }
        }
    }

    fun release() {
        requestStop()
        synchronized(lock) {
            rwLock.write {
                releaseLocked()
            }
        }
    }

    override fun close() {
        release()
    }

    private fun releaseLocked() {
        val handle = synchronized(handleLock) {
            val previous = nativeHandle
            nativeHandle = 0L
            previous
        }
        try {
            if (handle != 0L) {
                latestDecodeListener = null
                if (nativeBridge != null) nativeBridge.free(handle) else nativeFree(handle)
            }
        } finally {
            sidecarView?.let(ModelStorage::deleteDirectoryTreeSafe)
            sidecarView = null
        }
    }

    // Invoked by native T2W worker thread via JNI GetMethodID(..., "onAudioChunkFromNative", "([FIZJ)V").
    // Must stay `private` + `@Keep` (NEVER `internal`, which mangles the JVM method name).
    @Keep
    private fun onAudioChunkFromNative(
        samples: FloatArray,
        sampleRate: Int,
        isFinal: Boolean,
        generation: Long,
    ) {
        latestDecodeListener?.onAudioChunk(samples, sampleRate, isFinal, generation)
        persistentAudioListener?.onAudioChunk(samples, sampleRate, isFinal, generation)
    }

    private external fun nativeInit(
        modelDir: String,
        llmPath: String,
        visionPath: String,
        audioPath: String,
        ttsPath: String,
        expertsDir: String,
        useTts: Boolean,
        duplexMode: Boolean,
        nCtx: Int,
        nThreads: Int,
        cacheDir: String,
        isolateDraftSearch: Boolean,
        promptCache: String,
        hyperOsDmaBufCapped: Boolean,
    ): Long

    private external fun nativeEnableVision(handle: Long, visionPath: String): Boolean

    private external fun nativeInitSystemPrompt(
        handle: Long,
        systemPrompt: String,
        refAudioPath: String,
    ): Boolean

    private external fun nativePrefillUnit(
        handle: Long,
        audioPcm16k: FloatArray?,
        imageBytes: ByteArray?,
        text: String,
        unitIndex: Int,
        isEnd: Boolean,
    ): Boolean

    private external fun nativeDecodeUnit(
        handle: Long,
        maxTokens: Int,
        deliverAudioCallback: Boolean,
        speak: Boolean,
    ): String

    private external fun nativeDuplexBegin(
        handle: Long,
        systemPrompt: String,
        refAudioPath: String,
        forceListenCount: Int,
        lsThreshold: Float,
    ): Boolean

    private external fun nativeDuplexPushUnit(
        handle: Long,
        audioPcm16k: FloatArray?,
        audioSampleCount: Int,
        imageBytes: ByteArray?,
        eventText: String,
        maxSliceNums: Int,
        userSeq: Long,
    ): Long

    private external fun nativeDuplexPushRawRgb(
        handle: Long,
        audioPcm16k: FloatArray?,
        audioSampleCount: Int,
        rgb: ByteArray,
        width: Int,
        height: Int,
        eventText: String,
        maxSliceNums: Int,
        userSeq: Long,
    ): Long

    private external fun nativeDuplexPollResult(
        handle: Long,
        timeoutMs: Int,
    ): String

    private external fun nativeDuplexPeekLiveText(handle: Long): String

    private external fun nativeDuplexBargeIn(handle: Long): Long

    private external fun nativeDuplexEnd(handle: Long): Boolean

    private external fun nativeRequestStop(handle: Long)

    private external fun nativeReset(handle: Long): Boolean

    private external fun nativeCancelTranscribe(handle: Long)

    private external fun nativeTranscribeWav(
        handle: Long,
        wavPath: String,
        systemPrompt: String,
        maxTokens: Int,
    ): String

    fun getSessionPerfStats(): String = rwLock.read {
        val handle = nativeHandle
        if (handle == 0L) return@read "{}"
        try {
            nativeGetSessionPerfStats(handle)
        } catch (_: LinkageError) {
            "{}"
        }
    }

    @Keep
    private external fun nativeGetSessionPerfStats(handle: Long): String

    private external fun nativeFree(handle: Long)
}
