package com.mobiinfer.demo

import android.content.Context
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

sealed class TtsState {
    object Uninitialized : TtsState()
    object Initializing : TtsState()
    object LoadingModel : TtsState()
    object Ready : TtsState()
    object Generating : TtsState()
    data class Error(val exception: Exception) : TtsState()
}

class TtsEngine private constructor(
    private val context: Context?,
    private val autoInit: Boolean = true,
    private val onNativeInitOmni: ((String, String) -> Boolean)? = null,
    private val onNativeTtsGenerate: ((String, Float, Int, String, String) -> Boolean)? = null,
    private val onNativeOmniFree: (() -> Unit)? = null,
) {
    private constructor(context: Context) : this(context, autoInit = true)

    companion object {
        private val TAG = TtsEngine::class.java.simpleName

        // Shared single-thread dispatcher across instances so a quick re-open
        // serializes init/load strictly after the previous instance's nativeOmniFree().
        @OptIn(ExperimentalCoroutinesApi::class)
        private val nativeDispatcher = Dispatchers.IO.limitedParallelism(1)

        @Volatile
        private var instance: TtsEngine? = null

        fun getInstance(context: Context): TtsEngine =
            instance ?: synchronized(this) {
                instance ?: TtsEngine(context.applicationContext).also { instance = it }
            }

        internal fun createForTest(
            initiallyLoaded: Boolean = false,
            onNativeInitOmni: ((String, String) -> Boolean)? = null,
            onNativeTtsGenerate: ((String, Float, Int, String, String) -> Boolean)? = null,
            onNativeOmniFree: (() -> Unit)? = null,
        ): TtsEngine = TtsEngine(
            context = null,
            autoInit = false,
            onNativeInitOmni = onNativeInitOmni,
            onNativeTtsGenerate = onNativeTtsGenerate,
            onNativeOmniFree = onNativeOmniFree,
        ).also { engine ->
            if (initiallyLoaded) {
                engine.isLoaded = true
                engine._state.value = TtsState.Ready
            }
        }
    }

    private val ttsDispatcher = nativeDispatcher
    private val ttsScope = CoroutineScope(ttsDispatcher + SupervisorJob())
    private val destroyed = AtomicBoolean(false)

    private val _state = MutableStateFlow<TtsState>(TtsState.Uninitialized)
    val state: StateFlow<TtsState> = _state.asStateFlow()

    @Volatile
    var isLoaded = false
        private set

    @Volatile
    var sampleRate: Int = 48000
        private set

    private external fun nativeInitOmni(baseLmPath: String, acousticPath: String): Boolean
    private external fun nativeTtsGenerate(
        text: String, cfgValue: Float, timesteps: Int,
        refWavPath: String, outputPath: String
    ): Boolean
    private external fun nativeOmniFree()

    private fun logInfoSafe(message: String) {
        try {
            Log.i(TAG, message)
        } catch (_: RuntimeException) {
        }
    }

    private fun logWarnSafe(message: String, t: Throwable) {
        try {
            Log.w(TAG, message, t)
        } catch (_: RuntimeException) {
        }
    }

    private fun logErrorSafe(message: String, t: Throwable) {
        try {
            Log.e(TAG, message, t)
        } catch (_: RuntimeException) {
        }
    }

    init {
        if (autoInit) {
            ttsScope.launch {
                if (destroyed.get()) return@launch
                try {
                    check(_state.value is TtsState.Uninitialized)
                    _state.value = TtsState.Initializing
                    logInfoSafe("Loading native library for TTS...")
                    CpuFeatures.preloadBestGgmlCpu()
                    System.loadLibrary("mobiinfer") // omni_jni is compiled into the same shared lib
                    logInfoSafe("TTS native library loaded")
                    // Don't auto-init; wait for loadModel to be called
                } catch (e: CancellationException) {
                    if (_state.value is TtsState.Initializing) {
                        _state.value = TtsState.Uninitialized
                    }
                    throw e
                } catch (e: Exception) {
                    logErrorSafe("Failed to load native library", e)
                    _state.value = TtsState.Error(e)
                    throw e
                }
            }
        }
    }

    suspend fun loadModel(): Boolean = withContext(ttsDispatcher) {
        if (destroyed.get()) return@withContext false
        val appCtx = requireNotNull(context) { "TtsEngine requires a Context for loadModel()" }
        val model = LlamaEngine.getSelectedModel(appCtx)
        val baseLmPath = LlamaEngine.modelPath(appCtx)
        val acousticPath = LlamaEngine.acousticPath(appCtx) ?: run {
            val e = RuntimeException("Acoustic GGUF not configured for model ${model.id}")
            _state.value = TtsState.Error(e)
            return@withContext false
        }
        loadModelPathsLocked(baseLmPath, acousticPath)
    }

    internal suspend fun loadModelPaths(baseLmPath: String, acousticPath: String): Boolean =
        withContext(ttsDispatcher) {
            loadModelPathsLocked(baseLmPath, acousticPath)
        }

    private fun loadModelPathsLocked(baseLmPath: String, acousticPath: String): Boolean {
        if (destroyed.get()) return false
        check(File(baseLmPath).exists()) { "BaseLM GGUF not found: $baseLmPath" }
        check(File(acousticPath).exists()) { "Acoustic GGUF not found: $acousticPath" }

        try {
            _state.value = TtsState.LoadingModel
            logInfoSafe("Initializing VoxCPM2 runtime: baseLm=$baseLmPath acoustic=$acousticPath")
            val ok = onNativeInitOmni?.invoke(baseLmPath, acousticPath)
                ?: nativeInitOmni(baseLmPath, acousticPath)
            if (!ok) {
                val e = RuntimeException("VoxCPM2 runtime init failed")
                _state.value = TtsState.Error(e)
                return false
            }
            isLoaded = true
            sampleRate = 48000 // VoxCPM2 native output
            _state.value = TtsState.Ready
            logInfoSafe("VoxCPM2 runtime ready")
            return true
        } catch (e: CancellationException) {
            if (_state.value is TtsState.LoadingModel) {
                _state.value = if (isLoaded) TtsState.Ready else TtsState.Uninitialized
            }
            throw e
        } catch (e: Exception) {
            logErrorSafe("Error loading VoxCPM2 model", e)
            _state.value = TtsState.Error(e)
            return false
        }
    }

    suspend fun generate(
        text: String,
        cfgValue: Float = 2.0f,
        timesteps: Int = 5,
        referenceWavPath: String? = null,
        outputPath: String
    ): Boolean = withContext(ttsDispatcher) {
        if (destroyed.get()) return@withContext false
        check(isLoaded) { "TTS engine not loaded" }
        check(text.isNotBlank()) { "Text must not be empty" }
        check(_state.value is TtsState.Ready) { "Engine not ready: ${_state.value}" }

        try {
            _state.value = TtsState.Generating
            logInfoSafe("Generating speech: len=${text.length} cfg=$cfgValue steps=$timesteps refAudio=${referenceWavPath != null}")

            val ok = onNativeTtsGenerate?.invoke(
                text,
                cfgValue,
                timesteps,
                referenceWavPath ?: "",
                outputPath
            ) ?: nativeTtsGenerate(
                text,
                cfgValue,
                timesteps,
                referenceWavPath ?: "",
                outputPath
            )

            if (!ok) {
                val e = RuntimeException("TTS generation failed")
                _state.value = TtsState.Error(e)
                return@withContext false
            }

            logInfoSafe("Speech generated: $outputPath (${File(outputPath).length() / 1024} KB)")
            _state.value = TtsState.Ready
            return@withContext true
        } catch (e: CancellationException) {
            // Restore Ready/Uninitialized so the engine is not permanently wedged
            // in Generating and subsequent generate() calls can proceed.
            if (_state.value is TtsState.Generating) {
                _state.value = if (isLoaded) TtsState.Ready else TtsState.Uninitialized
            }
            throw e
        } catch (e: Exception) {
            logErrorSafe("Error during TTS generation", e)
            _state.value = TtsState.Error(e)
            return@withContext false
        }
    }

    fun destroy() {
        if (!destroyed.compareAndSet(false, true)) return
        synchronized(Companion) {
            // Enqueue teardown strictly BEFORE clearing Companion.instance so
            // any rapid re-open queues its init behind nativeOmniFree().
            ttsScope.launch(NonCancellable) {
                try {
                    if (isLoaded) {
                        onNativeOmniFree?.invoke() ?: nativeOmniFree()
                        logInfoSafe("TTS engine destroyed")
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Throwable) {
                    logWarnSafe("TTS native teardown failed", e)
                } finally {
                    isLoaded = false
                    _state.value = TtsState.Uninitialized
                    ttsScope.cancel()
                }
            }
            if (instance === this) instance = null
        }
    }
}
