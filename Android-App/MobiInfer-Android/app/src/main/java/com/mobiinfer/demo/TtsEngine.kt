package com.mobiinfer.demo

import android.content.Context
import android.util.Log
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
    private val context: Context
) {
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
    }

    private val ttsDispatcher = nativeDispatcher
    private val ttsScope = CoroutineScope(ttsDispatcher + SupervisorJob())
    private val destroyed = AtomicBoolean(false)
    @Volatile
    private var cancelRequested = false
    @Volatile
    private var lastGenerationCancelled = false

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

    init {
        ttsScope.launch {
            if (destroyed.get()) return@launch
            try {
                check(_state.value is TtsState.Uninitialized)
                _state.value = TtsState.Initializing
                Log.i(TAG, "Loading native library for TTS...")
                System.loadLibrary("mobiinfer") // omni_jni is compiled into the same shared lib
                Log.i(TAG, "TTS native library loaded")
                // Don't auto-init; wait for loadModel to be called
            } catch (e: Exception) {
                Log.e(TAG, "Failed to load native library", e)
                _state.value = TtsState.Error(e)
            }
        }
    }

    suspend fun loadModel(): Boolean = withContext(ttsDispatcher) {
        if (destroyed.get()) return@withContext false
        val model = LlamaEngine.getSelectedModel(context)
        val baseLmPath = LlamaEngine.modelPath(context)
        val acousticPath = LlamaEngine.acousticPath(context) ?: run {
            val e = RuntimeException("Acoustic GGUF not configured for model ${model.id}")
            _state.value = TtsState.Error(e)
            return@withContext false
        }

        try {
            if (!File(baseLmPath).exists()) {
                throw IllegalStateException("BaseLM GGUF not found: $baseLmPath")
            }
            if (!File(acousticPath).exists()) {
                throw IllegalStateException("Acoustic GGUF not found: $acousticPath")
            }
            _state.value = TtsState.LoadingModel
            Log.i(TAG, "Initializing VoxCPM2 runtime: baseLm=$baseLmPath acoustic=$acousticPath")
            val ok = nativeInitOmni(baseLmPath, acousticPath)
            if (!ok) {
                val e = RuntimeException("VoxCPM2 runtime init failed")
                _state.value = TtsState.Error(e)
                return@withContext false
            }
            isLoaded = true
            sampleRate = 48000 // VoxCPM2 native output
            _state.value = TtsState.Ready
            Log.i(TAG, "VoxCPM2 runtime ready")
            return@withContext true
        } catch (e: Exception) {
            Log.e(TAG, "Error loading VoxCPM2 model", e)
            _state.value = TtsState.Error(e)
            return@withContext false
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
        cancelRequested = false
        lastGenerationCancelled = false
        try {
            if (!isLoaded) {
                val e = IllegalStateException("TTS engine not loaded")
                _state.value = TtsState.Error(e)
                return@withContext false
            }
            if (text.isBlank()) {
                val e = IllegalArgumentException("Text must not be empty")
                _state.value = TtsState.Error(e)
                return@withContext false
            }
            if (_state.value !is TtsState.Ready) {
                // A previous generation can still be finishing on the native
                // thread after the UI clicked "Cancel"; report it instead of
                // crashing the process from an uncaught check() failure.
                val e = IllegalStateException("Engine not ready: ${_state.value}")
                _state.value = TtsState.Error(e)
                return@withContext false
            }

            _state.value = TtsState.Generating
            Log.i(TAG, "Generating speech: len=${text.length} cfg=$cfgValue steps=$timesteps refAudio=${referenceWavPath != null}")

            val ok = nativeTtsGenerate(
                text,
                cfgValue,
                timesteps,
                referenceWavPath ?: "",
                outputPath
            )

            if (cancelRequested) {
                lastGenerationCancelled = true
                Log.i(TAG, "TTS generation cancelled by user")
                _state.value = TtsState.Ready
                return@withContext false
            }
            if (!ok) {
                val e = RuntimeException("TTS generation failed")
                _state.value = TtsState.Error(e)
                return@withContext false
            }

            Log.i(TAG, "Speech generated: $outputPath (${File(outputPath).length() / 1024} KB)")
            _state.value = TtsState.Ready
            return@withContext true
        } catch (e: Exception) {
            Log.e(TAG, "Error during TTS generation", e)
            _state.value = TtsState.Error(e)
            return@withContext false
        }
    }

    /** Best-effort cancel: the blocking native call cannot be interrupted, but
     * its result is ignored and the UI is told it was cancelled. */
    fun cancelGeneration() {
        cancelRequested = true
    }

    fun wasLastGenerationCancelled(): Boolean = lastGenerationCancelled

    fun clearGenerationCancelled() {
        lastGenerationCancelled = false
    }

    fun destroy() {
        if (!destroyed.compareAndSet(false, true)) return
        synchronized(Companion) {
            // Enqueue teardown strictly BEFORE clearing Companion.instance so
            // any rapid re-open queues its init behind nativeOmniFree().
            ttsScope.launch(NonCancellable) {
                try {
                    if (isLoaded) {
                        nativeOmniFree()
                        isLoaded = false
                        Log.i(TAG, "TTS engine destroyed")
                    }
                } catch (e: Throwable) {
                    Log.w(TAG, "TTS native teardown failed", e)
                } finally {
                    _state.value = TtsState.Uninitialized
                    ttsScope.cancel()
                }
            }
            if (instance === this) instance = null
        }
    }
}
