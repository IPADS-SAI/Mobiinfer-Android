package com.mobiinfer.demo

import android.content.Context
import android.os.Build
import android.util.Log
import com.mobiinfer.demo.imagegen.MemoryBudget
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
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

internal class TtsArbitrationException(
    val decision: EngineCapabilityArbitrator.ArbitrationDecision,
    message: String,
) : IllegalStateException(message)

class TtsEngine private constructor(
    private val context: Context?,
    dispatcher: CoroutineDispatcher = nativeDispatcher,
    private val autoLoadNative: Boolean = true,
    private val sdkIntProvider: () -> Int = { Build.VERSION.SDK_INT },
    private val abiProvider: () -> String = { Build.SUPPORTED_ABIS.firstOrNull().orEmpty() },
    private val totalRamBytesProvider: () -> Long = {
        context?.let { ctx -> runCatchingNonCancellation { MemoryBudget.totalBytes(ctx) }.getOrDefault(0L) } ?: 0L
    },
    private val runtimeCapabilitiesProvider: () -> RuntimeCapabilities? = { LlamaEngine.runtimeCapabilities },
    private val isBackendProbed: () -> Boolean = { LlamaEngine.isBackendProbed() },
    private val quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    private val sessionFaults: EngineCapabilityArbitrator.SessionFaultTracker = EngineCapabilityArbitrator.sessionFaults,
    private val memorySignalProvider: () -> EngineCapabilityArbitrator.LiveMemorySignal = {
        context?.let { EngineCapabilityArbitrator.sampleLiveMemory(it) }
            ?: EngineCapabilityArbitrator.LiveMemorySignal.UNKNOWN
    },
    private val activeStacksProvider: suspend () -> EngineCapabilityArbitrator.ActiveStacksSnapshot = {
        EngineCapabilityArbitrator.snapshotActiveStacks()
    },
    private val evictIdlePeers: suspend (Set<EngineCapabilityArbitrator.PeerStack>) -> Boolean = { targets ->
        evictIdlePeersProcessWide(targets)
    },
    private val modelPathsProvider: () -> ModelPaths? = {
        context?.let { modelPaths(it, LlamaEngine.getSelectedModel(it)) }
    },
    private val initOmniOverride: ((baseLmPath: String, acousticPath: String) -> Boolean)? = null,
    private val generateOverride: ((text: String, cfgValue: Float, timesteps: Int, refWavPath: String, outputPath: String) -> Boolean)? = null,
    private val cancelOverride: (() -> Unit)? = null,
    private val freeOmniOverride: (() -> Unit)? = null,
    private val logInfo: (String) -> Unit = { Log.i(TAG, it) },
    private val logWarn: (String, Throwable?) -> Unit = { msg, err ->
        if (err != null) Log.w(TAG, msg, err) else Log.w(TAG, msg)
    },
    private val logError: (String, Throwable?) -> Unit = { msg, err ->
        if (err != null) Log.e(TAG, msg, err) else Log.e(TAG, msg)
    },
    private val logRuntime: (String) -> Unit = { RuntimeLogBuffer.log("tts", it) },
) {
    internal data class ModelPaths(
        val modelId: String,
        val baseLmPath: String,
        val acousticPath: String?,
        val baseExists: Boolean = true,
        val acousticExists: Boolean = true,
        val footprintBytes: Long = 0L,
    )

    companion object {
        private val TAG = TtsEngine::class.java.simpleName

        private fun modelPaths(context: Context, model: ModelInfo): ModelPaths {
            val base = File(ModelStorage.modelPath(context, model))
            val acoustic = ModelStorage.acousticPath(context, model)?.let(::File)
            return ModelPaths(
                modelId = model.id,
                baseLmPath = base.path,
                acousticPath = acoustic?.path,
                baseExists = base.isFile,
                acousticExists = acoustic?.isFile == true,
                footprintBytes = base.length() + (acoustic?.length() ?: 0L),
            )
        }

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

        internal fun getInstanceOrNull(): TtsEngine? =
            instance?.takeUnless { it.destroyed.get() }

        internal fun isLoadedProcessWide(): Boolean =
            getInstanceOrNull()?.isLoaded == true

        internal fun isBusyProcessWide(): Boolean {
            val engine = getInstanceOrNull() ?: return false
            val st = engine.state.value
            return st is TtsState.LoadingModel || st is TtsState.Generating
        }

        /**
         * Safely releases a resident idle TTS model when a peer stack (ImageGen
         * or Local API server) requires RAM or HyperOS DMA-BUF headroom.
         * Never interrupts an active load or speech generation turn.
         */
        internal suspend fun releaseIdleIfUnowned(): Boolean {
            val engine = getInstanceOrNull() ?: return true
            if (isBusyProcessWide()) return false
            return engine.unloadIfIdle()
        }

        private suspend fun evictIdlePeersProcessWide(
            targets: Set<EngineCapabilityArbitrator.PeerStack>,
        ): Boolean {
            var allReleased = true
            if (EngineCapabilityArbitrator.PeerStack.LLM in targets) {
                val llama = LlamaEngine.getInstanceOrNull()
                if (llama != null && llama.isLoadedForImageArbitration()) {
                    if (DualStackArbitrator.isLlmActive || llama.isActivelyBusyForImageArbitration()) {
                        allReleased = false
                    } else {
                        val released = ChatModelRelease.forImage(llama, cancelGenerationFirst = false)
                        if (!released) allReleased = false
                    }
                }
            }
            if (EngineCapabilityArbitrator.PeerStack.IMAGE in targets) {
                val image = ImageEngine.getInstanceOrNull()
                if (image != null && image.isLoaded && !image.isDestroyed) {
                    if (DualStackArbitrator.isProcessImageBusy()) {
                        allReleased = false
                    } else {
                        val released = DualStackArbitrator.releaseIdleImageEngineIfUnowned(image)
                        if (!released && image.isLoaded && !image.isDestroyed) {
                            allReleased = false
                        }
                    }
                }
            }
            if (allReleased && targets.isNotEmpty()) {
                runCatchingNonCancellation {
                    System.gc()
                    Runtime.getRuntime().gc()
                }
            }
            return allReleased
        }

        internal fun createForTest(
            dispatcher: CoroutineDispatcher = Dispatchers.Unconfined,
            sdkInt: () -> Int = { 35 },
            abi: () -> String = { "arm64-v8a" },
            totalRamBytes: () -> Long = { 16_000_000_000L },
            runtimeCapabilities: () -> RuntimeCapabilities? = { null },
            isBackendProbed: () -> Boolean = { true },
            quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine(),
            sessionFaults: EngineCapabilityArbitrator.SessionFaultTracker = EngineCapabilityArbitrator.SessionFaultTracker(),
            memorySignal: () -> EngineCapabilityArbitrator.LiveMemorySignal = {
                EngineCapabilityArbitrator.LiveMemorySignal(
                    availableRamBytes = 6L * 1024L * 1024L * 1024L,
                    lowMemory = false,
                )
            },
            activeStacks: suspend () -> EngineCapabilityArbitrator.ActiveStacksSnapshot = {
                EngineCapabilityArbitrator.ActiveStacksSnapshot()
            },
            evictIdlePeers: suspend (Set<EngineCapabilityArbitrator.PeerStack>) -> Boolean = { true },
            modelPaths: () -> ModelPaths? = {
                ModelPaths(
                    modelId = "voxcpm2",
                    baseLmPath = "/virtual/baselm.gguf",
                    acousticPath = "/virtual/acoustic.gguf",
                    baseExists = true,
                    acousticExists = true,
                    footprintBytes = 1024L * 1024L * 1024L,
                )
            },
            initOmni: (String, String) -> Boolean = { _, _ -> true },
            generate: (String, Float, Int, String, String) -> Boolean = { _, _, _, _, _ -> true },
            cancel: () -> Unit = {},
            freeOmni: () -> Unit = {},
            nativeReady: Boolean = true,
            nativeInitFailure: Exception? = null,
            logRuntime: (String) -> Unit = {},
        ): TtsEngine = TtsEngine(
            context = null,
            dispatcher = dispatcher,
            autoLoadNative = false,
            sdkIntProvider = sdkInt,
            abiProvider = abi,
            totalRamBytesProvider = totalRamBytes,
            runtimeCapabilitiesProvider = runtimeCapabilities,
            isBackendProbed = isBackendProbed,
            quarantine = quarantine,
            sessionFaults = sessionFaults,
            memorySignalProvider = memorySignal,
            activeStacksProvider = activeStacks,
            evictIdlePeers = evictIdlePeers,
            modelPathsProvider = modelPaths,
            initOmniOverride = initOmni,
            generateOverride = generate,
            cancelOverride = cancel,
            freeOmniOverride = freeOmni,
            logInfo = {},
            logWarn = { _, _ -> },
            logError = { _, _ -> },
            logRuntime = logRuntime,
        ).apply {
            nativeLibLoaded.set(nativeReady)
            nativeInitError = nativeInitFailure
            if (nativeInitFailure != null) {
                _state.value = TtsState.Error(nativeInitFailure)
            } else if (nativeReady) {
                _state.value = TtsState.Initializing
            }
        }
    }

    private val ttsDispatcher = dispatcher
    private val ttsScope = CoroutineScope(ttsDispatcher + SupervisorJob())
    private val destroyed = AtomicBoolean(false)
    private val loadMutex = Mutex()
    private var loadedPaths: ModelPaths? = null
    private var loadedForReadAloud = false
    private val nativeLibLoaded = AtomicBoolean(false)

    @Volatile
    private var nativeInitError: Exception? = null

    @Volatile
    internal var lastArbitrationDecision: EngineCapabilityArbitrator.ArbitrationDecision? = null
        private set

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
    private external fun nativeTtsPrepareGeneration()
    private external fun nativeTtsCancel()
    private external fun nativeOmniFree()

    fun cancel() {
        if (_state.value !is TtsState.Generating) return
        cancelOverride?.invoke() ?: nativeTtsCancel()
    }

    private val nativeInitJob: Job?

    init {
        nativeInitJob = if (autoLoadNative) {
            ttsScope.launch {
                if (destroyed.get()) return@launch
                try {
                    check(_state.value is TtsState.Uninitialized)
                    _state.value = TtsState.Initializing
                    val platformFailures = EngineCapabilityArbitrator.checkNativeAbiAndSdk(
                        sdkInt = sdkIntProvider(),
                        abi = abiProvider(),
                    )
                    if (platformFailures.isNotEmpty()) {
                        val decision = evaluateTtsCapability(footprintBytes = 0L)
                        lastArbitrationDecision = decision
                        val reason = decision.primaryReason?.wireCode ?: "unsupported_platform"
                        sessionFaults.record(EngineCapabilityArbitrator.EngineKind.TTS, reason)
                        val err = TtsArbitrationException(
                            decision,
                            "TTS native library blocked by capability gate: ${decision.formatDiagnosticSummary()}",
                        )
                        nativeInitError = err
                        _state.value = TtsState.Error(err)
                        logRuntime("Blocked TTS native load: ${decision.formatDiagnosticSummary()}")
                        return@launch
                    }
                    logInfo("Loading native library for TTS...")
                    CpuFeatures.preloadBestGgmlCpu()
                    System.loadLibrary("mobiinfer") // omni_jni is compiled into the same shared lib
                    nativeLibLoaded.set(true)
                    logInfo("TTS native library loaded")
                    // Don't auto-init; wait for loadModel to be called
                } catch (e: CancellationException) {
                    throw e
                } catch (e: LinkageError) {
                    logError("TTS native library is incompatible with this device", e)
                    sessionFaults.record(EngineCapabilityArbitrator.EngineKind.TTS, "tts_native_link_error")
                    val wrapped = IllegalStateException("TTS native library incompatible: ${e.message}", e)
                    nativeInitError = wrapped
                    _state.value = TtsState.Error(wrapped)
                } catch (e: Exception) {
                    logError("Failed to load native library", e)
                    sessionFaults.record(
                        EngineCapabilityArbitrator.EngineKind.TTS,
                        e.message ?: e.javaClass.simpleName,
                    )
                    nativeInitError = e
                    _state.value = TtsState.Error(e)
                }
            }
        } else null
    }

    private suspend fun evaluateTtsCapability(footprintBytes: Long): EngineCapabilityArbitrator.ArbitrationDecision =
        EngineCapabilityArbitrator.evaluateTts(
            runtime = runtimeCapabilitiesProvider(),
            probed = isBackendProbed(),
            sdkInt = sdkIntProvider(),
            abi = abiProvider(),
            totalRamBytes = totalRamBytesProvider(),
            memory = memorySignalProvider(),
            stacks = activeStacksProvider(),
            modelFootprintBytes = footprintBytes,
            quarantine = quarantine,
        )

    suspend fun loadModel(): Boolean = loadModel(allowPeerEviction = true, modelPathsProvider)

    internal suspend fun loadReadAloudModel(model: ModelInfo): Boolean =
        loadModel(allowPeerEviction = false) {
            context?.let { modelPaths(it, model) } ?: modelPathsProvider()
        }

    private suspend fun loadModel(
        allowPeerEviction: Boolean,
        resolvePaths: () -> ModelPaths?,
    ): Boolean = loadMutex.withLock {
        nativeInitJob?.join()
        loadModelOnDispatcher(allowPeerEviction, resolvePaths)
    }

    private suspend fun loadModelOnDispatcher(
        allowPeerEviction: Boolean,
        resolvePaths: () -> ModelPaths?,
    ): Boolean = withContext(ttsDispatcher) {
        if (destroyed.get()) return@withContext false
        val initErr = nativeInitError
        if (initErr != null || !nativeLibLoaded.get()) {
            val failure = initErr ?: IllegalStateException("TTS native library is not loaded")
            isLoaded = false
            _state.value = TtsState.Error(failure)
            return@withContext false
        }

        val paths = resolvePaths() ?: run {
            val e = RuntimeException("TTS model configuration unavailable")
            isLoaded = false
            _state.value = TtsState.Error(e)
            return@withContext false
        }
        if (isLoaded && loadedPaths == paths && _state.value is TtsState.Ready) {
            if (allowPeerEviction) loadedForReadAloud = false
            return@withContext true
        }
        // A chat read must not displace a model owned by the dedicated TTS screen.
        if (isLoaded && ((!allowPeerEviction && !loadedForReadAloud) || !unloadIfIdle())) {
            return@withContext false
        }
        val baseLmPath = paths.baseLmPath
        val acousticPath = paths.acousticPath ?: run {
            val e = RuntimeException("Acoustic GGUF not configured for model ${paths.modelId}")
            isLoaded = false
            _state.value = TtsState.Error(e)
            return@withContext false
        }
        if (!paths.baseExists) {
            val e = IllegalStateException("BaseLM GGUF not found: $baseLmPath")
            isLoaded = false
            _state.value = TtsState.Error(e)
            return@withContext false
        }
        if (!paths.acousticExists) {
            val e = IllegalStateException("Acoustic GGUF not found: $acousticPath")
            isLoaded = false
            _state.value = TtsState.Error(e)
            return@withContext false
        }

        var decision = evaluateTtsCapability(paths.footprintBytes)
        lastArbitrationDecision = decision

        if (allowPeerEviction && decision.status == EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST) {
            logRuntime("Releasing idle peer stack(s) before TTS load: ${decision.formatDiagnosticSummary()}")
            val evicted = try {
                evictIdlePeers(decision.evictTargets)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                logWarn("Idle peer eviction failed before TTS load", e)
                false
            }
            if (!evicted) {
                val err = TtsArbitrationException(
                    decision,
                    "Unable to release idle peer stack before TTS load: ${decision.formatDiagnosticSummary()}",
                )
                sessionFaults.record(
                    EngineCapabilityArbitrator.EngineKind.TTS,
                    decision.primaryReason?.wireCode ?: "peer_eviction_failed",
                )
                isLoaded = false
                _state.value = TtsState.Error(err)
                return@withContext false
            }
            decision = evaluateTtsCapability(paths.footprintBytes)
            lastArbitrationDecision = decision
        }

        if (!allowPeerEviction &&
            decision.status == EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST
        ) {
            logRuntime("Read-aloud TTS skipped to preserve resident peer stack: ${decision.formatDiagnosticSummary()}")
            return@withContext false
        }

        if (!decision.isPermitted ||
            decision.status == EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST
        ) {
            val reason = decision.primaryReason?.wireCode ?: "tts_arbitration_rejected"
            logRuntime("TTS load blocked by capability arbitrator: ${decision.formatDiagnosticSummary()}")
            sessionFaults.record(EngineCapabilityArbitrator.EngineKind.TTS, reason)
            val err = TtsArbitrationException(
                decision,
                "TTS load blocked: ${decision.formatDiagnosticSummary()}",
            )
            isLoaded = false
            _state.value = TtsState.Error(err)
            return@withContext false
        }

        if (decision.status == EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED) {
            logRuntime("TTS admitted under constrained window: ${decision.formatDiagnosticSummary()}")
        }

        if (destroyed.get()) return@withContext false
        try {
            _state.value = TtsState.LoadingModel
            logInfo("Initializing VoxCPM runtime")
            val ok = initOmniOverride?.invoke(baseLmPath, acousticPath)
                ?: nativeInitOmni(baseLmPath, acousticPath)
            if (!ok) {
                sessionFaults.record(EngineCapabilityArbitrator.EngineKind.TTS, "tts_native_init_failed")
                val e = RuntimeException("VoxCPM2 runtime init failed")
                isLoaded = false
                _state.value = TtsState.Error(e)
                return@withContext false
            }
            sessionFaults.clear(EngineCapabilityArbitrator.EngineKind.TTS)
            loadedPaths = paths
            loadedForReadAloud = !allowPeerEviction
            isLoaded = true
            sampleRate = 48000 // VoxCPM2 native output
            _state.value = TtsState.Ready
            logInfo("VoxCPM2 runtime ready")
            return@withContext true
        } catch (e: CancellationException) {
            isLoaded = false
            throw e
        } catch (e: OutOfMemoryError) {
            logError("Out of memory loading VoxCPM2 model", e)
            sessionFaults.record(EngineCapabilityArbitrator.EngineKind.TTS, "tts_oom")
            val wrapped = IllegalStateException("TTS model load ran out of memory", e)
            isLoaded = false
            _state.value = TtsState.Error(wrapped)
            return@withContext false
        } catch (e: LinkageError) {
            logError("Native linkage failure loading VoxCPM2 model", e)
            sessionFaults.record(EngineCapabilityArbitrator.EngineKind.TTS, "tts_native_link_error")
            val wrapped = IllegalStateException("TTS native library error: ${e.message}", e)
            isLoaded = false
            _state.value = TtsState.Error(wrapped)
            return@withContext false
        } catch (e: Exception) {
            logError("Error loading VoxCPM2 model", e)
            sessionFaults.record(
                EngineCapabilityArbitrator.EngineKind.TTS,
                e.message ?: e.javaClass.simpleName,
            )
            isLoaded = false
            _state.value = TtsState.Error(e)
            return@withContext false
        }
    }

    suspend fun generate(
        text: String,
        cfgValue: Float = 2.0f,
        timesteps: Int = 5,
        referenceWavPath: String? = null,
        outputPath: String,
        expectedModelId: String? = null,
    ): Boolean = withContext(ttsDispatcher) {
        if (destroyed.get()) return@withContext false
        check(isLoaded) { "TTS engine not loaded" }
        check(expectedModelId == null || loadedPaths?.modelId == expectedModelId) { "TTS model changed" }
        check(text.isNotBlank()) { "Text must not be empty" }
        check(_state.value is TtsState.Ready || _state.value is TtsState.Error) {
            "Engine not ready: ${_state.value}"
        }

        try {
            if (generateOverride == null) nativeTtsPrepareGeneration()
            _state.value = TtsState.Generating
            currentCoroutineContext().ensureActive()
            logInfo("Generating speech: len=${text.length} cfg=$cfgValue steps=$timesteps refAudio=${referenceWavPath != null}")

            val ok = generateOverride?.invoke(
                text,
                cfgValue,
                timesteps,
                referenceWavPath ?: "",
                outputPath,
            ) ?: nativeTtsGenerate(
                text,
                cfgValue,
                timesteps,
                referenceWavPath ?: "",
                outputPath
            )

            currentCoroutineContext().ensureActive()
            if (!ok) {
                val e = RuntimeException("TTS generation failed")
                _state.value = TtsState.Error(e)
                return@withContext false
            }

            logInfo("Speech generated: ${File(outputPath).length() / 1024} KB")
            _state.value = TtsState.Ready
            return@withContext true
        } catch (e: CancellationException) {
            if (isLoaded && _state.value is TtsState.Generating) {
                _state.value = TtsState.Ready
            }
            throw e
        } catch (e: Exception) {
            logError("Error during TTS generation", e)
            _state.value = TtsState.Error(e)
            return@withContext false
        }
    }

    internal suspend fun unloadReadAloudModel(modelId: String) {
        withContext(NonCancellable + ttsDispatcher) {
            if (loadedForReadAloud && loadedPaths?.modelId == modelId) unloadIfIdle()
        }
    }

    internal suspend fun unloadIfIdle(): Boolean = withContext(NonCancellable + ttsDispatcher) {
        if (destroyed.get() || !isLoaded) return@withContext true
        val current = _state.value
        if (current is TtsState.Generating || current is TtsState.LoadingModel) {
            return@withContext false
        }
        try {
            freeOmniOverride?.invoke() ?: nativeOmniFree()
            isLoaded = false
            _state.value = if (nativeLibLoaded.get()) TtsState.Initializing else TtsState.Uninitialized
            loadedPaths = null
            loadedForReadAloud = false
            logRuntime("Released idle TTS model")
            true
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            logWarn("Idle TTS model unload failed", e)
            false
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
                        freeOmniOverride?.invoke() ?: nativeOmniFree()
                        isLoaded = false
                        logInfo("TTS engine destroyed")
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Throwable) {
                    logWarn("TTS native teardown failed", e)
                } finally {
                    _state.value = TtsState.Uninitialized
                    ttsScope.cancel()
                }
            }
            if (instance === this) instance = null
        }
    }
}
