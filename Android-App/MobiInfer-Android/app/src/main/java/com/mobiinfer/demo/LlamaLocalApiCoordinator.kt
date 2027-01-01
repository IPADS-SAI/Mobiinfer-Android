package com.mobiinfer.demo

import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Owns the embedded Local API listener state machine, silent-loopback fallback,
 * deferred post-generation downgrade, telemetry reads, and foreground service
 * synchronization for [LlamaEngine].
 *
 * All `*Locked` and `*OnDispatcher` methods must be invoked while holding
 * [LlamaEngine]'s serial native dispatcher. Native JNI functions and Android
 * service hooks are injected via constructor lambdas so every state transition
 * is directly testable on the JVM.
 */
internal class LlamaLocalApiCoordinator(
    private val isNativeLoaded: () -> Boolean,
    private val isNativeCallTimedOut: () -> Boolean,
    private val isEngineReady: () -> Boolean,
    private val currentState: () -> LlamaState,
    private val loadedModelId: () -> String?,
    private val selectedModelId: () -> String,
    private val resolveActiveModel: () -> ModelInfo,
    private val loadedModelIsMoe: () -> Boolean,
    private val isLoadedHexagonNpu: () -> Boolean,
    private val isDenseUsingEmbeddedServer: () -> Boolean,
    private val preferredLocalApiPort: () -> Int,
    private val onExposureTransition: (applyChange: () -> Boolean) -> Unit,
    private val rebindLocalApiNative: (host: String, port: Int, key: String) -> Int,
    private val localApiPortNative: () -> Int,
    private val localApiBindHostNative: () -> String,
    private val localApiInternalTokenNative: () -> String,
    private val stopLocalApiNative: () -> Unit,
    private val getLocalApiTelemetryJsonNative: () -> String,
    private val resetLocalApiTelemetryNative: () -> Unit,
    private val isForegroundServiceActive: () -> Boolean,
    private val startForegroundService: (LocalApiForegroundPolicy.Transition.StartOrUpdate) -> Unit,
    private val stopForegroundService: () -> Unit,
    private val findLanIpv4Address: () -> String? = LocalNetworkAddress::findLanIpv4Address,
    private val logInfo: (String) -> Unit = { Log.i(TAG, it) },
    private val logWarn: (String, Throwable?) -> Unit = { msg, err ->
        if (err != null) Log.w(TAG, msg, err) else Log.w(TAG, msg)
    },
    private val logRuntime: (String) -> Unit = { RuntimeLogBuffer.log("local-api", it) },
    private val runtimeCapabilitiesProvider: () -> RuntimeCapabilities? = { LlamaEngine.runtimeCapabilities },
    private val isBackendProbed: () -> Boolean = { LlamaEngine.isBackendProbed() || isNativeLoaded() },
    private val quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    private val readMemorySignal: () -> EngineCapabilityArbitrator.LiveMemorySignal = {
        EngineCapabilityArbitrator.LiveMemorySignal.UNKNOWN
    },
    private val readActiveStacks: () -> EngineCapabilityArbitrator.ActiveStacksSnapshot = {
        EngineCapabilityArbitrator.ActiveStacksSnapshot(
            imageLoaded = DualStackArbitrator.isProcessImageLoaded(),
            imageBusy = DualStackArbitrator.isProcessImageBusy(),
            ttsLoaded = TtsEngine.isLoadedProcessWide(),
            ttsBusy = TtsEngine.isBusyProcessWide(),
        )
    },
    private val evictIdlePeers: (Set<EngineCapabilityArbitrator.PeerStack>) -> Boolean = { targets ->
        targets.isEmpty()
    },
) {
    private val _localApiPort = MutableStateFlow(0)
    val localApiPortFlow: StateFlow<Int> = _localApiPort.asStateFlow()

    private val _localApiBindHost = MutableStateFlow(ModelPrefsStore.LOCAL_API_BIND_LOOPBACK)
    val localApiBindHostFlow: StateFlow<String> = _localApiBindHost.asStateFlow()

    private val _localApiRunningInfo = MutableStateFlow(LlamaEngine.LocalApiRunningInfo())
    val localApiRunningInfoFlow: StateFlow<LlamaEngine.LocalApiRunningInfo> =
        _localApiRunningInfo.asStateFlow()

    // Retain only a handle to the encrypted record, never the user's key.
    @Volatile
    private var activeCredential: LocalApiKeyStore.Selection? = null

    @Volatile
    var internalLoopbackPort: Int = 0
        private set

    @Volatile
    var internalLoopbackToken: String = ""
        private set

    @Volatile
    var isUserExposed: Boolean = false
        private set

    @Volatile
    private var pendingSilentLoopbackDowngrade: Boolean = false

    @Volatile
    internal var lastArbitrationDecision: EngineCapabilityArbitrator.ArbitrationDecision? = null
        private set

    fun hasActiveLocalApiKey(): Boolean = activeCredential?.requiresKey == true

    fun readKeyForExplicitCopy(): String? {
        val credential = activeCredential?.takeIf { it.requiresKey } ?: return null
        return credential.read()?.takeIf { activeCredential === credential }
    }

    fun currentExposedPort(): Int = _localApiPort.value

    fun clearPendingSilentLoopbackDowngrade() {
        pendingSilentLoopbackDowngrade = false
    }

    fun hasEmbeddedServerLocked(): Boolean =
        (loadedModelIsMoe() && isLoadedHexagonNpu()) || isDenseUsingEmbeddedServer()

    private fun setUserExposed(value: Boolean) {
        onExposureTransition {
            val changed = isUserExposed != value
            isUserExposed = value
            changed
        }
    }

    private fun mapArbitrationRejectionCode(
        decision: EngineCapabilityArbitrator.ArbitrationDecision,
    ): Int = when {
        decision.status == EngineCapabilityArbitrator.DecisionStatus.PENDING ->
            LOCAL_API_ERR_CAPABILITY_PENDING
        EngineCapabilityArbitrator.ArbitrationReason.BACKEND_QUARANTINED in decision.reasons ->
            LOCAL_API_ERR_BACKEND_QUARANTINED
        EngineCapabilityArbitrator.ArbitrationReason.PEER_IMAGE_BUSY in decision.reasons ||
            EngineCapabilityArbitrator.ArbitrationReason.PEER_TTS_BUSY in decision.reasons ||
            decision.status == EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST ->
            LOCAL_API_ERR_PEER_STACK_BUSY
        EngineCapabilityArbitrator.ArbitrationReason.OS_LOW_MEMORY in decision.reasons ||
            EngineCapabilityArbitrator.ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW in decision.reasons ||
            EngineCapabilityArbitrator.ArbitrationReason.VMEM_TIER_NONE in decision.reasons ||
            EngineCapabilityArbitrator.ArbitrationReason.RAM_TIER_TOO_LOW in decision.reasons ->
            LOCAL_API_ERR_MEMORY_CONSTRAINED
        else -> LlamaEngine.LOCAL_API_ERR_UNSUPPORTED
    }

    private fun evaluateLocalServerCapabilityLocked(
        exposingExternal: Boolean,
        lanEnabled: Boolean,
    ): Int {
        var decision = EngineCapabilityArbitrator.evaluateLocalServer(
            runtime = runtimeCapabilitiesProvider(),
            probed = isBackendProbed(),
            isLoadedHexagonNpu = isLoadedHexagonNpu(),
            loadedModelIsMoe = loadedModelIsMoe(),
            denseUsingEmbeddedServer = isDenseUsingEmbeddedServer(),
            exposingExternal = exposingExternal,
            lanEnabled = lanEnabled,
            memory = readMemorySignal(),
            stacks = readActiveStacks(),
            quarantine = quarantine,
        )
        lastArbitrationDecision = decision

        if (decision.status == EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST) {
            logRuntime("Local API requires releasing idle peer stack(s): ${decision.formatDiagnosticSummary()}")
            val evicted = try {
                evictIdlePeers(decision.evictTargets)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                logWarn("Failed to evict idle peer stack before Local API bind", e)
                false
            }
            if (!evicted) {
                return LOCAL_API_ERR_PEER_STACK_BUSY
            }
            decision = EngineCapabilityArbitrator.evaluateLocalServer(
                runtime = runtimeCapabilitiesProvider(),
                probed = isBackendProbed(),
                isLoadedHexagonNpu = isLoadedHexagonNpu(),
                loadedModelIsMoe = loadedModelIsMoe(),
                denseUsingEmbeddedServer = isDenseUsingEmbeddedServer(),
                exposingExternal = exposingExternal,
                lanEnabled = lanEnabled,
                memory = readMemorySignal(),
                stacks = readActiveStacks(),
                quarantine = quarantine,
            )
            lastArbitrationDecision = decision
        }

        if (!decision.isPermitted ||
            decision.status == EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST
        ) {
            logRuntime("Local API bind rejected by capability arbitrator: ${decision.formatDiagnosticSummary()}")
            return mapArbitrationRejectionCode(decision)
        }
        if (decision.status == EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED) {
            logRuntime("Local API admitted under constrained window: ${decision.formatDiagnosticSummary()}")
        }
        return 0
    }

    fun startLocalApiOnDispatcher(
        port: Int,
        credential: LocalApiKeyStore.Selection,
        lanEnabled: Boolean,
    ): Int {
        if (!ModelPrefsStore.isValidLocalApiPort(port)) {
            return LlamaEngine.LOCAL_API_ERR_INVALID_PORT
        }
        check(isEngineReady() && !isNativeCallTimedOut())
        if (loadedModelId() != selectedModelId() || !hasEmbeddedServerLocked()) {
            return LlamaEngine.LOCAL_API_ERR_UNSUPPORTED
        }
        val gateError = evaluateLocalServerCapabilityLocked(
            exposingExternal = true,
            lanEnabled = lanEnabled,
        )
        if (gateError != 0) {
            return gateError
        }
        // Zero-reload listener upgrade from silent internal 127.0.0.1 to user-exposed endpoint.
        return performBindOrRebindLocked(
            lanEnabled = lanEnabled,
            port = port,
            credential = credential,
            successVerb = "Listening",
            failureVerb = "Start",
        )
    }

    fun rebindLocalApiOnDispatcher(
        lanEnabled: Boolean,
        port: Int,
    ): Int {
        val credential = activeCredential ?: return 0
        when (
            LocalApiLifecyclePolicy.resolveRebindAction(
                portValid = ModelPrefsStore.isValidLocalApiPort(port),
                nativeLoaded = isNativeLoaded(),
                nativeCallTimedOut = isNativeCallTimedOut(),
                state = currentState(),
                loadedModelId = loadedModelId(),
                selectedModelId = selectedModelId(),
                isHexagonNpu = isLoadedHexagonNpu(),
                denseUsingEmbeddedServer = isDenseUsingEmbeddedServer(),
            )
        ) {
            LocalApiLifecyclePolicy.RebindAction.INVALID_PORT ->
                return LlamaEngine.LOCAL_API_ERR_INVALID_PORT
            LocalApiLifecyclePolicy.RebindAction.NOT_READY -> return 0
            LocalApiLifecyclePolicy.RebindAction.UNSUPPORTED ->
                return LlamaEngine.LOCAL_API_ERR_UNSUPPORTED
            LocalApiLifecyclePolicy.RebindAction.ALLOW_REBIND -> Unit
        }
        val gateError = evaluateLocalServerCapabilityLocked(
            exposingExternal = true,
            lanEnabled = lanEnabled,
        )
        if (gateError != 0) {
            if (gateError == LOCAL_API_ERR_BACKEND_QUARANTINED && isUserExposed) {
                stopLocalApiOnDispatcher()
            }
            return gateError
        }
        return performBindOrRebindLocked(
            lanEnabled = lanEnabled,
            port = port,
            credential = credential,
            successVerb = "Rebound",
            failureVerb = "Rebind",
        )
    }

    private fun performBindOrRebindLocked(
        lanEnabled: Boolean,
        port: Int,
        credential: LocalApiKeyStore.Selection,
        successVerb: String,
        failureVerb: String,
    ): Int {
        val bindHost = ModelPrefsStore.localApiBindHost(lanEnabled)
        val boundPort = credential.read()?.let { rebindLocalApiNative(bindHost, port, it) }
            ?: run {
                // Never rebind with an empty key, or leave a LAN listener up after a failed downgrade.
                if (isUserExposed) stopLocalApiOnDispatcher()
                return LlamaEngine.LOCAL_API_ERR_KEY_UNAVAILABLE
            }
        if (boundPort > 0) {
            setUserExposed(true)
            pendingSilentLoopbackDowngrade = false
            activeCredential = credential
            internalLoopbackPort = boundPort
            internalLoopbackToken = try {
                localApiInternalTokenNative().trim()
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                internalLoopbackToken
            }
            publishRunningState(boundPort, bindHost)
            logRuntime(
                "$successVerb on http://$bindHost:$boundPort/v1 (lan=$lanEnabled, auth=${credential.requiresKey})"
            )
        } else {
            setUserExposed(false)
            resetState(stopService = true)
            if (hasEmbeddedServerLocked()) {
                ensureSilentLoopbackListenerLocked()
            }
            logRuntime("$failureVerb failed on $bindHost:$port (code=$boundPort)")
        }
        return boundPort
    }

    fun restartLocalApiForLanChangeOnDispatcher(lanEnabled: Boolean): Int {
        if (!isNativeLoaded() || isNativeCallTimedOut() || !isUserExposed) return 0
        val currentPort = localApiPortNative()
        if (currentPort <= 0) {
            setUserExposed(false)
            resetState(stopService = true)
            return 0
        }
        return rebindLocalApiOnDispatcher(
            lanEnabled = lanEnabled,
            port = currentPort,
        )
    }

    fun localApiInternalTokenOnDispatcher(): String =
        if (!isNativeLoaded() || isNativeCallTimedOut()) "" else localApiInternalTokenNative()

    fun getLocalApiTelemetry(): LocalApiTelemetrySnapshot {
        if (!isNativeLoaded() || isNativeCallTimedOut()) {
            return LocalApiTelemetrySnapshot.EMPTY
        }
        return try {
            LocalApiTelemetry.parseJson(getLocalApiTelemetryJsonNative())
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            logWarn("Failed to read Local API telemetry: ${e.message}", null)
            LocalApiTelemetrySnapshot.EMPTY
        }
    }

    fun resetLocalApiTelemetry() {
        if (!isNativeLoaded() || isNativeCallTimedOut()) return
        try {
            resetLocalApiTelemetryNative()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            logWarn("Failed to reset Local API telemetry: ${e.message}", null)
        }
    }

    fun computeDisplayUrl(port: Int, bindHost: String): String {
        if (port <= 0) return ""
        val lanEnabled = bindHost == ModelPrefsStore.LOCAL_API_BIND_LAN
        return if (lanEnabled) {
            findLanIpv4Address()
                ?.let { LocalNetworkAddress.formatLanEndpoint(it, port) }
                ?: LocalNetworkAddress.formatLoopbackEndpoint(port)
        } else {
            LocalNetworkAddress.formatLoopbackEndpoint(port)
        }
    }

    private fun normalizeBindHost(host: String): String =
        if (host == ModelPrefsStore.LOCAL_API_BIND_LAN) {
            ModelPrefsStore.LOCAL_API_BIND_LAN
        } else {
            ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        }

    private fun publishRunningState(port: Int, bindHost: String) {
        val normalizedHost = normalizeBindHost(bindHost)
        val lanEnabled = normalizedHost == ModelPrefsStore.LOCAL_API_BIND_LAN
        val endpoint = computeDisplayUrl(port, normalizedHost)
        _localApiBindHost.value = normalizedHost
        _localApiPort.value = port
        _localApiRunningInfo.value = LlamaEngine.LocalApiRunningInfo(
            port = port,
            bindHost = normalizedHost,
            lanEnabled = lanEnabled,
            displayUrl = endpoint,
            exposed = true,
            externalBusy = false,
        )
        syncForegroundService(port, normalizedHost, endpoint)
    }

    fun resetState(stopService: Boolean) {
        activeCredential = null
        setUserExposed(false)
        pendingSilentLoopbackDowngrade = false
        internalLoopbackPort = 0
        internalLoopbackToken = ""
        _localApiBindHost.value = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        _localApiPort.value = 0
        _localApiRunningInfo.value = LlamaEngine.LocalApiRunningInfo()
        if (stopService) {
            stopForegroundService()
        }
    }

    fun refreshForegroundService(force: Boolean = true) {
        if (!force && isForegroundServiceActive()) return
        val info = _localApiRunningInfo.value
        val model = resolveActiveModel()
        val modelId = loadedModelId() ?: model.id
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
            startForegroundService(transition)
        }
    }

    private fun syncForegroundService(
        port: Int,
        bindHost: String,
        endpointOverride: String? = null,
    ) {
        val endpoint = endpointOverride ?: computeDisplayUrl(port, bindHost)
        val model = resolveActiveModel()
        val modelId = loadedModelId() ?: model.id
        when (
            val transition = LocalApiForegroundPolicy.resolveTransition(
                LocalApiForegroundPolicy.Snapshot(
                    userExposed = isUserExposed,
                    port = port,
                    bindHost = bindHost,
                    endpoint = endpoint,
                    modelId = modelId,
                    modelName = model.displayName,
                )
            )
        ) {
            is LocalApiForegroundPolicy.Transition.Stop -> stopForegroundService()
            is LocalApiForegroundPolicy.Transition.StartOrUpdate -> startForegroundService(transition)
        }
    }

    fun activeLocalServerPorts(): Set<Int> {
        val ports = LinkedHashSet<Int>(2)
        val internalPort = internalLoopbackPort
        if (internalPort in LocalServerChatClient.MIN_PORT..LocalServerChatClient.MAX_PORT) {
            ports.add(internalPort)
        }
        val exposedPort = _localApiPort.value
        if (exposedPort in LocalServerChatClient.MIN_PORT..LocalServerChatClient.MAX_PORT) {
            ports.add(exposedPort)
        }
        return ports
    }

    fun localApiPortOnDispatcher(): Int {
        if (!isUserExposed) return 0
        val port = if (!isNativeLoaded() || isNativeCallTimedOut()) 0 else localApiPortNative()
        if (port <= 0) {
            resetState(stopService = false)
        } else {
            val normalized = normalizeBindHost(localApiBindHostNative())
            val lanEnabled = normalized == ModelPrefsStore.LOCAL_API_BIND_LAN
            _localApiBindHost.value = normalized
            _localApiPort.value = port
            _localApiRunningInfo.value = LlamaEngine.LocalApiRunningInfo(
                port = port,
                bindHost = normalized,
                lanEnabled = lanEnabled,
                displayUrl = computeDisplayUrl(port, normalized),
                exposed = true,
                externalBusy = false,
            )
        }
        return port
    }

    fun localApiBindHostOnDispatcher(): String {
        if (!isUserExposed) {
            return ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        }
        val host = if (!isNativeLoaded() || isNativeCallTimedOut()) "" else localApiBindHostNative()
        val normalized = normalizeBindHost(host)
        _localApiBindHost.value = normalized
        return normalized
    }

    fun ensureSilentLoopbackListenerLocked(): Int {
        if (!isNativeLoaded() || isNativeCallTimedOut() || !hasEmbeddedServerLocked()) {
            return 0
        }
        val gateError = evaluateLocalServerCapabilityLocked(
            exposingExternal = false,
            lanEnabled = false,
        )
        if (gateError != 0) {
            return 0
        }
        val token = try {
            localApiInternalTokenNative().trim()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            logWarn("Failed to fetch internal loopback token", e)
            ""
        }
        if (token.isEmpty()) return 0
        internalLoopbackToken = token

        if (isUserExposed) {
            val existingPort = try {
                localApiPortNative()
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                0
            }
            if (existingPort > 0) {
                internalLoopbackPort = existingPort
                return existingPort
            }
        }

        val preferredPort = preferredLocalApiPort().takeIf { ModelPrefsStore.isValidLocalApiPort(it) }
            ?: LlamaEngine.DEFAULT_LOCAL_API_PORT
        var boundPort = try {
            rebindLocalApiNative(ModelPrefsStore.LOCAL_API_BIND_LOOPBACK, preferredPort, token)
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            logWarn("Silent loopback bind failed on preferred port $preferredPort", e)
            0
        }
        if (boundPort <= 0) {
            boundPort = try {
                rebindLocalApiNative(ModelPrefsStore.LOCAL_API_BIND_LOOPBACK, 0, token)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                logWarn("Silent loopback bind failed on ephemeral port 0", e)
                0
            }
        }
        if (boundPort > 0) {
            internalLoopbackPort = boundPort
            setUserExposed(false)
            pendingSilentLoopbackDowngrade = false
            activeCredential = null
            _localApiPort.value = 0
            _localApiBindHost.value = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
            _localApiRunningInfo.value = LocalApiLifecyclePolicy.hiddenRunningInfo(boundPort)
            logInfo("Silent loopback listener ready on http://127.0.0.1:$boundPort/v1 (internal-only)")
            logRuntime("Internal loopback ready on 127.0.0.1:$boundPort (silent)")
        } else {
            internalLoopbackPort = 0
        }
        return boundPort
    }

    /**
     * Applies any deferred silent-loopback downgrade requested via [stopLocalApiOnDispatcher]
     * while an in-app turn was actively generating. Must be called on the native
     * dispatcher after the engine state has transitioned out of busy state.
     */
    fun consumePendingSilentLoopbackDowngradeLocked() {
        val action = LocalApiLifecyclePolicy.resolvePostGenerationAction(
            pendingSilentLoopbackDowngrade = pendingSilentLoopbackDowngrade,
            localApiUserExposed = isUserExposed,
            nativeLoaded = isNativeLoaded(),
            nativeCallTimedOut = isNativeCallTimedOut(),
            state = currentState(),
            loadedModelId = loadedModelId(),
            loadedModelIsMoe = loadedModelIsMoe(),
            isHexagonNpu = isLoadedHexagonNpu(),
            denseUsingEmbeddedServer = isDenseUsingEmbeddedServer(),
        )
        pendingSilentLoopbackDowngrade = false
        when (action) {
            LocalApiLifecyclePolicy.PostGenerationAction.NONE -> return
            LocalApiLifecyclePolicy.PostGenerationAction.APPLY_SILENT_LOOPBACK_DOWNGRADE -> {
                val silentPort = ensureSilentLoopbackListenerLocked()
                if (silentPort > 0) {
                    logRuntime("Applied deferred silent loopback downgrade on 127.0.0.1:$silentPort")
                } else {
                    runCatchingNonCancellation { stopLocalApiNative() }
                        .onFailure { logWarn("Deferred stopLocalApiNative fallback failed", it) }
                    resetState(stopService = false)
                }
            }
            LocalApiLifecyclePolicy.PostGenerationAction.TEARDOWN_LISTENER -> {
                runCatchingNonCancellation { stopLocalApiNative() }
                    .onFailure { logWarn("Deferred stopLocalApiNative teardown failed", it) }
                resetState(stopService = false)
                logRuntime("Tore down deferred Local API listener after non-ready turn end")
            }
        }
    }

    fun restoreListenerAfterVisionReloadLocked() {
        if (!isNativeLoaded() || isNativeCallTimedOut() || !hasEmbeddedServerLocked()) {
            return
        }
        if (isUserExposed) {
            val prevHost = _localApiBindHost.value
            val prevPort = _localApiPort.value.takeIf { ModelPrefsStore.isValidLocalApiPort(it) }
                ?: preferredLocalApiPort()
            val lanEnabled = prevHost == ModelPrefsStore.LOCAL_API_BIND_LAN
            // rebindLocalApiOnDispatcher() already falls back to ensureSilentLoopbackListenerLocked() on failure.
            rebindLocalApiOnDispatcher(lanEnabled, prevPort)
        } else {
            ensureSilentLoopbackListenerLocked()
        }
    }

    fun stopLocalApiOnDispatcher() {
        val wasExposed = isUserExposed || _localApiPort.value > 0
        setUserExposed(false)
        activeCredential = null
        _localApiPort.value = 0
        _localApiBindHost.value = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        stopForegroundService()

        when (
            LocalApiLifecyclePolicy.resolveStopAction(
                nativeLoaded = isNativeLoaded(),
                nativeCallTimedOut = isNativeCallTimedOut(),
                state = currentState(),
                loadedModelId = loadedModelId(),
                loadedModelIsMoe = loadedModelIsMoe(),
                isHexagonNpu = isLoadedHexagonNpu(),
                denseUsingEmbeddedServer = isDenseUsingEmbeddedServer(),
            )
        ) {
            LocalApiLifecyclePolicy.StopAction.DOWNGRADE_TO_SILENT_LOOPBACK_NOW -> {
                pendingSilentLoopbackDowngrade = false
                _localApiRunningInfo.value =
                    LocalApiLifecyclePolicy.hiddenRunningInfo(internalLoopbackPort)
                // Zero-reload downgrade back to silent fail-closed 127.0.0.1 so
                // external/LAN access stops immediately while in-app chat keeps working.
                val silentPort = ensureSilentLoopbackListenerLocked()
                if (silentPort <= 0) {
                    stopLocalApiNative()
                    resetState(stopService = false)
                }
            }
            LocalApiLifecyclePolicy.StopAction.DEFER_SILENT_LOOPBACK_DOWNGRADE -> {
                // Keep the live loopback listener and internalLoopbackPort/Token
                // intact while in-app generation is streaming SSE over it;
                // sendUserPrompt()'s finally block will apply the downgrade on llamaDispatcher.
                pendingSilentLoopbackDowngrade = true
                _localApiRunningInfo.value =
                    LocalApiLifecyclePolicy.hiddenRunningInfo(internalLoopbackPort)
                logRuntime("Deferred silent loopback downgrade until active generation completes")
            }
            LocalApiLifecyclePolicy.StopAction.TEARDOWN_LISTENER -> {
                pendingSilentLoopbackDowngrade = false
                _localApiRunningInfo.value = LlamaEngine.LocalApiRunningInfo()
                if (isNativeLoaded() && !isNativeCallTimedOut()) {
                    stopLocalApiNative()
                }
                resetState(stopService = false)
            }
        }
        if (wasExposed) {
            logRuntime("Stopped external Local API")
        }
    }

    companion object {
        private const val TAG = "LlamaLocalApiCoord"
        const val LOCAL_API_ERR_CAPABILITY_PENDING = -5
        const val LOCAL_API_ERR_BACKEND_QUARANTINED = -6
        const val LOCAL_API_ERR_MEMORY_CONSTRAINED = -7
        const val LOCAL_API_ERR_PEER_STACK_BUSY = -8
    }
}
