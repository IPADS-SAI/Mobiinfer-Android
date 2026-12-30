package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.Rule
import org.junit.rules.TemporaryFolder
import org.junit.Assert.assertNull

class LlamaLocalApiCoordinatorTest {
    @get:Rule val dir = TemporaryFolder()
    private val wrappingKey = TestWrappingKey()
    private fun store() = LocalApiKeyStore({ dir.root }, wrappingKey)
    private fun select(input: String) = store().prepareForStart(input, store().hasSavedKey())

    private class Harness {
        var nativeLoaded = true
        var nativeTimedOut = false
        var state: LlamaState = LlamaState.ModelReady
        var loadedModelId: String? = "qwen35-moe"
        var selectedModelId: String = "qwen35-moe"
        var loadedModelIsMoe = true
        var isLoadedHexagonNpu = true
        var isDenseUsingEmbeddedServer = false
        var preferredPort = 8080
        var foregroundActive = false
        var lanIp: String? = "198.51.100.42"

        var nativeRebindResult: (String, Int, String) -> Int = { _, port, _ ->
            if (port == 0) 41234 else port
        }
        var nativePort = 8080
        var nativeBindHost = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK
        var nativeInternalToken = "internal-secret-token"
        var nativeTelemetryJson = """{"active_external":0,"active_app":0,"total_requests":2}"""
        var throwOnTelemetry = false
        var throwOnResetTelemetry = false

        val rebindCalls = mutableListOf<Triple<String, Int, String>>()
        var stopNativeCalls = 0
        var resetTelemetryCalls = 0
        var exposureTransitions = 0
        val startedTransitions = mutableListOf<LocalApiForegroundPolicy.Transition.StartOrUpdate>()
        var stopForegroundCalls = 0

        val model = ModelInfo.ALL_KNOWN_MODELS.first()
        var runtimeCapabilities: RuntimeCapabilities? = null
        var backendProbed: Boolean = true
        val quarantine = RuntimeBackendQuarantine()
        var memorySignal = EngineCapabilityArbitrator.LiveMemorySignal.UNKNOWN
        var activeStacks = EngineCapabilityArbitrator.ActiveStacksSnapshot()
        var evictIdlePeersHandler: (Set<EngineCapabilityArbitrator.PeerStack>) -> Boolean = { it.isEmpty() }
        val evictedPeerCalls = mutableListOf<Set<EngineCapabilityArbitrator.PeerStack>>()

        val coordinator = LlamaLocalApiCoordinator(
            isNativeLoaded = { nativeLoaded },
            isNativeCallTimedOut = { nativeTimedOut },
            isEngineReady = { state is LlamaState.ModelReady },
            currentState = { state },
            loadedModelId = { loadedModelId },
            selectedModelId = { selectedModelId },
            resolveActiveModel = { model },
            loadedModelIsMoe = { loadedModelIsMoe },
            isLoadedHexagonNpu = { isLoadedHexagonNpu },
            isDenseUsingEmbeddedServer = { isDenseUsingEmbeddedServer },
            preferredLocalApiPort = { preferredPort },
            onExposureTransition = { applyChange ->
                if (applyChange()) exposureTransitions++
            },
            rebindLocalApiNative = { host, port, key ->
                rebindCalls += Triple(host, port, key)
                nativeRebindResult(host, port, key).also { bound ->
                    if (bound > 0) {
                        nativePort = bound
                        nativeBindHost = host
                    }
                }
            },
            localApiPortNative = { nativePort },
            localApiBindHostNative = { nativeBindHost },
            localApiInternalTokenNative = { nativeInternalToken },
            stopLocalApiNative = {
                stopNativeCalls++
                nativePort = 0
            },
            getLocalApiTelemetryJsonNative = {
                if (throwOnTelemetry) throw IllegalStateException("native fail")
                nativeTelemetryJson
            },
            resetLocalApiTelemetryNative = {
                if (throwOnResetTelemetry) throw IllegalStateException("reset fail")
                resetTelemetryCalls++
            },
            isForegroundServiceActive = { foregroundActive },
            startForegroundService = {
                foregroundActive = true
                startedTransitions += it
            },
            stopForegroundService = {
                foregroundActive = false
                stopForegroundCalls++
            },
            findLanIpv4Address = { lanIp },
            logInfo = {},
            logWarn = { _, _ -> },
            logRuntime = {},
            runtimeCapabilitiesProvider = { runtimeCapabilities },
            isBackendProbed = { backendProbed },
            quarantine = quarantine,
            readMemorySignal = { memorySignal },
            readActiveStacks = { activeStacks },
            evictIdlePeers = { targets ->
                evictedPeerCalls += targets
                evictIdlePeersHandler(targets)
            },
        )
    }

    @Test
    fun startAndLanTogglePreserveKeyAndUpdateFlows() {
        val h = Harness()

        val bound = h.coordinator.startLocalApiOnDispatcher(port = 8080, credential = select("  my-key  "), lanEnabled = false)
        assertEquals(8080, bound)
        assertTrue(h.coordinator.isUserExposed)
        assertTrue(h.coordinator.hasActiveLocalApiKey())
        assertEquals("my-key", h.coordinator.readKeyForExplicitCopy())
        assertEquals(8080, h.coordinator.localApiPortFlow.value)
        assertEquals(ModelPrefsStore.LOCAL_API_BIND_LOOPBACK, h.coordinator.localApiBindHostFlow.value)
        assertEquals("http://127.0.0.1:8080/v1", h.coordinator.localApiRunningInfoFlow.value.displayUrl)
        assertEquals(1, h.exposureTransitions)
        assertEquals(1, h.startedTransitions.size)

        val lanPort = h.coordinator.restartLocalApiForLanChangeOnDispatcher(lanEnabled = true)
        assertEquals(8080, lanPort)
        assertEquals(ModelPrefsStore.LOCAL_API_BIND_LAN, h.coordinator.localApiBindHostFlow.value)
        assertEquals("http://198.51.100.42:8080/v1", h.coordinator.localApiRunningInfoFlow.value.displayUrl)
        assertEquals("my-key", h.coordinator.readKeyForExplicitCopy())
        assertEquals(Triple(ModelPrefsStore.LOCAL_API_BIND_LAN, 8080, "my-key"), h.rebindCalls.last())
    }

    @Test
    fun startAutomaticallySavesAndReusesTheKeyAcrossStopAndProcessRecreation() {
        fun start(h: Harness, input: String, expected: String) {
            assertEquals(8080, h.coordinator.startLocalApiOnDispatcher(8080, select(input), lanEnabled = false))
            assertEquals(expected, h.rebindCalls.last().third)
        }
        val h = Harness()
        start(h, "saved-key", "saved-key")
        h.coordinator.stopLocalApiOnDispatcher()
        assertFalse(h.coordinator.hasActiveLocalApiKey())
        assertNull(h.coordinator.readKeyForExplicitCopy())
        assertEquals(h.nativeInternalToken, h.rebindCalls.last().third)
        start(h, "", "saved-key")
        h.coordinator.stopLocalApiOnDispatcher()
        start(Harness(), "", "saved-key")
        start(Harness(), "replacement", "replacement")
        store().forget()
        start(Harness(), "", "")
    }

    @Test
    fun unreadableKeyBlocksStartAndStopsExposedListenerOnLanOrVisionRebind() {
        val required = select("saved-key")
        val fresh = Harness()
        wrappingKey.available = false
        assertEquals(LlamaEngine.LOCAL_API_ERR_KEY_UNAVAILABLE,
            fresh.coordinator.startLocalApiOnDispatcher(8080, required, lanEnabled = true))
        assertTrue(fresh.rebindCalls.isEmpty())
        for (vision in listOf(true, false)) {
            wrappingKey.available = true
            val h = Harness()
            h.coordinator.startLocalApiOnDispatcher(8080, required, lanEnabled = true)
            wrappingKey.available = false
            assertNull(h.coordinator.readKeyForExplicitCopy())
            if (vision) h.coordinator.restoreListenerAfterVisionReloadLocked()
            else assertEquals(LlamaEngine.LOCAL_API_ERR_KEY_UNAVAILABLE,
                h.coordinator.restartLocalApiForLanChangeOnDispatcher(lanEnabled = false))
            assertFalse(h.coordinator.isUserExposed)
            assertFalse(h.coordinator.hasActiveLocalApiKey())
            assertEquals(Triple(ModelPrefsStore.LOCAL_API_BIND_LOOPBACK, 8080, h.nativeInternalToken),
                h.rebindCalls.last())
            assertTrue(h.rebindCalls.none { it.third.isEmpty() })
        }
    }

    @Test
    fun startRejectsInvalidPortAndUnsupportedModel() {
        val h = Harness()
        assertEquals(
            LlamaEngine.LOCAL_API_ERR_INVALID_PORT,
            h.coordinator.startLocalApiOnDispatcher(port = 80, credential = select(""), lanEnabled = false),
        )

        h.loadedModelId = "other-model"
        assertEquals(
            LlamaEngine.LOCAL_API_ERR_UNSUPPORTED,
            h.coordinator.startLocalApiOnDispatcher(port = 8080, credential = select(""), lanEnabled = false),
        )
    }

    @Test
    fun bindFailureResetsStateAndFallsBackToSilentLoopback() {
        val h = Harness()
        h.nativeRebindResult = { host, port, _ ->
            if (host == ModelPrefsStore.LOCAL_API_BIND_LAN) -1 else if (port == 0) 45123 else -1
        }

        val rc = h.coordinator.startLocalApiOnDispatcher(port = 8080, credential = select("k"), lanEnabled = true)
        assertEquals(-1, rc)
        assertFalse(h.coordinator.isUserExposed)
        assertEquals(0, h.coordinator.localApiPortFlow.value)
        assertEquals(45123, h.coordinator.internalLoopbackPort)
        assertEquals(setOf(45123), h.coordinator.activeLocalServerPorts())
        assertTrue(h.stopForegroundCalls >= 1)
    }

    @Test
    fun stopDuringGenerationDefersSilentDowngradeUntilTurnEnds() {
        val h = Harness()
        assertEquals(8080, h.coordinator.startLocalApiOnDispatcher(8080, select("secret"), lanEnabled = false))

        h.state = LlamaState.Generating
        h.coordinator.stopLocalApiOnDispatcher()

        assertFalse(h.coordinator.isUserExposed)
        assertEquals(0, h.coordinator.localApiPortFlow.value)
        assertEquals(8080, h.coordinator.internalLoopbackPort)
        assertEquals(0, h.stopNativeCalls)

        // Generation completes and returns to ModelReady -> deferred downgrade applies.
        h.state = LlamaState.ModelReady
        h.coordinator.consumePendingSilentLoopbackDowngradeLocked()

        assertFalse(h.coordinator.isUserExposed)
        assertEquals(8080, h.coordinator.internalLoopbackPort)
        assertEquals(
            Triple(ModelPrefsStore.LOCAL_API_BIND_LOOPBACK, 8080, "internal-secret-token"),
            h.rebindCalls.last(),
        )
    }

    @Test
    fun stopDuringGenerationTearsDownWhenTurnEndsInError() {
        val h = Harness()
        assertEquals(8080, h.coordinator.startLocalApiOnDispatcher(8080, select("secret"), lanEnabled = false))

        h.state = LlamaState.Generating
        h.coordinator.stopLocalApiOnDispatcher()

        h.state = LlamaState.Error(RuntimeException("boom"))
        h.coordinator.consumePendingSilentLoopbackDowngradeLocked()

        assertEquals(1, h.stopNativeCalls)
        assertEquals(0, h.coordinator.internalLoopbackPort)
        assertTrue(h.coordinator.activeLocalServerPorts().isEmpty())
    }

    @Test
    fun restoreListenerAfterVisionReloadRestoresExposedOrSilentMode() {
        val h = Harness()
        h.coordinator.startLocalApiOnDispatcher(9090, select("api-key"), lanEnabled = true)
        h.rebindCalls.clear()

        h.coordinator.restoreListenerAfterVisionReloadLocked()
        assertEquals(
            Triple(ModelPrefsStore.LOCAL_API_BIND_LAN, 9090, "api-key"),
            h.rebindCalls.single(),
        )

        h.coordinator.stopLocalApiOnDispatcher()
        h.rebindCalls.clear()
        h.coordinator.restoreListenerAfterVisionReloadLocked()
        assertEquals(
            Triple(ModelPrefsStore.LOCAL_API_BIND_LOOPBACK, 8080, "internal-secret-token"),
            h.rebindCalls.single(),
        )
    }

    @Test
    fun computeDisplayUrlFallsBackToLoopbackWhenLanIpMissing() {
        val h = Harness()
        assertEquals("", h.coordinator.computeDisplayUrl(0, ModelPrefsStore.LOCAL_API_BIND_LOOPBACK))
        assertEquals(
            "http://198.51.100.42:8080/v1",
            h.coordinator.computeDisplayUrl(8080, ModelPrefsStore.LOCAL_API_BIND_LAN),
        )
        h.lanIp = null
        assertEquals(
            "http://127.0.0.1:8080/v1",
            h.coordinator.computeDisplayUrl(8080, ModelPrefsStore.LOCAL_API_BIND_LAN),
        )
    }

    @Test
    fun telemetryReadAndResetHandleUnavailableOrFailingNativeCleanly() {
        val h = Harness()
        h.throwOnTelemetry = true
        assertEquals(LocalApiTelemetrySnapshot.EMPTY, h.coordinator.getLocalApiTelemetry())

        h.throwOnResetTelemetry = true
        h.coordinator.resetLocalApiTelemetry()
        assertEquals(0, h.resetTelemetryCalls)

        h.throwOnResetTelemetry = false
        h.coordinator.resetLocalApiTelemetry()
        assertEquals(1, h.resetTelemetryCalls)

        h.nativeTimedOut = true
        assertEquals("", h.coordinator.localApiInternalTokenOnDispatcher())
        assertEquals(LocalApiTelemetrySnapshot.EMPTY, h.coordinator.getLocalApiTelemetry())
    }

    private fun readyRuntime(
        ramBytes: Long = 16_000_000_000L,
        hyperOs: Boolean = false,
        activeBackend: RuntimeBackend = RuntimeBackend.NPU_HEXAGON,
    ): RuntimeCapabilities {
        val hex = BackendCapability(
            status = CapabilityStatus.READY,
            rawArch = 81,
            selectedSkel = 81,
            nHvx = 6,
            nHmx = 1,
            smokeOps = listOf("ADD_F32_64x64"),
        )
        val vk = BackendCapability(
            status = CapabilityStatus.READY,
            apiVersion = 1L,
            smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
        )
        val profile = DeviceCapabilityProfile(
            cacheFingerprint = "local-api-fp",
            sdkInt = 35,
            abi = "arm64-v8a",
            socModel = "SM8850",
            ramBytes = ramBytes,
            shippedSkels = listOf(79, 81),
        ).withBackends(mapOf(ProbeBackend.HEXAGON to hex, ProbeBackend.VULKAN to vk))
        return RuntimeCapabilities(
            profile = profile,
            enabledMask = CapabilityProbePolicy.readyMask(profile),
            activeBackend = activeBackend,
            temporaryFallback = false,
            retryHtpOnRestart = false,
            imageSkels = setOf(81),
            hyperOsDmaBufCapped = hyperOs,
        )
    }

    @Test
    fun capabilityPendingAndQuarantineGateStartRebindAndSilentLoopback() {
        val h = Harness()
        h.runtimeCapabilities = readyRuntime()

        // 1. Pending probe rejects start cleanly with ZERO native rebinds.
        h.backendProbed = false
        assertEquals(
            LlamaLocalApiCoordinator.LOCAL_API_ERR_CAPABILITY_PENDING,
            h.coordinator.startLocalApiOnDispatcher(8080, select("k"), lanEnabled = false),
        )
        assertTrue(h.rebindCalls.isEmpty())
        assertFalse(h.coordinator.isUserExposed)

        // 2. Quarantined Hexagon rejects start AND blocks silent loopback bind.
        h.backendProbed = true
        h.quarantine.quarantine(
            RuntimeBackendQuarantine.Backend.HEXAGON,
            RuntimeBackendQuarantine.ReasonCodes.DSP_FATAL_TIMEOUT_0XC,
        )
        assertEquals(
            LlamaLocalApiCoordinator.LOCAL_API_ERR_BACKEND_QUARANTINED,
            h.coordinator.startLocalApiOnDispatcher(8080, select("k"), lanEnabled = false),
        )
        assertEquals(0, h.coordinator.ensureSilentLoopbackListenerLocked())
        assertTrue(h.rebindCalls.isEmpty())

        // 3. Clearing quarantine recovers start cleanly.
        h.quarantine.clear(RuntimeBackendQuarantine.Backend.HEXAGON)
        assertEquals(8080, h.coordinator.startLocalApiOnDispatcher(8080, select("k"), lanEnabled = true))
        assertTrue(h.coordinator.isUserExposed)

        // 4. Mid-session quarantine during LAN toggle tears down exposed listener cleanly.
        h.quarantine.quarantine(
            RuntimeBackendQuarantine.Backend.HEXAGON,
            RuntimeBackendQuarantine.ReasonCodes.DMABUF_OOM,
        )
        val rebindCountBefore = h.rebindCalls.size
        assertEquals(
            LlamaLocalApiCoordinator.LOCAL_API_ERR_BACKEND_QUARANTINED,
            h.coordinator.restartLocalApiForLanChangeOnDispatcher(lanEnabled = false),
        )
        assertFalse(h.coordinator.isUserExposed)
        assertEquals(0, h.coordinator.localApiPortFlow.value)
        assertEquals(rebindCountBefore, h.rebindCalls.size)
        assertTrue(h.stopNativeCalls >= 1)
    }

    @Test
    fun hyperOsMemoryWindowAndPeerEvictionArbitrateLocalApiExposure() {
        val gib = 1024L * 1024L * 1024L
        val h = Harness()
        h.runtimeCapabilities = readyRuntime(ramBytes = 16_000_000_000L, hyperOs = true)

        // Below HyperOS 1 GiB headroom floor -> rejected deterministically without binding.
        h.memorySignal = EngineCapabilityArbitrator.LiveMemorySignal(
            availableRamBytes = 800L * 1024L * 1024L,
            lowMemory = false,
        )
        assertEquals(
            LlamaLocalApiCoordinator.LOCAL_API_ERR_MEMORY_CONSTRAINED,
            h.coordinator.startLocalApiOnDispatcher(8080, select("k"), lanEnabled = true),
        )
        assertTrue(h.rebindCalls.isEmpty())

        // Busy TTS peer -> rejected without eviction or native bind.
        h.memorySignal = EngineCapabilityArbitrator.LiveMemorySignal(availableRamBytes = 4L * gib, lowMemory = false)
        h.activeStacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(ttsLoaded = true, ttsBusy = true)
        assertEquals(
            LlamaLocalApiCoordinator.LOCAL_API_ERR_PEER_STACK_BUSY,
            h.coordinator.startLocalApiOnDispatcher(8080, select("k"), lanEnabled = true),
        )
        assertTrue(h.evictedPeerCalls.isEmpty())
        assertTrue(h.rebindCalls.isEmpty())

        // Idle TTS peer on HyperOS -> evicted cleanly before LAN bind, admitted as ADMIT_DEGRADED.
        h.activeStacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(ttsLoaded = true, ttsBusy = false)
        h.evictIdlePeersHandler = { targets ->
            if (EngineCapabilityArbitrator.PeerStack.TTS in targets) {
                h.activeStacks = EngineCapabilityArbitrator.ActiveStacksSnapshot()
                true
            } else {
                false
            }
        }
        assertEquals(8080, h.coordinator.startLocalApiOnDispatcher(8080, select("k"), lanEnabled = true))
        assertEquals(listOf(setOf(EngineCapabilityArbitrator.PeerStack.TTS)), h.evictedPeerCalls)
        assertEquals(
            EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED,
            h.coordinator.lastArbitrationDecision?.status,
        )
        assertTrue(
            EngineCapabilityArbitrator.ArbitrationReason.LAN_EXPOSURE_CONSTRAINED in
                h.coordinator.lastArbitrationDecision?.reasons.orEmpty(),
        )
    }

    @Test
    fun lowRamHexagonMoeAndVulkanQuarantineEnforceBackendSpecificGates() {
        val h = Harness()
        h.runtimeCapabilities = readyRuntime(ramBytes = 6_000_000_000L)
        assertEquals(
            LlamaLocalApiCoordinator.LOCAL_API_ERR_MEMORY_CONSTRAINED,
            h.coordinator.startLocalApiOnDispatcher(8080, select("k"), lanEnabled = false),
        )
        assertTrue(h.rebindCalls.isEmpty())

        // Dense embedded server on Vulkan respects Vulkan quarantine independently of Hexagon.
        val vk = Harness().apply {
            loadedModelIsMoe = false
            isLoadedHexagonNpu = false
            isDenseUsingEmbeddedServer = true
            runtimeCapabilities = readyRuntime(activeBackend = RuntimeBackend.GPU_VULKAN)
        }
        vk.quarantine.quarantine(
            RuntimeBackendQuarantine.Backend.VULKAN,
            RuntimeBackendQuarantine.ReasonCodes.VULKAN_DEVICE_LOST,
        )
        assertEquals(
            LlamaLocalApiCoordinator.LOCAL_API_ERR_BACKEND_QUARANTINED,
            vk.coordinator.startLocalApiOnDispatcher(8080, select("k"), lanEnabled = false),
        )
        vk.quarantine.clearAll()
        assertEquals(8080, vk.coordinator.startLocalApiOnDispatcher(8080, select("k"), lanEnabled = false))
    }
}
