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
}
