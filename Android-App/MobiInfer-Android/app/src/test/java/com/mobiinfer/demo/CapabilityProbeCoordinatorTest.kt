package com.mobiinfer.demo

import android.content.Context
import android.content.ContextWrapper
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class CapabilityProbeCoordinatorTest {
    private val context: Context = ContextWrapper(null)
    private val tier0 = DeviceCapabilityProfile(
        cacheFingerprint = "fingerprint-for-test",
        sdkInt = 35,
        abi = "arm64-v8a",
        socModel = "SM8750",
        ramBytes = 16_000_000_000L,
        shippedSkels = listOf(79),
    )

    @Test
    fun timeoutIsPendingAndDoesNotBecomeAWholeDeviceNegativeCache() = runBlocking {
        val coordinator = CapabilityProbeCoordinator(timeoutMs = 250L) { _, backend, raw ->
            if (backend == ProbeBackend.HEXAGON.name) {
                delay(3_500L)
            }
            readyResponse(raw, backend)
        }

        val profile = coordinator.ensure(context, staticProfile = tier0)

        assertEquals(CapabilityStatus.PENDING, profile.backends[ProbeBackend.HEXAGON]?.status)
        assertEquals(CapabilityStatus.READY, profile.backends[ProbeBackend.VULKAN]?.status)
        assertEquals(CapabilityStatus.READY, profile.status)

        assertFalse("timed-out HTP must stay disabled", CapabilityProbePolicy.allowHtp(profile))

        var retryCalls = 0
        val retrying = CapabilityProbeCoordinator { _, backend, raw ->
            retryCalls++
            if (retryCalls == 1) {
                tier0From(raw).withBackends(
                    mapOf(ProbeBackend.HEXAGON to BackendCapability(CapabilityStatus.PENDING)),
                ).toJson()
            } else {
                readyResponse(raw, backend)
            }
        }
        retrying.ensure(context, staticProfile = tier0)
        retrying.ensure(context, staticProfile = tier0)
        assertEquals(3, retryCalls)
    }

    @Test
    fun binderDeathIsRecordedPerBackendAndTheNextStepStillRuns() = runBlocking {
        val calls = mutableListOf<String>()
        val coordinator = CapabilityProbeCoordinator { _, backend, raw ->
            calls += backend
            if (backend == ProbeBackend.HEXAGON.name) null else readyResponse(raw, backend)
        }

        val profile = coordinator.ensure(context, staticProfile = tier0)

        assertEquals(listOf("HEXAGON", "VULKAN"), calls)
        assertEquals(CapabilityStatus.FAILED, profile.backends[ProbeBackend.HEXAGON]?.status)
        assertEquals(CapabilityStatus.READY, profile.backends[ProbeBackend.VULKAN]?.status)
    }

    @Test
    fun backendFailureDoesNotHideAHealthySibling() = runBlocking {
        val coordinator = CapabilityProbeCoordinator { _, backend, raw ->
            if (backend == ProbeBackend.HEXAGON.name) {
                tier0From(raw).withBackends(
                    mapOf(ProbeBackend.HEXAGON to BackendCapability(
                        status = CapabilityStatus.FAILED,
                        reasonCode = "session_handshake_failed",
                    )),
                ).toJson()
            } else {
                readyResponse(raw, backend)
            }
        }

        val profile = coordinator.ensure(context, staticProfile = tier0)

        assertEquals(CapabilityStatus.FAILED, profile.backends[ProbeBackend.HEXAGON]?.status)
        assertEquals(CapabilityStatus.READY, profile.backends[ProbeBackend.VULKAN]?.status)
        assertEquals(CapabilityStatus.READY, profile.status)
    }

    @Test
    fun forceRemeasureBypassesTheInMemoryProfile() = runBlocking {
        var calls = 0
        val coordinator = CapabilityProbeCoordinator { _, backend, raw ->
            calls++
            readyResponse(raw, backend)
        }

        coordinator.ensure(context, staticProfile = tier0)
        assertEquals(2, calls)
        coordinator.ensure(context, staticProfile = tier0)
        assertEquals(2, calls)
        coordinator.ensure(context, force = true, staticProfile = tier0)
        assertEquals(4, calls)
        assertEquals(CapabilityStatus.READY, coordinator.ensure(context, staticProfile = tier0).status)
    }

    @Test
    fun failedOrPendingHtpLeavesReadyVulkanAvailable() {
        val failed = tier0.withBackends(
            mapOf(
                ProbeBackend.HEXAGON to BackendCapability(CapabilityStatus.FAILED),
                ProbeBackend.VULKAN to ready(ProbeBackend.VULKAN),
            ),
        )
        val pending = tier0.withBackends(
            mapOf(
                ProbeBackend.HEXAGON to BackendCapability(CapabilityStatus.PENDING),
                ProbeBackend.VULKAN to ready(ProbeBackend.VULKAN),
            ),
        )
        assertEquals(false, CapabilityProbePolicy.allowHtp(failed))
        assertFalse(CapabilityProbePolicy.allowHtp(pending))
        assertEquals(false, CapabilityProbePolicy.disableVulkan(failed))
    }

    @Test
    fun probeProcessEarlyExitPrecedesMainProcessInitialization() {
        assertTrue(MiniCPMApplication.isProbeProcessName("com.mobiinfer.demo:probe_htp"))
        assertTrue(MiniCPMApplication.isProbeProcessName("com.mobiinfer.demo:probe_vk"))
        assertFalse(MiniCPMApplication.isProbeProcessName("com.mobiinfer.demo"))
        assertFalse(MiniCPMApplication.isProbeProcessName("com.mobiinfer.demo:other"))
        assertFalse(MiniCPMApplication.isProbeProcessName(""))
        assertFalse(MiniCPMApplication.isProbeProcessName(null))

        val candidates = listOf(
            File("src/main/java/com/mobiinfer/demo/MiniCPMApplication.kt"),
            File("app/src/main/java/com/mobiinfer/demo/MiniCPMApplication.kt"),
        )
        val appSource = candidates.firstOrNull { it.isFile }?.readText()
            ?: error("Could not locate MiniCPMApplication.kt")

        // Include the nested #734 import-recovery block and all subsequent initialization.
        val onCreateBody = appSource.substringAfter("override fun onCreate() {")
            .substringBefore("\n    }")

        val earlyExitMatch = Regex(
            """^\s*super\.onCreate\(\)\s*probeProcess\s*=\s*isProbeProcess\(\)\s*if\s*\(probeProcess\)\s*return\b""",
            setOf(RegexOption.DOT_MATCHES_ALL),
        ).find(onCreateBody)
        assertTrue(
            "MiniCPMApplication.onCreate() must exit for :probe_htp/:probe_vk immediately after super.onCreate()",
            earlyExitMatch != null,
        )
        val earlyExitEnd = earlyExitMatch!!.range.last
        for (mainInit in listOf(
            "LocaleManager.applyOnAppStart",
            "ModelPrefsStore.seedDeviceDefaults",
            "ScannedModelRegistry.loadCached",
            "LocalModelImport.cleanInterrupted",
            "ScannedModelRegistry.refresh",
            "DebugLogBridge.install",
            "CriticalLog.install",
            "CrashReportStore.captureStartupProbeMarker",
            "trackForegroundActivities",
            "HtpLifecycleDefenseManager.install",
        )) {
            val idx = onCreateBody.indexOf(mainInit)
            assertTrue("Expected $mainInit in MiniCPMApplication.onCreate()", idx > earlyExitEnd)
        }

        for (callback in listOf("onTrimMemory", "onLowMemory")) {
            val body = Regex(
                """override\s+fun\s+$callback\b.*?\{(.*?)\n\s*\}""",
                setOf(RegexOption.DOT_MATCHES_ALL),
            ).find(appSource)?.groupValues?.get(1)
                ?: error("Could not locate MiniCPMApplication.$callback()")
            val guardIdx = body.indexOf("if (probeProcess) return")
            val defenseIdx = body.indexOf("HtpLifecycleDefenseManager.$callback")
            assertTrue(
                "$callback must guard probe processes before HtpLifecycleDefenseManager",
                guardIdx in 0 until defenseIdx,
            )
        }
    }

    private fun ready(backend: ProbeBackend) = when (backend) {
        ProbeBackend.HEXAGON -> BackendCapability(
            status = CapabilityStatus.READY, smokeOps = listOf("ADD_F32_64x64"),
            rawArch = 79, selectedSkel = 79, nHvx = 4,
        )
        ProbeBackend.VULKAN -> BackendCapability(
            status = CapabilityStatus.READY, apiVersion = 0x00401000L,
            smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
        )
    }

    private fun readyResponse(raw: String, backend: String): String {
        val name = checkNotNull(ProbeBackend.fromWire(backend))
        return tier0From(raw).withBackends(mapOf(name to ready(name))).toJson()
    }

    private fun tier0From(raw: String): DeviceCapabilityProfile =
        DeviceCapabilityProfile.fromJson(raw) ?: error("test tier0 JSON was invalid")
}
