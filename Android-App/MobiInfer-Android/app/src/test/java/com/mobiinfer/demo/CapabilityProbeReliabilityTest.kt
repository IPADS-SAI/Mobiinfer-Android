package com.mobiinfer.demo

import android.content.ContextWrapper
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class CapabilityProbeReliabilityTest {
    @get:Rule val folder = TemporaryFolder()
    private val context = object : ContextWrapper(null) {
        override fun getNoBackupFilesDir(): File = folder.root
    }
    private val tier0 = DeviceCapabilityProfile(
        cacheFingerprint = "build-a", sdkInt = 35, abi = "arm64-v8a", socModel = "SM8750",
        ramBytes = 16_000_000_000L, shippedSkels = listOf(75, 79, 81),
    )
    private val hex = BackendCapability(
        status = CapabilityStatus.READY, smokeOps = listOf("ADD_F32_64x64"), rawArch = 79,
        selectedSkel = 79, nHvx = 4, nHmx = 1, vtcmBytes = 8_388_608L,
    )
    private val vk = BackendCapability(
        status = CapabilityStatus.READY,
        smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
        apiVersion = 0x00401000L, vendorId = 0x5143, deviceId = 1,
    )
    private fun ready(raw: String, name: String): String {
        val backend = checkNotNull(ProbeBackend.fromWire(name))
        return checkNotNull(DeviceCapabilityProfile.fromJson(raw))
            .withBackends(mapOf(backend to if (backend == ProbeBackend.HEXAGON) hex else vk)).toJson()
    }

    @Test
    fun pendingUnknownAndAbsentResultsKeepEachBackendClosed() {
        for (status in CapabilityStatus.entries.filter { it != CapabilityStatus.READY }) {
            val htpPending = tier0.withBackends(mapOf(
                ProbeBackend.HEXAGON to hex.copy(status = status), ProbeBackend.VULKAN to vk,
            ))
            assertFalse(status.name, CapabilityProbePolicy.allowHtp(htpPending))
            assertFalse(CapabilityProbePolicy.disableVulkan(htpPending))
            val vkPending = tier0.withBackends(mapOf(
                ProbeBackend.HEXAGON to hex, ProbeBackend.VULKAN to vk.copy(status = status),
            ))
            assertTrue(CapabilityProbePolicy.allowHtp(vkPending))
            assertTrue(status.name, CapabilityProbePolicy.disableVulkan(vkPending))
        }
    }

    @Test
    fun nullProfileFallsBackToCpu() {
        assertFalse(CapabilityProbePolicy.allowHtp(null))
        assertTrue(CapabilityProbePolicy.disableVulkan(null))
    }

    @Test
    fun invalidReadyDoesNotGrantPermission() {
        for (bad in listOf(
            hex.copy(smokeOps = listOf("OTHER")), hex.copy(rawArch = 68),
            hex.copy(selectedSkel = 81), hex.copy(selectedSkel = 73), hex.copy(failedOps = hex.smokeOps),
        )) {
            assertFalse(CapabilityProbePolicy.allowHtp(tier0.withBackends(mapOf(ProbeBackend.HEXAGON to bad))))
        }
        val incomplete = vk.copy(smokeOps = listOf("RMS_NORM_F32_64"), failedOps = listOf("MUL_MAT_VEC_Q4_K_256"))
        assertTrue(CapabilityProbePolicy.disableVulkan(tier0.withBackends(mapOf(ProbeBackend.VULKAN to incomplete))))
    }

    @Test
    fun lostBinderIsRetriedOnTheSameBuild() = retryAfter { null }

    @Test
    fun malformedResponseIsRetriedOnTheSameBuild() = retryAfter { "broken" }

    @Test
    fun thrownProbeDoesNotSkipHealthySibling() = retryAfter { error("service unavailable") }

    @Test
    fun wrongFingerprintCannotBecomeANegativeCache() = retryAfter {
        ready(it, "HEXAGON").replace("build-a", "old-build")
    }

    @Test
    fun wrongSchemaCannotBecomeANegativeCache() = retryAfter {
        checkNotNull(DeviceCapabilityProfile.fromJson(ready(it, "HEXAGON"))).copy(schemaVersion = 999).toJson()
    }

    private fun retryAfter(first: (String) -> String?) = runBlocking {
        var htpCalls = 0
        val coordinator = CapabilityProbeCoordinator { _, name, raw ->
            if (name == "HEXAGON" && htpCalls++ == 0) first(raw) else ready(raw, name)
        }
        val degraded = coordinator.ensure(context, staticProfile = tier0)
        assertFalse(CapabilityProbePolicy.allowHtp(degraded))
        assertFalse(CapabilityProbePolicy.disableVulkan(degraded))
        val healthy = coordinator.ensure(context, staticProfile = tier0)
        assertEquals(2, htpCalls)
        assertTrue(CapabilityProbePolicy.allowHtp(healthy))
        assertFalse(CapabilityProbePolicy.allowHtp(healthy, fallback = false))
        assertFalse(CapabilityProbePolicy.disableVulkan(healthy))
        var freshCalls = 0
        val fresh = CapabilityProbeCoordinator { _, name, raw ->
            freshCalls++
            ready(raw, name)
        }
        assertEquals(healthy, fresh.ensure(context, staticProfile = tier0))
        assertEquals(0, freshCalls)
        fresh.ensure(context, staticProfile = tier0.copy(cacheFingerprint = "build-b"))
        assertEquals(2, freshCalls)
    }

    @Test
    fun cachedSuccessNeverOverridesTheExplicitRuntimePolicy() = runBlocking {
        val calls = mutableListOf<String>()
        val coordinator = CapabilityProbeCoordinator { _, name, raw ->
            calls += name
            ready(raw, name)
        }
        val cpuOnly = coordinator.ensure(context, staticProfile = tier0, allowed = 0)
        assertEquals(0, CapabilityProbePolicy.readyMask(cpuOnly))
        assertTrue(calls.isEmpty())
        val all = coordinator.ensure(context, staticProfile = tier0)
        assertEquals(CapabilityProbePolicy.ALL, CapabilityProbePolicy.readyMask(all))
        assertEquals(listOf("HEXAGON", "VULKAN"), calls)
        val noHtp = coordinator.ensure(context, staticProfile = tier0, allowed = CapabilityProbePolicy.VULKAN)
        assertEquals(CapabilityProbePolicy.VULKAN, CapabilityProbePolicy.readyMask(noHtp))
        val cpuAgain = coordinator.ensure(context, staticProfile = tier0, allowed = 0)
        assertEquals(0, CapabilityProbePolicy.readyMask(cpuAgain))
        assertEquals(2, calls.size)
        val fromDisk = CapabilityProbeCoordinator { _, _, _ -> error("unexpected fresh call") }
            .ensure(context, staticProfile = tier0, allowed = CapabilityProbePolicy.HTP)
        assertEquals(CapabilityProbePolicy.HTP, CapabilityProbePolicy.readyMask(fromDisk))
    }

    @Test
    fun twoFailedBackendsStayOnCpuAndAreRetriedAfterRestart() = runBlocking {
        val failed = CapabilityProbeCoordinator { _, _, _ -> null }.ensure(context, staticProfile = tier0)
        assertEquals(0, CapabilityProbePolicy.readyMask(failed))
        assertFalse(File(context.noBackupFilesDir, "capability/tier1.json").exists())
        var retries = 0
        val next = CapabilityProbeCoordinator { _, name, raw ->
            retries++
            ready(raw, name)
        }.ensure(context, staticProfile = tier0)
        assertEquals(2, retries)
        assertEquals(CapabilityProbePolicy.ALL, CapabilityProbePolicy.readyMask(next))
    }

    @Test
    fun failedForcedMeasurementInvalidatesOlderSuccess() = runBlocking {
        var broken = false
        val coordinator = CapabilityProbeCoordinator { _, name, raw ->
            if (broken && name == "VULKAN") null else ready(raw, name)
        }
        coordinator.ensure(context, staticProfile = tier0)
        broken = true
        val forced = coordinator.ensure(context, force = true, staticProfile = tier0)
        assertTrue(CapabilityProbePolicy.allowHtp(forced))
        assertTrue(CapabilityProbePolicy.disableVulkan(forced))
        val next = CapabilityProbeCoordinator { _, name, raw ->
            if (name == "VULKAN") null else ready(raw, name)
        }.ensure(context, staticProfile = tier0)
        assertTrue(CapabilityProbePolicy.disableVulkan(next))
    }

    @Test
    fun timeoutOnlyRetriesTheAffectedBackend() = runBlocking {
        var htpCalls = 0
        var vkCalls = 0
        val coordinator = CapabilityProbeCoordinator(timeoutMs = 250L) { _, name, raw ->
            if (name == "HEXAGON") htpCalls++ else if (vkCalls++ == 0) delay(3_000L)
            ready(raw, name)
        }
        val first = coordinator.ensure(context, staticProfile = tier0)
        assertEquals(CapabilityStatus.PENDING, first.backends[ProbeBackend.VULKAN]?.status)
        assertEquals(CapabilityProbePolicy.HTP, CapabilityProbePolicy.readyMask(first))
        val second = coordinator.ensure(context, staticProfile = tier0)
        assertEquals(CapabilityProbePolicy.ALL, CapabilityProbePolicy.readyMask(second))
        assertEquals(1, htpCalls)
        assertEquals(2, vkCalls)
    }

    @Test
    fun concurrentCallersShareOneColdMeasurement() = runBlocking {
        val calls = mutableListOf<String>()
        val coordinator = CapabilityProbeCoordinator { _, name, raw ->
            calls += name
            delay(5L)
            ready(raw, name)
        }
        val a = async { coordinator.ensure(context, staticProfile = tier0) }
        val b = async { coordinator.ensure(context, staticProfile = tier0) }
        assertEquals(a.await(), b.await())
        assertEquals(listOf("HEXAGON", "VULKAN"), calls)
    }

    @Test
    fun wrongDeviceOrInvalidSmokeEvidenceCannotBeReused() = runBlocking {
        val cache = File(context.noBackupFilesDir, "capability/tier1.json")
        cache.parentFile!!.mkdirs()
        val good = tier0.withBackends(mapOf(ProbeBackend.HEXAGON to hex, ProbeBackend.VULKAN to vk))
        for (bad in listOf(
            good.copy(socModel = "other"),
            good.copy(shippedSkels = emptyList()),
            good.copy(schemaVersion = 0),
            good.copy(status = CapabilityStatus.FAILED),
            good.copy(source = "STATIC"),
            good.withBackends(good.backends + (ProbeBackend.HEXAGON to hex.copy(smokeOps = listOf("wrong")))),
            good.withBackends(good.backends + (ProbeBackend.VULKAN to vk.copy(failedOps = listOf("RMS_NORM_F32_64")))),
        )) {
            cache.writeText(bad.toJson())
            var calls = 0
            val current = CapabilityProbeCoordinator { _, name, raw ->
                calls++
                ready(raw, name)
            }.ensure(context, staticProfile = tier0)
            assertEquals(2, calls)
            assertEquals(CapabilityProbePolicy.ALL, CapabilityProbePolicy.readyMask(current))
        }
    }

    @Test
    fun cancellingAnInFlightProbeDoesNotCacheOrStartTheSibling() = runBlocking {
        val started = CompletableDeferred<Unit>()
        val calls = mutableListOf<String>()
        val coordinator = CapabilityProbeCoordinator { _, name, raw ->
            calls += name
            if (calls.size == 1) {
                started.complete(Unit)
                awaitCancellation()
            }
            ready(raw, name)
        }
        val job = launch { coordinator.ensure(context, staticProfile = tier0) }
        started.await()
        job.cancelAndJoin()
        assertEquals(listOf("HEXAGON"), calls)
        assertFalse(File(context.noBackupFilesDir, "capability/tier1.json").exists())
        val retried = coordinator.ensure(context, staticProfile = tier0)
        assertEquals(CapabilityProbePolicy.ALL, CapabilityProbePolicy.readyMask(retried))
        assertEquals(listOf("HEXAGON", "HEXAGON", "VULKAN"), calls)
    }

    @Test(expected = CancellationException::class)
    fun callerCancellationPropagates() {
        runBlocking {
            CapabilityProbeCoordinator { _, _, _ -> throw CancellationException("stopped") }
                .ensure(context, staticProfile = tier0)
        }
    }
}
