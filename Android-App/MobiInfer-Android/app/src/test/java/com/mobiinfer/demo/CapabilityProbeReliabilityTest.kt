package com.mobiinfer.demo

import android.content.ContextWrapper
import android.content.SharedPreferences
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

    @Test
    fun defaultProbeTimeoutIsEightSecondsAndOverrideable() {
        assertEquals(8_000L, CapabilityProbeCoordinator.DEFAULT_TIMEOUT_MS)
        assertEquals(8_000L, CapabilityProbeCoordinator().timeoutMs)
        assertEquals(250L, CapabilityProbeCoordinator(timeoutMs = 250L).timeoutMs)
    }

    @Test
    fun nonQualcommMissingFastRpcLibraryIsPermanentAndCached() = runBlocking {
        val pixelTier0 = tier0.copy(cacheFingerprint = "pixel-g4", socModel = "Tensor G4")
        val missingFastRpc = BackendCapability(
            status = CapabilityStatus.NOT_PRESENT,
            reasonCode = "fastrpc_library_missing",
            rawArch = 0,
        )
        val calls = mutableListOf<String>()
        val coordinator = CapabilityProbeCoordinator { _, name, raw ->
            calls += name
            val parsed = checkNotNull(DeviceCapabilityProfile.fromJson(raw))
            if (name == "HEXAGON") {
                parsed.withBackends(mapOf(ProbeBackend.HEXAGON to missingFastRpc)).toJson()
            } else {
                ready(raw, name)
            }
        }

        val profile = coordinator.ensure(context, staticProfile = pixelTier0)

        assertEquals(listOf("HEXAGON", "VULKAN"), calls)
        assertEquals(CapabilityStatus.NOT_PRESENT, profile.backends[ProbeBackend.HEXAGON]?.status)
        assertEquals("fastrpc_library_missing", profile.backends[ProbeBackend.HEXAGON]?.reasonCode)
        assertTrue(CapabilityProbePolicy.unsupportedHtp(profile))
        assertFalse(CapabilityProbePolicy.temporaryFallback(profile, RuntimeBackend.GPU_VULKAN))
        assertEquals(
            RuntimeBackend.GPU_VULKAN,
            CapabilityProbePolicy.orphanCleanupBackend(
                probed = true,
                temporaryFallback = CapabilityProbePolicy.temporaryFallback(profile, RuntimeBackend.GPU_VULKAN),
                active = RuntimeBackend.GPU_VULKAN,
            ),
        )
        val prefs = FakeSharedPreferences()
        assertTrue(
            ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                prefs,
                backendProbed = true,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                socModel = pixelTier0.socModel,
                temporaryFallback = CapabilityProbePolicy.temporaryFallback(profile, RuntimeBackend.GPU_VULKAN),
            ),
        )
        ModelPrefsStore.applyDefaultModelIfNeeded(
            prefs,
            RuntimeBackend.GPU_VULKAN,
            temporaryFallback = CapabilityProbePolicy.temporaryFallback(profile, RuntimeBackend.GPU_VULKAN),
        ) { false }
        assertEquals(
            ModelInfo.defaultModelFor(RuntimeBackend.GPU_VULKAN).id,
            prefs.getString(ModelPrefsStore.KEY_SELECTED_MODEL, null),
        )
        assertTrue(CapabilityProbeCoordinator.isCompleteCache(profile))
        assertTrue(File(context.noBackupFilesDir, "capability/tier1.json").isFile)

        // Second process launch reuses tier1.json without spawning :probe_htp or :probe_vk.
        val cached = CapabilityProbeCoordinator { _, _, _ -> error("unexpected cold probe") }
            .ensure(context, staticProfile = pixelTier0)
        assertEquals(profile, cached)
        assertEquals(CapabilityProbePolicy.VULKAN, CapabilityProbePolicy.readyMask(cached))
    }

    @Test
    fun mediaTekPolicyDisabledHtpIsPermanentAndCachedIncludingPreApi31() = runBlocking {
        assertTrue(LlamaEngine.isMediaTekDevice(socModel = "MT6893", sdkInt = 30, socManufacturer = ""))
        assertTrue(LlamaEngine.isMediaTekDevice(socModel = "mt6991", sdkInt = 29, socManufacturer = ""))
        assertTrue(LlamaEngine.isMediaTekDevice(socModel = "Dimensity 9400", sdkInt = 35, socManufacturer = "MediaTek"))
        assertFalse(LlamaEngine.isMediaTekDevice(socModel = "SM8250", sdkInt = 30, socManufacturer = ""))
        assertFalse(LlamaEngine.isMediaTekDevice(socModel = "MTK", sdkInt = 30, socManufacturer = ""))

        val cases = listOf(
            Triple(tier0.copy(cacheFingerprint = "mtk-api30", sdkInt = 30, socModel = "MT6893"), false, "MT6893"),
            Triple(tier0.copy(cacheFingerprint = "mtk-mfr", sdkInt = 35, socModel = "Dimensity 9400"), true, "Dimensity 9400"),
        )
        for ((mtkTier0, policyFlag, soc) in cases) {
            File(context.noBackupFilesDir, "capability/tier1.json").delete()
            val calls = mutableListOf<String>()
            val coordinator = CapabilityProbeCoordinator { _, name, raw ->
                calls += name
                ready(raw, name)
            }

            val profile = coordinator.ensure(
                context,
                staticProfile = mtkTier0,
                allowed = CapabilityProbePolicy.VULKAN,
                hexagonUnsupportedByPolicy = policyFlag,
            )

            assertEquals(listOf("VULKAN"), calls)
            assertEquals(CapabilityStatus.NOT_PRESENT, profile.backends[ProbeBackend.HEXAGON]?.status)
            assertEquals("hexagon_policy_disabled", profile.backends[ProbeBackend.HEXAGON]?.reasonCode)
            assertTrue(CapabilityProbePolicy.unsupportedHtp(profile))
            assertFalse(CapabilityProbePolicy.temporaryFallback(profile, RuntimeBackend.GPU_VULKAN))
            assertTrue(CapabilityProbeCoordinator.isCompleteCache(profile))
            assertTrue(File(context.noBackupFilesDir, "capability/tier1.json").isFile)
            assertTrue(
                ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                    FakeSharedPreferences(),
                    backendProbed = true,
                    activeBackend = RuntimeBackend.GPU_VULKAN,
                    socModel = soc,
                    temporaryFallback = CapabilityProbePolicy.temporaryFallback(profile, RuntimeBackend.GPU_VULKAN),
                ),
            )

            // Subsequent launch on MediaTek hits tier1.json with zero probe process spawns.
            val cached = CapabilityProbeCoordinator { _, _, _ -> error("unexpected cold probe on MediaTek") }
                .ensure(
                    context,
                    staticProfile = mtkTier0,
                    allowed = CapabilityProbePolicy.VULKAN,
                    hexagonUnsupportedByPolicy = policyFlag,
                )
            assertEquals(profile, cached)
            assertEquals(CapabilityProbePolicy.VULKAN, CapabilityProbePolicy.readyMask(cached))
        }
    }

    @Test
    fun transientArchProbeFailedRemainsTemporaryAndUncached() = runBlocking {
        val transientFailure = BackendCapability(
            status = CapabilityStatus.FAILED,
            reasonCode = "arch_probe_failed",
            rawArch = 0,
        )
        var htpCalls = 0
        val coordinator = CapabilityProbeCoordinator { _, name, raw ->
            val parsed = checkNotNull(DeviceCapabilityProfile.fromJson(raw))
            if (name == "HEXAGON" && htpCalls++ == 0) {
                parsed.withBackends(mapOf(ProbeBackend.HEXAGON to transientFailure)).toJson()
            } else {
                ready(raw, name)
            }
        }

        val degraded = coordinator.ensure(context, staticProfile = tier0)

        assertEquals(CapabilityStatus.FAILED, degraded.backends[ProbeBackend.HEXAGON]?.status)
        assertEquals("arch_probe_failed", degraded.backends[ProbeBackend.HEXAGON]?.reasonCode)
        assertFalse(CapabilityProbePolicy.unsupportedHtp(degraded))
        assertTrue(CapabilityProbePolicy.temporaryFallback(degraded, RuntimeBackend.GPU_VULKAN))
        assertFalse(CapabilityProbeCoordinator.isCompleteCache(degraded))
        assertFalse(File(context.noBackupFilesDir, "capability/tier1.json").exists())
        assertFalse(
            ModelPrefsStore.shouldShowNonNpuDeviceNotice(
                FakeSharedPreferences(),
                backendProbed = true,
                activeBackend = RuntimeBackend.GPU_VULKAN,
                socModel = tier0.socModel,
                temporaryFallback = CapabilityProbePolicy.temporaryFallback(degraded, RuntimeBackend.GPU_VULKAN),
            ),
        )

        // Next launch retries HTP and recovers cleanly.
        val recovered = coordinator.ensure(context, staticProfile = tier0)
        assertEquals(2, htpCalls)
        assertEquals(CapabilityProbePolicy.ALL, CapabilityProbePolicy.readyMask(recovered))
        assertTrue(CapabilityProbeCoordinator.isCompleteCache(recovered))
        assertTrue(File(context.noBackupFilesDir, "capability/tier1.json").isFile)
    }

    @Test
    fun transientIsolatedHtpFailureAllowsCrashGuardedInProcessFallbackAndReconciles() {
        val binderDied = tier0.withBackends(
            mapOf(
                ProbeBackend.HEXAGON to BackendCapability(
                    status = CapabilityStatus.FAILED,
                    reasonCode = "hexagon_binder_died",
                ),
                ProbeBackend.VULKAN to vk,
            ),
        )
        assertTrue(
            CapabilityProbePolicy.shouldAttemptInProcessHtpFallback(
                profile = binderDied,
                initAllowHtp = true,
                mediaTek = false,
            ),
        )
        assertFalse(
            CapabilityProbePolicy.shouldAttemptInProcessHtpFallback(
                profile = binderDied,
                initAllowHtp = false,
                mediaTek = false,
            ),
        )
        assertFalse(
            CapabilityProbePolicy.shouldAttemptInProcessHtpFallback(
                profile = binderDied,
                initAllowHtp = true,
                mediaTek = true,
            ),
        )

        val unsupportedLowArch = tier0.withBackends(
            mapOf(
                ProbeBackend.HEXAGON to BackendCapability(
                    status = CapabilityStatus.UNSUPPORTED,
                    reasonCode = "raw_arch_below_supported_floor",
                    rawArch = 68,
                ),
                ProbeBackend.VULKAN to vk,
            ),
        )
        assertFalse(
            CapabilityProbePolicy.shouldAttemptInProcessHtpFallback(
                profile = unsupportedLowArch,
                initAllowHtp = true,
                mediaTek = false,
            ),
        )

        val missingFastrpc = tier0.withBackends(
            mapOf(
                ProbeBackend.HEXAGON to BackendCapability(
                    status = CapabilityStatus.NOT_PRESENT,
                    reasonCode = "fastrpc_library_missing",
                    rawArch = 0,
                ),
                ProbeBackend.VULKAN to vk,
            ),
        )
        assertFalse(
            CapabilityProbePolicy.shouldAttemptInProcessHtpFallback(
                profile = missingFastrpc,
                initAllowHtp = true,
                mediaTek = false,
            ),
        )

        val reconciled = checkNotNull(
            CapabilityProbePolicy.reconcileInProcessHtpProfile(
                profile = binderDied,
                probedBackend = RuntimeBackend.NPU_HEXAGON,
                probedDesc = "Qualcomm Hexagon NPU (HTP0, v81)",
                fallbackTier0 = { tier0 },
            ),
        )
        assertTrue(CapabilityProbePolicy.ready(reconciled, ProbeBackend.HEXAGON))
        assertEquals(81, reconciled.backends[ProbeBackend.HEXAGON]?.selectedSkel)
        val runtime = RuntimeCapabilities(
            profile = reconciled,
            enabledMask = CapabilityProbePolicy.ALL,
            activeBackend = RuntimeBackend.NPU_HEXAGON,
            temporaryFallback = false,
            retryHtpOnRestart = false,
            imageSkels = setOf(75, 79, 81),
            hyperOsDmaBufCapped = false,
        )
        assertTrue(runtime.admitted(ProbeBackend.HEXAGON))
        assertEquals(VmemTier.HIGH, runtime.imagePolicy(lowMemory = false)?.vmemTier)
    }

    private class FakeSharedPreferences : SharedPreferences {
        private val data = LinkedHashMap<String, Any?>()

        override fun getAll(): MutableMap<String, *> = LinkedHashMap(data)
        override fun getString(key: String?, defValue: String?): String? =
            if (key != null && data.containsKey(key)) data[key] as? String else defValue
        @Suppress("UNCHECKED_CAST")
        override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
            if (key != null && data.containsKey(key)) data[key] as? MutableSet<String> else defValues
        override fun getInt(key: String?, defValue: Int): Int =
            if (key != null && data.containsKey(key)) (data[key] as? Int) ?: defValue else defValue
        override fun getLong(key: String?, defValue: Long): Long =
            if (key != null && data.containsKey(key)) (data[key] as? Long) ?: defValue else defValue
        override fun getFloat(key: String?, defValue: Float): Float =
            if (key != null && data.containsKey(key)) (data[key] as? Float) ?: defValue else defValue
        override fun getBoolean(key: String?, defValue: Boolean): Boolean =
            if (key != null && data.containsKey(key)) (data[key] as? Boolean) ?: defValue else defValue
        override fun contains(key: String?): Boolean = key != null && data.containsKey(key)
        override fun edit(): SharedPreferences.Editor = EditorImpl()
        override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}
        override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) {}

        private inner class EditorImpl : SharedPreferences.Editor {
            private val updates = LinkedHashMap<String, Any?>()
            private val removals = LinkedHashSet<String>()
            private var clearAll = false

            override fun putString(key: String?, value: String?): SharedPreferences.Editor = apply {
                if (key != null) {
                    if (value == null) removals += key else updates[key] = value
                }
            }
            override fun putStringSet(key: String?, values: MutableSet<String>?): SharedPreferences.Editor = apply {
                if (key != null) {
                    if (values == null) removals += key else updates[key] = LinkedHashSet(values)
                }
            }
            override fun putInt(key: String?, value: Int): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putLong(key: String?, value: Long): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putFloat(key: String?, value: Float): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor = apply {
                if (key != null) updates[key] = value
            }
            override fun remove(key: String?): SharedPreferences.Editor = apply {
                if (key != null) removals += key
            }
            override fun clear(): SharedPreferences.Editor = apply { clearAll = true }
            override fun commit(): Boolean {
                apply()
                return true
            }
            override fun apply() {
                if (clearAll) data.clear()
                removals.forEach { data.remove(it) }
                data.putAll(updates)
            }
        }
    }
}
