package com.mobiinfer.demo

import android.content.Context
import android.content.ContextWrapper
import com.mobiinfer.demo.capability.CapabilityBackend
import com.mobiinfer.demo.capability.CompatibilityReasonCode
import com.mobiinfer.demo.capability.CompatibilityStatus
import com.mobiinfer.demo.capability.CompatibilityVerdict
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class CapabilityCardBinderTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private val readyHex = BackendCapability(
        status = CapabilityStatus.READY,
        rawArch = 79,
        selectedSkel = 79,
        nHvx = 6,
        nHmx = 1,
        smokeOps = listOf("ADD_F32_64x64"),
    )

    private val readyVk = BackendCapability(
        status = CapabilityStatus.READY,
        apiVersion = 0x00403000L,
        smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
    )

    private fun profile(
        ramGb: Long = 16L,
        hex: BackendCapability = readyHex,
        vk: BackendCapability = readyVk,
        shippedSkels: List<Int> = listOf(73, 75, 79, 81, 85),
        sdkInt: Int = 35,
        abi: String = "arm64-v8a",
        socModel: String = "SM8750",
        durationMs: Long = 412L,
    ): DeviceCapabilityProfile = DeviceCapabilityProfile(
        cacheFingerprint = "fingerprint-sha256-never-shown",
        sdkInt = sdkInt,
        abi = abi,
        socModel = socModel,
        ramBytes = ramGb * 1_000_000_000L,
        shippedSkels = shippedSkels,
        probeDurationMs = durationMs,
    ).withBackends(
        mapOf(
            ProbeBackend.HEXAGON to hex,
            ProbeBackend.VULKAN to vk,
        )
    )

    private fun runtime(
        devProfile: DeviceCapabilityProfile = profile(),
        activeBackend: RuntimeBackend = RuntimeBackend.NPU_HEXAGON,
        enabledMask: Int = CapabilityProbePolicy.readyMask(devProfile),
        imageSkels: Set<Int> = setOf(79),
        hyperOsDmaBufCapped: Boolean = false,
        temporaryFallback: Boolean = false,
        retryHtpOnRestart: Boolean = false,
    ): RuntimeCapabilities = RuntimeCapabilities(
        profile = devProfile,
        enabledMask = enabledMask,
        activeBackend = activeBackend,
        temporaryFallback = temporaryFallback,
        retryHtpOnRestart = retryHtpOnRestart,
        imageSkels = imageSkels,
        hyperOsDmaBufCapped = hyperOsDmaBufCapped,
    )

    @Test
    fun healthySnapdragonProfileRendersRamVmemHexagonVulkanWithoutHyperOsOrQuarantine() {
        val quarantine = RuntimeBackendQuarantine()
        val ui = CapabilityCardBinder.buildCardModel(
            probed = true,
            runtime = runtime(hyperOsDmaBufCapped = false),
            quarantine = quarantine,
        )

        assertEquals(CapabilityCardBinder.CardTone.READY, ui.overallTone)
        assertEquals(R.string.capability_badge_ready, ui.badgeRes)
        assertEquals(RamTier.RAM_16G, ui.ramTier)
        assertEquals(VmemTier.STANDARD, ui.vmemTier)
        assertEquals(CapabilityCardBinder.BackendDisplayStatus.READY, ui.hexagon.status)
        assertEquals(79, ui.hexagon.selectedSkel)
        assertEquals("v79", CapabilityCardBinder.formatHexagonArchTag(ui.hexagon))
        assertEquals(listOf("ADD_F32_64x64"), ui.hexagon.smokeOps)
        assertEquals(CapabilityCardBinder.BackendDisplayStatus.READY, ui.vulkan.status)
        assertEquals(listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"), ui.vulkan.smokeOps)
        assertFalse(ui.hyperOsDmaBufCapped)
        assertFalse(ui.hasSessionQuarantine)
        assertTrue(ui.reprobeButtonEnabled)
        assertFalse(ui.reprobeButtonBusy)
    }

    @Test
    fun hyperOsCapShowsNoticeAndConstrainsVmemTierOnlyWhenFlagIsTrue() {
        val cappedRuntime = runtime(hyperOsDmaBufCapped = true)
        val cappedUi = CapabilityCardBinder.buildCardModel(
            probed = true,
            runtime = cappedRuntime,
            quarantine = RuntimeBackendQuarantine(),
        )
        assertTrue(cappedUi.hyperOsDmaBufCapped)
        assertEquals(VmemTier.CONSTRAINED, cappedUi.vmemTier)

        val uncappedUi = CapabilityCardBinder.buildCardModel(
            probed = true,
            runtime = cappedRuntime.copy(hyperOsDmaBufCapped = false),
            quarantine = RuntimeBackendQuarantine(),
        )
        assertFalse(uncappedUi.hyperOsDmaBufCapped)
        assertEquals(VmemTier.STANDARD, uncappedUi.vmemTier)
    }

    @Test
    fun preValidationRejectsUpwardClampedAndLegacyHexagonArchitecturesAndZeroRam() {
        val upwardClamped = profile(
            ramGb = 16L,
            hex = readyHex.copy(rawArch = 69, selectedSkel = 73, status = CapabilityStatus.READY),
        )
        val clampedUi = CapabilityCardBinder.buildCardModel(
            probed = true,
            runtime = runtime(devProfile = upwardClamped),
            quarantine = RuntimeBackendQuarantine(),
        )
        assertEquals(CapabilityCardBinder.BackendDisplayStatus.UNSUPPORTED, clampedUi.hexagon.status)
        assertEquals(0, clampedUi.hexagon.selectedSkel)
        assertEquals(69, clampedUi.hexagon.rawArch)
        assertEquals("v69", CapabilityCardBinder.formatHexagonArchTag(clampedUi.hexagon))
        assertEquals(VmemTier.NONE, clampedUi.vmemTier)

        val skelAboveRaw = profile(
            ramGb = 16L,
            hex = readyHex.copy(rawArch = 75, selectedSkel = 79, status = CapabilityStatus.READY),
        )
        val skelAboveUi = CapabilityCardBinder.buildCardModel(
            probed = true,
            runtime = runtime(devProfile = skelAboveRaw),
            quarantine = RuntimeBackendQuarantine(),
        )
        assertEquals(CapabilityCardBinder.BackendDisplayStatus.FAILED, skelAboveUi.hexagon.status)
        assertEquals(0, skelAboveUi.hexagon.selectedSkel)
        assertEquals(VmemTier.NONE, skelAboveUi.vmemTier)

        val downwardCompat = profile(
            ramGb = 24L,
            hex = readyHex.copy(rawArch = 87, selectedSkel = 85, status = CapabilityStatus.READY),
            shippedSkels = listOf(73, 75, 79, 81, 85),
        )
        val downwardUi = CapabilityCardBinder.buildCardModel(
            probed = true,
            runtime = runtime(devProfile = downwardCompat),
            quarantine = RuntimeBackendQuarantine(),
        )
        assertTrue(downwardUi.hexagon.downwardCompatSkel)
        assertEquals("v87 -> v85", CapabilityCardBinder.formatHexagonArchTag(downwardUi.hexagon))
        assertEquals(RamTier.RAM_24G_PLUS, downwardUi.ramTier)
        assertEquals(VmemTier.HIGH, downwardUi.vmemTier)

        val zeroRamProfile = profile(ramGb = 0L).copy(ramBytes = -128L)
        val zeroRamUi = CapabilityCardBinder.buildCardModel(
            probed = true,
            runtime = runtime(devProfile = zeroRamProfile),
            quarantine = RuntimeBackendQuarantine(),
        )
        assertEquals(RamTier.UNKNOWN, zeroRamUi.ramTier)
        assertEquals(VmemTier.CONSTRAINED, zeroRamUi.vmemTier)
    }

    @Test
    fun sanitizationStripsPathsSerialsUrisAndSecretsFromCapabilityCardFields() {
        val maliciousHex = BackendCapability(
            status = CapabilityStatus.FAILED,
            reasonCode = "err /data/user/0/com.mobiinfer.demo/files/tier1.json serialno=ABC123456 192.0.2.42",
            smokeOps = listOf("ADD_F32_64x64", "/data/local/tmp/evil", "content://secret/path"),
            failedOps = listOf("BAD_OP_1", "Bearer sk-secret-token"),
        )
        val maliciousVk = BackendCapability(
            status = CapabilityStatus.READY,
            apiVersion = 1L,
            smokeOps = listOf("RMS_NORM_F32_64", "file:///sdcard/model.gguf"),
            failedOps = listOf("MUL_MAT_VEC_Q4_K_256"),
        )
        val quarantine = RuntimeBackendQuarantine()
        quarantine.quarantine(
            RuntimeBackendQuarantine.Backend.HEXAGON,
            "dsp_fatal_timeout_0xc /storage/emulated/0/Download/secret.gguf",
        )

        val ui = CapabilityCardBinder.buildCardModel(
            probed = true,
            runtime = runtime(devProfile = profile(hex = maliciousHex, vk = maliciousVk)),
            quarantine = quarantine,
        )

        assertFalse(ui.hexagon.reasonCode.contains("/data/"))
        assertFalse(ui.hexagon.reasonCode.contains("ABC123456"))
        assertFalse(ui.hexagon.reasonCode.contains("192.0.2.42"))
        assertEquals(listOf("ADD_F32_64x64"), ui.hexagon.smokeOps)
        assertEquals(listOf("BAD_OP_1"), ui.hexagon.failedOps)
        assertEquals(listOf("RMS_NORM_F32_64"), ui.vulkan.smokeOps)
        assertEquals(listOf("MUL_MAT_VEC_Q4_K_256"), ui.vulkan.failedOps)
        assertTrue(ui.hasSessionQuarantine)
        assertEquals(CapabilityCardBinder.CardTone.ERROR, ui.overallTone)
        assertEquals(R.string.capability_badge_quarantined, ui.badgeRes)
        assertFalse(ui.quarantinedBackends.single().reasonCode.contains("/storage/"))
        assertEquals(VmemTier.NONE, ui.vmemTier)
    }

    @Test
    fun preProbeStateUsesStaticTier0FallbackAndShowsProbingBadge() {
        val staticFallback = DeviceCapabilityProfile(
            cacheFingerprint = "tier0-fp",
            sdkInt = 35,
            abi = "arm64-v8a",
            socModel = "SM8750",
            ramBytes = 12_000_000_000L,
            shippedSkels = listOf(79),
        )
        val ui = CapabilityCardBinder.buildCardModel(
            probed = false,
            runtime = null,
            latestProfile = null,
            staticFallback = staticFallback,
            quarantine = RuntimeBackendQuarantine(),
        )
        assertEquals(CapabilityCardBinder.CardTone.PROBING, ui.overallTone)
        assertEquals(R.string.capability_badge_checking, ui.badgeRes)
        assertEquals(RamTier.RAM_12G, ui.ramTier)
        assertEquals(VmemTier.NONE, ui.vmemTier)
        assertEquals(CapabilityCardBinder.BackendDisplayStatus.PENDING, ui.hexagon.status)
        assertEquals(CapabilityCardBinder.BackendDisplayStatus.PENDING, ui.vulkan.status)
    }

    @Test
    fun manualReprobeClearsOnlyRevalidatedQuarantineAndRunsFreshCoordinator() = runBlocking {
        val noBackupDir = tempFolder.newFolder("no_backup")
        val capDir = File(noBackupDir, "capability").apply { mkdirs() }
        val tier1File = File(capDir, "tier1.json").apply { writeText("{\"stale\":true}") }
        val tier0File = File(capDir, "tier0.json").apply { writeText("{\"stale\":true}") }
        val pendingMarker = File(noBackupDir, "htp-probe.pending").apply { writeText("crash trace") }

        val quarantine = RuntimeBackendQuarantine()
        quarantine.quarantine(
            RuntimeBackendQuarantine.Backend.HEXAGON,
            RuntimeBackendQuarantine.ReasonCodes.DSP_FATAL_TIMEOUT_0XC,
        )
        quarantine.quarantine(
            RuntimeBackendQuarantine.Backend.IMAGE_HEXAGON,
            RuntimeBackendQuarantine.ReasonCodes.IMAGE_HTP_INIT_FAILED,
        )
        val quarantineAtStart = quarantine.activeRecords()

        var probeExecutions = 0
        val baseTier0 = DeviceCapabilityProfile(
            cacheFingerprint = "live-fp",
            sdkInt = 35,
            abi = "arm64-v8a",
            socModel = "SM8750",
            ramBytes = 16_000_000_000L,
            shippedSkels = listOf(79),
        )
        val coordinator = CapabilityProbeCoordinator { _, backend, raw ->
            probeExecutions++
            val parsed = requireNotNull(DeviceCapabilityProfile.fromJson(raw))
            val cap = when (ProbeBackend.fromWire(backend)) {
                ProbeBackend.HEXAGON -> readyHex
                ProbeBackend.VULKAN -> readyVk
                null -> error("Unexpected backend $backend")
            }
            parsed.withBackends(mapOf(requireNotNull(ProbeBackend.fromWire(backend)) to cap)).toJson()
        }

        val controller = CapabilityCardBinder.ReprobeController(debounceMs = 1_500L, clockMs = { 10_000L })
        val observedStates = mutableListOf<CapabilityCardBinder.ReprobeState>()
        val result = controller.runManualReprobe(
            allowedMask = CapabilityProbePolicy.ALL,
            baseRuntimeProvider = { runtime(activeBackend = RuntimeBackend.NPU_HEXAGON) },
            clearPersistentCache = { CapabilityCardBinder.clearPersistentProbeCache(noBackupDir) },
            onBackendRevalidated = { backend ->
                if (backend == ProbeBackend.HEXAGON) {
                    quarantineAtStart[RuntimeBackendQuarantine.Backend.HEXAGON]?.let(quarantine::clearIfUnchanged)
                }
            },
            runProbe = { mask ->
                coordinator.ensure(
                    context = ContextWrapper(null),
                    force = true,
                    staticProfile = baseTier0,
                    allowed = mask,
                )
            },
            onStateUpdated = { state, _ -> observedStates += state },
        )

        assertFalse(tier1File.exists())
        assertFalse(tier0File.exists())
        assertFalse(pendingMarker.exists())
        assertEquals(setOf(RuntimeBackendQuarantine.Backend.IMAGE_HEXAGON), quarantine.activeRecords().keys)
        assertEquals(2, probeExecutions)
        assertTrue(result is CapabilityCardBinder.ReprobeState.Succeeded)
        assertFalse((result as CapabilityCardBinder.ReprobeState.Succeeded).restartRequired)
        assertEquals(2, observedStates.size)
        assertEquals(CapabilityCardBinder.ReprobeState.Probing, observedStates[0])
        assertEquals(result, observedStates[1])
        assertNotNull(controller.latestProfile)
        assertEquals(CapabilityStatus.READY, controller.latestProfile?.backends?.get(ProbeBackend.HEXAGON)?.status)
    }

    @Test
    fun manualReprobeFlagsRestartRequiredWhenNewBackendExceedsActiveRegistryWithoutFalsePromotion() = runBlocking {
        val baseRuntime = runtime(
            devProfile = profile(hex = BackendCapability(status = CapabilityStatus.FAILED, reasonCode = "timeout")),
            activeBackend = RuntimeBackend.GPU_VULKAN,
            enabledMask = CapabilityProbePolicy.VULKAN,
            temporaryFallback = true,
            retryHtpOnRestart = true,
        )
        val freshReady = profile(hex = readyHex, vk = readyVk)
        val controller = CapabilityCardBinder.ReprobeController(debounceMs = 0L)

        val state = controller.runManualReprobe(
            allowedMask = CapabilityProbePolicy.ALL,
            baseRuntimeProvider = { baseRuntime },
            clearPersistentCache = {},
            onBackendRevalidated = {},
            runProbe = { freshReady },
        )

        assertTrue(state is CapabilityCardBinder.ReprobeState.Succeeded)
        assertTrue((state as CapabilityCardBinder.ReprobeState.Succeeded).restartRequired)

        // Live process registry stays on Vulkan until restart, so effectiveRuntime must NOT
        // falsely advertise Hexagon as admitted in the current process.
        val effective = requireNotNull(CapabilityCardBinder.effectiveRuntime(baseRuntime, controller.latestProfile))
        assertFalse(effective.admitted(ProbeBackend.HEXAGON))
        assertTrue(effective.admitted(ProbeBackend.VULKAN))

        val ui = CapabilityCardBinder.buildCardModel(
            probed = true,
            runtime = effective,
            latestProfile = controller.latestProfile,
            quarantine = RuntimeBackendQuarantine(),
            reprobeState = state,
        )
        assertEquals(R.string.capability_badge_restart_required, ui.badgeRes)
    }

    @Test
    fun manualReprobeHandlesTimeoutBinderDeathAndUnknownExceptionWithConservativeFallback() = runBlocking {
        val tier0 = DeviceCapabilityProfile(
            cacheFingerprint = "fp-err",
            sdkInt = 35,
            abi = "arm64-v8a",
            socModel = "SM8750",
            ramBytes = 16_000_000_000L,
            shippedSkels = listOf(79),
        )
        val context: Context = ContextWrapper(null)

        // 1. Real coordinator timeout on HTP while Vulkan succeeds.
        val timeoutCoordinator = CapabilityProbeCoordinator(timeoutMs = 150L) { _, backend, raw ->
            if (backend == ProbeBackend.HEXAGON.name) delay(1_000L)
            val parsed = requireNotNull(DeviceCapabilityProfile.fromJson(raw))
            val pb = requireNotNull(ProbeBackend.fromWire(backend))
            parsed.withBackends(mapOf(pb to if (pb == ProbeBackend.HEXAGON) readyHex else readyVk)).toJson()
        }
        val timeoutController = CapabilityCardBinder.ReprobeController(debounceMs = 0L)
        val timeoutState = timeoutController.runManualReprobe(
            allowedMask = CapabilityProbePolicy.ALL,
            baseRuntimeProvider = { runtime() },
            clearPersistentCache = {},
            onBackendRevalidated = {},
            runProbe = { mask -> timeoutCoordinator.ensure(context, force = true, staticProfile = tier0, allowed = mask) },
        )
        assertEquals(
            CapabilityCardBinder.ReprobeState.ConservativeFallback(hasTimeout = true, hasFailure = false),
            timeoutState,
        )
        // Downgraded fresh profile must immediately prevent stale HTP admission.
        val downgradedRuntime = requireNotNull(
            CapabilityCardBinder.effectiveRuntime(runtime(), timeoutController.latestProfile)
        )
        assertFalse(downgradedRuntime.admitted(ProbeBackend.HEXAGON))

        // 2. Real coordinator binder death (null response) on Vulkan.
        val deathCoordinator = CapabilityProbeCoordinator { _, backend, raw ->
            if (backend == ProbeBackend.VULKAN.name) null
            else requireNotNull(DeviceCapabilityProfile.fromJson(raw))
                .withBackends(mapOf(ProbeBackend.HEXAGON to readyHex)).toJson()
        }
        val deathController = CapabilityCardBinder.ReprobeController(debounceMs = 0L)
        val deathState = deathController.runManualReprobe(
            allowedMask = CapabilityProbePolicy.ALL,
            baseRuntimeProvider = { runtime() },
            clearPersistentCache = {},
            onBackendRevalidated = {},
            runProbe = { mask -> deathCoordinator.ensure(context, force = true, staticProfile = tier0, allowed = mask) },
        )
        assertEquals(
            CapabilityCardBinder.ReprobeState.ConservativeFallback(hasTimeout = false, hasFailure = true),
            deathState,
        )

        // 3. Unknown exception thrown by probe step must NOT retain a stale READY profile.
        val failingController = CapabilityCardBinder.ReprobeController(debounceMs = 0L)
        failingController.runManualReprobe(
            allowedMask = CapabilityProbePolicy.ALL,
            baseRuntimeProvider = { runtime() },
            clearPersistentCache = {},
            onBackendRevalidated = {},
            runProbe = { profile() },
        )
        assertNotNull(failingController.latestProfile)

        val failedState = failingController.runManualReprobe(
            allowedMask = CapabilityProbePolicy.ALL,
            baseRuntimeProvider = { runtime() },
            clearPersistentCache = {},
            onBackendRevalidated = {},
            runProbe = { throw IllegalStateException("unexpected probe crash") },
        )
        assertEquals(CapabilityCardBinder.ReprobeState.Failed, failedState)
        assertNull("Failed re-probe must not serve stale READY profile", failingController.latestProfile)

        // Clean retry after failure must succeed.
        val recovered = failingController.runManualReprobe(
            allowedMask = CapabilityProbePolicy.ALL,
            baseRuntimeProvider = { runtime() },
            clearPersistentCache = {},
            onBackendRevalidated = {},
            runProbe = { profile() },
        )
        assertTrue(recovered is CapabilityCardBinder.ReprobeState.Succeeded)
    }

    @Test
    fun manualReprobePreventsConcurrentRunsEnforcesDebounceAndRethrowsCancellation() = runBlocking {
        var nowMs = 1_000L
        val controller = CapabilityCardBinder.ReprobeController(
            debounceMs = 1_500L,
            clockMs = { nowMs },
        )
        val gate = CompletableDeferred<Unit>()
        var calls = 0

        val first = async {
            controller.runManualReprobe(
                allowedMask = CapabilityProbePolicy.ALL,
                baseRuntimeProvider = { runtime() },
                clearPersistentCache = {},
                onBackendRevalidated = {},
                runProbe = {
                    calls++
                    gate.await()
                    profile()
                },
            )
        }
        while (controller.state != CapabilityCardBinder.ReprobeState.Probing) {
            delay(5L)
        }

        // Concurrent tap while probing must be ignored.
        val duplicate = controller.runManualReprobe(
            allowedMask = CapabilityProbePolicy.ALL,
            baseRuntimeProvider = { runtime() },
            clearPersistentCache = {},
            onBackendRevalidated = {},
            runProbe = {
                calls++
                profile()
            },
        )
        assertNull(duplicate)
        assertEquals(1, calls)

        gate.complete(Unit)
        assertTrue(first.await() is CapabilityCardBinder.ReprobeState.Succeeded)

        // Tap within debounce window must be ignored.
        nowMs += 500L
        val debounced = controller.runManualReprobe(
            allowedMask = CapabilityProbePolicy.ALL,
            baseRuntimeProvider = { runtime() },
            clearPersistentCache = {},
            onBackendRevalidated = {},
            runProbe = {
                calls++
                profile()
            },
        )
        assertNull(debounced)
        assertEquals(1, calls)

        // Tap after debounce cooldown executes and handles CancellationException cleanly.
        nowMs += 1_500L
        val cancelGate = CompletableDeferred<Unit>()
        var cancellationPropagated = false
        val job = launch {
            try {
                controller.runManualReprobe(
                    allowedMask = CapabilityProbePolicy.ALL,
                    baseRuntimeProvider = { runtime() },
                    clearPersistentCache = {},
                    onBackendRevalidated = {},
                    runProbe = {
                        calls++
                        cancelGate.complete(Unit)
                        delay(10_000L)
                        profile()
                    },
                )
            } catch (e: CancellationException) {
                cancellationPropagated = true
                throw e
            }
        }
        cancelGate.await()
        job.cancel()
        job.join()

        assertTrue("CancellationException must never be swallowed", cancellationPropagated)
        assertEquals(CapabilityCardBinder.ReprobeState.Idle, controller.state)
        assertEquals(2, calls)

        // Controller must remain usable after cancellation (not stuck in Probing).
        val afterCancel = controller.runManualReprobe(
            allowedMask = CapabilityProbePolicy.ALL,
            baseRuntimeProvider = { runtime() },
            clearPersistentCache = {},
            onBackendRevalidated = {},
            runProbe = {
                calls++
                profile()
            },
        )
        assertTrue(afterCancel is CapabilityCardBinder.ReprobeState.Succeeded)
        assertEquals(3, calls)
    }

    @Test
    fun nonQualcommAndLegacyDevicesClassifyUnsupportedHexagonCleanlyDuringReprobe() {
        assertEquals(CapabilityProbePolicy.VULKAN, CapabilityCardBinder.manualReprobeAllowedMask(isMediaTek = true))
        assertEquals(CapabilityProbePolicy.ALL, CapabilityCardBinder.manualReprobeAllowedMask(isMediaTek = false))

        val dimensityProfile = profile(
            ramGb = 12L,
            hex = BackendCapability(status = CapabilityStatus.NOT_PRESENT, reasonCode = "hexagon_policy_disabled"),
            vk = readyVk,
            socModel = "MT6991",
        )
        val dimensityRuntime = runtime(
            devProfile = dimensityProfile,
            activeBackend = RuntimeBackend.GPU_VULKAN,
            enabledMask = CapabilityProbePolicy.VULKAN,
        )
        val dimensityState = CapabilityCardBinder.classifyReprobeResult(
            baseRuntime = dimensityRuntime,
            freshProfile = dimensityProfile,
            allowedMask = CapabilityProbePolicy.VULKAN,
        )
        assertTrue(dimensityState is CapabilityCardBinder.ReprobeState.Succeeded)
        assertFalse((dimensityState as CapabilityCardBinder.ReprobeState.Succeeded).restartRequired)
        assertTrue(CapabilityProbePolicy.unsupportedHtp(dimensityProfile))

        val legacyQualcommProfile = profile(
            ramGb = 12L,
            hex = BackendCapability(
                status = CapabilityStatus.UNSUPPORTED,
                rawArch = 69,
                selectedSkel = 0,
                reasonCode = "raw_arch_below_supported_floor",
            ),
            vk = readyVk,
            socModel = "SM8475",
        )
        val legacyRuntime = runtime(
            devProfile = legacyQualcommProfile,
            activeBackend = RuntimeBackend.GPU_VULKAN,
            enabledMask = CapabilityProbePolicy.VULKAN,
        )
        val legacyState = CapabilityCardBinder.classifyReprobeResult(
            baseRuntime = legacyRuntime,
            freshProfile = legacyQualcommProfile,
            allowedMask = CapabilityProbePolicy.ALL,
        )
        assertTrue(legacyState is CapabilityCardBinder.ReprobeState.Succeeded)
    }

    @Test
    fun actionGateSeparatesRecommendedSoftWarningsPendingAndHardBlocks() {
        val recommended = CompatibilityVerdict(
            status = CompatibilityStatus.RECOMMENDED,
            selectedBackend = CapabilityBackend.HEXAGON,
            hardBlocked = false,
            overrideAllowed = false,
        )
        assertEquals(CapabilityCardBinder.ActionGateDecision.Allow, CapabilityCardBinder.evaluateActionGate(recommended))
        assertNull(CapabilityCardBinder.buildRowCompatibility(recommended))

        val limited = CompatibilityVerdict(
            status = CompatibilityStatus.SUPPORTED_LIMITED,
            selectedBackend = CapabilityBackend.HEXAGON,
            hardBlocked = false,
            overrideAllowed = true,
            reasonCodes = listOf(CompatibilityReasonCode.HEXAGON_VMEM_CONSTRAINED),
        )
        val limitedGate = CapabilityCardBinder.evaluateActionGate(limited)
        assertTrue(limitedGate is CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm)
        limitedGate as CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm
        assertEquals(CapabilityCardBinder.WarningSeverity.LIMITED, limitedGate.severity)
        assertEquals(listOf(R.string.model_activation_tiling), limitedGate.reasonResIds)
        val limitedRow = requireNotNull(CapabilityCardBinder.buildRowCompatibility(limited))
        assertEquals(R.string.compat_badge_limited, limitedRow.badgeRes)
        assertFalse(limitedRow.hardBlocked)
        assertTrue(limitedRow.overrideAllowed)

        val notRec = CompatibilityVerdict(
            status = CompatibilityStatus.NOT_RECOMMENDED,
            selectedBackend = CapabilityBackend.VULKAN,
            hardBlocked = false,
            overrideAllowed = true,
            reasonCodes = listOf(
                CompatibilityReasonCode.RAM_TIER_BELOW_MIN,
                CompatibilityReasonCode.HYPEROS_DMABUF_RISK,
            ),
        )
        val notRecGate = CapabilityCardBinder.evaluateActionGate(notRec)
        assertTrue(notRecGate is CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm)
        notRecGate as CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm
        assertEquals(CapabilityCardBinder.WarningSeverity.NOT_RECOMMENDED, notRecGate.severity)
        assertEquals(
            listOf(R.string.model_activation_large_weights, R.string.compat_reason_hyperos_dmabuf),
            notRecGate.reasonResIds,
        )
        val notRecRow = requireNotNull(CapabilityCardBinder.buildRowCompatibility(notRec))
        assertEquals(R.string.compat_badge_not_recommended, notRecRow.badgeRes)

        // Hard block ALWAYS overrides even a malformed verdict that sets overrideAllowed=true.
        val malformedHard = CompatibilityVerdict(
            status = CompatibilityStatus.UNAVAILABLE,
            selectedBackend = null,
            hardBlocked = true,
            overrideAllowed = true,
            reasonCodes = listOf(CompatibilityReasonCode.IMAGE_SKEL_MISSING),
        )
        val hardGate = CapabilityCardBinder.evaluateActionGate(malformedHard)
        assertTrue(hardGate is CapabilityCardBinder.ActionGateDecision.HardBlock)
        assertEquals(
            listOf(R.string.model_activation_image_library),
            (hardGate as CapabilityCardBinder.ActionGateDecision.HardBlock).reasonResIds,
        )
        val hardRow = requireNotNull(CapabilityCardBinder.buildRowCompatibility(malformedHard))
        assertTrue(hardRow.hardBlocked)
        assertFalse(hardRow.overrideAllowed)

        val pending = CompatibilityVerdict(
            status = CompatibilityStatus.PENDING,
            selectedBackend = null,
            hardBlocked = false,
            overrideAllowed = false,
            reasonCodes = listOf(CompatibilityReasonCode.BACKEND_QUARANTINED),
        )
        val pendingGate = CapabilityCardBinder.evaluateActionGate(pending)
        assertTrue(pendingGate is CapabilityCardBinder.ActionGateDecision.PendingBlock)
        assertEquals(
            listOf(R.string.compat_reason_backend_quarantined),
            (pendingGate as CapabilityCardBinder.ActionGateDecision.PendingBlock).reasonResIds,
        )
    }

    @Test
    fun endToEndRuntimeModelCompatibilityIntegrationWithRealModels() {
        val textModel = ModelInfo.AVAILABLE_MODELS.first { !it.isImage && !it.isTts && it.expertsDirectory == null }
        val imageModel = ModelInfo.AVAILABLE_MODELS.first { it.isImage }
        val largeLocal = localModelInfo(
            displayName = "Local (Q4_K_M)",
            ggufFileName = "large.gguf",
            id = "custom-local-gguf",
            localRelativePath = "large.gguf",
            ggufBytes = 15_000_000_000L,
            quant = "Q4_K_M",
            architecture = "llama",
        )
        val quarantine = RuntimeBackendQuarantine()

        // 16 GB v79 with image skel -> normal text & image both RECOMMENDED (zero friction).
        val healthy = runtime(devProfile = profile(ramGb = 16L), imageSkels = setOf(79))
        assertEquals(
            CapabilityCardBinder.ActionGateDecision.Allow,
            CapabilityCardBinder.evaluateActionGate(
                RuntimeModelCompatibility.evaluate(textModel, healthy, true, 35, "arm64-v8a", quarantine)
            ),
        )
        assertEquals(
            CapabilityCardBinder.ActionGateDecision.Allow,
            CapabilityCardBinder.evaluateActionGate(
                RuntimeModelCompatibility.evaluate(imageModel, healthy, true, 35, "arm64-v8a", quarantine)
            ),
        )

        // 8 GB v79 -> ImageGen is SUPPORTED_LIMITED (soft warning confirmation).
        val ram8 = runtime(devProfile = profile(ramGb = 8L), imageSkels = setOf(79))
        val img8Gate = CapabilityCardBinder.evaluateActionGate(
            RuntimeModelCompatibility.evaluate(imageModel, ram8, true, 35, "arm64-v8a", quarantine)
        )
        assertTrue(img8Gate is CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm)

        // 6 GB v79 -> ImageGen is UNAVAILABLE (hard block).
        val ram6 = runtime(devProfile = profile(ramGb = 6L), imageSkels = setOf(79))
        val img6Gate = CapabilityCardBinder.evaluateActionGate(
            RuntimeModelCompatibility.evaluate(imageModel, ram6, true, 35, "arm64-v8a", quarantine)
        )
        assertTrue(img6Gate is CapabilityCardBinder.ActionGateDecision.HardBlock)

        // Large local GGUF on 6 GB Vulkan -> NOT_RECOMMENDED (soft warning confirmation).
        val vk6 = runtime(
            devProfile = profile(ramGb = 6L),
            activeBackend = RuntimeBackend.GPU_VULKAN,
            enabledMask = CapabilityProbePolicy.VULKAN,
        )
        val localGate = CapabilityCardBinder.evaluateActionGate(
            RuntimeModelCompatibility.evaluate(largeLocal, vk6, true, 35, "arm64-v8a", quarantine)
        )
        assertTrue(localGate is CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm)
        assertEquals(
            CapabilityCardBinder.WarningSeverity.NOT_RECOMMENDED,
            (localGate as CapabilityCardBinder.ActionGateDecision.SoftWarningConfirm).severity,
        )

        // Session quarantine blocks ImageGen temporarily until cleared, without affecting chat.
        quarantine.recordImageInitFailure(RuntimeBackendQuarantine.ReasonCodes.IMAGE_HTP_INIT_FAILED)
        val quarantinedImgGate = CapabilityCardBinder.evaluateActionGate(
            RuntimeModelCompatibility.evaluate(imageModel, healthy, true, 35, "arm64-v8a", quarantine)
        )
        assertTrue(quarantinedImgGate is CapabilityCardBinder.ActionGateDecision.PendingBlock)
        assertEquals(
            CapabilityCardBinder.ActionGateDecision.Allow,
            CapabilityCardBinder.evaluateActionGate(
                RuntimeModelCompatibility.evaluate(textModel, healthy, true, 35, "arm64-v8a", quarantine)
            ),
        )
    }

    @Test
    fun everyReasonCodeRamTierVmemTierAndStatusMapsToValidLocalizedResource() {
        for (code in CompatibilityReasonCode.entries) {
            assertNotEquals("Missing string resource for $code", 0, CapabilityCardBinder.reasonStringRes(code))
        }
        for (tier in RamTier.entries) {
            assertNotEquals("Missing string resource for $tier", 0, CapabilityCardBinder.ramTierLabelRes(tier))
        }
        for (tier in VmemTier.entries) {
            assertNotEquals("Missing string resource for $tier", 0, CapabilityCardBinder.vmemTierLabelRes(tier))
        }
        for (status in CapabilityCardBinder.BackendDisplayStatus.entries) {
            assertNotEquals("Missing string resource for $status", 0, CapabilityCardBinder.backendStatusLabelRes(status))
        }
        for (backend in RuntimeBackendQuarantine.Backend.entries) {
            assertNotEquals("Missing string resource for $backend", 0, CapabilityCardBinder.quarantineBackendLabelRes(backend))
        }
    }

    @Test
    fun capabilityCardLayoutAndBinderRespectSemanticThemeLayoutAndZeroPrefixGuardrails() {
        val mainDir = listOf(File("src/main"), File("app/src/main"))
            .firstOrNull { File(it, "res/layout/view_device_capability_card.xml").isFile }
            ?: error("Unable to locate app/src/main")

        val cardXml = File(mainDir, "res/layout/view_device_capability_card.xml").readText()
        assertFalse("Capability card must not embed a RecyclerView", cardXml.contains("RecyclerView"))
        assertTrue("Capability card must use semantic colorSurface", cardXml.contains("?attr/colorSurface"))
        assertTrue("Capability card must use semantic colorOnSurface", cardXml.contains("?attr/colorOnSurface"))
        assertTrue("Capability card must use semantic colorPrimary", cardXml.contains("?attr/colorPrimary"))

        val binderSrc = File(mainDir, "java/com/mobiinfer/demo/CapabilityCardBinder.kt").readText()
        assertFalse(
            "CapabilityCardBinder must not branch on model ID prefixes",
            Regex("""model\.id\.(?:startsWith|contains)\s*\(""").containsMatchIn(binderSrc),
        )
        assertFalse(
            "CapabilityCardBinder must not duplicate RAM byte thresholds",
            Regex("""14_000_000_000L|16L\s*\*\s*1024""").containsMatchIn(binderSrc),
        )
    }
}
