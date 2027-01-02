package com.mobiinfer.demo

import kotlinx.coroutines.Dispatchers
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.atomic.AtomicLong

class EngineCapabilityArbitratorTest {

    @get:Rule
    val tempDir = TemporaryFolder()

    private val gib = 1024L * 1024L * 1024L

    private fun readyHexagon(
        rawArch: Int = 81,
        selectedSkel: Int = rawArch,
        nHvx: Int = 6,
    ) = BackendCapability(
        status = CapabilityStatus.READY,
        rawArch = rawArch,
        selectedSkel = selectedSkel,
        nHvx = nHvx,
        nHmx = 1,
        smokeOps = listOf("ADD_F32_64x64"),
    )

    private val readyVulkan = BackendCapability(
        status = CapabilityStatus.READY,
        apiVersion = 1L,
        smokeOps = listOf("RMS_NORM_F32_64", "MUL_MAT_VEC_Q4_K_256"),
    )

    private fun runtime(
        ramBytes: Long = 16_000_000_000L,
        hex: BackendCapability = readyHexagon(),
        vk: BackendCapability = readyVulkan,
        activeBackend: RuntimeBackend = RuntimeBackend.NPU_HEXAGON,
        sdkInt: Int = 35,
        abi: String = "arm64-v8a",
        socModel: String = "SM8850",
        shippedSkels: List<Int> = listOf(73, 75, 79, 81, 85),
        imageSkels: Set<Int> = setOf(73, 75, 79, 81, 85),
        hyperOsDmaBufCapped: Boolean = false,
        schemaVersion: Int = DeviceCapabilityProfile.SCHEMA_VERSION,
        source: String = "PROBED",
    ): RuntimeCapabilities {
        val base = DeviceCapabilityProfile(
            schemaVersion = schemaVersion,
            source = source,
            cacheFingerprint = "test-fingerprint",
            sdkInt = sdkInt,
            abi = abi,
            socModel = socModel,
            ramBytes = ramBytes,
            shippedSkels = shippedSkels,
        ).withBackends(mapOf(ProbeBackend.HEXAGON to hex, ProbeBackend.VULKAN to vk))
        val profile = base.copy(schemaVersion = schemaVersion, source = source)
        return RuntimeCapabilities(
            profile = profile,
            enabledMask = CapabilityProbePolicy.readyMask(profile),
            activeBackend = activeBackend,
            temporaryFallback = false,
            retryHtpOnRestart = false,
            imageSkels = imageSkels,
            hyperOsDmaBufCapped = hyperOsDmaBufCapped,
        )
    }

    private fun healthyMemory(availGiB: Long = 6L, lowMemory: Boolean = false) =
        EngineCapabilityArbitrator.LiveMemorySignal(
            availableRamBytes = availGiB * gib,
            lowMemory = lowMemory,
        )

    @Test
    fun ttsMatrixCoversAllFiveRamTiersUnknownAndHyperOsCap() {
        val tierInputs = listOf(
            0L to RamTier.UNKNOWN,
            6_000_000_000L to RamTier.RAM_LE_6G,
            8_000_000_000L to RamTier.RAM_8G,
            12_000_000_000L to RamTier.RAM_12G,
            16_000_000_000L to RamTier.RAM_16G,
            24_000_000_000L to RamTier.RAM_24G_PLUS,
        )
        val q = RuntimeBackendQuarantine()
        for ((bytes, expectedTier) in tierInputs) {
            val rt = runtime(ramBytes = bytes)
            val d = EngineCapabilityArbitrator.evaluateTts(
                runtime = rt,
                probed = true,
                sdkInt = 35,
                abi = "arm64-v8a",
                memory = healthyMemory(availGiB = 6L),
                quarantine = q,
            )
            assertEquals("RamTier mismatch for $bytes", expectedTier, d.memoryWindow.ramTier)
            when (expectedTier) {
                RamTier.RAM_LE_6G -> {
                    assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, d.status)
                    assertTrue(d.hardBlocked)
                    assertEquals(EngineCapabilityArbitrator.ArbitrationReason.RAM_TIER_TOO_LOW, d.primaryReason)
                }
                RamTier.RAM_8G, RamTier.UNKNOWN -> {
                    assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED, d.status)
                    assertTrue(EngineCapabilityArbitrator.ArbitrationReason.RAM_TIER_CONSTRAINED in d.reasons)
                    assertEquals(
                        EngineCapabilityArbitrator.TTS_CONSTRAINED_MIN_AVAIL_RAM_BYTES,
                        d.memoryWindow.minAvailableRamBytes,
                    )
                }
                RamTier.RAM_12G, RamTier.RAM_16G, RamTier.RAM_24G_PLUS -> {
                    assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT, d.status)
                    assertFalse(d.hardBlocked)
                    assertEquals(
                        EngineCapabilityArbitrator.TTS_MIN_AVAIL_RAM_BYTES,
                        d.memoryWindow.minAvailableRamBytes,
                    )
                }
            }
        }

        // HyperOS 1.5 GiB DMA-BUF cap raises TTS headroom floor, sets 1536 MiB cap, and forces degraded advisory.
        val hyperOs = runtime(ramBytes = 16_000_000_000L, hyperOsDmaBufCapped = true)
        val hyperDecision = EngineCapabilityArbitrator.evaluateTts(
            runtime = hyperOs,
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            memory = healthyMemory(availGiB = 4L),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED, hyperDecision.status)
        assertEquals(1536, hyperDecision.memoryWindow.dmaBufHardCapMib)
        assertEquals(VmemTier.CONSTRAINED, hyperDecision.memoryWindow.vmemTier)
        assertTrue(EngineCapabilityArbitrator.ArbitrationReason.HYPEROS_DMABUF_CAPPED in hyperDecision.reasons)
        assertEquals(
            EngineCapabilityArbitrator.TTS_CONSTRAINED_MIN_AVAIL_RAM_BYTES,
            hyperDecision.memoryWindow.minAvailableRamBytes,
        )

        // With 1.75 GiB free: enough for unconstrained 16G, rejected on HyperOS (needs 2 GiB).
        val borderMem = EngineCapabilityArbitrator.LiveMemorySignal(
            availableRamBytes = (1792L) * 1024L * 1024L,
            lowMemory = false,
        )
        assertEquals(
            EngineCapabilityArbitrator.DecisionStatus.ADMIT,
            EngineCapabilityArbitrator.evaluateTts(
                runtime = runtime(ramBytes = 16_000_000_000L, hyperOsDmaBufCapped = false),
                probed = true,
                sdkInt = 35,
                abi = "arm64-v8a",
                memory = borderMem,
                quarantine = q,
            ).status,
        )
        val hyperRejected = EngineCapabilityArbitrator.evaluateTts(
            runtime = hyperOs,
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            memory = borderMem,
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, hyperRejected.status)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW, hyperRejected.primaryReason)
    }

    @Test
    fun allFourVmemTiersDriveImageGenVlmAndLocalServerDecisions() {
        val q = RuntimeBackendQuarantine()
        // NONE (v69 unsupported floor), CONSTRAINED (v73 8G), STANDARD (v79 16G), HIGH (v81 16G).
        val rtNone = runtime(ramBytes = 12_000_000_000L, hex = readyHexagon(rawArch = 69, selectedSkel = 69))
        val rtConstrained = runtime(ramBytes = 8_000_000_000L, hex = readyHexagon(rawArch = 73, selectedSkel = 73))
        val rtStandard = runtime(ramBytes = 16_000_000_000L, hex = readyHexagon(rawArch = 79, selectedSkel = 79))
        val rtHigh = runtime(ramBytes = 16_000_000_000L, hex = readyHexagon(rawArch = 81, selectedSkel = 81))

        // ImageGen across all 4 VMEM tiers.
        val imgNone = EngineCapabilityArbitrator.evaluateImageGen(rtNone, probed = true, memory = healthyMemory(), quarantine = q)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, imgNone.status)
        assertEquals(VmemTier.NONE, imgNone.memoryWindow.vmemTier)

        val imgConstrained = EngineCapabilityArbitrator.evaluateImageGen(rtConstrained, probed = true, memory = healthyMemory(), quarantine = q)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED, imgConstrained.status)
        assertEquals(VmemTier.CONSTRAINED, imgConstrained.memoryWindow.vmemTier)
        assertTrue(EngineCapabilityArbitrator.ArbitrationReason.VMEM_CONSTRAINED in imgConstrained.reasons)
        assertEquals(true, imgConstrained.memoryWindow.sessionPolicy?.forceVaeTiling)

        val imgStandard = EngineCapabilityArbitrator.evaluateImageGen(rtStandard, probed = true, memory = healthyMemory(), quarantine = q)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT, imgStandard.status)
        assertEquals(VmemTier.STANDARD, imgStandard.memoryWindow.vmemTier)

        val imgHigh = EngineCapabilityArbitrator.evaluateImageGen(rtHigh, probed = true, memory = healthyMemory(), quarantine = q)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT, imgHigh.status)
        assertEquals(VmemTier.HIGH, imgHigh.memoryWindow.vmemTier)
        assertEquals(false, imgHigh.memoryWindow.sessionPolicy?.forceVaeTiling)

        // VLM prewarm across VMEM tiers: CONSTRAINED on 12G v75 requires 2 GiB (1.5 GiB rejected, 2 GiB ADMIT_DEGRADED).
        val rtV75_12G = runtime(ramBytes = 12_000_000_000L, hex = readyHexagon(rawArch = 75, selectedSkel = 75))
        val vlmLow = EngineCapabilityArbitrator.evaluateVisionPrewarm(
            runtime = rtV75_12G,
            probed = true,
            memory = EngineCapabilityArbitrator.LiveMemorySignal(1536L * 1024L * 1024L, false),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, vlmLow.status)
        assertEquals(VmemTier.CONSTRAINED, vlmLow.memoryWindow.vmemTier)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW, vlmLow.primaryReason)

        val vlmOk = EngineCapabilityArbitrator.evaluateVisionPrewarm(
            runtime = rtV75_12G,
            probed = true,
            memory = healthyMemory(availGiB = 2L),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED, vlmOk.status)
        assertTrue(EngineCapabilityArbitrator.ArbitrationReason.VMEM_CONSTRAINED in vlmOk.reasons)

        // 8G phone skips eager background VLM prewarm cleanly.
        val vlm8G = EngineCapabilityArbitrator.evaluateVisionPrewarm(
            runtime = rtConstrained,
            probed = true,
            memory = healthyMemory(availGiB = 4L),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, vlm8G.status)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.RAM_TIER_TOO_LOW, vlm8G.primaryReason)

        // STANDARD / HIGH admit VLM prewarm at 1 GiB floor.
        assertEquals(
            EngineCapabilityArbitrator.DecisionStatus.ADMIT,
            EngineCapabilityArbitrator.evaluateVisionPrewarm(rtStandard, true, healthyMemory(1L), quarantine = q).status,
        )
        assertEquals(
            EngineCapabilityArbitrator.DecisionStatus.ADMIT,
            EngineCapabilityArbitrator.evaluateVisionPrewarm(rtHigh, true, healthyMemory(1L), quarantine = q).status,
        )

        // Local Server across VMEM tiers: 6G Hexagon MoE (VMEM NONE) rejected; 8G CONSTRAINED degraded; 16G HIGH admitted.
        val rtHex6G = runtime(ramBytes = 6_000_000_000L, hex = readyHexagon(rawArch = 79, selectedSkel = 79))
        val srvNone = EngineCapabilityArbitrator.evaluateLocalServer(
            runtime = rtHex6G,
            probed = true,
            isLoadedHexagonNpu = true,
            loadedModelIsMoe = true,
            denseUsingEmbeddedServer = false,
            exposingExternal = true,
            memory = healthyMemory(2L),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, srvNone.status)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.VMEM_TIER_NONE, srvNone.primaryReason)
        assertTrue(srvNone.hardBlocked)

        val srvConstrained = EngineCapabilityArbitrator.evaluateLocalServer(
            runtime = rtConstrained,
            probed = true,
            isLoadedHexagonNpu = true,
            loadedModelIsMoe = true,
            denseUsingEmbeddedServer = false,
            exposingExternal = true,
            memory = healthyMemory(2L),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED, srvConstrained.status)
        assertTrue(EngineCapabilityArbitrator.ArbitrationReason.VMEM_CONSTRAINED in srvConstrained.reasons)
    }

    @Test
    fun pendingProbeStateReturnsPendingForNpuEnginesAndDegradedForCpuTts() {
        val q = RuntimeBackendQuarantine()
        val mem = healthyMemory(6L)

        val vlmPending = EngineCapabilityArbitrator.evaluateVisionPrewarm(null, probed = false, memory = mem, quarantine = q)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.PENDING, vlmPending.status)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.PROBE_PENDING, vlmPending.primaryReason)

        val imgPending = EngineCapabilityArbitrator.evaluateImageGen(null, probed = false, memory = mem, quarantine = q)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.PENDING, imgPending.status)
        val imgErr = ImageLocalApiController.resolveColdCapabilityHttpError(imgPending, "unavailable")
        assertNotNull(imgErr)
        assertEquals(503, imgErr!!.statusCode)
        assertEquals("capability_probe_pending", imgErr.errorCode)
        assertEquals(ImageLocalApiServer.RETRY_AFTER_SECONDS, imgErr.retryAfterSeconds)

        val srvPending = EngineCapabilityArbitrator.evaluateLocalServer(
            runtime = null,
            probed = false,
            isLoadedHexagonNpu = true,
            loadedModelIsMoe = true,
            denseUsingEmbeddedServer = false,
            exposingExternal = true,
            memory = mem,
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.PENDING, srvPending.status)
        assertEquals(
            R.string.model_activation_checking,
            LocalApiSettingsController.resolveArbitrationErrorRes(srvPending),
        )

        // CPU-native TTS is not hard-blocked by an incomplete NPU/Vulkan probe.
        val ttsPending = EngineCapabilityArbitrator.evaluateTts(
            runtime = null,
            probed = false,
            sdkInt = 35,
            abi = "arm64-v8a",
            totalRamBytes = 16_000_000_000L,
            memory = mem,
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED, ttsPending.status)
        assertTrue(EngineCapabilityArbitrator.ArbitrationReason.PROBE_PENDING in ttsPending.reasons)
    }

    @Test
    fun sessionQuarantineIsolatesAffectedEnginesOnlyAndNeverTouchesPersistentCache() {
        val capDir = File(tempDir.root, "no_backup/capability").apply { mkdirs() }
        val tier0 = File(capDir, "tier0.json").apply { writeText("""{"schema_version":2,"source":"STATIC"}""") }
        val tier1 = File(capDir, "tier1.json").apply { writeText("""{"schema_version":2,"source":"PROBED","status":"READY"}""") }
        val tier0Before = tier0.readText()
        val tier1Before = tier1.readText()

        val now = AtomicLong(10_000L)
        val q = RuntimeBackendQuarantine(clockMs = { now.get() })
        val faults = EngineCapabilityArbitrator.SessionFaultTracker(clockMs = { now.get() })
        val rtHex = runtime(ramBytes = 16_000_000_000L)
        val rtVk = runtime(ramBytes = 16_000_000_000L, activeBackend = RuntimeBackend.GPU_VULKAN)

        // IMAGE_HEXAGON quarantine blocks only ImageGen; VLM, Local Server, and TTS stay permitted.
        q.recordImageInitFailure(RuntimeBackendQuarantine.ReasonCodes.IMAGE_HTP_INIT_FAILED)
        val imgQ = EngineCapabilityArbitrator.evaluateImageGen(rtHex, true, healthyMemory(), quarantine = q)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, imgQ.status)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.BACKEND_QUARANTINED, imgQ.primaryReason)
        assertFalse(imgQ.hardBlocked)
        val imgHttpErr = ImageLocalApiController.resolveColdCapabilityHttpError(imgQ, "backend unavailable")
        assertEquals("image_backend_quarantined", imgHttpErr?.errorCode)

        assertTrue(EngineCapabilityArbitrator.evaluateVisionPrewarm(rtHex, true, healthyMemory(), quarantine = q).isPermitted)
        assertTrue(
            EngineCapabilityArbitrator.evaluateLocalServer(
                rtHex, true, isLoadedHexagonNpu = true, loadedModelIsMoe = true,
                denseUsingEmbeddedServer = false, exposingExternal = true, memory = healthyMemory(), quarantine = q,
            ).isPermitted,
        )
        assertTrue(EngineCapabilityArbitrator.evaluateTts(rtHex, true, 35, "arm64-v8a", memory = healthyMemory(), quarantine = q).isPermitted)

        // HEXAGON quarantine with TTL blocks VLM, Hexagon Local Server, and ImageGen, but NOT Vulkan Local Server or CPU TTS.
        q.clearAll()
        q.quarantine(RuntimeBackendQuarantine.Backend.HEXAGON, RuntimeBackendQuarantine.ReasonCodes.DSP_FATAL_TIMEOUT_0XC, durationMs = 5_000L)
        assertEquals(
            EngineCapabilityArbitrator.ArbitrationReason.BACKEND_QUARANTINED,
            EngineCapabilityArbitrator.evaluateVisionPrewarm(rtHex, true, healthyMemory(), quarantine = q).primaryReason,
        )
        assertEquals(
            EngineCapabilityArbitrator.ArbitrationReason.BACKEND_QUARANTINED,
            EngineCapabilityArbitrator.evaluateLocalServer(
                rtHex, true, isLoadedHexagonNpu = true, loadedModelIsMoe = true,
                denseUsingEmbeddedServer = false, exposingExternal = true, memory = healthyMemory(), quarantine = q,
            ).primaryReason,
        )
        assertTrue(
            EngineCapabilityArbitrator.evaluateLocalServer(
                rtVk, true, isLoadedHexagonNpu = false, loadedModelIsMoe = false,
                denseUsingEmbeddedServer = true, exposingExternal = true, memory = healthyMemory(), quarantine = q,
            ).isPermitted,
        )
        assertTrue(EngineCapabilityArbitrator.evaluateTts(rtHex, true, 35, "arm64-v8a", memory = healthyMemory(), quarantine = q).isPermitted)

        // After TTL expiry, Hexagon engines recover cleanly.
        now.set(15_000L)
        assertTrue(EngineCapabilityArbitrator.evaluateVisionPrewarm(rtHex, true, healthyMemory(), quarantine = q).isPermitted)
        assertTrue(EngineCapabilityArbitrator.evaluateImageGen(rtHex, true, healthyMemory(), quarantine = q).isPermitted)

        // SessionFaultTracker sanitizes hostile paths/secrets and never mutates tier0/tier1 files.
        val rec = faults.record(
            EngineCapabilityArbitrator.EngineKind.TTS,
            "OOM /data/user/0/com.mobiinfer.demo/files/vox.gguf Bearer secret-xyz sk-9999999999",
        )
        assertFalse(rec.reasonCode.contains("/data/user/0"))
        assertFalse(rec.reasonCode.contains("secret-xyz"))
        assertFalse(rec.reasonCode.contains("sk-9999999999"))
        val combined = EngineCapabilityArbitrator.formatCombinedDiagnosticsSummary(q, faults)
        assertTrue(combined.contains("TTS("))
        assertFalse(combined.contains("/data/user/0"))
        assertEquals(tier0Before, tier0.readText())
        assertEquals(tier1Before, tier1.readText())
    }

    @Test
    fun concurrentStacksAndHyperOsCoexistenceEnforceMutualExclusion() {
        val q = RuntimeBackendQuarantine()
        val rt16G = runtime(ramBytes = 16_000_000_000L, hyperOsDmaBufCapped = false)
        val rt24G = runtime(ramBytes = 24_000_000_000L, hyperOsDmaBufCapped = false)
        val rtHyperOs24G = runtime(ramBytes = 24_000_000_000L, hyperOsDmaBufCapped = true)

        // 24G uncapped with ample 8 GiB free + idle dense non-API LLM -> TTS can coexist.
        val coexist = EngineCapabilityArbitrator.evaluateTts(
            runtime = rt24G,
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            memory = healthyMemory(8L),
            stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT, coexist.status)

        // Same 24G phone on HyperOS DMA-BUF cap -> MUST evict idle LLM first!
        val hyperEvict = EngineCapabilityArbitrator.evaluateTts(
            runtime = rtHyperOs24G,
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            memory = healthyMemory(8L),
            stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST, hyperEvict.status)
        assertEquals(setOf(EngineCapabilityArbitrator.PeerStack.LLM), hyperEvict.evictTargets)

        // 16G phone with idle ImageGen -> TTS requires evicting idle ImageGen first.
        val evictImage = EngineCapabilityArbitrator.evaluateTts(
            runtime = rt16G,
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            memory = healthyMemory(6L),
            stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(imageLoaded = true),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST, evictImage.status)
        assertEquals(setOf(EngineCapabilityArbitrator.PeerStack.IMAGE), evictImage.evictTargets)

        // Busy peer stacks always reject cleanly across ImageGen, TTS, and Local Server.
        assertEquals(
            EngineCapabilityArbitrator.ArbitrationReason.PEER_LLM_BUSY,
            EngineCapabilityArbitrator.evaluateTts(
                rt24G, true, 35, "arm64-v8a", memory = healthyMemory(8L),
                stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true, llmBusy = true),
                quarantine = q,
            ).primaryReason,
        )
        assertEquals(
            EngineCapabilityArbitrator.ArbitrationReason.PEER_TTS_BUSY,
            EngineCapabilityArbitrator.evaluateImageGen(
                rt24G, true, memory = healthyMemory(8L),
                stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(ttsLoaded = true, ttsBusy = true),
                quarantine = q,
            ).primaryReason,
        )
        assertEquals(
            EngineCapabilityArbitrator.ArbitrationReason.PEER_IMAGE_BUSY,
            EngineCapabilityArbitrator.evaluateLocalServer(
                rt24G, true, isLoadedHexagonNpu = true, loadedModelIsMoe = true,
                denseUsingEmbeddedServer = false, exposingExternal = true, memory = healthyMemory(8L),
                stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(imageLoaded = true, imageBusy = true),
                quarantine = q,
            ).primaryReason,
        )

        // ImageLocalApiController coexistence: 24G uncapped dense idle LLM with 8 GiB free -> PROCEED;
        // HyperOS 24G or 12G or lowMemory -> UNLOAD_LLM_FIRST.
        assertEquals(
            DualStackArbitrator.ImageAdmissionAction.PROCEED,
            ImageLocalApiController.resolveCoexistenceAction(
                runtime = rt24G,
                memory = healthyMemory(8L),
                llamaLoaded = true,
                llamaBusy = false,
                llamaIsMoe = false,
                llmExternalApiExposed = false,
                requiredBytes = 4L * gib,
                quarantine = q,
            ),
        )
        assertEquals(
            DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST,
            ImageLocalApiController.resolveCoexistenceAction(
                runtime = rtHyperOs24G,
                memory = healthyMemory(8L),
                llamaLoaded = true,
                llamaBusy = false,
                llamaIsMoe = false,
                llmExternalApiExposed = false,
                requiredBytes = 4L * gib,
                quarantine = q,
            ),
        )
        assertEquals(
            DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST,
            ImageLocalApiController.resolveCoexistenceAction(
                runtime = runtime(ramBytes = 12_000_000_000L),
                memory = healthyMemory(8L),
                llamaLoaded = true,
                llamaBusy = false,
                llamaIsMoe = false,
                llmExternalApiExposed = false,
                requiredBytes = 4L * gib,
                quarantine = q,
            ),
        )
        assertEquals(
            DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST,
            ImageLocalApiController.resolveCoexistenceAction(
                runtime = rt24G,
                memory = healthyMemory(8L, lowMemory = true),
                llamaLoaded = true,
                llamaBusy = false,
                llamaIsMoe = false,
                llmExternalApiExposed = false,
                requiredBytes = 4L * gib,
                quarantine = q,
            ),
        )
    }

    @Test
    fun imageApiRequiresDenseHexagonAndImportedGgufReleaseWithAmpleMemory() {
        val runtime = runtime(ramBytes = 24_000_000_000L)
        val quarantine = RuntimeBackendQuarantine()
        for ((backend, imported) in listOf(RuntimeBackend.NPU_HEXAGON to false, RuntimeBackend.GPU_VULKAN to true)) {
            assertEquals(
                DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST,
                ImageLocalApiController.resolveCoexistenceAction(
                    runtime = runtime,
                    memory = healthyMemory(8L),
                    llamaLoaded = true,
                    llamaBusy = false,
                    llamaIsMoe = false,
                    llmExternalApiExposed = false,
                    requiredBytes = 4L * gib,
                    quarantine = quarantine,
                    loadedBackend = backend,
                    llamaIsImported = imported,
                ),
            )
            val decision = EngineCapabilityArbitrator.evaluateImageGen(
                runtime = runtime,
                probed = true,
                memory = healthyMemory(8L),
                stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(
                    llmLoaded = true,
                    llmBackend = backend,
                    llmIsImported = imported,
                ),
                requiredBytes = 4L * gib,
                quarantine = quarantine,
            )
            assertEquals(EngineCapabilityArbitrator.DecisionStatus.EVICT_IDLE_PEER_FIRST, decision.status)
            assertEquals(setOf(EngineCapabilityArbitrator.PeerStack.LLM), decision.evictTargets)
        }
    }

    @Test
    fun unsupportedPathsAndAbiSchemaMismatchesAreRejectedBeforeNativeLoad() {
        val q = RuntimeBackendQuarantine()
        // Unsupported ABI / SDK for TTS and ImageGen.
        val badAbiTts = EngineCapabilityArbitrator.evaluateTts(null, true, 35, "x86_64", 16_000_000_000L, healthyMemory(), quarantine = q)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, badAbiTts.status)
        assertTrue(badAbiTts.hardBlocked)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.UNSUPPORTED_ABI, badAbiTts.primaryReason)

        val badSdkImg = EngineCapabilityArbitrator.evaluateImageGen(runtime(sdkInt = 28), true, healthyMemory(), quarantine = q)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, badSdkImg.status)
        assertTrue(badSdkImg.hardBlocked)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.SDK_TOO_LOW, badSdkImg.primaryReason)

        // Missing image skel and schemaVersion mismatch (old ABI schemaVersion = 1 vs current 2).
        val missingSkel = EngineCapabilityArbitrator.evaluateImageGen(runtime(imageSkels = setOf(75)), true, healthyMemory(), quarantine = q)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.IMAGE_SKEL_MISSING, missingSkel.primaryReason)
        assertEquals("image_backend_unavailable", ImageLocalApiController.resolveColdCapabilityHttpError(missingSkel, "unavail")?.errorCode)

        val staleSchema = runtime(schemaVersion = 1)
        val staleImg = EngineCapabilityArbitrator.evaluateImageGen(staleSchema, true, healthyMemory(), quarantine = q)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, staleImg.status)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.BACKEND_NOT_ADMITTED, staleImg.primaryReason)

        // Upward-clamped skel (selectedSkel > rawArch) and future rawArch > MAX_SUPPORTED_HEXAGON_ARCH rejected.
        val clamped = runtime(hex = readyHexagon(rawArch = 75, selectedSkel = 81))
        assertEquals(
            EngineCapabilityArbitrator.DecisionStatus.REJECT,
            EngineCapabilityArbitrator.evaluateImageGen(clamped, true, healthyMemory(), quarantine = q).status,
        )
        val hugeArch = runtime(hex = readyHexagon(rawArch = 1001, selectedSkel = 81))
        assertEquals(
            EngineCapabilityArbitrator.DecisionStatus.REJECT,
            EngineCapabilityArbitrator.evaluateImageGen(hugeArch, true, healthyMemory(), quarantine = q).status,
        )

        // Overflow-safe footprint calculation for TTS never wraps negative.
        val overflowTts = EngineCapabilityArbitrator.evaluateTts(
            runtime = runtime(),
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            memory = healthyMemory(6L),
            modelFootprintBytes = Long.MAX_VALUE,
            quarantine = q,
        )
        assertEquals(Long.MAX_VALUE, overflowTts.memoryWindow.minAvailableRamBytes)
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, overflowTts.status)
    }

    @Test
    fun visionPrewarmCoordinatorHonorsHyperOsQuarantinePendingAndMidFlightChanges() {
        val unsafe = sun.misc.Unsafe::class.java.getDeclaredField("theUnsafe").apply {
            isAccessible = true
        }.get(null) as sun.misc.Unsafe
        val context = unsafe.allocateInstance(android.app.Application::class.java) as android.content.Context

        val bundled = ModelInfo.AVAILABLE_MODELS.first { it.expertsDirectory != null }
        val q = RuntimeBackendQuarantine()
        var currentRuntime: RuntimeCapabilities? = runtime(ramBytes = 16_000_000_000L, hyperOsDmaBufCapped = false)
        var probed = false
        var memAvail = 4L * gib
        var lowMem = false
        var ttsResident = false
        var requests = 0
        var beforeSync: () -> Unit = {}

        val coordinator = LlamaVisionPrewarmCoordinator(
            context = context,
            isDestroyed = { false },
            isNativeLoaded = { true },
            isNativeCallTimedOut = { false },
            isHexagonNpuMoe = { true },
            isLoadedModelMoe = { true },
            isLocalApiUserExposed = { false },
            hasDeferredVisionOnServer = { true },
            isVisionLoadedOnServer = { false },
            markVisionLoadedOnServer = {},
            isEngineReady = { true },
            prewarmTarget = { bundled },
            loopbackPort = { 8080 },
            loopbackToken = { "tok" },
            withLlmLease = { _, _, block ->
                beforeSync()
                block()
            },
            syncVisionTokenLimits = {},
            prewarmRequest = { _, _ ->
                requests++
                LocalServerChatClient.VisionPrewarmResult("loaded", true, 4L)
            },
            isImageStackActiveOrResident = { false },
            readMemoryAvailability = { memAvail to lowMem },
            dispatcher = Dispatchers.Unconfined,
            logDebug = {},
            logInfo = {},
            logWarn = { _, e -> throw e },
            logRuntime = {},
            runtimeCapabilitiesProvider = { currentRuntime },
            isBackendProbed = { probed },
            quarantine = q,
            isTtsStackResident = { ttsResident },
        )

        try {
            // 1. Probe PENDING -> skipped.
            coordinator.prewarmAsync("pending")
            assertEquals(0, requests)

            // 2. HyperOS DMA-BUF cap -> skipped.
            probed = true
            currentRuntime = runtime(ramBytes = 16_000_000_000L, hyperOsDmaBufCapped = true)
            coordinator.prewarmAsync("hyperos")
            assertEquals(0, requests)

            // 3. TTS resident -> skipped.
            currentRuntime = runtime(ramBytes = 16_000_000_000L, hyperOsDmaBufCapped = false)
            ttsResident = true
            coordinator.prewarmAsync("tts resident")
            assertEquals(0, requests)
            ttsResident = false

            // 4. Mid-flight quarantine during lease acquisition aborts BEFORE prewarmRequest!
            beforeSync = { q.quarantine(RuntimeBackendQuarantine.Backend.HEXAGON, "dsp_fatal_timeout_0xc") }
            coordinator.prewarmAsync("mid-flight quarantine")
            assertEquals(0, requests)
            assertFalse(coordinator.isInFlight())
            q.clearAll()
            beforeSync = {}

            // 5. Healthy non-HyperOS 16G -> prewarm runs cleanly.
            coordinator.prewarmAsync("healthy")
            assertEquals(1, requests)
        } finally {
            coordinator.shutdown()
        }
    }

    @Test
    fun localApiSettingsControllerMapsEveryArbitrationErrorCode() {
        assertEquals(
            R.string.model_activation_checking,
            LocalApiSettingsController.resolveLocalApiErrorRes(LlamaLocalApiCoordinator.LOCAL_API_ERR_CAPABILITY_PENDING),
        )
        assertEquals(
            R.string.model_activation_temporary,
            LocalApiSettingsController.resolveLocalApiErrorRes(LlamaLocalApiCoordinator.LOCAL_API_ERR_BACKEND_QUARANTINED),
        )
        assertEquals(
            R.string.model_activation_large_weights,
            LocalApiSettingsController.resolveLocalApiErrorRes(LlamaLocalApiCoordinator.LOCAL_API_ERR_MEMORY_CONSTRAINED),
        )
        assertEquals(
            R.string.chat_image_busy_conflict,
            LocalApiSettingsController.resolveLocalApiErrorRes(LlamaLocalApiCoordinator.LOCAL_API_ERR_PEER_STACK_BUSY),
        )
        assertNull(LocalApiSettingsController.resolveLocalApiErrorRes(-999))
    }

    @Test
    fun arbitratorSourceHasNoDuplicateRamThresholdsNoModelIdBranchingAndNoFilePersistence() {
        val source = locateRepoFile(
            "Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo/EngineCapabilityArbitrator.kt",
        ).readText(Charsets.UTF_8)
        val codeOnly = source
            .replace(Regex("/\\*[\\s\\S]*?\\*/"), "")
            .lineSequence()
            .filterNot { it.trimStart().startsWith("//") }
            .joinToString("\n")

        // Must never persist or mutate capability cache files.
        assertFalse(codeOnly.contains("java.io.File"))
        assertFalse(codeOnly.contains("SharedPreferences"))
        assertFalse(codeOnly.contains("FileOutputStream"))
        assertFalse(codeOnly.contains("writeText"))

        // Must never duplicate RamTier physical RAM byte breakpoints.
        for (literal in listOf("7_000_000_000", "11_000_000_000", "14_000_000_000", "20_000_000_000")) {
            assertFalse("Found duplicated RamTier literal $literal", codeOnly.contains(literal))
        }

        // Must never branch on hardcoded model ID prefixes.
        assertFalse(codeOnly.contains(".startsWith("))
        assertFalse(codeOnly.contains("voxcpm", ignoreCase = true))
        assertFalse(codeOnly.contains("qwen", ignoreCase = true))
        assertFalse(codeOnly.contains("minicpm", ignoreCase = true))
        assertFalse(codeOnly.contains("moss", ignoreCase = true))
    }

    private fun locateRepoFile(relativePath: String): File {
        var dir: File? = File(System.getProperty("user.dir") ?: ".").canonicalFile
        while (dir != null) {
            val candidate = File(dir, relativePath)
            if (candidate.exists()) return candidate
            dir = dir.parentFile
        }
        error("Could not locate $relativePath from ${System.getProperty("user.dir")}")
    }
}
