package com.mobiinfer.demo

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

class OmniDuplexSafetyAndArbitrationTest {

    private val gib = 1024L * 1024L * 1024L
    private val mib = 1024L * 1024L

    private fun duplexModel(): ModelInfo =
        requireNotNull(ModelInfo.findModelFor("minicpm-o-5_5-iq3-nl-g16", RuntimeBackend.NPU_HEXAGON))

    private fun readyHexagon(rawArch: Int = 81, selectedSkel: Int = rawArch) = BackendCapability(
        status = CapabilityStatus.READY,
        rawArch = rawArch,
        selectedSkel = selectedSkel,
        nHvx = 6,
        nHmx = 1,
        smokeOps = listOf("ADD_F32_64x64"),
    )

    private fun runtime(
        ramBytes: Long = 16_000_000_000L,
        hex: BackendCapability = readyHexagon(),
        activeBackend: RuntimeBackend = RuntimeBackend.NPU_HEXAGON,
        sdkInt: Int = 35,
        abi: String = "arm64-v8a",
        socModel: String = "SM8850",
        hyperOsDmaBufCapped: Boolean = false,
    ): RuntimeCapabilities {
        val profile = DeviceCapabilityProfile(
            schemaVersion = DeviceCapabilityProfile.SCHEMA_VERSION,
            source = "PROBED",
            cacheFingerprint = "test-fp",
            sdkInt = sdkInt,
            abi = abi,
            socModel = socModel,
            ramBytes = ramBytes,
            shippedSkels = listOf(73, 75, 79, 81, 85),
        ).withBackends(mapOf(ProbeBackend.HEXAGON to hex))
        return RuntimeCapabilities(
            profile = profile,
            enabledMask = CapabilityProbePolicy.readyMask(profile),
            activeBackend = activeBackend,
            temporaryFallback = false,
            retryHtpOnRestart = false,
            imageSkels = setOf(73, 75, 79, 81, 85),
            hyperOsDmaBufCapped = hyperOsDmaBufCapped,
        )
    }

    @Test
    fun omniMemoryPolicyHeadroomMatchesCppSsotAndEliminatesLegacy3798Drift() {
        assertEquals(1, EngineCapabilityArbitrator.OMNI_MEMORY_POLICY_VERSION)
        assertEquals(1450L, EngineCapabilityArbitrator.omniBorrowBaseHeadroomMiB(hasVision = false, hyperOsDmaBufCapped = false))
        assertEquals(2600L, EngineCapabilityArbitrator.omniBorrowBaseHeadroomMiB(hasVision = true, hyperOsDmaBufCapped = false))
        assertEquals(2048L, EngineCapabilityArbitrator.omniBorrowBaseHeadroomMiB(hasVision = false, hyperOsDmaBufCapped = true))
        assertEquals(3112L, EngineCapabilityArbitrator.omniBorrowBaseHeadroomMiB(hasVision = true, hyperOsDmaBufCapped = true))

        assertEquals(1770L, EngineCapabilityArbitrator.omniBorrowTotalHeadroomMiB(hasVision = false, hasDraft = true, hyperOsDmaBufCapped = false))
        assertEquals(2920L, EngineCapabilityArbitrator.omniBorrowTotalHeadroomMiB(hasVision = true, hasDraft = true, hyperOsDmaBufCapped = false))
        // HyperOS disables speculative draft cushion.
        assertEquals(2048L, EngineCapabilityArbitrator.omniBorrowTotalHeadroomMiB(hasVision = false, hasDraft = true, hyperOsDmaBufCapped = true))
        assertEquals(3112L, EngineCapabilityArbitrator.omniBorrowTotalHeadroomMiB(hasVision = true, hasDraft = true, hyperOsDmaBufCapped = true))

        // Previously Kotlin used 3798 MiB for video (~900 MiB above C++ 2600/2920 MiB).
        val at2600 = OmniVoiceSession.OmniInitException(availableMiB = 2600L, hasVision = true, hyperOsDmaBufCapped = false)
        assertEquals(2600L, at2600.requiredBorrowHeadroomMiB)
        assertFalse(at2600.underBorrowHeadroom)

        val at2599 = OmniVoiceSession.OmniInitException(availableMiB = 2599L, hasVision = true, hyperOsDmaBufCapped = false)
        assertTrue(at2599.underBorrowHeadroom)

        val hyperOsAt3000 = OmniVoiceSession.OmniInitException(availableMiB = 3000L, hasVision = true, hyperOsDmaBufCapped = true)
        assertEquals(3112L, hyperOsAt3000.requiredBorrowHeadroomMiB)
        assertTrue(hyperOsAt3000.underBorrowHeadroom)

        val hyperOsVoiceAt1800 = OmniVoiceSession.OmniInitException(availableMiB = 1800L, hasVision = false, hyperOsDmaBufCapped = true)
        assertEquals(2048L, hyperOsVoiceAt1800.requiredBorrowHeadroomMiB)
        assertTrue(hyperOsVoiceAt1800.underBorrowHeadroom)
    }

    @Test
    fun evaluateOmniDuplexEnforcesRamTiersHyperOsCapQuarantineAndCompatibility() {
        val model = duplexModel()
        val q = RuntimeBackendQuarantine()

        // 1. Unprobed -> PENDING.
        val pending = EngineCapabilityArbitrator.evaluateOmniDuplex(
            model = model,
            runtime = null,
            probed = false,
            sdkInt = 35,
            abi = "arm64-v8a",
            hasVision = true,
            duplexMode = true,
            memory = EngineCapabilityArbitrator.LiveMemorySignal(6 * gib, false),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.PENDING, pending.status)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.PROBE_PENDING, pending.primaryReason)

        // 2. Unsupported backend (CPU on duplex Hexagon model) -> hard REJECT.
        val cpuReject = EngineCapabilityArbitrator.evaluateOmniDuplex(
            model = model,
            runtime = runtime(activeBackend = RuntimeBackend.CPU),
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            hasVision = false,
            duplexMode = true,
            memory = EngineCapabilityArbitrator.LiveMemorySignal(6 * gib, false),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, cpuReject.status)
        assertTrue(cpuReject.hardBlocked)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.BACKEND_NOT_ADMITTED, cpuReject.primaryReason)

        // 3. Unsupported ABI -> hard REJECT.
        val abiReject = EngineCapabilityArbitrator.evaluateOmniDuplex(
            model = model,
            runtime = runtime(abi = "armeabi-v7a"),
            probed = true,
            sdkInt = 35,
            abi = "armeabi-v7a",
            hasVision = false,
            duplexMode = true,
            memory = EngineCapabilityArbitrator.LiveMemorySignal(6 * gib, false),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, abiReject.status)
        assertTrue(abiReject.hardBlocked)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.UNSUPPORTED_ABI, abiReject.primaryReason)

        // 4. <= 6 GB RAM tier -> hard REJECT.
        val ram6Reject = EngineCapabilityArbitrator.evaluateOmniDuplex(
            model = model,
            runtime = runtime(ramBytes = 6_000_000_000L),
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            hasVision = false,
            duplexMode = true,
            memory = EngineCapabilityArbitrator.LiveMemorySignal(4 * gib, false),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, ram6Reject.status)
        assertTrue(ram6Reject.hardBlocked)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.RAM_TIER_TOO_LOW, ram6Reject.primaryReason)

        // 5. VMEM NONE (v69 unsupported Hexagon arch) -> REJECT.
        val v69Reject = EngineCapabilityArbitrator.evaluateOmniDuplex(
            model = model,
            runtime = runtime(hex = readyHexagon(rawArch = 69, selectedSkel = 69)),
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            hasVision = false,
            duplexMode = true,
            memory = EngineCapabilityArbitrator.LiveMemorySignal(6 * gib, false),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, v69Reject.status)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.VMEM_TIER_NONE, v69Reject.primaryReason)

        // 6. HyperOS 1.5 GiB DMA-BUF cap: clamps VMEM to CONSTRAINED, sets 1536 MiB cap, raises live floor.
        val hyperOsRt = runtime(ramBytes = 16_000_000_000L, hyperOsDmaBufCapped = true)
        val hyperOsTooTight = EngineCapabilityArbitrator.evaluateOmniDuplex(
            model = model,
            runtime = hyperOsRt,
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            hasVision = true,
            duplexMode = true,
            memory = EngineCapabilityArbitrator.LiveMemorySignal(2900L * mib, false),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, hyperOsTooTight.status)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW, hyperOsTooTight.primaryReason)
        assertEquals(1536, hyperOsTooTight.memoryWindow.dmaBufHardCapMib)

        val hyperOsAdmit = EngineCapabilityArbitrator.evaluateOmniDuplex(
            model = model,
            runtime = hyperOsRt,
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            hasVision = true,
            duplexMode = true,
            memory = EngineCapabilityArbitrator.LiveMemorySignal(4 * gib, false),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT_DEGRADED, hyperOsAdmit.status)
        assertEquals(1536, hyperOsAdmit.memoryWindow.dmaBufHardCapMib)
        assertEquals(VmemTier.CONSTRAINED, hyperOsAdmit.memoryWindow.vmemTier)
        assertTrue(EngineCapabilityArbitrator.ArbitrationReason.HYPEROS_DMABUF_CAPPED in hyperOsAdmit.reasons)

        // HyperOS caps duplex video slices to 1 even for screen share / quick vision prompts.
        assertEquals(
            1,
            OmniVoiceSession.resolveDuplexMaxSliceNums(
                forceScreenShareFrames = true,
                isQuickVisionPrompt = true,
                hyperOsDmaBufCapped = true,
            ),
        )

        // 7. Hexagon quarantine -> REJECT(BACKEND_QUARANTINED).
        q.quarantine(RuntimeBackendQuarantine.Backend.HEXAGON, RuntimeBackendQuarantine.ReasonCodes.DMABUF_OOM)
        val quarantined = EngineCapabilityArbitrator.evaluateOmniDuplex(
            model = model,
            runtime = runtime(),
            probed = true,
            sdkInt = 35,
            abi = "arm64-v8a",
            hasVision = false,
            duplexMode = true,
            memory = EngineCapabilityArbitrator.LiveMemorySignal(6 * gib, false),
            quarantine = q,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.REJECT, quarantined.status)
        assertEquals(EngineCapabilityArbitrator.ArbitrationReason.BACKEND_QUARANTINED, quarantined.primaryReason)
    }

    @Test
    fun arbitrateOmniStartEvictsIdlePeersAndThrowsTypedExceptionsOnReject() = runBlocking {
        val model = duplexModel()
        val rt = runtime(ramBytes = 16_000_000_000L)
        val q = RuntimeBackendQuarantine()
        val faults = EngineCapabilityArbitrator.SessionFaultTracker()

        // Idle TTS + Image stacks are evicted, then admission succeeds.
        var stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(imageLoaded = true, ttsLoaded = true)
        val evicted = mutableListOf<Set<EngineCapabilityArbitrator.PeerStack>>()
        val admitted = OmniVoiceSession.arbitrateOmniStart(
            model = model,
            hasVision = true,
            duplexMode = true,
            allowBorrowResidentLlm = true,
            awaitCapabilities = { true to rt },
            sampleMemory = { EngineCapabilityArbitrator.LiveMemorySignal(6 * gib, false) },
            snapshotStacks = { stacks },
            evictIdlePeers = { targets ->
                evicted.add(targets)
                stacks = EngineCapabilityArbitrator.ActiveStacksSnapshot()
            },
            sdkInt = 35,
            abi = "arm64-v8a",
            quarantine = q,
            sessionFaults = faults,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT, admitted.status)
        assertEquals(1, evicted.size)
        assertEquals(
            setOf(EngineCapabilityArbitrator.PeerStack.IMAGE, EngineCapabilityArbitrator.PeerStack.TTS),
            evicted.single(),
        )
        assertNull(faults.activeFault(EngineCapabilityArbitrator.EngineKind.OMNI_DUPLEX))

        // Busy ImageEngine rejects with DualStackBusyException and records session fault.
        try {
            OmniVoiceSession.arbitrateOmniStart(
                model = model,
                hasVision = false,
                duplexMode = true,
                allowBorrowResidentLlm = true,
                awaitCapabilities = { true to rt },
                sampleMemory = { EngineCapabilityArbitrator.LiveMemorySignal(6 * gib, false) },
                snapshotStacks = { EngineCapabilityArbitrator.ActiveStacksSnapshot(imageBusy = true) },
                evictIdlePeers = {},
                sdkInt = 35,
                abi = "arm64-v8a",
                quarantine = q,
                sessionFaults = faults,
            )
            fail("Expected DualStackBusyException")
        } catch (e: DualStackBusyException) {
            assertEquals(DualStackBusyException.Reason.IMAGE_GENERATION_ACTIVE, e.reason)
            assertNotNull(faults.activeFault(EngineCapabilityArbitrator.EngineKind.OMNI_DUPLEX))
        }

        // Low live MemAvailable rejects with unified OmniInitException.
        try {
            OmniVoiceSession.arbitrateOmniStart(
                model = model,
                hasVision = true,
                duplexMode = true,
                allowBorrowResidentLlm = false,
                awaitCapabilities = { true to rt },
                sampleMemory = { EngineCapabilityArbitrator.LiveMemorySignal(2000L * mib, false) },
                snapshotStacks = { EngineCapabilityArbitrator.ActiveStacksSnapshot() },
                evictIdlePeers = {},
                sdkInt = 35,
                abi = "arm64-v8a",
                quarantine = q,
                sessionFaults = faults,
            )
            fail("Expected OmniInitException")
        } catch (e: OmniVoiceSession.OmniInitException) {
            assertEquals(2000L, e.availableMiB)
            assertTrue(e.underBorrowHeadroom)
            assertEquals(2600L, e.requiredBorrowHeadroomMiB)
        }

        // Regression C1 (atomic + bounded multi-round eviction under lowMemory=true):
        // With imageLoaded=true, llmLoaded=true, lowMemory=true, allowBorrowResidentLlm=true,
        // evaluateOmniDuplex merges IMAGE + LLM into one atomic eviction batch and admits once RAM recovers.
        var lowMemStacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(imageLoaded = true, llmLoaded = true)
        var lowMemSignal = EngineCapabilityArbitrator.LiveMemorySignal(2000L * mib, lowMemory = true)
        val c1Evicted = mutableListOf<Set<EngineCapabilityArbitrator.PeerStack>>()
        val c1Admitted = OmniVoiceSession.arbitrateOmniStart(
            model = model,
            hasVision = true,
            duplexMode = true,
            allowBorrowResidentLlm = true,
            awaitCapabilities = { true to rt },
            sampleMemory = { lowMemSignal },
            snapshotStacks = { lowMemStacks },
            evictIdlePeers = { targets ->
                c1Evicted.add(targets)
                lowMemStacks = lowMemStacks.copy(
                    imageLoaded = lowMemStacks.imageLoaded && EngineCapabilityArbitrator.PeerStack.IMAGE !in targets,
                    llmLoaded = lowMemStacks.llmLoaded && EngineCapabilityArbitrator.PeerStack.LLM !in targets,
                )
                if (!lowMemStacks.imageLoaded && !lowMemStacks.llmLoaded) {
                    lowMemSignal = EngineCapabilityArbitrator.LiveMemorySignal(6 * gib, lowMemory = false)
                }
            },
            sdkInt = 35,
            abi = "arm64-v8a",
            quarantine = q,
            sessionFaults = faults,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT, c1Admitted.status)
        assertEquals(
            setOf(EngineCapabilityArbitrator.PeerStack.IMAGE, EngineCapabilityArbitrator.PeerStack.LLM),
            c1Evicted.flatten().toSet(),
        )

        // Sequential two-round eviction: IMAGE evicted in round 1, then OS enters lowMemory with idle LLM in round 2.
        var seqStacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(imageLoaded = true, llmLoaded = true)
        var seqMem = EngineCapabilityArbitrator.LiveMemorySignal(6 * gib, lowMemory = false)
        val seqEvicted = mutableListOf<Set<EngineCapabilityArbitrator.PeerStack>>()
        val seqAdmitted = OmniVoiceSession.arbitrateOmniStart(
            model = model,
            hasVision = false,
            duplexMode = true,
            allowBorrowResidentLlm = true,
            awaitCapabilities = { true to rt },
            sampleMemory = { seqMem },
            snapshotStacks = { seqStacks },
            evictIdlePeers = { targets ->
                seqEvicted.add(targets)
                if (EngineCapabilityArbitrator.PeerStack.IMAGE in targets) {
                    seqStacks = seqStacks.copy(imageLoaded = false)
                    seqMem = EngineCapabilityArbitrator.LiveMemorySignal(1200L * mib, lowMemory = true)
                }
                if (EngineCapabilityArbitrator.PeerStack.LLM in targets) {
                    seqStacks = seqStacks.copy(llmLoaded = false)
                    seqMem = EngineCapabilityArbitrator.LiveMemorySignal(6 * gib, lowMemory = false)
                }
            },
            sdkInt = 35,
            abi = "arm64-v8a",
            quarantine = q,
            sessionFaults = faults,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT, seqAdmitted.status)
        assertEquals(2, seqEvicted.size)
        assertEquals(setOf(EngineCapabilityArbitrator.PeerStack.IMAGE), seqEvicted[0])
        assertEquals(setOf(EngineCapabilityArbitrator.PeerStack.LLM), seqEvicted[1])

        // Regression C4 (mid-call vision upgrade / in-sheet duplex upgrade):
        // Idle TTS peer must be evicted AND live memory redline re-evaluated; if RAM stays below
        // 2600 MiB (or HyperOS 3112 MiB), upgrade MUST reject instead of bypassing via isPermitted.
        var upgradeStacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true, llmBusy = true, ttsLoaded = true)
        val upgradeEvicted = mutableListOf<Set<EngineCapabilityArbitrator.PeerStack>>()
        try {
            OmniVoiceSession.arbitrateInSessionUpgrade(
                model = model,
                hasVision = true,
                duplexMode = true,
                awaitCapabilities = { true to rt },
                sampleMemory = { EngineCapabilityArbitrator.LiveMemorySignal(1800L * mib, lowMemory = false) },
                snapshotStacks = { upgradeStacks },
                evictIdlePeers = { targets ->
                    upgradeEvicted.add(targets)
                    if (EngineCapabilityArbitrator.PeerStack.TTS in targets) {
                        upgradeStacks = upgradeStacks.copy(ttsLoaded = false)
                    }
                },
                sdkInt = 35,
                abi = "arm64-v8a",
                quarantine = q,
                sessionFaults = faults,
            )
            fail("Expected OmniInitException after evicting idle TTS when RAM remains below 2600 MiB")
        } catch (e: OmniVoiceSession.OmniInitException) {
            assertEquals(listOf(setOf(EngineCapabilityArbitrator.PeerStack.TTS)), upgradeEvicted)
            assertEquals(1800L, e.availableMiB)
            assertEquals(2600L, e.requiredBorrowHeadroomMiB)
        }

        // Same mid-call upgrade on HyperOS at 2900 MiB (above standard 2600 MiB, below HyperOS 3112 MiB) -> REJECT.
        val hyperOsRt = runtime(ramBytes = 16_000_000_000L, hyperOsDmaBufCapped = true)
        try {
            OmniVoiceSession.arbitrateInSessionUpgrade(
                model = model,
                hasVision = true,
                duplexMode = true,
                awaitCapabilities = { true to hyperOsRt },
                sampleMemory = { EngineCapabilityArbitrator.LiveMemorySignal(2900L * mib, lowMemory = false) },
                snapshotStacks = { EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true, llmBusy = true) },
                evictIdlePeers = {},
                sdkInt = 35,
                abi = "arm64-v8a",
                quarantine = q,
                sessionFaults = faults,
            )
            fail("Expected OmniInitException under HyperOS 3112 MiB video redline")
        } catch (e: OmniVoiceSession.OmniInitException) {
            assertTrue(e.hyperOsDmaBufCapped)
            assertEquals(3112L, e.requiredBorrowHeadroomMiB)
        }

        // When evicting idle TTS restores live RAM to 4 GiB, mid-call upgrade succeeds cleanly.
        var okUpgradeStacks = EngineCapabilityArbitrator.ActiveStacksSnapshot(llmLoaded = true, llmBusy = true, ttsLoaded = true)
        var okUpgradeMem = EngineCapabilityArbitrator.LiveMemorySignal(2000L * mib, lowMemory = false)
        val okUpgradeEvicted = mutableListOf<Set<EngineCapabilityArbitrator.PeerStack>>()
        val okUpgrade = OmniVoiceSession.arbitrateInSessionUpgrade(
            model = model,
            hasVision = true,
            duplexMode = true,
            awaitCapabilities = { true to rt },
            sampleMemory = { okUpgradeMem },
            snapshotStacks = { okUpgradeStacks },
            evictIdlePeers = { targets ->
                okUpgradeEvicted.add(targets)
                if (EngineCapabilityArbitrator.PeerStack.TTS in targets) {
                    okUpgradeStacks = okUpgradeStacks.copy(ttsLoaded = false)
                    okUpgradeMem = EngineCapabilityArbitrator.LiveMemorySignal(4 * gib, lowMemory = false)
                }
            },
            sdkInt = 35,
            abi = "arm64-v8a",
            quarantine = q,
            sessionFaults = faults,
        )
        assertEquals(EngineCapabilityArbitrator.DecisionStatus.ADMIT, okUpgrade.status)
        assertEquals(listOf(setOf(EngineCapabilityArbitrator.PeerStack.TTS)), okUpgradeEvicted)
    }

    @Test
    fun omniEnginePassesPromptCacheAndHyperOsExplicitlyWithoutTouchingEnv() {
        val capturedPromptCaches = mutableListOf<String>()
        val capturedHyperOsFlags = mutableListOf<Boolean>()
        val nextHandle = AtomicInteger(100)
        val bridge = object : OmniEngine.NativeBridge {
            override fun init(
                modelDir: String,
                llmPath: String,
                visionPath: String,
                audioPath: String,
                ttsPath: String,
                expertsDir: String,
                useTts: Boolean,
                duplexMode: Boolean,
                nCtx: Int,
                nThreads: Int,
                cacheDir: String,
                isolateDraftSearch: Boolean,
                promptCache: String,
                hyperOsDmaBufCapped: Boolean,
            ): Long {
                capturedPromptCaches.add(promptCache)
                capturedHyperOsFlags.add(hyperOsDmaBufCapped)
                return if (llmPath == "fail") 0L else nextHandle.incrementAndGet().toLong()
            }
        }
        val engine = OmniEngine(bridge)
        val envBefore = System.getenv("OMNI_T2W_PROMPT_CACHE")

        // 1. Null promptCache -> explicit empty string, HyperOS=false.
        assertTrue(
            engine.init(
                modelDir = "/models",
                llmPath = "/models/llm.gguf",
                audioPath = "/models/audio.gguf",
                promptCache = null,
                hyperOsDmaBufCapped = false,
            ),
        )
        assertTrue(engine.isInitialized)

        // 2. Non-empty promptCache -> passed directly, HyperOS=true, zero env mutation.
        assertTrue(
            engine.init(
                modelDir = "/models",
                llmPath = "/models/llm.gguf",
                audioPath = "/models/audio.gguf",
                promptCache = "/cache/prompt_cache-nt3-male.gguf",
                hyperOsDmaBufCapped = true,
            ),
        )

        // 3. Init failure returns false without publishing stale handle; subsequent retry succeeds.
        assertFalse(
            engine.init(
                modelDir = "/models",
                llmPath = "fail",
                audioPath = "/models/audio.gguf",
                promptCache = "/cache/retry.gguf",
                hyperOsDmaBufCapped = false,
            ),
        )
        assertFalse(engine.isInitialized)
        assertTrue(
            engine.init(
                modelDir = "/models",
                llmPath = "/models/llm.gguf",
                audioPath = "/models/audio.gguf",
                promptCache = "",
                hyperOsDmaBufCapped = false,
            ),
        )
        assertTrue(engine.isInitialized)
        engine.close()
        assertFalse(engine.isInitialized)

        assertEquals(
            listOf("", "/cache/prompt_cache-nt3-male.gguf", "/cache/retry.gguf", ""),
            capturedPromptCaches,
        )
        assertEquals(listOf(false, true, false, false), capturedHyperOsFlags)
        assertEquals(envBefore, System.getenv("OMNI_T2W_PROMPT_CACHE"))
    }

    @Test
    fun omniEngineRwLockSerializesDuplexBargeInAgainstDuplexEndAndRelease() {
        val activeReaders = AtomicInteger(0)
        val activeWriters = AtomicInteger(0)
        val violations = AtomicInteger(0)
        val freedHandles = java.util.concurrent.ConcurrentHashMap.newKeySet<Long>()
        val handleSeq = AtomicInteger(1)

        val bridge = object : OmniEngine.NativeBridge {
            override fun init(
                modelDir: String,
                llmPath: String,
                visionPath: String,
                audioPath: String,
                ttsPath: String,
                expertsDir: String,
                useTts: Boolean,
                duplexMode: Boolean,
                nCtx: Int,
                nThreads: Int,
                cacheDir: String,
                isolateDraftSearch: Boolean,
                promptCache: String,
                hyperOsDmaBufCapped: Boolean,
            ): Long = handleSeq.incrementAndGet().toLong()

            override fun duplexBargeIn(handle: Long): Long {
                if (handle in freedHandles) violations.incrementAndGet()
                activeReaders.incrementAndGet()
                try {
                    if (activeWriters.get() != 0 || handle in freedHandles) {
                        violations.incrementAndGet()
                    }
                    Thread.yield()
                    return handle
                } finally {
                    activeReaders.decrementAndGet()
                }
            }

            override fun duplexEnd(handle: Long): Boolean {
                if (handle in freedHandles) violations.incrementAndGet()
                val w = activeWriters.incrementAndGet()
                try {
                    if (w != 1 || activeReaders.get() != 0 || handle in freedHandles) {
                        violations.incrementAndGet()
                    }
                    Thread.yield()
                    return true
                } finally {
                    activeWriters.decrementAndGet()
                }
            }

            override fun free(handle: Long) {
                val w = activeWriters.incrementAndGet()
                try {
                    if (w != 1 || activeReaders.get() != 0) {
                        violations.incrementAndGet()
                    }
                    freedHandles.add(handle)
                } finally {
                    activeWriters.decrementAndGet()
                }
            }
        }

        val engine = OmniEngine(bridge)
        repeat(60) {
            assertTrue(
                engine.init(
                    modelDir = "/models",
                    llmPath = "/models/llm.gguf",
                    audioPath = "/models/audio.gguf",
                    duplexMode = true,
                    hyperOsDmaBufCapped = false,
                ),
            )
            val start = CountDownLatch(1)
            val threads = (0 until 4).map { idx ->
                Thread {
                    start.await(2, TimeUnit.SECONDS)
                    repeat(40) {
                        if (idx < 3) {
                            engine.duplexBargeIn()
                        } else {
                            engine.duplexEnd()
                        }
                    }
                }
            } + Thread {
                start.await(2, TimeUnit.SECONDS)
                Thread.yield()
                engine.release()
            }
            threads.forEach { it.start() }
            start.countDown()
            threads.forEach { it.join(5_000) }
            assertEquals(-1L, engine.duplexBargeIn())
        }
        assertEquals(0, violations.get())
    }

    @Test
    fun omniVoiceSessionStopUsesOwnedSupervisorScopeAndCancelsOnClose() {
        val stopped = CountDownLatch(1)
        val stopCalls = AtomicInteger(0)
        val bridge = object : OmniEngine.NativeBridge {
            override fun init(
                modelDir: String,
                llmPath: String,
                visionPath: String,
                audioPath: String,
                ttsPath: String,
                expertsDir: String,
                useTts: Boolean,
                duplexMode: Boolean,
                nCtx: Int,
                nThreads: Int,
                cacheDir: String,
                isolateDraftSearch: Boolean,
                promptCache: String,
                hyperOsDmaBufCapped: Boolean,
            ): Long = 42L

            override fun requestStop(handle: Long) {
                stopCalls.incrementAndGet()
                stopped.countDown()
            }
        }
        val engine = OmniEngine(bridge)
        assertTrue(engine.init("/m", "/m/llm.gguf", audioPath = "/m/a.gguf", hyperOsDmaBufCapped = false))

        val session = OmniVoiceSession(stopDispatcher = Dispatchers.Default)
        assertTrue(session.isSessionScopeActive)
        session.attachActiveEngineForTest(engine)
        session.stop()
        assertTrue("stop() must dispatch engine.requestStop()", stopped.await(3, TimeUnit.SECONDS))
        assertEquals(1, stopCalls.get())

        session.closeSessionScope()
        assertFalse(session.isSessionScopeActive)

        // Idle session stop cancels the owned SupervisorJob immediately.
        val idleSession = OmniVoiceSession(stopDispatcher = Dispatchers.Default)
        assertTrue(idleSession.isSessionScopeActive)
        idleSession.stop()
        assertFalse(idleSession.isSessionScopeActive)
        engine.close()
    }

    @Test
    fun playbackQueueAndPerfSnapshotQueueEnforceHardCapacityBounds() {
        // 1. PlaybackQueue enforces packet count + frame count caps while preserving isFinal marker.
        val playbackQueue = OmniVoiceSession.PlaybackQueue(capacity = 2, maxQueuedFrames = 10L)
        val gen = playbackQueue.current()
        assertTrue(playbackQueue.offer(gen, FloatArray(6) { 0.1f }, 24_000, isFinal = false))
        assertEquals(6L, playbackQueue.queuedFrames(gen))
        // Exceeds maxQueuedFrames (6 + 5 > 10) -> rejected cleanly, dropped incremented.
        assertFalse(playbackQueue.offer(gen, FloatArray(5) { 0.2f }, 24_000, isFinal = false))
        assertEquals(1, gen.dropped.get())
        assertEquals(6L, playbackQueue.queuedFrames(gen))
        // Final marker over frame budget still delivers empty isFinal marker!
        assertTrue(playbackQueue.offer(gen, FloatArray(5) { 0.3f }, 24_000, isFinal = true))
        assertEquals(2, gen.dropped.get())
        val first = checkNotNull(playbackQueue.poll(gen))
        assertEquals(6, first.samples.size)
        val second = checkNotNull(playbackQueue.poll(gen))
        assertTrue(second.isFinal && second.samples.isEmpty())
        assertEquals(0L, playbackQueue.queuedFrames(gen))

        // Regression C2: 4 concurrent producers against tight maxQueuedFrames=10L must NEVER exceed cap.
        val tightQueue = OmniVoiceSession.PlaybackQueue(capacity = 16, maxQueuedFrames = 10L)
        val tightGen = tightQueue.current()
        val maxObservedFrames = java.util.concurrent.atomic.AtomicLong(0L)
        val c2Start = CountDownLatch(1)
        val c2Producers = (0 until 4).map {
            Thread {
                c2Start.await(2, TimeUnit.SECONDS)
                repeat(200) { idx ->
                    tightQueue.offer(tightGen, FloatArray(6) { 0.1f }, 24_000, isFinal = idx == 199)
                    val curFrames = tightQueue.queuedFrames(tightGen)
                    maxObservedFrames.accumulateAndGet(curFrames, ::maxOf)
                }
            }
        }
        c2Producers.forEach { it.start() }
        c2Start.countDown()
        c2Producers.forEach { it.join(5_000) }
        assertTrue(
            "queuedFrames exceeded hard cap 10L: maxObserved=${maxObservedFrames.get()}",
            maxObservedFrames.get() <= 10L,
        )
        assertTrue(tightQueue.queuedFrames(tightGen) <= 10L)
        assertTrue(tightGen.packets.size <= 17)
        while (tightQueue.poll(tightGen) != null) Unit
        assertEquals(0L, tightQueue.queuedFrames(tightGen))

        // Concurrent PlaybackQueue stress test: neither packet cap nor frame cap is ever exceeded.
        val stressQueue = OmniVoiceSession.PlaybackQueue(capacity = 4, maxQueuedFrames = 96L)
        val stressGen = stressQueue.current()
        val overflowObserved = AtomicBoolean(false)
        val start = CountDownLatch(1)
        val producers = (0 until 4).map {
            Thread {
                start.await(2, TimeUnit.SECONDS)
                repeat(200) { idx ->
                    stressQueue.offer(stressGen, FloatArray(32) { 0.05f }, 24_000, isFinal = idx % 20 == 0)
                    if (stressGen.packets.size > 5 || stressQueue.queuedFrames(stressGen) > 96L) {
                        overflowObserved.set(true)
                    }
                }
            }
        }
        val consumer = Thread {
            start.await(2, TimeUnit.SECONDS)
            repeat(600) {
                stressQueue.poll(stressGen)
                if (stressGen.packets.size > 5 || stressQueue.queuedFrames(stressGen) > 96L) {
                    overflowObserved.set(true)
                }
            }
        }
        producers.forEach { it.start() }
        consumer.start()
        start.countDown()
        producers.forEach { it.join(5_000) }
        consumer.join(5_000)
        assertFalse(overflowObserved.get())
        while (stressQueue.poll(stressGen) != null) Unit
        assertEquals(0L, stressQueue.queuedFrames(stressGen))

        // 2. BoundedPerfSnapshotQueue enforces drop-oldest FIFO cap under concurrent offers.
        val perfQueue = OmniVideoCallController.BoundedPerfSnapshotQueue(maxCapacity = 4)
        for (i in 1..10) {
            perfQueue.offer("snap-$i" to i)
        }
        assertEquals(4, perfQueue.size)
        assertEquals(6, perfQueue.droppedCount)
        assertEquals(listOf("snap-7" to 7, "snap-8" to 8, "snap-9" to 9, "snap-10" to 10), perfQueue.toList())

        val concurrentPerf = OmniVideoCallController.BoundedPerfSnapshotQueue(maxCapacity = 8)
        val cStart = CountDownLatch(1)
        val cErr = AtomicReference<Throwable?>(null)
        val cThreads = (0 until 6).map { tid ->
            Thread {
                try {
                    cStart.await(2, TimeUnit.SECONDS)
                    repeat(150) { i ->
                        concurrentPerf.offer("t$tid-$i" to i)
                        if (concurrentPerf.toList().size > 8) {
                            error("BoundedPerfSnapshotQueue exceeded maxCapacity")
                        }
                    }
                } catch (t: Throwable) {
                    cErr.compareAndSet(null, t)
                }
            }
        }
        cThreads.forEach { it.start() }
        cStart.countDown()
        cThreads.forEach { it.join(5_000) }
        assertNull(cErr.get())
        assertEquals(8, concurrentPerf.size)
        assertEquals(6 * 150 - 8, concurrentPerf.droppedCount)
    }

    @Test
    fun sourceGuardsConfirmZeroOsSetenvZeroZeroMemAvailableAndZeroUnboundedQueues() {
        val candidates = listOf(
            File("src/main/java/com/mobiinfer/demo"),
            File("app/src/main/java/com/mobiinfer/demo"),
            File("Android-App/MobiInfer-Android/app/src/main/java/com/mobiinfer/demo"),
        )
        val srcDir = checkNotNull(candidates.firstOrNull { it.isDirectory }) {
            "Could not locate com.mobiinfer.demo source directory from ${File(".").absolutePath}"
        }
        val omniEngineSrc = File(srcDir, "OmniEngine.kt").readText()
        assertFalse("OmniEngine must not call Os.setenv", omniEngineSrc.contains("Os.setenv"))
        assertFalse("OmniEngine must not call Os.unsetenv", omniEngineSrc.contains("Os.unsetenv"))

        val voiceSessionSrc = File(srcDir, "OmniVoiceSession.kt").readText()
        assertFalse("OmniVoiceSession must not pass memAvailableBytes = { 0L }", voiceSessionSrc.contains("memAvailableBytes = { 0L }"))
        assertFalse("OmniVoiceSession must not spawn unowned CoroutineScope(Dispatchers.IO)", voiceSessionSrc.contains("CoroutineScope(Dispatchers.IO)"))
        assertFalse("OmniVoiceSession must not use unbounded ConcurrentLinkedQueue", voiceSessionSrc.contains("ConcurrentLinkedQueue"))

        val videoCallSrc = File(srcDir, "OmniVideoCallController.kt").readText()
        assertFalse("OmniVideoCallController must not use unbounded ConcurrentLinkedQueue", videoCallSrc.contains("ConcurrentLinkedQueue"))
        assertFalse("OmniVideoCallController must not bypass EVICT_IDLE_PEER_FIRST via isPermitted", videoCallSrc.contains("decision.isPermitted"))
        assertTrue("OmniVideoCallController must use arbitrateInSessionUpgrade for mid-call camera upgrade", videoCallSrc.contains("arbitrateInSessionUpgrade"))
        assertTrue("OmniVoiceSession must re-arbitrate in-sheet Command.Duplex upgrades", voiceSessionSrc.contains("arbitrateInSessionUpgrade("))
    }
}
