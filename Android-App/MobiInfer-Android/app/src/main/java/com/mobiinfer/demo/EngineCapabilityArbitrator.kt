package com.mobiinfer.demo

import android.content.Context
import com.mobiinfer.demo.capability.CompatibilityReasonCode
import com.mobiinfer.demo.capability.CompatibilityStatus
import com.mobiinfer.demo.capability.ModelCapabilitySpec
import com.mobiinfer.demo.imagegen.MemoryBudget
import kotlinx.coroutines.withTimeoutOrNull

/**
 * Unified multi-engine capability, memory-window, and HyperOS DMA-BUF
 * arbitrator covering TTS (VoxCPM / VoxCPM2), deferred VLM (`mmproj`)
 * prewarming, ImageGen, and the embedded Local API server (`server-android` /
 * loopback + LAN).
 *
 * Design invariants:
 * - Never duplicates physical RAM tier breakpoints: every physical RAM tier
 *   classification delegates exclusively to [RamTier] and [VmemTier].
 * - Never branches on model ID string prefixes; arbitration operates purely on
 *   [EngineKind], [RuntimeCapabilities], [DeviceCapabilityProfile],
 *   [ActiveStacksSnapshot], [LiveMemorySignal], and session-scoped
 *   [RuntimeBackendQuarantine].
 * - Keeps all session quarantine and fault records strictly in process memory
 *   and NEVER mutates persistent `no_backup/capability/{tier0,tier1}.json`.
 */
internal object EngineCapabilityArbitrator {

    /** Xiaomi HyperOS per-process DMA-BUF kill ceiling (1.5 GiB). */
    const val HYPEROS_DMABUF_HARD_CAP_MIB: Int = 1536

    /** Minimum live MemAvailable headroom for loading CPU-native TTS on unconstrained devices. */
    const val TTS_MIN_AVAIL_RAM_BYTES: Long = 1536L * 1024L * 1024L

    /** Stricter live MemAvailable headroom for TTS under HyperOS DMA-BUF cap or constrained RAM tier. */
    const val TTS_CONSTRAINED_MIN_AVAIL_RAM_BYTES: Long = 2048L * 1024L * 1024L

    /** OS + runtime scratch reserve added on top of known TTS GGUF footprint bytes. */
    const val TTS_SYSTEM_RESERVE_BYTES: Long = 768L * 1024L * 1024L

    /** Minimum live MemAvailable required to keep an idle peer stack resident alongside TTS. */
    const val TTS_COEXISTENCE_MIN_AVAIL_RAM_BYTES: Long =
        MemoryBudget.MIN_FREE_FOR_DENSE_LLM_WITH_WARM_IMAGE_BYTES

    /** Minimum live MemAvailable for opportunistic `mmproj` prewarm when VMEM is constrained. */
    const val VISION_PREWARM_CONSTRAINED_MIN_AVAIL_BYTES: Long = 2048L * 1024L * 1024L

    /** Minimum live MemAvailable headroom when exposing the embedded Local API externally. */
    const val LOCAL_SERVER_MIN_AVAIL_RAM_BYTES: Long = 768L * 1024L * 1024L

    /** Stricter live MemAvailable headroom for Local API exposure on HyperOS-capped devices. */
    const val LOCAL_SERVER_HYPEROS_MIN_AVAIL_RAM_BYTES: Long = 1024L * 1024L * 1024L

    /** Minimum live MemAvailable required to run ImageGen even when no peer stack is loaded. */
    const val IMAGE_SOLO_MIN_AVAIL_RAM_BYTES: Long = MemoryBudget.IMAGE_SYSTEM_RESERVE_BYTES

    /**
     * Single source of truth for MiniCPM-o Omni memory headroom and HyperOS DMA-BUF
     * policy. Must stay 1-to-1 with `tools/omni/omni-impl.h::kOmni*`.
     */
    const val OMNI_MEMORY_POLICY_VERSION: Int = 1
    const val OMNI_AUDIO_BORROW_HEADROOM_MIB: Long = 1450L
    const val OMNI_VIDEO_BORROW_HEADROOM_MIB: Long = 2600L
    const val OMNI_DSPARK_HEADROOM_MIB: Long = 320L
    const val OMNI_HYPEROS_BORROW_CUSHION_MIB: Long = 512L
    const val OMNI_HYPEROS_VOICE_MIN_AVAIL_MIB: Long = 2048L
    const val OMNI_STANDALONE_DSPARK_MIN_AVAIL_MIB: Long = 5200L
    const val OMNI_DUPLEX_HIGH_HEADROOM_MIN_AVAIL_MIB: Long = 7000L

    /** Unified base MemAvailable headroom (MiB) mirrored 1-to-1 with `omni_borrow_base_headroom_mib`. */
    fun omniBorrowBaseHeadroomMiB(
        hasVision: Boolean,
        hyperOsDmaBufCapped: Boolean = false,
    ): Long = if (!hyperOsDmaBufCapped) {
        if (hasVision) OMNI_VIDEO_BORROW_HEADROOM_MIB else OMNI_AUDIO_BORROW_HEADROOM_MIB
    } else if (hasVision) {
        OMNI_VIDEO_BORROW_HEADROOM_MIB + OMNI_HYPEROS_BORROW_CUSHION_MIB
    } else {
        maxOf(OMNI_AUDIO_BORROW_HEADROOM_MIB, OMNI_HYPEROS_VOICE_MIN_AVAIL_MIB)
    }

    /** Unified total borrow headroom (MiB) mirrored 1-to-1 with `omni_borrow_total_headroom_mib`. */
    fun omniBorrowTotalHeadroomMiB(
        hasVision: Boolean,
        hasDraft: Boolean,
        hyperOsDmaBufCapped: Boolean = false,
    ): Long = omniBorrowBaseHeadroomMiB(hasVision, hyperOsDmaBufCapped) +
        if (hasDraft && !hyperOsDmaBufCapped) OMNI_DSPARK_HEADROOM_MIB else 0L

    /** Bounded wait budget when a cold caller awaits Tier 1 capability probing. */
    const val PROBE_AWAIT_TIMEOUT_MS: Long = 30_000L

    private const val REQUIRED_ABI = "arm64-v8a"

    enum class EngineKind(val wireName: String) {
        TTS("TTS"),
        VLM_PREWARM("VLM_PREWARM"),
        IMAGE_GEN("IMAGE_GEN"),
        LOCAL_SERVER("LOCAL_SERVER"),
        OMNI_DUPLEX("OMNI_DUPLEX"),
    }

    enum class PeerStack(val wireName: String) {
        LLM("LLM"),
        IMAGE("IMAGE"),
        TTS("TTS"),
    }

    enum class DecisionStatus {
        /** Safe to proceed immediately without peer eviction or degradation. */
        ADMIT,

        /** Permitted under a constrained memory/DMA-BUF/VMEM window or pending sibling probe. */
        ADMIT_DEGRADED,

        /** One or more idle peer engine stacks must be released before proceeding. */
        EVICT_IDLE_PEER_FIRST,

        /** Backend capability probing has not completed yet; defer without permanent failure. */
        PENDING,

        /** Rejected deterministically due to hard platform gate, quarantine, busy peer, or low memory. */
        REJECT,
    }

    enum class ArbitrationReason(val wireCode: String) {
        PROBE_PENDING("probe_pending"),
        RUNTIME_UNAVAILABLE("runtime_unavailable"),
        UNSUPPORTED_ABI("unsupported_abi"),
        SDK_TOO_LOW("sdk_too_low"),
        BACKEND_QUARANTINED("backend_quarantined"),
        BACKEND_NOT_ADMITTED("backend_not_admitted"),
        IMAGE_SKEL_MISSING("image_skel_missing"),
        VMEM_TIER_NONE("vmem_tier_none"),
        VMEM_CONSTRAINED("vmem_constrained"),
        HYPEROS_DMABUF_CAPPED("hyperos_dmabuf_capped"),
        RAM_TIER_TOO_LOW("ram_tier_too_low"),
        RAM_TIER_CONSTRAINED("ram_tier_constrained"),
        OS_LOW_MEMORY("os_low_memory"),
        AVAILABLE_RAM_BELOW_WINDOW("available_ram_below_window"),
        PEER_LLM_BUSY("peer_llm_busy"),
        PEER_IMAGE_BUSY("peer_image_busy"),
        PEER_TTS_BUSY("peer_tts_busy"),
        EVICT_IDLE_LLM_REQUIRED("evict_idle_llm_required"),
        EVICT_IDLE_IMAGE_REQUIRED("evict_idle_image_required"),
        EVICT_IDLE_TTS_REQUIRED("evict_idle_tts_required"),
        LAN_EXPOSURE_CONSTRAINED("lan_exposure_constrained"),
    }

    /** Ephemeral live memory telemetry; never persisted to capability cache files. */
    data class LiveMemorySignal(
        val availableRamBytes: Long = -1L,
        val lowMemory: Boolean = false,
    ) {
        companion object {
            val UNKNOWN = LiveMemorySignal(availableRamBytes = -1L, lowMemory = false)
        }
    }

    /** Snapshot of process-wide resident and actively executing engine stacks. */
    data class ActiveStacksSnapshot(
        val llmLoaded: Boolean = false,
        val llmBusy: Boolean = false,
        val llmIsMoe: Boolean = false,
        val llmLocalApiExposed: Boolean = false,
        val imageLoaded: Boolean = false,
        val imageBusy: Boolean = false,
        val ttsLoaded: Boolean = false,
        val ttsBusy: Boolean = false,
    )

    /** Explicit memory and HyperOS DMA-BUF budget computed from [RamTier] and [VmemTier]. */
    data class MemoryWindowPolicy(
        val ramTier: RamTier,
        val vmemTier: VmemTier,
        val hyperOsDmaBufCapped: Boolean,
        val lowMemory: Boolean,
        val dmaBufHardCapMib: Int?,
        val minAvailableRamBytes: Long,
        val allowPeerCoexistence: Boolean,
        val sessionPolicy: VmemTier.SessionPolicy? = null,
    )

    /** Deterministic outcome returned by every engine arbitration entry point. */
    data class ArbitrationDecision(
        val engine: EngineKind,
        val status: DecisionStatus,
        val reasons: List<ArbitrationReason> = emptyList(),
        val evictTargets: Set<PeerStack> = emptySet(),
        val memoryWindow: MemoryWindowPolicy,
        val imagePolicy: ImageRuntimePolicy? = null,
        val hardBlocked: Boolean = false,
    ) {
        val isPermitted: Boolean
            get() = status == DecisionStatus.ADMIT ||
                status == DecisionStatus.ADMIT_DEGRADED ||
                status == DecisionStatus.EVICT_IDLE_PEER_FIRST

        val primaryReason: ArbitrationReason?
            get() = reasons.firstOrNull()

        fun formatDiagnosticSummary(): String {
            val reasonPart = if (reasons.isEmpty()) "ok" else reasons.joinToString(",") { it.wireCode }
            val evictPart = if (evictTargets.isEmpty()) "none" else evictTargets.joinToString(",") { it.wireName }
            val capPart = memoryWindow.dmaBufHardCapMib?.let { "${it}MiB" } ?: "uncapped"
            return "${engine.wireName}:${status.name}" +
                "(reasons=$reasonPart,ram=${memoryWindow.ramTier.name}," +
                "vmem=${memoryWindow.vmemTier.name},dmabuf=$capPart," +
                "lowMem=${memoryWindow.lowMemory},evict=$evictPart)"
        }
    }

    /**
     * Thread-safe, strictly session-scoped diagnostic fault tracker for non-DSP
     * engine initialization/arbitration failures (such as TTS native init OOM).
     *
     * Never writes to disk, SharedPreferences, or persistent capability cache
     * files (`no_backup/capability/{tier0,tier1}.json`).
     */
    class SessionFaultTracker(
        private val clockMs: () -> Long = { System.currentTimeMillis() },
    ) {
        data class FaultRecord(
            val engine: EngineKind,
            val reasonCode: String,
            val recordedAtMs: Long,
            val occurrenceCount: Int,
        )

        private val lock = Any()
        private val records = LinkedHashMap<EngineKind, FaultRecord>()

        fun record(engine: EngineKind, rawReason: String?): FaultRecord {
            val clean = RuntimeBackendQuarantine.sanitizeReasonCode(rawReason)
            val now = clockMs()
            return synchronized(lock) {
                val prev = records[engine]
                val next = FaultRecord(
                    engine = engine,
                    reasonCode = clean,
                    recordedAtMs = now,
                    occurrenceCount = (prev?.occurrenceCount ?: 0) + 1,
                )
                records[engine] = next
                next
            }
        }

        fun activeFault(engine: EngineKind): FaultRecord? = synchronized(lock) {
            records[engine]
        }

        fun activeFaults(): Map<EngineKind, FaultRecord> = synchronized(lock) {
            val snapshot = LinkedHashMap<EngineKind, FaultRecord>()
            for (kind in EngineKind.entries) {
                records[kind]?.let { snapshot[kind] = it }
            }
            snapshot
        }

        fun clear(engine: EngineKind): Boolean = synchronized(lock) {
            records.remove(engine) != null
        }

        fun clearAll() = synchronized(lock) {
            records.clear()
        }

        fun isEmpty(): Boolean = synchronized(lock) { records.isEmpty() }

        fun formatSanitizedSummary(): String {
            val active = synchronized(lock) {
                EngineKind.entries.mapNotNull { records[it] }
            }
            if (active.isEmpty()) return "none"
            return active.joinToString("; ") { rec ->
                "${rec.engine.wireName}(${rec.reasonCode},hits=${rec.occurrenceCount},ttl=session)"
            }
        }
    }

    /** Process-scoped session fault tracker complementing [RuntimeBackendQuarantine.shared]. */
    val sessionFaults: SessionFaultTracker = SessionFaultTracker()

    fun formatCombinedDiagnosticsSummary(
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
        faults: SessionFaultTracker = sessionFaults,
    ): String {
        val backendSummary = quarantine.formatSanitizedSummary()
        val engineSummary = faults.formatSanitizedSummary()
        return when {
            backendSummary == "none" && engineSummary == "none" -> "none"
            engineSummary == "none" -> backendSummary
            backendSummary == "none" -> engineSummary
            else -> "$backendSummary; $engineSummary"
        }
    }

    /** Validates platform SDK floor and arm64 ABI prior to loading native engine libraries. */
    fun checkNativeAbiAndSdk(
        sdkInt: Int,
        abi: String,
        minSdkInt: Int = ModelCapabilitySpec.DEFAULT_MIN_SDK_INT,
    ): List<ArbitrationReason> {
        val reasons = ArrayList<ArbitrationReason>(2)
        if (sdkInt < minSdkInt) {
            reasons.add(ArbitrationReason.SDK_TOO_LOW)
        }
        if (!abi.trim().equals(REQUIRED_ABI, ignoreCase = true)) {
            reasons.add(ArbitrationReason.UNSUPPORTED_ABI)
        }
        return reasons
    }

    /**
     * Evaluates capability, memory window, HyperOS DMA-BUF policy, and peer-stack
     * coexistence before loading a CPU-native TTS model (VoxCPM / VoxCPM2).
     */
    fun evaluateTts(
        runtime: RuntimeCapabilities?,
        probed: Boolean,
        sdkInt: Int,
        abi: String,
        totalRamBytes: Long = 0L,
        memory: LiveMemorySignal = LiveMemorySignal.UNKNOWN,
        stacks: ActiveStacksSnapshot = ActiveStacksSnapshot(),
        modelFootprintBytes: Long = 0L,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): ArbitrationDecision {
        val ctx = resolveMemoryContext(
            runtime = runtime,
            fallbackRamBytes = totalRamBytes,
            memory = memory,
            quarantine = quarantine,
        )
        val effectiveSdk = runtime?.profile?.sdkInt?.takeIf { it > 0 } ?: sdkInt
        val effectiveAbi = runtime?.profile?.abi?.takeIf { it.isNotBlank() } ?: abi

        val baseMinAvail = if (ctx.hyperOsCapped ||
            ctx.ramTier == RamTier.RAM_8G ||
            ctx.ramTier == RamTier.UNKNOWN
        ) {
            TTS_CONSTRAINED_MIN_AVAIL_RAM_BYTES
        } else {
            TTS_MIN_AVAIL_RAM_BYTES
        }
        val footprintNeed = if (modelFootprintBytes > 0L) {
            saturatingAdd(modelFootprintBytes, TTS_SYSTEM_RESERVE_BYTES)
        } else {
            0L
        }
        val minAvail = maxOf(baseMinAvail, footprintNeed)
        val coexistenceFloor = maxOf(minAvail, TTS_COEXISTENCE_MIN_AVAIL_RAM_BYTES)

        val allowPeerCoexistence = !ctx.hyperOsCapped &&
            !memory.lowMemory &&
            ctx.ramTier >= RamTier.RAM_16G &&
            !stacks.llmIsMoe &&
            !stacks.llmLocalApiExposed &&
            (!stacks.imageLoaded || ctx.ramTier >= RamTier.RAM_24G_PLUS) &&
            memory.availableRamBytes >= coexistenceFloor

        val window = MemoryWindowPolicy(
            ramTier = ctx.ramTier,
            vmemTier = ctx.vmemTier,
            hyperOsDmaBufCapped = ctx.hyperOsCapped,
            lowMemory = memory.lowMemory,
            dmaBufHardCapMib = ctx.dmaBufHardCapMib,
            minAvailableRamBytes = minAvail,
            allowPeerCoexistence = allowPeerCoexistence,
            sessionPolicy = ctx.sessionPolicy,
        )

        // 1. Hard platform gates before any eviction or native init.
        val platformReasons = checkNativeAbiAndSdk(
            sdkInt = effectiveSdk,
            abi = effectiveAbi,
            minSdkInt = ModelCapabilitySpec.DEFAULT_MIN_SDK_INT,
        )
        if (platformReasons.isNotEmpty()) {
            return ArbitrationDecision(
                engine = EngineKind.TTS,
                status = DecisionStatus.REJECT,
                reasons = platformReasons,
                memoryWindow = window,
                hardBlocked = true,
            )
        }

        // 2. Hard RAM tier floor: <=6 GB devices cannot safely hold BaseLM + Acoustic GGUFs.
        if (ctx.ramTier == RamTier.RAM_LE_6G) {
            return ArbitrationDecision(
                engine = EngineKind.TTS,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.RAM_TIER_TOO_LOW),
                memoryWindow = window,
                hardBlocked = true,
            )
        }

        // 3. Never evict an actively generating LLM or ImageGen stack.
        if (stacks.llmBusy) {
            return ArbitrationDecision(
                engine = EngineKind.TTS,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.PEER_LLM_BUSY),
                memoryWindow = window,
                hardBlocked = false,
            )
        }
        if (stacks.imageBusy) {
            return ArbitrationDecision(
                engine = EngineKind.TTS,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.PEER_IMAGE_BUSY),
                memoryWindow = window,
                hardBlocked = false,
            )
        }

        // 4. Require releasing idle peer stack(s) when coexistence is unsafe.
        if (!allowPeerCoexistence && (stacks.llmLoaded || stacks.imageLoaded)) {
            val evictTargets = linkedSetOf<PeerStack>()
            val reasons = ArrayList<ArbitrationReason>(4)
            if (stacks.llmLoaded) {
                evictTargets.add(PeerStack.LLM)
                reasons.add(ArbitrationReason.EVICT_IDLE_LLM_REQUIRED)
            }
            if (stacks.imageLoaded) {
                evictTargets.add(PeerStack.IMAGE)
                reasons.add(ArbitrationReason.EVICT_IDLE_IMAGE_REQUIRED)
            }
            if (ctx.hyperOsCapped) reasons.add(ArbitrationReason.HYPEROS_DMABUF_CAPPED)
            if (memory.lowMemory) reasons.add(ArbitrationReason.OS_LOW_MEMORY)
            if (ctx.ramTier == RamTier.RAM_8G || ctx.ramTier == RamTier.RAM_12G || ctx.ramTier == RamTier.UNKNOWN) {
                reasons.add(ArbitrationReason.RAM_TIER_CONSTRAINED)
            }
            if (memory.availableRamBytes in 0 until coexistenceFloor) {
                reasons.add(ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW)
            }
            return ArbitrationDecision(
                engine = EngineKind.TTS,
                status = DecisionStatus.EVICT_IDLE_PEER_FIRST,
                reasons = reasons,
                evictTargets = evictTargets,
                memoryWindow = window,
                hardBlocked = false,
            )
        }

        // 5. Live memory safety window after peers are clear (or when coexistence is allowed).
        if (memory.lowMemory) {
            return ArbitrationDecision(
                engine = EngineKind.TTS,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.OS_LOW_MEMORY),
                memoryWindow = window,
                hardBlocked = false,
            )
        }
        if (memory.availableRamBytes in 0 until minAvail) {
            return ArbitrationDecision(
                engine = EngineKind.TTS,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW),
                memoryWindow = window,
                hardBlocked = false,
            )
        }

        // 6. Degraded advisory vs clean admission. CPU-native TTS does not hard-block on
        // an incomplete Hexagon/Vulkan probe, but surfaces structured advisory reasons.
        val advisories = ArrayList<ArbitrationReason>(3)
        if (!probed) advisories.add(ArbitrationReason.PROBE_PENDING)
        if (ctx.hyperOsCapped) advisories.add(ArbitrationReason.HYPEROS_DMABUF_CAPPED)
        if (ctx.ramTier == RamTier.RAM_8G || ctx.ramTier == RamTier.UNKNOWN) {
            advisories.add(ArbitrationReason.RAM_TIER_CONSTRAINED)
        }
        return ArbitrationDecision(
            engine = EngineKind.TTS,
            status = if (advisories.isEmpty()) DecisionStatus.ADMIT else DecisionStatus.ADMIT_DEGRADED,
            reasons = advisories,
            memoryWindow = window,
            hardBlocked = false,
        )
    }

    /**
     * Evaluates opportunistic background prewarming of deferred VLM `mmproj`
     * weights against unified capability, HyperOS DMA-BUF cap, [RamTier],
     * [VmemTier], session quarantine, and peer stack state.
     */
    fun evaluateVisionPrewarm(
        runtime: RuntimeCapabilities?,
        probed: Boolean,
        memory: LiveMemorySignal,
        stacks: ActiveStacksSnapshot = ActiveStacksSnapshot(),
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): ArbitrationDecision {
        val ctx = resolveMemoryContext(
            runtime = runtime,
            fallbackRamBytes = 0L,
            memory = memory,
            quarantine = quarantine,
        )
        val minAvail = if (runtime != null && ctx.vmemTier == VmemTier.CONSTRAINED) {
            VISION_PREWARM_CONSTRAINED_MIN_AVAIL_BYTES
        } else {
            VisionPrewarmPolicy.MIN_AVAIL_MEM_BYTES
        }
        val window = MemoryWindowPolicy(
            ramTier = ctx.ramTier,
            vmemTier = ctx.vmemTier,
            hyperOsDmaBufCapped = ctx.hyperOsCapped,
            lowMemory = memory.lowMemory,
            dmaBufHardCapMib = ctx.dmaBufHardCapMib,
            minAvailableRamBytes = minAvail,
            allowPeerCoexistence = false,
            sessionPolicy = ctx.sessionPolicy,
        )

        if (!probed) {
            return ArbitrationDecision(
                engine = EngineKind.VLM_PREWARM,
                status = DecisionStatus.PENDING,
                reasons = listOf(ArbitrationReason.PROBE_PENDING),
                memoryWindow = window,
            )
        }
        if (quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.HEXAGON)) {
            return ArbitrationDecision(
                engine = EngineKind.VLM_PREWARM,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.BACKEND_QUARANTINED),
                memoryWindow = window,
            )
        }
        if (stacks.imageBusy) {
            return ArbitrationDecision(
                engine = EngineKind.VLM_PREWARM,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.PEER_IMAGE_BUSY),
                memoryWindow = window,
            )
        }
        if (stacks.imageLoaded) {
            return ArbitrationDecision(
                engine = EngineKind.VLM_PREWARM,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.EVICT_IDLE_IMAGE_REQUIRED),
                memoryWindow = window,
            )
        }
        if (stacks.ttsBusy) {
            return ArbitrationDecision(
                engine = EngineKind.VLM_PREWARM,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.PEER_TTS_BUSY),
                memoryWindow = window,
            )
        }
        if (stacks.ttsLoaded) {
            return ArbitrationDecision(
                engine = EngineKind.VLM_PREWARM,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.EVICT_IDLE_TTS_REQUIRED),
                memoryWindow = window,
            )
        }
        if (memory.lowMemory) {
            return ArbitrationDecision(
                engine = EngineKind.VLM_PREWARM,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.OS_LOW_MEMORY),
                memoryWindow = window,
            )
        }

        if (runtime != null) {
            if (!runtime.admitted(ProbeBackend.HEXAGON)) {
                return ArbitrationDecision(
                    engine = EngineKind.VLM_PREWARM,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.BACKEND_NOT_ADMITTED),
                    memoryWindow = window,
                )
            }
            if (ctx.hyperOsCapped) {
                return ArbitrationDecision(
                    engine = EngineKind.VLM_PREWARM,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.HYPEROS_DMABUF_CAPPED),
                    memoryWindow = window,
                )
            }
            if (ctx.ramTier == RamTier.RAM_LE_6G || ctx.ramTier == RamTier.RAM_8G) {
                return ArbitrationDecision(
                    engine = EngineKind.VLM_PREWARM,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.RAM_TIER_TOO_LOW),
                    memoryWindow = window,
                )
            }
            if (ctx.vmemTier == VmemTier.NONE) {
                return ArbitrationDecision(
                    engine = EngineKind.VLM_PREWARM,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.VMEM_TIER_NONE),
                    memoryWindow = window,
                )
            }
        }

        if (memory.availableRamBytes < 0L || memory.availableRamBytes < minAvail) {
            return ArbitrationDecision(
                engine = EngineKind.VLM_PREWARM,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW),
                memoryWindow = window,
            )
        }

        val advisories = ArrayList<ArbitrationReason>(2)
        if (runtime != null && ctx.vmemTier == VmemTier.CONSTRAINED) {
            advisories.add(ArbitrationReason.VMEM_CONSTRAINED)
        }
        if (runtime != null && ctx.ramTier == RamTier.UNKNOWN) {
            advisories.add(ArbitrationReason.RAM_TIER_CONSTRAINED)
        }
        return ArbitrationDecision(
            engine = EngineKind.VLM_PREWARM,
            status = if (advisories.isEmpty()) DecisionStatus.ADMIT else DecisionStatus.ADMIT_DEGRADED,
            reasons = advisories,
            memoryWindow = window,
        )
    }

    /**
     * Evaluates capability, session quarantine, memory window, HyperOS DMA-BUF
     * policy, and peer-stack coexistence for the embedded Local API server
     * (`server-android` / loopback & LAN exposure).
     */
    fun evaluateLocalServer(
        runtime: RuntimeCapabilities?,
        probed: Boolean,
        isLoadedHexagonNpu: Boolean,
        loadedModelIsMoe: Boolean,
        denseUsingEmbeddedServer: Boolean,
        exposingExternal: Boolean,
        lanEnabled: Boolean = false,
        memory: LiveMemorySignal = LiveMemorySignal.UNKNOWN,
        stacks: ActiveStacksSnapshot = ActiveStacksSnapshot(),
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): ArbitrationDecision {
        val ctx = resolveMemoryContext(
            runtime = runtime,
            fallbackRamBytes = 0L,
            memory = memory,
            quarantine = quarantine,
        )
        val minAvail = if (ctx.hyperOsCapped) {
            LOCAL_SERVER_HYPEROS_MIN_AVAIL_RAM_BYTES
        } else {
            LOCAL_SERVER_MIN_AVAIL_RAM_BYTES
        }
        val allowPeerCoexistence = !exposingExternal &&
            !ctx.hyperOsCapped &&
            !memory.lowMemory &&
            !loadedModelIsMoe &&
            ctx.ramTier >= RamTier.RAM_16G

        val window = MemoryWindowPolicy(
            ramTier = ctx.ramTier,
            vmemTier = ctx.vmemTier,
            hyperOsDmaBufCapped = ctx.hyperOsCapped,
            lowMemory = memory.lowMemory,
            dmaBufHardCapMib = ctx.dmaBufHardCapMib,
            minAvailableRamBytes = if (exposingExternal) minAvail else 0L,
            allowPeerCoexistence = allowPeerCoexistence,
            sessionPolicy = ctx.sessionPolicy,
        )

        if (!probed) {
            return ArbitrationDecision(
                engine = EngineKind.LOCAL_SERVER,
                status = DecisionStatus.PENDING,
                reasons = listOf(ArbitrationReason.PROBE_PENDING),
                memoryWindow = window,
            )
        }

        val embeddedEligible = (loadedModelIsMoe && isLoadedHexagonNpu) || denseUsingEmbeddedServer
        if (!embeddedEligible) {
            return ArbitrationDecision(
                engine = EngineKind.LOCAL_SERVER,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.BACKEND_NOT_ADMITTED),
                memoryWindow = window,
                hardBlocked = true,
            )
        }

        if (isLoadedHexagonNpu) {
            if (quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.HEXAGON)) {
                return ArbitrationDecision(
                    engine = EngineKind.LOCAL_SERVER,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.BACKEND_QUARANTINED),
                    memoryWindow = window,
                )
            }
            if (runtime != null && !runtime.admitted(ProbeBackend.HEXAGON)) {
                return ArbitrationDecision(
                    engine = EngineKind.LOCAL_SERVER,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.BACKEND_NOT_ADMITTED),
                    memoryWindow = window,
                )
            }
            if (runtime != null && ctx.vmemTier == VmemTier.NONE) {
                return ArbitrationDecision(
                    engine = EngineKind.LOCAL_SERVER,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.VMEM_TIER_NONE),
                    memoryWindow = window,
                    hardBlocked = ctx.ramTier == RamTier.RAM_LE_6G,
                )
            }
        } else if (runtime?.activeBackend == RuntimeBackend.GPU_VULKAN) {
            if (quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.VULKAN)) {
                return ArbitrationDecision(
                    engine = EngineKind.LOCAL_SERVER,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.BACKEND_QUARANTINED),
                    memoryWindow = window,
                )
            }
            if (!runtime.admitted(ProbeBackend.VULKAN)) {
                return ArbitrationDecision(
                    engine = EngineKind.LOCAL_SERVER,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.BACKEND_NOT_ADMITTED),
                    memoryWindow = window,
                )
            }
        }

        if (exposingExternal) {
            if (stacks.imageBusy) {
                return ArbitrationDecision(
                    engine = EngineKind.LOCAL_SERVER,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.PEER_IMAGE_BUSY),
                    memoryWindow = window,
                )
            }
            if (stacks.ttsBusy) {
                return ArbitrationDecision(
                    engine = EngineKind.LOCAL_SERVER,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.PEER_TTS_BUSY),
                    memoryWindow = window,
                )
            }

            val evictTargets = linkedSetOf<PeerStack>()
            val evictReasons = ArrayList<ArbitrationReason>(4)
            if (stacks.imageLoaded) {
                evictTargets.add(PeerStack.IMAGE)
                evictReasons.add(ArbitrationReason.EVICT_IDLE_IMAGE_REQUIRED)
            }
            val mustEvictTts = stacks.ttsLoaded && (
                ctx.hyperOsCapped ||
                    loadedModelIsMoe ||
                    ctx.ramTier == RamTier.UNKNOWN ||
                    ctx.ramTier <= RamTier.RAM_12G ||
                    memory.lowMemory ||
                    memory.availableRamBytes in 0 until TTS_COEXISTENCE_MIN_AVAIL_RAM_BYTES
                )
            if (mustEvictTts) {
                evictTargets.add(PeerStack.TTS)
                evictReasons.add(ArbitrationReason.EVICT_IDLE_TTS_REQUIRED)
            }
            if (evictTargets.isNotEmpty()) {
                if (ctx.hyperOsCapped) evictReasons.add(ArbitrationReason.HYPEROS_DMABUF_CAPPED)
                if (memory.lowMemory) evictReasons.add(ArbitrationReason.OS_LOW_MEMORY)
                return ArbitrationDecision(
                    engine = EngineKind.LOCAL_SERVER,
                    status = DecisionStatus.EVICT_IDLE_PEER_FIRST,
                    reasons = evictReasons,
                    evictTargets = evictTargets,
                    memoryWindow = window,
                )
            }

            if (memory.lowMemory) {
                return ArbitrationDecision(
                    engine = EngineKind.LOCAL_SERVER,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.OS_LOW_MEMORY),
                    memoryWindow = window,
                )
            }
            if (memory.availableRamBytes in 0 until minAvail) {
                return ArbitrationDecision(
                    engine = EngineKind.LOCAL_SERVER,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW),
                    memoryWindow = window,
                )
            }
        }

        val advisories = ArrayList<ArbitrationReason>(4)
        if (ctx.hyperOsCapped) {
            advisories.add(ArbitrationReason.HYPEROS_DMABUF_CAPPED)
            if (exposingExternal && lanEnabled) {
                advisories.add(ArbitrationReason.LAN_EXPOSURE_CONSTRAINED)
            }
        }
        if (isLoadedHexagonNpu && runtime != null && ctx.vmemTier == VmemTier.CONSTRAINED) {
            advisories.add(ArbitrationReason.VMEM_CONSTRAINED)
        }
        if (runtime != null && (ctx.ramTier == RamTier.RAM_LE_6G || ctx.ramTier == RamTier.RAM_8G)) {
            advisories.add(ArbitrationReason.RAM_TIER_CONSTRAINED)
        }
        return ArbitrationDecision(
            engine = EngineKind.LOCAL_SERVER,
            status = if (advisories.isEmpty()) DecisionStatus.ADMIT else DecisionStatus.ADMIT_DEGRADED,
            reasons = advisories,
            memoryWindow = window,
        )
    }

    /**
     * Evaluates capability compatibility ([RuntimeModelCompatibility]), session
     * quarantine, [RamTier], [VmemTier], HyperOS 1.5 GiB DMA-BUF cap, peer stack
     * ownership, and unified live memory headroom before launching or upgrading a
     * MiniCPM-o Omni voice/video session.
     */
    fun evaluateOmniDuplex(
        model: ModelInfo,
        runtime: RuntimeCapabilities?,
        probed: Boolean,
        sdkInt: Int,
        abi: String,
        hasVision: Boolean,
        duplexMode: Boolean,
        memory: LiveMemorySignal = LiveMemorySignal.UNKNOWN,
        stacks: ActiveStacksSnapshot = ActiveStacksSnapshot(),
        allowBorrowResidentLlm: Boolean = true,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): ArbitrationDecision {
        val ctx = resolveMemoryContext(
            runtime = runtime,
            fallbackRamBytes = 0L,
            memory = memory,
            quarantine = quarantine,
        )
        val effectiveSdk = runtime?.profile?.sdkInt?.takeIf { it > 0 } ?: sdkInt
        val effectiveAbi = runtime?.profile?.abi?.takeIf { it.isNotBlank() } ?: abi
        val minAvailMiB = omniBorrowBaseHeadroomMiB(
            hasVision = hasVision,
            hyperOsDmaBufCapped = ctx.hyperOsCapped,
        )
        val minAvailBytes = minAvailMiB * 1024L * 1024L

        val window = MemoryWindowPolicy(
            ramTier = ctx.ramTier,
            vmemTier = ctx.vmemTier,
            hyperOsDmaBufCapped = ctx.hyperOsCapped,
            lowMemory = memory.lowMemory,
            dmaBufHardCapMib = ctx.dmaBufHardCapMib,
            minAvailableRamBytes = minAvailBytes,
            allowPeerCoexistence = false,
            sessionPolicy = ctx.sessionPolicy,
        )

        // 1. Platform ABI / SDK floor.
        val platformReasons = checkNativeAbiAndSdk(
            sdkInt = effectiveSdk,
            abi = effectiveAbi,
            minSdkInt = ModelCapabilitySpec.DEFAULT_MIN_SDK_INT,
        )
        if (platformReasons.isNotEmpty()) {
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = platformReasons,
                memoryWindow = window,
                hardBlocked = true,
            )
        }

        // 2. Tier 1 probe completeness and RuntimeModelCompatibility gate.
        val compat = RuntimeModelCompatibility.evaluate(
            model = model,
            runtime = runtime,
            probed = probed,
            sdkInt = effectiveSdk,
            abi = effectiveAbi,
            quarantine = quarantine,
        )
        if (!probed || CompatibilityReasonCode.BACKEND_PROBE_PENDING in compat.reasonCodes) {
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.PENDING,
                reasons = listOf(ArbitrationReason.PROBE_PENDING),
                memoryWindow = window,
            )
        }
        if (CompatibilityReasonCode.BACKEND_QUARANTINED in compat.reasonCodes) {
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.BACKEND_QUARANTINED),
                memoryWindow = window,
            )
        }
        if (compat.status == CompatibilityStatus.PENDING) {
            if (runtime == null) {
                return ArbitrationDecision(
                    engine = EngineKind.OMNI_DUPLEX,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.RUNTIME_UNAVAILABLE),
                    memoryWindow = window,
                )
            }
            if (runtime.temporaryFallback && runtime.retryHtpOnRestart) {
                return ArbitrationDecision(
                    engine = EngineKind.OMNI_DUPLEX,
                    status = DecisionStatus.PENDING,
                    reasons = listOf(ArbitrationReason.RUNTIME_UNAVAILABLE),
                    memoryWindow = window,
                )
            }
            // Probe completed but target backend was not admitted: classify concrete
            // hardware/RAM/VMEM cause instead of leaving callers stuck in PENDING.
            if (ctx.ramTier == RamTier.RAM_LE_6G) {
                return ArbitrationDecision(
                    engine = EngineKind.OMNI_DUPLEX,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.RAM_TIER_TOO_LOW),
                    memoryWindow = window,
                    hardBlocked = true,
                )
            }
            if (ctx.vmemTier == VmemTier.NONE) {
                return ArbitrationDecision(
                    engine = EngineKind.OMNI_DUPLEX,
                    status = DecisionStatus.REJECT,
                    reasons = listOf(ArbitrationReason.VMEM_TIER_NONE),
                    memoryWindow = window,
                )
            }
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.BACKEND_NOT_ADMITTED),
                memoryWindow = window,
            )
        }
        if (compat.status == CompatibilityStatus.UNAVAILABLE) {
            val mapped = ArrayList<ArbitrationReason>(2)
            if (CompatibilityReasonCode.SDK_VERSION_TOO_LOW in compat.reasonCodes) {
                mapped.add(ArbitrationReason.SDK_TOO_LOW)
            }
            if (CompatibilityReasonCode.UNSUPPORTED_ABI in compat.reasonCodes) {
                mapped.add(ArbitrationReason.UNSUPPORTED_ABI)
            }
            if (mapped.isEmpty()) {
                mapped.add(ArbitrationReason.BACKEND_NOT_ADMITTED)
            }
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = mapped,
                memoryWindow = window,
                hardBlocked = compat.hardBlocked,
            )
        }

        // 3. Hard Hexagon quarantine, RAM tier floor, and VMEM floor.
        val requiresHexagon = duplexMode || model.supportsDuplex || model.expertsDirectory != null ||
            runtime?.activeBackend?.isHexagonNpu == true
        if (requiresHexagon && quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.HEXAGON)) {
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.BACKEND_QUARANTINED),
                memoryWindow = window,
            )
        }
        if (ctx.ramTier == RamTier.RAM_LE_6G) {
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.RAM_TIER_TOO_LOW),
                memoryWindow = window,
                hardBlocked = true,
            )
        }
        if (requiresHexagon && runtime != null && ctx.vmemTier == VmemTier.NONE) {
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.VMEM_TIER_NONE),
                memoryWindow = window,
                hardBlocked = ctx.ramTier == RamTier.RAM_LE_6G,
            )
        }

        // 4. Busy peer stacks cannot be evicted mid-request.
        if (stacks.imageBusy) {
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.PEER_IMAGE_BUSY),
                memoryWindow = window,
            )
        }
        if (stacks.ttsBusy) {
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.PEER_TTS_BUSY),
                memoryWindow = window,
            )
        }
        if (stacks.llmBusy || stacks.llmLocalApiExposed) {
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.PEER_LLM_BUSY),
                memoryWindow = window,
            )
        }

        // 5. Evict idle ImageGen / VoxCPM TTS stacks (and non-borrowable idle LLM,
        // or borrowable idle LLM when OS already reports lowMemory) before checking
        // standalone live memory availability.
        val evictTargets = linkedSetOf<PeerStack>()
        val evictReasons = ArrayList<ArbitrationReason>(5)
        if (stacks.imageLoaded) {
            evictTargets.add(PeerStack.IMAGE)
            evictReasons.add(ArbitrationReason.EVICT_IDLE_IMAGE_REQUIRED)
        }
        if (stacks.ttsLoaded) {
            evictTargets.add(PeerStack.TTS)
            evictReasons.add(ArbitrationReason.EVICT_IDLE_TTS_REQUIRED)
        }
        if (stacks.llmLoaded && (!allowBorrowResidentLlm || memory.lowMemory)) {
            evictTargets.add(PeerStack.LLM)
            evictReasons.add(ArbitrationReason.EVICT_IDLE_LLM_REQUIRED)
        }
        if (evictTargets.isNotEmpty()) {
            if (ctx.hyperOsCapped) evictReasons.add(ArbitrationReason.HYPEROS_DMABUF_CAPPED)
            if (memory.lowMemory) evictReasons.add(ArbitrationReason.OS_LOW_MEMORY)
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.EVICT_IDLE_PEER_FIRST,
                reasons = evictReasons,
                evictTargets = evictTargets,
                memoryWindow = window,
            )
        }

        // 6. Live memory window. When borrowing an idle resident LLM, native init can
        // reclaim MoE growth chunks (or fall back to standalone unload) unless the OS
        // is already reporting hard lowMemory.
        val borrowingResidentLlm = stacks.llmLoaded && allowBorrowResidentLlm
        if (memory.lowMemory) {
            if (borrowingResidentLlm) {
                return ArbitrationDecision(
                    engine = EngineKind.OMNI_DUPLEX,
                    status = DecisionStatus.EVICT_IDLE_PEER_FIRST,
                    reasons = listOf(ArbitrationReason.EVICT_IDLE_LLM_REQUIRED, ArbitrationReason.OS_LOW_MEMORY),
                    evictTargets = setOf(PeerStack.LLM),
                    memoryWindow = window,
                )
            }
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.OS_LOW_MEMORY),
                memoryWindow = window,
            )
        }
        if (!borrowingResidentLlm && memory.availableRamBytes in 0 until minAvailBytes) {
            return ArbitrationDecision(
                engine = EngineKind.OMNI_DUPLEX,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW),
                memoryWindow = window,
            )
        }

        // 7. Advisory degradation flags (HyperOS DMA-BUF cap, constrained VMEM/RAM, crown warning).
        val advisories = ArrayList<ArbitrationReason>(4)
        if (ctx.hyperOsCapped) advisories.add(ArbitrationReason.HYPEROS_DMABUF_CAPPED)
        if (requiresHexagon && runtime != null && ctx.vmemTier == VmemTier.CONSTRAINED) {
            advisories.add(ArbitrationReason.VMEM_CONSTRAINED)
        }
        if (ctx.ramTier == RamTier.RAM_8G || ctx.ramTier == RamTier.UNKNOWN ||
            (hasVision && ctx.ramTier == RamTier.RAM_12G) ||
            compat.status == CompatibilityStatus.NOT_RECOMMENDED
        ) {
            advisories.add(ArbitrationReason.RAM_TIER_CONSTRAINED)
        }
        return ArbitrationDecision(
            engine = EngineKind.OMNI_DUPLEX,
            status = if (advisories.isEmpty()) DecisionStatus.ADMIT else DecisionStatus.ADMIT_DEGRADED,
            reasons = advisories,
            memoryWindow = window,
        )
    }

    /**
     * Evaluates ImageGen capability, session quarantine, VMEM tier, HyperOS
     * DMA-BUF budget, and peer-stack coexistence before acquiring an image
     * lease or loading native weights.
     */
    fun evaluateImageGen(
        runtime: RuntimeCapabilities?,
        probed: Boolean,
        memory: LiveMemorySignal = LiveMemorySignal.UNKNOWN,
        stacks: ActiveStacksSnapshot = ActiveStacksSnapshot(),
        imageAlreadyWarm: Boolean = false,
        requiredBytes: Long = 0L,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): ArbitrationDecision {
        val ctx = resolveMemoryContext(
            runtime = runtime,
            fallbackRamBytes = 0L,
            memory = memory,
            quarantine = quarantine,
        )
        val coexistenceAction = evaluateImageCoexistenceWithLlm(
            runtime = runtime,
            memory = memory,
            llamaLoaded = stacks.llmLoaded,
            llamaBusy = stacks.llmBusy,
            llamaIsMoe = stacks.llmIsMoe,
            llmExternalApiExposed = stacks.llmLocalApiExposed,
            requiredBytes = requiredBytes,
            quarantine = quarantine,
        )
        val allowPeerCoexistence = !ctx.hyperOsCapped &&
            !memory.lowMemory &&
            ctx.ramTier >= RamTier.RAM_16G &&
            ctx.vmemTier >= VmemTier.STANDARD &&
            coexistenceAction == DualStackArbitrator.ImageAdmissionAction.PROCEED

        val baseWindow = MemoryWindowPolicy(
            ramTier = ctx.ramTier,
            vmemTier = ctx.vmemTier,
            hyperOsDmaBufCapped = ctx.hyperOsCapped,
            lowMemory = memory.lowMemory,
            dmaBufHardCapMib = ctx.dmaBufHardCapMib,
            minAvailableRamBytes = IMAGE_SOLO_MIN_AVAIL_RAM_BYTES,
            allowPeerCoexistence = allowPeerCoexistence,
            sessionPolicy = ctx.sessionPolicy,
        )

        if (!probed) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.PENDING,
                reasons = listOf(ArbitrationReason.PROBE_PENDING),
                memoryWindow = baseWindow,
            )
        }
        val device = runtime?.profile
        if (runtime == null || device == null) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.RUNTIME_UNAVAILABLE),
                memoryWindow = baseWindow,
            )
        }

        // Session quarantine is checked before permanent hardware incompatibility so
        // callers distinguish temporary session isolation from unsupported devices.
        if (quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.HEXAGON) ||
            quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.IMAGE_HEXAGON)
        ) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.BACKEND_QUARANTINED),
                memoryWindow = baseWindow,
                hardBlocked = false,
            )
        }

        val platformReasons = checkNativeAbiAndSdk(
            sdkInt = device.sdkInt,
            abi = device.abi,
            minSdkInt = ModelCapabilitySpec.IMAGE_GEN_MIN_SDK_INT,
        )
        if (platformReasons.isNotEmpty()) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = platformReasons,
                memoryWindow = baseWindow,
                hardBlocked = true,
            )
        }
        if (HexagonArch.knownUnsupportedSocArch(device.socModel) != null) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.BACKEND_NOT_ADMITTED),
                memoryWindow = baseWindow,
                hardBlocked = true,
            )
        }
        if (!runtime.admitted(ProbeBackend.HEXAGON)) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.BACKEND_NOT_ADMITTED),
                memoryWindow = baseWindow,
                hardBlocked = false,
            )
        }
        val hexProbe = device.backends[ProbeBackend.HEXAGON]
        if (hexProbe == null || hexProbe.rawArch > VmemTier.MAX_SUPPORTED_HEXAGON_ARCH) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.BACKEND_NOT_ADMITTED),
                memoryWindow = baseWindow,
                hardBlocked = true,
            )
        }
        if (hexProbe.selectedSkel !in runtime.imageSkels) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.IMAGE_SKEL_MISSING),
                memoryWindow = baseWindow,
                hardBlocked = true,
            )
        }
        if (ctx.ramTier == RamTier.RAM_LE_6G) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.RAM_TIER_TOO_LOW),
                memoryWindow = baseWindow,
                hardBlocked = true,
            )
        }

        val policy = runtime.imagePolicy(lowMemory = memory.lowMemory, quarantine = quarantine)
            ?: return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.VMEM_TIER_NONE),
                memoryWindow = baseWindow,
                hardBlocked = true,
            )

        val resolvedWindow = baseWindow.copy(
            vmemTier = policy.vmemTier,
            sessionPolicy = VmemTier.resolveSessionPolicy(
                hexagonArchVersion = policy.arch,
                ramTier = policy.ramTier,
                dualHtpSupported = (policy.flags and VmemTier.FLAG_DUAL_HTP_SUPPORTED) != 0,
                hyperOsDmaBufCapped = ctx.hyperOsCapped,
                hexagonQuarantined = false,
                lowMemoryPressure = memory.lowMemory,
            ),
        )

        if (stacks.llmBusy) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.PEER_LLM_BUSY),
                memoryWindow = resolvedWindow,
                imagePolicy = policy,
            )
        }
        if (stacks.ttsBusy) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.PEER_TTS_BUSY),
                memoryWindow = resolvedWindow,
                imagePolicy = policy,
            )
        }

        val evictTargets = linkedSetOf<PeerStack>()
        val evictReasons = ArrayList<ArbitrationReason>(4)
        if (coexistenceAction == DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST) {
            evictTargets.add(PeerStack.LLM)
            evictReasons.add(ArbitrationReason.EVICT_IDLE_LLM_REQUIRED)
        }
        val mustEvictTts = stacks.ttsLoaded && (
            ctx.hyperOsCapped ||
                memory.lowMemory ||
                ctx.ramTier == RamTier.UNKNOWN ||
                ctx.ramTier <= RamTier.RAM_16G ||
                policy.vmemTier <= VmemTier.CONSTRAINED ||
                (memory.availableRamBytes >= 0L &&
                    memory.availableRamBytes < maxOf(
                        requiredBytes,
                        TTS_COEXISTENCE_MIN_AVAIL_RAM_BYTES,
                    ))
            )
        if (mustEvictTts) {
            evictTargets.add(PeerStack.TTS)
            evictReasons.add(ArbitrationReason.EVICT_IDLE_TTS_REQUIRED)
        }
        if (evictTargets.isNotEmpty()) {
            if (ctx.hyperOsCapped) evictReasons.add(ArbitrationReason.HYPEROS_DMABUF_CAPPED)
            if (policy.vmemTier == VmemTier.CONSTRAINED) evictReasons.add(ArbitrationReason.VMEM_CONSTRAINED)
            if (memory.lowMemory) evictReasons.add(ArbitrationReason.OS_LOW_MEMORY)
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.EVICT_IDLE_PEER_FIRST,
                reasons = evictReasons,
                evictTargets = evictTargets,
                memoryWindow = resolvedWindow,
                imagePolicy = policy,
            )
        }

        if (memory.lowMemory) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.OS_LOW_MEMORY),
                memoryWindow = resolvedWindow,
                imagePolicy = policy,
            )
        }
        val soloFloor = if (imageAlreadyWarm) {
            MemoryBudget.IMAGE_MIN_RUNTIME_COMPUTE_BYTES
        } else {
            IMAGE_SOLO_MIN_AVAIL_RAM_BYTES
        }
        if (memory.availableRamBytes in 0 until soloFloor) {
            return ArbitrationDecision(
                engine = EngineKind.IMAGE_GEN,
                status = DecisionStatus.REJECT,
                reasons = listOf(ArbitrationReason.AVAILABLE_RAM_BELOW_WINDOW),
                memoryWindow = resolvedWindow,
                imagePolicy = policy,
            )
        }

        val advisories = ArrayList<ArbitrationReason>(3)
        if (ctx.hyperOsCapped) advisories.add(ArbitrationReason.HYPEROS_DMABUF_CAPPED)
        if (policy.vmemTier == VmemTier.CONSTRAINED) advisories.add(ArbitrationReason.VMEM_CONSTRAINED)
        if (ctx.ramTier == RamTier.RAM_8G || ctx.ramTier == RamTier.UNKNOWN) {
            advisories.add(ArbitrationReason.RAM_TIER_CONSTRAINED)
        }
        return ArbitrationDecision(
            engine = EngineKind.IMAGE_GEN,
            status = if (advisories.isEmpty()) DecisionStatus.ADMIT else DecisionStatus.ADMIT_DEGRADED,
            reasons = advisories,
            memoryWindow = resolvedWindow,
            imagePolicy = policy,
        )
    }

    /**
     * Unified coexistence decision between ImageGen and a resident chat LLM,
     * layering HyperOS 1.5 GiB DMA-BUF cap, [RamTier], [VmemTier], and live
     * `lowMemory` pressure on top of [ImageApiMemoryGuard].
     */
    fun evaluateImageCoexistenceWithLlm(
        runtime: RuntimeCapabilities?,
        memory: LiveMemorySignal,
        llamaLoaded: Boolean,
        llamaBusy: Boolean,
        llamaIsMoe: Boolean,
        llmExternalApiExposed: Boolean,
        requiredBytes: Long,
        quarantine: RuntimeBackendQuarantine = RuntimeBackendQuarantine.shared,
    ): DualStackArbitrator.ImageAdmissionAction {
        if (llamaBusy) return DualStackArbitrator.ImageAdmissionAction.REJECT_LLM_BUSY
        if (!llamaLoaded) return DualStackArbitrator.ImageAdmissionAction.PROCEED
        if (llamaIsMoe || llmExternalApiExposed) {
            return DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST
        }

        val ctx = resolveMemoryContext(
            runtime = runtime,
            fallbackRamBytes = 0L,
            memory = memory,
            quarantine = quarantine,
        )
        if (ctx.hyperOsCapped || memory.lowMemory) {
            return DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST
        }
        if (runtime != null) {
            if (ctx.ramTier == RamTier.RAM_LE_6G ||
                ctx.ramTier == RamTier.RAM_8G ||
                ctx.ramTier == RamTier.RAM_12G
            ) {
                return DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST
            }
            if (ctx.vmemTier == VmemTier.NONE || ctx.vmemTier == VmemTier.CONSTRAINED) {
                return DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST
            }
        }

        return when (
            ImageApiMemoryGuard.decide(
                memAvailableBytes = memory.availableRamBytes.coerceAtLeast(0L),
                llamaLoaded = true,
                llamaBusy = false,
                llamaIsMoe = false,
                llmExternalApiExposed = false,
                requiredBytes = requiredBytes,
            )
        ) {
            ImageApiMemoryGuard.Action.PROCEED -> DualStackArbitrator.ImageAdmissionAction.PROCEED
            ImageApiMemoryGuard.Action.UNLOAD_LLM_FIRST -> DualStackArbitrator.ImageAdmissionAction.UNLOAD_LLM_FIRST
            ImageApiMemoryGuard.Action.REJECT_LLM_BUSY -> DualStackArbitrator.ImageAdmissionAction.REJECT_LLM_BUSY
        }
    }

    /**
     * Bounded, cancellation-safe helper that waits for the process-wide Tier 1
     * capability probe without blocking the main thread.
     */
    suspend fun awaitRuntimeCapabilities(
        context: Context,
        timeoutMs: Long = PROBE_AWAIT_TIMEOUT_MS,
    ): Pair<Boolean, RuntimeCapabilities?> = runCatchingNonCancellation {
        if (!LlamaEngine.isBackendProbed()) {
            LlamaEngine.getInstance(context.applicationContext)
            withTimeoutOrNull(timeoutMs) { LlamaEngine.awaitBackendProbed() }
                ?: return false to null
        }
        LlamaEngine.isBackendProbed() to LlamaEngine.runtimeCapabilities
    }.getOrElse {
        LlamaEngine.isBackendProbed() to LlamaEngine.runtimeCapabilities
    }

    fun sampleLiveMemory(context: Context): LiveMemorySignal {
        val appCtx = context.applicationContext
        val avail = runCatchingNonCancellation { MemoryBudget.availableBytes(appCtx) }.getOrDefault(-1L)
        val low = RuntimeCapabilities.lowMemory(appCtx)
        return LiveMemorySignal(availableRamBytes = avail, lowMemory = low)
    }

    suspend fun snapshotActiveStacks(): ActiveStacksSnapshot {
        val llama = LlamaEngine.getInstanceOrNull()
        val llamaLoaded = llama?.isLoadedForImageArbitration() == true
        val llamaBusy = DualStackArbitrator.isLlmActive ||
            (llama?.isActivelyBusyForImageArbitration() == true)
        return ActiveStacksSnapshot(
            llmLoaded = llamaLoaded,
            llmBusy = llamaBusy,
            llmIsMoe = llama?.isLoadedModelHexagonMoe == true,
            llmLocalApiExposed = llama?.isLocalApiUserExposed == true,
            imageLoaded = DualStackArbitrator.isProcessImageLoaded(),
            imageBusy = DualStackArbitrator.isProcessImageBusy(),
            ttsLoaded = TtsEngine.isLoadedProcessWide(),
            ttsBusy = TtsEngine.isBusyProcessWide(),
        )
    }

    private data class ResolvedMemoryContext(
        val ramTier: RamTier,
        val vmemTier: VmemTier,
        val hyperOsCapped: Boolean,
        val dmaBufHardCapMib: Int?,
        val sessionPolicy: VmemTier.SessionPolicy?,
    )

    private fun resolveMemoryContext(
        runtime: RuntimeCapabilities?,
        fallbackRamBytes: Long,
        memory: LiveMemorySignal,
        quarantine: RuntimeBackendQuarantine,
    ): ResolvedMemoryContext {
        val device = runtime?.profile
        val effectiveRamBytes = device?.ramBytes?.takeIf { it > 0L } ?: fallbackRamBytes
        val ramTier = RamTier.fromBytes(effectiveRamBytes)
        val hyperOsCapped = runtime?.hyperOsDmaBufCapped == true
        val dmaBufHardCapMib = if (hyperOsCapped) HYPEROS_DMABUF_HARD_CAP_MIB else null

        val hexQuarantined = quarantine.isQuarantined(RuntimeBackendQuarantine.Backend.HEXAGON)
        val hexProbe = device?.backends?.get(ProbeBackend.HEXAGON)
        val hexArch = if (runtime != null &&
            runtime.admitted(ProbeBackend.HEXAGON) &&
            hexProbe != null &&
            hexProbe.rawArch <= VmemTier.MAX_SUPPORTED_HEXAGON_ARCH &&
            HexagonArch.knownUnsupportedSocArch(device.socModel) == null
        ) {
            hexProbe.selectedSkel
        } else {
            0
        }

        val vmemTier = VmemTier.resolve(
            hexagonArchVersion = hexArch,
            ramTier = ramTier,
            hyperOsDmaBufCapped = hyperOsCapped,
            hexagonQuarantined = hexQuarantined,
            lowMemoryPressure = memory.lowMemory,
        )
        val sessionPolicy = if (hexArch > 0) {
            VmemTier.resolveSessionPolicy(
                hexagonArchVersion = hexArch,
                ramTier = ramTier,
                dualHtpSupported = false,
                hyperOsDmaBufCapped = hyperOsCapped,
                hexagonQuarantined = hexQuarantined,
                lowMemoryPressure = memory.lowMemory,
            )
        } else {
            null
        }
        return ResolvedMemoryContext(
            ramTier = ramTier,
            vmemTier = vmemTier,
            hyperOsCapped = hyperOsCapped,
            dmaBufHardCapMib = dmaBufHardCapMib,
            sessionPolicy = sessionPolicy,
        )
    }

    private fun saturatingAdd(a: Long, b: Long): Long {
        if (a <= 0L) return b.coerceAtLeast(0L)
        if (b <= 0L) return a
        return if (a > Long.MAX_VALUE - b) Long.MAX_VALUE else a + b
    }
}
