package com.mobiinfer.demo.trust

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import android.os.Build
import androidx.annotation.ChecksSdkIntAtLeast
import com.mobiinfer.demo.LocalNetworkAddress
import java.util.Locale

/**
 * Bandwidth, transport, metering, and local runtime load admission controller
 * for MobiInfer peer-to-peer agent communication.
 *
 * Ensures local-running mobile agents communicate ONLY when network bandwidth
 * and latency are sufficient and the local phone is not on a metered cellular
 * plan, critically low on battery, thermally throttled, or experiencing MoE
 * memory pressure.
 */
enum class PeerTransportKind {
    WIFI,
    ETHERNET,
    USB_TETHER,
    TAILSCALE,
    VPN,
    CELLULAR,
    OTHER_LAN,
    OFFLINE,
    ;

    val isHighSpeedLocalOrMesh: Boolean
        get() = this == WIFI || this == ETHERNET || this == USB_TETHER || this == TAILSCALE || this == OTHER_LAN
}

/**
 * Point-in-time snapshot of network link quality reported by Android
 * [NetworkCapabilities] (or injected in tests).
 */
data class NetworkQualitySnapshot(
    val transport: PeerTransportKind,
    val isMetered: Boolean,
    val isRoaming: Boolean = false,
    val estimatedDownstreamKbps: Int,
    val estimatedUpstreamKbps: Int,
    val measuredRttMs: Long? = null,
) {
    companion object {
        fun offline(): NetworkQualitySnapshot = NetworkQualitySnapshot(
            transport = PeerTransportKind.OFFLINE,
            isMetered = true,
            isRoaming = false,
            estimatedDownstreamKbps = 0,
            estimatedUpstreamKbps = 0,
            measuredRttMs = null,
        )
    }
}

/**
 * Point-in-time snapshot of the phone's local inference/system load so peer
 * requests never starve the device owner's foreground UX or trigger Android LMK.
 */
data class LocalDeviceHealthSnapshot(
    val isForegroundUserGenerating: Boolean = false,
    val memoryPressureTier: Int = 0,
    val isThermalThrottled: Boolean = false,
    val batteryPercent: Int = 100,
    val isCharging: Boolean = false,
)

/**
 * Traffic tiers with distinct minimum bandwidth, RTT, and payload size budgets.
 */
enum class PeerTrafficClass(
    val defaultMinDownKbps: Int,
    val defaultMinUpKbps: Int,
    val defaultMaxRttMs: Long,
    val maxEnvelopeBytes: Int,
) {
    /** Lightweight health/capability ping or pairing confirmation (~1-8 KB). */
    CONTROL_HANDSHAKE(
        defaultMinDownKbps = 128,
        defaultMinUpKbps = 64,
        defaultMaxRttMs = 600L,
        maxEnvelopeBytes = 8 * 1024,
    ),

    /** Standard text A2A prompt/response collaboration (~8-64 KB). */
    TEXT_A2A_QUERY(
        defaultMinDownKbps = 1_500,
        defaultMinUpKbps = 512,
        defaultMaxRttMs = 250L,
        maxEnvelopeBytes = 64 * 1024,
    ),

    /** Rich context summary, profile exchange, or multimodal attachment (~64-256 KB). */
    BULK_CONTEXT_SYNC(
        defaultMinDownKbps = 12_000,
        defaultMinUpKbps = 4_000,
        defaultMaxRttMs = 120L,
        maxEnvelopeBytes = 256 * 1024,
    ),
}

class PeerBandwidthGate(
    private val networkSnapshotProvider: () -> NetworkQualitySnapshot,
    private val deviceHealthProvider: () -> LocalDeviceHealthSnapshot = { LocalDeviceHealthSnapshot() },
    private val policy: Policy = Policy(),
    private val clockMs: () -> Long = System::currentTimeMillis,
) {

    data class Policy(
        val allowCellular: Boolean = false,
        val allowMeteredForControl: Boolean = false,
        val allowMeteredForA2a: Boolean = false,
        val minBatteryPercentUnplugged: Int = 15,
        val maxAllowedMemoryPressureTier: Int = 1,
        val deferWhenForegroundGenerating: Boolean = true,
        val sampleStalenessMs: Long = 120_000L,
        val minDownKbpsOverride: Map<PeerTrafficClass, Int> = emptyMap(),
        val minUpKbpsOverride: Map<PeerTrafficClass, Int> = emptyMap(),
        val maxRttMsOverride: Map<PeerTrafficClass, Long> = emptyMap(),
    )

    enum class DeferReason {
        OFFLINE,
        ROAMING_BLOCKED,
        CELLULAR_DISALLOWED,
        METERED_NETWORK_BLOCKED,
        LOW_BATTERY,
        THERMAL_THROTTLED,
        MEMORY_PRESSURE_HIGH,
        FOREGROUND_USER_BUSY,
        INSUFFICIENT_DOWNSTREAM_BANDWIDTH,
        INSUFFICIENT_UPSTREAM_BANDWIDTH,
        HIGH_LATENCY_RTT,
    }

    sealed class GateDecision {
        data class Allowed(
            val transport: PeerTransportKind,
            val effectiveDownstreamKbps: Int,
            val effectiveUpstreamKbps: Int,
            val effectiveRttMs: Long?,
            val maxEnvelopeBytes: Int,
            val isRecoveryProbe: Boolean = false,
        ) : GateDecision()

        data class Deferred(
            val reason: DeferReason,
            val retryAfterMs: Long,
            val explanation: String,
        ) : GateDecision()
    }

    private data class PeerTelemetrySample(
        val ewmaThroughputKbps: Double,
        val ewmaRttMs: Double,
        val sampleCount: Int,
        val updatedAtMs: Long,
        var lastProbeMs: Long = updatedAtMs,
    )

    private val telemetryLock = Any()
    private val activeProbes = mutableSetOf<String>()
    private val peerSamples = object : LinkedHashMap<String, PeerTelemetrySample>(32, 0.75f, true) {
        override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, PeerTelemetrySample>): Boolean =
            size > MAX_TRACKED_PEERS
    }

    /**
     * Records network RTT and transfer rate excluding peer inference time for [peerDid] so
     * congested Wi-Fi links dynamically throttle/defer even when Android's static
     * PHY link speed reports a high nominal bandwidth.
     */
    fun recordTransferSample(
        peerDid: String,
        bytesTransferred: Long,
        transferDurationMs: Long,
        rttMs: Long,
        isRecoveryProbe: Boolean = false,
    ) {
        if (bytesTransferred <= 0L || transferDurationMs <= 0L || rttMs < 0L) return
        // Only update throughput EWMA from non-trivial payloads (>= 2 KB) so tiny
        // handshake packets dominated by RTT don't artificially depress kbps estimates.
        val observedKbps = if (bytesTransferred >= MIN_BYTES_FOR_THROUGHPUT_SAMPLE) {
            ((bytesTransferred * 8.0) / transferDurationMs.toDouble()).coerceAtLeast(1.0)
        } else {
            null
        }
        val key = peerDid.trim().lowercase(Locale.ROOT)
        synchronized(telemetryLock) {
            val now = clockMs()
            if (now <= 0L) return
            val prev = peerSamples[key]?.takeIf { !isRecoveryProbe && it.isFresh(now) }
            val next = if (prev == null) {
                PeerTelemetrySample(
                    ewmaThroughputKbps = observedKbps ?: Double.NaN,
                    ewmaRttMs = rttMs.toDouble(),
                    sampleCount = 1,
                    updatedAtMs = now,
                )
            } else {
                val mergedKbps = when {
                    observedKbps == null -> prev.ewmaThroughputKbps
                    prev.ewmaThroughputKbps.isNaN() -> observedKbps
                    else -> EWMA_ALPHA * observedKbps + (1.0 - EWMA_ALPHA) * prev.ewmaThroughputKbps
                }
                val mergedRtt = EWMA_ALPHA * rttMs.toDouble() + (1.0 - EWMA_ALPHA) * prev.ewmaRttMs
                PeerTelemetrySample(
                    ewmaThroughputKbps = mergedKbps,
                    ewmaRttMs = mergedRtt,
                    sampleCount = prev.sampleCount + 1,
                    updatedAtMs = now,
                )
            }
            peerSamples[key] = next
        }
    }

    /**
     * Evaluates whether an outbound peer request of [trafficClass] to [peerDid]
     * is permitted right now.
     */
    fun evaluate(
        trafficClass: PeerTrafficClass,
        peerDid: String? = null,
    ): GateDecision = evaluate(trafficClass, peerDid, reserveProbe = false)

    internal fun evaluate(
        trafficClass: PeerTrafficClass,
        peerDid: String?,
        reserveProbe: Boolean,
    ): GateDecision {
        val net = networkSnapshotProvider()
        if (net.transport == PeerTransportKind.OFFLINE) {
            return GateDecision.Deferred(
                reason = DeferReason.OFFLINE,
                retryAfterMs = 10_000L,
                explanation = "Device has no active LAN or mesh network connection",
            )
        }
        if (net.isRoaming) {
            return GateDecision.Deferred(
                reason = DeferReason.ROAMING_BLOCKED,
                retryAfterMs = 60_000L,
                explanation = "Peer agent communication is disabled while roaming",
            )
        }
        if (net.transport == PeerTransportKind.CELLULAR && !policy.allowCellular) {
            return GateDecision.Deferred(
                reason = DeferReason.CELLULAR_DISALLOWED,
                retryAfterMs = 30_000L,
                explanation = "Cellular transport is disallowed for local peer agent communication",
            )
        }
        if (net.isMetered) {
            val allowedOnMetered = when (trafficClass) {
                PeerTrafficClass.CONTROL_HANDSHAKE -> policy.allowMeteredForControl
                PeerTrafficClass.TEXT_A2A_QUERY -> policy.allowMeteredForA2a
                PeerTrafficClass.BULK_CONTEXT_SYNC -> false
            }
            if (!allowedOnMetered) {
                return GateDecision.Deferred(
                    reason = DeferReason.METERED_NETWORK_BLOCKED,
                    retryAfterMs = 30_000L,
                    explanation = "Active network is metered; waiting for unmetered Wi-Fi/LAN/Tailscale",
                )
            }
        }

        // Local device health checks (battery, thermal, MoE memory pressure, active foreground chat).
        val health = deviceHealthProvider()
        if (!health.isCharging && health.batteryPercent < policy.minBatteryPercentUnplugged) {
            return GateDecision.Deferred(
                reason = DeferReason.LOW_BATTERY,
                retryAfterMs = 60_000L,
                explanation = "Battery (${health.batteryPercent}%) is below ${policy.minBatteryPercentUnplugged}% threshold",
            )
        }
        if (health.isThermalThrottled && trafficClass != PeerTrafficClass.CONTROL_HANDSHAKE) {
            return GateDecision.Deferred(
                reason = DeferReason.THERMAL_THROTTLED,
                retryAfterMs = 15_000L,
                explanation = "Device is thermally throttled; deferring peer agent traffic",
            )
        }
        if (health.memoryPressureTier > policy.maxAllowedMemoryPressureTier) {
            return GateDecision.Deferred(
                reason = DeferReason.MEMORY_PRESSURE_HIGH,
                retryAfterMs = 10_000L,
                explanation = "MoE memory pressure tier (${health.memoryPressureTier}) exceeds safe peer budget",
            )
        }
        if (policy.deferWhenForegroundGenerating &&
            health.isForegroundUserGenerating &&
            trafficClass != PeerTrafficClass.CONTROL_HANDSHAKE
        ) {
            return GateDecision.Deferred(
                reason = DeferReason.FOREGROUND_USER_BUSY,
                retryAfterMs = 5_000L,
                explanation = "Local NPU/GPU is currently generating a foreground reply",
            )
        }

        val key = peerDid?.trim()?.lowercase(Locale.ROOT)
            ?: return evaluateLink(trafficClass, net, null)
        synchronized(telemetryLock) {
            val now = clockMs()
            val sample = peerSamples[key]?.takeIf { it.isFresh(now) }
            val decision = evaluateLink(trafficClass, net, sample)
            if (sample == null || decision !is GateDecision.Deferred) return decision

            // Only historical peer telemetry may be retried. Current link limits still apply.
            val baseline = evaluateLink(trafficClass, net, null)
            if (baseline !is GateDecision.Allowed) return baseline
            val elapsed = (now - sample.lastProbeMs).coerceAtLeast(0L)
            if (elapsed < decision.retryAfterMs) {
                return decision.copy(retryAfterMs = decision.retryAfterMs - elapsed)
            }
            if (key in activeProbes) return decision
            if (reserveProbe) {
                activeProbes.add(key)
                sample.lastProbeMs = now
            }
            return baseline.copy(isRecoveryProbe = true)
        }
    }

    internal fun finishProbe(peerDid: String) {
        synchronized(telemetryLock) {
            activeProbes.remove(peerDid.trim().lowercase(Locale.ROOT))
        }
    }

    private fun evaluateLink(
        trafficClass: PeerTrafficClass,
        net: NetworkQualitySnapshot,
        freshSample: PeerTelemetrySample?,
    ): GateDecision {
        val effectiveDown = blendBandwidthKbps(net.estimatedDownstreamKbps, freshSample?.ewmaThroughputKbps)
        val effectiveUp = blendBandwidthKbps(net.estimatedUpstreamKbps, freshSample?.ewmaThroughputKbps)
        val effectiveRtt = when {
            freshSample != null -> freshSample.ewmaRttMs.toLong()
            else -> net.measuredRttMs
        }

        val requiredDown = policy.minDownKbpsOverride[trafficClass] ?: trafficClass.defaultMinDownKbps
        val requiredUp = policy.minUpKbpsOverride[trafficClass] ?: trafficClass.defaultMinUpKbps
        val maxRtt = policy.maxRttMsOverride[trafficClass] ?: trafficClass.defaultMaxRttMs

        if (effectiveDown < requiredDown) {
            return GateDecision.Deferred(
                reason = DeferReason.INSUFFICIENT_DOWNSTREAM_BANDWIDTH,
                retryAfterMs = 15_000L,
                explanation = "Downstream bandwidth (${effectiveDown} kbps) is below required ${requiredDown} kbps for ${trafficClass.name}",
            )
        }
        if (effectiveUp < requiredUp) {
            return GateDecision.Deferred(
                reason = DeferReason.INSUFFICIENT_UPSTREAM_BANDWIDTH,
                retryAfterMs = 15_000L,
                explanation = "Upstream bandwidth (${effectiveUp} kbps) is below required ${requiredUp} kbps for ${trafficClass.name}",
            )
        }
        if (effectiveRtt != null && effectiveRtt > maxRtt) {
            return GateDecision.Deferred(
                reason = DeferReason.HIGH_LATENCY_RTT,
                retryAfterMs = 10_000L,
                explanation = "Peer round-trip latency (${effectiveRtt} ms) exceeds ${maxRtt} ms ceiling for ${trafficClass.name}",
            )
        }

        return GateDecision.Allowed(
            transport = net.transport,
            effectiveDownstreamKbps = effectiveDown,
            effectiveUpstreamKbps = effectiveUp,
            effectiveRttMs = effectiveRtt,
            maxEnvelopeBytes = trafficClass.maxEnvelopeBytes,
        )
    }

    /**
     * Evaluates whether this device can currently accept and execute an inbound
     * peer agent inference query without degrading the phone owner's experience.
     */
    fun evaluateInboundReadiness(scope: PeerCapabilityScope): GateDecision {
        if (scope == PeerCapabilityScope.PING_STATUS) {
            return GateDecision.Allowed(
                transport = PeerTransportKind.OTHER_LAN,
                effectiveDownstreamKbps = Int.MAX_VALUE,
                effectiveUpstreamKbps = Int.MAX_VALUE,
                effectiveRttMs = null,
                maxEnvelopeBytes = PeerTrafficClass.CONTROL_HANDSHAKE.maxEnvelopeBytes,
            )
        }
        val health = deviceHealthProvider()
        if (!health.isCharging && health.batteryPercent < policy.minBatteryPercentUnplugged) {
            return GateDecision.Deferred(
                reason = DeferReason.LOW_BATTERY,
                retryAfterMs = 60_000L,
                explanation = "Peer device battery low",
            )
        }
        if (health.isThermalThrottled) {
            return GateDecision.Deferred(
                reason = DeferReason.THERMAL_THROTTLED,
                retryAfterMs = 15_000L,
                explanation = "Peer device thermally throttled",
            )
        }
        if (health.memoryPressureTier > policy.maxAllowedMemoryPressureTier) {
            return GateDecision.Deferred(
                reason = DeferReason.MEMORY_PRESSURE_HIGH,
                retryAfterMs = 10_000L,
                explanation = "Peer device under memory pressure",
            )
        }
        if (policy.deferWhenForegroundGenerating && health.isForegroundUserGenerating) {
            return GateDecision.Deferred(
                reason = DeferReason.FOREGROUND_USER_BUSY,
                retryAfterMs = 5_000L,
                explanation = "Peer device busy serving foreground user",
            )
        }
        return GateDecision.Allowed(
            transport = PeerTransportKind.OTHER_LAN,
            effectiveDownstreamKbps = Int.MAX_VALUE,
            effectiveUpstreamKbps = Int.MAX_VALUE,
            effectiveRttMs = null,
            maxEnvelopeBytes = PeerTrafficClass.BULK_CONTEXT_SYNC.maxEnvelopeBytes,
        )
    }

    private fun PeerTelemetrySample.isFresh(now: Long): Boolean =
        updatedAtMs > 0L && now >= updatedAtMs && now - updatedAtMs <= policy.sampleStalenessMs

    private fun blendBandwidthKbps(osEstimateKbps: Int, measuredEwmaKbps: Double?): Int {
        val cleanOs = osEstimateKbps.coerceAtLeast(0)
        if (measuredEwmaKbps == null || measuredEwmaKbps.isNaN()) return cleanOs
        val measuredInt = measuredEwmaKbps.toInt().coerceAtLeast(0)
        return if (cleanOs == 0) measuredInt else minOf(cleanOs, measuredInt)
    }

    companion object {
        private const val EWMA_ALPHA: Double = 0.35
        private const val MAX_TRACKED_PEERS: Int = 64
        private const val MIN_BYTES_FOR_THROUGHPUT_SAMPLE: Long = 2_048L

        @ChecksSdkIntAtLeast(api = Build.VERSION_CODES.P, lambda = 2)
        internal fun resolveIsRoaming(
            sdkInt: Int,
            transport: PeerTransportKind,
            hasNotRoamingCapability: () -> Boolean?,
            legacyCellularRoaming: () -> Boolean,
        ): Boolean = if (sdkInt >= Build.VERSION_CODES.P) {
            hasNotRoamingCapability() == false
        } else {
            transport == PeerTransportKind.CELLULAR && legacyCellularRoaming()
        }

        /**
         * Production Android [NetworkQualitySnapshot] probe combining
         * [ConnectivityManager] [NetworkCapabilities] with [LocalNetworkAddress]
         * interface discovery (e.g., detecting active Tailscale mesh / USB tethering).
         */
        fun probeAndroidNetwork(
            context: Context,
            portHint: Int = 8080,
        ): NetworkQualitySnapshot {
            return try {
                val cm = context.applicationContext
                    .getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
                val activeNetwork = cm?.activeNetwork
                val caps = if (activeNetwork != null) cm.getNetworkCapabilities(activeNetwork) else null

                val lanEndpoints = LocalNetworkAddress.findAllLanEndpoints(portHint)
                val bestLanKind = lanEndpoints.firstOrNull()?.kind

                if (caps == null && bestLanKind == null) {
                    return NetworkQualitySnapshot.offline()
                }

                val transport = when {
                    bestLanKind == LocalNetworkAddress.InterfaceKind.TAILSCALE -> PeerTransportKind.TAILSCALE
                    bestLanKind == LocalNetworkAddress.InterfaceKind.USB_TETHER -> PeerTransportKind.USB_TETHER
                    caps?.hasTransport(NetworkCapabilities.TRANSPORT_ETHERNET) == true ||
                        bestLanKind == LocalNetworkAddress.InterfaceKind.ETHERNET -> PeerTransportKind.ETHERNET
                    caps?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) == true ||
                        bestLanKind == LocalNetworkAddress.InterfaceKind.WIFI -> PeerTransportKind.WIFI
                    caps?.hasTransport(NetworkCapabilities.TRANSPORT_VPN) == true ||
                        bestLanKind == LocalNetworkAddress.InterfaceKind.VPN -> PeerTransportKind.VPN
                    caps?.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) == true -> PeerTransportKind.CELLULAR
                    bestLanKind != null -> PeerTransportKind.OTHER_LAN
                    else -> PeerTransportKind.OFFLINE
                }

                val notMeteredCap = caps?.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
                val isMetered = when {
                    notMeteredCap != null -> !notMeteredCap
                    transport == PeerTransportKind.USB_TETHER ||
                        transport == PeerTransportKind.ETHERNET ||
                        transport == PeerTransportKind.TAILSCALE -> false
                    else -> cm?.isActiveNetworkMetered ?: true
                }
                val isRoaming = resolveIsRoaming(
                    sdkInt = Build.VERSION.SDK_INT,
                    transport = transport,
                    hasNotRoamingCapability = { caps?.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_ROAMING) },
                    legacyCellularRoaming = {
                        @Suppress("DEPRECATION")
                        cm?.activeNetworkInfo?.isRoaming == true
                    },
                )

                val downKbps = caps?.linkDownstreamBandwidthKbps?.takeIf { it > 0 }
                    ?: fallbackDownstreamKbps(transport)
                val upKbps = caps?.linkUpstreamBandwidthKbps?.takeIf { it > 0 }
                    ?: fallbackUpstreamKbps(transport)

                NetworkQualitySnapshot(
                    transport = transport,
                    isMetered = isMetered,
                    isRoaming = isRoaming,
                    estimatedDownstreamKbps = downKbps,
                    estimatedUpstreamKbps = upKbps,
                )
            } catch (_: Throwable) {
                NetworkQualitySnapshot.offline()
            }
        }

        private fun fallbackDownstreamKbps(transport: PeerTransportKind): Int = when (transport) {
            PeerTransportKind.WIFI, PeerTransportKind.ETHERNET, PeerTransportKind.USB_TETHER -> 25_000
            PeerTransportKind.TAILSCALE, PeerTransportKind.VPN, PeerTransportKind.OTHER_LAN -> 10_000
            PeerTransportKind.CELLULAR -> 2_000
            PeerTransportKind.OFFLINE -> 0
        }

        private fun fallbackUpstreamKbps(transport: PeerTransportKind): Int = when (transport) {
            PeerTransportKind.WIFI, PeerTransportKind.ETHERNET, PeerTransportKind.USB_TETHER -> 10_000
            PeerTransportKind.TAILSCALE, PeerTransportKind.VPN, PeerTransportKind.OTHER_LAN -> 4_000
            PeerTransportKind.CELLULAR -> 512
            PeerTransportKind.OFFLINE -> 0
        }
    }
}
