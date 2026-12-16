package com.mobiinfer.demo

import java.net.Inet4Address
import java.net.InetAddress
import java.net.NetworkInterface
import java.util.Locale

/**
 * Discovers the best reachable LAN IPv4 address on the device using standard
 * [NetworkInterface] enumeration (requires no Android permissions beyond INTERNET).
 */
object LocalNetworkAddress {

    internal data class NetworkCandidate(
        val interfaceName: String,
        val address: InetAddress,
        val isUp: Boolean,
        val isLoopback: Boolean,
        val isVirtual: Boolean = false,
        val isPointToPoint: Boolean = false,
    )

    private val EXCLUDED_PREFIXES = listOf(
        "rmnet", "v4-rmnet", "ccmni", "clat", "pdp", "wwan", "seth_lte", "radio", "dummy", "lo"
    )
    private val PRIMARY_LAN_PREFIXES = listOf("wlan", "wifi", "eth", "en", "ap", "swlan", "softap")
    private val TETHER_LAN_PREFIXES = listOf("rndis", "usb", "ncm", "br")
    private val TUNNEL_PREFIXES = listOf("tun", "tap", "wg", "tailscale", "ppp", "utun")

    /**
     * Enumerates active network interfaces and returns the best LAN IPv4
     * address (e.g., Wi-Fi / hotspot / USB tether), or null when none is active.
     * Safe to call from a background thread; never throws.
     */
    fun findLanIpv4Address(): String? {
        val interfaces = try {
            NetworkInterface.getNetworkInterfaces()
        } catch (_: Throwable) {
            return null
        } ?: return null

        val candidates = mutableListOf<NetworkCandidate>()
        while (interfaces.hasMoreElements()) {
            val iface = try {
                interfaces.nextElement()
            } catch (_: Throwable) {
                continue
            }
            val isUp = runSafe { iface.isUp } ?: false
            val isLoopback = runSafe { iface.isLoopback } ?: true
            val isVirtual = runSafe { iface.isVirtual } ?: false
            val isP2p = runSafe { iface.isPointToPoint } ?: false
            val name = runSafe { iface.name }.orEmpty()
            val addrs = runSafe { iface.inetAddresses } ?: continue
            while (addrs.hasMoreElements()) {
                val addr = runSafe { addrs.nextElement() } ?: continue
                candidates += NetworkCandidate(
                    interfaceName = name,
                    address = addr,
                    isUp = isUp,
                    isLoopback = isLoopback,
                    isVirtual = isVirtual,
                    isPointToPoint = isP2p,
                )
            }
        }
        return selectBestLanIpv4(candidates)
    }

    internal fun selectBestLanIpv4(candidates: Iterable<NetworkCandidate>): String? {
        return candidates
            .asSequence()
            .filter { c ->
                c.isUp &&
                    !c.isLoopback &&
                    !c.isVirtual &&
                    !isExcludedInterface(c.interfaceName) &&
                    isUsableIpv4(c.address)
            }
            .mapNotNull { c ->
                val host = c.address.hostAddress?.takeIf { it.isNotBlank() } ?: return@mapNotNull null
                val bytes = c.address.address
                if (bytes.size != 4) return@mapNotNull null
                ScoredCandidate(
                    host = host,
                    ifacePriority = interfacePriority(c.interfaceName, c.isPointToPoint),
                    addrTier = ipv4RangeTier(bytes),
                    ifaceName = c.interfaceName.lowercase(Locale.ROOT),
                )
            }
            .minWithOrNull(
                compareBy<ScoredCandidate>(
                    { it.ifacePriority },
                    { it.addrTier },
                    { it.ifaceName },
                    { it.host },
                )
            )
            ?.host
    }

    fun formatLoopbackEndpoint(port: Int): String = "http://127.0.0.1:$port/v1"

    fun formatLanEndpoint(lanIp: String, port: Int): String = "http://$lanIp:$port/v1"

    private data class ScoredCandidate(
        val host: String,
        val ifacePriority: Int,
        val addrTier: Int,
        val ifaceName: String,
    )

    private fun isExcludedInterface(name: String): Boolean {
        val lower = name.trim().lowercase(Locale.ROOT)
        if (lower.isEmpty()) return false
        return EXCLUDED_PREFIXES.any { lower == it || lower.startsWith(it) }
    }

    private fun interfacePriority(name: String, isPointToPoint: Boolean): Int {
        val lower = name.trim().lowercase(Locale.ROOT)
        return when {
            PRIMARY_LAN_PREFIXES.any { lower.startsWith(it) } -> 0
            TETHER_LAN_PREFIXES.any { lower.startsWith(it) } -> 1
            isPointToPoint || TUNNEL_PREFIXES.any { lower.startsWith(it) } -> 3
            else -> 2
        }
    }

    private fun isUsableIpv4(addr: InetAddress): Boolean {
        if (addr !is Inet4Address) return false
        return !addr.isLoopbackAddress &&
            !addr.isLinkLocalAddress &&
            !addr.isMulticastAddress &&
            !addr.isAnyLocalAddress
    }

    private fun ipv4RangeTier(bytes: ByteArray): Int {
        val b0 = bytes[0].toInt() and 0xFF
        val b1 = bytes[1].toInt() and 0xFF
        return when {
            b0 == 192 && b1 == 168 -> 0 // RFC 1918 /16
            b0 == 10 -> 1 // RFC 1918 /8
            b0 == 172 && b1 in 16..31 -> 2 // RFC 1918 /12
            b0 == 100 && (b1 and 0xC0) == 64 -> 4 // RFC 6598 CGNAT
            else -> 3
        }
    }

    private inline fun <T> runSafe(block: () -> T): T? =
        try {
            block()
        } catch (_: Throwable) {
            null
        }
}
