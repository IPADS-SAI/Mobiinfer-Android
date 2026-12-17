package com.mobiinfer.demo

import java.net.Inet4Address
import java.net.InetAddress
import java.net.NetworkInterface
import java.util.Locale

/**
 * Discovers and ranks reachable non-loopback IPv4 endpoints on the device using
 * standard [NetworkInterface] enumeration (requires no Android permissions
 * beyond INTERNET).
 */
object LocalNetworkAddress {

    enum class InterfaceKind(val priority: Int, val shortLabel: String) {
        WIFI(0, "Wi-Fi"),
        USB_TETHER(1, "USB"),
        TAILSCALE(2, "Tailscale"),
        VPN(2, "VPN"),
        ETHERNET(3, "Ethernet"),
        OTHER(4, "LAN"),
    }

    data class LanEndpoint(
        val kind: InterfaceKind,
        val interfaceName: String,
        val host: String,
        val port: Int,
    ) {
        val url: String
            get() = formatLanEndpoint(host, port)

        val labeledUrl: String
            get() = "${kind.shortLabel}: $url"
    }

    internal data class NetworkCandidate(
        val interfaceName: String,
        val address: InetAddress,
        val isUp: Boolean,
        val isLoopback: Boolean,
        val isVirtual: Boolean = false,
        val isPointToPoint: Boolean = false,
    )

    private val EXCLUDED_PREFIXES = listOf(
        "rmnet", "v4-rmnet", "ccmni", "clat", "pdp", "wwan", "seth_lte", "radio",
        "dummy", "lo", "docker", "veth", "virbr",
    )
    private val WIFI_PREFIXES = listOf("wlan", "wifi", "swlan", "ap", "softap")
    private val USB_TETHER_PREFIXES = listOf("rndis", "usb", "ncm", "br")
    private val TAILSCALE_PREFIXES = listOf("tailscale")
    private val VPN_PREFIXES = listOf("tun", "tap", "wg", "ppp", "utun")
    private val ETHERNET_PREFIXES = listOf("eth", "en")

    /**
     * Enumerates active network interfaces and returns the best LAN IPv4
     * address (Wi-Fi > USB tether > Tailscale/VPN > Ethernet), or null when
     * none is active. Safe to call from a background thread; never throws.
     */
    fun findLanIpv4Address(): String? = selectBestLanIpv4(enumerateCandidates())

    /** Alias for [findLanIpv4Address] returning the highest-ranked LAN IPv4 host. */
    fun findBestLanIpv4(): String? = findLanIpv4Address()

    /**
     * Enumerates all usable non-loopback IPv4 interfaces ranked by connectivity
     * priority: Wi-Fi > USB Tethering > Tailscale/VPN Mesh > Ethernet > Other.
     * Safe to call from a background thread; never throws.
     */
    fun findAllLanEndpoints(port: Int): List<LanEndpoint> =
        selectAllLanEndpoints(enumerateCandidates(), port)

    private fun enumerateCandidates(): List<NetworkCandidate> {
        val interfaces = try {
            NetworkInterface.getNetworkInterfaces()
        } catch (_: Throwable) {
            return emptyList()
        } ?: return emptyList()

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
        return candidates
    }

    internal fun selectBestLanIpv4(candidates: Iterable<NetworkCandidate>): String? =
        selectAllLanEndpoints(candidates, port = ModelPrefsStore.DEFAULT_LOCAL_API_PORT)
            .firstOrNull()
            ?.host

    internal fun selectAllLanEndpoints(
        candidates: Iterable<NetworkCandidate>,
        port: Int,
    ): List<LanEndpoint> {
        val sorted = candidates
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
                val kind = classifyInterface(c.interfaceName, c.isPointToPoint, bytes)
                val subTier = when (kind) {
                    InterfaceKind.TAILSCALE -> 0
                    InterfaceKind.VPN -> 1
                    else -> 0
                }
                val addrTier = if (kind == InterfaceKind.TAILSCALE && isCgnatIpv4(bytes)) {
                    // Tailscale mesh addresses live in RFC 6598 100.64.0.0/10.
                    0
                } else {
                    ipv4RangeTier(bytes)
                }
                ScoredCandidate(
                    kind = kind,
                    interfaceName = c.interfaceName,
                    host = host,
                    ifacePriority = kind.priority,
                    subTier = subTier,
                    addrTier = addrTier,
                    ifaceNameLower = c.interfaceName.lowercase(Locale.ROOT),
                )
            }
            .sortedWith(
                compareBy<ScoredCandidate>(
                    { it.ifacePriority },
                    { it.subTier },
                    { it.addrTier },
                    { it.ifaceNameLower },
                    { it.host },
                )
            )

        val seenHosts = LinkedHashSet<String>()
        val result = mutableListOf<LanEndpoint>()
        for (item in sorted) {
            if (seenHosts.add(item.host)) {
                result += LanEndpoint(
                    kind = item.kind,
                    interfaceName = item.interfaceName,
                    host = item.host,
                    port = port,
                )
            }
        }
        return result
    }

    fun formatLoopbackEndpoint(port: Int): String = "http://127.0.0.1:$port/v1"

    fun formatLanEndpoint(lanIp: String, port: Int): String = "http://$lanIp:$port/v1"

    private data class ScoredCandidate(
        val kind: InterfaceKind,
        val interfaceName: String,
        val host: String,
        val ifacePriority: Int,
        val subTier: Int,
        val addrTier: Int,
        val ifaceNameLower: String,
    )

    private fun isExcludedInterface(name: String): Boolean {
        val lower = name.trim().lowercase(Locale.ROOT)
        if (lower.isEmpty()) return false
        return EXCLUDED_PREFIXES.any { lower == it || lower.startsWith(it) }
    }

    internal fun classifyInterface(
        name: String,
        isPointToPoint: Boolean,
        ipv4Bytes: ByteArray,
    ): InterfaceKind {
        val lower = name.trim().lowercase(Locale.ROOT)
        val cgnat = isCgnatIpv4(ipv4Bytes)
        return when {
            WIFI_PREFIXES.any { lower.startsWith(it) } -> InterfaceKind.WIFI
            USB_TETHER_PREFIXES.any { lower.startsWith(it) } -> InterfaceKind.USB_TETHER
            TAILSCALE_PREFIXES.any { lower.startsWith(it) } -> InterfaceKind.TAILSCALE
            isPointToPoint || VPN_PREFIXES.any { lower.startsWith(it) } ->
                if (cgnat) InterfaceKind.TAILSCALE else InterfaceKind.VPN
            ETHERNET_PREFIXES.any { lower.startsWith(it) } -> InterfaceKind.ETHERNET
            else -> InterfaceKind.OTHER
        }
    }

    private fun isUsableIpv4(addr: InetAddress): Boolean {
        if (addr !is Inet4Address) return false
        return !addr.isLoopbackAddress &&
            !addr.isLinkLocalAddress &&
            !addr.isMulticastAddress &&
            !addr.isAnyLocalAddress
    }

    private fun isCgnatIpv4(bytes: ByteArray): Boolean {
        if (bytes.size != 4) return false
        val b0 = bytes[0].toInt() and 0xFF
        val b1 = bytes[1].toInt() and 0xFF
        return b0 == 100 && (b1 and 0xC0) == 64
    }

    private fun ipv4RangeTier(bytes: ByteArray): Int {
        val b0 = bytes[0].toInt() and 0xFF
        val b1 = bytes[1].toInt() and 0xFF
        return when {
            b0 == 192 && b1 == 168 -> 0 // RFC 1918 /16
            b0 == 10 -> 1 // RFC 1918 /8
            b0 == 172 && b1 in 16..31 -> 2 // RFC 1918 /12
            isCgnatIpv4(bytes) -> 4 // RFC 6598 CGNAT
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
