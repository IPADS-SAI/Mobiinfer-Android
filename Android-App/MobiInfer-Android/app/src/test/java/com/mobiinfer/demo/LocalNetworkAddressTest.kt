package com.mobiinfer.demo

import com.mobiinfer.demo.LocalNetworkAddress.NetworkCandidate
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import java.net.InetAddress

class LocalNetworkAddressTest {

    private fun ipv4(a: Int, b: Int, c: Int, d: Int): InetAddress =
        InetAddress.getByAddress(byteArrayOf(a.toByte(), b.toByte(), c.toByte(), d.toByte()))

    private fun expectedIpv4(a: Int, b: Int, c: Int, d: Int): String =
        listOf(a, b, c, d).joinToString(".")

    @Test
    fun prefersWifiPrivateIpv4OverCellularLoopbackIpv6AndVpn() {
        val wifiAddr = ipv4(192, 168, 1, 42)
        val vpnAddr = ipv4(192, 168, 50, 2)
        val cellAddr = ipv4(10, 20, 30, 40)
        val candidates = listOf(
            NetworkCandidate("lo", ipv4(127, 0, 0, 1), isUp = true, isLoopback = true),
            NetworkCandidate("rmnet_data0", cellAddr, isUp = true, isLoopback = false),
            NetworkCandidate("wlan0", InetAddress.getByName("fe80::1"), isUp = true, isLoopback = false),
            NetworkCandidate("tun0", vpnAddr, isUp = true, isLoopback = false, isPointToPoint = true),
            NetworkCandidate("wlan0", wifiAddr, isUp = true, isLoopback = false),
        )

        assertEquals(expectedIpv4(192, 168, 1, 42), LocalNetworkAddress.selectBestLanIpv4(candidates))
    }

    @Test
    fun prefersWifiClassAOverVpnClassC() {
        val wifiAddr = ipv4(10, 42, 0, 15)
        val vpnAddr = ipv4(192, 168, 99, 1)
        val candidates = listOf(
            NetworkCandidate("tun0", vpnAddr, isUp = true, isLoopback = false, isPointToPoint = true),
            NetworkCandidate("wlan0", wifiAddr, isUp = true, isLoopback = false),
        )

        assertEquals(expectedIpv4(10, 42, 0, 15), LocalNetworkAddress.selectBestLanIpv4(candidates))
    }

    @Test
    fun excludesCellularOnlyInterfacesAndReturnsNull() {
        val candidates = listOf(
            NetworkCandidate("lo", ipv4(127, 0, 0, 1), isUp = true, isLoopback = true),
            NetworkCandidate("rmnet_data0", ipv4(10, 8, 0, 5), isUp = true, isLoopback = false),
            NetworkCandidate("v4-rmnet_data1", ipv4(10, 8, 0, 6), isUp = true, isLoopback = false),
            NetworkCandidate("ccmni0", ipv4(10, 8, 0, 7), isUp = true, isLoopback = false),
            NetworkCandidate("clat4", ipv4(192, 0, 2, 4), isUp = true, isLoopback = false),
        )

        assertNull(LocalNetworkAddress.selectBestLanIpv4(candidates))
    }

    @Test
    fun filtersDownVirtualLinkLocalMulticastAndAnyLocalAddresses() {
        val usbAddr = ipv4(172, 16, 4, 2)
        val candidates = listOf(
            NetworkCandidate("wlan0", ipv4(192, 168, 1, 10), isUp = false, isLoopback = false),
            NetworkCandidate("wlan0", ipv4(192, 168, 1, 11), isUp = true, isLoopback = false, isVirtual = true),
            NetworkCandidate("wlan0", ipv4(169, 254, 1, 20), isUp = true, isLoopback = false),
            NetworkCandidate("wlan0", ipv4(224, 0, 0, 251), isUp = true, isLoopback = false),
            NetworkCandidate("wlan0", ipv4(0, 0, 0, 0), isUp = true, isLoopback = false),
            NetworkCandidate("rndis0", usbAddr, isUp = true, isLoopback = false),
        )

        assertEquals(expectedIpv4(172, 16, 4, 2), LocalNetworkAddress.selectBestLanIpv4(candidates))
    }

    @Test
    fun ranksPrivateRangesAheadOfPublicAndCgnatOnEqualPriorityInterfaces() {
        val cgnat = ipv4(100, 64, 1, 2)
        val docPublic = InetAddress.getByName("198.51.100.20")
        val classB = ipv4(172, 20, 10, 2)
        val classA = ipv4(10, 0, 0, 9)
        val classC = ipv4(192, 168, 2, 8)

        assertEquals(
            "198.51.100.20",
            LocalNetworkAddress.selectBestLanIpv4(
                listOf(
                    NetworkCandidate("wlan0", cgnat, isUp = true, isLoopback = false),
                    NetworkCandidate("swlan0", docPublic, isUp = true, isLoopback = false),
                )
            )
        )
        assertEquals(
            expectedIpv4(172, 20, 10, 2),
            LocalNetworkAddress.selectBestLanIpv4(
                listOf(
                    NetworkCandidate("swlan0", docPublic, isUp = true, isLoopback = false),
                    NetworkCandidate("wlan0", classB, isUp = true, isLoopback = false),
                )
            )
        )
        assertEquals(
            expectedIpv4(10, 0, 0, 9),
            LocalNetworkAddress.selectBestLanIpv4(
                listOf(
                    NetworkCandidate("swlan0", classB, isUp = true, isLoopback = false),
                    NetworkCandidate("wlan0", classA, isUp = true, isLoopback = false),
                )
            )
        )
        assertEquals(
            expectedIpv4(192, 168, 2, 8),
            LocalNetworkAddress.selectBestLanIpv4(
                listOf(
                    NetworkCandidate("swlan0", classA, isUp = true, isLoopback = false),
                    NetworkCandidate("ap0", classC, isUp = true, isLoopback = false),
                )
            )
        )
    }

    @Test
    fun ranksMultiInterfaceEndpointsWifiOverUsbOverTailscaleOverVpnOverEthernetAndIgnoresDocker() {
        val wifiIp = ipv4(192, 168, 1, 50)
        val usbIp = ipv4(192, 168, 42, 129)
        val tailscaleIp = ipv4(100, 88, 12, 34)
        val wireguardIp = ipv4(10, 200, 0, 2)
        val ethIp = ipv4(192, 168, 5, 10)
        val dockerIp = ipv4(172, 17, 0, 1)
        val vethIp = ipv4(172, 18, 0, 2)

        val candidates = listOf(
            NetworkCandidate("docker0", dockerIp, isUp = true, isLoopback = false),
            NetworkCandidate("veth9a3f", vethIp, isUp = true, isLoopback = false),
            NetworkCandidate("eth0", ethIp, isUp = true, isLoopback = false),
            NetworkCandidate("wg0", wireguardIp, isUp = true, isLoopback = false, isPointToPoint = true),
            NetworkCandidate("tun0", tailscaleIp, isUp = true, isLoopback = false, isPointToPoint = true),
            NetworkCandidate("rndis0", usbIp, isUp = true, isLoopback = false),
            NetworkCandidate("wlan0", wifiIp, isUp = true, isLoopback = false),
            // Duplicate host on another interface should be deduplicated keeping higher-priority Wi-Fi.
            NetworkCandidate("eth1", wifiIp, isUp = true, isLoopback = false),
        )

        val endpoints = LocalNetworkAddress.selectAllLanEndpoints(candidates, port = 8080)
        assertEquals(5, endpoints.size)

        assertEquals(LocalNetworkAddress.InterfaceKind.WIFI, endpoints[0].kind)
        assertEquals("Wi-Fi: http://${expectedIpv4(192, 168, 1, 50)}:8080/v1", endpoints[0].labeledUrl)

        assertEquals(LocalNetworkAddress.InterfaceKind.USB_TETHER, endpoints[1].kind)
        assertEquals("USB: http://${expectedIpv4(192, 168, 42, 129)}:8080/v1", endpoints[1].labeledUrl)

        assertEquals(LocalNetworkAddress.InterfaceKind.TAILSCALE, endpoints[2].kind)
        assertEquals("Tailscale: http://${expectedIpv4(100, 88, 12, 34)}:8080/v1", endpoints[2].labeledUrl)

        assertEquals(LocalNetworkAddress.InterfaceKind.VPN, endpoints[3].kind)
        assertEquals("VPN: http://${expectedIpv4(10, 200, 0, 2)}:8080/v1", endpoints[3].labeledUrl)

        assertEquals(LocalNetworkAddress.InterfaceKind.ETHERNET, endpoints[4].kind)
        assertEquals("Ethernet: http://${expectedIpv4(192, 168, 5, 10)}:8080/v1", endpoints[4].labeledUrl)

        // Primary helper returns the top-ranked Wi-Fi host.
        assertEquals(expectedIpv4(192, 168, 1, 50), LocalNetworkAddress.selectBestLanIpv4(candidates))
    }

    @Test
    fun prioritizesUsbTetheringAndTailscaleWhenWifiIsAbsent() {
        val usbIp = ipv4(192, 168, 42, 10)
        val tailscaleIp = ipv4(100, 101, 202, 5)
        val ethIp = ipv4(192, 168, 3, 20)

        assertEquals(
            expectedIpv4(192, 168, 42, 10),
            LocalNetworkAddress.selectBestLanIpv4(
                listOf(
                    NetworkCandidate("eth0", ethIp, isUp = true, isLoopback = false),
                    NetworkCandidate("tailscale0", tailscaleIp, isUp = true, isLoopback = false, isPointToPoint = true),
                    NetworkCandidate("ncm0", usbIp, isUp = true, isLoopback = false),
                )
            )
        )
        assertEquals(
            expectedIpv4(100, 101, 202, 5),
            LocalNetworkAddress.selectBestLanIpv4(
                listOf(
                    NetworkCandidate("eth0", ethIp, isUp = true, isLoopback = false),
                    NetworkCandidate("tailscale0", tailscaleIp, isUp = true, isLoopback = false, isPointToPoint = true),
                )
            )
        )
    }

    @Test
    fun formatsLoopbackAndLanEndpointsCleanly() {
        assertEquals("http://127.0.0.1:8080/v1", LocalNetworkAddress.formatLoopbackEndpoint(8080))
        assertEquals("http://192.0.2.10:18080/v1", LocalNetworkAddress.formatLanEndpoint("192.0.2.10", 18080))
    }
}
