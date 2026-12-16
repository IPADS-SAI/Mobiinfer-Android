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
                    NetworkCandidate("eth0", docPublic, isUp = true, isLoopback = false),
                )
            )
        )
        assertEquals(
            expectedIpv4(172, 20, 10, 2),
            LocalNetworkAddress.selectBestLanIpv4(
                listOf(
                    NetworkCandidate("eth0", docPublic, isUp = true, isLoopback = false),
                    NetworkCandidate("wlan0", classB, isUp = true, isLoopback = false),
                )
            )
        )
        assertEquals(
            expectedIpv4(10, 0, 0, 9),
            LocalNetworkAddress.selectBestLanIpv4(
                listOf(
                    NetworkCandidate("eth0", classB, isUp = true, isLoopback = false),
                    NetworkCandidate("wlan0", classA, isUp = true, isLoopback = false),
                )
            )
        )
        assertEquals(
            expectedIpv4(192, 168, 2, 8),
            LocalNetworkAddress.selectBestLanIpv4(
                listOf(
                    NetworkCandidate("eth0", classA, isUp = true, isLoopback = false),
                    NetworkCandidate("ap0", classC, isUp = true, isLoopback = false),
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
