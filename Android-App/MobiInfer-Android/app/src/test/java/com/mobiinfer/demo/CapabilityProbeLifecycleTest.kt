package com.mobiinfer.demo

import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeoutOrNull
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class CapabilityProbeLifecycleTest {
    @Test
    fun serviceOnlyOwnsItsCompleteProcessName() {
        val pkg = "com.mobiinfer.demo.debug"
        for ((backend, suffix) in listOf(ProbeBackend.HEXAGON to ":probe_htp", ProbeBackend.VULKAN to ":probe_vk")) {
            assertTrue(backend.ownsProcess(pkg, pkg + suffix))
            val other = if (suffix == ":probe_htp") ":probe_vk" else ":probe_htp"
            for (name in listOf(null, "", pkg, pkg + other, pkg + suffix + "_extra", "other" + suffix)) {
                assertFalse(name, backend.ownsProcess(pkg, name))
            }
            assertFalse(backend.ownsProcess("", suffix))
        }
    }

    @Test
    fun clientReceivesResponseBeforeReleasingService() = runBlocking {
        val events = mutableListOf<String>()
        val exchange = ProbeExchange<String>()
        val response = exchange.run(
            bind = { events += "bind"; exchange.connected("service"); true },
            request = { service, callback ->
                assertEquals("service", service)
                callback("ready")
                events += "delivered"
                true
            },
            release = { events += "released" },
        )
        assertEquals("ready", response)
        assertEquals(listOf("bind", "delivered", "released"), events)
    }

    @Test
    fun binderDeathBeforeAndAfterConnectionReleasesExactlyOnce() = runBlocking {
        for (early in listOf(false, true)) {
            val exchange = ProbeExchange<String>()
            var requests = 0
            var releases = 0
            val response = exchange.run(
                bind = {
                    if (early) exchange.disconnected() else exchange.connected("service")
                    true
                },
                request = { _, _ -> requests++; exchange.disconnected(); true },
                release = { releases++ },
            )
            assertNull(response)
            assertEquals(if (early) 0 else 1, requests)
            assertEquals(1, releases)
        }
    }

    @Test
    fun timeoutReleasesHungServiceAndLateReplyCannotCompleteRetry() = runBlocking {
        val first = ProbeExchange<String>()
        var releases = 0
        lateinit var late: (String?) -> Unit
        val result = withTimeoutOrNull(200L) {
            first.run(
                bind = { first.connected("service-1"); true },
                request = { _, callback -> late = callback; true },
                release = { releases++ },
            )
        }
        assertNull(result)
        assertEquals(1, releases)
        val next = ProbeExchange<String>()
        val healthy = next.run(
            bind = { next.connected("service-2"); true },
            request = { _, callback -> late("stale"); callback("new"); true },
            release = { releases++ },
        )
        assertEquals("new", healthy)
        assertEquals(2, releases)
    }
}
