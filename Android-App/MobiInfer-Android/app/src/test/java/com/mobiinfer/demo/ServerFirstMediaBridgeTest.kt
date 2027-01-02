package com.mobiinfer.demo

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ServerFirstMediaBridgeTest {
    @Test
    fun routingRequiresAnEnabledFlagAndAnAuthenticatedEndpoint() {
        val endpoint = ServerFirstMediaBridge.LoopbackEndpoint(8081, "test")
        assertTrue(ServerFirstMediaBridge.shouldUseServerFirst(true, endpoint))
        assertFalse(ServerFirstMediaBridge.shouldUseServerFirst(false, endpoint))
        assertFalse(ServerFirstMediaBridge.shouldUseServerFirst(true, null))
        assertFalse(ServerFirstMediaBridge.shouldUseServerFirst(true, ServerFirstMediaBridge.LoopbackEndpoint(0, "test")))
        assertFalse(ServerFirstMediaBridge.shouldUseServerFirst(true, ServerFirstMediaBridge.LoopbackEndpoint(65536, "test")))
        assertFalse(ServerFirstMediaBridge.shouldUseServerFirst(true, ServerFirstMediaBridge.LoopbackEndpoint(8081, "")))
    }
}
