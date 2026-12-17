package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalApiStatusCapsuleTest {

    @Test
    fun stoppedRunningInfoHidesStatusCapsule() {
        val stopped = LlamaEngine.LocalApiRunningInfo()
        assertFalse(stopped.isRunning)

        val ui = LocalApiStatusCapsule.buildUiState(stopped)
        assertFalse(ui.visible)
        assertEquals("", ui.compactEndpoint)
        assertEquals("", ui.baseUrl)
        assertFalse(ui.lanEnabled)
    }

    @Test
    fun loopbackRunningInfoBuildsCompactLoopbackLabel() {
        val info = LlamaEngine.LocalApiRunningInfo(
            port = 8080,
            bindHost = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK,
            lanEnabled = false,
            displayUrl = "http://127.0.0.1:8080/v1",
        )
        assertTrue(info.isRunning)

        val ui = LocalApiStatusCapsule.buildUiState(info)
        assertTrue(ui.visible)
        assertEquals("127.0.0.1:8080", ui.compactEndpoint)
        assertEquals("http://127.0.0.1:8080/v1", ui.baseUrl)
        assertFalse(ui.lanEnabled)
    }

    @Test
    fun lanRunningInfoFormatsCompactAuthorityWithoutSchemeOrPath() {
        val info = LlamaEngine.LocalApiRunningInfo(
            port = 9091,
            bindHost = ModelPrefsStore.LOCAL_API_BIND_LAN,
            lanEnabled = true,
            displayUrl = "http://203.0.113.42:9091/v1",
        )
        assertTrue(info.isRunning)

        val ui = LocalApiStatusCapsule.buildUiState(info)
        assertTrue(ui.visible)
        assertEquals("203.0.113.42:9091", ui.compactEndpoint)
        assertEquals("http://203.0.113.42:9091/v1", ui.baseUrl)
        assertTrue(ui.lanEnabled)
    }

    @Test
    fun emptyDisplayUrlFallsBackToLoopbackAuthorityAndBaseUrl() {
        val info = LlamaEngine.LocalApiRunningInfo(
            port = 8123,
            bindHost = ModelPrefsStore.LOCAL_API_BIND_LAN,
            lanEnabled = true,
            displayUrl = "",
        )
        val ui = LocalApiStatusCapsule.buildUiState(info)
        assertTrue(ui.visible)
        assertEquals("127.0.0.1:8123", ui.compactEndpoint)
        assertEquals("http://127.0.0.1:8123/v1", ui.baseUrl)
    }

    @Test
    fun formatCompactEndpointHandlesSchemesTrailingSlashesAndInvalidPorts() {
        assertEquals(
            "",
            LocalApiStatusCapsule.formatCompactEndpoint("http://127.0.0.1:8080/v1", "127.0.0.1", 0),
        )
        assertEquals(
            "198.51.100.7:8080",
            LocalApiStatusCapsule.formatCompactEndpoint("https://198.51.100.7:8080/v1/", "0.0.0.0", 8080),
        )
        assertEquals(
            "127.0.0.1:8080",
            LocalApiStatusCapsule.formatCompactEndpoint("  ", "0.0.0.0", 8080),
        )
        assertEquals(
            "127.0.0.1:8080",
            LocalApiStatusCapsule.formatCompactEndpoint("", "", 8080),
        )
    }

    @Test
    fun silentInternalLoopbackDoesNotShowStatusCapsule() {
        val silentLoopback = LlamaEngine.LocalApiRunningInfo(
            port = 8080,
            bindHost = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK,
            lanEnabled = false,
            displayUrl = "",
            exposed = false,
            externalBusy = false,
        )
        assertFalse("silent loopback must not report user-exposed isRunning", silentLoopback.isRunning)
        assertFalse("silent loopback must keep capsule hidden", silentLoopback.shouldShowCapsule)
        val ui = LocalApiStatusCapsule.buildUiState(silentLoopback)
        assertFalse(ui.visible)
    }

    @Test
    fun externalBusyActivitySurfacesStatusCapsuleEvenWhenNotExplicitlyExposed() {
        val externalActive = LlamaEngine.LocalApiRunningInfo(
            port = 8080,
            bindHost = ModelPrefsStore.LOCAL_API_BIND_LOOPBACK,
            lanEnabled = false,
            displayUrl = "http://127.0.0.1:8080/v1",
            exposed = false,
            externalBusy = true,
        )
        assertTrue(externalActive.shouldShowCapsule)
        val ui = LocalApiStatusCapsule.buildUiState(externalActive)
        assertTrue(ui.visible)
        assertEquals("127.0.0.1:8080", ui.compactEndpoint)
    }
}
