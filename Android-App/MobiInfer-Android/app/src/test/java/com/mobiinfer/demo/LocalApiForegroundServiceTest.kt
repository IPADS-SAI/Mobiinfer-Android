package com.mobiinfer.demo

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import org.w3c.dom.Element
import java.io.File
import javax.xml.parsers.DocumentBuilderFactory

class LocalApiForegroundServiceTest {

    @Test
    fun parsesServiceActionsCleanly() {
        assertEquals(
            LocalApiForegroundService.ServiceAction.START,
            LocalApiForegroundService.parseAction(LocalApiForegroundService.ACTION_START),
        )
        assertEquals(
            LocalApiForegroundService.ServiceAction.START,
            LocalApiForegroundService.parseAction(null),
        )
        assertEquals(
            LocalApiForegroundService.ServiceAction.STOP,
            LocalApiForegroundService.parseAction(LocalApiForegroundService.ACTION_STOP),
        )
        assertEquals(
            LocalApiForegroundService.ServiceAction.UNKNOWN,
            LocalApiForegroundService.parseAction("com.example.OTHER"),
        )
    }

    @Test
    fun formatsNotificationTitleAndText() {
        assertEquals(
            "MobiInfer Local API · http://192.0.2.10:8080/v1",
            LocalApiForegroundService.buildNotificationTitle(
                prefix = "MobiInfer Local API",
                endpoint = "http://192.0.2.10:8080/v1",
            ),
        )
        assertEquals(
            "MobiInfer Local API",
            LocalApiForegroundService.buildNotificationTitle(
                prefix = "MobiInfer Local API",
                endpoint = "   ",
            ),
        )
        assertEquals(
            "Qwen3.5 · LAN",
            LocalApiForegroundService.buildNotificationText("Qwen3.5", "LAN"),
        )
        assertEquals(
            "Loopback",
            LocalApiForegroundService.buildNotificationText("", "Loopback"),
        )
    }

    @Test
    fun gatesMdnsStrictlyOnLanModeAndValidPortAndSanitizesTxt() {
        val lanValid = LocalApiForegroundService.ServiceConfig(
            port = 8080,
            endpoint = "http://192.0.2.10:8080/v1",
            modelId = "qwen4-npu",
            modelName = "Qwen4",
            lanEnabled = true,
        )
        assertTrue(LocalApiForegroundService.shouldRegisterMdns(lanValid))
        assertFalse(LocalApiForegroundService.shouldRegisterMdns(lanValid.copy(lanEnabled = false)))
        assertFalse(LocalApiForegroundService.shouldRegisterMdns(lanValid.copy(port = 0)))
        assertFalse(LocalApiForegroundService.shouldRegisterMdns(lanValid.copy(port = 80)))
        assertFalse(LocalApiForegroundService.shouldRegisterMdns(lanValid.copy(port = 70000)))

        assertEquals(
            "qwen4-npu",
            LocalApiForegroundService.sanitizeMdnsTxtValue("  qwen4-npu\r\n\u0000 "),
        )
        val longModel = "a".repeat(100)
        assertEquals(64, LocalApiForegroundService.sanitizeMdnsTxtValue(longModel).length)
    }

    @Test
    fun manifestDeclaresLocalApiServiceAndWifiPermissionsProperly() {
        val candidates = listOf(
            File("src/main/AndroidManifest.xml"),
            File("app/src/main/AndroidManifest.xml"),
        )
        val manifestFile = candidates.firstOrNull { it.isFile }
            ?: error("Could not locate AndroidManifest.xml")

        val dbf = DocumentBuilderFactory.newInstance().apply { isNamespaceAware = true }
        val doc = dbf.newDocumentBuilder().parse(manifestFile)
        val androidNs = "http://schemas.android.com/apk/res/android"

        val permissions = mutableSetOf<String>()
        val permNodes = doc.getElementsByTagName("uses-permission")
        for (i in 0 until permNodes.length) {
            val el = permNodes.item(i) as Element
            permissions += el.getAttributeNS(androidNs, "name")
        }
        assertTrue(permissions.contains("android.permission.FOREGROUND_SERVICE"))
        assertTrue(permissions.contains("android.permission.FOREGROUND_SERVICE_DATA_SYNC"))
        assertTrue(permissions.contains("android.permission.FOREGROUND_SERVICE_SPECIAL_USE"))
        assertTrue(permissions.contains("android.permission.POST_NOTIFICATIONS"))
        assertTrue(permissions.contains("android.permission.WAKE_LOCK"))
        assertTrue(permissions.contains("android.permission.ACCESS_WIFI_STATE"))
        assertTrue(permissions.contains("android.permission.CHANGE_WIFI_MULTICAST_STATE"))

        val services = doc.getElementsByTagName("service")
        var foundService: Element? = null
        for (i in 0 until services.length) {
            val el = services.item(i) as Element
            if (el.getAttributeNS(androidNs, "name") == ".LocalApiForegroundService") {
                foundService = el
                break
            }
        }
        assertTrue("Expected .LocalApiForegroundService in AndroidManifest.xml", foundService != null)
        assertEquals("false", foundService!!.getAttributeNS(androidNs, "exported"))
        assertEquals("specialUse", foundService.getAttributeNS(androidNs, "foregroundServiceType"))

        val properties = foundService.getElementsByTagName("property")
        var specialUseSubtype: String? = null
        for (i in 0 until properties.length) {
            val prop = properties.item(i) as Element
            if (prop.getAttributeNS(androidNs, "name") == "android.app.PROPERTY_SPECIAL_USE_FGS_SUBTYPE") {
                specialUseSubtype = prop.getAttributeNS(androidNs, "value")
                break
            }
        }
        assertTrue(
            "Expected non-empty PROPERTY_SPECIAL_USE_FGS_SUBTYPE on .LocalApiForegroundService",
            !specialUseSubtype.isNullOrBlank(),
        )
    }

    @Test
    fun overridesOnTimeoutDefensivelyAndUsesSpecialUseWakeLockCap() {
        val method = LocalApiForegroundService::class.java.getDeclaredMethod(
            "onTimeout",
            Int::class.javaPrimitiveType,
            Int::class.javaPrimitiveType,
        )
        assertEquals(LocalApiForegroundService::class.java, method.declaringClass)
        assertEquals(24L * 60 * 60 * 1000L, LocalApiForegroundService.WAKE_LOCK_TIMEOUT_MS)
        // Cold JVM test process has no initialized LlamaEngine; getInstanceOrNull must not cold-init.
        assertEquals(null, LlamaEngine.getInstanceOrNull())
    }
}
